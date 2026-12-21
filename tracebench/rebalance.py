"""Greedy multi-metric episode mixer over the bundled coding episodes."""
import hashlib
import json
import math
import random
from pathlib import Path

from .editions import LIMITS, select
from .workload import SEED, VERSION, WINDOWS, Window, require

MIX_SCHEMA = 1


def _shared_nodes_in_window(window):
    """Return node indices referenced by at least two distinct episodes in `window`."""
    owners = {}
    shared = set()
    for ep_idx, (_, turns) in enumerate(window.episodes):
        seen_ep = set()
        for _, _, _, node in turns:
            cur = node
            while cur >= 0 and cur not in seen_ep:
                seen_ep.add(cur)
                prev = owners.get(cur)
                if prev is None:
                    owners[cur] = ep_idx
                elif prev != ep_idx:
                    shared.add(cur)
                cur = window.nodes[cur][0]
    return shared


def episode_stats(window, ep_idx):
    """Compute exact per-episode token totals and within-episode prefix reuse."""
    _, turns = window.episodes[ep_idx]
    seen_nodes = set()
    inp = out = cached = peak = 0
    for _, demand, budget, node in turns:
        inp += demand
        out += budget
        if demand + budget > peak:
            peak = demand + budget
        cur = node
        turn_cached = 0
        new_nodes = []
        while cur >= 0:
            if cur in seen_nodes:
                # Every ancestor of a seen node is already seen; add its full depth once.
                parent_cur = cur
                while parent_cur >= 0:
                    turn_cached += window.nodes[parent_cur][1]
                    parent_cur = window.nodes[parent_cur][0]
                break
            new_nodes.append(cur)
            cur = window.nodes[cur][0]
        cached += turn_cached
        seen_nodes.update(new_nodes)
    reqs = len(turns)
    return dict(
        requests=reqs,
        input_tokens=inp,
        output_tokens=out,
        cached_tokens=cached,
        max_context=peak,
    )


def _window_source_index(window, ep_idx):
    if window.source_indices is not None:
        return window.source_indices[ep_idx]
    return ep_idx


def _parse_windows(raw):
    if raw is None:
        return list(WINDOWS)
    if isinstance(raw, str):
        nums = [int(p.strip()) for p in raw.split(",") if p.strip()]
    else:
        nums = [int(x) for x in raw]
    require(bool(nums) and all(n in WINDOWS for n in nums) and len(set(nums)) == len(nums),
            "invalid window set")
    return sorted(nums)


def _mix_digest(doc):
    body = {k: v for k, v in doc.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def rebalance(
    *,
    edition="256k",
    windows=None,
    episodes=80,
    max_copies=3,
    min_turns=None,
    max_turns=None,
    target_io_ratio=None,
    target_cache_hit=None,
    target_mean_isl=None,
    target_mean_osl=None,
    seed=SEED,
):
    """Greedily select episodes from bundled windows to match requested structural targets."""
    require(edition in LIMITS, "invalid mix edition")
    win_nums = _parse_windows(windows)
    require(type(episodes) is int and 1 <= episodes <= 50000, "invalid mix episode count")
    require(type(max_copies) is int and 1 <= max_copies <= 100, "invalid mix max copies")
    if min_turns is not None:
        require(type(min_turns) is int and min_turns >= 1, "invalid mix turn bounds")
    if max_turns is not None:
        require(type(max_turns) is int and max_turns >= 1, "invalid mix turn bounds")
    if min_turns is not None and max_turns is not None:
        require(min_turns <= max_turns, "invalid mix turn bounds")

    has_target = any(v is not None for v in (target_io_ratio, target_cache_hit, target_mean_isl, target_mean_osl))
    require(has_target, "invalid mix targets: specify at least one target metric")
    if target_io_ratio is not None:
        require(math.isfinite(target_io_ratio) and target_io_ratio > 0, "invalid mix target_io_ratio")
    if target_cache_hit is not None:
        require(math.isfinite(target_cache_hit) and 0.0 <= target_cache_hit <= 100.0,
                "invalid mix target_cache_hit")
    if target_mean_isl is not None:
        require(math.isfinite(target_mean_isl) and target_mean_isl > 0, "invalid mix target_mean_isl")
    if target_mean_osl is not None:
        require(math.isfinite(target_mean_osl) and target_mean_osl > 0, "invalid mix target_mean_osl")

    pool = []
    source_shas = {}
    for wnum in win_nums:
        win, entry = select(wnum, edition)
        source_shas[str(wnum)] = entry["sha256"]
        for local_idx in range(len(win.episodes)):
            st = episode_stats(win, local_idx)
            reqs = st["requests"]
            if min_turns is not None and reqs < min_turns:
                continue
            if max_turns is not None and reqs > max_turns:
                continue
            src_idx = _window_source_index(win, local_idx)
            pool.append((wnum, src_idx, st))

    require(bool(pool), "invalid mix pool: no episodes match filters")
    n_target = min(episodes, len(pool) * max_copies)

    rng = random.Random(seed)
    rng.shuffle(pool)

    target_hit = (target_cache_hit / 100.0) if target_cache_hit is not None else None

    def loss(np_tok, nc_tok, no_tok, n_req, freq):
        sc = 0.0
        if target_io_ratio is not None:
            io_r = np_tok / max(1.0, no_tok)
            sc += (math.log(max(1e-9, io_r / target_io_ratio)) ** 2) * 1.5
        if target_hit is not None:
            hit_r = nc_tok / max(1.0, np_tok)
            sc += ((hit_r - target_hit) ** 2) * 8.0
        if target_mean_isl is not None:
            m_isl = np_tok / max(1.0, n_req)
            sc += math.log(max(1e-9, m_isl / target_mean_isl)) ** 2
        if target_mean_osl is not None:
            m_osl = no_tok / max(1.0, n_req)
            sc += math.log(max(1e-9, m_osl / target_mean_osl)) ** 2
        sc += 0.0004 * (freq * freq)
        return sc

    counts = {}
    picks = []
    tot_p = tot_c = tot_o = tot_n = 0
    max_ctx = 0

    for _ in range(n_target):
        best_pos = -1
        best_sc = float("inf")
        for pos, (wnum, src_idx, st) in enumerate(pool):
            key = (wnum, src_idx)
            freq = counts.get(key, 0)
            if freq >= max_copies:
                continue
            sc = loss(
                tot_p + st["input_tokens"],
                tot_c + st["cached_tokens"],
                tot_o + st["output_tokens"],
                tot_n + st["requests"],
                freq,
            )
            if sc < best_sc:
                best_sc = sc
                best_pos = pos
        if best_pos < 0:
            break
        wnum, src_idx, st = pool[best_pos]
        key = (wnum, src_idx)
        copy_idx = counts.get(key, 0)
        counts[key] = copy_idx + 1
        picks.append([wnum, src_idx, copy_idx])
        tot_p += st["input_tokens"]
        tot_c += st["cached_tokens"]
        tot_o += st["output_tokens"]
        tot_n += st["requests"]
        if st["max_context"] > max_ctx:
            max_ctx = st["max_context"]

    require(bool(picks), "invalid mix selection: empty result")

    targets = {}
    if target_io_ratio is not None:
        targets["io_ratio"] = round(float(target_io_ratio), 6)
    if target_cache_hit is not None:
        targets["cache_hit_pct"] = round(float(target_cache_hit), 4)
    if target_mean_isl is not None:
        targets["mean_isl"] = round(float(target_mean_isl), 4)
    if target_mean_osl is not None:
        targets["mean_osl"] = round(float(target_mean_osl), 4)

    achieved = dict(
        episodes=len(picks),
        unique_episodes=len(counts),
        requests=tot_n,
        input_tokens=tot_p,
        output_tokens=tot_o,
        cached_tokens=tot_c,
        max_context=max_ctx,
        io_ratio=round(tot_p / max(1, tot_o), 4),
        cache_hit_pct=round(100.0 * tot_c / max(1, tot_p), 2),
        mean_isl=round(tot_p / max(1, tot_n), 2),
        mean_osl=round(tot_o / max(1, tot_n), 2),
    )
    doc = dict(
        schema=MIX_SCHEMA,
        version=VERSION,
        seed=seed,
        edition=edition,
        windows=win_nums,
        max_copies=max_copies,
        min_turns=min_turns,
        max_turns=max_turns,
        targets=targets,
        achieved=achieved,
        pool_episodes=len(pool),
        source_sha256=source_shas,
        picks=picks,
    )
    doc["sha256"] = _mix_digest(doc)
    return doc


def materialize_mix(doc):
    """Build a validated `Window` from a mix recipe, isolating cloned episode-private prefixes."""
    require(isinstance(doc, dict) and doc.get("schema") == MIX_SCHEMA, "invalid mix schema")
    require(doc.get("version") == VERSION, "invalid mix version")
    require(doc.get("edition") in LIMITS, "invalid mix edition")
    require(doc.get("sha256") == _mix_digest(doc), "invalid mix checksum")
    picks = doc.get("picks")
    require(isinstance(picks, list) and bool(picks), "invalid mix picks")

    cap = doc.get("max_copies")
    require(type(cap) is int and 1 <= cap <= 100 and len(picks) <= 50000, "invalid mix limits")
    require(isinstance(doc.get("source_sha256"), dict), "invalid mix sources")
    loaded = {}
    shared_by_win = {}
    src_to_local = {}
    seen_picks = set()
    for item in picks:
        require(isinstance(item, list) and len(item) == 3 and all(type(x) is int for x in item),
                "invalid mix pick entry")
        wnum, src_idx, copy_idx = item
        require(wnum in WINDOWS and src_idx >= 0 and copy_idx >= 0, "invalid mix pick bounds")
        key = (wnum, src_idx, copy_idx)
        require(key not in seen_picks, "invalid mix duplicate pick")
        require(copy_idx < cap and (copy_idx == 0 or (wnum, src_idx, copy_idx-1) in seen_picks),
                "invalid mix copy order")
        seen_picks.add(key)
        if wnum not in loaded:
            win, entry = select(wnum, doc["edition"])
            require(entry["sha256"] == doc["source_sha256"].get(str(wnum)), "invalid mix source checksum")
            loaded[wnum] = win
            shared_by_win[wnum] = _shared_nodes_in_window(win)
            if win.source_indices is not None:
                src_to_local[wnum] = {s: i for i, s in enumerate(win.source_indices)}
            else:
                src_to_local[wnum] = {i: i for i in range(len(win.episodes))}

    merged_nodes = []
    node_map = {}

    def map_node(wnum, orig_node, copy_idx):
        if orig_node < 0:
            return -1
        win = loaded[wnum]
        is_shared = orig_node in shared_by_win[wnum]
        scope = 0 if is_shared else copy_idx
        key = (wnum, orig_node, scope)
        existing = node_map.get(key)
        if existing is not None:
            return existing
        orig_parent, size = win.nodes[orig_node]
        new_parent = map_node(wnum, orig_parent, copy_idx)
        new_idx = len(merged_nodes)
        merged_nodes.append([new_parent, size])
        node_map[key] = new_idx
        return new_idx

    raw_episodes = []
    for wnum, src_idx, copy_idx in picks:
        win = loaded[wnum]
        local_idx = src_to_local[wnum].get(src_idx)
        require(local_idx is not None, "invalid mix episode index")
        orig_start, turns = win.episodes[local_idx]
        new_turns = []
        for gap, demand, budget, node in turns:
            new_node = map_node(wnum, node, copy_idx)
            new_turns.append([gap, demand, budget, new_node])
        raw_episodes.append((orig_start, new_turns))

    # Overlay the source clocks. Copies have the same arrival unless reshaped.
    min_start = min(e[0] for e in raw_episodes)
    merged_episodes = [[start-min_start, turns] for start, turns in raw_episodes]
    win = Window(0, 1, merged_nodes, merged_episodes)
    summary = win.validate()
    summary["edition"] = doc["edition"]
    summary["sha256"] = doc["sha256"]
    return win, summary


def load_mix(path):
    """Load and validate a mix JSON recipe from disk into `(Window, entry)`."""
    doc = json.loads(Path(path).read_bytes())
    return materialize_mix(doc)


def selection(args):
    """The same selection feeds previews, sweeps and live execution."""
    if getattr(args, "mix", None) is not None:
        return materialize_mix(args.mix)
    return select(args.window, args.edition)


def saved(data, edition):
    """Rebuild saved mixes without a local path or an external recipe file."""
    number = data["window"]
    if "mix" not in data:
        require(type(number) is int and number in WINDOWS, "invalid window set")
        return select(number, edition)
    win, entry = materialize_mix(data["mix"])
    require(type(number) is int and number == 0 and "mixed" not in data
            and entry["edition"] == edition and entry["sha256"] == data["sha256"],
            "invalid mix identity")
    return win, entry
