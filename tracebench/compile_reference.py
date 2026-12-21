"""Offline converter for pinned, already public WEKA releases. No download or network."""
import bisect
from collections import Counter
import gzip
import hashlib
import json

def compact(paths):
    # Adjacent sorted paths determine every trie divergence. Split an edge when
    # a later path shares a shorter prefix. Never serialize source block labels.
    order = sorted(range(len(paths)), key=paths.__getitem__)
    stack, edges, labels = [(0, -1)], [], [-1] * len(paths)
    previous = []
    for i in order:
        path = paths[i]
        shared = min(len(previous), len(path))
        if previous[:shared] != path[:shared]:
            shared = next(j for j, (a, b) in enumerate(zip(previous, path)) if a != b)
        while stack[-1][0] > shared:
            child = stack.pop()[1]
        if stack[-1][0] < shared:
            edges.append([stack[-1][1], shared])
            edges[child][0] = len(edges) - 1
            stack.append((shared, len(edges) - 1))
        if len(path) > shared:
            edges.append([stack[-1][1], len(path)])
            stack.append((len(path), len(edges) - 1))
        labels[i] = stack[-1][1]
        previous = path
    nodes, mapping = [], {-1: -1}
    for i in sorted(range(len(edges)), key=lambda x: edges[x][1]):
        parent, depth = edges[i]
        mapping[i] = len(nodes)
        nodes.append([mapping[parent], (depth - (edges[parent][1] if parent >= 0 else 0)) * 64])
    return nodes, [mapping[i] for i in labels]


def convert(doc):
    if doc.get("block_size") != 64 or doc.get("hash_id_scope") != "local":
        raise ValueError("expected session-scoped 64-token blocks")
    items = doc["requests"]
    if not all(q["type"] in ("s", "n", "subagent") for q in items):
        raise ValueError("unexpected request type")
    main = [q for q in items if q["type"] == "s"]
    if not main or not any(q["type"] == "subagent" for q in items):
        return None
    if any(q.get("status") != "completed" or not q["requests"]
           for q in items if q["type"] == "subagent"):
        return None
    starts = [q["t"] for q in main]
    if starts != sorted(starts):
        return None
    # Timing-derived edges, not an assertion of the original process topology.
    streams = [[0, -1, -1, -1, main]]
    for q in items:
        if q["type"] == "s":
            continue
        aux = q["type"] == "n"
        turns = [q] if aux else q["requests"]
        if not turns or any(y["t"] < x["t"] for x, y in zip(turns, turns[1:])):
            return None
        launch = bisect.bisect_right(starts, turns[0]["t"]) - 1
        end = max(r["t"] + r["api_time"] for r in turns)
        join = launch + 1
        blocking = not aux and launch >= 0 and join < len(main) and end <= starts[join] + .001
        streams.append([3 if aux else 1 if blocking else 2, 0 if launch >= 0 else -1,
                        launch, join if blocking else -1, turns])
    rows = [r for *_, turns in streams for r in turns]
    if any(r["out"] < 1 or r["in"] < 1 or r["in"] + r["out"] > 1048576 or
           r["api_time"] < 0 or len(r["hash_ids"]) not in (r["in"] // 64, (r["in"]+63)//64) for r in rows):
        return None
    tree, ids = compact([r["hash_ids"][:r["in"]//64] for r in rows])
    epoch = min(r["t"] for r in rows)
    labels = iter(ids)
    jobs = []
    for stream, (kind, par, launch, join, turns) in enumerate(streams):
        seq = []
        for pos, r in enumerate(turns):
            deps = [turns[pos - 1]] if pos else [main[launch]] if par >= 0 else []
            if stream == 0:
                deps += [child[-1] for k, _, _, j, child in streams if k == 1 and j == pos]
            ready = max((d["t"] + d["api_time"] for d in deps), default=epoch)
            seq.append([max(0, round((r["t"] - ready) * 1000)), r["in"], r["out"],
                        next(labels), round((r["t"] - epoch) * 1000)])
        jobs.append([kind, par, launch, join, seq])
    return [tree, jobs]


def signature(turns):
    return tuple((r[1], r[2]) for r in turns)


def compile_pack(sources, folder, output):
    seen_ids, mains, children = set(), set(), set()
    result, stats = [], []
    for source in sources:
        path = folder / (source["repo"].split("/")[-1] + ".jsonl")
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != source["sha256"]:
                raise ValueError("source checksum mismatch")
            src.seek(0)
            info = Counter()
            for line in src:
                doc = json.loads(line)
                data = convert(doc)
                if data is None:
                    info["out_of_scope"] += 1
                    continue
                streams = data[1]
                main = signature(streams[0][-1])
                shapes = [signature(turns) for kind, *_, turns in streams if kind in (1, 2)]
                if (doc["id"] in seen_ids or main in mains or len(set(shapes)) != len(shapes)
                        or children.intersection(shapes)):
                    info["duplicate_or_overlap"] += 1
                    continue
                seen_ids.add(doc["id"])
                mains.add(main)
                children.update(shapes)
                result.append(data)
                info.update(sessions=1, groups=len(shapes), calls=sum(len(x[-1]) for x in streams))
            stats.append(dict(info))
            print(source["repo"], dict(info), flush=True)
    raw = json.dumps(result, separators=(",", ":")).encode()
    encoded = bytearray(gzip.compress(raw, compresslevel=9, mtime=0))
    encoded[9] = 255
    with output.open("xb") as fh:
        fh.write(encoded)
    return stats
