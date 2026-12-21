"""Rebuild a scale score from bundled jobs, recorded clocks and stream receipts."""
from collections import Counter, defaultdict
from types import SimpleNamespace
import math

from . import capacity
from . import fidelity
from . import profiles
from . import scale
from .sessions import PACKS, Session, TOPOLOGIES
from .validation import check_overlap, measurement, number, settings
from .workload import VERSION, require


def protocol(data):
    require(data["source"] in ("long", "window", *PACKS),
            "compare expects bundled scale workloads, not external files")
    fields = ("source", "sha256", "seed", "clients", "connections", "seconds", "rate",
              "window", "edition", "session", "long_context", "context_limit", "all_sessions",
              "topology", "coding_only", "whole_only", "min_inflight_children", "child_model",
              "warmup_turns", "mid_session", "max_lag_ms", "continuous_usage", "timeout_s", "slo")
    values = {k: data[k] for k in fields}
    values.update(fidelity.identity(data))
    require(data["version"] == VERSION and data["topology"] in (None, *TOPOLOGIES)
            and all(type(data[k]) is int for k in ("seed", "clients", "connections", "seconds",
                                                   "warmup_turns", "long_context"))
            and all(type(data[k]) is bool for k in ("all_sessions", "mid_session", "child_model",
                                                    "coding_only", "whole_only", "continuous_usage"))
            and all(data[k] is None or type(data[k]) is int for k in ("window", "session"))
            and number(data["rate"]), "invalid scale settings")
    settings({"max_context": 1}, data["context_limit"], data["timeout_s"], data["max_lag_ms"])
    return values


def first_cut(args, source, lane, warm):
    """Reconstruct starts wherever pre-measurement work has a unique order."""
    _, job = source[lane % len(source)]
    past, primers = scale.offset_plan(job, lane, args.seed, args.mid_session)
    for task in primers:
        warm.update(prime=1, input_tokens=job.turn(task)[1], output_tokens=1)
        if (lane, *task) in getattr(args, "usage_only_primers", ()):
            warm["usage_only_primers"] += 1
    waves = getattr(args, "warmup_releases", None)
    if waves is not None:
        require(isinstance(waves, list) and len(waves) == args.clients and isinstance(waves[lane], list),
                "inconsistent scale warmup evidence")
        waves = waves[lane]
    play = sent = step = 0
    active = set()
    while sent < args.warmup_turns or active:
        if sent < args.warmup_turns:
            ready = {t for t in job.order if t not in past and t not in active
                     and all(p in past for p in job.deps[t])}
            sent += len(ready)
            active.update(ready)
        if waves is None:
            require(len(active) == 1,
                    "compare expects warmup evidence. Rerun branching warmup with this runner")
            done = active.copy()
        else:
            require(step < len(waves) and isinstance(waves[step], list)
                    and all(isinstance(t, list) and len(t) == 2 and all(type(i) is int for i in t)
                            for t in waves[step]), "inconsistent scale warmup wave")
            done = {tuple(t) for t in waves[step]}
            require(done and done <= active and len(done) == len(waves[step]),
                    "inconsistent scale warmup release")
        step += 1
        for task in done:
            _, demand, budget, _ = job.turn(task)
            warm.update(warm=1, input_tokens=demand, output_tokens=budget)
        past.update(done)
        active -= done
        if len(past) == len(job.order):
            play += 1
            _, job = source[(lane+play*args.clients) % len(source)]
            past = set()
    require(waves is None or len(waves) == step, "inconsistent scale warmup length")
    return play, past


def audit_lane(args, lane, plays, source, warm):
    play, past = first_cut(args, source, lane, warm)
    start = 0
    completed = overdue = 0
    stop = args.seconds or math.inf
    while start < stop:
        cycle, member = divmod(lane + play * args.clients, len(source))
        work, job = source[member]
        rows = plays.pop(play, {})
        finished = {}
        initial = play == 0 or start == 0
        for task in job.order:
            if task in past:
                continue
            deps = [p for p in job.deps[task] if p not in past]
            if any(p not in finished for p in deps):
                continue
            delay, demand, budget, prefix = job.turn(task)
            origin = max((finished[p] for p in deps), default=start)
            skip_gap = initial and not deps and (args.mid_session or args.warmup_turns)
            due = origin + (0 if skip_gap else delay / (1000 * args.rate))
            row = rows.pop(task, None)
            if row is None:
                if (stop - due) * 1000 > args.max_lag_ms + 1e-6:
                    overdue += 1
                continue
            kind = job.streams[task[0]][0] if isinstance(job, Session) else 0
            expected = dict(job=member, kind=kind, namespace=[work.index, cycle],
                            input_tokens=demand, output_budget=budget, prefix=prefix,
                            expected_calls=len(job.order), continuation=getattr(job, "continuation", False))
            require(all(row[k] == v and type(row[k]) is type(v) for k, v in expected.items()),
                    "inconsistent scale workload")
            measurement(work.window, row, args.timeout_s)
            require(row["sent"] < stop and abs(row["due"] - due) <= 1e-6,
                    "inconsistent scale dispatch clock")
            count = row["interval_tokens"]
            require(count is None or type(count) is int and 0 <= count <= budget
                    and row["status"] == "ok" and (row["end"] >= stop or count == budget),
                    "inconsistent scale token count")
            if row["status"] == "ok":
                finished[task] = row["end"]
        require(not rows, "inconsistent scale dependencies")
        if len(finished) + len(past) != len(job.order):
            break
        start = max(finished.values())
        completed += int(start <= stop)
        play += 1
        past = set()
        if not args.seconds and (not args.all_sessions or lane + play * args.clients >= len(source)):
            break
    require(not plays, "inconsistent scale plays")
    return completed, overdue


def audit(data, params, distribution):
    args = SimpleNamespace(**params, input=None, timeout=params["timeout_s"],
                           spec_profile=params.get("features", {}).get("spec"))
    # No live client, user path or network access during comparison.
    _, source, digest = scale.prepare(args, lambda *_: SimpleNamespace())
    require(digest == data["sha256"] and data["eligible_jobs"] == len(source)
            and data["continuation_jobs"] == sum(getattr(g, "continuation", False) for _, g in source),
            "inconsistent scale selection or release")
    args.warmup_releases = data.get("warmup_releases")
    receipts = data.get("usage_only_primers", [])
    require(isinstance(receipts, list) and all(isinstance(ref, list) and len(ref) == 3
            and all(type(i) is int and i >= 0 for i in ref) for ref in receipts),
            "inconsistent scale primer evidence")
    args.usage_only_primers = set(map(tuple, receipts))
    require(not receipts or (args.mid_session and params.get("features", {}).get("chat")
            and len(args.usage_only_primers) == len(receipts)), "inconsistent scale primer evidence")
    rows, saved = data["turns"], data["summary"]
    lanes = defaultdict(lambda: defaultdict(dict))
    errors, warm = Counter(), Counter()
    late = 0
    for row in rows:
        require(all(type(row[k]) is int and row[k] >= 0 for k in ("lane", "play", "episode", "turn"))
                and row["lane"] < args.clients, "invalid scale lane")
        tasks = lanes[row["lane"]][row["play"]]
        task = row["episode"], row["turn"]
        require(task not in tasks, "inconsistent scale duplicate request")
        tasks[task] = row
        if row["status"] != "ok":
            errors[row["status"]] += 1
        late += int((row["sent"] - row["due"]) * 1000 > args.max_lag_ms)
    completed = overdue = 0
    for lane in range(args.clients):
        n, missing = audit_lane(args, lane, lanes[lane], source, warm)
        completed += n
        overdue += missing
    require(warm["usage_only_primers"] == len(receipts), "inconsistent scale primer addresses")
    # The pool counters include warmup. They are diagnostics, never evidence
    # that a scheduled request ran.
    peak, opened, reused, missed = (saved[k] for k in
        ("peak_inflight", "connections_opened", "connections_reused", "missed"))
    require(all(type(x) is int and x >= 0 for x in (peak, opened, reused, missed))
            and peak <= args.connections and opened + reused <= len(rows) + warm["warm"] + warm["prime"]
            and (errors or opened + reused == len(rows) + warm["warm"] + warm["prime"]),
            "inconsistent scale pool counters")
    check_overlap(rows, peak)
    require(not overdue or missed or errors or saved["missing_clients"],
            "inconsistent scale workload: missing dispatch at cutoff")
    driver = SimpleNamespace(args=args, rows=rows, late=late, errors=errors, missed=missed,
                             warm=warm, peak=peak, pool=SimpleNamespace(opened=opened, reuses=reused))
    result = scale.summarize(driver, completed, source, distribution)
    fidelity.recheck(data, result)
    capacity.recheck(data, result, None)
    require(saved == result, "inconsistent scale result")
    result["tpot_comparison_eligible"] = result["performance"].get("interactivity_eligible", False)
    return result


def compare(docs, distribution):
    left, right = map(protocol, docs)
    require(left == right, "different scale settings")
    a, b = [audit(doc, left, distribution) for doc in docs]
    result = profiles.comparison(a, b, by_rate=not left["seconds"])
    delta = {}
    if result["valid"]:
        for name, key, quantile in (("ttft_p90", "ttft_ms", "p90"), ("ttft_p99", "ttft_ms", "p99"),
                                     ("throughput", "interval_output_tokens_per_second", None)):
            x, y = (s[key].get(quantile) if quantile else s[key] for s in (a, b))
            delta[name] = round(100 * (y / x - 1), 4) if x and y is not None else None
    return dict(settings=left, goodput=capacity.compare(a, b), right_vs_left_percent=delta, **result)
