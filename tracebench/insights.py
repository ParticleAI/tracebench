"""Map saved turns back to their original inputs, dependency edges and time intervals."""
from bisect import bisect_right
from collections import Counter, defaultdict
import heapq
import json
import math
from types import SimpleNamespace

from . import capacity
from . import console
from . import rebalance
from . import experiment
from . import fidelity
from . import mixed
from . import parallel
from . import scale
from . import scale_audit
from .validation import measurement, number
from .workload import VERSION, require


def layout(doc, case=None):
    """Return a case and its native graph. Store no raw prompt or endpoint information."""
    mode = doc["mode"]
    require(doc.get("version") == VERSION, "analysis requires matching runner data")
    require(mode in ("recorded", "profile", "scale", "parallel"),
            "analysis needs a single run, profile, scale leg or parallel case")
    run = doc
    plan = source = win = None
    require(mode == "parallel" or case is None, "analysis --case applies only to parallel results")
    if mode == "parallel":
        choices = doc["results"]
        if case is None and len(choices) == 1:
            case = choices[0]["case"]
        require(case in parallel.CASES and doc["sha256"] == parallel.GRAPH_SHA,
                "analysis requires --case for a multi-case artifact")
        run = next((r for r in choices if r["case"] == case), None)
        require(run, "analysis case missing from result")
        win = parallel.graph(case)[0]
    elif mode == "scale":
        params = scale_audit.protocol(doc)
        args = SimpleNamespace(**params, input=None, timeout=params["timeout_s"],
                               spec_profile=params.get("features", {}).get("spec"))
        _, source, digest = scale.prepare(args, lambda *_: SimpleNamespace())
        require(doc["sha256"] == digest, "analysis requires the original bundled workload")
    else:
        win, entry = rebalance.saved(doc, doc["edition"])
        require(doc["sha256"] == entry["sha256"], "analysis window digest mismatch")
        if "mixed" in doc:
            plan = mixed.Plan(win, doc["edition"], doc["context_limit"], doc["clients"], doc["mixed"]["every"])
    return run, win, plan, source


def fork_deps(win, ep, t):
    if ep == 0:
        return [] if not t else [(k, len(branch)-1) for k, (_, branch) in enumerate(win.episodes) if k]
    return [(ep, t-1)] if t else [(0, 0)]


def records(doc, case=None):
    run, win, plan, source = layout(doc, case)
    mode = doc["mode"]
    data, mapping = [], {}
    start = doc.get("warmup_s", 0)
    stop = start + (doc.get("seconds") or doc.get("duration_s") or math.inf)
    for i, row in enumerate(run["turns"]):
        ep, turn = row["episode"], row["turn"]
        cycle = row.get("cycle", 0)
        lane = row.get("lane", ep)
        use = win
        parent = group = None
        kind = 0
        if mode == "scale":
            work, job = source[row["job"]]
            use = work.window
            cycle = row["namespace"][1]
            key = (lane, row["play"])
            parent = job.parents[ep]
            group = f"load/{doc['seed']}/{lane}/{row['play']}/{work.index}"
            prev = job.deps[ep, turn]
            kind = row["kind"]
            ref = (doc["source"], work.index, doc["edition"])
        elif mode == "parallel":
            key = (0,)
            prev = fork_deps(win, ep, turn)
            kind = int(ep > 0)
            ref = ("parallel", run["case"], "full")
            measurement(win, row, doc["timeout_s"])
        elif plan and ep in plan.graphs:
            key = (lane, row["play"])
            use, _, addresses = plan.graphs[ep]
            ref = ("parallel", plan.cases[ep], "full")
            ep, turn = addresses[turn]
            kind = int(ep > 0)
            prev = fork_deps(use, ep, turn)
        else:
            key = (lane, cycle, ep)
            ref = ("window", win.number, doc["edition"])
            prev = [(ep, turn-1)] if turn else []
        _, n, b, node = use.episodes[ep][1][turn]
        require((key, ep, turn) not in mapping, "analysis duplicate request")
        mapping[key, ep, turn] = i
        ok = row["status"] == "ok"
        sent, end = row["sent"], row["end"]
        cached = row.get("cached_tokens")
        fields = dict(row=i, lane=lane, episode=ep, turn=turn, cycle=cycle, input_tokens=n, output_tokens=b,
                      kind=("main", "child", "background", "sidecar")[kind], cached_tokens=cached,
                      sent=sent, end=end, ttft_ms=row["ttft_ms"], tpot_ms=row["tpot_ms"],
                      first_content_or_tool_ms=(row.get("client_timing") or {}).get("first_content_or_tool_ms"),
                      latency_ms=(end-row["due"])*1000, lag_ms=(sent-row["due"])*1000)
        data.append(dict(fields=fields, ref=ref, win=use, key=key, prev=prev, group=group, parent=parent,
                         node=node, ok=ok, row=row, measured=ok and sent >= start and end < stop))
    for item in data:
        item["deps"] = [mapping.get((item["key"], ep, t)) for ep, t in item.pop("prev")]
        for dep in item["deps"]:
            if dep is not None:
                prior = data[dep]
                require(prior["ok"] and prior["fields"]["end"] <= item["fields"]["sent"] + 1e-6,
                        "analysis invalid dependency clock")
    enrich(data, run.get("telemetry", {}).get("series", []), start, doc.get("features", {}).get("chat"))
    return data


def enrich(data, series, start, chat):
    """Concurrent work strictly before dispatch, plus the most recent preceding scrape."""
    inflight, prefill, completed = [], [], []
    queue = sorted((s["seconds"], s["queue"]) for s in series
                   if number(s.get("seconds")) and number(s.get("queue")))
    times = [p[0] for p in queue]
    lengths = {}
    ready = defaultdict(set)
    for item in sorted(data, key=lambda x: x["fields"]["sent"]):
        f = item["fields"]
        sent = f["sent"]
        for heap in (inflight, prefill):
            while heap and heap[0][0] <= sent:
                heapq.heappop(heap)
        f.update(other_inflight=len(inflight), other_prefills=len(prefill))
        heapq.heappush(inflight, (f["end"], f["row"]))
        if item["ok"]:
            heapq.heappush(prefill, (sent + f["ttft_ms"]/1000, f["row"]))
        k = bisect_right(times, sent-start) - 1
        f["queue_at_scrape"] = queue[k][1] if k >= 0 else None
        f["scrape_age_ms"] = round(1000*(sent-start-times[k]), 4) if k >= 0 else None
        f["reusable_tokens"] = None
        if chat or not item["ok"]:
            continue
        w = item["win"]
        scope = (w.number, f["cycle"])
        if w.number not in lengths:
            lens = []
            for parent, size in w.nodes:
                lens.append((0 if parent < 0 else lens[parent])+size)
            lengths[w.number] = lens
        while completed and completed[0][0] <= sent:
            _, j = heapq.heappop(completed)
            prior = data[j]
            known = ready[prior["win"].number, prior["fields"]["cycle"]]
            node = prior["node"]
            while node >= 0 and node not in known:
                known.add(node)
                node = prior["win"].nodes[node][0]
        node = item["node"]
        while node >= 0 and node not in ready[scope]:
            node = w.nodes[node][0]
        f["reusable_tokens"] = lengths[w.number][node] if node >= 0 else 0
        heapq.heappush(completed, (f["end"], f["row"]))


def histogram(values, edges):
    return [sum(1 for x in values if lo <= x < hi) for lo, hi in zip([0, *edges], [*edges, math.inf])]


BINS = {"input_tokens": [4096, 16384, 65536, 131072, 262144, 524288],
        "output_tokens": [64, 256, 1024, 4096, 16384],
        "other_prefills": [1, 2, 4, 8, 16, 32],
        "other_inflight": [1, 2, 4, 8, 16, 32, 64, 128]}


def mix(items):
    rows = [i["fields"] for i in items if i["measured"]]
    doc = dict(requests=len(rows), roles=dict(Counter(r["kind"] for r in rows)))
    for field, edges in BINS.items():
        vals = [r[field] for r in rows]
        doc[field] = dict(capacity.quantiles(vals), bins=histogram(vals, edges), edges=edges,
                          mean=sum(vals)/len(vals) if vals else None)
    for field in ("cached_tokens", "reusable_tokens"):
        subset = [r for r in rows if r[field] is not None]
        total = sum(r["input_tokens"] for r in subset)
        doc[field] = dict(covered=len(subset), fraction=sum(r[field] for r in subset)/total if total else None)
    return doc


def mix_delta(a, b):
    """Differences in observed request populations. A warning isn't a causal test."""
    out = {"left": a, "right": b, "tv": {}, "warnings": []}
    if not a["requests"] or not b["requests"]:
        out["warnings"].append("no_comparable_requests")
        return out
    for key in [*BINS, "roles"]:
        if key == "roles":
            tags = ("main", "child", "background", "sidecar")
            x, y = ([d["roles"].get(name, 0) for name in tags] for d in (a, b))
        else:
            x, y = a[key]["bins"], b[key]["bins"]
        tv = .5*sum(abs(u/a["requests"]-v/b["requests"]) for u, v in zip(x, y))
        out["tv"][key] = round(tv, 6)
        if tv >= .1:
            out["warnings"].append(key + "_shift")
    for key in ("cached_tokens", "reusable_tokens"):
        x, y = a[key]["fraction"], b[key]["fraction"]
        out[key + "_pp"] = None if x is None or y is None else round(100*(y-x), 4)
        if x is not None and y is not None and abs(x-y) >= .05:
            out["warnings"].append(key + "_shift")
        if a[key]["covered"] / a["requests"] != b[key]["covered"] / b["requests"]:
            out["warnings"].append(key + "_coverage_differs")
    return out


def tails(data, metric, percentile, limit):
    require(number(percentile) and 0 < percentile <= 100 and 1 <= limit <= 10000,
            "analysis requires 0 < percentile <= 100 and limit 1..10000")
    field = metric + "_ms"
    rows = [x["fields"] for x in data if x["measured"] and x["fields"][field] is not None]
    if not rows:
        return dict(metric=metric, percentile=percentile, threshold_ms=None, n=0, count=0, groups={}, rows=[])
    rows.sort(key=lambda r: r[field])
    threshold = rows[math.ceil(len(rows)*percentile/100)-1][field]
    selected = [r for r in rows if r[field] >= threshold]
    groups = {}
    for key in ("kind", "input_tokens", "cached_tokens", "queue_at_scrape", "other_prefills"):
        def bucket(r):
            value = r[key]
            if value is None:
                return "unknown"
            if key == "kind":
                return value
            if key == "cached_tokens":
                return "zero" if not value else "positive"
            edges = BINS.get(key, [1, 4, 16, 64])
            return str(([0]+edges)[bisect_right(edges, value)]) + "+"
        total = Counter(map(bucket, rows))
        slow = Counter(map(bucket, selected))
        groups[key] = {k: dict(requests=total[k], tail=slow[k], tail_share=slow[k]/len(selected),
                              tail_rate=slow[k]/total[k]) for k in total}
    return dict(metric=metric, percentile=percentile, threshold_ms=threshold, n=len(rows),
                count=len(selected), groups=groups, rows=list(reversed(selected[-limit:])))


def responses_breakdown(run):
    records = [row for row in fidelity.measured(run, run.get("turns", [])) if row["status"] == "ok" and "ws_bytes" in (row.get("client_timing") or {})]
    if not records:
        return None
    resets = Counter()
    for r in records:
        t = r["client_timing"]
        if t.get("ws_reset"):
            reason = t.get("ws_reset_reason")
            resets[reason if reason in ("prefix_break", "tool_output", "insufficient_budget") else "unspecified"] += 1
    total = sum(r["client_timing"]["ws_bytes"] for r in records)
    sizing = sum(r["client_timing"]["ws_tokenizer_bytes"] for r in records)
    return dict(requests=len(records), reset_reasons=dict(resets), create_bytes=total, tokenizer_bytes=sizing,
                continuation_rate=sum(r["client_timing"]["ws_continued"] for r in records)/len(records),
                socket_reuse_rate=sum(r["client_timing"]["ws_reused"] for r in records)/len(records),
                connect_ms=capacity.quantiles(r["client_timing"]["connect_ms"] for r in records
                                              if not r["client_timing"]["ws_reused"]),
                sizing_ms=capacity.quantiles(r["client_timing"]["ws_tokenizer_ms"] for r in records
                                             if r["client_timing"]["ws_tokenizer_bytes"]))


def load(path, case, compare, report):
    doc = json.loads(path.read_bytes())
    mode = doc.get("mode")
    if mode == "recorded":
        report([path])
    elif mode in ("profile", "scale"):
        compare([path, path])
    elif mode == "parallel":
        layout(doc, case)
    else:
        raise ValueError("analysis requires one raw run, scale, profile or parallel result")
    return doc


def describe(doc, metric="ttft", percentile=99, limit=10, case=None):
    data = records(doc, case)
    run = layout(doc, case)[0] if doc["mode"] == "parallel" else doc
    return dict(mode="analysis", valid=run["summary"]["valid"], workload_mix=mix(data),
                tail=tails(data, metric, percentile, limit), responses=responses_breakdown(run),
                diagnostics=console.explain(run))


def table(doc):
    t = doc["tail"]
    lines = [f"Tail  ·  {t['metric']} p{t['percentile']:g}   {console.number(t['threshold_ms'])} ms   "
             f"{t['count']} of {t['n']} requests",
             "row    role         input    cached  prefill   queue    time ms"]
    for r in t["rows"]:
        lines.append(f"{r['row']:<7}{r['kind']:<12}{r['input_tokens']:>7} {console.number(r['cached_tokens']):>9} "
                     f"{r['other_prefills']:>7} {console.number(r['queue_at_scrape']):>7} "
                     f"{console.number(r[t['metric']+'_ms']):>10}")
    for key, entries in t["groups"].items():
        lines.append("  " + key + "   " + "   ".join(
            f"{bucket} {item['tail']}/{item['requests']}" for bucket, item in sorted(entries.items())
            if item["tail"]))
    if doc["responses"]:
        ws = doc["responses"]
        lines.append(f"Responses  {ws['continuation_rate']:.1%} continued   {ws['socket_reuse_rate']:.1%} reused   "
                     f"{ws['create_bytes']:,} create bytes   {ws['tokenizer_bytes']:,} tokenizer bytes")
        lines.append(f"Resets  {ws['reset_reasons']}")
    return "\n".join(lines + ["! " + x for x in doc["diagnostics"]])


def command(args, compare, report):
    raw = load(args.result, args.case, compare, report)
    doc = describe(raw, args.metric, args.percentile, args.limit, args.case)
    if args.out:
        experiment.write(args.out, doc)
    console.show(args, doc, lambda: table(doc))
    return int(not doc["valid"])
