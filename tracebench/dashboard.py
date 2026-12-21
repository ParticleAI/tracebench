"""Build a private, offline interactive report. Display fields are explicitly selected."""
import json
import math
from collections import Counter
from .workload import ROOT, WINDOWS, require
from .editions import select


def numeric(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def percentiles(values):
    a = sorted(x for x in values if numeric(x) is not None)
    return [a[math.ceil(q*len(a))-1] if a else None for q in (.5, .9, .95, .99, 1)]


def window_card(index, edition):
    win, entry = select(index, edition)
    sizes, rows = [], []
    longest = 0
    for i, (at, turns) in enumerate(win.episodes):
        longest = max(longest, len(turns))
        for j, (gap, demand, budget, node) in enumerate(turns):
            sizes.append(demand)
            rows.append([i, j, j+1, demand, budget, gap, 0, 1])
    return dict(mode="corpus", label=f"Window {index:02d}", valid=True,
                count=entry["requests"], lanes=len(win.episodes), rows=rows,
                inputs=sum(sizes), outputs=entry["output_tokens"], extra=[],
                stats=[percentiles(sizes), percentiles(x[4] for x in rows),
                       percentiles(x[5] for x in rows if x[1] > 0)], series=[])


def cards(doc, order):
    mode = doc.get("mode")
    require(mode in ("run", "recorded", "profile", "parallel", "scale", "sweep", "trials"), "unknown result")
    if mode == "parallel":
        for x in doc["results"]:
            yield from cards(dict(x, mode="run"), f"{order} / case {int(x['case'])}")
        return
    if mode == "sweep":
        summary = doc["summary"]
        frontier = {x["level"] for x in summary.get("pareto", [])}
        points = []
        for x in doc["points"]:
            item = x["summary"]
            perf = item.get("performance", {})
            rate = item.get("output_tokens_per_second", item.get("interval_output_tokens_per_second"))
            latency = perf.get("decode_tpot_ms", {}).get("p90") if perf.get("interactivity_eligible") else None
            if "metrics" in item:
                rate = item["metrics"].get("output_tokens_per_second", {}).get("mean")
                latency = item["metrics"].get("decode_tpot_ms_p90", {}).get("mean")
            if item.get("valid") and numeric(rate) is not None and numeric(latency) is not None:
                points.append([numeric(x["level"]), rate, latency, x["level"] in frontier])
        if points:
            extras = [["Pareto levels", len(frontier)], ["Excluded levels", summary.get("omitted_points", 0)],
                      ["Highest qualified level", summary.get("highest_qualified_level")]]
            yield dict(label=f"Sweep {order}", mode="frontier", valid=summary["valid"] is True,
                       count=len(doc["points"]), lanes=len(points), rate=max(p[1] for p in points),
                       stats=[[None]*5]*3, extra=[[k,numeric(v)] for k,v in extras],
                       rows=[], series=[], curve=points)
        for x in doc["points"]:
            yield from cards(dict(mode="trials" if "metrics" in x["summary"] else "run",
                                  summary=x["summary"]), f"{order} / level {int(x['level'])}")
        return
    s = doc["summary"]
    extra, pts = [], []
    ws = doc.get("responses", {})
    for title, value in (("WS continuations", ws.get("continuations")),
                         ("WS full inputs", ws.get("full_inputs")),
                         ("WS socket reuses", ws.get("socket_reuses")),
                         ("WS create bytes", ws.get("create_bytes")),
                         ("WS tokenizer bytes", ws.get("tokenizer_bytes")),
                         ("WS sizing ms", ws.get("tokenizer_ms")),
                         ("WS handshake p90 ms", ws.get("connect_ms", {}).get("p90")),
                         ("WS prefix resets", ws.get("reset_reasons", {}).get("prefix_break")),
                         ("WS budget resets", ws.get("reset_reasons", {}).get("insufficient_budget")),
                         ("WS tool resets", ws.get("reset_reasons", {}).get("tool_output"))):
        if numeric(value) is not None:
            extra.append([title, numeric(value)])
    if mode == "trials":
        for key, value in s["metrics"].items():
            require(key.replace("_", "").isalnum() and len(key) <= 64, "invalid metric name")
            extra.append([key, numeric(value["mean"]), *map(numeric, value["ci95"] or [])])
    perf = s.get("performance", {})
    good = perf.get("goodput", {})
    for label, v in [
        ("SLO output tok/s", good.get("output_tokens_per_second")),
        ("SLO requests/s", good.get("requests", {}).get("goodput_per_second")),
        ("SLO episodes/s", good.get("episodes", {}).get("goodput_per_second")),
        ("SLO episodes/GPU hour", good.get("episodes_per_gpu_hour")),
        ("Unknown requests", good.get("requests", {}).get("unknown")),
        ("Effective TTFT p95 ms", perf.get("effective_ttft_ms", {}).get("p95")),
        ("Effective latency p95 ms", perf.get("effective_latency_ms", {}).get("p95")),
        ("Decode p90 ms/token", perf.get("decode_tpot_ms", {}).get("p90")),
        ("Active prefill input/s", perf.get("input_demand", {}).get("active_tps")),
        ("Effective prefill input/s", perf.get("input_demand", {}).get("effective_tps")),
        ("Active decode tok/s", perf.get("visible_decode", {}).get("active_tps")),
        ("Effective decode tok/s", perf.get("visible_decode", {}).get("effective_tps")),
        ("Connect p95 ms", perf.get("connect_ms", {}).get("p95")),
        ("Upload p95 ms", perf.get("send_ms", {}).get("p95")),
        ("Headers wait p95 ms", perf.get("response_wait_ms", {}).get("p95")),
        ("Client CPU cores", perf.get("client_cpu_cores")),
        ("Client warnings", len(perf.get("warnings", [])) if perf else None),
    ]:
        if numeric(v) is not None:
            extra.append([label, v])
    cache = doc.get("cache", {})
    for title, v in [("Completed input reuse %", cache.get("opportunity")),
                     ("Receipt coverage %", cache.get("receipt_fraction")),
                     ("Comparable reuse %", cache.get("receipt_opportunity")),
                     ("Observed cached %", cache.get("observed_fraction"))]:
        if numeric(v) is not None:
            extra.append([title, round(100*v, 3)])
    for title, v in [("Active output tokens/s", s.get("active_output_tokens_per_second")),
                     ("Measured GPU cost USD", doc.get("cost", {}).get("total_usd")),
                     ("USD / million output", doc.get("cost", {}).get("usd_per_million_output_tokens")),
                     ("GPU energy J", doc.get("gpu", {}).get("sampled_joules")),
                     ("Peak device memory MiB", doc.get("gpu", {}).get("peak_vram_mib")),
                     ("Client lag p95 ms", s.get("dispatch_lag_ms", {}).get("p95")),
                     ("Pool reuses", s.get("connections_reused")), ("Child calls", s.get("child_requests")),
                     ("Rate lower bound", s.get("interval_output_tps_lower")),
                     ("Rate upper bound", s.get("interval_output_tps_upper"))]:
        if numeric(v) is not None:
            extra.append([title, v])
    win = None
    if mode in ("profile", "recorded") and doc.get("window") in WINDOWS:
        win, _ = select(doc["window"], doc.get("edition", "full"))
    for r in doc.get("turns", []):
        ep, t = r["episode"], r["turn"]
        n, b = r.get("input_tokens"), r.get("output_budget")
        if win and ep < len(win.episodes):
            _, n, b, _ = win.episodes[ep][1][t]
        pts.append([numeric(v) for v in (r.get("lane", ep), r["sent"], r["end"], n, b,
                                          r.get("ttft_ms"), r.get("kind", 0), int(r["status"] == "ok"))])
    series = []
    if doc.get("timeslices"):
        for key in ("starts", "input_tokens", "observed_output_tokens", "observed_good_tokens",
                    "late", "request_work_s", "prefill_work_s", "decode_work_s"):
            if any(key in r for r in doc["timeslices"]):
                pairs = [[numeric(r["second"]), numeric(r.get(key, 0))] for r in doc["timeslices"]]
                series.append([key + " / bin", pairs])
    if perf.get("cpu_samples"):
        series.append(["client CPU cores", [[numeric(x),numeric(y)] for x,y in perf["cpu_samples"]]])
    for section, keys in (("telemetry", ["queue", "running", "kv_fraction"]),
                          ("gpu", ["utilization_pct", "watts", "vram_mib"])):
        for key in keys:
            pairs = [[numeric(x.get("seconds")), numeric(x.get(key))]
                     for x in doc.get(section, {}).get("series", []) if numeric(x.get(key)) is not None]
            if pairs:
                series.append([key, pairs])
    stats = [[numeric(s.get(k, {}).get(p)) for p in ("p50","p90","p95","p99","p100")]
             for k in ("ttft_ms", "tpot_ms", "request_ms")]
    rate = s.get("interval_output_tokens_per_second", s.get("output_tokens_per_second"))
    if mode == "trials":
        rate = s["metrics"].get("output_tokens_per_second", {}).get("mean")
    yield dict(label=f"Run {order}", mode=mode, valid=s.get("valid") is True,
               count=numeric(s.get("attempted", s.get("runs", len(pts)))),
               lanes=numeric(doc.get("clients", s.get("episodes"))), rate=numeric(rate),
               rows=pts, stats=stats, extra=extra, series=series)


def render(args):
    if args.files:
        items = [card for i, p in enumerate(args.files, 1)
                 for card in cards(json.loads(p.read_bytes()), i)]
    else:
        items = [window_card(n, args.edition) for n in WINDOWS]
    require(items, "no results")
    data = json.dumps(items, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    view = (ROOT / "assets" / "dashboard.html").read_text(encoding="utf-8")
    with args.out.open("x", encoding="utf-8") as f:
        f.write(view.replace("/*RECORDS*/[]", data))
    print(f"Wrote {len(items)} views")
    return 0
