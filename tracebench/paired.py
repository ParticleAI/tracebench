"""Paired whole-leg comparisons, workload diagnostics and practical regression limits."""
import json
import math

from . import console
from . import experiment
from . import insights
from . import trials
from .workload import require

METRICS = ("ttft_p90", "ttft_p99", "tpot_p90", "throughput", "goodput")


def thresholds(values):
    limits = {}
    for spec in values:
        key, sep, raw = spec.partition("=")
        require(sep and key in METRICS and key not in limits,
                "threshold expects a unique metric=percent. Choose " + ", ".join(METRICS))
        try:
            number = float(raw)
        except ValueError:
            raise ValueError("threshold must be a percentage") from None
        require(math.isfinite(number) and number >= 0, "threshold must be finite and nonnegative")
        limits[key] = number
    return limits


def values(summary):
    perf = summary.get("performance", {})
    return dict(ttft_p90=summary.get("ttft_ms", {}).get("p90"),
                ttft_p99=summary.get("ttft_ms", {}).get("p99"),
                tpot_p90=perf.get("decode_tpot_ms", {}).get("p90") if perf.get("interactivity_eligible") else None,
                throughput=summary.get("interval_output_tokens_per_second", summary.get("output_tokens_per_second")),
                goodput=perf.get("goodput", {}).get("output_tokens_per_second"))


def percent(a, b):
    return round(100 * (b/a - 1), 6) if a and b is not None else None


def leg(paths, compare, report):
    a, b = [json.loads(p.read_bytes()) for p in paths]
    if a.get("mode") == "recorded":
        require(b.get("mode") == "recorded", "paired runs must use the same mode")
        reports = [report([p]) for p in paths]
        require(a["window"] == b["window"] and a["sha256"] == b["sha256"]
                and reports[0]["settings"] == reports[1]["settings"], "paired recorded settings differ")
        valid = all(r["valid"] for r in reports)
        result = dict(valid=valid, left=a["summary"], right=b["summary"],
                      settings=dict(reports[0]["settings"], window=a["window"], edition=a["edition"]))
    else:
        result = compare(paths)
    ids = [doc.get("metadata", {}).get("runner_sha256") for doc in (a, b)]
    result["runner_match"] = ids[0] == ids[1] if all(ids) else None
    x, y = values(result["left"]), values(result["right"])
    diffs = {k: percent(x[k], y[k]) if result["valid"] else None for k in METRICS}
    result["right_vs_left_percent"] = diffs
    result["workload_mix"] = insights.mix_delta(*(insights.mix(insights.records(d)) for d in (a, b)))
    result["diagnostics"] = dict(left=console.explain(a), right=console.explain(b))
    if "responses" in a.get("features", {}):
        result["responses"] = dict(left=insights.responses_breakdown(a), right=insights.responses_breakdown(b))
    return result, a["mode"], dict(left=x, right=y)


def evaluate(pairs, limits, mix_limit=None):
    valid = all(p["valid"] for p in pairs)
    metrics = {}
    drift = any(not p["workload_mix"]["tv"] or any(v > mix_limit for v in p["workload_mix"]["tv"].values())
                for p in pairs) if mix_limit is not None else False
    insufficient = regression = False
    for key in METRICS:
        vals = [p["right_vs_left_percent"][key] for p in pairs]
        measured = valid and all(v is not None for v in vals)
        item = trials.intervals(vals) if measured else dict(values=vals, mean=None, ci95=None, n=0)
        if key in limits:
            item["max_regression_percent"] = limits[key]
            if not measured:
                item["gate"] = "inconclusive"
                insufficient = True
            else:
                worse = item["mean"] * (-1 if key in ("throughput", "goodput") else 1)
                breach = worse > limits[key] and not math.isclose(worse, limits[key], abs_tol=1e-9)
                item["gate"] = "regression" if breach else "pass"
                regression |= item["gate"] == "regression"
        metrics[key] = item
    verdict = ("invalid" if not valid else "inconclusive" if drift else "regression" if regression
               else "inconclusive" if insufficient else "pass" if limits else "descriptive")
    return dict(valid=valid, verdict=verdict, metrics=metrics, mix_limit=mix_limit, mix_exceeded=drift,
                pairs=len(pairs), bootstrap_unit="paired run", draws=5000 if len(pairs) >= 3 else 0)


def table(data):
    info = data["paired"]
    lines = [f"TraceBench  ·  {info['pairs']} pair(s)  ·  {info['verdict'].upper()}",
             f"{'Metric':<17}{'B vs A':>11}    {'95% CI (%)':<24}Gate"]
    for key, item in info["metrics"].items():
        ci, mean = item["ci95"], item["mean"]
        interval = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "—"
        change = f"{mean:+.2f}%" if mean is not None else "—"
        lines.append(f"{key:<17}{change:>11}    {interval:<24}{item.get('gate', '—')}")
    lines.append("Positive latency is slower. Positive throughput is faster.")
    if info["mix_exceeded"]:
        lines.append("! Workload mix exceeds the configured limit or has no comparable requests.")
    if info["pairs"] < 3:
        lines.append("95% intervals need at least three independent pairs.")
    for n, pair in enumerate(data.get("legs", [data]), 1):
        if pair.get("runner_match") is False:
            lines.append("! Runner fingerprints differ. Confirm compatibility.")
        deltas = pair["right_vs_left_percent"]
        text = "   ".join(f"{k} {v:+.2f}%" for k, v in deltas.items() if v is not None)
        lines.append(f"Pair {n}  {text or 'no exact change'}")
        for name in ("ttft_p90", "ttft_p99", "throughput"):
            a, b = (pair["measurements"][side][name] for side in ("left", "right"))
            lines.append(f"  {name:<24} {console.number(a)} → {console.number(b)}")
        if "interval_throughput" in pair:
            lines.append(f"  Interval throughput  {pair['interval_throughput']}")
        m = pair["workload_mix"]
        lines.append(f"  Measured requests  {m['left']['requests']} → {m['right']['requests']}")
        for key in ("input_tokens", "output_tokens", "other_inflight", "other_prefills"):
            x, y = (m[side][key]["mean"] for side in ("left", "right"))
            lines.append(f"  Mean {key:<19} {console.number(x)} → {console.number(y)}")
        lines.append(f"  Cache received Δ pp  {console.number(m.get('cached_tokens_pp'))}    "
                     f"reuse opportunity Δ pp  {console.number(m.get('reusable_tokens_pp'))}")
        if "responses" in pair:
            for side, data in pair["responses"].items():
                if data:
                    lines.append(f"  {side} WS  {data['continuation_rate']:.1%} continued   "
                                 f"{data['socket_reuse_rate']:.1%} reused   {data['reset_reasons']}")
        lines.extend("  ! " + x for x in m["warnings"])
        for side, notes in pair["diagnostics"].items():
            lines.extend(f"  ! {side}  {text}" for text in notes)
    return "\n".join(lines)


def expand(paths):
    """Resolve only deterministic sibling paths and check the original byte receipts."""
    if len(paths) != 1:
        return paths
    path = paths[0]
    doc = json.loads(path.read_bytes())
    if doc.get("mode") != "trials":
        return paths
    receipts = doc["trial_sha256"]
    require(2 <= len(receipts) <= 100, "paired invalid trial count")
    legs = experiment.trial_paths(path, len(receipts))
    for i, (leg, checksum) in enumerate(zip(legs, receipts)):
        require(not leg.is_symlink() and leg.is_file(), "paired missing trial leg beside summary")
        raw = leg.read_bytes()
        require(experiment.digest(raw) == checksum and json.loads(raw)["trial_index"] == i,
                "paired trial digest or index mismatch")
    return legs


def command(args, compare, report):
    if args.results:
        require(len(args.results) == 2 and not args.baseline and not args.candidate,
                "compare expects two files or --baseline and --candidate lists")
        left, right = args.results[:1], args.results[1:]
    else:
        left, right = args.baseline, args.candidate
        require(left and right and 1 <= len(left) == len(right) <= 100,
                "paired lists must have the same nonzero length, at most 100")
    left, right = expand(left), expand(right)
    require(len(left) == len(right), "paired trial counts differ")
    if args.max_mix_tv is not None:
        require(0 <= args.max_mix_tv <= 1, "paired --max-mix-tv must be in [0,1]")
    limits = thresholds(args.threshold)
    legs = []
    seen = set()
    signature = None
    for first, second in zip(left, right, strict=True):
        if len(left) > 1:
            for path in (first, second):
                fingerprint = experiment.digest(path.read_bytes())
                require(fingerprint not in seen, "paired runs must be distinct, avoid duplicated evidence")
                seen.add(fingerprint)
        pair, mode, measurements = leg([first, second], compare, report)
        config = dict(pair["settings"])
        config.pop("trial_index", None)
        require(signature is None or signature == (mode, config), "paired settings differ between pairs")
        signature = mode, config
        if len(left) > 1:
            pair.pop("left")
            pair.pop("right")
        pair["measurements"] = measurements
        legs.append(pair)
    info = evaluate(legs, limits, args.max_mix_tv)
    doc = legs[0] if len(legs) == 1 else dict(mode="paired", valid=info["valid"], legs=legs)
    doc["paired"] = info
    if args.out:
        experiment.write(args.out, doc)
    console.show(args, doc, lambda: table(doc))
    return {"invalid": 1, "regression": 3, "inconclusive": 4}.get(info["verdict"], 0)
