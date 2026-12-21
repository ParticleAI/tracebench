"""Independent whole-run bootstrap, with interval-censored throughput kept separate."""
from . import console
from . import experiment
import copy
import hashlib
import json
import math
import random
import statistics
import sys
from .workload import require, SEED


def intervals(values, seed=SEED):
    require(values and all(type(x) in (int, float) and math.isfinite(x) for x in values),
            "invalid trial measurement")
    result = dict(n=len(values), mean=statistics.fmean(values), values=values)
    if len(values) >= 3:
        rng = random.Random(seed)
        draws = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(5000))
        result["ci95"] = [draws[124], draws[4874]]
    else:
        result["ci95"] = None
    return result


def measures(run):
    s = run["summary"]
    if run["mode"] == "parallel":
        return {"elapsed_s": sum(c["elapsed_s"] for c in s["cases"]),
                "mean_fork_wait_ms": statistics.fmean(c["fork_to_last_child_ms"] for c in s["cases"])}
    scores = {"output_tokens_per_second": s.get("interval_output_tokens_per_second",
                                                s.get("output_tokens_per_second"))}
    for field in ("episode_ms", "ttft_ms", "tpot_ms", "request_ms", "dispatch_lag_ms"):
        if field in s:
            scores[field + "_p95"] = s[field].get("p95")
    perf = s.get("performance", {})
    if perf.get("interactivity_eligible"):
        scores["decode_tpot_ms_p90"] = perf["decode_tpot_ms"]["p90"]
    else:
        scores["decode_tpot_ms_p90"] = None
    good = perf.get("goodput", {})
    scores["goodput_output_tps"] = good.get("output_tokens_per_second")
    scores["goodput_episode_rate"] = good.get("episodes", {}).get("goodput_per_second")
    scores["cost_per_million_usd"] = run.get("cost", {}).get("usd_per_million_output_tokens")
    return scores


def aggregate(items):
    require(len(items) >= 2, "expected repeated trials")
    fields = ("version", "mode", "slo", "arrivals", "sweep_index", "window", "sha256", "selection", "edition", "seed", "clients",
              "concurrency", "max_lag_ms", "timeout_s", "duration_s", "seconds", "rate", "warmup_s",
              "features", "mixed", "continuous_usage", "context_limit", "source", "connections",
              "long_context", "whole_only", "coding_only", "min_inflight_children", "topology", "warmup_turns", "mid_session", "all_sessions", "child_model", "session")
    signature = lambda run: {k: run.get(k) for k in fields}
    require(all(signature(r) == signature(items[0]) for r in items), "different trial settings")
    require([x["trial_index"] for x in items] == list(range(len(items))), "duplicate or missing trial")
    valid = all(r["summary"]["valid"] for r in items)
    result = dict(valid=valid, runs=len(items), metrics={},
                  invalid_trials=[i+1 for i, r in enumerate(items) if not r["summary"]["valid"]])
    if valid:
        values = [measures(item) for item in items]
        result["all_targets_met"] = all(
            item["summary"].get("performance", {}).get("goodput", {}).get(unit, {}).get("target") == "pass"
            for item in items for unit in ("requests", "episodes"))
        for name in values[0]:
            seq = [x.get(name) for x in values]
            if all(x is not None for x in seq):
                result["metrics"][name] = intervals(seq)
        if all(r["summary"].get("interval_output_tps_lower") is not None for r in items):
            result["throughput_bounds"] = [statistics.fmean(r["summary"][key] for r in items)
                                           for key in ("interval_output_tps_lower", "interval_output_tps_upper")]
    return result


def repeat(args, invoke):
    require(2 <= args.trials <= 100, "trials must be between 2 and 100")
    names = experiment.trial_paths(args.out, args.trials)
    docs, receipts = [], []
    for i, path in enumerate(names):
        single = copy.copy(args)
        single.trials, single.trial_index, single.out = 1, i, path
        print(f"Trial {i+1} of {len(names)}", file=sys.stderr, flush=True)
        raw = experiment.run_leaf(single, invoke)
        data = json.loads(raw)
        receipts.append(hashlib.sha256(raw).hexdigest())
        docs.append({k: v for k, v in data.items() if k not in ("turns", "results", "telemetry", "gpu")})
    summary = aggregate(docs)
    doc = dict(mode="trials", workload=docs[0]["mode"], trial_sha256=receipts,
               metadata=args.metadata, method="whole-run percentile bootstrap",
               draws=5000, seed=SEED, summary=summary)
    experiment.write(args.out, doc)
    console.show(args, summary, lambda: console.result_table(doc))
    return 0 if summary["valid"] else 1
