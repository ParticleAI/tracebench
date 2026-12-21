"""Reduce direct request records into paired, re-plottable measurements."""

from __future__ import annotations
import csv
from collections import defaultdict, Counter
from types import SimpleNamespace as NS
import random
import gzip
import hashlib
import json
import math
import time
from statistics import mean, median

from .study import (
    Point,
    VERSION,
    CONTRACT,
    LAG_MS,
    capacity,
    servers,
    schedule,
    tb,
    scale,
    editions,
    diagnostics,
    EDITION,
)
from tracebench.scale_audit import audit_lane
from tracebench.validation import measurement, check_overlap

INPUTS = (8192, 32768, 65536, 131072)
REUSE = (0.5, 0.9, 0.99)


def quantile(xs, p=0.9):
    xs = sorted(x for x in xs if x is not None and math.isfinite(x))
    return xs[max(0, math.ceil(len(xs) * p) - 1)] if xs else None


def value(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return median(xs) if xs else None


def group(x, bounds):
    return sum(x >= n for n in bounds)


def bins(d):
    samples = defaultdict(list)
    for row in d["turns"]:
        if row["status"] != "ok":
            continue
        x = group(row["input_tokens"], INPUTS)
        y = group(row.get("adjacent", 0) / row["input_tokens"], REUSE)
        samples[x, y].append(row["ttft_ms"])
    return [[x, y, len(v), quantile(v)] for (x, y), v in sorted(samples.items())]


def timeline(d, width=5):
    """Bucket TTFT by actual dispatch. Count only episode starts as offered arrivals."""
    turns = d["turns"]
    series = d["telemetry"]["series"]
    stop = math.floor(d["summary"]["elapsed_s"] / width) * width
    result = []
    for a in range(0, stop, width):
        b = a + width
        ready = sum(r["turn"] == 0 and a <= r["due"] < b for r in turns)
        ts = [r for r in turns if a <= r["sent"] < b and r["status"] == "ok"]
        scrape = [s for s in series if a <= s["seconds"] < b]

        def gauge(name):
            xs = [s[name] for s in scrape if name in s]
            return mean(xs) if xs else None

        def change(name):
            xs = [s["counter_deltas"][name] for s in scrape if name in s.get("counter_deltas", {})]
            return sum(xs) if xs else None

        inflight = sum(max(0, min(b, r["end"]) - max(a, r["sent"])) for r in turns) / width
        inputs = sum(t["input_tokens"] for t in ts)
        hits = sum(t["cached_tokens"] for t in ts if t.get("cached_tokens") is not None)
        coverage = all(t.get("cached_tokens") is not None for t in ts)
        per_token = quantile([capacity.stream_timing(t, t["output_budget"])[2] for t in ts])
        result.append(
            dict(
                reuse=hits / inputs if coverage and inputs else None,
                speed=1000 / per_token if per_token else None,
                t=a + width / 2,
                offered=ready / width,
                inflight=inflight,
                requests=len(ts),
                ttft=quantile([t["ttft_ms"] for t in ts]),
                queue=gauge("queue"),
                running=gauge("running"),
                kv=gauge("kv_fraction"),
                evicted=change("evicted_tokens"),
                preemptions=change("preemptions"),
            )
        )
    return result


def measure(d):
    p = Point(**d["study"])
    s = d["summary"]
    perf = s["performance"]
    cache = d["cache"]
    g = perf["goodput"]
    turns = d["turns"]
    dur = perf["seconds"]
    if d["mode"] == "scale":
        lo = s["interval_output_tps_lower"]
        hi = s["interval_output_tps_upper"]
    else:
        lo = hi = s["successful_output_tokens"] / dur
    eligibility = perf["interactivity_eligible"]
    tpot = perf["decode_tpot_ms"]
    telemetry = d["telemetry"]
    row = dict(
        engine=d["engine"],
        family=p.family,
        x=p.x,
        rep=p.rep,
        attempt=p.attempt,
        preset=d["preset"],
        valid=s["valid"],
        failures=",".join(sorted(set(t["status"] for t in turns if t["status"] != "ok"))),
        run_day=time.strftime("%Y-%m-%d", time.gmtime(d["launch_s"])),
        workload_sha256=d["sha256"],
        trial_salt=d["trial_index"],
        requests=s["attempted"],
        seconds=dur,
        late=s["late_requests"],
        lag=s["dispatch_lag_ms"].get("p99"),
        max_lag=s["dispatch_lag_ms"].get("p100"),
        cpu=perf.get("client_cpu_cores"),
        throughput_lo=lo / 4 if lo is not None else None,
        throughput_hi=hi / 4 if hi is not None else None,
        good_lo=g["output_tokens_lower"] / dur / 4,
        good_hi=g["output_tokens_upper"] / dur / 4,
        req_slo=g["requests"]["attainment_lower"],
        episode_slo=g["episodes"]["attainment_lower"],
        req_unknown=g["requests"]["unknown"],
        episode_unknown=g["episodes"]["unknown"],
        ttft=s["ttft_ms"].get("p90"),
        ttft99=s["ttft_ms"].get("p99"),
        tpot=tpot.get("p90"),
        tpot_n=tpot["n"],
        tpot_complete=eligibility,
        completed=s["ttft_ms"]["n"],
        ep90=perf["complete_episode_ms"].get("p90"),
        ep50=perf["complete_episode_ms"].get("p50"),
        episodes=perf["complete_episode_ms"]["n"],
        opportunity=cache["opportunity"],
        cached=cache["observed_fraction"],
        cache_coverage=cache["receipt_fraction"],
        receipt_opportunity=cache["receipt_opportunity"],
        recovery=perf.get("burst_recovery", {}).get("seconds"),
        telemetry_complete=telemetry.get("complete"),
        scrape_failures=telemetry.get("scrape_failures"),
        preemptions=telemetry.get("counter_deltas", {}).get("preemptions"),
        evicted=telemetry.get("counter_deltas", {}).get("evicted_tokens"),
        errors=sum(t["status"] != "ok" for t in turns),
        missed=s.get("missed", 0),
    )
    row["throughput"] = row["throughput_lo"] if lo == hi else None
    row["goodput"] = row["good_lo"] if row["good_lo"] == row["good_hi"] else None
    if p.family in ("even", "bursty", "spike"):
        roots = [r["due"] for r in turns if r["turn"] == 0]
        row["span"] = max(roots)
        row["episodes_per_s"] = len(roots) / dur
        row["offered"] = (len(roots) - 1) / (max(roots) - min(roots)) if max(roots) > min(roots) else None
    return row


def check_timed(d, p):
    args = NS(
        clients=int(p.x),
        connections=256,
        seconds=p.seconds,
        seed=p.seed,
        mid_session=False,
        warmup_turns=0,
        rate=50,
        all_sessions=False,
        timeout_s=600,
        max_lag_ms=LAG_MS,
    )
    w, entry = editions.select(1, EDITION)
    if d["sha256"] != entry["sha256"] or d["seconds"] != p.seconds or d["rate"] != 50:
        raise ValueError("incorrect timed workload")
    work = scale.Work(w, entry, NS(), 1)
    source = [(work, g) for g in work.jobs()]
    random.Random(p.seed).shuffle(source)
    lanes = defaultdict(lambda: defaultdict(dict))
    errors = Counter()
    late = 0
    for r in d["turns"]:
        tasks = lanes[r["lane"]][r["play"]]
        key = (r["episode"], r["turn"])
        if not 0 <= r["lane"] < args.clients or key in tasks:
            raise ValueError("invalid client or duplicate dispatch")
        tasks[key] = r
        if r["status"] != "ok":
            errors[r["status"]] += 1
        late += int((r["sent"] - r["due"]) * 1000 > LAG_MS)
    completed = overdue = 0
    warm = Counter()
    for lane in range(args.clients):
        done, missing = audit_lane(args, lane, lanes[lane], source, warm)
        completed += done
        overdue += missing
    s = d["summary"]
    if overdue and s["valid"]:
        raise ValueError("missed dispatch")
    check_overlap(d["turns"], args.connections)
    driver = NS(
        args=args,
        rows=d["turns"],
        late=late,
        errors=errors,
        missed=s["missed"],
        warm=warm,
        peak=s["peak_inflight"],
        pool=NS(opened=s["connections_opened"], reuses=s["connections_reused"]),
    )
    check = dict(turns=d["turns"])
    diagnostics.pooled(check, source)
    if check["cache"] != d["cache"]:
        raise ValueError("inconsistent cache evidence")
    return scale.summarize(driver, completed, source, tb.distribution)


def verify(d, p, engine):
    if (
        d["engine"] != engine
        or d["version"] != VERSION
        or d["study"] != p.record()
        or d["trial_index"] != p.salt
        or d["seed"] != p.seed
        or d["max_lag_ms"] != LAG_MS
        or d["slo"] != capacity.policy(type("Settings", (), CONTRACT)())
    ):
        raise ValueError(f"protocol mismatch {p.name} {engine}")
    if d["summary"]["attempted"] != len(d["turns"]):
        raise ValueError("missing rows")
    if p.family != "clients":
        win, spec, digest = schedule(p)
        if spec != d["arrivals"] or digest != d["sha256"]:
            raise ValueError("changed schedule")
        previous = {}
        for r in d["turns"]:
            measurement(win, r, 600)
            ep, j = r["episode"], r["turn"]
            start, ts = win.episodes[ep]
            gap, n, b, _ = ts[j]
            due = start / 1000 if not j else previous[ep, j - 1] + gap / 1000
            if (
                (ep, j) in previous
                or (r["input_tokens"], r["output_budget"]) != (n, b)
                or abs(due - r["due"]) > 1e-5
                or not due - 1e-5 <= r["sent"] <= r["end"]
            ):
                raise ValueError("bad causal edge or budget")
            previous[ep, j] = r["end"]
        if d["summary"]["valid"] and len(previous) != sum(len(t) for _, t in win.episodes):
            raise ValueError("truncated episode")
        slots = max(384, len(win.episodes))
        if d["concurrency"] != slots and not (d["concurrency"] == 384 and not d["summary"]["valid"]):
            raise ValueError("unexpected dispatch cap")
        check_overlap(d["turns"], d["concurrency"])
        check = dict(turns=d["turns"])
        diagnostics.recorded(check, win)
        if check["cache"] != d["cache"]:
            raise ValueError("inconsistent recorded cache evidence")
        records = [tb.Turn(**{key: r[key] for key in tb.Turn.__dataclass_fields__}) for r in d["turns"]]
        recomputed = tb.summarize(win, records, 1, LAG_MS)
    else:
        win = None
        recomputed = check_timed(d, p)
    if any(d["summary"][key] != val for key, val in recomputed.items()):
        raise ValueError("summary differs from reconstructed timing")
    perf, _ = capacity.analyze(d, d, win)
    if perf["goodput"] != d["summary"]["performance"]["goodput"]:
        raise ValueError("goodput does not match raw timings")
    return measure(d)


def rescore(d):
    """Exploratory SLO sensitivity. Change one target on the same measured turns."""
    rows = []
    for ms in [250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000]:
        alternative = dict(d, slo=dict(d["slo"], ttft_ms=ms))
        perf, _ = capacity.analyze(alternative, alternative, None)
        g = perf["goodput"]
        rows.append(
            [
                ms,
                g["output_tokens_lower"] / perf["seconds"] / 4,
                g["output_tokens_upper"] / perf["seconds"] / 4,
            ]
        )
    return rows


def reduce_pairs(folder, points):
    rows, detail = [], {}
    preset = None
    eligible = set()
    for p in points:
        pair = []
        for e in servers.NAMES:
            file = folder / (p.name + "-" + e + ".json.gz")
            with gzip.open(file) as f:
                d = json.load(f)
            if preset is not None and d["preset"] != preset:
                raise ValueError("mixed recipes")
            preset = d["preset"]
            row = verify(d, p, e)
            row["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
            pair.append((d, row))
        skew = abs(pair[0][0]["origin_s"] - pair[1][0]["origin_s"])
        good = all(row["valid"] for _, row in pair)
        if good:
            identity = (p.family, p.x, p.rep)
            if identity in eligible:
                raise ValueError("more than one valid pair for a given point and replicate")
            eligible.add(identity)
        if pair[0][0].get("arrivals") != pair[1][0].get("arrivals"):
            raise ValueError("different arrival specifications")
        if pair[0][0]["sha256"] != pair[1][0]["sha256"]:
            raise ValueError("different workload sources")
        for d, row in pair:
            row.update(paired_valid=good, start_skew_s=skew)
            rows.append(row)
            if good:
                key = p.name.split("-retry")[0] + "-" + d["engine"]
                if p.family == "clients" and p.x == 16:
                    detail[key] = rescore(d)
                if p.family == "spike":
                    detail[key] = timeline(d)
                if p.family == "even" and p.x == 2:
                    detail[key] = bins(d)
    return dict(version=VERSION, preset=preset, rows=rows, detail=detail)


def export(data, path):
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=sorted(set().union(*(r.keys() for r in data["rows"]))))
        w.writeheader()
        w.writerows(data["rows"])
    blob = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    (path / "observations.json.gz").write_bytes(gzip.compress(blob, mtime=0))
