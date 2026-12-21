"""Request- and episode-level SLO measurement and workload-phase diagnostics."""
from collections import Counter, defaultdict
import math
import time

from .validation import number
from .workload import require


def arguments(p):
    p.add_argument("--slo", action="store_true", help="use 1500 ms effective TTFT and 20 ms TPOT defaults")
    p.add_argument("--slo-ttft-ms", type=float)
    p.add_argument("--slo-cached-ttft-ms", type=float)
    p.add_argument("--slo-prefill-tps", type=float, help="add cold prompt length / this rate to the TTFT budget")
    decode = p.add_mutually_exclusive_group()
    decode.add_argument("--slo-tpot-ms", type=float)
    decode.add_argument("--slo-min-tps", type=float)
    p.add_argument("--slo-request-ms", type=float, help="ready-to-end budget")
    p.add_argument("--slo-episode-ms", type=float)
    p.add_argument("--slo-attainment", type=float, default=.99, help="required passing fraction (0, 1]")


def policy(args):
    explicit = getattr(args, "slo", False)
    def option(name, fallback=None):
        v = getattr(args, "slo_" + name, None)
        return fallback if v is None else v
    rate = option("min_tps")
    require(rate is None or (number(rate) and rate > 0), "invalid SLO decode rate")
    ttft = option("ttft_ms", 1500 if explicit else None)
    spec = dict(ttft_ms=ttft, cached_ttft_ms=option("cached_ttft_ms"),
                prefill_tps=option("prefill_tps"),
                tpot_ms=1000/rate if rate else option("tpot_ms", 20 if explicit else None),
                request_ms=option("request_ms"), episode_ms=option("episode_ms"))
    if all(x is None for x in spec.values()):
        require(option("attainment", .99) == .99, "SLO attainment requires a target")
        return None
    spec.update(attainment=option("attainment", .99), gpus=getattr(args, "gpu_count", None))
    validate(spec)
    return spec


def validate(spec):
    if spec is None:
        return
    require(set(spec) == set("ttft_ms cached_ttft_ms prefill_tps tpot_ms request_ms episode_ms attainment gpus".split()),
            "invalid SLO keys")
    require(all(x is None or number(x) and x > 0 for x in spec.values()), "invalid SLO limits")
    require(number(spec["attainment"]) and 0 < spec["attainment"] <= 1 and
            (spec["gpus"] is None or type(spec["gpus"]) is int), "invalid SLO settings")
    if spec["cached_ttft_ms"] is not None or spec["prefill_tps"] is not None:
        require(spec["ttft_ms"] is not None, "SLO cache controls require --slo-ttft-ms")
    require(any(spec[k] is not None for k in ("ttft_ms", "tpot_ms", "request_ms", "episode_ms")),
            "SLO target missing")


def joint(values):
    return False if False in values else None if None in values else True


def classify(spec, effective_first, effective_end, tpot, demand, budget, cached):
    """True is a definite pass, False a miss, None insufficient evidence."""
    checks = []
    if spec["request_ms"] is not None:
        checks.append(effective_end <= spec["request_ms"])
    if spec["tpot_ms"] is not None and budget > 1:
        checks.append(None if tpot is None else tpot <= spec["tpot_ms"])
    if spec["ttft_ms"] is not None:
        cold = spec["ttft_ms"]
        if spec["prefill_tps"]:
            cold += 1000 * demand / spec["prefill_tps"]
        hot = spec["cached_ttft_ms"] or spec["ttft_ms"]
        if cached is None and min(cold, hot) < effective_first <= max(cold, hot):
            checks.append(None)
        else:
            checks.append(effective_first <= (hot if cached else cold))
    return joint(checks)


def quantiles(samples):
    data = sorted(v for v in samples if v is not None)
    result = {"n": len(data)}
    if data:
        for p in (50, 90, 95, 99, 100):
            result["p" + str(p)] = round(data[math.ceil(p * len(data)/100)-1], 5)
    return result


def union(intervals):
    span, end = 0.0, -math.inf
    for start, stop in sorted(intervals):
        span += max(0, stop - max(start, end))
        end = max(end, stop)
    return span


def grade(counts, seconds, required):
    n = sum(counts.values())
    lower = counts[True]
    upper = lower + counts[None]
    status = "unknown"
    if n:
        if lower/n >= required:
            status = "pass"
        elif upper/n < required:
            status = "fail"
    return dict(eligible=n, passed=lower, missed=counts[False], unknown=counts[None],
                attainment_lower=lower/n if n else None, attainment_upper=upper/n if n else None,
                goodput_per_second=lower/seconds if n and upper == lower else None,
                lower_per_second=lower/seconds, upper_per_second=upper/seconds, target=status)


def scope(result, run):
    mode = result["mode"]
    if mode == "profile":
        return result["warmup_s"], result["duration_s"]
    if mode == "scale" and result["seconds"]:
        return 0, result["seconds"]
    return 0, max((r["end"] for r in run["turns"]), default=0)


def identity(mode, row, window):
    ep = row["episode"]
    if mode == "scale":
        return (row["lane"], row["play"]), row["expected_calls"], row["input_tokens"], row["output_budget"]
    _, demand, budget, _ = window.episodes[ep][1][row["turn"]]
    if mode == "parallel":
        return (0,), sum(len(t) for _, t in window.episodes), demand, budget
    return (row.get("lane", 0), row.get("cycle", 0), ep), len(window.episodes[ep][1]), demand, budget


def stream_timing(row, budget):
    timing = row.get("client_timing") or {}
    ttft = row["ttft_ms"]
    require(number(ttft) and ttft >= 0, "invalid TTFT")
    last = timing.get("last_text_ms")
    if last is None:
        last = ttft + (budget-1) * (row["tpot_ms"] or 0)
    require(number(last) and ttft <= last <= (row["end"]-row["sent"])*1000+.001,
            "invalid visible stream duration")
    count = timing.get("visible_tokens")
    if count is not None:
        first_count = timing.get("first_count")
        require(type(first_count) is int and 0 <= first_count <= budget and
                type(count) is int and count + first_count <= budget, "invalid initial count")
    else:
        count = budget - 1
    require(type(count) is int and 0 <= count < budget, "invalid decode count")
    span = last - ttft
    # A single flush is not evidence that decoding was instantaneous.
    usable = count > 0 and span >= 1 and not (span < 20 and count > 16)
    return last, count, span / count if usable else None


def analyze(result, run, window=None):
    policy = result.get("slo")
    validate(policy)
    start, duration = scope(result, run)
    if not duration:
        return dict(available=False), []
    stop = start + duration
    rows = run["turns"]
    groups = defaultdict(list)
    samples = defaultdict(list)
    loads = Counter()
    phase = defaultdict(list)
    bins = defaultdict(Counter)
    statuses, sessions = Counter(), Counter()
    end_to_end = []
    continuations = set()
    for r in rows:
        key, expected, demand, budget = identity(result["mode"], r, window)
        ok = r["status"] == "ok"
        sent, end = r["sent"], r["end"]
        due = r["due"]
        inside = sent >= start and (end < stop or (result["mode"] != "profile"
                                                    and not result.get("seconds") and end <= stop))
        left, right = max(sent, start), min(end, stop)
        if right < left:
            continue
        passed = False
        moment = max(0, int(sent-start))
        if sent >= start:
            bins[moment]["starts"] += 1
            bins[moment]["late"] += int((sent-due)*1000 > result.get("max_lag_ms", 100))
        phase["request"].append((left, right))
        if ok:
            last, decoded, tpot = stream_timing(r, budget)
            first = sent + r["ttft_ms"]/1000
            finish = sent + last/1000
            effective = (sent-due)*1000 + r["ttft_ms"]
            latency = (end-due)*1000
            if policy:
                passed = classify(policy, effective, latency, tpot, demand, budget, r.get("cached_tokens"))
            if inside:
                samples["effective_ttft_ms"].append(effective)
                samples["effective_latency_ms"].append(latency)
                samples["decode_tpot_ms"].append(tpot)
                loads["multi"] += budget > 1
                for field in ("connect_ms", "send_ms", "response_wait_ms"):
                    x = (r.get("client_timing") or {}).get(field)
                    if x is not None:
                        require(number(x) and x >= 0, "invalid HTTP phase")
                        samples[field].append(x)
            if first > left:
                phase["prefill"].append((left, min(first, right)))
            if min(finish, right) > max(first, left):
                phase["decode"].append((max(first, left), min(finish, right)))
            if start <= first < stop:
                loads["prefill"] += demand
                k = int(first-start)
                bins[k]["input_tokens"] += demand
                cached = r.get("cached_tokens")
                if cached is not None:
                    loads["uncached"] += demand-cached
                    loads["receipts"] += demand
                    bins[k]["uncached_tokens"] += demand-cached
            observed = budget if inside else r.get("interval_tokens")
            low = 0 if observed is None else observed
            high = budget if observed is None else observed
            loads["out_lo"] += low
            loads["out_hi"] += high
            if passed is True:
                loads["good_lo"] += low
            if passed is not False:
                loads["good_hi"] += high
            timing = r.get("client_timing") or {}
            points = timing.get("events")
            if points is not None:
                require(all(type(i) is int and type(n) is int and n > 0
                            and math.floor(sent-start) <= i <= math.floor(end-start) for i, n in points)
                        and [i for i, n in points] == sorted({i for i, n in points})
                        and sum(n for _, n in points) == budget, "invalid token timeslices")
                within = [(i, n) for i, n in points if 0 <= i < duration]
                require(observed is not None and sum(n for _, n in within) == observed,
                        "inconsistent token timeslices")
                for index, n in within:
                    bins[index]["observed_output_tokens"] += n
                    if passed:
                        bins[index]["observed_good_tokens"] += n
            elif int(left-start) == int(right-start) and low == high:
                bins[int(left-start)]["observed_output_tokens"] += low
                if passed:
                    bins[int(left-start)]["observed_good_tokens"] += low
            else:
                loads["uncertain_slices"] += 1
            if tpot is not None and start <= first <= finish <= stop:
                loads["decoded"] += decoded
            elif budget > 1 and high:
                if (tpot is not None and observed is not None and points is not None and
                        timing.get("first_count", 0) + decoded == budget):
                    first_credit = timing["first_count"] if start <= first < stop else 0
                    loads["decoded"] += max(0, observed - first_credit)
                else:
                    loads["partial_decode"] += 1
        if inside:
            statuses[passed] += 1
        if r.get("continuation", False):
            continuations.add(key)
        groups[key].append((due, end, expected, passed, ok, sent))

    for group, calls in groups.items():
        if group in continuations:
            loads["partial_episodes"] += 1
            continue
        origin = min(r[0] for r in calls)
        terminal = max(r[1] for r in calls)
        if (len(calls) != calls[0][2] or min(r[5] for r in calls) < start or
                (terminal >= stop and (result["mode"] == "profile" or result.get("seconds")))):
            loads["partial_episodes"] += 1
            continue
        elapsed = 1000 * (terminal-origin)
        if all(r[4] for r in calls):
            end_to_end.append(elapsed)
        if policy:
            checks = [r[3] for r in calls]
            if policy["episode_ms"] is not None:
                checks.append(elapsed <= policy["episode_ms"])
            sessions[joint(checks)] += 1

    for label, phases in phase.items():
        for left, right in phases:
            if right <= left or right-left > 86400:
                continue
            a, b = left-start, right-start
            for second in range(max(0, int(a)), math.ceil(b)):
                bins[second][label + "_work_s"] += min(b, second + 1) - max(a, second)

    # Time-weight by integrating the union of active intervals. Avoid double
    # counting an interval when several concurrent requests share it.
    active = {k: union(phase[k]) for k in ("prefill", "decode", "request")}
    def rates(tokens, key):
        return dict(tokens=tokens, effective_tps=tokens/duration if tokens is not None else None,
                    active_tps=tokens/active[key] if tokens is not None and active[key] else None)
    complete = run["summary"]["valid"]
    info = dict(available=True, valid=complete, seconds=duration,
                active_seconds=active, input_demand=rates(loads["prefill"],"prefill"),
                uncached_input=rates(loads["uncached"] if loads["prefill"] == loads["receipts"] else None,"prefill"),
                visible_decode=rates(loads["decoded"] if not loads["partial_decode"] else None,"decode"),
                decode_incomplete_requests=loads["partial_decode"],
                output=rates(loads["out_lo"] if loads["out_lo"] == loads["out_hi"] else None,"request"),
                slice_unknown_requests=loads["uncertain_slices"], complete_episode_ms=quantiles(end_to_end),
                partial_episodes=loads["partial_episodes"])
    for key in ("effective_ttft_ms", "effective_latency_ms", "decode_tpot_ms", "connect_ms", "send_ms", "response_wait_ms"):
        info[key] = quantiles(samples[key])
    info["interactivity_eligible"] = complete and info["decode_tpot_ms"]["n"] == loads["multi"] > 0
    if result["mode"] == "scale":
        info["continuation_plays"] = len(continuations)
    if result.get("source") in ("pressure", "sections"):
        info["unit"] = "fork_section" if result["source"] == "sections" else "eight_call_fragment"
        sessions.clear()
        info["fragment_ms"] = info["complete_episode_ms"]
        info["complete_episode_ms"] = {"n": 0}
    if policy:
        requests = grade(statuses,duration,policy["attainment"])
        episodes = grade(sessions,duration,policy["attainment"])
        lo, hi = loads["good_lo"], loads["good_hi"]
        gpus = policy["gpus"]
        info["goodput"] = dict(requests=requests, episodes=episodes, output_tokens_lower=lo,
                                output_tokens_upper=hi, output_tokens_per_second=lo/duration if lo==hi else None,
                                output_tokens_per_second_per_gpu=lo/duration/gpus if gpus and lo==hi else None,
                                requests_per_gpu_hour=requests["passed"]*3600/duration/gpus if gpus and requests["eligible"] and not requests["unknown"] else None,
                                episodes_per_gpu_hour=episodes["passed"]*3600/duration/gpus if gpus and episodes["eligible"] and not episodes["unknown"] else None)
    if duration <= 86400:
        for second in range(math.ceil(duration)):
            bins[second]["span_s"] = min(1, duration-second)
    schedule = result.get("arrivals") or {}
    if "step" in schedule:
        begin, length, mult = schedule["step"]
        high = int(begin)
        start_check = math.ceil(begin+length)
        if mult > 1 and high >= 3 and start_check + 3 <= min(duration, 86400):
            baseline = quantiles([bins[i]["request_work_s"] for i in range(high)])["p95"]
            recovered = next((i for i in range(start_check, int(duration)-2)
                              if all(bins[k]["request_work_s"] <= baseline for k in range(i, i+3))), None)
            info["burst_recovery"] = dict(baseline_p95_inflight=baseline,
                                           seconds=None if recovered is None else recovered-begin-length)
    return info, [dict(second=k, **b) for k,b in sorted(bins.items())]


def saturations(summary, values, client_cpu):
    lag = summary.get("dispatch_lag_ms", {})
    flags = []
    if any(summary.get(k, 0) for k in ("late_requests", "all_phase_late", "missed", "missing_clients")):
        flags.append("missed_dispatch_deadline")
    if summary.get("dispatch_audit", {}).get("missing_clients"):
        flags.append("missing_client")
    if client_cpu is not None and client_cpu >= .9:
        flags.append("client_cpu_near_one_core")
    if lag.get("p95", 0) > 10 and client_cpu is not None and client_cpu >= .8:
        flags.append("check_load_generator")
    values.update(client_cpu_cores=client_cpu, warnings=flags)


def attach(args, result, run, window, client):
    spec = policy(args)
    result["slo"] = spec
    values, series = analyze(result, run, window)
    saturations(run["summary"], values, getattr(client, "cpu_cores", None))
    samples = getattr(client, "cpu_history", [])
    if samples:
        values["cpu_samples"] = samples
        if sum(v >= .9 for _, v in samples) >= 3:
            values["warnings"].append("sustained_client_cpu")
    run["summary"]["performance"] = values
    run["timeslices"] = series
    if values["warnings"]:
        import sys
        print("Client diagnostics:", ", ".join(values["warnings"]), file=sys.stderr)


def recheck(data, summary, window):
    if "slo" not in data:
        require("performance" not in data["summary"], "missing SLO settings")
        return
    saved = data["summary"]["performance"]
    cpu = saved.get("client_cpu_cores")
    require(cpu is None or (number(cpu) and cpu >= 0), "invalid CPU diagnostics")
    expected, slices = analyze(data, dict(summary=summary, turns=data["turns"]), window)
    saturations(summary, expected, cpu)
    if "cpu_samples" in saved:
        samples = saved["cpu_samples"]
        require(all(number(t) and t >= 0 and number(v) and v >= 0 for t,v in samples), "invalid CPU samples")
        expected["cpu_samples"] = samples
        if sum(v >= .9 for _, v in samples) >= 3:
            expected["warnings"].append("sustained_client_cpu")
    require(expected == saved and data.get("timeslices") == slices, "inconsistent performance metrics")
    summary["performance"] = expected


def pool(perfs, valid):
    if not perfs or any("goodput" not in p for p in perfs):
        return None
    span = sum(p["seconds"] for p in perfs)
    out = {"valid": valid, "elapsed_s": span}
    for name in ("requests", "episodes"):
        values = [p["goodput"][name] for p in perfs]
        passed = sum(row["passed"] for row in values)
        other = sum(row["unknown"] for row in values)
        out[name] = dict(passed=passed, eligible=sum(row["eligible"] for row in values),
                         unknown=other, lower_per_second=passed/span, upper_per_second=(passed+other)/span)
    out["output_lower_tps"] = sum(p["goodput"]["output_tokens_lower"] for p in perfs)/span
    out["output_upper_tps"] = sum(p["goodput"]["output_tokens_upper"] for p in perfs)/span
    return out


def frontier(points):
    """Rank only valid runs with exact rates and complete decode coverage."""
    eligible = []
    attainable = []
    for point in points:
        s = point["summary"]
        if not s["valid"]:
            continue
        if "metrics" in s:
            values = s["metrics"]
            rate = values.get("output_tokens_per_second", {}).get("mean")
            latency = values.get("decode_tpot_ms_p90", {}).get("mean")
            meets = s.get("all_targets_met", False)
        else:
            perf = s.get("performance", {})
            rate = s.get("output_tokens_per_second", s.get("interval_output_tokens_per_second"))
            latency = perf.get("decode_tpot_ms", {}).get("p90") if perf.get("interactivity_eligible") else None
            good = perf.get("goodput")
            meets = good and all(good[k]["target"] == "pass" for k in ("requests","episodes"))
        if meets:
            attainable.append(point["level"])
        if rate is not None and latency is not None:
            eligible.append((rate, latency, point["level"]))
    keep = [dict(level=level, output_tps=r, p90_tpot_ms=t) for r,t,level in eligible
            if not any(a >= r and b <= t and (a > r or b < t) for a,b,_ in eligible)]
    peak = max(attainable, default=None)
    by_level = {level: rate for rate, latency, level in eligible}
    above = min((level for level in by_level if peak is not None and level > peak), default=None)
    ratio = by_level[above] / by_level[peak] if above and by_level.get(peak) else None
    return dict(pareto=sorted(keep, key=lambda p: p["level"]),
                next_overload_level=above, throughput_retained_at_next_level=ratio,
                attainable_levels=sorted(attainable), highest_qualified_level=max(attainable, default=None),
                omitted_points=len(points)-len(eligible))


def compare(left, right):
    """Compare SLO results without certifying a winner inside the evidence bounds."""
    a, b = (s.get("performance", {}).get("goodput") for s in (left, right))
    if a is None or b is None:
        return None
    def verdict(lo, hi, x, y):
        if not left["valid"] or not right["valid"]:
            return "invalid"
        if lo > y:
            return "left_higher"
        if x > hi:
            return "right_higher"
        if lo == hi == x == y:
            return "equal"
        return "inconclusive"
    sa, sb = (s["performance"]["seconds"] for s in (left, right))
    result = {"output": verdict(a["output_tokens_lower"] / sa, a["output_tokens_upper"] / sa,
                                b["output_tokens_lower"] / sb, b["output_tokens_upper"] / sb)}
    for key in ("requests","episodes"):
        x, y = a[key], b[key]
        if not x["eligible"] or not y["eligible"]:
            result[key] = "insufficient_sample"
        else:
            result[key] = verdict(x["lower_per_second"], x["upper_per_second"],
                                  y["lower_per_second"], y["upper_per_second"])
    return result
