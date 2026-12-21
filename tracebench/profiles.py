"""Fixed-client, warm, wall-clock profiles, separate from recorded arrivals."""
import concurrent.futures as futures
import hashlib
import math
import time
from . import console
from collections import Counter

from .transport import instrument, IntervalMeter, Rejected, payload, observations, request_body
from . import fidelity
from . import telemetry
from .workload import Materializer, SEED, require
from .validation import measurement

SCORING_VERSION = 1
DURATIONS = {"2m": 120, "5m": 300, "15m": 900, "60m": 3600}


def warmup_seconds(value):
    """Accept bare seconds and explicit second/minute suffixes."""
    unit = value[-1:].lower()
    amount = float(value[:-1] if unit in ("s", "m") else value)
    seconds = amount * (60 if unit == "m" else 1)
    if not math.isfinite(seconds) or not 0 < seconds <= 3600:
        raise ValueError("invalid warmup")
    return seconds


def lanes(window, clients, exclude=()):
    """Assign disjoint episode lanes once. No client duplicates another's work."""
    indices = [ep for ep in range(len(window.episodes)) if ep not in exclude]
    require(1 <= clients <= min(len(indices), 512),
            "clients must be between 1 and the episode count, up to 512")
    def rank(i):
        return hashlib.sha256(f"{SEED}:{window.number}:{window.rid(i, 0)}".encode()).digest()
    order = sorted(indices, key=rank)
    return [order[i::clients] for i in range(clients)]


def play_prompt(material, episode, turn, cycle):
    """Separate repeated plays without breaking equal prefixes within a cycle."""
    raw = material.prompt(episode, turn)
    if not cycle:
        return raw
    require(0 < cycle < 29000 ** 2, "too many repeats")
    if isinstance(raw, str):
        return material.repeat(raw, cycle)
    a, b, rest = raw[1:].split(b",", 2)
    first = 1000 + (int(a) - 1000 + cycle % 29000) % 29000
    second = 1000 + (int(b) - 1000 + cycle // 29000) % 29000
    return f"[{first},{second},".encode("ascii") + rest


def run_lane(material, client, lane, order, origin, stop, clock, sleep,
             warmup=None, continuous=False):
    """One request at a time per client. Do not issue calls at or past the cutoff."""
    due = origin
    rows = []
    play = 0
    while due < stop:
        cycle, position = divmod(play, len(order))
        ep = order[position]
        for turn, (gap, demand, budget, _) in enumerate(material.window.episodes[ep][1]):
            due += gap / 1000
            if due >= stop or clock() >= stop:
                return rows
            prompt = play_prompt(material, ep, turn, cycle)
            if getattr(client, "features", None):
                body = request_body(client, material, ep, turn, prompt, budget,
                                    cycle=cycle, continuous=continuous)
            else:
                body = payload(client.model, prompt, budget, continuous=continuous)
            instrument(body, origin + (warmup or 0))
            meter = IntervalMeter(origin + warmup, stop) if warmup is not None else None
            wait = due - clock()
            if wait > 0:
                sleep(wait)
            start = clock()
            if start >= stop:
                return rows
            console.begin(client, start, due, lane)
            try:
                options = {"meter": meter} if meter is not None else {}
                first, tpot = client.post(body, demand, budget, start, **options)
                status = "ok"
            except Rejected as exc:
                first = tpot = None
                status = str(exc)
            end = clock()
            console.end(client, status, first, budget, lane)
            rows.append(dict(lane=lane, cycle=cycle, episode=ep, turn=turn,
                             due=due - origin, sent=start - origin, end=end - origin,
                             ttft_ms=first, tpot_ms=tpot, status=status,
                             interval_tokens=meter.tokens(budget) if meter and status == "ok" else None,
                             **observations(body, status)))
            if status != "ok":
                return rows
            due = end
        play += 1
    return rows


def steady(window, client, clients, warmup, seconds, continuous=False):
    assignments = lanes(window, clients)
    material = fidelity.materializer(client, window)
    material.prime()
    with futures.ThreadPoolExecutor(max_workers=clients) as pool:
        origin = time.perf_counter() + .25
        cutoff = origin + warmup + seconds
        telemetry.start(client, origin + warmup, seconds)
        work = [pool.submit(run_lane, material, client, n, order, origin, cutoff,
                            time.perf_counter, time.sleep, warmup, continuous)
                for n, order in enumerate(assignments)]
        rows = [row for future in work for row in future.result()]
        if all(r["status"] == "ok" for r in rows):
            time.sleep(max(0, cutoff - time.perf_counter()))
    telemetry.finish(client)
    return sorted(rows, key=lambda r: r["sent"])


def validate_lanes(window, rows, clients, stop, max_lag=100, timeout_s=None):
    """Check deterministic order, timing, errors and the per-lane cutoff."""
    orders = lanes(window, clients)
    states = [(0, 0, 0.0)] * clients
    for row in rows:
        measurement(window, row, timeout_s)
        lane = row["lane"]
        require(type(lane) is int and 0 <= lane < clients and states[lane] is not None,
                "invalid profile lane")
        play, turn, end = states[lane]
        order = orders[lane]
        cycle, pos = divmod(play, len(order))
        ep = order[pos]
        turns = window.episodes[ep][1]
        due = end + turns[turn][0] / 1000
        require(type(row["cycle"]) is int and (row["cycle"], row["episode"], row["turn"])
                == (cycle, ep, turn) and abs(row["due"] - due) < 1e-6 and row["sent"] < stop,
                "invalid profile order")
        if row["status"] != "ok":
            states[lane] = None
        elif turn + 1 == len(turns):
            states[lane] = (play + 1, 0, row["end"])
        else:
            states[lane] = (play, turn + 1, row["end"])
    missing, overdue = [], []
    for lane, state in enumerate(states):
        if state is None:
            continue  # Failed requests already invalidate the profile.
        play, turn, end = state
        if state == (0, 0, 0.0):
            missing.append(lane)
            continue
        order = orders[lane]
        next_ep = order[play % len(order)]
        due = end + window.episodes[next_ep][1][turn][0] / 1000
        lag_ms = (stop - due) * 1000
        if lag_ms > max_lag + 1e-6:
            overdue.append(dict(lane=lane, due_s=due, overdue_ms=round(lag_ms, 6)))
    return dict(missing_clients=missing, overdue_at_cutoff=overdue)


def audited_metrics(window, rows, clients, warmup, seconds, max_lag, distribution,
                    timeout_s):
    audit = validate_lanes(window, rows, clients, warmup + seconds, max_lag, timeout_s)
    result = metrics(window, rows, warmup, seconds, max_lag, distribution)
    result["dispatch_audit"] = audit
    result["all_phase_late"] += len(audit["overdue_at_cutoff"])
    if audit["missing_clients"] or audit["overdue_at_cutoff"]:
        result["valid"] = result["tpot_comparison_eligible"] = False
    return result


def metrics(window, rows, warmup, seconds, max_lag, distribution):
    """Score the half-open interval separately from the completed-request cohort."""
    stop = warmup + seconds
    counts = Counter()
    boundaries = {phase: dict(requests=0, output_budget=0, unresolved_requests=0,
                              unresolved_budget=0, measured_tokens=0)
                  for phase in ("start_only", "end_only", "both")}
    first, per_token, lags, durations = [], [], [], []
    starts = {}
    for row in rows:
        sent, end = row["sent"], row["end"]
        require(0 <= sent < stop and sent <= end and math.isfinite(end), "invalid profile clock")
        ok = row["status"] == "ok"
        counts["errors"] += not ok
        lag = (sent - row["due"]) * 1000
        counts["late"] += lag > max_lag
        ep, turn = row["episode"], row["turn"]
        key = (row["lane"], row["cycle"], ep)
        turns = window.episodes[ep][1]
        _, demand, budget, _ = turns[turn]
        before = sent < warmup
        drains = end >= stop
        counts["warmup"] += before
        counts["draining"] += drains
        if not before:
            counts["attempted"] += 1
            lags.append(lag)
            if turn == 0:
                starts[key] = sent

        # Completion belongs to the episode's clock even when the last
        # request started during warmup. Only fully contained episodes time.
        if ok and warmup <= end < stop and turn == len(turns) - 1:
            if key in starts:
                durations.append(1000 * (end - starts[key]))
            else:
                counts["carry"] += 1

        observed = row.get("interval_tokens")
        require(observed is None or (type(observed) is int and 0 <= observed <= budget),
                "invalid interval count")
        if before and end < warmup:
            require(observed in (None, 0), "tokens before measurement")
            continue
        if before or drains:
            phase = "both" if before and drains else "start_only" if before else "end_only"
            group = boundaries[phase]
            group["requests"] += 1
            group["output_budget"] += budget
            if not ok or observed is None:
                group["unresolved_requests"] += 1
                group["unresolved_budget"] += budget
            else:
                group["measured_tokens"] += observed
            continue
        if not ok:
            continue
        require(observed in (None, budget), "inconsistent interval count")
        counts["success"] += 1
        counts["input"] += demand
        counts["output"] += budget
        first.append(row["ttft_ms"])
        if budget > 1:
            counts["multi"] += 1
            per_token.append(row["tpot_ms"])

    lower = counts["output"] + sum(g["measured_tokens"] for g in boundaries.values())
    upper = lower + sum(g["unresolved_budget"] for g in boundaries.values())
    valid = counts["success"] > 0 and not counts["errors"] and not counts["late"]
    exact = lower if lower == upper and not counts["errors"] else None
    tpot = distribution(per_token)
    eligible = counts["multi"]
    return dict(valid=valid, warmup_requests=counts["warmup"], attempted=counts["attempted"],
                drained_after_cutoff=counts["draining"], successful_requests=counts["success"],
                all_phase_errors=counts["errors"], all_phase_late=counts["late"],
                completed_episodes=len(durations), carry_in_completions=counts["carry"],
                incomplete_starts=len(starts) - len(durations),
                completed_request_output_tokens=counts["output"],
                completed_request_output_tokens_per_second=round(counts["output"] / seconds, 3),
                completed_request_input_tokens_per_second=round(counts["input"] / seconds, 3),
                completed_requests_per_second=round(counts["success"] / seconds, 4),
                boundaries=boundaries, interval_output_tokens=exact,
                interval_output_tokens_per_second=exact / seconds if exact is not None else None,
                interval_output_tokens_lower=lower if not counts["errors"] else None,
                interval_output_tokens_upper=upper if not counts["errors"] else None,
                interval_output_tps_lower=lower / seconds if not counts["errors"] else None,
                interval_output_tps_upper=upper / seconds if not counts["errors"] else None,
                episode_ms=distribution(durations), ttft_ms=distribution(first), tpot_ms=tpot,
                tpot_eligible_requests=eligible, tpot_coverage=tpot["n"] / eligible if eligible else None,
                tpot_comparison_eligible=valid and eligible > 0 and tpot["n"] == eligible,
                dispatch_lag_ms=distribution(lags))


def profile(args, client, window, distribution):
    seconds = DURATIONS[args.duration]
    require(math.isfinite(args.warmup) and 0 < args.warmup <= 3600,
            "warmup must be positive and at most 3600 seconds")
    if getattr(args, "parallel_every", None) is not None:
        from .mixed import run_mixed
        return run_mixed(args, client, window, seconds, distribution)
    rows = steady(window, client, args.clients, args.warmup, seconds, args.continuous_usage)
    summary = audited_metrics(window, rows, args.clients, args.warmup, seconds,
                              args.max_lag_ms, distribution, args.timeout)
    return dict(mode="profile", scoring_version=SCORING_VERSION, clients=args.clients, duration_s=seconds,
                warmup_s=args.warmup, continuous_usage=args.continuous_usage,
                summary=summary, turns=rows)


def comparison(left, right, *, by_rate=False):
    """Use integral counts at equal durations and rates for untimed runs."""
    metric = "interval_output_tps" if by_rate else "interval_output_tokens"
    exact = "interval_output_tokens_per_second" if by_rate else "interval_output_tokens"
    allowed = left["valid"] and right["valid"]
    raw_valid = all(s.get("raw_valid", s["valid"]) for s in (left, right))
    if not raw_valid:
        verdict = "invalid"
    elif left[metric + "_lower"] > right[metric + "_upper"]:
        verdict = "left_higher"
    elif right[metric + "_lower"] > left[metric + "_upper"]:
        verdict = "right_higher"
    elif left[exact] is not None and left[exact] == right[exact]:
        verdict = "equal"
    else:
        verdict = "inconclusive"
    raw = verdict
    if raw_valid and not allowed:
        verdict = "inconclusive"
    return dict(valid=allowed, interval_throughput=verdict, raw_interval_throughput=raw,
                tpot_comparison_eligible=all(s["tpot_comparison_eligible"] for s in (left, right)),
                left=left, right=right)
