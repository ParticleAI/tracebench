"""TraceBench Agentic. Run an offline smoke test or a causal streaming benchmark."""
import argparse
import concurrent.futures as futures
import heapq
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from tracebench import calibration
from tracebench import console
from tracebench import experiment
from tracebench import planning
from tracebench import capacity
from tracebench import demand
from tracebench import diagnostics
from tracebench import gpu
from tracebench import sessions
from tracebench import scale
from tracebench import responses
from tracebench import targets
from tracebench import trials
from tracebench import fidelity
from tracebench import mixed
from tracebench import rebalance
from tracebench import telemetry
from tracebench.transport import instrument, Client, Rejected, payload, request_body, observations
from tracebench.workload import Materializer, SEED, VERSION, WINDOWS, require
from tracebench.editions import LIMITS, catalog, locality, select
from tracebench.profiles import DURATIONS, SCORING_VERSION, warmup_seconds, lanes, profile, audited_metrics, comparison
from tracebench.validation import number as finite_number, settings, load_settings, measurement, check_overlap
from tracebench.parallel import CASES, GRAPH_SHA, ForkSchedule, check_graphs, evaluate, graph


class Schedule:
    """Only successful completions can release a child. Times are seconds."""

    def __init__(self, window, rate):
        require(math.isfinite(rate) and 0.0001 <= rate <= 1e7, "invalid rate")
        self.window = window
        self.scale = 1000 * rate
        self.ready = [(start / self.scale, i, 0)
                      for i, (start, _) in enumerate(window.episodes)]
        heapq.heapify(self.ready)
        self.finished = self.skipped = 0

    def complete(self, episode, turn, end, ok):
        turns = self.window.episodes[episode][1]
        remaining = len(turns) - turn - 1
        if not ok:
            self.skipped += remaining
        elif remaining:
            gap = turns[turn + 1][0] / self.scale
            heapq.heappush(self.ready, (end + gap, episode, turn + 1))
        else:
            self.finished += 1


def smoke(window, full=False):
    """Run every dependency in virtual time. Full mode also builds every payload."""
    queue = Schedule(window, 1)
    tokens = Materializer(window)
    count = built = inputs = outputs = 0
    while queue.ready:
        due, episode, turn = heapq.heappop(queue.ready)
        _, demand, budget, _ = window.episodes[episode][1][turn]
        if full or count == 0:
            body = payload("offline", tokens.prompt(episode, turn), budget)
            request = json.loads(body)
            require(len(request["prompt"]) == demand and request["max_tokens"] == budget,
                    "wrong payload length")
            require(request["stream"] and request["ignore_eos"], "wrong stream settings")
            built += 1
        count += 1
        inputs += demand
        outputs += budget
        queue.complete(episode, turn, due + .001, True)
    require(queue.finished == len(window.episodes) and not queue.skipped, "incomplete smoke test")
    return dict(episodes=queue.finished, requests=count, payloads=built,
                input_tokens=inputs, output_tokens=outputs)


@dataclass(frozen=True)
class Turn:
    episode: int
    turn: int
    due: float
    sent: float
    end: float
    status: str
    ttft_ms: float | None
    tpot_ms: float | None
    spec_hist: list | None = None
    spec_source: str | None = None
    cached_tokens: int | None = None
    client_timing: dict | None = None


def send(client, materializer, origin, due, episode, turn):
    _, demand, budget, _ = materializer.window.episodes[episode][1][turn]
    prompt = materializer.prompt(episode, turn)
    body = request_body(client, materializer, episode, turn, prompt, budget)
    instrument(body, origin)
    start = time.perf_counter()
    console.begin(client, start, origin + due, episode)
    try:
        first, per_token = client.post(body, demand, budget, start)
        status = "ok"
    except Rejected as err:
        first = per_token = None
        status = str(err)
    end = time.perf_counter()
    console.end(client, status, first, budget, episode)
    return Turn(episode, turn, due, start - origin, end - origin,
                status, first, per_token, **observations(body, status))


def replay(window, client, rate, concurrency):
    """Wait for completions or the next arrival, whichever comes first."""
    require(1 <= concurrency <= 512, "concurrency must be in 1..512")
    return dispatch(window, client, Schedule(window, rate), concurrency)


def dispatch(window, client, schedule, concurrency):
    materializer = fidelity.materializer(client, window)
    materializer.prime()
    records = []
    active = set()
    with futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        telemetry.start(client)
        origin = time.perf_counter()
        while schedule.ready or active:
            while schedule.ready and len(active) < concurrency:
                if schedule.ready[0][0] > time.perf_counter() - origin:
                    break
                task = heapq.heappop(schedule.ready)
                active.add(pool.submit(send, client, materializer, origin, *task))
            delay = None
            if schedule.ready and len(active) < concurrency:
                delay = max(0.0, schedule.ready[0][0] - (time.perf_counter() - origin))
            if not active:
                time.sleep(delay)
                continue
            done, active = futures.wait(active, timeout=delay, return_when=futures.FIRST_COMPLETED)
            for future in done:
                row = future.result()
                records.append(row)
                schedule.complete(row.episode, row.turn, row.end, row.status == "ok")
    telemetry.finish(client)
    return records


def distribution(samples):
    values = sorted(x for x in samples if x is not None)
    result = {"n": len(values)}
    if values:
        for percent in (50, 90, 95, 99, 100):
            result[f"p{percent}"] = round(values[math.ceil(len(values) * percent / 100) - 1], 4)
    return result


def summarize(window, records, rate, max_lag):
    """Compute latencies from actual dispatches and successful episode boundaries."""
    require(math.isfinite(max_lag) and max_lag >= 0, "invalid lag threshold")
    status = Counter()
    loads, durations, firsts, per_token, lags = [], [], [], [], []
    rows = {(r.episode, r.turn): r for r in records}
    skipped = consumed = decoded = 0
    for ep, (start, turns) in enumerate(window.episodes):
        root = due = start / (1000 * rate)
        for pos, (_, _, budget, _) in enumerate(turns):
            row = rows.get((ep, pos))
            require(row is not None and abs(row.due - due) < 1e-6
                    and due <= row.sent + 1e-6 and row.sent <= row.end, "invalid causal timeline")
            consumed += 1
            status[row.status] += 1
            lags.append((row.sent - due) * 1000)
            if row.status != "ok":
                skipped += len(turns) - pos - 1
                break
            decoded += budget
            loads.append((row.end - row.sent) * 1000)
            firsts.append(row.ttft_ms)
            per_token.append(row.tpot_ms)
            if pos + 1 == len(turns):
                durations.append((row.end - root) * 1000)
            else:
                due = row.end + turns[pos + 1][0] / (1000 * rate)
    require(consumed == len(rows) == len(records), "unexpected dispatch")
    elapsed = max(r.end for r in records)
    late = sum(delay > max_lag for delay in lags)
    return dict(valid=len(durations) == len(window.episodes) and late == 0,
                completed_episodes=len(durations), episodes=len(window.episodes),
                attempted=consumed, skipped=skipped, outcomes=dict(status),
                elapsed_s=round(elapsed, 6), late_requests=late,
                successful_output_tokens=decoded,
                output_tokens_per_second=round(decoded / elapsed, 3),
                completed_episodes_per_hour=round(len(durations) * 3600 / elapsed, 3),
                episode_ms=distribution(durations), request_ms=distribution(loads),
                ttft_ms=distribution(firsts), tpot_ms=distribution(per_token),
                dispatch_lag_ms=distribution(lags))


def client_for(args, entry):
    capacity.policy(args)
    settings(entry, args.context_limit, args.timeout, args.max_lag_ms)
    token = os.environ.get("TRACEBENCH_API_KEY") if args.auth else None
    require(not args.auth or token, "set TRACEBENCH_API_KEY or omit --auth")
    client = Client(args.endpoint, args.model, token, args.timeout, host=getattr(args, "host", None))
    client.trial_index = getattr(args, "trial_index", 0)
    client.sweep_index = getattr(args, "sweep_index", 0)
    client.progress = console.Progress(args)
    gpu.configure(args, client)
    return fidelity.configure(args, client, token) if hasattr(args, "routing") else client


def save(file, result, args=None):
    if args is not None:
        result["metadata"] = args.metadata
    result["diagnostics"] = console.explain(result)
    json.dump(result, file, allow_nan=False, separators=(",", ":"))
    file.write("\n")
    console.show(args, result["summary"], lambda: console.result_table(result))
    if not result["summary"]["valid"] and not console.want_table(args):
        for hint in result["diagnostics"]:
            print("! " + hint, file=sys.stderr)
    return 0 if result["summary"]["valid"] else 1


def run_parallel(args):
    cases, windows = planning.parallel_windows(args)
    client = client_for(args, max((e for _, e in windows), key=lambda e: e["max_context"]))
    fidelity.preflight(client, (win for win, _ in windows))
    results = []
    settings_used = {"mode":"parallel"}
    fidelity.bind(settings_used, client)
    with responses.bridge(client), experiment.output(args.out) as file:
        for case, (win, _) in zip(cases, windows, strict=True):
            schedule = ForkSchedule(win, args.rate)
            rows = dispatch(win, client, schedule, args.concurrency)
            metrics = evaluate(win, schedule, rows, args.max_lag_ms, distribution)
            item = dict(case=case, summary=metrics, turns=[asdict(row) for row in rows])
            if settings_used.get("features", {}).get("spec"):
                fidelity.fill_budgets(win, item["turns"])
            if hasattr(client, "price"):
                fidelity.fill_budgets(win, item["turns"])
            fidelity.augment(settings_used, item, client)
            if not getattr(client, "chat", False):
                diagnostics.recorded(item, win)
            capacity.attach(args, settings_used, item, win, client)
            results.append(item)
        summary = dict(valid=all(r["summary"]["valid"] for r in results),
                       cases=[dict(case=r["case"], **r["summary"]) for r in results])
        return save(file, dict(selection=args.case, version=VERSION, sha256=GRAPH_SHA, seed=SEED,
                               rate=args.rate, concurrency=args.concurrency, timeout_s=args.timeout,
                               max_lag_ms=args.max_lag_ms, context_limit=args.context_limit,
                               summary=summary, results=results, **settings_used), args)


def run(args):
    window, entry = rebalance.selection(args)
    edition, win_id = args.edition, window.number
    plan = None
    window, arrivals = demand.configure(window, args)
    if args.command == "profile":
        lanes(window, args.clients)
        require(0 < args.warmup <= 3600, "invalid warmup")
        if getattr(args, "parallel_every", None) is not None:
            plan = mixed.Plan(window, edition, args.context_limit, args.clients, args.parallel_every)
    else:
        load_settings(args.rate, args.concurrency)
    client = client_for(args, entry)
    fidelity.preflight(client, [plan.selected if plan is not None else window])
    result = dict(version=VERSION, edition=edition, window=win_id, sha256=entry["sha256"],
                  seed=SEED, timeout_s=args.timeout, max_lag_ms=args.max_lag_ms,
                  context_limit=args.context_limit)
    if getattr(args, "mix", None) is not None:
        result["mix"] = args.mix
    if arrivals:
        result["arrivals"] = arrivals
    with responses.bridge(client), experiment.output(args.out) as file:
        if args.command == "profile":
            print(f"{args.clients} clients · {args.warmup:g}s warmup · {args.duration} profile",
                  file=sys.stderr, flush=True)
            result.update(profile(args, client, window, distribution))
        else:
            label = f"Mix ({len(window.episodes)} episodes)" if win_id == 0 else f"Window {win_id}"
            print(f"{label} · {entry['requests']:,} requests · "
                  f"{entry['output_tokens']:,} output tokens", file=sys.stderr, flush=True)
            records = replay(window, client, args.rate, args.concurrency)
            result.update(mode="recorded", rate=args.rate, concurrency=args.concurrency,
                          summary=summarize(window, records, args.rate, args.max_lag_ms),
                          turns=[asdict(row) for row in records])
        fidelity.bind(result, client)
        if result.get("features", {}).get("spec"):
            layout = plan.view if plan is not None else window
            fidelity.fill_budgets(layout, result["turns"])
        fidelity.augment(result, result, client)
        diagnostics.recorded(result, window, plan)
        capacity.attach(args, result, result, plan.view if plan is not None else window, client)
        return save(file, result, args)


def report(paths):
    """Pool observations across independent windows without averaging quantiles."""
    edition = None
    protocol = None
    seen = set()
    episodes, ttft, tpot, lag = [], [], [], []
    expected = failed = skipped = decoded = late = 0
    elapsed = 0.0
    perfs = []
    passed = True
    unconfirmed = []
    for path in paths:
        data = json.loads(path.read_bytes())
        require(data.get("mode", "recorded") == "recorded", "report expects recorded runs")
        label = data.get("edition", "full")
        require(edition is None or label == edition, "different editions")
        edition = label
        number = data["window"]
        require(number not in seen, "invalid window set")
        seen.add(number)
        window, entry = rebalance.saved(data, edition)
        if "arrivals" in data:
            require(data["rate"] == 1 and data["arrivals"], "inconsistent arrival settings")
            window = demand.shifted(window, data["arrivals"])
        require(data["version"] == VERSION and data["seed"] == SEED and
                data["sha256"] == entry["sha256"], "different release")
        keys = ("rate", "concurrency", "timeout_s", "max_lag_ms", "context_limit")
        params = {k: data[k] for k in keys}
        if "mix" in data:
            params["mix_sha256"] = entry["sha256"]
        params.update(fidelity.identity(data))
        params["slo"] = data.get("slo")
        params["arrivals"] = data.get("arrivals")
        settings(entry, params["context_limit"], params["timeout_s"], params["max_lag_ms"])
        load_settings(params["rate"], params["concurrency"])
        require(protocol is None or params == protocol, "different run settings")
        protocol = params
        for row in data["turns"]:
            measurement(window, row, params["timeout_s"])
        check_overlap(data["turns"], params["concurrency"])
        if data.get("features", {}).get("spec"):
            fidelity.fill_budgets(window, data["turns"])
        records = [Turn(**{k: v for k, v in r.items() if k != "output_budget"}) for r in data["turns"]]
        check = summarize(window, records, params["rate"], params["max_lag_ms"])
        missing_receipts = fidelity.recheck(data, check)
        capacity.recheck(data, check, window)
        if "performance" in check:
            perfs.append(check["performance"])
        if missing_receipts:
            unconfirmed.append(number)
        else:
            require(data["summary"] == check, "inconsistent result")
        passed &= check["valid"]
        elapsed += max(r.end for r in records)
        expected += len(window.episodes)
        skipped += check["skipped"]
        late += check["late_requests"]
        decoded += check["successful_output_tokens"]
        for row in records:
            lag.append(1000 * (row.sent - row.due))
            if row.status != "ok":
                failed += 1
                continue
            ttft.append(row.ttft_ms)
            tpot.append(row.tpot_ms)
            start, turns = window.episodes[row.episode]
            if row.turn == len(turns) - 1:
                episodes.append(1000 * row.end - start / params["rate"])
    require(bool(seen), "missing result files")
    return dict(version=VERSION, edition=edition, mode="recorded", windows=sorted(seen), full_suite=seen == set(WINDOWS),
                settings=protocol, unversioned_calibration_windows=sorted(unconfirmed),
                goodput=capacity.pool(perfs, passed),
                valid=passed and len(episodes) == expected and late == 0,
                episodes=expected, completed_episodes=len(episodes),
                failed=failed, skipped=skipped, late_requests=late,
                elapsed_s=round(elapsed, 6), episode_ms=distribution(episodes),
                ttft_ms=distribution(ttft), tpot_ms=distribution(tpot),
                dispatch_lag_ms=distribution(lag),
                output_tokens_per_second=round(decoded / elapsed, 3),
                completed_episodes_per_hour=round(len(episodes) * 3600 / elapsed, 3))


def compare(paths):
    """Recompute two matching profiles or scale runs from their request records."""
    require(len(paths) == 2, "compare expects two results")
    docs = [json.loads(path.read_bytes()) for path in paths]
    if all(d.get("features", {}).get("chat") for d in docs):
        require(docs[0]["features"].get("ttft_clock") == docs[1]["features"].get("ttft_clock"),
                "compare expects the same TTFT clock. Rerun both legs with the current runner.")
    if any(doc.get("mode") == "scale" for doc in docs):
        require(all(doc.get("mode") == "scale" for doc in docs), "compare expects matching modes")
        from tracebench import scale_audit
        return scale_audit.compare(docs, distribution)
    protocol = None
    scores = []
    for data in docs:
        require(data.get("mode") == "profile", "compare expects two timed profiles")
        require(type(data.get("scoring_version")) is int and data["scoring_version"] == SCORING_VERSION,
                "unsupported profile scoring version")
        window, entry = rebalance.saved(data, data["edition"])
        require(data["version"] == VERSION and data["seed"] == SEED and
                data["sha256"] == entry["sha256"], "different release")
        keys = ("window", "edition", "clients", "warmup_s", "duration_s", "timeout_s",
                "context_limit", "max_lag_ms", "continuous_usage")
        params = {k: data[k] for k in keys}
        if "mix" in data:
            params["mix_sha256"] = entry["sha256"]
        params.update(fidelity.identity(data))
        params["slo"] = data.get("slo")
        settings(entry, data["context_limit"], data["timeout_s"], data["max_lag_ms"])
        warmup, seconds = data["warmup_s"], data["duration_s"]
        require(finite_number(warmup) and 0 < warmup <= 3600 and type(seconds) is int
                and seconds in DURATIONS.values() and type(data["continuous_usage"]) is bool
                and type(data["clients"]) is int, "invalid profile settings")
        require(protocol is None or protocol == params, "different profile settings")
        protocol = params
        turns = data["turns"]
        require(isinstance(data["summary"], dict), "inconsistent result")
        if "mixed" in data:
            plan = mixed.Plan(window, data["edition"], data["context_limit"], data["clients"],
                              data["mixed"]["every"])
            require(plan.identity == data["mixed"], "inconsistent mixed workload")
            score = mixed.audit(plan, turns, warmup, seconds, data["max_lag_ms"],
                                data["timeout_s"], distribution)
        else:
            score = audited_metrics(window, turns, data["clients"], warmup, seconds,
                                    data["max_lag_ms"], distribution, data["timeout_s"])
        if data.get("features", {}).get("spec"):
            fidelity.fill_budgets(plan.view if "mixed" in data else window, turns)
        unconfirmed = fidelity.recheck(data, score)
        capacity.recheck(data, score, plan.view if "mixed" in data else window)
        if not unconfirmed:
            require(data["summary"] == score, "inconsistent result")
        scores.append(score)
    return dict(settings=protocol, goodput=capacity.compare(*scores), **comparison(*scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("calibrate", help="fit a speculative acceptance target")
    source = fit.add_mutually_exclusive_group(required=True)
    source.add_argument("--records", type=Path, help="local verification histogram JSONL")
    source.add_argument("--endpoint", help="send 18 synthetic coding probes to this chat URL")
    fit.add_argument("--model")
    fit.add_argument("--auth", action="store_true")
    host_help = "HTTP Host for a loopback http:// endpoint (hostname or hostname:port)"
    fit.add_argument("--host", help=host_help)
    fit.add_argument("--depth", type=int, required=True)
    fit.add_argument("--out", type=Path, required=True)
    chart = commands.add_parser("dashboard", help="write a self-contained interactive HTML report")
    chart.add_argument("files", nargs="*", type=Path)
    chart.add_argument("--out", type=Path, required=True)
    chart.add_argument("--edition", choices=LIMITS, default="full")
    targets.add(commands)
    session_list = commands.add_parser("sessions", help="inspect the independent session packs")
    session_list.add_argument("--source", choices=sessions.PACKS)
    admit = commands.add_parser("intake", help="deduplicate and gate complete multi-agent session streams")
    admit.add_argument("--minimum", type=int, default=200)
    admit.add_argument("--out", type=Path, required=True)
    capture = commands.add_parser("capture", help="compile structural lifecycle events from stdin")
    capture.add_argument("--out", type=Path, required=True)
    listing = commands.add_parser("list", help="show window sizes and required context")
    check = commands.add_parser("smoke", help="offline driver test in virtual time")
    check_src = check.add_mutually_exclusive_group()
    check_src.add_argument("--window", type=int, choices=WINDOWS)
    check_src.add_argument("--mix", type=Path, help="custom rebalanced mix JSON from rebalance")
    check.add_argument("--full", action="store_true", help="build and parse every numeric payload")
    mix_cmd = commands.add_parser("rebalance", help="greedily mix episodes to match target workload metrics")
    mix_cmd.add_argument("--edition", choices=LIMITS, default="256k")
    mix_cmd.add_argument("--windows", help="comma-separated subset of windows in 1..25 (default: all)")
    mix_cmd.add_argument("--episodes", type=int, default=80)
    mix_cmd.add_argument("--max-copies", type=int, default=3)
    mix_cmd.add_argument("--min-turns", type=int)
    mix_cmd.add_argument("--max-turns", type=int)
    mix_cmd.add_argument("--target-io-ratio", type=float)
    mix_cmd.add_argument("--target-cache-hit", type=float, help="within-episode reusable input %% (0..100), independent of server hits")
    mix_cmd.add_argument("--target-mean-isl", type=float)
    mix_cmd.add_argument("--target-mean-osl", type=float)
    mix_cmd.add_argument("--seed", type=int, default=SEED)
    mix_cmd.add_argument("--out", type=Path, required=True, help="new mix recipe JSON file")
    aggregate = commands.add_parser("report", help="pool results for distinct windows")
    aggregate.add_argument("results", nargs="+", type=Path)
    pair = commands.add_parser("compare", help="compare matching profiles or bundled scale runs")
    pair.add_argument("results", nargs="*", type=Path)
    pair.add_argument("--baseline", nargs="+", type=Path)
    pair.add_argument("--candidate", nargs="+", type=Path)
    pair.add_argument("--threshold", action="append", default=[], metavar="METRIC=PERCENT")
    pair.add_argument("--max-mix-tv", type=float, help="mark inconclusive above this mix distance (0..1)")
    pair.add_argument("--out", type=Path)
    describe = commands.add_parser("analyze", help="inspect workload mix, tails and replay diagnostics")
    describe.add_argument("result", type=Path)
    describe.add_argument("--out", type=Path)
    describe.add_argument("--limit", type=int, default=10)
    for cmd in (describe, pair, aggregate):
        cmd.add_argument("--format", choices=("table", "json", "auto"), default="auto")
    reproduce = commands.add_parser("reproduce", help="extract a causal replay plan from a slow request")
    reproduce.add_argument("result", type=Path)
    reproduce.add_argument("--out", type=Path, required=True)
    reproduce.add_argument("--row", type=int, help="zero-based row in turns")
    reproduce.add_argument("--before", type=float, default=0, help="additional competing seconds before dispatch")
    reproduce.add_argument("--after", type=float, default=0, help="additional competing seconds after completion")
    reproduce.add_argument("--max-requests", type=int, default=5000)
    for cmd in (describe, reproduce):
        cmd.add_argument("--metric", choices=("ttft", "latency", "tpot"), default="ttft")
        cmd.add_argument("--percentile", type=float, default=99)
        cmd.add_argument("--case", type=int, choices=CASES)
    recipes = commands.add_parser("presets", help="list named scale recipes")
    recipes.add_argument("--format", choices=("auto", "table", "json"), default="auto")
    analysis = commands.add_parser("locality", help="count shared opening prefixes by recency")
    analysis.add_argument("--tokens", type=int, default=4096)
    remote = argparse.ArgumentParser(add_help=False)
    capacity.arguments(remote)
    remote.add_argument("--gpu", help="poll nvidia-smi locally, using all or comma-separated device indices")
    remote.add_argument("--gpu-count", type=int)
    remote.add_argument("--gpu-hour-usd", type=float)
    remote.add_argument("--sweep", help="comma-separated client or concurrency levels")
    remote.add_argument("--trials", type=int, default=1)
    remote.add_argument("--history-turns", type=int, default=0, help="additional user/assistant pairs (0..16)")
    remote.add_argument("--tokenizer-url", help="independent HTTP(S) endpoint ending in /tokenize")
    remote.add_argument("--responses-mode", choices=("stateless", "stateful"),
                        help="ws(s)://.../v1/responses only (default stateless)")
    remote.add_argument("--chat-code", action="store_true", help="fit deterministic coding fragments with the served tokenizer")
    remote.add_argument("--chat-tools", action="store_true", help="add a synthetic tool exchange")
    remote.add_argument("--chat-overhead", type=int, help="known template cost instead of /tokenize probes")
    remote.add_argument("--routing", choices=("none", "session", "parent"), default="none")
    remote.add_argument("--spec-profile", type=Path, help="check observed draft acceptance against this target")
    remote.add_argument("--simulate-acceptance", action="store_true", help="enable per-request simulator controls")
    remote.add_argument("--max-tv", type=float, default=.05, help="maximum acceptance distribution distance")
    remote.add_argument("--metrics-url", help="independent Prometheus endpoint ending in /metrics")
    remote.add_argument("--metrics-interval", type=float, default=1)
    remote.add_argument("--endpoint", default=os.getenv("TRACEBENCH_ENDPOINT"), help="HTTP(S) completions or WS(S) /v1/responses URL")
    remote.add_argument("--model", default=os.getenv("TRACEBENCH_MODEL"))
    remote.add_argument("--host", help=host_help)
    remote.add_argument("--auth", action="store_true", help="use TRACEBENCH_API_KEY")
    remote.add_argument("--context-limit", type=int, default=os.getenv("TRACEBENCH_CONTEXT_LIMIT"))
    remote.add_argument("--out", type=Path, help="new JSON result file")
    remote.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    remote.add_argument("--max-lag-ms", type=float, default=100.0)
    remote.add_argument("--format", choices=("auto", "table", "json"), default="auto")
    remote.add_argument("--dry-run", action="store_true", help="resolve workload without network, GPU or writes")
    remote.add_argument("--resume", action="store_true", help="continue an identical interrupted trial set or sweep")
    remote.add_argument("--progress", action=argparse.BooleanOptionalAction, help="rolling status on stderr")
    remote.add_argument("--progress-interval", type=float, default=5, help="seconds between progress lines")
    for field in experiment.FIELDS:
        remote.add_argument("--" + field.replace("_", "-"), help="optional public experiment metadata")
    doctor = commands.add_parser("doctor", parents=[remote], help="probe an authorized endpoint with small synthetic requests")
    doctor.add_argument("--continuous-usage", action=argparse.BooleanOptionalAction,
                        help="probe cumulative HTTP usage (default on for HTTP)")
    replay_parser = commands.add_parser("replay", parents=[remote], help="execute a diagnostic replay plan")
    replay_parser.add_argument("plan", type=Path)
    replay_parser.add_argument("--concurrency", type=int, default=32)
    replay_parser.add_argument("--rate", type=float, default=1.0)
    scale.add_arguments(commands, remote)
    commands.add_parser("parallel-smoke", help="verify every fork, child and continuation offline")
    fork = commands.add_parser("parallel", parents=[remote], help="run independent fork/join cases")
    fork.add_argument("--case", required=True, choices=["all", *[k for k in LIMITS if k != "full"], *map(str, CASES)])
    fork.add_argument("--rate", type=float, default=1.0)
    fork.add_argument("--concurrency", type=int, default=32)
    live = commands.add_parser("run", parents=[remote], help="recorded arrivals or run --preset NAME",
                               epilog="For named workloads use run --preset NAME. See presets and scale --help.")
    live.add_argument("--rate", type=float, default=1.0, help="time compression factor")
    live.add_argument("--fano", type=float, help="variance / mean starts in an arrival window")
    live.add_argument("--fano-window", type=float, help="rate modulation window in seconds")
    live.add_argument("--step-burst-start", type=float)
    live.add_argument("--step-burst-duration", type=float)
    live.add_argument("--step-burst-mult", type=float)
    live.add_argument("--arrival-rps", "--arrival-rate", type=float, help="new episodes per second")
    live.add_argument("--burstiness", type=float, help="interarrival coefficient of variation, 1 = Poisson")
    live.add_argument("--arrival-seed", type=int, default=SEED)
    live.add_argument("--concurrency", type=int, default=32)
    timed = commands.add_parser("profile", parents=[remote], help="continuous warm, fixed-client load")
    timed.add_argument("--parallel-every", type=int, help="one measured fork segment every N jobs per client")
    timed.add_argument("--clients", type=int)
    timed.add_argument("--continuous-usage", action="store_true",
                       help="request cumulative usage with each streamed choice")
    timed.add_argument("--duration", choices=DURATIONS, required=True)
    timed.add_argument("--warmup", type=warmup_seconds, default=60.0,
                       help="warmup before measurement, e.g. 4, 4s or 1m (default 60s)")
    for cmd in (live, timed):
        src = cmd.add_mutually_exclusive_group(required=True)
        src.add_argument("--window", type=int, choices=WINDOWS)
        src.add_argument("--mix", type=Path, help="custom rebalanced mix JSON from rebalance")
    for cmd in (live, timed, listing, check, analysis):
        cmd.add_argument("--edition", choices=LIMITS, default=None if cmd in (live, timed, check) else "full")
    args = parser.parse_args(planning.expand(sys.argv[1:]))
    if getattr(args, "mix", None) is not None:
        require(getattr(args, "parallel_every", None) is None, "invalid mix option: --parallel-every requires --window")
        args.mix = json.loads(args.mix.read_bytes())
        require(isinstance(args.mix, dict) and args.mix.get("edition") in LIMITS, "invalid mix edition")
        require(args.edition in (None, args.mix["edition"]), "invalid mix: --edition conflicts with recipe")
        args.edition = args.mix["edition"]
    elif args.command in ("run", "profile", "smoke") and args.edition is None:
        args.edition = "full"
    if args.command in ("profile", "parallel", "scale", "run", "doctor", "replay"):
        args.metadata = experiment.metadata(args)
        if args.command == "doctor":
            if args.endpoint and not args.endpoint.rstrip("/").endswith(("/completions", "/responses")):
                args.endpoint = args.endpoint.rstrip("/") + "/v1/completions"
            require(args.endpoint and not args.dry_run and not args.sweep and args.trials == 1
                    and not args.resume, "doctor requires --endpoint and one live probe")
        if args.command == "replay":
            require(not args.resume and not args.sweep and args.trials == 1, "replay expects a single diagnostic run")
        if not args.dry_run and args.command != "doctor":
            if getattr(args, "preset", None) and not args.out and not args.resume:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                args.out = Path(f"tracebench-{args.preset}-{stamp}.json")
                print(f"Results file  {args.out}", file=sys.stderr)
            if not (args.endpoint and args.model and args.context_limit and args.out):
                parser.error("live runs require --endpoint, --model, --context-limit and --out")
        if args.resume and not (args.sweep or args.trials > 1):
            parser.error("--resume needs --sweep or --trials")
        if args.command == "scale" and not args.source:
            parser.error("scale needs --source or --preset")
        if args.dry_run and args.resume:
            parser.error("use --dry-run for planning or --resume for execution")
        if args.command == "scale" and args.preset:
            require(planning.PRESETS[args.preset]["source"] == args.source,
                    "invalid selection. Choose either the preset source or an explicit source")
    return invoke(args)


def invoke(args):
    if args.command == "presets":
        console.show(args, planning.PRESETS, lambda: "\n".join(
            f"{name:<16}" + "  ".join(f"{k}={v}" for k, v in defaults.items())
            for name, defaults in planning.PRESETS.items()))
        return 0
    if args.command == "doctor":
        return planning.doctor(args, client_for)
    if args.command in ("reproduce", "replay"):
        from tracebench import reproducer
        return reproducer.command(args, client_for, distribution, save, compare, report)
    if args.command == "analyze":
        from tracebench import insights
        return insights.command(args, compare, report)
    if getattr(args, "dry_run", False):
        return planning.dry_run(args)
    if (getattr(args, "sweep", None) or getattr(args, "trials", 1) > 1) and not hasattr(args, "checkpoint"):
        planning.validate_batch(args)
        args.checkpoint = experiment.checkpoint(args)
        if args.checkpoint.reuse(args.out):
            doc = json.loads(args.out.read_bytes())
            summary = doc["summary"]
            if doc["mode"] == "sweep":
                summary = dict(summary, dimension=doc["dimension"], levels=[p["level"] for p in doc["points"]])
            console.show(args, summary, lambda: console.result_table(doc))
            return int(not doc["summary"]["valid"])
        code = invoke(args)
        args.checkpoint.record(args.out)
        return code
    if getattr(args, "sweep", None) is not None:
        return demand.sweep(args, invoke)
    if args.command == "profile":
        require(args.clients is not None, "specify --clients or --sweep")
    if getattr(args, "trials", 1) != 1:
        return trials.repeat(args, invoke)
    if args.command == "dashboard":
        from tracebench import dashboard
        return dashboard.render(args)
    if args.command == "targets":
        return targets.run(args)
    if args.command == "sessions":
        selected = [args.source] if args.source else sessions.PACKS
        print(json.dumps({s: sessions.inspect(s) for s in selected}, indent=2))
        return 0
    if args.command == "intake":
        print(json.dumps(sessions.intake(sys.stdin, args.out, args.minimum), indent=2))
        return 0
    if args.command == "capture":
        print(json.dumps(sessions.capture(sys.stdin, args.out), indent=2))
        return 0
    if args.command == "scale":
        return scale.run(args, client_for, distribution, save)
    if args.command == "calibrate":
        return calibration.calibrate(args)
    if args.command == "parallel-smoke":
        print(json.dumps(check_graphs(), indent=2))
        return 0
    if args.command == "parallel":
        return run_parallel(args)
    if args.command == "compare":
        from tracebench import paired
        return paired.command(args, compare, report)
    if args.command == "report":
        result = report(args.results)
        console.show(args, result, lambda: console.result_table(dict(mode="report", summary=result)))
        return 0 if result["valid"] else 1
    if args.command == "rebalance":
        doc = rebalance.rebalance(
            edition=args.edition,
            windows=args.windows,
            episodes=args.episodes,
            max_copies=args.max_copies,
            min_turns=args.min_turns,
            max_turns=args.max_turns,
            target_io_ratio=args.target_io_ratio,
            target_cache_hit=args.target_cache_hit,
            target_mean_isl=args.target_mean_isl,
            target_mean_osl=args.target_mean_osl,
            seed=args.seed,
        )
        experiment.write(args.out, doc)
        print(json.dumps(dict(sha256=doc["sha256"], edition=doc["edition"],
                              targets=doc["targets"], achieved=doc["achieved"]), indent=2))
        return 0
    if args.command == "locality":
        print(json.dumps(locality(args.edition, args.tokens), indent=2))
        return 0
    if args.command in ("run", "profile"):
        return run(args)
    if args.command == "list":
        print("window  episodes  requests  max_context     input_tokens   output_tokens")
        for row in catalog(args.edition):
            print("{window:6d} {episodes:9,d} {requests:9,d} {max_context:12,d} "
                  "{input_tokens:16,d} {output_tokens:15,d}".format(**row))
    else:
        if args.mix is not None:
            win, entry = rebalance.selection(args)
            totals = smoke(win, args.full)
            print(json.dumps(dict(edition=entry["edition"], mix=entry["sha256"], **totals), indent=2))
            return 0
        totals = Counter()
        for index in ([args.window] if args.window else WINDOWS):
            totals.update(smoke(select(index, args.edition)[0], args.full))
        print(json.dumps(dict(edition=args.edition, **totals), indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Interrupted. Completed sweep and trial legs can be reused with --resume.")
    except FileExistsError:
        sys.exit("Output already exists. Choose a new file.")
    except FileNotFoundError:
        sys.exit("Check the input path and create the output directory before running.")
    except (ValueError, OSError, KeyError, AttributeError, TypeError, IndexError, ZeroDivisionError, OverflowError) as error:
        hints = ("checkpoint", "--whole-only", "--coding-only", "--min-inflight-children",
                 "select window", "session is", "use context limit", "too many clients", "topology selection",
                 "one-pass audit", "use --input", "insufficient concurrency", "sweep requires", "supply step",
                 "client warmup", "prefix priming", "child model", "chat child", "unavailable client",
                 "invalid serving", "invalid context", "invalid preflight", "doctor ", "replay ", "metadata ", "invalid progress", "invalid trial",
                 "analysis ", "paired ", "threshold ", "invalid GPU", "invalid context", "context limit",
                 "invalid profile", "invalid client", "invalid selection",
                 "Responses ", "invalid endpoint", "invalid --host", "window needs ", "set TRACEBENCH", "remote endpoints require",
                 "invalid window set", "different run settings", "inconsistent result",
                 "clients must", "different editions", "report expects", "invalid warmup",
                 "concurrency below", "prefix depth must", "invalid rate", "invalid load settings", "invalid SLO", "SLO", "inconsistent performance",
                 "different profile settings", "different scale settings", "invalid scale", "inconsistent scale",
                 "compare expects", "invalid timeout",
                 "invalid TTFT", "invalid TPOT", "latency exceeds timeout", "observed overlap", "invalid lag threshold",
                 "parallel interval", "no parallel cases", "mixed peak", "simulation requires",
                 "history requires", "coding chat", "chat options", "chat tokenizer", "chat template", "invalid tokenizer",
                 "missing histogram", "missing calibration", "invalid draft", "auxiliary endpoint",
                 "invalid mix", "no eligible", "only ", "invalid calibration", "specify --clients", "burstiness", "use --rate", "invalid arrival", "invalid sweep", "invalid metrics", "output exists")
        if type(error) is ValueError and error.args and str(error).startswith(hints):
            sys.exit(str(error))
        sys.exit("Invalid arguments, unreadable data or failed check. Run verify.py and check --help.")
