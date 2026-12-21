"""Offline workload plans and small opt-in live compatibility checks."""
import copy
import json
import math
import os
import re
import subprocess
import time
from types import SimpleNamespace

from . import capacity
from . import console
from . import demand
from . import fidelity
from . import gpu
from . import mixed
from . import profiles
from . import responses
from . import scale
from . import telemetry
from . import transport
from .editions import LIMITS
from . import rebalance
from .parallel import CASES, graph
from .validation import load_settings, settings
from .workload import Window, require

PRESETS = {
    "agentic": dict(source="window", window=1, edition="256k", clients=4, seconds=60, rate=1),
    "multi-agent": dict(source="particle", whole_only=True, min_inflight_children=2,
                        clients=2, seconds=60, rate=1),
    "long-context": dict(source="pressure", clients=2, seconds=60, rate=1),
    "quick": dict(source="window", window=24, edition="256k", clients=1, seconds=0, rate=1000),
}


def duration(value):
    match = re.fullmatch(r"([0-9]+)([sm]?)", value)
    if not match:
        raise ValueError("expected seconds or minutes")
    return int(match[1]) * (60 if match[2] == "m" else 1)


def expand(argv):
    """Use real scale flags as defaults. Explicit flags always win."""
    argv = list(argv)
    if not argv or argv[0] not in ("run", "scale"):
        return argv
    keys = {arg.split("=", 1)[0] for arg in argv}
    if "--preset" not in keys:
        return argv
    i = next(i for i, a in enumerate(argv) if a.split("=", 1)[0] == "--preset")
    name = argv[i].split("=", 1)[1] if "=" in argv[i] else next(iter(argv[i+1:]), None)
    if name not in PRESETS:
        return ["scale", *argv[1:]]
    defaults = []
    for key, value in PRESETS[name].items():
        flag = "--" + key.replace("_", "-")
        if flag in keys or (key == "seconds" and keys & {"--duration", "--all-sessions"}):
            continue
        if key == "clients" and "--sweep" in keys:
            continue
        defaults.append(flag)
        if value is not True:
            defaults.append(str(value))
    return ["scale", *defaults, *argv[1:]]


def context(args):
    if args.context_limit is not None:
        return args.context_limit
    return 1048576


def common(args):
    """Local checks, with no endpoint probes or GPU commands."""
    capacity.policy(args)
    settings({"max_context": 1}, context(args), args.timeout, args.max_lag_ms)
    gpu.configure(args, SimpleNamespace())
    if args.metrics_url:
        telemetry.Monitor(args.metrics_url, args.metrics_interval)
    if args.endpoint:
        target = transport.parse_endpoint(args.endpoint)
        ws = responses.enabled(args.endpoint)
        chat = ws or target.path.endswith("/chat/completions")
        transport.host_header(target, args.host)
        require(chat or not (args.chat_tools or args.chat_code or args.chat_overhead is not None
                             or args.tokenizer_url or args.history_turns), "chat options need chat or Responses")
        require(ws or not args.responses_mode, "Responses mode needs a WebSocket endpoint")
        if args.tokenizer_url:
            require(args.chat_overhead is None, "invalid tokenizer options. Choose automatic or fixed overhead")
            transport.tokenizer_target(args, None)
        if args.chat_overhead is not None:
            require(not args.history_turns and not args.chat_code and args.chat_overhead >= 0,
                    "invalid tokenizer settings for fixed overhead")
        if ws:
            require(not args.spec_profile and not getattr(args, "continuous_usage", None),
                    "Responses requires terminal usage and no speculative controls")
            require(args.responses_mode != "stateful" or
                    (args.chat_overhead is None and not getattr(args, "child_model", None)),
                    "Responses stateful mode requires automatic tokenizer probes and one model")
    require(math.isfinite(args.progress_interval) and args.progress_interval >= .1, "invalid progress interval")
    require(not args.simulate_acceptance or args.spec_profile, "simulation requires --spec-profile")
    if args.spec_profile:
        fidelity.Features(args, None)
    require(0 <= args.history_turns <= 16, "history requires 0 to 16 turns")


def counts(turns):
    calls = inputs = outputs = peak = 0
    for _, n, b, *_ in turns:
        calls += 1
        inputs += n
        outputs += b
        peak = max(peak, n+b)
    return dict(requests=calls, input_tokens=inputs, output_tokens=outputs, peak_context=peak)


def parallel_windows(args):
    cases = [i for i in CASES if args.case == "all" or str(i) == args.case or
             (args.case in LIMITS and graph(i)[1]["max_context"] <= LIMITS[args.case])]
    require(cases, "no parallel cases fit this context")
    windows = [graph(case) for case in cases]
    require(max(len(w.episodes) - 1 for w, _ in windows) <= args.concurrency <= 512,
            "concurrency below branch count or above limit")
    require(.0001 <= args.rate <= 1e7, "invalid rate")
    return cases, windows


def point(args):
    common(args)
    command = args.command
    limit = context(args)
    args.context_limit = limit
    estimate = seconds = 0
    warnings = []
    if args.responses_mode == "stateful" and args.chat_tools:
        warnings.append(responses.TOOL_RESET_HINT)
    if command == "scale":
        _, source, _ = scale.prepare(args, lambda *_: SimpleNamespace())
        jobs = len(source)
        selected = source
        seconds = args.seconds
        if not seconds and not args.all_sessions:
            selected = source[:args.clients]
        per_job = [counts(g.turn(t) for t in g.order) for _, g in selected]
        if not seconds and not args.all_sessions and args.clients > jobs:
            per_job = [per_job[i % jobs] for i in range(args.clients)]
        plan = {k: sum(r[k] for r in per_job) for k in ("requests", "input_tokens", "output_tokens")}
        plan["peak_context"] = max(r["peak_context"] for r in per_job)
        plan["eligible_jobs"] = jobs
        plan["selected_jobs"] = len(per_job)
        plan["source"] = args.source
        plan["clients"] = args.clients
        plan["connections"] = args.connections
        plan["continuous_usage"] = args.continuous_usage
        if args.clients > jobs:
            warnings.append("Clients repeat selected jobs. Repetitions do not add independent histories.")
        if args.clients > args.connections:
            warnings.append("Fewer connection slots than clients. Inspect client-side dispatch lag.")
        if args.warmup_turns or args.mid_session:
            warnings.append("Selection totals are for complete source jobs before the mid-session cut or warmup.")
        costs = {}
        for w, _ in selected:
            nodes = sum(n for _, n in w.window.nodes) * 6
            costs[id(w)] = nodes if args.source == "pressure" else min(nodes, w.material.limit)
        estimate = sum(costs.values())
        if args.source == "pressure":
            estimate += min(128 << 20, min(args.clients, args.connections) * plan["peak_context"] * 6)
            warnings.append("Pressure sections do not earn episode goodput.")
        if args.source == "sections":
            warnings.append("Fork sections do not earn episode goodput.")
        fixed = not seconds and not (args.mid_session or args.warmup_turns)
    else:
        if command == "parallel":
            cases, pairs = parallel_windows(args)
            wins = [win for win, entry in pairs]
            jobs = len(cases)
        else:
            win, entry = rebalance.selection(args)
            win, _ = demand.configure(win, args)
            wins = [win]
            if command == "profile":
                require(args.clients is not None, "specify --clients or --sweep")
                profiles.lanes(win, args.clients)
                seconds = profiles.DURATIONS[args.duration]
                if args.parallel_every is not None:
                    p = mixed.Plan(win, args.edition, limit, args.clients, args.parallel_every)
                    wins = [p.selected]
                    estimate = sum(n*6 for w in [win, *(g[0] for g in p.graphs.values())] for _, n in w.nodes)
            else:
                load_settings(args.rate, args.concurrency)
        if not estimate:
            estimate = max(sum(n*6 for _, n in w.nodes) for w in wins)
        plan = counts(t for w in wins for _, ts in w.episodes for t in ts)
        plan["eligible_jobs"] = jobs if command == "parallel" else len(wins[0].episodes)
        plan["selected_jobs"] = plan["eligible_jobs"]
        plan["source"] = "parallel" if command == "parallel" else "window"
        plan["clients"] = getattr(args, "clients", None) or args.concurrency
        if command != "parallel":
            plan.update(window=win.number, edition=args.edition)
            if getattr(args, "mix", None) is not None:
                plan.update(source="mix", mix_sha256=entry["sha256"])
        if command == "run":
            plan["last_scheduled_start_s"] = max(s for s, _ in win.episodes)/(1000*args.rate)
        settings({"max_context": plan["peak_context"]}, limit, args.timeout, args.max_lag_ms)
        fixed = command != "profile"
    plan["transport"] = ("unspecified" if not args.endpoint else "responses" if responses.enabled(args.endpoint)
                         else "chat" if args.endpoint.endswith("/chat/completions") else "numeric")
    if getattr(args, "session", None) is not None:
        plan["session"] = args.session
    if command == "scale":
        plan.update(seed=args.seed, rate=args.rate, mid_session=args.mid_session, warmup_turns=args.warmup_turns,
                    filters=dict(topology=args.topology, min_inflight_children=args.min_inflight_children,
                                 coding_only=args.coding_only, whole_only=args.whole_only, long_context=args.long_context))
        if args.source == "window":
            plan.update(window=args.window, edition=args.edition)
        elif args.source in ("particle", "pressure", "reference", "sections", "cohort"):
            plan["eligible_ordinals"] = sorted(w.index for w, _ in source)
        if args.source == "particle":
            plan["continuations"] = sum(g.continuation for _, g in source)
            plan["episode_candidates"] = jobs - plan["continuations"]
    if args.chat_overhead is not None:
        require(args.chat_overhead >= 0, "invalid tokenizer overhead")
        if command == "scale":
            smallest = min(g.turn(t)[1] for _, g in source for t in g.order)
        else:
            smallest = min(t[1] for w in wins for _, turns in w.episodes for t in turns)
        require(smallest >= args.chat_overhead + 6, "chat template exceeds input budget")
    if not fixed:
        warnings.append("Catalog totals only. Actual requests and tokens depend on service speed.")
    plan.update(budget="fixed" if fixed else "catalog", context_limit=limit, measured_s=seconds or None,
                warmup_s=getattr(args, "warmup", None), estimated_cache_mib=round(estimate/(1 << 20), 2),
                warnings=warnings)
    return plan


def validate_batch(args):
    """Catch impossible levels before spending server time on a smaller leg."""
    leg = copy.copy(args)
    if args.sweep:
        field, levels = demand.sweep_levels(args)
        setattr(leg, field, max(levels))
    point(leg)


def dry_run(args):
    require(1 <= args.trials <= 100, "invalid trial count")
    field, levels = demand.sweep_levels(args) if args.sweep else (None, [None])
    points = []
    for level in levels:
        leg = copy.copy(args)
        if field:
            setattr(leg, field, level)
        points.append(point(leg))
    seconds = sum((v["measured_s"] or 0) + (v["warmup_s"] or 0) for v in points)*args.trials
    price = args.gpu_hour_usd
    cost = seconds*args.gpu_count*price/3600 if seconds and price is not None else None
    exact = all(v["budget"] == "fixed" for v in points)
    totals = {k: sum(q[k] for q in points)*args.trials if exact else None
              for k in ("input_tokens", "output_tokens", "requests")}
    data = dict(mode="dry-run", workload=args.command, preset=getattr(args, "preset", None),
                network_requests=0, legs=len(points)*args.trials, trials=args.trials, points=points,
                total=totals, scheduled_seconds=seconds or None, estimated_gpu_usd=cost,
                context_assumed=args.context_limit is None)
    lines = [f"OFFLINE PLAN  ·  {data['legs']} leg(s)  ·  zero network requests"]
    for p in points:
        label = f"{p['source']} {p['window']} ({p['edition']})" if "window" in p else p["source"]
        lines += [f"{label}  ·  {p['clients']} clients  ·  {p['eligible_jobs']} eligible jobs",
                  f"  selected {p['selected_jobs']}   limit {p['context_limit']:,}   transport {p['transport']}",
                  f"  {p['budget']}   {p['requests']:,} calls   {p['input_tokens']:,} in   {p['output_tokens']:,} out",
                  f"  peak context {p['peak_context']:,}   estimated client cache {p['estimated_cache_mib']:g} MiB"]
        lines.extend("  ! " + w for w in p["warnings"])
    if seconds:
        lines.append(f"Scheduled time {seconds:g} s   estimated GPU cost (USD) {console.number(cost)}")
    if data["context_assumed"]:
        lines.append("! Assuming full context for planning. Set --context-limit to your actual server limit.")
    console.show(args, data, "\n".join(lines))
    return 0


def doctor(args, make_client):
    """No large-context stress test. Never echo URLs, credentials, model names or raw errors."""
    if args.out is not None and (args.out.exists() or args.out.is_symlink()):
        raise FileExistsError
    checks = {}
    token = os.environ.get("TRACEBENCH_API_KEY") if args.auth else None
    require(not args.auth or token, "set TRACEBENCH_API_KEY or omit --auth")
    target = transport.parse_endpoint(args.endpoint)
    limit = None
    host = getattr(args, "host", None)
    ws = responses.enabled(args.endpoint)
    if args.continuous_usage is None:
        args.continuous_usage = not ws
    for ending in ("/v1/chat/completions", "/v1/completions", "/v1/responses"):
        if target.path.endswith(ending):
            try:
                url = target._replace(path=target.path[:-len(ending)] + "/v1/models").geturl()
                info = json.loads(transport.fetch(url, "/models", token=token, host=host, timeout=5))
                candidates = [m for m in info["data"] if isinstance(m.get("id"), str) and m["id"]]
                if not args.model and len(candidates) == 1:
                    args.model = candidates[0]["id"]
                chosen = next((m for m in candidates if m["id"] == args.model), {})
                limit = next((chosen[k] for k in ("max_model_len", "context_length", "max_context_length")
                              if type(chosen.get(k)) is int and chosen[k] > 0), None)
                checks["model_catalog"] = "pass" if chosen else "unknown"
            except (ValueError, OSError, AttributeError, TypeError, KeyError) as exc:
                status = re.search(r"returned HTTP ([0-9]{3})", str(exc))
                checks["model_catalog"] = "http_" + status[1] if status else "unavailable"
            break
    if args.context_limit is None:
        args.context_limit = limit or 4096
    require(args.context_limit > 0, "doctor requires a positive context limit")
    notes = []
    ok = True
    if ws and args.responses_mode == "stateful" and args.chat_tools:
        notes.append(responses.TOOL_RESET_HINT)
    if not args.model:
        notes.append("Specify --model. Automatic selection needs one model in /v1/models.")
        ok = False
    if limit and args.context_limit > limit:
        notes.append("Requested context exceeds the advertised model limit.")
        ok = False
    if args.gpu:
        try:
            indices = [] if args.gpu == "all" else [int(v) for v in args.gpu.split(",")]
            devices = gpu.read(indices)
            checks["gpu_devices"] = devices["devices"]
        except (ValueError, OSError, IndexError, subprocess.SubprocessError):
            ok = False
            checks["gpu_devices"] = "unavailable"
            notes.append("Check local nvidia-smi access and device indices.")
    if args.metrics_url:
        try:
            telemetry.parse(transport.fetch(args.metrics_url, "/metrics", timeout=3))
            checks["metrics"] = "pass"
        except (ValueError, OSError, OverflowError):
            checks["metrics"] = "failed"
            notes.append("Check --metrics-url and the metrics format. No inference key is sent.")
            ok = False
    calls = []
    if args.model:
        try:
            client = make_client(args, {"max_context": 1})
            chat = getattr(client, "chat", False)
            checks["tokenizer"] = ("fixed" if args.chat_overhead is not None else "pass") if chat else "unused"
            opts = client.features.settings if chat else {}
            overhead = max(opts.get("history_overheads", [opts.get("chat_overhead", 0)]))
            size = max(256, 64*math.ceil((overhead + 64)/64))
            require(size <= 4096 and size + 8 <= args.context_limit, "doctor probe needs more context")
            count = 2 if ws and args.responses_mode == "stateful" else 1
            require(size*count + 8 <= args.context_limit, "doctor probe needs more context")
            window = Window(1, 1, [[-1, size], [0, size]],
                            [[0, [[0, size*(i+1), 8, i] for i in range(count)]]])
            mat = fidelity.materializer(client, window)
            with responses.bridge(client):
                for i in range(count):
                    n = (i+1)*size
                    body = transport.request_body(client, mat, 0, i, mat.prompt(0, i), 8, continuous=args.continuous_usage)
                    start = time.perf_counter()
                    meter = transport.IntervalMeter(start, math.inf)
                    transport.instrument(body, start)
                    first, _ = client.post(body, n, 8, start, meter=meter)
                    timing = body.observations.get("client_timing", {})
                    calls.append(dict(input_tokens=n, output_tokens=8, ttft_ms=round(first, 3),
                                      continued=timing.get("ws_continued", False)))
                    checks["continuous_usage"] = "terminal_only" if not args.continuous_usage else (
                        "pass" if meter.tokens(8) == 8 else "unavailable")
            if count == 2:
                require(calls[-1]["continued"], "doctor continuation reset instead of reusing the socket")
            checks["stream_and_fixed_budget"] = "pass"
            checks["authentication"] = "accepted" if token else "unauthenticated"
            checks["transport"] = ("websocket" if ws else "chat" if chat else "numeric")
            if ws:
                checks["continuation"] = "pass" if count == 2 else "not_requested"
            if checks["continuous_usage"] == "unavailable":
                notes.append("Per-choice counts were unavailable. Timed throughput may have bounds.")
        except transport.Rejected as exc:
            checks["stream_and_fixed_budget"] = str(exc)
            notes.append(console.HINTS.get(str(exc), "Check streaming support, usage and ignore_eos."))
            ok = False
        except (ValueError, OSError) as exc:
            ok = False
            reason = str(exc)
            notes.append(reason if reason.startswith(("auxiliary endpoint", "invalid tokenizer", "Responses ",
                                                       "doctor ", "chat ", "invalid --host")) else
                         "Check endpoint configuration, tokenization and context size.")
            checks["preflight"] = "failed"
    if not limit:
        notes.append("Context limit unverified. Check the server configuration before a large run.")
    data = dict(mode="doctor", valid=ok, checks=checks, advertised_context=limit, probes=calls, notes=notes)
    lines = ["DOCTOR  ·  " + ("PASS" if ok else "FAILED"), *[f"{k:<30} {v}" for k, v in checks.items()],
             f"Advertised context  {console.number(limit)}", *["! " + n for n in notes]]
    console.show(args, data, "\n".join(lines))
    if args.out:
        from . import experiment
        experiment.write(args.out, data)
    return 0 if ok else 1
