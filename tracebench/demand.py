"""Independent open-loop start times and explicit client/concurrency sweeps."""
from . import capacity
import copy
import hashlib
from . import console
from . import experiment
import json
import math
import random
import sys

from .workload import require, SEED


def cox(count, spec):
    """Generate arrival times for a fixed number of sessions."""
    rate, factor = spec["sessions_per_second"], spec["fano"]
    width = spec["window_s"]
    begin, duration, mult = spec["step"]
    require(all(type(x) in (float, int) and math.isfinite(x)
                for x in (factor, width, begin, duration, mult)) and
            1 <= factor <= 10000 and .1 <= width <= 86400 and
            0 <= begin and 0 <= duration and 0 < mult <= 10000,
            "invalid arrival modulation")
    rng = random.Random(spec["seed"])
    edges = (begin, begin + duration) if duration and mult != 1 else ()
    t = 0.0
    result = []
    for _ in range(1000000):
        end = min([e for e in edges if e > t] + [t + width])
        local = rate * (mult if begin <= t < begin + duration else 1)
        if factor > 1.0001:
            shape = local * (end - t) / (factor - 1)
            local = rng.gammavariate(shape, local / shape)
        if local > 0:
            cursor = t
            while True:
                cursor += rng.expovariate(local)
                if cursor >= end:
                    break
                result.append(cursor)
                if len(result) == count:
                    return result
        t = end
    raise ValueError("arrival plan too sparse")


def shifted(window, spec):
    if not spec:
        return window
    rate, cv, seed = spec["sessions_per_second"], spec["gap_cv"], spec["seed"]
    require(type(seed) is int and type(rate) in (int, float) and type(cv) in (int, float)
            and .0001 <= rate <= 1000000 and (cv == 0 or .0001 <= cv <= 10), "invalid arrival settings")
    order = sorted(range(len(window.episodes)), key=lambda i: window.episodes[i][0])
    if "fano" in spec:
        arrivals = cox(len(order), spec)
    else:
        rng = random.Random(seed)
        arrivals = [0.0]
        for _ in order[1:]:
            gap = rng.gammavariate(1 / cv**2, cv**2 / rate) if cv else 1 / rate
            arrivals.append(arrivals[-1] + gap)
    times = {i: sec * 1000 for i, sec in zip(order, arrivals, strict=True)}
    result = copy.copy(window)
    object.__setattr__(result, "episodes", [[times[i], turns] for i, (_, turns) in enumerate(window.episodes)])
    return result


def configure(window, args):
    target = getattr(args, "arrival_rps", None)
    cv = getattr(args, "burstiness", None)
    fano = getattr(args, "fano", None)
    burst = getattr(args, "step_burst_start", None)
    duration = getattr(args, "step_burst_duration", None)
    mult = getattr(args, "step_burst_mult", None)
    width = getattr(args, "fano_window", None)
    modulated = any(x is not None for x in (fano, burst, duration, mult, width))
    if target is None:
        require(cv is None and not modulated, "burstiness requires --arrival-rate")
        return window, None
    require(args.rate == 1, "use --rate 1 with --arrival-rate")
    spec = dict(sessions_per_second=target, gap_cv=1.0 if cv is None else cv, seed=args.arrival_seed)
    if modulated:
        require(cv is None, "use either --burstiness or --fano")
        if any(x is not None for x in (burst, duration, mult)):
            require(all(x is not None for x in (burst, duration, mult)) and duration > 0,
                    "supply step start, duration and multiplier together")
        spec.update(fano=1.0 if fano is None else fano, window_s=10.0 if width is None else width,
                    step=[burst or 0, duration or 0, 1 if mult is None else mult])
    return shifted(window, spec), spec


def sweep_levels(args):
    points = [int(s) for s in args.sweep.split(",")]
    require(len(points) == len(set(points)) and 2 <= len(points) <= 100,
            "sweep requires 2 to 100 distinct levels")
    field = "clients" if args.command in ("profile", "scale") else "concurrency"
    cap = 65536 if args.command == "scale" else 512
    require(all(1 <= n <= cap for n in points), "invalid sweep range")
    if args.command == "profile":
        from .rebalance import selection
        from .mixed import Plan
        win, _ = selection(args)
        require(max(points) <= len(win.episodes), "clients exceed the episode count")
        if args.parallel_every is not None:
            Plan(win, args.edition, args.context_limit, max(points), args.parallel_every)
    if args.command == "parallel":
        from .parallel import graph, CASES
        from .editions import LIMITS
        cases = [i for i in CASES if args.case == "all" or str(i) == args.case or
                 (args.case in LIMITS and graph(i)[1]["max_context"] <= LIMITS[args.case])]
        require(min(points) >= max(len(graph(i)[0].episodes)-1 for i in cases), "insufficient concurrency")
    return field, points


def sweep(args, invoke):
    field, points = sweep_levels(args)
    paths = [args.out.with_name(f"{args.out.stem}.{field}-{n}.json") for n in points]
    result = []
    for i, (n, path) in enumerate(zip(points, paths, strict=True)):
        run = copy.copy(args)
        run.sweep, run.out, run.sweep_index = None, path, i
        setattr(run, field, n)
        print(f"{field} = {n}", file=sys.stderr)
        raw = experiment.run_leaf(run, invoke)
        result.append(dict(level=n, summary=json.loads(raw)["summary"],
                           sha256=hashlib.sha256(raw).hexdigest()))
    valid = all(x["summary"]["valid"] for x in result)
    limits = capacity.frontier(result)
    doc = dict(mode="sweep", dimension=field, workload=args.command, metadata=args.metadata,
               points=result, summary={"valid": valid, **limits})
    experiment.write(args.out, doc)
    console.show(args, dict(dimension=field, levels=points, valid=valid, **limits),
                 lambda: console.result_table(doc))
    return int(not valid)
