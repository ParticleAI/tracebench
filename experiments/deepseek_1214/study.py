"""Paired client workloads. All inference goes directly to the two stock servers."""

from __future__ import annotations
import asyncio
from dataclasses import asdict, dataclass
from functools import lru_cache
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import random
import statistics
import sys
import time
from types import SimpleNamespace as NS

from . import servers
import benchmark as tb
from tracebench import capacity
from tracebench import demand
from tracebench import diagnostics
from tracebench import editions
from tracebench import rebalance
from tracebench import scale
from tracebench import telemetry
from tracebench import transport
from tracebench.workload import BLOCK, VERSION, Window, WINDOWS

SEED = 121400
CLIENTS = (1, 4, 8, 16, 24, 32, 64, 128)
RATES = (0.5, 1, 2, 4, 8)
CONTRACT = dict(slo=True, gpu_count=4)
LAG_MS = 100
EDITION = "256k"


@dataclass(frozen=True)
class Point:
    family: str
    x: float
    rep: int
    seconds: int = 0
    count: int = 96
    attempt: int = 0

    def record(self):
        rec = asdict(self)
        if not self.attempt:
            rec.pop("attempt")
        return rec

    @property
    def name(self):
        base = f"{self.family}-{self.x:g}-r{self.rep}"
        return base if not self.attempt else f"{base}-retry{self.attempt}"

    @property
    def seed(self):
        return SEED + self.rep

    @property
    def salt(self):
        return int(hashlib.sha256(self.name.encode()).hexdigest()[:7], 16)


def design(repeats=3, seconds=120):
    for rep in range(1, repeats + 1):
        # Block by replicate, pair the engines, vary the order of the load levels.
        r = random.Random(SEED + rep)
        closed = [Point("clients", c, rep, seconds) for c in CLIENTS]
        steady = [Point(f, x, rep) for x in RATES for f in ("even", "bursty")]
        r.shuffle(closed)
        r.shuffle(steady)
        yield from closed
        yield Point("spike", 1, rep, count=300)
        yield from steady
        for f in ("constant", "shuffled", "isolated"):
            yield Point(f, 2, rep)


def replacement(p):
    """Keep the episode order and clocks. Change only the synthetic token namespace."""
    return Point(p.family, p.x, p.rep, p.seconds, p.count, attempt=1)


@lru_cache(maxsize=1)
def candidates():
    pool = []
    for n in WINDOWS:
        w, entry = editions.select(n, EDITION)
        for j, (_, ts) in enumerate(w.episodes):
            if sum(t[0] for t in ts) <= 20000 and sum(t[2] for t in ts) <= 3200:
                pool.append([n, w.source_indices[j], 0])
    return pool


@lru_cache(maxsize=4)
def cohort(seed, count):
    pool = candidates()
    picks = random.Random(seed).sample(pool, count)
    recipe = dict(
        schema=rebalance.MIX_SCHEMA,
        version=VERSION,
        edition=EDITION,
        picks=picks,
        max_copies=1,
        source_sha256={str(e["window"]): e["sha256"] for e in editions.catalog(EDITION)},
    )
    recipe["sha256"] = rebalance._mix_digest(recipe)
    w, _ = rebalance.materialize_mix(recipe)
    # Restore seeded pick order instead of mixing unrelated source-day clocks.
    return Window(0, 1, w.nodes, [[0, t] for _, t in w.episodes]), recipe["sha256"]


def independent(w, p):
    pairs = [(n, b) for _, ts in w.episodes for _, n, b, _ in ts]
    total = len(pairs)
    if p.family == "constant":
        pairs = [tuple(round(statistics.mean(col)) for col in zip(*pairs))] * total
    rng = random.Random(p.seed)
    if p.family == "shuffled":
        pairs = rng.choices(pairs, k=total)
    it = iter(pairs)
    rows, nodes = [], []

    def next_turn(gap):
        n, b = next(it)
        size = n // BLOCK * BLOCK
        if size:
            nodes.append([-1, size])
        return [gap, n, b, len(nodes) - 1 if size else -1]

    if p.family == "isolated":
        rows = [[t, [next_turn(gap) for gap, *_ in turns]] for t, turns in w.episodes]
    else:
        # The same nominal episode input rate, expanded to independent requests.
        rows = [[i * 1000 * p.count / (total * p.x), [next_turn(0)]] for i in range(total)]
    return Window(0, 1, nodes, rows)


def schedule(p):
    base, digest = cohort(p.seed, p.count)
    spec = dict(sessions_per_second=p.x, gap_cv=0, seed=p.seed)
    if p.family == "bursty":
        spec.update(fano=8, window_s=10, step=[0, 0, 1])
    if p.family == "spike":
        spec.update(fano=1, window_s=10, step=[60, 30, 4])
    win = demand.shifted(base, spec)
    if p.family in ("constant", "shuffled", "isolated"):
        win = independent(win, p)
        if p.family != "isolated":
            spec = dict(requests_per_second=p.x * len(win.episodes) / p.count)
    return win, spec, digest


def annotate(data, win):
    depth = []
    for parent, n in win.nodes:
        depth.append(n + (depth[parent] if parent >= 0 else 0))
    for r in data["turns"]:
        turns = win.episodes[r["episode"]][1]
        _, n, b, tip = turns[r["turn"]]
        r.update(input_tokens=n, output_budget=b)
        if r["turn"]:
            a, z = turns[r["turn"] - 1][3], tip
            while a != z and min(a, z) >= 0:
                if a > z:
                    a = win.nodes[a][0]
                else:
                    z = win.nodes[z][0]
            r["adjacent"] = depth[a] if a == z and a >= 0 else 0


def reserve_descriptors():
    """Grow the Linux fd table before opening the measurement interval.

    In a multithreaded client expand_fdtable can wait for a grace period.
    F_DUPFD_CLOEXEC finds an unused slot. It never closes another descriptor.
    This opens no sockets and sends no requests.
    """
    if not sys.platform.startswith("linux"):
        return
    import fcntl
    import resource

    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft <= 512:
        raise RuntimeError("this study needs a file descriptor limit above 512")
    with open(os.devnull, "rb") as stream:
        temp = fcntl.fcntl(stream.fileno(), fcntl.F_DUPFD_CLOEXEC, 512)
        os.close(temp)


def worker(engine, p, path, barrier, preset):
    os.sched_setaffinity(0, servers.cpuset(engine))
    reserve_descriptors()
    endpoint = servers.base(engine)
    client = transport.Client(endpoint + "/v1/completions", servers.MODEL, timeout=600)
    client.monitor = telemetry.Monitor(endpoint + "/metrics", 1)
    client.trial_index = p.salt
    result = dict(
        study=p.record(),
        engine=engine,
        preset=preset,
        version=VERSION,
        trial_index=p.salt,
        max_lag_ms=LAG_MS,
        seed=p.seed,
    )
    if p.family == "clients":
        win, entry = editions.select(1, EDITION)
        work = scale.Work(win, entry, client, 1)
        work.material.prime()
        jobs = [(work, j) for j in work.jobs()]
        random.Random(p.seed).shuffle(jobs)
        args = NS(
            **CONTRACT,
            source="window",
            endpoint=endpoint + "/v1/completions",
            timeout=600,
            clients=int(p.x),
            connections=256,
            seconds=p.seconds,
            seed=p.seed,
            max_lag_ms=LAG_MS,
            mid_session=False,
            warmup_turns=0,
            all_sessions=False,
            rate=50,
            continuous_usage=True,
            child_model=None,
        )
        barrier.wait(600)
        result["launch_s"] = time.time()
        driver, done = asyncio.run(scale.drive(args, jobs, client, p.salt))
        summary = scale.summarize(driver, done, jobs, tb.distribution)
        result.update(
            mode="scale",
            source="window",
            sha256=entry["sha256"],
            seconds=p.seconds,
            window=1,
            edition=EDITION,
            clients=int(p.x),
            rate=args.rate,
            summary=summary,
            turns=driver.rows,
        )
        diagnostics.pooled(result, jobs)
        result["origin_s"] = driver.origin
    else:
        win, spec, digest = schedule(p)
        barrier.wait(600)
        result["launch_s"] = time.time()
        # Independent synthetic calls have no causal backpressure. Allocate
        # one slot per scheduled root so even a fully queued arm can dispatch.
        slots = max(384, len(win.episodes))
        if slots > 900:
            raise ValueError("unexpected root count for this study")
        rows = tb.dispatch(win, client, tb.Schedule(win, 1), slots)
        result.update(
            mode="recorded",
            arrivals=spec,
            sha256=digest,
            rate=1,
            concurrency=slots,
            summary=tb.summarize(win, rows, 1, LAG_MS),
            turns=[asdict(t) for t in rows],
        )
        diagnostics.recorded(result, win)
        result["origin_s"] = client.monitor.origin
    result["telemetry"] = client.telemetry
    capacity.attach(NS(**CONTRACT), result, result, win, client)
    annotate(result, win)
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", compresslevel=3) as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
    tmp.rename(path)


def pair(p, out, preset):
    print(time.strftime("%H:%M:%S"), p.name, "starting", flush=True)
    paths = {e: out / (p.name + "-" + e + ".json.gz") for e in servers.NAMES}
    if not all(path.is_file() for path in paths.values()):
        if any(path.exists() for path in paths.values()):
            raise ValueError(f"partial pair {p.name}, move its artifacts before rerunning")
        context = mp.get_context("spawn")
        barrier = context.Barrier(2)
        jobs = [
            context.Process(target=worker, args=(e, p, path, barrier, preset)) for e, path in paths.items()
        ]
        try:
            for job in jobs:
                job.start()
            while any(job.is_alive() for job in jobs):
                if any(job.exitcode not in (0, None) for job in jobs):
                    raise RuntimeError("one client failed")
                time.sleep(0.2)
            if any(job.exitcode for job in jobs):
                raise RuntimeError("client failure")
        finally:
            for job in jobs:
                if job.is_alive():
                    job.terminate()
                if job.pid is not None:
                    job.join()
    loaded = []
    for engine, path in paths.items():
        with gzip.open(path) as f:
            doc = json.load(f)
        if (
            doc["study"] != p.record()
            or doc["engine"] != engine
            or doc["preset"] != preset
            or doc["version"] != VERSION
            or doc["trial_index"] != p.salt
        ):
            raise ValueError("incompatible partial results")
        s = doc["summary"]
        print(
            p.name,
            engine,
            "valid",
            s["valid"],
            "n",
            s["attempted"],
            "late",
            s["late_requests"],
            "ttft",
            s["ttft_ms"].get("p90"),
            "rate",
            s.get("interval_output_tokens_per_second", s.get("output_tokens_per_second")),
            "errors",
            s.get("errors", s.get("outcomes")),
            "cache",
            doc["cache"]["receipt_fraction"],
            flush=True,
        )
        loaded.append(doc)
    if loaded[0]["sha256"] != loaded[1]["sha256"] or loaded[0].get("arrivals") != loaded[1].get("arrivals"):
        raise ValueError("unpaired workloads")
    return loaded
