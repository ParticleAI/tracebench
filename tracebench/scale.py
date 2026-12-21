"""Pooled, event-driven closed-loop load generation and mid-session replay."""
import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
import math
import sys
import time
from . import console
from . import experiment
from pathlib import Path

from . import fidelity
from . import responses
from . import diagnostics
from . import capacity
from . import telemetry
from .async_http import Pool
from .editions import LIMITS, select
from .workload import WINDOWS
from .profiles import play_prompt
from .sessions import TOPOLOGIES, topology, NAMESPACES, Session, PACKS, pack, fork_sections, independently_sampled
from .transport import instrument, IntervalMeter, Rejected, observations, request_body
from .workload import SEED, VERSION, require


class Work:
    def __init__(self, win, entry, client, index, graph=None, memory=128 << 20):
        self.material = fidelity.materializer(client, win)
        self.material.limit = memory
        self.index, self.graph, self.entry = index, graph, entry
        self.window = win
        self.levels = []
        for parent, length in win.nodes:
            self.levels.append(length + (self.levels[parent] if parent >= 0 else 0))

    def jobs(self):
        if self.graph:
            return [self.graph]
        return [Linear(self, i) for i in range(len(self.window.episodes))]


class Linear:
    """A single sequential episode. The base corpus has no server clock."""
    def __init__(self, work, index):
        self.window = work.window
        self.index = index
        self.order = [(index, i) for i in range(len(work.window.episodes[index][1]))]
        self.dependencies = {k: [self.order[i-1]] if i else [] for i, k in enumerate(self.order)}
        self.deps = self.dependencies
        self.after = defaultdict(list)
        for a, b in zip(self.order, self.order[1:]):
            self.after[a].append(b)
        self.offsets = {task: j for j, task in enumerate(self.order)}
        self.parents = {index: -1}

    def turn(self, task):
        return self.window.episodes[task[0]][1][task[1]]


def population(args, client):
    """Filter before dispatch. Never split a session to satisfy the context limit."""
    if args.source == "long":
        # Retain the source window and request namespace even though starts
        # are now closed-loop. Keep the entire history, including short turns.
        low = args.long_context or 256000
        jobs = []
        digest = hashlib.sha256(f"long/{low}/{args.context_limit}".encode())
        for i in WINDOWS:
            window, entry = select(i, "full")
            digest.update(entry["sha256"].encode())
            work = Work(window, entry, client, i, memory=(256 << 20) // len(WINDOWS))
            for ep, (_, turns) in enumerate(window.episodes):
                if max(t[1] for t in turns) > low and max(t[1]+t[2] for t in turns) <= args.context_limit:
                    jobs.append((work, Linear(work, ep)))
        require(jobs, "no eligible long episodes")
        return jobs, digest.hexdigest()
    if args.source == "window":
        window, entry = select(args.window, args.edition)
        require(entry["max_context"] <= args.context_limit, "window exceeds context")
        work = Work(window, entry, client, args.window)
        return [(work, job) for job in work.jobs()], entry["sha256"]
    partial, coding, peaks = set(), set(), []
    if args.source in ("file", "cohort") or (args.source == "sections" and getattr(args, "input", None)):
        require(args.input is not None, "missing capture path")
        data = args.input.read_bytes()
        if args.source == "sections":
            import gzip
            rows = fork_sections(json.loads(gzip.decompress(data)))
        elif args.source == "cohort":
            import gzip
            rows, repeats = independently_sampled(json.loads(gzip.decompress(data)))
            require(not repeats, "repeated or overlapping sessions")
        else:
            rows = [json.loads(data)]
        digest = hashlib.sha256(data).hexdigest()
    else:
        rows, entry = pack(args.source)
        digest = entry["sha256"]
        partial = set(entry.get("continuations", []))
        coding = set(entry.get("coding", []))
        peaks = entry.get("peak_child_inflight", [])
    namespace = NAMESPACES[args.source]
    jobs = []
    required = []
    for ordinal, row in enumerate(rows, 1):
        if args.session is not None and ordinal != args.session:
            continue
        if getattr(args, "coding_only", False) and ordinal not in coding:
            continue
        minimum = getattr(args, "min_inflight_children", None)
        if minimum is not None and peaks[ordinal - 1] < minimum:
            continue
        graph = Session(row, ordinal, namespace)
        graph.continuation = ordinal in partial
        if graph.continuation and getattr(args, "whole_only", False):
            continue
        criterion = getattr(args, "topology", None)
        if criterion and criterion not in topology(graph):
            continue
        if args.long_context and graph.peak < args.long_context:
            continue
        required.append(graph.peak)
        if graph.peak <= args.context_limit:
            work = Work(graph.window, {}, client, ordinal, graph, (256 << 20) // len(rows))
            jobs.append((work, graph))
    if required and not jobs:
        raise ValueError(f"no eligible {args.source} workloads with --context-limit {args.context_limit}. "
                         f"Peak input plus output requires --context-limit {min(required)} or higher "
                         f"for one, {max(required)} for all {len(required)} selected. "
                         "Check the server's actual context capacity.")
    require(bool(jobs), "no eligible complete sessions match the selected filters")
    return jobs, digest


def offset_plan(job, lane, seed, mid):
    """Find a causal cut and prime only inputs that precede it."""
    if not mid:
        return set(), []
    positions = [task for task in job.order if job.parents[task[0]] == -1]
    if isinstance(job, Session):
        positions = [k for k in positions if k[0] == 0]
    require(len(positions) >= 2, "mid-session requires at least two main turns")
    raw = int(hashlib.sha256(f"{seed}/{lane}/start".encode()).hexdigest()[:12], 16) / 2**48
    fraction = .25 + .5 * raw
    first, last = job.offsets[positions[0]], job.offsets[positions[-1]]
    pivot = first + fraction * (last - first)
    selected = {task for task in job.order if job.offsets[task] < pivot}
    selected.add(positions[0])
    selected.discard(positions[-1])
    # Respect a dependency even when an input's timestamp is quantized.
    past = set()
    for k in job.order:
        if k in selected and all(p in past for p in job.deps[k]):
            past.add(k)
    next_by_stream = {}
    for k in job.order:
        if k not in past:
            next_by_stream.setdefault(k[0], k)
    primers = [(ep, pos-1) for ep, pos in next_by_stream.values() if pos and (ep, pos-1) in past]
    return past, primers


class Player:
    def __init__(self, args, source, client, pool, limit, start, trial):
        self.args, self.source, self.client = args, source, client
        self.pool, self.limit = pool, limit
        self.seed = args.seed
        self.trial = trial
        self.origin = start
        self.stop = math.inf
        self.rows = []
        self.errors = Counter()
        self.warm = Counter()
        self.usage_only_primers = []
        self.warmup_releases = defaultdict(list)
        self.late = self.missed = 0
        self.peak = self.running = 0
        self.prepared = {}

    def body(self, lane, play, work, job, task, budget):
        ep, turn = task
        cycle = (lane + play * self.args.clients) // len(self.source)
        prompt = play_prompt(work.material, ep, turn, cycle)
        child = isinstance(job, Session) and ep != 0
        server = self.client.child if child and self.args.child_model else self.client
        group = f"load/{self.seed}/{lane}/{play}/{work.index}"
        return request_body(server, work.material, ep, turn, prompt, budget,
                            cycle=cycle, continuous=self.args.continuous_usage,
                            group=group, child=job.parents[ep])

    def prepare_pressure(self, cursors):
        """Stage local bytes before the barrier. Neither send nor shift any request."""
        # The bundled pressure pack has at most 73M distinct prefix tokens.
        # Cache those segments once, including in later timed plays.
        works = {id(c.work): c.work for c in cursors}
        if self.args.seconds or self.args.all_sessions:
            works = {id(w): w for w, _ in self.source}
        for work in works.values():
            work.material.prime()
        remaining = 128 << 20
        for c in cursors[:self.args.connections]:
            for task in c.ready:
                body = self.body(c.lane, c.play, c.work, c.job, task, c.job.turn(task)[2])
                if len(body) > remaining:
                    print("Initial body cache full. Check dispatch lag or reduce --clients.", file=sys.stderr)
                    return
                remaining -= len(body)
                self.prepared[c.lane, c.play, task] = body

    async def send(self, lane, play, work, job, task, due, phase):
        ep, turn = task
        _, demand, budget, node = job.turn(task)
        if phase == "prime":
            budget = 1
        now = time.perf_counter()
        if due >= self.stop:
            return None
        if due > now:
            await asyncio.sleep(due-now)
        async with self.limit:
            if time.perf_counter() >= self.stop:
                if self.stop-due > self.args.max_lag_ms / 1000:
                    self.missed += 1
                return None
            member = (lane + play * self.args.clients) % len(self.source)
            cycle = (lane + play * self.args.clients) // len(self.source)
            body = self.prepared.pop((lane, play, task), None)
            if body is None:
                body = self.body(lane, play, work, job, task, budget)
            sent = time.perf_counter()
            if sent >= self.stop:
                if self.stop-due > self.args.max_lag_ms / 1000:
                    self.missed += 1
                return None
            if phase == "prime":
                body.primer = True
            instrument(body, self.origin)
            meter = IntervalMeter(self.origin, self.stop)
            console.begin(self.client, sent, due, lane)
            self.running += 1
            self.peak = max(self.running, self.peak)
            try:
                ttft, tpot = await self.pool.post(body, demand, budget, sent, meter)
                status = "ok"
            except Rejected as err:
                self.errors[str(err)] += 1
                ttft = tpot = None
                status = str(err)
            finally:
                self.running -= 1
            end = time.perf_counter()
            console.end(self.client, status, ttft, budget, lane)
            if phase == "measure":
                self.late += int((sent-due)*1000 > self.args.max_lag_ms)
                self.rows.append(dict(lane=lane, play=play, job=member, episode=ep, turn=turn,
                                      kind=job.streams[ep][0] if isinstance(job, Session) else 0,
                                      due=due-self.origin, sent=sent-self.origin, end=end-self.origin,
                                      status=status, ttft_ms=ttft, tpot_ms=tpot,
                                      interval_tokens=meter.tokens(budget) if status == "ok" else None,
                                      input_tokens=demand, output_budget=budget, prefix=node,
                                      continuation=getattr(job, "continuation", False),
                                      expected_calls=len(job.order),
                                      namespace=[work.index, cycle], **observations(body, status)))
            else:
                self.warm[phase] += 1
                self.warm["input_tokens"] += demand
                self.warm["output_tokens"] += budget
                if phase == "prime" and status == "ok" and ttft is None:
                    self.usage_only_primers.append((lane, ep, turn))
                    self.warm["usage_only_primers"] += 1
            return end if status == "ok" else None


class Cursor:
    def __init__(self, driver, lane):
        self.driver = driver
        self.lane, self.play = lane, 0
        self.completed = 0
        self.reset(first=True)

    def reset(self, first=False):
        d = self.driver
        self.work, self.job = d.source[(self.lane + self.play*d.args.clients) % len(d.source)]
        self.done, self.prime = offset_plan(self.job, self.lane, d.seed, first and d.args.mid_session)
        self.pending = {k: len(set(self.job.deps[k]) - self.done) for k in self.job.order if k not in self.done}
        self.ready = {k: 0.0 for k, n in self.pending.items() if not n}
        require(self.ready, "empty causal frontier")

    async def prime_lane(self):
        for task in self.prime:
            if await self.driver.send(self.lane, self.play, self.work, self.job, task, 0, "prime") is None:
                raise ValueError("prefix priming failed")

    async def advance(self, phase, minimum=0):
        d = self.driver
        active = {}
        sent = 0
        failed = False
        while True:
            if phase == "warm" and sent >= minimum and not active:
                return
            if not failed and not (phase == "warm" and sent >= minimum):
                for task in list(self.ready):
                    stamp = self.ready.pop(task)
                    gap = self.job.turn(task)[0] / (1000 * d.args.rate)
                    due = stamp + gap if stamp else d.origin + (0 if d.args.mid_session or d.args.warmup_turns else gap)
                    if phase == "warm":
                        due = time.perf_counter()
                    elif due >= d.stop:
                        continue
                    action = d.send(self.lane, self.play, self.work, self.job, task, due, phase)
                    active[asyncio.create_task(action)] = task
                    sent += 1
            if not active:
                if failed or self.pending:
                    return
                self.play += 1
                if phase == "measure":
                    self.completed += int(max(self.finished.values(), default=0) <= d.stop)
                    if not d.args.seconds:
                        if not d.args.all_sessions or self.lane+self.play*d.args.clients >= len(d.source):
                            return
                due = max(self.finished.values(), default=time.perf_counter())
                if due >= d.stop:
                    return
                self.reset()
                self.ready = {k: due for k in self.ready}
                self.finished = {}
                continue
            done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
            if phase == "warm":
                d.warmup_releases[self.lane].append(sorted(active[f] for f in done))
            for future in done:
                task = active.pop(future)
                end = future.result()
                if end is None:
                    if phase == "warm":
                        raise ValueError("client warmup failed")
                    failed = True
                    continue
                self.finished[task] = end
                del self.pending[task]
                for child in self.job.after[task]:
                    if child in self.pending:
                        self.pending[child] -= 1
                        if self.pending[child] == 0:
                            self.ready[child] = max((self.finished[p] for p in self.job.deps[child]
                                                     if p in self.finished), default=end)


async def drive(args, source, client, trial=0, pool=None):
    pool = pool or getattr(client, "responses", None)
    if pool is None:
        pool = Pool(args.endpoint, client.headers.get("Authorization", "")[7:], args.timeout,
                    host=client.headers.get("Host"))
    driver = Player(args, source, client, pool, asyncio.Semaphore(args.connections),
                    time.perf_counter(), trial)
    cursors = [Cursor(driver, lane) for lane in range(args.clients)]
    try:
        if args.mid_session:
            await asyncio.gather(*(c.prime_lane() for c in cursors))
        for c in cursors:
            c.finished = {}
        if args.warmup_turns:
            await asyncio.gather(*(c.advance("warm", args.warmup_turns) for c in cursors))
        for c in cursors:
            if not c.pending:
                c.play += 1
                c.reset()
            c.ready = {k: 0.0 for k in c.ready}
            c.finished.clear()
        if args.source == "pressure":
            print("Preparing pressure inputs before measurement...", file=sys.stderr, flush=True)
            driver.prepare_pressure(cursors)
        telemetry.start(client)
        driver.origin = time.perf_counter()
        driver.stop = driver.origin + args.seconds if args.seconds else math.inf
        try:
            await asyncio.gather(*(c.advance("measure") for c in cursors))
            if args.seconds and not driver.errors:
                await asyncio.sleep(max(0, driver.stop-time.perf_counter()))
        finally:
            telemetry.finish(client)
    finally:
        await pool.close()
    return driver, sum(c.completed for c in cursors)


def summarize(driver, completed, source, distribution):
    args, rows = driver.args, driver.rows
    stop = args.seconds or max((r["end"] for r in rows), default=0)
    valid_rows = [r for r in rows if r["status"] == "ok"]
    started = {r["lane"] for r in rows}
    lower = upper = 0
    intervals = []
    for row in valid_rows:
        n = row["output_budget"]
        inside = row["interval_tokens"]
        if not args.seconds or row["end"] < stop:
            lower += n
            upper += n
        else:
            lower += inside or 0
            upper += n if inside is None else inside
        intervals.append((row["sent"], min(row["end"], stop)))
    busy = end = 0
    for a, b in sorted(intervals):
        busy += max(0, b-max(end, a))
        end = max(b, end)
    complete = [r for r in valid_rows if not args.seconds or r["end"] < stop]
    missing = args.clients - len(started)
    expected = len(source) if args.all_sessions else args.clients
    valid = (not driver.errors and not driver.late and not driver.missed and
             not missing and bool(complete) and (bool(args.seconds) or completed == expected))
    observed = lower if lower == upper and not driver.errors else None
    return dict(valid=valid, elapsed_s=stop, active_s=busy, attempted=len(rows),
                peak_inflight=driver.peak, connections_opened=driver.pool.opened,
                connections_reused=driver.pool.reuses, errors=dict(driver.errors),
                missing_clients=missing, late_requests=driver.late, missed=driver.missed,
                completed_plays=completed, completed_requests=len(complete),
                drained_after_cutoff=len(valid_rows)-len(complete), warmup=dict(driver.warm),
                child_requests=sum(r["kind"] in (1, 2) for r in rows),
                auxiliary_requests=sum(r["kind"] == 3 for r in rows),
                interval_output_tokens=observed,
                interval_output_tokens_lower=lower if not driver.errors else None,
                interval_output_tokens_upper=upper if not driver.errors else None,
                interval_output_tokens_per_second=observed/stop if observed is not None and stop else None,
                active_output_tokens_per_second=observed/busy if observed is not None and busy else None,
                interval_output_tps_lower=lower/stop if stop and not driver.errors else None,
                interval_output_tps_upper=upper/stop if stop and not driver.errors else None,
                ttft_ms=distribution(r["ttft_ms"] for r in complete),
                tpot_ms=distribution(r["tpot_ms"] for r in complete),
                request_ms=distribution(1000*(r["end"]-r["sent"]) for r in complete),
                dispatch_lag_ms=distribution(1000*(r["sent"]-r["due"]) for r in rows))


def add_arguments(commands, remote):
    p = commands.add_parser("scale", parents=[remote], help="pooled async closed-loop and session DAG replay")
    from .planning import PRESETS, duration
    p.add_argument("--preset", choices=PRESETS, help="named workload with overridable defaults")
    p.add_argument("--source", choices=("window", "file", "long", "cohort", *PACKS))
    p.add_argument("--input", type=Path)
    p.add_argument("--min-inflight-children", type=int,
                   help="minimum observed simultaneous child requests in a bundled Particle graph")
    p.add_argument("--coding-only", action="store_true",
                   help="require an observed coding tool call in a Particle history")
    p.add_argument("--whole-only", action="store_true",
                   help="exclude known continuation starts in the Particle session pack")
    p.add_argument("--topology", choices=TOPOLOGIES,
                   help="select whole graphs with the specified child relationships")
    p.add_argument("--session", type=int, help="one-based session number in this pack")
    p.add_argument("--all-sessions", action="store_true", help="play each eligible session once")
    p.add_argument("--window", type=int, choices=range(1, 26))
    p.add_argument("--edition", choices=LIMITS, default="full")
    p.add_argument("--clients", type=int, default=1)
    p.add_argument("--connections", type=int, default=128)
    p.add_argument("--rate", type=float, default=1.0, help="inter-turn time compression")
    p.add_argument("--seconds", "--duration", type=duration, default=0, help="0 for one play per client")
    p.add_argument("--mid-session", action="store_true", help="prime a deterministic causal cut")
    p.add_argument("--warmup-turns", type=int, help="default 10 with mid-session mode, 0 otherwise")
    p.add_argument("--long-context", type=int, default=0, help="minimum peak context to select")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--child-model", help="optional second model on this same endpoint")
    p.add_argument("--continuous-usage", action=argparse.BooleanOptionalAction,
                   help="request cumulative token counts on streamed choices (default on for timed scale)")


def prepare(args, make_client):
    import copy
    if args.continuous_usage is None:
        args.continuous_usage = bool(args.seconds) and not responses.enabled(getattr(args, "endpoint", ""))
    if args.warmup_turns is None:
        args.warmup_turns = 10 if args.mid_session else 0
    require(.0001 <= args.rate <= 1e7, "invalid rate")
    require(1 <= args.clients <= 65536 and 1 <= args.connections <= 8192, "invalid client or connection cap")
    require(0 <= args.seconds <= 86400 and 0 <= args.warmup_turns <= 10000 and
            0 <= args.long_context <= args.context_limit, "invalid profile controls")
    require(not args.all_sessions or not (args.seconds or args.mid_session or args.warmup_turns),
            "one-pass audit requires a cold, untimed replay")
    minimum = getattr(args, "min_inflight_children", None)
    require(minimum is None or (type(minimum) is int and minimum > 0 and
            args.source in ("particle", "sections") and not args.input),
            "--min-inflight-children requires a positive count and bundled particle or sections data")
    require(not getattr(args, "coding_only", False) or args.source == "particle",
            "--coding-only requires the Particle pack")
    require(not getattr(args, "whole_only", False) or args.source == "particle",
            "--whole-only requires the Particle pack")
    require(not getattr(args, "topology", None) or args.source in ("file", "cohort", "particle", "reference", "sections"),
            "topology selection requires a session graph")
    require((args.source == "window") == (args.window is not None), "select window only for window source")
    require(args.source == "window" or args.edition == "full", "use context limit on session packs")
    require(args.source not in ("window", "long") or args.session is None, "session is for session packs")
    require(args.source == "sections" or (args.source in ("file", "cohort")) == bool(args.input),
            "use --input for file, cohort or external sections only")
    require(not args.child_model or (args.source not in ("window", "long", "pressure") and not args.spec_profile),
            "child model requires separate model calibration")
    client = make_client(args, {"max_context": 1})
    if args.child_model:
        require(not getattr(client, "chat", False) or args.chat_overhead is not None,
                "chat child model requires matching template and explicit overhead")
        client.child = copy.copy(client)
        client.child.model = args.child_model
    source, digest = population(args, client)
    if args.long_context and args.source != "long":
        source = [(w, g) for w, g in source
                  if max(sum(g.turn(t)[1:3]) for t in g.order) >= args.long_context]
    require(source, "no eligible sessions")
    require(not args.all_sessions or args.clients <= len(source), "too many clients for one-pass audit")
    def rank(pair):
        work, g = pair
        return hashlib.sha256(f"{args.seed}/{work.index}/{g.order[0]}".encode()).digest()
    source.sort(key=rank)
    unique = {id(w): w for w, _ in source}
    if args.source in ("long", "window"):
        from types import SimpleNamespace
        fidelity.preflight(client, [SimpleNamespace(episodes=[g.window.episodes[g.index] for _, g in source])])
    else:
        fidelity.preflight(client, [w.window for w in unique.values()])
    return client, source, digest


def run(args, make_client, distribution, save):
    client, source, digest = prepare(args, make_client)
    with experiment.output(args.out) as out:
        d, completed = asyncio.run(drive(args, source, client, getattr(args, "trial_index", 0)))
        stats = summarize(d, completed, source, distribution)
        if stats["valid"] and stats["interval_output_tokens"] is None:
            hint = ("the server did not supply complete per-choice token counts" if args.continuous_usage
                    else "enable --continuous-usage on a compatible server")
            if getattr(client, "responses", None):
                hint = "Responses reports usage at the terminal event"
            print(f"Exact interval throughput unavailable: {hint}. See interval_output_tps_lower/upper.",
                  file=sys.stderr)
        result = dict(mode="scale", version=VERSION, source=args.source, sha256=digest, seed=args.seed,
                      clients=args.clients, connections=args.connections, seconds=args.seconds, rate=args.rate,
                      window=args.window, edition=args.edition, session=args.session,
                      long_context=args.long_context, context_limit=args.context_limit,
                      all_sessions=args.all_sessions, eligible_jobs=len(source),
                      topology=getattr(args, "topology", None), whole_only=getattr(args, "whole_only", False),
                      coding_only=getattr(args, "coding_only", False),
                      min_inflight_children=getattr(args, "min_inflight_children", None),
                      continuation_jobs=sum(getattr(g, "continuation", False) for _, g in source),
                      child_model=bool(args.child_model), warmup_turns=args.warmup_turns,
                      mid_session=args.mid_session, max_lag_ms=args.max_lag_ms,
                      continuous_usage=args.continuous_usage, timeout_s=args.timeout,
                      summary=stats, turns=d.rows)
        if args.warmup_turns:
            result["warmup_releases"] = [d.warmup_releases[i] for i in range(args.clients)]
        if d.usage_only_primers:
            result["usage_only_primers"] = sorted(d.usage_only_primers)
        fidelity.bind(result, client)
        fidelity.augment(result, result, client)
        diagnostics.pooled(result, source)
        capacity.attach(args, result, result, None, client)
        return save(out, result, args)
