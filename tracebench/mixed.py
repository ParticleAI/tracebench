"""Fixed clients alternating real sequential episodes with observed fork/join segments."""
import concurrent.futures as futures
import time
from . import console
from collections import defaultdict
from types import SimpleNamespace

from . import fidelity
from . import telemetry
from .editions import LIMITS
from .parallel import CASES, GRAPH_SHA, OVERLAP_SHA, graph, overlaps
from .profiles import SCORING_VERSION, lanes, metrics, play_prompt
from .transport import instrument, IntervalMeter, Rejected, observations, request_body
from .validation import measurement
from .workload import require


def structure(win):
    """Return turns in stable index order with parent indices and original local addresses."""
    parent = win.episodes[0][1]
    addresses = [(0, 0)]
    turns = [parent[0]]
    predecessors = [[]]
    tails = []
    for child, (offset, branch) in enumerate(win.episodes[1:], 1):
        for pos, turn in enumerate(branch):
            addresses.append((child, pos))
            predecessors.append([len(turns) - 1] if pos else [0])
            turns.append(turn if pos else [offset, *turn[1:]])
        tails.append(len(turns) - 1)
    turns.append(parent[1])
    predecessors.append(tails)
    addresses.append((0, 1))
    return turns, predecessors, addresses


class Plan:
    def __init__(self, window, edition, context, clients, every):
        require(type(every) is int and every >= 2, "parallel interval must be at least 2")
        self.every = every
        self.base = window
        self.graphs = {}
        self.cases = {}
        episodes = list(window.episodes)
        skip = set()
        ids = overlaps()
        for case in CASES:
            win, entry = graph(case)
            if entry["max_context"] > min(context, LIMITS[edition]):
                continue
            index = len(episodes)
            self.cases[index] = case
            skip.update(ids[case - 1])
            turns, deps, addresses = structure(win)
            self.graphs[index] = (win, deps, addresses)
            episodes.append([0, turns])
        require(self.cases, "no parallel cases fit this context")
        self.graph_order = list(self.cases)
        self.width = max(len(win.episodes) - 1 for win, _, _ in self.graphs.values())
        require(clients * self.width <= 512, "mixed peak concurrency exceeds 512")
        indices = [i for i in range(len(window.episodes)) if int(window.rid(i, 0)[1:6]) in skip]
        self.orders = lanes(window, clients, indices)
        self.view = SimpleNamespace(episodes=episodes)
        self.selected = SimpleNamespace(episodes=[e for i, e in enumerate(episodes) if i not in indices])
        self.identity = dict(every=every, cases=list(self.cases.values()),
                             excluded_sequential=len(indices), graph_sha256=GRAPH_SHA,
                             overlap_sha256=OVERLAP_SHA)

    def assignment(self, lane, play):
        block, pos = divmod(play, self.every)
        if pos == lane % self.every:
            serial = block * len(self.orders) + lane
            return self.graph_order[serial % len(self.graph_order)], serial // len(self.graph_order)
        seq = play - block - int(pos > lane % self.every)
        order = self.orders[lane]
        return order[seq % len(order)], seq // len(order)

    def steps(self, episode):
        turns = self.view.episodes[episode][1]
        if episode in self.graphs:
            return turns, self.graphs[episode][1]
        return turns, [[]] + [[i] for i in range(len(turns) - 1)]


def lane_run(plan, mats, client, lane, origin, warmup, stop, continuous):
    """A lane owns the parent. Its branches run concurrently inside the same client."""
    rows = []

    def send(play, ep, cycle, offset, due):
        if due >= stop or time.perf_counter() >= stop:
            return None
        if ep in plan.graphs:
            item, turn = plan.graphs[ep][2][offset]
            material = mats[ep]
        else:
            item, turn = ep, offset
            material = mats[-1]
        _, demand, budget, _ = material.window.episodes[item][1][turn]
        prompt = play_prompt(material, item, turn, cycle)
        body = request_body(client, material, item, turn, prompt, budget,
                            cycle=cycle, continuous=continuous)
        instrument(body, origin + warmup)
        meter = IntervalMeter(origin + warmup, stop)
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        sent = time.perf_counter()
        if sent >= stop:
            return None
        console.begin(client, sent, due, lane)
        try:
            first, per_token = client.post(body, demand, budget, sent, meter=meter)
            status = "ok"
        except Rejected as exc:
            first = per_token = None
            status = str(exc)
        end = time.perf_counter()
        console.end(client, status, first, budget, lane)
        rows.append(dict(lane=lane, play=play, episode=ep, cycle=cycle, turn=offset,
                         due=due-origin, sent=sent-origin, end=end-origin, status=status,
                         ttft_ms=first, tpot_ms=per_token,
                         interval_tokens=meter.tokens(budget) if status == "ok" else None,
                         **observations(body, status)))
        return end if status == "ok" else None

    def sequence(play, ep, cycle, indices, due):
        for index in indices:
            gap = plan.view.episodes[ep][1][index][0]
            due = send(play, ep, cycle, index, due + gap / 1000)
            if due is None:
                break
        return due

    play, due = 0, origin
    with futures.ThreadPoolExecutor(max_workers=plan.width) as children:
        while due is not None and due < stop:
            ep, cycle = plan.assignment(lane, play)
            turns = plan.view.episodes[ep][1]
            if ep not in plan.graphs:
                due = sequence(play, ep, cycle, range(len(turns)), due)
            else:
                fork = send(play, ep, cycle, 0, due)
                if fork is None:
                    break
                win, deps, _ = plan.graphs[ep]
                work = [children.submit(sequence, play, ep, cycle,
                                        range(tail + 1 - len(branch), tail + 1), fork)
                        for tail, (_, branch) in zip(deps[-1], win.episodes[1:], strict=True)]
                ends = [task.result() for task in work]
                if None in ends:
                    break
                due = send(play, ep, cycle, len(turns)-1, max(ends) + turns[-1][0] / 1000)
            play += 1
    return rows


def audit(plan, rows, warmup, seconds, lag, timeout, distribution):
    stop = warmup + seconds
    groups = defaultdict(lambda: defaultdict(dict))
    child_calls = starts = joins = 0
    waits, missing, overdue = [], [], []
    for row in rows:
        measurement(plan.view, row, timeout)
        lane, play = row["lane"], row["play"]
        require(type(lane) is int and 0 <= lane < len(plan.orders) and
                type(play) is int and play >= 0, "invalid mixed lane")
        ep, cycle = plan.assignment(lane, play)
        require(row["episode"] == ep and type(row["cycle"]) is int and row["cycle"] == cycle,
                "unexpected mixed assignment")
        record = groups[lane][play]
        require(row["turn"] not in record, "duplicate mixed turn")
        record[row["turn"]] = row

    def check_due(lane, due):
        if stop - due > lag / 1000 + 1e-9:
            overdue.append(dict(lane=lane, due_s=due, overdue_ms=round((stop-due)*1000, 6)))

    for lane in range(len(plan.orders)):
        if not groups[lane]:
            missing.append(lane)
            continue
        previous = 0.0
        for i, play in enumerate(sorted(groups[lane])):
            require(i == play and previous is not None, "missing mixed dependency")
            ep, _ = plan.assignment(lane, play)
            turns, deps = plan.steps(ep)
            record = groups[lane][play]
            for index, parents in enumerate(deps):
                enabled = all(k in record and record[k]["status"] == "ok" for k in parents)
                require(enabled or index not in record, "mixed turn before parents")
                if not enabled:
                    continue
                ready = max((record[k]["end"] for k in parents), default=previous)
                due = ready + turns[index][0] / 1000
                if index not in record:
                    check_due(lane, due)
                    continue
                row = record[index]
                require(abs(row["due"] - due) < 1e-6, "mixed timing mismatch")
                if ep in plan.graphs and warmup <= row["sent"] < stop:
                    if index == 0:
                        starts += 1
                    elif index < len(turns) - 1:
                        child_calls += 1
                    elif row["status"] == "ok" and row["end"] < stop:
                        joins += 1
                        if record[0]["sent"] >= warmup:
                            waits.append(1000 * (ready - record[0]["end"]))
            last = record.get(len(turns) - 1)
            previous = last["end"] if last and last["status"] == "ok" else None
        if previous is not None:
            check_due(lane, previous)
    summary = metrics(plan.view, rows, warmup, seconds, lag, distribution)
    summary.update(dispatch_audit=dict(missing_clients=missing, overdue_at_cutoff=overdue),
                   fork_starts=starts, child_requests=child_calls, successful_joins=joins,
                   fork_to_last_child_ms=distribution(waits))
    summary["all_phase_late"] += len(overdue)
    if missing or overdue or not child_calls:
        summary["valid"] = summary["tpot_comparison_eligible"] = False
    return summary


def run_mixed(args, client, window, seconds, distribution):
    plan = Plan(window, args.edition, args.context_limit, args.clients, args.parallel_every)
    mats = {-1: fidelity.materializer(client, window)}
    mats.update({ep: fidelity.materializer(client, data[0]) for ep, data in plan.graphs.items()})
    for material in mats.values():
        material.prime()
    with futures.ThreadPoolExecutor(max_workers=args.clients) as pool:
        origin = time.perf_counter() + .25
        stop = origin + args.warmup + seconds
        telemetry.start(client, origin + args.warmup, seconds)
        jobs = [pool.submit(lane_run, plan, mats, client, lane, origin, args.warmup, stop,
                            args.continuous_usage) for lane in range(args.clients)]
        rows = sorted((row for job in jobs for row in job.result()), key=lambda r: r["sent"])
        if all(r["status"] == "ok" for r in rows):
            time.sleep(max(0, stop - time.perf_counter()))
    telemetry.finish(client)
    summary = audit(plan, rows, args.warmup, seconds, args.max_lag_ms, args.timeout, distribution)
    return dict(mode="profile", scoring_version=SCORING_VERSION, clients=args.clients, duration_s=seconds,
                warmup_s=args.warmup, continuous_usage=args.continuous_usage,
                mixed=plan.identity, summary=summary, turns=rows)
