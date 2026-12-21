"""Observed delegation segments. The continuation waits for every branch."""
import hashlib
import heapq
import json
import math
from collections import Counter

from .transport import payload
from .workload import ROOT, Window, Materializer, require

GRAPH_FILE = ROOT / "parallel" / "graphs.json"
GRAPH_SHA = "e33a2d9920edba1d453fd4f10865cd85ba28e10fe58943f971d2036845dee88f"
OVERLAP_SHA = "3e8f0e3fa55f01ca7abd9f0a769affcf6bd084c826eef3134ad99c059e94c2ed"
CASES = range(1, 22)


def overlaps():
    raw = (ROOT / "parallel" / "overlap.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == OVERLAP_SHA, "overlap checksum mismatch")
    data = json.loads(raw)
    require(len(data) == len(CASES) and all(type(i) is int and 1 <= i <= 5000
            for case in data for i in case), "invalid overlap table")
    return data


def graph(number):
    require(number in CASES, "invalid parallel case")
    raw = GRAPH_FILE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == GRAPH_SHA, "parallel checksum mismatch")
    graphs = json.loads(raw)
    require(len(graphs) == len(CASES), "graph count")
    nodes, fork, children, join = graphs[number - 1]
    require(len(children) >= 2 and fork[0] == 0, "invalid fork")
    # Keep the start offset separate from each branch's internal delays.
    episodes = [[0, [fork, join]]]
    for branch in children:
        delay = branch[0][0]
        require(type(delay) is int and 0 <= delay <= 1800000, "invalid branch launch")
        branch[0][0] = 0
        episodes.append([delay, branch])
    win = Window(1000 + number, 1, nodes, episodes)
    entry = win.validate(min_turns=1, start_step=10)
    return win, entry


class ForkSchedule:
    def __init__(self, window, rate=1):
        require(math.isfinite(rate) and .0001 <= rate <= 1e7, "invalid rate")
        self.window = window
        self.scale = 1000 * rate
        self.ready = [(0.0, 0, 0)]
        self.pending = set(range(1, len(window.episodes)))
        self.latest = 0.0
        self.joined = False
        self.failed = False

    def complete(self, episode, turn, end, ok):
        if not ok:
            self.failed = True
            return
        if episode == 0:
            if turn:
                self.joined = True
            else:
                for child, (offset, _) in enumerate(self.window.episodes[1:], 1):
                    heapq.heappush(self.ready, (end + offset / self.scale, child, 0))
            return
        turns = self.window.episodes[episode][1]
        if turn + 1 < len(turns):
            gap = turns[turn + 1][0] / self.scale
            heapq.heappush(self.ready, (end + gap, episode, turn + 1))
            return
        self.pending.remove(episode)
        self.latest = max(self.latest, end)
        if not self.pending and not self.failed:
            gap = self.window.episodes[0][1][1][0] / self.scale
            heapq.heappush(self.ready, (self.latest + gap, 0, 1))


def check_graphs():
    totals = Counter()
    for number in CASES:
        win, entry = graph(number)
        material = Materializer(win)
        q = ForkSchedule(win)
        ends = []
        visited = set()
        while q.ready:
            due, ep, turn = heapq.heappop(q.ready)
            require((ep, turn) not in visited, "duplicate dispatch")
            visited.add((ep, turn))
            _, demand, budget, _ = win.episodes[ep][1][turn]
            body = json.loads(payload("offline", material.prompt(ep, turn), budget))
            require(len(body["prompt"]) == demand and body["max_tokens"] == budget, "wrong payload")
            if ep == 0 and turn == 1:
                require(len(ends) == len(win.episodes) - 1 and due >= max(ends), "premature join")
            end = due + .001 * (ep + 1)
            if ep and turn == len(win.episodes[ep][1]) - 1:
                ends.append(end)
            q.complete(ep, turn, end, True)
        require(q.joined and len(visited) == entry["requests"], "missing graph call")
        totals.update(cases=1, branches=len(win.episodes) - 1, requests=len(visited),
                      child_requests=len(visited) - 2)
    return dict(totals)


def evaluate(win, schedule, rows, max_lag, distribution):
    lags = [(r.sent - r.due) * 1000 for r in rows]
    success = [r for r in rows if r.status == "ok"]
    late = sum(v > max_lag for v in lags)
    tasks = {(r.episode, r.turn): r for r in success}
    complete = [tasks.get((ep, len(turns) - 1))
                for ep, (_, turns) in enumerate(win.episodes[1:], 1)]
    intervals = [(t, delta) for r in rows if r.episode for t, delta in ((r.sent, 1), (r.end, -1))]
    active = peak = 0
    for _, delta in sorted(intervals):
        active += delta
        peak = max(active, peak)
    waiting = spread = None
    if all(complete):
        ends = [r.end for r in complete]
        waiting = round((max(ends) - tasks[0, 0].end) * 1000, 4)
        spread = round((max(ends) - min(ends)) * 1000, 4)
        if (0, 1) in tasks:
            gap = win.episodes[0][1][1][0] / schedule.scale
            require(tasks[0, 1].sent + 1e-6 >= max(ends) + gap, "premature continuation")
    return dict(valid=schedule.joined and not schedule.failed and late == 0,
                attempted=len(rows), outcomes=dict(Counter(r.status for r in rows)),
                skipped=sum(len(t) for _, t in win.episodes) - len(rows),
                late_requests=late, joined=schedule.joined, branches=len(complete),
                peak_child_requests_in_flight=peak, fork_to_last_child_ms=waiting,
                first_to_last_child_finish_ms=spread, elapsed_s=round(max(r.end for r in rows), 6),
                ttft_ms=distribution(r.ttft_ms for r in success),
                tpot_ms=distribution(r.tpot_ms for r in success),
                dispatch_lag_ms=distribution(lags))
