"""Causal tests for the independent parallel workload."""
import heapq
import json
import unittest

from benchmark import dispatch, distribution
from tracebench.parallel import CASES, ForkSchedule, evaluate, graph
from tracebench.transport import Rejected
from tracebench.workload import Window


def fixture():
    # Two branches. The later scheduled branch finishes first in this example.
    return Window(1001, 1, [[-1, 256]], [
        [0, [[0, 257, 4, 0], [200, 258, 4, 0]]],
        [20, [[0, 260, 4, 0], [500, 261, 4, 0]]],
        [40, [[0, 270, 4, 0]]],
    ])


class ParallelTests(unittest.TestCase):
    def test_release_uses_latest_completion(self):
        q = ForkSchedule(fixture(), 2)
        self.assertEqual(heapq.heappop(q.ready), (0, 0, 0))
        q.complete(0, 0, 1, True)
        self.assertEqual(heapq.heappop(q.ready), (1.01, 1, 0))
        self.assertEqual(heapq.heappop(q.ready), (1.02, 2, 0))
        q.complete(1, 0, 1.5, True)
        self.assertEqual(heapq.heappop(q.ready), (1.75, 1, 1))
        # Completions may be processed out of order by the executor.
        q.complete(1, 1, 5, True)
        self.assertFalse(q.ready)
        q.complete(2, 0, 2, True)
        self.assertEqual(heapq.heappop(q.ready), (5.1, 0, 1))
        q.complete(0, 1, 6, True)
        self.assertTrue(q.joined)

    def test_failed_child_suppresses_continuation(self):
        class Client:
            model = "fixture"

            def post(self, body, demand, budget, start):
                if demand == 260:
                    raise Rejected("missing_usage")
                return 1, 2

        win = fixture()
        q = ForkSchedule(win, 1e6)
        rows = dispatch(win, Client(), q, 2)
        summary = evaluate(win, q, rows, 1000, distribution)
        self.assertEqual({(r.episode, r.turn) for r in rows}, {(0, 0), (1, 0), (2, 0)})
        self.assertFalse(summary["joined"])
        self.assertFalse(summary["valid"])
        self.assertEqual(summary["skipped"], 2)

    def test_failed_fork(self):
        q = ForkSchedule(fixture())
        heapq.heappop(q.ready)
        q.complete(0, 0, 1, False)
        self.assertFalse(q.ready)
        self.assertFalse(q.joined)

    def test_actual_dispatch(self):
        class Client:
            model = "fixture"

            def post(self, body, demand, budget, start):
                if len(json.loads(body)["prompt"]) != demand:
                    raise AssertionError("wrong prompt size")
                return 1, 2

        win = fixture()
        q = ForkSchedule(win, 1e6)
        rows = dispatch(win, Client(), q, 2)
        summary = evaluate(win, q, rows, 1000, distribution)
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["attempted"], 5)
        self.assertEqual(summary["skipped"], 0)
        self.assertGreaterEqual(summary["fork_to_last_child_ms"], 0)

    def test_measured_case_sizes(self):
        data = [graph(n)[1] for n in CASES]
        self.assertEqual(sum(x["requests"] for x in data), 1951)
        self.assertEqual(sum(x["episodes"] - 1 for x in data), 55)
        self.assertEqual(sum(x["max_context"] <= 256000 for x in data), 15)
