"""Verify the timed graph dependency checks independently of the live executor."""
import unittest
from unittest.mock import patch

from benchmark import distribution
from tracebench.editions import select
from tracebench.mixed import Plan, audit
from tracebench.parallel import graph, overlaps
from tests.test_benchmark import tiny
from tests.test_parallel import fixture


class MixedTests(unittest.TestCase):
    def setUp(self):
        with (patch("tracebench.mixed.CASES", [1]), patch("tracebench.mixed.overlaps", return_value=[[]]),
              patch("tracebench.mixed.graph", return_value=(fixture(), {"max_context": 600}))):
            self.plan = Plan(tiny(), "full", 65536, 1, 3)

    def make(self, turn, start, end, status="ok"):
        ok = status == "ok"
        return dict(lane=0, play=0, cycle=0, episode=2, turn=turn,
                    due=start, sent=start, end=end, status=status,
                    ttft_ms=1 if ok else None, tpot_ms=2 if ok else None)

    def sample(self):
        return [self.make(0, 0, .1), self.make(1, .12, .25), self.make(3, .14, .22),
                self.make(2, .75, .9), self.make(4, 1.1, 1.25)]

    def test_join_clock_and_cutoff(self):
        rows = self.sample()
        ok = audit(self.plan, rows, 0, 1.2, 100, 10, distribution)
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["child_requests"], 3)
        self.assertEqual(ok["drained_after_cutoff"], 1)
        late = audit(self.plan, rows[:-1], 0, 2, 100, 10, distribution)
        self.assertFalse(late["valid"])
        self.assertEqual(late["all_phase_late"], 1)
        good = audit(self.plan, rows, 0, 1.3, 100, 10, distribution)
        self.assertTrue(good["valid"])
        self.assertEqual(good["successful_joins"], 1)
        self.assertEqual(good["fork_to_last_child_ms"]["p50"], 800)

    def test_missing_child_or_early_join(self):
        rows = self.sample()
        with self.assertRaisesRegex(ValueError, "before parents"):
            audit(self.plan, rows[:2] + rows[3:], 0, 2, 100, 10, distribution)
        with self.assertRaisesRegex(ValueError, "timing mismatch"):
            audit(self.plan, rows[:-1] + [self.make(4, .6, .9)], 0, 2, 100, 10, distribution)
        incomplete = audit(self.plan, rows[:2], 0, .5, 100, 10, distribution)
        self.assertFalse(incomplete["valid"])
        self.assertEqual(incomplete["all_phase_late"], 1)

    def test_failed_child(self):
        rows = self.sample()[:2] + [self.make(3, .14, .22, "timeout"), self.make(2, .75, .9)]
        score = audit(self.plan, rows, 0, 1, 100, 10, distribution)
        self.assertFalse(score["valid"])
        self.assertEqual(score["successful_joins"], 0)
        with self.assertRaises(ValueError):
            audit(self.plan, rows + [self.make(4, 1.1, 1.25)], 0, 2, 100, 10, distribution)

    def test_no_child_replay_is_invalid(self):
        value = audit(self.plan, self.sample()[:1], 0, .11, 100, 10, distribution)
        self.assertFalse(value["valid"])

    def test_case_selection_and_overlap(self):
        skip = set(i for case in overlaps() for i in case)
        self.assertEqual(len(skip), 33)
        total = 0
        for i in range(1, 26):
            win, _ = select(i, "full")
            plan = Plan(win, "full", 1048576, 1, 5)
            total += plan.identity["excluded_sequential"]
            for lane, order in enumerate(plan.orders):
                self.assertFalse(any(int(win.rid(ep, 0)[1:6]) in skip for ep in order))
                self.assertEqual(len([p for p in range(10) if plan.assignment(lane, p)[0] in plan.graphs]), 2)
        self.assertEqual(total, len(skip))
        win, _ = select(24, "256k")
        small = Plan(win, "256k", 65536, 1, 2)
        self.assertEqual(small.identity["cases"], [14])
        self.assertEqual(Plan(win, "256k", 256000, 1, 2).identity["cases"],
                         [1, 2, 3, 4, 5, 6, 7, 10, 14, 15, 17, 18, 19, 20, 21])
