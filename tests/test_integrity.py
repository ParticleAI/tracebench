"""Cross-check the final dispatch, real overlap and observed server clock."""
import unittest

from benchmark import distribution
from tracebench.profiles import audited_metrics, lanes, metrics
from tests.test_benchmark import tiny
from tracebench.validation import check_overlap, measurement


def request(ep, t, due, end, lane=0):
    return dict(lane=lane, episode=ep, turn=t, due=due, sent=due, end=end,
                cycle=0, status="ok", ttft_ms=1, tpot_ms=2, interval_tokens=None)


class Integrity(unittest.TestCase):
    def setUp(self):
        self.w = tiny()
        self.ep = lanes(self.w, 1)[0][0]

    def score(self, rows, clients=1):
        return audited_metrics(self.w, rows, clients, 0, 10, 100, distribution, 20)

    def test_missing_final_dispatch_overrides_raw_metrics(self):
        rows = [request(self.ep, 0, 0, 9.3)]
        raw = metrics(self.w, rows, 0, 10, 100, distribution)
        self.assertTrue(raw["valid"])
        score = self.score(rows)
        self.assertFalse(score["valid"])
        self.assertEqual(score["all_phase_late"], 1)
        self.assertAlmostEqual(score["dispatch_audit"]["overdue_at_cutoff"][0]["overdue_ms"], 680)

    def test_grace_and_flight(self):
        for end in (9.88, 9.99, 10.1):
            row = request(self.ep, 0, 0, end)
            self.assertFalse(self.score([row])["dispatch_audit"]["overdue_at_cutoff"])
        self.assertTrue(self.score([request(self.ep, 0, 0, 9.879)])["dispatch_audit"]["overdue_at_cutoff"])

    def test_missing_client(self):
        score = self.score([request(self.ep, 0, 0, 9.9)], clients=2)
        self.assertFalse(score["valid"])
        self.assertEqual(score["dispatch_audit"]["missing_clients"], [1])

    def test_next_episode_due_at_completion(self):
        rows = []
        end = 0
        for i, (gap, *_rest) in enumerate(self.w.episodes[self.ep][1]):
            due = end + gap / 1000
            end = due + .3
            rows.append(request(self.ep, i, due, end))
        score = self.score(rows)
        self.assertFalse(score["valid"])
        self.assertAlmostEqual(score["dispatch_audit"]["overdue_at_cutoff"][0]["due_s"], end)

    def test_same_time_ends_before_starts(self):
        rows = [request(0, 0, 0, 1), request(1, 0, 1, 2)]
        check_overlap(rows, 1)
        rows[0]["end"] = 1.01
        with self.assertRaisesRegex(ValueError, "exceeds concurrency"):
            check_overlap(rows, 1)

    def test_timeout_applies_to_text_not_cleanup(self):
        row = request(0, 0, 0, 1)
        measurement(self.w, row, .005)
        for limit in [.0001, .004]:
            with self.assertRaisesRegex(ValueError, "exceeds timeout"):
                measurement(self.w, row, limit)
