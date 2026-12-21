"""Membership, identity, timing and phase-boundary tests with a virtual clock."""
import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from benchmark import Turn, distribution, report, summarize
from tracebench.editions import catalog, locality, project, select
from tracebench.profiles import lanes, metrics, play_prompt, run_lane
from tests.test_benchmark import tiny
from tracebench.transport import Rejected
from tracebench.workload import Materializer, SEED, VERSION, Window, load


class Editions(unittest.TestCase):
    def test_whole_episode_limits(self):
        for label, episodes, requests in (("128k", 4282, 78650), ("256k", 4928, 115692),
                                           ("131072", 4318, 80183), ("262144", 4932, 115907)):
            entries = catalog(label)
            self.assertEqual(sum(x["episodes"] for x in entries), episodes)
            self.assertEqual(sum(x["requests"] for x in entries), requests)

    def test_no_rebasing_or_renumbering(self):
        w = tiny()
        w.episodes[0][1][3] = [10, 514, 100, 1]
        other = tiny().episodes[1]
        w = Window(1, 1, w.nodes, [w.episodes[0], other])
        filtered = project(w, 519)
        self.assertEqual(filtered.episodes, [other])
        self.assertEqual(filtered.episodes[0][0], 100)
        self.assertEqual(filtered.rid(0, 4), w.rid(1, 4))
        for t in range(5):
            self.assertEqual(Materializer(filtered).prompt(0, t), Materializer(w).prompt(1, t))

    def test_mixed_edition_report_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for number, name in ((24, "128k"), (19, "256k")):
                w, entry = select(number, name)
                rows = []
                for ep, (start, turns) in enumerate(w.episodes):
                    end = start / 1000
                    for t, (gap, _, _, _) in enumerate(turns):
                        due = end + gap / 1000
                        end = due + .05
                        rows.append(Turn(ep, t, due, due, end, "ok", 1, None))
                doc = dict(version=VERSION, edition=name, window=number,
                           seed=SEED, rate=1, concurrency=2, timeout_s=600,
                           context_limit=256000, max_lag_ms=100, sha256=entry["sha256"],
                           summary=summarize(w, rows, 1, 100), turns=[vars(r) for r in rows])
                path = Path(tmp) / f"{number}.json"
                path.write_text(json.dumps(doc))
                paths.append(path)
            self.assertTrue(report(paths[:1])["valid"])
            with self.assertRaisesRegex(ValueError, "different editions"):
                report(paths)

    def test_locality_counts(self):
        self.assertEqual(locality("full"), dict(edition="full", shared_tokens=4096, episodes=5000,
                        any_match=3587, earlier=2999, within_60s=883, within_300s=1654,
                        within_900s=2214))

    def test_projection_preserves_real_input(self):
        w, item = select(1, "256k")
        raw = load(1)
        self.assertLess(len(w.episodes), len(raw.episodes))
        self.assertEqual(item["source_indices"], w.source_indices)
        self.assertEqual(Materializer(w).prompt(len(w.episodes) - 1, 0),
                         Materializer(raw).prompt(w.source_indices[-1], 0))


class FakeClock:
    model = "fixture"

    def __init__(self):
        self.now = 0

    def wait(self, seconds):
        self.now += seconds

    def post(self, body, demand, budget, start):
        self.wait(.125)
        return 1, 2


class Timed(unittest.TestCase):
    def test_lanes(self):
        self.assertEqual(sorted(sum(lanes(tiny(), 2), [])), [0, 1])
        with self.assertRaises(ValueError):
            lanes(tiny(), 3)

    def test_cycle_isolation(self):
        m = Materializer(tiny())
        self.assertEqual(play_prompt(m, 0, 0, 0), m.prompt(0, 0))
        x = json.loads(play_prompt(m, 0, 0, 1))
        y = json.loads(play_prompt(m, 1, 0, 1))
        self.assertEqual(x[:512], y[:512])
        self.assertNotEqual(x[:2], json.loads(m.prompt(0, 0))[:2])

    def test_warmup_and_cutoff(self):
        clock = FakeClock()
        m = Materializer(tiny())
        records = run_lane(m, clock, 0, [0], 0, .97, lambda: clock.now, clock.wait)
        self.assertTrue(all(r["sent"] < .97 for r in records))
        self.assertGreaterEqual(records[-1]["end"], .97)
        self.assertAlmostEqual(records[1]["sent"], .145)
        self.assertEqual(records[5]["cycle"], 1)
        s = metrics(m.window, records, .2, .77, 100, distribution)
        self.assertEqual(s["warmup_requests"], 2)
        self.assertEqual(s["drained_after_cutoff"], 1)
        self.assertEqual(s["carry_in_completions"], 1)
        self.assertEqual(s["completed_episodes"], 0)
        self.assertEqual(s["successful_requests"], len(records) - 3)
        self.assertTrue(s["valid"])

    def test_failed_client_stops(self):
        clock = FakeClock()
        m = Materializer(tiny())
        with patch.object(clock, "post", side_effect=Rejected("missing_usage")):
            rows = run_lane(m, clock, 0, [0], 0, 1, lambda: clock.now, clock.wait)
        result = metrics(m.window, rows, .1, .9, 100, distribution)
        self.assertFalse(result["valid"])
        self.assertEqual(len(rows), 1)

    def test_duration_presets(self):
        for duration in (900, 3600):
            clock = FakeClock()
            m = Materializer(tiny())
            with patch("tracebench.profiles.play_prompt", return_value=b"[1]"):
                rows = run_lane(m, clock, 0, [0], 0, duration + 60, lambda: clock.now, clock.wait)
            s = metrics(m.window, rows, 60, duration, 100, distribution)
            self.assertTrue(s["valid"])
            self.assertTrue(duration + 59.8 < rows[-1]["sent"] < duration + 60)
            self.assertGreater(s["completed_episodes"], 1000)
