"""Tests for greedy multi-metric episode mixing (`rebalance.py`)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import benchmark
from tracebench import rebalance
from tracebench.workload import Materializer, ROOT, SEED, VERSION
from tests.test_operations import cli
from tests.test_scoring import artifact


class RebalanceTests(unittest.TestCase):
    def test_rebalance_hits_two_distinct_targets_and_materializes(self):
        short_doc = rebalance.rebalance(
            edition="256k",
            windows=[1, 2, 3, 24],
            episodes=24,
            max_copies=2,
            target_mean_isl=20000.0,
            target_mean_osl=400.0,
            target_io_ratio=50.0,
            target_cache_hit=70.0,
            seed=42,
        )
        long_doc = rebalance.rebalance(
            edition="256k",
            windows=[1, 2, 3, 24],
            episodes=24,
            max_copies=2,
            target_mean_isl=110000.0,
            target_mean_osl=1100.0,
            target_io_ratio=100.0,
            target_cache_hit=90.0,
            seed=42,
        )
        self.assertLess(short_doc["achieved"]["mean_isl"], long_doc["achieved"]["mean_isl"] * 0.5)
        self.assertLess(short_doc["achieved"]["mean_osl"], long_doc["achieved"]["mean_osl"] * 0.8)
        self.assertEqual(short_doc["achieved"]["episodes"], 24)
        self.assertLessEqual(short_doc["achieved"]["max_context"], 256000)

        win, entry = rebalance.materialize_mix(short_doc)
        self.assertEqual(entry["episodes"], 24)
        self.assertEqual(entry["requests"], short_doc["achieved"]["requests"])
        self.assertEqual(entry["input_tokens"], short_doc["achieved"]["input_tokens"])
        self.assertEqual(entry["output_tokens"], short_doc["achieved"]["output_tokens"])
        self.assertEqual(entry["sha256"], short_doc["sha256"])

        smoke = benchmark.smoke(win, full=False)
        self.assertEqual(smoke["episodes"], 24)
        self.assertEqual(smoke["requests"], entry["requests"])

    def test_duplicated_episode_copies_isolate_private_prefixes(self):
        # Force reuse of the same episodes (max_copies=2, episodes=8 from a small 4-episode window 24)
        doc = rebalance.rebalance(
            edition="256k",
            windows=[24],
            episodes=8,
            max_copies=2,
            target_mean_isl=30000.0,
            seed=7,
        )
        win, _ = rebalance.materialize_mix(doc)
        mat = Materializer(win)
        by_src = {}
        for idx, (wnum, src_idx, copy_idx) in enumerate(doc["picks"]):
            by_src.setdefault((wnum, src_idx), []).append((copy_idx, idx))
        cloned = [pair for pair in by_src.values() if len(pair) == 2]
        self.assertTrue(cloned, "expected at least one cloned episode")
        (_, ep0), (_, ep1) = sorted(cloned[0])
        # Final turn of copy 0 vs copy 1 must have distinct materialized prompts (private turns isolated)
        last_turn = len(win.episodes[ep0][1]) - 1
        self.assertNotEqual(mat.prompt(ep0, last_turn), mat.prompt(ep1, last_turn))

    def test_checksum_and_duplicate_pick_rejection(self):
        doc = rebalance.rebalance(
            edition="256k",
            windows=[24],
            episodes=4,
            max_copies=1,
            target_mean_isl=25000.0,
            seed=1,
        )
        tampered = dict(doc)
        tampered["edition"] = "128k"
        with self.assertRaisesRegex(ValueError, "invalid mix checksum"):
            rebalance.materialize_mix(tampered)

        dup = dict(doc)
        dup["picks"] = [doc["picks"][0], doc["picks"][0]]
        dup["sha256"] = rebalance._mix_digest(dup)
        with self.assertRaisesRegex(ValueError, "invalid mix duplicate pick"):
            rebalance.materialize_mix(dup)

    def test_mix_plans_and_recipe_identity(self):
        recipe = rebalance.rebalance(windows=[24], episodes=3, target_mean_isl=30000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mix.json"
            path.write_text(json.dumps(recipe))
            for command, flags in [("run", ["--arrival-rate", 2]),
                                   ("profile", ["--duration", "2m", "--sweep", "1,2"])]:
                code, raw, _ = cli(command, "--mix", path, "--dry-run", "--format", "json", *flags)
                self.assertEqual(code, 0)
                for point in json.loads(raw)["points"]:
                    self.assertEqual(point["mix_sha256"], recipe["sha256"])
                    self.assertEqual(point["edition"], recipe["edition"])
            with self.assertRaisesRegex(ValueError, "invalid mix"):
                cli("run", "--mix", path, "--edition", "full", "--dry-run")
            with self.assertRaisesRegex(ValueError, "invalid mix"):
                cli("profile", "--mix", path, "--duration", "2m", "--clients", 1,
                    "--parallel-every", 5, "--dry-run")

    def test_mixed_recording_is_self_contained(self):
        recipe = rebalance.rebalance(windows=[24], episodes=3, target_mean_isl=30000)
        win, _ = rebalance.materialize_mix(recipe)
        rows = []
        for ep, (start, turns) in enumerate(win.episodes):
            end = start / 1000
            for t, (gap, _, budget, _) in enumerate(turns):
                due = end + gap / 1000
                end = due + .25
                rows.append(benchmark.Turn(ep, t, due, due, end, "ok", 10,
                                           200 / (budget - 1) if budget > 1 else None))
        doc = dict(mode="recorded", window=0, edition="256k", mix=recipe, sha256=recipe["sha256"],
                   seed=SEED, version=VERSION, timeout_s=600, max_lag_ms=100, context_limit=256000,
                   rate=1, concurrency=4, turns=[vars(r) for r in rows],
                   summary=benchmark.summarize(win, rows, 1, 100))
        self.assertTrue(benchmark.report([artifact(doc)])["valid"])
        with self.assertRaisesRegex(ValueError, "invalid mix"):
            benchmark.report([artifact(doc | {"sha256": "bad"})])
        with tempfile.TemporaryDirectory() as tmp:
            path, plan = Path(tmp)/"result.json", Path(tmp)/"plan.json"
            path.write_text(json.dumps(doc))
            self.assertEqual(cli("reproduce", path, "--out", plan)[0], 0)
            self.assertEqual(cli("replay", plan, "--dry-run")[0], 0)

    def test_cli_rebalance_and_smoke_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mix.json"
            proc = subprocess.run(
                [
                    sys.executable, str(ROOT / "benchmark.py"),
                    "rebalance",
                    "--edition", "256k",
                    "--windows", "24",
                    "--episodes", "6",
                    "--max-copies", "2",
                    "--target-mean-isl", "25000",
                    "--target-cache-hit", "75",
                    "--out", str(out),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["achieved"]["episodes"], 6)
            self.assertTrue(out.is_file())

            smoke_proc = subprocess.run(
                [
                    sys.executable, str(ROOT / "benchmark.py"),
                    "smoke", "--mix", str(out), "--full",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            smoke_out = json.loads(smoke_proc.stdout)
            self.assertEqual(smoke_out["episodes"], 6)
            self.assertEqual(smoke_out["mix"], summary["sha256"])


if __name__ == "__main__":
    unittest.main()
