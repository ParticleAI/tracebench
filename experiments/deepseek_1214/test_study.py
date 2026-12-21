"""Offline invariants. No credentials, Docker daemon or local model required."""

import asyncio
import gzip
import json
import shutil
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.deepseek_1214 import evidence, servers, study
from experiments.deepseek_1214.study import Point
from tracebench import async_http
from tracebench import telemetry
from tracebench import transport


class Offline:
    def wait(self, *a):
        pass

    def start(self, *a):
        self.origin = time.perf_counter()

    def finish(self):
        return dict(series=[])


class Tests(unittest.TestCase):
    @unittest.skipUnless(find_spec("matplotlib"), "optional chart dependency")
    def test_offline_study_outputs(self):
        from experiments.deepseek_1214.report import generate

        published = Path(__file__).parent / "published"
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            shutil.copyfile(published / "observations.json.gz", folder / "observations.json.gz")
            generate(folder)
            self.assertEqual((folder / "metrics.csv").read_bytes(), (published / "metrics.csv").read_bytes())
            figures = folder / "figures"
            names = {p.stem for p in figures.glob("*.png")}
            self.assertEqual(len(names), 9)
            for name in names:
                self.assertTrue((figures / f"{name}.svg").is_file())
                self.assertTrue((figures / f"{name}-outlined.svg").is_file())
            self.assertEqual({p.stem for p in (folder / "tables").glob("*.csv")},
                             {"coverage", "deadlines", "arrivals", "burst"})
            self.assertIn("1.5 s,40.0,46.3,1,2", (folder / "tables/deadlines.csv").read_text())
            self.assertIn("Even,vLLM,Episodes,96.9%,82.3%", (folder / "tables/arrivals.csv").read_text())

    def test_disjoint_images(self):
        self.assertFalse(set(servers.devices("vllm")) & set(servers.devices("sglang")))
        for name in servers.NAMES:
            self.assertIn("@sha256:", servers.IMAGES[name])
            self.assertIn(servers.MODEL, servers.config(name)["args"])
        self.assertEqual(servers.config("vllm")["args"][0], "/weights/snapshots/" + servers.REVISION)

    def test_paired_work(self):
        self.assertEqual(len(study.candidates()), 383)
        self.assertEqual(len({p.name for p in study.design()}), 66)
        self.assertEqual(len({p.salt for p in study.design()}), 66)
        a, s, d = study.schedule(Point("even", 2, 1))
        b, t, e = study.schedule(Point("bursty", 2, 1))
        self.assertEqual(d, e)
        self.assertEqual(a.nodes, b.nodes)
        self.assertEqual([x[1] for x in a.episodes], [x[1] for x in b.episodes])
        self.assertNotEqual(a.episodes, b.episodes)
        self.assertEqual(a.episodes[-1][0], 47500)
        self.assertEqual(sum(len(ts) for _, ts in a.episodes), 629)
        self.assertEqual(
            [x[1] for x in b.episodes], [x[1] for x in study.schedule(Point("bursty", 2, 1))[0].episodes]
        )

    def test_replacement_is_paired_but_cold(self):
        p = Point("even", 2, 1)
        retry = study.replacement(p)
        self.assertNotEqual(p.salt, retry.salt)
        self.assertEqual(study.schedule(p), study.schedule(retry))
        self.assertEqual(Point(**retry.record()), retry)
        self.assertNotIn("attempt", p.record())

    def test_controls(self):
        def budgets(w):
            return [(start, [(g, n, b) for g, n, b, _ in ts]) for start, ts in w.episodes]

        base, _, _ = study.schedule(Point("even", 2, 1))
        for key in ["shuffled", "isolated", "constant"]:
            w, _, _ = study.schedule(Point(key, 2, 1))
            self.assertTrue(all(parent == -1 for parent, _ in w.nodes))
            self.assertEqual(sum(len(ts) for _, ts in w.episodes), 629)
            if key == "isolated":
                self.assertEqual(budgets(w), budgets(base))
            else:
                self.assertEqual(len(w.episodes), 629)
        spike, s, _ = study.schedule(Point("spike", 1, 1, count=300))
        self.assertEqual(s["step"], [60, 30, 4])
        self.assertGreater(spike.episodes[-1][0], 150000)

    def test_timing_path(self):
        def post(self, body, n, b, st, **kw):
            time.sleep(0.007)
            return 1, 4 / (b - 1) if b > 1 else None

        async def apost(self, body, n, b, st, meter):
            await asyncio.sleep(0.007)
            meter.observe(time.perf_counter(), b)
            return 1, 4 / (b - 1) if b > 1 else None

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study.os, "sched_setaffinity", create=True),
            patch.object(servers, "cpuset", return_value={0}),
            patch.object(telemetry, "Monitor", return_value=Offline()),
            patch.object(transport.Client, "post", post),
            patch.object(async_http.Pool, "post", apost),
        ):
            for p in [Point("even", 1, 1, count=1), Point("clients", 4, 1, 1)]:
                path = Path(d) / f"{p.name}.gz"
                study.worker("vllm", p, path, Offline(), "agentic")
                with gzip.open(path) as f:
                    doc = json.load(f)
                row = evidence.verify(doc, p, "vllm")
                self.assertGreater(row["requests"], 0)
                doc["summary"]["performance"]["goodput"]["output_tokens_lower"] += 5
                with self.assertRaisesRegex(ValueError, "goodput"):
                    evidence.verify(doc, p, "vllm")


if __name__ == "__main__":
    unittest.main()
