"""Offline invariants. No credentials, Docker daemon or local model required."""

import asyncio
import csv
import gzip
import json
import shutil
import zipfile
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
                             {"coverage", "deadlines", "arrivals", "burst", "medians", "first-token"})
            self.assertIn("1.5 s,43.5,792.6,0,3", (folder / "tables/deadlines.csv").read_text())
            self.assertIn("Even,vLLM,Episodes,99.0%,85.4%,4.2%,0.0%,0.0%", (folder / "tables/arrivals.csv").read_text())
            with (folder / "tables/first-token.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 20)
            at_two = [r for r in rows if r["even_episode_starts_per_second"] == "2"]
            self.assertEqual([r["trial"] for r in at_two], ["1", "2", "3", "median"])
            self.assertEqual([r["calls_per_engine"] for r in at_two], ["629", "636", "612", ""])
            keys = ("sglang_p90_s", "sglang_p99_s", "vllm_p90_s", "vllm_p99_s")
            self.assertEqual([round(float(at_two[-1][k]), 2) for k in keys],
                             [1.38, 25.74, 8.73, 11.03])

    def test_first_token_table_pairs_and_retries(self):
        from experiments.deepseek_1214.report import first_token_table

        def row(engine, rep, ms, count, attempt=0, valid=True):
            return dict(engine=engine, family="even", x=2, rep=rep, attempt=attempt,
                        workload_sha256="same", completed=count, paired_valid=valid,
                        ttft=ms, ttft99=ms * 3)

        rows = [row(e, 1, 99000, 100, valid=False) for e in servers.NAMES]
        rows += [row("vllm", 2, 500, 9), row("sglang", 1, 1000, 100, 1),
                 row("vllm", 1, 1500, 100, 1), row("sglang", 2, 3000, 9)]
        self.assertEqual(first_token_table(rows)[1:], [
            [2, 1, 100, 1, 3, 1.5, 4.5],
            [2, 2, 9, 3, 9, 0.5, 1.5],
            [2, "median", "", 2, 6, 1, 3],
        ])
        for bad in (rows[:-1], rows + [rows[-1]], rows[:-1] + [dict(rows[-1], completed=8)]):
            with self.assertRaises(ValueError):
                first_token_table(bad)

    def test_manifest_refuses_old_settings(self):
        from experiments.deepseek_1214.reproduce import check_launch
        manifest = dict(images={e: servers.config(e) for e in servers.NAMES},
                        model=servers.MODEL, revision=servers.REVISION, preset="agentic")
        check_launch(manifest, "agentic")
        args = manifest["images"]["sglang"]["args"]
        args[args.index("--max-running-requests") + 1] = "48"
        with self.assertRaisesRegex(ValueError, "launch mismatch"):
            check_launch(manifest, "agentic")

    def test_archive_rejects_partial_or_unexpected_inputs(self):
        from experiments.deepseek_1214.reproduce import unpack_records
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "subset.zip"
            with zipfile.ZipFile(path, "w") as bundle:
                bundle.writestr("../outside", "unexpected")
            with self.assertRaisesRegex(ValueError, "unexpected or incomplete"):
                unpack_records(path, folder)

    def test_published_records_and_launch(self):
        from experiments.deepseek_1214.reproduce import unpack_records
        archive = Path(__file__).parent / "published" / "records.zip"
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            unpack_records(archive, folder)
            self.assertTrue((folder / "launch.json").is_file())
            for p in study.design():
                for engine in servers.NAMES:
                    self.assertTrue((folder / f"{p.name}-{engine}.json.gz").is_file())

    def test_disjoint_images(self):
        self.assertFalse(set(servers.devices("vllm")) & set(servers.devices("sglang")))
        for name in servers.NAMES:
            self.assertIn("@sha256:", servers.IMAGES[name])
            self.assertIn(servers.MODEL, servers.config(name)["args"])
        self.assertEqual(servers.config("vllm")["args"][0], "/weights/snapshots/" + servers.REVISION)

    def test_sglang_agentx_preset(self):
        config = servers.config("sglang")
        args = config["args"]
        self.assertIn("/b200-fp4-mtp/agentic.yaml", config["recipe"])
        for key, value in {
            "--schedule-policy": "shortest-prefill-first",
            "--mem-fraction-static": "0.8",
            "--max-running-requests": "8",
            "--cuda-graph-max-bs-decode": "8",
            "--cuda-graph-backend-prefill": "breakable",
            "--swa-prefix-tails": "1536",
            "--chunked-prefill-size": "8192",
            "--speculative-dspark-block-size": "5",
            "--tensor-parallel-size": "4",
            "--expert-parallel-size": "1",
        }.items():
            self.assertEqual(args.count(key), 1)
            self.assertEqual(args[args.index(key) + 1], value)
        placement = json.loads(args[args.index("--engram-config") + 1])
        self.assertEqual(placement, {"placement": "cpu"})
        self.assertIn("--enable-decoder-swa-bounded-replay", args)
        self.assertIn("--language-model-only", args)
        self.assertNotIn("--prefill-decode-interval", args)
        self.assertEqual(config["env"]["SGLANG_OPT_ENGRAM_EXTEND_HASH"], "1")
        self.assertFalse(any("ENGRAM_HOST_TABLE" in k for k in config["env"]))
        self.assertNotIn("--engram-config", servers.config("sglang", "throughput")["args"])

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
