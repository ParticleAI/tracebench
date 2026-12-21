"""Offline user workflows and checks for failure, recovery and paired evidence."""
from collections import Counter
import contextlib
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark
from tracebench import console
from tracebench import experiment
from tracebench import insights
from tracebench import paired
from tracebench import planning
from tracebench import reproducer
from tracebench import scale
from tracebench import scale_audit
from tests import test_cli
from tracebench import transport


def wait_until(condition):
    until = time.monotonic()+3
    while time.monotonic() < until:
        if condition():
            return True
        time.sleep(.01)
    return False


def cli(*args):
    stdout, stderr = io.StringIO(), io.StringIO()
    with patch.object(sys, "argv", ["benchmark.py", *map(str, args)]), \
            contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = benchmark.main()
    return code, stdout.getvalue(), stderr.getvalue()


class PlanningTests(unittest.TestCase):
    def test_tool_reset_warning_in_preview(self):
        command = ["run", "--preset", "quick", "--dry-run", "--format", "json",
                   "--endpoint", "ws://127.0.0.1:8000/v1/responses"]
        for mode, tools, expected in (("stateful", True, True), ("stateless", True, False),
                                      ("stateful", False, False)):
            _, raw, _ = cli(*command, "--responses-mode", mode, *(["--chat-tools"] if tools else []))
            warnings = json.loads(raw)["points"][0]["warnings"]
            self.assertEqual(any("previous_response_id" in w for w in warnings), expected)

    def test_dry_run_is_offline_and_distinguishes_duration(self):
        with tempfile.TemporaryDirectory() as folder, patch("tracebench.transport.fetch", side_effect=AssertionError), \
                patch("benchmark.Client", side_effect=AssertionError), patch("tracebench.gpu.read", side_effect=AssertionError):
            out = Path(folder)/"result.json"
            code, reply, _ = cli("run", "--preset", "quick", "--all-sessions", "--dry-run",
                                 "--out", out, "--gpu", "all", "--format", "json")
            self.assertEqual(code, 0)
            self.assertFalse(out.exists())
            self.assertEqual(json.loads(reply)["total"], dict(requests=38, input_tokens=1040661, output_tokens=24179))
            plan = json.loads(cli("profile", "--dry-run", "--window", 1, "--edition", "256k",
                                  "--duration", "2m", "--sweep", "2,4,8", "--warmup", "4s",
                                  "--trials", 3, "--gpu-count", 8, "--gpu-hour-usd", "2.50",
                                  "--context-limit", 256000)[1])
            self.assertEqual(plan["legs"], 9)
            self.assertEqual(plan["scheduled_seconds"], 1116)
            self.assertAlmostEqual(plan["estimated_gpu_usd"], 6.2)
            self.assertIsNone(plan["total"]["requests"])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_impossible_sweep_cannot_spend_the_first_leg(self):
        with tempfile.TemporaryDirectory() as folder, patch("benchmark.Client", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "too many clients"):
                cli("scale", "--preset", "quick", "--all-sessions", "--sweep", "1,5",
                    "--out", Path(folder)/"test.json", "--endpoint", test_cli.URL, "--model", "test",
                    "--context-limit", 256000)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_filter_and_preset_overrides(self):
        plan = json.loads(cli("scale", "--preset", "multi-agent", "--coding-only", "--clients", 1,
                              "--duration", "3m", "--dry-run", "--context-limit", 256000)[1])
        self.assertEqual(plan["points"][0]["eligible_jobs"], 14)
        self.assertEqual(plan["scheduled_seconds"], 180)
        self.assertEqual(plan["points"][0]["clients"], 1)
        with self.assertRaisesRegex(ValueError, "268070"):
            cli("scale", "--preset", "long-context", "--context-limit", "256000", "--dry-run")
        self.assertEqual(planning.duration("45s"), 45)
        with self.assertRaises(ValueError):
            planning.duration("-1")

    def test_detects_model_and_continuous_usage(self):
        def post(body, demand, budget, start, meter):
            self.assertEqual(budget, 8)
            self.assertTrue(json.loads(body)["stream_options"]["continuous_usage_stats"])
            meter.observe(start+.1, 8)
            return 1.0, 2.0
        with patch.dict(os.environ, {"TRACEBENCH_MODEL": "", "TRACEBENCH_CONTEXT_LIMIT": "65536"}), \
                patch("tracebench.transport.fetch", return_value=b'{"data":[{"id":"secret-model","max_model_len":65536}]}'), \
                patch("tracebench.transport.Client.post", side_effect=post) as send:
            code, text, _ = cli("doctor", "--endpoint", "http://127.0.0.1:8000")
            self.assertEqual(code, 0)
            self.assertNotIn("secret-model", text)
            self.assertEqual(json.loads(text)["checks"]["continuous_usage"], "pass")
            self.assertEqual(send.call_count, 1)

    def test_rejected_stream_has_an_action(self):
        with patch("tracebench.transport.fetch", return_value=b'{"data":[]}'), \
                patch("tracebench.transport.Client.post", side_effect=transport.Rejected("http_401")):
            code, text, _ = cli("doctor", "--endpoint", test_cli.URL, "--model", "example", "--format", "table")
            self.assertEqual(code, 1)
            self.assertIn("--auth", text)

    def test_metadata_and_partial_writes(self):
        with patch.dict(os.environ, {"TRACEBENCH_API_KEY": "secret-value"}):
            with self.assertRaisesRegex(ValueError, "credentials"):
                experiment.metadata(SimpleNamespace(label="secret-value"))
            meta = experiment.metadata(SimpleNamespace(engine="example", host="secret-value"))
            self.assertEqual(meta["engine"], "example")
            self.assertNotIn("secret-value", json.dumps(meta))
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)/"test.json"
            with self.assertRaises(KeyboardInterrupt), experiment.output(dest) as out:
                out.write("{")
                raise KeyboardInterrupt
            self.assertFalse(dest.exists())
            experiment.write(dest, {})
            with self.assertRaises(FileExistsError):
                experiment.write(dest, {"changed": True})

    def test_resume_checks_remaining_files_before_execution(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            args = SimpleNamespace(command="scale", model="example", sweep="1,2", trials=2,
                                   out=root/"bench.json", resume=False, seed=1)
            journal = experiment.checkpoint(args)
            completed = root/"bench.clients-1.trial-001.json"
            experiment.write(completed, {"test": 1})
            journal.record(completed)
            args.resume = True
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertTrue(experiment.checkpoint(args).reuse(completed))
                self.assertFalse(journal.reuse(root/"bench.clients-1.trial-002.json"))
            args.seed += 1
            with self.assertRaisesRegex(ValueError, "settings"):
                experiment.checkpoint(args)
            args.seed -= 1
            completed.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                experiment.checkpoint(args)

    def test_live_deadline_warning(self):
        p = console.Progress(SimpleNamespace(progress=True, progress_interval=.1, max_lag_ms=10, clients=2))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            p.start()
            try:
                p.begin(time.perf_counter(), 40, 0)
                self.assertTrue(wait_until(lambda: "Dispatch pressure" in err.getvalue()))
                p.end("ok", 1, 3, 0)
            finally:
                p.finish()
        self.assertEqual(err.getvalue().count("Dispatch pressure"), 1)

    def test_progress_tracks_distinct_clients(self):
        p = console.Progress(SimpleNamespace(progress=True, max_lag_ms=100, clients=2))
        p.start()
        try:
            p.begin(time.perf_counter(), 0, 0)
            p.begin(time.perf_counter(), 50, 0)
            self.assertEqual((len(p.active), p.inflight), (1, 2))
            p.end("error", None, 12, 0)
            p.end("ok", 50, 3, 0)
            self.assertEqual((len(p.active), p.inflight, p.errors, p.tokens), (0, 0, 1, 3))
        finally:
            p.finish()


class DiagnosticTests(unittest.TestCase):
    def test_usage_only_primer_preserves_cut_and_stays_out_of_score(self):
        class Fixture:
            opened = reuses = 0

            async def post(self, body, demand, budget, sent, meter):
                self.opened += 1
                delta = {"content": "" if body.primer else "answer", "reasoning_content": ""}
                receipt = {"prompt_tokens": demand, "completion_tokens": budget}
                event = dict(choices=[dict(delta=delta, finish_reason="length")], usage=receipt)
                raw = b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n"
                return transport.parse_stream(io.BytesIO(raw), demand, budget, sent, 5,
                                              meter=meter, wire=body)

            async def close(self):
                pass

        with tempfile.TemporaryDirectory() as folder, patch("tracebench.scale.Pool", return_value=Fixture()):
            path = Path(folder)/"leg.json"
            code, _, _ = cli("scale", "--source", "window", "--window", "24", "--edition", "256k",
                             "--mid-session", "--warmup-turns", 0, "--rate", 1000000,
                             "--endpoint", "http://127.0.0.1:8000/v1/chat/completions",
                             "--model", "fixture", "--context-limit", 131072,
                             "--chat-overhead", 20, "--out", path)
            self.assertEqual(code, 0)
            doc = json.loads(path.read_bytes())
            self.assertEqual(doc["summary"]["warmup"]["usage_only_primers"], 1)
            self.assertEqual(doc["summary"]["ttft_ms"]["n"], len(doc["turns"]))
            self.assertEqual(doc["output_timing"]["reasoning_only"], 0)
            lane, ep, turn = doc["usage_only_primers"][0]
            first = doc["turns"][0]
            self.assertEqual((first["lane"], first["episode"], first["turn"]), (lane, ep, turn+1))
            self.assertTrue(benchmark.compare([path, path])["valid"])
            doc["usage_only_primers"][0][2] += 1
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "primer"):
                benchmark.compare([path, path])

    def test_thresholds_direction_and_ci(self):
        def pair(ttft, throughput):
            vals = {k: None for k in paired.METRICS}
            vals.update(ttft_p90=ttft, throughput=throughput)
            return dict(valid=True, right_vs_left_percent=vals, workload_mix={"tv": {"input_tokens": .2}})
        legs = [pair(17.9, -3.6), pair(19.6, -3.7)]
        limits = paired.thresholds(["ttft_p90=5", "throughput=3"])
        result = paired.evaluate(legs, limits)
        self.assertEqual(result["verdict"], "regression")
        self.assertEqual(result["metrics"]["throughput"]["gate"], "regression")
        self.assertIsNone(result["metrics"]["ttft_p90"]["ci95"])
        legs.append(pair(15.2, -3.8))
        ci = paired.evaluate(legs, limits)["metrics"]["throughput"]["ci95"]
        self.assertAlmostEqual(ci[0], -3.8)
        self.assertAlmostEqual(ci[1], -3.6)
        self.assertEqual(paired.evaluate(legs, limits, .1)["verdict"], "inconclusive")
        self.assertEqual(paired.evaluate([pair(1, None)], limits)["verdict"], "inconclusive")
        self.assertEqual(paired.evaluate([pair(5, -3)], limits)["verdict"], "pass")
        legs[0]["valid"] = False
        self.assertEqual(paired.evaluate(legs, limits)["verdict"], "invalid")

    def test_saved_legs_and_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for i, count in enumerate((5, 2, None, 7)):
                doc = test_cli.ScaleComparisonTests().leg(count)
                path = Path(folder)/f"{i}.json"
                experiment.write(path, doc)
                paths.append(path)
            self.assertEqual(cli("compare", paths[0], paths[1], "--threshold", "throughput=1")[0], 3)
            self.assertEqual(cli("compare", paths[0], paths[2], "--threshold", "throughput=1")[0], 4)
            c, out, _ = cli("compare", "--baseline", paths[0], paths[1], "--candidate", paths[2], paths[3])
            self.assertEqual(c, 0)
            self.assertEqual(json.loads(out)["paired"]["pairs"], 2)
            with self.assertRaisesRegex(ValueError, "distinct"):
                cli("compare", "--baseline", paths[0], paths[0], "--candidate", paths[1], paths[2])
            with self.assertRaisesRegex(ValueError, "settings"):
                cli("compare", paths[0], self.changed(folder, doc))

    @staticmethod
    def changed(folder, doc):
        path = Path(folder)/"changed.json"
        experiment.write(path, doc | {"rate": 100})
        return path

    def test_replay_restores_actual_causal_edges(self):
        args = test_cli.options("scale", "--source", "particle", "--topology", "nested", "--clients", "1")
        _, source, sha = scale.prepare(args, lambda *_: SimpleNamespace())
        work, graph = source[0]
        last_task = (0, len(graph.streams[0][-1])-1)
        _, n, b, node = graph.turn(last_task)
        row = dict(episode=0, turn=last_task[1], sent=0, end=1, due=0, ttft_ms=17, tpot_ms=None,
                   job=0, status="ok", kind=0, input_tokens=n, output_budget=b, lane=0, play=0,
                   namespace=[work.index, 0], prefix=node)
        base = test_cli.ScaleComparisonTests().leg(1)
        doc = base | dict(source="particle", edition="full", window=None, topology="nested",
                          seconds=0, sha256=sha, turns=[row], rate=1)
        spec = SimpleNamespace(result=SimpleNamespace(read_bytes=lambda: b"source"), case=None,
                               max_requests=100, before=0, after=0, row=0)
        artifact = reproducer.build(spec, doc)
        plan, _ = reproducer.validate(artifact)
        self.assertEqual(len(plan["nodes"]), len(graph.order))
        self.assertTrue(any(r["parent"] == 1 for r in plan["nodes"]))
        self.assertEqual(reproducer.describe(plan)["restored"], len(graph.order)-1)
        corrupt = deepcopy(artifact)
        corrupt["plan"]["nodes"][plan["focus"]]["deps"] = []
        corrupt["sha256"] = reproducer.digest(corrupt["plan"])
        with self.assertRaisesRegex(ValueError, "dependency"):
            reproducer.validate(corrupt)
        spec.max_requests = 1
        with self.assertRaisesRegex(ValueError, "closure"):
            reproducer.build(spec, doc)

    def test_rivals_and_preceding_scrape(self):
        doc = test_cli.ScaleComparisonTests().leg(1)
        a, b = doc["turns"]
        b.update(sent=.01, end=.9, due=.009, ttft_ms=180, cached_tokens=0)
        a.update(sent=.005, due=.004, end=.2, ttft_ms=80)
        # Independent lanes. Do not count future samples or the focal request itself.
        b.update(lane=1, job=1, episode=3, turn=0)
        doc["clients"] = 2
        doc["telemetry"] = {"series": [{"seconds": .002, "queue": 4}, {"seconds": .011, "queue": 20}]}
        rows = insights.records(doc)
        r = rows[1]["fields"]
        self.assertEqual((r["other_inflight"], r["other_prefills"], r["queue_at_scrape"]), (1, 1, 4))
        self.assertEqual(insights.tails(rows, "ttft", 99, 10)["rows"][0]["row"], 1)
        single = insights.mix(rows[:1])
        other = insights.mix(rows[1:])
        self.assertEqual(insights.mix_delta(single, other)["tv"]["other_inflight"], 1)
        self.assertIsNone(single["cached_tokens"]["fraction"])
        spec = SimpleNamespace(result=SimpleNamespace(read_bytes=lambda: b"source"), case=None,
                               max_requests=100, before=0, after=0, row=1)
        plan = reproducer.build(spec, doc)["plan"]
        self.assertEqual(len(plan["nodes"]), 2)

    def test_ws_reset_reasons_and_redaction(self):
        timing = dict(ws_bytes=50, ws_tokenizer_bytes=10, ws_tokenizer_ms=2, ws_reset=True,
                      ws_continued=False, ws_reused=True, connect_ms=0)
        rows = [dict(status="ok", client_timing=timing | {"ws_reset_reason": label})
                for label in ("tool_output", "prefix_break", "insufficient_budget", "untrusted-data")]
        stats = insights.responses_breakdown(dict(mode="recorded", turns=rows))
        self.assertEqual(sum(stats["reset_reasons"].values()), 4)
        self.assertNotIn("untrusted-data", json.dumps(stats))

    def test_revalidate_warmup_frontier(self):
        args = test_cli.options("scale", "--source", "particle", "--session", "1", "--warmup-turns", "2")
        _, source, _ = scale.prepare(args, lambda *_: SimpleNamespace())
        args.warmup_releases = [[[[0, 0]], [[1, 0], [2, 0]]]]
        play, done = scale_audit.first_cut(args, source, 0, Counter())
        self.assertEqual((play, done), (0, {(0, 0), (1, 0), (2, 0)}))
        args.warmup_releases[0][1] = [[1, 4]]
        with self.assertRaisesRegex(ValueError, "release"):
            scale_audit.first_cut(args, source, 0, Counter())
