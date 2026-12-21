"""Protocol tests with generated data only."""
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tracebench import calibration
from tracebench import fidelity
from tracebench import telemetry
from tracebench.parallel import graph
from tests.test_benchmark import tiny
from tracebench.transport import Rejected, Wire, parse_stream
from tracebench.workload import Materializer


def options(**overrides):
    values = dict(endpoint="http://127.0.0.1/v1/chat/completions", model="fixture",
                  chat_tools=True, chat_overhead=None, routing="parent", spec_profile=None)
    return SimpleNamespace(**(values | overrides))


def sse(events, wire):
    raw = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
    clock = iter(i / 100 for i in range(1, 40))
    return parse_stream(io.BytesIO(raw + b"data: [DONE]\n\n"), 500, 4, 0, 2,
                        lambda: next(clock), wire=wire)


class ChatTests(unittest.TestCase):
    def test_template_and_tools(self):
        def tokenize(url, suffix, body, **kwargs):
            request = json.loads(body)
            self.assertTrue(url.endswith("/tokenize"))
            return json.dumps({"count": 31 + request["messages"][0]["content"].count(" ")})

        with patch("tracebench.fidelity.fetch", tokenize):
            overhead = fidelity.fit_chat(options(), None)
        self.assertEqual(overhead, 31)
        m = fidelity.ChatMaterializer(tiny())
        client = fidelity.Features(options(), overhead)
        wire = client.prepare("test", m, 0, 0, m.prompt(0, 0), 3, False, 0, None, None)
        doc = json.loads(wire.body)
        self.assertNotIn("prompt", doc)
        self.assertEqual(len(doc["messages"][0]["content"].split()) - 1 + overhead, 513)
        self.assertEqual(doc["messages"][-1]["role"], "tool")
        self.assertEqual(doc["tools"][0]["function"]["name"], "read_file")

    def test_template_mismatch(self):
        with patch("tracebench.fidelity.fetch", return_value=b'{"count": 6000}'):
            with self.assertRaisesRegex(ValueError, "chat tokenizer"):
                fidelity.fit_chat(options(), None)

    def test_routing_scope_and_isolation(self):
        win = graph(1)[0]
        m = Materializer(win)
        feat = fidelity.Features(options(chat_tools=False), None)

        def keys(ep, pos, cycle=0):
            return feat.prepare("stub", m, ep, pos, b"[1]", 1, False, cycle, None, None).headers
        parent = keys(0, 0)
        self.assertEqual(parent, keys(0, 1))
        self.assertNotEqual(parent, keys(0, 0, 1))
        self.assertNotEqual(keys(1, 0)["X-Session-ID"], keys(2, 0)["X-Session-ID"])
        self.assertEqual(keys(1, 0)["X-Parent-Session-ID"], parent["X-Session-ID"])
        self.assertEqual(keys(1, 0), keys(1, 1))

    def test_stream_receipts(self):
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "hello"}}]},
            {"choices": [{"delta": {"content": "!"}, "finish_reason": "length"}]},
            {"choices": [], "sglext": {"spec_tokens_details": {
                "spec_correct_drafts_histogram": [1, 0, 1], "spec_verify_ct": 2}}},
            {"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 4,
                                        "prompt_tokens_details": {"cached_tokens": 256}}},
        ]
        wire = Wire(b"", chat=True, details=True)
        first, tpot = sse(events, wire)
        self.assertGreater(tpot, 0)
        self.assertEqual(wire.observations, {"spec_hist": [1, 0, 1], "spec_source": "final_details", "cached_tokens": 256})
        with self.assertRaises(Rejected):
            sse(events, Wire(b"", chat=True))
        events[-1]["usage"]["prompt_tokens"] = 499
        with self.assertRaisesRegex(Rejected, "token_mismatch"):
            sse(events, Wire(b"", chat=True, details=True))


class CalibrationTests(unittest.TestCase):
    def test_calibration_and_drift(self):
        ref = calibration.combine([[2, 1], [0, 1, 4]], 2)
        self.assertEqual(ref["survival"], [.75, .5])
        self.assertEqual(ref["mean_tokens_per_step"], 2.25)
        cfg = dict(mode="simulate", profile=dict(schema=1, target=ref), max_tv=.05)
        params = calibration.controls(cfg, "fixture", 5)["custom_params"]
        self.assertEqual(params["sim_acc_rates"], [.75, .5])
        for h, expected in (([2, 2, 4], True), ([8], False), (None, False), ([0, 0, 0, 1], False)):
            r = {"status": "ok", "spec_hist": h}
            self.assertEqual(calibration.score([r], cfg)["eligible"], expected)
        with self.assertRaises(ValueError):
            calibration.histogram({"spec_correct_drafts_histogram": [0, -1]})
        with self.assertRaises(ValueError):
            calibration.histogram({"spec_correct_drafts_histogram": [1], "spec_verify_ct": 3})

    def test_no_false_calibrated_result(self):
        ref = calibration.combine([[3, 2]], 1)
        cfg = dict(mode="measure", profile=dict(schema=1, target=ref), max_tv=.05)
        doc = dict(features={"spec": cfg}, mode="recorded", summary={"valid": True},
                   turns=[dict(status="ok", spec_hist=None)])
        fidelity.augment(doc, doc)
        self.assertFalse(doc["summary"]["valid"])
        self.assertFalse(doc["calibration"]["eligible"])


class MetricsTests(unittest.TestCase):
    def test_rank_filter_and_resets(self):
        def sample(t, q, hit):
            raw = f'''sglang:num_queue_reqs{{tp_rank="0",model="discard"}} 2
sglang:num_queue_reqs{{tp_rank="1"}} 20
sglang:num_running_reqs 5
sglang:token_usage 0.8
sglang:cached_tokens_total {hit}
sglang:prompt_tokens_total {q}
sglang:evicted_tokens_total {q}
'''.encode()
            return (t, *telemetry.parse(raw))
        stats = telemetry.summarize([sample(0, 0, 0), sample(1, 10, 8)], 0)
        self.assertEqual(stats["cache_hit_fraction"], .8)
        self.assertEqual(stats["gauges"]["queue"]["peak"], 2)
        self.assertEqual(stats["counter_deltas"]["evicted_tokens"], 10)
        self.assertNotIn("discard", json.dumps(stats))
        reset = telemetry.summarize([sample(0, 5, 3), sample(1, 2, 1)], 0)
        self.assertFalse(reset["complete"])
        self.assertIsNone(reset["cache_hit_fraction"])

    def test_missing_counters(self):
        raw = b"vllm:kv_cache_usage_perc 0.5\nvllm:num_requests_waiting 0\n"
        stats = telemetry.summarize([(0, *telemetry.parse(raw))], 1)
        self.assertFalse(stats["available"])
        self.assertNotIn("evictions", stats["counter_deltas"])
        self.assertIsNone(stats["cache_hit_fraction"])


class ReviewRegression(unittest.TestCase):
    def test_cache_observations_without_routing(self):
        from tracebench.transport import observations, payload
        wire = payload("test", b"[1]", 4)
        events = [{"choices": [{"text": "ok", "finish_reason": "length"}]},
                  {"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 4,
                                             "prompt_tokens_details": {"cached_tokens": 256}}}]
        sse(events, wire)
        self.assertEqual(observations(wire), {"cached_tokens": 256})

    def test_metadata_only_role_does_not_hide_timed_output(self):
        from tracebench.transport import IntervalMeter
        for delta, exact in (({"role": "assistant", "content": ""}, True),
                             ({"role": "assistant", "tool_calls": None}, True),
                             ({"role": "assistant", "reasoning_content": None}, True),
                             ({"role": "assistant", "content": "unknown"}, False),
                             ({"role": "assistant", "reasoning_content": "unknown"}, False)):
            events = [{"choices": [{"delta": delta}]},
                      {"choices": [{"delta": {"content": "a"}}], "usage": {"completion_tokens": 2}},
                      {"choices": [{"delta": {"content": "b"}, "finish_reason": "length"}],
                       "usage": {"prompt_tokens": 500, "completion_tokens": 4}}]
            raw = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
            meter = IntervalMeter(1, 4)
            times = iter(range(1, 8))
            parse_stream(io.BytesIO(raw + b"data: [DONE]\n"), 500, 4, 0, 10, lambda: next(times),
                         meter=meter, wire=Wire(b"", chat=True))
            self.assertEqual(meter.tokens(4), 2 if exact else None)

    def test_calibration_must_cover_boundary_traffic(self):
        target = calibration.combine([[2, 2]], 1)
        config = dict(profile=dict(schema=1, target=target), max_tv=.05, mode="measure")
        for sent, end, tokens in ((0, 2, 2), (9, 12, 99), (0, 12, None)):
            doc = dict(features={"spec": config}, mode="profile", warmup_s=1, duration_s=9,
                       summary={"valid": True, "tpot_comparison_eligible": True},
                       turns=[dict(sent=1, end=3, status="ok", spec_hist=[1, 1]),
                              dict(sent=sent, end=end, status="ok", interval_tokens=tokens)])
            fidelity.augment(doc, doc)
            self.assertFalse(doc["summary"]["valid"])
            self.assertEqual(doc["calibration"]["expected_requests"], 2)
            self.assertEqual(doc["calibration"]["observed_requests"], 1)
            self.assertFalse(doc["summary"]["tpot_comparison_eligible"])

    def test_retraction_counter(self):
        raw = b'sglang:num_retracted_requests_total{tp_rank="0"} 123\n'
        _, _, counters = telemetry.parse(raw)
        self.assertEqual(sum(counters["retractions"].values()), 123)

    def test_no_partial_workload_on_template_error(self):
        import benchmark
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            for cmd in (["run", "--window", "24"], ["parallel", "--case", "all"],
                        ["profile", "--window", "24", "--clients", "2", "--duration", "15m",
                         "--parallel-every", "5"]):
                output = Path(d) / "result.json"
                argv = ["benchmark.py", *cmd, "--model", "fixture", "--endpoint",
                        "http://127.0.0.1/v1/chat/completions", "--context-limit", "1048576",
                        "--chat-overhead", "3000", "--out", str(output)]
                with patch("sys.argv", argv), patch("benchmark.Client.post") as post:
                    with self.assertRaisesRegex(ValueError, "chat template"):
                        benchmark.main()
                    post.assert_not_called()
                    self.assertFalse(output.exists())

    def test_empty_finish_requires_a_complete_count(self):
        from tracebench.transport import IntervalMeter
        for count, expected in ((4, 2), (3, None)):
            events = [
                {"choices": [{"delta": {"content": "ab"}}], "usage": {"completion_tokens": 2}},
                {"choices": [{"delta": {"content": "cd"}}], "usage": {"completion_tokens": count}},
                {"choices": [{"delta": {"role": None}, "finish_reason": "length"}]},
                {"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 4}},
            ]
            data = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
            times = iter(range(1, 12))
            meter = IntervalMeter(2, 4)
            parse_stream(io.BytesIO(data + b"data: [DONE]\n"), 500, 4, 0, 20, lambda: next(times),
                         meter=meter, wire=Wire(b"", chat=True))
            self.assertEqual(meter.tokens(4), expected)

    def test_canonical_counter_wins(self):
        first = 'sglang:num_retracted_requests_total{tp_rank="0"} 4\n'
        alias = 'sglang:num_retracted_reqs_total 100\n'
        for lines in [first + alias, alias + first]:
            _, _, counters = telemetry.parse(lines.encode())
            self.assertEqual(sum(counters["retractions"].values()), 4)

    def test_calibration_limit_is_inclusive(self):
        ref = calibration.combine([[1, 1]], 1)
        cfg = dict(profile=dict(schema=1, target=ref), max_tv=.05)
        for hits in (109, 110, 111):
            score = calibration.score([dict(status="ok", spec_hist=[hits, 200-hits])], cfg)
            self.assertEqual(score["eligible"], hits <= 110)
            if hits == 110:
                self.assertEqual(score["total_variation"], .05)

    def test_coverage_and_uncalibrated_ordering(self):
        from tracebench.profiles import comparison
        ref = calibration.combine([[1, 1]], 1)
        cfg = dict(profile=dict(schema=1, target=ref), max_tv=.05)
        doc = dict(features={"spec": cfg}, mode="profile", warmup_s=1, duration_s=9,
                   summary=dict(valid=True, tpot_comparison_eligible=True, interval_output_tokens=100,
                                interval_output_tokens_lower=100, interval_output_tokens_upper=100),
                   turns=[dict(sent=2, end=4, status="ok", spec_hist=[1, 1], output_budget=20),
                          dict(sent=4, end=15, status="ok", interval_tokens=80)])
        fidelity.augment(doc, doc)
        self.assertEqual(doc["calibration"]["interval_token_coverage"], .2)
        self.assertEqual(doc["calibration"]["boundary_missing_histograms"], 1)
        baseline = dict(valid=True, tpot_comparison_eligible=True,
                        interval_output_tokens_lower=90, interval_output_tokens_upper=90)
        decision = comparison(baseline, doc["summary"])
        self.assertFalse(decision["valid"])
        self.assertEqual(decision["raw_interval_throughput"], "right_higher")
        self.assertEqual(decision["interval_throughput"], "inconclusive")

    def test_early_speculative_histogram_cannot_claim_full_coverage(self):
        early = {"spec_tokens_details": {"spec_correct_drafts_histogram": [0, 1]}}
        final = {"spec_tokens_details": {"spec_correct_drafts_histogram": [3, 0]}}
        receipt = {"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 4}}
        events = [
            {"choices": [{"text": "ab"}], "usage": {"completion_tokens": 2}, "sglext": early},
            {"choices": [{"text": "cd", "finish_reason": "length"}]},
        ]
        wire = Wire(b"data", details=True)
        sse(events + [receipt], wire)
        self.assertNotIn("spec_hist", wire.observations)
        for ending in [
                [events[-1] | {"sglext": final}, receipt],
                [events[-1], {"choices": [], "sglext": final}, receipt],
                [events[-1], receipt | {"sglext": final}]]:
            wire = Wire(b"data", details=True)
            sse([events[0]] + ending, wire)
            self.assertEqual(wire.observations["spec_hist"], [3, 0])

    def test_zero_step_saved_histogram_is_missing(self):
        cfg = {"profile": {"schema": 1, "target": calibration.combine([[1, 1]], 1)},
               "mode": "measure", "max_tv": .05}
        rows = [dict(status="ok", sent=1, end=2, interval_tokens=2, spec_hist=[4, 4]),
                dict(status="ok", sent=3, end=11, interval_tokens=6, spec_hist=[0, 0])]
        result = fidelity.profile_evidence({"warmup_s": 1, "duration_s": 9}, rows, cfg)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["observed_requests"], 1)
        self.assertEqual(result["interval_token_coverage"], .25)
        for value in [[True, 0], [-1], [1.0], "invalid"]:
            with self.assertRaises(ValueError):
                calibration.verified_counts(value)

    def test_cache_failure_does_not_poison_output(self):
        from benchmark import send
        from tracebench.transport import Client
        client = Client("http://127.0.0.1:8000/v1/completions", "test")
        def invalid(wire, *args):
            events = [{"choices": [{"text": "t", "finish_reason": "length"}]},
                      {"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 4,
                                                 "prompt_tokens_details": {"cached_tokens": 501}}}]
            return sse(events, wire)
        with patch.object(client, "post", invalid):
            r = send(client, Materializer(tiny()), 0, 0, 0, 0)
        self.assertEqual(r.status, "invalid_usage")
        self.assertIsNone(r.cached_tokens)

    def test_counters_with_different_workers(self):
        canonical = 'sglang:num_retracted_requests_total{worker="A",tp_rank="0"} 3\n'
        duplicate = 'sglang:num_retracted_reqs_total{tp_rank="0",worker="A"} 1\n'
        other = 'sglang:num_retracted_reqs_total{worker="B",tp_rank="0"} 5\n'
        nonleader = 'sglang:num_retracted_requests_total{worker="B",tp_rank="1"} 40\n'
        for text in [canonical + other + duplicate + nonleader, duplicate + nonleader + other + canonical]:
            _, _, counters = telemetry.parse(text.encode())
            self.assertEqual(sum(counters["retractions"].values()), 8)

class ReceiptValidation(unittest.TestCase):
    def config(self):
        return dict(mode="measure", receipt_version=calibration.RECEIPT_VERSION, max_tv=.05,
                    profile=dict(schema=1, target=calibration.combine([[1, 0]], 1)))

    def test_committed_step_bound(self):
        cfg = self.config()
        for count, ok in ((1, True), (351, True), (352, False), (400000, False)):
            r = dict(status="ok", spec_hist=[count, 0], output_budget=351,
                     spec_source="terminal_choice")
            result = calibration.score([r], cfg)
            self.assertEqual(result["eligible"], ok)
            self.assertEqual(result["observed_requests"], int(ok))
        self.assertFalse(calibration.score([r | {"spec_hist": [1], "spec_source": None}], cfg)["eligible"])

    def test_saved_counts_are_rechecked_against_original_budget(self):
        cfg = self.config()
        good = dict(status="ok", spec_hist=[2, 0], output_budget=3, spec_source="usage_trailer")
        run = dict(mode="recorded", features={"spec": cfg}, summary={"valid": True}, turns=[good])
        fidelity.augment(run, run)
        self.assertTrue(run["summary"]["valid"])
        for change in ({"spec_hist": [4, 0]}, {"spec_source": "intermediate"}):
            with self.assertRaisesRegex(ValueError, "inconsistent calibration"):
                fidelity.recheck(run | {"turns": [good | change]}, {"valid": True})

    def test_missing_receipt_version_is_raw_only(self):
        spec = self.config()
        del spec["receipt_version"]
        doc = dict(features={"spec": spec}, calibration={"eligible": True},
                   summary={"valid": True, "raw_valid": True, "attempted": 2})
        check = dict(valid=True, attempted=2)
        self.assertTrue(fidelity.recheck(doc, check))
        self.assertFalse(check["valid"])
        self.assertTrue(check["raw_valid"])
        with self.assertRaises(ValueError):
            fidelity.recheck(doc, dict(valid=True, attempted=3))

    def test_zero_receipt_placement_and_duplicate(self):
        zero = {"spec_tokens_details": {"spec_correct_drafts_histogram": [0, 0],
                                       "spec_verify_ct": 0}}
        text = {"choices": [{"text": "ok", "finish_reason": "length"}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 4}}
        dedicated = {"choices": [], "sglext": zero}
        for frames in ([text | {"sglext": zero}, usage], [text, dedicated, usage],
                       [text, usage | {"sglext": zero}]):
            wire = Wire(b"x", details=True)
            sse(frames, wire)
            self.assertNotIn("spec_hist", wire.observations)
        with self.assertRaisesRegex(Rejected, "duplicate_histogram"):
            sse([text, dedicated, dedicated, usage], Wire(b"x", details=True))
        zero["spec_tokens_details"]["spec_verify_ct"] = 1
        with self.assertRaisesRegex(Rejected, "invalid_histogram"):
            sse([text, dedicated, usage], Wire(b"x", details=True))

    def test_whitespace_and_reordered_rank_labels(self):
        for rank in ("tp_rank", "tensor_parallel_rank"):
            frames = []
            for t in (0, 1):
                lines = []
                for i in (0, 1):
                    fields = ['worker="example,worker"', f'{rank} = "{i}"']
                    tags = ",".join(fields if t else reversed(fields))
                    lines += [f'sglang:num_queue_reqs{{{tags}}} 3',
                              f'sglang:evicted_tokens_total{{{tags}}} {t * (11 + i)}']
                raw = "\n".join(lines if t else reversed(lines)).encode()
                frames.append((t, *telemetry.parse(raw)))
            report = telemetry.summarize(frames, 0)
            self.assertTrue(report["complete"])
            self.assertEqual(report["gauges"]["queue"]["peak"], 3)
            self.assertEqual(report["counter_deltas"]["evicted_tokens"], 11)
        with self.assertRaises(ValueError):
            telemetry.parse(b'sglang:num_queue_reqs{tp_rank="0",tensor_parallel_rank="1"} 3')
