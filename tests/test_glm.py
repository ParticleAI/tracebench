"""Reasoning deltas, tool finishes and cold-cache metric series."""
import io
import json
from types import SimpleNamespace
import unittest

from tracebench import fidelity
import benchmark
from tracebench import responses
from tracebench import telemetry
from tracebench import transport
from tests.test_benchmark import tiny
from tests.test_scoring import artifact


def chat(tools=True):
    args = SimpleNamespace(chat_tools=tools, routing="none", spec_profile=None)
    mat = fidelity.ChatMaterializer(tiny())
    wire = fidelity.Features(args, 8).prepare("fixture", mat, 0, 0, mat.prompt(0, 0),
                                             4, True, 0, None, None)
    transport.instrument(wire, 0)
    return wire


def chunk(delta, count=None, reason=None):
    data = {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
    if count is not None:
        data["usage"] = {"prompt_tokens": 513, "completion_tokens": count}
    return data


def run_stream(wire, events, tokens=4, demand=513):
    events = [*events, {"choices": [], "usage": {"prompt_tokens": demand, "completion_tokens": tokens}}]
    raw = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"
    ticks = iter(i // 2 + 1 for i in range(40))
    meter = transport.IntervalMeter(1.5, 3.5)
    first, tpot = transport.parse_stream(io.BytesIO(raw), 513, 4, 0, 30, lambda: next(ticks),
                                         meter=meter, wire=wire)
    return first, tpot, meter.tokens(4)


TOOL = {"tool_calls": [{"index": 0, "id": "private-id", "type": "function",
                       "function": {"name": "read_file", "arguments": ""}}]}
ARGS = {"tool_calls": [{"index": 0, "function": {"arguments": '{"private":1}'}}]}


class StreamTests(unittest.TestCase):
    def test_usage_only_chat_primer_requires_one_verified_token(self):
        def parse(*, primer=True, budget=1, tokens=1, prompt=513, finish="length",
                  receipt=True, done=True, numeric=False, content=""):
            wire = transport.Wire(b"", chat=not numeric)
            wire.primer = primer
            choice = {"text": content} if numeric else {
                "delta": {"role": "assistant", "content": content, "reasoning_content": ""}}
            raw = b'data: ' + json.dumps({"choices": [choice | {"finish_reason": finish}]}).encode() + b'\n'
            if receipt:
                usage = {"prompt_tokens": prompt, "completion_tokens": tokens}
                raw += b'data: ' + json.dumps({"choices": [], "usage": usage}).encode() + b'\n'
            if done:
                raw += b'data: [DONE]\n'
            return transport.parse_stream(io.BytesIO(raw), 513, budget, 0, 1, lambda: .1, wire=wire)

        self.assertEqual(parse(), (None, None))
        self.assertEqual(parse(content="ok"), (100, None))
        for flags, reason in [({"primer": False}, "empty_stream"), ({"numeric": True}, "empty_stream"),
                              ({"tokens": 0}, "token_mismatch"), ({"tokens": True}, "token_mismatch"),
                              ({"budget": 2, "tokens": 2}, "empty_stream"), ({"prompt": 0}, "token_mismatch"),
                              ({"finish": "stop"}, "unexpected_finish"), ({"receipt": False}, "missing_usage"),
                              ({"done": False}, "missing_done")]:
            with self.subTest(flags=flags), self.assertRaisesRegex(transport.Rejected, reason):
                parse(**flags)

    def test_clock_is_bound_to_chat_settings(self):
        args = SimpleNamespace(chat_tools=True, routing="none", spec_profile=None)
        opts = fidelity.Features(args, 8).settings
        missing_clock = {k: v for k, v in opts.items() if k != "ttft_clock"}
        self.assertNotEqual(fidelity.identity({"features": opts}), fidelity.identity({"features": missing_clock}))
        self.assertNotIn("ttft_clock", fidelity.Features(args, None).settings)
        with self.assertRaisesRegex(ValueError, "TTFT clock"):
            benchmark.compare([artifact({"features": opts}), artifact({"features": missing_clock})])

    def test_visibility_ignores_metadata_and_empty_reasoning(self):
        self.assertTrue(transport.visible({"delta": {"reasoning_content": "x"}}, True))
        self.assertFalse(transport.visible({"delta": {"role": "assistant", "reasoning_content": ""}}, True))
        self.assertFalse(transport.visible({"delta": {"reasoning_content": "x"}}, False))

    def test_split_tool_call_then_separate_terminal_and_usage(self):
        wire = chat()
        first, per, count = run_stream(wire, [chunk({"role": "assistant"}), chunk(TOOL, 1),
                                              chunk(ARGS, 4), chunk({}, reason="tool_calls")])
        self.assertEqual((first, per, count), (2000, 1000/3, 4))
        self.assertNotIn("private", json.dumps(wire.observations))

    def test_tool_finish_still_requires_evidence_and_exact_budget(self):
        for tokens, demand in ((3, 513), (5, 513), (4, 514), (True, 513)):
            with self.subTest(tokens=tokens, demand=demand), self.assertRaisesRegex(transport.Rejected, "token_mismatch"):
                run_stream(chat(), [chunk(TOOL, reason="tool_calls")], tokens, demand)
        for wire, event in [(chat(False), chunk(TOOL, reason="tool_calls")),
                            (chat(), chunk({"content": "plain"}, reason="tool_calls")),
                            (chat(), chunk(TOOL, reason="stop")),
                            (chat(), chunk(TOOL, reason="content_filter")),
                            (transport.Wire(b""), {"choices": [{"text": "x", "finish_reason": "tool_calls"}]})]:
            with self.assertRaisesRegex(transport.Rejected, "unexpected_finish"):
                run_stream(wire, [event])

    def test_reasoning_only_and_control_deltas(self):
        wire = chat(False)
        result = run_stream(wire, [chunk({"role": "assistant", "reasoning_content": ""}),
                                   chunk({"reasoning_content": "private"}, 1),
                                   chunk({"reasoning_content": "thought"}, 4),
                                   chunk({"reasoning_content": None}, reason="length")])
        self.assertEqual(result, (2000, 1000/3, 4))
        self.assertNotIn("private", json.dumps(wire.observations))
        self.assertEqual(wire.observations["client_timing"]["first_count"], 1)

    def test_reasoning_precedes_answer(self):
        wire = chat()
        first, tpot, _ = run_stream(wire, [chunk({"reasoning_content": "reason"}, 1),
                                           chunk({"content": "answer"}, 4, "length")])
        self.assertEqual((first, tpot), (1000, 1000/3))
        self.assertEqual(wire.observations["client_timing"]["first_content_or_tool_ms"], 2000)

    def test_mixed_output_timing_and_sanitized_recheck(self):
        rows = []
        for last, reason in [({"reasoning_content": "private"}, "length"), (TOOL, "tool_calls")]:
            wire = chat()
            first, _, _ = run_stream(wire, [chunk({"reasoning_content": "private"}, 1),
                                            chunk(last, 4, reason)])
            rows.append(dict(status="ok", ttft_ms=first, **wire.observations))
        doc = dict(mode="recorded", features=dict(chat=True, chat_tools=True,
                                                   ttft_clock="first_generated_delta"), turns=rows)
        fidelity.augment(doc, doc)
        stats = doc["output_timing"]
        self.assertEqual((stats["tool_finishes"], stats["reasoning_only"]), (1, 1))
        self.assertEqual(stats["first_content_or_tool_ms"]["n"], 1)
        self.assertNotIn("private", json.dumps(doc))
        self.assertFalse(fidelity.recheck(doc, {}))
        stats["reasoning_only"] += 1
        with self.assertRaisesRegex(ValueError, "output timing"):
            fidelity.recheck(doc, {})

    def test_unmetered_reasoning_is_not_a_control(self):
        first, _, count = run_stream(chat(), [chunk({"role": "assistant", "reasoning_content": "x"}),
                                              chunk({"content": "answer"}, 4, "length")])
        self.assertEqual(first, 1000)
        self.assertIsNone(count)
        for bad in (False, 0, [], {}):
            with self.assertRaisesRegex(transport.Rejected, "invalid_event"):
                run_stream(chat(), [chunk({"reasoning_content": bad, "content": "ok"}, 4, "length")])
        with self.assertRaisesRegex(transport.Rejected, "empty_stream"):
            run_stream(chat(), [chunk({"role": "assistant", "reasoning_content": ""}, 4, "length")])

    def test_responses_reasoning_only(self):
        decoder = responses.Decoder(513, 4)
        decoder.feed({"type": "response.created", "response": {"id": "r"}}, 1)
        decoder.feed({"type": "response.reasoning_text.delta", "delta": "x"}, 2)
        self.assertTrue(decoder.feed({"type": "response.completed", "response": {
            "id": "r", "status": "completed", "usage": {"input_tokens": 513, "output_tokens": 4}}}, 3))
        self.assertEqual((decoder.first, decoder.last), (2, 2))


def scrape(i, series):
    text = f'sglang:prompt_tokens_total{{worker="private",is_streaming="true"}} {i*100}\n'
    for worker, source, value in series:
        text += f'sglang:cached_tokens_total{{worker="{worker}",cache_source="{source}"}} {value}\n'
    return (i, *telemetry.parse(text.encode()))


class ColdCounters(unittest.TestCase):
    def test_new_cache_series_requires_a_known_sglang_source(self):
        for metric in ('vllm:prefix_cache_hits_total{cache_source="host"}',
                       'sglang:cached_tokens_total{worker="private"}',
                       'sglang:cached_tokens_total{cache_source="unexpected"}'):
            engine = metric.split(":")[0]
            base = ("sglang:num_running_reqs 0" if engine == "sglang" else "vllm:num_requests_running 0")
            samples = [(i, *telemetry.parse(s.encode())) for i, s in enumerate((base, base+"\n"+metric+" 8"))]
            result = telemetry.summarize(samples, 0)
            self.assertFalse(result["complete"])
            self.assertNotIn("cache_hits", result["counter_deltas"])

    def test_total_fallback_and_rank_filtering(self):
        first = telemetry.parse(b"sglang:num_running_reqs 0")
        second = telemetry.parse(b'sglang:cached_tokens_total{cache_source="total",tp_rank="0"} 12\n'
                                 b'sglang:cached_tokens_total{cache_source="total",tp_rank="1"} 12\n')
        result = telemetry.summarize([(0, *first), (1, *second)], 0)
        self.assertTrue(result["complete"])
        self.assertEqual(result["counter_deltas"]["cache_hits"], 12)
        self.assertFalse(telemetry.summarize([(0, *first), (1, *second)], 1)["complete"])
    def test_new_device_and_host_charge_the_first_hits(self):
        result = telemetry.summarize([scrape(0, []), scrape(1, [("private", "device", 45)]),
                                      scrape(2, [("private", "device", 70), ("private", "host", 10)])], 0)
        self.assertTrue(result["complete"])
        self.assertEqual(result["counter_deltas"]["cache_hits"], 80)
        self.assertEqual(result["cache_hit_fraction"], .4)
        self.assertEqual(result["zero_initialized_counters"], ["cache_hits"])
        self.assertEqual([s["counter_deltas"]["cache_hits"] for s in result["series"][1:]], [45, 35])
        self.assertNotIn("private", json.dumps(result))

    def test_existing_baseline_and_late_storage(self):
        result = telemetry.summarize([scrape(0, [("private", "device", 900)]),
                                      scrape(1, [("private", "device", 905), ("private", "storage", 3)])], 0)
        self.assertEqual(result["counter_deltas"]["cache_hits"], 8)
        self.assertTrue(result["complete"])
        self.assertNotIn("cache_hits", telemetry.summarize([scrape(0, []), scrape(1, [])], 0)["counter_deltas"])

    def test_disappearance_reset_and_changed_worker_still_fail(self):
        for end in ([], [("private", "host", 3)], [("private", "device", 3)],
                    [("private", "device", 15), ("new", "host", 3)],
                    [("private", "device", 15), ("private", "unknown", 3)]):
            result = telemetry.summarize([scrape(0, []), scrape(1, [("private", "device", 10)]),
                                          scrape(2, end)], 0)
            self.assertFalse(result["complete"])
            self.assertIn("cache_hits", result["invalid_counters"])
            self.assertNotIn("cache_hits", result["counter_deltas"])
