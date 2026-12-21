"""Regression tests for streaming, interval boundaries and saved-result validation."""
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmark import Turn, compare, distribution, report, summarize
from tracebench.editions import select
from tracebench.profiles import audited_metrics, comparison, lanes, metrics, run_lane
from tests.test_benchmark import tiny
from tracebench.transport import IntervalMeter, Rejected, parse_stream, payload
from tracebench.workload import SEED, VERSION, Materializer


def event(text, count=None, finish=None):
    message = {"choices": [{"text": text, "finish_reason": finish}]}
    if count is not None:
        message["usage"] = {"completion_tokens": count, "prompt_tokens": 513}
    return message


TRAILER = {"usage": {"prompt_tokens": 513, "completion_tokens": 6}, "choices": []}


def parse(events, meter=None):
    raw = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
    times = iter(i // 2 + 1 for i in range(100))
    return parse_stream(io.BytesIO(raw + b"data: [DONE]\n\n"), 513, 6, 0, 100,
                        lambda: next(times), meter=meter)


class WireTests(unittest.TestCase):
    def test_long_numeric_event_limits_match_between_clients(self):
        import asyncio
        from tracebench import async_http
        from tracebench.transport import stream_decoder, MAX_EVENT_BYTES

        async def pooled(body):
            stream = asyncio.StreamReader()
            stream.feed_data(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: " +
                             str(len(body)).encode() + b"\r\n\r\n" + body)
            stream.feed_eof()
            decoder = stream_decoder(208777, 6, 0, 1e12)
            next(decoder)
            return await async_http.receive(stream, decoder)

        msg = event("a", 6, "length")
        msg["usage"]["prompt_tokens"] = 208777
        msg["choices"][0]["prompt_token_ids"] = [21000] * 208777
        big = b"data: " + json.dumps(msg).encode() + b"\n\ndata: [DONE]\n\n"
        self.assertGreater(len(big), 1 << 20)
        parse_stream(io.BytesIO(big), 208777, 6, 0, 1e12)
        asyncio.run(pooled(big))
        huge = b":" + b"x" * MAX_EVENT_BYTES + b"\n"
        for trial in (lambda: parse_stream(io.BytesIO(huge), 208777, 6, 0, 1e12),
                      lambda: asyncio.run(pooled(huge))):
            with self.assertRaisesRegex(Rejected, "oversize_event"):
                trial()

    def test_non_string_and_terminal_choices(self):
        for value in (["x"], {}, 123, None, True):
            with self.subTest(value=value), self.assertRaises(Rejected):
                parse([event("a"), event(value, finish="length"), TRAILER])
        for events in (
                [event("a", finish="length"), event("b"), TRAILER],
                [event("a", finish="stop"), event("b", finish="length"), TRAILER],
                [event("a", finish="length"), TRAILER, TRAILER],
                [event("a", finish="length"), TRAILER, event("")],
                [event("a", finish="length"), {"choices": []}, TRAILER],
                [event("a", finish="length"), {"choices": {}, "usage": TRAILER["usage"]}],
                [event("a", finish="length"), {"choices": [{"text": ""}]}, TRAILER]):
            with self.subTest(events=events), self.assertRaises(Rejected):
                parse(events)

    def test_cumulative_deltas_and_half_open_clock(self):
        meter = IntervalMeter(2, 4)
        # Receipts at 1, 2, 3, 4. The 2s event contributes three tokens.
        parse([event("a", 1), event("bcd", 4), event("e", 5),
               event("f", 6, "length"), TRAILER], meter)
        self.assertEqual(meter.tokens(6), 4)
        # A final usage-only event does not give a time to the first tokens.
        for events in ([event("abc"), event("def", 6, "length"), TRAILER],
                       [event("abc"), event("def", finish="length"), TRAILER]):
            meter = IntervalMeter(2, 4)
            parse(events, meter)
            self.assertIsNone(meter.tokens(6))

    def test_bad_count_sequences(self):
        for count in (True, -1, 0, 7, 4.0):
            with self.subTest(count=count), self.assertRaises(Rejected):
                parse([event("a", 1), event("b", count), event("c", 6, "length")])

    def test_opt_in_request(self):
        for flag in (False, True):
            opts = json.loads(payload("test", b"[1000]", 6, continuous=flag))["stream_options"]
            self.assertEqual(opts.get("continuous_usage_stats", False), flag)


def row(start, end, ep=0, turn=0, inside=None, tpot=1):
    return dict(lane=ep, cycle=0, episode=ep, turn=turn, due=start, sent=start, end=end,
                ttft_ms=1, tpot_ms=tpot, status="ok", interval_tokens=inside)


def score(*rows):
    return metrics(tiny(), rows, 10, 20, 100, distribution)


class BoundaryTests(unittest.TestCase):
    def test_carry_in_does_not_contribute_latency(self):
        result = score(row(8, 9), row(9, 10, turn=4), row(10, 11, ep=1))
        self.assertEqual(result["carry_in_completions"], 1)
        self.assertEqual(result["completed_episodes"], 0)
        self.assertEqual(result["ttft_ms"]["n"], 1)
        self.assertEqual(result["successful_requests"], 1)
        self.assertEqual(result["boundaries"]["start_only"]["requests"], 1)

    def test_both_boundaries_once(self):
        result = score(row(1, 32), row(10, 11, ep=1), row(11, 30, ep=1, turn=1))
        self.assertEqual(result["drained_after_cutoff"], 2)
        self.assertEqual(result["boundaries"]["both"]["requests"], 1)
        self.assertEqual(result["boundaries"]["end_only"]["output_budget"], 3)
        self.assertEqual(result["interval_output_tokens_lower"], 3)
        self.assertEqual(result["interval_output_tokens_upper"], 9)
        self.assertIsNone(result["interval_output_tokens_per_second"])
        self.assertNotIn("output_tokens_per_second", result)

    def test_exact_mixed_and_final_usage_only(self):
        clean = score(row(10, 11))
        self.assertEqual(clean["interval_output_tokens"], 3)
        exact = score(row(1, 32, inside=2), row(10, 11, ep=1))
        self.assertEqual(exact["interval_output_tokens"], 5)
        self.assertEqual(exact["interval_output_tokens_per_second"], .25)
        bounded = score(row(1, 32, inside=2), row(10, 11, ep=1), row(28, 30, ep=1, turn=1))
        self.assertEqual(bounded["interval_output_tokens_lower"], 5)
        self.assertEqual(bounded["interval_output_tokens_upper"], 8)
        self.assertEqual(comparison(clean, exact)["interval_throughput"], "right_higher")
        self.assertEqual(comparison(exact, bounded)["interval_throughput"], "inconclusive")
        self.assertEqual(comparison(bounded, clean)["interval_throughput"], "left_higher")
        self.assertEqual(comparison(clean, clean)["interval_throughput"], "equal")
        bad = score(row(10, 11) | {"status": "timeout"})
        self.assertEqual(comparison(clean, bad)["interval_throughput"], "invalid")
        self.assertIsNone(bad["interval_output_tokens_lower"])

    def test_tpot_coverage(self):
        for values, expected in (((None, None), 0), ((1, None), .5), ((1, 1), 1)):
            result = score(row(10, 11, tpot=values[0]), row(11, 12, turn=1, tpot=values[1]))
            self.assertTrue(result["valid"])
            self.assertEqual(result["successful_requests"], 2)
            self.assertEqual(result["tpot_coverage"], expected)
            self.assertEqual(result["tpot_comparison_eligible"], expected == 1)

    def test_review_scenario(self):
        # Simulate fixed-rate streams independently of the scoring code.
        window, _ = select(8, "256k")

        class Server:
            model = "test"

            def __init__(self, speed):
                self.speed, self.now, self.tokens = speed, 0, 0

            def sleep(self, dt):
                self.now += dt

            def post(self, body, demand, budget, started, meter):
                for k in range(budget):
                    self.now = started + .2 + k / self.speed
                    self.tokens += int(60 <= self.now < 960)
                    meter.observe(self.now, k + 1)
                return 200, 1000 / self.speed if budget > 1 else None

        exact, fallback = [], []
        with patch("tracebench.profiles.play_prompt", lambda *args: b"[1000]"):
            for speed in (110, 125):
                rows, delivered = [], 0
                for i, order in enumerate(lanes(window, 16)):
                    server = Server(speed)
                    rows += run_lane(SimpleNamespace(window=window), server, i, order, 0,
                                     960, lambda: server.now, server.sleep, 60, True)
                    delivered += server.tokens
                scored = metrics(window, rows, 60, 900, 100, distribution)
                self.assertEqual(scored["interval_output_tokens"], delivered)
                exact.append(scored)
                for r in rows:
                    r["interval_tokens"] = None
                fallback.append(metrics(window, rows, 60, 900, 100, distribution))
        self.assertEqual([s["interval_output_tokens"] for s in exact], [395622, 401838])
        self.assertEqual(comparison(*exact)["interval_throughput"], "right_higher")
        self.assertEqual(comparison(*fallback)["interval_throughput"], "inconclusive")


def artifact(d):
    return SimpleNamespace(read_bytes=lambda: json.dumps(d).encode())


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.win, entry = select(24, "256k")
        self.base = dict(version=VERSION, edition="256k", window=24, seed=SEED,
                         timeout_s=600, context_limit=65536, max_lag_ms=100, sha256=entry["sha256"])
        rows = []
        for i, (start, turns) in enumerate(self.win.episodes):
            end = start / 1000
            for j, (gap, _, budget, _) in enumerate(turns):
                due = end + gap / 1000
                end = due + .25
                rows.append(Turn(i, j, due, due, end, "ok", 10, 200 / (budget - 1) if budget > 1 else None))
        self.doc = dict(self.base, rate=1, concurrency=4, summary=summarize(self.win, rows, 1, 100),
                        turns=[vars(r) for r in rows])

    def test_impossible_settings(self):
        self.assertTrue(report([artifact(self.doc)])["valid"])
        for k, v in (("rate", 0), ("rate", 1e8), ("timeout_s", -1), ("timeout_s", 0),
                     ("context_limit", 61348), ("concurrency", 0), ("concurrency", 513),
                     ("concurrency", True), ("concurrency", 1.5), ("max_lag_ms", -1)):
            with self.subTest(key=k, value=v), self.assertRaises(ValueError):
                report([artifact(self.doc | {k: v})])

    def test_invalid_samples_even_if_median_unchanged(self):
        for field, v in (("ttft_ms", -1), ("ttft_ms", 251), ("ttft_ms", None),
                         ("tpot_ms", -1), ("tpot_ms", 20), ("tpot_ms", float("nan")),
                         ("sent", False), ("end", float("inf")), ("episode", 0.0)):
            with self.subTest(field=field, value=v), self.assertRaises(ValueError):
                turns = [self.doc["turns"][0] | {field: v}, *self.doc["turns"][1:]]
                report([artifact(self.doc | {"turns": turns})])

    def test_profile_pair_and_settings(self):
        ep = lanes(self.win, 1)[0][0]
        rows = [row(0, 61, ep) | {"lane": 0, "tpot_ms": None}]
        due = 61 + self.win.episodes[ep][1][1][0] / 1000
        rows.append(row(due, due + 1, ep, 1, tpot=None) | {"lane": 0})
        doc = dict(self.base, mode="profile", clients=1, scoring_version=1, warmup_s=60,
                   duration_s=900, continuous_usage=False, turns=rows,
                   summary=audited_metrics(self.win, rows, 1, 60, 900, 100, distribution, self.base["timeout_s"]))
        # The client stops far before the cutoff. Its speed cannot count toward a verdict.
        self.assertEqual(compare([artifact(doc)] * 2)["interval_throughput"], "invalid")
        for change in ({"summary": {}}, {"duration_s": 3600}, {"window": 12},
                       {"scoring_version": 99}, {"scoring_version": True},
                       {"summary": metrics(self.win, rows, 60, 900, 100, distribution)},
                       {"continuous_usage": True}):
            with self.assertRaises(ValueError):
                compare([artifact(doc), artifact(doc | change)])
