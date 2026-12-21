"""Offline checks for CLI parsing, pressure preflight and audited scale comparisons."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tracebench import async_http
import benchmark
from tracebench import capacity
from tracebench import profiles
from tracebench import scale
from tracebench import telemetry
from tracebench import transport
from tests.test_scoring import artifact
from tracebench.workload import VERSION

URL = "http://127.0.0.1:8080/v1/completions"


def options(*flags):
    with patch("sys.argv", ["benchmark.py", *flags, "--endpoint", URL, "--model", "fixture",
                            "--context-limit", "1048576", "--out", "unused.json"]), \
            patch("benchmark.invoke", side_effect=lambda args: args):
        return benchmark.main()


class CommandTests(unittest.TestCase):
    def test_durations(self):
        for duration, seconds in (("2m", 120), ("5m", 300), ("15m", 900), ("60m", 3600)):
            args = options("profile", "--window", "1", "--warmup", "4s", "--duration", duration)
            self.assertEqual(args.warmup, 4)
            self.assertEqual(profiles.DURATIONS[args.duration], seconds)
        self.assertEqual(profiles.warmup_seconds("4.25"), 4.25)
        self.assertEqual(profiles.warmup_seconds(".5m"), 30)
        for bad in ("", "4ms", "1h", "infs", "nan", "-1", "0", "61m"):
            with self.assertRaises(ValueError):
                profiles.warmup_seconds(bad)

    def test_virtual_host(self):
        for name in ("test.example", "test.example:81", "[::1]:8000"):
            client = transport.Client(URL, "test", host=name)
            pool = async_http.Pool(URL, "", 10, host=name)
            self.assertEqual(client.headers["Host"], name)
            self.assertEqual(pool.headers["Host"], name)
            self.assertEqual(pool.url.hostname, "127.0.0.1")
        for bad in ("", "foo\r\nInjected: 1", "bad name", "x/y", "user@host",
                    "https://host", "[not-ip]", "x:0", "x:65536", "x?a=2", "foo:12:13"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid --host"):
                transport.Client(URL, "test", host=bad)
        with self.assertRaisesRegex(ValueError, "loopback"):
            transport.Client("https://example.test/v1/completions", "test", host="other.test")

    def test_tokenize_error_redacts_origin_headers_and_body(self):
        with patch("tracebench.transport.http.client.HTTPConnection") as cls:
            conn = cls.return_value
            response = conn.getresponse.return_value.__enter__.return_value
            response.status = 404
            response.reason = "SECRET"
            response.read.return_value = b"SECRET"
            with self.assertRaisesRegex(ValueError, "/tokenize.*HTTP 404.*--chat-overhead N") as err:
                transport.fetch("http://127.0.0.1/SECRET/tokenize", "/tokenize",
                                body=b"SECRET", token="SECRET", host="private.example",
                                manual_overhead=True)
            self.assertEqual(conn.request.call_args.args[-1]["Host"], "private.example")
            self.assertNotIn("SECRET", str(err.exception))
            self.assertNotIn("private.example", str(err.exception))
            response.read.assert_not_called()
            with self.assertRaisesRegex(ValueError, "requires a working /tokenize") as auto:
                transport.fetch("http://127.0.0.1/tokenize", "/tokenize", body=b"{}")
            self.assertNotIn("--chat-overhead", str(auto.exception))

    def test_pressure_context_is_combined(self):
        args = options("scale", "--source", "pressure")
        args.context_limit = 256000
        with self.assertRaisesRegex(ValueError, "pressure.*256000.*268070.*931078"):
            scale.population(args, SimpleNamespace())
        args.context_limit = 268070
        self.assertTrue(scale.population(args, SimpleNamespace())[0])
        args.session = 999
        with self.assertRaisesRegex(ValueError, "filters"):
            scale.population(args, SimpleNamespace())

    def test_pressure_stages_initial_wire_once(self):
        args = options("scale", "--source", "pressure", "--session", "1",
                       "--seconds", "1", "--clients", "2")
        client, source, _ = scale.prepare(args, lambda *_: SimpleNamespace(model="fixture"))
        self.assertTrue(args.continuous_usage)
        driver = scale.Player(args, source, client, None, None, 0, 0)
        cursors = [scale.Cursor(driver, k) for k in range(2)]
        driver.prepare_pressure(cursors)
        self.assertEqual(len(driver.prepared), 2)
        a, b = driver.prepared.values()
        self.assertNotEqual(a, b)
        self.assertIn(b'"continuous_usage_stats":true', a)
        self.assertEqual(driver.rows, [])
        self.assertIsNot(a.observations, b.observations)


class MetricsTests(unittest.TestCase):
    def read(self, *values):
        samples = []
        for i, val in enumerate(values):
            raw = 'sglang:num_running_reqs 1\n'
            if val is not None:
                raw += f'sglang:evicted_tokens_total{{worker="private"}} {val}\n'
            samples.append((i, *telemetry.parse(raw.encode())))
        result = telemetry.summarize(samples, 0)
        self.assertNotIn("private", json.dumps(result))
        return result

    def test_lazy_zero_registration(self):
        info = self.read(None, None, 0, 0)
        self.assertTrue(info["complete"])
        self.assertEqual(info["counter_deltas"]["evicted_tokens"], 0)
        self.assertEqual(info["zero_initialized_counters"], ["evicted_tokens"])
        info = self.read(None, 0, 10)
        self.assertEqual([r["counter_deltas"]["evicted_tokens"] for r in info["series"][1:]], [0, 10])
        self.assertNotIn("evicted_tokens", self.read(None, None)["counter_deltas"])

    def test_missing_or_decreasing_counters_remain_invalid(self):
        for series, reason in [((None, 10), "series_changed"), ((0, None, 0), "series_changed"),
                               ((4, 0), "counter_reset"), ((None, 0, 3, 0), "counter_reset")]:
            info = self.read(*series)
            self.assertFalse(info["complete"])
            self.assertEqual(info["invalid_counter_reasons"]["evicted_tokens"], reason)
            self.assertNotIn("evicted_tokens", info["counter_deltas"])

    def test_lazy_registration_is_per_series_and_evictions_only(self):
        def sample(t, extra):
            raw = ('sglang:evicted_tokens_total{worker="a"} ' + str(t) + '\n' + extra)
            return (t, *telemetry.parse(raw.encode()))
        first = sample(0, "")
        second = sample(1, 'sglang:evicted_tokens_total{worker="b"} 0\n')
        last = sample(2, 'sglang:evicted_tokens_total{worker="b"} 3\n')
        stats = telemetry.summarize([first, second, last], 0)
        self.assertEqual(stats["counter_deltas"]["evicted_tokens"], 5)
        self.assertEqual([p["counter_deltas"]["evicted_tokens"] for p in stats["series"][1:]], [1, 4])
        self.assertFalse(telemetry.summarize([first, second], 1)["complete"])
        other = sample(1, 'sglang:prompt_tokens_total 0\n')
        self.assertEqual(telemetry.summarize([first, other], 0)["invalid_counters"], ["cache_queries"])


class ScaleComparisonTests(unittest.TestCase):
    def leg(self, measured=None):
        args = options("scale", "--source", "window", "--window", "24",
                       "--edition", "256k", "--clients", "1", "--seconds", "1", "--rate", "10")
        client, source, digest = scale.prepare(args, lambda *_: SimpleNamespace())
        work, job = source[0]
        task = job.order[0]
        gap, demand, budget, prefix = job.turn(task)
        due = gap / (1000 * args.rate)
        row = dict(lane=0, play=0, job=0, episode=task[0], turn=task[1], status="ok",
                   due=due, sent=due + .005, end=1.2, interval_tokens=measured, kind=0,
                   input_tokens=demand, output_budget=budget, prefix=prefix, expected_calls=len(job.order),
                   continuation=False, namespace=[work.index, 0], ttft_ms=50, tpot_ms=None)
        first = row | dict(end=.2, interval_tokens=budget)
        gap, demand, limit, prefix = job.turn(job.order[1])
        due = first["end"] + gap / (1000 * args.rate)
        row.update(turn=1, input_tokens=demand, output_budget=limit, prefix=prefix, due=due, sent=due+.005)
        pool = SimpleNamespace(opened=1, reuses=1)
        player = scale.Player(args, source, client, pool, None, 0, 0)
        player.rows, player.peak = [first, row], 1
        summary = scale.summarize(player, 0, source, benchmark.distribution)
        data = dict(mode="scale", version=VERSION, sha256=digest, eligible_jobs=len(source),
                    continuation_jobs=0, timeout_s=args.timeout, turns=player.rows, summary=summary)
        for name in ("source", "seed", "clients", "connections", "seconds", "rate", "window",
                     "edition", "session", "long_context", "context_limit", "all_sessions",
                     "topology", "whole_only", "coding_only", "min_inflight_children", "warmup_turns",
                     "mid_session", "max_lag_ms", "continuous_usage"):
            data[name] = getattr(args, name)
        data["child_model"] = False
        capacity.attach(args, data, data, None, client)
        return data

    def test_interval_bounds(self):
        left, right = self.leg(2), self.leg(3)
        pair = benchmark.compare([artifact(left), artifact(right)])
        self.assertEqual(pair["interval_throughput"], "right_higher")
        self.assertAlmostEqual(pair["right_vs_left_percent"]["throughput"], 100 / 133, places=4)
        pair = benchmark.compare([artifact(left), artifact(self.leg())])
        self.assertEqual(pair["interval_throughput"], "inconclusive")
        self.assertIsNone(pair["right_vs_left_percent"]["throughput"])

    def test_disallow_modified_inputs(self):
        for field, value in (("due", .004), ("output_budget", 7), ("input_tokens", 11),
                             ("interval_tokens", -1), ("namespace", [999, 6]), ("play", 8)):
            data = self.leg(2)
            data["turns"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                benchmark.compare([artifact(data)] * 2)
        for field, value in (("seed", 0), ("clients", 2), ("rate", 2), ("seconds", 3)):
            data = self.leg(2)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "different scale settings"):
                benchmark.compare([artifact(data), artifact(data | {field: value})])

    def test_cutoff_audit_catches_dropped_dispatch_and_forged_score(self):
        doc = self.leg(2)
        doc["turns"].pop()
        doc["summary"]["connections_reused"] = 0
        with self.assertRaisesRegex(ValueError, "missing dispatch"):
            benchmark.compare([artifact(doc)] * 2)
        doc = self.leg(2)
        doc["summary"]["interval_output_tokens_per_second"] *= 3
        with self.assertRaisesRegex(ValueError, "inconsistent scale result"):
            benchmark.compare([artifact(doc)] * 2)

    def test_untimed_legs_compare_rates(self):
        def stats(seconds):
            rate = 300 / seconds
            return dict(valid=True, interval_output_tokens=300, interval_output_tokens_per_second=rate,
                        interval_output_tps_lower=rate, interval_output_tps_upper=rate,
                        tpot_comparison_eligible=False)
        verdict = profiles.comparison(stats(3), stats(2), by_rate=True)
        self.assertEqual(verdict["interval_throughput"], "right_higher")
