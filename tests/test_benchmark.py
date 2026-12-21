"""Offline tests. No endpoint, network, credentials or third-party packages required."""
import hashlib
import io
import json
import unittest
from unittest.mock import patch

from benchmark import Schedule, replay, smoke, summarize
from tracebench.transport import Client, Rejected, parse_endpoint, parse_stream
from tracebench.workload import Materializer, Window, load


def tiny():
    turns = [[0, 513, 3, 1], [20, 516, 3, 2], [30, 514, 3, 1],
             [10, 514, 3, 1], [40, 514, 3, 1]]
    return Window(1, 1, [[-1, 256], [0, 256], [0, 256]], [[0, turns], [100, turns]])


def stream(inputs=513, outputs=3, finish="length", done=True):
    events = [{"choices": [{"text": "x"}]},
              {"choices": [{"text": "yz", "finish_reason": finish}]},
              {"choices": [], "usage": {"prompt_tokens": inputs, "completion_tokens": outputs}}]
    raw = "".join(f"data: {json.dumps(item)}\n\n" for item in events)
    return io.BytesIO((raw + ("data: [DONE]\n\n" if done else "")).encode())


class DatasetTests(unittest.TestCase):
    def test_reference_stream(self):
        m = Materializer(load(24))
        digest = hashlib.sha256(m.prompt(0, 0)).hexdigest()
        self.assertEqual(digest, "7c3a35ebba47c3cd2f20cdc4019a71cec0da1c8dee3fd29c972bfd8ddf8ddb87")

    def test_prefixes_and_tails(self):
        w = tiny()
        w.validate()
        material = Materializer(w, cache_bytes=2000)
        a, b, c = [json.loads(material.prompt(0, i)) for i in range(3)]
        self.assertEqual(a[:256], b[:256])
        self.assertNotEqual(a[256:512], b[256:512])
        self.assertEqual(a[:512], c[:512])
        self.assertNotEqual(a[512], c[512])
        self.assertEqual(a, json.loads(material.prompt(0, 0)))
        self.assertTrue(all(1000 <= x < 30000 for x in a + b + c))

    def test_corruption(self):
        for field, value in enumerate([-1, 768, 0, 99]):
            w = tiny()
            w.episodes[0][1][1][field] = value
            with self.assertRaises(ValueError):
                w.validate()
        w = tiny()
        w.nodes[0][0] = 1
        with self.assertRaises(ValueError):
            w.validate()

    def test_causal_time(self):
        s = Schedule(tiny(), 2)
        self.assertEqual(sorted(s.ready), [(0, 0, 0), (.05, 1, 0)])
        s.ready.clear()
        s.complete(0, 0, 3, True)
        self.assertAlmostEqual(s.ready[0][0], 3.01)
        s.complete(1, 0, 7, False)
        self.assertEqual(s.skipped, 4)
        self.assertEqual(len(s.ready), 1)

    def test_smoke(self):
        self.assertEqual(smoke(tiny(), full=True)["payloads"], 10)


class StreamingTests(unittest.TestCase):
    def test_visible_stream(self):
        clock = iter([.01, .012, .03, .031, .04, .042, .05])
        ttft, tpot = parse_stream(stream(), 513, 3, 0, 1, lambda: next(clock))
        self.assertAlmostEqual(ttft, 10)
        self.assertAlmostEqual(tpot, 10)

    def test_bad_streams(self):
        for data, reason in [(stream(done=False), "missing_done"), (stream(512), "token_mismatch"),
                             (stream(outputs=2), "token_mismatch"), (stream(finish="stop"), "unexpected_finish"),
                             (io.BytesIO(b'data: {"error":"discard this"}\n'), "server_error"),
                             (io.BytesIO(b"data: [DONE]\n"), "missing_usage")]:
            with self.assertRaisesRegex(Rejected, "^" + reason + "$"):
                parse_stream(data, 513, 3, 0, 1, lambda: .01)

    def test_endpoint(self):
        for url in ["http://example.invalid/v1/completions", "https://x:y@127.0.0.1/completions",
                    "https://example.invalid/completions?q=123", "file:///v1/completions"]:
            with self.assertRaises(ValueError):
                parse_endpoint(url)

    def test_no_redirects(self):
        client = Client("http://127.0.0.1:8000/v1/completions", "test")
        with patch("tracebench.transport.http.client.HTTPConnection") as factory:
            conn = factory.return_value
            conn.getresponse.return_value.__enter__.return_value.status = 307
            with self.assertRaisesRegex(Rejected, "^http_307$"):
                client.post(b"{}", 513, 3, 0)
            conn.request.assert_called_once()
            conn.close.assert_called_once()

    def test_failed_parents(self):
        class Stub:
            model = "fixture"

            def post(self, body, demand, budget, started):
                raise Rejected("token_mismatch")

        w = tiny()
        records = replay(w, Stub(), 1e6, 2)
        summary = summarize(w, records, 1e6, 1000)
        self.assertFalse(summary["valid"])
        self.assertEqual(summary["skipped"], 8)
        self.assertEqual(summary["attempted"], 2)

    def test_completions_and_lag(self):
        class Stub:
            model = "fixture"

            def post(self, body, demand, budget, started):
                request = json.loads(body)
                if len(request["prompt"]) != demand or request["max_tokens"] != budget:
                    raise AssertionError("bad payload")
                return .01, .01

        w = tiny()
        records = replay(w, Stub(), 1e6, 2)
        result = summarize(w, records, 1e6, 5000)
        self.assertTrue(result["valid"])
        self.assertEqual(result["completed_episodes"], 2)
        self.assertEqual(result["successful_output_tokens"], 30)
        self.assertFalse(summarize(w, records, 1e6, 0)["valid"])


if __name__ == "__main__":
    unittest.main()
