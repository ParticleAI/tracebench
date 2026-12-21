"""Offline contracts for arrival generation, session graphs, reporting and async load."""
import asyncio
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tracebench import async_http
from tracebench import dashboard
from tracebench import demand
from tracebench import diagnostics
from tracebench import fidelity
from tracebench import gpu
from tracebench import scale
from tracebench import sessions
from tracebench import targets
from tracebench import trials
from benchmark import distribution
from tracebench.compile_reference import compact
from tests.test_benchmark import tiny
from tracebench.transport import Rejected, stream_decoder


def example():
    # A parent spawns two tasks. Task 1 blocks the parent and task 2 outlives it.
    return [[[-1, 64]], [
        [0, -1, -1, -1, [[0, 70, 3, 0, 0], [4, 77, 5, 0, 120]]],
        [1, 0, 0, 1, [[0, 65, 4, 0, 10]]],
        [2, 0, 0, -1, [[0, 65, 6, 0, 10], [200, 68, 7, 0, 300]]],
        [3, 2, 0, -1, [[0, 66, 8, 0, 50]]]
    ]]


class GraphTests(unittest.TestCase):
    def test_edges(self):
        graph = sessions.Session(example())
        self.assertEqual(set(graph.deps[0, 1]), {(0, 0), (1, 0)})
        self.assertEqual(graph.deps[3, 0], [(2, 0)])
        self.assertNotIn((2, 1), graph.deps[0, 1])
        self.assertEqual(graph.stats["requests"], 6)
        self.assertEqual(graph.shared((0, 0), (2, 1)), 64)

    def test_cycle_and_budget(self):
        for field, bad in ((1, 2), (2, 5), (3, 0)):
            data = example()
            data[1][1][field] = bad
            with self.assertRaises(ValueError):
                sessions.Session(data)
        data = example()
        data[1][1][-1][0][1] = 130
        with self.assertRaises(ValueError):
            sessions.Session(data)

    def test_capture_lifecycle(self):
        actions = [["open"], ["agent", 0, 0, -1, -1, -1], ["call", 0, 0, 5, 65, 2, [999]],
                   ["agent", 1, 2, 0, 0, -1], ["call", 1, 6, 40, 66, 5, [999]],
                   ["call", 0, 7, 20, 68, 7, [999]], ["end", 0], ["end", 1], ["close"]]
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)/"a.json"
            def run(events):
                return sessions.capture(io.StringIO("\n".join(json.dumps(a) for a in events)), dest)
            with self.assertRaises(ValueError):
                run(actions[:-2]+[["close"]])
            self.assertFalse(dest.exists())
            self.assertEqual(run(actions)["background"], 1)
            self.assertNotIn("999", dest.read_text())
            self.assertEqual(sessions.Session(json.loads(dest.read_bytes())).stats["requests"], 3)

    def test_reference_packs(self):
        r = sessions.inspect("reference")
        self.assertEqual(r["joined"] + r["background"], 2929)
        self.assertEqual(r["sidecars"], 1049)
        p = sessions.inspect("particle")
        self.assertEqual((p["sessions"], p["joined"] + p["background"], p["requests"]), (79, 128, 5028))
        graphs, _ = sessions.pack("particle")
        self.assertEqual(len(set().union(*(sessions.shapes(g) for g in graphs))), 207)

    def test_tree_preserves_partial_divergences(self):
        paths = [[4, 7, 2, 1], [4, 7, 2, 9], [4, 7], [4, 1], [], [4, 7, 2, 9]]
        ns, labels = compact(paths)
        expanded = {-1: []}
        for i, (parent, size) in enumerate(ns):
            expanded[i] = expanded[parent] + [i]*(size//64)
        def overlap(a, b):
            return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))
        for i, a in enumerate(paths):
            for j, b in enumerate(paths):
                self.assertEqual(overlap(a,b), overlap(expanded[labels[i]],expanded[labels[j]]))

    def test_mid_session_cut(self):
        win = sessions.Session(example())
        past, primes = scale.offset_plan(win, 0, 1234, True)
        self.assertIn((0, 0), past)
        self.assertNotIn((0, 1), past)
        self.assertTrue(set(primes) <= past)
        self.assertIn((0, 0), primes)
        self.assertIn((2, 0), primes)


class LoadTests(unittest.TestCase):
    def test_independent_root_clocks(self):
        q = tiny()
        shifted = demand.shifted(q, dict(gap_cv=0, sessions_per_second=2, seed=1))
        self.assertEqual([a for a, _ in shifted.episodes], [0, 500])
        self.assertEqual(q.episodes[1][0], 100)
        self.assertEqual(shifted.episodes[1][1], q.episodes[1][1])

    def test_cox(self):
        opts = dict(sessions_per_second=20, fano=10, window_s=1, step=[0, 0, 1], seed=42)
        arr = demand.cox(30000, opts)
        self.assertEqual(arr[:30], demand.cox(30, opts))
        self.assertTrue(1300 < arr[-1] < 1700)
        self.assertLess(demand.cox(30, opts | {"step": [0, 30, 40]})[-1], arr[29])
        with self.assertRaises(ValueError):
            demand.cox(10, opts | {"fano": 0})

    def test_bootstrap(self):
        self.assertEqual(trials.intervals([3,3,3])["ci95"], [3,3])
        self.assertIsNone(trials.intervals([1,2])["ci95"])
        data = [dict(mode="recorded",trial_index=i,
                     summary=dict(valid=(i != 2), output_tokens_per_second=20)) for i in range(3)]
        self.assertFalse(trials.aggregate(data)["valid"])
        self.assertFalse(trials.aggregate(data)["metrics"])

    def test_cost(self):
        x = gpu.accounting(dict(valid=True, successful_output_tokens=1_000_000), 3600, 2, 8)
        self.assertEqual(x["usd_per_million_output_tokens"], 16)
        d = gpu.accounting(dict(valid=True, interval_output_tokens_lower=500000,
                                interval_output_tokens_upper=1000000), 3600, 2, 8)
        self.assertEqual((d["lower_per_million"], d["upper_per_million"]), (16, 32))
        self.assertIsNone(d["usd_per_output_token"])

    def test_gpu_read(self):
        with patch("tracebench.gpu.subprocess.run", return_value=SimpleNamespace(stdout="50, 4000, 8000, 200\n70, 2000, 8000, 150")):
            self.assertEqual(gpu.read([1,2]), dict(devices=2, utilization_pct=60,
                             vram_mib=6000, capacity_mib=16000, watts=350))

    def test_chat_history(self):
        win = tiny()
        m = fidelity.ChatMaterializer(win)
        cfg = SimpleNamespace(chat_tools=False,routing="none",spec_profile=None)
        f = fidelity.Features(cfg, 5)
        f.settings["history_overheads"] = [5, 7, 13]
        doc = json.loads(f.prepare("fixture", m, 0, 2, m.prompt(0,2), 3, False, 0, None, None))
        self.assertEqual([x["role"] for x in doc["messages"]], ["user","assistant","user","assistant","user"])
        self.assertEqual(sum(x["content"].count(" ") for x in doc["messages"])+13, 514)

    def test_curve_lookup(self):
        ref = targets.lookup("deepseek-v4.1-flash__dspark__native__greedy-default/off/4")
        self.assertEqual(ref["mean"], 3.36)
        self.assertEqual(targets.controls(ref)["trtllm"]["TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"], "2.36")
        self.assertEqual(len(targets.catalog()["targets"]),27)

    def test_cache_temporal_order(self):
        win = tiny()
        rows = [dict(sent=t, end=t+1, status="ok") for t in (0, .5, 1.1)]
        stats = diagnostics.counters(rows, lambda r: (win, 1, 0, 256))
        self.assertEqual(stats["reusable_tokens"], 256)
        self.assertIsNone(stats["observed_fraction"])

    def test_dashboard_redaction(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d)/"in", Path(d)/"out"
            src.write_text(json.dumps(dict(mode="scale", model="DO_NOT_INCLUDE", summary={"valid":True})))
            dashboard.render(SimpleNamespace(files=[src],out=dst))
            self.assertNotIn("DO_NOT_INCLUDE",dst.read_text())
            self.assertNotIn("/*RECORDS*/",dst.read_text())


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_chunking(self):
        import time
        payload = b'data: {"choices":[{"text":"x","finish_reason":"length"}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\ndata: [DONE]\n\n'
        data = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
        data += b"".join(f"{len(x):x}\r\n".encode()+x+b"\r\n" for x in [payload[:15],payload[15:]])
        data += b"0\r\n\r\n"
        stream = asyncio.StreamReader()
        stream.feed_data(data)
        stream.feed_eof()
        decoder = stream_decoder(1,1,time.perf_counter(),10)
        next(decoder)
        result, keep = await async_http.receive(stream,decoder)
        self.assertTrue(keep)
        self.assertIsNone(result[1])

    async def test_invalid_framing(self):
        stream = asyncio.StreamReader()
        stream.feed_data(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n")
        stream.feed_eof()
        with self.assertRaises(Rejected):
            await async_http.receive(stream,None)
