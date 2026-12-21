"""Responses protocol tests. Fakes keep offline verification network and dependency free."""
import asyncio
import json
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import benchmark
from tracebench import conversation
from tracebench import fidelity
from tracebench import responses
from tests.test_cli import options
from tracebench.transport import Client, IntervalMeter, Rejected, parse_endpoint, probe_count, tokenizer_target
from tracebench.workload import Window


WS = "ws://127.0.0.1:8080/v1/responses"
TOK = "http://127.0.0.1:8093/tokenize"


def config(**changes):
    return SimpleNamespace(**(dict(model="test", endpoint=WS, chat_tools=False, host="virtual.example",
                                  tokenizer_url=TOK, chat_overhead=None, responses_mode="stateful",
                                  spec_profile=None, routing="session") | changes))


class TokenizerTests(unittest.TestCase):
    def test_explicit_origin_selects_model_and_strips_credentials(self):
        args = config(model="family/name")
        self.assertEqual(tokenizer_target(args, "secret"),
                         (TOK + "?model=family%2Fname", None, None, args.model))
        args.tokenizer_url += "?model=base"
        def probe(url, path, body, **kw):
            self.assertEqual(url, TOK + "?model=base")
            self.assertEqual(path, "/tokenize")
            self.assertEqual(json.loads(body)["model"], "base")
            self.assertIsNone(kw["token"])
            self.assertIsNone(kw["host"])
            return b'{"count":3,"model":"base"}'
        self.assertEqual(probe_count(probe, args, "secret", {}), 3)
        for doc in (b'{"count":3,"model":"other"}', b'{"count":true}', b'{"count":2,"tokens":[1]}'):
            with self.assertRaisesRegex(ValueError, "invalid tokenizer"):
                probe_count(lambda *a, **kw: doc, args, None, {})

    def test_implicit_origin_uses_same_credentials(self):
        for endpoint, target in [(WS, "http://127.0.0.1:8080/tokenize"),
                                 ("wss://server.example/v1/responses", "https://server.example/tokenize"),
                                 ("https://server.example/v1/chat/completions", "https://server.example/tokenize")]:
            args = config(endpoint=endpoint, tokenizer_url=None, host=None)
            self.assertEqual(tokenizer_target(args, "key"), (target, "key", None, "test"))
        args.tokenizer_url = "https://aux.example/v1/tokenize"
        self.assertEqual(tokenizer_target(args, "key"), (args.tokenizer_url, None, None, "test"))

    def test_untrusted_targets(self):
        for url in ("http://public.example/tokenize", TOK+"?key=secret", TOK+"?model=a&model=b",
                    TOK+"#secret", "https://user:@example.invalid/tokenize", TOK+"?model=%0d%0a",
                    "https://example.invalid/metrics", "ws://localhost/tokenize", TOK+"?model="):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "invalid tokenizer"):
                tokenizer_target(config(tokenizer_url=url), "secret")
        for url in ("ws://public.example/v1/responses", WS+"?credentials=x",
                    "https://server.example/v1/responses", "ws://localhost/v1/completions"):
            with self.assertRaises(ValueError):
                parse_endpoint(url)

    def test_all_template_probes_use_override(self):
        args = config(endpoint="http://127.0.0.1/v1/chat/completions", history_turns=1)
        urls = []
        def read(url, path, body, **kw):
            urls.append(url)
            self.assertIsNone(kw["host"])
            self.assertIsNone(kw["token"])
            ms = json.loads(body)["messages"]
            count = 10
            for m in ms:
                text = m["content"]
                for snippet in conversation.BLOCKS:
                    text = text.replace(snippet, " A"*16)
                count += 2 + text.count(" ")
            return json.dumps({"count": count})
        with patch("tracebench.conversation.fetch", read), patch("tracebench.fidelity.fetch", read):
            book = conversation.fit(args, "secret")
            self.assertEqual(fidelity.fit_chat(args, "secret", 1, book), 16)
        self.assertEqual(urls, [TOK+"?model=test"]*13)

    def test_scale_defaults_to_terminal_only_and_stateless(self):
        args = options("scale", "--source", "window", "--window", "24", "--seconds", "1",
                       "--chat-overhead", "5")
        args.endpoint = WS
        with patch("tracebench.responses.connector", return_value=None):
            from tracebench import scale
            client, _, _ = scale.prepare(args, benchmark.client_for)
        self.assertFalse(args.continuous_usage)
        self.assertEqual(client.features.settings["responses"], "stateless")
        self.assertIsNone(client.responses.connect)

    def test_reject_mixed_protocols_before_network(self):
        for extras in [("--tokenizer-url", TOK), ("--responses-mode", "stateful")]:
            args = options("scale", "--source", "pressure", *extras)
            with self.assertRaises(ValueError):
                benchmark.client_for(args, {"max_context": 1})
        for extras in [("--continuous-usage",), ("--chat-overhead", "10", "--responses-mode", "stateful"),
                       ("--simulate-acceptance",)]:
            args = options("scale", "--source", "pressure", *extras)
            args.endpoint = WS
            with self.assertRaisesRegex(ValueError, "Responses"):
                benchmark.client_for(args, {"max_context": 1})


def frame(kind, rid="local-id", **extra):
    status = kind.split(".")[-1]
    if status == "incomplete":
        extra.setdefault("incomplete_details", {"reason": "max_output_tokens"})
    return {"type": kind, "response": {"id": rid, "status": status, **extra}}


def usage(n=128, m=8):
    return dict(input_tokens=n, output_tokens=m, total_tokens=n+m, input_tokens_details={"cached_tokens": 64})


class ProtocolTests(unittest.TestCase):
    def test_usage_only_websocket_primer_still_requires_valid_terminal(self):
        def parse(primer=True, budget=1, tokens=1, reason="max_output_tokens"):
            d = responses.Decoder(128, budget, primer=primer)
            d.feed(frame("response.created"), 1)
            d.feed(frame("response.incomplete", usage=usage(128, tokens),
                         incomplete_details={"reason": reason}), 2)
            return d.first, d.last

        self.assertEqual(parse(), (None, None))
        for opts, error in [({"primer": False}, "empty_stream"), ({"budget": 2, "tokens": 2}, "empty_stream"),
                            ({"tokens": 0}, "token_mismatch"), ({"reason": "steered"}, "unexpected_finish")]:
            with self.subTest(opts=opts), self.assertRaisesRegex(Rejected, error):
                parse(**opts)

    def test_input_items(self):
        chat = fidelity.chat_body("test", " A"*120, True, [10, 64])
        event = json.loads(responses.create(chat, 8))
        self.assertEqual(event["type"], "response.create")
        self.assertIs(event["store"], False)
        self.assertIs(event["ignore_eos"], True)
        self.assertFalse({"stream", "stream_options", "max_tokens", "previous_response_id"} & event.keys())
        self.assertEqual(event["max_output_tokens"], 8)
        self.assertEqual([i["type"] for i in event["input"]], ["message"]*3 + ["function_call", "function_call_output"])
        self.assertEqual(event["input"][-1]["call_id"], event["input"][-2]["call_id"])
        self.assertEqual(event["tools"][0]["name"], "read_file")

    def test_first_generated_delta_and_checked_terminal(self):
        d = responses.Decoder(128, 8)
        d.feed(frame("response.created"), 1)
        d.feed(frame("response.in_progress"), 2)
        d.feed(dict(type="response.reasoning_text.delta", delta="private"), 3)
        d.feed(dict(type="response.output_text.delta", delta=""), 4)
        d.feed(dict(type="response.output_text.delta", delta="one"), 5)
        d.feed(dict(type="response.output_text.delta", delta=" two"), 6)
        self.assertTrue(d.feed(frame("response.incomplete", usage=usage()), 7))
        self.assertEqual((d.first, d.first_content_or_tool, d.last, d.cached), (3, 5, 6, 64))
        self.assertEqual(d.assistant()["content"], "one two")

    def test_no_early_or_misbound_results(self):
        for bad in [frame("response.completed"), frame("response.failed"),
                    frame("response.incomplete", incomplete_details={"reason": "steered"}, usage=usage()),
                    frame("response.incomplete", incomplete_details={"reason": "content_filter"}, usage=usage()),
                    frame("response.completed", usage=usage(127)), frame("response.completed", usage=usage(m=7)),
                    frame("response.completed", usage=usage() | {"input_tokens_details": {"cached_tokens": 129}}),
                    frame("response.completed", "another", usage=usage()),
                    frame("response.completed", previous_response_id="wrong", usage=usage()),
                    frame("response.created"), dict(type="error", error={"message": "private"})]:
            d = responses.Decoder(128, 8)
            d.feed(frame("response.created"), 1)
            d.feed(dict(type="response.output_text.delta", delta="one"), 2)
            with self.assertRaises(Rejected) as err:
                d.feed(bad, 3)
            self.assertNotIn("private", str(err.exception))

    def test_extension_and_state_errors_are_redacted(self):
        for detail, status in [({"param": "ignore_eos"}, "unsupported_ignore_eos"),
                               ({"code": "previous_response_not_found"}, "missing_response_state")]:
            event = dict(type="error", error=detail | {"message": "private"})
            with self.assertRaisesRegex(Rejected, "^" + status + "$"):
                responses.Decoder(128, 8).feed(event, 1)

    def test_an_empty_stream_or_a_gap_cannot_pass(self):
        d = responses.Decoder(128, 8)
        d.feed(frame("response.created") | dict(sequence_number=8), 1)
        with self.assertRaisesRegex(Rejected, "event_sequence"):
            d.feed(dict(type="response.output_text.delta", delta="x", sequence_number=10), 2)
        with self.assertRaisesRegex(Rejected, "empty_stream"):
            d.feed(frame("response.completed", usage=usage()), 3)


class Socket:
    def __init__(self, key):
        self.key = key
        self.sent = []
        self.closed = False

    async def send(self, raw, *, text):
        assert text
        event = json.loads(raw)
        self.sent.append(event)
        uid = f"private-{self.key}-{len(self.sent)}"
        vals = {"previous_response_id": event.get("previous_response_id")}
        self.events = iter([frame("response.created", uid, **vals),
                            dict(type="response.output_text.delta", delta="private content"),
                            frame("response.completed", uid, usage=usage(self.demand), **vals)])

    async def recv(self):
        return json.dumps(next(self.events))

    async def close(self):
        self.closed = True


class SessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sockets = []
        self.args = config()
        self.client = Client(WS, "test", "secret", host=self.args.host)
        self.client.features = fidelity.Features(self.args, 8)
        self.client.chat = True
        self.pool = self.new_pool()
        turns = [[0, 128, 8, 0], [0, 256, 8, 1], [0, 320, 8, 2]]
        window = Window(1, 1, [[-1, 128], [0, 128], [-1, 320]], [[0, turns], [0, turns]])
        self.material = fidelity.materializer(self.client, window)

    def new_pool(self):
        async def connect(uri, **kwargs):
            self.assertEqual(uri, "ws://virtual.example/v1/responses")
            self.assertEqual(kwargs["host"], "127.0.0.1")
            self.assertEqual(kwargs["port"], 8080)
            self.assertIsNone(kwargs["proxy"])
            self.assertEqual(kwargs["additional_headers"]["Authorization"], "Bearer secret")
            socket = Socket(len(self.sockets))
            self.sockets.append(socket)
            return socket
        with patch("tracebench.responses.connector", return_value=connect):
            return responses.Pool(self.args, self.client, "secret")

    async def asyncTearDown(self):
        await self.pool.close()

    def body(self, ep, index):
        return self.client.features.prepare("test", self.material, ep, index, self.material.prompt(ep, index),
                                            8, False, 0, None, None)

    async def send(self, ep, turn):
        wire = self.body(ep, turn)
        n = self.material.window.episodes[ep][1][turn][1]
        original = Socket.send
        async def reply(sock, raw, *, text):
            sock.demand = n
            await original(sock, raw, text=text)
        with patch.object(Socket, "send", reply):
            meter = IntervalMeter(0, float("inf"))
            await self.pool.post(wire, n, 8, time.perf_counter(), meter)
            self.assertIsNone(meter.tokens(8))
        return wire.observations

    async def test_continuations_are_scoped_and_prefix_breaks_reset(self):
        seen = []
        def probe(url, suffix, body, token, host, **kwargs):
            self.assertIsNone(token)
            self.assertIsNone(host)
            self.assertEqual(json.loads(body)["messages"][1]["content"], "private content")
            seen.append(url)
            return b'{"count":150}'
        with patch("tracebench.responses.fetch", probe):
            a = await self.send(0, 0)
            await self.send(1, 0)
            b = await self.send(0, 1)
            await self.send(1, 1)
            c = await self.send(0, 2)
        self.assertEqual(len(seen), 2)
        for i, sock in enumerate(self.sockets):
            self.assertEqual(sock.sent[1]["previous_response_id"], f"private-{i}-1")
            self.assertEqual(len(sock.sent[1]["input"]), 1)
            self.assertEqual(sock.sent[1]["input"][0]["content"].count(" "), 112)
        self.assertNotIn("previous_response_id", self.sockets[0].sent[2])
        self.assertNotIn("private", json.dumps([a, b, c]))
        self.assertTrue(c["client_timing"]["ws_reset"])
        self.assertTrue(b["client_timing"]["ws_continued"])

    async def test_stateless_never_echoes_an_id(self):
        self.args.responses_mode = "stateless"
        self.client.features = fidelity.Features(self.args, 8)
        self.pool = self.new_pool()
        with patch("tracebench.responses.fetch", side_effect=AssertionError):
            await self.send(0, 0)
            await self.send(0, 1)
        self.assertEqual(len(self.sockets), 1)
        self.assertTrue(all("previous_response_id" not in d for d in self.sockets[0].sent))

    async def test_tool_output_still_resets_state(self):
        from tracebench import console
        self.args.chat_tools = True
        self.client.features = fidelity.Features(self.args, 8)
        events = iter([frame("response.created"),
                       {"type": "response.function_call_arguments.delta", "delta": "{}"},
                       frame("response.completed", usage=usage())])
        async def recv(socket):
            return json.dumps(next(events))
        with patch.object(Socket, "recv", recv):
            await self.send(0, 0)
        with patch("tracebench.responses.fetch", side_effect=AssertionError):
            observed = await self.send(0, 1)
        self.assertNotIn("previous_response_id", self.sockets[0].sent[1])
        self.assertEqual(observed["client_timing"]["ws_reset_reason"], "tool_output")
        stats = responses.summarize([dict(status="ok", **observed)], "stateful")
        doc = dict(summary={"valid": True}, responses=stats, features=self.client.features.settings)
        self.assertIn("--chat-tools", " ".join(console.explain(doc)))

    async def test_shrinking_budget_starts_fresh(self):
        await self.send(0, 0)
        with patch("tracebench.responses.fetch", return_value=b'{"count":300}'):
            observed = await self.send(0, 1)
        self.assertTrue(observed["client_timing"]["ws_reset"])
        self.assertNotIn("previous_response_id", self.sockets[0].sent[-1])

    async def test_failed_sizing_never_replays_or_sends_an_extra_turn(self):
        await self.send(0, 0)
        with patch("tracebench.responses.fetch", return_value=b'{"count":-1}'):
            with self.assertRaisesRegex(Rejected, "continuation_tokenizer_error"):
                await self.send(0, 1)
        self.assertEqual(len(self.sockets[0].sent), 1)
        self.assertFalse(self.pool.channels)

    async def test_socket_limit_keeps_the_existing_chain(self):
        self.pool.limit = 1
        await self.send(0, 0)
        with self.assertRaisesRegex(Rejected, "responses_socket_limit"):
            await self.send(1, 0)
        self.assertEqual(len(self.sockets), 1)
        self.assertFalse(self.sockets[0].closed)

    async def test_response_counts_can_be_rechecked(self):
        rows = [dict(status="ok", **await self.send(0, 0))]
        with patch("tracebench.responses.fetch", return_value=b'{"count":150}'):
            rows.append(dict(status="ok", **await self.send(0, 1)))
        stats = responses.summarize(rows, "stateful")
        self.assertEqual(stats["continuations"], 1)
        self.assertEqual(stats["full_inputs"], 1)
        self.assertGreater(stats["tokenizer_bytes"], 0)
        self.assertGreater(stats["create_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "inconsistent result"):
            responses.summarize(rows, "stateless")
        rows[1]["client_timing"]["ws_reused"] = False
        with self.assertRaisesRegex(ValueError, "inconsistent result"):
            responses.summarize(rows, "stateful")

    async def test_disconnect_is_not_retried(self):
        await self.send(0, 0)
        with patch("tracebench.responses.fetch", return_value=b'{"count":150}'), \
                patch.object(Socket, "recv", side_effect=OSError("private")):
            with self.assertRaisesRegex(Rejected, "^websocket_error$"):
                await self.send(0, 1)
        await asyncio.sleep(0)
        self.assertEqual(len(self.sockets), 1)
        self.assertTrue(self.sockets[0].closed)
