"""Chat token counting falls back to /v1/chat/completions/input_tokens."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tracebench import fidelity
from tracebench.transport import chat_input_tokens_target, probe_count


CHAT = "http://127.0.0.1:8080/v1/chat/completions"
COUNTER = CHAT + "/input_tokens"


def config(**changes):
    return SimpleNamespace(**(dict(model="test", endpoint=CHAT, chat_tools=False, host=None,
                                  tokenizer_url=None, chat_overhead=None) | changes))


def payload(size):
    return dict(model="test", messages=[dict(role="user", content=" a" * size)])


class FakeServer:
    """Records probe URLs. tokenize and counter map a URL suffix to a reply or an error."""

    def __init__(self, tokenize, counter=None):
        self.tokenize = tokenize
        self.counter = counter
        self.urls = []

    def __call__(self, url, suffix, body, **kwargs):
        self.urls.append(url)
        reply = self.tokenize if url.endswith("/tokenize") else self.counter
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply(json.loads(body))
        return reply


class ChatInputTokensTests(unittest.TestCase):
    def test_target_is_same_origin_and_skips_explicit_tokenizer(self):
        self.assertEqual(chat_input_tokens_target(config(host="h"), "key"), (COUNTER, "key", "h"))
        self.assertEqual(chat_input_tokens_target(config(endpoint="wss://server.example/v1/responses"), None),
                         ("https://server.example/v1/chat/completions/input_tokens", None, None))
        self.assertIsNone(chat_input_tokens_target(config(tokenizer_url="http://127.0.0.1:9/tokenize"), None))
        self.assertIsNone(chat_input_tokens_target(config(endpoint="http://127.0.0.1:8080/v1/completions"), None))

    def test_tokens_only_tokenize_reply_uses_chat_counter(self):
        server = FakeServer(b'{"tokens":[14556,1814]}', b'{"input_tokens":40,"object":"response.input_tokens"}')
        self.assertEqual(probe_count(server, config(), None, payload(16)), 40)
        self.assertEqual(server.urls, [CHAT.replace("/v1/chat/completions", "/tokenize"), COUNTER])

    def test_missing_tokenize_endpoint_uses_chat_counter(self):
        server = FakeServer(ValueError("auxiliary endpoint /tokenize returned HTTP 404. Pass --chat-overhead N"),
                            b'{"input_tokens":41}')
        self.assertEqual(probe_count(server, config(), None, payload(16), manual=True), 41)

    def test_working_count_never_calls_chat_counter(self):
        server = FakeServer(b'{"count":30}', AssertionError("unexpected fallback"))
        self.assertEqual(probe_count(server, config(), None, payload(16)), 30)
        self.assertEqual(len(server.urls), 1)

    def test_failed_fallback_keeps_original_error(self):
        server = FakeServer(ValueError("auxiliary endpoint /tokenize returned HTTP 404. Pass --chat-overhead N"),
                            ValueError("auxiliary endpoint request returned HTTP 404"))
        with self.assertRaisesRegex(ValueError, "/tokenize returned HTTP 404.*--chat-overhead"):
            probe_count(server, config(), None, payload(16), manual=True)
        server = FakeServer(b'{"tokens":[1,2]}', b'{"input_tokens":0}')
        with self.assertRaisesRegex(ValueError, "invalid tokenizer count"):
            probe_count(server, config(), None, payload(16))

    def test_explicit_tokenizer_url_does_not_fall_back(self):
        server = FakeServer(b'{"tokens":[1,2]}', b'{"input_tokens":40}')
        with self.assertRaisesRegex(ValueError, "invalid tokenizer count"):
            probe_count(server, config(tokenizer_url="http://127.0.0.1:8093/tokenize"), None, payload(16))
        self.assertEqual(len(server.urls), 1)

    def test_disagreeing_token_list_is_not_hidden(self):
        server = FakeServer(b'{"count":3,"tokens":[1,2]}', b'{"input_tokens":40}')
        with self.assertRaisesRegex(ValueError, "disagree"):
            probe_count(server, config(), None, payload(16))
        self.assertEqual(len(server.urls), 1)

    def test_fit_chat_measures_template_overhead_from_chat_counter(self):
        # llama.cpp shape: /tokenize has no count; the chat counter adds a 24-token template.
        def counter(body):
            atoms = body["messages"][0]["content"].count(" ")
            return json.dumps(dict(input_tokens=atoms + 24, object="response.input_tokens"))
        server = FakeServer(b'{"tokens":[1,2]}', counter)
        with patch("tracebench.fidelity.fetch", server):
            self.assertEqual(fidelity.fit_chat(config(), None), 24)
        self.assertTrue(any(u == COUNTER for u in server.urls))
