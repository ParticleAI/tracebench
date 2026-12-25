"""Explicit, single-endpoint streaming completions client with redacted errors."""
import http.client
import ipaddress
import json
import math
import re
import socket
import ssl
import time
from urllib.parse import parse_qsl, urlencode, urlsplit

from .workload import require


# Some engines include the numeric input IDs in the first SSE record.
# A million valid token IDs can take several MiB before the first newline.
MAX_EVENT_BYTES = 8 << 20
MAX_STREAM = 128 << 20


class Rejected(Exception):
    """Only fixed status labels are passed to the result writer."""


def parse_endpoint(url, suffix="/completions"):
    require(isinstance(url, str) and url.isascii() and all(32 < ord(c) < 127 for c in url)
            and "\\" not in url, "invalid endpoint")
    parts = urlsplit(url)
    if suffix == "/completions" and parts.path.endswith("/v1/responses"):
        require(parts.scheme in ("ws", "wss"), "Responses requires a ws:// or wss:// endpoint")
    if suffix == "/completions" and parts.scheme in ("ws", "wss"):
        require(parts.path.endswith("/v1/responses"), "Responses WebSocket URLs must end in /v1/responses")
        suffix = "/v1/responses"
        parts = parts._replace(scheme="https" if parts.scheme == "wss" else "http")
    if suffix == "/tokenize" and parts.query:
        tokenizer_selector(parts)
    require(parts.scheme in ("https", "http") and parts.hostname, "expected an HTTP(S) endpoint")
    require(parts.username is None and parts.password is None and (not parts.query or suffix == "/tokenize")
            and not parts.fragment and parts.path.endswith(suffix),
            "use a supported URL without credentials, query or fragment")
    require(parts.port is None or parts.port > 0, "invalid port")
    if parts.scheme == "http":
        try:
            local = ipaddress.ip_address(parts.hostname).is_loopback
        except ValueError:
            local = parts.hostname == "localhost"
        require(local, "remote endpoints require HTTPS")
    return parts


def tokenizer_selector(parts):
    """An explicit tokenizer URL may select one model, never arbitrary query fields."""
    try:
        pairs = parse_qsl(parts.query, strict_parsing=True, keep_blank_values=True,
                          max_num_fields=1, errors="strict")
    except ValueError:
        raise ValueError("invalid tokenizer model selector") from None
    require(len(pairs) == 1 and pairs[0][0] == "model" and pairs[0][1]
            and pairs[0][1].isprintable(), "invalid tokenizer model selector")
    return pairs[0][1]


def tokenizer_target(args, token):
    """Use the inference origin's authentication only on implicit same-origin probes."""
    url = getattr(args, "tokenizer_url", None)
    if url is not None:
        try:
            parts = parse_endpoint(url, "/tokenize")
        except ValueError:
            raise ValueError("invalid tokenizer URL. Use HTTPS or loopback HTTP ending in /tokenize "
                             "with at most one model selector") from None
        model = tokenizer_selector(parts) if parts.query else args.model
        # A shared tokenizer may select a different default model without this selector.
        if parts.query or parts.path == "/tokenize":
            parts = parts._replace(query=urlencode({"model": model}))
        return parts.geturl(), None, None, model
    parts = parse_endpoint(args.endpoint)
    ending = "/v1/responses" if parts.path.endswith("/v1/responses") else "/v1/chat/completions"
    require(parts.path.endswith(ending), "chat tokenizer requires --tokenizer-url or --chat-overhead")
    return (parts._replace(path=parts.path[:-len(ending)] + "/tokenize").geturl(),
            token, getattr(args, "host", None), args.model)


CHAT_INPUT_TOKENS = "/v1/chat/completions/input_tokens"


def chat_input_tokens_target(args, token):
    """Same-origin llama.cpp-style chat token counter, or None when it does not apply.

    An explicit --tokenizer-url keeps the documented /tokenize contract.
    """
    if getattr(args, "tokenizer_url", None) is not None:
        return None
    parts = parse_endpoint(args.endpoint)
    if parts.path.endswith("/v1/chat/completions"):
        path = parts.path + "/input_tokens"
    elif parts.path.endswith("/v1/responses"):
        path = parts.path[:-len("/v1/responses")] + CHAT_INPUT_TOKENS
    else:
        return None
    return (parts._replace(path=path).geturl(), token, getattr(args, "host", None))


def _tokenize_count(raw, args, model):
    try:
        info = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("invalid tokenizer response") from None
    require(isinstance(info, dict) and type(info.get("count")) is int and info["count"] > 0,
            "invalid tokenizer count")
    if "tokens" in info:
        require(isinstance(info["tokens"], list) and len(info["tokens"]) == info["count"],
                "invalid tokenizer count and token list disagree")
    if getattr(args, "tokenizer_url", None) and "model" in info:
        require(info["model"] == model, "invalid tokenizer model. Check the model selector")
    return info["count"]


def _input_tokens_count(raw):
    try:
        info = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("invalid tokenizer response") from None
    require(isinstance(info, dict) and type(info.get("input_tokens")) is int and info["input_tokens"] > 0,
            "invalid tokenizer count")
    return info["input_tokens"]


def probe_count(fetch_fn, args, token, payload, *, manual=False, meter=None):
    url, auth, host, model = tokenizer_target(args, token)
    body = json.dumps(dict(payload, model=model), separators=(",", ":")).encode()
    if meter is not None:
        meter["bytes"] = len(body)
    try:
        raw = fetch_fn(url, "/tokenize", body=body, token=auth, host=host, manual_overhead=manual)
        return _tokenize_count(raw, args, model)
    except ValueError as error:
        # llama.cpp answers /tokenize with {"tokens": [...]} and no count, and some
        # chat servers have no /tokenize at all. Its chat counter includes the template.
        reason = str(error)
        fallback = chat_input_tokens_target(args, token)
        if fallback is None or not (reason.startswith("auxiliary endpoint /tokenize")
                                    or reason in ("invalid tokenizer count", "invalid tokenizer response")):
            raise
        alt_url, alt_auth, alt_host = fallback
        try:
            alt = fetch_fn(alt_url, "/input_tokens", body=body, token=alt_auth, host=alt_host)
            return _input_tokens_count(alt)
        except ValueError:
            raise error from None


def host_header(target, host):
    """Override only HTTP authority. The validated loopback URL still controls dialing."""
    if host is None:
        return {}
    require(target.scheme == "http", "invalid --host: only supported on loopback HTTP endpoints")
    error = "invalid --host: expected a hostname or hostname:port"
    require(isinstance(host, str) and host.isascii() and 0 < len(host) <= 260, error)
    match = re.fullmatch(r"(\[[0-9a-fA-F:.]+\]|[a-zA-Z0-9.-]+)(?::([0-9]{1,5}))?", host)
    require(match is not None, error)
    name, port = match.groups()
    if name.startswith("["):
        try:
            ipaddress.IPv6Address(name[1:-1])
        except ValueError:
            raise ValueError(error) from None
    else:
        require(len(name) <= 254 and all(re.fullmatch(
            r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label)
            for label in name.removesuffix(".").split(".")), error)
    require(port is None or 0 < int(port) <= 65535, error)
    return {"Host": host}


class Wire(bytes):
    """Byte-compatible POST body carrying observations for one request only."""

    def __new__(cls, body, chat=False, headers=None, *, details=False, tools=False):
        obj = super().__new__(cls, body)
        obj.chat = chat
        obj.tools = tools
        obj.primer = False
        obj.headers = headers or {}
        obj.observations = {}
        obj.details = details
        obj.receipt_seen = False
        return obj

    @property
    def body(self):
        return self

    def observe(self, message, *, final):
        usage = message.get("usage") or {}
        if not isinstance(usage, dict):
            raise Rejected("invalid_usage")
        prompt = usage.get("prompt_tokens_details") or {}
        if isinstance(prompt, dict) and "cached_tokens" in prompt:
            cached = prompt["cached_tokens"]
            if type(cached) is not int or cached < 0:
                raise Rejected("invalid_usage")
            self.observations["cached_tokens"] = cached
        if self.details and final:
            from .calibration import receipt
            try:
                present, hist = receipt(message)
            except (ValueError, TypeError, AttributeError):
                raise Rejected("invalid_histogram") from None
            if not present:
                return False
            if self.receipt_seen:
                raise Rejected("duplicate_histogram")
            self.receipt_seen = True
            if hist:
                self.observations["spec_hist"] = hist
                self.observations["spec_source"] = (
                    "terminal_choice" if message.get("choices") else
                    "usage_trailer" if message.get("usage") is not None else "final_details"
                )
            return True
        return False


def observations(body, status="ok"):
    # Failed streams can contain invalid, partial receipts. Keep only the failure label.
    return body.observations if status == "ok" and isinstance(body, Wire) else {}


def request_body(client, material, ep, turn, prompt, budget, *, continuous=False,
                 cycle=0, group=None, child=None):
    features = getattr(client, "features", None)
    if features is None:
        return payload(client.model, prompt, budget, continuous=continuous)
    return features.prepare(client.model, material, ep, turn, prompt, budget, continuous,
                            cycle, group, child)


def fetch(url, suffix, *, body=None, token=None, timeout=10, limit=8 << 20, host=None,
          manual_overhead=False):
    """Bounded request for metrics, tokenizer probes and calibration. No redirects."""
    parts = parse_endpoint(url, suffix)
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = cls(parts.hostname, parts.port, timeout=timeout)
    headers = {"Accept": "application/json" if body is not None else "text/plain"}
    headers.update(host_header(parts, host))
    label = suffix if suffix in ("/tokenize", "/chat/completions", "/metrics", "/models") else "request"
    hint = ""
    if suffix == "/tokenize":
        hint = (". Pass --chat-overhead N with the measured template cost or set --tokenizer-url URL"
                if manual_overhead else ". This chat mode requires a working /tokenize endpoint. Set --tokenizer-url URL")
    if body is not None:
        headers["Content-Type"] = "application/json"
    if token is not None:
        headers["Authorization"] = "Bearer " + token
    try:
        path = parts.path + ("?" + parts.query if parts.query else "")
        conn.request("POST" if body is not None else "GET", path, body, headers)
        with conn.getresponse() as resp:
            require(resp.status == 200, f"auxiliary endpoint {label} returned HTTP {resp.status}{hint}")
            data = resp.read(limit + 1)
            require(len(data) <= limit, "auxiliary response too large")
            return data
    except (OSError, http.client.HTTPException, OverflowError):
        raise ValueError(f"auxiliary endpoint {label} unavailable{hint}") from None
    finally:
        conn.close()


def output_parts(item, chat):
    """Return flags for text, reasoning and tool output without retaining any content."""
    if not chat:
        if not isinstance(item.get("text", ""), str):
            raise Rejected("invalid_event")
        return bool(item.get("text")), False, False
    delta = item.get("delta", {})
    if not isinstance(delta, dict):
        raise Rejected("invalid_event")
    text = delta.get("content")
    reasoning = delta.get("reasoning_content")
    if any(v is not None and not isinstance(v, str) for v in (text, reasoning)):
        raise Rejected("invalid_event")
    calls = delta.get("tool_calls")
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        raise Rejected("invalid_event")
    tool = False
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            raise Rejected("invalid_event")
        for key in ("arguments", "name"):
            if fn.get(key) is not None and not isinstance(fn[key], str):
                raise Rejected("invalid_event")
            tool |= bool(fn.get(key))
    return bool(text), bool(reasoning), tool


def visible(item, chat):
    return any(output_parts(item, chat))


def payload(model, prompt, budget, *, continuous=False):
    # Only generated token IDs and the requested generation settings go on the wire.
    opts = dict(model=model, max_tokens=budget, temperature=0, ignore_eos=True,
                stream=True, stream_options={"include_usage": True})
    if continuous:
        opts["stream_options"]["continuous_usage_stats"] = True
    head = json.dumps(opts, separators=(",", ":")).encode("ascii")
    return Wire(head[:-1] + b',"prompt":' + prompt + b'}')


class IntervalMeter:
    """Credit cumulative deltas at client receipt time, using constant space."""

    def __init__(self, start, stop):
        self.start, self.stop = start, stop
        self.previous = self.inside = 0
        self.covered = True

    def observe(self, now, count):
        if count is None:
            self.covered = False
            return
        if self.start <= now < self.stop:
            self.inside += count - self.previous
        self.previous = count

    def tokens(self, budget):
        return self.inside if self.covered and self.previous == budget else None


def parse_stream(stream, demand, budget, started, timeout, clock=time.perf_counter, *, meter=None, wire=None):
    decoder = stream_decoder(demand, budget, started, timeout, meter=meter, wire=wire)
    next(decoder)
    while True:
        line = stream.readline(MAX_EVENT_BYTES)
        try:
            decoder.send((line, clock()))
        except StopIteration as done:
            return done.value


def stream_decoder(demand, budget, started, timeout, *, meter=None, wire=None):
    """One receipt validator for both blocking and asynchronous stream readers."""
    first = last = usage = None
    first_content_or_tool = None
    chat = wire is not None and wire.chat
    saw_tool = False
    terminal = trailer = False
    total = previous = 0
    start_count = end_count = None
    reliable = True
    bins = {}
    origin = getattr(wire, "clock_origin", None)
    while True:
        line, now = yield
        if now - started > timeout:
            raise Rejected("timeout")
        if not line:
            raise Rejected("missing_done")
        total += len(line)
        if len(line) >= MAX_EVENT_BYTES or total > MAX_STREAM:
            raise Rejected("oversize_event")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        try:
            message = json.loads(data)
        except (ValueError, RecursionError):
            raise Rejected("invalid_event") from None
        if not isinstance(message, dict):
            raise Rejected("invalid_event")
        if message.get("error") is not None:
            raise Rejected("server_error")
        choices = message.get("choices", [])
        event_usage = message.get("usage")
        if not isinstance(choices, list) or (event_usage is not None and not isinstance(event_usage, dict)):
            raise Rejected("invalid_event")
        if terminal:
            if trailer or choices:
                raise Rejected("after_finish")
            details_event = False
            if wire is not None:
                details_event = wire.observe(message, final=True)
            if event_usage is None:
                if details_event:
                    continue
                raise Rejected("after_finish")
            trailer = True
            usage = event_usage
            continue
        if not choices:
            raise Rejected("invalid_event")
        if len(choices) != 1:
            raise Rejected("multiple_choices")
        item = choices[0]
        if not isinstance(item, dict):
            raise Rejected("invalid_event")
        index = item.get("index", 0)
        if type(index) is not int or index != 0:
            raise Rejected("unexpected_choice")
        text, reasoning, tool = output_parts(item, chat)
        saw_tool |= tool
        if first_content_or_tool is None and (text or tool):
            first_content_or_tool = now
        emits = text or reasoning or tool
        if emits:
            if first is None:
                first = now
            last = now
        reason = item.get("finish_reason")
        if reason is not None:
            # An SGLang tool parser can relabel the finish. The usage checks
            # below still require the exact generation budget, including trailers.
            if reason != "length" and not (reason == "tool_calls" and chat and wire.tools and saw_tool):
                raise Rejected("unexpected_finish")
            terminal = True
            usage = event_usage

        # A prefix of the stream can carry a provisional histogram. Only
        # terminal or post-terminal counts can attest to the whole request.
        if wire is not None:
            wire.observe(message, final=terminal)

        # Only counts carried on choices are timed evidence. A trailing usage
        # event checks the totals but cannot time any unobserved tokens.
        count = None
        if event_usage is not None:
            count = event_usage.get("completion_tokens")
            prompt_count = event_usage.get("prompt_tokens", demand)
            if (type(count) is not int or not previous <= count <= budget or
                    type(prompt_count) is not int or prompt_count != demand or
                    (terminal and count != budget)):
                raise Rejected("token_mismatch")
            if origin is not None and count > previous:
                second = math.floor(now - origin)
                bins[second] = bins.get(second, 0) + count - previous
            previous = count
        if emits:
            if count is None:
                reliable = False
            elif start_count is None:
                start_count = count
            end_count = count
        if meter is not None or origin is not None:
            # Missing counts on any potential payload still destroy timing evidence.
            delta = item.get("delta")
            empty = (chat and isinstance(delta, dict) and not emits
                     and all(v is None or k in ("role", "content", "reasoning_content")
                             or (k == "tool_calls" and v == []) for k, v in delta.items()))
            intro = (empty and not terminal and first is None and previous == 0
                     and delta.get("role") == "assistant")
            closing = (empty and terminal and previous == budget and delta.get("role") is None)
            if count is not None or not (intro or closing):
                if meter is not None:
                    meter.observe(now, count)
                if count is None:
                    reliable = False

    if not isinstance(usage, dict):
        raise Rejected("missing_usage")
    for field, expected in (("prompt_tokens", demand), ("completion_tokens", budget)):
        value = usage.get(field)
        if type(value) is not int or value != expected:
            raise Rejected("token_mismatch")
    if wire is not None and wire.observations.get("cached_tokens", 0) > demand:
        raise Rejected("invalid_usage")
    if first is None:
        # A reasoning parser can consume the sole generated delimiter. Only
        # explicit cache primers can use the verified receipt without a clock.
        if chat and wire.primer and budget == 1:
            return None, None
        raise Rejected("empty_stream")
    ttft = (first - started) * 1000
    tpot = (last - first) * 1000 / (budget - 1) if budget > 1 and last > first else None
    if origin is not None:
        info = wire.observations.setdefault("client_timing", {})
        info["last_text_ms"] = (last - started) * 1000
        if chat:
            info["first_content_or_tool_ms"] = (None if first_content_or_tool is None
                                                else (first_content_or_tool - started) * 1000)
            info["tool_finish"] = reason == "tool_calls"
        if reliable and previous == budget:
            info["events"] = sorted([second, amount] for second, amount in bins.items())
            if end_count is not None:
                info["visible_tokens"] = end_count - start_count
                info["first_count"] = start_count
    return ttft, tpot


def phase_times(started, connected, uploaded, headers):
    return dict(connect_ms=(connected-started)*1000, send_ms=(uploaded-connected)*1000,
                response_wait_ms=(headers-uploaded)*1000)


def instrument(body, origin):
    if isinstance(body, Wire):
        body.clock_origin = origin


class Client:
    """Each request uses a new connection. No proxy, redirects, retries or body logging."""

    def __init__(self, endpoint, model, token=None, timeout=600, *, host=None):
        self.target = parse_endpoint(endpoint)
        self.responses = None
        require(isinstance(model, str) and model.strip(), "missing model")
        require(math.isfinite(timeout) and timeout > 0, "invalid timeout")
        self.model = model
        self.timeout = timeout
        self.context = ssl.create_default_context() if self.target.scheme == "https" else None
        self.headers = {"Content-Type": "application/json", "Accept": "text/event-stream",
                        "Connection": "close"}
        self.headers.update(host_header(self.target, host))
        if token is not None:
            require(token.isascii() and token.isprintable() and token.strip(), "invalid API key")
            self.headers["Authorization"] = "Bearer " + token

    def post(self, body, demand, budget, started, *, meter=None):
        if self.responses is not None:
            return self.responses.blocking_post(body, demand, budget, started, meter)
        host, port = self.target.hostname, self.target.port
        if self.context:
            conn = http.client.HTTPSConnection(host, port, timeout=self.timeout, context=self.context)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
        try:
            wire = body if isinstance(body, Wire) else None
            if wire is not None and hasattr(wire, "clock_origin"):
                conn.connect()
                ready = time.perf_counter()
            conn.request("POST", self.target.path, wire.body if wire else body,
                         self.headers | wire.headers if wire else self.headers)
            uploaded = time.perf_counter()
            with conn.getresponse() as resp:
                if wire is not None and hasattr(wire, "clock_origin"):
                    wire.observations["client_timing"] = phase_times(started, ready, uploaded, time.perf_counter())
                if resp.status != 200:
                    raise Rejected(f"http_{resp.status}")
                if resp.headers.get_content_type() != "text/event-stream":
                    raise Rejected("not_streaming")
                return parse_stream(resp, demand, budget, started, self.timeout, meter=meter, wire=wire)
        except (socket.timeout, TimeoutError):
            raise Rejected("timeout") from None
        except (OSError, http.client.HTTPException, ValueError, OverflowError):
            raise Rejected("connection_error") from None
        finally:
            conn.close()
