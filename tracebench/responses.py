"""Responses WebSocket replay. All IDs, message text and generated outputs stay out of results."""
import asyncio
from collections import OrderedDict
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import json
import logging
import sys
import threading
import time
from urllib.parse import urlsplit

from .transport import Rejected, Wire, fetch, probe_count
from .workload import require

MAX_EVENT = 8 << 20
MAX_STREAM = 128 << 20
TOOL_RESET_HINT = ("Stateful Responses with --chat-tools can reset previous_response_id after "
                   "a generated tool call. Omit --chat-tools to prioritize long continuation chains.")


def enabled(endpoint):
    return urlsplit(endpoint).scheme in ("ws", "wss")


def connector():
    """Keep the extra transport optional for offline and HTTP-only users."""
    try:
        from websockets import __version__
        from websockets.asyncio.client import connect
    except ImportError:
        raise ValueError("Responses WebSockets require pip install 'websockets>=15,<18'") from None
    require(15 <= int(__version__.split(".")[0]) < 18,
            "Responses WebSockets require pip install 'websockets>=15,<18'")

    class Direct(connect):
        def process_redirect(self, exc):
            return exc

    return Direct


def encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


def create(chat, budget, previous=None):
    """Map the synthetic Chat transcript to client-owned Responses items."""
    items = []
    for msg in chat["messages"]:
        if msg["role"] == "tool":
            items.append(dict(type="function_call_output", call_id=msg["tool_call_id"],
                              output=msg["content"]))
        elif msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                items.append(dict(type="function_call", call_id=call["id"], **call["function"]))
        else:
            items.append(dict(type="message", role=msg["role"], content=msg["content"]))
    event = dict(type="response.create", model=chat["model"], input=items,
                 store=False, temperature=0, ignore_eos=True, max_output_tokens=budget)
    if chat.get("tools"):
        event["tools"] = [dict(type="function", **t["function"]) for t in chat["tools"]]
    if previous:
        event["previous_response_id"] = previous
    return encode(event)


def extends(window, ep, turn):
    """Only chain turns that retain every recorded full block of the prior input."""
    if turn == 0:
        return False
    turns = window.episodes[ep][1]
    prior = turns[turn-1][3]
    node = turns[turn][3]
    while node > prior >= 0:
        node = window.nodes[node][0]
    return node == prior and prior >= 0


def prepare(chat, headers, key, window, ep, turn, text, budget, settings):
    wire = Wire(create(chat, budget), chat=True, headers=headers)
    wire.stream_key = key
    wire.turn = turn
    wire.last = turn + 1 == len(window.episodes[ep][1])
    wire.can_extend = extends(window, ep, turn)
    if settings["responses"] == "stateful":
        wire.chat_body = chat
        wire.synthetic = text
    return wire


@dataclass
class Channel:
    socket: object
    previous: str | None = None
    history: list | None = None
    turn: int = -1
    busy: bool = False


def continuation(args, token, state, wire, demand, meter):
    """Count the actual retained history, then fit just the next synthetic user turn."""
    from . import fidelity
    model = wire.chat_body["model"]
    codebook = getattr(wire, "codebook", None)

    def addition(text):
        extra = fidelity.chat_body(model, text, bool(wire.chat_body.get("tools")), codebook=codebook)
        if "tools" in extra:
            call_id = f"call_replay_{wire.turn}"
            extra["messages"][-2]["tool_calls"][0]["id"] = call_id
            extra["messages"][-1]["tool_call_id"] = call_id
        return extra

    # The synthetic atoms are one token each, verified during calibration.
    # No model inference is requested by this probe.
    probe = addition(" A b C d E f")
    probe["messages"] = state.history + probe["messages"]
    total = probe_count(fetch, args, token, probe, meter=meter)
    size = demand - total + 6
    if not 6 <= size <= len(wire.synthetic) // 2:
        return None
    return addition(wire.synthetic[-2*size:])


def rejected_event(event):
    detail = event.get("error") or (event.get("response") or {}).get("error") or {}
    if isinstance(detail, dict):
        if detail.get("param") == "ignore_eos":
            return "unsupported_ignore_eos"
        if detail.get("code") == "previous_response_not_found":
            return "missing_response_state"
    return "responses_error"


class Decoder:
    """Consume exactly one generation. Control frames never count as tokens."""
    def __init__(self, demand, budget, previous=None, *, primer=False):
        self.demand, self.budget, self.previous = demand, budget, previous
        self.primer = primer
        self.id = self.first = self.last = self.sequence = None
        self.first_content_or_tool = None
        self.text, self.reasoning = [], []
        self.tool = False
        self.cached = None

    def feed(self, event, now):
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise Rejected("invalid_event")
        kind = event["type"]
        if kind in ("error", "response.failed") or event.get("error"):
            raise Rejected(rejected_event(event))
        seq = event.get("sequence_number")
        if seq is not None:
            if type(seq) is not int or seq < 0 or (self.sequence is not None and seq != self.sequence+1):
                raise Rejected("event_sequence")
            self.sequence = seq
        if kind == "response.created":
            obj = event.get("response")
            rid = obj.get("id") if isinstance(obj, dict) else None
            if self.id or not isinstance(rid, str) or not rid or len(rid) > 512 or rid == self.previous:
                raise Rejected("invalid_response_id")
            self.id = rid
        if not self.id or event.get("response_id", self.id) != self.id:
            raise Rejected("invalid_response_id")
        obj = event.get("response")
        if obj is not None:
            if not isinstance(obj, dict) or obj.get("id") != self.id:
                raise Rejected("invalid_response_id")
            if obj.get("previous_response_id", self.previous) != self.previous:
                raise Rejected("wrong_response_parent")
            if obj.get("error") or obj.get("store") is True:
                raise Rejected("responses_error")

        if kind in ("response.completed", "response.incomplete"):
            if not obj or obj.get("status") != kind.split(".")[1]:
                raise Rejected("invalid_terminal")
            details = obj.get("incomplete_details")
            if kind == "response.incomplete":
                if not isinstance(details, dict) or details.get("reason") != "max_output_tokens":
                    raise Rejected("unexpected_finish")
            elif details is not None:
                raise Rejected("unexpected_finish")
            usage = obj.get("usage")
            if not isinstance(usage, dict):
                raise Rejected("missing_usage")
            for k, expected in (("input_tokens", self.demand), ("output_tokens", self.budget)):
                if type(usage.get(k)) is not int or usage[k] != expected:
                    raise Rejected("token_mismatch")
            if "total_tokens" in usage and (type(usage["total_tokens"]) is not int or
                                            usage["total_tokens"] != self.demand + self.budget):
                raise Rejected("token_mismatch")
            info = usage.get("input_tokens_details") or {}
            if not isinstance(info, dict):
                raise Rejected("invalid_usage")
            if "cached_tokens" in info:
                self.cached = info["cached_tokens"]
                if type(self.cached) is not int or not 0 <= self.cached <= self.demand:
                    raise Rejected("invalid_usage")
            if self.first is None and not (self.primer and self.budget == 1):
                raise Rejected("empty_stream")
            return True

        visible = reasoning = False
        if kind in ("response.output_text.delta", "response.function_call_arguments.delta",
                    "response.reasoning_text.delta"):
            delta = event.get("delta")
            if not isinstance(delta, str):
                raise Rejected("invalid_event")
            if kind == "response.reasoning_text.delta":
                self.reasoning.append(delta)
                reasoning = bool(delta)
            else:
                visible = bool(delta)
                if kind == "response.output_text.delta":
                    self.text.append(delta)
                else:
                    self.tool = True
        elif kind == "response.output_item.added" and event.get("item", {}).get("type") == "function_call":
            self.tool = True
            visible = bool(event["item"].get("name"))
        elif kind in ("response.cancelled", "response.canceled", "response.refusal.delta",
                      "response.refusal.done"):
            raise Rejected("unexpected_finish")
        if visible and self.first_content_or_tool is None:
            self.first_content_or_tool = now
        if visible or reasoning:
            if self.first is None:
                self.first = now
            self.last = now
        return False

    def assistant(self):
        msg = dict(role="assistant", content="".join(self.text))
        if self.reasoning:
            msg["reasoning_content"] = "".join(self.reasoning)
        return msg


class Pool:
    """One in-flight response per socket, pinned to an episode or child stream."""
    def __init__(self, args, client, token):
        self.args, self.token = args, token
        self.connect = connector()
        parts = urlsplit(args.endpoint)
        self.uri = parts._replace(netloc=client.headers.get("Host", parts.netloc)).geturl()
        self.dial = dict(host=parts.hostname, port=parts.port or (443 if parts.scheme == "wss" else 80))
        self.auth = {"Authorization": client.headers["Authorization"]} if token else {}
        self.stateful = args.responses_mode == "stateful"
        self.channels = OrderedDict()
        self.opening = set()
        self.closing = set()
        self.timeout = client.timeout
        self.limit = getattr(args, "connections", 512)
        self.opened = self.reuses = 0
        self.warned = False
        # The library's default logger can include handshake details.
        self.logger = logging.Logger("tracebench.ws", logging.CRITICAL + 1)

    async def open(self, wire):
        if len(self.channels) + len(self.opening) >= self.limit:
            if self.stateful:
                raise Rejected("responses_socket_limit")
            for key, old in self.channels.items():
                if not old.busy:
                    self.retire(key)
                    break
            else:
                raise Rejected("responses_socket_limit")
        self.opening.add(wire.stream_key)
        try:
            ws = await self.connect(self.uri, **self.dial, additional_headers=self.auth | wire.headers,
                                    compression=None, proxy=None, logger=self.logger,
                                    open_timeout=self.timeout, close_timeout=1, max_size=MAX_EVENT)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if type(status) is int and 100 <= status <= 599:
                raise Rejected(f"http_{status}") from None
            raise
        finally:
            self.opening.discard(wire.stream_key)
        self.opened += 1
        return Channel(ws)

    def retire(self, key):
        old = self.channels.pop(key, None)
        if old:
            async def close():
                with suppress(Exception):
                    await old.socket.close()
            task = asyncio.create_task(close())
            self.closing.add(task)
            task.add_done_callback(self.closing.discard)

    async def close(self):
        for key in list(self.channels):
            self.retire(key)
        if self.closing:
            await asyncio.gather(*self.closing, return_exceptions=True)

    async def exchange(self, channel, wire, demand, budget, start, reused):
        connected = time.perf_counter()
        request = wire.body
        previous = None
        extra = None
        probe_ms = 0.0
        probe = {}
        if self.stateful and channel.previous and wire.can_extend:
            before = time.perf_counter()
            try:
                extra = await asyncio.to_thread(continuation, self.args, self.token, channel, wire, demand, probe)
            except (ValueError, OSError):
                raise Rejected("continuation_tokenizer_error") from None
            probe_ms = (time.perf_counter() - before) * 1000
            if extra is not None:
                previous = channel.previous
                request = create(extra, budget, previous)
        if len(request) > MAX_EVENT:
            raise Rejected("responses_event_too_large")
        sending = time.perf_counter()
        await channel.socket.send(bytes(request), text=True)
        uploaded = time.perf_counter()
        decoder = Decoder(demand, budget, previous, primer=wire.primer)
        size = 0
        while True:
            raw = await channel.socket.recv()
            now = time.perf_counter()
            if not isinstance(raw, str):
                raise Rejected("invalid_event")
            size += len(raw.encode())
            if size > MAX_STREAM:
                raise Rejected("oversize_event")
            if decoder.feed(json.loads(raw), now):
                break
        if decoder.first is None:
            # The decoder verified a one-token primer. Its socket is retired
            # by post(), and the primer has no observable latency sample.
            return None, None
        reason = None
        if self.stateful and reused and not previous:
            reason = ("tool_output" if not channel.previous else
                      "prefix_break" if not wire.can_extend else "insufficient_budget")
        if self.stateful:
            if decoder.tool or wire.last or wire.primer:
                channel.history = channel.previous = None
            else:
                history = channel.history if previous else []
                history.extend((extra or wire.chat_body)["messages"])
                history.append(decoder.assistant())
                channel.history = history
                channel.previous = decoder.id
        channel.turn = wire.turn
        if decoder.cached is not None:
            wire.observations["cached_tokens"] = decoder.cached
        wire.observations["client_timing"] = dict(
            connect_ms=(connected-start)*1000, send_ms=(uploaded-sending)*1000,
            first_content_or_tool_ms=(None if decoder.first_content_or_tool is None
                                      else (decoder.first_content_or_tool-start)*1000),
            last_text_ms=(decoder.last-start)*1000, ws_reused=reused, ws_bytes=len(request),
            ws_continued=bool(previous), ws_reset=bool(self.stateful and reused and not previous),
            ws_reset_reason=reason, ws_tokenizer_ms=probe_ms, ws_tokenizer_bytes=probe.get("bytes", 0),
            ws_create_to_first_ms=(decoder.first-sending)*1000)
        tpot = ((decoder.last-decoder.first)*1000/(budget-1)
                if decoder.last > decoder.first and budget > 1 else None)
        return (decoder.first-start)*1000, tpot

    async def post(self, body, demand, budget, sent, meter=None):
        key = body.stream_key
        state = self.channels.get(key)
        if key in self.opening or (state and state.busy):
            raise Rejected("responses_overlapping_turns")
        success = False
        try:
            async with asyncio.timeout_at(asyncio.get_running_loop().time() +
                                          max(0, self.timeout - (time.perf_counter() - sent))):
                reused = state is not None
                if state is None:
                    state = await self.open(body)
                    self.channels[key] = state
                else:
                    if body.turn != state.turn + 1:
                        raise Rejected("responses_turn_order")
                    self.reuses += 1
                    self.channels.move_to_end(key)
                state.busy = True
                result = await self.exchange(state, body, demand, budget, sent, reused)
                success = True
                return result
        except Rejected as exc:
            if str(exc) == "unsupported_ignore_eos" and not self.warned:
                self.warned = True
                print("Responses endpoint rejected ignore_eos. Fixed-length replay requires server support.",
                      file=sys.stderr)
            raise
        except TimeoutError:
            raise Rejected("timeout") from None
        except (ValueError, AttributeError, KeyError, TypeError, RecursionError):
            raise Rejected("invalid_event") from None
        except Exception:
            # A connection error can contain the URL, response content or a close reason.
            raise Rejected("websocket_error") from None
        finally:
            if state:
                state.busy = False
            if not success or body.last or body.primer:
                self.retire(key)

    def blocking_post(self, *args):
        return asyncio.run_coroutine_threadsafe(self.post(*args), self.loop).result()


@contextmanager
def bridge(client):
    """Share one async transport across the blocking runner's worker threads."""
    pool = getattr(client, "responses", None)
    if pool is None:
        yield
        return
    with asyncio.Runner() as runner:
        pool.loop = runner.get_loop()
        thread = threading.Thread(target=pool.loop.run_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            try:
                asyncio.run_coroutine_threadsafe(pool.close(), pool.loop).result()
            finally:
                pool.loop.call_soon_threadsafe(pool.loop.stop)
                thread.join()


def summarize(rows, mode):
    good = [r["client_timing"] for r in rows if r["status"] == "ok"]
    for record in good:
        require(all(type(record[k]) is bool for k in ("ws_reused", "ws_continued", "ws_reset"))
                and type(record["ws_bytes"]) is int and 0 < record["ws_bytes"] <= MAX_EVENT
                and type(record["ws_tokenizer_bytes"]) is int and record["ws_tokenizer_bytes"] >= 0
                and type(record["ws_create_to_first_ms"]) in (int, float)
                and 0 <= record["ws_create_to_first_ms"] <= record["last_text_ms"] + .001
                and type(record["ws_tokenizer_ms"]) in (int, float)
                and 0 <= record["ws_tokenizer_ms"] <= record["last_text_ms"] + .001,
                "inconsistent result for Responses")
        if mode == "stateless":
            require(not record["ws_continued"] and not record["ws_reset"]
                    and not record["ws_tokenizer_bytes"], "inconsistent result for Responses replay")
        else:
            require(record["ws_continued"] + record["ws_reset"] == int(record["ws_reused"])
                    and (not record["ws_continued"] or record["ws_tokenizer_bytes"]),
                    "inconsistent result for Responses reuse")
    from .capacity import quantiles
    continued = sum(t["ws_continued"] for t in good)
    summary = dict(successful=len(good), socket_reuses=sum(t["ws_reused"] for t in good),
                full_inputs=len(good)-continued, continuations=continued,
                resets=sum(t["ws_reset"] for t in good), create_bytes=sum(t["ws_bytes"] for t in good),
                tokenizer_ms=sum(t["ws_tokenizer_ms"] for t in good),
                tokenizer_bytes=sum(t["ws_tokenizer_bytes"] for t in good),
                create_to_first_ms=quantiles(t["ws_create_to_first_ms"] for t in good))
    if any("ws_reset_reason" in t for t in good):
        reasons = {}
        for t in good:
            reason = t["ws_reset_reason"]
            require((t["ws_reset"] and reason in ("tool_output", "prefix_break", "insufficient_budget"))
                    or (not t["ws_reset"] and reason is None), "inconsistent result for reset reason")
            if reason:
                reasons[reason] = reasons.get(reason, 0) + 1
        summary.update(reset_reasons=reasons, continuation_rate=continued/len(good),
                       socket_reuse_rate=summary["socket_reuses"]/len(good),
                       connect_ms=quantiles(t["connect_ms"] for t in good if not t["ws_reused"]),
                       sizing_ms=quantiles(t["ws_tokenizer_ms"] for t in good if t["ws_tokenizer_bytes"]))
    return summary
