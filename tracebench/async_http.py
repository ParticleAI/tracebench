"""Bounded asyncio HTTP/1.1 pools for streaming inference. No automatic retries."""
import asyncio
from collections import deque
import contextlib
import ssl
import time

from .transport import MAX_EVENT_BYTES, MAX_STREAM, Rejected, host_header, parse_endpoint, stream_decoder, phase_times

LIMIT = MAX_EVENT_BYTES


async def http_line(reader):
    line = await reader.readline()
    if not line.endswith(b"\n") or len(line) > 8192:
        raise Rejected("bad_http_line")
    return line.rstrip(b"\r\n")


async def receive(reader, decoder, clocks=None):
    status = (await http_line(reader)).split()
    if len(status) < 2 or status[0] not in (b"HTTP/1.0", b"HTTP/1.1") or not status[1].isdigit():
        raise Rejected("bad_http_status")
    code = int(status[1])
    if code != 200:
        raise Rejected(f"http_{code}")
    headers = {}
    for _ in range(100):
        line = await http_line(reader)
        if not line:
            break
        key, sep, val = line.partition(b":")
        key = key.strip().lower()
        if not sep or (key in headers and key in (b"content-length", b"transfer-encoding")):
            raise Rejected("bad_http_header")
        headers[key] = val.strip().lower()
    else:
        raise Rejected("too_many_headers")
    if clocks is not None:
        body, sent, connected, uploaded = clocks
        body.observations["client_timing"] = phase_times(sent, connected, uploaded, time.perf_counter())
    if headers.get(b"content-type", b"").split(b";")[0].strip() != b"text/event-stream":
        raise Rejected("not_streaming")
    keep = status[0] == b"HTTP/1.1" and b"close" not in headers.get(b"connection", b"")
    chunked = b"transfer-encoding" in headers
    if chunked and (headers[b"transfer-encoding"] != b"chunked" or b"content-length" in headers):
        raise Rejected("ambiguous_framing")
    length = headers.get(b"content-length")
    if length is not None and (not length.isdigit() or int(length) > MAX_STREAM):
        raise Rejected("bad_http_length")
    remaining = int(length) if length else None
    if not chunked and remaining is None:
        keep = False
    pending = bytearray()
    result = None
    total = 0
    while True:
        if chunked:
            size = (await http_line(reader)).split(b";", 1)[0]
            if not size or any(c not in b"0123456789abcdefABCDEF" for c in size):
                raise Rejected("bad_http_chunk")
            remaining = int(size, 16)
            if not remaining:
                for _ in range(100):
                    if not await http_line(reader):
                        break
                else:
                    raise Rejected("oversize_trailers")
                break
        while remaining is None or remaining > 0:
            part = await reader.read(min(65536, remaining or 65536))
            if not part:
                if remaining is not None:
                    raise Rejected("truncated_http")
                remaining = 0
                break
            if remaining is not None:
                remaining -= len(part)
            total += len(part)
            if total > MAX_STREAM:
                raise Rejected("oversize_event")
            pending.extend(part)
            while (pos := pending.find(b"\n")) >= 0:
                line = bytes(pending[:pos+1])
                del pending[:pos+1]
                if result is not None:
                    if line.strip():
                        raise Rejected("after_done")
                    continue
                try:
                    decoder.send((line, time.perf_counter()))
                except StopIteration as done:
                    result = done.value
            if len(pending) >= LIMIT:
                raise Rejected("oversize_event")
            if result is not None and remaining is None:
                return result, False
        if not chunked:
            break
        if await reader.readexactly(2) != b"\r\n":
            raise Rejected("bad_http_chunk")
    if pending.strip() or result is None:
        raise Rejected("missing_done")
    return result, keep


class Pool:
    def __init__(self, endpoint, token, timeout, *, host=None):
        self.url = parse_endpoint(endpoint)
        self.timeout = timeout
        self.ssl = ssl.create_default_context() if self.url.scheme == "https" else None
        self.port = self.url.port or (443 if self.ssl else 80)
        self.headers = {"Host": self.url.netloc, "Connection": "keep-alive",
                        "Content-Type": "application/json", "Accept": "text/event-stream"}
        self.headers.update(host_header(self.url, host))
        if token:
            self.headers["Authorization"] = "Bearer " + token
        self.idle = deque()
        self.opened = self.reuses = 0

    async def connection(self):
        while self.idle:
            reader, writer = self.idle.pop()
            if not writer.is_closing() and not reader.at_eof() and not reader.exception():
                self.reuses += 1
                return reader, writer
            writer.close()
        pair = await asyncio.open_connection(self.url.hostname, self.port, ssl=self.ssl, limit=LIMIT)
        self.opened += 1
        return pair

    async def post(self, body, demand, budget, sent, meter=None):
        writer = None
        try:
            async with asyncio.timeout(self.timeout):
                reader, writer = await self.connection()
                connected = time.perf_counter()
                headers = self.headers | body.headers | {"Content-Length": str(len(body))}
                if any("\n" in s or "\r" in s for s in [self.url.path, *headers.values()]):
                    raise Rejected("invalid_headers")
                start = f"POST {self.url.path} HTTP/1.1\r\n"
                wire = start + "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
                writer.write(wire.encode("ascii"))
                writer.write(body)
                await writer.drain()
                decoder = stream_decoder(demand, budget, sent, self.timeout, meter=meter, wire=body)
                next(decoder)
                result, keep = await receive(reader, decoder, (body, sent, connected, time.perf_counter()))
                if keep:
                    self.idle.append((reader, writer))
                    writer = None
                return result
        except TimeoutError:
            raise Rejected("timeout") from None
        except (OSError, asyncio.IncompleteReadError, ValueError, OverflowError):
            raise Rejected("connection_error") from None
        finally:
            if writer is not None:
                writer.close()

    async def close(self):
        while self.idle:
            _, writer = self.idle.pop()
            writer.close()
            with contextlib.suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), 1)
