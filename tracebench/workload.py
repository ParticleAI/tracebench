"""Load numeric coding episodes and reconstruct substitute token streams."""
import gzip
import hashlib
import io
import json
import re
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.0.0"
SEED = 20261217
BLOCK = 64
MAX_JSON = 16 << 20
WINDOWS = range(1, 26)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest():
    doc = json.loads((ROOT / "manifest.json").read_bytes())
    fields = {"version": VERSION, "schema": 1, "block_size": BLOCK, "seed": SEED}
    entries = doc.pop("windows")
    require(type(doc.get("schema")) is int and doc == fields and len(entries) == len(WINDOWS),
            "unexpected manifest")
    numeric = set("window first_episode episodes requests nodes max_context input_tokens output_tokens".split())
    first = 1
    for number, entry in enumerate(entries, 1):
        require(set(entry) == numeric | {"sha256"}, "unexpected window field")
        require(all(type(entry[k]) is int and entry[k] > 0 for k in numeric), "invalid window count")
        require(re.fullmatch("[0-9a-f]{64}", entry["sha256"]), "bad checksum")
        require(entry["window"] == number and entry["first_episode"] == first, "window order")
        first += entry["episodes"]
    return entries


@dataclass(frozen=True)
class Window:
    number: int
    first: int
    nodes: list
    episodes: list
    source_indices: list | None = None

    def rid(self, episode, turn):
        if self.source_indices is not None:
            episode = self.source_indices[episode]
        return f"s{self.first + episode:05d}-t{turn:04d}"

    def validate(self, *, min_turns=5, start_step=100):
        lengths = []
        for index, (parent, size) in enumerate(self.nodes):
            require(type(parent) is int and -1 <= parent < index, "invalid prefix parent")
            require(type(size) is int and size > 0 and size % BLOCK == 0, "invalid page size")
            lengths.append(size + (lengths[parent] if parent >= 0 else 0))
        used = set()
        peak = requests = inputs = outputs = 0
        for start, turns in self.episodes:
            require(type(start) is int and 0 <= start < 86400000 and start % start_step == 0, "invalid arrival")
            require(len(turns) >= min_turns and turns[0][0] == 0, "invalid episode start")
            for gap, demand, budget, node in turns:
                require(all(type(v) is int for v in (gap, demand, budget, node)), "non-integer field")
                require(0 <= gap <= 1800000 and gap % 10 == 0, "invalid delay")
                require(0 < demand and 0 < budget <= 65536 and demand + budget <= 1048576, "invalid demand")
                require(-1 <= node < len(self.nodes), "invalid prefix")
                shared = lengths[node] if node >= 0 else 0
                require(0 <= demand - shared < BLOCK, "invalid tail size")
                while node >= 0 and node not in used:
                    used.add(node)
                    node = self.nodes[node][0]
                requests += 1
                peak = max(peak, demand + budget)
                inputs += demand
                outputs += budget
        if self.source_indices is None:
            require(min(e[0] for e in self.episodes) == 0, "missing time origin")
            require(len(used) == len(self.nodes), "unused prefix")
        return dict(window=self.number, first_episode=self.first, episodes=len(self.episodes),
                    requests=requests, nodes=len(used), max_context=peak,
                    input_tokens=inputs, output_tokens=outputs)


def load(number):
    require(number in WINDOWS, "window must be in 1..25")
    entry = manifest()[number - 1]
    path = ROOT / "data" / f"window-{number:03d}.json.gz"
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == entry.pop("sha256"), "window checksum mismatch")
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as reader:
        decoded = reader.read(MAX_JSON + 1)
    require(len(decoded) <= MAX_JSON, "oversize window")
    nodes, episodes = json.loads(decoded)
    win = Window(number, entry["first_episode"], nodes, episodes)
    require(win.validate() == entry, "window totals disagree with manifest")
    return win


def numbers(key, count):
    """Yield token IDs for one node or tail using little-endian SHA-256 words."""
    base = hashlib.sha256(key.encode("ascii"))
    for counter in range((count + 7) // 8):
        block = base.copy()
        block.update(str(counter).encode("ascii"))
        for word in struct.unpack("<8I", block.digest())[:count - 8 * counter]:
            yield 1000 + word % 29000


class Materializer:
    """Cache serialized node segments by byte size. Tails are never shared."""

    def __init__(self, window, cache_bytes=128 << 20):
        self.window = window
        self.key = f"{SEED}:agentic-v1-p{BLOCK}-window-{window.number:03d}:"
        self.limit = cache_bytes
        self.cache = OrderedDict()
        self.stored = 0
        self.lock = threading.Lock()

    def prime(self):
        """Prepare all distinct numeric segments locally before timing a live run."""
        self.limit = sum(size * 6 for _, size in self.window.nodes)
        needed = set()
        for _, turns in self.window.episodes:
            for _, _, _, index in turns:
                while index >= 0 and index not in needed:
                    needed.add(index)
                    index = self.window.nodes[index][0]
        for index in sorted(needed):
            self._node(index, self.window.nodes[index][1])

    def _segment(self, label, size):
        ids = numbers(self.key + label + ":", size)
        return ",".join(map(str, ids)).encode("ascii")

    def _node(self, index, size):
        with self.lock:
            if index in self.cache:
                self.cache.move_to_end(index)
                return self.cache[index]
        data = self._segment(f"node:tb_input_verified_{index}", size)
        with self.lock:
            if index not in self.cache and len(data) <= self.limit:
                while self.stored + len(data) > self.limit:
                    self.stored -= len(self.cache.popitem(last=False)[1])
                self.cache[index] = data
                self.stored += len(data)
        return data

    def prompt(self, episode, turn):
        _, remaining, _, node = self.window.episodes[episode][1][turn]
        parts = []
        while node >= 0:
            parent, size = self.window.nodes[node]
            parts.append(self._node(node, size))
            remaining -= size
            node = parent
        parts.reverse()
        require(0 <= remaining < BLOCK, "wrong input length")
        if remaining:
            rid = self.window.rid(episode, turn)
            parts.append(self._segment("tail:" + rid, remaining))
        return b"[" + b",".join(parts) + b"]"
