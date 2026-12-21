"""Measure how much prefix reuse is visible at 64- and 256-token boundaries."""
import argparse
import hashlib
import json
from collections import Counter

from tracebench.editions import LIMITS, catalog
from tracebench.parallel import CASES, graph, overlaps
from tracebench.workload import BLOCK, WINDOWS, load, require

COARSE = 256
# Verify both resolutions independently of how the prefix tree is compressed.
PROJECTION_SHA256 = "6ad3eb78794e823951fa5e3c20931afbe3f0b67bc1f3f1e7ac4b1018f8d52487"


def depths(window):
    lengths = []
    for parent, size in window.nodes:
        lengths.append((lengths[parent] if parent >= 0 else 0) + size)
    return lengths


def projection(window, block_size):
    """Encode every input by the first prior owner of its longest shared block path.

    The rest of each input's complete pages are new at that point in file order.
    This describes the entire equality relation, including across episodes.
    """
    for i, (parent, size) in enumerate(window.nodes):
        require(type(parent) is int and -1 <= parent < i and type(size) is int and size > 0,
                "invalid projection graph")
    lengths = [d // block_size for d in depths(window)]
    owner = {-1: -1}
    rows = []
    ordinal = 0
    for start, turns in window.episodes:
        series = []
        for gap, demand, budget, node in turns:
            require(type(node) is int and -1 <= node < len(lengths), "invalid projection node")
            new = []
            while node not in owner:
                new.append(node)
                node = window.nodes[node][0]
            shared = lengths[node] if node >= 0 else 0
            series.append([gap, demand, budget, shared, owner[node]])
            for child in reversed(new):
                owner[child] = ordinal if lengths[child] > shared else owner[node]
                shared = lengths[child]
                node = child
            ordinal += 1
        rows.append([start, series])
    return [window.number, window.first, rows]


def projection_digest():
    """Fingerprint public structure only. No source requests or tokenizer required."""
    digest = hashlib.sha256()

    def add(value):
        digest.update(json.dumps(value, separators=(",", ":")).encode("ascii") + b"\n")

    def add_window(window):
        for size in (BLOCK, COARSE):
            add([size, projection(window, size)])

    for number in WINDOWS:
        add_window(load(number))
    for name in sorted(LIMITS):
        if name != "full":
            add([name, LIMITS[name], [w["source_indices"] for w in catalog(name)]])
    for number in CASES:
        add_window(graph(number)[0])
    add(overlaps())
    return digest.hexdigest()


def common(nodes, lengths, left, right):
    """Return the depth of the last common node. Parents precede children."""
    while left != right:
        if left < 0 or right < 0:
            return 0
        if left > right:
            left = nodes[left][0]
        else:
            right = nodes[right][0]
    return lengths[left] if left >= 0 else 0


def links(window):
    """Compare successive inputs within each chain, never between siblings."""
    lengths = depths(window)
    for _, turns in window.episodes:
        for prev, cur in zip(turns, turns[1:]):
            yield cur[1], common(window.nodes, lengths, prev[3], cur[3])


def measure(windows):
    total = Counter()
    for window in windows:
        for demand, shared in links(window):
            total["links"] += 1
            total["successor_input_tokens"] += demand
            total["shared_tokens"] += shared
            total["extra_tokens"] += shared % COARSE
            total["improved_links"] += shared % COARSE > 0
    total["shared_at_256"] = total["shared_tokens"] - total["extra_tokens"]
    return dict(total)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    require(projection_digest() == PROJECTION_SHA256, "prefix projection checksum mismatch")
    print(f"Verified shared prefixes at {BLOCK}- and {COARSE}-token boundaries.")
    print(json.dumps({"sequential": measure(load(n) for n in WINDOWS),
                      "parallel": measure(graph(n)[0] for n in CASES)}, indent=2))


if __name__ == "__main__":
    main()
