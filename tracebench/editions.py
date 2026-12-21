"""Reproducible whole-episode projections and temporal prefix diagnostics."""
import hashlib
import json
from collections import Counter, defaultdict

from .workload import BLOCK, ROOT, VERSION, WINDOWS, Window, load, manifest, require

LIMITS = {"full": 1048576, "128k": 128000, "256k": 256000,
          "131072": 131072, "262144": 262144}


def project(base, limit):
    """Retain the original time origin, node ordinals and request IDs."""
    keep = [i for i, (_, turns) in enumerate(base.episodes)
            if all(n + out <= limit for _, n, out, _ in turns)]
    require(keep, "empty episode selection")
    return Window(base.number, base.first, base.nodes, [base.episodes[i] for i in keep], keep)


def describe(base, limit, source_sha):
    win = project(base, limit)
    summary = win.validate()
    summary.pop("first_episode")
    summary["source_sha256"] = source_sha
    summary["source_indices"] = win.source_indices
    raw = json.dumps(summary, sort_keys=True, separators=(",", ":")).encode()
    summary["sha256"] = hashlib.sha256(raw).hexdigest()
    return win, summary


def catalog(edition):
    require(edition in LIMITS, "unknown edition")
    if edition == "full":
        return manifest()
    doc = json.loads((ROOT / "editions" / (edition + ".json")).read_bytes())
    entries = doc.pop("windows")
    require(doc == dict(source_version=VERSION, edition=edition, limit=LIMITS[edition])
            and len(entries) == len(WINDOWS), "invalid edition")
    return entries


def select(number, edition):
    base = load(number)
    entry = catalog(edition)[number - 1]
    if edition == "full":
        return base, entry
    source = manifest()[number - 1]
    win, computed = describe(base, LIMITS[edition], source["sha256"])
    require(computed == entry, "edition membership mismatch")
    return win, entry


def build():
    """Regenerate new manifests from the bundled numeric data. No source access."""
    full = manifest()
    for name, limit in LIMITS.items():
        if name == "full":
            continue
        entries = [describe(load(i), limit, full[i - 1]["sha256"])[1] for i in WINDOWS]
        doc = dict(source_version=VERSION, edition=name, limit=limit, windows=entries)
        path = ROOT / "editions" / (name + ".json")
        path.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")


def locality(edition, threshold=4096):
    """Group starts by the node covering the requested depth, within each window."""
    require(threshold > 0 and threshold % BLOCK == 0, "prefix depth must be a positive page multiple")
    totals = Counter(episodes=0, any_match=0, earlier=0, within_60s=0,
                     within_300s=0, within_900s=0)
    for i in WINDOWS:
        win, _ = select(i, edition)
        lengths = []
        for parent, size in win.nodes:
            lengths.append(size + (lengths[parent] if parent >= 0 else 0))
        groups = defaultdict(Counter)
        for start, turns in win.episodes:
            totals["episodes"] += 1
            node = turns[0][3]
            if node < 0 or lengths[node] < threshold:
                continue
            while win.nodes[node][0] >= 0 and lengths[win.nodes[node][0]] >= threshold:
                node = win.nodes[node][0]
            groups[node][start] += 1
        for times in groups.values():
            if times.total() > 1:
                totals["any_match"] += times.total()
            previous = None
            for start, n in sorted(times.items()):
                if previous is not None:
                    totals["earlier"] += n
                    for seconds in (60, 300, 900):
                        if start - previous <= seconds * 1000:
                            totals[f"within_{seconds}s"] += n
                previous = start
    return dict(edition=edition, shared_tokens=threshold, **totals)
