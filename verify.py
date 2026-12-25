"""Check the published inventory, data shape, counts and replay dependencies offline."""
import hashlib
import re
from tracebench import sessions
from tracebench import targets
from collections import Counter
from pathlib import Path

from benchmark import smoke
from tracebench.editions import LIMITS, select
from tracebench.parallel import check_graphs, overlaps
from precision import PROJECTION_SHA256, projection_digest
from tracebench.workload import ROOT, VERSION, WINDOWS, load, require


def inventory():
    """Explicit release allowlist. A missing file must never shrink the expected set."""
    names = {
        ".gitattributes", ".gitignore", "LICENSE", "NOTICE", "README.md", "acceptance.json",
        "benchmark.py", "compile_reference.py", "editions.py", "manifest.json", "precision.py",
        "verify.py",
    }
    names.update("assets/" + name for name in (
        "dashboard.html", "tracebench-agentic.jpg",
    ))
    names.update("docs/" + name for name in (
        "CAPACITY.md", "DATASET.md", "EXTENSIONS.md", "FIDELITY.md", "FORMAT.md", "PROTOCOLS.md",
        "REFERENCE.md", "RESPONSES.md",
    ))
    names.update("tracebench/" + name for name in (
        "__init__.py", "async_http.py", "calibration.py", "capacity.py", "compile_reference.py",
        "console.py", "conversation.py", "dashboard.py", "demand.py", "diagnostics.py",
        "editions.py", "experiment.py", "fidelity.py", "gpu.py", "insights.py", "mixed.py",
        "paired.py", "parallel.py", "planning.py", "profiles.py", "rebalance.py", "reproducer.py",
        "responses.py", "scale.py", "scale_audit.py", "sessions.py", "targets.py", "telemetry.py",
        "transport.py", "trials.py", "validation.py", "workload.py",
    ))
    names.update("tests/" + name for name in (
        "__init__.py", "test_benchmark.py", "test_capacity.py", "test_chat_input_tokens.py", "test_cli.py", "test_editions.py",
        "test_fidelity.py", "test_glm.py", "test_integrity.py", "test_layout.py", "test_mixed.py",
        "test_operations.py", "test_parallel.py", "test_precision.py", "test_rebalance.py",
        "test_release.py", "test_responses.py", "test_scoring.py",
    ))
    names.add("experiments/__init__.py")
    names.update("experiments/deepseek_1214/" + name for name in (
        "README.md", "__init__.py", "evidence.py", "plots.py", "report.py",
        "reproduce.py", "requirements.txt", "servers.py", "study.py", "test_study.py",
    ))
    names.update("experiments/deepseek_1214/published/" + name for name in (
        "metrics.csv", "observations.json.gz", "records.zip",
    ))
    names.update("parallel/" + name for name in (
        "graphs.json", "overlap.json",
    ))
    names.add("patches/sglang-v1.0.0-sim-acc-rates.diff")
    names.update("sessions/" + name for name in (
        "index.json", "particle.json.gz", "pressure.json.gz", "reference.json.gz",
        "sections.json.gz", "selection.json", "sources.json",
    ))
    names.update(f"editions/{name}.json" for name in LIMITS if name != "full")
    return names | {f"data/window-{i:03d}.json.gz" for i in WINDOWS}


def verify_files(root):
    required = inventory()
    sums = root / "SHA256SUMS"
    require(sums.is_file() and not sums.is_symlink(), "missing checksum inventory")
    checked = set()
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(name in required and name not in checked, "invalid inventory")
        path = root / name
        require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(),
                "invalid package path")
        require(re.fullmatch("[a-f0-9]{64}", digest)
                and hashlib.sha256(path.read_bytes()).hexdigest() == digest, "checksum mismatch")
        checked.add(name)
    require(checked == required, "incomplete inventory")
    for subdir in ("data", "editions", "parallel", "patches", "sessions"):
        directory = root / subdir
        require(not directory.is_symlink(), "unexpected data link")
        actual = {p.name for p in directory.iterdir() if p.name != ".DS_Store"}
        expected = {Path(p).name for p in required if p.startswith(subdir + "/")}
        require(actual == expected, "unexpected data files")


def verify():
    verify_files(ROOT)
    require(hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest() ==
            "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30", "license checksum")
    for label, expected in [("particle", (79, 128, 5028)), ("reference", (392, 2929, 190643))]:
        s = sessions.inspect(label)
        require((s["sessions"], s["joined"] + s.get("background", 0), s["requests"]) == expected,
                "unexpected session population")
        print(f"{label} sessions: {s['sessions']}, requests: {s['requests']}")
    native = sessions.inspect("particle")
    require(native["continuations"] == [1, 11] and native["episode_candidates"] == native["sessions"] - 2,
            "unexpected continuation evidence")
    section_counts = sessions.inspect("sections")
    require(section_counts["sections"] == section_counts["topology"]["sibling"] == 41,
            "invalid fork section evidence")
    print(f"Observed fork sections: {section_counts['sections']}, requests: {section_counts['requests']}")
    used_shapes = set()
    for label in ("particle", "pressure", "sections"):
        graphs, _ = sessions.pack(label)
        for item in graphs:
            signatures = sessions.shapes(item)
            require(not used_shapes.intersection(signatures), "overlapping session packs")
            used_shapes.update(signatures)
    pressure = sessions.inspect("pressure")
    require(pressure["fragments"] == 144 and pressure["requests"] == 1152, "stress coverage")
    graph_data, _ = sessions.pack("pressure")
    inputs = [[row[1] for row in streams[0][-1]] for nodes, streams in graph_data]
    require(all(len(row) == 8 and min(row) > 262144 for row in inputs)
            and sum(min(row) > 524288 for row in inputs) == 72, "stress context bands")
    for name in ("pressure", "particle"):
        cases, _ = sessions.pack(name)
        shapes = set().union(*(sessions.shapes(case) for case in cases))
        require(len(shapes) == sum(len(streams) for _, streams in cases),
                "duplicate parent or child length sequence")
    print("Pressure fragments: 144, 72 entirely above 524,288 input tokens")
    curves = targets.catalog()["targets"]
    points = [targets.lookup(f"{k}/{m}/{d}") for k,v in curves.items()
              for m, cell in v["modes"].items() for d in cell]
    require(len(curves) == 27 and len(points) == 277 and
            all(1 <= x["mean"] <= 1+x["depth"] for x in points), "invalid acceptance curves")
    counts = Counter()
    for number in WINDOWS:
        window = load(number)
        counts.update(smoke(window))
        counts["prefix_nodes"] += len(window.nodes)
    require(counts == Counter(episodes=5000, requests=122793, input_tokens=9855929140,
                              output_tokens=95038906, prefix_nodes=125252, payloads=25),
            "unexpected totals")
    for edition in LIMITS:
        if edition == "full":
            continue
        selected = Counter()
        for number in WINDOWS:
            win, entry = select(number, edition)
            require(entry["max_context"] <= LIMITS[edition], "edition exceeds its limit")
            selected.update(smoke(win))
        print(f"{edition}: {selected['episodes']:,} episodes, {selected['requests']:,} requests")
    require(projection_digest() == PROJECTION_SHA256, "prefix projection checksum mismatch")
    print("Verified prefix sharing, recorded clocks, budgets, edition ordinals and overlap exclusions.")
    graph_stats = check_graphs()
    require(graph_stats == dict(cases=21, branches=55, requests=1951, child_requests=1909),
            "unexpected parallel coverage")
    require(len(set(i for case in overlaps() for i in case)) == 33, "invalid shared episode index")
    print("Verified 1,951 parallel payloads and 21 joins.")
    print(f"TraceBench Agentic {VERSION} verified")
    print(f"{len(WINDOWS)} windows, {counts['episodes']:,} episodes, "
          f"{counts['requests']:,} requests, {counts['prefix_nodes']:,} prefix nodes")
    print("All dependencies traversed in virtual time. One payload built per window.")


if __name__ == "__main__":
    try:
        verify()
    except (ValueError, TypeError, KeyError, IndexError, OSError, EOFError) as exc:
        raise SystemExit("Verification failed. Check the archive and its SHA-256.") from exc
