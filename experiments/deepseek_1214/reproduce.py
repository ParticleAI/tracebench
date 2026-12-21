#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.11.1"]
# ///
"""Rebuild the published results offline (default) or run the same paired study on eight B200s."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.deepseek_1214 import servers
from experiments.deepseek_1214.study import Point, candidates, design, pair, schedule, replacement
from tracebench.workload import ROOT, VERSION


def probe(k):
    """Use the shipped client and verify that the server honors the numeric budget."""
    from tracebench.transport import Client, payload, observations
    from tracebench.workload import Materializer
    from tracebench.editions import select

    win, _ = select(1, "256k")
    m = Materializer(win)
    m.key += "preflight:"
    prompt = m.prompt(0, 0)
    client = Client(servers.base(k) + "/v1/completions", servers.MODEL, timeout=600)
    for step in range(2):
        body = payload(servers.MODEL, prompt, 32, continuous=True)
        started = time.perf_counter()
        first, tpot = client.post(body, win.episodes[0][1][0][1], 32, started)
        print(
            k,
            "probe",
            step,
            round(first, 2),
            tpot,
            "cached",
            observations(body).get("cached_tokens"),
            flush=True,
        )


def check_launch(data, preset):
    """A result directory cannot silently mix recipes or model revisions."""
    pins = {"model": servers.MODEL, "revision": servers.REVISION, "preset": preset,
            "images": {e: servers.config(e, preset) for e in servers.NAMES}}
    for key, expected in pins.items():
        if data.get(key) != expected:
            raise ValueError(f"launch mismatch: {key}. Use a fresh output directory.")


def unpack_records(archive, folder):
    """Read just the two engines' measured records and launch manifest."""
    points = list(design())
    required = {f"{p.name}-{engine}.json.gz" for p in points for engine in servers.NAMES}
    allowed = required | {f"{replacement(p).name}-{e}.json.gz" for p in points for e in servers.NAMES}
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        if (len(names) != len(z.namelist()) or names - allowed - {"launch.json"}
                or required - names or "launch.json" not in names):
            raise ValueError("unexpected or incomplete published record set")
        launch = json.loads(z.read("launch.json"))
        check_launch(launch, "agentic")
        for name in names:
            with z.open(name) as source, (folder / name).open("xb") as dest:
                shutil.copyfileobj(source, dest)


def published(target):
    from verify import verify_files
    from experiments.deepseek_1214.report import generate

    verify_files(ROOT)
    saved = Path(__file__).resolve().parent / "published"
    if target == saved or saved in target.parents or any(target.glob("*-*.json.gz")):
        raise ValueError("choose a separate output directory without any raw or published inputs")
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        unpack_records(saved / "records.zip", folder)
        data = generate(folder, destination=target, complete=True)
    if (target / "metrics.csv").read_bytes() != (saved / "metrics.csv").read_bytes():
        raise ValueError("recomputed metrics differ from the published CSV")
    with gzip.open(saved / "observations.json.gz") as f:
        if data != json.load(f):
            raise ValueError("recomputed chart data differ from the published observations")
    count = sum(r["paired_valid"] for r in data["rows"]) // 2
    print(f"Verified 66 scheduled pairs ({count} valid), launch settings, metrics and chart data.")


def resolve_cache(args):
    if args.cache:
        return args.cache.expanduser()
    hf_home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub")).expanduser()
    cache = hub / ("models--" + servers.MODEL.replace("/", "--"))
    if args.download:
        if not shutil.which("hf"):
            raise SystemExit("Install the Hugging Face CLI (hf) or use --cache PATH.")
        subprocess.run(["hf", "download", servers.MODEL, "--revision", servers.REVISION,
                        "--cache-dir", str(hub)], check=True)
    if not (cache / "snapshots" / servers.REVISION).is_dir():
        raise SystemExit("Pinned weights missing. Pass --cache PATH or --download for the live study.")
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="published",
                        choices=("published", "plan", "run", "probe", "pilot", "report"))
    parser.add_argument("--measure-only", action="store_true",
                        help="run on a GPU host with standard-library Python and render elsewhere")
    parser.add_argument("--download", action="store_true",
                        help="Use hf to fetch the pinned model before a live run (hundreds of GB).")
    parser.add_argument("--cache", type=Path, help="HF model directory containing snapshots/ and blobs/")
    parser.add_argument("--out", type=Path, help="Destination or raw run directory for report")
    parser.add_argument(
        "--running", action="store_true", help="use the exact servers already started on loopback"
    )
    parser.add_argument("--preset", choices=("agentic", "throughput"), default="agentic")
    parser.add_argument(
        "--retry-invalid",
        action=argparse.BooleanOptionalAction, default=True,
        help="after the schedule, repeat each failed pair once with fresh synthetic IDs, keeping the invalid records",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--until", type=int, help="stop starting new pairs at this UTC epoch second")
    args = parser.parse_args()
    if args.download and (args.cache or args.running or args.action not in {"run", "probe", "pilot"}):
        parser.error("--download is for a live launch without --cache or --running")
    if args.measure_only and args.action != "run":
        parser.error("--measure-only applies to run")
    if args.action in {"published", "report", "run"} and not args.measure_only:
        from importlib.util import find_spec
        if find_spec("matplotlib") is None:
            parser.error("Use uv run --script " + str(Path(__file__).resolve()) +
                         " or install the study requirements.txt to draw the charts.")
    subdir = "deepseek-1214-offline" if args.action == "published" else "deepseek-1214"
    target = (args.out or ROOT / "results" / subdir).resolve()
    if args.action == "published":
        if args.running or args.cache or args.preset != "agentic" or args.repeats != 3 or args.seconds != 120:
            parser.error("published uses the bundled inputs. Use run to change the configuration.")
        return published(target)
    if args.action == "report":
        from experiments.deepseek_1214.report import generate

        manifest = target / "launch.json"
        if manifest.exists():
            check_launch(json.loads(manifest.read_text()), "agentic")
        return generate(target)
    if not 1 <= args.repeats <= 50 or not 10 <= args.seconds <= 3600:
        parser.error("repeats must be 1..50, seconds must be 10..3600")
    points = list(design(args.repeats, args.seconds))
    print(
        "TraceBench",
        VERSION,
        len(points),
        "pairs.",
        len(candidates()),
        "eligible short episodes.",
        flush=True,
    )
    if args.action == "plan":
        print(json.dumps({k: servers.config(k, args.preset) for k in servers.NAMES}, indent=2))
        for p in points:
            if p.family != "clients":
                w, *_ = schedule(p)
                print(p.name, "roots", len(w.episodes), "last due (s)", round(w.episodes[-1][0] / 1000, 1))
            else:
                print(p.name, "seconds", p.seconds)
        return
    if (target / "observations.json.gz").exists():
        parser.error("choose a fresh live output directory, separate from any offline analysis")
    if any(target.glob("*-*.json.gz")):
        if not (target / "launch.json").is_file():
            parser.error("missing launch settings for saved results. Choose a fresh directory.")
        check_launch(json.loads((target / "launch.json").read_text()), args.preset)
        if args.running:
            parser.error("cannot verify that running servers match a prior launch. Use a fresh directory.")
    if not args.running:
        args.cache = resolve_cache(args)
    target.mkdir(parents=True, exist_ok=True)
    ids = {}
    try:
        if not args.running:
            ids = servers.start(args.cache, target, args.preset)
        if not all(servers.ready(k) for k in servers.NAMES):
            raise ValueError("expected both exact model IDs on loopback")
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(probe, servers.NAMES))
        if args.action == "probe":
            return
        # First-use JIT work can consume an entire interval. Always retain
        # the cold attempt for inspection, even if no call finished in time.
        cold = target / "cold-start"
        cold.mkdir(exist_ok=True)
        cold_docs = pair(Point("clients", 4, 0, 20), cold, args.preset)
        if any(doc["summary"]["errors"] for doc in cold_docs):
            raise ValueError("cold-start request failed")
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(probe, servers.NAMES))
        pilot = [Point("clients", 4, 0, 20), Point("even", 2, 0, count=6)]
        for p in pilot:
            docs = pair(p, target, args.preset)
            if not all(d["summary"]["valid"] for d in docs):
                raise ValueError("both warmup checks must be valid")
        if args.action == "pilot":
            return
        retries = []
        for p in points:
            if args.until and time.time() >= args.until:
                raise SystemExit("time budget reached")
            docs = pair(p, target, args.preset)
            if not all(d["summary"]["valid"] for d in docs):
                if args.retry_invalid:
                    retries.append(replacement(p))
                else:
                    raise ValueError("invalid pair. Inspect the saved artifacts.")
        failed = []
        for p in retries:
            if args.until and time.time() >= args.until:
                raise SystemExit("time budget reached")
            docs = pair(p, target, args.preset)
            if not all(d["summary"]["valid"] for d in docs):
                failed.append(p.name)
        print("Measurements finished", flush=True)
    finally:
        if ids:
            servers.stop(ids, target)
    if args.action == "run" and args.preset == "agentic" and not args.measure_only:
        from experiments.deepseek_1214.report import generate
        generate(target, complete=(args.repeats == 3 and args.seconds == 120))
    if failed:
        raise SystemExit("Invalid replacements excluded: " + ", ".join(failed))


if __name__ == "__main__":
    main()
