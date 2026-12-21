#!/usr/bin/env python3
"""Reproduce the eight-GPU study or preview it without a model or GPUs."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "probe", "pilot", "report"))
    parser.add_argument("--cache", type=Path, help="HF model directory containing snapshots/ and blobs/")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "deepseek-1214")
    parser.add_argument(
        "--running", action="store_true", help="use the exact servers already started on loopback"
    )
    parser.add_argument("--preset", choices=("agentic", "throughput"), default="agentic")
    parser.add_argument(
        "--retry-invalid",
        action="store_true",
        help="after the schedule, repeat each failed pair once with fresh synthetic IDs, keeping the invalid records",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--until", type=int, help="stop starting new pairs at this UTC epoch second")
    args = parser.parse_args()
    target = args.out.resolve()
    if args.action == "report":
        from experiments.deepseek_1214.report import generate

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
    if not args.running and not args.cache:
        parser.error("pass --cache or explicitly select --running")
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
        for p in retries:
            if args.until and time.time() >= args.until:
                raise SystemExit("time budget reached")
            docs = pair(p, target, args.preset)
            if not all(d["summary"]["valid"] for d in docs):
                raise ValueError("replacement failed. Inspect the original and replacement pairs.")
        print("Finished", flush=True)
    finally:
        if ids:
            servers.stop(ids, target)


if __name__ == "__main__":
    main()
