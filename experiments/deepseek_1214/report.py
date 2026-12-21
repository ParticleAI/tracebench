"""Validate paired study records and redraw the article figures offline."""

import csv
import gzip
import json

from .evidence import export, reduce_pairs, value
from .study import CLIENTS, RATES, VERSION, Point, servers


def tables(fig):
    """Article data. Keep the paired inclusion rule and per-trial denominators."""
    a, b = servers.NAMES
    coverage = [["Clients", "Pairs", "vLLM ms/tok", "SGLang ms/tok", "vLLM timed", "SGLang timed"]]
    points = fig.client_values()
    for level in CLIENTS:
        if (a, level) not in points:
            continue
        counts = []
        for engine in (a, b):
            runs = fig.get("clients", engine, level)
            timed = sum(r["tpot_n"] for r in runs)
            total = sum(r["completed"] for r in runs)
            counts.append(f"{timed:,} / {total:,}")
        coverage.append([level, points[a, level][2],
                         *(f"{points[e, level][1]:.2f}" for e in (a, b)), *counts])
    yield "coverage", coverage

    deadlines = [["Deadline", "vLLM goodput", "SGLang goodput", "vLLM wins", "SGLang wins"]]
    for ms in (500, 1000, 1500, 2000, 4000, 8000):
        values = [[], []]
        wins = [0, 0]
        for trial in fig.get("clients", a, 16):
            point = Point("clients", 16, trial["rep"]).name
            pair = [next((r for r in fig.detail.get(f"{point}-{engine}", []) if r[0] == ms), None)
                    for engine in (a, b)]
            if all(pair):
                for i in range(2):
                    values[i].append(pair[i][1])
                    wins[i] += int(pair[i][1] > pair[1 - i][2])
        if all(values):
            deadlines.append([f"{ms / 1000:g} s", *(f"{value(v):.1f}" for v in values), *wins])
    yield "deadlines", deadlines

    arrivals = [["Starts", "Engine", "Metric", *(f"{x:g}/s" for x in RATES)]]
    for family, label in (("even", "Even"), ("bursty", "Bursty")):
        for e, name in zip((a, b), ("vLLM", "SGLang")):
            for key, metric in (("good_lo", "Goodput"), ("req_slo", "Calls"), ("episode_slo", "Episodes")):
                cells = [fig.med(family, e, x, key) for x in RATES]
                spec = ".0f" if key == "good_lo" else ".1%"
                arrivals.append([label, name, metric, *(format(v, spec) if v is not None else "—" for v in cells)])
    yield "arrivals", arrivals

    spikes = [["Trial", "Last start", "vLLM end", "SGLang end", "vLLM cached", "SGLang cached"]]
    for row in sorted(fig.get("spike", a), key=lambda r: r["rep"]):
        other = next(r for r in fig.get("spike", b) if r["rep"] == row["rep"])
        times = (row["span"], row["seconds"], other["seconds"])
        shares = [f"{r['cached']:.1%}" if r["cache_coverage"] == 1 and r["cached"] is not None else "—"
                  for r in (row, other)]
        spikes.append([row["rep"], *(f"{t:.1f} s" for t in times), *shares])
    yield "burst", spikes


def generate(folder):
    from .plots import Figures

    if (folder / "observations.json.gz").exists():
        with gzip.open(folder / "observations.json.gz") as f:
            data = json.load(f)
        output = folder
    else:
        from .study import Point

        points = []
        seen = set()
        for path in sorted(folder.glob("*-*.json.gz")):
            with gzip.open(path) as f:
                p = Point(**json.load(f)["study"])
            if p.rep == 0 or p in seen:
                continue
            if not all((folder / (p.name + "-" + e + ".json.gz")).is_file() for e in servers.NAMES):
                raise ValueError("incomplete pair " + p.name)
            points.append(p)
            seen.add(p)
        if not points:
            raise ValueError("no complete paired artifacts")
        data = reduce_pairs(folder, points)
        output = folder / "report"
    if data["version"] != VERSION or data["preset"] != "agentic":
        raise ValueError("charts require the agentic configuration and matching release")
    export(data, output)
    figures = Figures(data, output / "figures")
    figures.make()
    table_dir = output / "tables"
    table_dir.mkdir(exist_ok=True)
    for name, rows in tables(figures):
        with (table_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
    print(output)
