"""Validate paired study records and redraw the article figures offline."""

import csv
import gzip
import json
from statistics import median

from .evidence import export, reduce_pairs, value
from .study import CLIENTS, RATES, VERSION, Point, servers


def first_token_table(rows):
    """Compute the median of trial percentiles, giving each valid pair equal weight."""
    table = [
        ["even_episode_starts_per_second", "trial", "calls_per_engine",
         "sglang_p90_s", "sglang_p99_s", "vllm_p90_s", "vllm_p99_s"]
    ]
    for rate in RATES:
        trials = {}
        for row in rows:
            if row["family"] != "even" or row["x"] != rate or not row["paired_valid"]:
                continue
            pair = trials.setdefault(row["rep"], {})
            if row["engine"] in pair:
                raise ValueError("duplicate first-token measurement")
            pair[row["engine"]] = row
        samples = []
        for rep, pair in sorted(trials.items()):
            if set(pair) != {"sglang", "vllm"}:
                raise ValueError("incomplete first-token pair")
            sg, vl = pair["sglang"], pair["vllm"]
            if any(sg[k] != vl[k] for k in ("attempt", "workload_sha256", "completed")):
                raise ValueError("mismatched first-token pair")
            seconds = [r[k] / 1000 for r in (sg, vl) for k in ("ttft", "ttft99")]
            table.append([rate, rep, sg["completed"], *seconds])
            samples.append(seconds)
        if samples:
            table.append([rate, "median", "", *map(median, zip(*samples))])
    return table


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
    for ms in (250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000):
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
    yield "first-token", first_token_table(fig.rows)

    arrivals = [["Starts", "Engine", "Metric", *(f"{x:g}/s" for x in RATES)]]
    for family, label in (("even", "Even"), ("bursty", "Bursty")):
        for e, name in zip((a, b), ("vLLM", "SGLang")):
            for key, metric in (("good_lo", "Goodput"), ("req_slo", "Calls"), ("episode_slo", "Episodes")):
                cells = [fig.med(family, e, x, key) for x in RATES]
                spec = ".0f" if key == "good_lo" else ".1%"
                arrivals.append([label, name, metric, *(format(v, spec) if v is not None else "—" for v in cells)])
    yield "arrivals", arrivals

    columns = ["throughput_lo", "throughput_hi", "good_lo", "good_hi", "ttft",
               "ep50", "ep90", "req_slo", "episode_slo", "opportunity", "cached", "cache_coverage"]
    comparisons = [["family", "x", "engine", "pairs", *columns]]
    for family, level in sorted({(r["family"], r["x"]) for r in fig.rows if r["paired_valid"]}):
        for e in servers.NAMES:
            group = fig.get(family, e, level)
            values = [value([row[k] for row in group]) if all(row[k] is not None for row in group)
                      else None for k in columns]
            comparisons.append([family, level, e, len(group), *values])
    yield "medians", comparisons

    spikes = [["Trial", "Last start", "vLLM end", "SGLang end", "vLLM cached", "SGLang cached"]]
    for row in sorted(fig.get("spike", a), key=lambda r: r["rep"]):
        other = next(r for r in fig.get("spike", b) if r["rep"] == row["rep"])
        times = (row["span"], row["seconds"], other["seconds"])
        shares = [f"{r['cached']:.1%}" if r["cache_coverage"] == 1 and r["cached"] is not None else "—"
                  for r in (row, other)]
        spikes.append([row["rep"], *(f"{t:.1f} s" for t in times), *shares])
    yield "burst", spikes


def check_schedule(points, data):
    """Audit the schedule independently of how many pairs met the timing criteria."""
    from .study import design, replacement

    planned = set(design())
    failed = {(r["family"], r["x"], r["rep"]) for r in data["rows"]
              if not r["paired_valid"] and not r["attempt"]}
    bad = {p for p in planned if (p.family, p.x, p.rep) in failed}
    if set(points) != planned | {replacement(p) for p in bad}:
        raise ValueError("missing or unexpected trial or replacement")
    accepted = {(r["family"], r["x"], r["rep"]) for r in data["rows"] if r["paired_valid"]}
    for p in sorted(planned, key=lambda t: t.name):
        if (p.family, p.x, p.rep) not in accepted:
            print(f"Excluded {p.name}: neither attempt yielded a valid pair.")


def generate(folder, *, destination=None, complete=False):
    from .plots import Figures

    if not complete and (folder / "observations.json.gz").exists() and not any(folder.glob("*-*.json.gz")):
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
            if path.name not in {f"{p.name}-{e}.json.gz" for e in servers.NAMES}:
                raise ValueError("record filename does not match point: " + path.name)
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
    if complete:
        check_schedule(points, data)
    if destination is not None:
        output = destination
    export(data, output)
    figures = Figures(data, output / "figures")
    figures.make()
    table_dir = output / "tables"
    table_dir.mkdir(exist_ok=True)
    for name, rows in tables(figures):
        with (table_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
    print(output)
    return data
