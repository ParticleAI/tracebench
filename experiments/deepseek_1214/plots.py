"""Regenerate the figures from the per-run evidence. No server dependencies."""

from __future__ import annotations
import math
from pathlib import Path
from statistics import median
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from .evidence import value
from .study import CLIENTS, RATES, Point, servers

INK = "#142842"
MUTED = "#465c71"
GRID = "#dce3e8"
TEAL = "#087769"
PALETTE = {"vllm": "#295db3", "sglang": "#c44b19"}
LABEL = {"vllm": "vLLM 0.35.0", "sglang": "SGLang 1.0.0"}
MARK = {"vllm": "o", "sglang": "s"}
NAMES = servers.NAMES
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "svg.fonttype": "none",
        "svg.hashsalt": "tracebench",
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
    }
)


class Figures:
    def __init__(self, data, out):
        self.rows = data["rows"]
        self.detail = data["detail"]
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)

    def get(self, family, e, x=None):
        return [
            r
            for r in self.rows
            if r["paired_valid"]
            and r["engine"] == e
            and r["family"] == family
            and (x is None or r["x"] == x)
        ]

    def frontier_rows(self, engine, x):
        """Both halves must have exact throughput and full eligible TPOT coverage."""
        keep = set.intersection(
            *[
                {
                    r["rep"]
                    for r in self.get("clients", e, x)
                    if r["tpot_complete"] and r["throughput"] is not None
                }
                for e in NAMES
            ]
        )
        return [r for r in self.get("clients", engine, x) if r["rep"] in keep]

    def med(self, family, e, x, key):
        return value([r[key] for r in self.get(family, e, x)])

    def page(self, title, sub, h=6.8, legend=True):
        f = plt.figure(figsize=(12, h))
        f.text(0.04, 1 - 0.43 / h, title, fontsize=21.5, weight="bold")
        f.text(0.04, 1 - 0.78 / h, sub, fontsize=13.3, color=MUTED)
        if legend:
            for j, e in enumerate(NAMES):
                xx = 0.04 + 0.22 * j
                f.add_artist(
                    Line2D(
                        [xx, xx + 0.028],
                        [1 - 1.12 / h] * 2,
                        color=PALETTE[e],
                        lw=2,
                        marker=MARK[e],
                        markersize=6,
                        transform=f.transFigure,
                    )
                )
                f.text(
                    xx + 0.038,
                    1 - 1.12 / h,
                    LABEL[e],
                    fontsize=12.6,
                    weight="bold",
                    color=PALETTE[e],
                    va="center",
                )
        return f

    def save(self, f, name, note, source="4 × B200 per engine"):
        h = f.get_figheight()
        f.add_artist(Line2D([0.04, 0.96], [0.47 / h] * 2, color=GRID, lw=1, transform=f.transFigure))
        f.text(0.04, 0.205 / h, note, fontsize=11.6, color=MUTED, va="center")
        f.text(
            0.96,
            0.205 / h,
            f"TraceBench 1.0.0   /   {source}",
            fontsize=11.6,
            color=MUTED,
            ha="right",
            va="center",
        )
        f.savefig(self.out / (name + ".png"), dpi=360)
        f.savefig(self.out / (name + ".svg"), metadata={"Date": None})
        with mpl.rc_context({"svg.fonttype": "path"}):
            f.savefig(self.out / (name + "-outlined.svg"), metadata={"Date": None})
        plt.close(f)

    def client_values(self):
        """Use identical eligible pairs for the throughput and decode panels."""
        values = {}
        for e in NAMES:
            for level in CLIENTS:
                rows = self.frontier_rows(e, level)
                if rows:
                    values[e, level] = (
                        median(r["throughput"] for r in rows),
                        median(r["tpot"] for r in rows),
                        len(rows),
                    )
        if not values:
            raise ValueError("no paired trials with exact throughput and full decode coverage")
        return values

    def frontier(self):
        f = self.page(
            "Throughput and decode speed / concurrent clients",
            "Each group compares the same number of clients. Higher bars are faster in both panels.",
            8.2,
            legend=False,
        )
        for i, e in enumerate(NAMES):
            x = 0.04 + 0.224 * i
            f.add_artist(plt.Rectangle((x, 0.847), 0.017, 0.023, transform=f.transFigure, color=PALETTE[e]))
            f.text(x + 0.026, 0.858, LABEL[e], size=13, va="center", color=PALETTE[e], weight="bold")
        values = self.client_values()
        for panel, (label, unit) in enumerate(
            [("Throughput", "tokens/s per GPU"), ("Decode speed", "tokens/s per request")]
        ):
            y = 0.561 - 0.354 * panel
            ax = f.add_axes([0.252, y, 0.71, 0.23])
            f.text(0.032, y + 0.126, label, va="center", weight="bold", fontsize=13.7)
            f.text(0.032, y + 0.083, unit, va="center", fontsize=12.15, color=MUTED)
            ax.set_xticks(range(len(CLIENTS)), [str(x) for x in CLIENTS])
            ax.set_xlabel("Concurrent clients", labelpad=7, weight="bold")
            ax.set_xlim(-0.50, len(CLIENTS) - 0.50)
            top = 0
            for j, e in enumerate(NAMES):
                for i, c in enumerate(CLIENTS):
                    if (e, c) not in values:
                        continue
                    raw, delay, _ = values[e, c]
                    v = raw if panel == 0 else 1000 / delay
                    top = max(top, v)
                    x = i + (j - 0.5) * 0.405
                    ax.bar(x, v, color=PALETTE[e], width=0.348)
                    ax.annotate(
                        f"{v:.0f}",
                        (x, v),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        fontsize=11.7,
                        weight="bold",
                    )
            ax.set_ylim(0, top * 1.23)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y")
            ax.axhline(0, color=MUTED, lw=1)
        self.save(f, "01-frontier", "Decode speed = 1,000 / p90 milliseconds per output token.")

    @staticmethod
    def line_key(f, first, second):
        for i, label in enumerate((first, second)):
            x = 0.52 + i * 0.20
            y = 1 - 1.12 / f.get_figheight()
            f.add_artist(
                Line2D(
                    [x, x + 0.032],
                    [y, y],
                    lw=2.1,
                    ls="--" if i else "-",
                    color=INK,
                    transform=f.transFigure,
                )
            )
            f.text(x + 0.04, y, label, fontsize=12.1, color=INK, weight="bold", va="center")

    def goodput(self):
        f = self.page(
            "Goodput / episode arrival rate",
            "Goodput counts output from requests meeting both latency targets. Total throughput includes all output.",
        )
        self.line_key(f, "Goodput", "Total throughput")
        panels = []
        for j, (kind, title) in enumerate([("even", "Even starts"), ("bursty", "Bursty starts")]):
            a = f.add_axes([0.103 + 0.465 * j, 0.202, 0.39, 0.5])
            panels.append(a)
            a.set_title(title, pad=11)
            a.grid(axis="y")
            for e in NAMES:
                for key, ls in (("throughput_lo", "--"), ("good_lo", "-")):
                    ys = [self.med(kind, e, x, key) for x in RATES]
                    a.plot(
                        range(len(RATES)),
                        ys,
                        c=PALETTE[e],
                        ls=ls,
                        lw=2.6 if ls == "-" else 1.65,
                        marker=MARK[e] if ls == "-" else "",
                        alpha=1 if ls == "-" else 0.68,
                    )
                for i, x in enumerate(RATES):
                    rows = self.get(kind, e, x)
                    if not rows:
                        continue
                    a.vlines(
                        i,
                        min(r["good_lo"] for r in rows),
                        max(r["good_hi"] for r in rows),
                        color=PALETTE[e],
                        lw=1.3,
                    )
            a.set_xticks(range(len(RATES)), [f"{x:g}" for x in RATES])
            a.set_xlabel("Target episode starts / s", labelpad=9)
            if not j:
                a.set_ylabel("Output tokens/s per GPU", labelpad=10)
        top = max(ax.get_ylim()[1] for ax in panels)
        for a in panels:
            a.set_ylim(0, top)
        self.save(f, "02-goodput", "TTFT ≤ 1.5 s and mean decode ≤ 20 ms/token. Bars span runs and bounds.")

    def spike(self):
        runs = sorted(self.get("spike", NAMES[0]), key=lambda r: r["rep"])
        if not runs:
            raise ValueError("no valid burst pair")
        first = runs[0]
        events = {e: self.detail[Point("spike", 1, first["rep"]).name + "-" + e] for e in NAMES}
        right = math.ceil(max(seq[-1]["t"] for seq in events.values()) / 60) * 60
        f = self.page(
            "How long does a 30-second burst last?",
            "The target rises from one to four new episodes per second, then returns to one.",
            9.7,
        )
        series = [
            ("offered", "Starts / s"),
            ("running", "Running"),
            ("queue", "Queued"),
            ("reuse", "Cached (%)"),
            ("ttft", "p90 TTFT (s)"),
            ("speed", "Decode t/s"),
        ]
        series = [
            (k, label)
            for k, label in series
            if all(any(r.get(k) is not None for r in seq) for seq in events.values())
        ]
        gap = 0.715 / len(series)
        for j, (key, label) in enumerate(series):
            y = 0.836 - gap * (j + 1)
            a = f.add_axes([0.16, y + 0.012, 0.786, gap - 0.026])
            a.axvspan(60, 90, color="#f8e5be", alpha=0.82)
            a.axvline(first["span"], c=MUTED, lw=1.35, ls="--")
            a.grid(axis="y")
            for e in [max(NAMES, key=lambda k: len(events[k]))] if key == "offered" else NAMES:
                samples = events[e]
                mult = {"reuse": 100, "ttft": 0.001}.get(key, 1)

                def observed(t):
                    if key in ("ttft", "speed") and t["requests"] < 5:
                        return None
                    return t[key] * mult if t[key] != None else None

                a.plot(
                    [t["t"] for t in samples],
                    [observed(t) for t in samples],
                    lw=1.95,
                    c=INK if key == "offered" else PALETTE[e],
                    drawstyle="steps-mid",
                )
            if j == 0:
                a.annotate(
                    "Last new episode",
                    xy=(first["span"], 0.8),
                    xycoords=("data", "axes fraction"),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=12,
                    color=MUTED,
                )
            a.text(
                -0.152,
                0.5,
                label,
                ha="left",
                va="center",
                weight="bold",
                fontsize=12,
                transform=a.transAxes,
            )
            a.set_xlim(0, right)
            a.set_ylim(bottom=0)
            a.yaxis.set_major_locator(MaxNLocator(3))
            a.set_xticks(range(0, right + 1, 60))
            if j < len(series) - 1:
                a.tick_params(labelbottom=False)
            else:
                a.set_xlabel("Seconds since the start of replay", labelpad=6)
        self.save(
            f, "03-recovery", "First paired trial. Five-second bins. Shading marks the injected burst."
        )

    def context(self):
        f = self.page(
            "First-token latency / input length and prefix overlap",
            "Each cell gives p90 TTFT in milliseconds. Columns group calls by total input tokens.",
            6.8,
            False,
        )
        cm = LinearSegmentedColormap.from_list(
            "latency", ["#e9f3f5", "#95d5cd", "#379590", "#164e75", "#142842"]
        )
        cells = {}
        for e in NAMES:
            for row in self.get("even", e, 2):
                for x, y, n, v in self.detail[Point("even", 2, row["rep"]).name + "-" + e]:
                    if n >= 10:
                        cells.setdefault((e, x, y), []).append(v)
        if not cells:
            plt.close(f)
            return
        vals = [value(vs) for vs in cells.values()]
        norm = LogNorm(max(0.001, min(vals)), max(max(vals), min(vals) + 1))
        for j, e in enumerate(NAMES):
            a = f.add_axes([0.138 + 0.427 * j, 0.250, 0.393, 0.528])
            a.set_title(LABEL[e], color=PALETTE[e], pad=10)
            a.set_xlim(0, 5)
            a.set_ylim(0, 4)
            for x in range(5):
                for y in range(4):
                    v = value(cells.get((e, x, y), []))
                    a.add_patch(
                        plt.Rectangle(
                            (x, y), 1, 1, facecolor=cm(norm(v)) if v else "#f3f5f7", edgecolor="white", lw=2
                        )
                    )
                    a.text(
                        x + 0.5,
                        y + 0.5,
                        f"{v:,.0f}" if v is not None else "·",
                        va="center",
                        ha="center",
                        fontsize=11.8,
                        weight="bold",
                        color="white" if v and norm(v) > 0.52 else INK,
                    )
            a.set_xticks(
                [0.5, 1.5, 2.5, 3.5, 4.5], ["<8K", "8–32K", "32–64K", "64–128K", "128K+"], fontsize=10.2
            )
            a.set_yticks([0.5, 1.5, 2.5, 3.5], ["<50%", "50–90%", "90–99%", "99%+"] if not j else [""] * 4)
        f.text(
            0.04,
            0.12,
            "Rows show the input fraction shared with the preceding call. Episode openings count as zero.",
            color=MUTED,
        )
        self.save(f, "04-context", "Even starts at 2/s. Dots mark cells with insufficient data.")

    def comparison(self):
        arms = [
            ("constant", "Fixed lengths"),
            ("shuffled", "Resampled lengths"),
            ("isolated", "Fresh prefixes"),
            ("even", "Shared prefixes"),
            ("bursty", "Bursty starts"),
        ]
        counts = [len(self.get(family, NAMES[0], 2)) for family, _ in arms]
        if len(set(counts)) == 1:
            note = f"{counts[0]} valid paired trials per row."
        else:
            note = "Valid pairs by row from the top: " + ", ".join(map(str, counts)) + "."
        f = self.page(
            "Throughput and first-token latency / workload",
            "96 episodes per sample at 2 starts/s. " + note,
            6.2,
        )
        for j, (key, title, unit, digits) in enumerate([
            ("throughput", "Output per GPU", "Tokens/s per GPU", 1),
            ("ttft", "p90 time to first token", "Seconds", 2),
        ]):
            a = f.add_axes([0.236 + 0.377 * j, 0.201, 0.350, 0.487])
            a.set_title(title, pad=10)
            for k, e in enumerate(NAMES):
                for i, (family, _) in enumerate(arms):
                    v = self.med(family, e, 2, key)
                    if v is None:
                        continue
                    if key == "ttft":
                        v /= 1000
                    y = i + (k - 0.5) * 0.36
                    a.barh(y, v, height=0.29, color=PALETTE[e])
                    a.annotate(
                        f"{v:,.{digits}f}", (v, y), xytext=(5, 0), textcoords="offset points",
                        fontsize=11.4, va="center", color=PALETTE[e], weight="bold",
                    )
            a.set_yticks(range(len(arms)), [label for _, label in arms] if not j else [], weight="bold")
            a.set_ylim(len(arms) - 0.5, -0.5)
            a.margins(x=0.27)
            a.set_xlabel(unit, labelpad=8)
            a.axhline(1.5, color=GRID, linewidth=1.1)
            a.axvline(0, color=GRID)
            a.xaxis.set_major_locator(MaxNLocator(5))
            a.grid(axis="x")
        self.save(f, "05-controls", "First two rows use independent calls. The rest replay whole episodes.")

    def make(self):
        self.frontier()
        self.goodput()
        self.spike()
        self.context()
        self.comparison()
        self.cache()
        self.episodes()
        self.sensitivity()
        self.prefix_example()

    def prefix_example(self):
        """Show exactly which part of the second input can reuse the first."""
        from precision import common, depths
        from tracebench.workload import load

        win = load(1)
        a, b = win.episodes[0][1][:2]
        shared = common(win.nodes, depths(win), a[3], b[3])
        f = self.page(
            "How much of the second prompt can the server reuse?",
            f"Window 1, episode 1. The agent returns {b[0] / 1000:.2f} seconds after a {a[2]}-token response.",
            4.2, legend=False,
        )
        ax = f.add_axes([0.155, 0.195, 0.70, 0.51])
        ax.axis("off")
        ax.set_xlim(0, max(a[1], b[1]))
        ax.set_ylim(0, 2)
        for pos, turn in enumerate((a, b)):
            y = 1.50 - pos
            ax.barh(y, shared, color=PALETTE["vllm"], height=0.58)
            ax.barh(y, turn[1] - shared, left=shared, color=TEAL, height=0.58)
            ax.text(-0.16, y, f"Call {pos + 1}", transform=ax.get_yaxis_transform(),
                    va="center", weight="bold", size=14)
            ax.text(shared / 2, y, f"{shared:,} shared", ha="center", va="center",
                    color="white", weight="bold", size=14)
            ax.text(turn[1] + 86, y, f"{turn[1]:,} total", va="center", weight="bold", size=13)
        ax.text((b[1] + shared) / 2, 0.5, f"{b[1] - shared:,}", color="white",
                weight="bold", ha="center", va="center", size=14)
        self.save(f, "09-prefix", "Blue shows the shared prefix. Green shows the remaining input.", "Window 1")

    def cache(self):
        f = self.page(
            "Prefix overlap and cache hits / arrival rate",
            "Percentage of input tokens across all calls. Episode starts are evenly spaced.",
            6.3,
            legend=False,
        )
        for j, e in enumerate(NAMES):
            a = f.add_axes([0.103 + 0.467 * j, 0.218, 0.382, 0.48])
            a.set_title(LABEL[e], color=PALETTE[e], pad=10)
            a.grid(axis="y")
            # Side-by-side bars keep both measurements visible even at the same height.
            for i, x in enumerate(RATES):
                hits = value([r["cached"] for r in self.get("even", e, x) if r["cache_coverage"] == 1])
                overlap = self.med("even", e, x, "opportunity")
                for k, (v, color) in enumerate(((overlap, MUTED), (hits, PALETTE[e]))):
                    if v is None:
                        continue
                    xpos = i + (k - 0.5) * 0.44
                    a.bar(xpos, v * 100, width=0.38, color=color)
                    a.text(xpos, v * 100 + 2.2, f"{100 * v:.1f}", color=color, weight="bold",
                           ha="center", va="bottom", fontsize=10.3)
            a.set_xticks(range(len(RATES)), [f"{x:g}" for x in RATES])
            a.set_xlabel("Episode starts per second", labelpad=9)
            a.set_ylim(0, 102)
            a.set_xlim(-0.55, len(RATES) - 0.45)
            a.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
            if not j:
                a.set_ylabel("Share of input tokens", labelpad=6)
        for x, color, label in [(0.04, MUTED, "Prior input overlap"), (0.345, PALETTE[NAMES[0]], "vLLM cache hits"),
                                (0.63, PALETTE[NAMES[1]], "SGLang cache hits")]:
            f.add_artist(plt.Rectangle((x, 0.79), 0.016, 0.030, color=color, transform=f.transFigure))
            f.text(x + 0.027, 0.805, label, va="center", color=color, weight="bold", fontsize=12.4)
        self.save(f, "06-cache", "Overlap counts matches with inputs that finished before dispatch.")

    def episodes(self):
        f = self.page(
            "Episode time / arrival rate",
            "Time from scheduled start through the last required response, including tool pauses.",
            6.35,
        )
        self.line_key(f, "p90", "Median")
        panels = []
        for j, (kind, title) in enumerate([("even", "Even starts"), ("bursty", "Bursty starts")]):
            a = f.add_axes([0.101 + 0.47 * j, 0.215, 0.39, 0.47])
            panels.append(a)
            a.set_title(title, pad=10)
            a.grid(axis="y")
            for e in NAMES:
                for key, ls in (("ep50", "--"), ("ep90", "-")):
                    ys = [self.med(kind, e, x, key) for x in RATES]
                    a.plot(
                        range(len(RATES)),
                        [v / 1000 if v is not None else None for v in ys],
                        c=PALETTE[e],
                        ls=ls,
                        lw=2.5 if ls == "-" else 1.55,
                        marker=MARK[e] if ls == "-" else "",
                        alpha=1 if ls == "-" else 0.7,
                    )
            a.set_xticks(range(len(RATES)), [f"{x:g}" for x in RATES])
            a.set_xlabel("Target episode starts / s", labelpad=9)
            if not j:
                a.set_ylabel("Episode completion time (s)", labelpad=10)
        top = max(ax.get_ylim()[1] for ax in panels)
        for ax in panels:
            ax.set_ylim(0, top)
        self.save(f, "07-episodes", "Both panels include all 96 episodes in each trial.")

    def scores(self, e, budget):
        return [
            v
            for r in self.get("clients", e, 16)
            for v in self.detail.get(Point("clients", 16, r["rep"]).name + "-" + e, [])
            if v[0] == budget
        ]

    def sensitivity(self):
        f = self.page(
            "Goodput / first-token deadline",
            "Same 16 clients and 20 ms per output token. Only the first-token deadline changes.",
        )
        a = f.add_axes([0.112, 0.195, 0.84, 0.56])
        budgets = [250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000]
        a.set_xscale("log", base=2)
        a.grid(True)
        for e in NAMES:
            points = [self.scores(e, b) for b in budgets]
            a.plot(
                budgets, [value([r[1] for r in xs]) for xs in points], marker=MARK[e], c=PALETTE[e], lw=2, clip_on=False
            )
            for b, xs in zip(budgets, points):
                if xs:
                    a.vlines(b, min(r[1] for r in xs), max(r[2] for r in xs), lw=1.35, color=PALETTE[e])
        a.set_xticks(
            [250, 500, 1000, 1500, 2000, 4000, 8000, 16000],
            ["0.25", "0.5", "1", "1.5", "2", "4", "8", "16"],
        )
        a.axvline(1500, ls="--", color=MUTED, lw=1.4)
        a.set_ylim(bottom=0)
        a.set_xlabel("First-token deadline (seconds, log scale)", labelpad=9)
        a.set_ylabel("Qualifying output tokens / s / GPU", labelpad=9)
        self.save(
            f,
            "08-deadlines",
            "Dashed line at 1.5 s. Vertical bars span trials and timing bounds.",
        )
