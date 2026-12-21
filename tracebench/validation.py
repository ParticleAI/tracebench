"""Checks shared by live commands and saved results. No connection is opened here."""
import math

from .workload import require


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def settings(entry, context_limit, timeout_s, max_lag_ms):
    require(type(context_limit) is int and context_limit >= entry["max_context"],
            f"window needs {entry['max_context']} tokens of context")
    require(number(timeout_s) and timeout_s > 0, "invalid timeout")
    require(number(max_lag_ms) and max_lag_ms >= 0, "invalid lag threshold")


def load_settings(rate, concurrency):
    require(number(rate) and .0001 <= rate <= 1e7 and type(concurrency) is int
            and 1 <= concurrency <= 512, "invalid load settings")


def measurement(window, row, timeout_s=None):
    """Validate individual samples before a percentile can hide outliers."""
    ep, turn = row["episode"], row["turn"]
    require(type(ep) is int and 0 <= ep < len(window.episodes), "invalid episode")
    turns = window.episodes[ep][1]
    require(type(turn) is int and 0 <= turn < len(turns), "invalid turn")
    due, sent, end = row["due"], row["sent"], row["end"]
    require(all(number(t) for t in (due, sent, end)) and 0 <= due <= sent <= end,
            "invalid request clock")
    cached = row.get("cached_tokens")
    require(cached is None or (type(cached) is int and 0 <= cached <= turns[turn][1]),
            "invalid cached tokens")
    first, tpot = row["ttft_ms"], row["tpot_ms"]
    require(isinstance(row["status"], str) and row["status"], "missing status")
    if row["status"] != "ok":
        require(first is None and tpot is None, "latency on failed turn")
        return
    elapsed_ms = (end - sent) * 1000
    # Subtraction of a large monotonic origin can lose a fraction of a microsecond.
    require(number(elapsed_ms) and number(first) and 0 <= first <= elapsed_ms + .001,
            "invalid TTFT")
    last = first
    if tpot is not None:
        budget = turns[turn][2]
        require(budget > 1 and number(tpot) and tpot > 0 and
                first + tpot * (budget - 1) <= elapsed_ms + .001, "invalid TPOT")
        last += tpot * (budget - 1)
    # The final SSE event must arrive before timeout. Socket cleanup may end later.
    if timeout_s is not None:
        require(last <= timeout_s * 1000 + .001, "latency exceeds timeout")


def check_overlap(rows, cap):
    """Requests occupy [sent, end). Release a slot before reusing it at the same time."""
    events = []
    for row in rows:
        if row["end"] > row["sent"]:
            events.extend(((row["sent"], 1), (row["end"], -1)))
    active = 0
    for _, delta in sorted(events):
        active += delta
        require(active <= cap, "observed overlap exceeds concurrency")
