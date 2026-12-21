"""Compact terminal rendering, safe failure hints and live load-generator health."""
from collections import Counter, deque
import json
import math
import sys
import threading
import time

from .workload import require

HINTS = {
    "http_401": "Check the inference key and --auth.",
    "http_403": "Check inference scope and the loopback --host setting.",
    "http_404": "Check the endpoint path and virtual host.",
    "http_429": "Check admission limits and reduce offered concurrency.",
    "http_500": "Server error. Inspect server logs and request limits.",
    "http_502": "Check gateway routing and upstream health.",
    "http_504": "Check gateway timeouts and backend queueing.",
    "http_503": "Check available workers and admission capacity.",
    "timeout": "Check worker latency, queueing and --timeout.",
    "token_mismatch": "Verify the tokenizer, template, context size and fixed output budget.",
    "missing_usage": "Enable terminal usage reporting on the server.",
    "unexpected_finish": "Check early EOS, context limits and the requested generation budget.",
    "empty_stream": "No visible output arrived. Inspect reasoning and streaming settings.",
    "unsupported_ignore_eos": "Enable ignore_eos on the serving route.",
    "missing_response_state": "Keep continuations on the original connection and check idle timeouts.",
    "responses_socket_limit": "Increase --connections to cover waiting parents and active children.",
    "continuation_tokenizer_error": "Check --tokenizer-url and history size.",
    "websocket_error": "Check the upgrade, TLS configuration, connection lifetime and event size.",
    "connection_error": "Check connectivity, server logs and the endpoint protocol.",
}


def explain(doc):
    notes = []
    for run in doc.get("results", [doc]):
        summary = run["summary"]
        resets = run.get("responses", {}).get("reset_reasons", {}).get("tool_output", 0)
        if type(resets) is int and resets > 0 and doc.get("features", {}).get("chat_tools"):
            notes.append(f"{resets} continuation resets after generated tool calls. "
                         "Omit --chat-tools for a separate continuation-focused run.")
        errors = Counter(r["status"] for r in run.get("turns", []) if r["status"] != "ok")
        if not errors:
            errors.update({k: v for k, v in summary.get("errors", {}).items() if v})
        for key, count in errors.most_common():
            message = HINTS.get(key, "Check endpoint compatibility and worker logs.")
            notes.append(f"{count} × {key if key in HINTS else 'request failure'} — {message}")
        audit = summary.get("dispatch_audit", {})
        if any(summary.get(k) for k in ("late_requests", "all_phase_late", "missed", "missing_clients")) or any(audit.values()):
            notes.append("Missed dispatch budget. Inspect client CPU, dispatch lag and connection limits. "
                         "Repeat both legs with sufficient load-generator resources.")
        perf = summary.get("performance", {})
        if set(perf.get("warnings", ())) & {"check_load_generator", "sustained_client_cpu", "client_cpu_near_one_core"}:
            notes.append("Client CPU pressure. Check the load generator before attributing a slowdown to the server.")
        if run.get("telemetry") and not run["telemetry"].get("complete"):
            notes.append("Incomplete telemetry. Inspect scrape_failures and invalid_counter_reasons.")
        if run.get("calibration") and not run["calibration"].get("eligible"):
            notes.append("Calibration failed. Check final histograms, coverage, draft depth and total variation.")
        if "interval_output_tokens" in summary and summary["interval_output_tokens"] is None and not errors:
            notes.append("Throughput is bounded. Inspect interval_output_tps_lower and upper. "
                         "Use per-choice usage on compatible HTTP servers.")
        if not summary.get("valid", True) and not errors and not notes:
            notes.append("No valid score. Check successful completions, warmup, cutoff and per-lane coverage.")
        if 0 < summary.get("ttft_ms", {}).get("n", 0) < 100:
            notes.append("Fewer than 100 TTFT samples. The nearest-rank p99 is the maximum.")
        for unit in ("requests", "episodes"):
            if perf.get("goodput", {}).get(unit, {}).get("target") == "fail":
                notes.append(f"Latency targets missed for {unit}. Check the passing fraction and queue time.")
    return list(dict.fromkeys(notes))


def want_table(args):
    mode = getattr(args, "format", "auto")
    return mode == "table" or (mode == "auto" and sys.stdout.isatty())


def number(value):
    if value is None:
        return "—"
    return f"{value:,.3f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def result_table(doc):
    s = doc["summary"]
    lines = [f"TraceBench  ·  {doc['mode']}  ·  " + ("VALID" if s["valid"] else "INVALID")]
    if doc.get("metadata", {}).get("label"):
        lines.append("Run  " + doc["metadata"]["label"])
    warm = s.get("warmup", {})
    if warm.get("usage_only_primers"):
        lines.append(f"Usage-only primers  {warm['usage_only_primers']}/{warm['prime']}  ·  unscored")
    lines.append(f"{'Metric':<24}{'p50':>11}{'p90':>11}{'p99':>11}{'samples':>11}")
    for key, title in (("ttft_ms", "TTFT (ms)"), ("tpot_ms", "TPOT (ms)"),
                       ("request_ms", "Request (ms)"), ("dispatch_lag_ms", "Dispatch lag (ms)")):
        vals = s.get(key, {})
        if vals:
            lines.append(f"{title:<24}" + "".join(f"{number(vals.get(k)):>11}" for k in ("p50", "p90", "p99", "n")))
    for key, title in (("attempted", "Requests"), ("completed_plays", "Completed plays"),
                       ("completed_episodes", "Completed episodes"), ("late_requests", "Late requests"),
                       ("interval_output_tokens_per_second", "Interval output tok/s"),
                       ("output_tokens_per_second", "Output tok/s"), ("runs", "Trials")):
        if key in s:
            lines.append(f"{title:<27}{number(s[key]):>13}")
    if s.get("interval_output_tokens_per_second") is None and s.get("interval_output_tps_lower") is not None:
        lines.append(f"Throughput range (tok/s)   {number(s['interval_output_tps_lower'])} – {number(s['interval_output_tps_upper'])}")
    if "cases" in s:
        lines.append(f"Cases  {len(s['cases'])}    Calls  {sum(x['attempted'] for x in s['cases'])}")
    if doc.get("points"):
        lines.append(f"Highest SLO-qualified level  {number(s.get('highest_qualified_level'))}")
    for p in doc.get("points", []):
        leg = p["summary"]
        rate = leg.get("interval_output_tokens_per_second", leg.get("output_tokens_per_second"))
        if "metrics" in leg:
            rate = leg["metrics"].get("output_tokens_per_second", {}).get("mean")
        lines.append(f"{doc['dimension']} {p['level']}  {number(rate)} tok/s  " +
                     ("valid" if leg["valid"] else "INVALID"))
    for name, entry in s.get("metrics", {}).items():
        lines.append(f"{name:<32}  mean {number(entry['mean'])}  95% CI {entry['ci95'] or '—'}")
    for name, v in doc.get("responses", {}).items():
        if not isinstance(v, dict):
            lines.append(f"Responses {name:<22}{number(v):>12}")
    for unit in ("requests", "episodes"):
        g = s.get("performance", {}).get("goodput", {}).get(unit)
        if g:
            lines.append(f"SLO {unit}   {g['passed']}/{g['eligible']} pass   {g['target']}")
    if "output_timing" in doc:
        out = doc["output_timing"]
        lines.append(f"First content/tool p90  {number(out['first_content_or_tool_ms'].get('p90'))} ms"
                     f"   reasoning only {out['reasoning_only']}   tool finishes {out['tool_finishes']}")
    ws = doc.get("responses", {})
    if "reset_reasons" in ws:
        lines.append(f"WS resets  {ws['reset_reasons']}")
        for k, label in (("connect_ms", "Handshake"), ("sizing_ms", "Sizing"),
                         ("create_to_first_ms", "Create to first output")):
            lines.append(f"{label} p90  {number(ws.get(k, {}).get('p90'))} ms")
    if doc.get("cost"):
        lines.append("Estimated GPU cost (USD)  " + number(doc["cost"].get("total_usd")))
    lines += ["! " + text for text in doc.get("diagnostics", explain(doc))]
    return "\n".join(lines)


def show(args, data, table=None):
    if want_table(args) and table is not None:
        print(table() if callable(table) else table)
    else:
        print(json.dumps(data, indent=2, allow_nan=False))


class Progress:
    """Bounded window of observations. Live rates credit completed work only."""
    def __init__(self, args):
        self.enabled = getattr(args, "progress", None)
        if self.enabled is None:
            self.enabled = sys.stderr.isatty()
        self.period = getattr(args, "progress_interval", 5)
        require(math.isfinite(self.period) and self.period >= .1, "invalid progress interval")
        self.limit = args.max_lag_ms
        self.clients = getattr(args, "clients", None) or getattr(args, "concurrency", None)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.started = False

    def start(self, origin=None, seconds=None):
        self.stop.clear()
        self.origin = time.perf_counter() if origin is None else origin
        self.duration = seconds
        self.next = self.period
        self.count = self.inflight = self.tokens = self.errors = self.high = 0
        self.active = Counter()
        self.recent = deque(maxlen=4096)
        self.lags = deque(maxlen=4096)
        self.warned = False
        self.started = True
        self.worker = threading.Thread(target=self.poll, daemon=True)
        self.worker.start()

    def begin(self, sent, lag, lane):
        with self.lock:
            self.inflight += 1
            self.active[lane] += 1
            if sent >= self.origin:
                self.lags.append(lag)

    def end(self, status, first, tokens, lane):
        end = time.perf_counter()
        with self.lock:
            self.inflight -= 1
            self.active[lane] -= 1
            if not self.active[lane]:
                del self.active[lane]
            if end >= self.origin:
                self.count += 1
                if status == "ok":
                    self.tokens += tokens
                    self.recent.append(first)
                else:
                    self.errors += 1

    def poll(self):
        if self.stop.wait(max(0, self.origin-time.perf_counter())):
            return
        t, cpu, tokens, calls = self.origin, time.process_time(), 0, 0
        while not self.stop.wait(min(1, self.period)):
            now, usage = time.perf_counter(), time.process_time()
            elapsed = now-self.origin
            with self.lock:
                lag = sorted(self.lags)
                ttft = sorted(self.recent)
                clients = len(self.active)
                active, count, total, bad = self.inflight, self.count, self.tokens, self.errors
                self.lags.clear()
                self.recent.clear()
            p95 = lag[math.ceil(.95*len(lag))-1] if lag else 0
            cores = (usage-cpu)/max(.001, now-t)
            self.high = self.high+1 if cores >= .85 and p95 > max(1, self.limit * .25) else 0
            if not self.warned and (self.high >= 2 or p95 > self.limit):
                self.warned = True
                print(f"! Dispatch pressure (p95 {p95:.1f} ms, client CPU {cores:.2f} cores). "
                      "Check driver capacity and connection limits.", file=sys.stderr, flush=True)
            if self.enabled and elapsed >= self.next:
                first = number(ttft[math.ceil(.9*len(ttft))-1] if ttft else None)
                print(f"{elapsed:7.1f}s  clients {clients}/{self.clients}  in flight {active}  completed {count}  "
                      f"{(count-calls)/(now-t):.1f} req/s  {(total-tokens)/(now-t):.1f} tok/s  "
                      f"TTFT p90 {first} ms  lag p95 {p95:.1f} ms  errors {bad}", file=sys.stderr, flush=True)
                self.next = elapsed+self.period
            t, cpu, tokens, calls = now, usage, total, count

    def finish(self):
        if self.started:
            self.stop.set()
            self.worker.join()
            self.started = False


def begin(client, sent, due, lane):
    progress = getattr(client, "progress", None)
    if progress and progress.started:
        progress.begin(sent, (sent-due)*1000, lane)


def end(client, status, first, budget, lane):
    progress = getattr(client, "progress", None)
    if progress and progress.started:
        progress.end(status, first, budget, lane)
