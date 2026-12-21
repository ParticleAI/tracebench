"""Opt-in Prometheus snapshots. Labels stay in memory only for reset detection."""
import math
import re
import threading
import time
from collections import defaultdict

from .transport import fetch, parse_endpoint
from .workload import require

# Only emit stable numeric names. Preemptions and sampled eviction events have
# different units from evicted tokens and must never be added to them.
COUNTERS = {
    "vllm:prefix_cache_hits_total": "cache_hits",
    "vllm:prefix_cache_queries_total": "cache_queries",
    "vllm:num_preemptions_total": "preemptions",
    "vllm:kv_block_idle_before_evict_seconds_count": "sampled_evictions",
    "vllm:kv_block_idle_before_evict_seconds_sum": "sampled_idle_seconds",
    "vllm:kv_cache_evictions_total": "evictions",
    "sglang:cached_tokens_total": "cache_hits",
    "sglang:prompt_tokens_total": "cache_queries",
    "sglang:evicted_tokens_total": "evicted_tokens",
    "sglang:kv_cache_evictions_total": "evictions",
    "sglang:num_retracted_requests_total": "retractions",
}
GAUGES = {
    "vllm:kv_cache_usage_perc": "kv_fraction",
    "vllm:num_requests_waiting": "queue",
    "vllm:num_requests_running": "running",
    "sglang:token_usage": "kv_fraction",
    "sglang:full_token_usage": "full_kv_fraction",
    "sglang:num_queue_reqs": "queue",
    "sglang:num_running_reqs": "running",
    "sglang:cache_hit_rate": "reported_hit_fraction",
}
LINE = re.compile(r'^([a-zA-Z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+.*)?$')
RANKS = ("tp_rank", "tensor_parallel_rank")
LABEL = re.compile(r'\s*([a-zA-Z_]\w*)\s*=\s*"((?:[^"\\]|\\.)*)"\s*(?:,|$)')


def parse_labels(text):
    """Read quoted fields once, including escaped quotes and embedded commas."""
    parsed = {}
    text = (text or "").strip()
    offset = 0
    while offset < len(text):
        match = LABEL.match(text, offset)
        require(match is not None, "invalid metrics labels")
        name, value = match.groups()
        require(name not in parsed, "duplicate metrics label")
        parsed[name] = value
        offset = match.end()
    ranks = {parsed.pop(k) for k in RANKS if k in parsed}
    require(len(ranks) <= 1 and all(rank.isdecimal() for rank in ranks),
            "invalid or conflicting rank labels")
    return int(next(iter(ranks), "0")), tuple(sorted(parsed.items()))


def parse(raw):
    engines = set()
    gauges, counters = defaultdict(list), defaultdict(dict)
    canonical = set()
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith(("sglang:", "vllm:")):
            continue
        match = LINE.match(line)
        if not match:
            continue
        key, labels, value = match.groups()
        alias = key == "sglang:num_retracted_reqs_total"
        if alias:
            key = "sglang:num_retracted_requests_total"
        if key not in GAUGES and key not in COUNTERS:
            continue
        rank, identity = parse_labels(labels)
        if rank != 0:
            continue
        x = float(value)
        if not math.isfinite(x) or x < 0:
            continue
        engines.add(key.split(":")[0])
        if key in GAUGES:
            gauges[GAUGES[key]].append(x)
        else:
            if COUNTERS[key] == "retractions":
                if alias and identity in canonical:
                    continue
                if not alias:
                    canonical.add(identity)
            counters[COUNTERS[key]][identity] = x
    require(len(engines) == 1, "expected one recognized metrics source")
    values = {k: sum(v) if k in ("queue", "running") else sum(v) / len(v)
              for k, v in gauges.items()}
    return engines.pop(), values, dict(counters)


def lazy_addition(engine, key, before, after, added, previous):
    """Only known SGLang source counters can be born with a nonzero value."""
    if engine != "sglang":
        return False
    if key == "evicted_tokens":
        return all(after[label] == 0 for label in added)
    if key != "cache_hits":
        return False

    def worker(identity):
        return tuple((k, v) for k, v in identity if k not in ("cache_source", "is_streaming"))

    # SGLang registers each source on the first positive hit. Prompt counts
    # may already identify a worker with no hits and include is_streaming.
    known = {worker(label) for label in before}
    known.update(worker(label) for label in previous.get("cache_queries", {}))
    for label in added:
        if dict(label).get("cache_source") not in ("device", "host", "storage", "total"):
            return False
        if (before or any(known)) and worker(label) not in known:
            return False
    return True


def summarize(samples, failures):
    """Reject resets and lost series. Report inferred zero baselines explicitly."""
    counters, gauges = {}, {}
    reasons, lazy = {}, set()
    for key in set().union(*(s[2] for s in samples)):
        values = [s[2][key] for s in samples if key in s[2]]
        gauges[key] = dict(samples=len(values), mean=sum(values) / len(values), peak=max(values))
    for key in set().union(*(s[3] for s in samples)):
        series = [sample[3].get(key, {}) for sample in samples]
        if len(series) < 2:
            reasons[key] = "insufficient_samples"
            continue
        for i, (before, after) in enumerate(zip(series, series[1:])):
            added = after.keys() - before.keys()
            if before.keys() - after.keys():
                reasons[key] = "series_changed"
                break
            if added:
                if not lazy_addition(samples[0][1], key, before, after, added, samples[i][3]):
                    reasons[key] = "series_changed"
                    break
                lazy.add(key)
            if any(before[k] > after[k] for k in before):
                reasons[key] = "counter_reset"
                break
        else:
            counters[key] = sum(v - series[0].get(k, 0) for k, v in series[-1].items())
    ratio = None
    if counters.get("cache_queries", 0) > 0 and "cache_hits" in counters:
        value = counters["cache_hits"] / counters["cache_queries"]
        if 0 <= value <= 1:
            ratio = value
    series = []
    for index, (at, _, values, snapshot) in enumerate(samples):
        point = dict(seconds=at, **values)
        if index:
            previous = samples[index - 1][3]
            point["counter_deltas"] = {
                k: sum(v - previous.get(k, {}).get(label, 0) for label, v in snapshot.get(k, {}).items())
                for k in counters
            }
        series.append(point)
    return dict(engine=samples[0][1] if samples else None, samples=len(samples),
                scrape_failures=failures, available=len(samples) >= 2,
                complete=len(samples) >= 2 and not failures and not reasons,
                counter_deltas=counters, invalid_counters=sorted(reasons),
                invalid_counter_reasons=reasons, zero_initialized_counters=sorted(lazy - reasons.keys()),
                cache_hit_fraction=ratio, gauges=gauges,
                series=series)


class Monitor:
    def __init__(self, url, interval):
        parse_endpoint(url, "/metrics")
        require(.1 <= interval <= 60, "invalid metrics interval")
        self.url, self.interval = url, interval
        self.samples = []
        self.failures = 0
        self.done = threading.Event()

    def sample(self):
        stamp = time.perf_counter()
        try:
            engine, values, counters = parse(fetch(self.url, "/metrics", timeout=2))
            require(not self.samples or engine == self.samples[0][1], "metrics source changed")
            self.samples.append((round(stamp - self.origin, 5), engine, values, counters))
        except (ValueError, OSError, OverflowError):
            self.failures += 1

    def poll(self, timed):
        if timed:
            if self.done.wait(max(0, self.origin - time.perf_counter())):
                return
            self.sample()
        while not self.done.is_set():
            left = self.stop - time.perf_counter()
            if left <= 0:
                self.sample()
                return
            if self.done.wait(min(left, self.interval)):
                if timed and time.perf_counter() >= self.stop:
                    self.sample()
                return
            self.sample()
            if self.samples and self.samples[-1][0] >= self.stop - self.origin:
                return

    def start(self, origin=None, seconds=None):
        self.origin = time.perf_counter() if origin is None else origin
        self.stop = self.origin + seconds if seconds is not None else math.inf
        self.samples.clear()
        self.failures = 0
        self.done.clear()
        if seconds is None:
            self.sample()
        self.thread = threading.Thread(target=self.poll, args=(seconds is not None,), daemon=True)
        self.thread.start()

    def finish(self):
        self.done.set()
        self.thread.join()
        if self.stop == math.inf:
            self.sample()
        return summarize(self.samples, self.failures)


class ClientMonitor:
    """Approximate process CPU consumption in core-equivalents during measurement."""
    def __init__(self, origin, seconds):
        self.stop = threading.Event()
        self.origin = time.perf_counter() if origin is None else origin
        self.until = self.origin + seconds if seconds is not None else math.inf
        self.samples = []
        self.wall = self.cpu = None
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def run(self):
        if self.stop.wait(max(0, self.origin - time.perf_counter())):
            return
        self.wall, self.cpu = time.perf_counter(), time.process_time()
        start, clock = self.wall, self.cpu
        while time.perf_counter() < self.until:
            done = self.stop.wait(min(1, max(0, self.until - start)))
            t, usage = time.perf_counter(), time.process_time()
            if t-start >= .1:
                self.samples.append([round(max(0, t-self.origin), 4), round((usage-clock)/(t-start), 5)])
            start, clock = t, usage
            if done:
                break
        self.elapsed = start - self.wall
        self.used = clock - self.cpu

    def finish(self):
        self.stop.set()
        self.worker.join()
        if getattr(self,"elapsed",0) < .1:
            return None
        return round(self.used / self.elapsed, 5)


def start(client, origin=None, seconds=None):
    client._cpu_monitor = ClientMonitor(origin, seconds)
    if getattr(client, "progress", None):
        client.progress.start(origin, seconds)
    if getattr(client, "gpu", None):
        client.gpu.start(origin, seconds)
    monitor = getattr(client, "monitor", None)
    if monitor is not None:
        monitor.start(origin, seconds)


def finish(client):
    if getattr(client, "progress", None):
        client.progress.finish()
    client.cpu_cores = client._cpu_monitor.finish()
    client.cpu_history = client._cpu_monitor.samples
    if getattr(client, "gpu", None):
        client.gpu_stats = client.gpu.finish()
    monitor = getattr(client, "monitor", None)
    if monitor is not None:
        client.telemetry = monitor.finish()
