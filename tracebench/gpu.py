"""Read-only GPU measurements. Only aggregates and relative times leave the sampler."""
import math
import subprocess
import threading
import time

from .workload import require


def read(indices):
    cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
           "--format=csv,noheader,nounits"]
    if indices:
        cmd.append("--id=" + ",".join(str(i) for i in indices))
    out = subprocess.run(cmd, capture_output=True, timeout=3, check=True, text=True).stdout
    rows = [[float(x.strip()) for x in line.split(",")] for line in out.splitlines() if line.strip()]
    require(rows and all(len(v) == 4 and all(math.isfinite(x) and x >= 0 for x in v)
                         and v[0] <= 100 and v[1] <= v[2] for v in rows), "GPU counters unavailable")
    require(not indices or len(rows) == len(indices), "GPU count mismatch")
    return dict(devices=len(rows), utilization_pct=sum(x[0] for x in rows)/len(rows),
                vram_mib=sum(x[1] for x in rows), capacity_mib=sum(x[2] for x in rows),
                watts=sum(x[3] for x in rows))


class Sampler:
    def __init__(self, indices, interval):
        require(.1 <= interval <= 60, "invalid GPU interval")
        self.indices, self.interval = indices, interval
        self.done = threading.Event()

    def start(self, origin=None, seconds=None):
        self.origin = time.perf_counter() if origin is None else origin
        self.stop = self.origin + seconds if seconds is not None else math.inf
        self.samples = []
        self.failures = 0
        self.done.clear()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    def poll(self):
        if self.done.wait(max(0, self.origin-time.perf_counter())):
            return
        while True:
            try:
                at = time.perf_counter()
                snapshot = read(self.indices)
                self.samples.append(dict(seconds=at-self.origin, **snapshot))
            except (OSError, ValueError, subprocess.SubprocessError):
                self.failures += 1
            if self.done.is_set() or time.perf_counter() >= self.stop:
                break
            self.done.wait(min(self.interval, max(0, self.stop - time.perf_counter())))

    def finish(self):
        self.done.set()
        self.thread.join()
        samples = self.samples
        consistent = len({v["devices"] for v in samples}) == 1
        ok = len(samples) >= 2 and consistent and not self.failures
        joules = sum((x["watts"]+y["watts"]) / 2 * (y["seconds"]-x["seconds"])
                     for x, y in zip(samples, samples[1:]))
        return dict(complete=ok, series=samples, failures=self.failures,
                    devices=samples[0]["devices"] if consistent else None,
                    sampled_joules=joules if ok else None,
                    peak_vram_mib=max((x["vram_mib"] for x in samples), default=None))


def accounting(summary, seconds, price, devices):
    """Total device cost and cost bounds per million delivered output tokens."""
    require(math.isfinite(price) and price >= 0 and type(devices) is int and devices > 0,
            "invalid hourly price or device count")
    cost = price * devices * seconds / 3600
    lo = summary.get("interval_output_tokens_lower", summary.get("successful_output_tokens"))
    hi = summary.get("interval_output_tokens_upper", summary.get("successful_output_tokens"))
    exact = lo == hi and bool(lo) and summary["valid"]
    return dict(devices=devices, usd_per_gpu_hour=price, interval_s=seconds, total_usd=cost,
                usd_per_output_token=cost/lo if exact else None,
                usd_per_million_output_tokens=cost*1e6/lo if exact else None,
                lower_per_million=cost*1e6/hi if hi and summary["valid"] else None,
                upper_per_million=cost*1e6/lo if lo and summary["valid"] else None)


def configure(args, client):
    if getattr(args, "gpu", None):
        indices = [] if args.gpu == "all" else [int(i) for i in args.gpu.split(",")]
        require(len(indices) == len(set(indices)) and all(i >= 0 for i in indices), "invalid GPU indices")
        client.gpu = Sampler(indices, args.metrics_interval)
    if getattr(args, "gpu_hour_usd", None) is not None:
        require(args.gpu_count is not None and args.gpu_count > 0 and
                math.isfinite(args.gpu_hour_usd) and args.gpu_hour_usd >= 0, "invalid GPU price or count")
        client.price = (args.gpu_hour_usd, args.gpu_count)
    else:
        require(getattr(args, "gpu_count", None) is None or args.gpu_count > 0, "invalid GPU count")


def attach(client, result, run):
    if getattr(client, "gpu_stats", None):
        run["gpu"] = client.gpu_stats
    if getattr(client, "price", None):
        summary = run["summary"]
        seconds = result["duration_s"] if result.get("mode") == "profile" else summary["elapsed_s"]
        price, count = client.price
        if "cases" in summary:
            return
        if result.get("mode") == "parallel":
            total = sum(t["output_budget"] for t in run["turns"] if t["status"] == "ok")
            summary = dict(summary, successful_output_tokens=total)
        run["cost"] = accounting(summary, seconds, price, count)
        if run.get("gpu", {}).get("devices") not in (None, count):
            run["cost"]["device_count_discrepancy"] = True
