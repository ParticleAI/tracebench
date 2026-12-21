"""Draft acceptance calibration using only verification-count histograms."""
import hashlib
import json
import math
import os

from fractions import Fraction

from .transport import fetch
from .workload import require


def verified_counts(values):
    """Return usable per-request evidence, never a zero-step observation."""
    if values is None or values == []:
        return None
    require(isinstance(values, list) and 1 <= len(values) <= 129 and
            all(type(n) is int and n >= 0 for n in values), "invalid draft histogram")
    return values if any(values) else None


def receipt(message):
    """Distinguish an explicit zero-step receipt from a missing extension."""
    require(isinstance(message, dict), "invalid verification record")
    ext = message.get("sglext") or {}
    usage = message.get("usage") or {}
    require(isinstance(ext, dict) and isinstance(usage, dict), "invalid verification record")
    locations = [where["spec_tokens_details"] for where in (ext, usage)
                 if where.get("spec_tokens_details") is not None]
    if "spec_correct_drafts_histogram" in message:
        locations.append(message)
    if not locations:
        return False, None
    require(len(locations) == 1, "duplicate verification record")
    details = locations[0]
    if isinstance(details, list):
        require(len(details) == 1, "expected one completion")
        details = details[0]
    require(isinstance(details, dict), "invalid speculative details")
    values = details.get("spec_correct_drafts_histogram")
    if values is None:
        return False, None
    counts = verified_counts(values)
    total = details.get("spec_verify_ct", sum(values))
    require(type(total) is int and total == sum(values), "inconsistent verification count")
    return True, counts


def histogram(message):
    """Bin k counts verification steps accepting exactly k draft tokens."""
    return receipt(message)[1]


def combine(records, depth):
    require(type(depth) is int and 1 <= depth <= 128, "invalid draft depth")
    bins = [0] * (depth + 1)
    count = 0
    for hist in records:
        require(verified_counts(hist) and len(hist) <= depth + 1, "missing histogram or incompatible depth")
        for i, value in enumerate(hist):
            require(type(value) is int and value >= 0, "invalid draft count")
            bins[i] += value
        count += 1
    steps = sum(bins)
    require(steps > 0, "no verification steps")
    survival = [sum(bins[i:]) / steps for i in range(1, depth + 1)]
    return dict(depth=depth, requests=count, steps=steps, histogram=bins,
                survival=survival, mean_tokens_per_step=1 + sum(survival))


def target(profile):
    require(profile.get("schema") == 1, "unsupported calibration profile")
    data = profile["target"]
    result = combine([data["histogram"]], data["depth"])
    require(type(data["requests"]) is int and 0 < data["requests"] <= result["steps"],
            "invalid calibration sample size")
    result["requests"] = data["requests"]
    require(data == result, "calibration target does not match its histogram")
    return result


RECEIPT_VERSION = 1
FINAL_SOURCES = ("terminal_choice", "usage_trailer", "final_details")


def possible_output(hist, budget):
    """Every committed verification emits at least one token. Some tokens
    can come from outside speculation, so no minimum coverage is inferred.
    """
    return type(budget) is int and budget > 0 and 0 < sum(hist) <= budget


def evidence(row, config):
    hist = verified_counts(row.get("spec_hist"))
    if not hist:
        return None, "missing"
    if len(hist) > config["profile"]["target"]["depth"] + 1:
        return None, "depth"
    if config.get("receipt_version") == RECEIPT_VERSION:
        if row.get("spec_source") not in FINAL_SOURCES:
            return None, "unconfirmed"
        if not possible_output(hist, row.get("output_budget")):
            return None, "impossible"
    elif "output_budget" in row and not possible_output(hist, row["output_budget"]):
        return None, "impossible"
    return hist, None


def score(rows, config):
    ref = target(config["profile"])
    limit = config["max_tv"]
    require(type(limit) in (float, int) and math.isfinite(limit) and 0 <= limit <= 1,
            "invalid calibration tolerance")
    sample = [r for r in rows if r["status"] == "ok"]
    histograms, reasons = [], {}
    for r in sample:
        counts, problem = evidence(r, config)
        if problem:
            reasons[problem] = reasons.get(problem, 0) + 1
        else:
            histograms.append(counts)
    result = dict(expected_requests=len(sample), observed_requests=len(histograms),
                  excluded=reasons, eligible=False, total_variation=None, observed=None)
    if not histograms:
        return result
    observed = combine(histograms, ref["depth"])
    numerator = sum(abs(a * observed["steps"] - b * ref["steps"])
                    for a, b in zip(ref["histogram"], observed["histogram"], strict=True))
    tv = Fraction(numerator, 2 * ref["steps"] * observed["steps"])
    result.update(observed=observed, total_variation=float(tv),
                  eligible=len(histograms) == len(sample) and tv <= Fraction(str(limit)))
    return result


def coding_examples():
    """Public reproducibility probes, separate from the measured workload."""
    tasks = [
        "Implement a bounded LRU cache and test updates to an existing key.",
        "Fix a race between shutdown and a worker taking the last queue item.",
        "Write a streaming parser for newline-delimited JSON that handles split UTF-8.",
        "Design tests for a retry loop with exponential backoff and cancellation.",
        "Implement a stable topological sort with explicit cycle detection.",
        "Refactor a file scanner to avoid following symlinks and test nested directories.",
    ]
    for language in ("Python", "Go", "Rust"):
        for task in tasks:
            yield [{"role": "user", "content": f"Use {language}. {task} Include code and edge cases."}]


def collect(args):
    if args.records:
        with args.records.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield histogram(json.loads(line))
        return
    token = os.environ.get("TRACEBENCH_API_KEY") if args.auth else None
    require(args.model and (not args.auth or token), "missing calibration model or credentials")
    for messages in coding_examples():
        body = json.dumps(dict(model=args.model, messages=messages, return_spec_tokens_details=True,
                               max_tokens=512, temperature=0, stream=False)).encode()
        response = fetch(args.endpoint, "/chat/completions", body=body, token=token, timeout=120,
                         host=getattr(args, "host", None))
        yield histogram(json.loads(response))


def calibrate(args):
    require(1 <= args.depth <= 128, "invalid draft depth")
    require(not args.out.exists(), "output exists")
    values = combine(collect(args), args.depth)
    data = dict(schema=1, source="records" if args.records else "coding_probes", target=values)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(values, indent=2))
    return 0


def controls(config, identity, seed):
    """Only enable the per-request simulator on endpoints supporting this extension."""
    if config["mode"] != "simulate":
        return {}
    return dict(custom_params=dict(sim_acc_rates=config["profile"]["target"]["survival"],
                                  sim_acc_seed=seed,
                                  sim_acc_occurrence=hashlib.sha256(identity.encode()).hexdigest()))
