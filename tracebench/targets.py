"""Reference coding-category mean acceptance lengths, independent of local calibration."""
import json
import math
from decimal import Decimal
from pathlib import Path

from .workload import ROOT, require


def catalog():
    return json.loads((ROOT / "acceptance.json").read_bytes())


def lookup(key):
    name, mode, depth = key.split("/")
    index = catalog()
    require(name in index["targets"], "unknown acceptance curve")
    curve = index["targets"][name]
    require(depth in curve["modes"].get(mode, {}), "unknown thinking mode or depth")
    return dict(key=key, depth=int(depth), mean=curve["modes"][mode][depth],
                revision=index["revision"], source=curve["run"], provenance=curve["provenance"],
                curve_file=f"https://github.com/{index['repository']}/blob/{index['revision']}/"
                           f"{index['path']}/{curve['source_file']}")


def controls(target):
    value = target["mean"]
    return {"vllm": dict(num_speculative_tokens=target["depth"], rejection_sample_method="synthetic",
                         synthetic_acceptance_length=value),
            "sglang": dict(SGLANG_SIMULATE_ACC_LEN=str(value), SGLANG_SIMULATE_ACC_METHOD="match-expected",
                           SGLANG_SIMULATE_ACC_TOKEN_MODE="real-draft-token"),
            "trtllm": dict(TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=str(Decimal(str(value))-1)),
            "atom": ["--spec-decode-acceptance-length", str(value)]}


def add(commands):
    cmd = commands.add_parser("targets", help="list reference coding acceptance values and engine settings")
    cmd.add_argument("key", nargs="?", help="curve/on-or-off/depth")
    cmd.add_argument("--verification-steps", type=int)
    cmd.add_argument("--accepted-drafts", type=int)
    cmd.add_argument("--tolerance", type=float, default=.05)


def run(args):
    steps, accepted = args.verification_steps, args.accepted_drafts
    if not args.key:
        require(steps is None and accepted is None, "specify a curve")
        for name, source in catalog()["targets"].items():
            for mode, points in source["modes"].items():
                for depth, value in points.items():
                    print(f"{name}/{mode}/{depth}  {value:.3f}")
        return 0
    target = lookup(args.key)
    target["server_controls"] = controls(target)
    if steps is not None or accepted is not None:
        require(steps is not None and accepted is not None and steps > 0 and
                0 <= accepted <= target["depth"] * steps and 0 <= args.tolerance < math.inf,
                "invalid acceptance counters")
        observed = 1 + Decimal(accepted) / steps
        target.update(steps=steps, accepted_drafts=accepted, observed=float(observed),
                      matches=abs(observed - Decimal(str(target["mean"]))) <= Decimal(str(args.tolerance)))
    print(json.dumps(target, indent=2))
    return int(not target.get("matches", True))
