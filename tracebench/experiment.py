"""Local result identity, atomic writes and content-checked sweep checkpoints."""
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .workload import ROOT, require

FIELDS = ("label", "engine", "engine_version", "revision", "hardware", "scheduler")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def runner_id():
    h = hashlib.sha256()
    # Hash the root commands and the entire package. Keep the paths independent
    # of the checkout location, including the separator on Windows.
    sources = [p for p in ROOT.glob("*.py") if not p.name.startswith("test_")]
    sources.extend((ROOT / "tracebench").rglob("*.py"))
    for p in sorted(sources, key=lambda f: f.relative_to(ROOT).as_posix()):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def metadata(args):
    values = {key: getattr(args, key) for key in FIELDS if getattr(args, key, None) is not None}
    require(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.,+=()-]{0,95}", x) for x in values.values()),
            "metadata accepts 1–96 simple characters per label. Omit secrets and paths")
    key = os.environ.get("TRACEBENCH_API_KEY")
    require(not any((key and key in value) or value.lower().startswith(("bearer ", "sk-", "ghp_"))
                    for value in values.values()), "metadata must not include credentials")
    return dict(values, runner_sha256=runner_id(),
                inventory_sha256=digest((ROOT / "SHA256SUMS").read_bytes()),
                started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                preset=getattr(args, "preset", None))


@contextlib.contextmanager
def output(path):
    """A killed run never occupies its destination with an incomplete score."""
    if path.exists() or path.is_symlink():
        raise FileExistsError
    f = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                    prefix=".tracebench-", suffix=".part", delete=False)
    try:
        with f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.link(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def write(path, doc):
    with output(path) as f:
        json.dump(doc, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def spec_id(args):
    # Keep private routing information out of artifacts, including the journal.
    ignore = {"out", "resume", "progress", "progress_interval", "format", "checkpoint",
              "metadata", "dry_run", "json", "auth_token"}
    public = {k: v for k, v in vars(args).items() if k not in ignore}
    for k, v in public.items():
        if isinstance(v, Path):
            public[k] = digest(v.read_bytes())
    public["runner"] = runner_id()
    public["inventory"] = digest((ROOT / "SHA256SUMS").read_bytes())
    return digest(json.dumps(public, sort_keys=True, allow_nan=False).encode())


class Journal:
    """Trust only complete, byte-identical legs of this exact experiment."""
    def __init__(self, args, paths):
        self.file = args.out.with_name(args.out.name + ".resume")
        self.keys = {p: str(i) for i, p in enumerate(paths)}
        require(len(self.keys) == len(paths), "checkpoint output names collide")
        signature = spec_id(args)
        self.saved = {}
        if self.file.exists() or self.file.is_symlink():
            require(args.resume and self.file.is_file() and not self.file.is_symlink(),
                    "checkpoint exists. Use --resume with the original settings or choose a fresh --out")
            data = json.loads(self.file.read_bytes())
            require(data["version"] == 1 and data["spec"] == signature, "checkpoint settings or runner changed")
            self.saved = data["files"]
            require(isinstance(self.saved, dict) and set(self.saved) <= set(self.keys.values()),
                    "checkpoint inventory mismatch")
        self.signature = signature
        for p, key in self.keys.items():
            if key in self.saved or p.exists() or p.is_symlink():
                require(p.is_file() and not p.is_symlink() and key in self.saved
                        and digest(p.read_bytes()) == self.saved[key],
                        "checkpoint mismatch or untracked output. Preserve it and use a fresh --out")
        if not self.file.exists():
            write(self.file, self.doc())

    def doc(self):
        return dict(version=1, spec=self.signature, files=self.saved)

    def reuse(self, path):
        if not path.exists():
            return False
        require(not path.is_symlink() and digest(path.read_bytes()) == self.saved.get(self.keys[path]),
                "checkpoint result changed during resume")
        print(f"Reusing verified leg {self.keys[path]}", file=sys.stderr)
        return True

    def record(self, path):
        self.saved[self.keys[path]] = digest(path.read_bytes())
        with tempfile.NamedTemporaryFile(dir=self.file.parent, delete=False) as tmp:
            tmp.write(json.dumps(self.doc(), sort_keys=True).encode())
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, self.file)


def trial_paths(path, count):
    return [path.with_name(f"{path.stem}.trial-{n+1:03d}.json") for n in range(count)]


def checkpoint(args):
    levels = []
    if args.sweep is not None:
        from .demand import sweep_levels
        field, points = sweep_levels(args)
        levels = [args.out.with_name(f"{args.out.stem}.{field}-{n}.json") for n in points]
    require(1 <= args.trials <= 100, "invalid trial count. Use 1 to 100")
    paths = [args.out, *levels]
    if args.trials > 1:
        for path in levels or [args.out]:
            paths.extend(trial_paths(path, args.trials))
    return Journal(args, paths)


def run_leaf(args, invoke):
    journal = getattr(args, "checkpoint", None)
    if journal is None or not journal.reuse(args.out):
        args.metadata = metadata(args)
        with contextlib.redirect_stdout(io.StringIO()):
            invoke(args)
        if journal is not None:
            journal.record(args.out)
    return args.out.read_bytes()
