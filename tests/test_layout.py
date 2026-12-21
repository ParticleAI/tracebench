"""Ensure the standalone checkout works without installation or a special working directory."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import verify
from tracebench import experiment
from tracebench.workload import ROOT


# Start each import cold. A preceding test must not be able to preload a missing dependency.
IMPORT_ONE = """
from importlib import import_module
from pathlib import Path
import sys

root, name = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
parts = name.with_suffix('').parts
if parts[-1] == '__init__':
    parts = parts[:-1]
module = import_module('.'.join(parts))
if Path(module.__file__).resolve() != (root / name).resolve():
    raise ImportError(f"Loaded {module.__file__} instead of {root / name}")
"""


class LayoutTests(unittest.TestCase):
    def test_isolated_imports(self):
        optional = {"plots.py": "matplotlib"}
        with tempfile.TemporaryDirectory() as outside:
            for name in sorted(verify.inventory()):
                if not name.endswith(".py"):
                    continue
                with self.subTest(module=name):
                    dep = optional.get(Path(name).name)
                    if dep and importlib.util.find_spec(dep) is None:
                        self.skipTest(f"optional study dependency {dep}")
                    # -I ignores PYTHONPATH and excludes the user's site packages.
                    # Use -S for the dependency-free part of the release.
                    flags = [] if dep else ["-S"]
                    result = subprocess.run(
                        [sys.executable, "-I", *flags, "-c", IMPORT_ONE, str(ROOT), name],
                        cwd=outside, capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_from_another_directory(self):
        with tempfile.TemporaryDirectory() as outside:
            def call(*args):
                result = subprocess.run(
                    [sys.executable, "-S", str(ROOT / "benchmark.py"), *args],
                    cwd=outside, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout
            smoke = json.loads(call("smoke", "--edition", "256k", "--window", "24", "--full"))
            self.assertEqual(smoke["payloads"], 38)
            call("dashboard", "--edition", "256k", "--out", "preview.html")
            self.assertIn("TraceBench", (Path(outside) / "preview.html").read_text(encoding="utf-8"))

    def test_runner_identity_tracks_the_package(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment, "ROOT", Path(tmp)):
            module = Path(tmp) / "tracebench" / "workload.py"
            module.parent.mkdir()
            module.write_text("version = 1")
            original = experiment.runner_id()
            module.write_text("version = 2")
            self.assertNotEqual(original, experiment.runner_id())
            module.write_text("version = 1")
            tests = Path(tmp) / "tests"
            tests.mkdir()
            (tests / "test_workload.py").write_text("pass")
            self.assertEqual(original, experiment.runner_id())
