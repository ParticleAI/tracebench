"""Offline converter for pinned, already public WEKA releases. No download or network."""
import argparse
import json
from pathlib import Path

from tracebench.compile_reference import compact, compile_pack, convert, signature
from tracebench.workload import ROOT

__all__ = ["compact", "compile_pack", "convert", "signature"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sources = json.loads((ROOT / "sessions" / "sources.json").read_bytes())
    compile_pack(sources, args.folder, args.output)
