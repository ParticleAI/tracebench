"""Regenerate edition manifests using the bundled corpus."""
from tracebench.editions import LIMITS, build, catalog, describe, locality, project, select

__all__ = ["LIMITS", "build", "catalog", "describe", "locality", "project", "select"]


if __name__ == "__main__":
    build()
