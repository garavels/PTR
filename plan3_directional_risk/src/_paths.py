"""Canonical paths for the plan3_directional_risk package.

Every script in this package — whether at the package root or in a nested
chapter directory — imports CACHE_DIR / RESULTS_DIR / FIGURES_DIR from
here. This decouples paths from each script's own location, so files can
be reorganised without breaking cache reads or figure outputs.
"""
from pathlib import Path

PLAN3_ROOT: Path = Path(__file__).resolve().parents[1]
REPO_ROOT: Path = PLAN3_ROOT.parent
CACHE_DIR: Path = PLAN3_ROOT / "cache"
RESULTS_DIR: Path = PLAN3_ROOT / "results"
FIGURES_DIR: Path = PLAN3_ROOT / "figures"
