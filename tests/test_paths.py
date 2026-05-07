"""Tests for path resolution from various depths in the package tree.

The reorg replaced a brittle ``Path(__file__).parent.parent`` pattern with
a single ``src/_paths.py`` module that every script imports. These tests
prove that scripts at depth 2 (appA/appB) and depth 3 (ch4/sX) all resolve
to the same canonical CACHE_DIR / FIGURES_DIR / REPO_ROOT.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest


# Pick one entry-point per known depth; pull its module-level constants and
# verify they match the canonical _paths values.
DEPTH_3_REPRESENTATIVES = [
    "ch4_experiments.s3_coda_main_comparison.coda_full_eval",
    "ch4_experiments.s7_robustness.coda_robustness",
    "ch4_experiments.s5_heffernan_tawn.coda_ht",
]

DEPTH_2_REPRESENTATIVES = [
    "appA_openood.openood_eval_full",
    "appA_openood.openood_polarity_transfer",
]


@pytest.mark.parametrize("dotted", DEPTH_3_REPRESENTATIVES + DEPTH_2_REPRESENTATIVES)
def test_out_dir_points_to_figures(dotted: str) -> None:
    """OUT_DIR in every entry-point that defines one resolves to figures/."""
    from plan3_directional_risk.src import _paths

    mod = importlib.import_module(f"plan3_directional_risk.{dotted}")
    if not hasattr(mod, "OUT_DIR"):
        pytest.skip(f"{dotted} does not define OUT_DIR")
    assert mod.OUT_DIR == _paths.FIGURES_DIR, (
        f"{dotted}.OUT_DIR ({mod.OUT_DIR}) != FIGURES_DIR ({_paths.FIGURES_DIR})"
    )


@pytest.mark.parametrize("dotted", DEPTH_3_REPRESENTATIVES)
def test_cache_dir_consistent_at_depth_3(dotted: str) -> None:
    from plan3_directional_risk.src import _paths

    mod = importlib.import_module(f"plan3_directional_risk.{dotted}")
    if not hasattr(mod, "CACHE_DIR"):
        pytest.skip(f"{dotted} does not define CACHE_DIR")
    assert mod.CACHE_DIR == _paths.CACHE_DIR


@pytest.mark.parametrize("dotted", DEPTH_2_REPRESENTATIVES)
def test_cache_dir_consistent_at_depth_2(dotted: str) -> None:
    from plan3_directional_risk.src import _paths

    mod = importlib.import_module(f"plan3_directional_risk.{dotted}")
    if not hasattr(mod, "CACHE_DIR"):
        pytest.skip(f"{dotted} does not define CACHE_DIR")
    assert mod.CACHE_DIR == _paths.CACHE_DIR


def test_future_work_repo_root_correct() -> None:
    """generate_corrupted_nuscenes.py builds paths off REPO_ROOT — must
    point at the actual repo, not at plan3_directional_risk/."""
    from plan3_directional_risk.future_work import generate_corrupted_nuscenes as gcn
    from plan3_directional_risk.src import _paths

    assert gcn.REPO_ROOT == _paths.REPO_ROOT
    # And the derived data paths point inside the repo, not inside the package
    assert gcn.NUSCENES_ROOT == _paths.REPO_ROOT / "data" / "nuscenes"
