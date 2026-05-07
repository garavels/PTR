"""Shared fixtures for the plan3_directional_risk reorganisation test suite."""
from __future__ import annotations

from pathlib import Path

import matplotlib

# Force non-interactive backend BEFORE any test imports a script that may
# call matplotlib.use(...) or thesis_style.apply(). Several entry-point
# scripts run figure-generation at module level; if a previous test set
# text.usetex=True via thesis_style, a later script can fail with a
# RuntimeError from matplotlib's texmanager. Pinning the backend and
# disabling LaTeX at session start keeps imports deterministic.
matplotlib.use("Agg")
matplotlib.rcParams["text.usetex"] = False

import pytest


@pytest.fixture(autouse=True)
def _reset_matplotlib_rcparams():
    """Snapshot rcParams before each test, restore after.

    Some scripts call ``thesis_style.apply()`` at module level, mutating
    process-wide rcParams. Without this fixture, test order would matter
    (a later import inheriting an earlier test's rcParams).
    """
    snapshot = dict(matplotlib.rcParams)
    try:
        yield
    finally:
        # Don't replace the dict (would lose validators); restore key-by-key.
        for key, value in snapshot.items():
            try:
                matplotlib.rcParams[key] = value
            except Exception:
                pass

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAN3_ROOT = REPO_ROOT / "plan3_directional_risk"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def plan3_root() -> Path:
    return PLAN3_ROOT


@pytest.fixture(scope="session")
def thesis_tex() -> Path:
    return REPO_ROOT / "thesis" / "thesis.tex"


@pytest.fixture(scope="session")
def presentation_tex() -> Path:
    return REPO_ROOT / "presentation" / "presentation.tex"


@pytest.fixture(scope="session")
def figures_dir() -> Path:
    return PLAN3_ROOT / "figures"


# ---------------------------------------------------------------------------
# Canonical inventories — single source of truth for the reorg
# ---------------------------------------------------------------------------

EXPECTED_DIRS = [
    "src",
    "ch4_experiments",
    "ch4_experiments/s1_proxy_scale_test",
    "ch4_experiments/s2_coda_overview",
    "ch4_experiments/s3_coda_main_comparison",
    "ch4_experiments/s4_per_factor_structure",
    "ch4_experiments/s5_heffernan_tawn",
    "ch4_experiments/s6_calibration",
    "ch4_experiments/s7_robustness",
    "appA_openood",
    "appB_aux_figures",
    "future_work",
    "figures",
    "cache",
    "results",
]

SHARED_MODULES = [
    "_paths",
    "coda_pipeline",
    "eval_utils",
    "baselines",
    "openood_data",
    "seed_registry",
    "results_registry",
    "thesis_style",
]

ENTRY_POINT_MODULES = [
    "ch4_experiments.s1_proxy_scale_test.scale_test",
    "ch4_experiments.s1_proxy_scale_test.factor_inspect",
    "ch4_experiments.s2_coda_overview.make_coda_dataset_overview",
    "ch4_experiments.s3_coda_main_comparison.coda_full_eval",
    "ch4_experiments.s3_coda_main_comparison.make_coda_roc",
    "ch4_experiments.s3_coda_main_comparison.make_coda_score_distributions",
    "ch4_experiments.s4_per_factor_structure.make_coda_factor_inspect",
    "ch4_experiments.s4_per_factor_structure.coda_factor_inspect",
    "ch4_experiments.s5_heffernan_tawn.coda_ht",
    "ch4_experiments.s6_calibration.coda_calibrated",
    "ch4_experiments.s7_robustness.coda_robustness",
    "ch4_experiments.s7_robustness.backbone_ablation",
    "ch4_experiments.s7_robustness.factor_stability",
    "ch4_experiments.s7_robustness.linear_probe",
    "ch4_experiments.s7_robustness.id_size_analysis",
    "appA_openood.openood_eval",
    "appA_openood.openood_eval_full",
    "appA_openood.openood_k_sweep",
    "appA_openood.openood_k_sweep_polarity",
    "appA_openood.openood_k_sweep_overlay",
    "appA_openood.openood_polarity_transfer",
    "appB_aux_figures.directional_risk",
    "appB_aux_figures.make_coda_danger_ratios",
    "appB_aux_figures.make_polarity_intuition",
    "future_work.generate_corrupted_nuscenes",
]

# Figures explicitly cited via \includegraphics in thesis.tex / presentation.tex
CITED_FIGURES = [
    "coda_dataset_overview.pdf",
    "coda_score_distributions.pdf",
    "coda_roc.pdf",
    "coda_factor1_inspect_styled.pdf",
    "backbone_heatmap.png",
    "backbone_danger_comparison.png",
    "openood_k_sweep_overlay.pdf",
    "openood_polarity_transfer_K400.pdf",
]

# Optional figures the thesis wraps in \IfFileExists
OPTIONAL_FIGURES = [
    "factor3_inspect.pdf",
]


@pytest.fixture(scope="session")
def expected_dirs() -> list[str]:
    return EXPECTED_DIRS


@pytest.fixture(scope="session")
def shared_modules() -> list[str]:
    return SHARED_MODULES


@pytest.fixture(scope="session")
def entry_point_modules() -> list[str]:
    return ENTRY_POINT_MODULES


@pytest.fixture(scope="session")
def cited_figures() -> list[str]:
    return CITED_FIGURES


@pytest.fixture(scope="session")
def optional_figures() -> list[str]:
    return OPTIONAL_FIGURES
