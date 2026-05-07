"""End-to-end smoke tests for the cited-figure-making scripts.

These actually run the figure-generation code and verify that the
output files are produced in the expected location with non-zero size.

Marked ``slow`` because each test reads cached features and runs a
Factor Analysis fit (a few seconds each). Skip with ``pytest -m 'not slow'``.

These tests require the CODA feature caches at
``plan3_directional_risk/cache/coda_*.npy``. If the cache is absent the
test is skipped, not failed.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest


pytestmark = pytest.mark.slow


def _coda_cache_present(plan3_root: Path) -> bool:
    cache = plan3_root / "cache"
    needed = ["coda_normal_548.npy", "coda_safe_3088.npy", "coda_fatal_1248.npy"]
    return all((cache / n).is_file() for n in needed)


def _run_module_and_check_output(
    dotted: str, expected_files: list[str], plan3_root: Path
) -> None:
    figures = plan3_root / "figures"

    # Capture mtime before; if the file existed and isn't refreshed the
    # test still passes — we only insist that the file exists and is non-empty.
    mtimes_before = {
        name: (figures / name).stat().st_mtime if (figures / name).is_file() else None
        for name in expected_files
    }

    # The make_*.py scripts have figure-generation at module level (no
    # ``__main__`` guard); importing them runs them.
    importlib.import_module(f"plan3_directional_risk.{dotted}")

    for name in expected_files:
        out = figures / name
        assert out.is_file(), f"{dotted} did not produce {out}"
        assert out.stat().st_size > 0, f"{dotted} produced empty {out}"
        # If the file existed before, it should have been overwritten
        if mtimes_before[name] is not None:
            assert out.stat().st_mtime >= mtimes_before[name], (
                f"{dotted} did not refresh {out}"
            )


def test_make_coda_dataset_overview(plan3_root: Path) -> None:
    """§4.2 figure script — pure matplotlib, no cache needed."""
    _run_module_and_check_output(
        "ch4_experiments.s2_coda_overview.make_coda_dataset_overview",
        ["coda_dataset_overview.pdf", "coda_dataset_overview.png"],
        plan3_root,
    )


def test_make_polarity_intuition(plan3_root: Path) -> None:
    """App B aux figure — synthetic, no cache needed."""
    _run_module_and_check_output(
        "appB_aux_figures.make_polarity_intuition",
        ["polarity_intuition.pdf", "polarity_intuition.png"],
        plan3_root,
    )


def test_make_coda_danger_ratios(plan3_root: Path) -> None:
    """App B aux figure — uses hardcoded numbers, no cache needed."""
    _run_module_and_check_output(
        "appB_aux_figures.make_coda_danger_ratios",
        ["coda_danger_ratios.pdf", "coda_danger_ratios.png"],
        plan3_root,
    )


def test_make_coda_roc(plan3_root: Path) -> None:
    """§4.3 cited figure — needs CODA feature cache."""
    if not _coda_cache_present(plan3_root):
        pytest.skip("CODA feature cache absent; skip CODA-dependent figure")
    _run_module_and_check_output(
        "ch4_experiments.s3_coda_main_comparison.make_coda_roc",
        ["coda_roc.pdf", "coda_roc.png"],
        plan3_root,
    )


def test_make_coda_score_distributions(plan3_root: Path) -> None:
    """§4.3 cited figure — needs CODA feature cache."""
    if not _coda_cache_present(plan3_root):
        pytest.skip("CODA feature cache absent; skip CODA-dependent figure")
    _run_module_and_check_output(
        "ch4_experiments.s3_coda_main_comparison.make_coda_score_distributions",
        ["coda_score_distributions.pdf", "coda_score_distributions.png"],
        plan3_root,
    )


def test_make_coda_factor_inspect(plan3_root: Path) -> None:
    """§4.4 cited figure — needs CODA feature cache + raw images."""
    if not _coda_cache_present(plan3_root):
        pytest.skip("CODA feature cache absent; skip CODA-dependent figure")
    coda_dir = plan3_root.parent / "data" / "coda"
    if not (coda_dir / "annotations.json").is_file():
        pytest.skip("CODA raw annotations absent; skip image-grid figure")
    _run_module_and_check_output(
        "ch4_experiments.s4_per_factor_structure.make_coda_factor_inspect",
        ["coda_factor1_inspect_styled.pdf", "coda_factor1_inspect_styled.png"],
        plan3_root,
    )
