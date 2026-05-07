"""Tests for the plan3_directional_risk directory structure.

These tests assert that the reorganised tree exists, all expected
sub-packages have an __init__.py, and there is no leftover code at
the old top-level locations.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from .conftest import EXPECTED_DIRS, ENTRY_POINT_MODULES, SHARED_MODULES


@pytest.mark.parametrize("subdir", EXPECTED_DIRS)
def test_expected_directory_exists(plan3_root: Path, subdir: str) -> None:
    """Every section/appendix directory listed in the index exists."""
    path = plan3_root / subdir
    assert path.is_dir(), f"missing directory: {path}"


@pytest.mark.parametrize(
    "subdir",
    [d for d in EXPECTED_DIRS if d not in {"figures", "cache", "results"}],
)
def test_package_dirs_have_init(plan3_root: Path, subdir: str) -> None:
    """Code-bearing directories are proper Python packages."""
    path = plan3_root / subdir / "__init__.py"
    assert path.is_file(), f"missing __init__.py: {path}"


def test_no_python_at_old_top_level(plan3_root: Path) -> None:
    """No entry-point .py files remain at plan3_directional_risk/ root."""
    top_level_py = sorted(p.name for p in plan3_root.glob("*.py"))
    assert top_level_py == [], (
        f"unexpected .py files at top level: {top_level_py} "
        "— they should live under src/, ch4_experiments/, appA_openood/, "
        "appB_aux_figures/, or future_work/"
    )


def test_shared_modules_present(plan3_root: Path) -> None:
    """All shared library modules exist under src/."""
    src = plan3_root / "src"
    for name in SHARED_MODULES:
        path = src / f"{name}.py"
        assert path.is_file(), f"missing shared module: {path}"


def test_entry_point_modules_present(plan3_root: Path) -> None:
    """Every entry-point module from the index resolves to a real file."""
    missing = []
    for dotted in ENTRY_POINT_MODULES:
        rel = Path(*dotted.split(".")) .with_suffix(".py")
        path = plan3_root / rel
        if not path.is_file():
            missing.append(str(rel))
    assert not missing, f"missing entry-point modules: {missing}"


def test_readme_exists(plan3_root: Path) -> None:
    """The thesis-section index README is present."""
    readme = plan3_root / "README.md"
    assert readme.is_file()
    text = readme.read_text(encoding="utf-8")
    # spot-check that the index actually mentions the major sections
    for hint in ["§4.3", "Appendix A", "src/", "figures/"]:
        assert hint in text, f"README missing hint: {hint}"


def test_paths_module_exposes_canonical_dirs(plan3_root: Path) -> None:
    """src/_paths.py defines the four path constants the rest of the code relies on."""
    text = (plan3_root / "src" / "_paths.py").read_text(encoding="utf-8")
    for name in ("PLAN3_ROOT", "REPO_ROOT", "CACHE_DIR", "FIGURES_DIR", "RESULTS_DIR"):
        assert name in text, f"_paths.py missing constant: {name}"
