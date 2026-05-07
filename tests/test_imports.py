"""Import-time tests: every script in the package can be imported without error.

Some entry-point scripts have figure-generation code at module level (no
``if __name__ == "__main__":`` guard). We tolerate ``SystemExit`` (e.g. from
argparse) but flag any other exception as a failure — those would mean the
reorganisation broke an import path, a sys.path manipulation, or a path
constant.
"""
from __future__ import annotations

import importlib

import pytest

from .conftest import ENTRY_POINT_MODULES, SHARED_MODULES


@pytest.mark.parametrize("name", SHARED_MODULES)
def test_shared_module_imports(name: str) -> None:
    """Each shared module under src/ imports cleanly."""
    importlib.import_module(f"plan3_directional_risk.src.{name}")


@pytest.mark.parametrize("dotted", ENTRY_POINT_MODULES)
def test_entry_point_module_imports(dotted: str) -> None:
    """Each entry-point script imports cleanly (or exits via argparse)."""
    full = f"plan3_directional_risk.{dotted}"
    try:
        importlib.import_module(full)
    except SystemExit:
        # argparse with required args may sys.exit() at module level — fine.
        pass


def test_paths_module_resolves_to_repo_root(plan3_root) -> None:
    """The canonical path constants resolve to the expected absolute paths."""
    from plan3_directional_risk.src import _paths

    assert _paths.PLAN3_ROOT == plan3_root
    assert _paths.REPO_ROOT == plan3_root.parent
    assert _paths.CACHE_DIR == plan3_root / "cache"
    assert _paths.RESULTS_DIR == plan3_root / "results"
    assert _paths.FIGURES_DIR == plan3_root / "figures"


def test_shared_modules_use_canonical_paths() -> None:
    """Modules that read CACHE_DIR get the same value as _paths.CACHE_DIR."""
    from plan3_directional_risk.src import _paths, eval_utils, openood_data, coda_pipeline, results_registry

    assert eval_utils.CACHE_DIR == _paths.CACHE_DIR
    assert openood_data.CACHE_DIR == _paths.CACHE_DIR
    assert coda_pipeline.CACHE_DIR == _paths.CACHE_DIR
    assert results_registry.RESULTS_DIR == _paths.RESULTS_DIR
