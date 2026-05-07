"""Regression tests guarding against the patterns the reorg removed.

These would fire if anyone re-introduces a hardcoded developer path,
the old depth-1 ``Path(__file__).parent.parent`` pattern in a script
that's no longer at depth 1, or an import from the legacy top-level
``plan3_directional_risk.<module>`` namespace.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest


def _collect_py_files(plan3_root: Path) -> list[Path]:
    return [
        p
        for p in plan3_root.rglob("*.py")
        if "__pycache__" not in p.parts
    ]


def test_no_hardcoded_developer_paths(plan3_root: Path) -> None:
    """No script hardcodes ``/Users/vittoriogaravelli/...`` — would
    break on any other machine."""
    pattern = re.compile(r"/Users/vittoriogaravelli")
    offenders: list[str] = []
    for path in _collect_py_files(plan3_root):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.relative_to(plan3_root)}:{lineno}: {line.strip()}")
    assert not offenders, "hardcoded developer paths found:\n  " + "\n  ".join(offenders)


def test_no_legacy_top_level_imports(plan3_root: Path) -> None:
    """Imports use ``plan3_directional_risk.src.<module>`` (or relative
    inside src/), never the pre-reorg ``plan3_directional_risk.<module>``
    form for the seven shared modules."""
    legacy = re.compile(
        r"from\s+plan3_directional_risk\."
        r"(coda_pipeline|eval_utils|baselines|openood_data|seed_registry|"
        r"results_registry|thesis_style)\b"
    )
    offenders: list[str] = []
    for path in _collect_py_files(plan3_root):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if legacy.search(line):
                offenders.append(f"{path.relative_to(plan3_root)}:{lineno}: {line.strip()}")
    assert not offenders, (
        "legacy top-level imports found (use plan3_directional_risk.src.X instead):\n  "
        + "\n  ".join(offenders)
    )


# Scripts at depth N must use parents[N], not the depth-1 ``parent.parent``.
DEPTH_BY_SUBTREE = {
    "ch4_experiments": 3,
    "appA_openood": 2,
    "appB_aux_figures": 2,
    "future_work": 2,
}


@pytest.mark.parametrize("subtree,depth", list(DEPTH_BY_SUBTREE.items()))
def test_sys_path_depth_correct(plan3_root: Path, subtree: str, depth: int) -> None:
    """Every script using sys.path.insert with __file__ uses the right depth."""
    bad_pattern = re.compile(r"Path\(__file__\)\.parent\.parent\b")
    expected = re.compile(rf"Path\(__file__\)\.resolve\(\)\.parents\[{depth}\]")

    offenders: list[str] = []
    sub_path = plan3_root / subtree
    for path in sub_path.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if not bad_pattern.search(text):
            continue
        # ``parent.parent`` itself is fine if it's NOT being used as the
        # depth-1 sys.path/REPO_ROOT shortcut. The offending pattern is
        # the literal we replaced; the correct alternative is parents[N].
        if expected.search(text):
            # Both patterns coexist? That's fine — only flag if the bad
            # pattern is on its own.
            continue
        offenders.append(str(path.relative_to(plan3_root)))
    assert not offenders, (
        f"depth-{depth} scripts still using parent.parent:\n  "
        + "\n  ".join(offenders)
    )


def test_no_writes_outside_figures_or_cache(plan3_root: Path) -> None:
    """No script does ``plt.savefig("plan3_directional_risk/X.pdf")`` —
    those bypass FIGURES_DIR and would land in the wrong place after the
    reorg."""
    bad = re.compile(r'savefig\(\s*["\']plan3_directional_risk/')
    offenders: list[str] = []
    for path in _collect_py_files(plan3_root):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if bad.search(line):
                offenders.append(f"{path.relative_to(plan3_root)}:{lineno}: {line.strip()}")
    assert not offenders, (
        "savefig calls bypass FIGURES_DIR:\n  " + "\n  ".join(offenders)
    )
