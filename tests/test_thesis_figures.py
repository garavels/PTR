"""Tests that the figures the thesis cites actually exist on disk.

The reorg moved figures from ``plan3_directional_risk/<name>`` to
``plan3_directional_risk/figures/<name>`` and updated 13 includegraphics
paths in thesis.tex / presentation.tex. These tests assert:

1. Every cited figure file exists in ``plan3_directional_risk/figures/``.
2. Every includegraphics in thesis.tex / presentation.tex points at a
   file that exists on disk.
3. No includegraphics still uses the legacy
   ``../plan3_directional_risk/<name>`` path (without ``figures/``).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from .conftest import CITED_FIGURES, OPTIONAL_FIGURES


INCLUDEGRAPHICS = re.compile(
    r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}"
)


@pytest.mark.parametrize("name", CITED_FIGURES)
def test_cited_figure_exists(figures_dir: Path, name: str) -> None:
    """Each figure cited via \\includegraphics in the thesis is on disk."""
    path = figures_dir / name
    assert path.is_file(), f"missing cited figure: {path}"
    assert path.stat().st_size > 0, f"cited figure is empty: {path}"


@pytest.mark.parametrize("name", OPTIONAL_FIGURES)
def test_optional_figure_is_optional(figures_dir: Path, name: str) -> None:
    """Optional figures may or may not exist — record state, never fail."""
    path = figures_dir / name
    # Recorded as a passing test regardless: this is documentation, not a constraint.
    _ = path.is_file()


def _all_includegraphics(*tex_files: Path) -> list[tuple[Path, int, str]]:
    found: list[tuple[Path, int, str]] = []
    for tex in tex_files:
        if not tex.is_file():
            continue
        for lineno, line in enumerate(tex.read_text(encoding="utf-8").splitlines(), 1):
            for m in INCLUDEGRAPHICS.finditer(line):
                found.append((tex, lineno, m.group(1)))
    return found


def test_no_legacy_includegraphics_paths(thesis_tex: Path, presentation_tex: Path) -> None:
    """Every plan3 figure reference goes through ``figures/``."""
    legacy: list[str] = []
    for tex, lineno, target in _all_includegraphics(thesis_tex, presentation_tex):
        if "plan3_directional_risk/" not in target:
            continue
        if "plan3_directional_risk/figures/" not in target:
            legacy.append(f"{tex}:{lineno}: {target}")
    assert not legacy, "legacy includegraphics paths found:\n  " + "\n  ".join(legacy)


def test_all_includegraphics_files_exist(
    repo_root: Path, thesis_tex: Path, presentation_tex: Path
) -> None:
    """Every \\includegraphics target resolves to a file on disk
    (relative to the .tex file's directory).

    Skips OPTIONAL_FIGURES (those are wrapped in \\IfFileExists in the .tex).
    """
    optional = set(OPTIONAL_FIGURES)
    missing: list[str] = []
    for tex, lineno, target in _all_includegraphics(thesis_tex, presentation_tex):
        # \includegraphics paths are relative to the .tex file
        candidate = (tex.parent / target).resolve()
        # The graphicx package also tries common image extensions if missing
        if candidate.is_file():
            continue
        # If the path has no extension, try common ones
        if not candidate.suffix:
            for ext in (".pdf", ".png", ".jpg", ".jpeg"):
                if candidate.with_suffix(ext).is_file():
                    candidate = candidate.with_suffix(ext)
                    break
        if candidate.is_file():
            continue
        if candidate.name in optional:
            continue
        missing.append(f"{tex}:{lineno}: {target}  (resolved: {candidate})")
    assert not missing, "broken includegraphics targets:\n  " + "\n  ".join(missing)
