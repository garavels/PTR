"""
openood_polarity_transfer.py — cross-split polarity transfer test.

The polarity-aware EVT NLL at K=400 fits ~400 binary choices on labelled OOD
samples (one polarity per factor: right / left / inactive). The split-first
protocol with ±0.007 std across stratified splits shows the choices are
stable on held-out portions of the SAME split, but not that they generalise
to a different OOD distribution. This script tests transfer:

    For each (source_split, target_split):
        polarity ← select_factor_polarity using ALL of source_split's OOD
        AUROC    ← score (ID, target_split) with that fixed polarity

Diagonal entries (source == target) reproduce the in-domain numbers.
Off-diagonal entries measure transfer. Also reports leave-one-out: for each
target, fit polarity on the UNION of the other four splits, then evaluate.
That is the strongest test of generality — polarity must work on a split
it has never seen.

Usage:
    .venv/bin/python plan3_directional_risk/openood_polarity_transfer.py
    .venv/bin/python plan3_directional_risk/openood_polarity_transfer.py --k 768
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plan3_directional_risk.src.eval_utils import (
    fit_per_factor_gpd_two_sided,
    evt_nll_with_polarity,
    select_factor_polarity,
)
from plan3_directional_risk.src.openood_data import OPENOOD_SPLITS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

OUT_DIR = FIGURES_DIR

OOD_SPLITS = [s for s, m in OPENOOD_SPLITS.items() if m["role"] == "ood"]


def _load(split: str) -> np.ndarray:
    candidates = [p for p in CACHE_DIR.glob(f"openood_{split}_*.npy")
                  if "_logits_" not in p.name]
    return np.load(sorted(candidates)[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tail-q", type=float, default=0.90)
    args = parser.parse_args()

    print(f"K={args.k}   q={args.tail_q}   seed={args.seed}")
    print("Loading ID + OOD features…")
    id_feats  = _load("imagenet")
    ood_feats = {s: _load(s) for s in OOD_SPLITS}
    for s, f in ood_feats.items():
        print(f"  {s:<14}  {f.shape}")

    # ------------------------------------------------------------------
    # FA + GPD on ID once
    # ------------------------------------------------------------------
    print(f"\nFitting FA(K={args.k}) + two-sided GPD on ID…")
    fa = FactorAnalysis(n_components=args.k, random_state=args.seed, max_iter=500)
    id_sc = fa.fit_transform(id_feats)
    gpd = fit_per_factor_gpd_two_sided(id_sc, q=args.tail_q)
    print(f"  ID factor scores {id_sc.shape}")
    print(f"  Valid GPD fits: {sum(1 for p in gpd if p is not None)}/{args.k}")

    # Project all OOD into the SAME factor space
    ood_sc = {s: fa.transform(f) for s, f in ood_feats.items()}

    # ------------------------------------------------------------------
    # 5x5 transfer matrix
    # ------------------------------------------------------------------
    print("\nCross-split polarity transfer matrix (rows = polarity source, cols = scoring target):")
    M = np.zeros((len(OOD_SPLITS), len(OOD_SPLITS)))
    polarities: dict[str, list] = {}
    for src in OOD_SPLITS:
        # Pick polarity using ALL of source OOD against ID factor scores
        polarity = select_factor_polarity(id_sc, ood_sc[src], gpd)
        polarities[src] = polarity
        n_active = sum(1 for p in polarity if p is not None)
        n_right  = sum(1 for p in polarity if p == "right")
        n_left   = sum(1 for p in polarity if p == "left")
        print(f"  source={src:<14}  active={n_active}/{args.k}  "
              f"right={n_right}  left={n_left}  inactive={args.k - n_active}")

    for i, src in enumerate(OOD_SPLITS):
        polarity = polarities[src]
        for j, tgt in enumerate(OOD_SPLITS):
            id_score  = evt_nll_with_polarity(id_sc,        gpd, polarity)
            ood_score = evt_nll_with_polarity(ood_sc[tgt],  gpd, polarity)
            labels = np.array([0] * len(id_score) + [1] * len(ood_score))
            scores = np.concatenate([id_score, ood_score])
            M[i, j] = float(roc_auc_score(labels, scores))

    print("\nTransfer matrix (AUROC):")
    header_label = "src vs tgt"
    print(f"  {header_label:<14}  " + "  ".join(f"{s:>11}" for s in OOD_SPLITS))
    for i, src in enumerate(OOD_SPLITS):
        diag = M[i, i]
        row = "  ".join(
            f"{M[i, j]:>11.4f}" + ("*" if i == j else " ")
            for j in range(len(OOD_SPLITS))
        )
        print(f"  {src:<14}  {row}")

    # ------------------------------------------------------------------
    # Leave-one-out: polarity fit on union of other 4 splits
    # ------------------------------------------------------------------
    print("\nLeave-one-out (polarity fit on union of 4 other splits):")
    print(f"  {'target':<14}  {'in-domain':>11}  {'LOO':>11}  {'gap':>9}")
    loo_results = {}
    for tgt in OOD_SPLITS:
        sources = [s for s in OOD_SPLITS if s != tgt]
        union   = np.concatenate([ood_sc[s] for s in sources], axis=0)
        polarity = select_factor_polarity(id_sc, union, gpd)
        id_score  = evt_nll_with_polarity(id_sc,        gpd, polarity)
        ood_score = evt_nll_with_polarity(ood_sc[tgt],  gpd, polarity)
        labels = np.array([0] * len(id_score) + [1] * len(ood_score))
        scores = np.concatenate([id_score, ood_score])
        auroc_loo = float(roc_auc_score(labels, scores))
        diag = float(M[OOD_SPLITS.index(tgt), OOD_SPLITS.index(tgt)])
        gap = diag - auroc_loo
        loo_results[tgt] = (diag, auroc_loo, gap)
        print(f"  {tgt:<14}  {diag:>11.4f}  {auroc_loo:>11.4f}  {gap:>+9.4f}")

    # ------------------------------------------------------------------
    # Off-diagonal vs diagonal summary
    # ------------------------------------------------------------------
    print("\nDiagonal vs off-diagonal (per target):")
    print(f"  {'target':<14}  {'in-domain':>11}  {'mean off-diag':>14}  {'min off-diag':>13}  {'gap':>9}")
    for j, tgt in enumerate(OOD_SPLITS):
        diag = M[j, j]
        off = [M[i, j] for i in range(len(OOD_SPLITS)) if i != j]
        mean_off = float(np.mean(off))
        min_off  = float(np.min(off))
        gap = diag - mean_off
        print(f"  {tgt:<14}  {diag:>11.4f}  {mean_off:>14.4f}  {min_off:>13.4f}  {gap:>+9.4f}")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    print("\nPlotting transfer heatmap…")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(M, aspect="auto", cmap="RdYlBu_r",
                   vmin=max(0.45, np.min(M)), vmax=min(1.0, np.max(M)))
    ax.set_xticks(range(len(OOD_SPLITS)))
    ax.set_xticklabels(OOD_SPLITS, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(OOD_SPLITS)))
    ax.set_yticklabels(OOD_SPLITS, fontsize=10)
    ax.set_xlabel("Scoring target (OOD split)", fontsize=11)
    ax.set_ylabel("Polarity source (OOD split)", fontsize=11)
    for i in range(len(OOD_SPLITS)):
        for j in range(len(OOD_SPLITS)):
            label = f"{M[i, j]:.3f}"
            if i == j:
                label = f"$\\mathbf{{{M[i, j]:.3f}}}$"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=9,
                    color="black" if 0.55 < M[i, j] < 0.92 else "white")
    fig.colorbar(im, ax=ax, label="AUROC")
    ax.set_title(
        f"Polarity transfer at K={args.k}\n"
        "(diagonal = in-domain; off-diagonal = polarity selected on different OOD)",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = OUT_DIR / f"openood_polarity_transfer_K{args.k}.{ext}"
        fig.savefig(path, dpi=150 if ext == "png" else None, bbox_inches="tight")
        print(f"  → {path}")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    median_gap = float(np.median([gap for _, _, gap in loo_results.values()]))
    max_gap    = float(np.max([gap for _, _, gap in loo_results.values()]))
    print(f"\nLeave-one-out median gap: {median_gap:+.4f}   max gap: {max_gap:+.4f}")
    if max_gap < 0.02:
        verdict = "Polarity transfers nearly perfectly — overfitting concern is unfounded."
    elif max_gap < 0.05:
        verdict = "Polarity transfers well; small residual gap (acceptable for the appendix)."
    elif max_gap < 0.10:
        verdict = "Polarity partly transfers; report both LOO and in-domain numbers honestly."
    else:
        verdict = "Polarity does NOT transfer — the +0.05--0.27 gains are overfitting OOD."
    print(f"Verdict: {verdict}")


if __name__ == "__main__":
    main()
