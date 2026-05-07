"""
openood_k_sweep.py — Diagnostic K-sweep on a single OpenOOD split.

The full openood_eval.py at K=5 lands EVT NLL near chance on every split.
This script holds everything else fixed (cached features, q=0.90, seed=42)
and sweeps the FA factor budget K to test whether the K=5 setting from the
directional CODA story is what's killing the generic-OOD signal.

Plots AUROC vs K for EVT NLL with two reference lines:
    Mahalanobis  — full 768D, no FA, fastest baseline
    ReAct        — best logit-based baseline on every OpenOOD split

Usage:
    .venv/bin/python plan3_directional_risk/openood_k_sweep.py
    .venv/bin/python plan3_directional_risk/openood_k_sweep.py --split textures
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
    evt_nll_two_sided,
    mahalanobis_diag,
    fpr_at_tpr,
)
from plan3_directional_risk.src.baselines import react_score
from plan3_directional_risk.src.openood_data import OPENOOD_SPLITS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

OUT_DIR = FIGURES_DIR

# Match the value sweep range proposed for the appendix diagnostic.
DEFAULT_K_VALUES = [5, 10, 15, 25, 50, 100, 200, 400, 768]


def _load(split: str, kind: str) -> np.ndarray:
    """Pick the cached array regardless of length suffix."""
    pattern = f"openood_{split}_{kind}*.npy" if kind else f"openood_{split}_*.npy"
    if kind == "":
        candidates = [p for p in CACHE_DIR.glob(f"openood_{split}_*.npy")
                      if "_logits_" not in p.name]
    else:
        candidates = list(CACHE_DIR.glob(pattern))
    if not candidates:
        raise FileNotFoundError(
            f"No cached {kind or 'feature'} array for split={split}. "
            f"Run openood_eval.py first to populate cache/."
        )
    return np.load(sorted(candidates)[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="inaturalist",
                        help=f"OOD split to sweep over. Default: inaturalist.")
    parser.add_argument("--k-values", type=int, nargs="+", default=DEFAULT_K_VALUES)
    parser.add_argument("--tail-q", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if OPENOOD_SPLITS.get(args.split, {}).get("role") != "ood":
        raise SystemExit(f"--split must be an OOD split (got '{args.split}').")

    # ------------------------------------------------------------------
    print(f"[1] Loading cached features for ID=imagenet  OOD={args.split}…")
    id_feats  = _load("imagenet", "")
    ood_feats = _load(args.split, "")
    id_logits  = _load("imagenet", "logits_")
    ood_logits = _load(args.split, "logits_")
    print(f"  ID feats: {id_feats.shape}   OOD feats: {ood_feats.shape}")
    print(f"  ID logits: {id_logits.shape}   OOD logits: {ood_logits.shape}")

    labels = np.array([0] * len(id_feats) + [1] * len(ood_feats))

    # ------------------------------------------------------------------
    # Reference lines (independent of K)
    # ------------------------------------------------------------------
    mu, sigma = id_feats.mean(0), id_feats.std(0)
    maha_scores = np.concatenate([
        mahalanobis_diag(id_feats, mu, sigma),
        mahalanobis_diag(ood_feats, mu, sigma),
    ])
    auroc_maha = float(roc_auc_score(labels, maha_scores))

    react_scores = np.concatenate([
        react_score(id_logits,  id_feats,  id_feats),
        react_score(ood_logits, ood_feats, id_feats),
    ])
    auroc_react = float(roc_auc_score(labels, react_scores))

    print(f"  Reference  Mahalanobis(full 768D) AUROC = {auroc_maha:.4f}")
    print(f"  Reference  ReAct                  AUROC = {auroc_react:.4f}")

    # ------------------------------------------------------------------
    # K sweep for EVT NLL
    # ------------------------------------------------------------------
    print(f"\n[2] EVT NLL sweep over K = {args.k_values}  (q={args.tail_q})")
    rows = []
    for k in args.k_values:
        fa = FactorAnalysis(n_components=k, random_state=args.seed, max_iter=500)
        id_sc  = fa.fit_transform(id_feats)
        ood_sc = fa.transform(ood_feats)
        gpd = fit_per_factor_gpd_two_sided(id_sc, q=args.tail_q)
        n_valid = sum(1 for p in gpd if p is not None)
        evt = np.concatenate([
            evt_nll_two_sided(id_sc,  gpd),
            evt_nll_two_sided(ood_sc, gpd),
        ])
        auroc = float(roc_auc_score(labels, evt))
        fpr95 = float(fpr_at_tpr(evt, labels))
        rows.append({"K": k, "auroc": auroc, "fpr95": fpr95, "valid_factors": n_valid})
        print(f"  K={k:>4}   valid={n_valid:>4}/{k:<4}   AUROC={auroc:.4f}   FPR95={fpr95:.4f}")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    print("\n[3] Plotting…")
    ks      = [r["K"] for r in rows]
    aurocs  = [r["auroc"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, aurocs, "o-", color="crimson", linewidth=2, markersize=7,
            label="EVT NLL (two-sided)")
    ax.axhline(auroc_maha,  color="steelblue", linestyle="--",
               linewidth=1.4, label=f"Mahalanobis (full 768D) = {auroc_maha:.3f}")
    ax.axhline(auroc_react, color="seagreen",  linestyle="--",
               linewidth=1.4, label=f"ReAct = {auroc_react:.3f}")
    ax.axhline(0.5, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Number of latent factors K", fontsize=11)
    ax.set_ylabel(f"AUROC (ImageNet-1k vs {args.split})", fontsize=11)
    ax.set_title(
        f"OpenOOD K-sweep — split={args.split}  ({len(ood_feats)} OOD images)",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = OUT_DIR / f"openood_k_sweep_{args.split}.{ext}"
        fig.savefig(path, dpi=150 if ext == "png" else None, bbox_inches="tight")
        print(f"  → {path}")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    best = max(rows, key=lambda r: r["auroc"])
    print(f"\nBest: K={best['K']}   AUROC={best['auroc']:.4f}   FPR95={best['fpr95']:.4f}")
    if best["auroc"] >= max(auroc_maha, auroc_react) - 0.01:
        verdict = "EVT NLL becomes competitive at this K."
    elif best["auroc"] > 0.6:
        verdict = "EVT NLL improves with K but does not reach baseline parity."
    else:
        verdict = "EVT NLL stays near chance regardless of K — factor-budget alone does not fix it."
    print(f"Verdict: {verdict}")


if __name__ == "__main__":
    main()
