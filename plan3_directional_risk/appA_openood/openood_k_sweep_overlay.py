"""
openood_k_sweep_overlay.py — combine the per-split sweeps into one figure.

Re-runs the same sweep grid as openood_k_sweep.py for every OOD split using
cached features, then plots all five EVT-NLL curves on shared axes alongside
the per-split Mahalanobis and ReAct reference levels.

Usage:
    .venv/bin/python plan3_directional_risk/openood_k_sweep_overlay.py
"""

from __future__ import annotations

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
)
from plan3_directional_risk.src.baselines import react_score
from plan3_directional_risk.src.openood_data import OPENOOD_SPLITS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

OUT_DIR = FIGURES_DIR

K_VALUES = [5, 10, 15, 25, 50, 100, 200, 400, 768]
SEED = 42
TAIL_Q = 0.90

OOD_SPLITS = [s for s, m in OPENOOD_SPLITS.items() if m["role"] == "ood"]
SPLIT_COLOR = {
    "ssb_hard":     "#C44E52",  # near
    "ninco":        "#DD8452",  # near
    "inaturalist":  "#4C72B0",  # far
    "textures":     "#55A868",  # far
    "openimage_o":  "#8172B2",  # far
}


def _load(split: str, kind: str) -> np.ndarray:
    if kind == "":
        candidates = [p for p in CACHE_DIR.glob(f"openood_{split}_*.npy")
                      if "_logits_" not in p.name]
    else:
        candidates = list(CACHE_DIR.glob(f"openood_{split}_{kind}*.npy"))
    return np.load(sorted(candidates)[-1])


def main():
    print("Loading ID features once…")
    id_feats  = _load("imagenet", "")
    id_logits = _load("imagenet", "logits_")
    print(f"  ID feats {id_feats.shape}   logits {id_logits.shape}")

    sweeps: dict[str, dict] = {}
    for split in OOD_SPLITS:
        print(f"\n=== {split} ===")
        ood_feats  = _load(split, "")
        ood_logits = _load(split, "logits_")
        labels = np.array([0] * len(id_feats) + [1] * len(ood_feats))

        # Reference baselines
        mu, sigma = id_feats.mean(0), id_feats.std(0)
        maha = roc_auc_score(labels, np.concatenate([
            mahalanobis_diag(id_feats,  mu, sigma),
            mahalanobis_diag(ood_feats, mu, sigma)]))
        react = roc_auc_score(labels, np.concatenate([
            react_score(id_logits,  id_feats,  id_feats),
            react_score(ood_logits, ood_feats, id_feats)]))

        # K sweep
        aurocs = []
        for k in K_VALUES:
            fa = FactorAnalysis(n_components=k, random_state=SEED, max_iter=500)
            id_sc  = fa.fit_transform(id_feats)
            ood_sc = fa.transform(ood_feats)
            gpd = fit_per_factor_gpd_two_sided(id_sc, q=TAIL_Q)
            evt = np.concatenate([
                evt_nll_two_sided(id_sc,  gpd),
                evt_nll_two_sided(ood_sc, gpd)])
            a = float(roc_auc_score(labels, evt))
            aurocs.append(a)
            print(f"  K={k:>4}  EVT AUROC={a:.4f}")
        sweeps[split] = {"aurocs": aurocs, "maha": float(maha), "react": float(react)}

    # ------------------------------------------------------------------
    # Overlay plot
    # ------------------------------------------------------------------
    print("\nPlotting overlay…")
    fig, (ax_evt, ax_delta) = plt.subplots(1, 2, figsize=(14, 5.5))

    for split in OOD_SPLITS:
        c = SPLIT_COLOR[split]
        tier = OPENOOD_SPLITS[split]["tier"]
        s = sweeps[split]
        ax_evt.plot(K_VALUES, s["aurocs"], "o-", color=c, linewidth=1.8,
                    markersize=5, label=f"{split} ({tier})")
        ax_evt.axhline(s["maha"], color=c, linestyle=":", linewidth=0.9,
                       alpha=0.55)

    ax_evt.axhline(0.5, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    ax_evt.set_xscale("log")
    ax_evt.set_xticks(K_VALUES)
    ax_evt.set_xticklabels([str(k) for k in K_VALUES], fontsize=8)
    ax_evt.set_xlabel("Number of latent factors K", fontsize=11)
    ax_evt.set_ylabel("AUROC", fontsize=11)
    ax_evt.set_title("EVT NLL (two-sided) AUROC vs. K\n"
                     "(dotted: per-split full-768D Mahalanobis reference)",
                     fontsize=11, fontweight="bold")
    ax_evt.legend(fontsize=8.5, loc="lower right")
    ax_evt.grid(True, alpha=0.3)

    # Delta vs Mahalanobis
    for split in OOD_SPLITS:
        c = SPLIT_COLOR[split]
        s = sweeps[split]
        delta = [a - s["maha"] for a in s["aurocs"]]
        ax_delta.plot(K_VALUES, delta, "o-", color=c, linewidth=1.8, markersize=5,
                      label=split)
    ax_delta.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    ax_delta.set_xscale("log")
    ax_delta.set_xticks(K_VALUES)
    ax_delta.set_xticklabels([str(k) for k in K_VALUES], fontsize=8)
    ax_delta.set_xlabel("Number of latent factors K", fontsize=11)
    ax_delta.set_ylabel(r"$\Delta$ AUROC vs Mahalanobis (full 768D)", fontsize=11)
    ax_delta.set_title("EVT NLL improvement over Mahalanobis", fontsize=11,
                       fontweight="bold")
    ax_delta.legend(fontsize=8.5, loc="lower right")
    ax_delta.grid(True, alpha=0.3)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = OUT_DIR / f"openood_k_sweep_overlay.{ext}"
        fig.savefig(path, dpi=150 if ext == "png" else None, bbox_inches="tight")
        print(f"  → {path}")
    plt.close(fig)

    # Summary table
    print("\nSummary (best K per split):")
    print(f"  {'split':<14}  {'tier':<5}  {'best K':>6}  {'EVT':>6}  {'Maha':>6}  {'ReAct':>6}  {'EVT-Maha':>9}")
    for split in OOD_SPLITS:
        s = sweeps[split]
        i_best = int(np.argmax(s["aurocs"]))
        best_k = K_VALUES[i_best]
        evt = s["aurocs"][i_best]
        delta = evt - s["maha"]
        tier = OPENOOD_SPLITS[split]["tier"]
        print(f"  {split:<14}  {tier:<5}  {best_k:>6}  {evt:>6.3f}  {s['maha']:>6.3f}  {s['react']:>6.3f}  {delta:>+9.3f}")


if __name__ == "__main__":
    main()
