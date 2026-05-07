"""
openood_k_sweep_polarity.py — polarity-aware K-sweep on OpenOOD.

Companion to openood_k_sweep_overlay.py. Same per-split FA fit and same K
grid, but uses the split-first polarity-aware protocol: each stratified
70/30 split of OOD picks per-factor polarity from the train portion (with
ID as the negative pool) and evaluates on the test portion. ID is fixed
across splits (no leakage concern — ID is used only to fit GPD thresholds
and as the negative class).

Plots a 1×2 figure:
    Left  — polarity-aware EVT NLL AUROC vs K (one curve per split)
    Right — Δ(polarity-aware - polarity-free) vs K

Usage:
    .venv/bin/python plan3_directional_risk/openood_k_sweep_polarity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plan3_directional_risk.src.eval_utils import (
    fit_per_factor_gpd_two_sided,
    evt_nll_two_sided,
    evt_nll_with_polarity,
    select_factor_polarity,
)
from plan3_directional_risk.src.openood_data import OPENOOD_SPLITS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

OUT_DIR = FIGURES_DIR

K_VALUES = [5, 10, 15, 25, 50, 100, 200, 400, 768]
SEED = 42
TAIL_Q = 0.90
N_SPLITS = 10
TEST_FRAC = 0.30

OOD_SPLITS = [s for s, m in OPENOOD_SPLITS.items() if m["role"] == "ood"]
SPLIT_COLOR = {
    "ssb_hard":     "#C44E52",
    "ninco":        "#DD8452",
    "inaturalist":  "#4C72B0",
    "textures":     "#55A868",
    "openimage_o":  "#8172B2",
}


def _load(split: str, kind: str) -> np.ndarray:
    if kind == "":
        candidates = [p for p in CACHE_DIR.glob(f"openood_{split}_*.npy")
                      if "_logits_" not in p.name]
    else:
        candidates = list(CACHE_DIR.glob(f"openood_{split}_{kind}*.npy"))
    return np.load(sorted(candidates)[-1])


def polarity_aware_auroc(
    id_sc: np.ndarray,
    ood_sc: np.ndarray,
    gpd_two: list,
    n_splits: int = N_SPLITS,
    test_frac: float = TEST_FRAC,
    seed: int = SEED,
) -> tuple[float, float]:
    """Mean ± std AUROC under the split-first polarity protocol.

    For each stratified split of OOD into train/test:
        polarity ← select_factor_polarity(id_sc, ood_train_sc, gpd_two)
        scores   ← evt_nll_with_polarity({id_sc, ood_test_sc}, gpd, polarity)
        auroc    ← AUROC over the joint (id, ood_test) pool
    """
    n_ood = len(ood_sc)
    indices = np.arange(n_ood)
    # Stratification trivial here (one OOD class), but keep the API symmetric
    fake_y = np.zeros(n_ood, dtype=int)
    splitter = StratifiedShuffleSplit(
        n_splits=n_splits, test_size=test_frac, random_state=seed,
    )
    aurocs = []
    for train_idx, test_idx in splitter.split(indices, fake_y):
        ood_train = ood_sc[train_idx]
        ood_test  = ood_sc[test_idx]
        polarity  = select_factor_polarity(id_sc, ood_train, gpd_two)
        s_id   = evt_nll_with_polarity(id_sc,    gpd_two, polarity)
        s_ood  = evt_nll_with_polarity(ood_test, gpd_two, polarity)
        labels = np.array([0] * len(s_id) + [1] * len(s_ood))
        scores = np.concatenate([s_id, s_ood])
        aurocs.append(roc_auc_score(labels, scores))
    return float(np.mean(aurocs)), float(np.std(aurocs))


def main():
    print("Loading ID features…")
    id_feats = _load("imagenet", "")
    print(f"  ID feats {id_feats.shape}")

    polarity_sweeps: dict[str, list[float]] = {}
    polarity_stds:   dict[str, list[float]] = {}
    polarity_free:   dict[str, list[float]] = {}

    for split in OOD_SPLITS:
        print(f"\n=== {split} ===")
        ood_feats = _load(split, "")
        n_ood = len(ood_feats)
        polarity_sweeps[split] = []
        polarity_stds[split]   = []
        polarity_free[split]   = []
        for k in K_VALUES:
            fa = FactorAnalysis(n_components=k, random_state=SEED, max_iter=500)
            id_sc  = fa.fit_transform(id_feats)
            ood_sc = fa.transform(ood_feats)
            gpd = fit_per_factor_gpd_two_sided(id_sc, q=TAIL_Q)

            # Polarity-free reference (same fit)
            evt_pf = np.concatenate([
                evt_nll_two_sided(id_sc, gpd),
                evt_nll_two_sided(ood_sc, gpd),
            ])
            labels = np.array([0] * len(id_sc) + [1] * len(ood_sc))
            auroc_pf = float(roc_auc_score(labels, evt_pf))

            # Polarity-aware
            auroc_pa_mean, auroc_pa_std = polarity_aware_auroc(id_sc, ood_sc, gpd)

            polarity_sweeps[split].append(auroc_pa_mean)
            polarity_stds[split].append(auroc_pa_std)
            polarity_free[split].append(auroc_pf)
            print(f"  K={k:>4}   pol-aware AUROC={auroc_pa_mean:.4f}±{auroc_pa_std:.4f}   "
                  f"pol-free AUROC={auroc_pf:.4f}   Δ={auroc_pa_mean - auroc_pf:+.4f}")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    print("\nPlotting…")
    fig, (ax_pa, ax_delta) = plt.subplots(1, 2, figsize=(14, 5.5))
    for split in OOD_SPLITS:
        c = SPLIT_COLOR[split]
        tier = OPENOOD_SPLITS[split]["tier"]
        pa = polarity_sweeps[split]
        pf = polarity_free[split]
        std = polarity_stds[split]

        ax_pa.errorbar(K_VALUES, pa, yerr=std, fmt="o-", color=c,
                       linewidth=1.8, markersize=5, capsize=3,
                       label=f"{split} ({tier})")
        ax_delta.plot(K_VALUES, [a - b for a, b in zip(pa, pf)],
                      "o-", color=c, linewidth=1.8, markersize=5, label=split)

    ax_pa.axhline(0.5, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    ax_pa.set_xscale("log")
    ax_pa.set_xticks(K_VALUES); ax_pa.set_xticklabels([str(k) for k in K_VALUES], fontsize=8)
    ax_pa.set_xlabel("Number of latent factors K", fontsize=11)
    ax_pa.set_ylabel("AUROC (polarity-aware)", fontsize=11)
    ax_pa.set_title("Polarity-aware EVT NLL — split-first protocol\n"
                    f"(mean over {N_SPLITS} stratified splits, error = std)",
                    fontsize=11, fontweight="bold")
    ax_pa.legend(fontsize=8.5, loc="lower right")
    ax_pa.grid(True, alpha=0.3)

    ax_delta.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    ax_delta.set_xscale("log")
    ax_delta.set_xticks(K_VALUES); ax_delta.set_xticklabels([str(k) for k in K_VALUES], fontsize=8)
    ax_delta.set_xlabel("Number of latent factors K", fontsize=11)
    ax_delta.set_ylabel(r"$\Delta$ AUROC: polarity-aware $-$ polarity-free", fontsize=11)
    ax_delta.set_title("Gain from polarity awareness", fontsize=11, fontweight="bold")
    ax_delta.legend(fontsize=8.5, loc="best")
    ax_delta.grid(True, alpha=0.3)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        path = OUT_DIR / f"openood_k_sweep_polarity.{ext}"
        fig.savefig(path, dpi=150 if ext == "png" else None, bbox_inches="tight")
        print(f"  → {path}")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\nBest-K summary (polarity-aware):")
    print(f"  {'split':<14}  {'tier':<5}  {'best K':>6}  {'pol-aware':>10}  "
          f"{'pol-free':>10}  {'Δ':>7}")
    for split in OOD_SPLITS:
        pa = polarity_sweeps[split]
        pf = polarity_free[split]
        i_best = int(np.argmax(pa))
        bk = K_VALUES[i_best]
        tier = OPENOOD_SPLITS[split]["tier"]
        print(f"  {split:<14}  {tier:<5}  {bk:>6}  {pa[i_best]:>10.4f}  "
              f"{pf[i_best]:>10.4f}  {pa[i_best] - pf[i_best]:>+7.4f}")


if __name__ == "__main__":
    main()
