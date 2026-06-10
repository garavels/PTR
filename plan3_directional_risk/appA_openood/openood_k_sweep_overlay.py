"""
openood_k_sweep_overlay.py — per-split EVT-NLL K-sweep, split into two figures.

Re-runs the same sweep grid for every OOD split using cached ViT-B/16 features,
then renders two SEPARATE figures (so neither is cramped):

    openood_k_sweep_overlay.pdf  — EVT-NLL AUROC vs K (main text, Fig 4.1)
    openood_k_sweep_delta.pdf    — Delta AUROC vs Mahalanobis (appendix)

Two notes on correctness:
  * The ID Factor Analysis fit depends only on K, not on the OOD split, so it is
    computed once per K and reused across splits (identical results, ~5x faster).
  * Caches are filtered to the ViT-B/16 (un-suffixed) feature files, matching the
    figure's stated backbone; the r50/convnext caches are ignored here.

Sweep results are also cached to results/ so the figures can be re-rendered
without recomputing.

Usage:
    .venv/bin/python plan3_directional_risk/appA_openood/openood_k_sweep_overlay.py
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
from plan3_directional_risk.src.results_registry import save_result

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

OUT_DIR = FIGURES_DIR

K_VALUES = [5, 10, 15, 25, 50, 100, 200, 400, 768]
SEED = 42
TAIL_Q = 0.90
# Exclude other-backbone caches so the un-suffixed ViT-B/16 files are selected.
_OTHER_BACKBONES = ("_r50_", "_convnext_")

OOD_SPLITS = [s for s, m in OPENOOD_SPLITS.items() if m["role"] == "ood"]
SPLIT_COLOR = {
    "ssb_hard":     "#C44E52",  # near
    "ninco":        "#DD8452",  # near
    "inaturalist":  "#4C72B0",  # far
    "textures":     "#55A868",  # far
    "openimage_o":  "#8172B2",  # far
}


def _load(split: str, kind: str) -> np.ndarray:
    """Load the ViT-B/16 (un-suffixed) cache for a split.

    `kind=""` selects features, `kind="logits_"` selects logits; in both cases
    r50/convnext caches are filtered out so the backbone matches the caption.
    """
    pat = f"openood_{split}_*.npy" if kind == "" else f"openood_{split}_{kind}*.npy"
    candidates = [
        p for p in CACHE_DIR.glob(pat)
        if not any(b in p.name for b in _OTHER_BACKBONES)
        and (kind != "" or "_logits_" not in p.name)
    ]
    return np.load(sorted(candidates)[-1])


def main():
    print("Loading ID features once…")
    id_feats  = _load("imagenet", "")
    id_logits = _load("imagenet", "logits_")
    print(f"  ID feats {id_feats.shape}   logits {id_logits.shape}")

    # FA depends only on K (not on the OOD split): fit once per K and reuse.
    print("Fitting FA + ID GPDs once per K…")
    fa_by_k: dict[int, tuple] = {}
    for k in K_VALUES:
        fa = FactorAnalysis(n_components=k, random_state=SEED, max_iter=500)
        id_sc = fa.fit_transform(id_feats)
        gpd = fit_per_factor_gpd_two_sided(id_sc, q=TAIL_Q)
        id_evt = evt_nll_two_sided(id_sc, gpd)
        fa_by_k[k] = (fa, gpd, id_evt)
        print(f"  K={k:>4} fitted")

    sweeps: dict[str, dict] = {}
    for split in OOD_SPLITS:
        print(f"\n=== {split} ===")
        ood_feats  = _load(split, "")
        ood_logits = _load(split, "logits_")
        labels = np.array([0] * len(id_feats) + [1] * len(ood_feats))

        mu, sigma = id_feats.mean(0), id_feats.std(0)
        maha = roc_auc_score(labels, np.concatenate([
            mahalanobis_diag(id_feats,  mu, sigma),
            mahalanobis_diag(ood_feats, mu, sigma)]))
        react = roc_auc_score(labels, np.concatenate([
            react_score(id_logits,  id_feats,  id_feats),
            react_score(ood_logits, ood_feats, id_feats)]))

        aurocs = []
        for k in K_VALUES:
            fa, gpd, id_evt = fa_by_k[k]
            ood_sc = fa.transform(ood_feats)
            evt = np.concatenate([id_evt, evt_nll_two_sided(ood_sc, gpd)])
            a = float(roc_auc_score(labels, evt))
            aurocs.append(a)
            print(f"  K={k:>4}  EVT AUROC={a:.4f}")
        sweeps[split] = {"aurocs": aurocs, "maha": float(maha), "react": float(react)}

    _plot_auroc(sweeps)
    _plot_delta(sweeps)

    save_result(
        "openood_k_sweep_overlay",
        {"K_values": K_VALUES, "seed": SEED, "tail_q": TAIL_Q,
         "backbone": "vit_b_16", "id_shape": list(id_feats.shape)},
        {split: sweeps[split] for split in OOD_SPLITS},
    )

    print("\nSummary (best K per split):")
    for split in OOD_SPLITS:
        s = sweeps[split]
        i_best = int(np.argmax(s["aurocs"]))
        print(f"  {split:<14} best K={K_VALUES[i_best]:>4}  "
              f"EVT={s['aurocs'][i_best]:.3f}  Maha={s['maha']:.3f}")


def _style_k_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(K_VALUES)
    ax.set_xticklabels([str(k) for k in K_VALUES], fontsize=9)
    ax.set_xlabel("Number of latent factors $K$", fontsize=12)
    ax.grid(True, alpha=0.3)


def _plot_auroc(sweeps: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for split in OOD_SPLITS:
        c = SPLIT_COLOR[split]
        tier = OPENOOD_SPLITS[split]["tier"]
        s = sweeps[split]
        ax.plot(K_VALUES, s["aurocs"], "o-", color=c, linewidth=1.9,
                markersize=5, label=f"{split} ({tier})")
        ax.axhline(s["maha"], color=c, linestyle=":", linewidth=0.9, alpha=0.55)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    _style_k_axis(ax)
    ax.set_ylabel("AUROC", fontsize=12)
    ax.set_title("EVT NLL (two-sided) AUROC vs.\\ $K$\n"
                 "(dotted: per-split full-768D Mahalanobis reference)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = OUT_DIR / f"openood_k_sweep_overlay.{ext}"
        fig.savefig(path, dpi=150 if ext == "png" else None, bbox_inches="tight")
        print(f"  → {path}")
    plt.close(fig)


def _plot_delta(sweeps: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for split in OOD_SPLITS:
        c = SPLIT_COLOR[split]
        s = sweeps[split]
        delta = [a - s["maha"] for a in s["aurocs"]]
        ax.plot(K_VALUES, delta, "o-", color=c, linewidth=1.9, markersize=5,
                label=f"{split} ({OPENOOD_SPLITS[split]['tier']})")
    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    _style_k_axis(ax)
    ax.set_ylabel(r"$\Delta$ AUROC vs Mahalanobis (full 768D)", fontsize=12)
    ax.set_title("EVT NLL improvement over Mahalanobis", fontsize=11,
                 fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = OUT_DIR / f"openood_k_sweep_delta.{ext}"
        fig.savefig(path, dpi=150 if ext == "png" else None, bbox_inches="tight")
        print(f"  → {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
