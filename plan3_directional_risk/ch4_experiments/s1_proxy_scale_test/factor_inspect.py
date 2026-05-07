"""
Plan 3 — Factor Inspection: What does the fatal latent direction look like?

Loads cached features, re-fits FactorAnalysis(K=40), finds the most
dangerous factor (highest danger ratio), then retrieves and saves a visual
grid comparing:
  - Images that barely activate it  (iNaturalist, "safe" tail)
  - Images that maximally activate it (OpenImage-O, "fatal" tail)

Usage:
    python plan3_directional_risk/factor_inspect.py
    python plan3_directional_risk/factor_inspect.py --factor 1 --top-n 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datasets import load_dataset
from sklearn.decomposition import FactorAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

OUT_DIR = FIGURES_DIR

N_ID   = 5000
N_OOD  = 5000


def load_features():
    id_feats   = np.load(CACHE_DIR / f"id_{N_ID}.npy")
    inat_feats = np.load(CACHE_DIR / f"inat_{N_OOD}.npy")
    ino_feats  = np.load(CACHE_DIR / f"ino_{N_OOD}.npy")
    return id_feats, inat_feats, ino_feats


def danger_ratios(id_scores, inat_scores, ino_scores, tail_q=0.90):
    K = id_scores.shape[1]
    ratios = np.zeros(K)
    for k in range(K):
        threshold = np.quantile(id_scores[:, k], tail_q)
        rate_inat = np.mean(inat_scores[:, k] > threshold)
        rate_ino  = np.mean(ino_scores[:, k]  > threshold)
        ratios[k] = rate_ino / max(rate_inat, 1e-6)
    return ratios


def fetch_images(repo: str, split: str, indices: list[int], n_total: int):
    """Load specific images by index from a HF dataset (first n_total rows)."""
    ds = load_dataset(repo, split=split, verification_mode="no_checks")
    ds = ds.select(range(n_total))
    images = []
    for i in indices:
        try:
            images.append(ds[int(i)]["image"].convert("RGB"))
        except Exception:
            images.append(None)
    return images


def plot_grid(
    inat_images: list,
    ino_images: list,
    inat_scores: list[float],
    ino_scores: list[float],
    factor_idx: int,
    danger_ratio: float,
    top_n: int,
):
    cols = top_n
    fig = plt.figure(figsize=(cols * 2, 5))
    gs  = gridspec.GridSpec(2, cols, hspace=0.35, wspace=0.05)

    for row, (images, scores, label, color) in enumerate([
        (inat_images, inat_scores, "iNaturalist — SAFE (low activation)", "seagreen"),
        (ino_images,  ino_scores,  "OpenImage-O — FATAL (high activation)", "crimson"),
    ]):
        for col in range(cols):
            ax = fig.add_subplot(gs[row, col])
            img = images[col] if col < len(images) else None
            if img is not None:
                ax.imshow(img)
            else:
                ax.set_facecolor("#ddd")
            sc = scores[col] if col < len(scores) else float("nan")
            ax.set_title(f"{sc:.2f}", fontsize=7, color=color, pad=2)
            ax.axis("off")

        # Row label on left
        fig.text(
            0.01, 0.75 - row * 0.5, label,
            va="center", ha="left", fontsize=10,
            color=color, fontweight="bold", rotation=0,
        )

    fig.suptitle(
        f"Factor {factor_idx}  —  danger ratio = {danger_ratio:.1f}×\n"
        f"Top row: iNaturalist images with LOWEST Factor {factor_idx} score\n"
        f"Bottom row: OpenImage-O images with HIGHEST Factor {factor_idx} score",
        fontsize=11, fontweight="bold", y=1.02,
    )

    for ext in ("png", "pdf"):
        path = OUT_DIR / f"factor{factor_idx}_inspect.{ext}"
        fig.savefig(path, dpi=150 if ext == "png" else None,
                    bbox_inches="tight")
        print(f"  → {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors", type=int,   default=40)
    parser.add_argument("--tail-q",    type=float, default=0.90)
    parser.add_argument("--factor",    type=int,   default=-1,
                        help="Factor index to inspect (-1 = auto: most dangerous)")
    parser.add_argument("--top-n",     type=int,   default=10)
    args = parser.parse_args()

    print("Loading cached features…")
    id_feats, inat_feats, ino_feats = load_features()

    print(f"FactorAnalysis K={args.n_factors}…")
    fa = FactorAnalysis(n_components=args.n_factors, random_state=42, max_iter=500)
    id_scores   = fa.fit_transform(id_feats)
    inat_scores = fa.transform(inat_feats)
    ino_scores  = fa.transform(ino_feats)

    print("Computing danger ratios…")
    ratios = danger_ratios(id_scores, inat_scores, ino_scores, tail_q=args.tail_q)
    sorted_by_danger = np.argsort(ratios)[::-1]

    print("\nTop-10 factors by danger ratio:")
    for i, k in enumerate(sorted_by_danger[:10]):
        print(f"  #{i+1:2d}  Factor {k:3d}  ratio={ratios[k]:.2f}")

    factor_idx = args.factor if args.factor >= 0 else int(sorted_by_danger[0])
    print(f"\nInspecting Factor {factor_idx} (danger ratio = {ratios[factor_idx]:.1f}×)")

    # Top-N OpenImage-O images by highest Factor score (most dangerous activation)
    ino_top_idx   = np.argsort(ino_scores[:, factor_idx])[::-1][:args.top_n]
    ino_top_scores = ino_scores[ino_top_idx, factor_idx].tolist()

    # Top-N iNaturalist images by LOWEST Factor score (least activation — safest)
    inat_bot_idx   = np.argsort(inat_scores[:, factor_idx])[:args.top_n]
    inat_bot_scores = inat_scores[inat_bot_idx, factor_idx].tolist()

    print(f"  OpenImage-O top scores:  {[f'{s:.2f}' for s in ino_top_scores]}")
    print(f"  iNaturalist bot scores:  {[f'{s:.2f}' for s in inat_bot_scores]}")

    print(f"\nFetching {args.top_n} OpenImage-O images…")
    ino_images = fetch_images(
        "torch-uncertainty/Openimage-O", "train",
        ino_top_idx.tolist(), N_OOD,
    )

    print(f"Fetching {args.top_n} iNaturalist images…")
    inat_images = fetch_images(
        "torch-uncertainty/inaturalist", "train",
        inat_bot_idx.tolist(), N_OOD,
    )

    print("Saving figure…")
    plot_grid(
        inat_images, ino_images,
        inat_bot_scores, ino_top_scores,
        factor_idx, ratios[factor_idx],
        args.top_n,
    )


if __name__ == "__main__":
    main()
