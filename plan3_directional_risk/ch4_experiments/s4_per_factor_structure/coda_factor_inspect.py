"""
Plan 3 — CODA Factor Inspection

Loads cached CODA features, re-fits FactorAnalysis(K=5), then for each of
the top-N most dangerous factors saves a visual grid comparing:
  - Safe OOD images with LOWEST activation on that factor
  - Fatal OOD images with HIGHEST activation on that factor

Usage:
    python plan3_directional_risk/coda_factor_inspect.py
    python plan3_directional_risk/coda_factor_inspect.py --top-factors 3 --top-n 10
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from sklearn.decomposition import FactorAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR, REPO_ROOT

OUT_DIR = FIGURES_DIR

NORMAL = {1,2,3,4,5,6,7,8,9,10,25,26}
SAFE   = {11,12,13,14,15,16,19,20,23,24}
FATAL  = {17,18,21,22,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43}


def split_coda(coda_dir: Path) -> dict[str, list[Path]]:
    ann_path = coda_dir / "annotations.json"
    img_dir  = coda_dir / "images"
    with open(ann_path) as f:
        data = json.load(f)
    id_to_file = {img["id"]: img["file_name"] for img in data["images"]}
    img_cats: dict[int, set[int]] = defaultdict(set)
    for ann in data["annotations"]:
        img_cats[ann["image_id"]].add(ann["category_id"])
    splits: dict[str, list[Path]] = {"normal": [], "safe": [], "fatal": []}
    for img_id, cats in img_cats.items():
        fname = id_to_file.get(img_id)
        if not fname:
            continue
        path = img_dir / fname
        if not path.exists():
            continue
        if cats & FATAL:
            splits["fatal"].append(path)
        elif cats & SAFE:
            splits["safe"].append(path)
        elif cats & NORMAL:
            splits["normal"].append(path)
    return splits


def danger_ratios(id_scores, safe_scores, fatal_scores, tail_q=0.90):
    K = id_scores.shape[1]
    ratios = np.zeros(K)
    for k in range(K):
        threshold  = np.quantile(id_scores[:, k], tail_q)
        rate_safe  = np.mean(safe_scores[:,  k] > threshold)
        rate_fatal = np.mean(fatal_scores[:, k] > threshold)
        ratios[k]  = rate_fatal / max(rate_safe, 1e-6)
    return ratios


def load_image(path: Path):
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def plot_factor_grid(
    safe_paths: list[Path],
    fatal_paths: list[Path],
    safe_scores: list[float],
    fatal_scores: list[float],
    factor_idx: int,
    danger_ratio: float,
    top_n: int,
):
    fig = plt.figure(figsize=(top_n * 1.9, 5.5))
    gs  = gridspec.GridSpec(2, top_n, hspace=0.4, wspace=0.05)

    for row, (paths, sc, label, color) in enumerate([
        (safe_paths,  safe_scores,  "Safe OOD — lowest activation (cones / bollards / construction)", "seagreen"),
        (fatal_paths, fatal_scores, "Fatal OOD — highest activation (barriers / debris / animals)",   "crimson"),
    ]):
        for col in range(top_n):
            ax  = fig.add_subplot(gs[row, col])
            img = load_image(paths[col]) if col < len(paths) else None
            if img:
                ax.imshow(img)
            else:
                ax.set_facecolor("#ccc")
            ax.set_title(f"{sc[col]:.2f}" if col < len(sc) else "", fontsize=7,
                         color=color, pad=2)
            ax.axis("off")
        fig.text(0.005, 0.76 - row * 0.52, label, va="center", ha="left",
                 fontsize=9, color=color, fontweight="bold")

    fig.suptitle(
        f"Factor {factor_idx}  —  danger ratio = {danger_ratio:.1f}×\n"
        f"Top: images that barely activate Factor {factor_idx}   "
        f"Bottom: images that maximally activate it",
        fontsize=11, fontweight="bold", y=1.03,
    )
    for ext in ("png", "pdf"):
        p = OUT_DIR / f"coda_factor{factor_idx}_inspect.{ext}"
        fig.savefig(p, dpi=150 if ext == "png" else None, bbox_inches="tight")
        print(f"  → {p}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coda-dir",    type=Path, default=REPO_ROOT / "data" / "coda")
    parser.add_argument("--n-factors",   type=int,  default=5)
    parser.add_argument("--top-factors", type=int,  default=3,
                        help="How many of the most dangerous factors to inspect")
    parser.add_argument("--top-n",       type=int,  default=10,
                        help="Images per row in each grid")
    parser.add_argument("--tail-q",      type=float, default=0.90)
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load cached features + re-run split for path lists
    # ------------------------------------------------------------------
    print("Loading cached features…")
    id_feats    = np.load(CACHE_DIR / f"coda_normal_{548}.npy")
    safe_feats  = np.load(CACHE_DIR / f"coda_safe_{3088}.npy")
    fatal_feats = np.load(CACHE_DIR / f"coda_fatal_{1248}.npy")

    print("Re-running CODA split for image paths…")
    splits      = split_coda(args.coda_dir)
    safe_paths  = splits["safe"]
    fatal_paths = splits["fatal"]

    # ------------------------------------------------------------------
    # 2. Factor Analysis
    # ------------------------------------------------------------------
    print(f"FactorAnalysis K={args.n_factors}…")
    fa           = FactorAnalysis(n_components=args.n_factors, random_state=42, max_iter=500)
    id_scores    = fa.fit_transform(id_feats)
    safe_scores  = fa.transform(safe_feats)
    fatal_scores = fa.transform(fatal_feats)

    # ------------------------------------------------------------------
    # 3. Danger ratios
    # ------------------------------------------------------------------
    ratios           = danger_ratios(id_scores, safe_scores, fatal_scores, args.tail_q)
    ranked_factors   = np.argsort(ratios)[::-1]

    print("\nAll factors by danger ratio:")
    for rank, k in enumerate(ranked_factors):
        print(f"  #{rank+1}  Factor {k}  ratio={ratios[k]:.2f}x")

    # ------------------------------------------------------------------
    # 4. Inspect top-N most dangerous factors
    # ------------------------------------------------------------------
    for rank in range(min(args.top_factors, args.n_factors)):
        factor_idx = int(ranked_factors[rank])
        print(f"\nInspecting Factor {factor_idx} (rank #{rank+1}, danger={ratios[factor_idx]:.1f}×)…")

        # Fatal: highest activation
        fatal_top_idx    = np.argsort(fatal_scores[:, factor_idx])[::-1][:args.top_n]
        fatal_top_scores = fatal_scores[fatal_top_idx, factor_idx].tolist()
        fatal_top_paths  = [fatal_paths[i] for i in fatal_top_idx]

        # Safe: lowest activation (most opposite end of this factor)
        safe_bot_idx    = np.argsort(safe_scores[:, factor_idx])[:args.top_n]
        safe_bot_scores = safe_scores[safe_bot_idx, factor_idx].tolist()
        safe_bot_paths  = [safe_paths[i] for i in safe_bot_idx]

        print(f"  Fatal top scores: {[f'{s:.2f}' for s in fatal_top_scores]}")
        print(f"  Safe  bot scores: {[f'{s:.2f}' for s in safe_bot_scores]}")

        plot_factor_grid(
            safe_bot_paths, fatal_top_paths,
            safe_bot_scores, fatal_top_scores,
            factor_idx, ratios[factor_idx],
            args.top_n,
        )


if __name__ == "__main__":
    main()
