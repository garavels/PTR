"""
Publication-quality Factor 1 inspection figure for CODA.
Shows the 8 Safe OOD images with the lowest Factor 1 scores (top row)
and the 8 Fatal OOD images with the highest Factor 1 scores (bottom row).
"""

import sys
import shutil
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from PIL import Image
from pathlib import Path
from sklearn.decomposition import FactorAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plan3_directional_risk.src.coda_pipeline import split_coda
from plan3_directional_risk.src.eval_utils import load_coda_features
from plan3_directional_risk.src.thesis_style import (
    apply,
    C_FATAL, C_SAFE,
)
from plan3_directional_risk.src._paths import FIGURES_DIR, REPO_ROOT
apply()

CODA_DIR = REPO_ROOT / "data" / "coda"
FACTOR_IDX = 1       # Factor 1 is the top danger axis for ViT-B/16
N_IMAGES   = 5       # images per row (fewer, larger thumbnails for readability)
DANGER_RATIO = 4.92  # one-sided Factor-1 danger ratio (ViT-B/16, K=5, seed 42)

# ── load features + image paths ───────────────────────────────────────────────
print("Loading CODA features and image paths...")
id_feats, safe_feats, fatal_feats = load_coda_features()

print("Getting image paths from annotations...")
splits = split_coda(CODA_DIR)
safe_paths  = splits["safe"]
fatal_paths = splits["fatal"]

# Guard: feature array length must match path list length
assert len(safe_feats)  == len(safe_paths),  \
    f"safe mismatch: {len(safe_feats)} feats vs {len(safe_paths)} paths"
assert len(fatal_feats) == len(fatal_paths), \
    f"fatal mismatch: {len(fatal_feats)} feats vs {len(fatal_paths)} paths"

# ── Factor Analysis ───────────────────────────────────────────────────────────
print("Fitting FA (K=5, seed=42)...")
fa = FactorAnalysis(n_components=5, random_state=42, max_iter=500)
fa.fit(id_feats)
safe_scores  = fa.transform(safe_feats)    # (N_safe, 5)
fatal_scores = fa.transform(fatal_feats)   # (N_fatal, 5)

safe_f1  = safe_scores[:,  FACTOR_IDX]
fatal_f1 = fatal_scores[:, FACTOR_IDX]

# ── select images ─────────────────────────────────────────────────────────────
safe_idx  = np.argsort(safe_f1)[:N_IMAGES]          # lowest Factor 1
fatal_idx = np.argsort(fatal_f1)[-N_IMAGES:][::-1]  # highest Factor 1

safe_selected  = [(safe_paths[i],  safe_f1[i])  for i in safe_idx]
fatal_selected = [(fatal_paths[i], fatal_f1[i]) for i in fatal_idx]


def load_img(path: Path):
    try:
        img = Image.open(path).convert("RGB")
        # crop to square from centre then resize
        w, h = img.size
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2,
                        (w + s) // 2, (h + s) // 2))
        img = img.resize((224, 224), Image.BICUBIC)
        return np.array(img)
    except Exception:
        return (np.ones((224, 224, 3)) * 217).astype(np.uint8)


# ── build figure ─────────────────────────────────────────────────────────────
# Layout: title (top) + label col + 8 image cols, two data rows
# We use gridspec with an extra narrow label column on the left

fig = plt.figure(figsize=(13.5, 5.5))

# outer: 3 rows — title strip, safe row, fatal row
outer = gridspec.GridSpec(
    3, 1,
    figure=fig,
    height_ratios=[0.12, 1, 1],
    hspace=0.08,
)

# ── title strip ───────────────────────────────────────────────────────────────
ax_title = fig.add_subplot(outer[0])
ax_title.axis("off")
title_str = (
    rf"Factor 1 --- Danger Ratio ${DANGER_RATIO:.1f}\times$ (ViT-B/16, $K=5$)"
    if shutil.which("pdflatex") is not None else
    f"Factor 1 \u2014 Danger Ratio {DANGER_RATIO:.1f}\u00d7  (ViT-B/16, K=5)"
)
ax_title.text(
    0.5, 0.5, title_str,
    transform=ax_title.transAxes,
    ha="center", va="center",
    fontsize=11, fontweight="bold",
)

# ── safe row ──────────────────────────────────────────────────────────────────
inner_safe = gridspec.GridSpecFromSubplotSpec(
    1, N_IMAGES + 1,
    subplot_spec=outer[1],
    wspace=0.04,
    width_ratios=[0.55] + [1] * N_IMAGES,
)

ax_label_safe = fig.add_subplot(inner_safe[0])
ax_label_safe.axis("off")
ax_label_safe.text(
    0.5, 0.5,
    "Safe OOD\n(lowest\nFactor 1)",
    transform=ax_label_safe.transAxes,
    ha="center", va="center",
    fontsize=8.5, color=C_SAFE, fontweight="bold",
    rotation=0,
)

for col, (path, score) in enumerate(safe_selected):
    ax = fig.add_subplot(inner_safe[col + 1])
    img_arr = load_img(path)
    ax.imshow(img_arr)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(C_SAFE)
        spine.set_linewidth(1.5)
        spine.set_visible(True)
    score_str = f"{score:.2f}"
    ax.set_xlabel(score_str, fontsize=7.5, color=C_SAFE,
                  labelpad=2, ha="center")

# ── horizontal separator ──────────────────────────────────────────────────────
sep_ax = fig.add_axes([0.04, 0.515, 0.94, 0.002])
sep_ax.axis("off")
sep_ax.axhline(0.5, color="#cccccc", linewidth=0.8)

# ── fatal row ─────────────────────────────────────────────────────────────────
inner_fatal = gridspec.GridSpecFromSubplotSpec(
    1, N_IMAGES + 1,
    subplot_spec=outer[2],
    wspace=0.04,
    width_ratios=[0.55] + [1] * N_IMAGES,
)

ax_label_fatal = fig.add_subplot(inner_fatal[0])
ax_label_fatal.axis("off")
ax_label_fatal.text(
    0.5, 0.5,
    "Fatal OOD\n(highest\nFactor 1)",
    transform=ax_label_fatal.transAxes,
    ha="center", va="center",
    fontsize=8.5, color=C_FATAL, fontweight="bold",
    rotation=0,
)

for col, (path, score) in enumerate(fatal_selected):
    ax = fig.add_subplot(inner_fatal[col + 1])
    img_arr = load_img(path)
    ax.imshow(img_arr)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(C_FATAL)
        spine.set_linewidth(1.5)
        spine.set_visible(True)
    score_str = f"{score:.2f}"
    ax.set_xlabel(score_str, fontsize=7.5, color=C_FATAL,
                  labelpad=2, ha="center")

# ── save ─────────────────────────────────────────────────────────────────────
base = str(FIGURES_DIR / "coda_factor1_inspect_styled")
fig.savefig(base + ".pdf", dpi=200, bbox_inches="tight")
fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
print(f"Saved {base}.pdf and {base}.png")
