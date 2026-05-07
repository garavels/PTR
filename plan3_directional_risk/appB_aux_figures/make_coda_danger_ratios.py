"""
Generate publication-quality figure: per-factor danger ratios for ViT-B/16, K=5.
Uses exact values from the backbone ablation (Phase 3b).
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plan3_directional_risk.src._paths import FIGURES_DIR
from plan3_directional_risk.src.thesis_style import (
    apply, style_ax,
    C_FATAL, C_ID, C_THRESH,
)
apply()

# ── data (ViT-B/16, K=5, from backbone ablation Phase 3b) ────────────────────
factor_labels = ["F0", "F1", "F2", "F3", "F4"]
ratios        = [0.783, 1.887, 0.630, 1.350, 1.472]

# Top-3 by ratio: F1 (1.887), F4 (1.472), F3 (1.350)
top3_indices = {1, 3, 4}

bar_colors    = [C_FATAL if i in top3_indices else C_ID
                 for i in range(len(ratios))]
label_weights = ["bold" if i in top3_indices else "normal"
                 for i in range(len(ratios))]

# ── figure ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 3.5), constrained_layout=True)

bars = ax.barh(factor_labels, ratios, color=bar_colors,
               height=0.5, edgecolor="none")

# vertical dashed reference line at ratio = 1.0
ax.axvline(1.0, color=C_THRESH, linewidth=0.9, linestyle="--", zorder=3)

# ratio value labels at the end of each bar
for bar, ratio, i in zip(bars, ratios, range(len(ratios))):
    offset = 0.03
    ax.text(
        bar.get_width() + offset,
        bar.get_y() + bar.get_height() / 2,
        f"{ratio:.2f}\u00d7",
        va="center", ha="left",
        fontsize=8.5,
        fontweight=label_weights[i],
        color="#333333",
    )

# bold y-tick labels for top-3
tick_labels = ax.get_yticklabels()
for label, i in zip(tick_labels, range(len(ratios))):
    label.set_fontweight(label_weights[i])
    label.set_color(C_FATAL if i in top3_indices else "#333333")

ax.set_xlabel(
    r"Danger Ratio (fatal / safe exceedance rate)",
    fontsize=10,
)
ax.set_title(
    r"Per-Factor Danger Ratios (ViT-B/16, $K=5$)",
    fontsize=10, pad=7,
)

ax.set_xlim(0, max(ratios) * 1.22)
ax.spines["left"].set_visible(False)
ax.tick_params(left=False)
style_ax(ax)

# ── save ─────────────────────────────────────────────────────────────────────
base = str(FIGURES_DIR / "coda_danger_ratios")
fig.savefig(base + ".pdf", dpi=300, bbox_inches="tight")
fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
print(f"Saved {base}.pdf and {base}.png")
