"""
Generate publication-quality figure: CODA dataset tier structure overview.
Two sub-panels: bar chart of split sizes (left) + semantic tier definitions (right).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plan3_directional_risk.src._paths import FIGURES_DIR
from plan3_directional_risk.src.thesis_style import (
    apply, style_ax,
    C_FATAL, C_SAFE, C_ID,
)
apply()

# ── data ─────────────────────────────────────────────────────────────────────
tiers  = ["Normal (ID)", "Safe OOD", "Fatal OOD"]
counts = [548, 3088, 1248]
colors = [C_ID, C_SAFE, C_FATAL]

# ── figure ───────────────────────────────────────────────────────────────────
fig, (ax_bar, ax_text) = plt.subplots(1, 2, figsize=(7, 3.5),
                                      constrained_layout=True)

# ── left panel: horizontal bar chart ─────────────────────────────────────────
bars = ax_bar.barh(tiers, counts, color=colors, height=0.5, edgecolor="none")

# bar count labels on the right side of each bar
for bar, count in zip(bars, counts):
    ax_bar.text(
        bar.get_width() + 40,
        bar.get_y() + bar.get_height() / 2,
        f"{count:,}",
        va="center", ha="left",
        fontsize=9, color="#333333",
    )

ax_bar.set_xlabel("Number of frames", fontsize=10)
ax_bar.set_title("Dataset Split", fontsize=10, pad=7)
ax_bar.tick_params(left=False)
ax_bar.set_yticks(range(len(tiers)))
ax_bar.set_yticklabels(tiers, fontsize=9)
ax_bar.set_xlim(0, max(counts) * 1.22)
ax_bar.spines["left"].set_visible(False)
ax_bar.xaxis.set_tick_params(width=0.6)
style_ax(ax_bar)

# ── right panel: semantic tier definitions ────────────────────────────────────
ax_text.axis("off")

title_y = 0.93
ax_text.text(
    0.05, title_y,
    "Semantic Tier Definitions",
    transform=ax_text.transAxes,
    fontsize=10, fontweight="bold", va="top", ha="left",
    color="#222222",
)

bullet_data = [
    (C_ID,    "Normal (ID):", "Standard road agents\n(cars, buses, pedestrians, cyclists)"),
    (C_SAFE,  "Safe OOD:",    "Unusual but low-risk objects\n(cones, bollards, strollers, barriers)"),
    (C_FATAL, "Fatal OOD:",   "Hazardous / obstructing objects\n(animals, debris, concrete blocks, tyres)"),
]

row_y = [0.70, 0.44, 0.18]
for (color, label, desc), y in zip(bullet_data, row_y):
    # coloured bullet circle via matplotlib patch
    circ = mpatches.Circle((0.08, y - 0.025), radius=0.025,
                  transform=ax_text.transAxes,
                  color=color, zorder=3, clip_on=False)
    ax_text.add_patch(circ)
    # tier label (bold, coloured)
    ax_text.text(
        0.17, y,
        label,
        transform=ax_text.transAxes,
        fontsize=9, fontweight="bold", va="top", ha="left",
        color=color,
    )
    # description (normal weight, dark grey)
    ax_text.text(
        0.17, y - 0.095,
        desc,
        transform=ax_text.transAxes,
        fontsize=8.5, va="top", ha="left",
        color="#444444",
        linespacing=1.4,
    )

# ── save ─────────────────────────────────────────────────────────────────────
base = str(FIGURES_DIR / "coda_dataset_overview")
fig.savefig(base + ".pdf", dpi=300, bbox_inches="tight")
fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
print(f"Saved {base}.pdf and {base}.png")
