"""
Generate publication-quality figure illustrating one-sided vs two-sided
(polarity-aware) GPD fitting for OOD detection.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from scipy.stats import genpareto

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plan3_directional_risk.src._paths import FIGURES_DIR
from plan3_directional_risk.src.thesis_style import (
    apply, style_ax, legend as style_legend,
    C_FATAL, C_SAFE, C_ID, C_THRESH, C_MISSED, C_TEXT,
    ALPHA_FILL, ALPHA_HIST,
)
apply()

# ── reproducible synthetic data ──────────────────────────────────────────────
rng = np.random.default_rng(42)
n_id = 3000
id_scores = rng.normal(0, 1, n_id)

# thresholds
q_upper = np.percentile(id_scores, 90)
q_lower = np.percentile(id_scores, 10)

# GPD tail density approximation via actual GPD fit
# upper tail exceedances
exc_upper = id_scores[id_scores > q_upper] - q_upper
xi_u, _, sigma_u = genpareto.fit(exc_upper, floc=0)

# lower tail exceedances (flip sign)
exc_lower = -(id_scores[id_scores < q_lower] - q_lower)  # positive exceedances
xi_l, _, sigma_l = genpareto.fit(exc_lower, floc=0)

# smooth ID density via KDE
kde = stats.gaussian_kde(id_scores, bw_method=0.25)
x_grid = np.linspace(-4.5, 4.5, 600)
id_density = kde(x_grid)

# GPD tail density curves (scaled so they blend visually with the KDE)
x_upper_tail = np.linspace(q_upper, 4.5, 300)
gpd_upper = genpareto.pdf(x_upper_tail - q_upper, xi_u, loc=0, scale=sigma_u)
# normalise so the GPD density at the threshold matches the KDE there
scale_u = kde(np.array([q_upper]))[0] / genpareto.pdf(0, xi_u, loc=0, scale=sigma_u)
gpd_upper_scaled = gpd_upper * scale_u

x_lower_tail = np.linspace(-4.5, q_lower, 300)
gpd_lower = genpareto.pdf(-(x_lower_tail - q_lower), xi_l, loc=0, scale=sigma_l)
scale_l = kde(np.array([q_lower]))[0] / genpareto.pdf(0, xi_l, loc=0, scale=sigma_l)
gpd_lower_scaled = gpd_lower * scale_l

# ── helper: draw one panel ────────────────────────────────────────────────────
def draw_panel(ax, two_sided: bool, label: str, title: str):
    # --- histogram ---
    ax.hist(id_scores, bins=55, density=True, color=C_ID,
            alpha=ALPHA_HIST, linewidth=0, zorder=1)
    style_ax(ax)

    # --- KDE curve ---
    ax.plot(x_grid, id_density, color=C_ID, linewidth=1.6,
            label="ID distribution", zorder=3)

    # --- upper tail shading ---
    ax.fill_between(x_upper_tail, 0, gpd_upper_scaled,
                    color=C_FATAL, alpha=ALPHA_FILL + 0.05, zorder=2)
    ax.plot(x_upper_tail, gpd_upper_scaled,
            color=C_FATAL, linewidth=1.4,
            label="GPD fit (upper tail)", zorder=4)

    # --- lower tail shading (two-sided only) ---
    if two_sided:
        ax.fill_between(x_lower_tail, 0, gpd_lower_scaled,
                        color=C_FATAL, alpha=ALPHA_FILL + 0.05, zorder=2)
        ax.plot(x_lower_tail, gpd_lower_scaled,
                color=C_FATAL, linewidth=1.4, linestyle="--",
                label="GPD fit (lower tail)", zorder=4)

    # --- threshold lines ---
    y_max = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 0.45
    ax.axvline(q_upper, color=C_THRESH, linewidth=0.9,
               linestyle="--", zorder=3, label=r"Tail threshold ($\tau$)")
    if two_sided:
        ax.axvline(q_lower, color=C_THRESH, linewidth=0.9,
                   linestyle=":", zorder=3)

    # recompute y_max after drawing
    ax.set_ylim(0, None)
    y_top = ax.get_ylim()[1]

    # --- test points ---
    # Fatal OOD type A: upper tail (always visible / scored high)
    pt_A_x = q_upper + 1.2
    pt_A_y = kde(np.array([pt_A_x]))[0] * 0.35
    ax.plot(pt_A_x, pt_A_y, marker="*", markersize=13,
            color=C_FATAL, zorder=6, linestyle="none",
            label="Fatal OOD (upper tail)")
    ax.annotate("Fatal A\n(flagged)", xy=(pt_A_x, pt_A_y),
                xytext=(pt_A_x + 0.45, pt_A_y + y_top * 0.12),
                fontsize=7.5, color=C_TEXT,
                arrowprops=dict(arrowstyle="-|>", color=C_FATAL,
                                lw=0.8, mutation_scale=8),
                ha="left")

    # Fatal OOD type B: lower tail
    pt_B_x = q_lower - 1.1
    pt_B_y = kde(np.array([pt_B_x]))[0] * 0.35
    if two_sided:
        marker_color = C_FATAL
        b_label = "Fatal OOD (lower tail, flagged)"
        annotation = "Fatal B\n(flagged)"
    else:
        marker_color = C_MISSED
        b_label = "Fatal OOD (lower tail, MISSED)"
        annotation = "Fatal B\n(MISSED!)"

    ax.plot(pt_B_x, pt_B_y, marker="*", markersize=13,
            color=marker_color, zorder=6, linestyle="none",
            label=b_label)
    ax.annotate(annotation, xy=(pt_B_x, pt_B_y),
                xytext=(pt_B_x - 0.5, pt_B_y + y_top * 0.12),
                fontsize=7.5, color=C_TEXT,
                arrowprops=dict(arrowstyle="-|>", color=marker_color,
                                lw=0.8, mutation_scale=8),
                ha="right")

    # Safe OOD: bulk region
    pt_S_x = 0.3
    pt_S_y = kde(np.array([pt_S_x]))[0] * 0.95
    ax.plot(pt_S_x, pt_S_y, marker="o", markersize=9,
            color=C_SAFE, zorder=6, linestyle="none",
            label="Safe OOD (bulk, ignored)")
    ax.annotate("Safe OOD\n(low score)", xy=(pt_S_x, pt_S_y),
                xytext=(pt_S_x + 1.2, pt_S_y + y_top * 0.05),
                fontsize=7.5, color=C_TEXT,
                arrowprops=dict(arrowstyle="-|>", color=C_SAFE,
                                lw=0.8, mutation_scale=8),
                ha="left")

    # --- caption below x-axis ---
    if not two_sided:
        caption = r"AUROC $\downarrow$ when fatal mass is in lower tail"
    else:
        caption = r"Both tails model fatal deviation correctly"
    ax.set_xlabel(caption, fontsize=9, labelpad=6,
                  color="#333333", style="italic")

    # --- axes labels and panel label ---
    ax.set_ylabel("Density", fontsize=10)
    ax.set_xlim(-4.8, 4.8)

    # panel label top-left
    ax.text(0.02, 0.97, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", ha="left")

    # title
    ax.set_title(title, fontsize=10, pad=7)

    # legend
    style_legend(ax, loc="upper right")

    # x-axis label (shared concept)
    # handled as a shared xlabel below


# ── build figure ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4),
                         constrained_layout=True)

draw_panel(axes[0], two_sided=False,
           label="(a)",
           title="One-Sided GPD (Upper Tail Only)")
draw_panel(axes[1], two_sided=True,
           label="(b)",
           title="Two-Sided GPD (Polarity-Aware)")

# shared x-axis descriptor as a super-xlabel via fig.supxlabel
fig.supxlabel("Factor score", fontsize=10, y=-0.01)

# ── save ─────────────────────────────────────────────────────────────────────
base = str(FIGURES_DIR / "polarity_intuition")
fig.savefig(base + ".pdf", dpi=300, bbox_inches="tight")
fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
print(f"Saved {base}.pdf and {base}.png")
