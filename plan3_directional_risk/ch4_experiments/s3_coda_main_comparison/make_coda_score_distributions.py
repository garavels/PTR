"""
Generate publication-quality figure: EVT NLL, KNN, and Mahalanobis score
distributions for the three CODA tiers (ViT-B/16, K=5, seed 42).
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plan3_directional_risk.src._paths import FIGURES_DIR
from plan3_directional_risk.src.eval_utils import (
    load_coda_features,
    fit_per_factor_gpd,
    evt_nll,
    knn_score,
    mahalanobis_diag,
)
from plan3_directional_risk.src.thesis_style import (
    apply, style_ax, legend as style_legend,
    C_FATAL, C_SAFE, C_ID,
    ALPHA_FILL,
)
apply()

# ── load features ─────────────────────────────────────────────────────────────
print("Loading CODA features...")
id_feats, safe_feats, fatal_feats = load_coda_features()

# ── Factor Analysis (K=5, seed=42) ───────────────────────────────────────────
print("Fitting Factor Analysis (K=5)...")
fa = FactorAnalysis(n_components=5, random_state=42, max_iter=500)
fa.fit(id_feats)
id_sc    = fa.transform(id_feats)
safe_sc  = fa.transform(safe_feats)
fatal_sc = fa.transform(fatal_feats)

# ── EVT NLL scores ────────────────────────────────────────────────────────────
print("Fitting GPD and computing EVT NLL scores...")
gpd_params = fit_per_factor_gpd(id_sc, q=0.90)
id_evt    = evt_nll(id_sc,    gpd_params)
safe_evt  = evt_nll(safe_sc,  gpd_params)
fatal_evt = evt_nll(fatal_sc, gpd_params)

# ── Mahalanobis scores ────────────────────────────────────────────────────────
mu    = id_feats.mean(axis=0)
sigma = id_feats.std(axis=0)
id_maha    = mahalanobis_diag(id_feats,    mu, sigma)
safe_maha  = mahalanobis_diag(safe_feats,  mu, sigma)
fatal_maha = mahalanobis_diag(fatal_feats, mu, sigma)

# ── KNN scores ────────────────────────────────────────────────────────────────
print("Computing KNN scores (k=50)...")
id_knn    = knn_score(id_feats,    id_feats, k=50)
safe_knn  = knn_score(safe_feats,  id_feats, k=50)
fatal_knn = knn_score(fatal_feats, id_feats, k=50)

# ── AUROC annotations ─────────────────────────────────────────────────────────
labels_sf = np.array([0] * len(safe_evt) + [1] * len(fatal_evt))
labels_sf_knn = np.array([0] * len(safe_knn) + [1] * len(fatal_knn))
auroc_evt  = roc_auc_score(labels_sf,     np.concatenate([safe_evt,  fatal_evt]))
auroc_knn  = roc_auc_score(labels_sf_knn, np.concatenate([safe_knn,  fatal_knn]))
auroc_maha = roc_auc_score(labels_sf,     np.concatenate([safe_maha, fatal_maha]))
print(f"EVT NLL AUROC (safe vs fatal): {auroc_evt:.4f}")
print(f"KNN AUROC (safe vs fatal): {auroc_knn:.4f}")
print(f"Mahalanobis AUROC (safe vs fatal): {auroc_maha:.4f}")


def plot_kde_panel(ax, id_s, safe_s, fatal_s, title, auroc, show_ylabel=True):
    """Draw KDE curves for all three tiers on a single axis."""
    all_s = np.concatenate([id_s, safe_s, fatal_s])
    lo = float(np.percentile(all_s, 5))
    hi = float(np.percentile(all_s, 99))
    x_grid = np.linspace(lo, hi, 500)

    styles = [
        (id_s,    C_ID,    "solid",    "Normal (ID)"),
        (safe_s,  C_SAFE,  "dashed",   "Safe OOD"),
        (fatal_s, C_FATAL, "dashdot",  "Fatal OOD"),
    ]

    for scores, color, ls, label in styles:
        bw = 1.06 * np.std(scores) * len(scores) ** (-1 / 5)
        bw_factor = max(bw / np.std(scores), 0.15)
        kde = gaussian_kde(scores, bw_method=bw_factor)
        density = kde(x_grid)
        ax.plot(x_grid, density, color=color, linestyle=ls,
                linewidth=1.6, label=label)
        ax.fill_between(x_grid, 0, density, color=color, alpha=ALPHA_FILL)

    ax.set_title(title, fontsize=10, pad=7)
    ax.set_xlabel("Score", fontsize=10)
    if show_ylabel:
        ax.set_ylabel("Density", fontsize=10)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, None)

    auroc_str = f"AUROC (Safe vs Fatal): {auroc:.3f}"
    ax.text(0.97, 0.95, auroc_str,
            transform=ax.transAxes,
            fontsize=8, ha="right", va="top",
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FAFAFA",
                      ec="#cccccc", lw=0.7, alpha=0.9))

    style_ax(ax)
    style_legend(ax, loc="upper left")


# ── figure ───────────────────────────────────────────────────────────────────
fig, (ax_evt, ax_knn, ax_maha) = plt.subplots(1, 3, figsize=(12, 3.5),
                                               constrained_layout=True)

plot_kde_panel(ax_evt,  id_evt,  safe_evt,  fatal_evt,
               "EVT NLL Score Distribution",   auroc_evt,  show_ylabel=True)
plot_kde_panel(ax_knn,  id_knn,  safe_knn,  fatal_knn,
               r"KNN ($k=50$) Score Distribution", auroc_knn,  show_ylabel=False)
plot_kde_panel(ax_maha, id_maha, safe_maha, fatal_maha,
               "Mahalanobis Score Distribution", auroc_maha, show_ylabel=False)

# ── save ─────────────────────────────────────────────────────────────────────
base = str(FIGURES_DIR / "coda_score_distributions")
fig.savefig(base + ".pdf", dpi=300, bbox_inches="tight")
fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
print(f"Saved {base}.pdf and {base}.png")
