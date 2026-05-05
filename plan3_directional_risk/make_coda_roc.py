"""
Generate publication-quality ROC overlay: EVT NLL, KNN, Mahalanobis on the
CODA safe-vs-fatal task (ViT-B/16, K=5, seed 42).

This produces the figure referenced from Chapter 4 of the thesis as
fig:coda-roc.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_curve, roc_auc_score

sys.path.insert(0, "/Users/vittoriogaravelli/GitHub/GitHub/tesi")
from plan3_directional_risk.eval_utils import (
    load_coda_features,
    fit_per_factor_gpd,
    evt_nll,
    knn_score,
    mahalanobis_diag,
)
from plan3_directional_risk.thesis_style import (
    apply, style_ax, legend as style_legend,
    C_FATAL, C_SAFE, C_ID,
)
apply()

# ── load ─────────────────────────────────────────────────────────────────────
print("Loading CODA features...")
id_feats, safe_feats, fatal_feats = load_coda_features()

# ── factor analysis (K=5, seed=42) ────────────────────────────────────────────
print("Fitting Factor Analysis (K=5)...")
fa = FactorAnalysis(n_components=5, random_state=42, max_iter=500)
fa.fit(id_feats)
id_sc    = fa.transform(id_feats)
safe_sc  = fa.transform(safe_feats)
fatal_sc = fa.transform(fatal_feats)

# ── EVT NLL ──────────────────────────────────────────────────────────────────
print("Fitting GPD and computing EVT NLL...")
gpd_params = fit_per_factor_gpd(id_sc, q=0.90)
safe_evt  = evt_nll(safe_sc,  gpd_params)
fatal_evt = evt_nll(fatal_sc, gpd_params)

# ── Mahalanobis (diagonal) ────────────────────────────────────────────────────
mu    = id_feats.mean(axis=0)
sigma = id_feats.std(axis=0)
safe_maha  = mahalanobis_diag(safe_feats,  mu, sigma)
fatal_maha = mahalanobis_diag(fatal_feats, mu, sigma)

# ── KNN k=50 ──────────────────────────────────────────────────────────────────
print("Computing KNN scores (k=50)...")
safe_knn  = knn_score(safe_feats,  id_feats, k=50)
fatal_knn = knn_score(fatal_feats, id_feats, k=50)

# ── ROC curves ───────────────────────────────────────────────────────────────
labels = np.concatenate([np.zeros(len(safe_evt)), np.ones(len(fatal_evt))])

methods = [
    ("EVT NLL",                np.concatenate([safe_evt,  fatal_evt]),  C_FATAL, "-",  2.6),
    ("KNN ($k{=}50$)",         np.concatenate([safe_knn,  fatal_knn]),  C_SAFE,  "--", 1.8),
    ("Mahalanobis (diag.)",    np.concatenate([safe_maha, fatal_maha]), C_ID,    ":",  1.8),
]

fig, ax = plt.subplots(figsize=(5.6, 5.0))

for name, scores, color, ls, lw in methods:
    fpr, tpr, _ = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)
    ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw,
            label=f"{name}  (AUROC {auc:.3f})")
    print(f"{name}: AUROC = {auc:.4f}")

ax.plot([0, 1], [0, 1], color="#BBBBBB", linewidth=0.8, linestyle="-")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 1.0)
ax.set_xlabel("False positive rate (safe-OOD flagged as fatal)")
ax.set_ylabel("True positive rate (fatal-OOD detected)")
ax.set_title("CODA: safe-vs-fatal ROC (ViT-B/16, $K{=}5$)")
style_ax(ax)
style_legend(ax, loc="lower right", frameon=False)

out_pdf = "/Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/coda_roc.pdf"
out_png = "/Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/coda_roc.png"
plt.tight_layout()
plt.savefig(out_pdf, bbox_inches="tight")
plt.savefig(out_png, dpi=200, bbox_inches="tight")
print(f"Wrote {out_pdf}")
print(f"Wrote {out_png}")
