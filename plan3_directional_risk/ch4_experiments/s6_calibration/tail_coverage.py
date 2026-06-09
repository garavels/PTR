"""
tail_coverage.py — Suggestion 5: a calibration metric for the tail model.

AUROC measures ranking only. For a generative tail model the natural
calibration notion is whether the posterior-predictive interval has the
coverage it claims: a nominal (1-alpha) highest-density predictive region
should contain a fraction ~ (1-alpha) of held-out in-distribution exceedances.
This is the empirical content of the C2 coverage claim and of the "within 5pp
of nominal" statement in the limitations.

Protocol (CODA ViT-B/16, K=5, q=0.90, FA seed 42):
    For each of R random 70/30 splits of the 548 ID frames and each factor,
    fit the one-sided (upper-tail) Bayesian POT on the 70% train exceedances,
    then measure the empirical coverage of the held-out 30% ID exceedances in
    the (1-alpha) HDR predictive region, for several nominal levels. Results
    are pooled over splits x factors; the tail coverage error is the mean
    |empirical - nominal|.

Classifier-calibration metrics (Brier, ECE) are deliberately not reported:
the per-factor NLL is a density/ranking score, not a calibrated probability of
the safe/fatal label, so coverage is the appropriate calibration notion here.

Output (in plan3_directional_risk/figures/):
    tail_coverage.{pdf,png}   — reliability curve, nominal vs empirical coverage

Usage:
    .venv/bin/python plan3_directional_risk/ch4_experiments/s6_calibration/tail_coverage.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.eval_utils import load_coda_features  # noqa: E402
from plan3_directional_risk.src.evt_bayes import (  # noqa: E402
    fit_per_factor_gpd_bayes,
    predictive_coverage,
)
from plan3_directional_risk.src.results_registry import save_result  # noqa: E402
from plan3_directional_risk.src.thesis_style import apply, style_ax, C_FATAL, C_THRESH  # noqa: E402
from plan3_directional_risk.src._paths import FIGURES_DIR  # noqa: E402

apply()

SEED = 42
K = 5
Q = 0.90
N_SPLITS = 50
TEST_FRAC = 0.30
N_SAMPLES = 1500
N_BURNIN = 1000
ALPHAS = [0.20, 0.15, 0.10, 0.05]


def coverage_curve(id_sc: np.ndarray) -> dict:
    """Pooled empirical coverage per nominal level over splits x factors."""
    rng = np.random.default_rng(SEED)
    n = id_sc.shape[0]
    cov = {a: [] for a in ALPHAS}
    n_test_exc = []

    for _ in range(N_SPLITS):
        perm = rng.permutation(n)
        n_test = int(round(TEST_FRAC * n))
        test_idx, train_idx = perm[:n_test], perm[n_test:]
        for k in range(K):
            train = id_sc[train_idx, k:k + 1]
            params = fit_per_factor_gpd_bayes(
                train, q=Q, min_exc=10,
                n_samples=N_SAMPLES, n_burnin=N_BURNIN, seed=SEED,
            )[0]
            if params is None:
                continue
            u = params["threshold"]
            ps = params["posterior_samples"]
            test_scores = id_sc[test_idx, k]
            test_exc = test_scores[test_scores > u] - u
            if len(test_exc) == 0:
                continue
            n_test_exc.append(len(test_exc))
            for a in ALPHAS:
                c = predictive_coverage(test_exc, ps, alpha=a)
                if not np.isnan(c):
                    cov[a].append(c)

    summary = {}
    for a in ALPHAS:
        arr = np.array(cov[a])
        summary[f"{1 - a:.2f}"] = {
            "nominal": round(1 - a, 2),
            "empirical_mean": float(arr.mean()),
            "empirical_std": float(arr.std(ddof=1)),
            "coverage_error": float(np.mean(np.abs(arr - (1 - a)))),
            "n": int(arr.size),
        }
    summary["_mean_test_exceedances"] = float(np.mean(n_test_exc))
    return summary


def make_figure(summary: dict) -> None:
    levels = [v for k, v in summary.items() if not k.startswith("_")]
    nominal = np.array([d["nominal"] for d in levels])
    emp = np.array([d["empirical_mean"] for d in levels])
    err = np.array([d["empirical_std"] for d in levels])

    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    ax.plot([0.7, 1.0], [0.7, 1.0], ls="--", color=C_THRESH, lw=1.3,
            label="perfect calibration")
    ax.errorbar(nominal, emp, yerr=err, fmt="o-", color=C_FATAL, lw=1.8,
                capsize=3, label="empirical (held-out ID)")
    ax.set_xlabel("nominal coverage $1-\\alpha$")
    ax.set_ylabel("empirical coverage (held-out ID exceedances)")
    ax.set_title("Posterior-predictive tail coverage\n(CODA ViT-B/16, $K=5$, $q=0.90$)")
    ax.set_xlim(0.74, 1.0)
    ax.set_ylim(0.74, 1.0)
    style_ax(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"tail_coverage.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    id_feats, _, _ = load_coda_features()
    fa = FactorAnalysis(n_components=K, random_state=SEED, max_iter=500)
    id_sc = fa.fit_transform(id_feats)

    summary = coverage_curve(id_sc)
    for k, v in summary.items():
        if k.startswith("_"):
            continue
        print(
            f"nominal {v['nominal']:.2f}  empirical {v['empirical_mean']:.3f} "
            f"+/- {v['empirical_std']:.3f}  |err| {v['coverage_error']:.3f}  (n={v['n']})"
        )
    print(f"mean held-out exceedances per (split, factor): "
          f"{summary['_mean_test_exceedances']:.1f}")

    make_figure(summary)
    save_result(
        "tail_coverage",
        {"K": K, "q": Q, "n_splits": N_SPLITS, "test_frac": TEST_FRAC,
         "n_samples": N_SAMPLES, "n_burnin": N_BURNIN, "alphas": ALPHAS,
         "tail": "upper", "seed": SEED},
        summary,
    )


if __name__ == "__main__":
    main()
