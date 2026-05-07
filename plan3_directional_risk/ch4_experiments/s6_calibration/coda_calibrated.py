"""
coda_calibrated.py — EVT calibration improvements over the baseline.

Three layered calibration steps, each building on the last:

  Baseline  : fixed q=0.90, MLE estimator, uniform factor weights
  Variant A : per-factor threshold selection (KS goodness-of-fit sweep)
  Variant B : A + PWM (L-moments) GPD estimator — more robust for small n
  Variant C : B + ξ-magnitude factor weighting — concentrates signal in
              factors with the most structured tails (leakage-free)

Each variant is bootstrap-evaluated (1000 resamples, 95% CI).
The script also outputs MEF diagnostic plots per factor so you can see
where the GPD approximation is actually valid.

Usage:
    python plan3_directional_risk/coda_calibrated.py
    python plan3_directional_risk/coda_calibrated.py --n-factors 5 --n-bootstrap 2000
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

OUT_DIR = FIGURES_DIR

Q_CANDIDATES = [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96]
MIN_EXCEEDANCES = 25   # minimum exceedances to attempt a GPD fit


# ---------------------------------------------------------------------------
# Feature loading
# ---------------------------------------------------------------------------

def load_coda_features() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    results = {}
    for tag in ("normal", "safe", "fatal"):
        # Match only plain feature files: coda_{tag}_{digits}.npy
        # Exclude derived caches: *_logits_*, *_brightness_*, etc.
        candidates = [
            p for p in CACHE_DIR.glob(f"coda_{tag}_*.npy")
            if p.stem.replace(f"coda_{tag}_", "").isdigit()
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No cache file for coda_{tag}. Run coda_pipeline.py first."
            )
        results[tag] = np.load(sorted(candidates)[-1])
    return results["normal"], results["safe"], results["fatal"]


# ---------------------------------------------------------------------------
# GPD estimators
# ---------------------------------------------------------------------------

def gpd_mle(exc: np.ndarray) -> tuple[float, float]:
    """Maximum likelihood. Efficient but unstable for n < 50."""
    xi, _, scale = stats.genpareto.fit(exc, floc=0)
    return float(xi), float(max(scale, 1e-8))


def gpd_pwm(exc: np.ndarray) -> tuple[float, float]:
    """
    L-moments / probability-weighted moments estimator (Hosking & Wallis 1987).
    More robust than MLE when exceedance count is small (n < 100).

    For GPD(ξ, σ):
      l1 = σ/(1-ξ)                     (L-mean)
      l2 = σ / ((2-ξ)(1-ξ))            (L-scale)

    Inverting: ξ = 2 - l1/l2,  σ = l1*(1-ξ)

    Sample estimates (unbiased):
      b0 = x̄
      b1 = (1/(n(n-1))) Σᵢ i·x_(i)     (ascending order statistics, 0-indexed)
      l2 = 2b1 - b0
    """
    x = np.sort(exc)
    n = len(x)
    if n < 4:
        return gpd_mle(exc)
    b0 = x.mean()
    b1 = float(np.dot(np.arange(n), x)) / (n * (n - 1))
    l2 = 2.0 * b1 - b0
    if l2 <= 0 or abs(l2) < 1e-12:
        return 0.0, max(b0, 1e-8)
    xi    = 2.0 - b0 / l2
    scale = b0 * (1.0 - xi)
    if scale <= 0:
        return 0.0, max(b0, 1e-8)
    return float(xi), float(max(scale, 1e-8))


# ---------------------------------------------------------------------------
# Per-factor threshold selection
# ---------------------------------------------------------------------------

def select_threshold(
    x: np.ndarray,
    q_candidates: list[float] = Q_CANDIDATES,
    min_exc: int = MIN_EXCEEDANCES,
    estimator_fn=gpd_mle,
) -> float:
    """
    Sweep candidate threshold quantiles and return the one with the best
    KS goodness-of-fit against the fitted GPD.

    Maximising the KS p-value picks the threshold where the GPD approximation
    is most consistent with the data. Ties in p-value are broken by lower q
    (more exceedances = more power = better calibration).
    """
    best_q = 0.90   # fallback
    best_p = -1.0

    for q in sorted(q_candidates):
        threshold = np.quantile(x, q)
        exc = x[x > threshold] - threshold
        if len(exc) < min_exc:
            continue
        try:
            xi, scale = estimator_fn(exc)
        except Exception:
            continue
        _, p = stats.kstest(exc, lambda z: stats.genpareto.cdf(z, xi, scale=scale))
        if p > best_p:
            best_p = p
            best_q = q

    return best_q


# ---------------------------------------------------------------------------
# GPD fit container
# ---------------------------------------------------------------------------

@dataclass
class FactorFit:
    xi:        float
    scale:     float
    threshold: float
    rate:      float
    sorted_id: np.ndarray
    q:         float
    estimator: str   # 'mle' | 'pwm'
    ks_p:      float = 0.0


def fit_factor(
    x_id: np.ndarray,
    q: float,
    estimator_fn,
    estimator_name: str,
) -> Optional[FactorFit]:
    threshold = np.quantile(x_id, q)
    exc = x_id[x_id > threshold] - threshold
    if len(exc) < MIN_EXCEEDANCES:
        return None
    try:
        xi, scale = estimator_fn(exc)
    except Exception:
        return None
    _, ks_p = stats.kstest(exc, lambda z: stats.genpareto.cdf(z, xi, scale=scale))
    return FactorFit(
        xi=xi, scale=scale, threshold=threshold,
        rate=float(np.mean(x_id > threshold)),
        sorted_id=np.sort(x_id),
        q=q, estimator=estimator_name, ks_p=float(ks_p),
    )


def fit_all_factors(
    id_scores:      np.ndarray,
    estimator_fn,
    estimator_name: str,
    per_factor_q:   list[float],    # one q per factor
) -> list[Optional[FactorFit]]:
    K = id_scores.shape[1]
    return [
        fit_factor(id_scores[:, k], per_factor_q[k], estimator_fn, estimator_name)
        for k in range(K)
    ]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def evt_nll_weighted(
    scores:  np.ndarray,
    fits:    list[Optional[FactorFit]],
    weights: np.ndarray,            # shape (K,), already normalised
) -> np.ndarray:
    """Weighted sum of per-factor NLL (GPD above threshold, ECDF below)."""
    N     = scores.shape[0]
    total = np.zeros(N)
    for k, fit in enumerate(fits):
        if fit is None:
            continue
        x     = scores[:, k]
        above = x > fit.threshold
        nll_k = np.zeros(N)

        if above.any():
            sf = stats.genpareto.sf(
                x[above] - fit.threshold, fit.xi, scale=fit.scale
            )
            nll_k[above] = -np.log(np.clip(fit.rate * sf, 1e-300, None))

        if (~above).any():
            n_id = len(fit.sorted_id)
            idx  = np.searchsorted(fit.sorted_id, x[~above], side="right")
            ecdf_surv = np.clip((n_id - idx) / n_id, 1e-6, 1.0)
            nll_k[~above] = -np.log(ecdf_surv)

        total += weights[k] * nll_k

    return total


def uniform_weights(K: int) -> np.ndarray:
    return np.ones(K) / K


def xi_magnitude_weights(fits: list[Optional[FactorFit]]) -> np.ndarray:
    """
    Weight factor k by |ξ_k|: factors with heavier/lighter-than-exponential
    tails carry more structured EVT signal and should dominate the score.
    Leakage-free — uses only the ID tail shape estimates.
    """
    K = len(fits)
    w = np.array([abs(f.xi) if f is not None else 0.0 for f in fits])
    total = w.sum()
    if total < 1e-12:
        return uniform_weights(K)
    return w / total


# ---------------------------------------------------------------------------
# Bootstrap AUROC CI
# ---------------------------------------------------------------------------

def bootstrap_auroc_ci(
    safe_scores:  np.ndarray,
    fatal_scores: np.ndarray,
    n_bootstrap:  int = 1000,
    alpha:        float = 0.05,
    seed:         int = 42,
) -> tuple[float, float, float, np.ndarray]:
    rng     = np.random.default_rng(seed)
    n_safe  = len(safe_scores)
    n_fatal = len(fatal_scores)
    labels  = np.array([0] * n_safe + [1] * n_fatal)
    point   = roc_auc_score(labels, np.concatenate([safe_scores, fatal_scores]))

    aurocs = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        s = safe_scores[rng.integers(0, n_safe,  n_safe)]
        f = fatal_scores[rng.integers(0, n_fatal, n_fatal)]
        aurocs[i] = roc_auc_score(labels, np.concatenate([s, f]))

    lo = float(np.percentile(aurocs, 100 * alpha / 2))
    hi = float(np.percentile(aurocs, 100 * (1 - alpha / 2)))
    return point, lo, hi, aurocs


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def compute_mef(x: np.ndarray, n_points: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """
    Empirical mean excess function: E[X - u | X > u] for a grid of u.
    For a GPD, the MEF is linear in u with slope ξ/(1-ξ).
    Linearity above a threshold confirms GPD validity.
    """
    lo = np.quantile(x, 0.50)
    hi = np.quantile(x, 0.97)
    thresholds = np.linspace(lo, hi, n_points)
    mef = np.array([
        (x[x > t] - t).mean() if np.sum(x > t) >= 5 else np.nan
        for t in thresholds
    ])
    return thresholds, mef


def plot_mef_grid(id_scores: np.ndarray, fits_by_variant: dict, title_prefix: str = ""):
    K = id_scores.shape[1]
    ncols = min(K, 5)
    nrows = (K + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = np.array(axes).flatten() if K > 1 else [axes]

    for k in range(K):
        ax  = axes[k]
        x   = id_scores[:, k]
        u, mef = compute_mef(x)
        ax.plot(u, mef, "o-", color="steelblue", markersize=4, linewidth=1.5,
                label="Empirical MEF")

        # Overlay best-fit GPD slope for each variant
        colors = {"Baseline": "gray", "A: per-q": "orange",
                  "B: PWM":   "green", "C: ξ-wt": "crimson"}
        for variant_name, fits in fits_by_variant.items():
            fit = fits[k]
            if fit is None:
                continue
            # GPD MEF is linear: E[X-t|X>t] = (σ + ξ·t)/(1-ξ)
            t_range = u[u >= fit.threshold]
            if len(t_range) == 0:
                continue
            mef_gpd = (fit.scale + fit.xi * (t_range - fit.threshold)) / (1 - fit.xi)
            ax.plot(t_range, mef_gpd, "--",
                    color=colors.get(variant_name, "black"),
                    linewidth=1.2, alpha=0.8, label=f"{variant_name} (q={fit.q:.2f})")
            ax.axvline(fit.threshold, color=colors.get(variant_name, "black"),
                       linestyle=":", alpha=0.5, linewidth=0.8)

        ax.set_title(f"Factor {k}  (n={len(x)})", fontsize=9)
        ax.set_xlabel("Threshold u", fontsize=8)
        ax.set_ylabel("E[X−u | X>u]", fontsize=8)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)

    for k in range(K, len(axes)):
        axes[k].set_visible(False)

    plt.suptitle(f"{title_prefix}Mean Excess Function — GPD linearity check",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    _save(fig, "calibrated_mef")


def plot_xi_comparison(fits_by_variant: dict, K: int):
    """Show ξ estimates per factor across calibration variants."""
    factor_labels = [f"F{k}" for k in range(K)]
    colors = {"Baseline": "steelblue", "A: per-q": "darkorange",
              "B: PWM":   "seagreen",  "C: ξ-wt": "crimson"}
    x_pos = np.arange(K)
    width = 0.2
    fig, ax = plt.subplots(figsize=(max(8, K * 2), 5))

    for i, (name, fits) in enumerate(fits_by_variant.items()):
        xis = [f.xi if f is not None else 0.0 for f in fits]
        qs  = [f.q  if f is not None else 0.90 for f in fits]
        offset = (i - (len(fits_by_variant) - 1) / 2) * width
        bars = ax.bar(x_pos + offset, xis,
                      width=width * 0.9, color=colors.get(name, "gray"),
                      alpha=0.75, edgecolor="black", linewidth=0.5, label=name)
        # Annotate with selected q
        for bar, q in zip(bars, qs):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005 * np.sign(bar.get_height()),
                    f"q={q:.2f}", ha="center", va="bottom", fontsize=6, rotation=90)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(factor_labels, fontsize=10)
    ax.set_ylabel("GPD shape parameter ξ", fontsize=12)
    ax.set_title("ξ estimates per factor across calibration variants\n"
                 "ξ > 0: heavy tail  |  ξ < 0: bounded tail  |  ξ = 0: exponential",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "calibrated_xi_comparison")


def plot_auroc_comparison(results: dict[str, tuple], n_bootstrap: int):
    """AUROC bar chart with CI for all calibration variants."""
    names  = list(results.keys())
    points = [results[n][0] for n in names]
    los    = [results[n][1] for n in names]
    his    = [results[n][2] for n in names]
    errs   = [[p - lo for p, lo in zip(points, los)],
              [hi - p  for p, hi in zip(points, his)]]

    pal = ["steelblue", "darkorange", "seagreen", "crimson"]
    colors = [pal[i % len(pal)] for i in range(len(names))]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(names))
    ax.bar(x, points, color=colors, alpha=0.75, edgecolor="black", linewidth=0.8)
    ax.errorbar(x, points, yerr=errs, fmt="none", color="black",
                capsize=6, capthick=1.5, linewidth=1.5)

    for xi, p, lo, hi in zip(x, points, los, his):
        ax.text(xi, hi + 0.006,
                f"{p:.4f}\n[{lo:.4f}, {hi:.4f}]",
                ha="center", va="bottom", fontsize=8)

    ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, alpha=0.4)
    # Mark baseline
    baseline_p = points[0]
    ax.axhline(baseline_p, color="steelblue", linestyle="--",
               linewidth=1.0, alpha=0.6, label=f"Baseline {baseline_p:.4f}")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("AUROC — safe vs fatal OOD", fontsize=12)
    ax.set_title(
        f"EVT Calibration Impact on AUROC  (bootstrap 95% CI, {n_bootstrap} resamples)\n"
        "CODA: safe = cones/bollards  |  fatal = barriers/debris",
        fontsize=11, fontweight="bold",
    )
    ax.set_ylim(max(0.4, min(los) - 0.04), min(1.0, max(his) + 0.08))
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "calibrated_auroc")


def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors",    type=int,   default=5)
    parser.add_argument("--n-bootstrap",  type=int,   default=1000)
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load features + Factor Analysis
    # ------------------------------------------------------------------
    print("[1] Loading cached CODA features…")
    id_feats, safe_feats, fatal_feats = load_coda_features()
    print(f"  ID: {id_feats.shape}  Safe: {safe_feats.shape}  Fatal: {fatal_feats.shape}")

    print(f"\n[2] FactorAnalysis: {id_feats.shape[1]}D → {args.n_factors} factors…")
    fa = FactorAnalysis(n_components=args.n_factors, random_state=42, max_iter=500)
    id_sc    = fa.fit_transform(id_feats)
    safe_sc  = fa.transform(safe_feats)
    fatal_sc = fa.transform(fatal_feats)
    K = args.n_factors

    # ------------------------------------------------------------------
    # 2. Per-factor threshold selection
    # ------------------------------------------------------------------
    print("\n[3] Per-factor threshold selection…")
    print(f"  {'Factor':<8}  {'q_baseline':>10}  {'q_selected':>10}  "
          f"{'ξ_baseline':>11}  {'ξ_selected':>11}  {'KS_p_base':>10}  {'KS_p_sel':>10}")
    print(f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*11}  {'-'*11}  {'-'*10}  {'-'*10}")

    q_fixed    = [0.90] * K
    q_selected = [
        select_threshold(id_sc[:, k], Q_CANDIDATES, MIN_EXCEEDANCES, gpd_mle)
        for k in range(K)
    ]

    for k in range(K):
        fit_base = fit_factor(id_sc[:, k], 0.90, gpd_mle, "mle")
        fit_sel  = fit_factor(id_sc[:, k], q_selected[k], gpd_mle, "mle")
        xi_b  = fit_base.xi   if fit_base else float("nan")
        xi_s  = fit_sel.xi    if fit_sel  else float("nan")
        ksp_b = fit_base.ks_p if fit_base else float("nan")
        ksp_s = fit_sel.ks_p  if fit_sel  else float("nan")
        marker = "  ← changed" if q_selected[k] != 0.90 else ""
        print(f"  {k:<8}  {0.90:>10.2f}  {q_selected[k]:>10.2f}  "
              f"{xi_b:>11.4f}  {xi_s:>11.4f}  {ksp_b:>10.4f}  {ksp_s:>10.4f}{marker}")

    # ------------------------------------------------------------------
    # 3. Fit all four variants
    # ------------------------------------------------------------------
    print("\n[4] Fitting GPD — four calibration variants…")

    fits = {
        "Baseline":  fit_all_factors(id_sc, gpd_mle, "mle", q_fixed),
        "A: per-q":  fit_all_factors(id_sc, gpd_mle, "mle", q_selected),
        "B: PWM":    fit_all_factors(id_sc, gpd_pwm, "pwm", q_selected),
        "C: ξ-wt":   fit_all_factors(id_sc, gpd_pwm, "pwm", q_selected),
    }

    # Print xi and KS-p for each variant
    print(f"\n  {'Factor':<8}", end="")
    for name in fits:
        print(f"  {name+' ξ':>12}  {'KS-p':>6}", end="")
    print()
    for k in range(K):
        print(f"  {k:<8}", end="")
        for name, flist in fits.items():
            f = flist[k]
            xi   = f.xi   if f else float("nan")
            ksp  = f.ks_p if f else float("nan")
            print(f"  {xi:>12.4f}  {ksp:>6.4f}", end="")
        print()

    # Build weights for each variant
    w_uniform = uniform_weights(K)
    w_xi      = xi_magnitude_weights(fits["C: ξ-wt"])
    print(f"\n  Uniform weights : {w_uniform.round(4)}")
    print(f"  ξ-mag weights   : {w_xi.round(4)}")

    weights_by_variant = {
        "Baseline": w_uniform,
        "A: per-q": w_uniform,
        "B: PWM":   w_uniform,
        "C: ξ-wt":  w_xi,
    }

    # ------------------------------------------------------------------
    # 4. Score and bootstrap AUROC for each variant
    # ------------------------------------------------------------------
    print(f"\n[5] Bootstrap AUROC CIs  (n={args.n_bootstrap})…")
    ci_results: dict[str, tuple] = {}

    for name in fits:
        safe_scores  = evt_nll_weighted(safe_sc,  fits[name], weights_by_variant[name])
        fatal_scores = evt_nll_weighted(fatal_sc, fits[name], weights_by_variant[name])
        p, lo, hi, _ = bootstrap_auroc_ci(safe_scores, fatal_scores, args.n_bootstrap)
        ci_results[name] = (p, lo, hi, _)
        print(f"  {name:<14}: {p:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    # ------------------------------------------------------------------
    # 5. Summary table
    # ------------------------------------------------------------------
    baseline_p  = ci_results["Baseline"][0]
    baseline_lo = ci_results["Baseline"][1]
    baseline_hi = ci_results["Baseline"][2]

    print()
    print("=" * 72)
    print("CALIBRATION SUMMARY — CODA driving data")
    print("=" * 72)
    print(f"  {'Variant':<14}  {'AUROC':>6}  {'95% CI':>20}  {'Δ base':>8}  {'CI overlap?':>12}")
    print(f"  {'-'*14}  {'-'*6}  {'-'*20}  {'-'*8}  {'-'*12}")

    for name, (p, lo, hi, _) in ci_results.items():
        delta   = f"{p - baseline_p:+.4f}" if name != "Baseline" else "    —  "
        if name == "Baseline":
            overlap = "(reference)"
        else:
            overlaps = hi >= baseline_lo and baseline_hi >= lo
            overlap = "YES" if overlaps else "NO ***"
        print(f"  {name:<14}  {p:>6.4f}  [{lo:.4f}, {hi:.4f}]  {delta:>8}  {overlap:>12}")

    best_name = max(ci_results, key=lambda n: ci_results[n][0])
    best_p    = ci_results[best_name][0]
    print()
    print(f"  Best variant : {best_name}  AUROC={best_p:.4f}  "
          f"(Δ={best_p - baseline_p:+.4f} over baseline)")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 6. Figures
    # ------------------------------------------------------------------
    print("\n[6] Saving figures…")
    plot_auroc_comparison(ci_results, args.n_bootstrap)
    plot_xi_comparison(fits, K)
    plot_mef_grid(id_sc, fits)
    print("\nDone.")


if __name__ == "__main__":
    main()
