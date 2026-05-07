"""
coda_ht.py — Heffernan-Tawn conditional extremes in the K-factor latent space.

Extends the 2D H-T proof (directional_risk.py) to K factors on real CODA data.

The baseline EVT NLL scores each factor independently (assumes tail independence).
This script replaces that independence assumption with the actual conditional
tail structure learned from ID data.

For K=5 factors: 20 directed pairs (i→j), each with its own H-T model:
  X_j | X_i = x  ~  a_ij * x + |x|^b_ij * Z_ij,   Z_ij ~ N(μ_ij, σ_ij²)

Three scores compared:
  Baseline  : marginal EVT NLL  (independence assumption, current best)
  H-T pure  : sum of H-T conditional NLL over extreme factors only
  H-T hybrid: Baseline + H-T pure  (marginal body + joint tail)

All margins transformed to Laplace scale via the ID empirical CDF before fitting,
following the standard H-T procedure (Heffernan & Tawn 2004).

Usage:
    python plan3_directional_risk/coda_ht.py
    python plan3_directional_risk/coda_ht.py --n-factors 5 --q-threshold 0.90
    python plan3_directional_risk/coda_ht.py --refit   # ignore pickle cache
"""

from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats, optimize
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

OUT_DIR = FIGURES_DIR


# ---------------------------------------------------------------------------
# Feature loading
# ---------------------------------------------------------------------------

def load_coda_features() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    results = {}
    for tag in ("normal", "safe", "fatal"):
        candidates = [
            p for p in CACHE_DIR.glob(f"coda_{tag}_*.npy")
            if p.stem.replace(f"coda_{tag}_", "").isdigit()
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No cache for coda_{tag}. Run coda_pipeline.py first."
            )
        results[tag] = np.load(sorted(candidates)[-1])
    return results["normal"], results["safe"], results["fatal"]


# ---------------------------------------------------------------------------
# Margin transformation
# ---------------------------------------------------------------------------

def id_to_laplace(id_scores: np.ndarray) -> np.ndarray:
    """
    Transform ID factor scores to Laplace margins via the empirical CDF.
    Uses mid-ranks to handle ties; clipped to avoid ±∞.
    """
    n, K = id_scores.shape
    out  = np.empty_like(id_scores)
    for k in range(K):
        ranks = stats.rankdata(id_scores[:, k]) / (n + 1)
        ranks = np.clip(ranks, 1e-6, 1 - 1e-6)
        out[:, k] = np.where(
            ranks < 0.5,
            np.log(2 * ranks),
            -np.log(2 * (1 - ranks)),
        )
    return out


def test_to_laplace(test_scores: np.ndarray, id_sorted: np.ndarray) -> np.ndarray:
    """
    Map test factor scores to Laplace margins using the ID ECDF.
    id_sorted : shape (n_id, K), each column pre-sorted ascending.
    """
    n_test, K = test_scores.shape
    n_id = id_sorted.shape[0]
    out  = np.empty_like(test_scores)
    for k in range(K):
        idx  = np.searchsorted(id_sorted[:, k], test_scores[:, k], side="right")
        p    = np.clip(idx / n_id, 1e-6, 1 - 1e-6)
        out[:, k] = np.where(
            p < 0.5,
            np.log(2 * p),
            -np.log(2 * (1 - p)),
        )
    return out


# ---------------------------------------------------------------------------
# H-T pair model
# ---------------------------------------------------------------------------

@dataclass
class HTPair:
    cond_dim:   int      # i  — conditioning variable
    target_dim: int      # j  — variable being modelled
    a:          float    # location dependence parameter
    b:          float    # scale dependence parameter
    mu_z:       float    # mean of Gaussian residuals
    sigma_z:    float    # std of Gaussian residuals
    threshold:  float    # Laplace threshold on dim i
    n_exc:      int      # number of exceedances used
    converged:  bool


def _fit_one_pair(
    x_cond:   np.ndarray,   # Laplace-transformed conditioning dim
    x_target: np.ndarray,   # Laplace-transformed target dim
    threshold: float,
    i: int, j: int,
) -> HTPair:
    """
    Fit H-T model for X_target | X_cond > threshold.

    Objective: MLE for (a, b, μ_Z, σ_Z) where
        X_target = a * X_cond + |X_cond|^b * Z,  Z ~ N(μ, σ²)

    Includes the Jacobian term to get correct MLE on the Z scale.
    Uses a grid of starting points and Nelder-Mead; returns the global best.
    """
    mask   = x_cond > threshold
    x_exc  = x_cond[mask]
    y_exc  = x_target[mask]
    n_exc  = int(mask.sum())

    DEFAULT = HTPair(i, j, 0.0, 0.0, 0.0, 1.0, threshold, n_exc, False)
    if n_exc < 15:
        return DEFAULT

    def nll(params):
        a, b, mu_z, sigma_z = params
        if sigma_z <= 0 or not (-1.0 < a < 1.0):
            return 1e12
        x_pow = np.clip(np.abs(x_exc) ** b, 1e-10, None)
        z = (y_exc - a * x_exc) / x_pow
        return (
            0.5 * n_exc * np.log(2 * np.pi * sigma_z ** 2)
            + np.sum((z - mu_z) ** 2) / (2 * sigma_z ** 2)
            + np.sum(np.log(x_pow))   # Jacobian for Z → Y change of variables
        )

    best_result = None
    best_val    = np.inf
    for a0 in [-0.1, 0.0, 0.1, 0.3]:
        for b0 in [0.0, 0.3, 0.5]:
            try:
                res = optimize.minimize(
                    nll, x0=[a0, b0, 0.0, 1.0],
                    method="Nelder-Mead",
                    options={"maxiter": 8000, "xatol": 1e-7, "fatol": 1e-7},
                )
                if res.fun < best_val:
                    best_val    = res.fun
                    best_result = res
            except Exception:
                continue

    if best_result is None or not best_result.success:
        return DEFAULT

    a, b, mu_z, sigma_z = best_result.x
    return HTPair(i, j, float(a), float(b), float(mu_z),
                  float(abs(sigma_z)), threshold, n_exc, True)


# ---------------------------------------------------------------------------
# Full K-factor H-T model
# ---------------------------------------------------------------------------

@dataclass
class HTModel:
    K:         int
    q:         float
    pairs:     dict   # (i, j) -> HTPair
    thresholds: np.ndarray   # shape (K,) in Laplace space
    id_sorted:  np.ndarray   # shape (n_id, K) sorted per column, for PIT


def fit_ht_model(
    id_laplace: np.ndarray,
    id_sorted:  np.ndarray,
    q:          float = 0.90,
) -> HTModel:
    K          = id_laplace.shape[1]
    thresholds = np.quantile(id_laplace, q, axis=0)
    pairs      = {}
    total      = K * (K - 1)
    done       = 0

    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            done += 1
            print(f"  Fitting pair ({i}→{j})  [{done}/{total}]…", end=" ", flush=True)
            fit = _fit_one_pair(
                id_laplace[:, i], id_laplace[:, j],
                thresholds[i], i, j,
            )
            pairs[(i, j)] = fit
            status = f"a={fit.a:.3f} b={fit.b:.3f} σ={fit.sigma_z:.3f} n_exc={fit.n_exc}"
            print(status)

    return HTModel(K=K, q=q, pairs=pairs,
                   thresholds=thresholds, id_sorted=id_sorted)


def load_or_fit_ht_model(
    id_laplace: np.ndarray,
    id_sorted:  np.ndarray,
    q:          float,
    K:          int,
    refit:      bool = False,
) -> HTModel:
    cache_path = CACHE_DIR / f"ht_model_K{K}_q{int(q*100):02d}.pkl"
    if cache_path.exists() and not refit:
        print(f"  Cache hit: {cache_path.name}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    print(f"  Fitting H-T model (K={K}, q={q})…")
    model = fit_ht_model(id_laplace, id_sorted, q)
    CACHE_DIR.mkdir(exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(model, f)
    print(f"  Saved → {cache_path.name}")
    return model


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def ht_nll_score(test_laplace: np.ndarray, model: HTModel) -> np.ndarray:
    """
    Pure H-T NLL score: for each sample, sum Gaussian NLL of H-T residuals
    over all (i→j) pairs where dimension i is above threshold.

    Points with no extreme factor score 0 (no tail information contributed).
    """
    N, K  = test_laplace.shape
    scores = np.zeros(N)

    for n in range(N):
        for i in range(K):
            if test_laplace[n, i] <= model.thresholds[i]:
                continue
            xi = test_laplace[n, i]
            for j in range(K):
                if i == j:
                    continue
                pair = model.pairs.get((i, j))
                if pair is None or not pair.converged:
                    continue
                x_pow = max(abs(xi) ** pair.b, 1e-10)
                z     = (test_laplace[n, j] - pair.a * xi) / x_pow
                # Gaussian NLL (without 0.5*log(2π) constant — same for all)
                nll = 0.5 * ((z - pair.mu_z) / pair.sigma_z) ** 2 \
                      + np.log(max(pair.sigma_z, 1e-8))
                scores[n] += nll

    return scores


def evt_nll_marginal(
    scores:     np.ndarray,
    gpd_params: list,
) -> np.ndarray:
    """Marginal EVT NLL per factor (independent baseline). Mirrors coda_pipeline.py."""
    N, total = scores.shape[0], np.zeros(scores.shape[0])
    for k, p in enumerate(gpd_params):
        if p is None:
            continue
        x     = scores[:, k]
        above = x > p["threshold"]
        nll_k = np.zeros(N)
        if above.any():
            sf = stats.genpareto.sf(x[above] - p["threshold"], p["xi"], scale=p["scale"])
            nll_k[above] = -np.log(np.clip(p["rate"] * sf, 1e-300, None))
        if (~above).any():
            n_id = len(p["sorted"])
            idx  = np.searchsorted(p["sorted"], x[~above], side="right")
            nll_k[~above] = -np.log(np.clip((n_id - idx) / n_id, 1e-6, 1.0))
        total += nll_k
    return total


def fit_marginal_gpd(id_scores: np.ndarray, q: float = 0.90) -> list:
    params = []
    for k in range(id_scores.shape[1]):
        x = id_scores[:, k]
        threshold = np.quantile(x, q)
        exc = x[x > threshold] - threshold
        if len(exc) < 10:
            params.append(None)
            continue
        xi, _, scale = stats.genpareto.fit(exc, floc=0)
        params.append({
            "xi": xi, "scale": max(scale, 1e-8),
            "threshold": threshold, "rate": float(np.mean(x > threshold)),
            "sorted": np.sort(x),
        })
    return params


# ---------------------------------------------------------------------------
# Bootstrap AUROC CI
# ---------------------------------------------------------------------------

def bootstrap_auroc_ci(
    safe_scores:  np.ndarray,
    fatal_scores: np.ndarray,
    n_bootstrap:  int   = 1000,
    alpha:        float = 0.05,
    seed:         int   = 42,
) -> tuple[float, float, float]:
    rng     = np.random.default_rng(seed)
    n_safe  = len(safe_scores)
    n_fatal = len(fatal_scores)
    labels  = np.array([0] * n_safe + [1] * n_fatal)
    point   = roc_auc_score(labels, np.concatenate([safe_scores, fatal_scores]))
    aurocs  = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        s = safe_scores[rng.integers(0, n_safe,  n_safe)]
        f = fatal_scores[rng.integers(0, n_fatal, n_fatal)]
        aurocs[i] = roc_auc_score(labels, np.concatenate([s, f]))
    lo = float(np.percentile(aurocs, 100 * alpha / 2))
    hi = float(np.percentile(aurocs, 100 * (1 - alpha / 2)))
    return point, lo, hi


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


def plot_ht_params(model: HTModel):
    """
    Two heatmaps: a_{ij} matrix and b_{ij} matrix.
    Row = conditioning dim i, Col = target dim j.
    Strong |a| → strong linear dependence in the tail.
    b near 0 → sub-linear scale growth; b near 1 → linear.
    """
    K = model.K
    A = np.full((K, K), np.nan)
    B = np.full((K, K), np.nan)
    S = np.full((K, K), np.nan)

    for (i, j), pair in model.pairs.items():
        if pair.converged:
            A[i, j] = pair.a
            B[i, j] = pair.b
            S[i, j] = pair.sigma_z

    labels = [f"F{k}" for k in range(K)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    for ax, mat, title, cmap, vrange in [
        (axes[0], A, "H-T location parameter  a\n(|a|→1: strong linear tail dependence)", "RdBu_r", (-1, 1)),
        (axes[1], B, "H-T scale parameter  b\n(b→0: tails decouple; b→1: scale with x)", "PiYG",   (-1, 1)),
        (axes[2], S, "H-T residual σ\n(lower = tighter conditional distribution)", "YlOrRd", (None, None)),
    ]:
        vmin, vmax = vrange
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(K)); ax.set_xticklabels(labels, fontsize=10)
        ax.set_yticks(range(K)); ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel("Target dim j", fontsize=10)
        ax.set_ylabel("Conditioning dim i", fontsize=10)
        ax.set_title(title, fontsize=10, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        # Diagonal = undefined
        for k in range(K):
            ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1,
                                       fill=True, color="lightgray", zorder=2))

    plt.suptitle(f"Heffernan-Tawn Model Parameters  (K={K}, q={model.q})",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, "ht_params")


def plot_score_distributions(
    safe_evt, fatal_evt,
    safe_ht,  fatal_ht,
    safe_hyb, fatal_hyb,
):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    bins = 50

    for ax, safe, fatal, title, xlabel in [
        (axes[0], safe_evt,  fatal_evt,  "Baseline: marginal EVT NLL", "EVT NLL"),
        (axes[1], safe_ht,   fatal_ht,   "H-T pure: conditional NLL",  "H-T NLL"),
        (axes[2], safe_hyb,  fatal_hyb,  "Hybrid: EVT + H-T",          "Combined NLL"),
    ]:
        ax.hist(safe,  bins=bins, density=True, alpha=0.65, color="green",
                label="Safe OOD (cones/bollards)")
        ax.hist(fatal, bins=bins, density=True, alpha=0.65, color="red",
                label="Fatal OOD (barriers/debris)")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)

    plt.suptitle("Score Distributions — CODA Driving Data", fontsize=11)
    plt.tight_layout()
    _save(fig, "ht_score_distributions")


def plot_auroc_comparison(ci_results: dict[str, tuple], n_bootstrap: int):
    names  = list(ci_results.keys())
    points = [ci_results[n][0] for n in names]
    los    = [ci_results[n][1] for n in names]
    his    = [ci_results[n][2] for n in names]
    errs   = [[p - lo for p, lo in zip(points, los)],
              [hi - p  for p, hi in zip(points, his)]]

    pal    = ["steelblue", "darkorange", "crimson"]
    colors = [pal[i % len(pal)] for i in range(len(names))]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(names))
    ax.bar(x, points, color=colors, alpha=0.75, edgecolor="black", linewidth=0.8)
    ax.errorbar(x, points, yerr=errs, fmt="none", color="black",
                capsize=6, capthick=1.5, linewidth=1.5)

    for xi, p, lo, hi in zip(x, points, los, his):
        ax.text(xi, hi + 0.007,
                f"{p:.4f}\n[{lo:.4f}, {hi:.4f}]",
                ha="center", va="bottom", fontsize=9)

    ax.axhline(points[0], color="steelblue", linestyle="--",
               linewidth=1.0, alpha=0.6, label=f"Baseline {points[0]:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("AUROC — safe vs fatal OOD", fontsize=12)
    ax.set_title(
        f"Heffernan-Tawn vs Baseline  (bootstrap 95% CI, {n_bootstrap} resamples)\n"
        "CODA: safe = cones/bollards  |  fatal = barriers/debris",
        fontsize=11, fontweight="bold",
    )
    ax.set_ylim(max(0.40, min(los) - 0.04), min(1.0, max(his) + 0.08))
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "ht_auroc")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors",   type=int,   default=5)
    parser.add_argument("--q-threshold", type=float, default=0.90,
                        help="Laplace threshold quantile for H-T exceedances")
    parser.add_argument("--n-bootstrap", type=int,   default=1000)
    parser.add_argument("--refit",       action="store_true",
                        help="Refit H-T model even if pickle cache exists")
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
    # 2. Laplace margin transformation
    # ------------------------------------------------------------------
    print("\n[3] Transforming to Laplace margins…")
    id_laplace    = id_to_laplace(id_sc)
    id_sorted     = np.sort(id_sc, axis=0)   # pre-sorted for PIT
    safe_laplace  = test_to_laplace(safe_sc,  id_sorted)
    fatal_laplace = test_to_laplace(fatal_sc, id_sorted)
    print(f"  ID Laplace: mean={id_laplace.mean():.3f}  std={id_laplace.std():.3f}")
    print(f"  Thresholds at q={args.q_threshold}: "
          f"{np.quantile(id_laplace, args.q_threshold, axis=0).round(3)}")

    # ------------------------------------------------------------------
    # 3. Fit H-T model (20 pairs, cached)
    # ------------------------------------------------------------------
    print(f"\n[4] Fitting H-T model (K={K}, q={args.q_threshold})…")
    ht_model = load_or_fit_ht_model(
        id_laplace, id_sorted, args.q_threshold, K, args.refit
    )

    converged = sum(1 for p in ht_model.pairs.values() if p.converged)
    print(f"\n  Converged pairs: {converged}/{K*(K-1)}")

    # Print parameter table
    print(f"\n  {'Pair':<8}  {'a':>7}  {'b':>7}  {'μ_Z':>7}  {'σ_Z':>7}  {'n_exc':>6}")
    print(f"  {'-'*8}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*6}")
    for (i, j), pair in sorted(ht_model.pairs.items()):
        status = "✓" if pair.converged else "✗"
        print(f"  {i}→{j}  {status}   "
              f"{pair.a:>7.3f}  {pair.b:>7.3f}  "
              f"{pair.mu_z:>7.3f}  {pair.sigma_z:>7.3f}  {pair.n_exc:>6}")

    # ------------------------------------------------------------------
    # 4. Baseline marginal EVT NLL (independent factors)
    # ------------------------------------------------------------------
    print("\n[5] Marginal EVT NLL (baseline)…")
    gpd_params  = fit_marginal_gpd(id_sc, q=0.90)
    safe_evt    = evt_nll_marginal(safe_sc,  gpd_params)
    fatal_evt   = evt_nll_marginal(fatal_sc, gpd_params)

    # ------------------------------------------------------------------
    # 5. H-T conditional NLL
    # ------------------------------------------------------------------
    print("[6] H-T conditional NLL…")
    safe_ht    = ht_nll_score(safe_laplace,  ht_model)
    fatal_ht   = ht_nll_score(fatal_laplace, ht_model)

    frac_extreme_safe  = float(np.mean(safe_ht  > 0))
    frac_extreme_fatal = float(np.mean(fatal_ht > 0))
    print(f"  Fraction of safe OOD with ≥1 extreme factor:  {frac_extreme_safe:.3f}")
    print(f"  Fraction of fatal OOD with ≥1 extreme factor: {frac_extreme_fatal:.3f}")

    # ------------------------------------------------------------------
    # 6. Hybrid score
    # ------------------------------------------------------------------
    safe_hyb  = safe_evt  + safe_ht
    fatal_hyb = fatal_evt + fatal_ht

    # ------------------------------------------------------------------
    # 7. Bootstrap AUROC CIs
    # ------------------------------------------------------------------
    print(f"\n[7] Bootstrap AUROC CIs  (n={args.n_bootstrap})…")
    ci_results: dict[str, tuple] = {}
    for name, s, f in [
        ("Baseline EVT",  safe_evt,  fatal_evt),
        ("H-T pure",      safe_ht,   fatal_ht),
        ("H-T hybrid",    safe_hyb,  fatal_hyb),
    ]:
        # H-T pure AUROC only meaningful when most points have non-zero score
        p, lo, hi = bootstrap_auroc_ci(s, f, args.n_bootstrap)
        ci_results[name] = (p, lo, hi)
        print(f"  {name:<16}: {p:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    # ------------------------------------------------------------------
    # 8. Summary
    # ------------------------------------------------------------------
    baseline_p  = ci_results["Baseline EVT"][0]
    baseline_lo = ci_results["Baseline EVT"][1]
    baseline_hi = ci_results["Baseline EVT"][2]

    print()
    print("=" * 72)
    print("H-T RESULTS — CODA driving data")
    print("=" * 72)
    print(f"  {'Method':<16}  {'AUROC':>6}  {'95% CI':>20}  {'Δ base':>8}  {'CI overlap?':>12}")
    print(f"  {'-'*16}  {'-'*6}  {'-'*20}  {'-'*8}  {'-'*12}")
    for name, (p, lo, hi) in ci_results.items():
        delta   = f"{p - baseline_p:+.4f}" if name != "Baseline EVT" else "    —  "
        if name == "Baseline EVT":
            overlap = "(reference)"
        else:
            overlaps = hi >= baseline_lo and baseline_hi >= lo
            overlap = "YES" if overlaps else "NO ***"
        print(f"  {name:<16}  {p:>6.4f}  [{lo:.4f}, {hi:.4f}]  {delta:>8}  {overlap:>12}")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 9. Figures
    # ------------------------------------------------------------------
    print("\n[8] Saving figures…")
    plot_ht_params(ht_model)
    plot_score_distributions(
        safe_evt, fatal_evt, safe_ht, fatal_ht, safe_hyb, fatal_hyb
    )
    plot_auroc_comparison(ci_results, args.n_bootstrap)

    print("\nDone.")


if __name__ == "__main__":
    main()
