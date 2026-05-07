"""
factor_stability.py — Phase 2: Factor Analysis stability across seeds.

Tests whether the danger-factor interpretation is robust or a seed artefact.

1. Fit FA(K=5) with each of 5 seeds
2. Procrustes-align loading matrices to seed=42 reference
3. Report: Tucker's congruence coefficients, danger ratio agreement
4. Variance decomposition: explained variance per factor (CODA vs proxy)
5. K monotonicity analysis

Outputs:
    factor_stability_table.{png,pdf}  — congruence + danger ratio heatmap
    variance_decomposition.{png,pdf}  — explained variance per factor

Usage:
    python plan3_directional_risk/factor_stability.py
    python plan3_directional_risk/factor_stability.py --n-factors 5 --n-seeds 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import FactorAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.eval_utils import (
    load_coda_features,
    fit_per_factor_gpd,
    factor_danger_ratios,
)
from plan3_directional_risk.src.seed_registry import SEEDS, set_seeds
from plan3_directional_risk.src.results_registry import save_result

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

OUT_DIR = FIGURES_DIR


def tucker_congruence(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tucker's congruence coefficient between columns of A and B.

    φ_ij = (a_i · b_j) / (||a_i|| ||b_j||)
    Returns K×K matrix of congruence coefficients.

    Interpretation (Lorenzo-Seva & ten Berge 2006):
        |φ| ≥ 0.95: factors are considered equal
        0.85 ≤ |φ| < 0.95: fair similarity
        |φ| < 0.85: not considered similar
    """
    norms_A = np.linalg.norm(A, axis=0, keepdims=True) + 1e-12
    norms_B = np.linalg.norm(B, axis=0, keepdims=True) + 1e-12
    return (A / norms_A).T @ (B / norms_B)


def procrustes_align(
    target: np.ndarray,
    source: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Align source loading matrix to target via Procrustes rotation.

    Returns (aligned_source, rotation_matrix).
    """
    R, _ = orthogonal_procrustes(source, target)
    return source @ R, R


def run_stability_analysis(
    id_feats: np.ndarray,
    safe_feats: np.ndarray,
    fatal_feats: np.ndarray,
    seeds: list[int],
    n_factors: int,
    tail_q: float,
) -> dict:
    """Fit FA across seeds, align, and compute stability metrics."""
    results = {
        "loadings": {},
        "danger_ratios": {},
        "congruence": {},
        "explained_variance": {},
    }

    # Reference: seed=42
    ref_seed = seeds[0]
    set_seeds(ref_seed)
    fa_ref = FactorAnalysis(n_components=n_factors, random_state=ref_seed, max_iter=500)
    fa_ref.fit(id_feats)
    ref_loadings = fa_ref.components_.T  # (D, K)

    ref_id_sc    = fa_ref.transform(id_feats)
    ref_safe_sc  = fa_ref.transform(safe_feats)
    ref_fatal_sc = fa_ref.transform(fatal_feats)
    ref_gpd = fit_per_factor_gpd(ref_id_sc, q=tail_q)
    ref_danger = factor_danger_ratios(ref_id_sc, ref_safe_sc, ref_fatal_sc, ref_gpd)
    results["danger_ratios"][ref_seed] = ref_danger
    results["explained_variance"][ref_seed] = fa_ref.noise_variance_.copy()

    for seed in seeds:
        set_seeds(seed)
        fa = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
        fa.fit(id_feats)
        loadings = fa.components_.T  # (D, K)

        # Procrustes alignment to reference
        aligned, R = procrustes_align(ref_loadings, loadings)
        results["loadings"][seed] = aligned

        # Tucker's congruence (aligned vs reference)
        cong = tucker_congruence(ref_loadings, aligned)
        results["congruence"][seed] = cong

        # Danger ratios (using aligned factors)
        id_sc    = fa.transform(id_feats) @ R
        safe_sc  = fa.transform(safe_feats) @ R
        fatal_sc = fa.transform(fatal_feats) @ R
        gpd = fit_per_factor_gpd(id_sc, q=tail_q)
        danger = factor_danger_ratios(id_sc, safe_sc, fatal_sc, gpd)
        results["danger_ratios"][seed] = danger

        results["explained_variance"][seed] = fa.noise_variance_.copy()

    return results


def run_variance_decomposition(
    id_feats: np.ndarray,
    k_values: list[int],
    seed: int = 42,
) -> dict[int, np.ndarray]:
    """Compute explained variance ratio per factor for different K values."""
    result = {}
    for K in k_values:
        set_seeds(seed)
        fa = FactorAnalysis(n_components=K, random_state=seed, max_iter=500)
        fa.fit(id_feats)
        # Compute variance explained by each factor
        loadings = fa.components_  # (K, D)
        factor_var = np.sum(loadings ** 2, axis=1)  # variance per factor
        total_var = np.sum(fa.noise_variance_) + np.sum(factor_var)
        result[K] = factor_var / total_var
    return result


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


def plot_stability(results: dict, seeds: list[int], n_factors: int):
    """Two-panel figure: congruence matrix + danger ratio consistency."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- Panel 1: Mean congruence across seeds ---
    ax = axes[0]
    # Average the diagonal congruence coefficients across seeds
    cong_diags = []
    for seed in seeds[1:]:  # skip reference (perfect agreement)
        cong = results["congruence"][seed]
        cong_diags.append(np.abs(np.diag(cong)))
    mean_diag = np.mean(cong_diags, axis=0)
    std_diag  = np.std(cong_diags, axis=0)

    x = np.arange(n_factors)
    bars = ax.bar(x, mean_diag, yerr=std_diag, color="steelblue",
                  alpha=0.75, edgecolor="black", linewidth=0.6,
                  capsize=4, error_kw={"linewidth": 1.2})
    ax.axhline(0.95, color="green", linestyle="--", linewidth=1.2,
               label="Equal (φ ≥ 0.95)")
    ax.axhline(0.85, color="orange", linestyle="--", linewidth=1.2,
               label="Fair (φ ≥ 0.85)")
    for xi, (m, s) in enumerate(zip(mean_diag, std_diag)):
        ax.text(xi, m + s + 0.01, f"{m:.3f}±{s:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Factor {k}" for k in range(n_factors)], fontsize=10)
    ax.set_ylabel("Tucker's φ (congruence)", fontsize=11)
    ax.set_title(f"Factor Stability: Congruence vs Reference (seed=42)\n"
                 f"{len(seeds)-1} seeds, Procrustes-aligned",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0.5, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # --- Panel 2: Danger ratio consistency ---
    ax2 = axes[1]
    all_danger = np.array([results["danger_ratios"][s] for s in seeds])
    mean_danger = all_danger.mean(axis=0)
    std_danger  = all_danger.std(axis=0)

    # Sort by mean danger ratio
    order = np.argsort(mean_danger)[::-1]
    colors = ["crimson" if d > 2 else "seagreen" if d < 0.5 else "silver"
              for d in mean_danger[order]]

    ax2.barh(range(n_factors), mean_danger[order], xerr=std_danger[order],
             color=colors, edgecolor="black", linewidth=0.4,
             capsize=4, error_kw={"linewidth": 1.2})
    ax2.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax2.set_yticks(range(n_factors))
    ax2.set_yticklabels([f"Factor {order[i]}" for i in range(n_factors)], fontsize=10)
    ax2.set_xlabel("Danger ratio (mean ± std across seeds)", fontsize=11)
    ax2.set_title(f"Danger Ratio Stability\n{len(seeds)} seeds",
                  fontsize=11, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    _save(fig, "factor_stability")


def plot_variance_decomposition(
    coda_var: dict[int, np.ndarray],
    proxy_var: dict[int, np.ndarray] | None = None,
):
    """Explained variance per factor across K values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, var_dict, title in [
        (axes[0], coda_var, "CODA (n_ID=548)"),
        (axes[1], proxy_var, "Proxy (n_ID=5000)") if proxy_var else (None, None, None),
    ]:
        if ax is None:
            continue
        for K in sorted(var_dict.keys()):
            ratios = var_dict[K]
            ax.plot(range(1, len(ratios)+1), ratios, "o-", markersize=5,
                    label=f"K={K}", linewidth=1.5)
        ax.set_xlabel("Factor index (sorted by variance)", fontsize=11)
        ax.set_ylabel("Fraction of total variance", fontsize=11)
        ax.set_title(f"Variance per Factor — {title}",
                     fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    if proxy_var is None:
        axes[1].text(0.5, 0.5, "Proxy features not available\n(run scale_test.py first)",
                     transform=axes[1].transAxes, ha="center", va="center",
                     fontsize=12, color="gray")
        axes[1].set_title("Proxy (n_ID=5000)", fontsize=11, fontweight="bold")

    plt.tight_layout()
    _save(fig, "variance_decomposition")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors", type=int, default=5)
    parser.add_argument("--n-seeds",   type=int, default=5)
    parser.add_argument("--tail-q",    type=float, default=0.90)
    args = parser.parse_args()

    seeds = SEEDS[:args.n_seeds]

    # ------------------------------------------------------------------
    # 1. Load features
    # ------------------------------------------------------------------
    print("[1] Loading cached CODA features…")
    id_feats, safe_feats, fatal_feats = load_coda_features()
    print(f"  ID: {id_feats.shape}  Safe: {safe_feats.shape}  Fatal: {fatal_feats.shape}")

    # ------------------------------------------------------------------
    # 2. Stability analysis
    # ------------------------------------------------------------------
    print(f"\n[2] Factor stability analysis ({len(seeds)} seeds)…")
    results = run_stability_analysis(
        id_feats, safe_feats, fatal_feats, seeds,
        args.n_factors, args.tail_q,
    )

    # Print summary
    print(f"\n  {'Seed':<8}  ", end="")
    for k in range(args.n_factors):
        print(f"{'φ_'+str(k):>8}", end="  ")
    print(f"  {'Top danger factors'}")
    print(f"  {'-'*8}  " + "  ".join(["-"*8]*args.n_factors) + f"  {'-'*20}")

    for seed in seeds:
        cong = results["congruence"].get(seed)
        danger = results["danger_ratios"][seed]
        top3 = np.argsort(danger)[::-1][:3]
        if cong is not None and seed != seeds[0]:
            diag = np.abs(np.diag(cong))
            print(f"  {seed:<8}  " + "  ".join(f"{d:>8.4f}" for d in diag) +
                  f"  {list(top3)} ({danger[top3].round(1)})")
        else:
            print(f"  {seed:<8}  " + "  ".join(["    ref."]*args.n_factors) +
                  f"  {list(top3)} ({danger[top3].round(1)})")

    # ------------------------------------------------------------------
    # 3. Variance decomposition
    # ------------------------------------------------------------------
    print(f"\n[3] Variance decomposition…")
    k_values = [5, 10, 20, 40]
    coda_var = run_variance_decomposition(id_feats, k_values)

    # Try loading proxy features for comparison
    proxy_var = None
    proxy_path = CACHE_DIR / "id_5000.npy"
    if proxy_path.exists():
        print("  Loading proxy (ImageNet-100) features for comparison…")
        proxy_feats = np.load(proxy_path)
        proxy_var = run_variance_decomposition(proxy_feats, k_values)
    else:
        print("  Proxy features not found — skipping comparison.")

    # Print K-monotonicity insight
    print("\n  K-monotonicity analysis:")
    for K in k_values:
        var = coda_var[K]
        print(f"    K={K:2d}: top factor explains {var[0]*100:.1f}%,"
              f"  last factor: {var[-1]*100:.1f}%,"
              f"  ratio top/last: {var[0]/max(var[-1],1e-8):.1f}×")

    # ------------------------------------------------------------------
    # 4. Save results + figures
    # ------------------------------------------------------------------
    print("\n[4] Saving results…")
    save_result("factor_stability", {
        "n_factors": args.n_factors,
        "seeds": seeds,
        "tail_q": args.tail_q,
    }, {
        "danger_ratios": {str(s): dr.tolist() for s, dr in results["danger_ratios"].items()},
        "congruence_diags": {
            str(s): np.abs(np.diag(c)).tolist()
            for s, c in results["congruence"].items()
        },
    })

    print("[5] Saving figures…")
    plot_stability(results, seeds, args.n_factors)
    plot_variance_decomposition(coda_var, proxy_var)

    print("\nDone.")


if __name__ == "__main__":
    main()
