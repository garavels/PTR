"""
id_size_analysis.py — Phase 3a: Defensive ID size sensitivity.

Bootstrap-resamples the ID set at sizes n ∈ {100, 200, 350, 500, 548}
to test whether the EVT NLL result is stable or a consequence of the
small ID sample size.

For n < 548: resample n with replacement (proper bootstrap).
For n == 548 (full set): report the exact full-sample AUROC as the
point estimate, and bootstrap CIs from with-replacement resampling of
the same 548 points. This avoids the ~37% duplicate rate that biases
the point estimate downward when replace=True at full support.

For each n:
    - Bootstrap-resample n ID features with replacement from the 548
    - Fit FA(K=5), fit GPDs, compute EVT NLL AUROC
    - Repeat n_boot times
    - Report AUROC distribution and GPD parameter stability

Outputs:
    id_size_auroc.{png,pdf}    — AUROC vs ID size with error bands
    id_size_gpd.{png,pdf}      — GPD ξ and σ stability vs ID size

Usage:
    python plan3_directional_risk/id_size_analysis.py
    python plan3_directional_risk/id_size_analysis.py --n-boot 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.eval_utils import (
    load_coda_features,
    fit_per_factor_gpd,
    evt_nll,
    mahalanobis_diag,
    fpr_at_tpr,
)
from plan3_directional_risk.src.seed_registry import set_seeds
from plan3_directional_risk.src.results_registry import save_result

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plan3_directional_risk.src._paths import FIGURES_DIR

OUT_DIR = FIGURES_DIR


def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


def run_one_trial(
    id_feats_sub: np.ndarray,
    safe_feats: np.ndarray,
    fatal_feats: np.ndarray,
    n_factors: int,
    tail_q: float,
    seed: int,
) -> dict:
    """Run FA + GPD + scoring on a subsampled ID set."""
    fa = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
    id_sc    = fa.fit_transform(id_feats_sub)
    safe_sc  = fa.transform(safe_feats)
    fatal_sc = fa.transform(fatal_feats)

    gpd_params = fit_per_factor_gpd(id_sc, q=tail_q)
    valid_params = [p for p in gpd_params if p is not None]

    if len(valid_params) == 0:
        return {"auroc_evt": 0.5, "fpr95_evt": 1.0,
                "xi_mean": float("nan"), "xi_std": float("nan"),
                "scale_mean": float("nan"), "scale_std": float("nan"),
                "n_valid": 0}

    safe_evt  = evt_nll(safe_sc, gpd_params)
    fatal_evt = evt_nll(fatal_sc, gpd_params)

    ood_labels = np.array([0] * len(safe_feats) + [1] * len(fatal_feats))
    scores = np.concatenate([safe_evt, fatal_evt])

    auroc_evt = roc_auc_score(ood_labels, scores)
    fpr95_evt = fpr_at_tpr(scores, ood_labels)

    # Mahalanobis baseline
    mu, sigma = id_feats_sub.mean(0), id_feats_sub.std(0)
    safe_maha  = mahalanobis_diag(safe_feats, mu, sigma)
    fatal_maha = mahalanobis_diag(fatal_feats, mu, sigma)
    auroc_maha = roc_auc_score(ood_labels, np.concatenate([safe_maha, fatal_maha]))

    xis    = [p["xi"]    for p in valid_params]
    scales = [p["scale"] for p in valid_params]

    return {
        "auroc_evt": auroc_evt,
        "auroc_maha": auroc_maha,
        "fpr95_evt": fpr95_evt,
        "xi_mean": float(np.mean(xis)),
        "xi_std":  float(np.std(xis)),
        "scale_mean": float(np.mean(scales)),
        "scale_std":  float(np.std(scales)),
        "n_valid": len(valid_params),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors", type=int, default=5)
    parser.add_argument("--tail-q",    type=float, default=0.90)
    parser.add_argument("--n-boot",    type=int, default=50,
                        help="Bootstrap iterations per ID size")
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    n_sizes = [100, 200, 350, 500, 548]

    print("[1] Loading cached CODA features…")
    id_feats, safe_feats, fatal_feats = load_coda_features()
    n_total = id_feats.shape[0]
    print(f"  ID: {id_feats.shape}  Safe: {safe_feats.shape}  Fatal: {fatal_feats.shape}")

    rng = np.random.default_rng(args.seed)

    all_results = {}

    for n in n_sizes:
        is_full = (n == n_total)
        print(f"\n[2] ID size n={n} ({args.n_boot} bootstrap iterations)…")

        # For the full ID set, compute one exact-sample trial as the point
        # estimate — no duplicates, no resampling bias.
        exact_trial = None
        if is_full:
            exact_trial = run_one_trial(
                id_feats, safe_feats, fatal_feats,
                args.n_factors, args.tail_q, args.seed,
            )
            print(f"    [exact] EVT AUROC={exact_trial['auroc_evt']:.4f}"
                  f"  Maha={exact_trial['auroc_maha']:.4f}")

        trials = []
        for b in range(args.n_boot):
            # Bootstrap with replacement for CI estimation at every n.
            # At n == n_total this produces ~37% duplicates, so the
            # bootstrap mean is intentionally NOT used as the point estimate.
            idx = rng.choice(n_total, size=n, replace=True)
            sub = id_feats[idx]

            trial_seed = args.seed + b
            r = run_one_trial(sub, safe_feats, fatal_feats,
                              args.n_factors, args.tail_q, trial_seed)
            trials.append(r)
            if (b + 1) % 10 == 0:
                mean_auroc = np.mean([t["auroc_evt"] for t in trials])
                print(f"    {b+1}/{args.n_boot}  mean AUROC={mean_auroc:.4f}", end="\r", flush=True)

        print()
        aurocs = [t["auroc_evt"]  for t in trials]
        mahas  = [t["auroc_maha"] for t in trials]
        xis    = [t["xi_mean"]    for t in trials if not np.isnan(t["xi_mean"])]
        scales = [t["scale_mean"] for t in trials if not np.isnan(t["scale_mean"])]

        # Point estimate: exact trial at full n, bootstrap mean otherwise.
        evt_point  = exact_trial["auroc_evt"]  if is_full else float(np.mean(aurocs))
        maha_point = exact_trial["auroc_maha"] if is_full else float(np.mean(mahas))

        all_results[n] = {
            "auroc_evt_mean":  evt_point,
            "auroc_evt_std":   float(np.std(aurocs)),
            "auroc_evt_lo":    float(np.percentile(aurocs, 2.5)),
            "auroc_evt_hi":    float(np.percentile(aurocs, 97.5)),
            "auroc_evt_exact": exact_trial["auroc_evt"] if is_full else None,
            "auroc_maha_mean": maha_point,
            "auroc_maha_std":  float(np.std(mahas)),
            "xi_mean":         float(np.mean(xis)) if xis else float("nan"),
            "xi_std":          float(np.std(xis))  if xis else float("nan"),
            "scale_mean":      float(np.mean(scales)) if scales else float("nan"),
            "scale_std":       float(np.std(scales))  if scales else float("nan"),
            "n_boot":          len(trials),
            "point_is_exact":  is_full,
        }

        r = all_results[n]
        exact_tag = " (exact sample)" if is_full else ""
        print(f"    EVT AUROC:  {r['auroc_evt_mean']:.4f}{exact_tag}"
              f"  95%CI=[{r['auroc_evt_lo']:.4f}, {r['auroc_evt_hi']:.4f}]")
        print(f"    Maha AUROC: {r['auroc_maha_mean']:.4f}{exact_tag}")
        print(f"    Δ(EVT−Maha): {r['auroc_evt_mean'] - r['auroc_maha_mean']:+.4f}")
        print(f"    ξ: {r['xi_mean']:.4f} ± {r['xi_std']:.4f}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ID SIZE ANALYSIS SUMMARY")
    print("=" * 80)
    print(f"  {'n_ID':<8}  {'EVT AUROC':>12}  {'95% CI':>20}  {'Maha':>12}  {'Δ':>8}  {'ξ':>10}  {'point':>8}")
    print(f"  {'-'*8}  {'-'*12}  {'-'*20}  {'-'*12}  {'-'*8}  {'-'*10}  {'-'*8}")
    for n in n_sizes:
        r = all_results[n]
        pt = "exact" if r.get("point_is_exact") else "boot"
        print(f"  {n:<8}  {r['auroc_evt_mean']:>12.4f}  "
              f"[{r['auroc_evt_lo']:.4f}, {r['auroc_evt_hi']:.4f}]  "
              f"{r['auroc_maha_mean']:>12.4f}  "
              f"{r['auroc_evt_mean'] - r['auroc_maha_mean']:>+8.4f}  "
              f"{r['xi_mean']:>10.4f}  "
              f"{pt:>8}")

    # Stability assessment
    full_auroc = all_results[548]["auroc_evt_mean"]
    min_auroc  = min(r["auroc_evt_mean"] for r in all_results.values())
    drop = full_auroc - min_auroc
    print(f"\n  Max AUROC drop from full set: {drop:.4f}")
    if drop < 0.03:
        print("  → STABLE: result robust to ID size reduction ✓")
    elif drop < 0.06:
        print("  → MODERATE: some sensitivity, but result holds qualitatively")
    else:
        print("  → UNSTABLE: significant sensitivity to ID size — flag in paper ⚠")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Save + figures
    # ------------------------------------------------------------------
    save_result("id_size_analysis", {
        "n_factors": args.n_factors,
        "tail_q": args.tail_q,
        "n_boot": args.n_boot,
        "n_sizes": n_sizes,
    }, all_results)

    # --- Figure 1: AUROC vs ID size ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ns = n_sizes
    evt_means = [all_results[n]["auroc_evt_mean"] for n in ns]
    evt_los   = [all_results[n]["auroc_evt_lo"]   for n in ns]
    evt_his   = [all_results[n]["auroc_evt_hi"]   for n in ns]
    maha_means = [all_results[n]["auroc_maha_mean"] for n in ns]

    ax.plot(ns, evt_means, "o-", color="crimson", linewidth=2, markersize=7,
            label="EVT NLL")
    ax.fill_between(ns, evt_los, evt_his, alpha=0.2, color="crimson")
    ax.plot(ns, maha_means, "s--", color="steelblue", linewidth=1.5, markersize=6,
            label="Mahalanobis")
    ax.axhline(0.5, color="black", linestyle=":", alpha=0.4)
    ax.set_xlabel("ID set size n", fontsize=12)
    ax.set_ylabel("AUROC (safe vs fatal)", fontsize=12)
    ax.set_title("AUROC Stability vs ID Size\n(95% CI from bootstrap subsampling)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Figure 2: GPD ξ stability ---
    ax2 = axes[1]
    xi_means = [all_results[n]["xi_mean"] for n in ns]
    xi_stds  = [all_results[n]["xi_std"]  for n in ns]

    ax2.errorbar(ns, xi_means, yerr=xi_stds, fmt="o-", color="steelblue",
                 linewidth=2, markersize=7, capsize=5, capthick=1.5)
    ax2.axhline(all_results[548]["xi_mean"], color="crimson", linestyle="--",
                linewidth=1.2, alpha=0.7, label=f"Full set ξ={all_results[548]['xi_mean']:.3f}")
    ax2.set_xlabel("ID set size n", fontsize=12)
    ax2.set_ylabel("Mean GPD shape ξ (± std)", fontsize=12)
    ax2.set_title("GPD Parameter Stability vs ID Size",
                  fontsize=11, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, "id_size_analysis")

    print("\nDone.")


if __name__ == "__main__":
    main()
