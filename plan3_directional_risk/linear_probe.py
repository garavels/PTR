"""
linear_probe.py — Phase 2: Linear probe on top danger factor.

Tests whether the statistically identified danger factor has genuine
discriminative power by training a logistic regression on a single
factor score.

For each of 5 seeds:
    1. Fit FA(K=5), identify top-danger factor
    2. Split safe+fatal into 70/30 train/test
    3. Train logistic regression: factor_score → {safe=0, fatal=1}
    4. Report accuracy, AUROC, and CI

If accuracy >> 50%, the danger factor captures real structure.

Usage:
    python plan3_directional_risk/linear_probe.py
    python plan3_directional_risk/linear_probe.py --n-seeds 5 --n-factors 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).parent.parent))

from plan3_directional_risk.eval_utils import (
    load_coda_features,
    fit_per_factor_gpd,
    factor_danger_ratios,
)
from plan3_directional_risk.seed_registry import SEEDS, set_seeds
from plan3_directional_risk.results_registry import save_result

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).parent


def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


def run_linear_probe(
    safe_scores_k: np.ndarray,
    fatal_scores_k: np.ndarray,
    seed: int,
    n_splits: int = 10,
) -> dict:
    """Train logistic regression on a single factor score.

    Returns accuracy and AUROC across n_splits stratified splits.
    """
    X = np.concatenate([safe_scores_k, fatal_scores_k]).reshape(-1, 1)
    y = np.array([0] * len(safe_scores_k) + [1] * len(fatal_scores_k))

    splitter = StratifiedShuffleSplit(
        n_splits=n_splits, test_size=0.3, random_state=seed
    )

    accs, aurocs = [], []
    for train_idx, test_idx in splitter.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        clf = LogisticRegression(random_state=seed, max_iter=1000)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        accs.append(accuracy_score(y_test, y_pred))
        aurocs.append(roc_auc_score(y_test, y_prob))

    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std":  float(np.std(accs)),
        "auroc_mean":    float(np.mean(aurocs)),
        "auroc_std":     float(np.std(aurocs)),
        "n_splits":      n_splits,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors", type=int, default=5)
    parser.add_argument("--n-seeds",   type=int, default=5)
    parser.add_argument("--tail-q",    type=float, default=0.90)
    parser.add_argument("--n-splits",  type=int, default=10)
    args = parser.parse_args()

    seeds = SEEDS[:args.n_seeds]

    print("[1] Loading cached CODA features…")
    id_feats, safe_feats, fatal_feats = load_coda_features()

    all_results = []
    top_factor_per_seed = []

    for i, seed in enumerate(seeds):
        print(f"\n[2.{i+1}] Seed={seed}…")
        set_seeds(seed)

        fa = FactorAnalysis(n_components=args.n_factors, random_state=seed, max_iter=500)
        id_sc    = fa.fit_transform(id_feats)
        safe_sc  = fa.transform(safe_feats)
        fatal_sc = fa.transform(fatal_feats)

        gpd = fit_per_factor_gpd(id_sc, q=args.tail_q)
        danger = factor_danger_ratios(id_sc, safe_sc, fatal_sc, gpd)
        top_k = int(np.argmax(danger))
        top_factor_per_seed.append(top_k)

        print(f"  Danger ratios: {danger.round(2)}")
        print(f"  Top danger factor: {top_k} (ratio={danger[top_k]:.2f}×)")

        # Probe on top danger factor
        result = run_linear_probe(
            safe_sc[:, top_k], fatal_sc[:, top_k], seed, args.n_splits
        )
        result["seed"] = seed
        result["top_factor"] = top_k
        result["danger_ratio"] = float(danger[top_k])
        all_results.append(result)

        print(f"  Probe accuracy: {result['accuracy_mean']:.3f} ± {result['accuracy_std']:.3f}")
        print(f"  Probe AUROC:    {result['auroc_mean']:.3f} ± {result['auroc_std']:.3f}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    accs   = [r["accuracy_mean"] for r in all_results]
    aurocs = [r["auroc_mean"]    for r in all_results]

    print("\n" + "=" * 70)
    print("LINEAR PROBE SUMMARY")
    print("=" * 70)
    print(f"  {'Seed':<8}  {'Factor':<8}  {'Danger':>8}  {'Acc':>8}  {'AUROC':>8}")
    print(f"  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")
    for r in all_results:
        print(f"  {r['seed']:<8}  {r['top_factor']:<8}  "
              f"{r['danger_ratio']:>8.2f}  {r['accuracy_mean']:>8.3f}  "
              f"{r['auroc_mean']:>8.3f}")
    print(f"\n  Mean accuracy: {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    print(f"  Mean AUROC:    {np.mean(aurocs):.3f} ± {np.std(aurocs):.3f}")
    print(f"  Top factor agreement: {top_factor_per_seed}")

    agree = len(set(top_factor_per_seed)) == 1
    print(f"  All seeds agree on top factor: {'YES ✓' if agree else 'NO — check stability'}")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    save_result("linear_probe", {
        "n_factors": args.n_factors,
        "seeds": seeds,
        "n_splits": args.n_splits,
    }, {
        "per_seed": all_results,
        "mean_accuracy": float(np.mean(accs)),
        "mean_auroc": float(np.mean(aurocs)),
        "top_factors": top_factor_per_seed,
    })

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    x = np.arange(len(seeds))
    ax.bar(x, accs, color="steelblue", alpha=0.75, edgecolor="black", linewidth=0.6)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, alpha=0.5, label="Random (50%)")
    for xi, acc in zip(x, accs):
        ax.text(xi, acc + 0.01, f"{acc:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"seed={s}" for s in seeds], fontsize=9)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Linear Probe: Top Danger Factor → {safe, fatal}",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0.3, 1.0)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    ax2 = axes[1]
    ax2.bar(x, aurocs, color="crimson", alpha=0.75, edgecolor="black", linewidth=0.6)
    ax2.axhline(0.5, color="black", linestyle=":", linewidth=1.0, alpha=0.5)
    for xi, a in zip(x, aurocs):
        ax2.text(xi, a + 0.01, f"{a:.3f}", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"seed={s}" for s in seeds], fontsize=9)
    ax2.set_ylabel("AUROC", fontsize=11)
    ax2.set_title("Linear Probe AUROC (single factor)",
                  fontsize=11, fontweight="bold")
    ax2.set_ylim(0.3, 1.0)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    _save(fig, "linear_probe")

    print("\nDone.")


if __name__ == "__main__":
    main()
