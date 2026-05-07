"""
linear_probe.py — Phase 2: Linear probe on top danger factor.

Tests whether the statistically identified danger factor has genuine
discriminative power by training a logistic regression on a single
factor score.

Selection-leak-free protocol: for each train/test split we re-identify
the top-danger factor using only the training portion of safe+fatal.
Picking the factor on the full dataset (as the previous version did)
inflates the probe AUROC because the factor is chosen because it
separates the test data.

For each of 5 FA seeds:
    1. Fit FA(K=5) on ID features (no safe/fatal involvement)
    2. Stratified 70/30 split of safe+fatal
    3. On the train portion only, compute per-factor danger ratios and
       select top_k = argmax(danger)
    4. Train logistic regression: factor_score[:, top_k] → {safe=0, fatal=1}
       on the train portion
    5. Evaluate accuracy and AUROC on the held-out test portion
    6. Repeat over n_splits stratified splits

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

from plan3_directional_risk.src._paths import FIGURES_DIR

OUT_DIR = FIGURES_DIR


def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


def run_linear_probe(
    id_sc: np.ndarray,
    safe_sc: np.ndarray,
    fatal_sc: np.ndarray,
    seed: int,
    tail_q: float,
    n_splits: int = 10,
) -> dict:
    """Split-first linear probe on the top danger factor.

    For each stratified split, the top danger factor is re-identified
    using the training portion of safe+fatal only, then a logistic
    regression is trained on the train portion and evaluated on the
    held-out test portion. This avoids the selection leak introduced
    when the factor is chosen with visibility of the test data.

    Returns accuracy, AUROC, and the distribution of selected factors
    across splits.
    """
    n_safe = len(safe_sc)
    n_fatal = len(fatal_sc)
    ood_sc = np.concatenate([safe_sc, fatal_sc])
    y = np.array([0] * n_safe + [1] * n_fatal)

    splitter = StratifiedShuffleSplit(
        n_splits=n_splits, test_size=0.3, random_state=seed
    )

    accs, aurocs, chosen_factors, chosen_ratios = [], [], [], []
    gpd = fit_per_factor_gpd(id_sc, q=tail_q)

    for train_idx, test_idx in splitter.split(ood_sc, y):
        train_safe  = ood_sc[train_idx][y[train_idx] == 0]
        train_fatal = ood_sc[train_idx][y[train_idx] == 1]
        test_safe   = ood_sc[test_idx][y[test_idx] == 0]
        test_fatal  = ood_sc[test_idx][y[test_idx] == 1]

        # Select top danger factor from the TRAIN portion only.
        danger = factor_danger_ratios(id_sc, train_safe, train_fatal, gpd)
        top_k = int(np.argmax(danger))
        chosen_factors.append(top_k)
        chosen_ratios.append(float(danger[top_k]))

        X_train = np.concatenate([
            train_safe[:, top_k], train_fatal[:, top_k]
        ]).reshape(-1, 1)
        y_train = np.concatenate([
            np.zeros(len(train_safe)), np.ones(len(train_fatal))
        ])
        X_test = np.concatenate([
            test_safe[:, top_k], test_fatal[:, top_k]
        ]).reshape(-1, 1)
        y_test = np.concatenate([
            np.zeros(len(test_safe)), np.ones(len(test_fatal))
        ])

        clf = LogisticRegression(random_state=seed, max_iter=1000)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        accs.append(accuracy_score(y_test, y_pred))
        aurocs.append(roc_auc_score(y_test, y_prob))

    # Summarise which factors got selected across splits.
    unique, counts = np.unique(chosen_factors, return_counts=True)
    factor_votes = dict(zip(unique.tolist(), counts.tolist()))

    return {
        "accuracy_mean":     float(np.mean(accs)),
        "accuracy_std":      float(np.std(accs)),
        "auroc_mean":        float(np.mean(aurocs)),
        "auroc_std":         float(np.std(aurocs)),
        "n_splits":          n_splits,
        "chosen_factors":    chosen_factors,
        "factor_votes":      factor_votes,
        "mean_danger_ratio": float(np.mean(chosen_ratios)),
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

    for i, seed in enumerate(seeds):
        print(f"\n[2.{i+1}] Seed={seed}…")
        set_seeds(seed)

        fa = FactorAnalysis(n_components=args.n_factors, random_state=seed, max_iter=500)
        id_sc    = fa.fit_transform(id_feats)
        safe_sc  = fa.transform(safe_feats)
        fatal_sc = fa.transform(fatal_feats)

        # Split-first probe: top factor is re-selected per split using
        # the train portion only (no leakage from test data).
        result = run_linear_probe(
            id_sc, safe_sc, fatal_sc, seed, args.tail_q, args.n_splits
        )
        result["seed"] = seed
        all_results.append(result)

        print(f"  Factors selected across splits: {result['factor_votes']}")
        print(f"  Mean danger ratio of selected factor: {result['mean_danger_ratio']:.2f}×")
        print(f"  Probe accuracy: {result['accuracy_mean']:.3f} ± {result['accuracy_std']:.3f}")
        print(f"  Probe AUROC:    {result['auroc_mean']:.3f} ± {result['auroc_std']:.3f}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    accs   = [r["accuracy_mean"] for r in all_results]
    aurocs = [r["auroc_mean"]    for r in all_results]

    print("\n" + "=" * 78)
    print("LINEAR PROBE SUMMARY (split-first, no selection leak)")
    print("=" * 78)
    print(f"  {'Seed':<8}  {'Factor votes':<22}  {'⟨danger⟩':>10}  {'Acc':>8}  {'AUROC':>8}")
    print(f"  {'-'*8}  {'-'*22}  {'-'*10}  {'-'*8}  {'-'*8}")
    for r in all_results:
        votes = ", ".join(f"{k}:{v}" for k, v in sorted(r["factor_votes"].items()))
        print(f"  {r['seed']:<8}  {votes:<22}  "
              f"{r['mean_danger_ratio']:>10.2f}  {r['accuracy_mean']:>8.3f}  "
              f"{r['auroc_mean']:>8.3f}")
    print(f"\n  Mean accuracy: {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    print(f"  Mean AUROC:    {np.mean(aurocs):.3f} ± {np.std(aurocs):.3f}")

    # Stability: factor that wins a plurality of (seed, split) pairs
    all_votes: dict[int, int] = {}
    for r in all_results:
        for k, v in r["factor_votes"].items():
            all_votes[int(k)] = all_votes.get(int(k), 0) + int(v)
    total_splits = sum(all_votes.values())
    winner = max(all_votes, key=all_votes.get)
    win_frac = all_votes[winner] / total_splits
    print(f"  Top factor across (seed × split): {winner} "
          f"({all_votes[winner]}/{total_splits} = {win_frac:.0%})")
    print(f"  Full distribution: {dict(sorted(all_votes.items()))}")
    print("=" * 78)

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
        "factor_votes_total": {int(k): int(v) for k, v in all_votes.items()},
        "dominant_factor": int(winner),
        "dominant_factor_fraction": float(win_frac),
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
