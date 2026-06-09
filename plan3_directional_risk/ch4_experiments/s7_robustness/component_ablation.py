"""
component_ablation.py — Separate FA, supervision, and EVT contributions.

Addresses reviewer comment 2 ("separate label-free and label-aware
contributions"). The headline polarity-aware EVT (~0.76 AUROC) is compared
against ID-only scalar baselines (~0.54), but that gap conflates three
distinct ingredients:

    1. the Factor Analysis *representation*,
    2. having *labelled* safe/fatal data at calibration time, and
    3. the Bayesian peaks-over-threshold *tail machinery* itself.

This script isolates each by evaluating several scorers under the IDENTICAL
label-aware protocol that produces the headline number — the same FA fit per
seed and the same StratifiedShuffleSplit(10, test=0.3) splits used by
`evt_nll_polarity_split_eval`. Every method is summarised by the same
estimator: mean test-portion AUROC over the 10 splits, averaged over 5 FA
seeds.

Methods compared (all label-aware, trained on the 70% train portion and
evaluated on the held-out 30%):

    Logistic / raw-768     supervision on raw backbone features (no FA)
    Logistic / PCA-5       supervision on a generic 5-D linear reduction
    Logistic / FA-5        supervision on all 5 factor scores  (fair baseline)
    Logistic / FA-1 top    single top-danger factor (reproduces linear_probe)
    EVT polarity (MLE)     the headline pipeline (Table 5.3)
    EVT polarity (Bayes)   the headline pipeline with posterior averaging

Reading the result:
    raw-768  ~= FA-5   -> the lift is *supervision*, FA is just reduction.
    raw-768  <  FA-5   -> the FA representation genuinely helps.
    EVT      >> FA-5   -> the tail machinery adds ranking power.
    EVT      ~= FA-5   -> EVT's value is its probabilistic outputs, not AUROC.

Usage:
    .venv/bin/python plan3_directional_risk/ch4_experiments/s7_robustness/component_ablation.py
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.eval_utils import (  # noqa: E402
    load_coda_features,
    fit_per_factor_gpd,
    factor_danger_ratios,
    evt_nll_polarity_split_eval,
    select_factor_polarity,
)
from plan3_directional_risk.src.evt_bayes import (  # noqa: E402
    fit_per_factor_gpd_bayes_two_sided,
    evt_nll_bayes_with_polarity,
)
from plan3_directional_risk.src.seed_registry import SEEDS, set_seeds  # noqa: E402
from plan3_directional_risk.src.results_registry import save_result  # noqa: E402

TEST_SIZE = 0.30


def _logistic_auroc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
) -> float:
    """Standardise on train, fit L2 logistic, return test AUROC."""
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(random_state=seed, max_iter=2000)
    clf.fit(scaler.transform(X_train), y_train)
    prob = clf.predict_proba(scaler.transform(X_test))[:, 1]
    return float(roc_auc_score(y_test, prob))


def _split_indices(n_safe: int, n_fatal: int, n_splits: int, seed: int):
    """Yield (train_idx, test_idx) for the shared stratified protocol.

    Indices are positional into the concatenated [safe; fatal] ordering, so
    the same split applies to every representation (raw, PCA, FA) and matches
    the splits used inside `evt_nll_polarity_split_eval`.
    """
    y = np.array([0] * n_safe + [1] * n_fatal)
    splitter = StratifiedShuffleSplit(
        n_splits=n_splits, test_size=TEST_SIZE, random_state=seed
    )
    # split() ignores feature values, so a dummy X of the right length suffices.
    return list(splitter.split(np.zeros((len(y), 1)), y)), y


def _bayes_polarity_aurocs(
    id_sc: np.ndarray,
    safe_sc: np.ndarray,
    fatal_sc: np.ndarray,
    q: float,
    n_splits: int,
    seed: int,
    n_samples: int,
    n_burnin: int,
) -> list[float]:
    """Per-split test AUROCs for Bayesian polarity-aware EVT.

    Mirrors `evt_nll_polarity_split_eval` exactly (same splits, same per-split
    polarity selection on the train portion) but swaps the MLE two-sided GPD
    for the Bayesian posterior-predictive fit.
    """
    gpd_two = fit_per_factor_gpd_bayes_two_sided(
        id_sc, q=q, n_samples=n_samples, n_burnin=n_burnin, seed=seed
    )
    ood = np.concatenate([safe_sc, fatal_sc])
    splits, y = _split_indices(len(safe_sc), len(fatal_sc), n_splits, seed)

    aurocs = []
    for train_idx, test_idx in splits:
        train_safe = ood[train_idx][y[train_idx] == 0]
        train_fatal = ood[train_idx][y[train_idx] == 1]
        test_safe = ood[test_idx][y[test_idx] == 0]
        test_fatal = ood[test_idx][y[test_idx] == 1]

        polarity = select_factor_polarity(train_safe, train_fatal, gpd_two)
        s_safe = evt_nll_bayes_with_polarity(test_safe, gpd_two, polarity)
        s_fatal = evt_nll_bayes_with_polarity(test_fatal, gpd_two, polarity)
        scores = np.concatenate([s_safe, s_fatal])
        labels = np.array([0] * len(test_safe) + [1] * len(test_fatal))
        aurocs.append(float(roc_auc_score(labels, scores)))
    return aurocs


def _logistic_aurocs_per_split(
    id_sc: np.ndarray,
    ood_by_rep: dict[str, np.ndarray],
    fa_top_inputs: tuple[np.ndarray, np.ndarray],
    splits: list,
    y: np.ndarray,
    q: float,
    seed: int,
) -> dict[str, list[float]]:
    """Per-split test AUROC for each logistic representation.

    `ood_by_rep` maps a representation name to its concatenated [safe; fatal]
    feature matrix. `fa_top_inputs` is (id_sc, ood_fa) used to re-select the
    single top-danger factor per split (reproducing linear_probe.py).
    """
    out: dict[str, list[float]] = {name: [] for name in ood_by_rep}
    out["fa1_top"] = []

    gpd = fit_per_factor_gpd(id_sc, q=q)
    _, ood_fa = fa_top_inputs

    for train_idx, test_idx in splits:
        y_train, y_test = y[train_idx], y[test_idx]

        for name, ood in ood_by_rep.items():
            out[name].append(
                _logistic_auroc(ood[train_idx], y_train, ood[test_idx], y_test, seed)
            )

        # FA-1: re-select the top danger factor on the train portion only.
        train_safe_fa = ood_fa[train_idx][y_train == 0]
        train_fatal_fa = ood_fa[train_idx][y_train == 1]
        danger = factor_danger_ratios(id_sc, train_safe_fa, train_fatal_fa, gpd)
        top_k = int(np.argmax(danger))
        out["fa1_top"].append(
            _logistic_auroc(
                ood_fa[train_idx][:, [top_k]], y_train,
                ood_fa[test_idx][:, [top_k]], y_test, seed,
            )
        )
    return out


def run_seed(
    id_feats: np.ndarray,
    safe_feats: np.ndarray,
    fatal_feats: np.ndarray,
    seed: int,
    n_factors: int,
    q: float,
    n_splits: int,
    n_samples: int,
    n_burnin: int,
) -> dict[str, float]:
    """All per-method mean-over-split AUROCs for one FA seed."""
    set_seeds(seed)

    fa = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
    id_sc = fa.fit_transform(id_feats)
    safe_sc, fatal_sc = fa.transform(safe_feats), fa.transform(fatal_feats)

    pca = PCA(n_components=n_factors, random_state=seed).fit(id_feats)
    safe_pca, fatal_pca = pca.transform(safe_feats), pca.transform(fatal_feats)

    splits, y = _split_indices(len(safe_feats), len(fatal_feats), n_splits, seed)

    ood_by_rep = {
        "raw768": np.concatenate([safe_feats, fatal_feats]),
        "pca5": np.concatenate([safe_pca, fatal_pca]),
        "fa5": np.concatenate([safe_sc, fatal_sc]),
    }
    ood_fa = ood_by_rep["fa5"]

    logit = _logistic_aurocs_per_split(
        id_sc, ood_by_rep, (id_sc, ood_fa), splits, y, q, seed
    )

    evt_mle = evt_nll_polarity_split_eval(
        id_sc, safe_sc, fatal_sc, q=q, n_splits=n_splits, seed=seed
    )["auroc_values"]
    evt_bayes = _bayes_polarity_aurocs(
        id_sc, safe_sc, fatal_sc, q, n_splits, seed, n_samples, n_burnin
    )

    per_method = {
        "logit_raw768": logit["raw768"],
        "logit_pca5": logit["pca5"],
        "logit_fa5": logit["fa5"],
        "logit_fa1_top": logit["fa1_top"],
        "evt_polarity_mle": evt_mle,
        "evt_polarity_bayes": evt_bayes,
    }
    return {m: float(np.mean(v)) for m, v in per_method.items()}


LABELS = {
    "logit_raw768": "Logistic / raw-768   (supervision, no FA)",
    "logit_pca5": "Logistic / PCA-5     (supervision + generic reduction)",
    "logit_fa5": "Logistic / FA-5      (supervision + FA)  [fair baseline]",
    "logit_fa1_top": "Logistic / FA-1 top  (single danger factor)",
    "evt_polarity_mle": "EVT polarity-aware   (MLE tail)",
    "evt_polarity_bayes": "EVT polarity-aware   (Bayesian tail)  [headline]",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors", type=int, default=5)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--tail-q", type=float, default=0.90)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=1500)
    parser.add_argument("--n-burnin", type=int, default=1000)
    args = parser.parse_args()

    seeds = SEEDS[: args.n_seeds]
    print("[1] Loading cached CODA ViT-B/16 features…")
    id_feats, safe_feats, fatal_feats = load_coda_features()
    print(f"    ID={len(id_feats)}  safe={len(safe_feats)}  fatal={len(fatal_feats)}"
          f"  dim={id_feats.shape[1]}")

    per_seed: list[dict[str, float]] = []
    for i, seed in enumerate(seeds):
        print(f"[2.{i + 1}] seed={seed}…")
        per_seed.append(run_seed(
            id_feats, safe_feats, fatal_feats, seed,
            args.n_factors, args.tail_q, args.n_splits,
            args.n_samples, args.n_burnin,
        ))

    methods = list(LABELS)
    summary = {
        m: {
            "auroc_mean": float(np.mean([s[m] for s in per_seed])),
            "auroc_std": float(np.std([s[m] for s in per_seed])),
            "per_seed": [s[m] for s in per_seed],
        }
        for m in methods
    }

    print("\n" + "=" * 74)
    print("COMPONENT ABLATION — mean test AUROC over "
          f"{args.n_splits} splits × {len(seeds)} seeds")
    print("=" * 74)
    print(f"  {'Method':<52}{'AUROC':>9}{'± std':>9}")
    print(f"  {'-' * 52}{'-' * 9}{'-' * 9}")
    for m in methods:
        print(f"  {LABELS[m]:<52}{summary[m]['auroc_mean']:>9.3f}"
              f"{summary[m]['auroc_std']:>9.3f}")
    print("=" * 74)

    fa5 = summary["logit_fa5"]["auroc_mean"]
    raw = summary["logit_raw768"]["auroc_mean"]
    bayes = summary["evt_polarity_bayes"]["auroc_mean"]
    print("\n  Key gaps:")
    print(f"    FA-5 logistic  −  raw-768 logistic = {fa5 - raw:+.3f}"
          "   (FA representation vs pure supervision)")
    print(f"    EVT (Bayes)    −  FA-5 logistic     = {bayes - fa5:+.3f}"
          "   (tail machinery over a label-matched probe)")

    save_result("component_ablation", {
        "n_factors": args.n_factors,
        "seeds": seeds,
        "n_splits": args.n_splits,
        "tail_q": args.tail_q,
        "n_samples": args.n_samples,
        "n_burnin": args.n_burnin,
        "estimator": "mean test-portion AUROC over splits, then over seeds",
    }, {
        "summary": summary,
        "fa5_minus_raw768": fa5 - raw,
        "evt_bayes_minus_fa5": bayes - fa5,
    })
    print("\nDone.")


if __name__ == "__main__":
    main()
