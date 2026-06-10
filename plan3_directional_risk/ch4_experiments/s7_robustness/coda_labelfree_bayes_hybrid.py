"""
coda_labelfree_bayes_hybrid.py — Apples-to-apples label-free Bayesian EVT on CODA.

The "direction vs magnitude" table (thesis tab:coda_hybrid) compares the
*polarity-aware* (label-aware) Bayesian EVT head against label-free scalar
baselines (Mahalanobis, ReAct+Energy). That comparison is not apples-to-apples:
the Bayesian rows consume OOD labels to pick each factor's tail side, the scalar
rows do not. The gap therefore conflates the Bayesian tail machinery with the
value of labelled polarity selection.

This script adds the missing apples-to-apples row: a Bayesian EVT head that uses
NO OOD labels, so the tail machinery is held fixed and only the polarity
supervision varies. It also reproduces the two label-aware anchors (0.763, 0.749)
under the identical FA seeds, so the whole table is internally consistent and the
pipeline self-checks against the published numbers.

Rows (CODA safe-vs-fatal, ViT-B/16, K=5, q=0.90, 5 FA seeds):

  label-free (no OOD labels) — directly comparable to Maha / ReAct+Energy:
    Mahalanobis                     scalar baseline      (anchor 0.542)
    ReAct + Energy                  scalar baseline      (anchor 0.557)
    Bayes EVT (one-sided)           NEW: Bayesian, label-free, upper tail
    Bayes EVT (two-sided)           NEW: Bayesian, label-free, both tails
    ReAct + Bayes EVT (one-sided)   NEW: ReAct-clipped features -> FA -> Bayes
    ReAct + Bayes EVT (two-sided)   NEW: ReAct-clipped features -> FA -> Bayes

  label-aware (uses OOD labels) — reproduced anchors for the isolation:
    Bayes polarity-aware            anchor 0.763
    ReAct + Bayes polarity-aware    anchor 0.749

Reading the result:
    Bayes label-free  >  Maha / ReAct+Energy  -> the tail machinery alone (no
        labels) already beats the scalar baselines apples-to-apples.
    polarity-aware    >  Bayes label-free     -> the remaining gap is exactly
        the value of the OOD-label polarity selection.

Usage:
    .venv/bin/python plan3_directional_risk/ch4_experiments/s7_robustness/coda_labelfree_bayes_hybrid.py
    .venv/bin/python .../coda_labelfree_bayes_hybrid.py --n-seeds 1   # quick smoke test
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.eval_utils import (  # noqa: E402
    load_coda_features,
    mahalanobis_diag,
    bootstrap_auroc_ci,
    select_factor_polarity,
)
from plan3_directional_risk.src.evt_bayes import (  # noqa: E402
    fit_per_factor_gpd_bayes,
    fit_per_factor_gpd_bayes_two_sided,
    evt_nll_bayes,
    evt_nll_bayes_two_sided,
    evt_nll_bayes_with_polarity,
)
from plan3_directional_risk.src.baselines import react_score  # noqa: E402
from plan3_directional_risk.src.seed_registry import SEEDS, set_seeds  # noqa: E402
from plan3_directional_risk.src.results_registry import save_result  # noqa: E402
from plan3_directional_risk.src._paths import CACHE_DIR  # noqa: E402

TEST_SIZE = 0.30

# Row ordering and human labels for the printed table.
LABEL_FREE = ["maha", "react_energy", "bayes_1s", "bayes_2s",
              "react_bayes_1s", "react_bayes_2s"]
LABEL_AWARE = ["bayes_polarity", "react_bayes_polarity"]

LABELS = {
    "maha":                 "Mahalanobis                  (label-free, ID-only)",
    "react_energy":         "ReAct + Energy               (label-free)",
    "bayes_1s":             "Bayes EVT  one-sided         (label-free)  [NEW]",
    "bayes_2s":             "Bayes EVT  two-sided         (label-free)  [NEW]",
    "react_bayes_1s":       "ReAct + Bayes  one-sided     (label-free)  [NEW]",
    "react_bayes_2s":       "ReAct + Bayes  two-sided     (label-free)  [NEW]",
    "bayes_polarity":       "Bayes polarity-aware         (LABEL-AWARE) [anchor 0.763]",
    "react_bayes_polarity": "ReAct + Bayes polarity-aware (LABEL-AWARE) [anchor 0.749]",
}


def load_coda_logits() -> tuple[np.ndarray, np.ndarray]:
    """Load cached CODA ViT-B/16 logits for safe and fatal (digit-suffixed only).

    Mirrors the filter in `load_coda_features`: keeps `coda_{tag}_logits_{N}.npy`
    and excludes backbone-slug variants (resnet_50, convnext_b, ...).
    """
    out = {}
    for tag in ("safe", "fatal"):
        candidates = [
            p for p in CACHE_DIR.glob(f"coda_{tag}_logits_*.npy")
            if re.fullmatch(rf"coda_{tag}_logits_\d+", p.stem)
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No ViT-B/16 logits cache for coda_{tag}. "
                "Run coda_robustness.py (logit extraction) first."
            )
        out[tag] = np.load(sorted(candidates)[-1])
    return out["safe"], out["fatal"]


def _full_auroc(safe_s: np.ndarray, fatal_s: np.ndarray) -> float:
    """AUROC over the full concatenated safe(0)+fatal(1) pool."""
    y = np.array([0] * len(safe_s) + [1] * len(fatal_s))
    return float(roc_auc_score(y, np.concatenate([safe_s, fatal_s])))


def _react_clip(feats: np.ndarray, threshold: float) -> np.ndarray:
    """ReAct rectification: clip activations at the ID threshold."""
    return np.minimum(feats, threshold)


def _polarity_modal_auroc(
    id_sc: np.ndarray,
    safe_sc: np.ndarray,
    fatal_sc: np.ndarray,
    gpd_two: list,
    n_splits: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the label-aware modal-polarity head; return full safe/fatal scores.

    Identical protocol to `reproduce_main_results.ipynb`: per-split polarity
    selection on the 70% train portion, modal polarity across splits, then score
    the full pool with the modal polarity.
    """
    ood = np.concatenate([safe_sc, fatal_sc])
    y = np.array([0] * len(safe_sc) + [1] * len(fatal_sc))
    splitter = StratifiedShuffleSplit(
        n_splits=n_splits, test_size=TEST_SIZE, random_state=seed
    )

    polarity_log: list[list] = []
    for train_idx, _ in splitter.split(ood, y):
        tr_safe = ood[train_idx][y[train_idx] == 0]
        tr_fatal = ood[train_idx][y[train_idx] == 1]
        polarity_log.append(select_factor_polarity(tr_safe, tr_fatal, gpd_two))

    n_factors = id_sc.shape[1]
    modal = [
        Counter(p[k] for p in polarity_log).most_common(1)[0][0]
        for k in range(n_factors)
    ]
    safe_s = evt_nll_bayes_with_polarity(safe_sc, gpd_two, modal)
    fatal_s = evt_nll_bayes_with_polarity(fatal_sc, gpd_two, modal)
    return safe_s, fatal_s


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
    react_pct: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """All FA-dependent scorers for one seed; returns {method: (safe_s, fatal_s)}."""
    set_seeds(seed)
    scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # --- raw features --------------------------------------------------------
    fa = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
    id_sc = fa.fit_transform(id_feats)
    safe_sc, fatal_sc = fa.transform(safe_feats), fa.transform(fatal_feats)

    gpd1 = fit_per_factor_gpd_bayes(
        id_sc, q=q, n_samples=n_samples, n_burnin=n_burnin,
        prior="jeffreys", seed=seed,
    )
    scores["bayes_1s"] = (evt_nll_bayes(safe_sc, gpd1), evt_nll_bayes(fatal_sc, gpd1))

    gpd2 = fit_per_factor_gpd_bayes_two_sided(
        id_sc, q=q, n_samples=n_samples, n_burnin=n_burnin,
        prior="jeffreys", seed=seed,
    )
    scores["bayes_2s"] = (
        evt_nll_bayes_two_sided(safe_sc, gpd2),
        evt_nll_bayes_two_sided(fatal_sc, gpd2),
    )
    scores["bayes_polarity"] = _polarity_modal_auroc(
        id_sc, safe_sc, fatal_sc, gpd2, n_splits, seed
    )

    # --- ReAct-rectified features -------------------------------------------
    react_thr = float(np.percentile(id_feats, react_pct))
    id_clip = _react_clip(id_feats, react_thr)
    safe_clip = _react_clip(safe_feats, react_thr)
    fatal_clip = _react_clip(fatal_feats, react_thr)

    fa_r = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
    id_scr = fa_r.fit_transform(id_clip)
    safe_scr, fatal_scr = fa_r.transform(safe_clip), fa_r.transform(fatal_clip)

    gpd1r = fit_per_factor_gpd_bayes(
        id_scr, q=q, n_samples=n_samples, n_burnin=n_burnin,
        prior="jeffreys", seed=seed,
    )
    scores["react_bayes_1s"] = (
        evt_nll_bayes(safe_scr, gpd1r), evt_nll_bayes(fatal_scr, gpd1r)
    )

    gpd2r = fit_per_factor_gpd_bayes_two_sided(
        id_scr, q=q, n_samples=n_samples, n_burnin=n_burnin,
        prior="jeffreys", seed=seed,
    )
    scores["react_bayes_2s"] = (
        evt_nll_bayes_two_sided(safe_scr, gpd2r),
        evt_nll_bayes_two_sided(fatal_scr, gpd2r),
    )
    scores["react_bayes_polarity"] = _polarity_modal_auroc(
        id_scr, safe_scr, fatal_scr, gpd2r, n_splits, seed
    )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors", type=int, default=5)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--tail-q", type=float, default=0.90)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=1500)
    parser.add_argument("--n-burnin", type=int, default=1000)
    parser.add_argument("--react-pct", type=float, default=90.0)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()

    seeds = SEEDS[: args.n_seeds]
    print("[1] Loading cached CODA ViT-B/16 features + logits…")
    id_feats, safe_feats, fatal_feats = load_coda_features()
    safe_logits, fatal_logits = load_coda_logits()
    print(f"    ID={len(id_feats)}  safe={len(safe_feats)}  fatal={len(fatal_feats)}"
          f"  dim={id_feats.shape[1]}")

    # --- seed-independent scalar baselines (no FA, no randomness) ------------
    mu, sigma = id_feats.mean(0), id_feats.std(0)
    seed_indep_scores = {
        "maha": (
            mahalanobis_diag(safe_feats, mu, sigma),
            mahalanobis_diag(fatal_feats, mu, sigma),
        ),
        "react_energy": (
            react_score(safe_logits, safe_feats, id_feats, percentile=args.react_pct),
            react_score(fatal_logits, fatal_feats, id_feats, percentile=args.react_pct),
        ),
    }

    # --- per-seed FA-dependent scorers --------------------------------------
    per_seed_scores: list[dict] = []
    for i, seed in enumerate(seeds):
        print(f"[2.{i + 1}] seed={seed}…", flush=True)
        per_seed_scores.append(run_seed(
            id_feats, safe_feats, fatal_feats, seed,
            args.n_factors, args.tail_q, args.n_splits,
            args.n_samples, args.n_burnin, args.react_pct,
        ))

    # --- aggregate ----------------------------------------------------------
    summary: dict[str, dict] = {}

    for m in ("maha", "react_energy"):
        safe_s, fatal_s = seed_indep_scores[m]
        point, lo, hi, _ = bootstrap_auroc_ci(safe_s, fatal_s, args.n_bootstrap)
        summary[m] = {
            "auroc_point": point, "ci_lo": lo, "ci_hi": hi,
            "auroc_seed_mean": point, "auroc_seed_std": 0.0,
            "per_seed": [point], "label_aware": False,
        }

    fa_methods = LABEL_FREE[2:] + LABEL_AWARE
    for m in fa_methods:
        per_seed_auroc = [_full_auroc(*s[m]) for s in per_seed_scores]
        safe0, fatal0 = per_seed_scores[0][m]  # seed-42 run
        point, lo, hi, _ = bootstrap_auroc_ci(safe0, fatal0, args.n_bootstrap)
        summary[m] = {
            "auroc_point": point, "ci_lo": lo, "ci_hi": hi,
            "auroc_seed_mean": float(np.mean(per_seed_auroc)),
            "auroc_seed_std": float(np.std(per_seed_auroc)),
            "per_seed": per_seed_auroc,
            "label_aware": m in LABEL_AWARE,
        }

    # --- print --------------------------------------------------------------
    order = LABEL_FREE + LABEL_AWARE
    print("\n" + "=" * 96)
    print("CODA safe-vs-fatal — apples-to-apples label-free Bayesian EVT"
          f"  (ViT-B/16, K={args.n_factors}, q={args.tail_q}, {len(seeds)} seeds)")
    print("=" * 96)
    header = (f"  {'Method':<46}{'AUROC':>8}{'95% CI':>18}{'seed mean':>11}{'seed std':>10}")
    print(header)
    print(f"  {'-' * 46}{'-' * 8}{'-' * 18}{'-' * 11}{'-' * 10}")
    for m in order:
        if m == "bayes_1s":
            print(f"  {'· · · label-free (apples-to-apples) · · ·':<46}")
        if m == "bayes_polarity":
            print(f"  {'· · · label-aware anchors (uses OOD labels) · · ·':<46}")
        s = summary[m]
        ci = f"[{s['ci_lo']:.3f}, {s['ci_hi']:.3f}]"
        std = "   ---" if m in ("maha", "react_energy") else f"{s['auroc_seed_std']:.3f}"
        mean = "   ---" if m in ("maha", "react_energy") else f"{s['auroc_seed_mean']:.3f}"
        print(f"  {LABELS[m]:<46}{s['auroc_point']:>8.3f}{ci:>18}{mean:>11}{std:>10}")
    print("=" * 96)

    # --- key gaps (the whole point of the experiment) -----------------------
    maha = summary["maha"]["auroc_point"]
    re_en = summary["react_energy"]["auroc_point"]
    b1 = summary["bayes_1s"]["auroc_seed_mean"]
    b2 = summary["bayes_2s"]["auroc_seed_mean"]
    pol = summary["bayes_polarity"]["auroc_seed_mean"]
    best_scalar = max(maha, re_en)
    print("\n  Apples-to-apples (all label-free):")
    print(f"    Bayes one-sided  − best scalar  = {b1 - best_scalar:+.3f}"
          f"   ({b1:.3f} vs {best_scalar:.3f})")
    print(f"    Bayes two-sided  − best scalar  = {b2 - best_scalar:+.3f}"
          f"   ({b2:.3f} vs {best_scalar:.3f})")
    print("\n  Isolation of OOD-label value (Bayesian held fixed):")
    print(f"    polarity-aware   − Bayes 1-sided = {pol - b1:+.3f}")
    print(f"    polarity-aware   − Bayes 2-sided = {pol - b2:+.3f}")

    save_result("coda_labelfree_bayes_hybrid", {
        "backbone": "ViT-B/16",
        "n_factors": args.n_factors,
        "seeds": seeds,
        "tail_q": args.tail_q,
        "n_splits": args.n_splits,
        "n_samples": args.n_samples,
        "n_burnin": args.n_burnin,
        "react_pct": args.react_pct,
        "n_bootstrap": args.n_bootstrap,
        "estimator": "full-set AUROC per seed; point=seed-42, CI=seed-42 bootstrap, "
                     "seed std across FA seeds (matches tab:coda_hybrid convention)",
    }, {"summary": summary})
    print("\nDone.")


if __name__ == "__main__":
    main()
