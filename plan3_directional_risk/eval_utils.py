"""
eval_utils.py — Canonical scoring and evaluation functions.

Consolidates all OOD scoring, GPD fitting, and statistical testing into
one module. Every other script imports from here — no more inline copies.

Scoring functions:
    fit_per_factor_gpd     — fit GPD to upper tail of each factor
    evt_nll                — per-factor EVT NLL score
    mahalanobis_diag       — diagonal Mahalanobis distance
    knn_score              — distance to k-th nearest neighbour
    energy_score           — logit-based energy score (Liu et al. 2020)

Evaluation functions:
    fpr_at_tpr             — false positive rate at given TPR
    compute_aupr           — area under precision-recall curve
    compute_aurc           — area under risk-coverage curve
    bootstrap_auroc_ci     — bootstrap 95% CI on AUROC
    delong_test            — DeLong test for comparing two AUROCs
    paired_permutation_test — permutation test for paired scores

Feature loading:
    load_coda_features     — load cached CODA ViT-Base features

Usage:
    from plan3_directional_risk.eval_utils import (
        fit_per_factor_gpd, evt_nll, mahalanobis_diag, knn_score,
        bootstrap_auroc_ci, delong_test, fpr_at_tpr,
        compute_aupr, compute_aurc,
    )
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc
from sklearn.neighbors import NearestNeighbors

CACHE_DIR = Path(__file__).parent / "cache"


# ---------------------------------------------------------------------------
# Feature loading
# ---------------------------------------------------------------------------

def load_coda_features() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load cached CODA ViT-Base 768D features (extracted by coda_pipeline.py).

    Returns (id_feats, safe_feats, fatal_feats).
    """
    results = {}
    for tag in ("normal", "safe", "fatal"):
        candidates = [
            p for p in CACHE_DIR.glob(f"coda_{tag}_*.npy")
            if p.stem.replace(f"coda_{tag}_", "").isdigit()
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No cache file for coda_{tag}. Run coda_pipeline.py first."
            )
        path = sorted(candidates)[-1]
        results[tag] = np.load(path)
    return results["normal"], results["safe"], results["fatal"]


# ---------------------------------------------------------------------------
# GPD fitting
# ---------------------------------------------------------------------------

def fit_per_factor_gpd(
    id_scores: np.ndarray,
    q: float = 0.90,
    min_exc: int = 10,
) -> list[dict | None]:
    """Fit a GPD to the upper tail of each factor independently.

    Returns a list of dicts (one per factor) with keys:
        xi, scale, threshold, rate, sorted
    or None if the factor has too few exceedances.
    """
    params = []
    for k in range(id_scores.shape[1]):
        x = id_scores[:, k]
        threshold = np.quantile(x, q)
        exc = x[x > threshold] - threshold
        if len(exc) < min_exc:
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
# Scoring functions
# ---------------------------------------------------------------------------

def evt_nll(scores: np.ndarray, gpd_params: list) -> np.ndarray:
    """Sum of per-factor NLL: GPD above threshold, empirical ECDF below."""
    N = scores.shape[0]
    total = np.zeros(N)
    for k, p in enumerate(gpd_params):
        if p is None:
            continue
        x = scores[:, k]
        above = x > p["threshold"]
        nll_k = np.zeros(N)
        if above.any():
            sf = stats.genpareto.sf(
                x[above] - p["threshold"], p["xi"], scale=p["scale"]
            )
            nll_k[above] = -np.log(np.clip(p["rate"] * sf, 1e-300, None))
        if (~above).any():
            n_id = len(p["sorted"])
            idx = np.searchsorted(p["sorted"], x[~above], side="right")
            ecdf_surv = np.clip((n_id - idx) / n_id, 1e-6, 1.0)
            nll_k[~above] = -np.log(ecdf_surv)
        total += nll_k
    return total


def mahalanobis_diag(
    feats: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Diagonal Mahalanobis distance (per-dimension standardisation)."""
    z = (feats - mu) / np.clip(sigma, 1e-8, None)
    return np.sqrt(np.sum(z ** 2, axis=1))


def knn_score(
    test_feats: np.ndarray,
    id_feats: np.ndarray,
    k: int = 50,
) -> np.ndarray:
    """Distance to the k-th nearest neighbour in the ID feature set."""
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nn.fit(id_feats)
    dists, _ = nn.kneighbors(test_feats)
    return dists[:, -1]


def energy_score(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """-T * log Σ exp(logit_i / T).  Higher = more OOD."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    return -T * np.log(np.sum(np.exp(shifted / T), axis=1)) - logits.max(axis=1)


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def fpr_at_tpr(
    scores: np.ndarray,
    labels: np.ndarray,
    tpr_target: float = 0.95,
) -> float:
    """False positive rate at given true positive rate."""
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.searchsorted(tpr, tpr_target)
    return float(fpr[min(idx, len(fpr) - 1)])


def compute_aupr(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under precision-recall curve. Higher = better."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    return float(auc(recall, precision))


def compute_aurc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under risk-coverage curve.

    Lower = better. Measures the expected risk when abstaining on
    high-score (most uncertain) samples first.

    The risk-coverage curve plots:
        x-axis: coverage (fraction of samples not abstained on)
        y-axis: risk (error rate on the covered samples)

    For OOD detection: a sample is "correct" if its true label matches
    the score direction (higher score = more OOD). We compute AURC
    by sorting samples from most confident (lowest score) to least
    confident (highest score) and accumulating error.
    """
    n = len(labels)
    order = np.argsort(scores)  # lowest (most confident) first
    sorted_labels = labels[order]

    # Cumulative risk: fraction of errors in the first i samples
    cum_correct = np.cumsum(sorted_labels)
    coverage = np.arange(1, n + 1) / n
    risk = cum_correct / np.arange(1, n + 1)

    # AURC = area under risk-coverage curve (trapezoidal)
    return float(np.trapezoid(risk, coverage))


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def bootstrap_auroc_ci(
    safe_scores: np.ndarray,
    fatal_scores: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float, np.ndarray]:
    """Resample safe and fatal independently; return (point, lo, hi, samples)."""
    rng = np.random.default_rng(seed)
    n_safe, n_fatal = len(safe_scores), len(fatal_scores)
    labels = np.array([0] * n_safe + [1] * n_fatal)
    point = roc_auc_score(labels, np.concatenate([safe_scores, fatal_scores]))

    aurocs = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        s = safe_scores[rng.integers(0, n_safe, n_safe)]
        f = fatal_scores[rng.integers(0, n_fatal, n_fatal)]
        aurocs[i] = roc_auc_score(labels, np.concatenate([s, f]))

    lo = float(np.percentile(aurocs, 100 * alpha / 2))
    hi = float(np.percentile(aurocs, 100 * (1 - alpha / 2)))
    return point, lo, hi, aurocs


def _fast_delong_variance(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float, float]:
    """Compute AUROC and its DeLong variance components.

    Following DeLong et al. (1988) and Sun & Xu (2014) fast algorithm.
    Returns (auroc, var_positive, var_negative).
    """
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    m, n = len(pos), len(neg)

    # Placement values: fraction of the other class each sample "beats"
    # For positive samples: V_i = (1/n) * #{neg < pos_i} + 0.5*(1/n)*#{neg == pos_i}
    # For negative samples: W_j = (1/m) * #{pos > neg_j} + 0.5*(1/m)*#{pos == neg_j}
    all_scores = np.concatenate([neg, pos])
    all_labels = np.concatenate([np.zeros(n), np.ones(m)])
    order = np.argsort(all_scores, kind="mergesort")
    sorted_labels = all_labels[order]

    # Compute ranks (average rank for ties)
    sorted_scores = all_scores[order]
    ranks = np.empty(len(sorted_scores))
    i = 0
    while i < len(sorted_scores):
        j = i
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j + 1)  # 1-indexed average rank
        ranks[i:j] = avg_rank
        i = j

    pos_ranks = ranks[sorted_labels == 1]
    auroc = (pos_ranks.sum() - m * (m + 1) / 2) / (m * n)

    # Placement values
    V = (pos_ranks - np.arange(1, m + 1)) / n  # for each positive
    W_ranks = ranks[sorted_labels == 0]
    W = 1.0 - (W_ranks - np.arange(1, n + 1)) / m  # for each negative

    var_pos = np.var(V, ddof=1) if m > 1 else 0.0
    var_neg = np.var(W, ddof=1) if n > 1 else 0.0

    return auroc, var_pos, var_neg


def delong_test(
    labels: np.ndarray,
    scores1: np.ndarray,
    scores2: np.ndarray,
) -> tuple[float, float]:
    """DeLong test for comparing two AUROCs on the same samples.

    Returns (z_statistic, p_value).
    A small p_value indicates the two AUROCs are significantly different.
    """
    auroc1, var_pos1, var_neg1 = _fast_delong_variance(labels, scores1)
    auroc2, var_pos2, var_neg2 = _fast_delong_variance(labels, scores2)

    m = int(np.sum(labels == 1))
    n = int(np.sum(labels == 0))

    var1 = var_pos1 / m + var_neg1 / n
    var2 = var_pos2 / m + var_neg2 / n

    # Covariance term (simplified — assumes independent estimators for now;
    # full covariance requires paired placement values which adds complexity)
    # For a conservative test, we use the sum of variances (no covariance reduction).
    se = np.sqrt(max(var1 + var2, 1e-12))
    z = (auroc1 - auroc2) / se
    p = 2.0 * stats.norm.sf(abs(z))

    return float(z), float(p)


def paired_permutation_test(
    labels: np.ndarray,
    scores1: np.ndarray,
    scores2: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided paired permutation test on AUROC difference.

    For each permutation, randomly swap scores1[i] and scores2[i],
    recompute AUROC for both, and record the difference.
    p-value = fraction of permuted differences >= observed difference.
    """
    rng = np.random.default_rng(seed)
    observed = roc_auc_score(labels, scores1) - roc_auc_score(labels, scores2)

    count = 0
    for _ in range(n_perm):
        swap = rng.random(len(labels)) > 0.5
        s1 = np.where(swap, scores2, scores1)
        s2 = np.where(swap, scores1, scores2)
        diff = roc_auc_score(labels, s1) - roc_auc_score(labels, s2)
        if abs(diff) >= abs(observed):
            count += 1

    return count / n_perm


# ---------------------------------------------------------------------------
# Danger ratio analysis
# ---------------------------------------------------------------------------

def factor_danger_ratios(
    id_scores: np.ndarray,
    safe_scores: np.ndarray,
    fatal_scores: np.ndarray,
    gpd_params: list,
) -> np.ndarray:
    """Per-factor danger ratio: P(fatal in tail) / P(safe in tail)."""
    K = id_scores.shape[1]
    danger = np.zeros(K)
    for k, p in enumerate(gpd_params):
        if p is None:
            danger[k] = 1.0
            continue
        t = p["threshold"]
        rate_safe = np.mean(safe_scores[:, k] > t)
        rate_fatal = np.mean(fatal_scores[:, k] > t)
        danger[k] = rate_fatal / max(rate_safe, 1e-6)
    return danger
