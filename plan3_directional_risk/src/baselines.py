"""
baselines.py — Post-hoc OOD scoring methods.

All methods operate on pre-extracted features (768D) or logits (1000D).
No retraining required — purely post-hoc.

Feature-based methods (need 768D ViT features):
    vim_score              — Virtual-logit Matching (Wang et al. 2022)
    relative_mahalanobis   — Relative Mahalanobis Distance (Ren et al. 2021)
    knn_plus_score         — KNN with L2-normalised features (Sun et al. 2022)
    cosine_knn_score       — KNN using cosine distance

Logit-based methods (need 1000D logits):
    energy_score           — Energy score (Liu et al. 2020)
    max_logit_score        — MaxLogit (Hendrycks et al. 2022)
    react_score            — ReAct + Energy (Sun et al. 2021)
    ash_score              — ASH-B + Energy (Djurisic et al. 2023)
    kl_matching_score      — KL divergence to nearest class centroid softmax

Usage:
    from plan3_directional_risk.src.baselines import vim_score, energy_score, ...
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.neighbors import NearestNeighbors
from sklearn.covariance import LedoitWolf


# ---------------------------------------------------------------------------
# Feature-based methods
# ---------------------------------------------------------------------------

def vim_score(
    test_feats: np.ndarray,
    id_feats: np.ndarray,
    dim_subspace: int | None = None,
) -> np.ndarray:
    """Virtual-logit Matching (Wang et al. 2022, CVPR).

    Projects features onto the principal subspace of ID and scores based on
    the norm of the residual (component outside the subspace). Larger residual
    = more likely OOD.

    Args:
        test_feats: (N, D) test features
        id_feats:   (M, D) ID features
        dim_subspace: rank of principal subspace; defaults to D//2
    """
    D = id_feats.shape[1]
    if dim_subspace is None:
        dim_subspace = D // 2

    # Compute PCA on centred ID features
    mu = id_feats.mean(axis=0)
    centered = id_feats - mu
    _, S, Vt = np.linalg.svd(centered, full_matrices=False)
    # Keep top-dim_subspace principal components
    P = Vt[:dim_subspace].T  # (D, dim_subspace) projection matrix

    # Residual = component orthogonal to principal subspace
    test_centered = test_feats - mu
    projected = test_centered @ P @ P.T
    residual = test_centered - projected
    return np.linalg.norm(residual, axis=1)


def relative_mahalanobis(
    test_feats: np.ndarray,
    id_feats: np.ndarray,
    background_feats: np.ndarray | None = None,
    n_background: int = 5000,
    seed: int = 42,
) -> np.ndarray:
    """Relative Mahalanobis Distance (Ren et al. 2021).

    Score = Maha(test, ID) − Maha(test, background).
    Background is uniform noise in the same feature space, providing a
    normalisation that removes spurious distance inflation from high-D geometry.
    """
    if background_feats is None:
        rng = np.random.default_rng(seed)
        lo = id_feats.min(axis=0)
        hi = id_feats.max(axis=0)
        background_feats = rng.uniform(lo, hi, size=(n_background, id_feats.shape[1]))

    def _maha_full(feats, ref):
        mu = ref.mean(axis=0)
        try:
            cov = LedoitWolf().fit(ref).covariance_
            cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            # Fallback to diagonal
            var = ref.var(axis=0) + 1e-8
            cov_inv = np.diag(1.0 / var)
        diff = feats - mu
        return np.sqrt(np.sum(diff @ cov_inv * diff, axis=1))

    maha_id = _maha_full(test_feats, id_feats)
    maha_bg = _maha_full(test_feats, background_feats)
    return maha_id - maha_bg


def knn_plus_score(
    test_feats: np.ndarray,
    id_feats: np.ndarray,
    k: int = 50,
) -> np.ndarray:
    """KNN+ with L2-normalised features (Sun et al. 2022).

    L2 normalisation maps all features to the unit hypersphere,
    making Euclidean distance equivalent to cosine distance.
    """
    id_norm = id_feats / (np.linalg.norm(id_feats, axis=1, keepdims=True) + 1e-8)
    test_norm = test_feats / (np.linalg.norm(test_feats, axis=1, keepdims=True) + 1e-8)

    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nn.fit(id_norm)
    dists, _ = nn.kneighbors(test_norm)
    return dists[:, -1]


def cosine_knn_score(
    test_feats: np.ndarray,
    id_feats: np.ndarray,
    k: int = 50,
) -> np.ndarray:
    """KNN using cosine distance directly."""
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", n_jobs=-1)
    nn.fit(id_feats)
    dists, _ = nn.kneighbors(test_feats)
    return dists[:, -1]


# ---------------------------------------------------------------------------
# Logit-based methods
# ---------------------------------------------------------------------------

def energy_score(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Energy score (Liu et al. 2020, NeurIPS).

    E(x) = −T·log Σ exp(f_i(x)/T). Higher = more OOD.
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted / T), axis=1))
    return -(shifted.max(axis=1) * 0 + logits.max(axis=1) + T * lse)


def max_logit_score(logits: np.ndarray) -> np.ndarray:
    """MaxLogit (Hendrycks et al. 2022). Lower max = more OOD.

    We negate so higher = more OOD (consistent with other scorers).
    """
    return -logits.max(axis=1)


def react_score(
    logits: np.ndarray,
    features: np.ndarray,
    id_features: np.ndarray,
    percentile: float = 90.0,
    T: float = 1.0,
) -> np.ndarray:
    """ReAct + Energy (Sun et al. 2021, NeurIPS).

    Rectify activations at the p-th percentile of ID activations,
    then compute energy score. The rectification suppresses
    overconfident OOD activations.

    Note: when applied post-hoc to extracted features, we clip features
    at the percentile threshold and re-compute a simplified energy.
    Since we don't have the classification head, we use the clipped
    features directly with the logits (assuming logits were computed
    from unclipped features — this is a standard approximation).
    """
    threshold = np.percentile(id_features, percentile)
    # ReAct clips activations at threshold
    clipped_feats = np.clip(features, None, threshold)

    # Since we can't re-run the head, we use the ratio of clipped vs
    # unclipped feature norms to scale the energy score
    scale = np.linalg.norm(clipped_feats, axis=1) / (
        np.linalg.norm(features, axis=1) + 1e-8
    )
    base_energy = energy_score(logits, T)
    # Higher base_energy = more OOD; scale < 1 for OOD (more clipped)
    # Combined: react = energy adjusted by clipping effect
    return base_energy * scale


def ash_score(
    logits: np.ndarray,
    features: np.ndarray,
    percentile: float = 90.0,
    T: float = 1.0,
) -> np.ndarray:
    """ASH-S (Activation SHaping, Scaling variant) + Energy proxy
    (Djurisic et al. 2023, ICLR).

    Prunes activations below the sample-wise p-th percentile, rescales
    surviving activations so the sample-wise sum equals the original
    (ASH-S), then multiplies Energy by the ratio of shaped to original
    feature norms — a per-sample adjustment in the same post-hoc spirit
    as the ReAct approximation used here.

    The previous `alive_frac`-based scaling was degenerate: since a
    per-sample percentile always leaves ~10% of dims alive, the scale
    was a constant across samples and ASH collapsed to Energy. This
    version uses the norm ratio of shaped-vs-original features, which
    varies per sample.

    Not equivalent to published ASH (which re-runs the classifier head
    on shaped penultimate features) — state this limitation in §3.3.
    """
    thresholds = np.percentile(features, percentile, axis=1, keepdims=True)
    mask = features >= thresholds
    shaped = np.where(mask, features, 0.0)

    # ASH-S: rescale survivors so sample-wise sum matches original
    orig_sum = features.sum(axis=1, keepdims=True)
    shaped_sum = shaped.sum(axis=1, keepdims=True) + 1e-8
    shaped_s = shaped * (orig_sum / shaped_sum)

    scale = np.linalg.norm(shaped_s, axis=1) / (
        np.linalg.norm(features, axis=1) + 1e-8
    )
    base_energy = energy_score(logits, T)
    return base_energy * scale


def kl_matching_score(
    test_logits: np.ndarray,
    id_logits: np.ndarray,
    n_centroids: int = 10,
    T: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """KL-Matching (Hendrycks et al. 2022).

    Compute softmax of logits, find ID clusters via k-means,
    then score = min KL divergence to nearest cluster centroid softmax.
    """
    from sklearn.cluster import KMeans

    def _softmax(x, temp):
        e = np.exp((x - x.max(axis=1, keepdims=True)) / temp)
        return e / e.sum(axis=1, keepdims=True)

    id_probs = _softmax(id_logits, T)
    test_probs = _softmax(test_logits, T)

    # K-means on ID softmax vectors
    km = KMeans(n_clusters=n_centroids, random_state=seed, n_init=3)
    km.fit(id_probs)
    centroids = km.cluster_centers_
    centroids = np.clip(centroids, 1e-10, None)
    centroids = centroids / centroids.sum(axis=1, keepdims=True)

    # KL(test || each centroid), take minimum
    scores = np.full(len(test_logits), np.inf)
    for c in centroids:
        kl = np.sum(test_probs * np.log(test_probs / (c + 1e-10) + 1e-10), axis=1)
        scores = np.minimum(scores, kl)

    return scores


# ---------------------------------------------------------------------------
# Registry for easy iteration
# ---------------------------------------------------------------------------

# Methods that need only features (768D)
FEATURE_METHODS = {
    "ViM": vim_score,
    "RMD": relative_mahalanobis,
    "KNN+": knn_plus_score,
    "Cosine KNN": cosine_knn_score,
}

# Methods that need logits (1000D)
LOGIT_METHODS = {
    "Energy": energy_score,
    "MaxLogit": max_logit_score,
    "KL-Matching": kl_matching_score,
}

# Methods that need both features and logits
HYBRID_METHODS = {
    "ReAct": react_score,
    "ASH": ash_score,
}
