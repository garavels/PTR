"""Tail dependence and EVT analysis for embedding distributions."""

import logging

import numpy as np
import pandas as pd
from scipy.stats import genpareto, rankdata


def compute_tail_index(
    distances: np.ndarray,
    threshold_quantile: float = 0.95,
) -> dict:
    """Fit a Generalized Pareto Distribution to exceedances above a threshold.

    Parameters
    ----------
    distances : array of shape (n_samples,)
        Distance values (e.g., from class centroids).
    threshold_quantile : float
        Quantile used to define the exceedance threshold.

    Returns
    -------
    dict with keys: xi (shape), sigma (scale), threshold, n_exceedances.
    """
    threshold = np.quantile(distances, threshold_quantile)
    exceedances = distances[distances > threshold] - threshold

    if len(exceedances) < 10:
        return {
            "xi": np.nan,
            "sigma": np.nan,
            "threshold": threshold,
            "n_exceedances": len(exceedances),
        }

    xi, loc, sigma = genpareto.fit(exceedances, floc=0)
    return {
        "xi": xi,
        "sigma": sigma,
        "threshold": threshold,
        "n_exceedances": len(exceedances),
    }


def compute_tail_dependence_eta(
    embeddings: np.ndarray,
    n_pairs: int = 50,
    threshold: float = 0.95,
) -> np.ndarray:
    """Estimate bivariate tail dependence coefficient eta for random dimension pairs.

    eta is in (0, 1]:
      - eta = 1  -> asymptotic dependence
      - eta = 0.5 -> independence
      - eta < 0.5 -> negative tail association

    After EVT regularization, eta should move closer to 0.5.

    Parameters
    ----------
    embeddings : array of shape (n_samples, d)
    n_pairs : int
        Number of random dimension pairs to evaluate.
    threshold : float
        Probability threshold u for tail exceedance.

    Returns
    -------
    Array of shape (n_pairs,) with eta estimates.
    """
    n_samples, d = embeddings.shape
    rng = np.random.default_rng(42)

    pairs = np.column_stack([
        rng.integers(0, d, size=n_pairs),
        rng.integers(0, d, size=n_pairs),
    ])
    # Avoid identical pairs
    mask = pairs[:, 0] == pairs[:, 1]
    pairs[mask, 1] = (pairs[mask, 1] + 1) % d

    etas = np.empty(n_pairs)
    for idx, (i, j) in enumerate(pairs):
        u1 = rankdata(embeddings[:, i]) / (n_samples + 1)
        u2 = rankdata(embeddings[:, j]) / (n_samples + 1)

        p_joint = np.mean((u1 > threshold) & (u2 > threshold))
        p_marginal = np.mean(u1 > threshold)

        if p_joint <= 0 or p_marginal <= 0 or p_marginal >= 1:
            etas[idx] = np.nan
        else:
            etas[idx] = np.log(p_joint) / np.log(p_marginal)

    return etas


def compare_tail_statistics(
    baseline_embeds: np.ndarray,
    evt_embeds: np.ndarray,
    labels: np.ndarray,
    max_classes: int = 20,
    n_pairs: int = 50,
    log_to_wandb: bool = False,
) -> pd.DataFrame:
    """Compare tail index and tail dependence between baseline and EVT models.

    Parameters
    ----------
    baseline_embeds : array of shape (n, d)
    evt_embeds : array of shape (n, d)
    labels : array of shape (n,) with integer class labels
    max_classes : int
        Cap on number of classes to analyze (for speed).
    n_pairs : int
        Number of dimension pairs for eta estimation.

    Returns
    -------
    DataFrame with columns: class, baseline_xi, evt_xi, baseline_eta_mean, evt_eta_mean.
    """
    unique_classes = np.unique(labels)
    if len(unique_classes) > max_classes:
        rng = np.random.default_rng(0)
        unique_classes = rng.choice(unique_classes, max_classes, replace=False)
        unique_classes.sort()

    rows = []
    for cls in unique_classes:
        mask = labels == cls

        bl_cls = baseline_embeds[mask]
        evt_cls = evt_embeds[mask]

        bl_centroid = bl_cls.mean(axis=0)
        evt_centroid = evt_cls.mean(axis=0)

        bl_dists = np.linalg.norm(bl_cls - bl_centroid, axis=1)
        evt_dists = np.linalg.norm(evt_cls - evt_centroid, axis=1)

        bl_tail = compute_tail_index(bl_dists)
        evt_tail = compute_tail_index(evt_dists)

        bl_eta = compute_tail_dependence_eta(bl_cls, n_pairs=n_pairs)
        evt_eta = compute_tail_dependence_eta(evt_cls, n_pairs=n_pairs)

        rows.append({
            "class": cls,
            "baseline_xi": bl_tail["xi"],
            "evt_xi": evt_tail["xi"],
            "baseline_eta_mean": np.nanmean(bl_eta),
            "evt_eta_mean": np.nanmean(evt_eta),
        })

    df = pd.DataFrame(rows)

    if log_to_wandb:
        try:
            import wandb
            if wandb.run is not None:
                wandb_table = wandb.Table(dataframe=df)
                wandb.log({"diagnostics/tail_statistics": wandb_table})
                wandb.log({
                    "diagnostics/baseline_xi_mean": df["baseline_xi"].mean(),
                    "diagnostics/evt_xi_mean": df["evt_xi"].mean(),
                    "diagnostics/baseline_eta_mean": df["baseline_eta_mean"].mean(),
                    "diagnostics/evt_eta_mean": df["evt_eta_mean"].mean(),
                })
        except ImportError:
            logging.getLogger(__name__).warning(
                "wandb not installed — skipping tail analysis logging"
            )

    return df
