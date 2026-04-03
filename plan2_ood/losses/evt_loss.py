"""
EVT-regularized tail shaping loss.

Penalizes the embedding distribution's tail so that per-class radial
distances follow a Generalized Pareto Distribution (GPD) with a controlled
shape parameter xi, and tail dimensions remain independent (low chi).

Supports three modes via EVTConfig.mode:
  - "full":     GPD penalty + chi (independence) penalty
  - "chi_only": only the independence penalty (no GPD shape constraint)
  - "gpd_only": only the GPD penalty (no independence constraint)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from config import EVTConfig
from utils.centroids import OnlineCentroids


class EVTTailLoss(nn.Module):

    def __init__(self, cfg: EVTConfig):
        super().__init__()
        self.cfg = cfg

    def _select_exceedances(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        centroids: OnlineCentroids,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For each class, select the top tail_fraction of points by distance
        from the centroid. Returns (exceedance_vectors, radial_distances,
        thresholds) concatenated across classes."""
        all_exc = []
        all_radii = []
        all_thresholds = []

        for c in labels.unique():
            mask = labels == c
            emb_c = embeddings[mask]
            centroid = centroids.get(c.item()).detach()

            diffs = emb_c - centroid
            radii = torch.norm(diffs, dim=-1)

            k = max(1, int(self.cfg.tail_fraction * len(radii)))
            threshold = torch.topk(radii, k, largest=True).values[-1]

            tail_mask = radii >= threshold
            all_exc.append(diffs[tail_mask])
            all_radii.append(radii[tail_mask] - threshold)
            all_thresholds.append(threshold.unsqueeze(0))

        if not all_exc:
            device = embeddings.device
            d = embeddings.shape[1]
            return (
                torch.zeros(1, d, device=device),
                torch.zeros(1, device=device),
                torch.zeros(1, device=device),
            )

        return (
            torch.cat(all_exc, dim=0),
            torch.cat(all_radii, dim=0),
            torch.cat(all_thresholds, dim=0),
        )

    def _hyvarinen_score_penalty(
        self, exceedances: torch.Tensor, radii: torch.Tensor,
    ) -> torch.Tensor:
        """Soft GPD constraint on the radial exceedances."""
        xi = 0.1
        eps = 1e-6

        u = radii + eps
        sigma_hat = u.mean() + eps

        n = len(u)
        sorted_u, _ = torch.sort(u)

        probs = torch.arange(1, n + 1, device=u.device, dtype=u.dtype) / (n + 1)
        target_quantiles = (sigma_hat / xi) * ((1 - probs).pow(-xi) - 1)

        return torch.mean((sorted_u - target_quantiles) ** 2)

    def _tail_dependence_penalty(self, exceedances: torch.Tensor) -> torch.Tensor:
        """Push tail-point embedding dimensions toward independence:
        penalize ||Corr - I||^2_F."""
        if exceedances.shape[0] < 2:
            return torch.tensor(0.0, device=exceedances.device)

        exc = exceedances - exceedances.mean(dim=0, keepdim=True)
        std = exc.std(dim=0, keepdim=True).clamp(min=1e-8)
        exc = exc / std

        d = exc.shape[1]
        corr = (exc.T @ exc) / (exc.shape[0] - 1)
        identity = torch.eye(d, device=corr.device)

        return torch.sum((corr - identity) ** 2) / (d * d)

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        centroids: OnlineCentroids,
    ) -> dict[str, torch.Tensor]:
        exceedances, radii, _ = self._select_exceedances(embeddings, labels, centroids)

        mode = self.cfg.mode
        zero = torch.tensor(0.0, device=embeddings.device)

        if mode == "chi_only":
            gpd_penalty = zero
            chi_penalty = self._tail_dependence_penalty(exceedances)
        elif mode == "gpd_only":
            gpd_penalty = self._hyvarinen_score_penalty(exceedances, radii)
            chi_penalty = zero
        else:  # "full"
            gpd_penalty = self._hyvarinen_score_penalty(exceedances, radii)
            chi_penalty = self._tail_dependence_penalty(exceedances)

        total = gpd_penalty + self.cfg.chi_weight * chi_penalty

        return {
            "evt_loss": total,
            "gpd_penalty": gpd_penalty.detach(),
            "chi_penalty": chi_penalty.detach(),
        }
