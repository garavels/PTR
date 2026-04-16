"""ReAct: Rectified Activations for OOD detection.

Clips penultimate-layer activations at a calibrated percentile threshold.
After EVT regularization the activation tails are sharper, so the clipping
boundary is tighter and separates ID from OOD more cleanly.
"""

import torch
from torch import Tensor

from config import ReactConfig


class ReAct:

    def __init__(self, cfg: ReactConfig):
        self.cfg = cfg
        self.threshold: float | None = cfg.threshold

    @torch.no_grad()
    def calibrate(self, model, loader, device: torch.device) -> None:
        """Set the clipping threshold from the ID validation set.

        Runs the model on every batch in *loader*, collects all
        penultimate-layer activations, and picks the value at
        ``cfg.percentile`` as the clipping threshold.
        """
        model.eval()
        all_features: list[Tensor] = []

        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            features = model.get_penultimate(images)
            all_features.append(features.cpu())

        all_features_cat = torch.cat(all_features, dim=0)
        # Compute percentile across all activation values (not per-neuron).
        self.threshold = torch.quantile(
            all_features_cat.float().flatten(),
            self.cfg.percentile / 100.0,
        ).item()

    def clip(self, features: Tensor) -> Tensor:
        """Clamp activations at the calibrated threshold."""
        if self.threshold is None:
            raise RuntimeError(
                "ReAct threshold not set. Call calibrate() first or "
                "provide a threshold in ReactConfig."
            )
        return torch.clamp(features, max=self.threshold)
