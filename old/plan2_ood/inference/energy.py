"""Energy-based OOD scoring.

E(x) = -T * logsumexp(f(x) / T)

More negative energy → more in-distribution.
Higher (less negative) energy → more OOD.
"""

from __future__ import annotations

import torch
from torch import Tensor

from config import EnergyConfig
from inference.react import ReAct


class EnergyScorer:

    def __init__(self, cfg: EnergyConfig):
        self.T = cfg.temperature

    def score(self, logits: Tensor) -> Tensor:
        """Per-sample energy: -T * logsumexp(logits / T)."""
        return -self.T * torch.logsumexp(logits / self.T, dim=-1)

    @torch.no_grad()
    def score_batch(
        self,
        model,
        images: Tensor,
        device: torch.device,
        react: ReAct | None = None,
    ) -> Tensor:
        """Full scoring pipeline for a batch of images.

        1. Extract penultimate features via ``model.get_penultimate``.
        2. Optionally clip features with ReAct.
        3. Pass (clipped) features through the classification head
           (``model.cls_head``) to obtain logits.
        4. Return per-sample energy scores.

        Note: the model must expose ``cls_head`` (an ``nn.Linear`` layer).
        ``ViTBackbone`` already satisfies this.
        """
        model.eval()
        images = images.to(device, non_blocking=True)

        features = model.get_penultimate(images)
        if react is not None:
            features = react.clip(features)
        logits = model.classify(features)

        return self.score(logits)
