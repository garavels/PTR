"""Standard classification losses for the EVT training pipeline."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):

    def __init__(self, num_classes: int = 1000, label_smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return F.cross_entropy(
            logits, targets, label_smoothing=self.label_smoothing,
        )
