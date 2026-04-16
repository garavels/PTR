import torch
import torch.nn as nn
from torch import Tensor


class OnlineCentroids(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int, momentum: float = 0.99):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.momentum = momentum
        self.register_buffer("centroids", torch.zeros(num_classes, embed_dim))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))

    @torch.no_grad()
    def update(self, embeddings: Tensor, labels: Tensor) -> None:
        for c in labels.unique():
            mask = labels == c
            batch_mean = embeddings[mask].mean(dim=0)
            if not self.initialized[c]:
                self.centroids[c] = batch_mean
                self.initialized[c] = True
            else:
                self.centroids[c] = (
                    self.momentum * self.centroids[c]
                    + (1 - self.momentum) * batch_mean
                )

    def get(self, label: int) -> Tensor:
        return self.centroids[label]

    def get_all(self) -> Tensor:
        return self.centroids

    def distances(self, embeddings: Tensor, labels: Tensor) -> Tensor:
        class_centroids = self.centroids[labels]
        return torch.norm(embeddings - class_centroids, dim=1)
