"""ViT backbone with projection head for EVT-regularized training."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from config import Config, ModelConfig


class ViTBackbone(nn.Module):

    def __init__(self, cfg: Config | ModelConfig, num_classes: int | None = None):
        super().__init__()
        if isinstance(cfg, Config):
            num_classes = num_classes or cfg.data.num_classes
            model_cfg = cfg.model
        else:
            model_cfg = cfg
            assert num_classes is not None, "num_classes required when passing ModelConfig"
        self.cfg = model_cfg

        self.backbone = timm.create_model(
            model_cfg.backbone, pretrained=model_cfg.pretrained, num_classes=0,
            drop_rate=model_cfg.drop_rate,
        )

        self.proj_head = nn.Sequential(
            nn.Linear(model_cfg.embed_dim, model_cfg.embed_dim),
            nn.GELU(),
            nn.Linear(model_cfg.embed_dim, model_cfg.proj_dim),
        )

        self.cls_head = nn.Linear(model_cfg.embed_dim, num_classes)

        if model_cfg.freeze_layers > 0:
            self.freeze_backbone(model_cfg.freeze_layers)

    def freeze_backbone(self, n_layers: int) -> None:
        """Freeze patch embedding and the first n transformer blocks."""
        for param in self.backbone.patch_embed.parameters():
            param.requires_grad = False
        for param in self.backbone.cls_token.data:
            pass  # cls_token is a parameter, handled below
        self.backbone.cls_token.requires_grad = False
        self.backbone.pos_embed.requires_grad = False

        for i, block in enumerate(self.backbone.blocks):
            if i >= n_layers:
                break
            for param in block.parameters():
                param.requires_grad = False

    def get_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw backbone features (768D) without heads."""
        return self.backbone(x)

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        """Classification head only — used by ReAct + Energy pipeline."""
        return self.cls_head(features)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        embeddings = self.proj_head(features)
        embeddings = nn.functional.normalize(embeddings, dim=-1)
        logits = self.cls_head(features)
        return {
            "logits": logits,
            "embeddings": embeddings,
            "features": features,
        }
