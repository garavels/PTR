"""Ablation study runner for EVT + ReAct + Energy combinations."""

import logging

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config
from inference.react import ReAct
from models.vit_backbone import ViTBackbone


@dataclass
class _MethodConfig:
    name: str
    use_evt_model: bool
    use_react: bool
    score_fn: str  # "msp" or "energy"


ABLATION_CONFIGS = [
    _MethodConfig("Baseline (MSP)",             use_evt_model=False, use_react=False, score_fn="msp"),
    _MethodConfig("Baseline + Energy",           use_evt_model=False, use_react=False, score_fn="energy"),
    _MethodConfig("Baseline + ReAct + Energy",   use_evt_model=False, use_react=True,  score_fn="energy"),
    _MethodConfig("EVT + Energy",                use_evt_model=True,  use_react=False, score_fn="energy"),
    _MethodConfig("EVT + ReAct + Energy (Full)", use_evt_model=True,  use_react=True,  score_fn="energy"),
    _MethodConfig("EVT + MSP",                   use_evt_model=True,  use_react=False, score_fn="msp"),
]


def _compute_scores(
    model: ViTBackbone,
    loader: DataLoader,
    device: torch.device,
    react: ReAct | None,
    score_fn: str,
    temperature: float = 1.0,
) -> np.ndarray:
    """Run model on a loader and return OOD scores (higher = more ID-like)."""
    model.eval()
    all_scores = []

    with torch.no_grad():
        for images, *_ in loader:
            images = images.to(device, non_blocking=True)
            features = model.get_penultimate(images)

            if react is not None:
                features = react.clip(features)

            logits = model.classify(features)

            if score_fn == "msp":
                scores = F.softmax(logits, dim=1).max(dim=1).values
            elif score_fn == "energy":
                scores = temperature * torch.logsumexp(logits / temperature, dim=1)
            else:
                raise ValueError(f"Unknown score function: {score_fn}")

            all_scores.append(scores.cpu().numpy())

    return np.concatenate(all_scores)


def _fpr_at_tpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Compute FPR at 95% TPR."""
    threshold = np.percentile(id_scores, 5)
    fpr = np.mean(ood_scores >= threshold)
    return float(fpr)


class AblationRunner:

    def __init__(self, cfg: Config, device: torch.device):
        self.cfg = cfg
        self.device = device

    def _load_model(self, path: str, use_evt: bool) -> ViTBackbone:
        """Load model weights from checkpoint.

        For ablation, we need both the baseline and EVT checkpoints.
        The path should point to a directory containing 'baseline.pth' and 'evt.pth',
        or directly to a checkpoint file if use_evt selects which to load.
        """
        ckpt_path = Path(path)
        if ckpt_path.is_dir():
            fname = "evt.pth" if use_evt else "baseline.pth"
            ckpt_path = ckpt_path / fname

        model = ViTBackbone(self.cfg)
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if "model" in state_dict:
            state_dict = state_dict["model"]
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def run(
        self,
        model_path: str,
        id_loader: DataLoader,
        ood_loaders: dict[str, DataLoader],
        log_to_wandb: bool = False,
    ) -> pd.DataFrame:
        """Run all ablation configurations and return FPR95 results.

        Parameters
        ----------
        model_path : str
            Directory containing 'baseline.pth' and 'evt.pth'.
        id_loader : DataLoader
            In-distribution validation set.
        ood_loaders : dict
            Mapping from OOD dataset name to its DataLoader.
        log_to_wandb : bool
            If True, log results table and per-method metrics to wandb.

        Returns
        -------
        DataFrame with columns: method, <ood_dataset_1>, ..., <ood_dataset_n>, mean.
        """
        rows = []

        for method_cfg in ABLATION_CONFIGS:
            model = self._load_model(model_path, use_evt=method_cfg.use_evt_model)

            react = None
            if method_cfg.use_react:
                react = ReAct(self.cfg.react)
                react.calibrate(model, id_loader, self.device)

            id_scores = _compute_scores(
                model, id_loader, self.device,
                react=react,
                score_fn=method_cfg.score_fn,
                temperature=self.cfg.energy.temperature,
            )

            row: dict[str, Any] = {"method": method_cfg.name}
            fpr_values = []

            for ds_name, ood_loader in ood_loaders.items():
                ood_scores = _compute_scores(
                    model, ood_loader, self.device,
                    react=react,
                    score_fn=method_cfg.score_fn,
                    temperature=self.cfg.energy.temperature,
                )
                fpr = _fpr_at_tpr95(id_scores, ood_scores)
                row[ds_name] = fpr
                fpr_values.append(fpr)

            row["mean"] = np.mean(fpr_values)
            rows.append(row)

        df = pd.DataFrame(rows)

        if log_to_wandb:
            try:
                import wandb
                if wandb.run is not None:
                    wandb_table = wandb.Table(dataframe=df)
                    wandb.log({"ablation/fpr95_table": wandb_table})
                    for _, r in df.iterrows():
                        method_key = r["method"].replace(" ", "_").replace("+", "_")
                        wandb.log({f"ablation/{method_key}/mean_fpr95": r["mean"]})
            except ImportError:
                logging.getLogger(__name__).warning(
                    "wandb not installed — skipping ablation logging"
                )

        return df


def plot_ablation_results(
    results: pd.DataFrame, save_path: str, log_to_wandb: bool = False,
) -> None:
    """Grouped bar chart of FPR95 across OOD datasets and method variants."""
    ood_cols = [c for c in results.columns if c not in ("method", "mean")]
    methods = results["method"].tolist()
    n_methods = len(methods)
    n_datasets = len(ood_cols)

    x = np.arange(n_datasets)
    width = 0.8 / n_methods

    fig, ax = plt.subplots(figsize=(max(10, n_datasets * 2.5), 6))

    full_hybrid_idx = None
    for i, method in enumerate(methods):
        if "Full" in method:
            full_hybrid_idx = i

    for i, method in enumerate(methods):
        values = results.loc[results["method"] == method, ood_cols].values[0]
        offset = (i - n_methods / 2 + 0.5) * width

        edgecolor = "black" if i == full_hybrid_idx else "none"
        linewidth = 1.5 if i == full_hybrid_idx else 0
        alpha = 1.0 if i == full_hybrid_idx else 0.75

        bars = ax.bar(
            x + offset,
            values * 100,
            width,
            label=method,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
        )

    ax.set_xlabel("OOD Dataset", fontsize=12)
    ax.set_ylabel("FPR95 (%)", fontsize=12)
    ax.set_title("Ablation: FPR95 Across Methods and OOD Datasets", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in ood_cols], fontsize=10)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if log_to_wandb:
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({"ablation/fpr95_chart": wandb.Image(fig)})
        except ImportError:
            pass

    plt.close(fig)
