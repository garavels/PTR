"""Full OOD evaluation: energy scoring, ReAct, and ablation tables."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

from config import Config
from inference.energy import EnergyScorer
from inference.react import ReAct
from models.vit_backbone import ViTBackbone

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# wandb helpers (mirrors train.py pattern)
# ---------------------------------------------------------------------------

_wandb_run = None


def _init_wandb_eval(cfg: Config, checkpoint: str):
    global _wandb_run
    if not cfg.wandb.enabled:
        return
    try:
        import wandb
        from dataclasses import asdict
        _wandb_run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            group=cfg.wandb.group or "eval",
            name=f"{cfg.experiment_name}_eval",
            tags=cfg.wandb.tags + ["eval"],
            config={**asdict(cfg), "checkpoint": checkpoint},
            job_type="evaluation",
        )
    except ImportError:
        logger.warning("wandb not installed — skipping logging")


def _log_wandb(metrics: dict, step: int | None = None, commit: bool = True):
    if _wandb_run is None:
        return
    import wandb
    wandb.log(metrics, step=step, commit=commit)


def _finish_wandb(results_csv: str | None = None):
    if _wandb_run is None:
        return
    import wandb
    if results_csv and Path(results_csv).exists():
        artifact = wandb.Artifact(
            "ood-eval-results", type="evaluation",
            description="OOD evaluation results CSV",
        )
        artifact.add_file(results_csv)
        _wandb_run.log_artifact(artifact)
    wandb.finish()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict:
    """Compute FPR95, AUROC, and AUPR from raw energy scores.

    Convention: *lower* (more negative) energy = in-distribution.
    We treat ID as the positive class and OOD as negative.
    A sample is declared OOD when its energy exceeds a threshold.
    """
    labels = np.concatenate([
        np.ones(len(id_scores)),   # ID → positive
        np.zeros(len(ood_scores)), # OOD → negative
    ])
    # Negate scores so that higher value = more likely ID,
    # which is the convention sklearn expects for the positive class.
    scores = np.concatenate([-id_scores, -ood_scores])

    auroc = roc_auc_score(labels, scores)

    precision, recall, _ = precision_recall_curve(labels, scores)
    aupr = auc(recall, precision)

    fpr95 = _fpr_at_tpr(labels, scores, tpr_target=0.95)

    return {"FPR95": fpr95, "AUROC": auroc, "AUPR": aupr}


def _fpr_at_tpr(labels: np.ndarray, scores: np.ndarray, tpr_target: float) -> float:
    """FPR at the threshold where TPR = *tpr_target* (e.g. 0.95)."""
    id_scores = scores[labels == 1]
    ood_scores = scores[labels == 0]
    # Threshold = the score below which we'd miss (1 - tpr_target) of ID.
    threshold = np.percentile(id_scores, 100 * (1 - tpr_target))
    # FPR = fraction of OOD samples that score above the threshold.
    fpr = np.mean(ood_scores >= threshold)
    return float(fpr)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _collect_scores(
    model,
    loader: DataLoader,
    energy_scorer: EnergyScorer,
    device: torch.device,
    react: ReAct | None = None,
) -> np.ndarray:
    """Run scoring on every batch and return concatenated numpy array."""
    all_scores: list[np.ndarray] = []
    for images, _ in loader:
        scores = energy_scorer.score_batch(model, images, device, react=react)
        all_scores.append(scores.cpu().numpy())
    return np.concatenate(all_scores)


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class OODEvaluator:

    def __init__(self, model: ViTBackbone, cfg: Config, device: torch.device):
        self.model = model
        self.cfg = cfg
        self.device = device

        self.react = ReAct(cfg.react)
        self.energy = EnergyScorer(cfg.energy)

    def calibrate_react(self, id_val_loader: DataLoader) -> None:
        """Calibrate ReAct threshold on the ID validation set."""
        self.react.calibrate(self.model, id_val_loader, self.device)

    # ---- single dataset ---------------------------------------------------

    def evaluate_dataset(
        self,
        id_loader: DataLoader,
        ood_loader: DataLoader,
        dataset_name: str,
    ) -> dict:
        """Evaluate one OOD dataset under three regimes.

        Returns a dict with rows keyed by method name, each containing
        FPR95 / AUROC / AUPR.
        """
        self.model.eval()

        # Energy only (no ReAct).
        id_energy = _collect_scores(
            self.model, id_loader, self.energy, self.device, react=None,
        )
        ood_energy = _collect_scores(
            self.model, ood_loader, self.energy, self.device, react=None,
        )

        # ReAct + Energy.
        id_react = _collect_scores(
            self.model, id_loader, self.energy, self.device, react=self.react,
        )
        ood_react = _collect_scores(
            self.model, ood_loader, self.energy, self.device, react=self.react,
        )

        results = {
            "dataset": dataset_name,
            "energy": compute_metrics(id_energy, ood_energy),
            "react+energy": compute_metrics(id_react, ood_react),
        }
        return results

    # ---- all datasets -----------------------------------------------------

    def evaluate_all(
        self,
        id_loader: DataLoader,
        ood_loaders: dict[str, DataLoader],
    ) -> pd.DataFrame:
        """Run evaluation on every OOD dataset and return a flat table."""
        rows: list[dict] = []
        for ds_idx, (ds_name, ood_loader) in enumerate(ood_loaders.items()):
            result = self.evaluate_dataset(id_loader, ood_loader, ds_name)
            for method in ("energy", "react+energy"):
                row = {"dataset": ds_name, "method": method}
                row.update(result[method])
                rows.append(row)
                # Log per-dataset metrics to wandb
                _log_wandb({
                    f"{ds_name}/{method}/FPR95": result[method]["FPR95"],
                    f"{ds_name}/{method}/AUROC": result[method]["AUROC"],
                    f"{ds_name}/{method}/AUPR": result[method]["AUPR"],
                }, step=ds_idx)
        df = pd.DataFrame(rows)
        # Log summary table to wandb
        if _wandb_run is not None:
            import wandb
            wandb_table = wandb.Table(dataframe=df)
            _wandb_run.log({"eval/results_table": wandb_table})
            # Log aggregated means
            for method in ("energy", "react+energy"):
                method_rows = df[df["method"] == method]
                _log_wandb({
                    f"mean/{method}/FPR95": method_rows["FPR95"].mean(),
                    f"mean/{method}/AUROC": method_rows["AUROC"].mean(),
                    f"mean/{method}/AUPR": method_rows["AUPR"].mean(),
                })
        return df

    # ---- ablation across models -------------------------------------------

    def run_ablation(
        self,
        id_loader: DataLoader,
        ood_loaders: dict[str, DataLoader],
        models: dict[str, ViTBackbone],
    ) -> pd.DataFrame:
        """Compare multiple models (e.g. baseline vs EVT vs hybrid).

        *models* maps a label (e.g. ``"baseline"``) to a loaded model.
        For each model the full evaluate_all table is produced and tagged
        with the model label.
        """
        frames: list[pd.DataFrame] = []
        for label, model in models.items():
            self.model = model
            self.calibrate_react(id_loader)
            df = self.evaluate_all(id_loader, ood_loaders)
            df.insert(0, "model", label)
            frames.append(df)
        return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Pretty-printing
# ---------------------------------------------------------------------------

def print_results_table(results: pd.DataFrame) -> None:
    """Print a nicely formatted results table to stdout."""
    float_cols = ["FPR95", "AUROC", "AUPR"]
    fmt = {c: "{:.2%}".format for c in float_cols if c in results.columns}
    print(results.to_string(index=False, formatters=fmt))
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OOD evaluation for EVT models")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to model checkpoint (.pt)")
    p.add_argument("--config", type=str, default=None,
                   help="Path to config JSON (default: checkpoint dir)")
    p.add_argument("--output", type=str, default="results.csv",
                   help="Where to save the results CSV")
    p.add_argument("--device", type=str, default="cuda",
                   help="Device (cuda / cpu / mps)")
    p.add_argument("--no-wandb", action="store_true",
                   help="Disable wandb logging for this eval run")
    return p


def _load_model(ckpt_path: str, cfg: Config, device: torch.device) -> ViTBackbone:
    model = ViTBackbone(cfg)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def main() -> None:
    args = _build_argparser().parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    device = torch.device(args.device)

    # Config -----------------------------------------------------------------
    if args.config is not None:
        cfg = Config.load(Path(args.config))
    else:
        cfg_path = Path(args.checkpoint).parent / "config.json"
        if cfg_path.exists():
            cfg = Config.load(cfg_path)
        else:
            cfg = Config()

    if args.no_wandb:
        cfg.wandb.enabled = False

    from data.ood_datasets import HF_DATASETS
    cfg.eval.ood_datasets = [d for d in cfg.eval.ood_datasets if d in HF_DATASETS]

    # wandb ------------------------------------------------------------------
    _init_wandb_eval(cfg, args.checkpoint)

    # Model ------------------------------------------------------------------
    model = _load_model(args.checkpoint, cfg, device)

    # Data loaders -----------------------------------------------------------
    from data.imagenet import get_imagenet_loaders
    from data.ood_datasets import get_all_ood_loaders

    _, id_loader = get_imagenet_loaders(cfg)
    ood_loaders = get_all_ood_loaders(cfg)

    # Evaluate ---------------------------------------------------------------
    evaluator = OODEvaluator(model, cfg, device)
    evaluator.calibrate_react(id_loader)
    results = evaluator.evaluate_all(id_loader, ood_loaders)

    # Output -----------------------------------------------------------------
    results.to_csv(args.output, index=False)
    print(f"Results saved to {args.output}\n")
    print_results_table(results)

    _finish_wandb(results_csv=args.output)


if __name__ == "__main__":
    main()
