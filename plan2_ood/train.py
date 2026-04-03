"""
Training script for EVT-Regularized Tail Shaping on ImageNet-1K.

Usage:
    python train.py --mode baseline    # Train without EVT loss
    python train.py --mode evt         # Train with EVT tail-shaping loss
    python train.py --config config.json  # Load custom config
"""

import argparse
import json
import logging
import os
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from config import Config
from data.imagenet import get_imagenet_loaders, get_mixup_fn
from losses.contrastive import ClassificationLoss
from losses.evt_loss import EVTTailLoss
from models.vit_backbone import ViTBackbone
from utils.centroids import OnlineCentroids

logger = logging.getLogger(__name__)

_wandb_run = None


def _init_wandb(cfg: Config, mode: str):
    global _wandb_run
    if not cfg.wandb.enabled:
        return
    try:
        import wandb
        _wandb_run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            group=cfg.wandb.group or mode,
            name=cfg.experiment_name,
            tags=cfg.wandb.tags + [mode],
            config=asdict(cfg),
            dir=str(cfg.run_dir),
            resume="allow",
        )
    except ImportError:
        logger.warning("wandb not installed — skipping logging")


def _log_wandb(metrics: dict, step: int | None = None, commit: bool = True):
    if _wandb_run is None:
        return
    import wandb
    wandb.log(metrics, step=step, commit=commit)


def _finish_wandb(cfg: Config):
    if _wandb_run is None:
        return
    import wandb
    best_ckpt = cfg.run_dir / "best.pt"
    if best_ckpt.exists():
        artifact = wandb.Artifact(
            f"{cfg.experiment_name}-best", type="model",
            description="Best val-acc checkpoint",
        )
        artifact.add_file(str(best_ckpt))
        _wandb_run.log_artifact(artifact)
    wandb.finish()


def setup_distributed():
    if "RANK" in os.environ and torch.cuda.is_available():
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        return local_rank, rank, world_size
    return 0, 0, 1


def is_main_process(rank: int) -> bool:
    return rank == 0


class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.module = deepcopy(model)
        self.module.eval()
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, model_p in zip(self.module.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1 - self.decay)


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or "cls_token" in name or "pos_embed" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW([
        {"params": decay_params, "weight_decay": cfg.train.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=cfg.train.lr)


def build_scheduler(optimizer, cfg: Config, steps_per_epoch: int):
    warmup_steps = cfg.train.warmup_epochs * steps_per_epoch
    total_steps = cfg.train.epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return cfg.train.warmup_lr / cfg.train.lr + (
                1 - cfg.train.warmup_lr / cfg.train.lr
            ) * step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(
            cfg.train.min_lr / cfg.train.lr,
            0.5 * (1 + np.cos(np.pi * progress)),
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def validate(model, val_loader, device, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, targets in val_loader:
        images, targets = images.to(device), targets.to(device)
        out = model(images)
        loss = criterion(out["logits"], targets)
        total_loss += loss.item() * images.size(0)
        preds = out["logits"].argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += images.size(0)
    return {"val_loss": total_loss / total, "val_acc": correct / total}


def train_one_epoch(
    model,
    train_loader,
    optimizer,
    scheduler,
    scaler,
    criterion,
    evt_loss_fn,
    centroids,
    mixup_fn,
    device,
    epoch,
    cfg,
    global_step: int = 0,
):
    model.train()
    use_evt = evt_loss_fn is not None and epoch >= cfg.evt.warmup_epochs
    evt_ramp = min(1.0, (epoch - cfg.evt.warmup_epochs) / cfg.evt.ramp_epochs) if use_evt else 0.0

    total_ce = 0.0
    total_evt = 0.0
    total_samples = 0
    correct = 0

    for step, (images, targets) in enumerate(train_loader):
        images, targets = images.to(device), targets.to(device)
        original_targets = targets.clone()

        if mixup_fn is not None:
            images, targets = mixup_fn(images, targets)

        with torch.amp.autocast(device.type, enabled=cfg.train.amp):
            out = model(images)
            ce_loss = criterion(out["logits"], targets)

            if use_evt:
                centroids.update(out["embeddings"].detach(), original_targets)
                evt_out = evt_loss_fn(out["embeddings"], original_targets, centroids)
                evt_l = evt_out["evt_loss"]
                loss = ce_loss + cfg.evt.evt_weight * evt_ramp * evt_l
            else:
                evt_l = torch.tensor(0.0, device=device)
                loss = ce_loss
                if centroids is not None:
                    centroids.update(out["embeddings"].detach(), original_targets)

        loss = loss / cfg.train.accumulation_steps
        scaler.scale(loss).backward()

        if (step + 1) % cfg.train.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

        total_ce += ce_loss.item() * images.size(0)
        total_evt += evt_l.item() * images.size(0)
        total_samples += images.size(0)
        global_step += 1

        with torch.no_grad():
            preds = out["logits"].argmax(dim=1)
            correct += (preds == original_targets).sum().item()

        if global_step % cfg.wandb.log_freq == 0:
            step_metrics = {
                "step/ce_loss": ce_loss.item(),
                "step/evt_loss": evt_l.item(),
                "step/lr": optimizer.param_groups[0]["lr"],
            }
            if use_evt:
                step_metrics["step/gpd_penalty"] = evt_out["gpd_penalty"].item()
                step_metrics["step/chi_penalty"] = evt_out["chi_penalty"].item()
            _log_wandb(step_metrics, step=global_step)

    return {
        "train_ce": total_ce / total_samples,
        "train_evt": total_evt / total_samples,
        "train_acc": correct / total_samples,
        "evt_ramp": evt_ramp,
        "lr": optimizer.param_groups[0]["lr"],
        "global_step": global_step,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "evt"], default="evt")
    parser.add_argument("--evt-mode", choices=["full", "chi_only", "gpd_only"],
                        default=None, help="Override EVT loss mode")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None,
                        help="Force device (cuda, mps, cpu). Auto-detected if omitted.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    local_rank, rank, world_size = setup_distributed()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    is_main = is_main_process(rank)

    if args.config:
        cfg = Config.load(Path(args.config))
    else:
        cfg = Config()

    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.evt_mode:
        cfg.evt.mode = args.evt_mode
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.train.num_workers = args.num_workers

    # Disable AMP on non-CUDA devices (MPS/CPU don't support cuda AMP)
    if device.type != "cuda":
        cfg.train.amp = False

    cfg.experiment_name = f"evt_tail_shaping_{args.mode}"
    if args.evt_mode:
        cfg.experiment_name += f"_{args.evt_mode}"
    if args.seed is not None:
        cfg.experiment_name += f"_seed{args.seed}"

    if is_main:
        cfg.run_dir.mkdir(parents=True, exist_ok=True)
        cfg.save()
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(cfg.run_dir / "train.log"),
                logging.StreamHandler(),
            ],
        )
    torch.manual_seed(cfg.train.seed + rank)
    np.random.seed(cfg.train.seed + rank)

    model = ViTBackbone(cfg).to(device)
    if cfg.model.freeze_layers > 0:
        model.freeze_backbone(cfg.model.freeze_layers)
    if cfg.train.compile_model:
        model = torch.compile(model)

    train_loader, val_loader = get_imagenet_loaders(cfg)
    if world_size > 1:
        train_sampler = DistributedSampler(
            train_loader.dataset, num_replicas=world_size, rank=rank, shuffle=True
        )
        from torch.utils.data import DataLoader
        train_loader = DataLoader(
            train_loader.dataset,
            batch_size=cfg.train.batch_size,
            sampler=train_sampler,
            num_workers=cfg.train.num_workers,
            pin_memory=cfg.train.pin_memory,
            drop_last=True,
        )
        model = DDP(model, device_ids=[local_rank])

    raw_model = model.module if isinstance(model, DDP) else model
    optimizer = build_optimizer(raw_model, cfg)
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.train.amp)

    criterion = ClassificationLoss(
        num_classes=cfg.data.num_classes,
        label_smoothing=cfg.train.label_smoothing,
    )
    mixup_fn = get_mixup_fn(cfg)

    centroids = OnlineCentroids(cfg.data.num_classes, cfg.model.proj_dim).to(device)
    evt_loss_fn = EVTTailLoss(cfg.evt).to(device) if args.mode == "evt" else None
    ema = EMAModel(raw_model, cfg.train.ema_decay) if is_main else None

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        centroids.load_state_dict(ckpt["centroids"])
        start_epoch = ckpt["epoch"] + 1
        if is_main:
            logger.info(f"Resumed from epoch {start_epoch}")

    if is_main:
        _init_wandb(cfg, args.mode)
        logger.info(f"Mode: {args.mode} | Epochs: {cfg.train.epochs} | "
                     f"Batch: {cfg.train.batch_size} | LR: {cfg.train.lr}")
        logger.info(f"Model: {cfg.model.backbone} | Params: "
                     f"{sum(p.numel() for p in raw_model.parameters() if p.requires_grad) / 1e6:.1f}M")
        if cfg.wandb.watch_model and _wandb_run is not None:
            import wandb
            wandb.watch(raw_model, log="gradients", log_freq=cfg.wandb.log_freq)

    best_val_acc = 0.0
    global_step = 0
    for epoch in range(start_epoch, cfg.train.epochs):
        if world_size > 1:
            train_loader.sampler.set_epoch(epoch)

        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            criterion, evt_loss_fn, centroids, mixup_fn, device, epoch, cfg,
            global_step=global_step,
        )
        global_step = train_metrics["global_step"]
        val_metrics = validate(raw_model, val_loader, device, criterion)
        epoch_time = time.time() - t0

        if ema is not None:
            ema.update(raw_model)

        if is_main:
            logger.info(
                f"Epoch {epoch+1}/{cfg.train.epochs} ({epoch_time:.0f}s) | "
                f"CE: {train_metrics['train_ce']:.4f} | EVT: {train_metrics['train_evt']:.4f} | "
                f"Train Acc: {train_metrics['train_acc']:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | Val Acc: {val_metrics['val_acc']:.4f} | "
                f"LR: {train_metrics['lr']:.2e} | Ramp: {train_metrics['evt_ramp']:.2f}"
            )

            _log_wandb({
                "epoch": epoch + 1,
                "epoch/train_ce": train_metrics["train_ce"],
                "epoch/train_evt": train_metrics["train_evt"],
                "epoch/train_acc": train_metrics["train_acc"],
                "epoch/val_loss": val_metrics["val_loss"],
                "epoch/val_acc": val_metrics["val_acc"],
                "epoch/evt_ramp": train_metrics["evt_ramp"],
                "epoch/lr": train_metrics["lr"],
                "epoch/time_s": epoch_time,
            }, step=global_step)

            checkpoint = {
                "epoch": epoch,
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "centroids": centroids.state_dict(),
                "config": json.loads(json.dumps(cfg.__dict__, default=str)),
                "val_acc": val_metrics["val_acc"],
            }
            torch.save(checkpoint, cfg.run_dir / "last.pt")

            if val_metrics["val_acc"] > best_val_acc:
                best_val_acc = val_metrics["val_acc"]
                torch.save(checkpoint, cfg.run_dir / "best.pt")
                logger.info(f"  New best val acc: {best_val_acc:.4f}")
                _log_wandb({"best_val_acc": best_val_acc}, step=global_step)

            if ema is not None:
                ema_ckpt = {"model": ema.module.state_dict(), "epoch": epoch}
                torch.save(ema_ckpt, cfg.run_dir / "ema.pt")

    if is_main:
        _finish_wandb(cfg)

    if is_main and world_size > 1:
        dist.destroy_process_group()

    if is_main:
        logger.info(f"Training complete. Best val acc: {best_val_acc:.4f}")
        logger.info(f"Checkpoints saved to {cfg.run_dir}")


if __name__ == "__main__":
    main()
