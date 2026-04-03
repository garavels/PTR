# Plan 2 — EVT-Regularized Tail Shaping for OOD Detection

> **Core hypothesis**: penalizing tail correlation during training structurally prevents Out-of-Distribution (OOD) data from overlapping with In-Distribution (ID) data in the embedding space.

---

## Table of Contents

1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Theory & Method](#theory--method)
4. [Setup](#setup)
5. [Pipeline Walkthrough](#pipeline-walkthrough)
   - [Stage 0: Static Pretrained Analysis](#stage-0-static-pretrained-analysis)
   - [Stage 1: Synthetic Validation](#stage-1-synthetic-validation)
   - [Stage 2: Training on ImageNet-100](#stage-2-training-on-imagenet-100)
   - [Stage 3: OOD Evaluation](#stage-3-ood-evaluation)
   - [Stage 4: Diagnostics & Analysis](#stage-4-diagnostics--analysis)
6. [Configuration Reference](#configuration-reference)
7. [Experiment Tracking (W&B)](#experiment-tracking-wb)
8. [Deployment](#deployment)
   - [Vast.ai (Recommended)](#vastai-recommended)
   - [SLURM Cluster](#slurm-cluster)
   - [Local (MPS / CPU)](#local-mps--cpu)
9. [Resuming Training](#resuming-training)
10. [Outputs & Artifacts](#outputs--artifacts)

---

## Overview

This module implements a full OOD detection pipeline based on **Extreme Value Theory (EVT)**. The key idea is to add an auxiliary loss during ViT fine-tuning on ImageNet-100 that **decorrelates tail dimensions** to enforce asymptotic independence — preventing the embedding tail from "leaking" into regions where OOD samples live.

The EVT loss supports three modes:

| Mode | Penalties | When to use |
|---|---|---|
| **`chi_only`** | Tail independence only | Recommended — pretrained ViT features already have light tails (ξ < 0), so only the independence penalty is needed |
| **`full`** | GPD shape + tail independence | When tails are empirically heavy (ξ > 0.1) |
| **`gpd_only`** | GPD shape only | Ablation baseline |

At inference time, the shaped embeddings are scored using the standard **Energy + ReAct** pipeline, yielding significantly lower FPR95 without any OOD exposure during training.

**All datasets are loaded directly from HuggingFace Hub** — no local dataset downloads or path configuration required.

### Key Finding: Pretrained Tails Are Already Light

Static analysis of pretrained ViT-Base features on ImageNet-100 shows:
- **ξ ≈ -0.35** (bounded/light tails) — the GPD penalty targeting ξ = 0.1 would push tails *heavier*, not lighter
- **η ≈ 1.2** (strong tail dependence) — the chi penalty has significant room to decorrelate tail dimensions

This motivates the **`chi_only` mode** as the primary training configuration.

---

## Repository Structure

```
plan2_ood/
├── config.py                          # Centralized dataclass configuration
├── train.py                           # Training script (baseline or EVT mode)
├── evaluate.py                        # Full OOD evaluation (Energy, ReAct, metrics)
├── evt_regularized_tail_shaping.py    # Standalone synthetic 2D validation (3-way A/B/C)
├── requirements.txt                   # Python dependencies
├── README.md                          # ← You are here
│
├── models/
│   └── vit_backbone.py                # ViT backbone + projection head + classifier
│
├── losses/
│   ├── contrastive.py                 # Cross-entropy with label smoothing
│   └── evt_loss.py                    # EVT tail shaping loss (full / chi_only / gpd_only)
│
├── data/
│   ├── imagenet.py                    # ImageNet-100 train/val loaders (HuggingFace)
│   └── ood_datasets.py               # OOD dataset loader factory (HuggingFace)
│
├── inference/
│   ├── energy.py                      # Energy-based OOD scorer
│   └── react.py                       # ReAct activation clipping
│
├── utils/
│   └── centroids.py                   # Online EMA class centroid tracker
│
├── diagnostics/
│   ├── ablation.py                    # Ablation study runner (6 method combos)
│   ├── manifold_viz.py                # UMAP + boundary sharpness visualization
│   ├── pretrained_tail_check.py       # Static tail analysis on pretrained features
│   └── tail_analysis.py              # GPD fit & tail dependence η analysis
│
└── scripts/
    ├── slurm_train.sh                 # Multi-GPU SLURM launcher
    └── vast_run.sh                    # One-shot Vast.ai training + eval script
```

---

## Theory & Method

### The EVT Tail-Shaping Loss

The total training loss has two terms:

```
L_total = L_CE + λ(t) · L_EVT
```

where `λ(t)` ramps linearly from 0 to `evt_weight` across `ramp_epochs` (after `warmup_epochs` of pure CE training).

**`L_EVT`** itself is the sum of two penalties:

| Penalty | What it does | Target |
|---|---|---|
| **GPD penalty** (`_hyvarinen_score_penalty`) | Forces the sorted radial exceedances above the per-class tail threshold to match the quantile function of a GPD with ξ = 0.1 | Light tails with finite variance |
| **χ penalty** (`_tail_dependence_penalty`) | Penalizes ‖Corr(tail) − I‖²_F on the tail-sample embedding dimensions | Asymptotic independence (no correlated leakage) |

The `EVTConfig.mode` field controls which penalties are active:
- `"full"` — both GPD + χ (default)
- `"chi_only"` — only χ penalty (recommended, see [Key Finding](#key-finding-pretrained-tails-are-already-light))
- `"gpd_only"` — only GPD penalty (ablation)

### Exceedance Selection

For each class *c* in a mini-batch:
1. Compute displacement vectors from the **online EMA centroid** of class *c*
2. Compute radial distances ‖x − μ_c‖
3. Select the top `tail_fraction` (default 5%) most distant samples
4. Subtract the threshold to get **exceedances** (excess over threshold)

These exceedances are what both penalties operate on.

### Inference: Energy + ReAct

At inference time, no EVT loss is involved. Instead:

1. **ReAct**: clip penultimate-layer activations at a calibrated percentile threshold (computed on the ID validation set). After EVT regularization, tails are tighter → clipping boundary is sharper.
2. **Energy score**: `E(x) = −T · logsumexp(f(x) / T)`. More negative = more ID. Higher = more OOD.

---

## Setup

### Prerequisites

- Python ≥ 3.10
- CUDA-capable GPU (training) or CPU/MPS (evaluation)
- Internet connection (datasets are streamed from HuggingFace Hub on first run and cached locally)

### Install Dependencies

```bash
cd plan2_ood
pip install -r requirements.txt
```

This installs: `torch`, `torchvision`, `timm`, `datasets` (HuggingFace), `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `pandas`, `umap-learn`, `shapely`, `tqdm`, and `wandb`.

### Datasets

All datasets are downloaded automatically from HuggingFace Hub on first use and cached in `~/.cache/huggingface/datasets` (or wherever `HF_HOME` points).

**In-distribution (training):**

| Dataset | HuggingFace Repo | Size | Classes |
|---|---|---|---|
| ImageNet-100 | [`clane9/imagenet-100`](https://huggingface.co/datasets/clane9/imagenet-100) | ~8.4 GB | 100 |

**Out-of-distribution (evaluation only):**

| Dataset | HuggingFace Repo | Split |
|---|---|---|
| ImageNet-O | [`cais/imagenet-o`](https://huggingface.co/datasets/cais/imagenet-o) | `test` |
| OpenImage-O | [`torch-uncertainty/Openimage-O`](https://huggingface.co/datasets/torch-uncertainty/Openimage-O) | `test` |
| iNaturalist | [`torch-uncertainty/inaturalist`](https://huggingface.co/datasets/torch-uncertainty/inaturalist) | `train` |
| Textures (DTD) | [`torch-uncertainty/Texture`](https://huggingface.co/datasets/torch-uncertainty/Texture) | `train` |
| SSB Hard | [`detectors/ssb_hard-ood`](https://huggingface.co/datasets/detectors/ssb_hard-ood) | `train` |

No manual downloads, no local paths to configure.

#### Redirecting the HuggingFace Cache

If your home directory has limited space (e.g., on a cluster), redirect the cache:

```bash
export HF_HOME=/path/to/scratch/huggingface
```

Set this before running any script. The SLURM launcher (`scripts/slurm_train.sh`) defaults to `HF_HOME=$WORK_DIR/.hf_cache` if not set.

---

## Pipeline Walkthrough

The pipeline has four stages, each can be run independently:

```
┌─────────────────────┐     ┌──────────────────────┐     ┌──────────────────┐     ┌──────────────────────┐
│  Stage 1            │     │  Stage 2             │     │  Stage 3         │     │  Stage 4             │
│  Synthetic          │ ──▶ │  ImageNet-100        │ ──▶ │  OOD             │ ──▶ │  Diagnostics &       │
│  Validation         │     │  Training            │     │  Evaluation      │     │  Analysis            │
│  (proof of concept) │     │  (baseline vs EVT)   │     │  (FPR95, AUROC)  │     │  (UMAP, tails, etc.) │
└─────────────────────┘     └──────────────────────┘     └──────────────────┘     └──────────────────────┘
```

---

### Stage 0: Static Pretrained Analysis

**File**: `diagnostics/pretrained_tail_check.py`

Before any training, analyze the tail statistics of pretrained ViT-Base features to determine whether EVT regularization is warranted and which penalties to use.

```bash
python -m diagnostics.pretrained_tail_check --device mps   # Mac
python -m diagnostics.pretrained_tail_check --device cuda   # GPU
python -m diagnostics.pretrained_tail_check --device cpu --max-samples 2000  # Quick CPU run
```

**What it checks:**
- **ξ (GPD shape)**: are the tails heavy (ξ > 0) or already light (ξ < 0)?
- **η (tail dependence)**: are embedding dimensions correlated in the tail (η > 0.5)?

**Decision table:**

| ξ | η | Action |
|---|---|---|
| ξ >> 0.1, η >> 0.5 | | Use `full` mode (both penalties needed) |
| ξ < 0.1, η >> 0.5 | | Use `chi_only` mode (tails already light, only decorrelate) |
| ξ < 0.1, η ≈ 0.5 | | EVT regularization may be unnecessary |

---

### Stage 1: Synthetic Validation

**File**: `evt_regularized_tail_shaping.py`

This standalone script validates the core EVT hypothesis on simple 2D synthetic data with a 3-way comparison before committing to a full training run.

```bash
WANDB_DISABLED=1 python evt_regularized_tail_shaping.py
```

**What it does:**
1. Generates 2D synthetic data: two ID Gaussian blobs + one OOD blob overlapping the right cluster's tail
2. Trains three models:
   - **Model A** — baseline (triplet loss only)
   - **Model B** — full EVT (triplet + GPD + chi penalty)
   - **Model C** — chi-only (triplet + independence penalty, no GPD)
3. Measures overlap reduction via KDE density and convex hull overlap
4. Analyzes tail shape (correlation, elongation)
5. Head-to-head comparison: determines if GPD penalty adds value over chi-only
6. Validates: **PASS** if overlap reduction > 50%

**Outputs:**
- `evt_regularized_tail_shaping.png` / `.pdf` — 9-panel visualization (3 models x 3 rows)
- Console printout with all metrics and head-to-head verdict
- wandb run (set `WANDB_DISABLED=1` to skip)

---

### Stage 2: Training on ImageNet-100

**File**: `train.py`

The training dataset (ImageNet-100, 100 classes, ~130K images) is automatically downloaded from HuggingFace on first run. This is sufficient for fine-tuning a pretrained ViT with the EVT loss — no need for the full ImageNet-1K.

#### Baseline Training (no EVT loss)

```bash
python train.py --mode baseline
```

#### EVT-Regularized Training

```bash
# Chi-only (recommended — see Key Finding above)
python train.py --mode evt --evt-mode chi_only

# Full EVT (GPD + chi)
python train.py --mode evt --evt-mode full

# GPD only (ablation)
python train.py --mode evt --evt-mode gpd_only
```

#### CLI Overrides

```bash
# Override epochs, batch size, workers, device
python train.py --mode evt --evt-mode chi_only \
    --epochs 5 --batch-size 64 --num-workers 4 --device mps

# With custom config file
python train.py --mode evt --config path/to/config.json
```

#### Multi-GPU (torchrun)

```bash
torchrun --nproc_per_node=4 train.py --mode evt --evt-mode chi_only
```

**CLI flags:**

| Flag | Default | Description |
|---|---|---|
| `--mode` | `evt` | `baseline` or `evt` |
| `--evt-mode` | `full` | `full`, `chi_only`, or `gpd_only` |
| `--epochs` | config (30) | Override total epochs |
| `--batch-size` | config (128) | Override batch size |
| `--num-workers` | config (8) | Override dataloader workers |
| `--device` | auto-detect | `cuda`, `mps`, or `cpu` |
| `--seed` | config (42) | Random seed |
| `--config` | — | Path to config JSON |
| `--resume` | — | Path to checkpoint to resume from |

**Training flow:**

```
Epoch 1–warmup_epochs (default 5):
  └── Pure cross-entropy (CE) training
  └── OnlineCentroids accumulates class means via EMA

Epoch warmup_epochs–(warmup_epochs + ramp_epochs):
  └── CE + λ(t) · L_EVT, where λ ramps from 0 → evt_weight
  └── EVT loss selects top 5% tails, penalizes active penalties

Epoch (warmup_epochs + ramp_epochs)–end:
  └── CE + evt_weight · L_EVT (full weight)
```

**Training features:**
- **Multi-device**: CUDA, MPS (Apple Silicon), and CPU support with auto-detection
- **Mixed precision** (AMP) on CUDA (auto-disabled on MPS/CPU)
- **Gradient accumulation** (configurable `accumulation_steps`)
- **Mixup + CutMix** data augmentation
- **EMA model** (saved separately as `ema.pt`)
- **Cosine LR schedule** with warmup
- **DDP-safe**: all logging/saving gated on rank 0
- **Checkpoint resume**: `--resume path/to/last.pt`

---

### Stage 3: OOD Evaluation

**File**: `evaluate.py`

```bash
python evaluate.py --checkpoint outputs/evt_tail_shaping_evt/best.pt
```

OOD datasets are downloaded from HuggingFace automatically on first evaluation run.

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | *required* | Path to model `.pt` checkpoint |
| `--config` | auto-detect | Path to `config.json` (defaults to checkpoint dir) |
| `--output` | `results.csv` | Output CSV path |
| `--device` | `cuda` | `cuda` / `cpu` / `mps` |
| `--no-wandb` | off | Disable wandb for this eval run |

**Evaluation pipeline:**

```
1. Load model from checkpoint
2. Load ID validation set (ImageNet-100 val split from HuggingFace)
3. Load all OOD datasets from HuggingFace (imagenet_o, openimage_o, inaturalist, textures, ssb_hard)
4. Calibrate ReAct threshold on ID val set (99th percentile of activations)
5. For each OOD dataset:
   a. Score with Energy only (no ReAct)
   b. Score with ReAct + Energy
   c. Compute FPR95, AUROC, AUPR for each method
6. Save results CSV + print formatted table
```

**Metrics computed:**

| Metric | Convention | Ideal |
|---|---|---|
| **FPR95** | FPR when TPR = 95% | Lower is better |
| **AUROC** | Area under ROC curve (ID = positive) | Higher is better |
| **AUPR** | Area under precision-recall curve | Higher is better |

---

### Stage 4: Diagnostics & Analysis

The `diagnostics/` module provides three analyses. All functions accept `log_to_wandb=True` to push results to your active wandb run.

#### 4a. Ablation Study

**File**: `diagnostics/ablation.py`

Compares 6 method combinations across all OOD datasets:

| # | Method | EVT Model | ReAct | Scoring |
|---|---|---|---|---|
| 1 | Baseline (MSP) | no | no | MSP |
| 2 | Baseline + Energy | no | no | Energy |
| 3 | Baseline + ReAct + Energy | no | yes | Energy |
| 4 | EVT + Energy | yes | no | Energy |
| 5 | EVT + ReAct + Energy (Full) | yes | yes | Energy |
| 6 | EVT + MSP | yes | no | MSP |

```python
from diagnostics.ablation import AblationRunner, plot_ablation_results

runner = AblationRunner(cfg, device)
results = runner.run("checkpoints/", id_loader, ood_loaders, log_to_wandb=True)
plot_ablation_results(results, "ablation_fpr95.png", log_to_wandb=True)
```

#### 4b. Manifold Visualization

**File**: `diagnostics/manifold_viz.py`

Two visualizations:

1. **UMAP comparison** (baseline vs EVT): plots extremal ID samples + OOD samples in a 2D UMAP embedding
2. **Boundary sharpness**: convex hulls of class clusters in PCA-2D, showing tighter hulls after EVT

```python
from diagnostics.manifold_viz import plot_umap_comparison, plot_boundary_sharpness

plot_umap_comparison(
    baseline_id, baseline_ood, evt_id, evt_ood, labels,
    save_path="umap.png", log_to_wandb=True,
)

plot_boundary_sharpness(
    baseline_id, evt_id, baseline_ood, evt_ood, labels,
    save_path="hulls.png", log_to_wandb=True,
)
```

#### 4c. Tail Analysis

**File**: `diagnostics/tail_analysis.py`

Per-class statistical comparison:

- **xi (shape parameter)**: GPD tail index. Lower = lighter tail. EVT should reduce xi.
- **eta (tail dependence)**: bivariate tail dependence across random dimension pairs. eta = 0.5 = independence. EVT should push eta towards 0.5.

```python
from diagnostics.tail_analysis import compare_tail_statistics

stats_df = compare_tail_statistics(
    baseline_embeds, evt_embeds, labels, log_to_wandb=True,
)
print(stats_df)
```

Output columns: `class`, `baseline_xi`, `evt_xi`, `baseline_eta_mean`, `evt_eta_mean`

---

## Configuration Reference

All configuration lives in `config.py` as nested dataclasses. You can override defaults by loading a JSON file:

```python
cfg = Config.load(Path("my_config.json"))
```

### ModelConfig

| Parameter | Default | Description |
|---|---|---|
| `backbone` | `vit_base_patch16_224` | timm model name |
| `pretrained` | `True` | Load ImageNet pretrained weights |
| `embed_dim` | `768` | Backbone output dimension |
| `proj_dim` | `128` | Projection head output dimension |
| `drop_rate` | `0.0` | Dropout rate |
| `freeze_layers` | `0` | Number of transformer blocks to freeze |

### EVTConfig

| Parameter | Default | Description |
|---|---|---|
| `tail_fraction` | `0.05` | Fraction of most distant samples per class to treat as tail |
| `evt_weight` | `10.0` | Weight multiplier for L_EVT |
| `chi_weight` | `1.0` | Weight for the chi (independence) penalty within L_EVT |
| `warmup_epochs` | `5` | Epochs of pure CE before activating EVT loss |
| `ramp_epochs` | `20` | Epochs to linearly ramp EVT weight from 0 to evt_weight |
| `score_type` | `hyvarinen` | GPD penalty type |
| `mode` | `full` | Loss mode: `full` (GPD + chi), `chi_only`, or `gpd_only` |

### TrainConfig

| Parameter | Default | Description |
|---|---|---|
| `epochs` | `30` | Total training epochs |
| `batch_size` | `128` | Per-GPU batch size |
| `lr` | `1e-4` | Peak learning rate |
| `weight_decay` | `0.05` | AdamW weight decay |
| `warmup_lr` | `1e-6` | LR during warmup |
| `min_lr` | `1e-6` | Minimum LR (cosine schedule floor) |
| `warmup_epochs` | `3` | LR warmup epochs |
| `label_smoothing` | `0.1` | Cross-entropy label smoothing |
| `mixup_alpha` | `0.8` | Mixup interpolation parameter |
| `cutmix_alpha` | `1.0` | CutMix interpolation parameter |
| `grad_clip` | `1.0` | Max gradient norm |
| `amp` | `True` | Enable mixed precision (FP16) |
| `num_workers` | `8` | DataLoader workers |
| `seed` | `42` | Random seed |
| `compile_model` | `False` | Enable `torch.compile()` |
| `ema_decay` | `0.9999` | EMA model decay |
| `accumulation_steps` | `1` | Gradient accumulation steps |

### ReactConfig

| Parameter | Default | Description |
|---|---|---|
| `percentile` | `99.0` | Activation clipping percentile |
| `threshold` | `None` | Manual threshold (overrides calibration) |

### EnergyConfig

| Parameter | Default | Description |
|---|---|---|
| `temperature` | `1.0` | Energy score temperature T |

### DataConfig

| Parameter | Default | Description |
|---|---|---|
| `image_size` | `224` | Input image resolution |
| `num_classes` | `100` | Number of ID classes (matches ImageNet-100) |

### EvalConfig

| Parameter | Default | Description |
|---|---|---|
| `ood_datasets` | `[imagenet_o, openimage_o, inaturalist, textures, ssb_hard]` | OOD datasets to evaluate |
| `batch_size` | `256` | Evaluation batch size |
| `num_workers` | `8` | DataLoader workers |

### WandbConfig

| Parameter | Default | Description |
|---|---|---|
| `enabled` | `True` | Master switch for wandb tracking |
| `project` | `evt-tail-shaping` | W&B project name |
| `entity` | `None` | W&B team/entity |
| `group` | `None` | Run group (defaults to mode) |
| `tags` | `[]` | Extra tags |
| `log_freq` | `50` | Steps between per-step metric logging |
| `watch_model` | `False` | Enable `wandb.watch()` gradient histograms |

---

## Experiment Tracking (W&B)

wandb is integrated end-to-end across the entire pipeline:

### What gets logged

| Stage | Scalars | Tables | Images | Artifacts |
|---|---|---|---|---|
| **Training** | step/ce_loss, step/evt_loss, step/lr, step/gpd_penalty, step/chi_penalty, epoch/train_ce, epoch/val_acc, best_val_acc | — | — | `best.pt` model checkpoint |
| **Evaluation** | per-dataset FPR95/AUROC/AUPR, mean/method/* aggregates | `eval/results_table` | — | `results.csv` |
| **Ablation** | per-method `mean_fpr95` | `ablation/fpr95_table` | `ablation/fpr95_chart` | — |
| **Manifold Viz** | — | — | `diagnostics/umap_comparison`, `diagnostics/boundary_sharpness` | — |
| **Tail Analysis** | baseline/evt xi and eta means | `diagnostics/tail_statistics` | — | — |
| **Synthetic** | per-epoch baseline/evt losses, overlap metrics, validation/passed | — | `figures/evt_tail_shaping` | — |

### Disabling wandb

```bash
# In config
cfg.wandb.enabled = False

# For evaluate.py
python evaluate.py --checkpoint best.pt --no-wandb

# For the synthetic script
WANDB_DISABLED=1 python evt_regularized_tail_shaping.py

# For SLURM jobs
sbatch --export=WANDB_MODE=disabled scripts/slurm_train.sh
```

### wandb Login

```bash
wandb login
# or
export WANDB_API_KEY=your_key_here
```

---

## Deployment

### Vast.ai (Recommended)

**File**: `scripts/vast_run.sh`

One-shot script that trains all 3 configurations (baseline, chi-only, full EVT) and evaluates each on 5 OOD datasets.

**Setup:**
1. Rent a GPU instance on [Vast.ai](https://vast.ai) (RTX 3090/4090 recommended, >=24GB VRAM, >=32GB RAM, >=8 CPUs)
2. SSH into the instance
3. Run:

```bash
# With wandb logging
bash vast_run.sh YOUR_WANDB_API_KEY

# Without wandb
bash vast_run.sh
```

**What it does:**
1. Clones the repo, installs dependencies
2. Downloads ImageNet-100 + all 5 OOD datasets (cached once)
3. Trains 3 models sequentially (30 epochs each): baseline, chi-only, full EVT
4. Evaluates all 3 on 5 OOD datasets (FPR95, AUROC, AUPR)
5. Prints a comparison table

**Estimated time and cost:**

| GPU | Total time (3 runs + eval) | Cost |
|---|---|---|
| 1x RTX 3090 | ~18-24h | ~$6-12 |
| 1x RTX 4090 | ~12-16h | ~$8-15 |
| 1x A100 | ~10-14h | ~$12-20 |

### SLURM Cluster

**File**: `scripts/slurm_train.sh`

```bash
# EVT training (default)
sbatch scripts/slurm_train.sh

# Baseline training
sbatch --export=MODE=baseline scripts/slurm_train.sh

# Resume from checkpoint
sbatch --export=MODE=evt,RESUME=outputs/evt_tail_shaping_evt/last.pt scripts/slurm_train.sh
```

SLURM defaults: 4 GPUs, 8 CPUs/task, 128 GB RAM, 24h wall time.

**Environment variables**: `MODE`, `CONFIG`, `RESUME`, `HF_HOME`, `CONDA_ENV`, `WANDB_MODE`, `WANDB_API_KEY`, `MASTER_PORT`.

### Local (MPS / CPU)

Training works on Apple Silicon (MPS) and CPU but is ~10x slower than CUDA. Useful for smoke tests:

```bash
# Quick 5-epoch smoke test on Mac
python train.py --mode evt --evt-mode chi_only \
    --device mps --epochs 5 --batch-size 64 --num-workers 4

# CPU (very slow, use --max-samples for diagnostics only)
python -m diagnostics.pretrained_tail_check --device cpu --max-samples 2000
```

AMP is automatically disabled on non-CUDA devices.

---

## Resuming Training

Training checkpoints are saved automatically every epoch:

```
outputs/evt_tail_shaping_<mode>/
├── last.pt       # Most recent checkpoint
├── best.pt       # Best val-acc checkpoint
├── ema.pt        # EMA model weights
├── config.json   # Config snapshot
└── train.log     # Training log
```

Each checkpoint contains:
```python
{
    "epoch": int,
    "model": state_dict,
    "optimizer": state_dict,
    "scheduler": state_dict,
    "scaler": state_dict,       # AMP grad scaler
    "centroids": state_dict,    # OnlineCentroids EMA state
    "config": dict,
    "val_acc": float,
}
```

Resume with:
```bash
python train.py --mode evt --resume outputs/evt_tail_shaping_evt/last.pt
```

The wandb run will also resume (via `resume="allow"` in `wandb.init`).

---

## Outputs & Artifacts

### Training Outputs

```
outputs/evt_tail_shaping_evt/
├── best.pt           # Best model checkpoint (also uploaded to W&B)
├── last.pt           # Latest checkpoint
├── ema.pt            # EMA model
├── config.json       # Frozen config
└── train.log         # Full training log
```

### Evaluation Outputs

```
results.csv           # FPR95 / AUROC / AUPR per dataset x method
```

### Synthetic Validation Outputs

```
plan2_ood/evt_regularized_tail_shaping.png   # 6-panel figure
plan2_ood/evt_regularized_tail_shaping.pdf   # Vector version
```

---

## Quick Start (Full Pipeline)

```bash
# 1. Install
cd plan2_ood
pip install -r requirements.txt
wandb login

# 2. (Optional) Redirect HuggingFace cache if home dir has limited space
export HF_HOME=/path/to/scratch/huggingface

# 3. Check pretrained tail statistics (no training needed, ~10 min)
python -m diagnostics.pretrained_tail_check --device cuda

# 4. Validate hypothesis on synthetic data (3-way comparison)
WANDB_DISABLED=1 python evt_regularized_tail_shaping.py

# 5. Train all 3 configurations on Vast.ai (one command)
bash scripts/vast_run.sh YOUR_WANDB_API_KEY

# Or train individually:
python train.py --mode baseline
python train.py --mode evt --evt-mode chi_only
python train.py --mode evt --evt-mode full

# 6. Evaluate (OOD datasets download automatically on first run)
python evaluate.py --checkpoint outputs/evt_tail_shaping_baseline/best.pt \
    --output results_baseline.csv
python evaluate.py --checkpoint outputs/evt_tail_shaping_evt_chi_only/best.pt \
    --output results_chi_only.csv
python evaluate.py --checkpoint outputs/evt_tail_shaping_evt_full/best.pt \
    --output results_full_evt.csv
```
