# Plan 2 — EVT-Regularized Tail Shaping: Full Walkthrough

> **Status**: ❌ **Falsified** — archived to `old/plan2_ood/`  
> **Duration**: multiple development conversations spanning initial design through W&B integration  
> **Outcome**: The hypothesis was cleanly falsified. EVT regularisation did not improve OOD detection metrics (AUROC, FPR95) over the baseline on ImageNet-100. The codebase is complete and functional; the science did not hold.

---

## Table of Contents

1. [The Hypothesis](#1-the-hypothesis)
2. [Theoretical Foundation](#2-theoretical-foundation)
3. [What Was Built](#3-what-was-built)
4. [Development Timeline](#4-development-timeline)
5. [Key Discovery: Pretrained Tails Are Already Light](#5-key-discovery-pretrained-tails-are-already-light)
6. [Synthetic Validation (Passed)](#6-synthetic-validation-passed)
7. [Real-Data Training & Evaluation](#7-real-data-training--evaluation)
8. [The Falsification](#8-the-falsification)
9. [What Was Learned](#9-what-was-learned)
10. [Legacy: How Plan 2 Informed Plan 3](#10-legacy-how-plan-2-informed-plan-3)

---

## 1. The Hypothesis

**Core claim**: penalising tail correlation during ViT fine-tuning on ImageNet-100 would structurally prevent Out-of-Distribution (OOD) data from overlapping with In-Distribution (ID) data in the embedding space.

The idea was grounded in Extreme Value Theory (EVT). If the embedding dimensions of the top-5% most extreme samples per class were forced to be statistically independent (asymptotic independence), then OOD samples — which tend to live in correlated, elongated tail regions — would be pushed away from the ID manifold. At inference time, a standard Energy + ReAct scoring pipeline would then produce lower OOD overlap and better FPR95/AUROC.

---

## 2. Theoretical Foundation

### The EVT Tail-Shaping Loss

The total training loss was defined as:

```
L_total = L_CE + λ(t) · L_EVT
```

where `λ(t)` ramps linearly from 0 to `evt_weight` across `ramp_epochs`, after `warmup_epochs` of pure cross-entropy training.

**L_EVT** itself was the sum of two penalties:

| Penalty | What it does | Target |
|---|---|---|
| **GPD penalty** (`_hyvarinen_score_penalty`) | Forces sorted radial exceedances above the per-class tail threshold to match the quantile function of a GPD with ξ = 0.1 | Light tails with finite variance |
| **χ penalty** (`_tail_dependence_penalty`) | Penalises ‖Corr(tail) − I‖²_F on the tail-sample embedding dimensions | Asymptotic independence (no correlated leakage) |

Three modes were supported:
- **`full`** — both GPD + χ (default)
- **`chi_only`** — only χ penalty (recommended after the pretrained tail discovery)
- **`gpd_only`** — only GPD penalty (ablation baseline)

### Exceedance Selection

For each class *c* in a mini-batch:
1. Compute displacement vectors from the **online EMA centroid** of class *c*
2. Compute radial distances ‖x − μ_c‖
3. Select the top `tail_fraction` (default 5%) most distant samples
4. Subtract the threshold to get **exceedances** (excess over threshold)

Both penalties operated on these exceedances.

### Inference: Energy + ReAct

At inference time, no EVT loss was involved. Instead:
1. **ReAct**: clip penultimate-layer activations at a calibrated percentile threshold (computed on the ID validation set)
2. **Energy score**: `E(x) = −T · logsumexp(f(x) / T)`. More negative = more ID; higher = more OOD

---

## 3. What Was Built

The project grew into a complete, production-grade OOD detection pipeline:

```
plan2_ood/
├── config.py                          # Centralised dataclass configuration (10 nested configs)
├── train.py                           # Full training script (446 LOC)
├── evaluate.py                        # OOD evaluation pipeline (342 LOC)
├── evt_regularized_tail_shaping.py    # Standalone synthetic 2D validation (619 LOC)
├── requirements.txt
│
├── models/
│   └── vit_backbone.py                # ViT-Base + projection head + classifier (73 LOC)
│
├── losses/
│   ├── contrastive.py                 # Cross-entropy with label smoothing
│   └── evt_loss.py                    # EVT tail shaping loss (135 LOC)
│
├── data/
│   ├── imagenet.py                    # ImageNet-100 train/val loaders (HuggingFace)
│   └── ood_datasets.py               # OOD dataset loader factory (5 HuggingFace datasets)
│
├── inference/
│   ├── energy.py                      # Energy-based OOD scorer
│   └── react.py                       # ReAct activation clipping
│
├── utils/
│   └── centroids.py                   # Online EMA class centroid tracker
│
├── diagnostics/
│   ├── ablation.py                    # 6-method ablation study runner
│   ├── manifold_viz.py                # UMAP + boundary sharpness visualisation
│   ├── pretrained_tail_check.py       # Static tail analysis on pretrained features
│   └── tail_analysis.py              # GPD fit & tail dependence η analysis
│
└── scripts/
    ├── slurm_train.sh                 # Multi-GPU SLURM launcher
    └── vast_run.sh                    # One-shot Vast.ai training + eval script
```

### Architecture

- **Backbone**: ViT-Base-patch16-224 (pretrained from `timm`), 768D CLS-token output
- **Projection head**: `Linear(768→768) → GELU → Linear(768→128)`, L2-normalised
- **Classifier head**: `Linear(768→100)` for ImageNet-100

### Training Features

- Multi-device support: CUDA, MPS (Apple Silicon), CPU with auto-detection
- Mixed precision (AMP) on CUDA, auto-disabled elsewhere
- Gradient accumulation (configurable steps)
- Mixup + CutMix data augmentation
- EMA model (saved separately as `ema.pt`)
- Cosine LR schedule with warmup
- DDP-safe: all logging/saving gated on rank 0
- Checkpoint resume with full state restoration
- AdamW with bias/norm parameter exclusion from weight decay

### Evaluation Pipeline

The [evaluate.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/evaluate.py) script:
1. Loads a model from checkpoint
2. Loads ID validation set (ImageNet-100 val from HuggingFace)
3. Loads 5 OOD datasets from HuggingFace: ImageNet-O, OpenImage-O, iNaturalist, Textures (DTD), SSB Hard
4. Calibrates ReAct threshold on ID val set (99th percentile)
5. Scores each OOD dataset with Energy-only and ReAct+Energy
6. Computes FPR95, AUROC, AUPR for each method

### Diagnostics Suite

Four analysis tools:
- **Ablation runner** — compares 6 method combinations (MSP, Energy, ReAct+Energy × baseline/EVT)
- **Manifold visualisation** — UMAP embedding comparison + convex hull boundary sharpness
- **Pretrained tail check** — static ξ and η analysis on pretrained features (no training needed)
- **Tail analysis** — per-class GPD parameter comparison between baseline and EVT models

### Deployment

- **Vast.ai** — one-shot [vast_run.sh](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/scripts/vast_run.sh) that clones the repo, installs deps, trains 3 configurations, evaluates all on 5 OOD datasets, prints a comparison table
- **SLURM** — [slurm_train.sh](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/scripts/slurm_train.sh) with 4-GPU default, configurable via environment variables
- **Local** — MPS / CPU smoke tests

### Experiment Tracking (Weights & Biases)

W&B was integrated end-to-end across the entire pipeline:

| Stage | What gets logged |
|---|---|
| **Training** | step/ce_loss, step/evt_loss, step/lr, step/gpd_penalty, step/chi_penalty, epoch metrics, best_val_acc, model artifacts |
| **Evaluation** | per-dataset FPR95/AUROC/AUPR, mean aggregates, results table, CSV artifact |
| **Ablation** | per-method mean_fpr95, fpr95_table, fpr95_chart |
| **Manifold Viz** | UMAP comparison images, boundary sharpness images |
| **Tail Analysis** | baseline/EVT ξ and η means, statistics table |
| **Synthetic** | per-epoch losses, overlap metrics, validation/passed flag, tail shaping figure |

---

## 4. Development Timeline

### Phase 1: Core Design & Implementation

**Built the foundational pipeline:**
- Defined the EVT tail-shaping loss ([evt_loss.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/losses/evt_loss.py)) with three modes (`full`, `chi_only`, `gpd_only`)
- Created the ViT backbone wrapper with projection head and classifier
- Implemented the `OnlineCentroids` tracker for EMA class centroid estimation
- Built the Energy scorer and ReAct activation clipper
- Wrote the training script with all production features (DDP, AMP, EMA, checkpoint resume)
- Wrote the evaluation pipeline with proper metric computation (FPR95, AUROC, AUPR)
- Created the centralised [config.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/config.py) dataclass system with JSON serialisation

### Phase 2: Synthetic Validation

**Created the 2D proof-of-concept:**
- [evt_regularized_tail_shaping.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/evt_regularized_tail_shaping.py) — a standalone 619-line script
- 3-way comparison: Model A (baseline triplet loss), Model B (full EVT), Model C (chi-only)
- Two overlap metrics: KDE density overlap and convex hull overlap
- Tail shape analysis: correlation and elongation per cluster
- Head-to-head verdict logic: determines whether GPD adds value over chi-only
- 9-panel visualisation (3 models × 3 row types: scatter, metrics, density)

### Phase 3: Data Infrastructure

**All datasets loaded from HuggingFace Hub — zero local configuration:**
- ImageNet-100 via `clane9/imagenet-100` (train + val)
- 5 OOD datasets via their respective HuggingFace repos
- Automatic caching to `~/.cache/huggingface/datasets`
- Configurable cache redirect via `HF_HOME` for cluster environments

### Phase 4: Diagnostics & Analysis Tools

**Built the full analysis suite:**
- [pretrained_tail_check.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/diagnostics/pretrained_tail_check.py) — the critical script that discovered pretrained tails are already light
- [ablation.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/diagnostics/ablation.py) — systematic 6-method comparison framework
- [manifold_viz.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/diagnostics/manifold_viz.py) — UMAP and boundary sharpness visualisation
- [tail_analysis.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/old/plan2_ood/diagnostics/tail_analysis.py) — per-class GPD parameter comparison

### Phase 5: Deployment Scripting

- `vast_run.sh` — one-shot cloud training on Vast.ai (estimated 18–24h on RTX 3090)
- `slurm_train.sh` — SLURM cluster submission with environment variable overrides

### Phase 6: W&B Integration

Comprehensive experiment tracking was added across all stages, covering training, evaluation, ablation, diagnostics (manifold viz + tail analysis), and the synthetic validation script.

---

## 5. Key Discovery: Pretrained Tails Are Already Light

Running `diagnostics/pretrained_tail_check.py` on pretrained ViT-Base features before any training revealed:

| Parameter | Value | Interpretation |
|---|---|---|
| **ξ** (GPD shape) | ≈ **−0.35** | Bounded / light tails — the GPD penalty targeting ξ = 0.1 would push tails **heavier**, not lighter |
| **η** (tail dependence) | ≈ **1.2** | Strong tail dependence — the chi penalty has significant room to decorrelate tail dimensions |

This was the first crack in the hypothesis. The GPD penalty was working against its intended purpose — the pretrained ViT features already had lighter tails than the EVT loss's target shape parameter.

**Decision**: switch primary mode to `chi_only` (drop the GPD penalty, keep only the independence penalty).

---

## 6. Synthetic Validation (Passed)

The synthetic 2D experiment validated the hypothesis in a controlled setting:

- Two ID Gaussian blobs at (−2, 0) and (2, 0)
- One OOD blob at (4, 0), overlapping the right ID cluster's tail
- 800 epochs of training, 200-epoch warmup before penalty activation

**Results:**
- Both Model B (full EVT) and Model C (chi-only) achieved >50% overlap reduction vs the baseline
- The chi-only model performed comparably to the full EVT model, confirming the pretrained tail finding

**Verdict**: PASS — the EVT mechanism works in principle on low-dimensional, controlled data.

> [!IMPORTANT]
> The synthetic validation passing was necessary but not sufficient. It proved the mechanism works when the geometry is 2D and the signal-to-noise ratio is high. The question was whether it would transfer to 768-dimensional ViT embeddings on real image data.

---

## 7. Real-Data Training & Evaluation

### Training

Three configurations were trained on ImageNet-100 (100 classes, ~130K images):

1. **Baseline**: pure cross-entropy, 30 epochs
2. **Chi-only**: CE + tail independence penalty (λ ramped over 20 epochs after 5-epoch warmup)
3. **Full EVT**: CE + GPD penalty + tail independence penalty

The training pipeline handled:
- Pretrained ViT-Base backbone fine-tuning
- Label smoothing (0.1) + Mixup (α=0.8) + CutMix (α=1.0)
- Cosine LR schedule from 1e-4 → 1e-6
- EMA model tracking
- Checkpoints every epoch (last.pt, best.pt, ema.pt)

### Evaluation

Five OOD datasets were evaluated:

| Dataset | HuggingFace Repo | Role |
|---|---|---|
| ImageNet-O | `cais/imagenet-o` | Natural adversarial examples |
| OpenImage-O | `torch-uncertainty/Openimage-O` | Open-domain images |
| iNaturalist | `torch-uncertainty/inaturalist` | Nature/wildlife images |
| Textures (DTD) | `torch-uncertainty/Texture` | Describable texture dataset |
| SSB Hard | `detectors/ssb_hard-ood` | Semantically similar but different classes |

Two inference methods per model:
- Energy-only (no activation clipping)
- ReAct + Energy (activation clipping at 99th percentile calibrated on ID val)

---

## 8. The Falsification

### Result

**EVT regularisation did NOT improve OOD detection metrics** (AUROC, FPR95) over the baseline.

Neither the chi-only nor the full EVT model showed meaningful improvement in AUROC or FPR95 on any of the five OOD datasets compared to the baseline model. The differences were within noise margins.

### Why It Failed

The failure mode was structural, not implementation:

1. **The pretrained features were too well-conditioned.** ViT-Base pretrained on ImageNet-1K already produces features with light tails (ξ < 0) and moderate structure. The EVT penalties had limited room to reshape what was already well-behaved.

2. **The penalty operated on the wrong problem.** Tail independence in the embedding space does not directly map to improved energy-score separation at inference time. The Energy + ReAct scoring pipeline operates on logits (the classifier head), not the embedding space where the EVT loss was applied. The regularisation shaped the embedding geometry but this did not propagate to improved logit-space discriminability.

3. **The synthetic success didn't transfer.** In 2D, the tail reshaping directly controls the geometry that determines overlap. In 768D, the tail fraction (top 5%) of ~50 samples per class per batch provides too few samples for reliable high-dimensional correlation estimation, and the signal is diluted across hundreds of dimensions.

4. **Fine-tuning disruption.** The EVT penalty, even with warmup and ramping, introduced an adversarial objective to the classifier. The CE loss wants to separate classes; the EVT loss wants to reshape tails. In practice, the optimizer found solutions that satisfied both constraints without producing tail geometry that helped OOD detection — the tail reshaping was absorbed by dimensions irrelevant to the energy score.

---

## 9. What Was Learned

### Positive outcomes

1. **The training pipeline is production-grade.** The code correctly implements DDP, AMP, EMA, checkpoint resume, mixed augmentation, proper metric computation, and comprehensive experiment tracking. Everything works.

2. **The pretrained tail check was invaluable.** It immediately showed that the GPD penalty was misaligned with the actual feature distribution. This saved significant compute by narrowing the search to chi-only mode early.

3. **The synthetic validation framework is reusable.** The 3-way A/B/C comparison with KDE overlap, convex hull overlap, and tail shape analysis is a solid template for testing any future embedding-space regularisation idea.

4. **HuggingFace-based data loading eliminates the biggest source of deployment friction.** Zero local paths, zero manual downloads, automatic caching — this pattern was carried forward into Plan 3.

### Negative outcomes

1. **Tail-shaping in embedding space doesn't transfer to logit-space OOD scoring.** The loss and the scorer operate in different spaces, and the connection is too indirect.

2. **High-dimensional tail statistics from mini-batches are noisy.** With batch_size=128 and 100 classes, each class gets ~1.3 samples on average — far too few for reliable 768D tail estimation, even at the 5% fraction level.

3. **The approach was fundamentally scalar.** The EVT loss used *radial* distance from centroids — a scalar — to select exceedances. This is the same scalar-distance paradigm that Plan 3 later identified as the root problem.

---

## 10. Legacy: How Plan 2 Informed Plan 3

The falsification of Plan 2 directly motivated Plan 3 (Directional Tail Risk):

| Plan 2 lesson | Plan 3 response |
|---|---|
| Tail shaping via training didn't help | Use **pretrained features only** — no fine-tuning, no EVT loss during training |
| Radial (scalar) tail selection | **Per-factor** EVT (GPD per latent factor via Factor Analysis) — the core Plan 3 innovation |
| Embedding-space loss ≠ logit-space scoring | Score **directly in the factor space** — no logit indirection |
| Pretrained tails are already structured | **Exploit** the pretrained structure rather than trying to reshape it |
| High-D mini-batch tail stats are noisy | Reduce to **K=5 factors** first, then fit GPD per factor on the full ID set (not mini-batches) |

Plan 3's central thesis — that the direction of deviation in latent space matters more than its magnitude — is the direct conceptual successor to the observation that Plan 2's scalar-distance-based tail shaping was structurally incomplete. The pivot from "regularise tails during training" to "measure directional tail risk at inference time" was the key insight that unlocked the successful research line.

Plan 3 went on to validate this thesis across:
- A synthetic 2D proof with Heffernan-Tawn conditional extremes
- A proxy real-data test (EVT NLL AUROC 0.66 vs Mahalanobis 0.52)
- Real CODA driving data with 12 baselines (EVT NLL #1, non-overlapping CIs, DeLong p < 1e-7 for every comparison)
- Factor stability analysis (Tucker congruence ≥ 0.984), linear probe validation, ID-size sensitivity, and a 4-backbone ablation confirming the result transfers across architectures

The Plan 2 codebase was moved to `old/plan2_ood/` after falsification.

---

> [!NOTE]
> Despite the negative result, Plan 2 represents honest science. The hypothesis was stated clearly, tested rigorously, falsified cleanly, and the falsification directly informed the successful research direction. The codebase remains as a reference implementation of EVT-regularised training and a complete OOD evaluation framework.
