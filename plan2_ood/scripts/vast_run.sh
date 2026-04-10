#!/bin/bash
# =============================================================================
# Vast.ai one-shot script: train baseline + chi_only + full EVT on ImageNet-100
#
# How to use:
#   1. Rent a GPU on Vast.ai (RTX 3090/4090, >=24GB VRAM, >=32GB RAM, >=8 CPUs)
#   2. SSH into the instance
#   3. Run:  bash vast_run.sh [WANDB_API_KEY]
#
#   If you pass your wandb key as argument, it logs to wandb automatically.
#   Otherwise set WANDB_API_KEY env var, or runs will be logged locally only.
# =============================================================================
set -euo pipefail

WANDB_KEY="${1:-${WANDB_API_KEY:-}}"
REPO="https://github.com/garavels/tesi.git"
WORKDIR="/workspace/tesi/plan2_ood"
EPOCHS=30
BATCH_SIZE=128
NUM_WORKERS=8
SEED=42

echo "============================================"
echo "  EVT Tail Shaping — Vast.ai Training Run"
echo "============================================"
echo "  Epochs:     $EPOCHS"
echo "  Batch size: $BATCH_SIZE"
echo "  Seed:       $SEED"
echo ""

# --- 1. System setup ---------------------------------------------------------
echo "[1/6] Installing system dependencies..."
apt-get update -qq && apt-get install -y -qq git > /dev/null 2>&1 || true

# --- 2. Clone repo -----------------------------------------------------------
echo "[2/6] Cloning repository..."
if [ -d "$WORKDIR" ]; then
    echo "  Repo already exists, pulling latest..."
    cd "$WORKDIR" && git pull
else
    git clone "$REPO" /workspace/tesi
    cd "$WORKDIR"
fi

# --- 3. Install Python dependencies ------------------------------------------
echo "[3/6] Installing Python dependencies..."
pip install -q -r requirements.txt

# --- 4. wandb setup ----------------------------------------------------------
if [ -n "$WANDB_KEY" ]; then
    echo "[4/6] Logging into wandb..."
    wandb login "$WANDB_KEY"
else
    echo "[4/6] No wandb key — disabling wandb logging"
    export WANDB_DISABLED=true
fi

# --- 5. Pre-download datasets ------------------------------------------------
echo "[5/6] Pre-downloading ImageNet-100 (this caches for all runs)..."
python -c "
from datasets import load_dataset
print('  Downloading ImageNet-100 train...')
load_dataset('clane9/imagenet-100', split='train')
print('  Downloading ImageNet-100 val...')
load_dataset('clane9/imagenet-100', split='validation')
print('  Done.')
"

# --- 6. Training runs --------------------------------------------------------
echo "[6/6] Starting training runs..."
echo ""

COMMON_ARGS="--device cuda --epochs $EPOCHS --batch-size $BATCH_SIZE --num-workers $NUM_WORKERS --seed $SEED"

# Pre-create output directories so tee doesn't fail
mkdir -p outputs/evt_tail_shaping_baseline outputs/evt_tail_shaping_evt_chi_only outputs/evt_tail_shaping_evt_full

# --- Run 1: Baseline (no EVT) ---
echo "=========================================="
echo "  RUN 1/3: Baseline (CE only)"
echo "=========================================="
python train.py --mode baseline $COMMON_ARGS 2>&1 | tee outputs/evt_tail_shaping_baseline/train_stdout.log
echo ""

# --- Run 2: Chi-only (independence penalty, no GPD) ---
echo "=========================================="
echo "  RUN 2/3: Chi-Only (independence penalty)"
echo "=========================================="
python train.py --mode evt --evt-mode chi_only $COMMON_ARGS 2>&1 | tee outputs/evt_tail_shaping_evt_chi_only/train_stdout.log
echo ""

# --- Run 3: Full EVT (GPD + chi) ---
echo "=========================================="
echo "  RUN 3/3: Full EVT (GPD + Chi penalty)"
echo "=========================================="
python train.py --mode evt --evt-mode full $COMMON_ARGS 2>&1 | tee outputs/evt_tail_shaping_evt_full/train_stdout.log
echo ""

# =============================================================================
# Evaluation
# =============================================================================
echo "=========================================="
echo "  EVALUATION: OOD detection on all 3 models"
echo "=========================================="

echo "--- Pre-downloading OOD datasets ---"
python -c "
from datasets import load_dataset
datasets = [
    ('cais/imagenet-o', 'test'),
    ('torch-uncertainty/Openimage-O', 'test'),
    ('torch-uncertainty/inaturalist', 'train'),
    ('torch-uncertainty/Texture', 'train'),
    ('detectors/ssb_hard-ood', 'train'),
]
for repo, split in datasets:
    print(f'  Downloading {repo}...')
    load_dataset(repo, split=split)
print('  Done.')
"

for RUN_NAME in "evt_tail_shaping_baseline" "evt_tail_shaping_evt_chi_only" "evt_tail_shaping_evt_full"; do
    CKPT="outputs/$RUN_NAME/best.pt"
    if [ -f "$CKPT" ]; then
        echo ""
        echo "--- Evaluating $RUN_NAME ---"
        python evaluate.py \
            --checkpoint "$CKPT" \
            --output "outputs/$RUN_NAME/ood_results.csv" \
            --device cuda
    else
        echo "  WARNING: $CKPT not found, skipping eval for $RUN_NAME"
    fi
done

# =============================================================================
# Summary
# =============================================================================
echo ""
echo "=========================================="
echo "  ALL DONE"
echo "=========================================="
echo ""
echo "Results:"
for RUN_NAME in "evt_tail_shaping_baseline" "evt_tail_shaping_evt_chi_only" "evt_tail_shaping_evt_full"; do
    CSV="outputs/$RUN_NAME/ood_results.csv"
    if [ -f "$CSV" ]; then
        echo ""
        echo "=== $RUN_NAME ==="
        python -c "
import pandas as pd
df = pd.read_csv('$CSV')
print(df.to_string(index=False))
print()
for method in df['method'].unique():
    sub = df[df['method'] == method]
    print(f\"  {method:20s}  FPR95={sub['FPR95'].mean():.4f}  AUROC={sub['AUROC'].mean():.4f}\")
"
    fi
done

echo ""
echo "Checkpoints saved in outputs/*/{best,last,ema}.pt"
echo "OOD results saved in outputs/*/ood_results.csv"
echo ""
echo "Total GPU time: roughly 18-24 hours (3 runs x 6-8h each)"
echo "To download results: scp -r root@<vast-ip>:$WORKDIR/outputs ."
