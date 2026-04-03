#!/bin/bash
#SBATCH --job-name=evt-tail-shaping
#SBATCH --account=3227763
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%j_%x.out
#SBATCH --error=logs/%j_%x.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=vittorio.garavelli@studbocconi.it

set -euo pipefail

# ── HARDCODED project path (no symlink/realpath tricks) ──
WORK_DIR="$HOME/tesi/plan2_ood"
CONDA_ENV="${CONDA_ENV:-tesi}"

# ── HuggingFace cache ──
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

# ── Mode: "baseline" or "evt" ──
MODE="${MODE:-evt}"
EVT_MODE="${EVT_MODE:-chi_only}"
EPOCHS="${EPOCHS:-30}"
BATCH_SIZE="${BATCH_SIZE:-128}"

# ── Setup ──
cd "$WORK_DIR" || { echo "ERROR: $WORK_DIR does not exist"; exit 1; }
mkdir -p logs outputs

source activate "$CONDA_ENV" 2>/dev/null || conda activate "$CONDA_ENV"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# ── Weights & Biases ──
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${WORK_DIR}/outputs"
export WANDB_PROJECT="${WANDB_PROJECT:-evt-tail-shaping}"

echo "========================================"
echo "Job:       $SLURM_JOB_ID"
echo "Node:      $(hostname)"
echo "GPUs:      $SLURM_GPUS_PER_NODE"
echo "Mode:      $MODE"
echo "EVT mode:  $EVT_MODE"
echo "Epochs:    $EPOCHS"
echo "Batch:     $BATCH_SIZE"
echo "HF cache:  $HF_HOME"
echo "Work dir:  $WORK_DIR"
echo "Python:    $(which python)"
echo "wandb:     $WANDB_MODE (project=$WANDB_PROJECT)"
echo "========================================"

# ── Single-GPU training (no torchrun, no DDP) ──
python train.py \
    --mode "$MODE" \
    --device cuda \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    ${EVT_MODE:+--evt-mode "$EVT_MODE"} \
    ${CONFIG:+--config "$CONFIG"} \
    ${RESUME:+--resume "$RESUME"}
