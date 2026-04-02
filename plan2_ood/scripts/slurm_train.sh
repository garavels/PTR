#!/bin/bash
#SBATCH --job-name=evt-tail-shaping
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%j_%x.out
#SBATCH --error=logs/%j_%x.err

# ── Adjust these paths ──
IMAGENET_ROOT="${IMAGENET_ROOT:-/data/imagenet}"
WORK_DIR="$(dirname "$(dirname "$(realpath "$0")")")"
CONDA_ENV="${CONDA_ENV:-evt}"

# ── Setup ──
cd "$WORK_DIR" || exit 1
mkdir -p logs

source activate "$CONDA_ENV" 2>/dev/null || conda activate "$CONDA_ENV"

export MASTER_ADDR=$(hostname)
export MASTER_PORT=${MASTER_PORT:-29500}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# ── Weights & Biases ──
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${WORK_DIR}/outputs"
export WANDB_PROJECT="${WANDB_PROJECT:-evt-tail-shaping}"
# Set WANDB_API_KEY in your environment or ~/.netrc before submitting

# ── Mode: "baseline" or "evt" (set via: sbatch --export=MODE=evt scripts/slurm_train.sh) ──
MODE="${MODE:-evt}"

echo "========================================"
echo "Job:       $SLURM_JOB_ID"
echo "Node:      $(hostname)"
echo "GPUs:      $SLURM_GPUS_PER_NODE"
echo "Mode:      $MODE"
echo "ImageNet:  $IMAGENET_ROOT"
echo "Work dir:  $WORK_DIR"
echo "wandb:     $WANDB_MODE (project=$WANDB_PROJECT)"
echo "========================================"

# ── Launch distributed training ──
srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=$SLURM_GPUS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    train.py \
        --mode "$MODE" \
        ${CONFIG:+--config "$CONFIG"} \
        ${RESUME:+--resume "$RESUME"}
