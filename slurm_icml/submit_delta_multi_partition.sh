#!/bin/bash
# Submit BioAudit-Safe jobs on NCSA Delta using Slurm multi-partition scheduling.
# Usage:
#   SLURM_ACCOUNT=<your-gpu-account> bash slurm_icml/submit_delta_multi_partition.sh pilot
#   SLURM_ACCOUNT=<your-gpu-account> bash slurm_icml/submit_delta_multi_partition.sh v3_sweep
set -euo pipefail

MODE="${1:-pilot}"
ACCOUNT="${SLURM_ACCOUNT:?Set SLURM_ACCOUNT (e.g. export SLURM_ACCOUNT=xxxx-delta-gpu)}"
PROJECT_DIR="${BIOAUDIT_ROOT:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs results locks

# Check whether gpuH200x8-interactive currently has a free per-user QOS slot
INTER_PARTS="gpuA40x4-interactive,gpuA100x4-interactive,gpuA100x8-interactive"
H200_INTER_BUSY=$(squeue -u "$USER" -p gpuH200x8-interactive -h 2>/dev/null | wc -l || echo 1)
if [ "$H200_INTER_BUSY" -eq 0 ]; then
  INTER_PARTS="${INTER_PARTS},gpuH200x8-interactive"
fi
LONG_PARTS="gpuA40x4-preempt,gpuA100x4-preempt,gpuA40x4,gpuA100x4,gpuA100x8,gpuH200x8"
SHORT_PARTS="${INTER_PARTS},${LONG_PARTS}"

case "$MODE" in
  pilot)
    sbatch --account="$ACCOUNT" --partition="$SHORT_PARTS" \
      --export="ALL,BIOAUDIT_ROOT=$PROJECT_DIR" \
      slurm_icml/run_delta_natural_lowfpr_pilot_8m.sbatch
    ;;
  v3_sweep)
    for SEED in 42 43 44; do
      sbatch --account="$ACCOUNT" --partition="$LONG_PARTS" \
        --job-name="bioaudit_v3_650m_s${SEED}" \
        --export="ALL,SEED=$SEED,BIOAUDIT_ROOT=$PROJECT_DIR" \
        slurm_icml/run_delta_heldout_v3_650m_seed.sbatch
    done
    ;;
  *)
    echo "Unknown mode: $MODE (expected: pilot | v3_sweep)" >&2
    exit 1
    ;;
esac
