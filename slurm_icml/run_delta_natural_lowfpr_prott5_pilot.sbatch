#!/bin/bash
#SBATCH --job-name=bioaudit_prott5_pilot
#SBATCH --partition=gpuA40x4-interactive,gpuA100x4-interactive,gpuA100x8-interactive,gpuA40x4-preempt,gpuA100x4-preempt,gpuA40x4,gpuA100x4,gpuA100x8,gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="${BIOAUDIT_ROOT:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs results locks

OUT_JSON="results/delta_natural_lowfpr_prott5_s42_pilot.json"
OUT_NPZ="results/delta_natural_lowfpr_prott5_s42_pilot_scores.npz"
LOCK_DIR="locks/delta_prott5_pilot_s42.lock"

if [ -s "$OUT_JSON" ]; then
  echo "[BioAudit] Output already exists ($OUT_JSON); exiting cleanly."
  exit 0
fi
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "[BioAudit] Another job holds $LOCK_DIR; exiting cleanly to avoid duplicate compute."
  exit 0
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

module load pytorch-conda/2.8 2>/dev/null || true
source "$PROJECT_DIR/.venv/bin/activate"

export HF_HOME="${HF_HOME:-$PROJECT_DIR/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export USE_HUB_KERNELS=NO
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[BioAudit] host=$(hostname) partition=${SLURM_JOB_PARTITION:-unknown} job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python -u src/eval_natural_lowfpr_seed.py \
  --data data/bioaudit_uniprot_expanded_v2.json \
  --natural_pool data/bioaudit_natural_hard_negatives_10k.json \
  --model Rostlab/prot_t5_xl_half_uniref50-enc \
  --audit_layers 12,18,24 \
  --seed 42 \
  --d_nuis 16 --sae_mult 4 --sae_k 24 --sae_epochs 5 --top_q 8 --top_m 32 --lambda_orth 0.5 \
  --max_len 384 --batch_size 16 --stream_chunk 250 --encode_chunk_rows 200000 \
  --pilot_n_fam 3 --pilot_n_neg 500 --pilot_n_cal 200 \
  --out_npz "$OUT_NPZ" \
  --out_json "$OUT_JSON"
