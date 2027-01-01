#!/bin/bash
#SBATCH --job-name=bioaudit_prott5
#SBATCH --partition=gpuA40x4-preempt,gpuA100x4-preempt,gpuA40x4,gpuA100x4,gpuA100x8,gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --gpus-per-node=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Three-seed ProtT5-XL replication of the natural-negative low-FPR screening
# evaluation on the original v2 setup (15 families, 260 train negatives,
# 2,000 natural calibration negatives, 10,000 natural test negatives).
# Submit one job per seed with SEED=42|43|44.

set -euo pipefail

SEED="${SEED:-42}"
PROJECT_DIR="${BIOAUDIT_ROOT:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs results locks

OUT_JSON="results/natural_lowfpr_leakage_prott5_seed${SEED}.json"
OUT_NPZ="results/natural_lowfpr_leakage_prott5_seed${SEED}_scores.npz"
LOCK_DIR="locks/natural_lowfpr_leakage_prott5_seed${SEED}.lock"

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

echo "[BioAudit] seed=$SEED host=$(hostname) partition=${SLURM_JOB_PARTITION:-unknown} job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python -u src/eval_natural_lowfpr_seed.py \
  --data data/bioaudit_uniprot_expanded_v2.json \
  --natural_pool data/bioaudit_natural_hard_negatives_10k.json \
  --model Rostlab/prot_t5_xl_half_uniref50-enc \
  --audit_layers 12,18,24 \
  --seed "$SEED" \
  --d_nuis 16 --sae_mult 4 --sae_k 24 --sae_epochs 20 --top_q 8 --top_m 32 --lambda_orth 0.5 \
  --max_len 384 --batch_size 16 --stream_chunk 1000 --encode_chunk_rows 200000 \
  --out_npz "$OUT_NPZ" \
  --out_json "$OUT_JSON"
