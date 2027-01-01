#!/bin/bash
#SBATCH --job-name=bioaudit_v3_650m_fast
#SBATCH --partition=gpuA40x4-interactive,gpuA100x4-interactive,gpuA100x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Fast lane for the interactive partitions (1-hour limit). It computes the same
# unit of work as the 6-hour lane and uses the same lock directory and the same
# output-exists check, so only one lane can compute a given seed.
# Submit one job per seed with SEED=42|43|44. To also consider
# gpuH200x8-interactive (one submitted job per user), pass it on the sbatch
# command line for a single job: --partition=...,gpuH200x8-interactive

set -euo pipefail

SEED="${SEED:-42}"
PROJECT_DIR="${BIOAUDIT_ROOT:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p logs results locks

OUT_JSON="results/delta_heldout_v3_esm2_650m_s${SEED}.json"
OUT_NPZ="results/delta_heldout_v3_esm2_650m_s${SEED}.npz"
LOCK_DIR="locks/delta_heldout_v3_esm2_650m_s${SEED}.lock"

# Stop the computation early enough to clean up before the 1-hour wall limit.
SOFT_LIMIT="${SOFT_LIMIT:-50m}"

if [ -s "$OUT_JSON" ]; then
  echo "[BioAudit] Output already exists ($OUT_JSON); exiting cleanly."
  exit 0
fi
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "[BioAudit] Another job holds $LOCK_DIR; exiting cleanly to avoid duplicate compute."
  exit 0
fi

WORK_DIR="results/.fastlane_${SLURM_JOB_ID:-local}_s${SEED}"
mkdir -p "$WORK_DIR"
cleanup() {
  rm -rf "$WORK_DIR"
  rmdir "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup EXIT
trap 'echo "[BioAudit] caught SIGTERM; stopping computation and cleaning up"; [ -n "${CHILD_PID:-}" ] && kill -TERM "$CHILD_PID" 2>/dev/null; exit 143' TERM
trap 'echo "[BioAudit] caught SIGINT; stopping computation and cleaning up"; [ -n "${CHILD_PID:-}" ] && kill -TERM "$CHILD_PID" 2>/dev/null; exit 130' INT

module load pytorch-conda/2.8 2>/dev/null || true
source "$PROJECT_DIR/.venv/bin/activate"

export HF_HOME="${HF_HOME:-$PROJECT_DIR/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export USE_HUB_KERNELS=NO
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "[BioAudit] fast lane seed=$SEED host=$(hostname) partition=${SLURM_JOB_PARTITION:-unknown} job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

TMP_NPZ="$WORK_DIR/scores.npz"
TMP_JSON="$WORK_DIR/summary.json"

set +e
timeout --foreground --signal=TERM --kill-after=60s "$SOFT_LIMIT" python3 src/eval_natural_lowfpr_seed.py \
  --data data/bioaudit_heldout_pfam_v3.json \
  --natural_pool data/bioaudit_natural_hard_negatives_v3_20k.json \
  --model facebook/esm2_t33_650M_UR50D \
  --audit_layers 16,24,33 \
  --use_dictionary_train_split \
  --seed "$SEED" \
  --d_nuis 16 --sae_mult 4 --sae_k 24 --sae_epochs 20 \
  --top_q 8 --top_m 32 --lambda_orth 0.5 --max_len 384 \
  --batch_size 16 --stream_chunk 1000 \
  --out_npz "$TMP_NPZ" \
  --out_json "$TMP_JSON" &
CHILD_PID=$!
wait "$CHILD_PID"
rc=$?
set -e

if [ "$rc" -ne 0 ]; then
  echo "[BioAudit] fast lane did not finish (exit $rc); publishing nothing so the 6-hour lane can run this seed."
  exit 0
fi
if [ ! -s "$TMP_NPZ" ] || [ ! -s "$TMP_JSON" ]; then
  echo "[BioAudit] fast lane produced incomplete temporary output; publishing nothing."
  exit 0
fi
if [ -s "$OUT_JSON" ]; then
  echo "[BioAudit] $OUT_JSON appeared meanwhile; not overwriting."
  exit 0
fi

mv "$TMP_NPZ" "$OUT_NPZ"
mv "$TMP_JSON" "$OUT_JSON"
echo "[BioAudit] fast lane published $OUT_JSON and $OUT_NPZ"
