#!/bin/bash
#SBATCH -J bioaudit_nat_lowfpr_prott5_s43
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gh
#SBATCH --qos=qdefault
#SBATCH --mem=0
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00
#SBATCH -o logs/nat_lowfpr_prott5_s43_%j.out
#SBATCH -e logs/nat_lowfpr_prott5_s43_%j.err

set -euo pipefail
module load gcc cuda python3/3.11.8
source "$WORK/bioaudit-safe/.venv/bin/activate"
export HF_HOME="$SCRATCH/hf_cache"
export TRANSFORMERS_CACHE="$SCRATCH/hf_cache"
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=NO

cd "$WORK/bioaudit-safe"
mkdir -p results logs
echo "host=$(hostname) job=nat_lowfpr_prott5 seed=43 start=$(date)"
python -u src/eval_natural_lowfpr_seed.py \
  --data data/bioaudit_uniprot_expanded_v2.json \
  --natural_pool data/bioaudit_natural_hard_negatives_10k.json \
  --model Rostlab/prot_t5_xl_half_uniref50-enc \
  --seed 43 \
  --d_nuis 16 --sae_mult 4 --sae_k 24 --sae_epochs 20 --top_q 8 --top_m 32 \
  --max_len 384 --batch_size 16 --stream_chunk 1000 --encode_chunk_rows 200000 \
  --out_npz results/natural_lowfpr_leakage_prott5_seed43_scores.npz \
  --out_json results/natural_lowfpr_leakage_prott5_seed43.json
echo "end=$(date)"
