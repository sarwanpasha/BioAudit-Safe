#!/bin/bash
#SBATCH -J bioaudit_nat_lowfpr_prott5_pilot
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gh
#SBATCH --qos=qdefault
#SBATCH --mem=0
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -o logs/nat_lowfpr_prott5_pilot_%j.out
#SBATCH -e logs/nat_lowfpr_prott5_pilot_%j.err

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
echo "host=$(hostname) job=nat_lowfpr_prott5_pilot start=$(date)"
python -u src/eval_natural_lowfpr_seed.py \
  --data data/bioaudit_uniprot_expanded_v2.json \
  --natural_pool data/bioaudit_natural_hard_negatives_10k.json \
  --model Rostlab/prot_t5_xl_half_uniref50-enc \
  --seed 42 \
  --d_nuis 16 --sae_mult 4 --sae_k 24 --sae_epochs 5 --top_q 8 --top_m 32 \
  --max_len 384 --batch_size 16 --stream_chunk 250 --encode_chunk_rows 200000 \
  --pilot_n_fam 3 --pilot_n_neg 500 --pilot_n_cal 200 \
  --out_npz results/pilot_natural_lowfpr_prott5_seed42_scores.npz \
  --out_json results/pilot_natural_lowfpr_prott5_seed42.json

python -u src/merge_natural_lowfpr_leakage.py \
  --data data/bioaudit_uniprot_expanded_v2.json \
  --natural_pool data/bioaudit_natural_hard_negatives_10k.json \
  --leakage_json results/vista_round4_leakage_utility_safety_650M.json \
  --npz_files results/pilot_natural_lowfpr_prott5_seed42_scores.npz \
  --n_boot 50 \
  --out results/pilot_natural_lowfpr_prott5_merged.json
echo "end=$(date)"
