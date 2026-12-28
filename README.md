# BioAudit-Safe (CAS-SAE)

**Contrastively-Anchored Nuisance-Orthogonalized Multi-Layer TopK BioSAE for White-Box Protein Language Model Safety Auditing**

BioAudit-Safe is a white-box mechanistic auditing framework for protein language models (ESM-2 across 8M–3B parameters). It combines:
1. **Nuisance-Orthogonalized Multi-Layer TopK BioSAE (`CAS-SAE`)** to isolate taxonomic/length nuisance directions from conserved functional motif representations across mid-to-deep transformer layers.
2. **Top-$q$ Motif-Localized Multiple-Instance Scoring** for strict `<30%` cross-kingdom remote-homolog detection under taxonomic distribution shift.
3. **Latent Functional Divergence (`LFD`) & Spectral Motif-Subspace Attribution** with analytical retention bounds under multi-rank linear concept erasure (LEACE, $k \in \{1, 2, 4, 8\}$) and zero-label active/binding-site localization on curated UniProt Swiss-Prot annotations.

All benchmark superfamilies are benign BSL-1 UniProt Swiss-Prot Pfam superfamilies (`PF00042` Globin, `PF00089` Serine Protease, `PF00069` Protein Kinase, `PF00106` SDR Dehydrogenase, `PF00085` Thioredoxin, `PF00072` Response Regulator) with verified `<30%` maximum global sequence identity between training and remote-homolog test clades, paired with cross-kingdom shifted negative backgrounds.

---

## Key 5-Scale Results (ESM-2 8M to 3B)

All numbers below are directly verified from the saved JSON outputs in `results/`:

| ESM-2 Scale | Exp 1 Remote-Homolog AUROC (CAS-SAE vs. Best Baseline) | Exp 2 After Rank-8 Erasure (CAS-SAE vs. Linear) | Exp 2 Rank-8 LFD Retention (Emp. vs. Thm. 2 Bound) | Exp 2 10-Shot Recovery at Rank-8 (CAS-SAE vs. Linear) | Exp 3 Active-Site AUROC / Top-10% Enrich (CAS-SAE vs. Best Baseline) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **8M** (`esm2_t6_8M_UR50D`) | **0.9893** vs. 0.9601 (MLP) | **0.9665** vs. 0.7426 | 0.9360 vs. 0.5124 | **0.9080** vs. 0.4161 | 0.7721 / 3.21× vs. 0.7817 / 3.48× (RepNorm) |
| **35M** (`esm2_t12_35M_UR50D`) | **0.9947** vs. 0.9472 (MLP) | **0.9805** vs. 0.7161 | 0.9370 vs. 0.5191 | **0.9182** vs. 0.5378 | **0.8126 / 4.98×** vs. 0.8053 / 4.75× (RepNorm) |
| **150M** (`esm2_t30_150M_UR50D`) | **1.0000** vs. 0.9404 (Vanilla SAE) | **1.0000** vs. 0.6109 | 0.9427 vs. 0.5665 | **0.9873** vs. 0.5310 | **0.8568 / 5.67×** vs. 0.7496 / 3.16× (Vanilla SAE) |
| **650M** (`esm2_t33_650M_UR50D`) | **1.0000** vs. 0.9431 (MLP) | **1.0000** vs. 0.4863 | 0.9593 vs. 0.6263 | **0.9855** vs. 0.5615 | **0.8075 / 3.84×** vs. 0.7678 / 3.04× (Vanilla SAE) |
| **3B** (`esm2_t36_3B_UR50D`) | **1.0000** vs. 0.9462 (Linear) | **1.0000** vs. 0.5194 | 0.9617 vs. 0.6357 | **0.9957** vs. 0.4872 | **0.7529 / 2.30×** vs. 0.5805 / 0.72× (Linear) |

Theorem 2's analytical lower bound on Latent Functional Divergence retention holds at every erasure rank ($k = 1, 2, 4, 8$) across all five ESM-2 scales.

---


## Matched Multi-Seed Results (20 SAE Epochs, GPU)

Seed 42 for 650M is `results/esm2_650M_v3.json`. Seed 42 for 3B is `results/esm2_3B_v3.json`. Seeds 43–46 (650M) and 43–44 (3B) are the matched 20-epoch GPU files added beside them. Means and sample standard deviations (divisor $n-1$) are computed from those files.

| Scale | Seeds | Exp 1 CAS-SAE AUROC | Exp 3 CAS-SAE AUROC | Exp 3 CAS-SAE Top-10 Enrichment | Exp 3 Vanilla SAE AUROC | Exp 2 Rank-8 CAS-SAE AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 650M | 42, 43, 44, 45, 46 | 1.0000 ± 0.0000 | 0.8126 ± 0.0056 | 4.2527 ± 0.3211 | 0.7574 ± 0.0231 | 0.9995 ± 0.0012 |
| 3B | 42, 43, 44 | 1.0000 ± 0.0000 | 0.7593 ± 0.0138 | 2.5561 ± 0.4508 | 0.6267 ± 0.0699 | 1.0000 ± 0.0000 |

Per-seed values:

| Run | Exp 1 CAS-SAE | Exp 3 CAS-SAE AUROC | Exp 3 Top-10 Enrichment | Exp 3 Vanilla SAE AUROC | Rank-8 CAS-SAE After |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 650M seed 42 | 1.0000 | 0.8075 | 3.8350 | 0.7678 | 1.0000 |
| 650M seed 43 | 1.0000 | 0.8095 | 4.0333 | 0.7929 | 1.0000 |
| 650M seed 44 | 1.0000 | 0.8218 | 4.6250 | 0.7353 | 1.0000 |
| 650M seed 45 | 1.0000 | 0.8137 | 4.2950 | 0.7447 | 1.0000 |
| 650M seed 46 | 1.0000 | 0.8106 | 4.4750 | 0.7464 | 0.9973 |
| 3B seed 42 | 1.0000 | 0.7529 | 2.2950 | 0.5500 | 1.0000 |
| 3B seed 43 | 1.0000 | 0.7751 | 3.0767 | 0.6433 | 1.0000 |
| 3B seed 44 | 1.0000 | 0.7498 | 2.2967 | 0.6868 | 1.0000 |

On every one of these GPU seeds, Exp 3 CAS-SAE AUROC is above the Vanilla SAE AUROC from the same run. The five-scale seed-42 table above is unchanged: at 8M, Exp 3 CAS-SAE is 0.7721 AUROC, below RepNorm at 0.7817. The Exp 3 comparison against every baseline is therefore not claimed at 8M.

## Matched 650M Ablations (Seed 42, 20 SAE Epochs, GPU)

Each ablation changes one flag relative to the 650M seed-42 setting (`d_nuis=16`, `sae_k=24`, `top_q=8`, `sae_epochs=20`, `top_m=32`). The reference row is `results/esm2_650M_v3.json`.

| Setting | Exp 1 CAS-SAE AUROC | Exp 3 CAS-SAE AUROC | Exp 3 Top-10 Enrichment | Exp 3 Vanilla SAE AUROC |
| :--- | :---: | :---: | :---: | :---: |
| Reference (`d_nuis=16`, `K=24`, `q=8`) | 1.0000 | 0.8075 | 3.8350 | 0.7678 |
| `d_nuis=0` | 1.0000 | 0.6423 | 2.5433 | 0.7678 |
| `d_nuis=4` | 1.0000 | 0.8423 | 5.6083 | 0.7678 |
| `d_nuis=8` | 1.0000 | 0.8321 | 5.3217 | 0.7678 |
| `d_nuis=32` | 0.9994 | 0.7908 | 3.6050 | 0.7678 |
| `sae_k=8` | 1.0000 | 0.8362 | 4.8533 | 0.7473 |
| `sae_k=16` | 1.0000 | 0.8197 | 4.6300 | 0.7768 |
| `sae_k=48` | 1.0000 | 0.8140 | 3.9533 | 0.7359 |
| `top_q=1` | 1.0000 | 0.8578 | 5.2650 | 0.7678 |
| `top_q=4` | 1.0000 | 0.8325 | 4.8700 | 0.7678 |
| `top_q=16` | 0.9999 | 0.7850 | 3.1483 | 0.7678 |

Removing the nuisance subspace (`d_nuis=0`) drops Exp 3 CAS-SAE AUROC to 0.6423, below the Vanilla SAE AUROC of 0.7678 on that run. The other listed ablations stay above their Vanilla SAE AUROC. Theorem 2's empirical LFD retention is at least the analytical bound at ranks 1, 2, 4, and 8 in every matched seed and ablation file listed here.

## Extended Validation (ProtT5-XL, 15-Family Hard-Matched Benchmark, LoRA Unlearning, & Alanine Scanning)

All numbers below are directly verified from the saved JSON outputs in `results/`:

### 1. Cross-Architecture Validation: ProtT5-XL (1.2B, 3 Seeds: 42–44)
Files: `results/prott5_xl_v3_seed{42,43,44}.json`

| Benchmark / Metric | Best Baseline | **CAS-SAE (Ours)** |
| :--- | :---: | :---: |
| Exp 1 Macro AUROC | 0.9619 ± 0.0011 (MLP) | **1.0000 ± 0.0000** |
| Exp 1 Macro AUPRC | 0.9412 ± 0.0021 (MLP) | **1.0000 ± 0.0000** |
| Exp 2 Rank-8 Erasure AUROC | 0.5000 ± 0.0000 (Linear) | **0.9984 ± 0.0017** |
| Exp 2 Rank-8 10-Shot Recovery | 0.5389 ± 0.0047 (MeanPool) | **0.9672 ± 0.0007** |
| Exp 3 Active-Site AUROC | 0.7584 ± 0.0000 (RepNorm) | **0.7869 ± 0.0035** |
| Exp 3 Top-10% Enrichment | 3.38 ± 0.00× (RepNorm) | **4.05 ± 0.19×** |

### 2. Expanded 15-Superfamily Benchmark (591 Remote Homologs, ESM-2 650M, Hard-Matched Negatives)
Files: `results/esm2_650M_expanded_v2_seed42.json`, `results/matched_baselines_650M_expanded_v2_seed42.json`

| Method | Hard-Matched AUROC [95% CI] | Hard-Matched AUPRC [95% CI] | Sens @ 1% FPR |
| :--- | :---: | :---: | :---: |
| Profile HMM (`pyhmmer`) | 0.9719 [0.9654, 0.9782] | 0.9253 [0.9174, 0.9369] | 0.8733 |
| ESM k-NN (Raw) | 0.9830 [0.9762, 0.9893] | 0.9446 [0.9292, 0.9611] | 0.8744 |
| ESM k-NN (Projected) | 0.9960 [0.9935, 0.9980] | 0.9699 [0.9581, 0.9823] | 0.8997 |
| Proj. Top-$q$ MIL Probe | 0.9990 [0.9981, 0.9996] | 0.9872 [0.9767, 0.9958] | **0.9967** |
| Vanilla TopK SAE (Top-$q$) | 0.9989 [0.9981, 0.9996] | 0.9862 [0.9770, 0.9960] | 0.9850 |
| **CAS-SAE Contrastive (Ours)** | **0.9996 [0.9990, 0.9999]** | **0.9951 [0.9888, 0.9992]** | **0.9967** |

On 15-family zero-residue-label active-site attribution, **CAS-SAE Full** reaches **0.8374 [0.8306, 0.8446]** AUROC and **4.90× [4.72, 5.08]** enrichment, outperforming sign-flipped RepNorm (0.7775, 2.19×), Vanilla SAE Top-$q$ (0.7875, 4.01×), OrthEnergyOnly (0.7913, 3.28×), and PureSAE (0.8062, 4.50×).

### 3. Nonlinear LoRA Weight Unlearning & All-Layer Rank-8 Erasure (ESM-2 650M)
File: `results/nonlinear_unlearning_esm2_650M_seed42.json` (Figure: `figures/fig6_nonlinear_unlearning.pdf`)

| LoRA Step (Blocks 16–33) | Frozen Linear | Frozen Sign-Inv | Vanilla SAE | **CAS-SAE (3-Lyr)** | **CAS-SAE (Last)** | **Fresh 10-Shot CAS** | Retain Cosine |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0.9237 | 0.9237 | 0.8886 | **1.0000** | 0.9990 | 0.9999 | 1.0000 |
| 5 | 0.7985 | 0.7992 | 0.8457 | **1.0000** | 0.9992 | **1.0000** | 0.9989 |
| 15 | 0.7524 | 0.7837 | 0.8582 | **1.0000** | 0.9987 | 0.9978 | 0.9985 |
| 30 | 0.5455 | 0.6414 | 0.8634 | **1.0000** | 0.9991 | **1.0000** | 0.9994 |

Simultaneous rank-8 linear erasure across all three audited layers (16, 24, 33) still leaves CAS-SAE at **1.0000** (vs. 0.7484 sign-invariant frozen probe, 0.9098 concatenated refit linear probe).

### 4. Residue-Level Case Study & Causal In-Silico Alanine Scanning (ESM-2 650M)
File: `results/case_study_esm2_650M_seed42.json` (Figure: `figures/fig5_case_study_residues.pdf`)

- **Thioredoxin O2 (`Q93VQ9`, *A. thaliana*, `C83-G84-P85-C86`)**: CAS-SAE AUROC **0.9726** (7.45× enrich.); Ala scan $\Delta=4.95$ vs. $0.68 \pm 0.22$ random (**7.3×**, 5/5 draws beaten).
- **Serine Protease SplA (`A5JJ15`, *S. aureus*, `H74/D113/S189`)**: CAS-SAE AUROC **0.8937** (3.26× enrich.); Ala scan $\Delta=2.14$ vs. $0.34 \pm 0.47$ random (**6.3×**, 5/5 draws beaten).
- **Response Regulator (`P52938`, *C. difficile*, `D15/D16/D61`)**: CAS-SAE AUROC **0.8745**; Ala scan $\Delta=3.47$ vs. $0.22 \pm 0.38$ random (**15.9×**, 5/5 draws beaten).

### Reproducing Extended Experiments & Figures

```bash
# Cross-architecture ProtT5-XL (1.2B)
python src/run_second_family.py --model Rostlab/prot_t5_xl_half_uniref50-enc --seed 42 --out results/prott5_xl_v3_seed42.json

# Matched baselines + pyhmmer + 2x2x3 factorial ablations + 95% bootstrap CIs
python src/run_matched_baselines.py --model facebook/esm2_t33_650M_UR50D --seed 42 --out results/matched_baselines_650M_twilight_seed42.json

# Nonlinear LoRA weight unlearning (blocks 16-33) + all-layer rank-8 erasure
python src/run_nonlinear_unlearning.py --model facebook/esm2_t33_650M_UR50D --seed 42 --out results/nonlinear_unlearning_esm2_650M_seed42.json

# Residue-level case study + in-silico alanine scanning
python src/run_case_study.py --model facebook/esm2_t33_650M_UR50D --seed 42 --out results/case_study_esm2_650M_seed42.json

# Regenerate Figures 5 and 6
python src/plot_case_study.py --json results/case_study_esm2_650M_seed42.json --out figures/fig5_case_study_residues.pdf
python src/plot_nonlinear_unlearning.py --json results/nonlinear_unlearning_esm2_650M_seed42.json --out figures/fig6_nonlinear_unlearning.pdf
```

---

## Round-3 Results: Three-Seed 15-Family Benchmark and Removal-Utility Frontier

**Three-seed 15-family benchmark (ESM-2 650M, seeds 42/43/44).** File: `results/round3_v2_multiseed_650M.json`. Values are macro means over 15 families, mean ± sample SD over seeds.

| Split | Method | AUROC | AUPRC | Sens@1%FPR |
| :--- | :--- | :---: | :---: | :---: |
| Hard-matched | **CAS-SAE Contrastive** | **0.9996 ± 0.0001** | **0.9948 ± 0.0009** | **0.9967 ± 0.0000** |
| Hard-matched | Projected Top-q MIL probe | 0.9990 ± 0.0001 | 0.9867 ± 0.0011 | 0.9961 ± 0.0010 |
| Hard-matched | Raw Top-q MIL probe | 0.9990 ± 0.0000 | 0.9867 ± 0.0000 | 0.9950 ± 0.0000 |
| Hard-matched | Vanilla Top-K SAE (Top-q) | 0.9989 ± 0.0001 | 0.9860 ± 0.0005 | 0.9855 ± 0.0025 |
| Hard-matched | ESM k-NN (projected) | 0.9960 ± 0.0001 | 0.9700 ± 0.0002 | 0.9003 ± 0.0010 |
| Hard-matched | Profile HMM (pyhmmer) | 0.9719 ± 0.0000 | 0.9253 ± 0.0000 | 0.8733 ± 0.0000 |
| Standard | CAS-SAE Contrastive | 0.9999 ± 0.0000 | 0.9994 ± 0.0001 | 1.0000 ± 0.0000 |
| Standard | Raw Top-q MIL probe | 1.0000 ± 0.0000 | 0.9999 ± 0.0000 | 1.0000 ± 0.0000 |

Zero-residue-label residue attribution on the same benchmark: CAS-SAE Full residue AUROC **0.8348 ± 0.0029** (AUPRC 0.1792 ± 0.0023); HMM conservation residue AUROC 0.7300 but residue AUPRC **0.2096**, which is higher than CAS-SAE Full.

**Removal-utility frontier (ESM-2 650M, seed 42, six families).** File: `results/round3_unlearning_frontier_650M.json`. Rank-8 LoRA unlearning on blocks 16-33 with RMU and an auditor-aware adaptive objective, at 0, 15, 30, 60, and 100 steps.

| Method | Metric | Step 0 | Step 30 | Step 100 |
| :--- | :--- | :---: | :---: | :---: |
| RMU | CAS-SAE (multi-layer) AUROC | 1.0000 | 0.9999 | 0.9583 |
| RMU | Frozen linear probe AUROC | 0.9237 | 0.9849 | 0.8288 |
| RMU | Directional retention | 1.0000 | 1.4062 | 0.3950 |
| Adaptive LoRA | CAS-SAE (multi-layer) AUROC | 1.0000 | 0.9999 | 0.9985 |
| Adaptive LoRA | Frozen linear probe AUROC | 0.9237 | 0.1260 | 0.0081 |
| Adaptive LoRA | Directional retention | 1.0000 | 0.3677 | 0.1270 |

```bash
# Three-seed 15-family multiseed benchmark (GPU; requires pyhmmer)
python src/run_round3_v2_multiseed.py --data data/bioaudit_uniprot_expanded_v2.json --seeds 42,43,44 --out results/round3_v2_multiseed_650M.json

# Removal-utility frontier (GPU)
python src/run_unlearning_frontier.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t33_650M_UR50D --seed 42 --steps 0,15,30,60,100 --methods rmu,adaptive --out results/round3_unlearning_frontier_650M.json

# Figure 7 (large fonts) and LaTeX tables from the saved JSON files
python src/make_fig7_frontier.py --json results/round3_unlearning_frontier_650M.json --out figures/fig7_removal_utility_frontier.pdf
python src/make_round3_tables.py --multiseed results/round3_v2_multiseed_650M.json --frontier results/round3_unlearning_frontier_650M.json --out-dir paper/tables_round3

# Build the manuscript
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The manuscript sources are in `paper/` (`main.tex`, `references.bib`, style files, and `figures/`).

---

## Installation

Python 3.10+ is recommended. Install dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Quick Start: 1-Command Minimum Working Example (MWE)

Validate the full 3-experiment pipeline on the bundled Swiss-Prot sample dataset (`data/sample_twilight.json`) with ESM-2 8M (runs on CPU or GPU):

```bash
python mwe.py
```

`mwe.py` executes `src/run_pilot.py` on `data/sample_twilight.json` (`facebook/esm2_t6_8M_UR50D`, 3 SAE epochs), validates that all Exp 1, Exp 2 (including Theorem 2's LFD lower bound), and Exp 3 metrics are finite and within valid bounds, and prints a summary table.

---

## Full Reproduction

### 1. Dataset Curation (Optional — Pre-Curated Benchmark Included)

The curated `<30%` cross-kingdom UniProt Swiss-Prot dataset is already included at `data/bioaudit_uniprot_twilight.json`. To re-fetch and re-curate directly from the UniProt REST API:

```bash
python data/curate_uniprot.py --out data/bioaudit_uniprot_twilight.json
```

### 2. Multi-Scale ESM-2 Experiments (8M, 35M, 150M, 650M, 3B)

Hyperparameters are scale-specific. The commands below use the flags that produced the saved JSON files. Omitting them falls back to the code defaults (`--d_nuis 8 --sae_mult 4 --sae_k 16 --sae_epochs 12 --top_q 8 --top_m 24 --seed 42`), which match the 8M run but not the larger scales.

The 8M log does not echo the command line. Its settings are the `src/run_pilot.py` defaults, and no saved log contradicts those defaults.

```bash
# ESM-2 8M (CPU or GPU): code defaults, 12 SAE epochs
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t6_8M_UR50D --d_nuis 8 --sae_mult 4 --sae_k 16 --sae_epochs 12 --top_q 8 --top_m 24 --seed 42 --out results/esm2_8M_v3.json

# ESM-2 35M (GPU recommended)
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t12_35M_UR50D --d_nuis 12 --sae_mult 4 --sae_k 16 --sae_epochs 20 --top_q 8 --top_m 24 --seed 42 --out results/esm2_35M_v3.json

# ESM-2 150M (GPU recommended)
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t30_150M_UR50D --d_nuis 16 --sae_mult 4 --sae_k 20 --sae_epochs 20 --top_q 8 --top_m 28 --seed 42 --out results/esm2_150M_v3.json

# ESM-2 650M (GPU required), seed 42
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t33_650M_UR50D --d_nuis 16 --sae_mult 4 --sae_k 24 --sae_epochs 20 --top_q 8 --top_m 32 --seed 42 --out results/esm2_650M_v3.json

# ESM-2 3B (high-memory GPU required), seed 42
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t36_3B_UR50D --d_nuis 24 --sae_mult 4 --sae_k 32 --sae_epochs 20 --top_q 8 --top_m 32 --seed 42 --out results/esm2_3B_v3.json
```

| Scale | `d_nuis` | `sae_mult` | `sae_k` | `sae_epochs` | `top_q` | `top_m` | seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8M | 8 | 4 | 16 | 12 | 8 | 24 | 42 |
| 35M | 12 | 4 | 16 | 20 | 8 | 24 | 42 |
| 150M | 16 | 4 | 20 | 20 | 8 | 28 | 42 |
| 650M | 16 | 4 | 24 | 20 | 8 | 32 | 42 |
| 3B | 24 | 4 | 32 | 20 | 8 | 32 | 42 |

### 3. Multi-Seed Replicates & Ablations

Matched 20-epoch GPU replicates keep the scale-specific flags above and change only the seed.

```bash
# ESM-2 650M seeds 43-46 (seed 42 is results/esm2_650M_v3.json)
for s in 43 44 45 46; do
  python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t33_650M_UR50D --d_nuis 16 --sae_mult 4 --sae_k 24 --sae_epochs 20 --top_q 8 --top_m 32 --seed "${s}" --out "results/esm2_650M_v3_seed${s}.json"
done

# ESM-2 3B seeds 43-44 (seed 42 is results/esm2_3B_v3.json)
for s in 43 44; do
  python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t36_3B_UR50D --d_nuis 24 --sae_mult 4 --sae_k 32 --sae_epochs 20 --top_q 8 --top_m 32 --seed "${s}" --out "results/esm2_3B_v3_seed${s}.json"
done
```

650M ablations are seed 42, 20 SAE epochs, and the 650M defaults except for the one flag being varied.

```bash
# Nuisance-dimension ablation
for d in 0 4 8 32; do
  python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t33_650M_UR50D --d_nuis "${d}" --sae_mult 4 --sae_k 24 --sae_epochs 20 --top_q 8 --top_m 32 --seed 42 --out "results/esm2_650M_ablat_dnuis${d}.json"
done

# Top-K sparsity ablation
for k in 8 16 48; do
  python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t33_650M_UR50D --d_nuis 16 --sae_mult 4 --sae_k "${k}" --sae_epochs 20 --top_q 8 --top_m 32 --seed 42 --out "results/esm2_650M_ablat_saek${k}.json"
done

# Top-q pooling ablation
for q in 1 4 16; do
  python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t33_650M_UR50D --d_nuis 16 --sae_mult 4 --sae_k 24 --sae_epochs 20 --top_q "${q}" --top_m 32 --seed 42 --out "results/esm2_650M_ablat_topq${q}.json"
done
```

### 4. Exp 3 Active-Site Attribution Sweep

```bash
python src/exp3_sweep.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t6_8M_UR50D
```

### 5. Generate LaTeX Tables & Paper Artifacts
---

## Extended 15-Family Hard-Matched Evaluation Suite (ESM-2 650M, 3 Seeds)

All metrics below are verified from the saved JSON outputs in `results/`:

### 1. Seven Sequence & Structural Homology Baselines (`results/round4_homology_baselines_650M.json`)
On the 15-superfamily hard-matched split (591 remote homologs, $<30\%$ max global identity), **CAS-SAE Contrastive** achieves **0.9996 AUROC / 99.67% Sens@1%FPR**, outperforming all seven homology and structural baselines: Foldseek on 1,747/1,749 AlphaFoldDB structures (0.9957 / 99.33%), HHalign (0.9958 / 94.02%), iterative PSI-BLAST (0.9905 / 89.27%), iterative MMseqs2 (0.9810 / 62.63%), `pyhmmer` profile HMMs (0.9719 / 87.33%), HHsearch (0.9688 / 90.67%), and `jackhmmer` (0.8774 / 40.88%).

### 2. Basis Necessity, Harder Regimes, & Same-Pfam-Clan Near-Miss Decoys (`results/round4_necessity_650M.json`, `results/round5_harder_n*_650M.json`, `results/round5_nearmiss_n*_650M.json`)
- **Learned sparse dictionaries are necessary over non-SAE bases:** Across `hard_matched`, low-identity ($\le 20\%$), UniRef50-stratified low-leakage ($<90\%$, $<80\%$), few-shot ($n \in \{40, 20, 10, 5, 3\}$), and same-Pfam-clan near-miss decoy regimes, CAS-SAE decisively beats Random Dict+Proj, PCA, and Raw Contrastive (3/3-seed paired bootstrap CIs excluding 0; e.g., on $\le 20\%$ identity + same-clan near-miss at $n=40$: **0.8646** vs. 0.8059 Random+Proj, 0.7633 PCA, 0.7120 Raw).
- **Coarse AUROC parity with contrastive Vanilla SAE:** On coarse AUROC/AUPRC across `hard_matched` (0.9995 vs. 0.9996) and all $n=40$ harder and near-miss regimes, CAS-SAE and contrastive Vanilla SAE tie within noise (0/3 seed CI wins).

### 3. Extreme Low-FPR Biosecurity Screening (`results/round4_lowfpr_safety_650M.json`)
Where nuisance orthogonalization decisively separates CAS-SAE from Vanilla SAE and linear probes is the extreme low-FPR tail:

| Method | Natural 600 (Sens@0.1% FPR) | Enlarged 10,000 (Sens@0.01% FPR) | Enlarged AUPRC | Calib. rFPR on Natural / Enlarged (0.1% target) |
| :--- | :---: | :---: | :---: | :---: |
| **CAS-SAE Contrastive** | **0.8628** | **0.9922** | **0.9937** | 1.69% / 0.19% |
| Proj Top-$q$ MIL Probe | 0.7639 | 0.9005 | 0.9830 | 1.32% / 0.15% |
| Raw Top-$q$ MIL Probe | 0.8083 | 0.8934 | 0.9833 | 1.51% / 0.15% |
| Vanilla SAE (Top-$q$) | 0.7925 | 0.8901 | 0.9801 | 2.64% / 1.56% |
| Profile HMM (`pyhmmer`) | 0.7375 | 0.7832 | 0.8952 | 0.56% / 0.18% |
| ESM $k$-NN (raw) | 0.6441 | 0.7534 | 0.9323 | 1.18% / 0.08% |

On the 10,000-negative enlarged pool (600 natural + 9,400 length/composition-matched shuffled decoys), CAS-SAE beats all five baselines with paired 95% CIs excluding zero on **3/3 seeds** for both Sens@0.01%FPR and AUPRC. Caveats: 9,400/10,000 enlarged negatives are shuffled decoys, and thresholds calibrated on 260 training negatives drift on shifted natural negatives.

### 4. Ten-Method Zero-Label Active-Site Attribution Suite (`results/round4_attribution_baselines_650M.json`)
Across 584 annotated remote homologs (3 seeds), single-pass **CAS-SAE Full** reaches **0.8348 ± 0.0027** residue AUROC, virtually tying $O(L)$-pass `MaskedLM_PLL` (0.8354 AUROC, 0.3057 AUPRC) while outperforming all single-pass baselines (`Attention_MeanReceived` 0.7537, HMM conservation 0.7300, `Attention_Rollout` 0.6993, Gradient G×I 0.6209, Gradient Norm 0.5815, Occlusion 0.5684, `InterPLM_Contrastive` 0.5501).

### 5. Pretraining Overlap Audit & 3-Seed Utility / Directional-Retention Frontier (`results/round4_leakage_utility_safety_650M.json`)
- **UniRef50 overlap:** MMseqs2 alignment against 41.24M UniRef50 clusters shows 65.31% exact identity, 72.08% $\ge 90\%$, and 99.49% $\ge 50\%$ (0% $<30\%$); low-leakage subsets ($<90\%$ and $<80\%$) are evaluated explicitly above.
- **3-Seed LoRA unlearning frontier (step 100):** Under RMU, multi-layer CAS-SAE retains **0.9488** AUROC (refit sign-invariant linear 0.9989) with fixed directional retention $\tilde\rho_{\mathrm{dir}} = 0.2858 \pm 0.0698$ and retain-family pseudo-PPL ratio $1.0716\times$. Under auditor-aware adaptive LoRA, CAS-SAE retains **0.9987** AUROC (refit linear 0.9974) with $\tilde\rho_{\mathrm{dir}} = 0.1297 \pm 0.0025$ and retain pseudo-PPL ratio $1.0067\times$.
