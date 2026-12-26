# BioAudit-Safe (CAS-SAE)

**Causally-Anchored Nuisance-Orthogonalized Multi-Layer TopK BioSAE for White-Box Protein Language Model Safety Auditing**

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

```bash
# ESM-2 8M (CPU or GPU)
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t6_8M_UR50D --seed 42 --out results/esm2_8M_v3.json

# ESM-2 35M (GPU recommended)
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t12_35M_UR50D --seed 42 --out results/esm2_35M_v3.json

# ESM-2 150M (GPU recommended)
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t30_150M_UR50D --seed 42 --out results/esm2_150M_v3.json

# ESM-2 650M (GPU required)
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t33_650M_UR50D --seed 42 --out results/esm2_650M_v3.json

# ESM-2 3B (high-memory GPU required)
python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t36_3B_UR50D --seed 42 --out results/esm2_3B_v3.json
```

### 3. Multi-Seed Replicates & Ablations

Run additional seeds with `--seed`:

```bash
for s in 42 43 44 45 46; do
  python src/run_pilot.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t33_650M_UR50D --seed "${s}" --out "results/esm2_650M_seed${s}.json"
done
```

Run hyperparameter / architectural ablations by overriding `--d_nuis`, `--sae_k`, `--top_q`, or `--top_m`:

```bash
# No nuisance orthogonalization (d_nuis = 0)
python src/run_pilot.py --model facebook/esm2_t33_650M_UR50D --d_nuis 0 --out results/abl_dnuis0.json

# Sparsity and motif-pooling ablations
python src/run_pilot.py --model facebook/esm2_t33_650M_UR50D --sae_k 8 --out results/abl_k8.json
python src/run_pilot.py --model facebook/esm2_t33_650M_UR50D --top_q 1 --out results/abl_topq1.json
```

### 4. Exp 3 Active-Site Attribution Sweep

```bash
python src/exp3_sweep.py --data data/bioaudit_uniprot_twilight.json --model facebook/esm2_t6_8M_UR50D
```

### 5. Generate LaTeX Tables & Paper Artifacts

```bash
python src/make_figures.py \
  --inputs results/esm2_8M_v3.json results/esm2_35M_v3.json results/esm2_150M_v3.json results/esm2_650M_v3.json results/esm2_3B_v3.json \
  --out-dir paper_artifacts
```

---

## Repository Structure

```text
BioAudit-Safe/
├── README.md                          # Project overview, 5-scale results, and reproduction guide
├── THEORY.md                          # Formal statements and proofs of Theorems 1–3
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── mwe.py                             # 1-command Minimum Working Example & output validator
├── data/
│   ├── curate_uniprot.py              # UniProt Swiss-Prot <30% twilight-zone curation script
│   ├── bioaudit_uniprot_twilight.json # Curated 6-superfamily cross-kingdom benchmark
│   └── sample_twilight.json           # Compact 2-family Swiss-Prot sample for MWE
├── src/
│   ├── run_pilot.py                   # Full CAS-SAE pipeline (Exp 1, Exp 2, Exp 3)
│   ├── exp3_sweep.py                  # Exp 3 active-site attribution ablation sweep
│   └── make_figures.py                # LaTeX table generator from result JSONs
└── results/
    ├── esm2_8M_v3.json                # Verified ESM-2 8M results
    ├── esm2_35M_v3.json               # Verified ESM-2 35M results
    ├── esm2_150M_v3.json              # Verified ESM-2 150M results
    ├── esm2_650M_v3.json              # Verified ESM-2 650M results
    └── esm2_3B_v3.json                # Verified ESM-2 3B results
```

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
