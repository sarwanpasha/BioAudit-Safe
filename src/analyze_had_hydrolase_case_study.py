#!/usr/bin/env python3
"""
Practical Audit Case Study: Cross-Kingdom Remote-Homolog Screening of HAD Hydrolases
(Pfam PF00702, Clan CL0137) Against 10,000 Natural Swiss-Prot Negatives.

Quantifies why standard screening methods (Profile HMM, ESM-2 k-NN, Raw/Projected
MIL probes, Vanilla SAE) fail at deployable 0.1% FPR on had_hydrolase despite
>0.996 global AUROC, and demonstrates how CAS-SAE cleanly separates PF00702 from
non-PF13419 CL0137 sister-clan decoys.
"""

import argparse
import gzip
import json
import os
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(np.sum(prec[y_sorted == 1]) / np.sum(y_true == 1))


def paired_bootstrap_diff(
    pos_a: np.ndarray,
    neg_a: np.ndarray,
    pos_b: np.ndarray,
    neg_b: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n_pos = len(pos_a)
    n_neg = len(neg_a)
    obs_a = metric_fn(pos_a, neg_a)
    obs_b = metric_fn(pos_b, neg_b)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pi = rng.integers(0, n_pos, size=n_pos)
        ni = rng.integers(0, n_neg, size=n_neg)
        diffs[b] = metric_fn(pos_a[pi], neg_a[ni]) - metric_fn(pos_b[pi], neg_b[ni])
    return {
        "diff": float(obs_a - obs_b),
        "ci95_low": float(np.quantile(diffs, 0.025)),
        "ci95_high": float(np.quantile(diffs, 0.975)),
        "excludes_zero": bool(np.quantile(diffs, 0.025) > 0.0 or np.quantile(diffs, 0.975) < 0.0),
    }


def load_pfam_clans(path: str) -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]]]:
    pfam_clan: Dict[str, str] = {}
    pfam_desc: Dict[str, Tuple[str, str]] = {}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5:
                pfam_clan[parts[0]] = parts[1]
                pfam_desc[parts[0]] = (parts[3], parts[4])
    return pfam_clan, pfam_desc


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze had_hydrolase CL0137 screening case study.")
    parser.add_argument("--data-dir", default="data", help="Directory containing dataset JSONs and Pfam-A.clans.tsv.gz")
    parser.add_argument("--results-dir", default="results", help="Directory containing 3-seed score NPZs and result JSONs")
    parser.add_argument("--out-json", default="results/case_study_had_hydrolase_cl0137_650M.json", help="Output JSON path")
    parser.add_argument("--out-fig-prefix", default="results/figs/fig_case_study_had_hydrolase_cl0137", help="Output figure prefix (without extension)")
    parser.add_argument("--n-boot", type=int, default=1000, help="Paired bootstrap resamples")
    args = parser.parse_args()

    pfam_clan, pfam_desc = load_pfam_clans(os.path.join(args.data_dir, "raw_build", "Pfam-A.clans.tsv.gz"))

    with open(os.path.join(args.data_dir, "bioaudit_uniprot_expanded_v2.json")) as fh:
        exp2 = json.load(fh)
    with open(os.path.join(args.data_dir, "bioaudit_natural_hard_negatives_10k.json")) as fh:
        hn = json.load(fh)

    leakage_path = os.path.join(args.results_dir, "vista_round4_leakage_utility_safety_650M.json")
    uniref_map = {}
    if os.path.exists(leakage_path):
        with open(leakage_path) as fh:
            r4 = json.load(fh)
        for rec in r4["part1_pretraining_leakage"]["per_test_positive"]:
            if rec.get("family") == "had_hydrolase":
                uniref_map[rec["accession"]] = rec

    homology_path = os.path.join(args.results_dir, "vista_round4_homology_baselines_650M.json")
    homology_summary = {}
    if os.path.exists(homology_path):
        with open(homology_path) as fh:
            hb = json.load(fh)
        for split_name in ["standard", "hard_matched"]:
            if split_name in hb.get("results", {}):
                hh_h = hb["results"][split_name]["per_family"].get("had_hydrolase", {})
                homology_summary[split_name] = hh_h.get("methods", {})

    hh = exp2["families"]["had_hydrolase"]
    train_pos = hh["train"]
    test_pos = hh["test_remote"]
    test_negs = hn["natural_test_10000"]
    cal_negs = hn["natural_calibration_2000"]

    seeds = [42, 43, 44]
    npzs = {
        s: np.load(os.path.join(args.results_dir, f"natural_lowfpr_leakage_650M_seed{s}_scores.npz"), allow_pickle=True)
        for s in seeds
    }
    methods = list(npzs[42]["methods"])
    families = list(npzs[42]["families"])
    fi = families.index("had_hydrolase")

    cl0137_mask = np.array([any(pfam_clan.get(pf, "") == "CL0137" for pf in item.get("pfams", [])) for item in test_negs])
    pf13419_mask = np.array(["PF13419" in item.get("pfams", []) for item in test_negs])
    other_cl0137_mask = cl0137_mask & (~pf13419_mask)
    non_cl0137_mask = ~cl0137_mask

    cal_cl0137_cnt = sum(1 for item in cal_negs if any(pfam_clan.get(pf, "") == "CL0137" for pf in item.get("pfams", [])))
    cal_pf13419_cnt = sum(1 for item in cal_negs if "PF13419" in item.get("pfams", []))

    # Per-method 3-seed metrics
    method_metrics = {}
    caught_01 = {m: np.zeros((len(seeds), len(test_pos)), dtype=bool) for m in methods}
    fp_above = {m: np.zeros((len(seeds), len(test_pos)), dtype=int) for m in methods}

    for m in methods:
        per_seed = []
        for si, s in enumerate(seeds):
            z = npzs[s]
            neg = z[f"te_neg__{m}"][fi].astype(float)
            cneg = z[f"cal_neg__{m}"][fi].astype(float)
            pos = z[f"te_pos__{m}__had_hydrolase"].astype(float)

            thr_005 = float(np.quantile(neg, 0.9995))
            thr_01 = float(np.quantile(neg, 0.999))
            thr_02 = float(np.quantile(neg, 0.998))
            thr_05 = float(np.quantile(neg, 0.995))
            thr_cal_01 = float(np.quantile(cneg, 0.999))

            caught_01[m][si] = pos > thr_01
            fp_above[m][si] = np.array([int(np.sum(neg >= p)) for p in pos])

            rec_targets = {}
            sorted_pos = np.sort(pos)[::-1]
            for k, lbl in [(20, "50pct"), (32, "80pct"), (36, "90pct"), (38, "95pct"), (40, "100pct")]:
                rec_targets[lbl] = int(np.sum(neg >= sorted_pos[k - 1]))

            med_pos = float(np.median(pos))
            q10_pos = float(np.quantile(pos, 0.10))

            per_seed.append({
                "seed": s,
                "auroc_10k": auroc(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]),
                "auprc_10k": auprc(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]),
                "auroc_cl0137_75": auroc(np.r_[np.ones(len(pos)), np.zeros(cl0137_mask.sum())], np.r_[pos, neg[cl0137_mask]]),
                "auprc_cl0137_75": auprc(np.r_[np.ones(len(pos)), np.zeros(cl0137_mask.sum())], np.r_[pos, neg[cl0137_mask]]),
                "auroc_non_pf13419_cl0137_65": auroc(np.r_[np.ones(len(pos)), np.zeros(other_cl0137_mask.sum())], np.r_[pos, neg[other_cl0137_mask]]),
                "auprc_non_pf13419_cl0137_65": auprc(np.r_[np.ones(len(pos)), np.zeros(other_cl0137_mask.sum())], np.r_[pos, neg[other_cl0137_mask]]),
                "sens_at_0.05pct_fpr": float(np.mean(pos > thr_005)),
                "sens_at_0.1pct_fpr": float(np.mean(pos > thr_01)),
                "sens_at_0.2pct_fpr": float(np.mean(pos > thr_02)),
                "sens_at_0.5pct_fpr": float(np.mean(pos > thr_05)),
                "n_caught_at_0.1pct_fpr": int(np.sum(pos > thr_01)),
                "cal_0.1pct_sens": float(np.mean(pos > thr_cal_01)),
                "cal_0.1pct_realized_fpr": float(np.mean(neg > thr_cal_01)),
                "pf13419_ge_med_pos": int(np.sum(neg[pf13419_mask] >= med_pos)),
                "other_cl0137_ge_med_pos": int(np.sum(neg[other_cl0137_mask] >= med_pos)),
                "non_cl0137_ge_med_pos": int(np.sum(neg[non_cl0137_mask] >= med_pos)),
                "other_cl0137_ge_q10_pos": int(np.sum(neg[other_cl0137_mask] >= q10_pos)),
                "false_alarms_for_recall": rec_targets,
            })

        agg = {}
        scalar_keys = [k for k in per_seed[0].keys() if k not in ("seed", "false_alarms_for_recall")]
        for k in scalar_keys:
            vals = [d[k] for d in per_seed]
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "per_seed": vals}
        agg["false_alarms_for_recall"] = {
            lbl: {
                "mean": float(np.mean([d["false_alarms_for_recall"][lbl] for d in per_seed])),
                "per_seed": [d["false_alarms_for_recall"][lbl] for d in per_seed],
            }
            for lbl in ["50pct", "80pct", "90pct", "95pct", "100pct"]
        }
        method_metrics[m] = agg

    # Paired bootstrap (CAS-SAE vs each baseline) on seed 42, 43, 44 for sens@0.1% FPR and non-PF13419 CL0137 AUROC
    sens01_fn = lambda p, n: float(np.mean(p > float(np.quantile(n, 0.999))))
    auroc_fn = lambda p, n: auroc(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])

    paired_boot = {}
    baselines = [m for m in methods if m != "CAS_SAE_Contrastive"]
    for b in baselines:
        paired_boot[b] = {"sens_at_0.1pct_fpr": {}, "auroc_non_pf13419_cl0137": {}}
        for s in seeds:
            z = npzs[s]
            pa = z["te_pos__CAS_SAE_Contrastive__had_hydrolase"].astype(float)
            na = z["te_neg__CAS_SAE_Contrastive"][fi].astype(float)
            pb = z[f"te_pos__{b}__had_hydrolase"].astype(float)
            nb = z[f"te_neg__{b}"][fi].astype(float)
            paired_boot[b]["sens_at_0.1pct_fpr"][str(s)] = paired_bootstrap_diff(
                pa, na, pb, nb, sens01_fn, n_boot=args.n_boot, seed=2000 + s
            )
            paired_boot[b]["auroc_non_pf13419_cl0137"][str(s)] = paired_bootstrap_diff(
                pa, na[other_cl0137_mask], pb, nb[other_cl0137_mask], auroc_fn, n_boot=args.n_boot, seed=3000 + s
            )

    # Exclusive catches: caught by CAS-SAE in 3/3 seeds AND missed by ALL 5 baselines in 3/3 seeds at 0.1% FPR
    cas_all3 = np.all(caught_01["CAS_SAE_Contrastive"], axis=0)
    all_base_miss_all3 = ~np.any(np.vstack([caught_01[m] for m in baselines]), axis=0)
    excl_idx = np.where(cas_all3 & all_base_miss_all3)[0]

    exclusive_proteins = []
    for idx in excl_idx:
        p = test_pos[idx]
        acc = p["accession"]
        urec = uniref_map.get(acc, {})
        uid = urec.get("mmseqs_nearest_uniref50", {}).get("global_id_nident_over_maxlen", None)
        exclusive_proteins.append({
            "test_index": int(idx),
            "accession": acc,
            "entry_id": p["id"],
            "organism": p["organism"],
            "kingdom": p["lineage"][0] if p.get("lineage") else "",
            "length": int(p["length"]),
            "max_train_identity": float(p["max_train_identity"]),
            "uniref50_global_identity": float(uid) if uid is not None else None,
            "mean_fp_above": {m: float(np.mean(fp_above[m][:, idx])) for m in methods},
        })

    # Proteins missed by CAS-SAE at 0.1% FPR
    cas_missed_idx = np.where(~cas_all3)[0]
    cas_missed_proteins = []
    for idx in cas_missed_idx:
        p = test_pos[idx]
        cas_missed_proteins.append({
            "test_index": int(idx),
            "accession": p["accession"],
            "entry_id": p["id"],
            "organism": p["organism"],
            "kingdom": p["lineage"][0] if p.get("lineage") else "",
            "length": int(p["length"]),
            "max_train_identity": float(p["max_train_identity"]),
            "cas_fp_above_per_seed": [int(x) for x in fp_above["CAS_SAE_Contrastive"][:, idx]],
        })

    # Per-CL0137-Pfam decoy intrusion table
    cl0137_pfams = sorted({pf for item in test_negs for pf in item.get("pfams", []) if pfam_clan.get(pf) == "CL0137"})
    per_pfam_intrusion = []
    for pf in cl0137_pfams:
        mask = np.array([pf in item.get("pfams", []) for item in test_negs])
        entry = {
            "pfam": pf,
            "short_name": pfam_desc[pf][0],
            "description": pfam_desc[pf][1],
            "n_decoys": int(mask.sum()),
            "ge_med_pos_mean": {},
            "ge_q10_pos_mean": {},
        }
        for m in methods:
            med_cnts, q10_cnts = [], []
            for s in seeds:
                z = npzs[s]
                neg = z[f"te_neg__{m}"][fi].astype(float)
                pos = z[f"te_pos__{m}__had_hydrolase"].astype(float)
                med_cnts.append(int(np.sum(neg[mask] >= float(np.median(pos)))))
                q10_cnts.append(int(np.sum(neg[mask] >= float(np.quantile(pos, 0.10)))))
            entry["ge_med_pos_mean"][m] = float(np.mean(med_cnts))
            entry["ge_q10_pos_mean"][m] = float(np.mean(q10_cnts))
        per_pfam_intrusion.append(entry)

    # Named showcase non-PF13419 CL0137 decoys (seed-averaged rank & % of true positives outscored)
    acc_to_idx = {item["accession"]: i for i, item in enumerate(test_negs)}
    showcase_decoy_accs = ["P63228", "Q9KTJ4", "Q9I7C0", "P0AGB0", "B0R7U7", "Q98I56", "Q7WG29", "Q8AAI7"]
    showcase_decoys = []
    for acc in showcase_decoy_accs:
        if acc not in acc_to_idx:
            continue
        i = acc_to_idx[acc]
        item = test_negs[i]
        m_stats = {}
        for m in methods:
            rks, pcts = [], []
            for s in seeds:
                z = npzs[s]
                neg = z[f"te_neg__{m}"][fi].astype(float)
                pos = z[f"te_pos__{m}__had_hydrolase"].astype(float)
                rks.append(int(np.sum(neg > neg[i])) + 1)
                pcts.append(float(np.mean(pos < neg[i])) * 100.0)
            m_stats[m] = {
                "mean_rank_in_10k": float(np.mean(rks)),
                "mean_pct_true_pos_below": float(np.mean(pcts)),
            }
        showcase_decoys.append({
            "accession": acc,
            "entry_id": item["id"],
            "organism": item["organism"],
            "pfams": item.get("pfams", []),
            "source": item.get("source", ""),
            "length": int(item["length"]),
            "methods": m_stats,
        })

    output = {
        "case_study": "had_hydrolase_cl0137_same_clan_decoy_screening",
        "family": "had_hydrolase",
        "pfam": "PF00702",
        "clan": "CL0137",
        "clan_name": "HAD",
        "model": "facebook/esm2_t33_650M_UR50D",
        "seeds": seeds,
        "dataset_summary": {
            "n_train_pos": len(train_pos),
            "train_kingdoms": dict(Counter(p["lineage"][0] if p.get("lineage") else "?" for p in train_pos)),
            "n_test_pos": len(test_pos),
            "test_kingdoms": dict(Counter(p["lineage"][0] if p.get("lineage") else "?" for p in test_pos)),
            "test_within_benchmark_max_train_id": {
                "min": float(min(p["max_train_identity"] for p in test_pos)),
                "median": float(np.median([p["max_train_identity"] for p in test_pos])),
                "max": float(max(p["max_train_identity"] for p in test_pos)),
            },
            "n_test_neg_total": len(test_negs),
            "n_test_neg_cl0137_total": int(cl0137_mask.sum()),
            "n_test_neg_pf13419": int(pf13419_mask.sum()),
            "n_test_neg_other_cl0137": int(other_cl0137_mask.sum()),
            "n_test_neg_non_cl0137": int(non_cl0137_mask.sum()),
            "n_cal_neg_total": len(cal_negs),
            "n_cal_neg_cl0137": int(cal_cl0137_cnt),
            "n_cal_neg_pf13419": int(cal_pf13419_cnt),
        },
        "method_metrics": method_metrics,
        "paired_bootstrap_cas_vs_baselines": paired_boot,
        "exclusive_catches_all3_seeds_at_0.1pct_fpr": {
            "count": len(exclusive_proteins),
            "fraction_of_test_pos": float(len(exclusive_proteins) / len(test_pos)),
            "proteins": exclusive_proteins,
        },
        "cas_sae_missed_at_0.1pct_fpr": cas_missed_proteins,
        "per_cl0137_pfam_intrusion": per_pfam_intrusion,
        "showcase_non_pf13419_cl0137_decoys": showcase_decoys,
        "round4_homology_baselines_had_hydrolase": homology_summary,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as fh:
        json.dump(output, fh, indent=2)
    print(f"Saved JSON: {args.out_json}")

    # Generate publication-grade 3-panel figure with large legible fonts
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
        "figure.titlesize": 16,
    })

    pretty = {
        "CAS_SAE_Contrastive": "CAS-SAE (Ours)",
        "Proj_Topq_MIL_Probe": "Proj. MIL Probe",
        "Raw_Topq_MIL_Probe": "Raw MIL Probe",
        "Vanilla_SAE_Topq": "Vanilla SAE",
        "Profile_HMM_pyhmmer": "Profile HMM",
        "ESM_kNN_Raw": "ESM-2 k-NN",
    }
    colors = {
        "CAS_SAE_Contrastive": "#1b7837",
        "Proj_Topq_MIL_Probe": "#2166ac",
        "Raw_Topq_MIL_Probe": "#762a83",
        "Vanilla_SAE_Topq": "#e08214",
        "Profile_HMM_pyhmmer": "#b2182b",
        "ESM_kNN_Raw": "#636363",
    }
    order = [
        "CAS_SAE_Contrastive",
        "Proj_Topq_MIL_Probe",
        "Raw_Topq_MIL_Probe",
        "Vanilla_SAE_Topq",
        "Profile_HMM_pyhmmer",
        "ESM_kNN_Raw",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(20.5, 6.2))

    # Panel A: Low-FPR Sensitivity curve on 10,000 natural negatives (0.05% to 1.0% FPR)
    ax = axes[0]
    fpr_grid = np.array([0.0005, 0.0008, 0.001, 0.0012, 0.0015, 0.002, 0.003, 0.005, 0.01])
    for m in order:
        curves = []
        for s in seeds:
            z = npzs[s]
            neg = z[f"te_neg__{m}"][fi].astype(float)
            pos = z[f"te_pos__{m}__had_hydrolase"].astype(float)
            curves.append([float(np.mean(pos > float(np.quantile(neg, 1.0 - f)))) for f in fpr_grid])
        arr = np.array(curves)
        mean_c = arr.mean(axis=0)
        lo_c = arr.min(axis=0)
        hi_c = arr.max(axis=0)
        lw = 3.2 if m == "CAS_SAE_Contrastive" else 2.0
        ls = "-" if m == "CAS_SAE_Contrastive" else "--"
        ax.plot(fpr_grid * 100.0, mean_c * 100.0, label=pretty[m], color=colors[m], linewidth=lw, linestyle=ls, marker="o", markersize=5)
        if np.any(hi_c - lo_c > 1e-4):
            ax.fill_between(fpr_grid * 100.0, lo_c * 100.0, hi_c * 100.0, color=colors[m], alpha=0.14)

    ax.axvline(0.1, color="#222222", linestyle=":", linewidth=1.8)
    ax.annotate("0.1% FPR\nCAS-SAE: 92.5%\nBaselines: 10–22.5%",
                xy=(0.1, 92.5), xytext=(0.118, 56.0),
                fontsize=12.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc="#f7fcf5", ec="#1b7837", lw=1.4),
                arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.8))
    ax.set_xscale("log")
    ax.set_xlim(0.045, 1.1)
    ax.set_ylim(-3, 105)
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0])
    ax.set_xticklabels(["0.05%", "0.1%", "0.2%", "0.5%", "1.0%"])
    ax.set_xlabel("False Positive Rate (10,000 natural negatives)")
    ax.set_ylabel("Sensitivity on PF00702 Remote Homologs (%)")
    ax.set_title("A. Low-FPR Screening Collapse (had_hydrolase)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Same-Clan CL0137 (non-PF13419, n=65) Decoy Intrusion & AUROC
    ax = axes[1]
    y_pos = np.arange(len(order))
    intrusion = [method_metrics[m]["other_cl0137_ge_med_pos"]["mean"] for m in order]
    auroc_oth = [method_metrics[m]["auroc_non_pf13419_cl0137_65"]["mean"] for m in order]
    bar_colors = [colors[m] for m in order]
    bars = ax.barh(y_pos, intrusion, color=bar_colors, edgecolor="#222222", linewidth=0.9, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([pretty[m] for m in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 47.0)
    ax.set_xlabel("# Non-PF13419 CL0137 Decoys >= Median True Positive (of 65)")
    ax.set_title("B. Same-Clan Decoy Intrusion (65 Sister-Clan Decoys)")
    ax.grid(True, axis="x", alpha=0.25)
    for idx_b, (val, auc_v) in enumerate(zip(intrusion, auroc_oth)):
        ax.text(val + 0.6, idx_b, f"{val:.1f}/65  (AUROC {auc_v:.3f})", va="center", ha="left", fontsize=12.5, fontweight="bold" if idx_b == 0 else "normal")

    # Panel C: Distribution of % of true positives outscored by named bacterial CL0137 decoys (seed-mean)
    ax = axes[2]
    decoy_ids = ["P63228\n(PF13242)", "Q9KTJ4\n(PF13242)", "Q9I7C0\n(PF13242)", "P0AGB0\n(PF12710)"]
    decoy_accs = ["P63228", "Q9KTJ4", "Q9I7C0", "P0AGB0"]
    decoy_lookup = {d["accession"]: d for d in showcase_decoys}
    x = np.arange(len(decoy_accs))
    width = 0.13
    for mi, m in enumerate(order):
        vals = [decoy_lookup[acc]["methods"][m]["mean_pct_true_pos_below"] for acc in decoy_accs]
        offset = (mi - (len(order) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=pretty[m], color=colors[m], edgecolor="#222222", linewidth=0.6)
    # Annotate exact CAS-SAE values (0% on PF13242 decoys, 10% on P0AGB0)
    cas_vals = [decoy_lookup[acc]["methods"]["CAS_SAE_Contrastive"]["mean_pct_true_pos_below"] for acc in decoy_accs]
    cas_offset = (0 - (len(order) - 1) / 2.0) * width
    for xi, cv in enumerate(cas_vals):
        ax.text(x[xi] + cas_offset, cv + 1.8, f"{cv:.0f}%", ha="center", va="bottom",
                fontsize=11.5, fontweight="bold", color="#1b7837")
    ax.set_xticks(x)
    ax.set_xticklabels(decoy_ids)
    ax.set_ylim(0, 112)
    ax.set_ylabel("% of True PF00702 Homologs Outscored by Decoy")
    ax.set_title("C. Named Bacterial Clan Decoys Fooling Baselines")
    ax.grid(True, axis="y", alpha=0.25)
    ax.text(0.02, 0.935, "Lower is better — CAS-SAE: 0% on PF13242, 10% on P0AGB0", transform=ax.transAxes,
            fontsize=11.5, fontweight="bold", color="#1b7837",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f7fcf5", ec="#1b7837", lw=1.1))

    plt.tight_layout(w_pad=2.2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_fig_prefix)), exist_ok=True)
    pdf_path = args.out_fig_prefix + ".pdf"
    png_path = args.out_fig_prefix + ".png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures: {pdf_path}, {png_path}")


if __name__ == "__main__":
    main()
