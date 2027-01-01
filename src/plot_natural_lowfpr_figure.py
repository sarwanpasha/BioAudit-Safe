#!/usr/bin/env python3
"""Regenerate the low-FPR screening figure (fig8_lowfpr_screening.pdf).

Panel (a): deployable low-FPR screening on the 10,000-protein all-natural hard-negative pool
(3-seed means +/- std over seeds 42-44), loaded from results/natural_lowfpr_leakage_merged_650M.json.
Panel (b): basis necessity across harder and same-Pfam-clan near-miss regimes (unchanged data).

The figure is drawn at its printed width (ICML text width, 6.75 in) so that the font sizes below
are the sizes that appear on the page.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load(fn):
    with open(RES / fn) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(ROOT / "overleaf_project" / "figures"))
    args = ap.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    merged = load("natural_lowfpr_leakage_merged_650M.json")
    acc = merged["experiment_1_natural_lowfpr"]["roc_by_pool"]["natural_10000"]["across_seeds"]

    methods_lf = [
        ("CAS_SAE_Contrastive", "CAS-SAE\n(ours)"),
        ("Raw_Topq_MIL_Probe", "Raw\nMIL"),
        ("Vanilla_SAE_Topq", "Vanilla\nSAE"),
        ("Proj_Topq_MIL_Probe", "Proj\nMIL"),
        ("Profile_HMM_pyhmmer", "Prof.\nHMM"),
        ("ESM_kNN_Raw", "ESM\nk-NN"),
    ]
    series = [
        ("macro", "sens_at_fpr_0.001", "Macro Sens.@0.1% FPR", "#4c78a8"),
        ("macro", "sens_at_fpr_0.0001", "Macro Sens.@0.01% FPR", "#f58518"),
        ("worst_family", "sens_at_fpr_0.001", "Worst-family Sens.@0.1% FPR", "#54a24b"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.95), gridspec_kw={"width_ratios": [1.0, 1.0]})
    x = np.arange(len(methods_lf))
    w = 0.27
    for j, (agg, mn, lbl, col) in enumerate(series):
        means = [acc[m][agg][mn]["mean"] for m, _ in methods_lf]
        stds = [acc[m][agg][mn]["std"] for m, _ in methods_lf]
        ax1.bar(x + (j - 1) * w, means, w, yerr=stds, capsize=2.0, color=col,
                edgecolor="black", lw=0.6, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["CAS-SAE (ours)", "Raw MIL", "Vanilla SAE", "Proj MIL", "Profile HMM", "ESM k-NN"], fontsize=9.0, rotation=30, ha="right", rotation_mode="anchor")
    ax1.set_ylim(0, 1.32)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("Sensitivity (3-seed mean)")
    ax1.set_title("(a) Natural 10,000-Negative Low-FPR", pad=6)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=1, frameon=True, framealpha=0.95,
               fontsize=8.8, columnspacing=1.0, handlelength=1.4, handletextpad=0.5)
    ax1.grid(axis="y", alpha=0.25)

    dh5 = load("vista_round5_harder_n40_650M.json")
    dn5 = load("vista_round5_nearmiss_n40_650M.json")
    regimes_plot = [
        ("Hard-\nMatched", dh5["multiseed_macro"]["hard_matched"]),
        ("ID<=20%", dh5["multiseed_macro"]["id_cap_020"]),
        ("Same-Clan\nNear-Miss", dn5["multiseed_macro"]["adv_near_miss_clan_only"]),
        ("UR50<90%\n+Near-Miss", dn5["multiseed_macro"]["combined_low_leakage_near_miss"]),
        ("ID<=20%\n+Near-Miss", dn5["multiseed_macro"]["combined_id020_near_miss"]),
    ]
    nec_methods = [
        ("CAS_SAE_Contrastive", "CAS-SAE (ours)", "#1f77b4", "o", "-"),
        ("Vanilla_SAE_Contrastive", "Vanilla SAE", "#2ca02c", "s", "--"),
        ("Random_Dict_Proj_Topq", "Random Dict + Proj", "#ff7f0e", "^", "-."),
        ("Contrastive_on_PCA", "Contrastive PCA", "#9467bd", "D", ":"),
        ("Contrastive_on_Raw", "Contrastive Raw", "#d62728", "v", ":"),
    ]
    xr = np.arange(len(regimes_plot))
    for mk, lbl, col, mkr, ls in nec_methods:
        ys = [reg[mk]["auroc_mean"] for _, reg in regimes_plot]
        es = [reg[mk]["auroc_sd"] for _, reg in regimes_plot]
        ax2.errorbar(xr, ys, yerr=es, marker=mkr, ls=ls, lw=2.0, ms=5.5, color=col, capsize=2.2, label=lbl)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(["Hard-Matched", "ID<=20%", "Same-Clan Near-Miss", "UR50<90% + Near-Miss", "ID<=20% + Near-Miss"],
                        fontsize=8.6, rotation=30, ha="right", rotation_mode="anchor")

    ax2.set_ylim(0.68, 1.03)
    ax2.set_ylabel("Macro AUROC (3-seed)")
    ax2.set_title("(b) Basis Necessity", pad=6)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.6)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout(w_pad=1.4)
    out = Path(args.out_dir) / "fig8_lowfpr_screening.pdf"
    fig.savefig(out)  # no tight bbox: keep the printed width equal to the design width
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
