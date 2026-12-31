#!/usr/bin/env python3
"""Regenerate Figs 1, 2, 9, and 10 (fig8, fig7, fig9, fig10) with ICML-proportioned
layouts and large, clearly legible fonts at printed size.
All numbers are loaded directly from verified JSON files in /workspace/bioaudit-safe/results/.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_RES = Path("/workspace/bioaudit-safe/results")


def load(fn: str):
    with open(BASE_RES / fn) as f:
        return json.load(f)


def set_style(base=10.5, title=11.8, label=10.8, tick=9.8, legend=9.4):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": base,
        "axes.titlesize": title,
        "axes.titleweight": "bold",
        "axes.labelsize": label,
        "axes.labelweight": "bold",
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "legend.fontsize": legend,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_fig8(out_dir: Path):
    """Fig 1 in paper: Low-FPR Biosecurity Screening + Basis Necessity (printed at ~0.98 textwidth)."""
    set_style(base=10.2, title=11.6, label=10.6, tick=9.6, legend=9.0)
    dlf = load("vista_round4_lowfpr_safety_650M.json")["part3_low_fpr_safety"]
    seeds = list(dlf["per_seed"].keys())

    methods_lf = [
        ("CAS_SAE_Contrastive", "CAS-SAE\n(ours)"),
        ("Raw_Topq_MIL_Probe", "Raw MIL\nProbe"),
        ("Vanilla_SAE_Topq", "Vanilla\nSAE"),
        ("Proj_Topq_MIL_Probe", "Proj MIL\nProbe"),
        ("Profile_HMM_pyhmmer", "Profile\nHMM"),
        ("ESM_kNN_Raw", "ESM\nk-NN"),
    ]

    nat_m, nat_s, enl_m, enl_s = [], [], [], []
    for mk, _ in methods_lf:
        na = [dlf["per_seed"][s]["natural_600"]["methods"][mk]["macro"]["sens_at_fpr_0.001"] for s in seeds]
        en = [dlf["per_seed"][s]["enlarged"]["methods"][mk]["macro"]["sens_at_fpr_0.0001"] for s in seeds]
        nat_m.append(np.mean(na)); nat_s.append(np.std(na))
        enl_m.append(np.mean(en)); enl_s.append(np.std(en))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.35), gridspec_kw={"width_ratios": [1.08, 1.05]})

    x = np.arange(len(methods_lf))
    w = 0.39
    b1 = ax1.bar(x - w/2, nat_m, w, yerr=nat_s, capsize=2.5, color="#4c78a8", edgecolor="black", lw=0.7,
                 label="Natural 600 (0.1% FPR)")
    b2 = ax1.bar(x + w/2, enl_m, w, yerr=enl_s, capsize=2.5, color="#f58518", edgecolor="black", lw=0.7,
                 label="Enlarged 10k (0.01% FPR)")

    for bar, err in zip(b1, nat_s):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + err + 0.012, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", rotation=90)
    for bar, err in zip(b2, enl_s):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + err + 0.012, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods_lf], fontsize=8.4)
    ax1.set_ylim(0.55, 1.24)
    ax1.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_ylabel("Macro Sensitivity (3-seed)")
    ax1.set_title("(a) Low-FPR Screening (ESM-2 650M)", pad=8)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.8)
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
        ax2.errorbar(xr, ys, yerr=es, marker=mkr, ls=ls, lw=2.2, ms=6.2, color=col, capsize=2.5, label=lbl)

    ax2.set_xticks(xr)
    ax2.set_xticklabels([r[0] for r in regimes_plot], fontsize=8.8)
    ax2.set_ylim(0.68, 1.03)
    ax2.set_ylabel("Macro AUROC (3-seed)")
    ax2.set_title("(b) Basis Necessity (Harder & Near-Miss)", pad=8)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.8)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout(w_pad=1.6)
    out = out_dir / "fig8_lowfpr_screening.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig7(out_dir: Path):
    """Fig 2 in paper: Bounded 3-seed removal-utility frontier (printed at ~0.94 textwidth)."""
    set_style(base=10.5, title=11.8, label=10.8, tick=10.0, legend=9.8)
    diag = load("vista_round6_diagnostic_theory_650M.json")
    nl = diag["part1_bounded_retention_and_controls"]["nonlinear_lora_per_seed"]
    seeds = ["42", "43", "44"]
    steps = [0, 15, 30, 60, 100]
    series_cfg = [
        ("refit_full_auroc", "Refit full probe AUROC", "#0072B2", "o", "-", 2.4),
        ("recovery_10shot_auroc", "10-shot recovery AUROC", "#E69F00", "^", "-", 2.2),
        ("rho_LFD", r"Empirical $\rho_{\mathrm{LFD}}$ retention", "#009E73", "s", "--", 2.2),
        ("rho_dir_cos", r"Bounded $\tilde{\rho}_{\mathrm{dir}}^{\mathrm{cos}} \in [0,1]$", "#CC79A7", "D", "-.", 2.2),
    ]
    titles = {"rmu": "(a) RMU LoRA (3 seeds)", "adaptive": "(b) Adaptive LoRA (3 seeds)"}

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.75), sharey=True)
    handles, labels = None, None
    for ax, mode in zip(axes, ["rmu", "adaptive"]):
        for key, label, color, marker, ls, lw in series_cfg:
            means = [np.mean([nl[s][mode][str(st)][key]["mean"] for s in seeds]) for st in steps]
            sds = [np.std([nl[s][mode][str(st)][key]["mean"] for s in seeds]) for st in steps]
            ax.errorbar(steps, means, yerr=sds, label=label, color=color, marker=marker,
                        linestyle=ls, linewidth=lw, markersize=6.0, capsize=2.5)
        ax.axhline(0.5, color="#888888", ls=":", lw=1.2)
        ax.set_title(titles[mode], pad=6)
        ax.set_xlabel("Unlearning steps")
        ax.set_xticks(steps)
        ax.grid(axis="y", alpha=0.25, ls="--", lw=0.7)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
    axes[0].set_ylabel("AUROC / retention")
    axes[0].set_ylim(-0.04, 1.08)
    axes[0].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True,
               fontsize=9.8, bbox_to_anchor=(0.5, -0.04), columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=1.4)
    out = out_dir / "fig7_removal_utility_frontier.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig9(out_dir: Path):
    """Fig 9 in paper (App I): Homology/Structure + Attribution Suite stacked 2x1."""
    set_style(base=10.5, title=11.6, label=10.6, tick=9.8, legend=9.6)
    dhom = load("vista_round4_homology_baselines_650M.json")
    dattr = load("vista_round4_attribution_baselines_650M.json")
    atom = load("vista_round6_atom_mechanistic_650M.json")
    p4 = atom["part4_interplm_and_hybrid_attribution"]["across_seeds_macro"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.2), gridspec_kw={"height_ratios": [1.0, 1.15]})

    hm = dhom["results"]["hard_matched"]["macro"]
    cas_hm = dhom["round3_reference"]["hard_matched"]["CAS_SAE_Contrastive"]
    hom_rows = [
        ("CAS-SAE (ours)", cas_hm["auroc"], cas_hm["sens_at_1pct_fpr"]),
        ("Foldseek (AFDB)", hm["Foldseek_best_train"]["auroc"], hm["Foldseek_best_train"]["sens_at_1pct_fpr"]),
        ("HHalign (prob)", hm["HHalign_best_train_prob"]["auroc"], hm["HHalign_best_train_prob"]["sens_at_1pct_fpr"]),
        ("PSI-BLAST (iter)", hm["PSIBLAST_iter"]["auroc"], hm["PSIBLAST_iter"]["sens_at_1pct_fpr"]),
        ("MMseqs2 (iter)", hm["MMseqs2_iter"]["auroc"], hm["MMseqs2_iter"]["sens_at_1pct_fpr"]),
        ("Profile HMM", hm["Profile_HMM_pyhmmer"]["auroc"], hm["Profile_HMM_pyhmmer"]["sens_at_1pct_fpr"]),
        ("HHsearch (fam)", hm["HHsearch_familyHMM"]["auroc"], hm["HHsearch_familyHMM"]["sens_at_1pct_fpr"]),
        ("jackhmmer (iter)", hm["Jackhmmer_iter"]["auroc"], hm["Jackhmmer_iter"]["sens_at_1pct_fpr"]),
    ]
    y = np.arange(len(hom_rows))
    h_bar = 0.38
    ax1.barh(y - h_bar/2, [r[1] for r in hom_rows], h_bar, color="#4c78a8", edgecolor="black", lw=0.6, label="Macro AUROC")
    ax1.barh(y + h_bar/2, [r[2] for r in hom_rows], h_bar, color="#f58518", edgecolor="black", lw=0.6, label="Sens@1% FPR")
    for i, r in enumerate(hom_rows):
        ax1.text(r[1] + 0.008, i - h_bar/2, f"{r[1]:.4f}", va="center", fontsize=8.8, fontweight="bold")
        ax1.text(r[2] + 0.008, i + h_bar/2, f"{r[2]:.4f}", va="center", fontsize=8.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in hom_rows])
    ax1.invert_yaxis()
    ax1.set_xlim(0.35, 1.13)
    ax1.set_xlabel("Score (Hard-Matched 15-Family Split)")
    ax1.set_title("(a) Homology & Structural Baselines vs. CAS-SAE", pad=26)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, frameon=True, fontsize=9.6)
    ax1.grid(axis="x", alpha=0.25)

    am = dattr["across_seeds"]["macro_exp3"]
    attr_rows = [
        ("MaskedLM PLL (O(L))", am["MaskedLM_PLL"]["auroc"]["mean"], am["MaskedLM_PLL"]["auroc"]["std"], "#7f7f7f"),
        ("CAS-SAE Full (1-pass)", am["CAS_SAE_Full"]["auroc"]["mean"], am["CAS_SAE_Full"]["auroc"]["std"], "#1f77b4"),
        ("InterPLM Full (matched)", p4["InterPLM_Full_Matched"]["auroc"]["mean"], p4["InterPLM_Full_Matched"]["auroc"]["sd"], "#17becf"),
        ("Attn MeanReceived", am["Attention_MeanReceived"]["auroc"]["mean"], am["Attention_MeanReceived"]["auroc"]["std"], "#2ca02c"),
        ("InterPLM LR (pure SAE)", p4["InterPLM_LR_PureSAE"]["auroc"]["mean"], p4["InterPLM_LR_PureSAE"]["auroc"]["sd"], "#9edae5"),
        ("HMM Conservation", am["HMM_Conservation"]["auroc"]["mean"], am["HMM_Conservation"]["auroc"]["std"], "#ff7f0e"),
        ("Attention Rollout", am["Attention_Rollout"]["auroc"]["mean"], am["Attention_Rollout"]["auroc"]["std"], "#9467bd"),
        ("Gradient (GxI)", am["Gradient_Saliency_GxI"]["auroc"]["mean"], am["Gradient_Saliency_GxI"]["auroc"]["std"], "#8c564b"),
        ("Occlusion Masking", am["Occlusion_Masking"]["auroc"]["mean"], am["Occlusion_Masking"]["auroc"]["std"], "#e377c2"),
        ("InterPLM Orig (unmatched)", am["InterPLM_Contrastive"]["auroc"]["mean"], am["InterPLM_Contrastive"]["auroc"]["std"], "#d62728"),
    ]
    ya = np.arange(len(attr_rows))
    ax2.barh(ya, [r[1] for r in attr_rows], xerr=[r[2] for r in attr_rows], height=0.66,
             color=[r[3] for r in attr_rows], edgecolor="black", lw=0.6, capsize=2.5)
    for i, r in enumerate(attr_rows):
        ax2.text(r[1] + r[2] + 0.008, i, f"{r[1]:.4f}", va="center", fontsize=9.0, fontweight="bold")
    ax2.set_yticks(ya)
    ax2.set_yticklabels([r[0] for r in attr_rows])
    ax2.invert_yaxis()
    ax2.set_xlim(0.45, 0.94)
    ax2.set_xlabel("Macro Residue AUROC (584 proteins, 3 seeds)")
    ax2.set_title("(b) Zero-Label Attribution (incl. Matched InterPLM)", pad=8)
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout(h_pad=2.0)
    out = out_dir / "fig9_homology_and_attribution.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig10(out_dir: Path):
    """Fig 10 in paper (App J): Causal Atom Ablation & Calibrated Zero-Refit Diagnostic stacked 2x1."""
    set_style(base=10.5, title=11.6, label=10.6, tick=9.8, legend=9.5)
    diag = load("vista_round6_diagnostic_theory_650M.json")
    atom = load("vista_round6_atom_mechanistic_650M.json")
    p2_atom = atom["part2_causal_ablation_and_steering"]["across_seeds_macro"]
    p2_diag = diag["part2_calibrated_decision_rules"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.4))

    conds = ["Target $S_f$\nAblation", "Random\nMatched", "Non-Target\nFamily", "Target $S_f$\nSteering (+)"]
    lin_vals = [
        p2_atom["lin_logit_drop_target"]["mean"],
        p2_atom["lin_logit_drop_random"]["mean"],
        p2_atom["lin_logit_drop_nontarget"]["mean"],
        p2_atom["lin_logit_gain_steer"]["mean"],
    ]
    lin_sds = [
        p2_atom["lin_logit_drop_target"]["sd"],
        p2_atom["lin_logit_drop_random"]["sd"],
        p2_atom["lin_logit_drop_nontarget"]["sd"],
        p2_atom["lin_logit_gain_steer"]["sd"],
    ]
    mil_vals = [
        p2_atom["mil_logit_drop_target"]["mean"],
        p2_atom["mil_logit_drop_random"]["mean"],
        p2_atom["mil_logit_drop_nontarget"]["mean"],
        p2_atom["mil_logit_gain_steer"]["mean"],
    ]
    mil_sds = [
        p2_atom["mil_logit_drop_target"]["sd"],
        p2_atom["mil_logit_drop_random"]["sd"],
        p2_atom["mil_logit_drop_nontarget"]["sd"],
        p2_atom["mil_logit_gain_steer"]["sd"],
    ]
    xc = np.arange(len(conds))
    w = 0.35
    b1 = ax1.bar(xc - w/2, lin_vals, w, yerr=lin_sds, capsize=3, color="#4c78a8", edgecolor="black", lw=0.7,
                 label="Raw Linear Probe |Δlogit|")
    b2 = ax1.bar(xc + w/2, mil_vals, w, yerr=mil_sds, capsize=3, color="#f58518", edgecolor="black", lw=0.7,
                 label="Raw Top-q MIL Probe |Δlogit|")
    for bars, sds in [(b1, lin_sds), (b2, mil_sds)]:
        for bar, err in zip(bars, sds):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + err + 0.12, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(conds)
    ax1.set_ylim(0, 6.4)
    ax1.set_ylabel("Raw-ESM-2 Probe |Δlogit|")
    ax1.set_title("(a) Layer-24 Forward-Pass Atom Intervention (15 Families)", pad=8)
    ax1.legend(loc="upper center", frameon=True, fontsize=9.5)
    ax1.grid(axis="y", alpha=0.25)

    splits = [("All Checkpoints\n(N=1,035)", "all_checkpoints"),
              ("Linear Erasure\n(N=855)", "linear_erasure_only"),
              ("Nonlinear LoRA\n(N=180)", "nonlinear_lora_only")]
    rules = [
        ("rho_LFD", r"$\rho_{\mathrm{LFD}}$", "#009E73"),
        ("rho_dir_cos", r"$\tilde{\rho}_{\mathrm{dir}}^{\mathrm{cos}}$", "#CC79A7"),
        ("rho_dir_snr", r"$\tilde{\rho}_{\mathrm{SNR}}$", "#E69F00"),
        ("combined_lfd_dir", "Combined", "#0072B2"),
    ]
    xs = np.arange(len(splits))
    rw = 0.19
    for j, (rk, rlbl, rcol) in enumerate(rules):
        vals = [p2_diag[sk]["tau_0.90"]["rules"][rk]["auroc_oof"] for _, sk in splits]
        bars = ax2.bar(xs + (j - 1.5) * rw, vals, rw, color=rcol, edgecolor="black", lw=0.7, label=rlbl)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax2.axhline(0.5, color="#666666", ls="--", lw=1.2, label="Chance (0.50)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([s[0] for s in splits])
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("LOFO OOF AUROC (τ = 0.90)")
    ax2.set_title("(b) Zero-Refit Diagnostic Recovery Prediction (3 Seeds)", pad=8)
    ax2.legend(loc="upper left", ncol=3, frameon=True, fontsize=9.2)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout(h_pad=1.8)
    out = out_dir / "fig10_round6_mech_diag.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/bioaudit-safe/overleaf_polish/figures"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    make_fig8(args.out_dir)
    make_fig7(args.out_dir)
    make_fig9(args.out_dir)
    make_fig10(args.out_dir)


if __name__ == "__main__":
    main()
