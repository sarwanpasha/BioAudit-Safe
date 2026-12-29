#!/usr/bin/env python3
"""Generate Round 7 summary figure (fig11_round7_summary.pdf) with large fonts from verified JSONs."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, NullFormatter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "overleaf_project" / "figures" / "fig11_round7_summary.pdf")
    args = ap.parse_args()

    d1 = json.loads((args.results_dir / "vista_round7_decision_rule_650M.json").read_text())
    d2 = json.loads((args.results_dir / "vista_round7_attribution_650M.json").read_text())
    d3 = json.loads((args.results_dir / "vista_round7_interplm_separation_650M.json").read_text())

    plt.rcParams.update({
        "font.size": 13,
        "axes.titlesize": 14.5,
        "axes.labelsize": 13.5,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12,
        "legend.fontsize": 10.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.8), gridspec_kw={"width_ratios": [1.0, 1.32, 1.15]})

    # ---------------- Panel (a): Decision Rule LOFO OOF AUROC ----------------
    ax = axes[0]
    taus = ["tau_0.80", "tau_0.90", "tau_0.95"]
    tau_labels = [r"$\tau=0.80$", r"$\tau=0.90$", r"$\tau=0.95$"]
    x = np.arange(len(taus))
    w = 0.20

    ref_pool = d1["audit_ref_set_zero_test_touch_lofo"]["pooled_single_rule_lofo"]["all_checkpoints"]
    ev_pool = d1["audit_eval_set_lofo"]["pooled_single_rule_lofo"]["all_checkpoints"]

    r6_comb = [ref_pool[t]["rules"]["combined_lfd_dir"]["auroc_oof"] for t in taus]
    r7_mahal = [ref_pool[t]["rules"]["mahal_prot_snr"]["auroc_oof"] for t in taus]
    r7_reg = [ref_pool[t]["rules"]["regime_aware_geom_logreg"]["auroc_oof"] for t in taus]
    r7_eval = [ev_pool[t]["rules"]["geom_logreg_no_regime"]["auroc_oof"] for t in taus]

    b1 = ax.bar(x - 1.5*w, r6_comb, w, label="R6 Combined (Ref)", color="#8C8C8C", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x - 0.5*w, r7_eval, w, label="R7 Geom LR (Eval)", color="#4C78A8", edgecolor="black", linewidth=0.7)
    b3 = ax.bar(x + 0.5*w, r7_reg, w, label="R7 Reg-Aware LR (Ref)", color="#F58518", edgecolor="black", linewidth=0.7)
    b4 = ax.bar(x + 1.5*w, r7_mahal, w, label="R7 Mahal SNR (Ref)", color="#2CA02C", edgecolor="black", linewidth=0.7)

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.010, f"{h:.2f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(tau_labels)
    ax.set_ylim(0.50, 1.07)
    ax.set_ylabel("Pooled LOFO OOF AUROC")
    ax.set_title("(a) No-Refit Recovery Rules (1,035 Ckpts)")
    ax.grid(axis="y", alpha=0.28, linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax.text(0.03, 0.94, "120.4 ms vs. 4,355.7 ms (36x faster)", transform=ax.transAxes,
            fontsize=10.8, bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec="#BBBBBB"))

    # ---------------- Panel (b): Remote-Homolog Attribution ----------------
    ax = axes[1]
    m2 = d2["across_seeds"]["macro_exp3"]
    ordered = [
        ("CAS_SAE_TrainSup_Full", "CAS-SAE TrainSup (Sup.)", True),
        ("CAS_SAE_TriGate_1Pass", "CAS-SAE TriGate (1-Pass)", False),
        ("MaskedLM_PLL", "MaskedLM PLL (O(L)-Pass)", False),
        ("CAS_SAE_Constraint_1Pass", "CAS-SAE Constraint (1-Pass)", False),
        ("Unmasked_WT_LogOdds_1Pass", "Unmasked Log-Odds", False),
        ("HMM_Conservation", "HMM Conservation", False),
        ("CAS_SAE_Full", "CAS-SAE Full (R6)", False),
        ("Attention_Rollout", "Attention Rollout", False),
        ("Gradient_Saliency_GxI", "Gradient (GxI)", False),
        ("InterPLM_Contrastive", "InterPLM Contrastive", False),
    ]
    labels = [o[1] for o in ordered][::-1]
    means = [m2[o[0]]["auprc"]["mean"] for o in ordered][::-1]
    stds = [m2[o[0]]["auprc"]["std"] for o in ordered][::-1]
    aurocs = [m2[o[0]]["auroc"]["mean"] for o in ordered][::-1]
    is_sup = [o[2] for o in ordered][::-1]

    y = np.arange(len(labels))
    colors = []
    for k, _, sup in ordered[::-1]:
        if sup:
            colors.append("#9467BD")
        elif k == "CAS_SAE_TriGate_1Pass":
            colors.append("#2CA02C")
        elif k == "MaskedLM_PLL":
            colors.append("#D62728")
        elif k.startswith("CAS_SAE"):
            colors.append("#4C78A8")
        else:
            colors.append("#9E9E9E")

    bars = ax.barh(y, means, xerr=stds, color=colors, edgecolor="black", linewidth=0.7, capsize=3)
    for bar, sup, m, au in zip(bars, is_sup, means, aurocs):
        if sup:
            bar.set_hatch("//")
        ax.text(m + 0.018, bar.get_y() + bar.get_height()/2, f"{m:.3f} (AUC {au:.3f})",
                va="center", ha="left", fontsize=10.8, fontweight="bold" if (sup or m > 0.30) else "normal")

    ax.axhline(len(labels) - 1.5, color="#9467BD", linestyle=":", linewidth=1.6)
    ax.text(1.03, 1.35, "Below dotted line:\nUnsupervised (0 res. labels)", color="#222222",
            fontsize=10.5, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="#F5F5F5", ec="#CCCCCC"))

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.0, 1.07)
    ax.set_xlabel("Macro Residue AUPRC (3 Seeds)")
    ax.set_title("(b) Active-Site Attribution (584 Homologs)")
    ax.grid(axis="x", alpha=0.28, linestyle="--")

    # ---------------- Panel (c): CAS-SAE vs Real InterPLM across n_train ----------------
    ax = axes[2]
    ns = [3, 5, 10, 20, 40]
    series = [
        ("InterPLM_Full_CASOrthE", "InterPLM + CAS OrthE", "#F58518", "s", "--"),
        ("CAS_SAE_Full", "CAS-SAE Full", "#2CA02C", "o", "-"),
        ("InterPLM_LR_PureSAE", "InterPLM PureSAE LR", "#4C78A8", "^", "--"),
        ("CAS_SAE_PureSAE", "CAS-SAE PureSAE", "#1F77B4", "v", "-"),
        ("InterPLM_Full_RawNorm", "InterPLM RawNorm", "#D62728", "D", ":"),
        ("InterPLM_Contrastive", "InterPLM Contrastive", "#8C564B", "x", ":"),
    ]
    for key, lbl, col, mk, ls in series:
        ys = [d3["results_by_n_train_pos"][str(n)]["partA_attribution"]["all_annotated"]["across_seeds_macro"][key]["auprc"]["mean"] for n in ns]
        es = [d3["results_by_n_train_pos"][str(n)]["partA_attribution"]["all_annotated"]["across_seeds_macro"][key]["auprc"]["sd"] for n in ns]
        ax.errorbar(ns, ys, yerr=es, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.3, markersize=7.5, capsize=3)

    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_ylim(0.05, 0.205)
    ax.set_xlabel(r"Training Positives per Family ($n_{\mathrm{train}}$)")
    ax.set_ylabel("Macro Residue AUPRC (3 Seeds)")
    ax.set_title("(c) Readout Transfer vs. Real InterPLM")
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.legend(loc="center", bbox_to_anchor=(0.52, 0.385), ncol=2, frameon=True, framealpha=0.95, fontsize=9.5, columnspacing=0.9, handlelength=2.0)

    fig.tight_layout(w_pad=2.0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
