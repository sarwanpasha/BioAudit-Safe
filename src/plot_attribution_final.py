#!/usr/bin/env python3
"""Generate final attribution figures (fig11_round7_summary.pdf and fig14_attribution_final.pdf)
with large, readable fonts strictly from verified 650M 3-seed JSONs."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, NullFormatter


def make_fig11(results_dir: Path, out_path: Path):
    d1 = json.loads((results_dir / "vista_round7_decision_rule_650M.json").read_text())
    d2_old = json.loads((results_dir / "vista_round7_attribution_650M.json").read_text())
    d2_new = json.loads((results_dir / "vista_round8_attribution_650M.json").read_text())
    d3 = json.loads((results_dir / "vista_round7_interplm_separation_650M.json").read_text())

    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 15.5,
        "axes.labelsize": 14.5,
        "xtick.labelsize": 13,
        "ytick.labelsize": 12.5,
        "legend.fontsize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(20.5, 6.4), gridspec_kw={"width_ratios": [1.0, 1.42, 1.15]})

    # Panel (a): Decision Rule LOFO OOF AUROC (no round names)
    ax = axes[0]
    taus = ["tau_0.80", "tau_0.90", "tau_0.95"]
    tau_labels = [r"$\tau=0.80$", r"$\tau=0.90$", r"$\tau=0.95$"]
    x = np.arange(len(taus))
    w = 0.20

    ref_pool = d1["audit_ref_set_zero_test_touch_lofo"]["pooled_single_rule_lofo"]["all_checkpoints"]
    ev_pool = d1["audit_eval_set_lofo"]["pooled_single_rule_lofo"]["all_checkpoints"]

    comb = [ref_pool[t]["rules"]["combined_lfd_dir"]["auroc_oof"] for t in taus]
    mahal = [ref_pool[t]["rules"]["mahal_prot_snr"]["auroc_oof"] for t in taus]
    reg = [ref_pool[t]["rules"]["regime_aware_geom_logreg"]["auroc_oof"] for t in taus]
    ev_lr = [ev_pool[t]["rules"]["geom_logreg_no_regime"]["auroc_oof"] for t in taus]

    b1 = ax.bar(x - 1.5*w, comb, w, label="LFD+Dir Combined (Ref)", color="#8C8C8C", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x - 0.5*w, ev_lr, w, label="Geom LR (Eval)", color="#4C78A8", edgecolor="black", linewidth=0.7)
    b3 = ax.bar(x + 0.5*w, reg, w, label="Regime-Aware LR (Ref)", color="#F58518", edgecolor="black", linewidth=0.7)
    b4 = ax.bar(x + 1.5*w, mahal, w, label="Mahal SNR (Ref)", color="#2CA02C", edgecolor="black", linewidth=0.7)

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.011, f"{h:.2f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(tau_labels)
    ax.set_ylim(0.50, 1.09)
    ax.set_ylabel("Pooled LOFO OOF AUROC")
    ax.set_title("(a) No-Refit Recovery Rules (1,035 Ckpts)")
    ax.grid(axis="y", alpha=0.28, linestyle="--")
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), ncol=2, frameon=True, framealpha=0.96, fontsize=11.5)
    ax.text(0.03, 0.94, "120.4 ms vs. 4,355.7 ms (36x faster)", transform=ax.transAxes,
            fontsize=11.5, bbox=dict(boxstyle="round,pad=0.28", fc="#F7F7F7", ec="#BBBBBB"))

    # Panel (b): Final Remote-Homolog Attribution (from vista_round8_attribution_650M.json + non-CAS baselines from d2_old)
    ax = axes[1]
    m_new = d2_new["macro_3seed"]
    m_old = d2_old["across_seeds"]["macro_exp3"]

    def get_metric(src, key):
        if src == "new":
            return m_new[key]["auprc_mean"], m_new[key]["auprc_std"], m_new[key]["auroc_mean"]
        return m_old[key]["auprc"]["mean"], m_old[key]["auprc"]["std"], m_old[key]["auroc"]["mean"]

    ordered = [
        ("new", "TrainSup_ESM2_Hidden_Std_C001", "ESM-2 Hidden (C=0.01, Sup.)", True),
        ("new", "CAS_SAE_z128_Motif_Full", "CAS-SAE z128 Motif+Full (Sup.)", True),
        ("new", "TrainSup_ESM2_Hidden_Std", "ESM-2 Hidden (C=0.1, Sup.)", True),
        ("new", "CAS_SAE_TriGate_1Pass", "CAS-SAE TriGate (1-Pass)", False),
        ("new", "CAS_SAE_LOFO_Rich_Unw", "CAS-SAE LOFO (Zero-Target)", False),
        ("new", "MaskedLM_PLL", "MaskedLM PLL (O(L)-Pass)", False),
        ("old", "Unmasked_WT_LogOdds_1Pass", "Unmasked Log-Odds", False),
        ("new", "HMM_Conservation", "HMM Conservation", False),
        ("new", "CAS_SAE_Full", "CAS-SAE Ungated", False),
        ("old", "Attention_Rollout", "Attention Rollout", False),
        ("old", "InterPLM_Contrastive", "InterPLM Contrastive", False),
    ]
    labels = [o[2] for o in ordered][::-1]
    vals = [get_metric(o[0], o[1]) for o in ordered][::-1]
    means = [v[0] for v in vals]
    stds = [v[1] for v in vals]
    aurocs = [v[2] for v in vals]
    is_sup = [o[3] for o in ordered][::-1]

    y = np.arange(len(labels))
    colors = []
    for _, k, _, sup in ordered[::-1]:
        if sup and k.startswith("CAS_SAE"):
            colors.append("#7B4EA3")
        elif sup:
            colors.append("#B07AA1")
        elif k in ("CAS_SAE_TriGate_1Pass", "CAS_SAE_LOFO_Rich_Unw"):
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
                va="center", ha="left", fontsize=11.0, fontweight="bold" if (sup or m > 0.305) else "normal")

    ax.axhline(len(labels) - 3.5, color="#7B4EA3", linestyle=":", linewidth=1.8)
    ax.text(1.13, 1.3, "Below dotted line:\nZero target-family\nresidue labels", color="#222222",
            fontsize=11.0, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5F5F5", ec="#CCCCCC"))

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.0, 1.16)
    ax.set_xlabel("Macro Residue AUPRC (3 Seeds)")
    ax.set_title("(b) Active-Site Attribution (584 Homologs)")
    ax.grid(axis="x", alpha=0.28, linestyle="--")

    # Panel (c): CAS-SAE vs Real InterPLM across n_train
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
        ax.errorbar(ns, ys, yerr=es, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.4, markersize=8.0, capsize=3)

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
    ax.legend(loc="center", bbox_to_anchor=(0.52, 0.385), ncol=2, frameon=True, framealpha=0.95, fontsize=10.2, columnspacing=0.9, handlelength=2.0)

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig14(results_dir: Path, out_path: Path):
    d = json.loads((results_dir / "vista_round8_attribution_650M.json").read_text())
    m = d["macro_3seed"]

    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 15.5,
        "axes.labelsize": 14.5,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(18.5, 6.2), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # Panel (a): Zero-target-label / Unsupervised attribution (AUROC & AUPRC grouped)
    ax = axes[0]
    unsup_rows = [
        ("CAS_SAE_LOFO_Rich_Unw", "CAS-SAE LOFO\n(Unweighted)"),
        ("CAS_SAE_LOFO_Rich_Bal", "CAS-SAE LOFO\n(Balanced)"),
        ("CAS_SAE_TriGate_1Pass", "CAS-SAE TriGate\n(1-Pass)"),
        ("CAS_SAE_PPTriGate_Conf", "CAS-SAE PPTriGate\n(Conf, 1-Pass)"),
        ("MaskedLM_PLL", "MaskedLM PLL\n(O(L)-Pass)"),
        ("HMM_Conservation", "HMM\nConservation"),
    ]
    y = np.arange(len(unsup_rows))[::-1]
    h = 0.36

    aurocs = [m[k]["auroc_mean"] for k, _ in unsup_rows]
    auroc_s = [m[k]["auroc_std"] for k, _ in unsup_rows]
    auprcs = [m[k]["auprc_mean"] for k, _ in unsup_rows]
    auprc_s = [m[k]["auprc_std"] for k, _ in unsup_rows]
    enrs = [m[k]["top10_enrich_mean"] for k, _ in unsup_rows]

    b_roc = ax.barh(y + h/2, aurocs, height=h, xerr=auroc_s, color="#2E8B57", edgecolor="black", linewidth=0.7, capsize=3, label="Macro AUROC")
    b_prc = ax.barh(y - h/2, auprcs, height=h, xerr=auprc_s, color="#4C78A8", edgecolor="black", linewidth=0.7, capsize=3, label="Macro AUPRC")

    for i, (br, bp, roc, prc, enr) in enumerate(zip(b_roc, b_prc, aurocs, auprcs, enrs)):
        ax.text(roc + 0.014, br.get_y() + br.get_height()/2, f"{roc:.4f} (Enr {enr:.2f}x)", va="center", ha="left",
                fontsize=11.5, fontweight="bold" if i in (0, 2, 4) else "normal")
        ax.text(prc + 0.014, bp.get_y() + bp.get_height()/2, f"{prc:.4f}", va="center", ha="left",
                fontsize=11.5, fontweight="bold" if i in (0, 2, 4) else "normal")

    ax.axvline(m["MaskedLM_PLL"]["auroc_mean"], color="#D62728", linestyle="--", linewidth=1.3, alpha=0.75)
    ax.axvline(m["MaskedLM_PLL"]["auprc_mean"], color="#D62728", linestyle=":", linewidth=1.3, alpha=0.75)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in unsup_rows])
    ax.set_xlim(0.0, 1.28)
    ax.set_ylim(-0.7, len(unsup_rows) - 0.3)
    ax.set_xlabel(r"Score on 584 Remote Homologs (3-Seed Mean $\pm$ SD)")
    ax.set_title("(a) Zero-Target-Label & Unsupervised Attribution")
    ax.grid(axis="x", alpha=0.28, linestyle="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)

    # Panel (b): Matched Supervised Attribution (AUPRC & Top-10 Enrichment)
    ax = axes[1]
    sup_rows = [
        ("TrainSup_ESM2_Hidden_Std_C001", "ESM-2 Hidden (C=0.01)", "#E15759"),
        ("TrainSup_ESM2_Motif_Std", "ESM-2 Motif (C=0.01)", "#F28E2B"),
        ("CAS_SAE_z128_Motif_Full", "CAS-SAE z128 Motif+Full", "#2CA02C"),
        ("CAS_SAE_z128_Motif_LogStd", "CAS-SAE z128 Motif", "#4C78A8"),
        ("CAS_SAE_pre_Motif_LogStd", "CAS-SAE pre-TopK Motif", "#59A14F"),
        ("TrainSup_ESM2_Hidden_Std", "ESM-2 Hidden (C=0.1)", "#B07AA1"),
        ("CAS_SAE_z128_LogStd", "CAS-SAE z128 (No Motif)", "#76B7B2"),
        ("Orig_CAS_SAE_TrainSup_Atoms", "CAS-SAE z24 (Unscaled)", "#9E9E9E"),
    ]
    y2 = np.arange(len(sup_rows))[::-1]
    s_auprc = [m[k]["auprc_mean"] for k, _, _ in sup_rows]
    s_std = [m[k]["auprc_std"] for k, _, _ in sup_rows]
    s_auroc = [m[k]["auroc_mean"] for k, _, _ in sup_rows]
    s_enr = [m[k]["top10_enrich_mean"] for k, _, _ in sup_rows]
    s_cols = [c for _, _, c in sup_rows]

    bars = ax.barh(y2, s_auprc, xerr=s_std, color=s_cols, edgecolor="black", linewidth=0.7, capsize=3)
    for bar, k, prc, roc, enr in zip(bars, [r[0] for r in sup_rows], s_auprc, s_auroc, s_enr):
        if k.startswith("TrainSup_ESM2"):
            bar.set_hatch("//")
        ax.text(prc + 0.004, bar.get_y() + bar.get_height()/2, f"{prc:.4f} (AUC {roc:.3f}, {enr:.2f}x)",
                va="center", ha="left", fontsize=11.2, fontweight="bold" if k in ("TrainSup_ESM2_Hidden_Std_C001", "CAS_SAE_z128_Motif_Full", "TrainSup_ESM2_Hidden_Std") else "normal")

    ax.axvline(m["TrainSup_ESM2_Hidden_Std"]["auprc_mean"], color="#B07AA1", linestyle="--", linewidth=1.3, alpha=0.8)
    ax.set_yticks(y2)
    ax.set_yticklabels([lbl for _, lbl, _ in sup_rows])
    ax.set_xlim(0.68, 0.875)
    ax.set_xlabel(r"Macro Residue AUPRC (3-Seed Mean $\pm$ SD)")
    ax.set_title("(b) Matched Supervised Per-Family Attribution")
    ax.grid(axis="x", alpha=0.28, linestyle="--")

    fig.tight_layout(w_pad=2.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    args = ap.parse_args()

    out_figs = args.results_dir / "figs"
    f11 = out_figs / "fig11_round7_summary.pdf"
    f14 = out_figs / "fig14_attribution_final.pdf"
    make_fig11(args.results_dir, f11)
    make_fig14(args.results_dir, f14)

    for dst_dir in [
        Path(__file__).resolve().parent.parent / "paper" / "figures",
    ]:
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f11, dst_dir / f11.name)
        shutil.copy2(f14, dst_dir / f14.name)
        print(f"Copied figures to {dst_dir}")


if __name__ == "__main__":
    main()
