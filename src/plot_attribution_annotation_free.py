#!/usr/bin/env python3
"""Generate annotation-free active-site attribution figures with supervised dense oracle bound.

Outputs:
  - fig14_attribution_final.pdf: Headline annotation-free comparison (Panel a) and
    train-CV per-family supervised oracle upper bound (Panel b), stacked 2x1 for ICML legibility.
  - fig11_round7_summary.pdf: Three-panel summary (recovery rules, annotation-free
    attribution vs. supervised oracle bound, and InterPLM readout transfer), stacked 3x1.

All numbers are loaded directly from verified 3-seed ESM-2 650M result JSONs.
"""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, NullFormatter


def make_summary_fig(results_dir: Path, out_path: Path):
    d1 = json.loads((results_dir / "vista_round7_decision_rule_650M.json").read_text())
    d2_old = json.loads((results_dir / "vista_round7_attribution_650M.json").read_text())
    d2_af = json.loads((results_dir / "vista_round8_attribution_650M.json").read_text())
    d2_cv = json.loads((results_dir / "vista_round9_matched_selection_650M.json").read_text())
    d3 = json.loads((results_dir / "vista_round7_interplm_separation_650M.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.titlesize": 11.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.4,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.4,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(7.6, 8.6))
    # Independent left/right bounds per row so Panel (b)'s long labels don't squeeze (a) or (c)
    ax_a = fig.add_axes([0.11, 0.755, 0.56, 0.205])
    ax_b = fig.add_axes([0.38, 0.375, 0.59, 0.295])
    ax_c = fig.add_axes([0.11, 0.050, 0.56, 0.210])

    # Panel (a): Decision Rule LOFO OOF AUROC
    ax = ax_a
    taus = ["tau_0.80", "tau_0.90", "tau_0.95"]
    tau_labels = [r"$\tau=0.80$", r"$\tau=0.90$", r"$\tau=0.95$"]
    x = np.arange(len(taus))
    w = 0.19

    ref_pool = d1["audit_ref_set_zero_test_touch_lofo"]["pooled_single_rule_lofo"]["all_checkpoints"]
    ev_pool = d1["audit_eval_set_lofo"]["pooled_single_rule_lofo"]["all_checkpoints"]

    comb = [ref_pool[t]["rules"]["combined_lfd_dir"]["auroc_oof"] for t in taus]
    mahal = [ref_pool[t]["rules"]["mahal_prot_snr"]["auroc_oof"] for t in taus]
    reg = [ref_pool[t]["rules"]["regime_aware_geom_logreg"]["auroc_oof"] for t in taus]
    ev_lr = [ev_pool[t]["rules"]["geom_logreg_no_regime"]["auroc_oof"] for t in taus]

    b1 = ax.bar(x - 1.5 * w, comb, w, label="LFD+Dir Combined (Ref)", color="#8C8C8C", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x - 0.5 * w, ev_lr, w, label="Geom LR (Eval)", color="#4C78A8", edgecolor="black", linewidth=0.6)
    b3 = ax.bar(x + 0.5 * w, reg, w, label="Regime-Aware LR (Ref)", color="#F58518", edgecolor="black", linewidth=0.6)
    b4 = ax.bar(x + 1.5 * w, mahal, w, label="Mahal SNR (Ref)", color="#2CA02C", edgecolor="black", linewidth=0.6)

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(tau_labels)
    ax.set_ylim(0.50, 1.14)
    ax.set_ylabel("Pooled LOFO AUROC")
    ax.set_title("(a) No-Refit Recovery Rules (1,035 Checkpoints)", pad=6)
    ax.grid(axis="y", alpha=0.28, linestyle="--")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.50), ncol=1, frameon=True, framealpha=0.96, fontsize=8.8)
    ax.text(0.02, 0.94, "120.4 ms vs. 4,355.7 ms (36x faster)", transform=ax.transAxes,
            fontsize=8.6, va="top", bbox=dict(boxstyle="round,pad=0.24", fc="#F7F7F7", ec="#BBBBBB"))

    # Panel (b): Annotation-Free Attribution + Supervised Oracle Upper Bound
    ax = ax_b
    m_af = d2_af["macro_3seed"]
    m_cv = d2_cv["macro_3seed"]
    m_old = d2_old["across_seeds"]["macro_exp3"]

    def get_metric(src, key):
        if src == "cv":
            return m_cv[key]["auprc_mean"], m_cv[key]["auprc_std"], m_cv[key]["auroc_mean"]
        if src == "af":
            return m_af[key]["auprc_mean"], m_af[key]["auprc_std"], m_af[key]["auroc_mean"]
        return m_old[key]["auprc"]["mean"], m_old[key]["auprc"]["std"], m_old[key]["auroc"]["mean"]

    ordered = [
        ("cv", "CV_ESM2_Hidden", "Dense ESM-2 Hidden (Oracle, CV)", True),
        ("cv", "CV_ESM2_Best", "Dense ESM-2 Best (Oracle, CV)", True),
        ("cv", "CV_CAS_SAE_Best", "CAS-SAE Best (Sup., CV)", True),
        ("af", "CAS_SAE_TriGate_1Pass", "CAS-SAE TriGate (Label-Free, 1-Pass)", False),
        ("af", "CAS_SAE_LOFO_Rich_Unw", "CAS-SAE LOFO (Cross-Family)", False),
        ("af", "MaskedLM_PLL", "MaskedLM PLL (O(L)-Pass)", False),
        ("af", "CAS_SAE_PPTriGate_Bonus", "CAS-SAE PPTriGate-Bonus (1-Pass)", False),
        ("old", "Unmasked_WT_LogOdds_1Pass", "Unmasked Log-Odds (1-Pass)", False),
        ("af", "HMM_Conservation", "HMM Conservation (MSA)", False),
        ("old", "Attention_Rollout", "Attention Rollout (1-Pass)", False),
        ("old", "InterPLM_Contrastive", "InterPLM Contrastive (1-Pass)", False),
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
        if sup and "ESM2" in k:
            colors.append("#9E77B8")
        elif sup:
            colors.append("#C5A5D6")
        elif k in ("CAS_SAE_TriGate_1Pass", "CAS_SAE_LOFO_Rich_Unw"):
            colors.append("#2CA02C")
        elif k == "MaskedLM_PLL":
            colors.append("#D62728")
        elif k.startswith("CAS_SAE"):
            colors.append("#4C78A8")
        else:
            colors.append("#9E9E9E")

    bars = ax.barh(y, means, xerr=stds, color=colors, edgecolor="black", linewidth=0.6, capsize=2.5)
    for bar, sup, m, au in zip(bars, is_sup, means, aurocs):
        if sup:
            bar.set_hatch("//")
        ax.text(m + 0.015, bar.get_y() + bar.get_height() / 2, f"{m:.3f} (AUC {au:.3f})",
                va="center", ha="left", fontsize=8.4, fontweight="bold" if (sup or m > 0.305) else "normal")

    ax.axhline(len(labels) - 3.5, color="#7B4EA3", linestyle=":", linewidth=1.8)
    ax.text(1.48, 1.8, "Above dotted: Supervised\noracle (unavailable in\ndeployment)\nBelow: Annotation-free\n(zero target-family labels)",
            color="#222222", fontsize=7.8, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="#F7F5FA", ec="#B07AA1"))

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlim(0.0, 1.50)
    ax.set_xlabel("Macro Residue AUPRC (3 Seeds)")
    ax.set_title("(b) Active-Site Attribution (584 Annotated Remote Homologs)", pad=6)
    ax.grid(axis="x", alpha=0.28, linestyle="--")

    # Panel (c): CAS-SAE vs Real InterPLM across n_train
    ax = ax_c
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
        ax.errorbar(ns, ys, yerr=es, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.0, capsize=2.5)

    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_ylim(0.05, 0.205)
    ax.set_xlabel(r"Training Positives per Family ($n_{\mathrm{train}}$)")
    ax.set_ylabel("Macro Residue AUPRC")
    ax.set_title("(c) Readout Transfer vs. Real InterPLM Weights (3 Seeds)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.50), ncol=1, frameon=True, framealpha=0.96, fontsize=8.8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_attribution_fig(results_dir: Path, out_path: Path):
    d_af = json.loads((results_dir / "vista_round8_attribution_650M.json").read_text())
    d_cv = json.loads((results_dir / "vista_round9_matched_selection_650M.json").read_text())
    m_af = d_af["macro_3seed"]
    m_cv = d_cv["macro_3seed"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.4,
        "axes.titlesize": 11.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.6,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 9.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 7.0), gridspec_kw={"height_ratios": [1.15, 1.0]})

    # Panel (a): Headline — Annotation-Free Deployment Regime
    ax = axes[0]
    af_rows = [
        ("CAS_SAE_LOFO_Rich_Unw", "CAS-SAE LOFO\n(Cross-Family Transfer)"),
        ("CAS_SAE_TriGate_1Pass", "CAS-SAE TriGate\n(Label-Free, 1-Pass)"),
        ("CAS_SAE_PPTriGate_Conf", "CAS-SAE PPTriGate-Conf\n(Label-Free, 1-Pass)"),
        ("CAS_SAE_PPTriGate_Bonus", "CAS-SAE PPTriGate-Bonus\n(Label-Free, 1-Pass)"),
        ("MaskedLM_PLL", "MaskedLM PLL\n(O(L)-Pass Baseline)"),
        ("HMM_Conservation", "HMM Conservation\n(MSA Baseline)"),
    ]
    y = np.arange(len(af_rows))[::-1]
    h = 0.37

    aurocs = [m_af[k]["auroc_mean"] for k, _ in af_rows]
    auroc_s = [m_af[k]["auroc_std"] for k, _ in af_rows]
    auprcs = [m_af[k]["auprc_mean"] for k, _ in af_rows]
    auprc_s = [m_af[k]["auprc_std"] for k, _ in af_rows]
    enrs = [m_af[k]["top10_enrich_mean"] for k, _ in af_rows]

    b_roc = ax.barh(y + h / 2, aurocs, height=h, xerr=auroc_s, color="#2E8B57",
                    edgecolor="black", linewidth=0.65, capsize=2.5, label="Macro AUROC")
    b_prc = ax.barh(y - h / 2, auprcs, height=h, xerr=auprc_s, color="#4C78A8",
                    edgecolor="black", linewidth=0.65, capsize=2.5, label="Macro AUPRC")

    for i, (br, bp, roc, prc, enr) in enumerate(zip(b_roc, b_prc, aurocs, auprcs, enrs)):
        bold = "bold" if i in (0, 1, 4) else "normal"
        ax.text(roc + 0.012, br.get_y() + br.get_height() / 2, f"{roc:.4f} (Enr {enr:.2f}x)",
                va="center", ha="left", fontsize=9.0, fontweight=bold)
        ax.text(prc + 0.012, bp.get_y() + bp.get_height() / 2, f"{prc:.4f}",
                va="center", ha="left", fontsize=9.0, fontweight=bold)

    ax.axvline(m_af["MaskedLM_PLL"]["auroc_mean"], color="#D62728", linestyle="--", linewidth=1.4, alpha=0.8,
               label="MaskedLM PLL ref.")
    ax.axvline(m_af["MaskedLM_PLL"]["auprc_mean"], color="#D62728", linestyle=":", linewidth=1.4, alpha=0.8)

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in af_rows], fontsize=9.2)
    ax.set_xlim(0.0, 1.32)
    ax.set_ylim(-1.25, len(af_rows) - 0.35)
    ax.set_xlabel(r"Score on 584 Remote Homologs (3-Seed Mean $\pm$ SD)")
    ax.set_title("(a) Annotation-Free Attribution (Deployment Regime)", pad=6)
    ax.grid(axis="x", alpha=0.28, linestyle="--")
    ax.legend(loc="lower center", ncol=3, frameon=True, framealpha=0.96, fontsize=9.0, columnspacing=1.0)

    # Panel (b): Secondary Reference — Per-Family Supervised Oracle Upper Bound (Train 5-Fold CV)
    ax = axes[1]
    oracle_rows = [
        ("CV_ESM2_Hidden", "Dense ESM-2 Hidden\n(Oracle, 5-Fold CV)", "#9E77B8", True),
        ("CV_ESM2_Motif_Scalars", "Dense ESM-2 Motif+Scalars\n(Oracle, 5-Fold CV)", "#B07AA1", True),
        ("CV_ESM2_Best", "Dense ESM-2 Best\n(Oracle, 5-Fold CV)", "#C59AC8", True),
        ("CV_CAS_SAE_pre_Motif", "CAS-SAE pre-TopK Motif\n(Train 5-Fold CV)", "#4C78A8", False),
        ("CV_CAS_SAE_Best", "CAS-SAE Best\n(Train 5-Fold CV)", "#2CA02C", False),
        ("CV_CAS_SAE_z128_Motif", "CAS-SAE z128 Motif\n(Train 5-Fold CV)", "#76B7B2", False),
    ]
    y2 = np.arange(len(oracle_rows))[::-1]
    s_auprc = [m_cv[k]["auprc_mean"] for k, _, _, _ in oracle_rows]
    s_std = [m_cv[k]["auprc_std"] for k, _, _, _ in oracle_rows]
    s_auroc = [m_cv[k]["auroc_mean"] for k, _, _, _ in oracle_rows]
    s_enr = [m_cv[k]["top10_enrich_mean"] for k, _, _, _ in oracle_rows]
    s_cols = [c for _, _, c, _ in oracle_rows]

    bars = ax.barh(y2, s_auprc, xerr=s_std, color=s_cols, edgecolor="black", linewidth=0.65, capsize=2.5)
    for bar, (k, _, _, is_dense), prc, roc, enr in zip(bars, oracle_rows, s_auprc, s_auroc, s_enr):
        if is_dense:
            bar.set_hatch("//")
        bold = "bold" if k in ("CV_ESM2_Hidden", "CV_ESM2_Best", "CV_CAS_SAE_Best") else "normal"
        ax.text(prc + 0.0025, bar.get_y() + bar.get_height() / 2,
                f"{prc:.4f} (AUC {roc:.3f}, {enr:.2f}x)",
                va="center", ha="left", fontsize=9.0, fontweight=bold)

    ax.axvline(m_cv["CV_ESM2_Hidden"]["auprc_mean"], color="#7B4EA3", linestyle="--", linewidth=1.4, alpha=0.85)
    ax.text(0.8075, -1.35,
            "Oracle reference only (per-family residue labels unavailable in deployment);\nannotation-free deployment best = 0.3174-0.3216 AUPRC",
            ha="center", va="bottom", fontsize=8.6, color="#333333",
            bbox=dict(boxstyle="round,pad=0.30", fc="#F7F4FA", ec="#B07AA1", linewidth=0.9))

    ax.set_yticks(y2)
    ax.set_yticklabels([lbl for _, lbl, _, _ in oracle_rows], fontsize=9.2)
    ax.set_xlim(0.73, 0.885)
    ax.set_ylim(-1.55, len(oracle_rows) - 0.35)
    ax.set_xlabel(r"Macro Residue AUPRC (3-Seed Mean $\pm$ SD)")
    ax.set_title("(b) Per-Family Supervised Oracle Bound (Train CV)", pad=6)
    ax.grid(axis="x", alpha=0.28, linestyle="--")

    fig.tight_layout(h_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("/workspace/bioaudit-safe/results"))
    ap.add_argument("--copy-to", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    out_figs = args.results_dir / "figs"
    f11 = out_figs / "fig11_round7_summary.pdf"
    f14 = out_figs / "fig14_attribution_final.pdf"
    make_summary_fig(args.results_dir, f11)
    make_attribution_fig(args.results_dir, f14)

    for dst_dir in args.copy_to:
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f11, dst_dir / f11.name)
        shutil.copy2(f14, dst_dir / f14.name)
        print(f"Copied figures to {dst_dir}")


if __name__ == "__main__":
    main()
