#!/usr/bin/env python3
"""Figures for the causal-circuit mechanism suite (ESM-2 650M, 15 families, 3 seeds).

Reads results/vista_round7_atom_mechanism_650M.long.json and writes
  fig12_round7_mechanism_long.pdf            (2x2 grid: 3A, 3B, 3C gains, 3C flip rates)
  fig13_round7_mechanism_long_perfamily.pdf  (2-row layout: per-family 3A, 3B, 3C)

Sized for ICML full textwidth (6.75 in) so all labels render at >=8.5 pt on the page.
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path("/workspace/bioaudit-safe")
D = json.load(open(ROOT / "results" / "vista_round7_atom_mechanism_650M.long.json"))
SEEDS = [str(s) for s in D["seeds"]]
FAMS = D["families"]
P3 = D["part3_causal_circuit_suite"]

LIN_C = "#1f5fa8"
MIL_C = "#d9822b"
CTRL_C = "#8c8c8c"


def seed_means_a(cond, metric):
    a = P3["part3a_subspace_ablation"]["per_seed"]
    return [float(np.mean([a[s][f][cond][metric] for f in FAMS])) for s in SEEDS]


def seed_means_b(metric):
    b = P3["part3b_cross_family_patching"]["per_seed"]
    pairs = list(b[SEEDS[0]].keys())
    return [float(np.mean([b[s][p][metric] for p in pairs])) for s in SEEDS]


def seed_means_c(cond, metric):
    c = P3["part3c_sufficiency_nonmembers"]["per_seed"]
    return [float(np.mean([c[s][f][cond][metric] for f in FAMS])) for s in SEEDS]


def hgrouped(ax, labels, series, xlabel, title, xlim, legend_kw, vlines=()):
    n = len(series)
    y = np.arange(len(labels))[::-1]
    h = 0.8 / n
    for i, (name, vals, color, hatch) in enumerate(series):
        m = np.array([np.mean(v) for v in vals])
        sd = np.array([np.std(v, ddof=1) for v in vals])
        off = ((n - 1) / 2 - i) * h
        ax.barh(y + off, m, h * 0.92, xerr=sd, color=color, hatch=hatch, label=name,
                capsize=2.0, edgecolor="black", linewidth=0.5, error_kw=dict(lw=1.0))
    ax.axvline(0, color="black", lw=0.9)
    for xv, ls, col in vlines:
        ax.axvline(xv, color=col, ls=ls, lw=1.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_xlim(*xlim)
    ax.set_title(title, loc="left", pad=6)
    ax.legend(**legend_kw)


LIN_MIL = lambda getter, conds, ml, mm: [
    ("Linear probe", [getter(c, ml) for c in conds], LIN_C, None),
    ("MIL probe", [getter(c, mm) for c in conds], MIL_C, None),
]


def make_figs(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.labelsize": 10.4,
        "axes.labelweight": "bold",
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "xtick.labelsize": 9.4,
        "ytick.labelsize": 9.4,
        "legend.fontsize": 8.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # ======================= Figure 12 (Fig 13 in paper): 2x2 grid =======================
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4))

    conds = ["top1_atom", "top5_atoms", "sae_subspace_r1", "sae_subspace_r2", "sae_subspace_r4",
             "sae_subspace_r8", "sae_subspace_r16", "sae_subspace_r32", "direct_subspace_r8"]
    labels = ["Top-1 atom", "Top-5 atoms", "SAE r=1", "SAE r=2", "SAE r=4",
              "SAE r=8", "SAE r=16", "SAE r=32", "Direct r=8"]
    rd_lin = np.mean(seed_means_a("ctrl_random_direct_r8", "lin_drop"))
    nt_lin = np.mean(seed_means_a("ctrl_nontarget_direct_r8", "lin_drop"))
    hgrouped(axes[0, 0], labels, LIN_MIL(seed_means_a, conds, "lin_drop", "mil_drop"),
             "Probe logit drop after ablation", "(a) Necessity: ablation",
             (-0.4, 8.4), dict(loc="upper right", frameon=True, framealpha=0.95),
             vlines=[(nt_lin, ":", "black"), (rd_lin, "--", CTRL_C)])

    groups = [
        ("Replace: donor gain", "replace_donor_lin_gain", "replace_donor_mil_gain"),
        ("Additive: donor gain", "add_donor_lin_gain", "add_donor_mil_gain"),
        ("Replace: recip. drop", "replace_recip_lin_drop", "replace_recip_mil_drop"),
        ("Replace: unrel. shift", "replace_unrel_lin_shift", "replace_unrel_mil_shift"),
        ("Random ctrl", "ctrl_rand_donor_lin_gain", "ctrl_rand_donor_mil_gain"),
    ]
    hgrouped(axes[0, 1], [g[0] for g in groups],
             [("Linear probe", [seed_means_b(g[1]) for g in groups], LIN_C, None),
              ("MIL probe", [seed_means_b(g[2]) for g in groups], MIL_C, None)],
             "Logit change", "(b) Cross-family patching",
             (-1.4, 7.2), dict(loc="upper right", frameon=True, framealpha=0.95))

    conds = ["suff_top1_atom", "suff_subspace_r4", "suff_subspace_r8", "suff_full_Sf",
             "ctrl_nontarget_Sf", "ctrl_random_norm_matched_r8", "ctrl_random_norm_matched_Sf"]
    labels = ["Top-1 atom", "Subspace r=4", "Subspace r=8", "Full Sf", "Non-target Sf",
              "Random ctrl r=8", "Random ctrl Sf"]
    hgrouped(axes[1, 0], labels, LIN_MIL(seed_means_c, conds, "lin_gain", "mil_gain"),
             "Logit gain on non-members", "(c) Sufficiency: 60 non-members",
             (-0.8, 3.8), dict(loc="lower right", frameon=True, framealpha=0.95))

    conds = ["base_unpatched", "suff_top1_atom", "suff_subspace_r8", "suff_full_Sf", "ctrl_nontarget_Sf", "ctrl_random_norm_matched_r8"]
    labels = ["Unpatched base", "Top-1 atom", "Subspace r=8", "Full Sf", "Non-target Sf", "Random ctrl r=8"]
    hgrouped(axes[1, 1], labels,
             [("Lin > 0", [seed_means_c(c, "lin_flip_0") for c in conds], LIN_C, None),
              ("MIL > 0", [seed_means_c(c, "mil_flip_0") for c in conds], "#9ec3e6", None),
              ("Lin > FPR5", [seed_means_c(c, "lin_flip_fpr5") for c in conds], MIL_C, "//"),
              ("MIL > FPR5", [seed_means_c(c, "mil_flip_fpr5") for c in conds], "#f2c28b", "//")],
             "Fraction above threshold", "(d) Threshold crossings",
             (0, 0.92), dict(loc="lower right", ncol=1, frameon=True, framealpha=0.95, fontsize=8.4))

    fig.tight_layout(w_pad=1.5, h_pad=1.6)
    f12 = out_dir / "fig12_round7_mechanism_long.pdf"
    fig.savefig(f12, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {f12}")

    # ======================= Figure 13 (Fig 14 in paper): 2-row layout =======================
    plt.rcParams.update({
        "font.size": 9.4,
        "axes.labelsize": 10.2,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.8,
    })

    fig = plt.figure(figsize=(8.2, 7.6))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.28], height_ratios=[1.0, 1.0],
                  wspace=0.58, hspace=0.56)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    ABBR = {"globin": "globin", "serine_protease": "ser protease", "protein_kinase": "prot kinase",
            "sdr_dehydrogenase": "SDR dehydr", "thioredoxin": "thioredoxin", "response_regulator": "resp reg",
            "had_hydrolase": "HAD hydrol", "metallophosphoesterase": "metallophosph", "adh_zinc": "ADH zinc",
            "nudix_hydrolase": "nudix hydrol", "gst_n": "GST N", "abhydrolase_1": "abhydrolase",
            "aldo_ket_red": "aldo-keto red", "abc_tran": "ABC tran", "acetyltransf_1": "acetyltransf"}
    short = [ABBR[f] for f in FAMS]
    y = np.arange(len(FAMS))[::-1]
    h = 0.2

    a = P3["part3a_subspace_ablation"]["per_seed"]
    for off, cond, lab, col in [(-1.5, "top1_atom", "Top-1 atom", "#c6dbef"), (-0.5, "top5_atoms", "Top-5 atoms", "#6baed6"),
                                (0.5, "sae_subspace_r8", "SAE r=8", LIN_C), (1.5, "direct_subspace_r8", "Direct r=8", "#08306b")]:
        vals = [float(np.mean([a[s][f][cond]["lin_drop"] for s in SEEDS])) for f in FAMS]
        ax_a.barh(y + off * h, vals, h, color=col, label=lab, edgecolor="black", linewidth=0.35)
    ax_a.axvline(0, color="black", lw=0.9)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(short)
    ax_a.set_xlabel("Linear probe logit drop")
    ax_a.set_title("(a) Necessity by family", loc="left", pad=6)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, columnspacing=1.0, handlelength=1.3)

    b = P3["part3b_cross_family_patching"]["per_seed"]
    pairs = list(b[SEEDS[0]].keys())
    yp = np.arange(len(pairs))[::-1]
    for off, key, lab, col in [(-1, "replace_donor_lin_gain", "Replace", LIN_C),
                               (0, "add_donor_lin_gain", "Additive", "#9ec3e6"),
                               (1, "ctrl_rand_donor_lin_gain", "Random ctrl", CTRL_C)]:
        vals = [float(np.mean([b[s][p][key] for s in SEEDS])) for p in pairs]
        ax_b.barh(yp + off * 0.27, vals, 0.27, color=col, label=lab, edgecolor="black", linewidth=0.35)
    ax_b.axvline(0, color="black", lw=0.9)
    ax_b.set_yticks(yp)
    ax_b.set_yticklabels([ABBR[p.split("->")[0]] + " -> " + ABBR[p.split("->")[1]] for p in pairs], fontsize=8.4)
    ax_b.set_xlabel("Donor linear logit gain")
    ax_b.set_title("(b) Patching by pair", loc="left", pad=6)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, columnspacing=1.0, handlelength=1.3)

    c = P3["part3c_sufficiency_nonmembers"]["per_seed"]
    for off, cond, lab, col in [(-1.5, "suff_top1_atom", "Top-1 atom", "#c6dbef"), (-0.5, "suff_subspace_r8", "Subspace r=8", LIN_C),
                                (0.5, "ctrl_nontarget_Sf", "Non-target Sf", "#fdae6b"), (1.5, "ctrl_random_norm_matched_r8", "Random r=8", CTRL_C)]:
        vals = [float(np.mean([c[s][f][cond]["lin_gain"] for s in SEEDS])) for f in FAMS]
        ax_c.barh(y + off * h, vals, h, color=col, label=lab, edgecolor="black", linewidth=0.35)
    ax_c.axvline(0, color="black", lw=0.9)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(short)
    ax_c.set_xlabel("Linear logit gain on 60 non-members")
    ax_c.set_title("(c) Sufficiency by family", loc="left", pad=6)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False, columnspacing=1.2, handlelength=1.3)

    f13 = out_dir / "fig13_round7_mechanism_long_perfamily.pdf"
    fig.savefig(f13, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {f13}")
    return f12, f13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "figs")
    ap.add_argument("--copy-to", type=Path, nargs="*", default=[])
    args = ap.parse_args()
    f12, f13 = make_figs(args.out_dir)
    for dst in args.copy_to:
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f12, dst / f12.name)
        shutil.copy2(f13, dst / f13.name)
        print(f"Copied to {dst}")


if __name__ == "__main__":
    main()
