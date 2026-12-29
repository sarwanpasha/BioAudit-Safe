#!/usr/bin/env python3
"""Figures for the Round 7 Experiment D long run (atom mechanism & causal circuits, ESM-2 650M).

Reads results/vista_round7_atom_mechanism_650M.long.json and writes
  results/figs/fig12_round7_mechanism_long.pdf            (4 panels: 3A, 3B, 3C gains, 3C flip rates)
  results/figs/fig13_round7_mechanism_long_perfamily.pdf  (per-family 3A / 3B / 3C)

Both PDFs are drawn at ICML two-column text width (6.75 in), so the >=15 pt fonts keep
their nominal size when included with includegraphics[width=\textwidth]. Horizontal
grouped bars are used so that long category names fit at that width. All plotted numbers
are read from the JSON; error bars are the sample SD across the three seeds.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = json.load(open(ROOT / "results" / "vista_round7_atom_mechanism_650M.long.json"))
OUT = ROOT / "results" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [str(s) for s in D["seeds"]]
FAMS = D["families"]
P3 = D["part3_causal_circuit_suite"]

plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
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
    """Horizontal grouped bars. series: list of (name, per-category list of per-seed lists, color, hatch)."""
    n = len(series)
    y = np.arange(len(labels))[::-1]
    h = 0.8 / n
    for i, (name, vals, color, hatch) in enumerate(series):
        m = np.array([np.mean(v) for v in vals])
        sd = np.array([np.std(v, ddof=1) for v in vals])
        off = ((n - 1) / 2 - i) * h
        ax.barh(y + off, m, h * 0.92, xerr=sd, color=color, hatch=hatch, label=name,
                capsize=2.5, edgecolor="black", linewidth=0.6, error_kw=dict(lw=1.2))
    ax.axvline(0, color="black", lw=1)
    for xv, ls, col in vlines:
        ax.axvline(xv, color=col, ls=ls, lw=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_xlim(*xlim)
    ax.set_title(title, loc="left")
    ax.legend(**legend_kw)


LIN_MIL = lambda getter, conds, ml, mm: [
    ("Linear probe", [getter(c, ml) for c in conds], LIN_C, None),
    ("MIL probe", [getter(c, mm) for c in conds], MIL_C, None),
]

# ======================= Figure 12 =======================
fig, axes = plt.subplots(4, 1, figsize=(6.75, 16.4))

conds = ["top1_atom", "top5_atoms", "sae_subspace_r1", "sae_subspace_r2", "sae_subspace_r4",
         "sae_subspace_r8", "sae_subspace_r16", "sae_subspace_r32", "direct_subspace_r8"]
labels = ["Top-1 atom", "Top-5 atoms", "SAE subsp. r=1", "SAE subsp. r=2", "SAE subsp. r=4",
          "SAE subsp. r=8", "SAE subsp. r=16", "SAE subsp. r=32", "Direct subsp. r=8"]
rd_lin = np.mean(seed_means_a("ctrl_random_direct_r8", "lin_drop"))
nt_lin = np.mean(seed_means_a("ctrl_nontarget_direct_r8", "lin_drop"))
hgrouped(axes[0], labels, LIN_MIL(seed_means_a, conds, "lin_drop", "mil_drop"),
         "Probe logit drop after ablation", "(a) Necessity: ablation",
         (-0.4, 8.4), dict(loc="upper right", frameon=True),
         vlines=[(nt_lin, ":", "black"), (rd_lin, "--", CTRL_C)])

groups = [
    ("Replace: donor gain", "replace_donor_lin_gain", "replace_donor_mil_gain"),
    ("Additive: donor gain", "add_donor_lin_gain", "add_donor_mil_gain"),
    ("Replace: recipient drop", "replace_recip_lin_drop", "replace_recip_mil_drop"),
    ("Replace: unrelated shift", "replace_unrel_lin_shift", "replace_unrel_mil_shift"),
    ("Random ctrl", "ctrl_rand_donor_lin_gain", "ctrl_rand_donor_mil_gain"),
]
hgrouped(axes[1], [g[0] for g in groups],
         [("Linear probe", [seed_means_b(g[1]) for g in groups], LIN_C, None),
          ("MIL probe", [seed_means_b(g[2]) for g in groups], MIL_C, None)],
         "Logit change", "(b) Cross-family patching",
         (-1.6, 9.6), dict(loc="upper right", frameon=True))
fl_rep = np.mean(seed_means_b("replace_donor_lin_flip0"))
fl_add = np.mean(seed_means_b("add_donor_lin_flip0"))
base_lin = np.mean(seed_means_b("base_donor_lin"))

conds = ["suff_top1_atom", "suff_subspace_r4", "suff_subspace_r8", "suff_full_Sf",
         "ctrl_nontarget_Sf", "ctrl_random_norm_matched_r8", "ctrl_random_norm_matched_Sf"]
labels = ["Top-1 atom", "Subspace r=4", "Subspace r=8", "Full Sf", "Non-target Sf",
          "Random ctrl r=8", "Random ctrl Sf"]
hgrouped(axes[2], labels, LIN_MIL(seed_means_c, conds, "lin_gain", "mil_gain"),
         "Logit gain on non-members", "(c) Sufficiency: 60 non-members",
         (-1.0, 4.3), dict(loc="lower right", frameon=True))

conds = ["base_unpatched", "suff_top1_atom", "suff_subspace_r8", "suff_full_Sf", "ctrl_nontarget_Sf", "ctrl_random_norm_matched_r8"]
labels = ["Unpatched base", "Top-1 atom", "Subspace r=8", "Full Sf", "Non-target Sf", "Random ctrl r=8"]
hgrouped(axes[3], labels,
         [("Lin > 0", [seed_means_c(c, "lin_flip_0") for c in conds], LIN_C, None),
          ("MIL > 0", [seed_means_c(c, "mil_flip_0") for c in conds], "#9ec3e6", None),
          ("Lin > FPR5", [seed_means_c(c, "lin_flip_fpr5") for c in conds], MIL_C, "//"),
          ("MIL > FPR5", [seed_means_c(c, "mil_flip_fpr5") for c in conds], "#f2c28b", "//")],
         "Fraction above threshold", "(d) Threshold crossings",
         (0, 1.0), dict(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False, borderaxespad=0.0, columnspacing=1.0, handlelength=1.4))
# leave room above panel d for the legend placed above the axes
axes[3].set_xlim(0, 1.0)

fig.subplots_adjust(left=0.43, right=0.97, top=0.975, bottom=0.035, hspace=0.85)
fig.savefig(OUT / "fig12_round7_mechanism_long.pdf")
plt.close(fig)

# ======================= Figure 13 =======================
fig, axes = plt.subplots(3, 1, figsize=(6.75, 18.6))
ABBR = {"globin": "globin", "serine_protease": "ser protease", "protein_kinase": "prot kinase",
        "sdr_dehydrogenase": "SDR dehydr", "thioredoxin": "thioredoxin", "response_regulator": "resp regulator",
        "had_hydrolase": "HAD hydrolase", "metallophosphoesterase": "metallophosph", "adh_zinc": "ADH zinc",
        "nudix_hydrolase": "nudix hydrol", "gst_n": "GST N", "abhydrolase_1": "abhydrolase",
        "aldo_ket_red": "aldo-keto red", "abc_tran": "ABC tran", "acetyltransf_1": "acetyltransf"}
short = [ABBR[f] for f in FAMS]
y = np.arange(len(FAMS))[::-1]
h = 0.2

ax = axes[0]
a = P3["part3a_subspace_ablation"]["per_seed"]
for off, cond, lab, col in [(-1.5, "top1_atom", "Top-1 atom", "#c6dbef"), (-0.5, "top5_atoms", "Top-5 atoms", "#6baed6"),
                            (0.5, "sae_subspace_r8", "SAE r=8", LIN_C), (1.5, "direct_subspace_r8", "Direct r=8", "#08306b")]:
    vals = [float(np.mean([a[s][f][cond]["lin_drop"] for s in SEEDS])) for f in FAMS]
    ax.barh(y + off * h, vals, h, color=col, label=lab, edgecolor="black", linewidth=0.4)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(y)
ax.set_yticklabels(short)
ax.set_xlabel("Linear probe logit drop")
ax.set_title("(a) Necessity by family", loc="left")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.10), ncol=2, frameon=False, columnspacing=1.5, handlelength=1.4)

ax = axes[1]
b = P3["part3b_cross_family_patching"]["per_seed"]
pairs = list(b[SEEDS[0]].keys())
yp = np.arange(len(pairs))[::-1]
for off, key, lab, col in [(-1, "replace_donor_lin_gain", "Replace", LIN_C),
                          (0, "add_donor_lin_gain", "Additive", "#9ec3e6"),
                          (1, "ctrl_rand_donor_lin_gain", "Random ctrl", CTRL_C)]:
    vals = [float(np.mean([b[s][p][key] for s in SEEDS])) for p in pairs]
    ax.barh(yp + off * 0.27, vals, 0.27, color=col, label=lab, edgecolor="black", linewidth=0.4)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(yp)
ax.set_yticklabels([ABBR[p.split("->")[0]] + " -> " + ABBR[p.split("->")[1]] for p in pairs])
ax.set_xlabel("Donor linear logit gain")
ax.set_title("(b) Patching by pair", loc="left")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.10), ncol=3, frameon=False, columnspacing=1.2, handlelength=1.4)

ax = axes[2]
c = P3["part3c_sufficiency_nonmembers"]["per_seed"]
for off, cond, lab, col in [(-1.5, "suff_top1_atom", "Top-1 atom", "#c6dbef"), (-0.5, "suff_subspace_r8", "Subspace r=8", LIN_C),
                            (0.5, "ctrl_nontarget_Sf", "Non-target Sf", "#fdae6b"), (1.5, "ctrl_random_norm_matched_r8", "Random r=8", CTRL_C)]:
    vals = [float(np.mean([c[s][f][cond]["lin_gain"] for s in SEEDS])) for f in FAMS]
    ax.barh(y + off * h, vals, h, color=col, label=lab, edgecolor="black", linewidth=0.4)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(y)
ax.set_yticklabels(short)
ax.set_xlabel("Linear logit gain")
ax.set_title("(c) Sufficiency by family", loc="left")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.10), ncol=2, frameon=False, columnspacing=1.5, handlelength=1.4)

fig.subplots_adjust(left=0.56, right=0.97, top=0.975, bottom=0.075, hspace=0.62)
fig.savefig(OUT / "fig13_round7_mechanism_long_perfamily.pdf")
plt.close(fig)
print("wrote figures")
