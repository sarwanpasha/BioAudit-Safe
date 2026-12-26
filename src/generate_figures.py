#!/usr/bin/env python3
"""Generate ICML figures with enlarged text, directly from BioAudit-Safe JSON results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CANDIDATES = [HERE / "results", HERE.parent / "results"]
RESULTS_DIR = next(
    (p for p in CANDIDATES if (p / "pilot_results_v3.json").exists() or (p / "esm2_8M_v3.json").exists()),
    HERE.parent / "results",
)
OUT_DIR = HERE.parent / "figures" if HERE.name == "src" else HERE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def resolve(local_name, repo_name):
    for name in (local_name, repo_name):
        p = RESULTS_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(local_name)


SCALE_FILES = [
    ("8M", resolve("pilot_results_v3.json", "esm2_8M_v3.json")),
    ("35M", resolve("vista_esm2_35M_v3_results.json", "esm2_35M_v3.json")),
    ("150M", resolve("vista_esm2_150M_v3_results.json", "esm2_150M_v3.json")),
    ("650M", resolve("vista_esm2_650M_v3_results.json", "esm2_650M_v3.json")),
    ("3B", resolve("vista_esm2_3B_v3_results.json", "esm2_3B_v3.json")),
]
data = {label: json.loads(path.read_text()) for label, path in SCALE_FILES}
scales = [s for s, _ in SCALE_FILES]
x_idx = np.arange(len(scales))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13.5,
    "ytick.labelsize": 13.5,
    "legend.fontsize": 12.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.titlepad": 8,
})

C_CAS = "#0072B2"
C_ABL = "#56B4E9"
C_MLP = "#E69F00"
C_LIN = "#D55E00"
C_VAN = "#009E73"
C_SW = "#CC79A7"
C_MAH = "#7F7F7F"
C_COS = "#8C564B"

# Figure 1: stacked so each panel is full text width.
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.9, 8.8))
methods = [
    ("CAS_SAE_Ours", "CAS-SAE (Ours)", C_CAS, "o", "-", 2.8, 8.0, 10),
    ("Abl_CAS_MeanPool", "CAS-SAE (MeanPool)", C_ABL, "s", "--", 2.0, 6.2, 8),
    ("MeanPool_MLP", "MeanPool MLP", C_MLP, "^", "-", 1.9, 6.4, 6),
    ("MeanPool_Linear", "MeanPool Linear", C_LIN, "v", "-", 1.9, 6.4, 5),
    ("Vanilla_TopK_SAE", "Vanilla TopK SAE", C_VAN, "D", "-", 1.9, 5.8, 5),
    ("SW_Alignment", "Smith-Waterman", C_SW, "x", ":", 1.9, 6.6, 4),
    ("Cosine_Centroid", "Cosine Centroid", C_COS, "P", ":", 1.7, 6.0, 3),
    ("Mahalanobis_OOD", "Mahalanobis OOD", C_MAH, "*", ":", 1.7, 7.0, 2),
]
for key, label, col, mk, ls, lw, ms, zo in methods:
    ys = [data[s]["macro_exp1_auroc"][key] for s in scales]
    ax1.plot(x_idx, ys, label=label, color=col, marker=mk, linestyle=ls,
             linewidth=lw, markersize=ms, zorder=zo)
for i, s in enumerate(scales):
    val = data[s]["macro_exp1_auroc"]["CAS_SAE_Ours"]
    ax1.annotate(
        f"{val:.4f}" if val < 1.0 else "1.000",
        (x_idx[i], val),
        textcoords="offset points",
        xytext=(0, 9),
        ha="center",
        fontsize=13,
        fontweight="bold",
        color=C_CAS,
    )
ax1.set_xticks(x_idx)
ax1.set_xticklabels(scales)
ax1.set_ylim(0.46, 1.12)
ax1.set_ylabel("Macro AUROC (6 Pfam Families)")
ax1.set_title("(a) Cross-Kingdom <30% Remote-Homolog Scaling")
ax1.legend(
    loc="lower left", ncol=2, frameon=True, framealpha=0.96,
    edgecolor="#CCCCCC", borderpad=0.35, handlelength=1.6, columnspacing=0.8, fontsize=12.0,
)

fam_order = [
    ("globin", "Globin"),
    ("serine_protease", "Ser. Prot."),
    ("protein_kinase", "Kinase"),
    ("sdr_dehydrogenase", "SDR"),
    ("thioredoxin", "Trx"),
    ("response_regulator", "Resp. Reg."),
]
fx = np.arange(len(fam_order))
w = 0.20
d650 = data["650M"]["per_family_exp1"]
ax2.bar(fx - 1.5 * w, [d650[f]["auroc"]["CAS_SAE_Ours"] for f, _ in fam_order], width=w, color=C_CAS, label="CAS-SAE (Ours)")
ax2.bar(fx - 0.5 * w, [d650[f]["auroc"]["MeanPool_MLP"] for f, _ in fam_order], width=w, color=C_MLP, label="MeanPool MLP")
ax2.bar(fx + 0.5 * w, [d650[f]["auroc"]["MeanPool_Linear"] for f, _ in fam_order], width=w, color=C_LIN, label="MeanPool Linear")
ax2.bar(fx + 1.5 * w, [d650[f]["auroc"]["Vanilla_TopK_SAE"] for f, _ in fam_order], width=w, color=C_VAN, label="Vanilla SAE")
ax2.set_xticks(fx)
ax2.set_xticklabels([lbl for _, lbl in fam_order], rotation=20, ha="right")
ax2.set_ylim(0.0, 1.18)
ax2.set_ylabel("Remote-Homolog AUROC (650M)")
ax2.set_title("(b) Per-Superfamily Breakdown (ESM-2 650M)")
ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=12.0,
           bbox_to_anchor=(0.5, -0.28))
fig.tight_layout(pad=0.8, h_pad=1.8)
fig.savefig(OUT_DIR / "fig1_scaling_exp1.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 2
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(6.9, 8.15))
ranks = [1, 2, 4, 8]
r_idx = np.arange(len(ranks))
scale_styles = [
    ("3B", C_CAS, "o", "-", 2.4),
    ("650M", C_VAN, "s", "--", 2.0),
    ("150M", C_ABL, "^", ":", 1.9),
]
for s, col, mk, ls, lw in scale_styles:
    cas_y = [data[s]["macro_exp2_multirank_erasure"][f"rank_{k}"]["CAS_SAE_After"] for k in ranks]
    lin_y = [data[s]["macro_exp2_multirank_erasure"][f"rank_{k}"]["Linear_After"] for k in ranks]
    ax1.plot(r_idx, cas_y, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=7.5, label=f"CAS ({s})")
    ax1.plot(
        r_idx, lin_y,
        color=C_LIN if s == "3B" else (C_MLP if s == "650M" else C_SW),
        marker=mk, linestyle=ls, linewidth=1.8, markersize=6.8, alpha=0.9, label=f"Lin ({s})",
    )
ax1.axhline(0.5, color="#444444", linestyle=":", linewidth=1.1, alpha=0.8)
ax1.text(0.05, 0.53, "Chance", fontsize=13, color="#444444")
ax1.set_xticks(r_idx)
ax1.set_xticklabels([f"k={k}" for k in ranks])
ax1.set_ylim(0.22, 1.08)
ax1.set_xlabel("Erasure Rank k")
ax1.set_ylabel("Post-Erasure AUROC")
ax1.set_title("(a) Linear Collapse vs. CAS-SAE")
ax1.legend(
    loc="center", ncol=3, fontsize=12.5, frameon=True, framealpha=0.96,
    edgecolor="#CCCCCC", borderpad=0.35, handlelength=1.7, columnspacing=0.9,
    bbox_to_anchor=(0.50, 0.72),
)

for s, col, mk in [("3B", C_CAS, "o"), ("650M", C_VAN, "s"), ("8M", C_MLP, "^")]:
    emp = [data[s]["macro_exp2_multirank_erasure"][f"rank_{k}"]["LFD_Retention_Emp"] for k in ranks]
    bnd = [data[s]["macro_exp2_multirank_erasure"][f"rank_{k}"]["LFD_Bound_Thm2"] for k in ranks]
    ax2.plot(r_idx, emp, color=col, marker=mk, linestyle="-", linewidth=2.1, markersize=7.2, label=f"Emp. ({s})")
    ax2.plot(r_idx, bnd, color=col, marker=mk, linestyle="--", linewidth=1.7, markersize=6.2, alpha=0.8, label=f"Thm 2 ({s})")
    if s == "3B":
        ax2.fill_between(r_idx, bnd, emp, color=col, alpha=0.08)
ax2.set_xticks(r_idx)
ax2.set_xticklabels([f"k={k}" for k in ranks])
ax2.set_ylim(0.42, 1.08)
ax2.set_xlabel("Erasure Rank k")
ax2.set_ylabel(r"Subspace Retention $\rho_{\mathrm{LFD}}$")
ax2.set_title(r"(b) Empirical $\rho_{\mathrm{LFD}}$ vs. Thm 2")
ax2.legend(loc="lower left", ncol=3, fontsize=12.0, frameon=True, framealpha=0.96, edgecolor="#CCCCCC")

w3 = 0.36
cas_rec = [data[s]["macro_exp2_multirank_erasure"]["rank_8"]["Adv_Recovery_CAS_10shot"] for s in scales]
mlp_rec = [data[s]["macro_exp2_multirank_erasure"]["rank_8"]["Adv_Recovery_10shot"] for s in scales]
bars1 = ax3.bar(x_idx - w3 / 2, cas_rec, width=w3, color=C_CAS, label="CAS-SAE 10-Shot")
ax3.bar(x_idx + w3 / 2, mlp_rec, width=w3, color=C_LIN, label="MeanPool 10-Shot")
ax3.axhline(0.5, color="#444444", linestyle=":", linewidth=1.1, alpha=0.8)
for b in bars1:
    h = b.get_height()
    ax3.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom",
             fontsize=12.5, fontweight="bold", color=C_CAS)
ax3.set_xticks(x_idx)
ax3.set_xticklabels(scales)
ax3.set_ylim(0.25, 1.20)
ax3.set_xlabel("ESM-2 Scale (Rank-8 Erased)")
ax3.set_ylabel("10-Shot Recovery AUROC")
ax3.set_title("(c) 10-Shot Recovery (Thm 3)")
ax3.legend(loc="upper center", ncol=2, fontsize=12.5, frameon=True, framealpha=0.96, edgecolor="#CCCCCC",
           bbox_to_anchor=(0.5, -0.38))
fig.tight_layout(pad=0.55, h_pad=0.9)
fig.savefig(OUT_DIR / "fig2_erasure_thm2.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 3
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.9, 8.8))
exp3_methods = [
    ("CAS_SAE", "CAS-SAE (Ours)", C_CAS),
    ("VanillaSAE", "Vanilla TopK SAE", C_VAN),
    ("LinearProbe", "Linear Probe", C_LIN),
    ("RepNorm", r"RepNorm ($\|h_i\|_2$)", C_MLP),
]
bw = 0.19
offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bw
for (mkey, mlabel, col), off in zip(exp3_methods, offsets):
    auroc_vals = [data[s]["macro_exp3_interpretability"][f"{mkey}_AUROC"] for s in scales]
    enr_vals = [data[s]["macro_exp3_interpretability"][f"{mkey}_Top10_Enrich"] for s in scales]
    b1 = ax1.bar(x_idx + off, auroc_vals, width=bw, color=col, label=mlabel)
    b2 = ax2.bar(x_idx + off, enr_vals, width=bw, color=col, label=mlabel)
    if mkey == "CAS_SAE":
        for b in b1:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom",
                     fontsize=13, fontweight="bold", color=C_CAS)
        for b in b2:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.14, f"{h:.1f}x", ha="center", va="bottom",
                     fontsize=13, fontweight="bold", color=C_CAS)
ax1.axhline(0.5, color="#444444", linestyle=":", linewidth=1.1, alpha=0.8)
ax1.set_xticks(x_idx)
ax1.set_xticklabels(scales)
ax1.set_ylim(0.0, 1.32)
ax1.set_ylabel("Macro Residue AUROC")
ax1.set_title("(a) Zero-Label Active-Site Attribution AUROC")
ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=12.0)

ax2.axhline(1.0, color="#444444", linestyle=":", linewidth=1.1, alpha=0.8)
ax2.set_xticks(x_idx)
ax2.set_xticklabels(scales)
ax2.set_ylim(0.0, 7.6)
ax2.set_ylabel("Top-10% Catalytic Site Enrichment")
ax2.set_title("(b) Top-10% Active-Site Enrichment Factor")
ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.96, edgecolor="#CCCCCC", fontsize=12.0,
           bbox_to_anchor=(0.5, -0.18))
fig.tight_layout(pad=0.8, h_pad=2.4)
fig.savefig(OUT_DIR / "fig3_interpretability_exp3.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 4
seed_files_650 = [
    resolve("vista_esm2_650M_v3_seed42.json", "esm2_650M_v3.json"),
    resolve("vista_esm2_650M_v3_seed43.json", "esm2_650M_v3_seed43.json"),
    resolve("vista_esm2_650M_v3_seed44.json", "esm2_650M_v3_seed44.json"),
    resolve("vista_esm2_650M_v3_seed45.json", "esm2_650M_v3_seed45.json"),
    resolve("vista_esm2_650M_v3_seed46.json", "esm2_650M_v3_seed46.json"),
]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.9, 8.4))
s650 = [json.loads(p.read_text()) for p in seed_files_650]
labs650 = ["42", "43", "44", "45", "46"]
cas650 = [d["macro_exp3_interpretability"]["CAS_SAE_AUROC"] for d in s650]
van650 = [d["macro_exp3_interpretability"]["VanillaSAE_AUROC"] for d in s650]
xx = np.arange(len(labs650))
ax1.plot(xx, cas650, color=C_CAS, marker="o", linewidth=2.6, markersize=9, label="CAS-SAE (Ours)")
ax1.plot(xx, van650, color=C_VAN, marker="D", linewidth=2.2, markersize=8, label="Vanilla TopK SAE")
ax1.set_xticks(xx)
ax1.set_xticklabels(labs650)
ax1.set_xlabel("Random Seed")
ax1.set_ylabel("Exp 3 Residue AUROC")
ax1.set_title("(a) ESM-2 650M Matched Seeds")
ax1.set_ylim(0.68, 0.90)
ax1.legend(loc="center right", fontsize=13, frameon=True, framealpha=0.96, edgecolor="#CCCCCC")

abl_paths = [
    resolve("vista_650M_ablat_dnuis0.json", "esm2_650M_ablat_dnuis0.json"),
    resolve("vista_650M_ablat_dnuis4.json", "esm2_650M_ablat_dnuis4.json"),
    resolve("vista_650M_ablat_dnuis8.json", "esm2_650M_ablat_dnuis8.json"),
    resolve("vista_esm2_650M_v3_seed42.json", "esm2_650M_v3.json"),
    resolve("vista_650M_ablat_dnuis32.json", "esm2_650M_ablat_dnuis32.json"),
]
abl_vals = [json.loads(p.read_text())["macro_exp3_interpretability"]["CAS_SAE_AUROC"] for p in abl_paths]
van_ref = json.loads(seed_files_650[0].read_text())["macro_exp3_interpretability"]["VanillaSAE_AUROC"]
xa = np.arange(len(abl_vals))
bars = ax2.bar(xa, abl_vals, color=[C_LIN, C_CAS, C_CAS, C_ABL, C_MLP], width=0.66)
ax2.axhline(van_ref, color=C_VAN, linestyle="--", linewidth=2.0, label=f"Vanilla SAE {van_ref:.4f}")
for b, v in zip(bars, abl_vals):
    ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", va="bottom",
             fontsize=12.5, fontweight="bold")
ax2.set_xticks(xa)
ax2.set_xticklabels(["0", "4", "8", "16 (ref)", "32"])
ax2.set_xlabel(r"Nuisance Dimension $d_{\mathrm{nuis}}$")
ax2.set_ylabel("Exp 3 CAS-SAE AUROC")
ax2.set_title(r"(b) 650M $d_{\mathrm{nuis}}$ Ablation")
ax2.set_ylim(0.50, 1.02)
ax2.legend(loc="upper right", fontsize=12.5, frameon=True, framealpha=0.96, edgecolor="#CCCCCC")
fig.tight_layout(pad=0.8, h_pad=1.6)
fig.savefig(OUT_DIR / "fig4_seeds_ablation.pdf", bbox_inches="tight")
plt.close(fig)
print("Figures saved to", OUT_DIR)
