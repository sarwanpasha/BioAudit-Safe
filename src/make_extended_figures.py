import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_RES = "./results"
OUT_DIR = "./overleaf_project/figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "legend.fontsize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def load(fn):
    with open(os.path.join(BASE_RES, fn)) as f:
        return json.load(f)

# ============================================================
# FIG 8 (polished): Low-FPR Biosecurity Screening + Necessity
# ============================================================
dlf = load("vista_round4_lowfpr_safety_650M.json")["part3_low_fpr_safety"]
seeds = list(dlf["per_seed"].keys())

methods_lf = [
    ("CAS_SAE_Contrastive", "CAS-SAE (ours)"),
    ("Raw_Topq_MIL_Probe", "Raw Top-q Probe"),
    ("Vanilla_SAE_Topq", "Vanilla SAE"),
    ("Proj_Topq_MIL_Probe", "Proj Top-q Probe"),
    ("Profile_HMM_pyhmmer", "Profile HMM"),
    ("ESM_kNN_Raw", "ESM k-NN"),
]

nat_m, nat_s, enl_m, enl_s = [], [], [], []
for mk, _ in methods_lf:
    na = [dlf["per_seed"][s]["natural_600"]["methods"][mk]["macro"]["sens_at_fpr_0.001"] for s in seeds]
    en = [dlf["per_seed"][s]["enlarged"]["methods"][mk]["macro"]["sens_at_fpr_0.0001"] for s in seeds]
    nat_m.append(np.mean(na)); nat_s.append(np.std(na))
    enl_m.append(np.mean(en)); enl_s.append(np.std(en))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

x = np.arange(len(methods_lf))
w = 0.37
b1 = ax1.bar(x - w/2, nat_m, w, yerr=nat_s, capsize=3, color="#4c78a8", edgecolor="black", lw=0.7, label="Natural 600 (Sens@0.1% FPR)")
b2 = ax1.bar(x + w/2, enl_m, w, yerr=enl_s, capsize=3, color="#f58518", edgecolor="black", lw=0.7, label="Enlarged 10,000 (Sens@0.01% FPR)")

for bar, err in zip(b1, nat_s):
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + err + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
for bar, err in zip(b2, enl_s):
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + err + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl in methods_lf], rotation=22, ha="right")
ax1.set_ylim(0.55, 1.17)
ax1.set_ylabel("Macro Sensitivity (3-seed mean)")
ax1.set_title("(a) Extreme Low-FPR Screening (ESM-2 650M)", pad=10)
ax1.legend(loc="upper right", frameon=True, fontsize=11.0)
ax1.grid(axis="y", alpha=0.25)

dh5 = load("vista_round5_harder_n40_650M.json")
dn5 = load("vista_round5_nearmiss_n40_650M.json")

regimes_plot = [
    ("Hard-\nMatched", dh5["multiseed_macro"]["hard_matched"]),
    ("ID <= 20%", dh5["multiseed_macro"]["id_cap_020"]),
    ("Same-Clan\nNear-Miss", dn5["multiseed_macro"]["adv_near_miss_clan_only"]),
    ("UR50<90%\n+ Near-Miss", dn5["multiseed_macro"]["combined_low_leakage_near_miss"]),
    ("ID <= 20%\n+ Near-Miss", dn5["multiseed_macro"]["combined_id020_near_miss"]),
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
    ax2.errorbar(xr, ys, yerr=es, marker=mkr, ls=ls, lw=2.5, ms=7.5, color=col, capsize=3, label=lbl)

ax2.set_xticks(xr)
ax2.set_xticklabels([r[0] for r in regimes_plot])
ax2.set_ylim(0.68, 1.03)
ax2.set_ylabel("Macro AUROC (3-seed mean)")
ax2.set_title("(b) Basis Necessity Across Harder & Near-Miss Regimes", pad=10)
ax2.legend(loc="lower left", frameon=True)
ax2.grid(True, alpha=0.25)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig8_lowfpr_screening.pdf"), bbox_inches="tight")
plt.close(fig)

# ============================================================
# FIG 9 (polished): Homology/Structure + Attribution Suite
# ============================================================
dhom = load("vista_round4_homology_baselines_650M.json")
dattr = load("vista_round4_attribution_baselines_650M.json")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.1))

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
    ax1.text(r[1] + 0.008, i - h_bar/2, f"{r[1]:.4f}", va="center", fontsize=10.5, fontweight="bold")
    ax1.text(r[2] + 0.008, i + h_bar/2, f"{r[2]:.4f}", va="center", fontsize=10.5)
ax1.set_yticks(y)
ax1.set_yticklabels([r[0] for r in hom_rows])
ax1.invert_yaxis()
ax1.set_xlim(0.35, 1.13)
ax1.set_xlabel("Score (Hard-Matched 15-Family Split)")
ax1.set_title("(a) Homology & Structural Baselines vs. CAS-SAE", pad=28)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True)
ax1.grid(axis="x", alpha=0.25)

am = dattr["across_seeds"]["macro_exp3"]
attr_rows = [
    ("MaskedLM PLL (O(L))", am["MaskedLM_PLL"]["auroc"]["mean"], am["MaskedLM_PLL"]["auroc"]["std"], "#7f7f7f"),
    ("CAS-SAE Full (1-pass)", am["CAS_SAE_Full"]["auroc"]["mean"], am["CAS_SAE_Full"]["auroc"]["std"], "#1f77b4"),
    ("Attn MeanReceived", am["Attention_MeanReceived"]["auroc"]["mean"], am["Attention_MeanReceived"]["auroc"]["std"], "#2ca02c"),
    ("HMM Conservation", am["HMM_Conservation"]["auroc"]["mean"], am["HMM_Conservation"]["auroc"]["std"], "#ff7f0e"),
    ("Attention Rollout", am["Attention_Rollout"]["auroc"]["mean"], am["Attention_Rollout"]["auroc"]["std"], "#9467bd"),
    ("Gradient (GxI)", am["Gradient_Saliency_GxI"]["auroc"]["mean"], am["Gradient_Saliency_GxI"]["auroc"]["std"], "#8c564b"),
    ("Gradient (Norm)", am["Gradient_Saliency_Norm"]["auroc"]["mean"], am["Gradient_Saliency_Norm"]["auroc"]["std"], "#e377c2"),
    ("Occlusion Masking", am["Occlusion_Masking"]["auroc"]["mean"], am["Occlusion_Masking"]["auroc"]["std"], "#bcbd22"),
    ("InterPLM Contrastive", am["InterPLM_Contrastive"]["auroc"]["mean"], am["InterPLM_Contrastive"]["auroc"]["std"], "#d62728"),
]

ya = np.arange(len(attr_rows))
ax2.barh(ya, [r[1] for r in attr_rows], xerr=[r[2] for r in attr_rows], height=0.65,
         color=[r[3] for r in attr_rows], edgecolor="black", lw=0.7, capsize=3)
for i, r in enumerate(attr_rows):
    ax2.text(r[1] + r[2] + 0.010, i, f"{r[1]:.4f}", va="center", fontsize=11, fontweight="bold")
ax2.set_yticks(ya)
ax2.set_yticklabels([r[0] for r in attr_rows])
ax2.invert_yaxis()
ax2.set_xlim(0.45, 0.96)
ax2.set_xlabel("Macro Residue AUROC (584 proteins, 3 seeds)")
ax2.set_title("(b) Zero-Label Active-Site Attribution Suite", pad=28)
ax2.grid(axis="x", alpha=0.25)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig9_homology_and_attribution.pdf"), bbox_inches="tight")
plt.close(fig)
print("Polished fig8 and fig9.")
