#!/usr/bin/env python3
"""Generate LaTeX tables for the Round-3 15-family multiseed benchmark and the
removal-utility frontier directly from the result JSON files.

Usage (from the repository root):
  python src/make_round3_tables.py --multiseed results/round3_v2_multiseed_650M.json \
      --frontier results/round3_unlearning_frontier_650M.json --out-dir tables_round3
"""
import argparse
import json
from pathlib import Path

DET_NAMES = [
    ("Profile_HMM_pyhmmer", "Profile HMM (\\texttt{pyhmmer})"),
    ("ESM_kNN_Raw", "ESM $k$-NN (raw)"),
    ("ESM_kNN_Projected", "ESM $k$-NN (projected)"),
    ("Raw_Topq_MIL_Probe", "Raw Top-$q$ MIL probe"),
    ("Proj_Topq_MIL_Probe", "Projected Top-$q$ MIL probe"),
    ("Vanilla_SAE_Topq", "Vanilla Top-$K$ SAE (Top-$q$)"),
    ("CAS_SAE_LR", "CAS-SAE LR readout"),
    ("CAS_SAE_Contrastive", "\\textbf{CAS-SAE Contrastive (ours)}"),
]
ATTR_NAMES = [
    ("HMM_Conservation", "HMM conservation (profile HMM)"),
    ("RepNorm_Pos", "RepNorm ($\\|h_i\\|_2$)"),
    ("RepNorm_Flipped", "RepNorm sign-flipped ($-\\|h_i\\|_2$)"),
    ("AA_Propensity", "Amino-acid propensity"),
    ("LinearProbe_Saliency", "Linear-probe saliency"),
    ("Proj_Topq_MIL_Saliency", "Projected Top-$q$ MIL saliency"),
    ("Vanilla_SAE_Topq", "Vanilla Top-$K$ SAE (Top-$q$)"),
    ("CAS_SAE_PureSAE", "CAS-SAE PureSAE"),
    ("CAS_SAE_OrthEnergyOnly", "CAS-SAE OrthEnergyOnly"),
    ("CAS_SAE_Full", "\\textbf{CAS-SAE Full (ours)}"),
]
SEEDS = ["42", "43", "44"]
FAMNAME = {
    "globin": "Globin", "serine_protease": "Serine protease", "protein_kinase": "Protein kinase",
    "sdr_dehydrogenase": "SDR dehydrogenase", "thioredoxin": "Thioredoxin", "response_regulator": "Response regulator",
    "had_hydrolase": "HAD hydrolase", "metallophosphoesterase": "Metallophosphoesterase", "adh_zinc": "Zinc ADH",
    "nudix_hydrolase": "Nudix hydrolase", "gst_n": "GST N-terminal", "abhydrolase_1": "Alpha/beta hydrolase",
    "aldo_ket_red": "Aldo/keto reductase", "abc_tran": "ABC transporter", "acetyltransf_1": "Acetyltransferase",
}


def f4(x):
    return f"{x:.4f}"


def ms(stat, bold=False):
    s = f"{stat['mean']:.4f}"
    if stat["std"] > 0:
        s += f" $\\pm$ {stat['std']:.4f}"
    else:
        s += " $\\pm$ 0.0000"
    return f"\\textbf{{{s}}}" if bold else s


def ci(pair, signed=False):
    if signed:
        return f"[{pair[0]:+.4f}, {pair[1]:+.4f}]"
    return f"[{pair[0]:.4f}, {pair[1]:.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--multiseed", required=True)
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--out-dir", default="tables_round3")
    a = ap.parse_args()
    ms_ = json.loads(Path(a.multiseed).read_text())
    fr = json.loads(Path(a.frontier).read_text())
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    A = ms_["across_seeds"]

    # ---- Main detection table
    L = []
    L.append(r"\begin{tabular}{lcccccc}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{4}{c}{\textbf{Hard-matched negatives}} & \multicolumn{2}{c}{\textbf{Standard negatives}} \\")
    L.append(r"\cmidrule(lr){2-5} \cmidrule(lr){6-7}")
    L.append(r"Method & AUROC & AUPRC & Sens@1\%FPR & AUROC 95\% CI (seed 42) & AUROC & AUPRC \\")
    L.append(r"\midrule")
    for key, name in DET_NAMES:
        h = A["macro_exp1"]["hard_matched"][key]
        s = A["macro_exp1"]["standard"][key]
        b = key == "CAS_SAE_Contrastive"
        c42 = ms_["per_seed"]["42"]["macro_exp1"]["hard_matched"][key]["auroc_ci95"]
        L.append(f"{name} & {ms(h['auroc'], b)} & {ms(h['auprc'], b)} & {ms(h['sens_at_1pct_fpr'], b)} & {ci(c42)} & {ms(s['auroc'])} & {ms(s['auprc'])} \\\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{7}{l}{\emph{Paired difference, CAS-SAE Contrastive minus baseline (hard-matched): mean over seeds; seed-42 / 43 / 44 paired 95\% bootstrap CIs}} \\")
    for base, bname in [("Proj_Topq_MIL_Probe", "Projected Top-$q$ MIL probe"), ("Vanilla_SAE_Topq", "Vanilla Top-$K$ SAE (Top-$q$)"), ("Profile_HMM_pyhmmer", "Profile HMM (\\texttt{pyhmmer})")]:
        k = f"CAS_SAE_Contrastive_minus_{base}"
        cells = []
        for met in ["auroc", "auprc"]:
            mean = A["paired_diff_exp1"]["hard_matched"][k][met]["mean"]
            cis = "; ".join(ci(ms_["per_seed"][s]["paired_diff_exp1"]["hard_matched"][k][met]["diff_ci95"], True) for s in SEEDS)
            cells.append(f"{mean:+.4f} {cis}")
        L.append(f"\\quad vs.\\ {bname} & \\multicolumn{{3}}{{l}}{{$\\Delta$AUROC {cells[0]}}} & \\multicolumn{{3}}{{l}}{{$\\Delta$AUPRC {cells[1]}}} \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    (out / "tab_r3_detection.tex").write_text("\n".join(L) + "\n")

    # ---- Main attribution table
    L = []
    L.append(r"\begin{tabular}{lcccccc}")
    L.append(r"\toprule")
    L.append(r"Method & Residue AUROC & Residue AUPRC & Top-10\% enrich. & Prec@10 & $\Delta$AUROC [95\% CI], seed 42 & $\Delta$AUPRC [95\% CI], seed 42 \\")
    L.append(r"\midrule")
    for key, name in ATTR_NAMES:
        v = A["macro_exp3"][key]
        b = key == "CAS_SAE_Full"
        if key == "CAS_SAE_Full":
            dau = dpr = "---"
        else:
            k = f"CAS_SAE_Full_minus_{key}"
            pd_ = A["paired_diff_exp3"][k]
            c42 = ms_["per_seed"]["42"]["paired_diff_exp3"][k]
            dau = f"{c42['auroc']['diff']:+.4f} {ci(c42['auroc']['diff_ci95'], True)}"
            dpr = f"{c42['auprc']['diff']:+.4f} {ci(c42['auprc']['diff_ci95'], True)}"
        L.append(f"{name} & {ms(v['auroc'], b)} & {ms(v['auprc'], b)} & {v['top10_enrich']['mean']:.2f}$\\times$ & {v['prec_at_10']['mean']:.4f} & {dau} & {dpr} \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    (out / "tab_r3_attribution.tex").write_text("\n".join(L) + "\n")

    # ---- Frontier compact table
    rows = [
        ("CAS_SAE_After", "CAS-SAE (multi-layer) AUROC"),
        ("CAS_SAE_LastLayer_After", "CAS-SAE (last layer only) AUROC"),
        ("FrozenProbe_Linear_After", "Frozen linear probe AUROC"),
        ("FrozenProbe_Linear_SignInv", "Frozen linear probe, sign-invariant"),
        ("Refit_Linear_After", "Refit linear probe AUROC"),
        ("Fresh10_CAS_Strict", "Fresh 10-shot CAS-SAE AUROC"),
        ("LFD_Retention_Emp", "Empirical $\\rho_{\\mathrm{LFD}}$"),
        ("Dir_Retention_Thm3", "Directional retention $\\tilde\\rho_{\\mathrm{dir}}$ (Thm.~\\ref{thm:recovery})"),
        ("Utility_OtherFam_CAS_Frozen_AUROC", "Utility: other-family CAS-SAE AUROC"),
        ("Retain_Rep_Cosine", "Utility: retain-set representation cosine"),
    ]
    steps = fr["steps"]
    L = []
    L.append(r"\begin{tabular}{ll" + "c" * len(steps) + "}")
    L.append(r"\toprule")
    L.append("Unlearning & Metric & " + " & ".join(f"Step {s}" for s in steps) + r" \\")
    L.append(r"\midrule")
    for meth, mname in [("rmu", "RMU"), ("adaptive", "Adaptive LoRA")]:
        for i, (key, label) in enumerate(rows):
            vals = [fr["macro_trajectory"][meth][f"steps_{s}"][key] for s in steps]
            first = f"\\multirow{{{len(rows)}}}{{*}}{{{mname}}}" if i == 0 else ""
            cells = [f"{v:.4f}" for v in vals]
            if key == "CAS_SAE_After":
                cells = [f"\\textbf{{{c}}}" for c in cells]
            L.append(f"{first} & {label} & " + " & ".join(cells) + r" \\")
        if meth == "rmu":
            L.append(r"\midrule")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    (out / "tab_r3_frontier.tex").write_text("\n".join(L) + "\n")

    # ---- Appendix: per-family accession / identity table
    pm = ms_["protocol_metadata"]
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"Family & Pfam & Train pos. & Test remote pos. & Annotated test & Max train--test identity & Test kingdoms \\", r"\midrule"]
    for fam, v in pm["families"].items():
        kg = ", ".join(f"{k} {n}" for k, n in sorted(v["test_kingdoms"].items(), key=lambda t: -t[1]))
        L.append(f"{FAMNAME.get(fam, fam)} & \\texttt{{{v['pfam']}}} & {v['n_train_pos']} & {v['n_test_remote_pos']} & {v['n_test_remote_annotated']} & {v['max_train_test_identity']:.4f} & {kg} \\\\")
    t = pm["totals"]
    L.append(r"\midrule")
    L.append(f"\\textbf{{Total (15 families)}} & & {t['train_positives']} & {t['test_remote_positives']} & {t['test_remote_annotated']} & {pm['identity']['observed_max_over_families']:.4f} & \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    (out / "tab_r3_family_protocol.tex").write_text("\n".join(L) + "\n")

    # ---- Appendix: negative suites
    L = [r"\begin{tabular}{lccccc}", r"\toprule",
         r"Negative suite & Count & Length mean $\pm$ SD & Kingdoms & Annotated frac. & AA $L_1$ vs.\ test positives \\", r"\midrule"]
    for key, name in [("train_negatives", "Train negatives"), ("standard_test_negatives", "Standard test negatives"), ("hard_matched_test_negatives", "Hard-matched test negatives")]:
        v = pm["negatives"][key]
        kg = ", ".join(f"{k} {n}" for k, n in sorted(v["kingdoms"].items(), key=lambda t: -t[1]))
        aa = f"{v['aa_l1_vs_test_remote_positives']:.4f}" if "aa_l1_vs_test_remote_positives" in v else "---"
        L.append(f"{name} & {v['count']} & {v['length_mean']:.2f} $\\pm$ {v['length_std']:.2f} & {kg} & {v['annotated_fraction']:.4f} & {aa} \\\\")
    p = pm["test_remote_positives_distribution"]
    kg = ", ".join(f"{k} {n}" for k, n in sorted(p["kingdoms"].items(), key=lambda t: -t[1]))
    L.append(f"Test remote positives (reference) & {p['count']} & {p['length_mean']:.2f} $\\pm$ {p['length_std']:.2f} & {kg} & {p['annotated_fraction']:.4f} & --- \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    (out / "tab_r3_negatives.tex").write_text("\n".join(L) + "\n")

    # ---- Appendix: factorial ablation (hard-matched and standard), 3 seeds
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Hard-matched} & \multicolumn{2}{c}{Standard} \\",
         r"\cmidrule(lr){4-5} \cmidrule(lr){6-7}",
         r"Projection & Pooling & Representation & AUROC & AUPRC & AUROC & AUPRC \\", r"\midrule"]
    for pflag in (0, 1):
        for pool in ("mean", "topq"):
            for rep in ("raw", "pca", "sae"):
                key = f"Fac_proj{pflag}_{pool}_{rep}"
                h = A["macro_exp1"]["hard_matched"][key]
                s = A["macro_exp1"]["standard"][key]
                L.append(f"{'none' if pflag == 0 else 'nuisance-orthogonal'} & {'mean' if pool == 'mean' else 'Top-$q$'} & {rep.upper() if rep != 'sae' else 'SAE'} & {ms(h['auroc'])} & {ms(h['auprc'])} & {ms(s['auroc'])} & {ms(s['auprc'])} \\\\")
    L.append(r"\midrule")
    for key, name in [("CAS_SAE_Contrastive", "\\textbf{CAS-SAE Contrastive (ours)}")]:
        h = A["macro_exp1"]["hard_matched"][key]
        s = A["macro_exp1"]["standard"][key]
        L.append(f"\\multicolumn{{3}}{{l}}{{{name}}} & {ms(h['auroc'], True)} & {ms(h['auprc'], True)} & {ms(s['auroc'])} & {ms(s['auprc'])} \\\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    (out / "tab_r3_factorial.tex").write_text("\n".join(L) + "\n")

    # ---- Appendix: paired differences per seed, both splits, detection + attribution
    L = [r"\begin{tabular}{lllccc}", r"\toprule",
         r"Comparison & Split & Metric & Seed 42 & Seed 43 & Seed 44 \\", r"\midrule"]
    for sp, spn in [("hard_matched", "Hard-matched"), ("standard", "Standard")]:
        for base in ["Proj_Topq_MIL_Probe", "Vanilla_SAE_Topq", "Profile_HMM_pyhmmer"]:
            k = f"CAS_SAE_Contrastive_minus_{base}"
            for met, mn in [("auroc", "AUROC"), ("auprc", "AUPRC"), ("sens_at_1pct_fpr", "Sens@1\\%FPR")]:
                cells = []
                for s in SEEDS:
                    e = ms_["per_seed"][s]["paired_diff_exp1"][sp][k][met]
                    cells.append(f"{e['diff']:+.4f} {ci(e['diff_ci95'], True)}")
                L.append(f"CAS-SAE $-$ {base.replace('_', ' ')} & {spn} & {mn} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    for base, _ in ATTR_NAMES:
        if base == "CAS_SAE_Full":
            continue
        k = f"CAS_SAE_Full_minus_{base}"
        for met, mn in [("auroc", "AUROC"), ("auprc", "AUPRC")]:
            cells = []
            for s in SEEDS:
                e = ms_["per_seed"][s]["paired_diff_exp3"][k][met]
                cells.append(f"{e['diff']:+.4f} {ci(e['diff_ci95'], True)}")
            L.append(f"CAS-SAE Full $-$ {base.replace('_', ' ')} & Attribution & {mn} & " + " & ".join(cells) + r" \\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    (out / "tab_r3_paired_all.tex").write_text("\n".join(L) + "\n")

    # ---- Appendix: full frontier
    keys = [k for k in fr["macro_trajectory"]["rmu"]["steps_0"] if not k.endswith("_std")]
    L = [r"\begin{tabular}{ll" + "c" * len(steps) + "}", r"\toprule",
         "Unlearning & Metric & " + " & ".join(f"Step {s}" for s in steps) + r" \\", r"\midrule"]
    for meth, mname in [("rmu", "RMU"), ("adaptive", "Adaptive LoRA")]:
        for i, key in enumerate(keys):
            first = f"\\multirow{{{len(keys)}}}{{*}}{{{mname}}}" if i == 0 else ""
            vals = []
            for s in steps:
                t = fr["macro_trajectory"][meth][f"steps_{s}"]
                vals.append(f"{t[key]:.4f} $\\pm$ {t.get(key + '_std', 0.0):.4f}")
            L.append(f"{first} & {key.replace('_', ' ')} & " + " & ".join(vals) + r" \\")
        if meth == "rmu":
            L.append(r"\midrule")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    (out / "tab_r3_frontier_full.tex").write_text("\n".join(L) + "\n")
    print("wrote tables to", out)


if __name__ == "__main__":
    main()
