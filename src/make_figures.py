#!/usr/bin/env python3
"""Generate publication-grade ICML figures and LaTeX tables from BioAudit-Safe JSON results."""
import argparse, json
from pathlib import Path
import numpy as np

def load_results(paths):
    out = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        label = d["model"].split("/")[-1]
        out[label] = d
    return out

def write_latex_tables(results, out_dir: Path):
    lines = []
    lines.append("% Auto-generated BioAudit-Safe ICML LaTeX Tables\n")
    # Table 1: Exp 1 Cross-Kingdom <30% Remote-Homolog Macro AUROC across model scales
    models = list(results.keys())
    methods = list(next(iter(results.values()))["macro_exp1_auroc"].keys())
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Cross-kingdom $<30\\%$ sequence-identity remote-homolog detection (Macro AUROC across 6 UniProt Swiss-Prot Pfam superfamilies).}")
    lines.append("\\label{tab:exp1}")
    lines.append("\\begin{tabular}{l" + "c"*len(models) + "}")
    lines.append("\\toprule")
    lines.append("Method & " + " & ".join(m.replace("_", "\\_") for m in models) + " \\\\")
    lines.append("\\midrule")
    for m in methods:
        vals = []
        for mod in models:
            v = results[mod]["macro_exp1_auroc"].get(m, float("nan"))
            best = max(results[mod]["macro_exp1_auroc"].values())
            s = f"\\textbf{{{v:.4f}}}" if abs(v - best) < 1e-6 else f"{v:.4f}"
            vals.append(s)
        lines.append(f"{m.replace('_', ' ')} & " + " & ".join(vals) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}\n")

    # Table 2: Exp 2 Multi-Rank Erasure & Theorem 2 Bound (using largest available model)
    main_mod = models[-1]
    e2 = results[main_mod]["macro_exp2_multirank_erasure"]
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append(f"\\caption{{Multi-rank orthogonal concept erasure on {main_mod.replace('_', '\\_')}: Linear probe collapse vs. CAS-SAE persistence and Theorem 2 lower bound.}}")
    lines.append("\\label{tab:exp2}")
    lines.append("\\begin{tabular}{cccccc}")
    lines.append("\\toprule")
    lines.append("Rank $k$ & Linear After & CAS-SAE After & Empirical $\\rho_{\\mathrm{LFD}}$ & Thm 2 Bound & 10-Shot CAS Rec. \\\\")
    lines.append("\\midrule")
    for rk in ["rank_1", "rank_2", "rank_4", "rank_8"]:
        r = e2[rk]
        knum = rk.split("_")[1]
        rec = r.get("Adv_Recovery_CAS_10shot", r.get("Adv_Recovery_10shot", 0.0))
        lines.append(f"{knum} & {r['Linear_After']:.4f} & \\textbf{{{r['CAS_SAE_After']:.4f}}} & {r['LFD_Retention_Emp']:.4f} & {r['LFD_Bound_Thm2']:.4f} & {rec:.4f} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}\n")

    # Table 3: Exp 3 Zero-Label UniProt Active-Site Interpretability
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Zero-label UniProt active/binding-site attribution on $<30\\%$ remote homologs (Macro Residue AUROC and Top-10\\% Enrichment).}")
    lines.append("\\label{tab:exp3}")
    lines.append("\\begin{tabular}{l" + "cc"*len(models) + "}")
    lines.append("\\toprule")
    lines.append("Method & " + " & ".join(f"{m.replace('_', '\\_')} AUROC & Top-10\\%" for m in models) + " \\\\")
    lines.append("\\midrule")
    for label, ak, ek in [
        ("RepNorm ($\\|h_i\\|_2$)", "RepNorm_AUROC", "RepNorm_Top10_Enrich"),
        ("Linear Probe ($h_i \\cdot w$)", "LinearProbe_AUROC", "LinearProbe_Top10_Enrich"),
        ("Vanilla TopK SAE", "VanillaSAE_AUROC", "VanillaSAE_Top10_Enrich"),
        ("\\textbf{CAS-SAE (Ours)}", "CAS_SAE_AUROC", "CAS_SAE_Top10_Enrich"),
    ]:
        row = []
        for mod in models:
            e3 = results[mod]["macro_exp3_interpretability"]
            row.append(f"{e3[ak]:.4f}")
            row.append(f"{e3[ek]:.2f}$\\times$")
        lines.append(f"{label} & " + " & ".join(row) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}\n")

    (out_dir / "icml_tables.tex").write_text("\n".join(lines))
    print(f"Wrote {out_dir / 'icml_tables.tex'}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out-dir", default="paper_artifacts")
    ap.add_argument("--figures", action="store_true", help="Also regenerate the paper figures with enlarged fonts")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(args.inputs)
    write_latex_tables(results, out_dir)
    if args.figures:
        import runpy
        runpy.run_path(str(Path(__file__).with_name("generate_figures.py")), run_name="__main__")

if __name__ == "__main__":
    main()
