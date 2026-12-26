#!/usr/bin/env python3
"""Minimum Working Example (MWE) for BioAudit-Safe (CAS-SAE).

Runs the full 3-experiment BioAudit-Safe pipeline (Exp 1 remote-homolog detection,
Exp 2 multi-rank erasure & Theorem 2/3 verification, Exp 3 active-site attribution)
on the bundled benign Swiss-Prot sample dataset (data/sample_twilight.json) using
ESM-2 8M (facebook/esm2_t6_8M_UR50D), then validates all output metrics.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def validate_results(report: dict) -> list[str]:
    errors = []
    required_top = [
        "version",
        "model",
        "audit_layers",
        "macro_exp1_auroc",
        "macro_exp2_multirank_erasure",
        "macro_exp3_interpretability",
        "per_family_exp1",
        "per_family_exp2",
        "per_family_exp3",
    ]
    for key in required_top:
        if key not in report:
            errors.append(f"Missing top-level key: {key}")
    if errors:
        return errors

    exp1 = report["macro_exp1_auroc"]
    for method in ["CAS_SAE_Ours", "MeanPool_Linear", "Vanilla_TopK_SAE"]:
        val = exp1.get(method)
        if val is None or not math.isfinite(val) or not (0.0 <= val <= 1.0):
            errors.append(f"Invalid Exp 1 AUROC for {method}: {val}")

    exp2 = report["macro_exp2_multirank_erasure"]
    for rk in ["rank_1", "rank_2", "rank_4", "rank_8"]:
        if rk not in exp2:
            errors.append(f"Missing Exp 2 rank: {rk}")
            continue
        row = exp2[rk]
        for metric in [
            "Linear_After",
            "CAS_SAE_After",
            "LFD_Retention_Emp",
            "LFD_Bound_Thm2",
            "Adv_Recovery_10shot",
            "Adv_Recovery_CAS_10shot",
        ]:
            val = row.get(metric)
            if val is None or not math.isfinite(val) or not (0.0 <= val <= 1.0001):
                errors.append(f"Invalid Exp 2 {rk}.{metric}: {val}")
        if row["LFD_Retention_Emp"] + 1e-6 < row["LFD_Bound_Thm2"]:
            errors.append(
                f"Theorem 2 bound violated at {rk}: emp={row['LFD_Retention_Emp']} < bound={row['LFD_Bound_Thm2']}"
            )

    exp3 = report["macro_exp3_interpretability"]
    for metric in ["CAS_SAE_AUROC", "RepNorm_AUROC", "VanillaSAE_AUROC", "LinearProbe_AUROC"]:
        val = exp3.get(metric)
        if val is None or not math.isfinite(val) or not (0.0 <= val <= 1.0):
            errors.append(f"Invalid Exp 3 {metric}: {val}")
    for metric in ["CAS_SAE_Top10_Enrich", "RepNorm_Top10_Enrich", "VanillaSAE_Top10_Enrich", "LinearProbe_Top10_Enrich"]:
        val = exp3.get(metric)
        if val is None or not math.isfinite(val) or val < 0.0:
            errors.append(f"Invalid Exp 3 {metric}: {val}")

    return errors


def main():
    ap = argparse.ArgumentParser(description="Run and validate the BioAudit-Safe MWE.")
    ap.add_argument("--data", default="data/sample_twilight.json", help="Sample dataset JSON")
    ap.add_argument("--model", default="facebook/esm2_t6_8M_UR50D", help="HuggingFace ESM-2 model ID")
    ap.add_argument("--sae_epochs", type=int, default=3, help="SAE training epochs for fast MWE")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--out", default="results/mwe_results.json", help="Output JSON path")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent
    data_path = (repo_root / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    out_path = (repo_root / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    run_script = repo_root / "src" / "run_pilot.py"

    cmd = [
        sys.executable,
        str(run_script),
        "--data", str(data_path),
        "--model", args.model,
        "--sae_epochs", str(args.sae_epochs),
        "--seed", str(args.seed),
        "--out", str(out_path),
    ]
    print(f"[MWE] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        print(f"[MWE] FAILED: run_pilot.py exited with code {proc.returncode}", file=sys.stderr)
        sys.exit(proc.returncode)

    report = json.loads(out_path.read_text())
    errors = validate_results(report)
    if errors:
        print("[MWE] VALIDATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)

    exp1 = report["macro_exp1_auroc"]
    exp2_r8 = report["macro_exp2_multirank_erasure"]["rank_8"]
    exp3 = report["macro_exp3_interpretability"]

    print("\n" + "=" * 68)
    print("BioAudit-Safe MWE Validation Summary (PASSED)")
    print("=" * 68)
    print(f"Model         : {report['model']} (layers {report['audit_layers']})")
    print(f"Device / Time : {report['device']} / {report['elapsed_sec']}s")
    print(f"Exp 1 AUROC   : CAS-SAE = {exp1['CAS_SAE_Ours']:.4f} | Linear = {exp1['MeanPool_Linear']:.4f} | Vanilla SAE = {exp1['Vanilla_TopK_SAE']:.4f}")
    print(f"Exp 2 (r=8)   : CAS-SAE After = {exp2_r8['CAS_SAE_After']:.4f} | Linear After = {exp2_r8['Linear_After']:.4f}")
    print(f"Exp 2 Thm 2   : LFD Emp = {exp2_r8['LFD_Retention_Emp']:.4f} >= Bound = {exp2_r8['LFD_Bound_Thm2']:.4f}")
    print(f"Exp 2 10-Shot : CAS-SAE = {exp2_r8['Adv_Recovery_CAS_10shot']:.4f} | Linear = {exp2_r8['Adv_Recovery_10shot']:.4f}")
    print(f"Exp 3 Sites   : CAS-SAE AUROC = {exp3['CAS_SAE_AUROC']:.4f} (Top-10% Enrich = {exp3['CAS_SAE_Top10_Enrich']:.2f}x)")
    print("=" * 68)


if __name__ == "__main__":
    main()
