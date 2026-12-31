"""Merge per-seed BioAudit-Safe Round-10 650M test JSONs locally."""
import argparse
import json
from pathlib import Path

import numpy as np

EXP3_METRICS = ["auroc", "auprc", "top10_enrich", "prec_at_10", "prec_at_10pct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = [json.loads(Path(p).read_text()) for p in args.inputs]
    runs.sort(key=lambda r: r["seed"])
    seeds = [r["seed"] for r in runs]
    methods = runs[0]["methods"]
    winner = runs[0]["selected_candidate"]

    macro_3seed = {}
    for m in methods:
        macro_3seed[m] = {}
        for k in EXP3_METRICS:
            vals = [r["macro"][m][k] for r in runs]
            macro_3seed[m][f"{k}_mean"] = round(float(np.mean(vals)), 4)
            macro_3seed[m][f"{k}_std"] = round(float(np.std(vals, ddof=0)), 4)
            macro_3seed[m][f"{k}_per_seed"] = [round(float(v), 4) for v in vals]

    paired_keys = [k for k in runs[0].keys() if k.startswith("paired_vs_")]
    paired_3seed = {}
    for pk in paired_keys:
        paired_3seed[pk] = {}
        for cmp_key in runs[0][pk]:
            paired_3seed[pk][cmp_key] = {}
            for k in EXP3_METRICS:
                diffs = [r[pk][cmp_key][k]["diff"] for r in runs]
                pos_cnt = sum(1 for r in runs if r[pk][cmp_key][k]["ci_excludes_zero_pos"])
                neg_cnt = sum(1 for r in runs if r[pk][cmp_key][k]["ci95"][1] < 0.0)
                paired_3seed[pk][cmp_key][k] = {
                    "diff_mean": round(float(np.mean(diffs)), 4),
                    "diff_per_seed": [round(float(d), 4) for d in diffs],
                    "ci_excludes_zero_pos_seeds": f"{pos_cnt}/{len(runs)}",
                    "ci_excludes_zero_neg_seeds": f"{neg_cnt}/{len(runs)}",
                    "ci95_per_seed": [r[pk][cmp_key][k]["ci95"] for r in runs],
                }

    out_obj = {
        "experiment": "BioAudit-Safe Round-10 Gated Supervised Attribution (650M, 3-Seed Merged)",
        "model": runs[0]["model"],
        "seeds": seeds,
        "selected_candidate": winner,
        "audit_layers": runs[0]["audit_layers"],
        "n_families_valid": runs[0]["n_families_valid"],
        "n_annotated_remote_total": runs[0]["n_annotated_remote_total"],
        "methods": methods,
        "macro_3seed": macro_3seed,
        **paired_3seed,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"Merged {len(runs)} seeds (winner={winner}) -> {args.out}")
    for m in methods:
        s = macro_3seed[m]
        print(f"  {m:24s} AUPRC={s['auprc_mean']:.4f}+/-{s['auprc_std']:.4f} AUROC={s['auroc_mean']:.4f} Enr@10={s['top10_enrich_mean']:.3f}x P@10={s['prec_at_10_mean']:.4f}")


if __name__ == "__main__":
    main()
