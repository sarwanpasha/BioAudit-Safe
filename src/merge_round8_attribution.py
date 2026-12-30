"""Merge per-seed Round-8 650M attribution JSONs into canonical 3-seed summary JSON."""
import argparse
import json
from pathlib import Path
import numpy as np

METRICS = ["auroc", "auprc", "top10_enrich", "prec_at_10", "prec_at_10pct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="Comma-separated per-seed JSON paths")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths = [Path(p.strip()) for p in args.inputs.split(",") if p.strip()]
    seed_data = [json.loads(p.read_text()) for p in paths]
    seeds = [d["seed"] for d in seed_data]
    methods = seed_data[0]["methods"]

    macro_agg = {}
    for m in methods:
        macro_agg[m] = {}
        for k in METRICS:
            vals = [d["macro"][m][k] for d in seed_data]
            macro_agg[m][f"{k}_mean"] = round(float(np.mean(vals)), 4)
            macro_agg[m][f"{k}_std"] = round(float(np.std(vals, ddof=0)), 4)
            macro_agg[m][f"{k}_per_seed"] = vals

    def agg_paired(key):
        out = {}
        for comp in seed_data[0][key].keys():
            out[comp] = {}
            for k in METRICS:
                diffs = [d[key][comp][k]["diff"] for d in seed_data]
                pos_cnt = sum(1 for d in seed_data if d[key][comp][k]["ci_excludes_zero_pos"])
                out[comp][k] = {
                    "diff_mean": round(float(np.mean(diffs)), 4),
                    "diff_std": round(float(np.std(diffs, ddof=0)), 4),
                    "ci_excludes_zero_pos_seeds": f"{pos_cnt}/{len(seed_data)}",
                    "per_seed": [d[key][comp][k] for d in seed_data],
                }
        return out

    merged = {
        "experiment": seed_data[0]["experiment"],
        "model": seed_data[0]["model"],
        "seeds": seeds,
        "audit_layers": seed_data[0]["audit_layers"],
        "frozen_design": seed_data[0]["frozen_design"],
        "n_families_valid": seed_data[0]["n_families_valid"],
        "n_annotated_remote_total": seed_data[0]["n_annotated_remote_total"],
        "methods": methods,
        "macro_3seed": macro_agg,
        "paired_vs_MaskedLM_PLL": agg_paired("paired_vs_MaskedLM_PLL"),
        "paired_vs_HMM_Conservation": agg_paired("paired_vs_HMM_Conservation"),
        "paired_vs_TrainSup_ESM2_Hidden_Std": agg_paired("paired_vs_TrainSup_ESM2_Hidden_Std"),
        "paired_vs_TrainSup_ESM2_Motif_Std": agg_paired("paired_vs_TrainSup_ESM2_Motif_Std"),
        "per_seed": {str(d["seed"]): {k: v for k, v in d.items() if k != "per_protein_raw"} for d in seed_data},
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out_p) + ".tmp")
    tmp.write_text(json.dumps(merged, indent=2))
    tmp.replace(out_p)

    print("=== ROUND 8 3-SEED MACRO SUMMARY ===")
    for m in methods:
        s = macro_agg[m]
        print(
            f"  {m:32s} AUPRC={s['auprc_mean']:.4f}±{s['auprc_std']:.4f} "
            f"AUROC={s['auroc_mean']:.4f}±{s['auroc_std']:.4f} "
            f"Enr@10={s['top10_enrich_mean']:.3f}x±{s['top10_enrich_std']:.3f} "
            f"P@10={s['prec_at_10_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
