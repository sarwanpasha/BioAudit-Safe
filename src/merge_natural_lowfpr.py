#!/usr/bin/env python
"""Local 3-seed merge for deployable low-FPR screening on natural hard negatives and
UniRef50 leakage-controlled strata (BioAudit-Safe / CAS-SAE).

Wraps the pre-registered merge implementation (src/merge_natural_lowfpr_leakage.py) and adds
the calibrated-threshold analysis at all three operating points (1%, 0.1%, 0.01% target FPR)
for each pre-registered calibration regime, plus an inventory of the per-seed .npz contents.

Usage (from the repository root):
  python src/merge_natural_lowfpr.py \
      --npz_files results/natural_lowfpr_leakage_650M_seed42_scores.npz,results/natural_lowfpr_leakage_650M_seed43_scores.npz,results/natural_lowfpr_leakage_650M_seed44_scores.npz \
      --out results/natural_lowfpr_leakage_merged_650M.json
The output file is never overwritten: the script aborts if it already exists.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import merge_natural_lowfpr_leakage as base  # noqa: E402
import fast_rank_metrics as fast  # noqa: E402

_ORIG_EVAL = base.eval_roc_pool_one_seed


def _fast_eval_roc_pool_one_seed(fams, pos_scores_by_m, neg_scores_by_m, n_boot, seed, min_pos_for_restricted=5):
    """Same computation as base.eval_roc_pool_one_seed, with the bootstrap draws evaluated
    through multiplicity-weighted ranking curves (identical to sklearn on the resampled
    arrays, including roc_curve's drop_intermediate rule). Point estimates, the bootstrap
    index stream (same RandomState seeding and draw order) and all aggregation are unchanged."""
    if n_boot <= 0:
        return _ORIG_EVAL(fams, pos_scores_by_m, neg_scores_by_m, n_boot, seed, min_pos_for_restricted)
    saved = (base.roc_auc_score, base.average_precision_score, base.sens_at_fpr)
    state = {"boot": False}
    cache = {}

    # Point estimates (before the bootstrap loop) use the original sklearn calls; bootstrap
    # draws are intercepted below by replacing the per-draw loop with weighted evaluation.
    out = _ORIG_EVAL(fams, pos_scores_by_m, neg_scores_by_m, 0, seed, min_pos_for_restricted)

    active_fams = [f for f in fams if len(pos_scores_by_m[base.METHODS[0]][f]) > 0]
    n_neg = neg_scores_by_m[base.METHODS[0]].shape[1]
    fam_to_idx = {f: i for i, f in enumerate(fams)}
    if not active_fams or n_neg == 0:
        return out
    active_pos_n = [len(pos_scores_by_m[base.METHODS[0]][f]) for f in active_fams]
    rng = np.random.RandomState(seed + 101)
    boots = [base.clustered_boot_indices(active_pos_n, n_neg, rng) for _ in range(n_boot)]

    draws_macro = {m: {mn: [] for mn in base.METRIC_NAMES} for m in base.METHODS}
    draws_worst = {m: {mn: [] for mn in base.METRIC_NAMES} for m in base.METHODS}
    for m in base.METHODS:
        layouts = []
        for f in active_fams:
            fi = fam_to_idx[f]
            layouts.append(fast.WeightedFamilyScores(
                np.asarray(pos_scores_by_m[m][f], dtype=np.float64),
                np.asarray(neg_scores_by_m[m][fi], dtype=np.float64)))
        for pos_idx, neg_idx in boots:
            bm = {mn: [] for mn in base.METRIC_NAMES}
            for ai in range(len(active_fams)):
                r = layouts[ai].metrics(pos_idx[ai], neg_idx)
                for mn in base.METRIC_NAMES:
                    bm[mn].append(r[mn])
            for mn in base.METRIC_NAMES:
                draws_macro[m][mn].append(float(np.mean(bm[mn])))
                draws_worst[m][mn].append(float(np.min(bm[mn])))
        entry = out["methods"][m]
        entry["macro_ci95"] = {
            mn: [round(float(np.percentile(draws_macro[m][mn], 2.5)), 4),
                 round(float(np.percentile(draws_macro[m][mn], 97.5)), 4)]
            for mn in base.METRIC_NAMES}
        entry["worst_family_ci95"] = {
            mn: [round(float(np.percentile(draws_worst[m][mn], 2.5)), 4),
                 round(float(np.percentile(draws_worst[m][mn], 97.5)), 4)]
            for mn in base.METRIC_NAMES}

    for m in base.METHODS:
        if m == "CAS_SAE_Contrastive":
            continue
        out["paired_CAS_minus_baseline"][m] = {}
        for mn in base.METRIC_NAMES:
            d_mac = np.asarray(draws_macro["CAS_SAE_Contrastive"][mn]) - np.asarray(draws_macro[m][mn])
            pt_mac = out["methods"]["CAS_SAE_Contrastive"]["macro"][mn] - out["methods"][m]["macro"][mn]
            d_wst = np.asarray(draws_worst["CAS_SAE_Contrastive"][mn]) - np.asarray(draws_worst[m][mn])
            pt_wst = out["methods"]["CAS_SAE_Contrastive"]["worst_family"][mn] - out["methods"][m]["worst_family"][mn]
            out["paired_CAS_minus_baseline"][m][mn] = {
                "macro_diff": round(float(pt_mac), 4),
                "macro_ci95": [round(float(np.percentile(d_mac, 2.5)), 4),
                               round(float(np.percentile(d_mac, 97.5)), 4)],
                "worst_diff": round(float(pt_wst), 4),
                "worst_ci95": [round(float(np.percentile(d_wst, 2.5)), 4),
                               round(float(np.percentile(d_wst, 97.5)), 4)],
            }
    return out


base.eval_roc_pool_one_seed = _fast_eval_roc_pool_one_seed

METHODS = base.METHODS
CAL_TARGETS = [0.01, 0.001, 0.0001]


def npz_inventory(path):
    z = np.load(path, allow_pickle=False)
    groups = {}
    for k in z.files:
        a = z[k]
        prefix = k.split("__")[0] if "__" in k else k
        groups.setdefault(prefix, []).append({"key": k, "shape": list(a.shape), "dtype": str(a.dtype)})
    ident_like = [k for k in z.files if any(t in k.lower() for t in ("identity", "gid", "stratum", "strata", "uniref", "leak"))]
    pos_acc = [k for k in z.files if "pos" in k and "acc" in k]
    return {
        "file": os.path.basename(path),
        "n_keys": len(z.files),
        "keys_by_group": {g: len(v) for g, v in groups.items()},
        "metadata_keys": {d["key"]: d for g, v in groups.items() for d in v if "__" not in d["key"]},
        "identity_or_stratum_keys": ident_like,
        "positive_accession_keys": pos_acc,
    }


def calibrated_points(fams, pos_by_m, neg_by_m, cal_by_m, rule_fn):
    out = {}
    for m in METHODS:
        out[m] = {}
        for alpha in CAL_TARGETS:
            sens_l, fpr_l, cal_l, per_fam = [], [], [], {}
            for fi, f in enumerate(fams):
                thr, cal_fpr = rule_fn(cal_by_m[m][fi], alpha)
                sp = np.asarray(pos_by_m[m][f], dtype=np.float64)
                sn = np.asarray(neg_by_m[m][fi], dtype=np.float64)
                sens = float(np.mean(sp >= thr))
                rfpr = float(np.mean(sn >= thr))
                sens_l.append(sens); fpr_l.append(rfpr); cal_l.append(cal_fpr)
                per_fam[f] = {"threshold": float(thr), "calibration_fpr": cal_fpr,
                              "test_sensitivity": sens, "realized_test_fpr": rfpr}
            ms, mf = float(np.mean(sens_l)), float(np.mean(fpr_l))
            ws, wf = float(np.min(sens_l)), float(np.max(fpr_l))
            out[m][f"target_fpr_{alpha:g}"] = {
                "target_fpr": alpha,
                "macro_calibration_fpr": float(np.mean(cal_l)),
                "macro_test_sensitivity": ms,
                "worst_family_test_sensitivity": ws,
                "worst_family_sens_name": fams[int(np.argmin(sens_l))],
                "macro_realized_test_fpr": mf,
                "worst_family_realized_test_fpr": wf,
                "worst_family_fpr_name": fams[int(np.argmax(fpr_l))],
                "realized_to_target_fpr_ratio": mf / alpha,
                "ppv_at_assumed_prevalence_macro": {f"prev_{p:g}": base.compute_ppv(ms, mf, p) for p in base.PPV_PREVALENCES},
                "ppv_at_assumed_prevalence_worst_family": {f"prev_{p:g}": base.compute_ppv(ws, wf, p) for p in base.PPV_PREVALENCES},
                "per_family": per_fam,
            }
    return out


def agg_cal(per_seed, seeds):
    agg = {}
    fields = ["macro_calibration_fpr", "macro_test_sensitivity", "worst_family_test_sensitivity",
              "macro_realized_test_fpr", "worst_family_realized_test_fpr", "realized_to_target_fpr_ratio"]
    for m in METHODS:
        agg[m] = {}
        for alpha in CAL_TARGETS:
            key = f"target_fpr_{alpha:g}"
            agg[m][key] = {}
            for fld in fields:
                vals = [per_seed[str(s)][m][key][fld] for s in seeds]
                agg[m][key][fld] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "per_seed": vals}
            for pk in ("ppv_at_assumed_prevalence_macro", "ppv_at_assumed_prevalence_worst_family"):
                agg[m][key][pk] = {}
                for p in base.PPV_PREVALENCES:
                    vals = [per_seed[str(s)][m][key][pk][f"prev_{p:g}"] for s in seeds]
                    agg[m][key][pk][f"prev_{p:g}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "per_seed": vals}
    return agg


def round_floats(o, nd=6):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: round_floats(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [round_floats(v, nd) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--natural_pool", default="data/bioaudit_natural_hard_negatives_10k.json")
    ap.add_argument("--leakage_json", default="results/vista_round4_leakage_utility_safety_650M.json")
    ap.add_argument("--preregistration", default="results/natural_lowfpr_leakage_preregistration.json")
    ap.add_argument("--npz_files", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", default="results/natural_lowfpr_leakage_merged_650M.json")
    args = ap.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing {out_path}")
    t0 = time.time()
    npz_paths = [p.strip() for p in args.npz_files.split(",") if p.strip()]

    # 1) Pre-registered merge (ROC metrics, sub-pools, calibration regimes, bootstrap, leakage strata).
    with tempfile.TemporaryDirectory() as td:
        tmp_out = Path(td) / "base_merge.json"
        # Run the pre-registered merge in-process so the fast (numerically equivalent)
        # bootstrap evaluation patched into base.eval_roc_pool_one_seed is used.
        saved_argv = sys.argv
        sys.argv = [str(Path(base.__file__).resolve()),
                    "--data", args.data, "--natural_pool", args.natural_pool,
                    "--leakage_json", args.leakage_json, "--npz_files", ",".join(npz_paths),
                    "--n_boot", str(args.n_boot), "--out", str(tmp_out)]
        try:
            base.main()
        finally:
            sys.argv = saved_argv
        merged = json.loads(tmp_out.read_text())

    loaded = [np.load(p, allow_pickle=False) for p in npz_paths]
    seeds = [int(z["seed"][0]) for z in loaded]
    fams = [str(x) for x in loaded[0]["families"]]

    # 2) Calibrated thresholds at 1%, 0.1%, 0.01% target FPR for each calibration regime.
    regimes = [
        ("train_bg_260_empirical", "tr_neg", base.calibrate_empirical),
        ("natural_cal_2000_empirical", "cal_neg", base.calibrate_empirical),
        ("natural_cal_2000_split_conformal", "cal_neg", base.calibrate_split_conformal),
    ]
    cal_ext = {}
    for cname, ckey, cfn in regimes:
        ps = {}
        for z, s in zip(loaded, seeds):
            pos = {m: {f: z[f"te_pos__{m}__{f}"] for f in fams} for m in METHODS}
            neg = {m: z[f"te_neg__{m}"] for m in METHODS}
            cal = {m: z[f"{ckey}__{m}"] for m in METHODS}
            ps[str(s)] = calibrated_points(fams, pos, neg, cal, cfn)
        cal_ext[cname] = {"per_seed": ps, "across_seeds": agg_cal(ps, seeds)}
    merged["experiment_1_natural_lowfpr"]["calibration_all_targets_on_natural_10000"] = cal_ext

    # 3) npz inventory: what the score files contain (identity/stratum fields or not).
    inv = [npz_inventory(p) for p in npz_paths]
    has_ident = any(i["identity_or_stratum_keys"] for i in inv)
    merged["npz_inventory"] = inv
    merged["leakage_strata_provenance"] = {
        "npz_contains_identity_or_stratum_fields": has_ident,
        "npz_contains_positive_accessions": any(i["positive_accession_keys"] for i in inv),
        "mapping": ("Strata are assigned by aligning each family's te_pos score vector (saved in "
                    "dataset test_remote order) with the per-positive UniRef50 global identity "
                    "recorded in the leakage JSON named by experiment_2.source."),
    }
    merged["bootstrap_implementation"] = {
        "n_boot_requested": args.n_boot,
        "note": ("Bootstrap draws evaluated with multiplicity-weighted ranking curves that reproduce "
                 "sklearn roc_auc_score, average_precision_score and roc_curve-based sensitivity at fixed "
                 "FPR (drop_intermediate=True) on the resampled arrays; same clustered resampling scheme "
                 "and RandomState seeds as the pre-registered merge. Sub-pools use min(n_boot, 500) draws; "
                 "the <50% UniRef50 stratum uses no bootstrap."),
    }
    merged["preregistration_file"] = os.path.basename(args.preregistration)
    merged["elapsed_sec"] = round(time.time() - t0, 1)
    merged = round_floats(merged)

    tmp = str(out_path) + f".tmp.{os.getpid()}"
    Path(tmp).write_text(json.dumps(merged, indent=2))
    os.replace(tmp, out_path)
    print(f"[merge_natural_lowfpr] wrote {out_path} in {merged['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
