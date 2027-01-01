"""Merge 3-seed per-protein raw scores (.npz) for Experiment 1 (Deployable Low-FPR
Screening on Natural Hard Negatives) and Experiment 2 (UniRef50 Leakage-Controlled Strata).

Computes:
  - Experiment 1:
      * Headline pool (natural_10000: N=10,000 100% natural proteins) + sub-pools
        (natural_600_benchmark, near_miss_436_clan, swissprot_8964_diverse).
      * Matched-realized-FPR ROC metrics: AUROC, AUPRC, Sens@1%FPR, Sens@0.1%FPR, Sens@0.01%FPR
        (macro mean across 15 families AND worst-family minimum across 15 families).
      * Calibrated operating points (NO test-set tuning):
          - train_bg_260_empirical (n_cal=260, target FPR 1% and 0.1%)
          - natural_cal_2000_empirical (n_cal=2,000, target FPR 1% and 0.1%)
          - natural_cal_2000_split_conformal (n_cal=2,000, finite-sample split conformal, target FPR 1% and 0.1%)
        reporting realized macro test FPR, worst-family max test FPR, macro sensitivity,
        worst-family min sensitivity, and PPV at assumed prevalences {1e-3, 1e-4, 1e-5}.
      * 3-seed mean/std and 1,000-draw protein-clustered paired bootstrap 95% CIs
        for CAS_SAE_Contrastive minus each matched baseline.
  - Experiment 2:
      * UniRef50 pretraining-similarity strata from recorded MMseqs2 search against 41.2M UniRef50 reps:
          - uniref50_disjoint_lt50 (global_id < 0.50; n=3, explicitly flagged as too small for per-family estimates)
          - pretraining_lt60 (global_id < 0.60; n=37)
          - pretraining_lt70 (global_id < 0.70; n=94)
          - pretraining_lt80 (global_id < 0.80; n=127)
          - non_exact_uniref50 (global_id < 1.00; n=205)
          - exact_uniref50_rep (global_id == 1.00; n=386)
      * Per-family positive counts, macro over families with >=1 pos, restricted macro over families
        with >=5 pos, worst-family min, and 3-seed paired bootstrap 95% CIs on both natural_10000
        and natural_600_benchmark.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

METHODS = [
    "CAS_SAE_Contrastive",
    "Proj_Topq_MIL_Probe",
    "Raw_Topq_MIL_Probe",
    "Vanilla_SAE_Topq",
    "ESM_kNN_Raw",
    "Profile_HMM_pyhmmer",
]
FPR_TARGETS_ROC = [0.01, 0.001, 0.0001]
FPR_TARGETS_CAL = [0.01, 0.001]
PPV_PREVALENCES = [1e-3, 1e-4, 1e-5]
METRIC_NAMES = ["auroc", "auprc", "sens_at_fpr_0.01", "sens_at_fpr_0.001", "sens_at_fpr_0.0001"]


def sens_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ok = fpr <= target_fpr + 1e-12
    return float(tpr[ok].max()) if np.any(ok) else 0.0


def calibrate_empirical(cal_scores: np.ndarray, alpha: float) -> tuple[float, float]:
    """Lowest threshold t such that mean(cal_scores >= t) <= alpha; exact tie handling."""
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.size
    if n == 0:
        return float("inf"), 0.0
    uniq = np.unique(s)
    for t in uniq:
        fpr = float(np.mean(s >= t))
        if fpr <= alpha + 1e-12:
            return float(t), fpr
    t_hi = float(np.nextafter(s[-1], np.inf))
    return t_hi, 0.0


def calibrate_split_conformal(cal_scores: np.ndarray, alpha: float) -> tuple[float, float]:
    """Finite-sample split-conformal threshold: k = ceil((n + 1) * (1 - alpha)) order statistic
    (1-indexed), guaranteeing E[FPR] <= alpha under exchangeability (ties conservatively handled
    by using strict > or nextafter if k > n)."""
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.size
    if n == 0:
        return float("inf"), 0.0
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        t_hi = float(np.nextafter(s[-1], np.inf))
        return t_hi, 0.0
    # Order statistic s[k-1] (0-indexed); if ties push cal_fpr above floor((n+1)*alpha)/n,
    # move to next distinct value so flag rule (score >= t) never exceeds the conformal budget.
    t = float(s[k - 1])
    max_cal_fpr = float(n - k + 1) / float(n)
    cal_fpr = float(np.mean(s >= t))
    if cal_fpr > max_cal_fpr + 1e-12:
        uniq = np.unique(s)
        higher = uniq[uniq > t]
        if higher.size > 0:
            t = float(higher[0])
            cal_fpr = float(np.mean(s >= t))
        else:
            t = float(np.nextafter(s[-1], np.inf))
            cal_fpr = 0.0
    return t, cal_fpr


def compute_ppv(sens: float, fpr: float, prevalence: float) -> float:
    tp = prevalence * sens
    fp = (1.0 - prevalence) * fpr
    denom = tp + fp
    return float(tp / denom) if denom > 0.0 else 0.0


def clustered_boot_indices(fam_pos_n: list[int], n_neg: int, rng: np.random.RandomState):
    pos_idx = [rng.randint(0, n, size=n) if n > 0 else np.array([], dtype=np.int64) for n in fam_pos_n]
    neg_idx = rng.randint(0, n_neg, size=n_neg)
    return pos_idx, neg_idx


def eval_roc_pool_one_seed(fams, pos_scores_by_m, neg_scores_by_m, n_boot, seed, min_pos_for_restricted=5):
    """Evaluate all methods on one (pos_stratum, neg_pool) for one seed with protein-clustered bootstrap."""
    active_fams = [f for f in fams if len(pos_scores_by_m[METHODS[0]][f]) > 0]
    restricted_fams = [f for f in fams if len(pos_scores_by_m[METHODS[0]][f]) >= min_pos_for_restricted]
    n_neg = neg_scores_by_m[METHODS[0]].shape[1]
    fam_to_idx = {f: i for i, f in enumerate(fams)}

    out = {
        "n_negatives": int(n_neg),
        "fpr_resolution_1_over_N": round(1.0 / n_neg, 6) if n_neg > 0 else None,
        "n_active_families": len(active_fams),
        "n_restricted_families_ge5": len(restricted_fams),
        "per_family_n_pos": {f: int(len(pos_scores_by_m[METHODS[0]][f])) for f in fams},
        "total_n_pos": int(sum(len(pos_scores_by_m[METHODS[0]][f]) for f in fams)),
        "methods": {},
        "paired_CAS_minus_baseline": {},
    }
    if not active_fams or n_neg == 0:
        return out

    active_pos_n = [len(pos_scores_by_m[METHODS[0]][f]) for f in active_fams]
    rng = np.random.RandomState(seed + 101)
    boots = [clustered_boot_indices(active_pos_n, n_neg, rng) for _ in range(n_boot)] if n_boot > 0 else []

    draws_macro = {m: {mn: [] for mn in METRIC_NAMES} for m in METHODS}
    draws_worst = {m: {mn: [] for mn in METRIC_NAMES} for m in METHODS}

    for m in METHODS:
        per_fam = {}
        point_active = {mn: [] for mn in METRIC_NAMES}
        point_ge5 = {mn: [] for mn in METRIC_NAMES}
        for f in active_fams:
            fi = fam_to_idx[f]
            sp = np.asarray(pos_scores_by_m[m][f], dtype=np.float64)
            sn = np.asarray(neg_scores_by_m[m][fi], dtype=np.float64)
            y = np.concatenate([np.ones(len(sp), dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
            s = np.concatenate([sp, sn])
            vals = {
                "auroc": float(roc_auc_score(y, s)),
                "auprc": float(average_precision_score(y, s)),
                "sens_at_fpr_0.01": sens_at_fpr(y, s, 0.01),
                "sens_at_fpr_0.001": sens_at_fpr(y, s, 0.001),
                "sens_at_fpr_0.0001": sens_at_fpr(y, s, 0.0001),
            }
            per_fam[f] = {k: round(v, 4) for k, v in vals.items()}
            for mn in METRIC_NAMES:
                point_active[mn].append(vals[mn])
                if f in restricted_fams:
                    point_ge5[mn].append(vals[mn])

        for pos_idx, neg_idx in boots:
            bm = {mn: [] for mn in METRIC_NAMES}
            for ai, f in enumerate(active_fams):
                fi = fam_to_idx[f]
                sp = np.asarray(pos_scores_by_m[m][f], dtype=np.float64)[pos_idx[ai]]
                sn = np.asarray(neg_scores_by_m[m][fi], dtype=np.float64)[neg_idx]
                y = np.concatenate([np.ones(len(sp), dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
                sb = np.concatenate([sp, sn])
                bm["auroc"].append(float(roc_auc_score(y, sb)))
                bm["auprc"].append(float(average_precision_score(y, sb)))
                bm["sens_at_fpr_0.01"].append(sens_at_fpr(y, sb, 0.01))
                bm["sens_at_fpr_0.001"].append(sens_at_fpr(y, sb, 0.001))
                bm["sens_at_fpr_0.0001"].append(sens_at_fpr(y, sb, 0.0001))
            for mn in METRIC_NAMES:
                draws_macro[m][mn].append(float(np.mean(bm[mn])))
                draws_worst[m][mn].append(float(np.min(bm[mn])))

        worst_fam_name = {}
        for mn in METRIC_NAMES:
            min_i = int(np.argmin(point_active[mn]))
            worst_fam_name[mn] = active_fams[min_i]

        entry = {
            "macro": {mn: round(float(np.mean(point_active[mn])), 4) for mn in METRIC_NAMES},
            "worst_family": {mn: round(float(np.min(point_active[mn])), 4) for mn in METRIC_NAMES},
            "worst_family_name": worst_fam_name,
            "per_family": per_fam,
        }
        if restricted_fams:
            entry["macro_ge5_families"] = {mn: round(float(np.mean(point_ge5[mn])), 4) for mn in METRIC_NAMES}
        if n_boot > 0:
            entry["macro_ci95"] = {
                mn: [round(float(np.percentile(draws_macro[m][mn], 2.5)), 4),
                     round(float(np.percentile(draws_macro[m][mn], 97.5)), 4)]
                for mn in METRIC_NAMES
            }
            entry["worst_family_ci95"] = {
                mn: [round(float(np.percentile(draws_worst[m][mn], 2.5)), 4),
                     round(float(np.percentile(draws_worst[m][mn], 97.5)), 4)]
                for mn in METRIC_NAMES
            }
        out["methods"][m] = entry

    if n_boot > 0:
        for m in METHODS:
            if m == "CAS_SAE_Contrastive":
                continue
            out["paired_CAS_minus_baseline"][m] = {}
            for mn in METRIC_NAMES:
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


def eval_calibration_one_seed(fams, pos_scores_by_m, neg_scores_by_m, cal_scores_by_m, rule_fn):
    """Evaluate calibrated operating points (target FPR 1%, 0.1%) with realized FPR, worst-family, and PPV."""
    out = {}
    for m in METHODS:
        out[m] = {}
        for alpha in FPR_TARGETS_CAL:
            key = f"target_fpr_{alpha:g}"
            sens_l, fpr_l, calfpr_l, thr_l = [], [], [], []
            per_fam = {}
            for fi, f in enumerate(fams):
                thr, cal_fpr = rule_fn(cal_scores_by_m[m][fi], alpha)
                sp = np.asarray(pos_scores_by_m[m][f], dtype=np.float64)
                sn = np.asarray(neg_scores_by_m[m][fi], dtype=np.float64)
                sens = float(np.mean(sp >= thr))
                rfpr = float(np.mean(sn >= thr))
                sens_l.append(sens); fpr_l.append(rfpr); calfpr_l.append(cal_fpr); thr_l.append(thr)
                per_fam[f] = {
                    "threshold": round(float(thr), 6),
                    "calibration_fpr": round(cal_fpr, 6),
                    "test_sensitivity": round(sens, 4),
                    "realized_test_fpr": round(rfpr, 6),
                }
            mac_sens = float(np.mean(sens_l))
            mac_fpr = float(np.mean(fpr_l))
            wst_sens = float(np.min(sens_l))
            wst_fpr = float(np.max(fpr_l))
            ppv_macro = {f"prev_{p:g}": round(compute_ppv(mac_sens, mac_fpr, p), 6) for p in PPV_PREVALENCES}
            ppv_worst = {f"prev_{p:g}": round(compute_ppv(wst_sens, wst_fpr, p), 6) for p in PPV_PREVALENCES}
            out[m][key] = {
                "target_fpr": alpha,
                "macro_calibration_fpr": round(float(np.mean(calfpr_l)), 6),
                "macro_test_sensitivity": round(mac_sens, 4),
                "worst_family_test_sensitivity": round(wst_sens, 4),
                "worst_family_sens_name": fams[int(np.argmin(sens_l))],
                "macro_realized_test_fpr": round(mac_fpr, 6),
                "worst_family_realized_test_fpr": round(wst_fpr, 6),
                "worst_family_fpr_name": fams[int(np.argmax(fpr_l))],
                "realized_to_target_fpr_ratio": round(mac_fpr / alpha, 3),
                "ppv_at_assumed_prevalence_macro": ppv_macro,
                "ppv_at_assumed_prevalence_worst_family": ppv_worst,
                "per_family": per_fam,
            }
    return out


def aggregate_across_seeds(per_seed_dict, seeds):
    """Aggregate macro & worst_family metrics across seeds."""
    agg = {}
    s0 = str(seeds[0])
    if "methods" not in per_seed_dict[s0]:
        return agg
    for m in METHODS:
        if m not in per_seed_dict[s0]["methods"]:
            continue
        agg[m] = {"macro": {}, "worst_family": {}}
        for mn in METRIC_NAMES:
            mv = [per_seed_dict[str(s)]["methods"][m]["macro"][mn] for s in seeds]
            wv = [per_seed_dict[str(s)]["methods"][m]["worst_family"][mn] for s in seeds]
            agg[m]["macro"][mn] = {"mean": round(float(np.mean(mv)), 4), "std": round(float(np.std(mv)), 4), "per_seed": mv}
            agg[m]["worst_family"][mn] = {"mean": round(float(np.mean(wv)), 4), "std": round(float(np.std(wv)), 4), "per_seed": wv}
        if "macro_ge5_families" in per_seed_dict[s0]["methods"][m]:
            agg[m]["macro_ge5_families"] = {}
            for mn in METRIC_NAMES:
                gv = [per_seed_dict[str(s)]["methods"][m]["macro_ge5_families"][mn] for s in seeds]
                agg[m]["macro_ge5_families"][mn] = {"mean": round(float(np.mean(gv)), 4), "std": round(float(np.std(gv)), 4), "per_seed": gv}
    return agg


def aggregate_cal_across_seeds(cal_per_seed, seeds):
    agg = {}
    for m in METHODS:
        agg[m] = {}
        for alpha in FPR_TARGETS_CAL:
            key = f"target_fpr_{alpha:g}"
            fields = ["macro_test_sensitivity", "worst_family_test_sensitivity",
                      "macro_realized_test_fpr", "worst_family_realized_test_fpr",
                      "realized_to_target_fpr_ratio"]
            agg[m][key] = {}
            for fld in fields:
                vals = [cal_per_seed[str(s)][m][key][fld] for s in seeds]
                agg[m][key][fld] = {"mean": round(float(np.mean(vals)), 6), "std": round(float(np.std(vals)), 6), "per_seed": vals}
            agg[m][key]["ppv_at_assumed_prevalence_macro"] = {}
            for p in PPV_PREVALENCES:
                pk = f"prev_{p:g}"
                vals = [cal_per_seed[str(s)][m][key]["ppv_at_assumed_prevalence_macro"][pk] for s in seeds]
                agg[m][key]["ppv_at_assumed_prevalence_macro"][pk] = {"mean": round(float(np.mean(vals)), 6), "std": round(float(np.std(vals)), 6)}
    return agg


def build_leakage_masks(ds, leakage_json_path):
    """Map each family's test_remote list to UniRef50 global_id from recorded MMseqs2 results."""
    leak = json.loads(Path(leakage_json_path).read_text())
    per_pos = leak["part1_pretraining_leakage"]["per_test_positive"]
    gid_by_acc = {}
    rep_by_acc = {}
    for r in per_pos:
        m = r.get("mmseqs_nearest_uniref50") or {}
        gid_by_acc[r["accession"]] = float(m.get("global_id_nident_over_maxlen", 1.0))
        rep_by_acc[r["accession"]] = r.get("is_uniref50_representative")

    strata_defs = [
        ("uniref50_disjoint_lt50", lambda g: g < 0.50),
        ("pretraining_lt60", lambda g: g < 0.60),
        ("pretraining_lt70", lambda g: g < 0.70),
        ("pretraining_lt80", lambda g: g < 0.80),
        ("non_exact_uniref50", lambda g: g < 1.00),
        ("exact_uniref50_rep", lambda g: g >= 1.00),
    ]
    masks = {name: {} for name, _ in strata_defs}
    for f, fd in ds["families"].items():
        gids = [gid_by_acc[r["accession"]] for r in fd["test_remote"]]
        for name, pred in strata_defs:
            masks[name][f] = np.array([pred(g) for g in gids], dtype=bool)
    return masks, gid_by_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--natural_pool", default="data/bioaudit_natural_hard_negatives_10k.json")
    ap.add_argument("--leakage_json", default="results/vista_round4_leakage_utility_safety_650M.json")
    ap.add_argument("--npz_files", required=True, help="Comma-separated per-seed .npz paths")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    ds = json.loads(Path(args.data).read_text())
    npool = json.loads(Path(args.natural_pool).read_text())
    npz_paths = [p.strip() for p in args.npz_files.split(",") if p.strip()]
    loaded = [np.load(p, allow_pickle=False) for p in npz_paths]
    seeds = [int(z["seed"][0]) for z in loaded]
    fams = [str(x) for x in loaded[0]["families"]]
    sources = np.array([str(x) for x in loaded[0]["test_neg_sources"]])

    # Build sub-pool index masks on natural_10000
    pool_masks = {
        "natural_10000": np.ones(len(sources), dtype=bool),
        "natural_600_benchmark": np.isin(sources, ["benchmark_cross_kingdom", "benchmark_hard_matched"]),
        "near_miss_436_clan": sources == "near_miss_clan_decoy",
        "swissprot_8964_diverse": np.char.startswith(sources, "swissprot_pfam_disjoint_"),
    }

    # --- EXPERIMENT 1 ---
    exp1 = {
        "pool_composition": npool.get("composition", {}),
        "roc_by_pool": {},
        "calibration_on_natural_10000": {},
    }
    for pname, pmask in pool_masks.items():
        if int(pmask.sum()) == 0:
            continue
        per_seed = {}
        for z, s in zip(loaded, seeds):
            pos_by_m = {m: {f: z[f"te_pos__{m}__{f}"] for f in fams} for m in METHODS}
            neg_by_m = {m: z[f"te_neg__{m}"][:, pmask] for m in METHODS}
            # Run full bootstrap on headline pool; 200 draws on sub-pools if needed
            nb = args.n_boot if pname == "natural_10000" else min(args.n_boot, 500)
            per_seed[str(s)] = eval_roc_pool_one_seed(fams, pos_by_m, neg_by_m, nb, s)
        exp1["roc_by_pool"][pname] = {
            "per_seed": per_seed,
            "across_seeds": aggregate_across_seeds(per_seed, seeds),
        }

    # Calibrated operating points on headline natural_10000
    cal_regimes = [
        ("train_bg_260_empirical", "tr_neg", calibrate_empirical),
        ("natural_cal_2000_empirical", "cal_neg", calibrate_empirical),
        ("natural_cal_2000_split_conformal", "cal_neg", calibrate_split_conformal),
    ]
    for cname, ckey, cfn in cal_regimes:
        cal_ps = {}
        for z, s in zip(loaded, seeds):
            pos_by_m = {m: {f: z[f"te_pos__{m}__{f}"] for f in fams} for m in METHODS}
            neg_by_m = {m: z[f"te_neg__{m}"] for m in METHODS}
            cal_by_m = {m: z[f"{ckey}__{m}"] for m in METHODS}
            cal_ps[str(s)] = eval_calibration_one_seed(fams, pos_by_m, neg_by_m, cal_by_m, cfn)
        exp1["calibration_on_natural_10000"][cname] = {
            "per_seed": cal_ps,
            "across_seeds": aggregate_cal_across_seeds(cal_ps, seeds),
        }

    # --- EXPERIMENT 2: UniRef50 Leakage-Controlled Strata ---
    leak_masks, gid_by_acc = build_leakage_masks(ds, args.leakage_json)
    exp2 = {
        "source": args.leakage_json,
        "within_benchmark_max_train_identity": 0.2996,
        "note": "Strictly UniRef50-disjoint (<50% global identity to UniRef50) contains only 3/591 test positives across 3/15 families; reported explicitly without padding alongside graduated pretraining-distance strata (<60%, <70%, <80%, <100% non-exact, and ==100% exact).",
        "strata": {},
    }
    for sname, fmasks in leak_masks.items():
        # Only evaluate strata that have positives in our fams
        exp2["strata"][sname] = {}
        for pname in ["natural_10000", "natural_600_benchmark"]:
            pmask = pool_masks[pname]
            if int(pmask.sum()) == 0:
                continue
            per_seed = {}
            for z, s in zip(loaded, seeds):
                pos_by_m = {m: {f: z[f"te_pos__{m}__{f}"][fmasks[f]] for f in fams} for m in METHODS}
                neg_by_m = {m: z[f"te_neg__{m}"][:, pmask] for m in METHODS}
                nb = args.n_boot if (pname == "natural_10000" and sname != "uniref50_disjoint_lt50") else 0
                per_seed[str(s)] = eval_roc_pool_one_seed(fams, pos_by_m, neg_by_m, nb, s)
            exp2["strata"][sname][pname] = {
                "per_seed": per_seed,
                "across_seeds": aggregate_across_seeds(per_seed, seeds),
            }

    out_obj = {
        "experiment": "natural_lowfpr_and_leakage_controlled_strata",
        "seeds": seeds,
        "families": fams,
        "methods": METHODS,
        "n_boot": args.n_boot,
        "ppv_assumed_prevalences": PPV_PREVALENCES,
        "experiment_1_natural_lowfpr": exp1,
        "experiment_2_leakage_controlled_strata": exp2,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(args.out) + f".tmp.{os.getpid()}"
    Path(tmp).write_text(json.dumps(out_obj, indent=2))
    os.replace(tmp, args.out)
    print(f"[Merge] Saved {args.out} in {out_obj['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
