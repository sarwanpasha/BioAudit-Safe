"""BioAudit-Safe Round-10 Stage 2: Train-Only Nested Sequence-Cluster-CV Dev & Self-Gate (650M).

STRICT DATA HYGIENE:
- Loads ONLY negatives.train and families[*].train from the 650M cache; test_remote is immediately deleted and never accessed.
- Evaluates 3 principled CAS-SAE candidates and 4 matched dense ESM-2 controls via nested
  5-outer x 4-inner sequence-cluster-grouped CV across 2 dev seeds (101, 102).
- Also reports pre-specified few-shot regimes (K=2, K=5 labeled train proteins per family).
- Evaluates the pre-registered gate in results/round10_preregistered_gate.json.
- Writes results/round10_gate_decision.json atomically in BOTH pass and fail cases.
- Exit code 0 = GATE_PASSED (unblocks downstream test seed jobs).
- Exit code 42 = GATE_FAILED (blocks downstream test seed jobs cleanly; distinguishable from crash).
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb
from run_round7_attribution_supervised import EXP3_METRICS, protein_metrics
from run_round8_attribution import sym_motif_pool
from round10_core import (
    BlockScaler,
    C_GRID_R10,
    GAMMA_GRID_R10,
    apply_dense_adapter,
    atomic_write_json,
    cv_select_and_score_eb,
    cv_select_and_score_per_family_std,
    encode_sae_decomposed,
    evaluate_gate,
    finetune_task_aware_sae,
    fit_cross_family_prior_gpu,
    make_cluster_folds,
    train_full_sae,
    train_task_aware_dense_adapter,
)

ALL_DEV_METHODS = [
    "CV_ESM2_Hidden",
    "CV_ESM2_Best",
    "EB_ESM2_Hidden",
    "TaskAware_ESM2_EB",
    "EB_CAS_SAE_Full",
    "EB_CAS_SAE_Residual",
    "TaskAware_CAS_SAE_EB",
]


def run_nested_eb_arm(
    X_fam_scaled,
    y_fam,
    seqs_fam,
    outer_folds,
    prior_w,
    c_grid,
    gamma_grid,
    device,
    few_shot_ks=(2, 5),
    seed=101,
):
    """Run 5-outer x 4-inner cluster-grouped nested CV on TRAIN only, plus few-shot K=2,5."""
    n_p = len(y_fam)
    oof_preds = [None] * n_p
    fs_metrics = {k: [] for k in few_shot_ks}
    rng = np.random.default_rng(seed)

    for fi, (o_tr, o_va) in enumerate(outer_folds):
        X_otr = [X_fam_scaled[i] for i in o_tr]
        y_otr = [y_fam[i] for i in o_tr]
        s_otr = [seqs_fam[i] for i in o_tr]
        X_ova = [X_fam_scaled[i] for i in o_va]
        inner_folds = make_cluster_folds(s_otr, n_folds=min(4, len(o_tr)))
        preds, _ = cv_select_and_score_eb(
            X_otr, y_otr, X_ova, inner_folds,
            c_grid=c_grid, gamma_grid=gamma_grid, prior_w=prior_w, device=device, max_iter=60,
        )
        for idx_local, pi in enumerate(o_va):
            oof_preds[pi] = preds[idx_local]

        # Pre-specified few-shot (K=2, 5) on outer_tr -> outer_va
        for K in few_shot_ks:
            if len(o_tr) < K:
                continue
            sub_local = rng.choice(len(o_tr), size=K, replace=False)
            X_sub = [X_otr[i] for i in sub_local]
            y_sub = [y_otr[i] for i in sub_local]
            s_sub = [s_otr[i] for i in sub_local]
            fs_folds = make_cluster_folds(s_sub, n_folds=min(K, 4))
            fs_preds, _ = cv_select_and_score_eb(
                X_sub, y_sub, X_ova, fs_folds,
                c_grid=c_grid, gamma_grid=gamma_grid, prior_w=prior_w, device=device, max_iter=50,
            )
            for idx_local, pi in enumerate(o_va):
                fs_metrics[K].append(protein_metrics(y_fam[pi], fs_preds[idx_local])["auprc"])

    full_m = {k: float(np.mean([protein_metrics(y_fam[i], oof_preds[i])[k] for i in range(n_p)])) for k in EXP3_METRICS}
    fs_m = {f"few_shot_k{K}": float(np.mean(fs_metrics[K])) if fs_metrics[K] else 0.0 for K in few_shot_ks}
    return full_m, fs_m


def run_nested_per_family_dense(
    X_fam_raw,
    X_fam_motif_raw,
    y_fam,
    seqs_fam,
    outer_folds,
    c_grid,
    device,
    few_shot_ks=(2, 5),
    seed=101,
):
    """Run nested cluster-CV for CV_ESM2_Hidden and CV_ESM2_Best (Hidden vs Motif) on TRAIN only."""
    n_p = len(y_fam)
    oof_h = [None] * n_p
    oof_b = [None] * n_p
    fs_h = {k: [] for k in few_shot_ks}
    rng = np.random.default_rng(seed)

    for o_tr, o_va in outer_folds:
        Xh_otr = [X_fam_raw[i] for i in o_tr]
        Xm_otr = [X_fam_motif_raw[i] for i in o_tr]
        y_otr = [y_fam[i] for i in o_tr]
        s_otr = [seqs_fam[i] for i in o_tr]
        Xh_ova = [X_fam_raw[i] for i in o_va]
        Xm_ova = [X_fam_motif_raw[i] for i in o_va]
        inner_folds = make_cluster_folds(s_otr, n_folds=min(4, len(o_tr)))

        ph, info_h = cv_select_and_score_per_family_std(Xh_otr, y_otr, Xh_ova, inner_folds, c_grid=c_grid, device=device, max_iter=60)
        pm, info_m = cv_select_and_score_per_family_std(Xm_otr, y_otr, Xm_ova, inner_folds, c_grid=c_grid, device=device, max_iter=60)
        pb = ph if info_h["best_cv_auprc"] >= info_m["best_cv_auprc"] else pm
        for idx_local, pi in enumerate(o_va):
            oof_h[pi] = ph[idx_local]
            oof_b[pi] = pb[idx_local]

        for K in few_shot_ks:
            if len(o_tr) < K:
                continue
            sub_local = rng.choice(len(o_tr), size=K, replace=False)
            X_sub = [Xh_otr[i] for i in sub_local]
            y_sub = [y_otr[i] for i in sub_local]
            s_sub = [s_otr[i] for i in sub_local]
            fs_folds = make_cluster_folds(s_sub, n_folds=min(K, 4))
            fph, _ = cv_select_and_score_per_family_std(X_sub, y_sub, Xh_ova, fs_folds, c_grid=c_grid, device=device, max_iter=50)
            for idx_local, pi in enumerate(o_va):
                fs_h[K].append(protein_metrics(y_fam[pi], fph[idx_local])["auprc"])

    full_h = {k: float(np.mean([protein_metrics(y_fam[i], oof_h[i])[k] for i in range(n_p)])) for k in EXP3_METRICS}
    full_b = {k: float(np.mean([protein_metrics(y_fam[i], oof_b[i])[k] for i in range(n_p)])) for k in EXP3_METRICS}
    fs_h_m = {f"few_shot_k{K}": float(np.mean(fs_h[K])) if fs_h[K] else 0.0 for K in few_shot_ks}
    return full_h, full_b, fs_h_m


def run_dev_seed(
    seed: int,
    dataset: dict,
    neg_tr_feats: list,
    fam_tr_feats: dict,
    ann_tr_idx: dict,
    ann_tr_y: dict,
    fam_names: list,
    audit_layers: list,
    args,
    device: str,
):
    t_s = time.time()
    mb.set_seed(seed)
    c_grid = list(C_GRID_R10)
    gamma_grid = list(GAMMA_GRID_R10)

    # 1. Train full-data shared 3-layer NuisanceOrthogonalTopKSAE (no 60k subsample cap)
    all_tr_reps = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
    for fname in fam_names:
        for l in audit_layers:
            all_tr_reps[l].extend([f["layer_reps"][l] for f in fam_tr_feats[fname]])

    saes = {}
    for l in audit_layers:
        U = mb.estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
        saes[l] = train_full_sae(
            all_tr_reps[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
            epochs=args.sae_epochs, batch_size=4096, lambda_orth=0.5, device=device,
        )
    del all_tr_reps
    print(f"[R10-Dev seed={seed}] Full-data 3-layer SAE trained in {time.time() - t_s:.1f}s", flush=True)

    # 2. Precompute per-family raw dense and shared-SAE decomposed features on TRAIN only
    d_in = fam_tr_feats[fam_names[0]][0]["layer_reps"][audit_layers[0]].shape[1]
    d_sae = d_in * args.sae_mult
    n_l = len(audit_layers)
    d_sae_all = d_sae * n_l
    d_nuis_all = args.d_nuis * n_l
    d_dense_all = d_in * n_l

    dense_tr = {}
    sae_full_tr = {}
    sae_resid_tr = {}
    seqs_tr = {}

    for fname in fam_names:
        tr_recs = dataset["families"][fname]["train"]
        ftr = fam_tr_feats[fname]
        idxs = ann_tr_idx[fname]
        seqs_tr[fname] = [tr_recs[i]["sequence"][:ftr[i]["length"]] for i in idxs]
        dense_tr[fname] = [
            np.hstack([ftr[i]["layer_reps"][l] for l in audit_layers]).astype(np.float32)
            for i in idxs
        ]
        sfull, sres = [], []
        for i in idxs:
            encs = [encode_sae_decomposed(saes[l], ftr[i]["layer_reps"][l], device=device, k_wide=128) for l in audit_layers]
            z128 = np.hstack([e[1] for e in encs]).astype(np.float32)
            xnuis = np.hstack([e[2] for e in encs]).astype(np.float32)
            resid = np.hstack([e[3] for e in encs]).astype(np.float32)
            sfull.append(np.hstack([z128, xnuis]).astype(np.float32))
            sres.append(np.hstack([z128, xnuis, resid]).astype(np.float32))
        sae_full_tr[fname] = sfull
        sae_resid_tr[fname] = sres

    per_family = {}
    per_family_fs = {}

    for fi, fname in enumerate(fam_names):
        tf = time.time()
        others = [f2 for f2 in fam_names if f2 != fname]
        y_fam = ann_tr_y[fname]
        seqs_fam = seqs_tr[fname]
        outer_folds = make_cluster_folds(seqs_fam, n_folds=min(5, len(y_fam)))

        fam_res = {}
        fam_fs = {}

        # A. Standard per-family dense controls: CV_ESM2_Hidden & CV_ESM2_Best
        X_m_fam = [sym_motif_pool(x) for x in dense_tr[fname]]
        fam_res["CV_ESM2_Hidden"], fam_res["CV_ESM2_Best"], fam_fs["CV_ESM2_Hidden"] = run_nested_per_family_dense(
            dense_tr[fname], X_m_fam, y_fam, seqs_fam, outer_folds, c_grid, device, seed=seed + fi,
        )
        fam_fs["CV_ESM2_Best"] = fam_fs["CV_ESM2_Hidden"]
        del X_m_fam

        # B. Matched Dense EB Control: EB_ESM2_Hidden
        sc_d = BlockScaler([(d_dense_all, "standard", 1e-6)]).fit([x for f2 in others for x in dense_tr[f2]])
        other_Xd = [[sc_d.transform_one(x) for x in dense_tr[f2]] for f2 in others]
        other_y = [ann_tr_y[f2] for f2 in others]
        mu_d, _ = fit_cross_family_prior_gpu(other_Xd, other_y, C_prior=0.01, device=device)
        del other_Xd
        X_fam_d = [sc_d.transform_one(x) for x in dense_tr[fname]]
        fam_res["EB_ESM2_Hidden"], fam_fs["EB_ESM2_Hidden"] = run_nested_eb_arm(
            X_fam_d, y_fam, seqs_fam, outer_folds, mu_d, c_grid, gamma_grid, device, seed=seed + fi,
        )
        del mu_d, X_fam_d

        # C. Candidate 1: EB_CAS_SAE_Full
        sc_sf = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6)]).fit(
            [x for f2 in others for x in sae_full_tr[f2]]
        )
        other_Xsf = [[sc_sf.transform_one(x) for x in sae_full_tr[f2]] for f2 in others]
        mu_sf, _ = fit_cross_family_prior_gpu(other_Xsf, other_y, C_prior=0.01, device=device)
        del other_Xsf
        X_fam_sf = [sc_sf.transform_one(x) for x in sae_full_tr[fname]]
        fam_res["EB_CAS_SAE_Full"], fam_fs["EB_CAS_SAE_Full"] = run_nested_eb_arm(
            X_fam_sf, y_fam, seqs_fam, outer_folds, mu_sf, c_grid, gamma_grid, device, seed=seed + fi,
        )
        del mu_sf, X_fam_sf

        # D. Candidate 2: EB_CAS_SAE_Residual
        sc_sr = BlockScaler([
            (d_sae_all, "sparse_rms", 0.1),
            (d_nuis_all, "standard", 1e-6),
            (d_dense_all, "standard", 1e-6),
        ]).fit([x for f2 in others for x in sae_resid_tr[f2]])
        other_Xsr = [[sc_sr.transform_one(x) for x in sae_resid_tr[f2]] for f2 in others]
        mu_sr, _ = fit_cross_family_prior_gpu(other_Xsr, other_y, C_prior=0.01, device=device)
        del other_Xsr
        X_fam_sr = [sc_sr.transform_one(x) for x in sae_resid_tr[fname]]
        fam_res["EB_CAS_SAE_Residual"], fam_fs["EB_CAS_SAE_Residual"] = run_nested_eb_arm(
            X_fam_sr, y_fam, seqs_fam, outer_folds, mu_sr, c_grid, gamma_grid, device, seed=seed + fi,
        )
        del mu_sr, X_fam_sr

        # E. Candidate 3 (TaskAware_CAS_SAE_EB) & Matched Dense Control (TaskAware_ESM2_EB)
        # Both trained strictly on the OTHER 14 families' annotated train splits (ZERO target-family labels!)
        ta_saes = {}
        ta_adapters = {}
        for l in audit_layers:
            other_reps_l = [fam_tr_feats[f2][i]["layer_reps"][l] for f2 in others for i in ann_tr_idx[f2]]
            other_y_flat = [y for f2 in others for y in ann_tr_y[f2]]
            ta_saes[l] = finetune_task_aware_sae(
                saes[l], other_reps_l, other_y_flat,
                epochs=args.ta_epochs, lr=1e-3, batch_size=2048,
                lambda_orth=0.5, lambda_site=0.5, device=device,
            )
            ta_adapters[l] = train_task_aware_dense_adapter(
                other_reps_l, other_y_flat,
                d_hidden_mult=2, epochs=args.ta_epochs, lr=1e-3, batch_size=2048, device=device,
            )

        # Encode others + target with TaskAware Dense Adapter
        def enc_ta_dense(f_key):
            ftr_k = fam_tr_feats[f_key]
            return [
                np.hstack([apply_dense_adapter(ta_adapters[l], ftr_k[i]["layer_reps"][l], device) for l in audit_layers]).astype(np.float32)
                for i in ann_tr_idx[f_key]
            ]

        other_tad_raw = [enc_ta_dense(f2) for f2 in others]
        sc_tad = BlockScaler([(d_dense_all, "standard", 1e-6)]).fit([x for lst in other_tad_raw for x in lst])
        other_tad_sc = [[sc_tad.transform_one(x) for x in lst] for lst in other_tad_raw]
        del other_tad_raw
        mu_tad, _ = fit_cross_family_prior_gpu(other_tad_sc, other_y, C_prior=0.01, device=device)
        del other_tad_sc
        X_fam_tad = [sc_tad.transform_one(x) for x in enc_ta_dense(fname)]
        fam_res["TaskAware_ESM2_EB"], fam_fs["TaskAware_ESM2_EB"] = run_nested_eb_arm(
            X_fam_tad, y_fam, seqs_fam, outer_folds, mu_tad, c_grid, gamma_grid, device, seed=seed + fi,
        )
        del mu_tad, X_fam_tad, ta_adapters

        # Encode others + target with TaskAware SAE
        def enc_ta_sae(f_key):
            ftr_k = fam_tr_feats[f_key]
            out = []
            for i in ann_tr_idx[f_key]:
                encs = [encode_sae_decomposed(ta_saes[l], ftr_k[i]["layer_reps"][l], device=device, k_wide=128) for l in audit_layers]
                z128 = np.hstack([e[1] for e in encs]).astype(np.float32)
                xnuis = np.hstack([e[2] for e in encs]).astype(np.float32)
                out.append(np.hstack([z128, xnuis]).astype(np.float32))
            return out

        other_tas_raw = [enc_ta_sae(f2) for f2 in others]
        sc_tas = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6)]).fit(
            [x for lst in other_tas_raw for x in lst]
        )
        other_tas_sc = [[sc_tas.transform_one(x) for x in lst] for lst in other_tas_raw]
        del other_tas_raw
        mu_tas, _ = fit_cross_family_prior_gpu(other_tas_sc, other_y, C_prior=0.01, device=device)
        del other_tas_sc
        X_fam_tas = [sc_tas.transform_one(x) for x in enc_ta_sae(fname)]
        fam_res["TaskAware_CAS_SAE_EB"], fam_fs["TaskAware_CAS_SAE_EB"] = run_nested_eb_arm(
            X_fam_tas, y_fam, seqs_fam, outer_folds, mu_tas, c_grid, gamma_grid, device, seed=seed + fi,
        )
        del mu_tas, X_fam_tas, ta_saes

        per_family[fname] = fam_res
        per_family_fs[fname] = fam_fs
        print(
            f"[R10-Dev s={seed}] [{fi+1}/{len(fam_names)}] {fname:24s} ({time.time()-tf:.1f}s) "
            f"CV_ESM={fam_res['CV_ESM2_Hidden']['auprc']:.3f} EB_ESM={fam_res['EB_ESM2_Hidden']['auprc']:.3f} "
            f"TA_ESM={fam_res['TaskAware_ESM2_EB']['auprc']:.3f} | "
            f"EB_SAE={fam_res['EB_CAS_SAE_Full']['auprc']:.3f} Res_SAE={fam_res['EB_CAS_SAE_Residual']['auprc']:.3f} "
            f"TA_SAE={fam_res['TaskAware_CAS_SAE_EB']['auprc']:.3f}",
            flush=True,
        )
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    macro = {
        m: {k: round(float(np.mean([per_family[f][m][k] for f in fam_names])), 5) for k in EXP3_METRICS}
        for m in ALL_DEV_METHODS
    }
    macro_fs = {
        m: {
            rk: round(float(np.mean([per_family_fs[f][m][rk] for f in fam_names])), 5)
            for rk in ("few_shot_k2", "few_shot_k5")
        }
        for m in ALL_DEV_METHODS
    }
    return {
        "seed": seed,
        "elapsed_sec": round(time.time() - t_s, 1),
        "macro": macro,
        "macro_few_shot": macro_fs,
        "per_family": per_family,
        "per_family_few_shot": per_family_fs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--cache_path", required=True)
    ap.add_argument("--gate_spec", default="results/round10_preregistered_gate.json")
    ap.add_argument("--out", default="results/round10_gate_decision.json")
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=30)
    ap.add_argument("--ta_epochs", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gate_spec = json.loads(Path(args.gate_spec).read_text())
    dataset = json.loads(Path(args.data).read_text())

    print(f"[R10-DevGate] Loading TRAIN-only features from {args.cache_path} on {device}", flush=True)
    cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    # Immediately drop ALL test_remote data to enforce zero test access
    for k in ("fam_te_feats", "hmm_te", "ann_te_idx", "ann_te_y", "pll_te"):
        cache.pop(k, None)
    gc.collect()

    fam_names = cache["fam_names"]
    audit_layers = cache["audit_layers"]
    neg_tr_feats = cache["neg_tr_feats"]
    fam_tr_feats = cache["fam_tr_feats"]
    ann_tr_idx = cache["ann_tr_idx"]
    ann_tr_y = cache["ann_tr_y"]

    dev_results = {}
    for seed in gate_spec["dev_seeds"]:
        dev_results[str(seed)] = run_dev_seed(
            seed, dataset, neg_tr_feats, fam_tr_feats, ann_tr_idx, ann_tr_y,
            fam_names, audit_layers, args, device,
        )

    gate_eval = evaluate_gate(dev_results, gate_spec)

    # 2-seed summary table
    seeds_str = [str(s) for s in gate_spec["dev_seeds"]]
    macro_2seed = {
        m: {
            k: round(float(np.mean([dev_results[s]["macro"][m][k] for s in seeds_str])), 5)
            for k in EXP3_METRICS
        }
        for m in ALL_DEV_METHODS
    }
    few_shot_2seed = {
        m: {
            rk: round(float(np.mean([dev_results[s]["macro_few_shot"][m][rk] for s in seeds_str])), 5)
            for rk in ("few_shot_k2", "few_shot_k5")
        }
        for m in ALL_DEV_METHODS
    }

    decision_payload = {
        "experiment": "BioAudit-Safe Round-10 Train-Only Nested Cluster-CV Dev & Gate",
        "model": cache["model"],
        "audit_layers": audit_layers,
        "elapsed_sec": round(time.time() - t0, 1),
        "gate_spec_path": args.gate_spec,
        **gate_eval,
        "macro_2seed_full_data": macro_2seed,
        "macro_2seed_few_shot": few_shot_2seed,
        "per_seed": dev_results,
    }
    atomic_write_json(Path(args.out), decision_payload)

    print(f"\n=== ROUND 10 DEV GATE DECISION: {gate_eval['status']} ({gate_eval['reason']}) ===", flush=True)
    for m in ALL_DEV_METHODS:
        s = macro_2seed[m]
        fs = few_shot_2seed[m]
        print(f"  {m:24s} Full AUPRC={s['auprc']:.4f} AUROC={s['auroc']:.4f} | K=2:{fs['few_shot_k2']:.4f} K=5:{fs['few_shot_k5']:.4f}", flush=True)

    if gate_eval["passed"]:
        sys.exit(0)
    else:
        print("[R10-DevGate] Exiting with code 42 (clean GATE_FAILED; downstream test jobs blocked).", flush=True)
        sys.exit(42)


if __name__ == "__main__":
    main()
