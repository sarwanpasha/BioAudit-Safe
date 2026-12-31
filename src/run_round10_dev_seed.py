"""BioAudit-Safe Round-10 Stage 2a: Per-Seed Train-Only Cluster-CV Dev Job (650M, Checkpointed).

- Loads ONLY negatives.train and families[*].train from the 650M cache; test_remote is deleted immediately.
- Computes 5-fold sequence-cluster-grouped CV grid over (C, gamma) for all 3 candidates and 4 dense controls
  (CV_ESM2_Hidden, CV_ESM2_Motif [for CV_ESM2_Best], EB_ESM2_Hidden, TaskAware_ESM2_EB).
- Low-memory: encodes SAE features on-the-fly with streaming BlockScaler and single-allocation prior fit (~14 GB peak RAM).
- Checkpoints after every family to <out>.ckpt.json and auto-resumes cleanly if restarted.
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
from run_round8_attribution import sym_motif_pool
from round10_core import (
    BlockScaler,
    C_GRID_R10,
    GAMMA_GRID_R10,
    apply_dense_adapter,
    atomic_write_json,
    encode_sae_decomposed,
    eval_grid_cluster_cv_eb,
    eval_grid_cluster_cv_per_family_std,
    finetune_task_aware_sae,
    fit_cross_family_prior_streaming,
    make_cluster_folds,
    select_lofo_global_dev_results,
    train_full_sae,
    train_task_aware_dense_adapter,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--cache_path", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=30)
    ap.add_argument("--ta_epochs", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = Path(args.out)
    ckpt_path = Path(str(out_path) + ".ckpt.json")
    sae_ckpt_path = Path(str(out_path) + ".sae.pt")

    print(f"[R10-DevSeed s={args.seed}] Loading TRAIN-only cache from {args.cache_path} on {device}", flush=True)
    dataset = json.loads(Path(args.data).read_text())
    cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    for k in ("fam_te_feats", "hmm_te", "ann_te_idx", "ann_te_y", "pll_te"):
        cache.pop(k, None)
    gc.collect()

    fam_names = cache["fam_names"]
    audit_layers = cache["audit_layers"]
    neg_tr_feats = cache["neg_tr_feats"]
    fam_tr_feats = cache["fam_tr_feats"]
    ann_tr_idx = cache["ann_tr_idx"]
    ann_tr_y = cache["ann_tr_y"]

    c_grid = list(C_GRID_R10)
    gamma_grid = list(GAMMA_GRID_R10)

    # Load or train full-data shared 3-layer SAE (saved alongside checkpoint for exact resume)
    mb.set_seed(args.seed)
    d_in = fam_tr_feats[fam_names[0]][0]["layer_reps"][audit_layers[0]].shape[1]
    d_sae = d_in * args.sae_mult
    n_l = len(audit_layers)
    d_sae_all = d_sae * n_l
    d_nuis_all = args.d_nuis * n_l
    d_dense_all = d_in * n_l

    if sae_ckpt_path.exists():
        print(f"[R10-DevSeed s={args.seed}] Resuming shared SAEs from {sae_ckpt_path}", flush=True)
        saved_saes = torch.load(sae_ckpt_path, map_location=device, weights_only=False)
        saes = {}
        for l in audit_layers:
            st = saved_saes[l]
            sae = mb.NuisanceOrthogonalTopKSAE(d_in, d_sae, k=args.sae_k, U_nuis=st["U_nuis"].to(device)).to(device)
            sae.load_state_dict(st["state_dict"])
            sae.eval()
            saes[l] = sae
    else:
        t_sae = time.time()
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
        sae_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {l: {"state_dict": saes[l].state_dict(), "U_nuis": saes[l].U_nuis.cpu()} for l in audit_layers},
            sae_ckpt_path,
        )
        print(f"[R10-DevSeed s={args.seed}] Trained + saved full-data 3-layer SAE in {time.time() - t_sae:.1f}s", flush=True)

    # Load per-family checkpoint if resuming
    raw_grid_by_family = {}
    if ckpt_path.exists():
        ck = json.loads(ckpt_path.read_text())
        raw_grid_by_family = ck.get("raw_grid_by_family", {})
        print(f"[R10-DevSeed s={args.seed}] Resuming from checkpoint: {len(raw_grid_by_family)}/{len(fam_names)} families done", flush=True)

    # Helper generators (on-the-fly encoding, zero 10 GB persistent copies)
    def gen_dense(f_key):
        ftr = fam_tr_feats[f_key]
        for i in ann_tr_idx[f_key]:
            yield np.hstack([ftr[i]["layer_reps"][l] for l in audit_layers]).astype(np.float32)

    def gen_sae_full(f_key, sae_dict):
        ftr = fam_tr_feats[f_key]
        for i in ann_tr_idx[f_key]:
            encs = [encode_sae_decomposed(sae_dict[l], ftr[i]["layer_reps"][l], device=device, k_wide=128) for l in audit_layers]
            z128 = np.hstack([e[1] for e in encs]).astype(np.float32)
            xnuis = np.hstack([e[2] for e in encs]).astype(np.float32)
            yield np.hstack([z128, xnuis]).astype(np.float32)

    def gen_sae_resid(f_key, sae_dict):
        ftr = fam_tr_feats[f_key]
        for i in ann_tr_idx[f_key]:
            encs = [encode_sae_decomposed(sae_dict[l], ftr[i]["layer_reps"][l], device=device, k_wide=128) for l in audit_layers]
            z128 = np.hstack([e[1] for e in encs]).astype(np.float32)
            xnuis = np.hstack([e[2] for e in encs]).astype(np.float32)
            resid = np.hstack([e[3] for e in encs]).astype(np.float32)
            yield np.hstack([z128, xnuis, resid]).astype(np.float32)

    for fi, fname in enumerate(fam_names):
        if fname in raw_grid_by_family:
            print(f"[R10-DevSeed s={args.seed}] [{fi+1}/{len(fam_names)}] {fname:24s} (cached in ckpt)", flush=True)
            continue

        tf = time.time()
        others = [f2 for f2 in fam_names if f2 != fname]
        other_y = [ann_tr_y[f2] for f2 in others]
        y_fam = ann_tr_y[fname]
        tr_recs = dataset["families"][fname]["train"]
        ftr_f = fam_tr_feats[fname]
        seqs_fam = [tr_recs[i]["sequence"][:ftr_f[i]["length"]] for i in ann_tr_idx[fname]]
        folds = make_cluster_folds(seqs_fam, n_folds=min(5, len(y_fam)))

        fam_grids = {}

        # 1. Per-family dense controls: CV_ESM2_Hidden & CV_ESM2_Motif
        X_fam_d_raw = list(gen_dense(fname))
        fam_grids["CV_ESM2_Hidden"] = eval_grid_cluster_cv_per_family_std(X_fam_d_raw, y_fam, folds, c_grid=c_grid, device=device)
        X_fam_m_raw = [sym_motif_pool(x) for x in X_fam_d_raw]
        fam_grids["CV_ESM2_Motif"] = eval_grid_cluster_cv_per_family_std(X_fam_m_raw, y_fam, folds, c_grid=c_grid, device=device)
        del X_fam_m_raw

        # 2. EB_ESM2_Hidden
        sc_d = BlockScaler([(d_dense_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_dense(f2))
        mu_d, _ = fit_cross_family_prior_streaming(
            lambda idx: gen_dense(others[idx]), other_y, sc_d, d_dense_all, C_prior=0.01, device=device,
        )
        X_fam_d_sc = [sc_d.transform_one(x) for x in X_fam_d_raw]
        del X_fam_d_raw
        fam_grids["EB_ESM2_Hidden"] = eval_grid_cluster_cv_eb(
            X_fam_d_sc, y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_d, device=device,
        )
        del mu_d, X_fam_d_sc

        # 3. Candidate 1: EB_CAS_SAE_Full
        d_sf = d_sae_all + d_nuis_all
        sc_sf = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6)]).fit_iter(
            x for f2 in others for x in gen_sae_full(f2, saes)
        )
        mu_sf, _ = fit_cross_family_prior_streaming(
            lambda idx: gen_sae_full(others[idx], saes), other_y, sc_sf, d_sf, C_prior=0.01, device=device,
        )
        X_fam_sf_sc = [sc_sf.transform_one(x) for x in gen_sae_full(fname, saes)]
        fam_grids["EB_CAS_SAE_Full"] = eval_grid_cluster_cv_eb(
            X_fam_sf_sc, y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_sf, device=device,
        )
        del mu_sf, X_fam_sf_sc

        # 4. Candidate 2: EB_CAS_SAE_Residual
        d_sr = d_sae_all + d_nuis_all + d_dense_all
        sc_sr = BlockScaler([
            (d_sae_all, "sparse_rms", 0.1),
            (d_nuis_all, "standard", 1e-6),
            (d_dense_all, "standard", 1e-6),
        ]).fit_iter(x for f2 in others for x in gen_sae_resid(f2, saes))
        mu_sr, _ = fit_cross_family_prior_streaming(
            lambda idx: gen_sae_resid(others[idx], saes), other_y, sc_sr, d_sr, C_prior=0.01, device=device,
        )
        X_fam_sr_sc = [sc_sr.transform_one(x) for x in gen_sae_resid(fname, saes)]
        fam_grids["EB_CAS_SAE_Residual"] = eval_grid_cluster_cv_eb(
            X_fam_sr_sc, y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_sr, device=device,
        )
        del mu_sr, X_fam_sr_sc

        # 5. Candidate 3 (TaskAware_CAS_SAE_EB) & Matched Dense Control (TaskAware_ESM2_EB)
        # Seed deterministically per (seed, family) so resume produces bit-identical models
        mb.set_seed(args.seed * 100 + fi)
        ta_saes, ta_adapters = {}, {}
        for l in audit_layers:
            other_reps_l = [fam_tr_feats[f2][i]["layer_reps"][l] for f2 in others for i in ann_tr_idx[f2]]
            other_y_flat = [y for f2 in others for y in ann_tr_y[f2]]
            ta_saes[l] = finetune_task_aware_sae(
                saes[l], other_reps_l, other_y_flat,
                epochs=args.ta_epochs, lr=1e-3, batch_size=2048, lambda_orth=0.5, lambda_site=0.5, device=device,
            )
            ta_adapters[l] = train_task_aware_dense_adapter(
                other_reps_l, other_y_flat,
                d_hidden_mult=2, epochs=args.ta_epochs, lr=1e-3, batch_size=2048, device=device,
            )

        def gen_tad(f_key):
            ftr_k = fam_tr_feats[f_key]
            for i in ann_tr_idx[f_key]:
                yield np.hstack([apply_dense_adapter(ta_adapters[l], ftr_k[i]["layer_reps"][l], device) for l in audit_layers]).astype(np.float32)

        sc_tad = BlockScaler([(d_dense_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_tad(f2))
        mu_tad, _ = fit_cross_family_prior_streaming(
            lambda idx: gen_tad(others[idx]), other_y, sc_tad, d_dense_all, C_prior=0.01, device=device,
        )
        X_fam_tad_sc = [sc_tad.transform_one(x) for x in gen_tad(fname)]
        fam_grids["TaskAware_ESM2_EB"] = eval_grid_cluster_cv_eb(
            X_fam_tad_sc, y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_tad, device=device,
        )
        del mu_tad, X_fam_tad_sc, ta_adapters

        sc_tas = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6)]).fit_iter(
            x for f2 in others for x in gen_sae_full(f2, ta_saes)
        )
        mu_tas, _ = fit_cross_family_prior_streaming(
            lambda idx: gen_sae_full(others[idx], ta_saes), other_y, sc_tas, d_sf, C_prior=0.01, device=device,
        )
        X_fam_tas_sc = [sc_tas.transform_one(x) for x in gen_sae_full(fname, ta_saes)]
        fam_grids["TaskAware_CAS_SAE_EB"] = eval_grid_cluster_cv_eb(
            X_fam_tas_sc, y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_tas, device=device,
        )
        del mu_tas, X_fam_tas_sc, ta_saes

        raw_grid_by_family[fname] = fam_grids
        atomic_write_json(ckpt_path, {"seed": args.seed, "raw_grid_by_family": raw_grid_by_family})

        def best_of(arm):
            return max(v["auprc"] for v in fam_grids[arm].values())

        print(
            f"[R10-DevSeed s={args.seed}] [{fi+1}/{len(fam_names)}] {fname:24s} ({time.time()-tf:.1f}s) "
            f"CV_ESM={best_of('CV_ESM2_Hidden'):.3f} EB_ESM={best_of('EB_ESM2_Hidden'):.3f} "
            f"TA_ESM={best_of('TaskAware_ESM2_EB'):.3f} | "
            f"EB_SAE={best_of('EB_CAS_SAE_Full'):.3f} Res_SAE={best_of('EB_CAS_SAE_Residual'):.3f} "
            f"TA_SAE={best_of('TaskAware_CAS_SAE_EB'):.3f}",
            flush=True,
        )
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    lofo_res = select_lofo_global_dev_results(raw_grid_by_family)
    payload = {
        "experiment": "BioAudit-Safe Round-10 Train-Only Cluster-CV Dev Seed (v2)",
        "model": cache["model"],
        "seed": args.seed,
        "audit_layers": audit_layers,
        "elapsed_sec": round(time.time() - t0, 1),
        "c_grid": c_grid,
        "gamma_grid": gamma_grid,
        **lofo_res,
        "raw_grid_by_family": raw_grid_by_family,
    }
    atomic_write_json(out_path, payload)
    if ckpt_path.exists():
        ckpt_path.unlink()
    if sae_ckpt_path.exists():
        sae_ckpt_path.unlink()

    print(f"\n=== ROUND 10 DEV SEED {args.seed} DONE ({payload['elapsed_sec']}s) ===", flush=True)
    for m, s in lofo_res["macro"].items():
        print(f"  {m:24s} LOFO-Selected AUPRC={s['auprc']:.4f} AUROC={s['auroc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
