"""BioAudit-Safe Round-10 Stage 3: Held-Out Test Evaluation (650M, Per-Seed, v2).

Uses the EXACT SAME Leave-One-Family-Out (LOFO) global (C, gamma) selection protocol as dev:
  Pass 1 (TRAIN only): compute 5-fold cluster-grouped CV grid for each family and arm (with per-family checkpointing).
  Pass 2 (TRAIN -> TEST ONCE): for each target family f, select the global (C*, gamma*) that maximizes mean
  5-fold cluster-CV AUPRC across the OTHER 14 families' train splits, refit ONCE on family f's full train split,
  and score test_remote ONCE.
Also evaluates pre-specified few-shot (K=2, K=5) with proper independent CV_ESM2_Best selection.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb
from run_round7_attribution_supervised import EXP3_METRICS, ci, protein_metrics
from run_round8_attribution import fit_l2_logreg_gpu, pp_gate, softplus_np, sym_motif_pool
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
    refit_and_score_eb,
    refit_and_score_per_family_std,
    train_full_sae,
    train_task_aware_dense_adapter,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--cache_path", required=True)
    ap.add_argument("--gate_decision", default="results/round10_gate_decision.json")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=30)
    ap.add_argument("--ta_epochs", type=int, default=10)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gate = json.loads(Path(args.gate_decision).read_text())
    if not gate.get("passed") or gate.get("status") != "GATE_PASSED" or not gate.get("selected_candidate"):
        print(f"[R10-Test] Refusing to run: gate did not pass ({gate.get('status')}).", flush=True)
        sys.exit(42)

    winner = gate["selected_candidate"]
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = Path(args.out)
    ckpt_grid_path = Path(str(out_path) + ".grid.ckpt.json")
    ckpt_test_path = Path(str(out_path) + ".test.ckpt.json")
    sae_ckpt_path = Path(str(out_path) + ".sae.pt")
    print(f"[R10-Test s={args.seed}] winner={winner} device={device}", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    fam_names = cache["fam_names"]
    audit_layers = cache["audit_layers"]
    last_layer = audit_layers[-1]
    neg_tr_feats = cache["neg_tr_feats"]
    fam_tr_feats = cache["fam_tr_feats"]
    fam_te_feats = cache["fam_te_feats"]
    hmm_tr = cache["hmm_tr"]
    hmm_te = cache["hmm_te"]
    ann_tr_idx = cache["ann_tr_idx"]
    ann_te_idx = cache["ann_te_idx"]
    ann_tr_y = cache["ann_tr_y"]
    ann_te_y = cache["ann_te_y"]
    pll_te = cache["pll_te"]

    c_grid = list(C_GRID_R10)
    gamma_grid = list(GAMMA_GRID_R10)

    d_in = fam_tr_feats[fam_names[0]][0]["layer_reps"][audit_layers[0]].shape[1]
    d_sae = d_in * args.sae_mult
    n_l = len(audit_layers)
    d_sae_all = d_sae * n_l
    d_nuis_all = args.d_nuis * n_l
    d_dense_all = d_in * n_l
    d_sf = d_sae_all + d_nuis_all
    d_sr = d_sae_all + d_nuis_all + d_dense_all

    # Train or resume shared full-data 3-layer SAE
    mb.set_seed(args.seed)
    if sae_ckpt_path.exists():
        saved_saes = torch.load(sae_ckpt_path, map_location=device, weights_only=False)
        saes = {}
        for l in audit_layers:
            st = saved_saes[l]
            sae = mb.NuisanceOrthogonalTopKSAE(d_in, d_sae, k=args.sae_k, U_nuis=st["U_nuis"].to(device)).to(device)
            sae.load_state_dict(st["state_dict"])
            sae.eval()
            saes[l] = sae
    else:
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

    # Helper generators (train or test_remote)
    def gen_dense(f_key, is_te=False):
        ff = fam_te_feats[f_key] if is_te else fam_tr_feats[f_key]
        idxs = ann_te_idx[f_key] if is_te else ann_tr_idx[f_key]
        for i in idxs:
            yield np.hstack([ff[i]["layer_reps"][l] for l in audit_layers]).astype(np.float32)

    def gen_sae_full(f_key, sae_dict, is_te=False):
        ff = fam_te_feats[f_key] if is_te else fam_tr_feats[f_key]
        idxs = ann_te_idx[f_key] if is_te else ann_tr_idx[f_key]
        for i in idxs:
            encs = [encode_sae_decomposed(sae_dict[l], ff[i]["layer_reps"][l], device=device, k_wide=128) for l in audit_layers]
            z128 = np.hstack([e[1] for e in encs]).astype(np.float32)
            xnuis = np.hstack([e[2] for e in encs]).astype(np.float32)
            yield np.hstack([z128, xnuis]).astype(np.float32)

    def gen_sae_resid(f_key, sae_dict, is_te=False):
        ff = fam_te_feats[f_key] if is_te else fam_tr_feats[f_key]
        idxs = ann_te_idx[f_key] if is_te else ann_tr_idx[f_key]
        for i in idxs:
            encs = [encode_sae_decomposed(sae_dict[l], ff[i]["layer_reps"][l], device=device, k_wide=128) for l in audit_layers]
            z128 = np.hstack([e[1] for e in encs]).astype(np.float32)
            xnuis = np.hstack([e[2] for e in encs]).astype(np.float32)
            resid = np.hstack([e[3] for e in encs]).astype(np.float32)
            yield np.hstack([z128, xnuis, resid]).astype(np.float32)

    # Zero-target-label LOFO head setup
    neg_z24 = {l: [mb.sae_encode_protein(saes[l], f["layer_reps"][l], device) for f in neg_tr_feats] for l in audit_layers}
    w_tq = {}
    lofo_tr_X, lofo_tr_y, lofo_te_X = {}, {}, {}

    def build_lofo_matrix(fname, feat, hc, enc_by_l):
        l0, l1, l2 = audit_layers
        cas_pure = np.mean([mb.zscore(enc_by_l[l][0] @ w_tq[fname][l]) for l in audit_layers], axis=0)
        orth_last = enc_by_l[last_layer][5]
        cas_full = 0.55 * mb.zscore(cas_pure) + 0.45 * mb.zscore(orth_last)
        zc = mb.zscore(cas_full)
        zl = mb.zscore(feat["wt_logodds"])
        ze = mb.zscore(feat["neg_ent"])
        zm = mb.zscore(feat["top1_margin"])
        zh = mb.zscore(hc)
        return np.column_stack([
            mb.zscore(enc_by_l[l0][0] @ w_tq[fname][l0]),
            mb.zscore(enc_by_l[l1][0] @ w_tq[fname][l1]),
            mb.zscore(enc_by_l[l2][0] @ w_tq[fname][l2]),
            mb.zscore(enc_by_l[l0][5]),
            mb.zscore(enc_by_l[l1][5]),
            mb.zscore(enc_by_l[l2][5]),
            mb.zscore(enc_by_l[l0][4]),
            mb.zscore(enc_by_l[l1][4]),
            mb.zscore(enc_by_l[l2][4]),
            zl, ze, zm, zh,
            pp_gate(zc, 1.5, 0.35),
            pp_gate(zl, 1.5, 0.35),
            softplus_np(zh),
        ]).astype(np.float64)

    seqs_tr = {}
    for fname in fam_names:
        w_tq[fname] = {}
        y_seq = np.array([1] * len(fam_tr_feats[fname]) + [0] * len(neg_tr_feats), dtype=np.int32)
        for l in audit_layers:
            pos_z24 = [mb.sae_encode_protein(saes[l], f["layer_reps"][l], device) for f in fam_tr_feats[fname]]
            X_seq = np.vstack([mb.topq_pool(z, q=args.top_q) for z in pos_z24 + neg_z24[l]])
            _, wf = mb.fit_lr_layer_scores(X_seq, y_seq, {})
            w_tq[fname][l] = wf
        tr_recs = dataset["families"][fname]["train"]
        ftr, fte = fam_tr_feats[fname], fam_te_feats[fname]
        seqs_tr[fname] = [tr_recs[i]["sequence"][:ftr[i]["length"]] for i in ann_tr_idx[fname]]
        lofo_tr_X[fname], lofo_tr_y[fname], lofo_te_X[fname] = [], [], []
        for idx_p, y_res in zip(ann_tr_idx[fname], ann_tr_y[fname]):
            feat = ftr[idx_p]
            hc = np.asarray(hmm_tr[fname][idx_p][:feat["length"]], dtype=np.float64)
            enc_by_l = {l: encode_sae_decomposed(saes[l], feat["layer_reps"][l], device=device, k_wide=128) for l in audit_layers}
            lofo_tr_X[fname].append(build_lofo_matrix(fname, feat, hc, enc_by_l))
            lofo_tr_y[fname].append(y_res)
        for idx_p in ann_te_idx[fname]:
            feat = fte[idx_p]
            hc = np.asarray(hmm_te[fname][idx_p][:feat["length"]], dtype=np.float64)
            enc_by_l = {l: encode_sae_decomposed(saes[l], feat["layer_reps"][l], device=device, k_wide=128) for l in audit_layers}
            lofo_te_X[fname].append(build_lofo_matrix(fname, feat, hc, enc_by_l))
    del neg_z24
    gc.collect()

    # =========================================================================
    # PASS 1 (TRAIN ONLY): 5-fold cluster-CV grids for LOFO global selection
    # =========================================================================
    train_grids = {}
    if ckpt_grid_path.exists():
        train_grids = json.loads(ckpt_grid_path.read_text()).get("train_grids", {})
        print(f"[R10-Test s={args.seed}] Resumed Pass-1 grids: {len(train_grids)}/{len(fam_names)}", flush=True)

    for fi, fname in enumerate(fam_names):
        if fname in train_grids:
            continue
        tf = time.time()
        others = [f2 for f2 in fam_names if f2 != fname]
        other_y = [ann_tr_y[f2] for f2 in others]
        y_fam = ann_tr_y[fname]
        folds = make_cluster_folds(seqs_tr[fname], n_folds=min(5, len(y_fam)))
        fg = {}

        X_d_raw = list(gen_dense(fname, False))
        fg["CV_ESM2_Hidden"] = eval_grid_cluster_cv_per_family_std(X_d_raw, y_fam, folds, c_grid=c_grid, device=device)
        fg["CV_ESM2_Motif"] = eval_grid_cluster_cv_per_family_std([sym_motif_pool(x) for x in X_d_raw], y_fam, folds, c_grid=c_grid, device=device)

        sc_d = BlockScaler([(d_dense_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_dense(f2, False))
        mu_d, _ = fit_cross_family_prior_streaming(lambda idx: gen_dense(others[idx], False), other_y, sc_d, d_dense_all, C_prior=0.01, device=device)
        fg["EB_ESM2_Hidden"] = eval_grid_cluster_cv_eb([sc_d.transform_one(x) for x in X_d_raw], y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_d, device=device)
        del X_d_raw, mu_d

        # TaskAware_ESM2_EB
        mb.set_seed(args.seed * 100 + fi)
        ta_adapters = {}
        for l in audit_layers:
            other_reps_l = [fam_tr_feats[f2][i]["layer_reps"][l] for f2 in others for i in ann_tr_idx[f2]]
            other_y_flat = [y for f2 in others for y in ann_tr_y[f2]]
            ta_adapters[l] = train_task_aware_dense_adapter(other_reps_l, other_y_flat, d_hidden_mult=2, epochs=args.ta_epochs, lr=1e-3, batch_size=2048, device=device)

        def gen_tad(f_key, is_te=False):
            ff = fam_te_feats[f_key] if is_te else fam_tr_feats[f_key]
            idxs = ann_te_idx[f_key] if is_te else ann_tr_idx[f_key]
            for i in idxs:
                yield np.hstack([apply_dense_adapter(ta_adapters[l], ff[i]["layer_reps"][l], device) for l in audit_layers]).astype(np.float32)

        sc_tad = BlockScaler([(d_dense_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_tad(f2, False))
        mu_tad, _ = fit_cross_family_prior_streaming(lambda idx: gen_tad(others[idx], False), other_y, sc_tad, d_dense_all, C_prior=0.01, device=device)
        fg["TaskAware_ESM2_EB"] = eval_grid_cluster_cv_eb([sc_tad.transform_one(x) for x in gen_tad(fname, False)], y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_tad, device=device)
        del mu_tad, ta_adapters

        # Single winning candidate
        if winner == "EB_CAS_SAE_Full":
            sc_w = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_sae_full(f2, saes, False))
            mu_w, _ = fit_cross_family_prior_streaming(lambda idx: gen_sae_full(others[idx], saes, False), other_y, sc_w, d_sf, C_prior=0.01, device=device)
            fg[winner] = eval_grid_cluster_cv_eb([sc_w.transform_one(x) for x in gen_sae_full(fname, saes, False)], y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_w, device=device)
            del mu_w
        elif winner == "EB_CAS_SAE_Residual":
            sc_w = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6), (d_dense_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_sae_resid(f2, saes, False))
            mu_w, _ = fit_cross_family_prior_streaming(lambda idx: gen_sae_resid(others[idx], saes, False), other_y, sc_w, d_sr, C_prior=0.01, device=device)
            fg[winner] = eval_grid_cluster_cv_eb([sc_w.transform_one(x) for x in gen_sae_resid(fname, saes, False)], y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_w, device=device)
            del mu_w
        elif winner == "TaskAware_CAS_SAE_EB":
            mb.set_seed(args.seed * 100 + fi)
            ta_saes = {}
            for l in audit_layers:
                other_reps_l = [fam_tr_feats[f2][i]["layer_reps"][l] for f2 in others for i in ann_tr_idx[f2]]
                other_y_flat = [y for f2 in others for y in ann_tr_y[f2]]
                ta_saes[l] = finetune_task_aware_sae(saes[l], other_reps_l, other_y_flat, epochs=args.ta_epochs, lr=1e-3, batch_size=2048, lambda_orth=0.5, lambda_site=0.5, device=device)
            sc_w = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_sae_full(f2, ta_saes, False))
            mu_w, _ = fit_cross_family_prior_streaming(lambda idx: gen_sae_full(others[idx], ta_saes, False), other_y, sc_w, d_sf, C_prior=0.01, device=device)
            fg[winner] = eval_grid_cluster_cv_eb([sc_w.transform_one(x) for x in gen_sae_full(fname, ta_saes, False)], y_fam, folds, c_grid=c_grid, gamma_grid=gamma_grid, prior_w=mu_w, device=device)
            del mu_w, ta_saes
        else:
            raise ValueError(f"Unknown winner: {winner}")

        train_grids[fname] = fg
        atomic_write_json(ckpt_grid_path, {"train_grids": train_grids})
        print(f"[R10-Test s={args.seed}] Pass-1 [{fi+1}/{len(fam_names)}] {fname:24s} ({time.time()-tf:.1f}s)", flush=True)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    # =========================================================================
    # PASS 2 (REFIT ONCE & SCORE TEST_REMOTE ONCE using LOFO-selected (C*, gamma*))
    # =========================================================================
    all_methods = [
        "MaskedLM_PLL",
        "HMM_Conservation",
        "CAS_SAE_LOFO_Rich_Unw",
        "CV_ESM2_Hidden",
        "CV_ESM2_Best",
        "EB_ESM2_Hidden",
        "TaskAware_ESM2_EB",
        winner,
    ]
    fs_methods = ["CV_ESM2_Hidden", "CV_ESM2_Best", "EB_ESM2_Hidden", "TaskAware_ESM2_EB", winner]

    prot = {f: {m: {k: [] for k in EXP3_METRICS} for m in all_methods} for f in fam_names}
    selected_hyperparams = {}
    few_shot_res = {f: {} for f in fam_names}
    if ckpt_test_path.exists():
        ck = json.loads(ckpt_test_path.read_text())
        prot = ck["prot"]
        selected_hyperparams = ck["selected_hyperparams"]
        few_shot_res = ck["few_shot_res"]
        print(f"[R10-Test s={args.seed}] Resumed Pass-2: {len(selected_hyperparams)}/{len(fam_names)}", flush=True)

    for fi, fname in enumerate(fam_names):
        if fname in selected_hyperparams:
            continue
        tf = time.time()
        others = [f2 for f2 in fam_names if f2 != fname]
        other_y = [ann_tr_y[f2] for f2 in others]
        y_tr_list = ann_tr_y[fname]
        y_te_list = ann_te_y[fname]

        # Select global (C*, gamma*) strictly from the OTHER 14 families' train cluster-CV
        def lofo_best(arm):
            keys = list(train_grids[fname][arm].keys())
            bk = max(keys, key=lambda k: float(np.mean([train_grids[f2][arm][k]["auprc"] for f2 in others])))
            bm = float(np.mean([train_grids[f2][arm][bk]["auprc"] for f2 in others]))
            c_s, g_s = bk.split("|")
            return float(c_s), float(g_s), bm

        fam_sel = {}
        sup_preds = {}

        # LOFO zero-target-family head
        oX = np.vstack([np.vstack(lofo_tr_X[f2]) for f2 in others])
        oy = np.concatenate([np.concatenate(lofo_tr_y[f2]) for f2 in others])
        sc_lofo = StandardScaler().fit(oX)
        w_lu, b_lu = fit_l2_logreg_gpu(sc_lofo.transform(oX), oy, C=0.1, class_weight=None, device=device)
        del oX, oy

        # CV_ESM2_Hidden & CV_ESM2_Best (Hidden vs Motif chosen by LOFO other-14 mean)
        c_h, _, m_h = lofo_best("CV_ESM2_Hidden")
        c_m, _, m_m = lofo_best("CV_ESM2_Motif")
        X_d_tr = list(gen_dense(fname, False))
        X_d_te = list(gen_dense(fname, True))
        sup_preds["CV_ESM2_Hidden"] = refit_and_score_per_family_std(X_d_tr, y_tr_list, X_d_te, c_h, device=device)
        fam_sel["CV_ESM2_Hidden"] = {"best_C": c_h, "best_gamma": 0.0, "other14_mean_auprc": round(m_h, 5)}

        X_m_tr = [sym_motif_pool(x) for x in X_d_tr]
        X_m_te = [sym_motif_pool(x) for x in X_d_te]
        best_dense_arm = "CV_ESM2_Hidden" if m_h >= m_m else "CV_ESM2_Motif"
        if best_dense_arm == "CV_ESM2_Hidden":
            sup_preds["CV_ESM2_Best"] = sup_preds["CV_ESM2_Hidden"]
            fam_sel["CV_ESM2_Best"] = {"chosen_arm": "CV_ESM2_Hidden", "best_C": c_h, "other14_mean_auprc": round(m_h, 5)}
        else:
            sup_preds["CV_ESM2_Best"] = refit_and_score_per_family_std(X_m_tr, y_tr_list, X_m_te, c_m, device=device)
            fam_sel["CV_ESM2_Best"] = {"chosen_arm": "CV_ESM2_Motif", "best_C": c_m, "other14_mean_auprc": round(m_m, 5)}

        # EB_ESM2_Hidden
        c_eb, g_eb, m_eb = lofo_best("EB_ESM2_Hidden")
        sc_d = BlockScaler([(d_dense_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_dense(f2, False))
        mu_d, _ = fit_cross_family_prior_streaming(lambda idx: gen_dense(others[idx], False), other_y, sc_d, d_dense_all, C_prior=0.01, device=device)
        X_tr_d = [sc_d.transform_one(x) for x in X_d_tr]
        X_te_d = [sc_d.transform_one(x) for x in X_d_te]
        sup_preds["EB_ESM2_Hidden"] = refit_and_score_eb(X_tr_d, y_tr_list, X_te_d, c_eb, g_eb, mu_d, device=device)
        fam_sel["EB_ESM2_Hidden"] = {"best_C": c_eb, "best_gamma": g_eb, "other14_mean_auprc": round(m_eb, 5)}

        # TaskAware_ESM2_EB
        c_ta, g_ta, m_ta = lofo_best("TaskAware_ESM2_EB")
        mb.set_seed(args.seed * 100 + fi)
        ta_adapters = {}
        for l in audit_layers:
            other_reps_l = [fam_tr_feats[f2][i]["layer_reps"][l] for f2 in others for i in ann_tr_idx[f2]]
            other_y_flat = [y for f2 in others for y in ann_tr_y[f2]]
            ta_adapters[l] = train_task_aware_dense_adapter(other_reps_l, other_y_flat, d_hidden_mult=2, epochs=args.ta_epochs, lr=1e-3, batch_size=2048, device=device)

        def gen_tad(f_key, is_te=False):
            ff = fam_te_feats[f_key] if is_te else fam_tr_feats[f_key]
            idxs = ann_te_idx[f_key] if is_te else ann_tr_idx[f_key]
            for i in idxs:
                yield np.hstack([apply_dense_adapter(ta_adapters[l], ff[i]["layer_reps"][l], device) for l in audit_layers]).astype(np.float32)

        sc_tad = BlockScaler([(d_dense_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_tad(f2, False))
        mu_tad, _ = fit_cross_family_prior_streaming(lambda idx: gen_tad(others[idx], False), other_y, sc_tad, d_dense_all, C_prior=0.01, device=device)
        X_tr_tad = [sc_tad.transform_one(x) for x in gen_tad(fname, False)]
        X_te_tad = [sc_tad.transform_one(x) for x in gen_tad(fname, True)]
        sup_preds["TaskAware_ESM2_EB"] = refit_and_score_eb(X_tr_tad, y_tr_list, X_te_tad, c_ta, g_ta, mu_tad, device=device)
        fam_sel["TaskAware_ESM2_EB"] = {"best_C": c_ta, "best_gamma": g_ta, "other14_mean_auprc": round(m_ta, 5)}
        del ta_adapters

        # Single winning candidate
        c_w, g_w, m_w = lofo_best(winner)
        if winner == "EB_CAS_SAE_Full":
            sc_w = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_sae_full(f2, saes, False))
            mu_w, _ = fit_cross_family_prior_streaming(lambda idx: gen_sae_full(others[idx], saes, False), other_y, sc_w, d_sf, C_prior=0.01, device=device)
            X_tr_w = [sc_w.transform_one(x) for x in gen_sae_full(fname, saes, False)]
            X_te_w = [sc_w.transform_one(x) for x in gen_sae_full(fname, saes, True)]
        elif winner == "EB_CAS_SAE_Residual":
            sc_w = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6), (d_dense_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_sae_resid(f2, saes, False))
            mu_w, _ = fit_cross_family_prior_streaming(lambda idx: gen_sae_resid(others[idx], saes, False), other_y, sc_w, d_sr, C_prior=0.01, device=device)
            X_tr_w = [sc_w.transform_one(x) for x in gen_sae_resid(fname, saes, False)]
            X_te_w = [sc_w.transform_one(x) for x in gen_sae_resid(fname, saes, True)]
        elif winner == "TaskAware_CAS_SAE_EB":
            mb.set_seed(args.seed * 100 + fi)
            ta_saes = {}
            for l in audit_layers:
                other_reps_l = [fam_tr_feats[f2][i]["layer_reps"][l] for f2 in others for i in ann_tr_idx[f2]]
                other_y_flat = [y for f2 in others for y in ann_tr_y[f2]]
                ta_saes[l] = finetune_task_aware_sae(saes[l], other_reps_l, other_y_flat, epochs=args.ta_epochs, lr=1e-3, batch_size=2048, lambda_orth=0.5, lambda_site=0.5, device=device)
            sc_w = BlockScaler([(d_sae_all, "sparse_rms", 0.1), (d_nuis_all, "standard", 1e-6)]).fit_iter(x for f2 in others for x in gen_sae_full(f2, ta_saes, False))
            mu_w, _ = fit_cross_family_prior_streaming(lambda idx: gen_sae_full(others[idx], ta_saes, False), other_y, sc_w, d_sf, C_prior=0.01, device=device)
            X_tr_w = [sc_w.transform_one(x) for x in gen_sae_full(fname, ta_saes, False)]
            X_te_w = [sc_w.transform_one(x) for x in gen_sae_full(fname, ta_saes, True)]
            del ta_saes
        sup_preds[winner] = refit_and_score_eb(X_tr_w, y_tr_list, X_te_w, c_w, g_w, mu_w, device=device)
        fam_sel[winner] = {"best_C": c_w, "best_gamma": g_w, "other14_mean_auprc": round(m_w, 5)}

        # Pre-specified few-shot (K=2, 5) using the LOFO-selected (C*, gamma*), 3 subsamples/family
        rng_fs = np.random.default_rng(args.seed * 100 + fi)
        for K in (2, 5):
            if len(y_tr_list) < K:
                continue
            fs_scores = {m: [] for m in fs_methods}
            for _ in range(3):
                sub = rng_fs.choice(len(y_tr_list), size=K, replace=False)
                y_sub = [y_tr_list[i] for i in sub]
                p_cv = refit_and_score_per_family_std([X_d_tr[i] for i in sub], y_sub, X_d_te, c_h, device=device)
                if best_dense_arm == "CV_ESM2_Hidden":
                    p_best = p_cv
                else:
                    p_best = refit_and_score_per_family_std([X_m_tr[i] for i in sub], y_sub, X_m_te, c_m, device=device)
                p_eb = refit_and_score_eb([X_tr_d[i] for i in sub], y_sub, X_te_d, c_eb, g_eb, mu_d, device=device)
                p_ta = refit_and_score_eb([X_tr_tad[i] for i in sub], y_sub, X_te_tad, c_ta, g_ta, mu_tad, device=device)
                p_w = refit_and_score_eb([X_tr_w[i] for i in sub], y_sub, X_te_w, c_w, g_w, mu_w, device=device)
                for mname, plist in (
                    ("CV_ESM2_Hidden", p_cv), ("CV_ESM2_Best", p_best),
                    ("EB_ESM2_Hidden", p_eb), ("TaskAware_ESM2_EB", p_ta), (winner, p_w),
                ):
                    fs_scores[mname].append(float(np.mean([protein_metrics(y_te_list[j], plist[j])["auprc"] for j in range(len(y_te_list))])))
            few_shot_res[fname][f"few_shot_k{K}"] = {m: round(float(np.mean(v)), 5) for m, v in fs_scores.items()}

        del X_d_tr, X_d_te, X_m_tr, X_m_te, mu_d, mu_tad, mu_w, X_tr_d, X_te_d, X_tr_tad, X_te_tad, X_tr_w, X_te_w
        selected_hyperparams[fname] = fam_sel

        for j, (idx_p, y_res) in enumerate(zip(ann_te_idx[fname], y_te_list)):
            L = fam_te_feats[fname][idx_p]["length"]
            hc = np.asarray(hmm_te[fname][idx_p][:L], dtype=np.float64)
            s_lofo = sc_lofo.transform(lofo_te_X[fname][j]) @ w_lu + b_lu
            scores = {
                "MaskedLM_PLL": pll_te[fname][j],
                "HMM_Conservation": hc,
                "CAS_SAE_LOFO_Rich_Unw": s_lofo,
                **{m: sup_preds[m][j] for m in sup_preds},
            }
            for m, sc in scores.items():
                pm_j = protein_metrics(y_res, sc)
                for k in EXP3_METRICS:
                    prot[fname][m][k].append(pm_j[k])

        atomic_write_json(ckpt_test_path, {"prot": prot, "selected_hyperparams": selected_hyperparams, "few_shot_res": few_shot_res})
        print(
            f"[R10-Test s={args.seed}] Pass-2 [{fi+1}/{len(fam_names)}] {fname:24s} ({time.time()-tf:.1f}s) "
            f"CV_ESM={np.mean(prot[fname]['CV_ESM2_Hidden']['auprc']):.3f} "
            f"EB_ESM={np.mean(prot[fname]['EB_ESM2_Hidden']['auprc']):.3f} "
            f"TA_ESM={np.mean(prot[fname]['TaskAware_ESM2_EB']['auprc']):.3f} "
            f"{winner}={np.mean(prot[fname][winner]['auprc']):.3f}",
            flush=True,
        )
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    valid = [f for f in fam_names if len(ann_te_idx[f]) > 0]
    per_family = {}
    for f in valid:
        per_family[f] = {"n_annotated_remote": len(ann_te_idx[f])}
        for m in all_methods:
            per_family[f][m] = {k: round(float(np.mean(prot[f][m][k])), 4) for k in EXP3_METRICS}

    macro = {
        m: {k: round(float(np.mean([per_family[f][m][k] for f in valid])), 4) for k in EXP3_METRICS}
        for m in all_methods
    }

    # Paired protein-clustered bootstrap (1000 draws, exact Round 9 schema)
    rng = np.random.default_rng(args.seed + 1000)
    fam_draws = {f: rng.integers(0, len(ann_te_idx[f]), size=(args.n_boot, len(ann_te_idx[f]))) for f in valid}
    macro_draws = {m: {k: np.zeros(args.n_boot) for k in EXP3_METRICS} for m in all_methods}
    for m in all_methods:
        for k in EXP3_METRICS:
            acc = np.zeros(args.n_boot)
            for f in valid:
                arr = np.asarray(prot[f][m][k], dtype=np.float64)
                acc += arr[fam_draws[f]].mean(axis=1)
            macro_draws[m][k] = acc / len(valid)

    def paired_block(ref_name):
        blk = {}
        for m in all_methods:
            if m == ref_name:
                continue
            blk[f"{m}_minus_{ref_name}"] = {}
            for k in EXP3_METRICS:
                diff_pt = macro[m][k] - macro[ref_name][k]
                c = ci(macro_draws[m][k] - macro_draws[ref_name][k])
                blk[f"{m}_minus_{ref_name}"][k] = {
                    "diff": round(float(diff_pt), 4),
                    "ci95": c,
                    "ci_excludes_zero_pos": bool(c[0] > 0.0),
                }
        return blk

    few_shot_macro = {}
    for rk in ("few_shot_k2", "few_shot_k5"):
        fams_k = [f for f in valid if rk in few_shot_res[f]]
        if fams_k:
            few_shot_macro[rk] = {
                m: round(float(np.mean([few_shot_res[f][rk][m] for f in fams_k])), 4)
                for m in fs_methods
            }

    result = {
        "experiment": "BioAudit-Safe Round-10 Gated Supervised Attribution (650M, v2)",
        "model": cache["model"],
        "seed": args.seed,
        "selected_candidate": winner,
        "gate_decision_path": args.gate_decision,
        "audit_layers": audit_layers,
        "n_families_valid": len(valid),
        "n_annotated_remote_total": int(sum(per_family[f]["n_annotated_remote"] for f in valid)),
        "elapsed_sec": round(time.time() - t0, 1),
        "methods": all_methods,
        "macro": macro,
        "macro_few_shot": few_shot_macro,
        "paired_vs_MaskedLM_PLL": paired_block("MaskedLM_PLL"),
        "paired_vs_HMM_Conservation": paired_block("HMM_Conservation"),
        "paired_vs_CV_ESM2_Hidden": paired_block("CV_ESM2_Hidden"),
        "paired_vs_CV_ESM2_Best": paired_block("CV_ESM2_Best"),
        "paired_vs_EB_ESM2_Hidden": paired_block("EB_ESM2_Hidden"),
        "paired_vs_TaskAware_ESM2_EB": paired_block("TaskAware_ESM2_EB"),
        "selected_hyperparams": selected_hyperparams,
        "per_family": per_family,
        "per_family_few_shot": few_shot_res,
        "per_protein_raw": prot,
    }
    atomic_write_json(out_path, result)
    for p in (ckpt_grid_path, ckpt_test_path, sae_ckpt_path):
        if p.exists():
            p.unlink()

    print(f"\n=== ROUND 10 TEST SUMMARY (seed={args.seed}, winner={winner}, elapsed={result['elapsed_sec']}s) ===")
    for m in all_methods:
        s = macro[m]
        print(f"  {m:24s} AUPRC={s['auprc']:.4f} AUROC={s['auroc']:.4f} Enr@10={s['top10_enrich']:.3f}x P@10={s['prec_at_10']:.4f}")


if __name__ == "__main__":
    main()
