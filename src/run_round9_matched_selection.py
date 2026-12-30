"""BioAudit-Safe Round-9: Fair Train-Only Regularization & Knob Selection (650M, Per-Seed).

Matched train-only hyperparameter selection protocol where BOTH CAS-SAE readouts and every dense
ESM-2 baseline select their L2 logistic-regression regularization strength C (and comparable
knobs: motif pooling on/off, atom representation, scalar channels) strictly via 5-fold
protein-grouped cross-validation on the TRAIN split of each family, with ZERO test_remote access.

Each method's train-selected configuration is then evaluated ONCE on held-out remote homologs
(test_remote, 584 annotated proteins across 15 UniProt families), reporting macro AUPRC, AUROC,
enrichment@10, precision@10, precision@10%, and paired protein-clustered bootstrap 95% CIs
against MaskedLM_PLL, HMM_Conservation, CV_ESM2_Hidden, CV_ESM2_Motif, CV_ESM2_Best, and
CV_ESM2_Full_Best, in the same JSON schema as Round 8.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb
import run_round3_v2_multiseed as r3
from run_round7_attribution_supervised import (
    EXP3_METRICS,
    ci,
    extract_esm_with_lm_stats,
    protein_metrics,
)
from run_round8_attribution import (
    atomic_write_json,
    compute_pll,
    fit_l2_logreg_gpu,
    pp_gate,
    run_unit_checks,
    sae_encode_variants,
    softplus_np,
    sym_motif_pool,
)

C_GRID_DEFAULT = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]

PROTOCOL_SPEC = {
    "selection_protocol": (
        "Strictly train-only 5-fold protein-grouped CV per family over annotated train proteins "
        "(ZERO test_remote access). Selection metric: mean protein-level AUPRC across CV folds. "
        "StandardScaler fit strictly inside each training fold."
    ),
    "c_grid": C_GRID_DEFAULT,
    "reference_backbone_and_sae": {
        "model": "facebook/esm2_t33_650M_UR50D",
        "audit_layers": [16, 24, 33],
        "max_len": 384,
        "d_nuis": 16,
        "sae_mult": 4,
        "sae_k_train": 24,
        "sae_epochs": 20,
        "lambda_orth": 0.5,
        "top_q": 8,
        "top_m": 32,
    },
    "matched_knobs": {
        "dense_esm2_arms": ["CV_ESM2_Hidden", "CV_ESM2_Motif", "CV_ESM2_Motif_Scalars", "CV_ESM2_Best", "CV_ESM2_Full_Best"],
        "cas_sae_arms": [
            "CV_CAS_SAE_z128", "CV_CAS_SAE_z128_Motif", "CV_CAS_SAE_z128_Motif_Full",
            "CV_CAS_SAE_pre", "CV_CAS_SAE_pre_Motif", "CV_CAS_SAE_Best", "CV_CAS_SAE_Full_Best",
        ],
    },
}


def fit_l2_logreg_gpu_preloaded(X, y, sw, C, max_iter=80):
    """Exact L2 LogisticRegression on pre-standardized GPU tensors (X, y, sw)."""
    n, d = X.shape
    w = torch.zeros(d, dtype=torch.float32, device=X.device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=max_iter, history_size=20,
        tolerance_grad=1e-5, tolerance_change=1e-7, line_search_fn="strong_wolfe",
    )
    inv_Cn = 1.0 / (C * n)

    def closure():
        opt.zero_grad()
        logits = X @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, y, weight=sw, reduction="mean")
        loss = bce + 0.5 * inv_Cn * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    w_out = w.detach().clone()
    b_out = float(b.detach().cpu().item())
    del w, b, opt
    return w_out, b_out


def make_balanced_weights(y_t):
    n = float(y_t.shape[0])
    n_pos = float((y_t == 1).sum().item())
    n_neg = float((y_t == 0).sum().item())
    w_pos = n / (2.0 * max(n_pos, 1.0))
    w_neg = n / (2.0 * max(n_neg, 1.0))
    return torch.where(y_t == 1, torch.full_like(y_t, w_pos), torch.full_like(y_t, w_neg))


def cv_select_and_score_sup(
    X_tr_list, y_tr_list, X_te_list, c_grid, folds,
    log1p=False, scale=True, device="cuda", max_iter=80,
):
    """Select C by protein-grouped CV on TRAIN only, refit once on full TRAIN, score TEST."""
    def prep(X):
        return np.log1p(np.maximum(X, 0.0)).astype(np.float32) if log1p else X.astype(np.float32)

    X_tr_p = [prep(X) for X in X_tr_list]
    cv_scores = {c: [] for c in c_grid}

    for tr_idx, va_idx in folds:
        X_f_tr = np.vstack([X_tr_p[i] for i in tr_idx])
        y_f_tr = np.concatenate([y_tr_list[i] for i in tr_idx])
        if scale:
            mu = X_f_tr.mean(axis=0, keepdims=True)
            sd = X_f_tr.std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd)
            X_f_tr = (X_f_tr - mu) / sd
        else:
            mu, sd = None, None

        Xt = torch.as_tensor(X_f_tr, dtype=torch.float32, device=device)
        yt = torch.as_tensor(y_f_tr, dtype=torch.float32, device=device)
        sw = make_balanced_weights(yt)
        del X_f_tr

        # Pre-upload validation proteins for this fold
        val_tensors = []
        for vi in va_idx:
            Xv = X_tr_p[vi]
            if scale:
                Xv = (Xv - mu) / sd
            val_tensors.append((torch.as_tensor(Xv, dtype=torch.float32, device=device), y_tr_list[vi]))

        for c in c_grid:
            w_t, b_val = fit_l2_logreg_gpu_preloaded(Xt, yt, sw, C=c, max_iter=max_iter)
            with torch.no_grad():
                for Xv_t, yv in val_tensors:
                    scores = (Xv_t @ w_t + b_val).cpu().numpy().astype(np.float64)
                    cv_scores[c].append(protein_metrics(yv, scores)["auprc"])
            del w_t

        del Xt, yt, sw, val_tensors
        if device == "cuda":
            torch.cuda.empty_cache()

    cv_means = {c: float(np.mean(cv_scores[c])) for c in c_grid}
    best_c = max(c_grid, key=lambda c: cv_means[c])
    best_cv = cv_means[best_c]

    # Refit ONCE on full train split with best_c and score test_remote
    X_full = np.vstack(X_tr_p)
    y_full = np.concatenate(y_tr_list)
    if scale:
        mu = X_full.mean(axis=0, keepdims=True)
        sd = X_full.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)
        X_full = (X_full - mu) / sd
    else:
        mu, sd = None, None

    Xt = torch.as_tensor(X_full, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_full, dtype=torch.float32, device=device)
    sw = make_balanced_weights(yt)
    del X_full
    w_t, b_val = fit_l2_logreg_gpu_preloaded(Xt, yt, sw, C=best_c, max_iter=100)
    w_np = w_t.cpu().numpy().astype(np.float64)
    del Xt, yt, sw, w_t

    preds = []
    for X in X_te_list:
        Xv = prep(X)
        if scale:
            Xv = (Xv - mu) / sd
        preds.append(Xv.astype(np.float64) @ w_np + b_val)

    del X_tr_p
    if device == "cuda":
        torch.cuda.empty_cache()

    return preds, {
        "best_C": best_c,
        "best_cv_auprc": round(best_cv, 5),
        "cv_auprc_by_C": {str(c): round(v, 5) for c, v in cv_means.items()},
    }


def run_r9_unit_checks(device):
    run_unit_checks(device)
    rng = np.random.default_rng(7)
    X_list = [rng.standard_normal((30, 16)).astype(np.float32) for _ in range(10)]
    y_list = [(X[:, 0] + 0.5 * rng.standard_normal(30) > 1.0).astype(np.int32) for X in X_list]
    for y in y_list:
        if y.sum() == 0:
            y[0] = 1
        if y.sum() == len(y):
            y[-1] = 0
    folds = list(KFold(n_splits=4, shuffle=True, random_state=42).split(np.arange(8)))
    preds, info = cv_select_and_score_sup(
        X_list[:8], y_list[:8], X_list[8:], c_grid=[1e-3, 1e-1], folds=folds[:3],
        log1p=False, scale=True, device=device, max_iter=40,
    )
    assert len(preds) == 2 and preds[0].shape == (30,)
    assert info["best_C"] in (1e-3, 1e-1)
    print(f"[R9-UnitCheck] PASSED (best_C={info['best_C']}, cv_auprc={info['best_cv_auprc']:.4f})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=20)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--occ_batch", type=int, default=64)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--max_families", type=int, default=0, help="0 = all families")
    ap.add_argument("--unit_only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_r9_unit_checks(device)
    if args.unit_only:
        return

    t0 = time.time()
    out_path = Path(args.out)
    ckpt_path = Path(str(out_path) + ".ckpt.json")
    c_grid = list(C_GRID_DEFAULT)
    print(f"[R9-MatchCV] model={args.model} seed={args.seed} device={device} c_grid={c_grid}", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    fam_names = list(dataset["families"].keys())
    if args.max_families > 0:
        fam_names = fam_names[:args.max_families]
    neg_tr_recs = dataset["negatives"]["train"]

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(args.model, local_files_only=True).to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    aa20 = list("ACDEFGHIKLMNPQRSTVWY")
    aa20_ids = [tokenizer.convert_tokens_to_ids(a) for a in aa20]
    mask_id = tokenizer.mask_token_id
    print(f"[R9-MatchCV] n_layers={n_layers} audit_layers={audit_layers} n_families={len(fam_names)}", flush=True)

    # Extract ESM-2 features + HMMs for train and test_remote
    neg_tr_feats = extract_esm_with_lm_stats(model, tokenizer, neg_tr_recs, audit_layers, aa20_ids, device, args.max_len)
    fam_tr_feats, fam_te_feats = {}, {}
    ann_tr, ann_te = {}, {}
    hmm_tr, hmm_te = {}, {}
    for fname in fam_names:
        tr_recs = dataset["families"][fname]["train"]
        te_recs = dataset["families"][fname]["test_remote"]
        ftr = extract_esm_with_lm_stats(model, tokenizer, tr_recs, audit_layers, aa20_ids, device, args.max_len)
        fte = extract_esm_with_lm_stats(model, tokenizer, te_recs, audit_layers, aa20_ids, device, args.max_len)
        fam_tr_feats[fname], fam_te_feats[fname] = ftr, fte

        hmm, alpha, bg = r3.build_family_hmm(tr_recs, fname)
        hmm_tr[fname], _ = r3.hmm_conservation_profiles(hmm, alpha, bg, [r["sequence"][:args.max_len] for r in tr_recs])
        hmm_te[fname], _ = r3.hmm_conservation_profiles(hmm, alpha, bg, [r["sequence"][:args.max_len] for r in te_recs])

        ann_tr[fname] = []
        for i, (rec, feat) in enumerate(zip(tr_recs, ftr)):
            L = feat["length"]
            sites = [int(p) for p in rec.get("functional_sites", []) if 0 <= int(p) < L]
            if 0 < len(sites) < L - 1:
                y = np.zeros(L, dtype=np.int32)
                y[sites] = 1
                ann_tr[fname].append((i, rec, feat, y))

        ann_te[fname] = []
        for i, (rec, feat) in enumerate(zip(te_recs, fte)):
            L = feat["length"]
            sites = [int(p) for p in rec.get("functional_sites", []) if 0 <= int(p) < L]
            if 0 < len(sites) < L - 1:
                y = np.zeros(L, dtype=np.int32)
                y[sites] = 1
                ann_te[fname].append((i, rec, feat, y))

    print(
        f"[R9-MatchCV] Features + HMM extracted in {time.time() - t0:.1f}s "
        f"(ann_train={sum(len(v) for v in ann_tr.values())}, ann_test={sum(len(v) for v in ann_te.values())})",
        flush=True,
    )

    # Compute MaskedLM_PLL on annotated test_remote proteins
    t_pll = time.time()
    pll_te = {}
    for fname in fam_names:
        seqs = [rec["sequence"][:feat["length"]] for _, rec, feat, _ in ann_te[fname]]
        pll_te[fname] = compute_pll(model, tokenizer, seqs, mask_id, device, args.max_len, args.occ_batch)
    print(f"[R9-MatchCV] MaskedLM_PLL done in {time.time() - t_pll:.1f}s", flush=True)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    # Train frozen-config CAS-SAE for this seed
    t_sae = time.time()
    mb.set_seed(args.seed)
    all_tr_reps = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
    for fname in fam_names:
        for l in audit_layers:
            all_tr_reps[l].extend([f["layer_reps"][l] for f in fam_tr_feats[fname]])

    saes = {}
    for l in audit_layers:
        U = mb.estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
        saes[l] = mb.train_sae(
            all_tr_reps[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
            epochs=args.sae_epochs, lambda_orth=0.5, device=device,
        )
    del all_tr_reps
    neg_z24 = {l: [mb.sae_encode_protein(saes[l], f["layer_reps"][l], device) for f in neg_tr_feats] for l in audit_layers}
    print(f"[R9-MatchCV] SAEs trained + neg encoded in {time.time() - t_sae:.1f}s", flush=True)

    # Pass 1: sequence-level detection weights + LOFO scalar features
    w_tq = {}
    lofo_tr_X, lofo_tr_y, lofo_te_X = {}, {}, {}

    def build_lofo_matrix(fname, feat, hc, enc_by_l):
        l0, l1, l2 = audit_layers
        cas_pure = np.mean([mb.zscore(enc_by_l[l][0] @ w_tq[fname][l]) for l in audit_layers], axis=0)
        orth_last = enc_by_l[last_layer][4]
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
            mb.zscore(enc_by_l[l0][4]),
            mb.zscore(enc_by_l[l1][4]),
            mb.zscore(enc_by_l[l2][4]),
            mb.zscore(enc_by_l[l0][3]),
            mb.zscore(enc_by_l[l1][3]),
            mb.zscore(enc_by_l[l2][3]),
            zl, ze, zm, zh,
            pp_gate(zc, 1.5, 0.35),
            pp_gate(zl, 1.5, 0.35),
            softplus_np(zh),
        ]).astype(np.float64)

    for fname in fam_names:
        w_tq[fname] = {}
        y_seq = np.array([1] * len(fam_tr_feats[fname]) + [0] * len(neg_tr_recs), dtype=np.int32)
        for l in audit_layers:
            pos_z24 = [mb.sae_encode_protein(saes[l], f["layer_reps"][l], device) for f in fam_tr_feats[fname]]
            X_seq = np.vstack([mb.topq_pool(z, q=args.top_q) for z in pos_z24 + neg_z24[l]])
            _, wf = mb.fit_lr_layer_scores(X_seq, y_seq, {})
            w_tq[fname][l] = wf

        lofo_tr_X[fname], lofo_tr_y[fname] = [], []
        for idx_p, rec, feat, y_res in ann_tr[fname]:
            L = feat["length"]
            hc = np.asarray(hmm_tr[fname][idx_p][:L], dtype=np.float64)
            enc_by_l = {l: sae_encode_variants(saes[l], feat["layer_reps"][l], device) for l in audit_layers}
            lofo_tr_X[fname].append(build_lofo_matrix(fname, feat, hc, enc_by_l))
            lofo_tr_y[fname].append(y_res)

        lofo_te_X[fname] = []
        for idx_p, rec, feat, y_res in ann_te[fname]:
            L = feat["length"]
            hc = np.asarray(hmm_te[fname][idx_p][:L], dtype=np.float64)
            enc_by_l = {l: sae_encode_variants(saes[l], feat["layer_reps"][l], device) for l in audit_layers}
            lofo_te_X[fname].append(build_lofo_matrix(fname, feat, hc, enc_by_l))

    del neg_z24
    gc.collect()

    all_methods = [
        "MaskedLM_PLL",
        "HMM_Conservation",
        "CAS_SAE_LOFO_Rich_Unw",
        "CV_ESM2_Hidden",
        "CV_ESM2_Motif",
        "CV_ESM2_Motif_Scalars",
        "CV_ESM2_Best",
        "CV_ESM2_Full_Best",
        "CV_CAS_SAE_z128",
        "CV_CAS_SAE_z128_Motif",
        "CV_CAS_SAE_z128_Motif_Full",
        "CV_CAS_SAE_pre",
        "CV_CAS_SAE_pre_Motif",
        "CV_CAS_SAE_Best",
        "CV_CAS_SAE_Full_Best",
    ]

    prot = {f: {m: {k: [] for k in EXP3_METRICS} for m in all_methods} for f in fam_names}
    selected_hyperparams = {}

    for fi, fname in enumerate(fam_names):
        tf = time.time()
        n_tr_p = len(ann_tr[fname])
        n_folds = min(args.n_folds, n_tr_p)
        folds = list(KFold(n_splits=n_folds, shuffle=True, random_state=args.seed).split(np.arange(n_tr_p)))

        enc_tr = {l: [sae_encode_variants(saes[l], feat["layer_reps"][l], device) for _, _, feat, _ in ann_tr[fname]] for l in audit_layers}
        enc_te = {l: [sae_encode_variants(saes[l], feat["layer_reps"][l], device) for _, _, feat, _ in ann_te[fname]] for l in audit_layers}

        # LOFO zero-target-family head (if >1 family)
        other_X = [np.vstack(lofo_tr_X[f2]) for f2 in fam_names if f2 != fname and lofo_tr_X[f2]]
        if other_X:
            oX = np.vstack(other_X)
            oy = np.concatenate([np.concatenate(lofo_tr_y[f2]) for f2 in fam_names if f2 != fname and lofo_tr_y[f2]])
            sc_lofo = StandardScaler().fit(oX)
            w_lu, b_lu = fit_l2_logreg_gpu(sc_lofo.transform(oX), oy, C=0.1, class_weight=None, device=device)
            del oX, oy
        else:
            sc_lofo, w_lu, b_lu = None, None, None

        y_tr_list = [y for _, _, _, y in ann_tr[fname]]
        fam_sel = {}
        sup_preds = {}

        # Non-SAE scalars (4 channels: LM stats + HMM) for matched dense ESM-2 scalar arm
        def make_base_scalars(ann_list, hmm_arr):
            out_sc = []
            for idx_p, _, feat, _ in ann_list:
                L = feat["length"]
                hc = np.asarray(hmm_arr[idx_p][:L], dtype=np.float64)
                out_sc.append(np.column_stack([
                    mb.zscore(feat["wt_logodds"]),
                    mb.zscore(feat["neg_ent"]),
                    mb.zscore(feat["top1_margin"]),
                    mb.zscore(hc),
                ]).astype(np.float32))
            return out_sc

        def make_full_scalars(ann_list, hmm_arr, enc_d):
            out_sc = []
            for j, (idx_p, _, feat, _) in enumerate(ann_list):
                L = feat["length"]
                hc = np.asarray(hmm_arr[idx_p][:L], dtype=np.float64)
                out_sc.append(np.column_stack([
                    mb.zscore(feat["wt_logodds"]),
                    mb.zscore(feat["neg_ent"]),
                    mb.zscore(feat["top1_margin"]),
                    mb.zscore(hc),
                    *[mb.zscore(enc_d[l][j][3]) for l in audit_layers],
                    *[mb.zscore(enc_d[l][j][4]) for l in audit_layers],
                ]).astype(np.float32))
            return out_sc

        X_bsc_tr = make_base_scalars(ann_tr[fname], hmm_tr[fname])
        X_bsc_te = make_base_scalars(ann_te[fname], hmm_te[fname])
        X_fsc_tr = make_full_scalars(ann_tr[fname], hmm_tr[fname], enc_tr)
        X_fsc_te = make_full_scalars(ann_te[fname], hmm_te[fname], enc_te)

        # --- Dense ESM-2 arms (all under identical 5-fold train-CV selection) ---
        X_esm_tr = [np.hstack([feat["layer_reps"][l] for l in audit_layers]).astype(np.float32) for _, _, feat, _ in ann_tr[fname]]
        X_esm_te = [np.hstack([feat["layer_reps"][l] for l in audit_layers]).astype(np.float32) for _, _, feat, _ in ann_te[fname]]
        sup_preds["CV_ESM2_Hidden"], fam_sel["CV_ESM2_Hidden"] = cv_select_and_score_sup(
            X_esm_tr, y_tr_list, X_esm_te, c_grid, folds, log1p=False, scale=True, device=device,
        )
        X_esm_m_tr = [sym_motif_pool(x) for x in X_esm_tr]
        X_esm_m_te = [sym_motif_pool(x) for x in X_esm_te]
        del X_esm_tr, X_esm_te
        sup_preds["CV_ESM2_Motif"], fam_sel["CV_ESM2_Motif"] = cv_select_and_score_sup(
            X_esm_m_tr, y_tr_list, X_esm_m_te, c_grid, folds, log1p=False, scale=True, device=device,
        )
        X_esm_ms_tr = [np.hstack([a, b]) for a, b in zip(X_esm_m_tr, X_bsc_tr)]
        X_esm_ms_te = [np.hstack([a, b]) for a, b in zip(X_esm_m_te, X_bsc_te)]
        del X_esm_m_tr, X_esm_m_te, X_bsc_tr, X_bsc_te
        sup_preds["CV_ESM2_Motif_Scalars"], fam_sel["CV_ESM2_Motif_Scalars"] = cv_select_and_score_sup(
            X_esm_ms_tr, y_tr_list, X_esm_ms_te, c_grid, folds, log1p=False, scale=True, device=device,
        )
        del X_esm_ms_tr, X_esm_ms_te

        # Joint train-CV selection for dense ESM-2
        best_esm_arm = max(["CV_ESM2_Hidden", "CV_ESM2_Motif"], key=lambda k: fam_sel[k]["best_cv_auprc"])
        sup_preds["CV_ESM2_Best"] = sup_preds[best_esm_arm]
        fam_sel["CV_ESM2_Best"] = {"chosen_arm": best_esm_arm, **fam_sel[best_esm_arm]}

        best_esm_full_arm = max(
            ["CV_ESM2_Hidden", "CV_ESM2_Motif", "CV_ESM2_Motif_Scalars"],
            key=lambda k: fam_sel[k]["best_cv_auprc"],
        )
        sup_preds["CV_ESM2_Full_Best"] = sup_preds[best_esm_full_arm]
        fam_sel["CV_ESM2_Full_Best"] = {"chosen_arm": best_esm_full_arm, **fam_sel[best_esm_full_arm]}

        # --- CAS-SAE z128 arms (identical 5-fold train-CV selection) ---
        X_z128_tr = [np.hstack([enc_tr[l][j][1] for l in audit_layers]).astype(np.float32) for j in range(n_tr_p)]
        X_z128_te = [np.hstack([enc_te[l][j][1] for l in audit_layers]).astype(np.float32) for j in range(len(ann_te[fname]))]
        sup_preds["CV_CAS_SAE_z128"], fam_sel["CV_CAS_SAE_z128"] = cv_select_and_score_sup(
            X_z128_tr, y_tr_list, X_z128_te, c_grid, folds, log1p=True, scale=True, device=device,
        )
        X_z128_m_tr = [sym_motif_pool(x) for x in X_z128_tr]
        X_z128_m_te = [sym_motif_pool(x) for x in X_z128_te]
        del X_z128_tr, X_z128_te
        sup_preds["CV_CAS_SAE_z128_Motif"], fam_sel["CV_CAS_SAE_z128_Motif"] = cv_select_and_score_sup(
            X_z128_m_tr, y_tr_list, X_z128_m_te, c_grid, folds, log1p=True, scale=True, device=device,
        )
        X_z128_mf_tr = [np.hstack([np.log1p(np.maximum(a, 0.0)), b]) for a, b in zip(X_z128_m_tr, X_fsc_tr)]
        X_z128_mf_te = [np.hstack([np.log1p(np.maximum(a, 0.0)), b]) for a, b in zip(X_z128_m_te, X_fsc_te)]
        del X_z128_m_tr, X_z128_m_te, X_fsc_tr, X_fsc_te
        sup_preds["CV_CAS_SAE_z128_Motif_Full"], fam_sel["CV_CAS_SAE_z128_Motif_Full"] = cv_select_and_score_sup(
            X_z128_mf_tr, y_tr_list, X_z128_mf_te, c_grid, folds, log1p=False, scale=True, device=device,
        )
        del X_z128_mf_tr, X_z128_mf_te

        # --- CAS-SAE pre-TopK ReLU arms (identical 5-fold train-CV selection) ---
        X_pre_tr = [np.hstack([enc_tr[l][j][2] for l in audit_layers]).astype(np.float32) for j in range(n_tr_p)]
        X_pre_te = [np.hstack([enc_te[l][j][2] for l in audit_layers]).astype(np.float32) for j in range(len(ann_te[fname]))]
        sup_preds["CV_CAS_SAE_pre"], fam_sel["CV_CAS_SAE_pre"] = cv_select_and_score_sup(
            X_pre_tr, y_tr_list, X_pre_te, c_grid, folds, log1p=True, scale=True, device=device,
        )
        X_pre_m_tr = [sym_motif_pool(x) for x in X_pre_tr]
        X_pre_m_te = [sym_motif_pool(x) for x in X_pre_te]
        del X_pre_tr, X_pre_te
        sup_preds["CV_CAS_SAE_pre_Motif"], fam_sel["CV_CAS_SAE_pre_Motif"] = cv_select_and_score_sup(
            X_pre_m_tr, y_tr_list, X_pre_m_te, c_grid, folds, log1p=True, scale=True, device=device,
        )
        del X_pre_m_tr, X_pre_m_te

        # Joint train-CV selection for CAS-SAE
        best_sae_arm = max(
            ["CV_CAS_SAE_z128", "CV_CAS_SAE_z128_Motif", "CV_CAS_SAE_pre", "CV_CAS_SAE_pre_Motif"],
            key=lambda k: fam_sel[k]["best_cv_auprc"],
        )
        sup_preds["CV_CAS_SAE_Best"] = sup_preds[best_sae_arm]
        fam_sel["CV_CAS_SAE_Best"] = {"chosen_arm": best_sae_arm, **fam_sel[best_sae_arm]}

        best_sae_full_arm = max(
            ["CV_CAS_SAE_z128", "CV_CAS_SAE_z128_Motif", "CV_CAS_SAE_z128_Motif_Full", "CV_CAS_SAE_pre", "CV_CAS_SAE_pre_Motif"],
            key=lambda k: fam_sel[k]["best_cv_auprc"],
        )
        sup_preds["CV_CAS_SAE_Full_Best"] = sup_preds[best_sae_full_arm]
        fam_sel["CV_CAS_SAE_Full_Best"] = {"chosen_arm": best_sae_full_arm, **fam_sel[best_sae_full_arm]}

        selected_hyperparams[fname] = fam_sel

        # Score every annotated test_remote protein ONCE
        for j, (idx_p, rec, feat, y_res) in enumerate(ann_te[fname]):
            L = feat["length"]
            hc = np.asarray(hmm_te[fname][idx_p][:L], dtype=np.float64)
            lofo_score = (sc_lofo.transform(lofo_te_X[fname][j]) @ w_lu + b_lu) if sc_lofo is not None else np.zeros(L)
            attrs = {
                "MaskedLM_PLL": pll_te[fname][j],
                "HMM_Conservation": hc,
                "CAS_SAE_LOFO_Rich_Unw": lofo_score,
            }
            for m, plist in sup_preds.items():
                attrs[m] = plist[j]
            for m in all_methods:
                pm = protein_metrics(y_res, np.asarray(attrs[m]))
                for k in EXP3_METRICS:
                    prot[fname][m][k].append(pm[k])

        del enc_tr, enc_te, sup_preds
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        print(
            f"[R9-MatchCV] [{fi + 1}/{len(fam_names)}] {fname:24s} ({time.time() - tf:.1f}s) "
            f"ESM2_Best={np.mean(prot[fname]['CV_ESM2_Best']['auprc']):.3f}({fam_sel['CV_ESM2_Best']['chosen_arm']},C={fam_sel['CV_ESM2_Best']['best_C']}) "
            f"SAE_Best={np.mean(prot[fname]['CV_CAS_SAE_Best']['auprc']):.3f}({fam_sel['CV_CAS_SAE_Best']['chosen_arm']},C={fam_sel['CV_CAS_SAE_Best']['best_C']}) "
            f"SAE_Full={np.mean(prot[fname]['CV_CAS_SAE_Full_Best']['auprc']):.3f}(C={fam_sel['CV_CAS_SAE_Full_Best']['best_C']})",
            flush=True,
        )
        atomic_write_json(ckpt_path, {"completed_families": fi + 1, "selected_hyperparams": selected_hyperparams, "prot": prot})

    # Protein-clustered bootstrap (n_boot=1000) identical to Round 8
    rng = np.random.default_rng(args.seed + 9000)
    valid = [f for f in fam_names if len(prot[f]["MaskedLM_PLL"]["auroc"]) > 0]
    per_family = {}
    draws = {f: {m: {k: np.zeros(args.n_boot, dtype=np.float64) for k in EXP3_METRICS} for m in all_methods} for f in valid}

    for f in valid:
        n_p = len(prot[f]["MaskedLM_PLL"]["auroc"])
        per_family[f] = {"n_annotated_remote": n_p}
        idx_boot = rng.integers(0, n_p, size=(args.n_boot, n_p))
        for m in all_methods:
            per_family[f][m] = {}
            for k in EXP3_METRICS:
                arr = np.asarray(prot[f][m][k], dtype=np.float64)
                per_family[f][m][k] = round(float(arr.mean()), 4)
                draws[f][m][k] = arr[idx_boot].mean(axis=1)

    macro = {}
    macro_draws = {m: {} for m in all_methods}
    for m in all_methods:
        macro[m] = {}
        for k in EXP3_METRICS:
            macro[m][k] = round(float(np.mean([per_family[f][m][k] for f in valid])), 4)
            md = np.mean([draws[f][m][k] for f in valid], axis=0)
            macro_draws[m][k] = md
            macro[m][f"{k}_ci95"] = ci(md)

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

    result = {
        "experiment": "BioAudit-Safe Round-9 Fair Train-Only Regularization & Knob Selection",
        "model": args.model,
        "seed": args.seed,
        "audit_layers": audit_layers,
        "frozen_design": PROTOCOL_SPEC,
        "n_families_valid": len(valid),
        "n_annotated_remote_total": int(sum(per_family[f]["n_annotated_remote"] for f in valid)),
        "elapsed_sec": round(time.time() - t0, 1),
        "methods": all_methods,
        "macro": macro,
        "paired_vs_MaskedLM_PLL": paired_block("MaskedLM_PLL"),
        "paired_vs_HMM_Conservation": paired_block("HMM_Conservation"),
        "paired_vs_CV_ESM2_Hidden": paired_block("CV_ESM2_Hidden"),
        "paired_vs_CV_ESM2_Motif": paired_block("CV_ESM2_Motif"),
        "paired_vs_CV_ESM2_Best": paired_block("CV_ESM2_Best"),
        "paired_vs_CV_ESM2_Full_Best": paired_block("CV_ESM2_Full_Best"),
        "selected_hyperparams": selected_hyperparams,
        "per_family": per_family,
        "per_protein_raw": prot,
    }
    atomic_write_json(out_path, result)
    if ckpt_path.exists():
        ckpt_path.unlink()

    print(f"\n=== ROUND 9 SUMMARY (seed={args.seed}, elapsed={result['elapsed_sec']}s) ===")
    for m in all_methods:
        s = macro[m]
        print(f"  {m:28s} AUPRC={s['auprc']:.4f} AUROC={s['auroc']:.4f} Enr@10={s['top10_enrich']:.3f}x P@10={s['prec_at_10']:.4f}")


if __name__ == "__main__":
    main()
