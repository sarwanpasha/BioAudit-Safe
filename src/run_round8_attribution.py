"""BioAudit-Safe Round-8: Improved CAS-SAE Active-Site Attribution (650M, Parallel Per-Seed).

Evaluates frozen Round-8 Track A (unsupervised 1-pass + zero-target-label LOFO) and Track B
(supervised interpretable CAS-SAE vs matched dense ESM-2) methods ONCE on held-out remote homologs
(test_remote, 584 annotated proteins across 15 UniProt families), with identical protein-clustered
bootstrap (n_boot=1000) and paired 95% CIs against:
  - MaskedLM_PLL and HMM_Conservation (Track A)
  - TrainSup_ESM2_Hidden_Std and TrainSup_ESM2_Motif_Std (Track B)

Every design choice and hyperparameter was frozen strictly from train-only 5-fold protein-grouped CV
on ESM-2-8M (results/round8_pilots/pilot_r8_val_fast_8M.json and pilot_r8_trackA_sweep_8M.json)
with ZERO test_remote access.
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb
import run_round3_v2_multiseed as r3
from run_round7_attribution_supervised import (
    EXP3_METRICS,
    ci,
    extract_esm_with_lm_stats,
    log_sigmoid_np,
    protein_metrics,
    tokenize,
)

FROZEN_DESIGN = {
    "selection_protocol": (
        "Strictly train-only 5-fold protein-grouped CV on ESM-2-8M (2 seeds: 42, 43; 507 annotated "
        "train proteins; ZERO test_remote access). Evidence files: "
        "results/round8_pilots/pilot_r8_val_fast_8M.json and "
        "results/round8_pilots/pilot_r8_trackA_sweep_8M.json."
    ),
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
    "track_a_frozen_choices": {
        "atom_weighting": "Keep original CAS_SAE_Full (FocalFull rejected by train CV: 0.1522 vs 0.1703 AUPRC).",
        "link_function": "Precision-preserving soft-AND gate pp_gate(z, beta=1.5, lam=0.35) = log_sigmoid(1.5*z) + 0.35*softplus(z).",
        "hmm_term": (
            "Primary: softplus bonus 0.5*softplus(z_hmm) (CAS_SAE_PPTriGate_Bonus; train CV Enr@10 5.10x->5.58x, "
            "AUROC 0.7952->0.8164, P@10 0.2187->0.2378, never vetoes unaligned remote homologs). "
            "Secondary arms: confidence-weighted HMM (CAS_SAE_PPTriGate_Conf; AUROC 0.8229, Enr@10 5.36x) "
            "and static 0.75-weighted HMM (CAS_SAE_PPTriGate_W075; Enr@10 5.37x)."
        ),
        "lofo_zero_target_label": (
            "CAS_SAE_LOFO_Rich_Bal / _Unw: L2 LogReg (C=0.1, StandardScaler) on 16 scalar CAS-SAE + 1-pass + "
            "pp_gate features trained strictly on the OTHER 14 families' train splits."
        ),
    },
    "track_b_frozen_choices": {
        "inference_sparsity": "Widen frozen k=24 SAE inference top-k to k_inf=128 (97.5% sparse on 5,120-atom dictionary) + soft ReLU pre-TopK comparison arm.",
        "atom_scaling": "log1p(max(z, 0)) + train-only StandardScaler (fixes rare catalytic atom starvation under L2).",
        "motif_context": "Symmetric local motif-context pooling in atom space: concat(z[i], 0.5*(z[i-1]+z[i+1]), 0.5*(z[i-2]+z[i+2])). Matched dense ESM-2 motif arm included for fairness.",
        "regularization": "L2 LogisticRegression C=0.01 (atom-only / motif) and C=0.003 (+scalar channels), class_weight='balanced'; Welch screening rejected by train CV (-0.03 to -0.04 AUPRC).",
    },
}


def softplus_np(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -50.0, 20.0))))


def pp_gate(z, beta=1.5, lam=0.35):
    return log_sigmoid_np(beta * z) + lam * softplus_np(z)


def sym_motif_pool(Z):
    L = Z.shape[0]
    Zp = np.pad(Z, ((2, 2), (0, 0)), mode="edge")
    c0 = Z
    c1 = 0.5 * (Zp[1:1 + L] + Zp[3:3 + L])
    c2 = 0.5 * (Zp[0:L] + Zp[4:4 + L])
    return np.hstack([c0, c1, c2]).astype(np.float32)


def local_peak_contrast(v, radius=4, gamma=0.5):
    v = np.asarray(v, dtype=np.float64)
    vp = np.pad(v, (radius, radius), mode="edge")
    csum = np.cumsum(np.insert(vp, 0, 0.0))
    win_mean = (csum[2 * radius + 1:] - csum[:-2 * radius - 1]) / (2 * radius + 1)
    return v - gamma * win_mean


@torch.no_grad()
def sae_encode_variants(sae, rep_np, device="cuda", k_wide=128):
    x = torch.from_numpy(rep_np.astype(np.float32)).to(device)
    x_orth = sae.project_orthogonal(x)
    pre = F.relu(F.linear(x_orth - sae.b_pre, sae.W_enc, sae.b_enc))
    d_sae = pre.shape[-1]

    k24 = min(sae.k, d_sae)
    v24, i24 = torch.topk(pre, k=k24, dim=-1)
    z24 = torch.zeros_like(pre)
    z24.scatter_(-1, i24, v24)

    kw = min(k_wide, d_sae)
    vw, iw = torch.topk(pre, k=kw, dim=-1)
    zw = torch.zeros_like(pre)
    zw.scatter_(-1, iw, vw)

    x_hat = F.linear(z24, sae.W_dec) + sae.b_pre
    recon_err = (x_orth - x_hat).norm(dim=-1)
    orth_e = x_orth.norm(dim=-1)
    return (
        z24.cpu().numpy(),
        zw.cpu().numpy(),
        pre.cpu().numpy(),
        recon_err.cpu().numpy().astype(np.float64),
        orth_e.cpu().numpy().astype(np.float64),
    )


def fit_l2_logreg_gpu(X_tr_np, y_tr_np, C=0.1, class_weight="balanced", device="cuda", max_iter=100):
    """Exact sklearn-equivalent L2 LogisticRegression solved on GPU via L-BFGS."""
    n, d = X_tr_np.shape
    X = torch.as_tensor(X_tr_np, dtype=torch.float32, device=device)
    y = torch.as_tensor(y_tr_np, dtype=torch.float32, device=device)
    if class_weight == "balanced":
        n_pos = float((y == 1).sum().item())
        n_neg = float((y == 0).sum().item())
        w_pos = n / (2.0 * max(n_pos, 1.0))
        w_neg = n / (2.0 * max(n_neg, 1.0))
        sw = torch.where(y == 1, torch.full_like(y, w_pos), torch.full_like(y, w_neg))
    else:
        sw = torch.ones_like(y)

    w = torch.zeros(d, dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=max_iter, history_size=20,
        tolerance_grad=1e-5, tolerance_change=1e-7, line_search_fn="strong_wolfe"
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
    w_np = w.detach().cpu().numpy().astype(np.float64)
    b_val = float(b.detach().cpu().item())
    del X, y, sw, w, b, opt
    return w_np, b_val


def fit_and_score_sup(X_tr_list, y_tr_list, X_te_list, C=0.01, scale=True, log1p=False,
                      class_weight="balanced", device="cuda"):
    def prep(X):
        return np.log1p(np.maximum(X, 0.0)).astype(np.float32) if log1p else X.astype(np.float32)

    X_tr = np.vstack([prep(X) for X in X_tr_list])
    y_tr = np.concatenate(y_tr_list)
    if scale:
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)
        X_tr = (X_tr - mu) / sd
    else:
        mu, sd = None, None
    w, b = fit_l2_logreg_gpu(X_tr, y_tr, C=C, class_weight=class_weight, device=device)
    del X_tr
    preds = []
    for X in X_te_list:
        Xv = prep(X)
        if scale:
            Xv = (Xv - mu) / sd
        preds.append(Xv.astype(np.float64) @ w + b)
    if device == "cuda":
        torch.cuda.empty_cache()
    return preds


def run_unit_checks(device):
    # 1. GPU vs sklearn L2-LogReg exact equivalence
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 64)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.standard_normal(400) > 1.2).astype(np.int32)
    clf = LogisticRegression(C=0.05, max_iter=500, class_weight="balanced").fit(X, y)
    s_sk = clf.decision_function(X)
    w, b = fit_l2_logreg_gpu(X, y, C=0.05, class_weight="balanced", device=device)
    s_gpu = X @ w + b
    corr = float(np.corrcoef(s_sk, s_gpu)[0, 1])
    assert corr > 0.9999, f"GPU logreg mismatch: corr={corr}"
    # 2. pp_gate unsaturation on positive tail
    assert pp_gate(6.0, 1.5, 0.35) - pp_gate(3.0, 1.5, 0.35) > 0.9, "pp_gate saturated!"
    # 3. sym_motif_pool shape
    Z = rng.standard_normal((20, 16)).astype(np.float32)
    Zm = sym_motif_pool(Z)
    assert Zm.shape == (20, 48), f"Unexpected motif shape {Zm.shape}"
    print(f"[UnitCheck] PASSED (GPU vs sklearn corr={corr:.6f})", flush=True)


def compute_pll(model, tokenizer, seqs, mask_id, device, max_len, occ_batch):
    out = []
    for seq in seqs:
        # Residue features (extract_esm_with_lm_stats) keep sequence[:max_len], i.e. up to
        # max_len residues, and y_res is built over feat["length"]. tokenize() uses
        # max_length=max_len + 2, which leaves room for <cls> and <eos>, so a protein of
        # max_len residues is never truncated by the tokenizer. The previous cap of
        # max_len - 2 dropped the last two residues of proteins with length max_len-1 or
        # max_len (e.g. aldo_ket_red test_remote protein 36, length 384 -> PLL length 382),
        # which crashed protein_metrics. Use the same residue span as the features.
        L = min(len(seq), max_len)
        s_trunc = seq[:L]
        ids, am = tokenize(tokenizer, [s_trunc], device, max_len)
        if ids.shape[1] != L + 2:
            raise RuntimeError(
                f"compute_pll: tokenized length {ids.shape[1]} != residues {L} + 2 special tokens; "
                f"tokenizer truncation would misalign PLL with residue labels"
            )
        true_ids = ids[0, 1:1 + L]
        pll = np.zeros(L, dtype=np.float64)
        for s in range(0, L, occ_batch):
            e = min(L, s + occ_batch)
            bid = ids.repeat(e - s, 1)
            for j, pos in enumerate(range(s, e)):
                bid[j, pos + 1] = mask_id
            with torch.no_grad():
                lg = model(input_ids=bid, attention_mask=am.repeat(e - s, 1)).logits.float()
            lp = torch.log_softmax(lg, dim=-1)
            for j, pos in enumerate(range(s, e)):
                pll[pos] = float(lp[j, pos + 1, true_ids[pos]])
        out.append(pll)
    return out


def atomic_write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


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
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--unit_only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_unit_checks(device)
    if args.unit_only:
        return

    t0 = time.time()
    out_path = Path(args.out)
    ckpt_path = Path(str(out_path) + ".ckpt.json")
    print(f"[R8-Attr] model={args.model} seed={args.seed} device={device}", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    fam_names = list(dataset["families"].keys())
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
    print(f"[R8-Attr] n_layers={n_layers} audit_layers={audit_layers}", flush=True)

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
        f"[R8-Attr] Features + HMM extracted in {time.time() - t0:.1f}s "
        f"(ann_train={sum(len(v) for v in ann_tr.values())}, ann_test={sum(len(v) for v in ann_te.values())})",
        flush=True,
    )

    # Compute MaskedLM_PLL on annotated test_remote proteins
    t_pll = time.time()
    pll_te = {}
    for fname in fam_names:
        seqs = [rec["sequence"][:feat["length"]] for _, rec, feat, _ in ann_te[fname]]
        pll_te[fname] = compute_pll(model, tokenizer, seqs, mask_id, device, args.max_len, args.occ_batch)
    print(f"[R8-Attr] MaskedLM_PLL on test_remote done in {time.time() - t_pll:.1f}s", flush=True)

    # Free ESM-2 model from GPU before SAE training + GPU L-BFGS
    del model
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
    print(f"[R8-Attr] SAEs trained + neg encoded in {time.time() - t_sae:.1f}s", flush=True)

    # Pass 1: fit sequence-level detection weights w_tq[fname][l] and collect scalar LOFO features
    w_tq = {}
    lofo_tr_X, lofo_tr_y, lofo_te_X = {}, {}, {}

    def build_lofo_matrix(fname, idx_p, feat, hc, enc_by_l):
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

        # Collect train scalar LOFO features
        lofo_tr_X[fname], lofo_tr_y[fname] = [], []
        for idx_p, rec, feat, y_res in ann_tr[fname]:
            L = feat["length"]
            hc = np.asarray(hmm_tr[fname][idx_p][:L], dtype=np.float64)
            enc_by_l = {l: sae_encode_variants(saes[l], feat["layer_reps"][l], device) for l in audit_layers}
            lofo_tr_X[fname].append(build_lofo_matrix(fname, idx_p, feat, hc, enc_by_l))
            lofo_tr_y[fname].append(y_res)

        lofo_te_X[fname] = []
        for idx_p, rec, feat, y_res in ann_te[fname]:
            L = feat["length"]
            hc = np.asarray(hmm_te[fname][idx_p][:L], dtype=np.float64)
            enc_by_l = {l: sae_encode_variants(saes[l], feat["layer_reps"][l], device) for l in audit_layers}
            lofo_te_X[fname].append(build_lofo_matrix(fname, idx_p, feat, hc, enc_by_l))

    del neg_z24
    gc.collect()

    all_methods = [
        # Track A baselines
        "MaskedLM_PLL",
        "HMM_Conservation",
        "CAS_SAE_Full",
        "CAS_SAE_Constraint_1Pass",
        "CAS_SAE_TriGate_1Pass",
        # Track A frozen Round-8 unsupervised 1-pass
        "CAS_SAE_PPTriGate_Bonus",
        "CAS_SAE_PPTriGate_Conf",
        "CAS_SAE_PPTriGate_W075",
        # Track A zero-target-family LOFO
        "CAS_SAE_LOFO_Rich_Bal",
        "CAS_SAE_LOFO_Rich_Unw",
        # Track B matched dense & original baselines
        "TrainSup_ESM2_Hidden_Std",
        "TrainSup_ESM2_Hidden_Std_C001",
        "TrainSup_ESM2_Motif_Std",
        "Orig_CAS_SAE_TrainSup_Atoms",
        # Track B frozen Round-8 supervised CAS-SAE
        "CAS_SAE_z128_LogStd",
        "CAS_SAE_pre_LogStd",
        "CAS_SAE_z128_Motif_LogStd",
        "CAS_SAE_z128_Motif_Full",
        "CAS_SAE_pre_Motif_LogStd",
    ]

    prot = {f: {m: {k: [] for k in EXP3_METRICS} for m in all_methods} for f in fam_names}

    # Pass 2: per-family scoring (Track A + LOFO + Track B) with per-family checkpointing
    for fi, fname in enumerate(fam_names):
        tf = time.time()
        # Encode annotated train and test proteins for THIS family only (keeps RAM < 6 GB)
        enc_tr = {l: [sae_encode_variants(saes[l], feat["layer_reps"][l], device) for _, _, feat, _ in ann_tr[fname]] for l in audit_layers}
        enc_te = {l: [sae_encode_variants(saes[l], feat["layer_reps"][l], device) for _, _, feat, _ in ann_te[fname]] for l in audit_layers}

        # Fit LOFO heads on the OTHER 14 families' train splits
        oX = np.vstack([np.vstack(lofo_tr_X[f2]) for f2 in fam_names if f2 != fname and lofo_tr_X[f2]])
        oy = np.concatenate([np.concatenate(lofo_tr_y[f2]) for f2 in fam_names if f2 != fname and lofo_tr_y[f2]])
        sc_lofo = StandardScaler().fit(oX)
        oXs = sc_lofo.transform(oX)
        w_lb, b_lb = fit_l2_logreg_gpu(oXs, oy, C=0.1, class_weight="balanced", device=device)
        w_lu, b_lu = fit_l2_logreg_gpu(oXs, oy, C=0.1, class_weight=None, device=device)
        del oX, oy, oXs

        # Build Track B feature matrices for THIS family
        y_tr_list = [y for _, _, _, y in ann_tr[fname]]
        X_esm_tr = [np.hstack([feat["layer_reps"][l] for l in audit_layers]).astype(np.float32) for _, _, feat, _ in ann_tr[fname]]
        X_esm_te = [np.hstack([feat["layer_reps"][l] for l in audit_layers]).astype(np.float32) for _, _, feat, _ in ann_te[fname]]

        sup_preds = {}
        sup_preds["TrainSup_ESM2_Hidden_Std"] = fit_and_score_sup(X_esm_tr, y_tr_list, X_esm_te, C=0.1, scale=True, log1p=False, device=device)
        sup_preds["TrainSup_ESM2_Hidden_Std_C001"] = fit_and_score_sup(X_esm_tr, y_tr_list, X_esm_te, C=0.01, scale=True, log1p=False, device=device)
        X_esm_m_tr = [sym_motif_pool(x) for x in X_esm_tr]
        X_esm_m_te = [sym_motif_pool(x) for x in X_esm_te]
        sup_preds["TrainSup_ESM2_Motif_Std"] = fit_and_score_sup(X_esm_m_tr, y_tr_list, X_esm_m_te, C=0.01, scale=True, log1p=False, device=device)
        del X_esm_tr, X_esm_te, X_esm_m_tr, X_esm_m_te

        # Original CAS-SAE z24 raw
        X_z24_tr = [np.hstack([enc_tr[l][j][0] for l in audit_layers]).astype(np.float32) for j in range(len(ann_tr[fname]))]
        X_z24_te = [np.hstack([enc_te[l][j][0] for l in audit_layers]).astype(np.float32) for j in range(len(ann_te[fname]))]
        sup_preds["Orig_CAS_SAE_TrainSup_Atoms"] = fit_and_score_sup(X_z24_tr, y_tr_list, X_z24_te, C=0.1, scale=False, log1p=False, device=device)
        del X_z24_tr, X_z24_te

        # Scalar channels for Full arm
        def make_scalars(ann_list, hmm_arr, enc_d):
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

        X_sc_tr = make_scalars(ann_tr[fname], hmm_tr[fname], enc_tr)
        X_sc_te = make_scalars(ann_te[fname], hmm_te[fname], enc_te)

        # z128 arms
        X_z128_tr = [np.hstack([enc_tr[l][j][1] for l in audit_layers]).astype(np.float32) for j in range(len(ann_tr[fname]))]
        X_z128_te = [np.hstack([enc_te[l][j][1] for l in audit_layers]).astype(np.float32) for j in range(len(ann_te[fname]))]
        sup_preds["CAS_SAE_z128_LogStd"] = fit_and_score_sup(X_z128_tr, y_tr_list, X_z128_te, C=0.01, scale=True, log1p=True, device=device)
        X_z128_m_tr = [sym_motif_pool(x) for x in X_z128_tr]
        X_z128_m_te = [sym_motif_pool(x) for x in X_z128_te]
        del X_z128_tr, X_z128_te
        sup_preds["CAS_SAE_z128_Motif_LogStd"] = fit_and_score_sup(X_z128_m_tr, y_tr_list, X_z128_m_te, C=0.01, scale=True, log1p=True, device=device)
        X_z128_mf_tr = [np.hstack([np.log1p(np.maximum(a, 0.0)), b]) for a, b in zip(X_z128_m_tr, X_sc_tr)]
        X_z128_mf_te = [np.hstack([np.log1p(np.maximum(a, 0.0)), b]) for a, b in zip(X_z128_m_te, X_sc_te)]
        del X_z128_m_tr, X_z128_m_te
        sup_preds["CAS_SAE_z128_Motif_Full"] = fit_and_score_sup(X_z128_mf_tr, y_tr_list, X_z128_mf_te, C=0.003, scale=True, log1p=False, device=device)
        del X_z128_mf_tr, X_z128_mf_te, X_sc_tr, X_sc_te

        # pre-TopK soft ReLU arms
        X_pre_tr = [np.hstack([enc_tr[l][j][2] for l in audit_layers]).astype(np.float32) for j in range(len(ann_tr[fname]))]
        X_pre_te = [np.hstack([enc_te[l][j][2] for l in audit_layers]).astype(np.float32) for j in range(len(ann_te[fname]))]
        sup_preds["CAS_SAE_pre_LogStd"] = fit_and_score_sup(X_pre_tr, y_tr_list, X_pre_te, C=0.01, scale=True, log1p=True, device=device)
        X_pre_m_tr = [sym_motif_pool(x) for x in X_pre_tr]
        X_pre_m_te = [sym_motif_pool(x) for x in X_pre_te]
        del X_pre_tr, X_pre_te
        sup_preds["CAS_SAE_pre_Motif_LogStd"] = fit_and_score_sup(X_pre_m_tr, y_tr_list, X_pre_m_te, C=0.01, scale=True, log1p=True, device=device)
        del X_pre_m_tr, X_pre_m_te

        # Score every annotated test_remote protein for Track A + LOFO + Track B
        for j, (idx_p, rec, feat, y_res) in enumerate(ann_te[fname]):
            L = feat["length"]
            hc = np.asarray(hmm_te[fname][idx_p][:L], dtype=np.float64)
            cas_pure = np.mean([mb.zscore(enc_te[l][j][0] @ w_tq[fname][l]) for l in audit_layers], axis=0)
            orth_last = enc_te[last_layer][j][4]
            cas_full = 0.55 * mb.zscore(cas_pure) + 0.45 * mb.zscore(orth_last)
            zc = mb.zscore(cas_full)
            zl = mb.zscore(feat["wt_logodds"])
            zh = mb.zscore(hc)
            hmm_conf = min(1.0, float(np.mean(hc > 1e-6)) / 0.5)

            lxs = sc_lofo.transform(lofo_te_X[fname][j])
            attrs = {
                "MaskedLM_PLL": pll_te[fname][j],
                "HMM_Conservation": hc,
                "CAS_SAE_Full": cas_full,
                "CAS_SAE_Constraint_1Pass": 0.5 * log_sigmoid_np(zc) + log_sigmoid_np(zl),
                "CAS_SAE_TriGate_1Pass": 0.5 * log_sigmoid_np(1.5 * zc) + log_sigmoid_np(1.5 * zl) + log_sigmoid_np(1.5 * zh),
                "CAS_SAE_PPTriGate_Bonus": 0.5 * pp_gate(zc, 1.5, 0.35) + pp_gate(zl, 1.5, 0.35) + 0.5 * softplus_np(zh),
                "CAS_SAE_PPTriGate_Conf": 0.5 * pp_gate(zc, 1.5, 0.35) + pp_gate(zl, 1.5, 0.35) + hmm_conf * pp_gate(zh, 1.5, 0.35),
                "CAS_SAE_PPTriGate_W075": 0.5 * pp_gate(zc, 1.5, 0.35) + pp_gate(zl, 1.5, 0.35) + 0.75 * pp_gate(zh, 1.5, 0.35),
                "CAS_SAE_LOFO_Rich_Bal": lxs @ w_lb + b_lb,
                "CAS_SAE_LOFO_Rich_Unw": lxs @ w_lu + b_lu,
            }
            for m, plist in sup_preds.items():
                attrs[m] = plist[j]

            for m in all_methods:
                a_m = np.asarray(attrs[m])
                if a_m.ndim != 1 or a_m.shape[0] != len(y_res):
                    raise ValueError(
                        f"Attribution length mismatch: seed={args.seed} family={fname} "
                        f"family_protein_j={j} dataset_index={idx_p} method={m} "
                        f"attr_shape={tuple(a_m.shape)} y_res_len={len(y_res)} "
                        f"feat_length={L} raw_seq_len={len(rec['sequence'])}"
                    )
                pm = protein_metrics(y_res, a_m)
                for k in EXP3_METRICS:
                    prot[fname][m][k].append(pm[k])

        del enc_tr, enc_te, sup_preds
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        print(f"[R8-Attr] seed {args.seed}: [{fi + 1}/{len(fam_names)}] {fname} done ({time.time() - tf:.1f}s)", flush=True)
        atomic_write_json(ckpt_path, {"seed": args.seed, "completed_families": fam_names[:fi + 1], "prot": prot})

    # Protein-clustered bootstrap (n_boot=1000, identical to Round 4/7)
    B = args.n_boot
    per_family, draws = {}, {}
    for fi, fname in enumerate(fam_names):
        n_ann = len(prot[fname]["CAS_SAE_Full"]["auroc"])
        per_family[fname] = {"n_annotated_remote": n_ann, "methods": {}}
        draws[fname] = {}
        if n_ann == 0:
            continue
        rng = np.random.default_rng(args.seed * 1000 + fi + 777)
        idx = rng.integers(0, n_ann, size=(B, n_ann))
        for m in all_methods:
            per_family[fname]["methods"][m] = {}
            draws[fname][m] = {}
            for k in EXP3_METRICS:
                arr = np.asarray(prot[fname][m][k], dtype=np.float64)
                d = arr[idx].mean(axis=1)
                draws[fname][m][k] = d
                per_family[fname]["methods"][m][k] = round(float(arr.mean()), 4)
                per_family[fname]["methods"][m][f"{k}_ci95"] = ci(d)

    valid = [f for f in fam_names if per_family[f]["n_annotated_remote"] > 0]
    macro, macro_draws = {}, {}
    for m in all_methods:
        macro[m], macro_draws[m] = {}, {}
        for k in EXP3_METRICS:
            macro[m][k] = round(float(np.mean([per_family[f]["methods"][m][k] for f in valid])), 4)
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
        "experiment": "BioAudit-Safe Round-8 Improved CAS-SAE Active-Site Attribution",
        "model": args.model,
        "seed": args.seed,
        "audit_layers": audit_layers,
        "frozen_design": FROZEN_DESIGN,
        "n_families_valid": len(valid),
        "n_annotated_remote_total": int(sum(per_family[f]["n_annotated_remote"] for f in valid)),
        "elapsed_sec": round(time.time() - t0, 1),
        "methods": all_methods,
        "macro": macro,
        "paired_vs_MaskedLM_PLL": paired_block("MaskedLM_PLL"),
        "paired_vs_HMM_Conservation": paired_block("HMM_Conservation"),
        "paired_vs_TrainSup_ESM2_Hidden_Std": paired_block("TrainSup_ESM2_Hidden_Std"),
        "paired_vs_TrainSup_ESM2_Motif_Std": paired_block("TrainSup_ESM2_Motif_Std"),
        "per_family": per_family,
        "per_protein_raw": prot,
    }
    atomic_write_json(out_path, result)
    if ckpt_path.exists():
        ckpt_path.unlink()

    print(f"\n=== ROUND 8 SUMMARY (seed={args.seed}, elapsed={result['elapsed_sec']}s) ===")
    for m in all_methods:
        s = macro[m]
        print(f"  {m:32s} AUPRC={s['auprc']:.4f} AUROC={s['auroc']:.4f} Enr@10={s['top10_enrich']:.3f}x P@10={s['prec_at_10']:.4f}")


if __name__ == "__main__":
    main()
