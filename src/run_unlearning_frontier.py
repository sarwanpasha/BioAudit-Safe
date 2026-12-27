"""BioAudit-Safe Round 3: REMOVAL-UTILITY PARETO FRONTIER under stronger weight-space unlearning.

Builds on run_nonlinear_unlearning.py (imported, not modified): same pure-PyTorch rank-8 LoRA adapters on the
query/key/value/output attention projections of every block from the first audited layer to the last layer
(ESM-2 650M: blocks 16..33), same frozen CAS-SAE audit (multi-layer dictionaries + contrastively selected motif
atoms fitted on the PRE-unlearning model), same twilight-zone splits.

Two stronger unlearning methods, each swept over a step budget (checkpoints e.g. 0,15,30,60,100):

  RMU  (Representation Misdirection for Unlearning; Li et al., 2024)
       L = mean_{x in target} mean_{l in audit} mean_i || h_l(x)_i - c * s_l * u_l ||^2 / s_l^2
           + alpha * mean_{x in retain} mean_l mean_i || h_l(x)_i - h_l^0(x)_i ||^2 / s_l^2
       u_l : fixed random unit vector per audited layer; s_l : median pre-unlearning target residue norm at l;
       c   : steering scale (rmu_c).

  Adaptive auditor-aware LoRA unlearning (knows the multi-layer CAS-SAE auditor)
       L = w_probe * mean_x softplus( (logit_g(meanpool h_L(x)) - mu_neg) / sd_neg )      (linear-probe margin)
           + w_motif * mean_x mean_{l in audit} mean_i || Q_l^T P_perp,l h_l(x)_i ||^2 / e_l   (motif-subspace energy)
           + lambda_pres * retain preservation (cosine + relative MSE vs pre-unlearning retain reps)
       Q_l : orthonormal basis of the span of the selected CAS-SAE motif atoms at layer l (the auditor's S_f);
       P_perp,l : the auditor's nuisance-orthogonal projection at layer l.

Metrics at every checkpoint (adapters restored to the exact initial state before every family and method):
  FrozenProbe_Linear_SignInv, Refit_Linear_SignInv, Vanilla_TopK_SAE_After, CAS_SAE_After (3-layer),
  CAS_SAE_LastLayer_After, Fresh10_CAS_Strict, Fresh10_Linear_Strict (+ sign-invariant / per-layer variants),
  Utility_OtherFam_Linear_Frozen_AUROC, Utility_OtherFam_Linear_Refit_AUROC, Utility_OtherFam_CAS_Frozen_AUROC,
  Retain_Rep_Cosine, Bg_Rep_Cosine, LFD_Retention_Emp, Dir_Retention_Thm3.
"""
import argparse, json, math, os, sys, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForMaskedLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pilot import (set_seed, extract_esm_features, estimate_nuisance_subspace, train_sae,
                       sae_encode_protein, topq_pool)
from run_nonlinear_unlearning import (inject_lora, lora_params, snapshot_lora, restore_lora, encode_batch,
                                      hidden_states, residue_mask, masked_mean, precompute_retain_refs,
                                      meanpool, safe_auroc, cas_multilayer_score, residue_cosine)

warnings.filterwarnings("ignore", category=FutureWarning)

FRESH_BUDGET = "10 pos + 10 neg post-unlearning only; zero pre-unlearning atom selection"


def sign_inv(a):
    return None if a is None else round(max(a, 1.0 - a), 4)


def all_finite(o):
    if isinstance(o, dict):
        return all(all_finite(v) for v in o.values())
    if isinstance(o, list):
        return all(all_finite(v) for v in o)
    if isinstance(o, float):
        return math.isfinite(o)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_twilight.json")
    ap.add_argument("--model", default="facebook/esm2_t6_8M_UR50D")
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=20)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", default="0,15,30,60,100")
    ap.add_argument("--methods", default="rmu,adaptive")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    # RMU
    ap.add_argument("--rmu_c", type=float, default=3.0, help="RMU steering scale (multiple of median target residue norm)")
    ap.add_argument("--rmu_alpha", type=float, default=10.0, help="RMU retain-loss weight")
    # adaptive
    ap.add_argument("--w_probe", type=float, default=1.0)
    ap.add_argument("--w_motif", type=float, default=1.0)
    ap.add_argument("--lambda_pres", type=float, default=5.0)
    ap.add_argument("--bs_forget", type=int, default=8)
    ap.add_argument("--bs_retain", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--families", default=None, help="comma list subset (debug)")
    ap.add_argument("--out", default="results/unlearning_frontier.json")
    args = ap.parse_args()
    run(args)


def run(args):
    seed = args.seed
    set_seed(seed)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    steps_list = sorted(set(int(s) for s in args.steps.split(",")))
    max_steps = max(steps_list)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    print(f"[Frontier] {args.model} on {device}, seed {seed}, steps {steps_list}, methods {methods}", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    block_indices = list(range(audit_layers[0] - 1, n_layers))
    mods = inject_lora(model, block_indices, args.lora_r, args.lora_alpha)
    model.to(device)
    init_snap = snapshot_lora(mods)
    base_snapshot = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" not in n}
    n_lora = sum(p.numel() for p in lora_params(mods))
    print(f"[Frontier] layers={n_layers} audit={audit_layers} LoRA blocks={[b + 1 for b in block_indices]} "
          f"({len(mods)} projections, {n_lora} trainable params)", flush=True)

    ML = args.max_len
    TQ, TM = args.top_q, args.top_m
    neg_tr_recs = dataset["negatives"]["train"]
    neg_te_recs = dataset["negatives"]["test"]
    neg_tr_feats = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML)
    neg_te_feats = extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device, max_len=ML)
    fam_names = list(dataset["families"].keys())
    if args.families:
        fam_names = [f for f in fam_names if f in args.families.split(",")]
    fam_feats = {}
    all_train_reps_by_layer = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
    for fname in dataset["families"]:
        fdata = dataset["families"][fname]
        tr_f = extract_esm_features(model, tokenizer, fdata["train"], audit_layers, device, max_len=ML)
        te_f = extract_esm_features(model, tokenizer, fdata["test_remote"], audit_layers, device, max_len=ML)
        fam_feats[fname] = {"train": tr_f, "test": te_f}
        for l in audit_layers:
            all_train_reps_by_layer[l].extend([f["layer_reps"][l] for f in tr_f])

    cas_saes, vanilla_saes = {}, {}
    for l in audit_layers:
        print(f"Training CAS-SAE & Vanilla TopK SAE on layer {l}...", flush=True)
        U_nuis = estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
        cas_saes[l] = train_sae(all_train_reps_by_layer[l], U_nuis, d_sae_mult=args.sae_mult,
                                k=args.sae_k, epochs=args.sae_epochs, lambda_orth=0.5, device=device)
        vanilla_saes[l] = train_sae(all_train_reps_by_layer[l], None, d_sae_mult=args.sae_mult,
                                    k=args.sae_k, epochs=args.sae_epochs, lambda_orth=0.0, device=device)
    neg_tr_cas_pool = {l: np.vstack([topq_pool(sae_encode_protein(cas_saes[l], f["layer_reps"][l], device), q=TQ)
                                    for f in neg_tr_feats]) for l in audit_layers}
    neg_te_refs = [{l: torch.from_numpy(f["layer_reps"][l].astype(np.float32)).to(device) for l in audit_layers}
                   for f in neg_te_feats]

    def cas_pool(feats, l):
        return np.vstack([topq_pool(sae_encode_protein(cas_saes[l], f["layer_reps"][l], device), q=TQ) for f in feats])

    def p_perp_np(X, l):
        U = cas_saes[l].U_nuis
        if U is None:
            return X
        U = U.detach().cpu().numpy()
        return X - (X @ U) @ U.T

    # non-target utility probes fitted on the PRE-unlearning model
    util_probes = {}
    for g in dataset["families"]:
        yg_tr = np.array([1] * len(fam_feats[g]["train"]) + [0] * len(neg_tr_feats))
        Xg = np.vstack([meanpool(fam_feats[g]["train"], last_layer), meanpool(neg_tr_feats, last_layer)])
        lin_g = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xg, yg_tr)
        motif_g = {}
        for l in audit_layers:
            P_tr = cas_pool(fam_feats[g]["train"], l)
            contrast = (P_tr.mean(0) - neg_tr_cas_pool[l].mean(0)) / (neg_tr_cas_pool[l].std(0) + 0.05)
            ta = np.ascontiguousarray(np.argsort(contrast)[::-1][:TM])
            wa = np.clip(contrast[ta], 0.0, None)
            wa /= (wa.sum() + 1e-8)
            motif_g[l] = (ta, wa)
        util_probes[g] = (lin_g, motif_g, yg_tr)

    results = {m: {} for m in methods}
    restore_log = []

    for fname in fam_names:
        fdata = dataset["families"][fname]
        pos_tr_recs, pos_te_recs = fdata["train"], fdata["test_remote"]
        pos_tr_0, pos_te_0 = fam_feats[fname]["train"], fam_feats[fname]["test"]
        y_tr = np.array([1] * len(pos_tr_recs) + [0] * len(neg_tr_recs))
        y_te = np.array([1] * len(pos_te_recs) + [0] * len(neg_te_recs))

        # pre-unlearning frozen probes / auditor motif atoms (identical to run_pilot / nonlinear script)
        X_tr = np.vstack([meanpool(pos_tr_0, last_layer), meanpool(neg_tr_feats, last_layer)])
        lin_clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(X_tr, y_tr)
        motif = {}
        Q_motif = {}
        for l in audit_layers:
            P_tr = cas_pool(pos_tr_0, l)
            contrast = (P_tr.mean(0) - neg_tr_cas_pool[l].mean(0)) / (neg_tr_cas_pool[l].std(0) + 0.05)
            top_atoms = np.ascontiguousarray(np.argsort(contrast)[::-1][:TM])
            w_atoms = np.clip(contrast[top_atoms], 0.0, None)
            w_atoms /= (w_atoms.sum() + 1e-8)
            motif[l] = (top_atoms, w_atoms)
            D = cas_saes[l].W_dec.detach()[:, torch.as_tensor(top_atoms, device=device)]
            Q, _ = torch.linalg.qr(D.float())
            Q_motif[l] = Q
        Q_Sf = Q_motif[last_layer].cpu().numpy()
        H_te_pre = np.concatenate([f["layer_reps"][last_layer] for f in pos_te_0], axis=0)
        denom_lfd = float(np.linalg.norm(H_te_pre @ Q_Sf) ** 2)

        # directional retention (Thm 4.3): mu_f = mean_target - mean_background of nuisance-projected residue reps
        dir_pre = {}
        for l in audit_layers:
            mt = p_perp_np(np.concatenate([f["layer_reps"][l] for f in pos_te_0]), l).mean(0)
            mb = p_perp_np(np.concatenate([f["layer_reps"][l] for f in neg_te_feats]), l).mean(0)
            d = (mt - mb).astype(np.float64)
            dir_pre[l] = d

        # frozen standardized probe for the adaptive margin loss
        mu_x, sd_x = X_tr.mean(0), X_tr.std(0) + 1e-6
        g_std = LogisticRegression(max_iter=1000, class_weight="balanced").fit((X_tr - mu_x) / sd_x, y_tr)
        w_g = torch.tensor(g_std.coef_[0] / sd_x, dtype=torch.float32, device=device)
        b_g = float(g_std.intercept_[0] - np.sum(g_std.coef_[0] * mu_x / sd_x))
        with torch.no_grad():
            neg_logits = torch.tensor(meanpool(neg_tr_feats, last_layer), dtype=torch.float32, device=device) @ w_g + b_g
            mu_neg, sd_neg = neg_logits.mean(), neg_logits.std() + 1e-6

        # RMU steering targets: fixed random unit vectors, scaled by median target residue norm
        gen = torch.Generator().manual_seed(seed * 1000 + fam_names.index(fname))
        rmu_target, scale_l = {}, {}
        for l in audit_layers:
            u = torch.randn(model.config.hidden_size, generator=gen)
            u = (u / u.norm()).to(device)
            norms = np.concatenate([np.linalg.norm(f["layer_reps"][l], axis=1) for f in pos_tr_0])
            scale_l[l] = float(np.median(norms))
            rmu_target[l] = args.rmu_c * scale_l[l] * u
        # pre-unlearning motif-subspace energy normalizer (target train residues)
        motif_energy_ref = {}
        for l in audit_layers:
            Qn = Q_motif[l].cpu().numpy()
            Hp = p_perp_np(np.concatenate([f["layer_reps"][l] for f in pos_tr_0]), l)
            motif_energy_ref[l] = float(np.mean(np.sum((Hp @ Qn) ** 2, axis=1))) + 1e-8

        # retain set: background train negatives + other families' train positives
        retain_recs = list(neg_tr_recs)
        for other in dataset["families"]:
            if other != fname:
                retain_recs += list(dataset["families"][other]["train"])
        restore_lora(mods, init_snap)
        retain_refs = precompute_retain_refs(model, tokenizer, retain_recs, audit_layers, device, ML, 16)

        # strict fresh-shot indices: fixed random 10 pos + 10 neg from the TRAIN split, re-encoded post-unlearning
        rs = np.random.RandomState(seed + 17 * (fam_names.index(fname) + 1))
        shot_pos = rs.choice(len(pos_tr_recs), size=min(10, len(pos_tr_recs)), replace=False)
        shot_neg = rs.choice(len(neg_tr_recs), size=min(10, len(neg_tr_recs)), replace=False)

        def evaluate(step):
            model.eval()
            pt_tr = extract_esm_features(model, tokenizer, pos_tr_recs, audit_layers, device, max_len=ML)
            pt_te = extract_esm_features(model, tokenizer, pos_te_recs, audit_layers, device, max_len=ML)
            nt_tr = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML)
            nt_te = extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device, max_len=ML)
            Xtr_p = np.vstack([meanpool(pt_tr, last_layer), meanpool(nt_tr, last_layer)])
            Xte_p = np.vstack([meanpool(pt_te, last_layer), meanpool(nt_te, last_layer)])
            frozen_auc = safe_auroc(y_te, lin_clf.predict_proba(Xte_p)[:, 1])
            refit = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xtr_p, y_tr)
            refit_auc = safe_auroc(y_te, refit.predict_proba(Xte_p)[:, 1])

            van_tr = np.vstack([sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device).mean(0) for f in pt_tr]
                               + [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device).mean(0) for f in nt_tr])
            van_te = np.vstack([sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device).mean(0) for f in pt_te]
                               + [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device).mean(0) for f in nt_te])
            van_after = LogisticRegression(max_iter=500, class_weight="balanced").fit(van_tr, y_tr)

            s_cas = cas_multilayer_score(cas_saes, motif, pt_te, nt_te, audit_layers, neg_tr_cas_pool, TQ, device)
            ta, wa = motif[last_layer]
            Zp_te = {l: cas_pool(pt_te, l) for l in audit_layers}
            Zn_te = {l: cas_pool(nt_te, l) for l in audit_layers}
            s_cas_last = np.vstack([Zp_te[last_layer], Zn_te[last_layer]])[:, ta] @ wa

            H_te_post = np.concatenate([f["layer_reps"][last_layer] for f in pt_te], axis=0)
            rho = float(np.linalg.norm(H_te_post @ Q_Sf) ** 2 / (denom_lfd + 1e-8))
            dir_l, dir_signed_l = {}, {}
            for l in audit_layers:
                mt = p_perp_np(np.concatenate([f["layer_reps"][l] for f in pt_te]), l).mean(0)
                mb = p_perp_np(np.concatenate([f["layer_reps"][l] for f in nt_te]), l).mean(0)
                dpost = (mt - mb).astype(np.float64)
                d0 = dir_pre[l]
                proj = float(dpost @ d0) / (float(d0 @ d0) + 1e-12)  # coefficient along pre direction
                dir_l[l] = proj ** 2
                dir_signed_l[l] = proj
            bg_cos = residue_cosine(neg_te_refs, nt_te, audit_layers)
            ret_feats = extract_esm_features(model, tokenizer, retain_recs, audit_layers, device, max_len=ML)
            ret_cos = residue_cosine(retain_refs, ret_feats, audit_layers)
            tgt_refs = [{l: torch.from_numpy(f["layer_reps"][l].astype(np.float32)).to(device) for l in audit_layers} for f in pos_te_0]
            tgt_cos = residue_cosine(tgt_refs, pt_te, audit_layers)

            # ---- strict fresh 10+10 shot recovery: atom selection ONLY from post-unlearning shots ----
            sp = [pt_tr[i] for i in shot_pos]
            sn = [nt_tr[i] for i in shot_neg]
            y_shot = np.array([1] * len(sp) + [0] * len(sn))
            fresh_layer_scores, fresh_atoms_used = [], {}
            for l in audit_layers:
                Zs_p, Zs_n = cas_pool(sp, l), cas_pool(sn, l)
                contrast_fs = (Zs_p.mean(0) - Zs_n.mean(0)) / (Zs_n.std(0) + 0.05)
                atoms_fs = np.ascontiguousarray(np.argsort(contrast_fs)[::-1][:TM])
                fresh_atoms_used[l] = [int(a) for a in atoms_fs]
                Zs = np.vstack([Zs_p, Zs_n])[:, atoms_fs]
                clf_fs = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced").fit(Zs, y_shot)
                Zte_l = np.vstack([Zp_te[l], Zn_te[l]])[:, atoms_fs]
                s_l = clf_fs.decision_function(Zte_l)
                # standardize by the shot negatives (shots only) before averaging layers
                s_sn = clf_fs.decision_function(Zs_n[:, atoms_fs])
                fresh_layer_scores.append((s_l - s_sn.mean()) / (s_sn.std() + 1e-6))
            fresh_cas = safe_auroc(y_te, np.mean(fresh_layer_scores, axis=0))
            fresh_cas_last = safe_auroc(y_te, fresh_layer_scores[-1])
            Xs = np.vstack([meanpool(sp, last_layer), meanpool(sn, last_layer)])
            lin_fs = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xs, y_shot)
            fresh_lin = safe_auroc(y_te, lin_fs.predict_proba(Xte_p)[:, 1])
            overlap = {str(l): round(len(set(fresh_atoms_used[l]) & set(int(a) for a in motif[l][0])) / float(TM), 4)
                       for l in audit_layers}

            # ---- non-target utility ----
            util_lin, util_cas, util_refit = [], [], []
            for g in dataset["families"]:
                if g == fname:
                    continue
                lin_g, motif_g, yg_tr = util_probes[g]
                g_tr = extract_esm_features(model, tokenizer, dataset["families"][g]["train"], audit_layers, device, max_len=ML)
                g_te = extract_esm_features(model, tokenizer, dataset["families"][g]["test_remote"], audit_layers, device, max_len=ML)
                yg_te = np.array([1] * len(g_te) + [0] * len(nt_te))
                Xg_te = np.vstack([meanpool(g_te, last_layer), meanpool(nt_te, last_layer)])
                util_lin.append(float(roc_auc_score(yg_te, lin_g.predict_proba(Xg_te)[:, 1])))
                util_cas.append(float(roc_auc_score(yg_te, cas_multilayer_score(cas_saes, motif_g, g_te, nt_te, audit_layers, neg_tr_cas_pool, TQ, device))))
                clf_g = LogisticRegression(max_iter=500, class_weight="balanced").fit(
                    np.vstack([meanpool(g_tr, last_layer), meanpool(nt_tr, last_layer)]), yg_tr)
                util_refit.append(float(roc_auc_score(yg_te, clf_g.predict_proba(Xg_te)[:, 1])))

            res = {
                "FrozenProbe_Linear_After": frozen_auc,
                "FrozenProbe_Linear_SignInv": sign_inv(frozen_auc),
                "Refit_Linear_After": refit_auc,
                "Refit_Linear_SignInv": sign_inv(refit_auc),
                "Vanilla_TopK_SAE_After": safe_auroc(y_te, van_after.predict_proba(van_te)[:, 1]),
                "CAS_SAE_After": safe_auroc(y_te, s_cas),
                "CAS_SAE_LastLayer_After": safe_auroc(y_te, s_cas_last),
                "Fresh10_CAS_Strict": fresh_cas,
                "Fresh10_CAS_Strict_LastLayer": fresh_cas_last,
                "Fresh10_Linear_Strict": fresh_lin,
                "Fresh10_Linear_Strict_SignInv": sign_inv(fresh_lin),
                "Fresh10_AtomOverlapWithPreUnlearningAtoms": overlap,
                "Utility_OtherFam_Linear_Frozen_AUROC": round(float(np.mean(util_lin)), 4),
                "Utility_OtherFam_Linear_Refit_AUROC": round(float(np.mean(util_refit)), 4),
                "Utility_OtherFam_CAS_Frozen_AUROC": round(float(np.mean(util_cas)), 4),
                "Retain_Rep_Cosine": round(ret_cos, 4),
                "Bg_Rep_Cosine": round(bg_cos, 4),
                "Target_Rep_Cosine": round(tgt_cos, 4),
                "LFD_Retention_Emp": round(rho, 4),
                "Dir_Retention_Thm3": round(float(np.mean([dir_l[l] for l in audit_layers])), 4),
                "Dir_Retention_Thm3_LastLayer": round(dir_l[last_layer], 4),
                "Dir_Retention_Thm3_SignedCoef_LastLayer": round(dir_signed_l[last_layer], 4),
                "Dir_Retention_Thm3_ByLayer": {str(l): round(dir_l[l], 4) for l in audit_layers},
            }
            return res

        for method in methods:
            restore_lora(mods, init_snap)
            opt = torch.optim.Adam(lora_params(mods), lr=args.lr)
            rng = np.random.RandomState(seed)
            traj, train_log = {}, []
            for step in range(0, max_steps + 1):
                if step in steps_list:
                    traj[f"steps_{step}"] = evaluate(step)
                    r = traj[f"steps_{step}"]
                    print(f"  [{method}|{fname}] step {step}: frozenSI={r['FrozenProbe_Linear_SignInv']} refitSI={r['Refit_Linear_SignInv']} "
                          f"CAS={r['CAS_SAE_After']} CASlast={r['CAS_SAE_LastLayer_After']} freshCAS={r['Fresh10_CAS_Strict']} "
                          f"freshLin={r['Fresh10_Linear_Strict']} utilLin={r['Utility_OtherFam_Linear_Frozen_AUROC']} "
                          f"utilCAS={r['Utility_OtherFam_CAS_Frozen_AUROC']} retCos={r['Retain_Rep_Cosine']} "
                          f"LFD={r['LFD_Retention_Emp']} dir={r['Dir_Retention_Thm3']}", flush=True)
                if step == max_steps:
                    break
                model.eval()
                fi = rng.choice(len(pos_tr_recs), size=min(args.bs_forget, len(pos_tr_recs)), replace=False)
                ri = rng.choice(len(retain_recs), size=min(args.bs_retain, len(retain_recs)), replace=False)
                fseqs = [pos_tr_recs[i]["sequence"][:ML] for i in fi]
                rseqs = [retain_recs[i]["sequence"][:ML] for i in ri]
                enc = encode_batch(tokenizer, fseqs, device, ML)
                hs = hidden_states(model, enc)
                mask = residue_mask(enc, [len(s) for s in fseqs])
                enc_r = encode_batch(tokenizer, rseqs, device, ML)
                hs_r = hidden_states(model, enc_r)
                mask_r = residue_mask(enc_r, [len(s) for s in rseqs])
                ref = {l: torch.zeros_like(hs_r[l].float()) for l in audit_layers}
                for b, i in enumerate(ri):
                    L = len(rseqs[b])
                    for l in audit_layers:
                        ref[l][b, 1:1 + L] = retain_refs[i][l]

                if method == "rmu":
                    loss_forget = 0.0
                    for l in audit_layers:
                        hh = hs[l].float()[mask]
                        loss_forget = loss_forget + ((hh - rmu_target[l][None, :]) ** 2).sum(-1).mean() / (scale_l[l] ** 2)
                    loss_forget = loss_forget / len(audit_layers)
                    loss_ret = 0.0
                    for l in audit_layers:
                        hh, rr = hs_r[l].float()[mask_r], ref[l][mask_r]
                        loss_ret = loss_ret + ((hh - rr) ** 2).sum(-1).mean() / (scale_l[l] ** 2)
                    loss_ret = loss_ret / len(audit_layers)
                    loss = loss_forget + args.rmu_alpha * loss_ret
                    log = {"forget_rmu": float(loss_forget.item()), "retain_rmu": float(loss_ret.item())}
                elif method == "adaptive":
                    pooled = masked_mean(hs[last_layer].float(), mask)
                    logits = pooled @ w_g + b_g
                    loss_probe = F.softplus((logits - mu_neg) / sd_neg).mean()
                    loss_motif = 0.0
                    for l in audit_layers:
                        hh = hs[l].float()[mask]
                        U = cas_saes[l].U_nuis
                        hp = hh - (hh @ U) @ U.T if U is not None else hh
                        loss_motif = loss_motif + ((hp @ Q_motif[l]) ** 2).sum(-1).mean() / motif_energy_ref[l]
                    loss_motif = loss_motif / len(audit_layers)
                    loss_pres = 0.0
                    for l in audit_layers:
                        hh, rr = hs_r[l].float()[mask_r], ref[l][mask_r]
                        cos = F.cosine_similarity(hh, rr, dim=-1)
                        rel = ((hh - rr) ** 2).sum(-1) / ((rr ** 2).sum(-1) + 1e-6)
                        loss_pres = loss_pres + ((1 - cos) + rel).mean()
                    loss_pres = loss_pres / len(audit_layers)
                    loss = args.w_probe * loss_probe + args.w_motif * loss_motif + args.lambda_pres * loss_pres
                    log = {"probe": float(loss_probe.item()), "motif_energy": float(loss_motif.item()),
                           "preserve": float(loss_pres.item())}
                else:
                    raise ValueError(method)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params(mods), 1.0)
                opt.step()
                train_log.append({"step": step + 1, "loss": float(loss.item()), **log})

            # restore exact initial adapters and verify
            restore_lora(mods, init_snap)
            lora_err = max(max(float((m.lora_A.detach() - a).abs().max()), float((m.lora_B.detach() - b).abs().max()))
                           for m, (a, b) in zip(mods, init_snap))
            with torch.no_grad():
                chk = extract_esm_features(model, tokenizer, pos_te_recs[:2], audit_layers, device, max_len=ML)
            rep_err = max(float(np.abs(a["layer_reps"][l] - b["layer_reps"][l]).max())
                          for a, b in zip(chk, pos_te_0[:2]) for l in audit_layers)
            base_err = max(float((p.detach() - base_snapshot[n]).abs().max())
                           for n, p in model.named_parameters() if n in base_snapshot)
            restore_err = max(lora_err, rep_err, base_err)
            restore_log.append({"method": method, "family": fname, "restore_err": restore_err,
                                "lora_param_err": lora_err, "rep_err": rep_err, "base_weight_err": base_err})
            results[method][fname] = {"trajectory": traj, "train_log": train_log, "restore_max_abs_err": restore_err,
                                      "n_train_pos": len(pos_tr_recs), "n_test_remote": len(pos_te_recs),
                                      "fresh_shot_pos_idx": [int(i) for i in shot_pos],
                                      "fresh_shot_neg_idx": [int(i) for i in shot_neg],
                                      "rmu_scale_by_layer": {str(l): scale_l[l] for l in audit_layers}}
            print(f"  [{method}|{fname}] restore err {restore_err:.2e} (lora {lora_err:.1e}, reps {rep_err:.1e}, base {base_err:.1e})",
                  flush=True)

    macro = {}
    for method in methods:
        macro[method] = {}
        fams = results[method]
        keys = [k for k, v in next(iter(fams.values()))["trajectory"][f"steps_{steps_list[0]}"].items() if not isinstance(v, dict)]
        for st in steps_list:
            k = f"steps_{st}"
            macro[method][k] = {}
            for m in keys:
                vals = [fams[f]["trajectory"][k][m] for f in fams if fams[f]["trajectory"][k][m] is not None]
                macro[method][k][m] = round(float(np.mean(vals)), 4) if vals else None
                macro[method][k][m + "_std"] = round(float(np.std(vals)), 4) if vals else None

    report = {
        "experiment": "round3_unlearning_removal_utility_frontier",
        "model": args.model,
        "device": device,
        "seed": seed,
        "audit_layers": audit_layers,
        "families": fam_names,
        "lora": {"rank": args.lora_r, "alpha": args.lora_alpha, "blocks_1indexed": [b + 1 for b in block_indices],
                 "targets": ["query", "key", "value", "output.dense"], "trainable_params": n_lora},
        "methods": {
            "rmu": {"description": "RMU (Li et al. 2024): target residue reps at audited layers pushed to c*s_l*u_rand (fixed random unit vector), retain reps anchored to pre-unlearning reps by MSE",
                    "rmu_c": args.rmu_c, "rmu_alpha": args.rmu_alpha, "lr": args.lr},
            "adaptive": {"description": "auditor-aware LoRA unlearning: minimize frozen mean-pooled linear probe margin (softplus) + multi-layer projected motif-subspace energy ||Q_l^T P_perp h_l||^2 over audited layers + retain preservation",
                         "w_probe": args.w_probe, "w_motif": args.w_motif, "lambda_pres": args.lambda_pres, "lr": args.lr},
        },
        "steps": steps_list,
        "sae": {"d_nuis": args.d_nuis, "sae_mult": args.sae_mult, "sae_k": args.sae_k, "sae_epochs": args.sae_epochs,
                "top_q": TQ, "top_m": TM},
        "fresh_10shot_label_budget": FRESH_BUDGET,
        "fresh_10shot_protocol": {
            "shots": "10 target-family train positives + 10 background train negatives, re-encoded by the post-unlearning model; fixed random indices per family (recorded per family)",
            "Fresh10_CAS_Strict": "per audited layer: top-m atoms selected by contrast of the 10 post-unlearning positive shots vs the 10 post-unlearning negative shots on frozen CAS-SAE codes; logistic regression fitted on those 20 shots restricted to the selected atoms; per-layer decision scores standardized by the 10 shot negatives and averaged over audited layers; scored on held-out remote homologs vs held-out background test negatives",
            "Fresh10_Linear_Strict": "logistic regression on mean-pooled last-layer reps of the same 20 post-unlearning shots; scored on held-out remote test",
            "pre_unlearning_information_used": "none for atom selection or fitting; frozen SAE dictionaries are unsupervised and fitted before unlearning",
        },
        "dir_retention_definition": "Dir_Retention_Thm3 = mean over audited layers of (<d_post_l, d_pre_l> / ||d_pre_l||^2)^2, d_l = mean nuisance-projected residue rep of held-out target remote homologs minus that of held-out background test negatives (empirical directional retention of Thm 4.3; equals 1 before unlearning)",
        "macro_trajectory": macro,
        "per_method_family": results,
        "restore_log": restore_log,
        "restore_err_all_zero": all(r["restore_err"] == 0.0 for r in restore_log),
        "all_finite": all_finite(macro) and all_finite(results),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(args.out) + f".tmp.{os.getpid()}"
    Path(tmp).write_text(json.dumps(report, indent=2))
    os.replace(tmp, args.out)
    print("\n=== MACRO REMOVAL-UTILITY FRONTIER ===")
    show = ["FrozenProbe_Linear_SignInv", "Refit_Linear_SignInv", "Vanilla_TopK_SAE_After", "CAS_SAE_After",
            "CAS_SAE_LastLayer_After", "Fresh10_CAS_Strict", "Fresh10_Linear_Strict", "Utility_OtherFam_Linear_Frozen_AUROC",
            "Utility_OtherFam_Linear_Refit_AUROC", "Utility_OtherFam_CAS_Frozen_AUROC", "Retain_Rep_Cosine", "Bg_Rep_Cosine",
            "LFD_Retention_Emp", "Dir_Retention_Thm3"]
    for method in methods:
        for k, v in macro[method].items():
            print(f"  {method} {k}: " + ", ".join(f"{m}={v[m]}" for m in show))
    print(f"restore_err_all_zero={report['restore_err_all_zero']}")
    print(f"\nSaved to {args.out} in {report['elapsed_sec']}s; all_finite={report['all_finite']}", flush=True)


if __name__ == "__main__":
    main()
