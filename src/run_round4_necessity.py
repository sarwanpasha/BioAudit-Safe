"""BioAudit-Safe Round 4: Necessity / Basis-Control Study (Part A) & Unlearning-Frontier REFIT Robustness (Part B).

Answers the decisive necessity question:
  Part A (15-family hard-matched + standard splits, multi-seed):
    Is CAS-SAE's trained nuisance-orthogonalized TopK SAE dictionary actually necessary,
    or can simpler contrastive Top-q readouts on Raw, ProjRaw, PCA, ProjPCA, or an untrained
    Random-Dictionary (same width & sparsity k) match it?
    Reports AUROC, AUPRC, Sens@1%FPR, Sens@5%FPR with 1,000-draw protein-clustered paired
    bootstrap 95% CIs vs CAS_SAE_Contrastive across seeds 42/43/44.

  Part B (RMU + Adaptive LoRA unlearning frontier, steps 0/15/30/60/100, audit layers 16/24/33):
    At every checkpoint, alongside frozen auditors, evaluates REFIT auditors re-estimated on
    post-unlearning representations:
      - Refit_Linear (last-layer & 3-layer mean-pooled LR, raw & sign-invariant)
      - Refit_Topq_MIL_Raw & Refit_Topq_MIL_Proj (3-layer iterative Top-q MIL linear probe)
      - Refit_Vanilla_SAE_Readout & Refit_Vanilla_SAE_Full (re-trained post-unlearning Vanilla SAE)
      - Refit_CAS_SAE_Readout & Refit_CAS_SAE_Full (re-estimated U_nuis + re-trained CAS-SAE)
    Quantifies how much of CAS-SAE's retained advantage survives refit (not just frozen) auditors.
"""
import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pilot import (
    NuisanceOrthogonalTopKSAE,
    estimate_nuisance_subspace,
    extract_esm_features,
    sae_encode_protein,
    set_seed,
    topq_pool,
    train_sae,
)
from run_matched_baselines import (
    fit_and_score_topq_mil_probe,
    project_orth_np,
    topq_pool_signed,
    zscore,
)
from run_nonlinear_unlearning import (
    cas_multilayer_score,
    encode_batch,
    hidden_states,
    inject_lora,
    lora_params,
    masked_mean,
    meanpool,
    precompute_retain_refs,
    residue_cosine,
    residue_mask,
    restore_lora,
    safe_auroc,
    snapshot_lora,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

EXP1_METRICS = ["auroc", "auprc", "sens_at_1pct_fpr", "sens_at_5pct_fpr"]
PAIRED_METRICS = ["auroc", "auprc", "sens_at_1pct_fpr", "sens_at_5pct_fpr"]


# ---------------------------------------------------------------------------
# Fast exact weighted curve metrics & protein-clustered bootstrap (matches Round 3)
# ---------------------------------------------------------------------------
def _prep(y: np.ndarray, s: np.ndarray):
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    change = np.empty(len(ss) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = ss[1:] != ss[:-1]
    edges = np.flatnonzero(change)
    return order, ys, edges


def weighted_curve_metrics(prep, w: np.ndarray) -> dict[str, float]:
    order, ys, edges = prep
    ws = w[order]
    wp = ws * ys
    wn = ws * (1 - ys)
    P = float(wp.sum())
    N = float(wn.sum())
    if P <= 0 or N <= 0:
        return {k: float("nan") for k in EXP1_METRICS}
    gp = np.add.reduceat(wp, edges[:-1])
    gn = np.add.reduceat(wn, edges[:-1])
    tp = np.cumsum(gp)
    fp = np.cumsum(gn)
    tp_prev = np.concatenate([[0.0], tp[:-1]])
    auroc = float(np.sum(gn * (tp_prev + 0.5 * gp)) / (P * N))
    prec = tp / np.maximum(tp + fp, 1e-12)
    auprc = float(np.sum(gp * prec) / P)
    fpr = np.concatenate([[0.0], fp / N])
    tpr = np.concatenate([[0.0], tp / P])

    def sens(target: float) -> float:
        valid = fpr <= target + 1e-12
        return float(tpr[valid].max()) if np.any(valid) else 0.0

    return {
        "auroc": auroc,
        "auprc": auprc,
        "sens_at_1pct_fpr": sens(0.01),
        "sens_at_5pct_fpr": sens(0.05),
    }


def multiplicity(idx_draw: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(idx_draw, minlength=n).astype(np.float64)


def ci95(arr: np.ndarray) -> list[float]:
    lo, hi = np.nanpercentile(arr, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def sign_inv(a):
    return None if a is None else round(max(float(a), 1.0 - float(a)), 4)


def all_finite(o) -> bool:
    if isinstance(o, dict):
        return all(all_finite(v) for v in o.values())
    if isinstance(o, list):
        return all(all_finite(v) for v in o)
    if isinstance(o, float):
        return math.isfinite(o)
    return True


# ---------------------------------------------------------------------------
# Shared Contrastive Top-q Readout & Random-Dictionary TopK Basis
# ---------------------------------------------------------------------------
def contrastive_readout_layer(P_tr: np.ndarray, N_tr: np.ndarray, te_dict: dict[str, np.ndarray], top_m: int):
    """Exact CAS-SAE contrastive atom-selection readout applied to any pooled feature matrix."""
    contrast = (P_tr.mean(axis=0) - N_tr.mean(axis=0)) / (N_tr.std(axis=0) + 0.05)
    m_eff = min(top_m, contrast.shape[0])
    top_atoms = np.ascontiguousarray(np.argsort(contrast)[::-1][:m_eff])
    w_atoms = np.clip(contrast[top_atoms], 0.0, None)
    if w_atoms.sum() <= 1e-12:
        w_atoms = np.ones_like(w_atoms) / max(len(w_atoms), 1)
    else:
        w_atoms = w_atoms / (w_atoms.sum() + 1e-8)
    s_n = N_tr[:, top_atoms] @ w_atoms
    mu_n, sd_n = float(s_n.mean()), float(s_n.std()) + 1e-6
    out = {}
    for sp, Z_te in te_dict.items():
        s_l = Z_te[:, top_atoms] @ w_atoms
        out[sp] = (s_l - mu_n) / sd_n
    return out, top_atoms, w_atoms


def build_random_topk_dict(all_reps_list, U_nuis_np, d_sae_mult: int, k: int, device: str):
    """Untrained random-projection TopK dictionary with identical width, sparsity k, and b_pre init."""
    X = np.concatenate(all_reps_list, axis=0).astype(np.float32)
    if X.shape[0] > 40000:
        idx = np.random.choice(X.shape[0], 40000, replace=False)
        X = X[idx]
    d_in = X.shape[1]
    d_sae = d_in * d_sae_mult
    U_t = torch.from_numpy(U_nuis_np).to(device) if U_nuis_np is not None else None
    rand_sae = NuisanceOrthogonalTopKSAE(d_in, d_sae, k=k, U_nuis=U_t).to(device)
    with torch.no_grad():
        X_t = torch.from_numpy(X).to(device)
        X_orth = rand_sae.project_orthogonal(X_t)
        rand_sae.b_pre.copy_(X_orth.mean(dim=0))
    rand_sae.eval()
    return rand_sae


# ---------------------------------------------------------------------------
# PART A: 15-Family Necessity / Basis-Control Detection Study
# ---------------------------------------------------------------------------
def run_part_a(args, model, tokenizer, audit_layers, device):
    t0 = time.time()
    print(f"\n[Part A] Loading 15-family dataset: {args.data_a}", flush=True)
    dataset = json.loads(Path(args.data_a).read_text())
    fam_names = list(dataset["families"].keys())
    if args.max_families_a is not None:
        fam_names = fam_names[: args.max_families_a]

    neg_tr_recs = dataset["negatives"]["train"]
    neg_te_recs = dataset["negatives"].get("test") or dataset["negatives"]["test_negatives_cross_kingdom"]
    hard_neg_recs = (
        dataset.get("test_negatives_hard_matched")
        or dataset["negatives"].get("test_negatives_hard_matched")
        or dataset["negatives"].get("test_hard_matched")
        or dataset["negatives"].get("hard_matched_test")
        or dataset.get("hard_negatives", {}).get("test")
        or []
    )
    if args.max_neg is not None:
        neg_tr_recs = neg_tr_recs[: args.max_neg]
        neg_te_recs = neg_te_recs[: args.max_neg]
        hard_neg_recs = hard_neg_recs[: args.max_neg]

    eval_splits = ["standard"]
    split_neg_recs = {"standard": neg_te_recs}
    if hard_neg_recs:
        eval_splits.append("hard_matched")
        split_neg_recs["hard_matched"] = hard_neg_recs

    ML = args.max_len
    BS = args.batch_size
    print(f"[Part A] Extracting ESM features for {len(fam_names)} families, splits={eval_splits}...", flush=True)
    neg_tr_feats = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML, batch_size=BS)
    split_neg_feats = {
        sp: extract_esm_features(model, tokenizer, split_neg_recs[sp], audit_layers, device, max_len=ML, batch_size=BS)
        for sp in eval_splits
    }
    fam_feats = {}
    for fname in fam_names:
        fd = dataset["families"][fname]
        tr_recs = fd["train"][: args.max_pos] if args.max_pos is not None else fd["train"]
        te_recs = fd["test_remote"][: args.max_pos] if args.max_pos is not None else fd["test_remote"]
        fam_feats[fname] = {
            "train": extract_esm_features(model, tokenizer, tr_recs, audit_layers, device, max_len=ML, batch_size=BS),
            "test": extract_esm_features(model, tokenizer, te_recs, audit_layers, device, max_len=ML, batch_size=BS),
            "n_train": len(tr_recs),
            "n_test": len(te_recs),
        }
    print(f"[Part A] Features extracted in {time.time() - t0:.1f}s", flush=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [
        "CAS_SAE_Contrastive",
        "Vanilla_SAE_Contrastive",
        "Contrastive_on_Raw",
        "Contrastive_on_ProjRaw",
        "Contrastive_on_PCA",
        "Contrastive_on_ProjPCA",
        "Random_Dict_Topq",
        "Random_Dict_Proj_Topq",
    ]
    controls = [m for m in methods if m != "CAS_SAE_Contrastive"]

    per_seed = {}
    pca_dims_used = {}
    d_in_val = int(neg_tr_feats[0]["layer_reps"][audit_layers[0]].shape[1])
    d_sae_val = d_in_val * args.sae_mult

    for seed in seeds:
        ts = time.time()
        set_seed(seed)
        print(f"\n[Part A] ===== seed {seed} =====", flush=True)

        all_train_reps = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
        for fname in fam_names:
            for l in audit_layers:
                all_train_reps[l].extend([f["layer_reps"][l] for f in fam_feats[fname]["train"]])

        nuis, cas_saes, van_saes, rand_saes, rand_proj_saes, pca_raw, pca_proj = {}, {}, {}, {}, {}, {}, {}
        for l in audit_layers:
            U = estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
            nuis[l] = U

            X_all = np.concatenate(all_train_reps[l], axis=0).astype(np.float32)
            X_fit = X_all[np.random.choice(X_all.shape[0], 40000, replace=False)] if X_all.shape[0] > 40000 else X_all
            # Max orthogonal PCA components (bounded by d_in and n_samples - 1); two-sided topq_pool_signed gives 2 * n_comp non-negative features
            n_comp = min(X_fit.shape[1], X_fit.shape[0] - 1)
            pca_dims_used[str(l)] = int(n_comp)
            pca_raw[l] = PCA(n_components=n_comp, random_state=seed).fit(X_fit)
            pca_proj[l] = PCA(n_components=n_comp, random_state=seed).fit(project_orth_np(X_fit, U))

            cas_saes[l] = train_sae(
                all_train_reps[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
                epochs=args.sae_epochs, lambda_orth=0.5, device=device,
            )
            van_saes[l] = train_sae(
                all_train_reps[l], None, d_sae_mult=args.sae_mult, k=args.sae_k,
                epochs=args.sae_epochs, lambda_orth=0.0, device=device,
            )
            rand_saes[l] = build_random_topk_dict(all_train_reps[l], None, args.sae_mult, args.sae_k, device)
            rand_proj_saes[l] = build_random_topk_dict(all_train_reps[l], U, args.sae_mult, args.sae_k, device)
        print(f"[Part A] seed {seed}: SAEs, PCAs, Random-Dicts ready ({time.time() - ts:.1f}s)", flush=True)

        # Pre-pool negative sets once per layer for speed
        TQ, TM = args.top_q, args.top_m

        def pool_list(reps_list, kind, l):
            if kind == "raw":
                return np.vstack([topq_pool_signed(h, q=TQ) for h in reps_list])
            if kind == "proj_raw":
                U = nuis[l]
                return np.vstack([topq_pool_signed(project_orth_np(h, U), q=TQ) for h in reps_list])
            if kind == "pca":
                pm = pca_raw[l]
                return np.vstack([topq_pool_signed(pm.transform(h), q=TQ) for h in reps_list])
            if kind == "proj_pca":
                U, pm = nuis[l], pca_proj[l]
                return np.vstack([topq_pool_signed(pm.transform(project_orth_np(h, U)), q=TQ) for h in reps_list])
            if kind == "cas_sae":
                sae = cas_saes[l]
                return np.vstack([topq_pool(sae_encode_protein(sae, h, device), q=TQ) for h in reps_list])
            if kind == "van_sae":
                sae = van_saes[l]
                return np.vstack([topq_pool(sae_encode_protein(sae, h, device), q=TQ) for h in reps_list])
            if kind == "rand_dict":
                sae = rand_saes[l]
                return np.vstack([topq_pool(sae_encode_protein(sae, h, device), q=TQ) for h in reps_list])
            if kind == "rand_dict_proj":
                sae = rand_proj_saes[l]
                return np.vstack([topq_pool(sae_encode_protein(sae, h, device), q=TQ) for h in reps_list])
            raise ValueError(kind)

        kind_map = {
            "CAS_SAE_Contrastive": "cas_sae",
            "Vanilla_SAE_Contrastive": "van_sae",
            "Contrastive_on_Raw": "raw",
            "Contrastive_on_ProjRaw": "proj_raw",
            "Contrastive_on_PCA": "pca",
            "Contrastive_on_ProjPCA": "proj_pca",
            "Random_Dict_Topq": "rand_dict",
            "Random_Dict_Proj_Topq": "rand_dict_proj",
        }

        neg_tr_pooled = {m: {} for m in methods}
        neg_te_pooled = {sp: {m: {} for m in methods} for sp in eval_splits}
        for l in audit_layers:
            ntr_raw = [f["layer_reps"][l] for f in neg_tr_feats]
            for m, kname in kind_map.items():
                neg_tr_pooled[m][l] = pool_list(ntr_raw, kname, l)
            for sp in eval_splits:
                nte_raw = [f["layer_reps"][l] for f in split_neg_feats[sp]]
                for m, kname in kind_map.items():
                    neg_te_pooled[sp][m][l] = pool_list(nte_raw, kname, l)

        exp1_scores = {sp: {f: {} for f in fam_names} for sp in eval_splits}
        exp1_labels = {sp: {} for sp in eval_splits}

        for fname in fam_names:
            n_pos_te = fam_feats[fname]["n_test"]
            for sp in eval_splits:
                exp1_labels[sp][fname] = np.array(
                    [1] * n_pos_te + [0] * len(split_neg_recs[sp]), dtype=np.int32
                )
            layer_scores = {m: {sp: [] for sp in eval_splits} for m in methods}
            for l in audit_layers:
                ptr_raw = [f["layer_reps"][l] for f in fam_feats[fname]["train"]]
                pte_raw = [f["layer_reps"][l] for f in fam_feats[fname]["test"]]
                for m, kname in kind_map.items():
                    P_tr = pool_list(ptr_raw, kname, l)
                    P_te = pool_list(pte_raw, kname, l)
                    te_dict = {sp: np.vstack([P_te, neg_te_pooled[sp][m][l]]) for sp in eval_splits}
                    sc, _, _ = contrastive_readout_layer(P_tr, neg_tr_pooled[m][l], te_dict, TM)
                    for sp in eval_splits:
                        layer_scores[m][sp].append(sc[sp])
            for m in methods:
                for sp in eval_splits:
                    exp1_scores[sp][fname][m] = np.mean(layer_scores[m][sp], axis=0)

        # Protein-clustered paired bootstrap CIs
        B = args.n_boot
        per_family = {sp: {} for sp in eval_splits}
        macro = {}
        paired = {}
        for si, sp in enumerate(eval_splits):
            rng = np.random.default_rng(seed * 1000 + 17 * si + 1)
            n_neg = len(split_neg_recs[sp])
            neg_draws = rng.integers(0, n_neg, size=(B, n_neg))
            neg_w = [multiplicity(neg_draws[b], n_neg) for b in range(B)]
            pos_w = {}
            for fname in fam_names:
                n_pos = fam_feats[fname]["n_test"]
                pd_ = rng.integers(0, n_pos, size=(B, n_pos))
                pos_w[fname] = [multiplicity(pd_[b], n_pos) for b in range(B)]

            draws = {f: {} for f in fam_names}
            for fname in fam_names:
                y = exp1_labels[sp][fname]
                W = [np.concatenate([pos_w[fname][b], neg_w[b]]) for b in range(B)]
                per_family[sp][fname] = {
                    "n_train_pos": fam_feats[fname]["n_train"],
                    "n_test_pos": int((y == 1).sum()),
                    "n_test_neg": int((y == 0).sum()),
                    "methods": {},
                }
                for m in methods:
                    s = np.asarray(exp1_scores[sp][fname][m], dtype=np.float64)
                    prep = _prep(y, s)
                    pt = weighted_curve_metrics(prep, np.ones(len(y)))
                    bd = {k: np.empty(B) for k in EXP1_METRICS}
                    for b in range(B):
                        r = weighted_curve_metrics(prep, W[b])
                        for k in EXP1_METRICS:
                            bd[k][b] = r[k]
                    draws[fname][m] = bd
                    per_family[sp][fname]["methods"][m] = {
                        **{k: round(pt[k], 4) for k in EXP1_METRICS},
                        **{f"{k}_ci95": ci95(bd[k]) for k in EXP1_METRICS},
                    }

            macro[sp] = {}
            macro_draws = {}
            for m in methods:
                macro[sp][m] = {}
                macro_draws[m] = {}
                for k in EXP1_METRICS:
                    ptv = float(np.mean([per_family[sp][f]["methods"][m][k] for f in fam_names]))
                    md = np.mean([draws[f][m][k] for f in fam_names], axis=0)
                    macro_draws[m][k] = md
                    macro[sp][m][k] = round(ptv, 4)
                    macro[sp][m][f"{k}_ci95"] = ci95(md)

            paired[sp] = {}
            for base in controls:
                key = f"CAS_SAE_Contrastive_minus_{base}"
                paired[sp][key] = {}
                for k in PAIRED_METRICS:
                    diff = macro_draws["CAS_SAE_Contrastive"][k] - macro_draws[base][k]
                    pt = macro[sp]["CAS_SAE_Contrastive"][k] - macro[sp][base][k]
                    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                    p_le = float(np.mean(diff <= 0))
                    p_ge = float(np.mean(diff >= 0))
                    paired[sp][key][k] = {
                        "diff": round(float(pt), 4),
                        "diff_ci95": [round(float(lo), 4), round(float(hi), 4)],
                        "boot_se": round(float(np.nanstd(diff)), 5),
                        "p_two_sided": round(min(1.0, 2.0 * min(p_le, p_ge)), 4),
                        "ci_excludes_zero": bool(lo > 0 or hi < 0),
                        "per_family_diff": {
                            f: round(
                                per_family[sp][f]["methods"]["CAS_SAE_Contrastive"][k]
                                - per_family[sp][f]["methods"][base][k],
                                4,
                            )
                            for f in fam_names
                        },
                    }

        per_seed[str(seed)] = {
            "macro": macro,
            "paired_vs_cas_sae": paired,
            "per_family": per_family,
            "elapsed_sec": round(time.time() - ts, 1),
        }
        sp_show = "hard_matched" if "hard_matched" in eval_splits else "standard"
        print(f"[Part A] seed {seed} ({sp_show} macro):", flush=True)
        for m in methods:
            mm = macro[sp_show][m]
            print(
                f"  {m:26s} AUROC={mm['auroc']:.4f} AUPRC={mm['auprc']:.4f} "
                f"S@1%={mm['sens_at_1pct_fpr']:.4f} S@5%={mm['sens_at_5pct_fpr']:.4f}",
                flush=True,
            )

    # Multi-seed aggregation
    multiseed_macro = {}
    multiseed_paired = {}
    for sp in eval_splits:
        multiseed_macro[sp] = {}
        for m in methods:
            multiseed_macro[sp][m] = {}
            for k in EXP1_METRICS:
                vals = [per_seed[str(s)]["macro"][sp][m][k] for s in seeds]
                multiseed_macro[sp][m][f"{k}_mean"] = round(float(np.mean(vals)), 4)
                multiseed_macro[sp][m][f"{k}_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
                multiseed_macro[sp][m][f"{k}_per_seed"] = vals
        multiseed_paired[sp] = {}
        for base in controls:
            key = f"CAS_SAE_Contrastive_minus_{base}"
            multiseed_paired[sp][key] = {}
            for k in PAIRED_METRICS:
                diffs = [per_seed[str(s)]["paired_vs_cas_sae"][sp][key][k]["diff"] for s in seeds]
                lo_vals = [per_seed[str(s)]["paired_vs_cas_sae"][sp][key][k]["diff_ci95"][0] for s in seeds]
                hi_vals = [per_seed[str(s)]["paired_vs_cas_sae"][sp][key][k]["diff_ci95"][1] for s in seeds]
                excl = [per_seed[str(s)]["paired_vs_cas_sae"][sp][key][k]["ci_excludes_zero"] for s in seeds]
                multiseed_paired[sp][key][k] = {
                    "diff_mean": round(float(np.mean(diffs)), 4),
                    "diff_sd": round(float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0, 4),
                    "mean_ci95": [round(float(np.mean(lo_vals)), 4), round(float(np.mean(hi_vals)), 4)],
                    "seeds_ci_excludes_zero": int(sum(excl)),
                    "n_seeds": len(seeds),
                    "per_seed_diff": diffs,
                }

    return {
        "data": args.data_a,
        "families": fam_names,
        "n_families": len(fam_names),
        "eval_splits": eval_splits,
        "seeds": seeds,
        "n_boot": args.n_boot,
        "d_in": d_in_val,
        "d_sae": d_sae_val,
        "pca_n_components_by_layer": pca_dims_used,
        "pca_basis_note": (
            "Orthogonal PCA has at most d_in components; two-sided topq_pool_signed yields 2*n_comp non-negative features, "
            "compared to d_sae = sae_mult * d_in overcomplete sparse features for SAE and Random-Dict."
        ),
        "methods": methods,
        "multiseed_macro": multiseed_macro,
        "multiseed_paired_vs_cas_sae": multiseed_paired,
        "per_seed": per_seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# PART B: Unlearning-Frontier REFIT Robustness (RMU + Adaptive LoRA)
# ---------------------------------------------------------------------------
def _multilayer_lr_fit(pos_tr_feats, neg_tr_feats, audit_layers):
    y_tr = np.array([1] * len(pos_tr_feats) + [0] * len(neg_tr_feats), dtype=np.int32)
    models = {}
    for l in audit_layers:
        X_tr = np.vstack([meanpool(pos_tr_feats, l), meanpool(neg_tr_feats, l)])
        sc = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced").fit(sc.transform(X_tr), y_tr)
        models[l] = (sc, clf)
    return models


def _multilayer_lr_score(models, pos_te_feats, neg_te_feats, audit_layers):
    layer_scores = []
    for l in audit_layers:
        sc, clf = models[l]
        X_te = np.vstack([meanpool(pos_te_feats, l), meanpool(neg_te_feats, l)])
        layer_scores.append(zscore(clf.decision_function(sc.transform(X_te))))
    return np.mean(layer_scores, axis=0)


def _sae_contrastive_multilayer_refit(saes_by_layer, pt_tr, nt_tr, pt_te, nt_te, audit_layers, top_q, top_m, device):
    layer_scores = []
    for l in audit_layers:
        sae = saes_by_layer[l]
        P_tr = np.vstack([topq_pool(sae_encode_protein(sae, f["layer_reps"][l], device), q=top_q) for f in pt_tr])
        N_tr = np.vstack([topq_pool(sae_encode_protein(sae, f["layer_reps"][l], device), q=top_q) for f in nt_tr])
        P_te = np.vstack([topq_pool(sae_encode_protein(sae, f["layer_reps"][l], device), q=top_q) for f in pt_te])
        N_te = np.vstack([topq_pool(sae_encode_protein(sae, f["layer_reps"][l], device), q=top_q) for f in nt_te])
        sc, _, _ = contrastive_readout_layer(P_tr, N_tr, {"te": np.vstack([P_te, N_te])}, top_m)
        layer_scores.append(sc["te"])
    return np.mean(layer_scores, axis=0)


def _mil_multilayer_fit_and_score(pt_tr, nt_tr, pt_te, nt_te, audit_layers, top_q, nuis_by_layer=None):
    layer_scores = []
    for l in audit_layers:
        U = nuis_by_layer[l] if nuis_by_layer is not None else None
        p_tr = [project_orth_np(f["layer_reps"][l], U) for f in pt_tr]
        n_tr = [project_orth_np(f["layer_reps"][l], U) for f in nt_tr]
        te = [project_orth_np(f["layer_reps"][l], U) for f in pt_te] + [project_orth_np(f["layer_reps"][l], U) for f in nt_te]
        sc, _ = fit_and_score_topq_mil_probe(p_tr, n_tr, {"te": te}, q=top_q)
        layer_scores.append(zscore(sc["te"]))
    return np.mean(layer_scores, axis=0)


def run_part_b(args, model, tokenizer, audit_layers, device):
    t0 = time.time()
    print(f"\n[Part B] Loading unlearning-frontier dataset: {args.data_b}", flush=True)
    dataset = json.loads(Path(args.data_b).read_text())
    steps_list = sorted(set(int(s) for s in args.steps.split(",") if s.strip()))
    max_steps = max(steps_list)
    ul_methods = [m.strip() for m in args.ul_methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds_b.split(",") if s.strip()]

    n_layers = model.config.num_hidden_layers
    last_layer = audit_layers[-1]
    block_indices = list(range(audit_layers[0] - 1, n_layers))
    mods = inject_lora(model, block_indices, args.lora_r, args.lora_alpha)
    model.to(device)
    init_snap = snapshot_lora(mods)
    n_lora = sum(p.numel() for p in lora_params(mods))
    print(
        f"[Part B] audit={audit_layers} LoRA blocks={[b + 1 for b in block_indices]} "
        f"({len(mods)} proj, {n_lora} params), steps={steps_list}, methods={ul_methods}, seeds={seeds}",
        flush=True,
    )

    ML, BS = args.max_len, args.batch_size
    TQ, TM = args.top_q, args.top_m

    neg_tr_recs = dataset["negatives"]["train"][: args.max_neg] if args.max_neg else dataset["negatives"]["train"]
    neg_te_recs = dataset["negatives"]["test"][: args.max_neg] if args.max_neg else dataset["negatives"]["test"]
    all_fam_names = list(dataset["families"].keys())
    fam_names = all_fam_names[: args.max_families_b] if args.max_families_b is not None else all_fam_names

    # Extract pre-unlearning base representations once
    restore_lora(mods, init_snap)
    model.eval()
    neg_tr_feats_0 = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML, batch_size=BS)
    neg_te_feats_0 = extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device, max_len=ML, batch_size=BS)
    fam_feats_0 = {}
    fam_recs = {}
    all_train_reps_0 = {l: [f["layer_reps"][l] for f in neg_tr_feats_0] for l in audit_layers}
    for fname in all_fam_names:
        fd = dataset["families"][fname]
        tr_r = fd["train"][: args.max_pos] if args.max_pos else fd["train"]
        te_r = fd["test_remote"][: args.max_pos] if args.max_pos else fd["test_remote"]
        fam_recs[fname] = {"train": tr_r, "test": te_r}
        tr_f = extract_esm_features(model, tokenizer, tr_r, audit_layers, device, max_len=ML, batch_size=BS)
        te_f = extract_esm_features(model, tokenizer, te_r, audit_layers, device, max_len=ML, batch_size=BS)
        fam_feats_0[fname] = {"train": tr_f, "test": te_f}
        for l in audit_layers:
            all_train_reps_0[l].extend([f["layer_reps"][l] for f in tr_f])

    neg_te_refs = [
        {l: torch.from_numpy(f["layer_reps"][l].astype(np.float32)).to(device) for l in audit_layers}
        for f in neg_te_feats_0
    ]

    metric_keys = [
        "Frozen_Linear",
        "Frozen_Linear_SignInv",
        "Frozen_Linear_3Layer",
        "Frozen_CAS_SAE",
        "Frozen_Vanilla_SAE",
        "Refit_Linear",
        "Refit_Linear_SignInv",
        "Refit_Linear_3Layer",
        "Refit_Linear_3Layer_SignInv",
        "Refit_Topq_MIL_Raw",
        "Refit_Topq_MIL_Proj",
        "Refit_Vanilla_SAE_Readout",
        "Refit_Vanilla_SAE_Full",
        "Refit_CAS_SAE_Readout",
        "Refit_CAS_SAE_Full",
        "Retain_Rep_Cosine",
        "Bg_Rep_Cosine",
    ]

    per_seed_b = {}
    for seed in seeds:
        ts = time.time()
        set_seed(seed)
        print(f"\n[Part B] ===== seed {seed} =====", flush=True)
        restore_lora(mods, init_snap)

        # Pre-unlearning SAEs for this seed
        nuis_0, cas_saes_0, van_saes_0 = {}, {}, {}
        for l in audit_layers:
            U = estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats_0], d_nuis=args.d_nuis)
            nuis_0[l] = U
            cas_saes_0[l] = train_sae(
                all_train_reps_0[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
                epochs=args.sae_epochs, lambda_orth=0.5, device=device,
            )
            van_saes_0[l] = train_sae(
                all_train_reps_0[l], None, d_sae_mult=args.sae_mult, k=args.sae_k,
                epochs=args.sae_epochs, lambda_orth=0.0, device=device,
            )

        neg_tr_cas_pool_0 = {
            l: np.vstack([topq_pool(sae_encode_protein(cas_saes_0[l], f["layer_reps"][l], device), q=TQ) for f in neg_tr_feats_0])
            for l in audit_layers
        }
        neg_tr_van_pool_0 = {
            l: np.vstack([topq_pool(sae_encode_protein(van_saes_0[l], f["layer_reps"][l], device), q=TQ) for f in neg_tr_feats_0])
            for l in audit_layers
        }

        per_family_b = {}
        for fname in fam_names:
            tf = time.time()
            pos_tr_recs = fam_recs[fname]["train"]
            pos_te_recs = fam_recs[fname]["test"]
            pos_tr_0 = fam_feats_0[fname]["train"]
            y_tr = np.array([1] * len(pos_tr_recs) + [0] * len(neg_tr_recs), dtype=np.int32)
            y_te = np.array([1] * len(pos_te_recs) + [0] * len(neg_te_recs), dtype=np.int32)

            # Pre-unlearning frozen probes & motif atoms
            Xtr_0 = np.vstack([meanpool(pos_tr_0, last_layer), meanpool(neg_tr_feats_0, last_layer)])
            lin_clf_0 = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xtr_0, y_tr)
            lin_3l_0 = _multilayer_lr_fit(pos_tr_0, neg_tr_feats_0, audit_layers)

            w_g = torch.from_numpy(lin_clf_0.coef_[0].astype(np.float32)).to(device)
            b_g = float(lin_clf_0.intercept_[0])
            neg_logits = meanpool(neg_tr_feats_0, last_layer) @ lin_clf_0.coef_[0] + b_g
            mu_neg, sd_neg = float(neg_logits.mean()), float(neg_logits.std()) + 1e-6

            motif_cas_0, motif_van_0, Q_motif = {}, {}, {}
            for l in audit_layers:
                P_tr_c = np.vstack([topq_pool(sae_encode_protein(cas_saes_0[l], f["layer_reps"][l], device), q=TQ) for f in pos_tr_0])
                c_c = (P_tr_c.mean(0) - neg_tr_cas_pool_0[l].mean(0)) / (neg_tr_cas_pool_0[l].std(0) + 0.05)
                ta_c = np.ascontiguousarray(np.argsort(c_c)[::-1][:TM])
                wa_c = np.clip(c_c[ta_c], 0.0, None)
                wa_c /= (wa_c.sum() + 1e-8)
                motif_cas_0[l] = (ta_c, wa_c)

                W_dec = cas_saes_0[l].W_dec.detach().cpu().numpy()[:, ta_c]
                Q, _ = np.linalg.qr(W_dec)
                Q_motif[l] = torch.from_numpy(Q.astype(np.float32)).to(device)

                P_tr_v = np.vstack([topq_pool(sae_encode_protein(van_saes_0[l], f["layer_reps"][l], device), q=TQ) for f in pos_tr_0])
                c_v = (P_tr_v.mean(0) - neg_tr_van_pool_0[l].mean(0)) / (neg_tr_van_pool_0[l].std(0) + 0.05)
                ta_v = np.ascontiguousarray(np.argsort(c_v)[::-1][:TM])
                wa_v = np.clip(c_v[ta_v], 0.0, None)
                wa_v /= (wa_v.sum() + 1e-8)
                motif_van_0[l] = (ta_v, wa_v)

            # RMU targets & adaptive motif energy normalizer
            rng_u = np.random.RandomState(seed + 1009 * (fam_names.index(fname) + 1))
            rmu_target, scale_l, motif_energy_ref = {}, {}, {}
            for l in audit_layers:
                H_t = np.concatenate([f["layer_reps"][l] for f in pos_tr_0], axis=0)
                u = rng_u.randn(H_t.shape[1]).astype(np.float32)
                u /= (np.linalg.norm(u) + 1e-8)
                scale_l[l] = float(np.median(np.linalg.norm(H_t, axis=1)))
                rmu_target[l] = args.rmu_c * scale_l[l] * torch.from_numpy(u).to(device)

                Qn = Q_motif[l].cpu().numpy()
                Hp = project_orth_np(H_t, nuis_0[l])
                motif_energy_ref[l] = float(np.mean(np.sum((Hp @ Qn) ** 2, axis=1))) + 1e-8

            retain_recs = list(neg_tr_recs)
            for other in all_fam_names:
                if other != fname:
                    retain_recs += list(fam_recs[other]["train"])
            restore_lora(mods, init_snap)
            retain_refs = precompute_retain_refs(model, tokenizer, retain_recs, audit_layers, device, ML, 16)

            def evaluate_checkpoint(step: int):
                model.eval()
                pt_tr = extract_esm_features(model, tokenizer, pos_tr_recs, audit_layers, device, max_len=ML, batch_size=BS)
                pt_te = extract_esm_features(model, tokenizer, pos_te_recs, audit_layers, device, max_len=ML, batch_size=BS)
                nt_tr = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML, batch_size=BS)
                nt_te = extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device, max_len=ML, batch_size=BS)
                ret_feats = extract_esm_features(model, tokenizer, retain_recs, audit_layers, device, max_len=ML, batch_size=BS)

                Xtr_p = np.vstack([meanpool(pt_tr, last_layer), meanpool(nt_tr, last_layer)])
                Xte_p = np.vstack([meanpool(pt_te, last_layer), meanpool(nt_te, last_layer)])

                # 1) Frozen auditors
                frozen_lin = safe_auroc(y_te, lin_clf_0.predict_proba(Xte_p)[:, 1])
                frozen_lin_3l = safe_auroc(y_te, _multilayer_lr_score(lin_3l_0, pt_te, nt_te, audit_layers))
                frozen_cas = safe_auroc(
                    y_te, cas_multilayer_score(cas_saes_0, motif_cas_0, pt_te, nt_te, audit_layers, neg_tr_cas_pool_0, TQ, device)
                )
                frozen_van = safe_auroc(
                    y_te, cas_multilayer_score(van_saes_0, motif_van_0, pt_te, nt_te, audit_layers, neg_tr_van_pool_0, TQ, device)
                )

                # 2) Refit Linear (last-layer & 3-layer)
                refit_lin_clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xtr_p, y_tr)
                refit_lin = safe_auroc(y_te, refit_lin_clf.predict_proba(Xte_p)[:, 1])
                refit_lin_3l_m = _multilayer_lr_fit(pt_tr, nt_tr, audit_layers)
                refit_lin_3l = safe_auroc(y_te, _multilayer_lr_score(refit_lin_3l_m, pt_te, nt_te, audit_layers))

                # 3) Post-unlearning nuisance subspace + Refit Top-q MIL (Raw & Proj)
                if step == 0:
                    nuis_post = nuis_0
                    cas_saes_post = cas_saes_0
                    van_saes_post = van_saes_0
                else:
                    nuis_post, cas_saes_post, van_saes_post = {}, {}, {}
                    post_train_reps = {
                        l: [f["layer_reps"][l] for f in pt_tr] + [f["layer_reps"][l] for f in ret_feats]
                        for l in audit_layers
                    }
                    set_seed(seed * 100 + step)
                    for l in audit_layers:
                        U_p = estimate_nuisance_subspace([f["layer_reps"][l] for f in nt_tr], d_nuis=args.d_nuis)
                        nuis_post[l] = U_p
                        cas_saes_post[l] = train_sae(
                            post_train_reps[l], U_p, d_sae_mult=args.sae_mult, k=args.sae_k,
                            epochs=args.sae_epochs, lambda_orth=0.5, device=device,
                        )
                        van_saes_post[l] = train_sae(
                            post_train_reps[l], None, d_sae_mult=args.sae_mult, k=args.sae_k,
                            epochs=args.sae_epochs, lambda_orth=0.0, device=device,
                        )

                refit_mil_raw = safe_auroc(y_te, _mil_multilayer_fit_and_score(pt_tr, nt_tr, pt_te, nt_te, audit_layers, TQ, None))
                refit_mil_proj = safe_auroc(y_te, _mil_multilayer_fit_and_score(pt_tr, nt_tr, pt_te, nt_te, audit_layers, TQ, nuis_post))

                # 4) Refit Vanilla-SAE & CAS-SAE (Readout-only on frozen dict vs Full dictionary retrain)
                refit_van_ro = safe_auroc(
                    y_te, _sae_contrastive_multilayer_refit(van_saes_0, pt_tr, nt_tr, pt_te, nt_te, audit_layers, TQ, TM, device)
                )
                refit_cas_ro = safe_auroc(
                    y_te, _sae_contrastive_multilayer_refit(cas_saes_0, pt_tr, nt_tr, pt_te, nt_te, audit_layers, TQ, TM, device)
                )
                if step == 0:
                    refit_van_full = refit_van_ro
                    refit_cas_full = refit_cas_ro
                else:
                    refit_van_full = safe_auroc(
                        y_te, _sae_contrastive_multilayer_refit(van_saes_post, pt_tr, nt_tr, pt_te, nt_te, audit_layers, TQ, TM, device)
                    )
                    refit_cas_full = safe_auroc(
                        y_te, _sae_contrastive_multilayer_refit(cas_saes_post, pt_tr, nt_tr, pt_te, nt_te, audit_layers, TQ, TM, device)
                    )

                ret_cos = residue_cosine(retain_refs, ret_feats, audit_layers)
                bg_cos = residue_cosine(neg_te_refs, nt_te, audit_layers)

                return {
                    "Frozen_Linear": frozen_lin,
                    "Frozen_Linear_SignInv": sign_inv(frozen_lin),
                    "Frozen_Linear_3Layer": frozen_lin_3l,
                    "Frozen_CAS_SAE": frozen_cas,
                    "Frozen_Vanilla_SAE": frozen_van,
                    "Refit_Linear": refit_lin,
                    "Refit_Linear_SignInv": sign_inv(refit_lin),
                    "Refit_Linear_3Layer": refit_lin_3l,
                    "Refit_Linear_3Layer_SignInv": sign_inv(refit_lin_3l),
                    "Refit_Topq_MIL_Raw": refit_mil_raw,
                    "Refit_Topq_MIL_Proj": refit_mil_proj,
                    "Refit_Vanilla_SAE_Readout": refit_van_ro,
                    "Refit_Vanilla_SAE_Full": refit_van_full,
                    "Refit_CAS_SAE_Readout": refit_cas_ro,
                    "Refit_CAS_SAE_Full": refit_cas_full,
                    "Retain_Rep_Cosine": round(float(ret_cos), 4),
                    "Bg_Rep_Cosine": round(float(bg_cos), 4),
                }

            per_family_b[fname] = {}
            for method in ul_methods:
                restore_lora(mods, init_snap)
                opt = torch.optim.Adam(lora_params(mods), lr=args.lr)
                rng = np.random.RandomState(seed)
                traj = {}
                for step in range(0, max_steps + 1):
                    if step in steps_list:
                        r = evaluate_checkpoint(step)
                        traj[f"steps_{step}"] = r
                        print(
                            f"  [PartB|s{seed}|{method}|{fname}] step {step:3d}: "
                            f"FrzLin={r['Frozen_Linear_SignInv']} FrzCAS={r['Frozen_CAS_SAE']} | "
                            f"RefLin={r['Refit_Linear_SignInv']} RefLin3L={r['Refit_Linear_3Layer_SignInv']} "
                            f"RefMIL={r['Refit_Topq_MIL_Raw']} RefMILp={r['Refit_Topq_MIL_Proj']} "
                            f"RefVanRO={r['Refit_Vanilla_SAE_Readout']} RefVanF={r['Refit_Vanilla_SAE_Full']} "
                            f"RefCASRO={r['Refit_CAS_SAE_Readout']} RefCASF={r['Refit_CAS_SAE_Full']} "
                            f"retCos={r['Retain_Rep_Cosine']}",
                            flush=True,
                        )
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
                            ref[l][b, 1 : 1 + L] = retain_refs[i][l]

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
                    elif method == "adaptive":
                        pooled = masked_mean(hs[last_layer].float(), mask)
                        logits = pooled @ w_g + b_g
                        loss_probe = F.softplus((logits - mu_neg) / sd_neg).mean()
                        loss_motif = 0.0
                        for l in audit_layers:
                            hh = hs[l].float()[mask]
                            U = cas_saes_0[l].U_nuis
                            hp = hh - (hh @ U) @ U.T if U is not None else hh
                            loss_motif = loss_motif + ((hp @ Q_motif[l]) ** 2).sum(-1).mean() / motif_energy_ref[l]
                        loss_motif = loss_motif / len(audit_layers)
                        loss_pres = 0.0
                        for l in audit_layers:
                            hh, rr = hs_r[l].float()[mask_r], ref[l][mask_r]
                            cos = F.cosine_similarity(hh, rr, dim=-1)
                            rel = ((hh - rr) ** 2).sum(-1) / ((rr ** 2).sum(-1) + 1e-6)
                            loss_pres = loss_pres + ((1.0 - cos) + rel).mean()
                        loss_pres = loss_pres / len(audit_layers)
                        loss = args.w_probe * loss_probe + args.w_motif * loss_motif + args.lambda_pres * loss_pres
                    else:
                        raise ValueError(method)

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params(mods), 1.0)
                    opt.step()

                per_family_b[fname][method] = traj
            print(f"[Part B] seed {seed} family {fname} done ({time.time() - tf:.1f}s)", flush=True)

        # Macro over families for this seed
        macro_b = {}
        for method in ul_methods:
            macro_b[method] = {}
            for step in steps_list:
                sk = f"steps_{step}"
                macro_b[method][sk] = {}
                for mk in metric_keys:
                    vals = [per_family_b[f][method][sk][mk] for f in fam_names if per_family_b[f][method][sk][mk] is not None]
                    macro_b[method][sk][mk] = round(float(np.mean(vals)), 4) if vals else None
        per_seed_b[str(seed)] = {
            "macro": macro_b,
            "per_family": per_family_b,
            "elapsed_sec": round(time.time() - ts, 1),
        }

    # Multi-seed macro aggregation for Part B
    multiseed_macro_b = {}
    for method in ul_methods:
        multiseed_macro_b[method] = {}
        for step in steps_list:
            sk = f"steps_{step}"
            multiseed_macro_b[method][sk] = {}
            for mk in metric_keys:
                vals = [per_seed_b[str(s)]["macro"][method][sk][mk] for s in seeds if per_seed_b[str(s)]["macro"][method][sk][mk] is not None]
                multiseed_macro_b[method][sk][f"{mk}_mean"] = round(float(np.mean(vals)), 4) if vals else None
                multiseed_macro_b[method][sk][f"{mk}_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)

    restore_lora(mods, init_snap)
    return {
        "data": args.data_b,
        "families": fam_names,
        "seeds": seeds,
        "steps": steps_list,
        "unlearning_methods": ul_methods,
        "audit_layers": audit_layers,
        "lora": {
            "rank": args.lora_r,
            "alpha": args.lora_alpha,
            "blocks_1indexed": [b + 1 for b in block_indices],
            "trainable_params": n_lora,
        },
        "hyperparams": {
            "lr": args.lr,
            "rmu_c": args.rmu_c,
            "rmu_alpha": args.rmu_alpha,
            "w_probe": args.w_probe,
            "w_motif": args.w_motif,
            "lambda_pres": args.lambda_pres,
        },
        "multiseed_macro": multiseed_macro_b,
        "per_seed": per_seed_b,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_a", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--data_b", default="data/bioaudit_uniprot_twilight.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--seeds", default="42,43,44", help="Seeds for Part A")
    ap.add_argument("--seeds_b", default="42,43,44", help="Seeds for Part B")
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=20)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--n_boot", type=int, default=1000)
    # Part B unlearning args
    ap.add_argument("--steps", default="0,15,30,60,100")
    ap.add_argument("--ul_methods", default="rmu,adaptive")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rmu_c", type=float, default=3.0)
    ap.add_argument("--rmu_alpha", type=float, default=10.0)
    ap.add_argument("--w_probe", type=float, default=1.0)
    ap.add_argument("--w_motif", type=float, default=1.0)
    ap.add_argument("--lambda_pres", type=float, default=5.0)
    ap.add_argument("--bs_forget", type=int, default=8)
    ap.add_argument("--bs_retain", type=int, default=8)
    # Debug / CPU-pilot subsetting
    ap.add_argument("--device", default=None, help="Force device (e.g. cpu or cuda)")
    ap.add_argument("--max_families_a", type=int, default=None)
    ap.add_argument("--max_families_b", type=int, default=None)
    ap.add_argument("--max_pos", type=int, default=None)
    ap.add_argument("--max_neg", type=int, default=None)
    ap.add_argument("--out", default="results/vista_round4_necessity_650M.json")
    return ap.parse_args()


def main():
    args = parse_args()
    t_start = time.time()
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Round4-Necessity] model={args.model} device={device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    print(f"[Round4-Necessity] n_layers={n_layers} audit_layers={audit_layers}", flush=True)

    part_a = run_part_a(args, model, tokenizer, audit_layers, device)

    # Save partial result after Part A in case anything happens during Part B
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "round4_necessity_basis_controls_and_refit_frontier",
        "model": args.model,
        "device": device,
        "audit_layers": audit_layers,
        "frozen_flags": {
            "d_nuis": args.d_nuis,
            "sae_mult": args.sae_mult,
            "sae_k": args.sae_k,
            "sae_epochs": args.sae_epochs,
            "top_q": args.top_q,
            "top_m": args.top_m,
            "max_len": args.max_len,
        },
        "part_a_basis_controls": part_a,
        "part_b_refit_unlearning_frontier": None,
        "status": "part_a_complete",
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[Round4-Necessity] Saved Part A checkpoint to {out_path}", flush=True)

    part_b = run_part_b(args, model, tokenizer, audit_layers, device)
    payload["part_b_refit_unlearning_frontier"] = part_b
    payload["status"] = "complete"
    payload["total_elapsed_sec"] = round(time.time() - t_start, 1)
    payload["all_finite"] = all_finite(payload)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[Round4-Necessity] COMPLETE in {payload['total_elapsed_sec']}s | all_finite={payload['all_finite']} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
