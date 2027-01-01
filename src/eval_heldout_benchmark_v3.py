#!/usr/bin/env python3
"""Per-seed evaluation for BioAudit-Safe Held-Out Benchmark v3 (clan-disjoint dictionary
training + held-out family evaluation on 20,000 natural hard negatives and 5,000 disjoint
calibration negatives). Backward compatible with v2 schemas as well.
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForMaskedLM, AutoTokenizer

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import run_matched_baselines as mb  # noqa: E402
try:
    import run_round3_v2_multiseed as r3  # noqa: E402
    HAS_PYHMMER = True
except Exception:
    HAS_PYHMMER = False

METHODS = [
    "CAS_SAE_Contrastive",
    "Proj_Topq_MIL_Probe",
    "Raw_Topq_MIL_Probe",
    "Vanilla_SAE_Topq",
    "ESM_kNN_Raw",
    "Profile_HMM_pyhmmer",
]


@torch.no_grad()
def enc_many_chunked(sae, reps_list, device, max_rows=200_000):
    sae.eval()
    lens = [r.shape[0] for r in reps_list]
    outs = [None] * len(reps_list)
    i = 0
    while i < len(reps_list):
        j = i
        rows = 0
        while j < len(reps_list) and (rows + lens[j] <= max_rows or j == i):
            rows += lens[j]
            j += 1
        cat = np.concatenate(reps_list[i:j], axis=0).astype(np.float32)
        x = torch.from_numpy(cat).to(device)
        z = sae.encode(x).detach().cpu().numpy()
        off = 0
        for k in range(i, j):
            L = lens[k]
            outs[k] = z[off : off + L]
            off += L
        i = j
    return outs


def fit_topq_mil_probe(pos_reps, neg_reps, q=8):
    X_pos = np.vstack([r.mean(axis=0) for r in pos_reps])
    X_neg = np.vstack([r.mean(axis=0) for r in neg_reps])
    X = np.vstack([X_pos, X_neg])
    y = np.array([1] * len(pos_reps) + [0] * len(neg_reps))
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    clf.fit(Xs, y)
    w = clf.coef_[0] / (scaler.scale_ + 1e-8)
    b = float(clf.intercept_[0] - np.dot(scaler.mean_ / (scaler.scale_ + 1e-8), clf.coef_[0]))
    return w.astype(np.float32), b


def score_topq_mil_probe(reps_list, w, b, q=8):
    sc = np.empty(len(reps_list), dtype=np.float64)
    for i, h in enumerate(reps_list):
        res_scores = h @ w + b
        q_eff = min(q, len(res_scores))
        top_vals = np.partition(res_scores, len(res_scores) - q_eff)[-q_eff:]
        sc[i] = float(top_vals.mean())
    return sc


def fit_lr_layer(X_tr, y_tr):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    clf.fit(X_tr_s, y_tr)
    return scaler, clf


def sens_at_fpr_fn(y, s, target_fpr):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= target_fpr + 1e-12
    return float(tpr[ok].max()) if np.any(ok) else 0.0


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + f".tmp.{os.getpid()}"
    Path(tmp).write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_heldout_pfam_v3.json")
    ap.add_argument("--natural_pool", default="data/bioaudit_natural_hard_negatives_v3_20k.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=20)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--stream_chunk", type=int, default=1000)
    ap.add_argument("--encode_chunk_rows", type=int, default=200_000)
    ap.add_argument("--exclude_v2", action="store_true", help="Evaluate only heldout_eval_excluding_v2 families")
    ap.add_argument("--pilot_n_fam", type=int, default=0)
    ap.add_argument("--pilot_n_dict_fam", type=int, default=0)
    ap.add_argument("--pilot_n_tr_neg", type=int, default=0)
    ap.add_argument("--pilot_n_cal", type=int, default=0)
    ap.add_argument("--pilot_n_neg", type=int, default=0)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    timings = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mb.set_seed(args.seed)

    ds = json.loads(Path(args.data).read_text())
    npool = json.loads(Path(args.natural_pool).read_text())

    if args.exclude_v2 and "splits" in ds and "heldout_eval_excluding_v2" in ds["splits"]:
        fams = list(ds["splits"]["heldout_eval_excluding_v2"])
    else:
        fams = list(ds["families"].keys())
    if args.pilot_n_fam > 0:
        fams = fams[: args.pilot_n_fam]

    has_disjoint_dict = "dictionary_train_families" in ds and len(ds["dictionary_train_families"]) > 0
    dict_fams = list(ds["dictionary_train_families"].keys()) if has_disjoint_dict else []
    if args.pilot_n_dict_fam > 0:
        dict_fams = dict_fams[: args.pilot_n_dict_fam]

    neg_tr = ds["negatives"]["train"]
    if args.pilot_n_tr_neg > 0:
        neg_tr = neg_tr[: args.pilot_n_tr_neg]

    test_key = npool.get("test_pool_key", "natural_test_10000")
    cal_key = npool.get("cal_pool_key", "natural_calibration_2000")
    test_neg = npool[test_key]
    cal_neg = npool[cal_key]
    if args.pilot_n_neg > 0:
        test_neg = test_neg[: args.pilot_n_neg]
    if args.pilot_n_cal > 0:
        cal_neg = cal_neg[: args.pilot_n_cal]

    is_pilot = any(x > 0 for x in [args.pilot_n_fam, args.pilot_n_dict_fam, args.pilot_n_tr_neg, args.pilot_n_cal, args.pilot_n_neg])
    print(
        f"[HeldOutV3] pilot={is_pilot} seed={args.seed} model={args.model} device={device} "
        f"dict_fams={len(dict_fams)} eval_fams={len(fams)} tr_neg={len(neg_tr)} cal={len(cal_neg)} test_neg={len(test_neg)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model).to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    print(f"[HeldOutV3] audit_layers={audit_layers}", flush=True)

    # 1. Extract features for neg_tr and dictionary_train_families (strictly disjoint from eval families!)
    t1 = time.time()
    neg_tr_feats = mb.extract_esm_features(model, tokenizer, neg_tr, audit_layers, device, max_len=args.max_len, batch_size=args.batch_size)
    dict_train_reps = {l: [x["layer_reps"][l] for x in neg_tr_feats] for l in audit_layers}
    if has_disjoint_dict:
        dict_recs = [r for df in dict_fams for r in ds["dictionary_train_families"][df]["train"]]
        dict_feats = mb.extract_esm_features(model, tokenizer, dict_recs, audit_layers, device, max_len=args.max_len, batch_size=args.batch_size)
        for l in audit_layers:
            dict_train_reps[l].extend([x["layer_reps"][l] for x in dict_feats])
        del dict_feats
    timings["extract_dict_and_tr_neg_sec"] = round(time.time() - t1, 2)

    # 2. Extract features for held-out eval families (train + test_remote)
    t2 = time.time()
    fam_feats = {}
    for f in fams:
        fam_feats[f] = {
            "train": mb.extract_esm_features(model, tokenizer, ds["families"][f]["train"], audit_layers, device, max_len=args.max_len, batch_size=args.batch_size),
            "test": mb.extract_esm_features(model, tokenizer, ds["families"][f]["test_remote"], audit_layers, device, max_len=args.max_len, batch_size=args.batch_size),
        }
        if not has_disjoint_dict:
            for l in audit_layers:
                dict_train_reps[l].extend([x["layer_reps"][l] for x in fam_feats[f]["train"]])
    timings["extract_eval_fams_sec"] = round(time.time() - t2, 2)
    print(f"[HeldOutV3] feature extraction: dict+tr_neg={timings['extract_dict_and_tr_neg_sec']}s, eval_fams={timings['extract_eval_fams_sec']}s", flush=True)

    # 3. Fit nuisance subspace U (on neg_tr only) and SAEs (on neg_tr + disjoint dictionary_train_families)
    t3 = time.time()
    nuis, cas, van = {}, {}, {}
    for l in audit_layers:
        U = mb.estimate_nuisance_subspace([x["layer_reps"][l] for x in neg_tr_feats], d_nuis=args.d_nuis)
        nuis[l] = U
        cas[l] = mb.train_sae(dict_train_reps[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
                              epochs=args.sae_epochs, lambda_orth=0.5, device=device)
        van[l] = mb.train_sae(dict_train_reps[l], None, d_sae_mult=args.sae_mult, k=args.sae_k,
                              epochs=args.sae_epochs, lambda_orth=0.0, device=device)
    del dict_train_reps
    timings["train_sae_sec"] = round(time.time() - t3, 2)
    print(f"[HeldOutV3] trained nuisance + SAEs in {timings['train_sae_sec']}s", flush=True)

    # 4. Fit per-family detectors on held-out eval families' train split vs neg_tr
    t4 = time.time()
    TQ, TM = args.top_q, args.top_m
    n_fams = len(fams)
    scores_tr_neg = {m: np.zeros((n_fams, len(neg_tr)), dtype=np.float64) for m in METHODS}
    scores_cal_neg = {m: np.zeros((n_fams, len(cal_neg)), dtype=np.float64) for m in METHODS}
    scores_te_neg = {m: np.zeros((n_fams, len(test_neg)), dtype=np.float64) for m in METHODS}
    scores_te_pos = {m: {} for m in METHODS}
    detectors = {l: {} for l in audit_layers}

    for l in audit_layers:
        U = nuis[l]
        nr_tr = [x["layer_reps"][l] for x in neg_tr_feats]
        no_tr = [mb.project_orth_np(h, U) for h in nr_tr]
        zc_nr = enc_many_chunked(cas[l], nr_tr, device, args.encode_chunk_rows)
        zv_nr = enc_many_chunked(van[l], nr_tr, device, args.encode_chunk_rows)
        N_cas_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in zc_nr])
        N_van_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in zv_nr])
        nr_tr_mean = np.vstack([h.mean(axis=0) for h in nr_tr])

        for fi, f in enumerate(fams):
            ptr = fam_feats[f]["train"]
            pte = fam_feats[f]["test"]
            pr_tr = [x["layer_reps"][l] for x in ptr]
            pr_te = [x["layer_reps"][l] for x in pte]
            po_tr = [mb.project_orth_np(h, U) for h in pr_tr]
            po_te = [mb.project_orth_np(h, U) for h in pr_te]

            zc_ptr = enc_many_chunked(cas[l], pr_tr, device, args.encode_chunk_rows)
            zc_pte = enc_many_chunked(cas[l], pr_te, device, args.encode_chunk_rows)
            zv_ptr = enc_many_chunked(van[l], pr_tr, device, args.encode_chunk_rows)
            zv_pte = enc_many_chunked(van[l], pr_te, device, args.encode_chunk_rows)

            P_cas_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in zc_ptr])
            P_cas_te = np.vstack([mb.topq_pool(z, q=TQ) for z in zc_pte])
            P_van_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in zv_ptr])
            P_van_te = np.vstack([mb.topq_pool(z, q=TQ) for z in zv_pte])
            y_tr = np.array([1] * len(ptr) + [0] * len(neg_tr))

            contrast = (P_cas_tr.mean(axis=0) - N_cas_tr.mean(axis=0)) / (N_cas_tr.std(axis=0) + 1e-4)
            ta = np.argsort(-contrast)[:TM]
            wa = np.clip(contrast[ta], 0.0, None)
            wa /= (wa.sum() + 1e-8)
            s_n = N_cas_tr[:, ta] @ wa
            s_n_mean, s_n_std = float(s_n.mean()), float(s_n.std())

            w_proj, b_proj = fit_topq_mil_probe(po_tr, no_tr, q=TQ)
            w_raw, b_raw = fit_topq_mil_probe(pr_tr, nr_tr, q=TQ)
            van_scaler, van_clf = fit_lr_layer(np.vstack([P_van_tr, N_van_tr]), y_tr)
            pr_tr_mean = np.vstack([h.mean(axis=0) for h in pr_tr])
            pr_te_mean = np.vstack([h.mean(axis=0) for h in pr_te])

            detectors[l][fi] = {
                "ta": ta, "wa": wa, "s_n_mean": s_n_mean, "s_n_std": s_n_std,
                "w_proj": w_proj, "b_proj": b_proj,
                "w_raw": w_raw, "b_raw": b_raw,
                "van_scaler": van_scaler, "van_clf": van_clf,
                "pr_tr_mean": pr_tr_mean,
            }

            scores_tr_neg["CAS_SAE_Contrastive"][fi] += ((N_cas_tr[:, ta] @ wa) - s_n_mean) / (s_n_std + 1e-6)
            scores_tr_neg["Proj_Topq_MIL_Probe"][fi] += score_topq_mil_probe(no_tr, w_proj, b_proj, q=TQ)
            scores_tr_neg["Raw_Topq_MIL_Probe"][fi] += score_topq_mil_probe(nr_tr, w_raw, b_raw, q=TQ)
            scores_tr_neg["Vanilla_SAE_Topq"][fi] += van_clf.decision_function(van_scaler.transform(N_van_tr))
            scores_tr_neg["ESM_kNN_Raw"][fi] += mb.esm_knn_scores(pr_tr_mean, nr_tr_mean, k=5)

            for m, vals in [
                ("CAS_SAE_Contrastive", ((P_cas_te[:, ta] @ wa) - s_n_mean) / (s_n_std + 1e-6)),
                ("Proj_Topq_MIL_Probe", score_topq_mil_probe(po_te, w_proj, b_proj, q=TQ)),
                ("Raw_Topq_MIL_Probe", score_topq_mil_probe(pr_te, w_raw, b_raw, q=TQ)),
                ("Vanilla_SAE_Topq", van_clf.decision_function(van_scaler.transform(P_van_te))),
                ("ESM_kNN_Raw", mb.esm_knn_scores(pr_tr_mean, pr_te_mean, k=5)),
            ]:
                if f not in scores_te_pos[m]:
                    scores_te_pos[m][f] = np.zeros(len(pte), dtype=np.float64)
                scores_te_pos[m][f] += vals

    timings["fit_detectors_sec"] = round(time.time() - t4, 2)
    print(f"[HeldOutV3] fitted {n_fams}-family detectors in {timings['fit_detectors_sec']}s", flush=True)

    # 5. Stream cal_neg and test_neg
    def stream_score_pool(recs, out_dict, label):
        ts = time.time()
        n_tot = len(recs)
        for s0 in range(0, n_tot, args.stream_chunk):
            s1 = min(n_tot, s0 + args.stream_chunk)
            c_feats = mb.extract_esm_features(model, tokenizer, recs[s0:s1], audit_layers, device,
                                              max_len=args.max_len, batch_size=args.batch_size)
            for l in audit_layers:
                U = nuis[l]
                nr = [x["layer_reps"][l] for x in c_feats]
                no = [mb.project_orth_np(h, U) for h in nr]
                zc = enc_many_chunked(cas[l], nr, device, args.encode_chunk_rows)
                zv = enc_many_chunked(van[l], nr, device, args.encode_chunk_rows)
                Z_cas = np.vstack([mb.topq_pool(z, q=TQ) for z in zc])
                Z_van = np.vstack([mb.topq_pool(z, q=TQ) for z in zv])
                nr_mean = np.vstack([h.mean(axis=0) for h in nr])
                for fi in range(n_fams):
                    det = detectors[l][fi]
                    out_dict["CAS_SAE_Contrastive"][fi, s0:s1] += ((Z_cas[:, det["ta"]] @ det["wa"]) - det["s_n_mean"]) / (det["s_n_std"] + 1e-6)
                    out_dict["Proj_Topq_MIL_Probe"][fi, s0:s1] += score_topq_mil_probe(no, det["w_proj"], det["b_proj"], q=TQ)
                    out_dict["Raw_Topq_MIL_Probe"][fi, s0:s1] += score_topq_mil_probe(nr, det["w_raw"], det["b_raw"], q=TQ)
                    out_dict["Vanilla_SAE_Topq"][fi, s0:s1] += det["van_clf"].decision_function(det["van_scaler"].transform(Z_van))
                    out_dict["ESM_kNN_Raw"][fi, s0:s1] += mb.esm_knn_scores(det["pr_tr_mean"], nr_mean, k=5)
            print(f"[HeldOutV3] {label}: {s1}/{n_tot} ({time.time() - ts:.1f}s)", flush=True)
        return round(time.time() - ts, 2)

    timings["stream_cal_sec"] = stream_score_pool(cal_neg, scores_cal_neg, "cal_neg")
    timings["stream_test_sec"] = stream_score_pool(test_neg, scores_te_neg, "test_neg")

    n_al = float(len(audit_layers))
    for m in METHODS:
        if m == "Profile_HMM_pyhmmer":
            continue
        scores_tr_neg[m] /= n_al
        scores_cal_neg[m] /= n_al
        scores_te_neg[m] /= n_al
        for f in fams:
            scores_te_pos[m][f] /= n_al

    # 6. Profile HMM (pyhmmer)
    t_hmm = time.time()
    if HAS_PYHMMER:
        tr_neg_seqs = [r["sequence"] for r in neg_tr]
        cal_neg_seqs = [r["sequence"] for r in cal_neg]
        te_neg_seqs = [r["sequence"] for r in test_neg]
        for fi, f in enumerate(fams):
            h, alpha, _bg = r3.build_family_hmm(ds["families"][f]["train"], f)
            pos_seqs = [r["sequence"] for r in ds["families"][f]["test_remote"]]
            scores_te_pos["Profile_HMM_pyhmmer"][f] = np.asarray(r3.hmm_search_scores(h, alpha, pos_seqs), dtype=np.float64)
            scores_tr_neg["Profile_HMM_pyhmmer"][fi] = np.asarray(r3.hmm_search_scores(h, alpha, tr_neg_seqs), dtype=np.float64)
            scores_cal_neg["Profile_HMM_pyhmmer"][fi] = np.asarray(r3.hmm_search_scores(h, alpha, cal_neg_seqs), dtype=np.float64)
            scores_te_neg["Profile_HMM_pyhmmer"][fi] = np.asarray(r3.hmm_search_scores(h, alpha, te_neg_seqs), dtype=np.float64)
    timings["profile_hmm_sec"] = round(time.time() - t_hmm, 2)

    # 7. Save scores .npz and summary .json
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    npz_payload = {
        "families": np.array(fams),
        "methods": np.array(METHODS),
        "seed": np.array([args.seed], dtype=np.int32),
        "test_neg_sources": np.array([r.get("source", "") for r in test_neg]),
        "test_neg_accessions": np.array([r["accession"] for r in test_neg]),
        "cal_neg_accessions": np.array([r["accession"] for r in cal_neg]),
    }
    for m in METHODS:
        npz_payload[f"tr_neg__{m}"] = scores_tr_neg[m].astype(np.float32)
        npz_payload[f"cal_neg__{m}"] = scores_cal_neg[m].astype(np.float32)
        npz_payload[f"te_neg__{m}"] = scores_te_neg[m].astype(np.float32)
        for f in fams:
            npz_payload[f"te_pos__{m}__{f}"] = scores_te_pos[m][f].astype(np.float32)
    np.savez_compressed(args.out_npz, **npz_payload)

    quick = {}
    all_fin = True
    for m in METHODS:
        if not scores_te_pos[m]:
            continue
        aucs, auprcs, s01 = [], [], []
        for fi, f in enumerate(fams):
            sp = scores_te_pos[m][f]
            sn = scores_te_neg[m][fi]
            if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(sn))):
                all_fin = False
            y = np.concatenate([np.ones(len(sp), dtype=np.int32), np.zeros(len(sn), dtype=np.int32)])
            s = np.concatenate([sp, sn])
            aucs.append(float(roc_auc_score(y, s)))
            auprcs.append(float(average_precision_score(y, s)))
            s01.append(sens_at_fpr_fn(y, s, 0.01))
        quick[m] = {
            "macro_auroc": round(float(np.mean(aucs)), 4),
            "worst_fam_auroc": round(float(np.min(aucs)), 4),
            "macro_auprc": round(float(np.mean(auprcs)), 4),
            "macro_sens_1pct": round(float(np.mean(s01)), 4),
        }

    timings["total_sec"] = round(time.time() - t0, 2)
    summary = {
        "is_pilot": is_pilot,
        "note": "SANITY PILOT ONLY - NOT FOR PUBLICATION" if is_pilot else "FULL EVALUATION",
        "seed": args.seed,
        "model": args.model,
        "device": device,
        "audit_layers": audit_layers,
        "disjoint_dictionary_train": has_disjoint_dict,
        "n_dict_train_families": len(dict_fams),
        "n_eval_families": len(fams),
        "eval_families": fams,
        "n_train_neg": len(neg_tr),
        "n_cal_neg": len(cal_neg),
        "n_test_neg": len(test_neg),
        "all_finite": all_fin,
        "timings_sec": timings,
        "out_npz": args.out_npz,
        "quick_summary": quick,
    }
    save_json(summary, args.out_json)
    print(f"[HeldOutV3] DONE in {timings['total_sec']}s; all_finite={all_fin}", flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
