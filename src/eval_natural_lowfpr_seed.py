"""Per-seed GPU evaluation for deployable low-FPR screening on natural hard negatives
and UniRef50 leakage-controlled strata (BioAudit-Safe / CAS-SAE).

Streams the 10,000 natural test negatives and 2,000 disjoint natural calibration negatives
in memory-bounded chunks, fits each family's detector ONCE on training data, and saves
pool-independent per-protein raw scores (.npz) plus a compact per-seed summary (.json).
"""
import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer, T5EncoderModel, T5Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb  # noqa: E402
import run_round3_v2_multiseed as r3  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
try:
    import pyhmmer  # noqa: F401
    HAS_PYHMMER = True
except ImportError:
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
def enc_many_chunked(sae, hs, device, chunk_rows=200_000):
    if not hs:
        return []
    lens = [h.shape[0] for h in hs]
    X_np = np.concatenate(hs, axis=0).astype(np.float32)
    chunk_rows = max(1, int(chunk_rows))
    parts = []
    for s0 in range(0, X_np.shape[0], chunk_rows):
        X = torch.from_numpy(X_np[s0:s0 + chunk_rows]).to(device)
        Zc = sae.encode(X)
        parts.append(Zc.cpu().numpy())
        del X, Zc
    Z = np.concatenate(parts, axis=0) if parts else np.zeros((0, 0), dtype=np.float32)
    del parts, X_np
    out, o = [], 0
    for L in lens:
        out.append(Z[o:o + L])
        o += L
    return out


def fit_topq_mil_probe(pos_tr_reps, neg_tr_reps, q=8, n_em_rounds=2):
    """Exact same iterative Top-q MIL linear probe as run_matched_baselines.fit_and_score_topq_mil_probe,
    returning (w, b) so arbitrary chunks can be scored identically without refitting."""
    y_tr = np.array([1] * len(pos_tr_reps) + [0] * len(neg_tr_reps), dtype=np.int32)
    all_tr = pos_tr_reps + neg_tr_reps

    X_tr = np.vstack([h.mean(axis=0) for h in all_tr])
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    clf.fit(X_tr_s, y_tr)
    w = clf.coef_[0] / (scaler.scale_ + 1e-8)
    b = float(clf.intercept_[0] - np.dot(scaler.mean_, w))

    for _ in range(n_em_rounds):
        pooled = []
        for h in all_tr:
            res_scores = h @ w + b
            q_eff = min(q, len(res_scores))
            top_idx = np.argpartition(res_scores, len(res_scores) - q_eff)[-q_eff:]
            pooled.append(h[top_idx].mean(axis=0))
        X_tr = np.vstack(pooled)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
        clf.fit(X_tr_s, y_tr)
        w = clf.coef_[0] / (scaler.scale_ + 1e-8)
        b = float(clf.intercept_[0] - np.dot(scaler.mean_, w))
    return w.astype(np.float64), float(b)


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


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + f".tmp.{os.getpid()}"
    Path(tmp).write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)



def load_plm(model_name: str, device: str):
    """Load an ESM-family masked LM or a T5-encoder protein LM (e.g. ProtT5-XL-UniRef50)."""
    cfg = AutoConfig.from_pretrained(model_name)
    if getattr(cfg, "model_type", "") == "t5":
        tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
        # Load in float32 on GPU/CPU to avoid fp16 activation overflow while preserving exact weights
        model = T5EncoderModel.from_pretrained(model_name, dtype=torch.float32).to(device)
        model.eval()
        n_layers = int(getattr(model.config, "num_layers", model.config.num_hidden_layers))
        return model, tokenizer, "t5", n_layers
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    return model, tokenizer, "esm", n_layers


@torch.no_grad()
def extract_plm_features(model, tokenizer, model_kind: str, records, layers, device, max_len=384, batch_size=16):
    """Extract per-residue hidden states for ESM or T5-encoder PLMs.
    ESM uses BOS at index 0 -> slice [1 : 1 + L].
    ProtT5 uses space-separated amino acids with [UZOB]->X and no BOS -> slice [0 : L]."""
    if model_kind != "t5":
        return mb.extract_esm_features(model, tokenizer, records, layers, device,
                                       max_len=max_len, batch_size=batch_size)
    results = []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        raw_seqs = [r["sequence"][:max_len] for r in batch]
        proc_seqs = [" ".join(list(re.sub(r"[UZOB]", "X", s))) for s in raw_seqs]
        enc = tokenizer(proc_seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True)
        for b_idx, seq in enumerate(raw_seqs):
            L = len(seq)
            layer_reps = {}
            for l in layers:
                rep = out.hidden_states[l][b_idx, :L].float().cpu().numpy()
                if rep.shape[0] != L:
                    raise RuntimeError(f"ProtT5 token alignment mismatch: expected {L}, got {rep.shape[0]}")
                layer_reps[l] = rep
            results.append({"layer_reps": layer_reps, "length": L})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--natural_pool", default="data/bioaudit_natural_hard_negatives_10k.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--audit_layers", default="", help="Optional comma-separated layer indices; default {L//2, 3L//4, L}")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=20)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=32)
    ap.add_argument("--lambda_orth", type=float, default=0.5)
    ap.add_argument("--use_dictionary_train_split", action="store_true", help="Train CAS/Vanilla SAE dictionaries on ds[dictionary_train_families] + neg_tr (clan-disjoint from eval families)")
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--stream_chunk", type=int, default=1000)
    ap.add_argument("--encode_chunk_rows", type=int, default=200_000)
    ap.add_argument("--pilot_n_fam", type=int, default=0, help="If >0, restrict to first N families (pilot)")
    ap.add_argument("--pilot_n_neg", type=int, default=0, help="If >0, restrict test negatives to first N (pilot)")
    ap.add_argument("--pilot_n_cal", type=int, default=0, help="If >0, restrict cal negatives to first N (pilot)")
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mb.set_seed(args.seed)
    print(f"[NaturalLowFPR] seed={args.seed} model={args.model} device={device} pyhmmer={HAS_PYHMMER}", flush=True)

    ds = json.loads(Path(args.data).read_text())
    npool = json.loads(Path(args.natural_pool).read_text())

    fams = list(ds["families"].keys())
    if args.pilot_n_fam > 0:
        fams = fams[: args.pilot_n_fam]

    neg_tr = ds["negatives"]["train"]
    test_key = npool.get("test_pool_key", "natural_test_10000")
    cal_key = npool.get("cal_pool_key", "natural_calibration_2000")
    test_neg = npool[test_key]
    cal_neg = npool[cal_key]
    if args.pilot_n_neg > 0:
        test_neg = test_neg[: args.pilot_n_neg]
    if args.pilot_n_cal > 0:
        cal_neg = cal_neg[: args.pilot_n_cal]

    print(f"[NaturalLowFPR] fams={len(fams)}, train_neg={len(neg_tr)}, cal_neg={len(cal_neg)}, test_neg={len(test_neg)}", flush=True)

    model, tokenizer, model_kind, n_layers = load_plm(args.model, device)
    if args.audit_layers.strip():
        audit_layers = [int(x.strip()) for x in args.audit_layers.split(",") if x.strip()]
    else:
        audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    print(f"[NaturalLowFPR] model_kind={model_kind} n_layers={n_layers} audit_layers={audit_layers}", flush=True)

    # 1. Extract ESM-2 features for training + benchmark test positives (compact)
    t_ex = time.time()
    neg_tr_feats = extract_plm_features(model, tokenizer, model_kind, neg_tr, audit_layers, device, max_len=args.max_len, batch_size=args.batch_size)
    fam_feats = {}
    for f in fams:
        fam_feats[f] = {
            "train": extract_plm_features(model, tokenizer, model_kind, ds["families"][f]["train"], audit_layers, device, max_len=args.max_len, batch_size=args.batch_size),
            "test": extract_plm_features(model, tokenizer, model_kind, ds["families"][f]["test_remote"], audit_layers, device, max_len=args.max_len, batch_size=args.batch_size),
        }
    print(f"[NaturalLowFPR] extracted train/test-pos features in {time.time() - t_ex:.1f}s", flush=True)

    # 2. Train nuisance subspaces + CAS-SAE + Vanilla SAE once per audit layer
    t_sae = time.time()
    all_train = {l: [x["layer_reps"][l] for x in neg_tr_feats] for l in audit_layers}
    dict_train_mode = "eval_families_train"
    if args.use_dictionary_train_split and "dictionary_train_families" in ds:
        dict_fams = list(ds["dictionary_train_families"].keys())
        if args.pilot_n_fam > 0:
            dict_fams = dict_fams[: args.pilot_n_fam]
        dict_train_mode = f"clan_disjoint_split({len(dict_fams)})"
        print(f"[NaturalLowFPR] extracting dictionary_train_families ({len(dict_fams)} families)...", flush=True)
        for df in dict_fams:
            df_feats = extract_plm_features(
                model, tokenizer, model_kind, ds["dictionary_train_families"][df]["train"],
                audit_layers, device, max_len=args.max_len, batch_size=args.batch_size,
            )
            for l in audit_layers:
                all_train[l].extend([x["layer_reps"][l] for x in df_feats])
            del df_feats
    else:
        for f in fams:
            for l in audit_layers:
                all_train[l].extend([x["layer_reps"][l] for x in fam_feats[f]["train"]])

    nuis, cas, van = {}, {}, {}
    for l in audit_layers:
        U = mb.estimate_nuisance_subspace([x["layer_reps"][l] for x in neg_tr_feats], d_nuis=args.d_nuis)
        nuis[l] = U
        cas[l] = mb.train_sae(all_train[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
                              epochs=args.sae_epochs, lambda_orth=args.lambda_orth, device=device)
        van[l] = mb.train_sae(all_train[l], None, d_sae_mult=args.sae_mult, k=args.sae_k,
                              epochs=args.sae_epochs, lambda_orth=0.0, device=device)
    del all_train
    print(f"[NaturalLowFPR] trained SAEs for {audit_layers} in {time.time() - t_sae:.1f}s", flush=True)

    # 3. Fit all 15 families' per-layer detectors ONCE & score train_neg (260) and test_pos
    t_fit = time.time()
    TQ, TM = args.top_q, args.top_m
    n_fams = len(fams)
    n_tr_neg = len(neg_tr)
    n_cal = len(cal_neg)
    n_te_neg = len(test_neg)

    # Per-layer fitted parameters: detectors[l][fi]
    detectors = {l: [None] * n_fams for l in audit_layers}

    # Score arrays (pool-independent raw scores averaged over audit_layers)
    scores_tr_neg = {m: np.zeros((n_fams, n_tr_neg), dtype=np.float64) for m in METHODS}
    scores_cal_neg = {m: np.zeros((n_fams, n_cal), dtype=np.float64) for m in METHODS}
    scores_te_neg = {m: np.zeros((n_fams, n_te_neg), dtype=np.float64) for m in METHODS}
    scores_te_pos = {m: {} for m in METHODS}

    for l in audit_layers:
        U = nuis[l]
        nr_tr = [x["layer_reps"][l] for x in neg_tr_feats]
        no_tr = [mb.project_orth_np(h, U) for h in nr_tr]
        nc_tr = enc_many_chunked(cas[l], nr_tr, device, args.encode_chunk_rows)
        nv_tr = enc_many_chunked(van[l], nr_tr, device, args.encode_chunk_rows)
        N_cas_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in nc_tr])
        N_van_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in nv_tr])
        nr_tr_mean = np.vstack([h.mean(axis=0) for h in nr_tr])

        for fi, f in enumerate(fams):
            ptr = fam_feats[f]["train"]
            pte = fam_feats[f]["test"]
            y_tr = np.array([1] * len(ptr) + [0] * n_tr_neg, dtype=np.int32)

            pr_tr = [x["layer_reps"][l] for x in ptr]
            pr_te = [x["layer_reps"][l] for x in pte]
            po_tr = [mb.project_orth_np(h, U) for h in pr_tr]
            po_te = [mb.project_orth_np(h, U) for h in pr_te]

            zc_tr = enc_many_chunked(cas[l], pr_tr, device, args.encode_chunk_rows)
            zc_te = enc_many_chunked(cas[l], pr_te, device, args.encode_chunk_rows)
            zv_tr = enc_many_chunked(van[l], pr_tr, device, args.encode_chunk_rows)
            zv_te = enc_many_chunked(van[l], pr_te, device, args.encode_chunk_rows)

            P_cas_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in zc_tr])
            P_cas_te = np.vstack([mb.topq_pool(z, q=TQ) for z in zc_te])
            P_van_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in zv_tr])
            P_van_te = np.vstack([mb.topq_pool(z, q=TQ) for z in zv_te])

            # CAS-SAE contrastive
            contrast = (P_cas_tr.mean(0) - N_cas_tr.mean(0)) / (N_cas_tr.std(0) + 0.05)
            ta = np.argsort(contrast)[::-1][:TM]
            wa = np.clip(contrast[ta], 0.0, None)
            wa /= (wa.sum() + 1e-8)
            s_n = N_cas_tr[:, ta] @ wa
            s_n_mean, s_n_std = float(s_n.mean()), float(s_n.std())

            # MIL probes
            w_proj, b_proj = fit_topq_mil_probe(po_tr, no_tr, q=TQ)
            w_raw, b_raw = fit_topq_mil_probe(pr_tr, nr_tr, q=TQ)

            # Vanilla SAE LR
            Xv_tr = np.vstack([P_van_tr, N_van_tr])
            van_scaler, van_clf = fit_lr_layer(Xv_tr, y_tr)

            # ESM k-NN
            pr_tr_mean = np.vstack([h.mean(axis=0) for h in pr_tr])
            pr_te_mean = np.vstack([h.mean(axis=0) for h in pr_te])

            detectors[l][fi] = {
                "ta": ta, "wa": wa, "s_n_mean": s_n_mean, "s_n_std": s_n_std,
                "w_proj": w_proj, "b_proj": b_proj,
                "w_raw": w_raw, "b_raw": b_raw,
                "van_scaler": van_scaler, "van_clf": van_clf,
                "pr_tr_mean": pr_tr_mean,
            }

            # Accumulate train_neg (260) scores
            scores_tr_neg["CAS_SAE_Contrastive"][fi] += ((N_cas_tr[:, ta] @ wa) - s_n_mean) / (s_n_std + 1e-6)
            scores_tr_neg["Proj_Topq_MIL_Probe"][fi] += score_topq_mil_probe(no_tr, w_proj, b_proj, q=TQ)
            scores_tr_neg["Raw_Topq_MIL_Probe"][fi] += score_topq_mil_probe(nr_tr, w_raw, b_raw, q=TQ)
            scores_tr_neg["Vanilla_SAE_Topq"][fi] += van_clf.decision_function(van_scaler.transform(N_van_tr))
            scores_tr_neg["ESM_kNN_Raw"][fi] += mb.esm_knn_scores(pr_tr_mean, nr_tr_mean, k=5)

            # Accumulate test_pos scores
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

    print(f"[NaturalLowFPR] fitted 15-family detectors in {time.time() - t_fit:.1f}s", flush=True)

    # 4. Stream cal_neg (2,000) and test_neg (10,000) in chunks of args.stream_chunk
    def stream_score_pool(recs, out_dict, label):
        ts = time.time()
        n_tot = len(recs)
        for s0 in range(0, n_tot, args.stream_chunk):
            s1 = min(n_tot, s0 + args.stream_chunk)
            chunk_recs = recs[s0:s1]
            c_feats = extract_plm_features(model, tokenizer, model_kind, chunk_recs, audit_layers, device,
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
                del nr, no, zc, zv, Z_cas, Z_van, nr_mean
            del c_feats
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"[NaturalLowFPR] {label}: {s1}/{n_tot} ({time.time() - ts:.1f}s)", flush=True)

    stream_score_pool(cal_neg, scores_cal_neg, "cal_neg")
    stream_score_pool(test_neg, scores_te_neg, "test_neg")

    # Average neural methods across audit_layers
    n_al = float(len(audit_layers))
    for m in METHODS:
        if m == "Profile_HMM_pyhmmer":
            continue
        scores_tr_neg[m] /= n_al
        scores_cal_neg[m] /= n_al
        scores_te_neg[m] /= n_al
        for f in fams:
            scores_te_pos[m][f] /= n_al

    # 5. Profile HMM (pyhmmer)
    if HAS_PYHMMER:
        t_hmm = time.time()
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
        print(f"[NaturalLowFPR] Profile HMM scored in {time.time() - t_hmm:.1f}s", flush=True)

    # 6. Save compact .npz of raw scores + quick per-seed sanity JSON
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
        for fi, f in enumerate(fams):
            npz_payload[f"te_pos__{m}__{f}"] = scores_te_pos[m][f].astype(np.float32)
    np.savez_compressed(args.out_npz, **npz_payload)

    # Quick sanity check summary JSON
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    def sens_at_fpr_fn(y, s, t):
        fpr, tpr, _ = roc_curve(y, s)
        ok = fpr <= t + 1e-12
        return float(tpr[ok].max()) if np.any(ok) else 0.0

    quick = {}
    all_fin = True
    for m in METHODS:
        aucs, auprcs, s01, s001, s0001 = [], [], [], [], []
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
            s001.append(sens_at_fpr_fn(y, s, 0.001))
            s0001.append(sens_at_fpr_fn(y, s, 0.0001))
        quick[m] = {
            "macro_auroc": round(float(np.mean(aucs)), 4),
            "worst_fam_auroc": round(float(np.min(aucs)), 4),
            "macro_auprc": round(float(np.mean(auprcs)), 4),
            "macro_sens_1pct": round(float(np.mean(s01)), 4),
            "worst_fam_sens_1pct": round(float(np.min(s01)), 4),
            "macro_sens_0.1pct": round(float(np.mean(s001)), 4),
            "worst_fam_sens_0.1pct": round(float(np.min(s001)), 4),
            "macro_sens_0.01pct": round(float(np.mean(s0001)), 4),
            "worst_fam_sens_0.01pct": round(float(np.min(s0001)), 4),
        }
        print(f"  [{m}] AUROC={quick[m]['macro_auroc']} AUPRC={quick[m]['macro_auprc']} "
              f"S@1%={quick[m]['macro_sens_1pct']} S@0.1%={quick[m]['macro_sens_0.1pct']} "
              f"S@0.01%={quick[m]['macro_sens_0.01pct']} (worst@0.1%={quick[m]['worst_fam_sens_0.1pct']})", flush=True)

    summary = {
        "seed": args.seed,
        "model": args.model,
        "audit_layers": audit_layers,
        "dictionary_train_mode": dict_train_mode,
        "lambda_orth": args.lambda_orth,
        "n_families": n_fams,
        "n_train_neg": n_tr_neg,
        "n_cal_neg": n_cal,
        "n_test_neg": n_te_neg,
        "all_finite": all_fin,
        "elapsed_sec": round(time.time() - t0, 1),
        "out_npz": args.out_npz,
        "quick_natural_pool_summary": quick,
    }
    save_json(summary, args.out_json)
    print(f"[NaturalLowFPR] DONE seed={args.seed} in {summary['elapsed_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
