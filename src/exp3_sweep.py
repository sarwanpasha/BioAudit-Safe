#!/usr/bin/env python3
import argparse, json, math, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pilot import (
    set_seed, extract_esm_features, estimate_nuisance_subspace,
    train_sae, sae_encode_protein, topq_pool, zscore,
)

ap = argparse.ArgumentParser(description="Run Exp 3 active-site attribution sweep.")
ap.add_argument("--data", default="data/bioaudit_uniprot_twilight.json")
ap.add_argument("--model", default="facebook/esm2_t6_8M_UR50D")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

set_seed(args.seed)
data = json.loads(Path(args.data).read_text())
device = "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model).to(device).eval()
audit_layers = [3, 4, 6]
last_layer = 6

neg_tr = data["negatives"]["train"]
neg_te = data["negatives"]["test"]
all_recs = list(neg_tr) + list(neg_te)
for f in data["families"].values():
    all_recs += f["train"] + f["test_remote"]
uniq = {r["accession"]: r for r in all_recs}
feats = extract_esm_features(model, tok, list(uniq.values()), audit_layers, device)
fmap = {r["accession"]: feat for r, feat in zip(uniq.values(), feats)}
neg_tr_feats = [fmap[r["accession"]] for r in neg_tr]

nuis, saes = {}, {}
for l in audit_layers:
    nuis[l] = estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=8)
    saes[l] = train_sae([f["layer_reps"][l] for f in neg_tr_feats], nuis[l], d_sae_mult=4, k=16, epochs=12, device=device)

def orth(h, U):
    return h - (h @ U) @ U.T

fam = {}
for fname, fobj in data["families"].items():
    pos_tr = [fmap[r["accession"]] for r in fobj["train"]]
    y = np.array([1] * len(pos_tr) + [0] * len(neg_tr_feats))
    info = {"w_lr": {}, "contrast": {}, "w_lin": None}
    X_lin = np.stack([f["layer_reps"][last_layer].mean(0) for f in pos_tr + neg_tr_feats])
    info["w_lin"] = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced").fit(X_lin, y).coef_[0]
    for l in audit_layers:
        P = np.vstack([topq_pool(sae_encode_protein(saes[l], f["layer_reps"][l], device), q=8) for f in pos_tr])
        N = np.vstack([topq_pool(sae_encode_protein(saes[l], f["layer_reps"][l], device), q=8) for f in neg_tr_feats])
        Z = np.vstack([P, N])
        info["w_lr"][l] = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced").fit(Z, y).coef_[0]
        info["contrast"][l] = (P.mean(0) - N.mean(0)) / (N.std(0) + 0.05)
    fam[fname] = info

def score_protein(feat, info, kind):
    L = feat["length"]
    if kind == "repnorm":
        return np.linalg.norm(feat["layer_reps"][last_layer], axis=1)
    if kind == "lin":
        return feat["layer_reps"][last_layer] @ info["w_lin"]
    signed_lr = np.zeros(L)
    signed_ct = np.zeros(L)
    orth_multi = np.zeros(L)
    for l in audit_layers:
        z = sae_encode_protein(saes[l], feat["layer_reps"][l], device)
        signed_lr += zscore(z @ info["w_lr"][l])
        signed_ct += zscore(z @ info["contrast"][l])
        ho = orth(feat["layer_reps"][l], nuis[l])
        orth_multi += zscore(np.linalg.norm(ho, axis=1))
    signed_lr /= len(audit_layers)
    signed_ct /= len(audit_layers)
    orth_multi /= len(audit_layers)
    ho_last = orth(feat["layer_reps"][last_layer], nuis[last_layer])
    orth_last = np.linalg.norm(ho_last, axis=1)
    raw_last = np.linalg.norm(feat["layer_reps"][last_layer], axis=1)
    table = {
        "signed_lr": signed_lr,
        "signed_ct": signed_ct,
        "orth_multi": orth_multi,
        "orth_last": orth_last,
        "lr55_last45": 0.55 * zscore(signed_lr) + 0.45 * zscore(orth_last),
        "lr50_multi50": 0.50 * zscore(signed_lr) + 0.50 * zscore(orth_multi),
        "lr35_multi65": 0.35 * zscore(signed_lr) + 0.65 * zscore(orth_multi),
        "lr25_multi75": 0.25 * zscore(signed_lr) + 0.75 * zscore(orth_multi),
        "ct50_multi50": 0.50 * zscore(signed_ct) + 0.50 * zscore(orth_multi),
        "ct35_multi65": 0.35 * zscore(signed_ct) + 0.65 * zscore(orth_multi),
        "lr40_raw60": 0.40 * zscore(signed_lr) + 0.60 * zscore(raw_last),
        "multi_plus_raw": 0.50 * zscore(orth_multi) + 0.50 * zscore(raw_last),
        "ct_plus_raw": 0.35 * zscore(signed_ct) + 0.65 * zscore(raw_last),
    }
    return table[kind]

kinds = ["repnorm", "lin", "signed_lr", "signed_ct", "orth_multi", "orth_last",
         "lr55_last45", "lr50_multi50", "lr35_multi65", "lr25_multi75",
         "ct50_multi50", "ct35_multi65", "lr40_raw60", "multi_plus_raw", "ct_plus_raw"]

for kind in kinds:
    aurocs, enrichs, per = [], [], []
    for fname, fobj in data["families"].items():
        ra, ea = [], []
        for rec in fobj["test_remote"]:
            feat = fmap[rec["accession"]]
            L = feat["length"]
            sites = [s for s in rec["functional_sites"] if s < L]
            if len(sites) == 0 or len(sites) >= L - 1:
                continue
            y = np.zeros(L, dtype=np.int32)
            y[sites] = 1
            arr = score_protein(feat, fam[fname], kind)
            ra.append(float(roc_auc_score(y, arr)))
            k10 = max(1, int(math.ceil(0.10 * L)))
            top = np.argsort(arr)[::-1][:k10]
            ea.append(float(y[top].mean() / (len(sites) / L)))
        aurocs.append(float(np.mean(ra)))
        enrichs.append(float(np.mean(ea)))
        per.append(round(float(np.mean(ra)), 3))
    print(f"{kind:16s} AUROC={np.mean(aurocs):.4f} Top10={np.mean(enrichs):.2f}x per={per}", flush=True)
