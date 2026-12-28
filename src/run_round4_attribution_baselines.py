"""BioAudit-Safe Round-4: extended residue-attribution baselines (Exp 3 protocol).

Compares CAS-SAE Full zero-residue-label active-site attribution against the broader attribution field on
the same 15-family remote-homolog benchmark, the same ground truth (UniProt functional_sites =
Active site / Binding site / Site residues), and the same per-protein metrics as
src/run_round3_v2_multiseed.py (residue AUROC, residue AUPRC, Top-10% enrichment, precision@10 residues,
precision@10%), with the same protein-clustered bootstrap (annotated proteins resampled within family,
macro = unweighted mean over families).

Reference methods (recomputed with the identical Round-3 code path):
  CAS_SAE_Full, HMM_Conservation.
Extended baselines (no residue labels used by any method):
  Gradient_Saliency_GxI   : gradient x input of the CAS-SAE contrastive family-detection score w.r.t. the
                            residue representations at each audit layer (layer 16: input of block 16 ...),
                            per-layer z-scored over residues and averaged over audit layers.
  Gradient_Saliency_Norm  : L2 norm of the same gradient (unsigned sensitivity), same aggregation.
  Occlusion_Masking       : drop in the CAS-SAE contrastive family-detection score when residue i is
                            replaced by <mask> (score(original) - score(masked i)); layers averaged after
                            per-layer z-scoring of the sequence-level scores.
  Attention_Rollout       : attention rollout (Abnar & Zuidema 2020; 0.5 A + 0.5 I, row-normalised) through
                            all 33 layers; mean over residue query rows of the rolled-out attention to key i.
  Attention_MeanReceived  : attention received by residue i, averaged over heads, residue queries and layers.
  MaskedLM_PLL            : log p(x_i | x_-i) with residue i masked (pseudo-log-likelihood; higher = more
                            constrained by context). MaskedLM_Surprisal = -PLL is also scored.
  InterPLM_Contrastive    : InterPLM pretrained ReLU SAEs for ESM-2 650M (HF Elana/InterPLM-esm2-650m,
                            layers 18/24/33, ae_normalized), family atoms selected by the same train-only
                            top-q contrastive rule as CAS-SAE (top_m atoms, positive contrast weights),
                            residue score = z-scored weighted atom activation, averaged over the 3 layers.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb  # noqa: E402
import run_round3_v2_multiseed as r3  # noqa: E402  (HMM construction / conservation, identical protocol)

EXP3_METRICS = ["auroc", "auprc", "top10_enrich", "prec_at_10", "prec_at_10pct"]
INTERPLM_LAYERS = [18, 24, 33]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--annotations", default="data/uniprot_features_test_remote.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=20)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=32)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--max_families", type=int, default=0)
    ap.add_argument("--max_test_per_family", type=int, default=0, help="smoke tests only")
    ap.add_argument("--max_train_per_family", type=int, default=0, help="smoke tests only")
    ap.add_argument("--occ_batch", type=int, default=16)
    ap.add_argument("--interplm_dir", default="models_interplm")
    ap.add_argument("--reference_json", default="results/vista_round3_v2_multiseed_650M.json")
    ap.add_argument("--out", default="results/vista_round4_attribution_baselines_650M.json")
    return ap.parse_args()


def ci(arr):
    lo, hi = np.nanpercentile(arr, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def protein_metrics(y_res, a):
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    L = len(y_res)
    k10 = max(1, int(math.ceil(0.10 * L)))
    k_p10 = min(10, L)
    base_rate = y_res.sum() / L
    order = np.argsort(-a, kind="mergesort")
    return {
        "auroc": float(roc_auc_score(y_res, a)),
        "auprc": float(average_precision_score(y_res, a)),
        "top10_enrich": float(y_res[order[:k10]].mean() / base_rate),
        "prec_at_10pct": float(y_res[order[:k10]].mean()),
        "prec_at_10": float(y_res[order[:k_p10]].mean()),
    }


# ---------------------------------------------------------------------------
# ESM forward helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def forward_reps(model, ids, attn_mask, layers, lengths):
    out = model(input_ids=ids, attention_mask=attn_mask, output_hidden_states=True)
    reps = {l: [] for l in layers}
    for b, L in enumerate(lengths):
        for l in layers:
            reps[l].append(out.hidden_states[l][b, 1:1 + L].float())
    return reps, out.logits


def tokenize(tokenizer, seqs, device, max_len):
    enc = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


class InterPLMReLU(torch.nn.Module):
    """InterPLM ReLUSAE: f = ReLU(W_enc (x - b) + b_enc). ae_normalized weights already carry the
    Swiss-Prot max-activation normalisation."""

    def __init__(self, path, device):
        super().__init__()
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.bias = torch.nn.Parameter(sd["bias"].clone())
        self.enc_w = torch.nn.Parameter(sd["encoder.weight"].clone())
        self.enc_b = torch.nn.Parameter(sd["encoder.bias"].clone())
        self.to(device).eval()

    @torch.no_grad()
    def encode(self, x):
        return torch.relu((x - self.bias) @ self.enc_w.T + self.enc_b)


def sae_encode_t(sae, h):
    return sae.encode(h)


def topq_pool_t(Z, q):
    q_eff = min(q, Z.shape[0])
    return torch.topk(Z, q_eff, dim=0).values.mean(0)


def main():
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[R4-Attr] model={args.model} device={device} seeds={seeds}", flush=True)
    if not r3.HAS_PYHMMER:
        raise SystemExit("pyhmmer required for HMM_Conservation")

    dataset = json.loads(Path(args.data).read_text())
    fam_names = list(dataset["families"].keys())
    if args.max_families > 0:
        fam_names = fam_names[: args.max_families]
    for fname in fam_names:
        fd = dataset["families"][fname]
        if args.max_train_per_family > 0:
            fd["train"] = fd["train"][: args.max_train_per_family]
        if args.max_test_per_family > 0:
            fd["test_remote"] = fd["test_remote"][: args.max_test_per_family]

    tokenizer = mb.AutoTokenizer.from_pretrained(args.model)
    model = mb.AutoModelForMaskedLM.from_pretrained(args.model, attn_implementation="eager").to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    mask_id = tokenizer.mask_token_id
    d_model = model.config.hidden_size
    print(f"[R4-Attr] {n_layers} layers -> auditing {audit_layers}; d={d_model}", flush=True)

    # ---------------- InterPLM ----------------
    interplm = {}
    interplm_status = {"requested_layers": INTERPLM_LAYERS, "dir": args.interplm_dir}
    try:
        if d_model != 1280:
            raise RuntimeError(f"InterPLM ESM-2 650M SAEs expect d=1280, model has d={d_model}")
        for l in INTERPLM_LAYERS:
            p = Path(args.interplm_dir) / f"layer_{l}_ae_normalized.pt"
            interplm[l] = InterPLMReLU(p, device)
        interplm_status["runnable"] = True
        interplm_status["weights"] = "Elana/InterPLM-esm2-650m layer_{18,24,33}/ae_normalized.pt (ReLU SAE, 10240 features)"
    except Exception as e:  # pragma: no cover
        interplm = {}
        interplm_status["runnable"] = False
        interplm_status["error"] = repr(e)
    print(f"[R4-Attr] InterPLM status: {interplm_status}", flush=True)
    iplm_layers = sorted(interplm.keys())
    need_layers = sorted(set(audit_layers) | set(iplm_layers))

    # ---------------- One-time extraction of residue reps ----------------
    te0 = time.time()
    neg_tr_recs = dataset["negatives"]["train"]
    ex = lambda recs: mb.extract_esm_features(model, tokenizer, recs, need_layers, device, max_len=args.max_len)
    neg_tr_feats = ex(neg_tr_recs)
    fam_feats = {f: {"train": ex(dataset["families"][f]["train"]), "test": ex(dataset["families"][f]["test_remote"])}
                 for f in fam_names}
    print(f"[R4-Attr] residue reps extracted in {time.time() - te0:.1f}s", flush=True)

    # ---------------- HMM conservation (seed independent) ----------------
    hmm_cons = {}
    for fname in fam_names:
        hmm, alpha, bg = r3.build_family_hmm(dataset["families"][fname]["train"], fname)
        te_seqs = [f["sequence"][: args.max_len] for f in dataset["families"][fname]["test_remote"]]
        hmm_cons[fname], _ = r3.hmm_conservation_profiles(hmm, alpha, bg, te_seqs)

    # ---------------- Annotated test proteins ----------------
    ann = {}
    ann_path = Path(args.annotations)
    if ann_path.exists():
        ann = json.loads(ann_path.read_text())
    annotated = {}  # fname -> list of (idx_p, rec, feat, y_res)
    ann_check = {"in_annotation_file": 0, "agree": 0, "disagree": 0}
    for fname in fam_names:
        lst = []
        for idx_p, (rec, feat) in enumerate(zip(dataset["families"][fname]["test_remote"], fam_feats[fname]["test"])):
            L = feat["length"]
            sites = [s for s in rec.get("functional_sites", []) if 0 <= s < L]
            if len(sites) == 0 or len(sites) >= L - 1:
                continue
            y_res = np.zeros(L, dtype=np.int32)
            y_res[sites] = 1
            if rec.get("accession") in ann:
                ann_check["in_annotation_file"] += 1
                s2 = set()
                for x in ann[rec["accession"]].get("features", []):
                    if x.get("type") in ("Active site", "Binding site", "Site"):
                        for p in range(int(x["start"]), int(x["end"]) + 1):
                            if 0 <= p - 1 < L:
                                s2.add(p - 1)
                if s2 == set(sites):
                    ann_check["agree"] += 1
                else:
                    ann_check["disagree"] += 1
            lst.append((idx_p, rec, feat, y_res))
        annotated[fname] = lst
    n_annot = sum(len(v) for v in annotated.values())
    print(f"[R4-Attr] annotated test proteins: {n_annot}; annotation-file cross-check {ann_check}", flush=True)

    # ---------------- Seed-independent baselines: attention + masked-LM PLL ----------------
    ti0 = time.time()
    indep = {}  # (fname, idx_p) -> dict method -> array
    for fname in fam_names:
        for idx_p, rec, feat, y_res in annotated[fname]:
            L = feat["length"]
            seq = rec["sequence"][:L]
            ids, am = tokenize(tokenizer, [seq], device, args.max_len)
            with torch.no_grad():
                out = model(input_ids=ids, attention_mask=am, output_attentions=True)
            T = ids.shape[1]
            roll = torch.eye(T, device=device)
            recv = torch.zeros(L, device=device)
            for A in out.attentions:
                A = A[0].float().mean(0)  # [T, T] head-averaged
                recv += A[1:1 + L, 1:1 + L].mean(0)
                Ah = 0.5 * A + 0.5 * torch.eye(T, device=device)
                Ah = Ah / Ah.sum(-1, keepdim=True)
                roll = Ah @ roll
            rollout = roll[1:1 + L, 1:1 + L].mean(0)
            recv = recv / len(out.attentions)
            # masked-LM PLL: mask each residue in turn
            pll = np.zeros(L, dtype=np.float64)
            true_ids = ids[0, 1:1 + L]
            for s in range(0, L, args.occ_batch):
                e = min(L, s + args.occ_batch)
                bid = ids.repeat(e - s, 1)
                for j, pos in enumerate(range(s, e)):
                    bid[j, pos + 1] = mask_id
                with torch.no_grad():
                    lg = model(input_ids=bid, attention_mask=am.repeat(e - s, 1)).logits.float()
                lp = torch.log_softmax(lg, dim=-1)
                for j, pos in enumerate(range(s, e)):
                    pll[pos] = float(lp[j, pos + 1, true_ids[pos]])
            indep[(fname, idx_p)] = {
                "Attention_Rollout": rollout.cpu().numpy().astype(np.float64),
                "Attention_MeanReceived": recv.cpu().numpy().astype(np.float64),
                "MaskedLM_PLL": pll,
                "MaskedLM_Surprisal": -pll,
            }
        print(f"[R4-Attr] attention + PLL done for {fname} ({time.time() - ti0:.1f}s)", flush=True)

    # InterPLM codes for train (family positives, negatives) and annotated test proteins
    iplm_codes = {}
    if interplm:
        with torch.no_grad():
            for l in iplm_layers:
                iplm_codes[l] = {
                    "neg_tr": [interplm[l].encode(torch.from_numpy(f["layer_reps"][l]).to(device)).cpu().numpy() for f in neg_tr_feats],
                }
                for fname in fam_names:
                    iplm_codes[l][(fname, "train")] = [interplm[l].encode(torch.from_numpy(f["layer_reps"][l]).to(device)).cpu().numpy()
                                                      for f in fam_feats[fname]["train"]]
                    iplm_codes[l][(fname, "test")] = {idx_p: interplm[l].encode(torch.from_numpy(feat["layer_reps"][l]).to(device)).cpu().numpy()
                                                     for idx_p, _, feat, _ in annotated[fname]}

    ref_methods = ["CAS_SAE_Full", "HMM_Conservation"]
    ext_methods = ["Gradient_Saliency_GxI", "Gradient_Saliency_Norm", "Occlusion_Masking",
                   "Attention_Rollout", "Attention_MeanReceived", "MaskedLM_PLL", "MaskedLM_Surprisal"]
    if interplm:
        ext_methods.append("InterPLM_Contrastive")
    all_methods = ref_methods + ext_methods

    per_seed = {}
    timing = {}
    for seed in seeds:
        ts = time.time()
        mb.set_seed(seed)
        print(f"\n[R4-Attr] ===== seed {seed} =====", flush=True)
        # ---- CAS-SAE training identical to Round-3 multiseed ----
        all_train_reps = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
        for fname in fam_names:
            for l in audit_layers:
                all_train_reps[l].extend([f["layer_reps"][l] for f in fam_feats[fname]["train"]])
        nuis, cas_saes = {}, {}
        for l in audit_layers:
            U = mb.estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
            nuis[l] = U
            cas_saes[l] = mb.train_sae(all_train_reps[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
                                       epochs=args.sae_epochs, lambda_orth=0.5, device=device)
        print(f"[R4-Attr] seed {seed}: SAEs trained ({time.time() - ts:.1f}s)", flush=True)
        enc = lambda sae, h: mb.sae_encode_protein(sae, h, device)
        neg_tr_cas = {l: [enc(cas_saes[l], f["layer_reps"][l]) for f in neg_tr_feats] for l in audit_layers}

        prot = {f: {m: {k: [] for k in EXP3_METRICS} for m in all_methods} for f in fam_names}
        for fname in fam_names:
            tf = time.time()
            fd = dataset["families"][fname]
            pos_tr_feats = fam_feats[fname]["train"]
            y_tr = np.array([1] * len(fd["train"]) + [0] * len(neg_tr_recs), dtype=np.int32)

            # per-layer CAS contrastive detector (sequence level) and CAS-SAE Full LR weights
            det = {}
            w_cas_tq = {}
            for l in audit_layers:
                pos_tr_raw = [f["layer_reps"][l] for f in pos_tr_feats]
                neg_tr_raw = [f["layer_reps"][l] for f in neg_tr_feats]
                pos_tr_z = [enc(cas_saes[l], h) for h in pos_tr_raw]
                P_tr = np.vstack([mb.topq_pool(z, q=args.top_q) for z in pos_tr_z])
                N_tr = np.vstack([mb.topq_pool(z, q=args.top_q) for z in neg_tr_cas[l]])
                contrast = (P_tr.mean(0) - N_tr.mean(0)) / (N_tr.std(0) + 0.05)
                top_atoms = np.argsort(contrast)[::-1][: args.top_m]
                w_atoms = np.clip(contrast[top_atoms], 0.0, None)
                w_atoms /= (w_atoms.sum() + 1e-8)
                s_n = N_tr[:, top_atoms] @ w_atoms
                det[l] = dict(top_atoms=torch.as_tensor(np.ascontiguousarray(top_atoms), device=device),
                              w_atoms=torch.as_tensor(w_atoms.astype(np.float32), device=device),
                              mu=float(s_n.mean()), sd=float(s_n.std()))
                pos_tr_orth = [mb.project_orth_np(h, nuis[l]) for h in pos_tr_raw]
                neg_tr_orth = [mb.project_orth_np(h, nuis[l]) for h in neg_tr_raw]
                X_tr_f = np.vstack([mb.topq_pool(z, q=args.top_q) for z in pos_tr_z + neg_tr_cas[l]])
                _, w_f = mb.fit_lr_layer_scores(X_tr_f, y_tr, {})
                w_cas_tq[l] = w_f

            # InterPLM contrastive atoms (train only)
            ip_atoms = {}
            if interplm:
                for l in iplm_layers:
                    P_tr = np.vstack([mb.topq_pool(z, q=args.top_q) for z in iplm_codes[l][(fname, "train")]])
                    N_tr = np.vstack([mb.topq_pool(z, q=args.top_q) for z in iplm_codes[l]["neg_tr"]])
                    contrast = (P_tr.mean(0) - N_tr.mean(0)) / (N_tr.std(0) + 0.05)
                    ta = np.argsort(contrast)[::-1][: args.top_m]
                    wa = np.clip(contrast[ta], 0.0, None)
                    wa /= (wa.sum() + 1e-8)
                    ip_atoms[l] = (ta, wa)

            def layer_score_t(l, h, grad=False):
                z = cas_saes[l].encode(h)
                pooled = topq_pool_t(z, args.top_q)
                s = (pooled[det[l]["top_atoms"]] * det[l]["w_atoms"]).sum()
                return (s - det[l]["mu"]) / (det[l]["sd"] + 1e-6)

            for idx_p, rec, feat, y_res in annotated[fname]:
                L = feat["length"]
                seq = rec["sequence"][:L]
                attrs = {}
                # ---- CAS-SAE Full (identical to Round-3) ----
                h_last = feat["layer_reps"][last_layer]
                orth_energy = np.linalg.norm(mb.project_orth_np(h_last, nuis[last_layer]), axis=1)
                cas_pure = np.mean([mb.zscore(enc(cas_saes[l], feat["layer_reps"][l]) @ w_cas_tq[l]) for l in audit_layers], axis=0)
                attrs["CAS_SAE_Full"] = 0.55 * mb.zscore(cas_pure) + 0.45 * mb.zscore(orth_energy)
                attrs["HMM_Conservation"] = hmm_cons[fname][idx_p][:L]

                # ---- Gradient saliency (gradient w.r.t. residue representations) ----
                gxi, gnm = [], []
                for l in audit_layers:
                    h = torch.from_numpy(feat["layer_reps"][l].astype(np.float32)).to(device).requires_grad_(True)
                    s = layer_score_t(l, h)
                    g, = torch.autograd.grad(s, h)
                    gxi.append(mb.zscore((g * h).sum(-1).detach().cpu().numpy().astype(np.float64)))
                    gnm.append(mb.zscore(g.norm(dim=-1).detach().cpu().numpy().astype(np.float64)))
                attrs["Gradient_Saliency_GxI"] = np.mean(gxi, axis=0)
                attrs["Gradient_Saliency_Norm"] = np.mean(gnm, axis=0)

                # ---- Occlusion / masking ----
                ids, am = tokenize(tokenizer, [seq], device, args.max_len)
                with torch.no_grad():
                    reps0, _ = forward_reps(model, ids, am, audit_layers, [L])
                    s0 = {l: float(layer_score_t(l, reps0[l][0])) for l in audit_layers}
                occ = {l: np.zeros(L) for l in audit_layers}
                for s_ in range(0, L, args.occ_batch):
                    e = min(L, s_ + args.occ_batch)
                    bid = ids.repeat(e - s_, 1)
                    for j, pos in enumerate(range(s_, e)):
                        bid[j, pos + 1] = mask_id
                    with torch.no_grad():
                        repsm, _ = forward_reps(model, bid, am.repeat(e - s_, 1), audit_layers, [L] * (e - s_))
                        for l in audit_layers:
                            for j, pos in enumerate(range(s_, e)):
                                occ[l][pos] = s0[l] - float(layer_score_t(l, repsm[l][j]))
                attrs["Occlusion_Masking"] = np.mean([mb.zscore(occ[l]) for l in audit_layers], axis=0)

                for m, a in indep[(fname, idx_p)].items():
                    attrs[m] = a
                if interplm:
                    attrs["InterPLM_Contrastive"] = np.mean(
                        [mb.zscore(iplm_codes[l][(fname, "test")][idx_p][:, ip_atoms[l][0]] @ ip_atoms[l][1])
                         for l in iplm_layers], axis=0)

                for m in all_methods:
                    pm = protein_metrics(y_res, attrs[m])
                    for k in EXP3_METRICS:
                        prot[fname][m][k].append(pm[k])
            print(f"[R4-Attr] seed {seed}: {fname} scored ({time.time() - tf:.1f}s)", flush=True)

        # ---------------- Protein-clustered bootstrap (same scheme as Round-3 Exp 3) ----------------
        tb = time.time()
        B = args.n_boot
        per_family = {}
        draws = {}
        for fi, fname in enumerate(fam_names):
            n_ann = len(prot[fname]["CAS_SAE_Full"]["auroc"])
            per_family[fname] = {"n_annotated_remote": n_ann, "methods": {}}
            draws[fname] = {}
            if n_ann == 0:
                continue
            rng = np.random.default_rng(seed * 1000 + fi + 777)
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
        macro = {}
        macro_draws = {}
        for m in all_methods:
            macro[m] = {}
            macro_draws[m] = {}
            for k in EXP3_METRICS:
                macro[m][k] = round(float(np.mean([per_family[f]["methods"][m][k] for f in valid])), 4)
                md = np.mean([draws[f][m][k] for f in valid], axis=0)
                macro_draws[m][k] = md
                macro[m][f"{k}_ci95"] = ci(md)
        paired = {}
        for base in [m for m in all_methods if m != "CAS_SAE_Full"]:
            paired[f"CAS_SAE_Full_minus_{base}"] = {}
            for k in ["auroc", "auprc", "top10_enrich", "prec_at_10", "prec_at_10pct"]:
                diff = macro_draws["CAS_SAE_Full"][k] - macro_draws[base][k]
                lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                paired[f"CAS_SAE_Full_minus_{base}"][k] = {
                    "diff": round(macro["CAS_SAE_Full"][k] - macro[base][k], 4),
                    "diff_ci95": [round(float(lo), 4), round(float(hi), 4)],
                    "ci_excludes_zero": bool(lo > 0 or hi < 0),
                }
        per_seed[str(seed)] = {"macro_exp3": macro, "paired_diff_exp3": paired, "per_family_exp3": per_family,
                               "elapsed_sec": round(time.time() - ts, 1)}
        print(f"[R4-Attr] seed {seed} MACRO EXP3 (bootstrap {time.time() - tb:.1f}s)")
        for m in all_methods:
            v = macro[m]
            print(f"  {m:26s} AUROC={v['auroc']:.4f} {v['auroc_ci95']} AUPRC={v['auprc']:.4f} {v['auprc_ci95']} "
                  f"Top10%={v['top10_enrich']:.2f}x P@10={v['prec_at_10']:.4f} P@10%={v['prec_at_10pct']:.4f}", flush=True)

    def agg(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
                "per_seed": [round(float(x), 4) for x in a]}

    sk = [str(s) for s in seeds]
    across = {m: {k: agg([per_seed[s]["macro_exp3"][m][k] for s in sk]) for k in EXP3_METRICS} for m in all_methods}
    across_paired = {key: {k: agg([per_seed[s]["paired_diff_exp3"][key][k]["diff"] for s in sk])
                           for k in per_seed[sk[0]]["paired_diff_exp3"][key]}
                     for key in per_seed[sk[0]]["paired_diff_exp3"]}

    ref_cmp = {}
    rp = Path(args.reference_json)
    if rp.exists():
        try:
            ref = json.loads(rp.read_text())
            for m in ref_methods:
                ref_cmp[m] = {k: {"round3_multiseed_mean": ref["across_seeds"]["macro_exp3"][m][k]["mean"],
                                  "round4_recomputed_mean": across[m][k]["mean"]} for k in EXP3_METRICS}
        except Exception as e:
            ref_cmp["error"] = repr(e)

    report = {
        "script": "run_round4_attribution_baselines.py",
        "data": args.data,
        "annotations": args.annotations,
        "annotation_crosscheck": ann_check,
        "model": args.model,
        "device": device,
        "seeds": seeds,
        "audit_layers": audit_layers,
        "config": {k: getattr(args, k) for k in ["d_nuis", "sae_mult", "sae_k", "sae_epochs", "top_q", "top_m", "n_boot", "max_len",
                                                  "max_families", "max_test_per_family", "max_train_per_family"]},
        "n_annotated_proteins": n_annot,
        "methods": all_methods,
        "interplm": interplm_status,
        "metric_definitions": {
            "auroc": "per-protein residue-level AUROC of the attribution score vs UniProt functional-site labels, averaged over annotated proteins",
            "auprc": "per-protein residue-level average precision, averaged over annotated proteins",
            "prec_at_10": "per-protein precision among the top-10 scored residues",
            "prec_at_10pct": "per-protein precision among the top ceil(10% of L) scored residues",
            "top10_enrich": "fraction of annotated residues among the top ceil(10% of L) scored residues divided by the protein's annotation base rate",
            "bootstrap": "protein-clustered: annotated proteins resampled with replacement within each family (1000 draws), macro = unweighted mean over families; identical scheme and RNG seeds to run_round3_v2_multiseed.py Exp 3",
        },
        "reference_comparison": ref_cmp,
        "across_seeds": {"macro_exp3": across, "paired_diff_exp3": across_paired},
        "per_seed": per_seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\n=== ACROSS-SEED SUMMARY (Exp 3 attribution) ===")
    for m in all_methods:
        a = across[m]
        print(f"  {m:26s} AUROC={a['auroc']['mean']:.4f}+-{a['auroc']['std']:.4f} AUPRC={a['auprc']['mean']:.4f}+-{a['auprc']['std']:.4f} "
              f"Top10%={a['top10_enrich']['mean']:.2f}x P@10={a['prec_at_10']['mean']:.4f} P@10%={a['prec_at_10pct']['mean']:.4f}")
    print("reference comparison:", json.dumps(ref_cmp))
    print(f"\nSaved to {args.out} (elapsed {report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
