"""BioAudit-Safe Round-7 (Exp A): Single-Pass CAS-SAE Active-Site Attribution vs Masked-LM PLL.

Evaluates principled single-pass (O(1) forward pass) CAS-SAE active-site attribution scorers against
ALL 10 Round-4 baselines (including O(L) MaskedLM_PLL and HMM_Conservation) on the 15-family
remote-homolog benchmark (584 annotated remote test proteins, UniProt functional_sites), across
3 seeds (42, 43, 44), with identical protein-clustered bootstrap (n_boot=1000) and paired 95% CIs
on (Method - MaskedLM_PLL) and (Method - HMM_Conservation).

All hyperparameters were frozen a priori / from a train-split-only diagnostic (zero test_remote peeking).

New single-pass CAS-SAE scorers:
  Zero-residue-label (family-level supervision only, O(1) forward pass):
    - CAS_SAE_Constraint_1Pass : 0.5*log_sigmoid(z(CAS_SAE_Full)) + log_sigmoid(z(WT_LogOdds))
    - CAS_SAE_Constraint_Zsum  : 0.5*z(CAS_SAE_Full) + z(WT_LogOdds)
    - CAS_SAE_TriGate_1Pass    : 0.5*log_sigmoid(1.5*z(CAS_SAE_Full)) + log_sigmoid(1.5*z(WT_LogOdds)) + log_sigmoid(1.5*z(HMM))
    - CAS_SAE_TriZsum_1Pass    : 0.5*z(CAS_SAE_Full) + z(WT_LogOdds) + z(HMM)
  Cross-family transfer (Leave-One-Family-Out; ZERO target-family residue labels, O(1) forward pass):
    - CAS_SAE_LOFO_Head        : L2 LogisticRegression on 15 scalar CAS-SAE + 1-pass constraint features
                                 trained ONLY on the other 14 families' train splits.
  Train-split supervised (strictly train-split residue labels of family f, evaluated on held-out remote homologs):
    - CAS_SAE_TrainSup_Atoms   : Per-family L2 LogisticRegression on concatenated multi-layer CAS-SAE
                                 sparse atom codes [z^(16), z^(24), z^(33)] trained ONLY on train split.
    - CAS_SAE_TrainSup_Full    : Same per-family L2 head combining multi-layer CAS-SAE atom codes with
                                 1-pass WT_LogOdds and training-set HMM conservation.

SUPERVISED-BASELINE EXTENSION (this file; original run_round7_attribution.py untouched):
Matched supervised baselines using the IDENTICAL per-family protocol as CAS_SAE_TrainSup_*:
LogisticRegression(C=0.1, max_iter=300, class_weight="balanced"), fit strictly on the annotated TRAIN
split residues of family f, scored by decision_function on the remote-homolog test split, same seeds.
  - TrainSup_PLL                 : per-protein z(MaskedLM_PLL)
  - TrainSup_PLL_Win5            : z(MaskedLM_PLL) in a +/-2 residue window (edge-replicated)
  - TrainSup_HMM                 : per-protein z(HMM_Conservation)
  - TrainSup_HMM_Win5            : z(HMM_Conservation) +/-2 window
  - TrainSup_ESM2_Hidden         : raw ESM-2 residue hidden states [h^(16), h^(24), h^(33)] (cf. TrainSup_Atoms)
  - TrainSup_ESM2_Hidden_Std     : same, with per-dimension StandardScaler fit on TRAIN residues only
  - TrainSup_ESM2_Hidden_Full    : raw hidden states + z(WT_LogOdds) + z(HMM) (cf. TrainSup_Full)
  - TrainSup_AllUnsupBaselines   : concat of all unsupervised baseline residue scores (HMM, PLL, WT log-odds,
                                   neg-entropy, top1 margin, attention rollout/mean-received, gradient GxI/norm,
                                   occlusion, InterPLM contrastive when runnable), per-protein z-scored
  - TrainSup_AllUnsupBaselines_Win5 : same, with +/-2 windows for every channel
  - TrainSup_AllUnsup_Plus_ESM2Hidden : AllUnsupBaselines + raw ESM-2 hidden states
No hyperparameter is selected on the test split (C=0.1 is the frozen value used by CAS_SAE_TrainSup_*).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb  # noqa: E402
import run_round3_v2_multiseed as r3  # noqa: E402

EXP3_METRICS = ["auroc", "auprc", "top10_enrich", "prec_at_10", "prec_at_10pct"]
INTERPLM_LAYERS = [18, 24, 33]
AA20 = list("ACDEFGHIKLMNPQRSTVWY")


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
    ap.add_argument("--max_test_per_family", type=int, default=0)
    ap.add_argument("--max_train_per_family", type=int, default=0)
    ap.add_argument("--occ_batch", type=int, default=64)
    ap.add_argument("--skip_occlusion", action="store_true", help="skip O(L)*3-seed occlusion in CPU pilots")
    ap.add_argument("--interplm_dir", default="models_interplm")
    ap.add_argument("--out", default="results/vista_round7_attribution_supervised_650M.json")
    return ap.parse_args()


def ci(arr):
    lo, hi = np.nanpercentile(arr, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def log_sigmoid_np(x):
    x = np.asarray(x, dtype=np.float64)
    return -np.logaddexp(0.0, -x)


def compute_unmasked_lm_stats(logits_l_v, true_ids_l, aa20_ids):
    """Given unmasked LM logits [L, V] and true token ids [L], compute canonical-20 AA constraint signals."""
    L = len(true_ids_l)
    lg20 = logits_l_v[:, aa20_ids].astype(np.float64)  # [L, 20]
    # Numerically stable log-softmax over the 20 canonical AAs
    m = lg20.max(axis=-1, keepdims=True)
    shifted = lg20 - m
    lse = np.log(np.exp(shifted).sum(axis=-1, keepdims=True)) + m
    logp20 = lg20 - lse
    p20 = np.exp(logp20)
    neg_ent = (p20 * logp20).sum(axis=-1)

    id_to_idx = {int(aid): j for j, aid in enumerate(aa20_ids)}
    wt_logodds = np.zeros(L, dtype=np.float64)
    top1_margin = np.zeros(L, dtype=np.float64)
    for i in range(L):
        row = lg20[i]
        srt = np.sort(row)
        top1_margin[i] = srt[-1] - srt[-2]
        idx = id_to_idx.get(int(true_ids_l[i]), -1)
        if idx >= 0:
            others = np.delete(row, idx)
            lse_other = float(np.logaddexp.reduce(others))
            wt_logodds[i] = float(row[idx] - lse_other)
        else:
            wt_logodds[i] = float(neg_ent[i])
    return wt_logodds, neg_ent, top1_margin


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


def count_nonfinite(obj):
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(count_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(count_nonfinite(v) for v in obj)
    return 0


@torch.no_grad()
def extract_esm_with_lm_stats(model, tokenizer, records, layers, aa20_ids, device, max_len=384, batch_size=8):
    """Single unmasked forward pass extracting hidden states AND canonical-20 AA unmasked LM constraint stats."""
    feats = []
    for s in range(0, len(records), batch_size):
        batch = records[s:s + batch_size]
        seqs = [r["sequence"][:max_len] for r in batch]
        enc = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
        ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        out = model(input_ids=ids, attention_mask=am, output_hidden_states=True)
        logits_np = out.logits.float().cpu().numpy()
        ids_np = ids.cpu().numpy()
        for b, r in enumerate(batch):
            L = len(seqs[b])
            l_reps = {l: out.hidden_states[l][b, 1:1 + L].float().cpu().numpy() for l in layers}
            wt_logodds, neg_ent, top1_margin = compute_unmasked_lm_stats(
                logits_np[b, 1:1 + L], ids_np[b, 1:1 + L], aa20_ids
            )
            feats.append({
                "length": L,
                "layer_reps": l_reps,
                "wt_logodds": wt_logodds,
                "neg_ent": neg_ent,
                "top1_margin": top1_margin,
            })
    return feats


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


def topq_pool_t(Z, q):
    q_eff = min(q, Z.shape[0])
    return torch.topk(Z, q_eff, dim=0).values.mean(0)


def build_scalar_residue_features(feat, z_by_l, w_cas_tq, w_focal, nuis, audit_layers, hmm_arr, cas_full):
    """15 interpretable per-protein-standardized scalar features for the LOFO cross-family head."""
    l0, l1, l2 = audit_layers[0], audit_layers[1], audit_layers[2]
    orth_e = {l: np.linalg.norm(mb.project_orth_np(feat["layer_reps"][l], nuis[l]), axis=1) for l in audit_layers}
    orth_frac = np.mean([
        mb.zscore(orth_e[l] / (np.linalg.norm(feat["layer_reps"][l], axis=1) + 1e-6))
        for l in audit_layers
    ], axis=0)
    zc = mb.zscore(cas_full)
    zl = mb.zscore(feat["wt_logodds"])
    zh = mb.zscore(hmm_arr)
    return np.column_stack([
        mb.zscore(z_by_l[l0] @ w_cas_tq[l0]),
        mb.zscore(z_by_l[l1] @ w_cas_tq[l1]),
        mb.zscore(z_by_l[l2] @ w_cas_tq[l2]),
        mb.zscore(z_by_l[l0] @ w_focal[l0]),
        mb.zscore(z_by_l[l1] @ w_focal[l1]),
        mb.zscore(z_by_l[l2] @ w_focal[l2]),
        mb.zscore(orth_e[l0]),
        mb.zscore(orth_e[l1]),
        mb.zscore(orth_e[l2]),
        orth_frac,
        zl,
        mb.zscore(feat["neg_ent"]),
        mb.zscore(feat["top1_margin"]),
        zh,
        np.minimum(zc, zl),
    ])


WIN_RADIUS = 2


def window_feats(v, r=WIN_RADIUS):
    """Per-residue local window [v_{i-r}, ..., v_{i+r}] with edge replication. Returns [L, 2r+1]."""
    v = np.asarray(v, dtype=np.float64)
    vp = np.pad(v, (r, r), mode="edge")
    return np.column_stack([vp[k:k + len(v)] for k in range(2 * r + 1)])


def fit_sup_head(X, y):
    """Identical protocol to CAS_SAE_TrainSup_Atoms / _Full."""
    clf = LogisticRegression(C=0.1, max_iter=300, class_weight="balanced")
    clf.fit(X, y)
    return clf


UNSUP_CHANNELS = [
    "HMM_Conservation",
    "MaskedLM_PLL",
    "Unmasked_WT_LogOdds_1Pass",
    "Unmasked_NegEntropy_1Pass",
    "Unmasked_Top1Margin_1Pass",
    "Attention_Rollout",
    "Attention_MeanReceived",
    "Gradient_Saliency_GxI",
    "Gradient_Saliency_Norm",
    "Occlusion_Masking",
    "InterPLM_Contrastive",
]


def train_unsup_channels(fname, idx_p, rec, feat, z_by_l, w_cas_tq, nuis, audit_layers, last_layer,
                         hc, indep_train, layer_score_t, interplm, iplm_layers, iplm_codes, ip_atoms,
                         split, args, device, tokenizer, mask_id, model):
    """Unsupervised baseline residue scores for an annotated TRAIN protein, computed exactly as in the
    test-time scoring loop of run_round7_attribution.py."""
    L = feat["length"]
    seq = rec["sequence"][:L]
    h_last = feat["layer_reps"][last_layer]
    orth_energy = np.linalg.norm(mb.project_orth_np(h_last, nuis[last_layer]), axis=1)
    cas_pure = np.mean([mb.zscore(z_by_l[l] @ w_cas_tq[l]) for l in audit_layers], axis=0)
    cas_full = 0.55 * mb.zscore(cas_pure) + 0.45 * mb.zscore(orth_energy)
    ch = {
        "CAS_SAE_Full": cas_full,
        "HMM_Conservation": np.asarray(hc, dtype=np.float64),
        "Unmasked_WT_LogOdds_1Pass": np.asarray(feat["wt_logodds"], dtype=np.float64),
        "Unmasked_NegEntropy_1Pass": np.asarray(feat["neg_ent"], dtype=np.float64),
        "Unmasked_Top1Margin_1Pass": np.asarray(feat["top1_margin"], dtype=np.float64),
    }
    gxi, gnm = [], []
    for l in audit_layers:
        h = torch.from_numpy(feat["layer_reps"][l].astype(np.float32)).to(device).requires_grad_(True)
        s = layer_score_t(l, h)
        g, = torch.autograd.grad(s, h)
        gxi.append(mb.zscore((g * h).sum(-1).detach().cpu().numpy().astype(np.float64)))
        gnm.append(mb.zscore(g.norm(dim=-1).detach().cpu().numpy().astype(np.float64)))
    ch["Gradient_Saliency_GxI"] = np.mean(gxi, axis=0)
    ch["Gradient_Saliency_Norm"] = np.mean(gnm, axis=0)

    if not args.skip_occlusion:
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
        ch["Occlusion_Masking"] = np.mean([mb.zscore(occ[l]) for l in audit_layers], axis=0)

    for m, a in indep_train[(fname, idx_p)].items():
        ch[m] = np.asarray(a, dtype=np.float64)
    if interplm:
        ch["InterPLM_Contrastive"] = np.mean([
            mb.zscore(iplm_codes[l][(fname, "train")][idx_p][:, ip_atoms[l][0]] @ ip_atoms[l][1])
            for l in iplm_layers
        ], axis=0)
    return ch


def test_unsup_channels(attrs, feat):
    ch = {m: np.asarray(a, dtype=np.float64) for m, a in attrs.items()}
    ch["Unmasked_NegEntropy_1Pass"] = np.asarray(feat["neg_ent"], dtype=np.float64)
    ch["Unmasked_Top1Margin_1Pass"] = np.asarray(feat["top1_margin"], dtype=np.float64)
    return ch


def sup_feature_sets(feat, ch, audit_layers):
    """Feature matrices [L, d] for each matched supervised baseline."""
    L = feat["length"]
    zpll = mb.zscore(ch["MaskedLM_PLL"])
    zhmm = mb.zscore(ch["HMM_Conservation"])
    zl = mb.zscore(ch["Unmasked_WT_LogOdds_1Pass"])
    hid = np.hstack([np.asarray(feat["layer_reps"][l], dtype=np.float64) for l in audit_layers])
    assert hid.shape[0] == L
    chans = [c for c in UNSUP_CHANNELS if c in ch]
    Z = np.column_stack([mb.zscore(np.asarray(ch[c], dtype=np.float64)) for c in chans])
    Zw = np.hstack([window_feats(Z[:, j]) for j in range(Z.shape[1])])
    out = {
        "TrainSup_PLL": zpll[:, None],
        "TrainSup_PLL_Win5": window_feats(zpll),
        "TrainSup_HMM": zhmm[:, None],
        "TrainSup_HMM_Win5": window_feats(zhmm),
        "TrainSup_ESM2_Hidden": hid,
        "TrainSup_ESM2_Hidden_Std": hid,
        "TrainSup_ESM2_Hidden_Full": np.column_stack([hid, zl, zhmm]),
        "TrainSup_AllUnsupBaselines": Z,
        "TrainSup_AllUnsupBaselines_Win5": Zw,
        "TrainSup_AllUnsup_Plus_ESM2Hidden": np.hstack([Z, hid]),
    }
    for k, v in out.items():
        assert v.shape[0] == L, (k, v.shape, L)
    return out


def main():
    args = parse_args()
    if Path(args.out).exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.out}")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[R7-Attr] model={args.model} device={device} seeds={seeds}", flush=True)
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
    aa20_ids = [tokenizer.convert_tokens_to_ids(a) for a in AA20]
    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    mask_id = tokenizer.mask_token_id
    d_model = model.config.hidden_size
    print(f"[R7-Attr] {n_layers} layers -> auditing {audit_layers}; d={d_model}", flush=True)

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
    except Exception as e:
        interplm = {}
        interplm_status["runnable"] = False
        interplm_status["error"] = repr(e)
    print(f"[R7-Attr] InterPLM status: {interplm_status}", flush=True)
    iplm_layers = sorted(interplm.keys())
    need_layers = sorted(set(audit_layers) | set(iplm_layers))

    # ---------------- One-time single-pass extraction of residue reps + unmasked LM stats ----------------
    te0 = time.time()
    neg_tr_recs = dataset["negatives"]["train"]
    if args.max_train_per_family > 0:
        neg_tr_recs = neg_tr_recs[: max(30, args.max_train_per_family * 2)]
    ex = lambda recs: extract_esm_with_lm_stats(model, tokenizer, recs, need_layers, aa20_ids, device, max_len=args.max_len)
    neg_tr_feats = ex(neg_tr_recs)
    fam_feats = {
        f: {"train": ex(dataset["families"][f]["train"]), "test": ex(dataset["families"][f]["test_remote"])}
        for f in fam_names
    }
    print(f"[R7-Attr] single-pass reps + LM stats extracted in {time.time() - te0:.1f}s", flush=True)

    # ---------------- HMM conservation (strictly train-fit, seed independent) ----------------
    hmm_cons_test = {}
    hmm_cons_train = {}
    for fname in fam_names:
        hmm, alpha, bg = r3.build_family_hmm(dataset["families"][fname]["train"], fname)
        te_seqs = [f["sequence"][: args.max_len] for f in dataset["families"][fname]["test_remote"]]
        tr_seqs = [f["sequence"][: args.max_len] for f in dataset["families"][fname]["train"]]
        hmm_cons_test[fname], _ = r3.hmm_conservation_profiles(hmm, alpha, bg, te_seqs)
        hmm_cons_train[fname], _ = r3.hmm_conservation_profiles(hmm, alpha, bg, tr_seqs)

    # ---------------- Annotated test_remote and annotated train proteins ----------------
    annotated_test = {}
    annotated_train = {}
    for fname in fam_names:
        lst_te = []
        for idx_p, (rec, feat) in enumerate(zip(dataset["families"][fname]["test_remote"], fam_feats[fname]["test"])):
            L = feat["length"]
            sites = [s for s in rec.get("functional_sites", []) if 0 <= s < L]
            if len(sites) == 0 or len(sites) >= L - 1:
                continue
            y_res = np.zeros(L, dtype=np.int32)
            y_res[sites] = 1
            lst_te.append((idx_p, rec, feat, y_res))
        annotated_test[fname] = lst_te

        lst_tr = []
        for idx_p, (rec, feat) in enumerate(zip(dataset["families"][fname]["train"], fam_feats[fname]["train"])):
            L = feat["length"]
            sites = [s for s in rec.get("functional_sites", []) if 0 <= s < L]
            if len(sites) == 0 or len(sites) >= L - 1:
                continue
            y_res = np.zeros(L, dtype=np.int32)
            y_res[sites] = 1
            lst_tr.append((idx_p, rec, feat, y_res))
        annotated_train[fname] = lst_tr

    n_annot_test = sum(len(v) for v in annotated_test.values())
    n_annot_train = sum(len(v) for v in annotated_train.values())
    print(f"[R7-Attr] annotated: train={n_annot_train}, test_remote={n_annot_test}", flush=True)

    # ---------------- Seed-independent baselines: attention + O(L) MaskedLM_PLL ----------------
    ti0 = time.time()
    indep = {}
    for fname in fam_names:
        for idx_p, rec, feat, y_res in annotated_test[fname]:
            L = feat["length"]
            seq = rec["sequence"][:L]
            ids, am = tokenize(tokenizer, [seq], device, args.max_len)
            with torch.no_grad():
                out = model(input_ids=ids, attention_mask=am, output_attentions=True)
            T = ids.shape[1]
            roll = torch.eye(T, device=device)
            recv = torch.zeros(L, device=device)
            for A in out.attentions:
                A = A[0].float().mean(0)
                recv += A[1:1 + L, 1:1 + L].mean(0)
                Ah = 0.5 * A + 0.5 * torch.eye(T, device=device)
                Ah = Ah / Ah.sum(-1, keepdim=True)
                roll = Ah @ roll
            rollout = roll[1:1 + L, 1:1 + L].mean(0)
            recv = recv / len(out.attentions)

            # O(L) MaskedLM_PLL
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
        print(f"[R7-Attr] attention + MaskedLM_PLL done for {fname} ({time.time() - ti0:.1f}s)", flush=True)

    # ---------------- Seed-independent baselines on annotated TRAIN proteins (for supervised baselines) ----------------
    ti1 = time.time()
    indep_train = {}
    for fname in fam_names:
        for idx_p, rec, feat, y_res in annotated_train[fname]:
            L = feat["length"]
            seq = rec["sequence"][:L]
            ids, am = tokenize(tokenizer, [seq], device, args.max_len)
            with torch.no_grad():
                out = model(input_ids=ids, attention_mask=am, output_attentions=True)
            T = ids.shape[1]
            roll = torch.eye(T, device=device)
            recv = torch.zeros(L, device=device)
            for A in out.attentions:
                A = A[0].float().mean(0)
                recv += A[1:1 + L, 1:1 + L].mean(0)
                Ah = 0.5 * A + 0.5 * torch.eye(T, device=device)
                Ah = Ah / Ah.sum(-1, keepdim=True)
                roll = Ah @ roll
            rollout = roll[1:1 + L, 1:1 + L].mean(0)
            recv = recv / len(out.attentions)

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
            indep_train[(fname, idx_p)] = {
                "Attention_Rollout": rollout.cpu().numpy().astype(np.float64),
                "Attention_MeanReceived": recv.cpu().numpy().astype(np.float64),
                "MaskedLM_PLL": pll,
                "MaskedLM_Surprisal": -pll,
            }
        print(f"[R7-AttrSup] train attention + MaskedLM_PLL done for {fname} ({time.time() - ti1:.1f}s)", flush=True)

    # InterPLM codes
    iplm_codes = {}
    if interplm:
        with torch.no_grad():
            for l in iplm_layers:
                iplm_codes[l] = {
                    "neg_tr": [interplm[l].encode(torch.from_numpy(f["layer_reps"][l]).to(device)).cpu().numpy() for f in neg_tr_feats],
                }
                for fname in fam_names:
                    iplm_codes[l][(fname, "train")] = [
                        interplm[l].encode(torch.from_numpy(f["layer_reps"][l]).to(device)).cpu().numpy()
                        for f in fam_feats[fname]["train"]
                    ]
                    iplm_codes[l][(fname, "test")] = {
                        idx_p: interplm[l].encode(torch.from_numpy(feat["layer_reps"][l]).to(device)).cpu().numpy()
                        for idx_p, _, feat, _ in annotated_test[fname]
                    }

    new_methods = [
        "CAS_SAE_Constraint_1Pass",
        "CAS_SAE_Constraint_Zsum",
        "CAS_SAE_TriGate_1Pass",
        "CAS_SAE_TriZsum_1Pass",
        "CAS_SAE_LOFO_Head",
        "CAS_SAE_TrainSup_Atoms",
        "CAS_SAE_TrainSup_Full",
    ]
    base_methods = [
        "CAS_SAE_Full",
        "HMM_Conservation",
        "MaskedLM_PLL",
        "MaskedLM_Surprisal",
        "Unmasked_WT_LogOdds_1Pass",
        "Gradient_Saliency_GxI",
        "Gradient_Saliency_Norm",
        "Attention_Rollout",
        "Attention_MeanReceived",
    ]
    if not args.skip_occlusion:
        base_methods.append("Occlusion_Masking")
    if interplm:
        base_methods.append("InterPLM_Contrastive")
    sup_baseline_methods = [
        "TrainSup_PLL",
        "TrainSup_PLL_Win5",
        "TrainSup_HMM",
        "TrainSup_HMM_Win5",
        "TrainSup_ESM2_Hidden",
        "TrainSup_ESM2_Hidden_Std",
        "TrainSup_ESM2_Hidden_Full",
        "TrainSup_AllUnsupBaselines",
        "TrainSup_AllUnsupBaselines_Win5",
        "TrainSup_AllUnsup_Plus_ESM2Hidden",
    ]
    all_methods = new_methods + base_methods + sup_baseline_methods
    sup_fit_info = {}

    per_seed = {}
    for seed in seeds:
        ts = time.time()
        mb.set_seed(seed)
        print(f"\n[R7-Attr] ===== seed {seed} =====", flush=True)

        # ---- Train CAS-SAEs (identical to Round 3/4) ----
        all_train_reps = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
        for fname in fam_names:
            for l in audit_layers:
                all_train_reps[l].extend([f["layer_reps"][l] for f in fam_feats[fname]["train"]])
        nuis, cas_saes = {}, {}
        for l in audit_layers:
            U = mb.estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
            nuis[l] = U
            cas_saes[l] = mb.train_sae(
                all_train_reps[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
                epochs=args.sae_epochs, lambda_orth=0.5, device=device,
            )
        print(f"[R7-Attr] seed {seed}: SAEs trained ({time.time() - ts:.1f}s)", flush=True)

        enc = lambda sae, h: mb.sae_encode_protein(sae, h, device)
        neg_tr_cas = {l: [enc(cas_saes[l], f["layer_reps"][l]) for f in neg_tr_feats] for l in audit_layers}

        # Pass 1 over families: fit family sequence-level detectors, focal weights, and extract train scalar features for LOFO
        fam_models = {}
        train_lofo_X = {}
        train_lofo_y = {}
        for fname in fam_names:
            fd = dataset["families"][fname]
            pos_tr_feats = fam_feats[fname]["train"]
            y_tr_seq = np.array([1] * len(fd["train"]) + [0] * len(neg_tr_recs), dtype=np.int32)
            det, w_cas_tq, w_focal = {}, {}, {}
            pos_tr_z_by_l = {}
            for l in audit_layers:
                pos_tr_z = [enc(cas_saes[l], f["layer_reps"][l]) for f in pos_tr_feats]
                pos_tr_z_by_l[l] = pos_tr_z
                P_tr = np.vstack([mb.topq_pool(z, q=args.top_q) for z in pos_tr_z])
                N_tr = np.vstack([mb.topq_pool(z, q=args.top_q) for z in neg_tr_cas[l]])
                contrast = (P_tr.mean(0) - N_tr.mean(0)) / (N_tr.std(0) + 0.05)
                top_atoms = np.argsort(contrast)[::-1][: args.top_m]
                w_atoms = np.clip(contrast[top_atoms], 0.0, None)
                w_atoms /= (w_atoms.sum() + 1e-8)
                s_n = N_tr[:, top_atoms] @ w_atoms
                det[l] = dict(
                    top_atoms=torch.as_tensor(np.ascontiguousarray(top_atoms), device=device),
                    w_atoms=torch.as_tensor(w_atoms.astype(np.float32), device=device),
                    mu=float(s_n.mean()),
                    sd=float(s_n.std()),
                )
                X_tr_f = np.vstack([mb.topq_pool(z, q=args.top_q) for z in pos_tr_z + neg_tr_cas[l]])
                _, w_f = mb.fit_lr_layer_scores(X_tr_f, y_tr_seq, {})
                w_cas_tq[l] = w_f
                # Focal specificity weight (strictly train positives, zero residue labels)
                p_top4 = np.mean([mb.topq_pool(z, q=4) for z in pos_tr_z], axis=0)
                p_mean = np.mean([z.mean(0) for z in pos_tr_z], axis=0)
                focal = p_top4 / (p_mean + 0.05)
                wf_pos = np.clip(w_f, 0.0, None) * focal
                wf_neg = np.clip(w_f, None, 0.0)
                w_focal[l] = wf_pos / (np.linalg.norm(wf_pos) + 1e-8) + 0.3 * wf_neg / (np.linalg.norm(wf_neg) + 1e-8)

            # Build train-split residue matrices for TrainSup heads & LOFO
            tr_X_atoms, tr_X_full, tr_X_lofo, tr_y = [], [], [], []
            for idx_p, rec, feat, y_res in annotated_train[fname]:
                L = feat["length"]
                z_by_l = {l: pos_tr_z_by_l[l][idx_p] for l in audit_layers}
                orth_e33 = np.linalg.norm(mb.project_orth_np(feat["layer_reps"][last_layer], nuis[last_layer]), axis=1)
                cas_pure = np.mean([mb.zscore(z_by_l[l] @ w_cas_tq[l]) for l in audit_layers], axis=0)
                cas_full = 0.55 * mb.zscore(cas_pure) + 0.45 * mb.zscore(orth_e33)
                hc = hmm_cons_train[fname][idx_p][:L]
                zc_cat = np.hstack([z_by_l[l] for l in audit_layers])
                tr_X_atoms.append(zc_cat)
                tr_X_full.append(np.column_stack([zc_cat, mb.zscore(feat["wt_logodds"]), mb.zscore(hc)]))
                tr_X_lofo.append(build_scalar_residue_features(feat, z_by_l, w_cas_tq, w_focal, nuis, audit_layers, hc, cas_full))
                tr_y.append(y_res)

            train_lofo_X[fname] = np.vstack(tr_X_lofo) if tr_X_lofo else np.zeros((0, 15))
            train_lofo_y[fname] = np.concatenate(tr_y) if tr_y else np.zeros((0,), dtype=np.int32)

            # Fit per-family TrainSup heads strictly on train split of family fname
            clf_atoms = LogisticRegression(C=0.1, max_iter=300, class_weight="balanced")
            clf_atoms.fit(np.vstack(tr_X_atoms), train_lofo_y[fname])
            clf_full = LogisticRegression(C=0.1, max_iter=300, class_weight="balanced")
            clf_full.fit(np.vstack(tr_X_full), train_lofo_y[fname])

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

            # ---- Matched supervised baselines on baseline residue features (train split only) ----
            def layer_score_tr(l, h, det=det):
                z = cas_saes[l].encode(h)
                pooled = topq_pool_t(z, args.top_q)
                s_ = (pooled[det[l]["top_atoms"]] * det[l]["w_atoms"]).sum()
                return (s_ - det[l]["mu"]) / (det[l]["sd"] + 1e-6)

            tr_rows = {m: [] for m in sup_baseline_methods}
            for idx_p, rec, feat, y_res in annotated_train[fname]:
                L = feat["length"]
                seq = rec["sequence"][:L]
                z_by_l = {l: pos_tr_z_by_l[l][idx_p] for l in audit_layers}
                ch = train_unsup_channels(
                    fname, idx_p, rec, feat, z_by_l, w_cas_tq, nuis, audit_layers, last_layer,
                    hmm_cons_train[fname][idx_p][:L], indep_train, layer_score_tr,
                    interplm, iplm_layers, iplm_codes, ip_atoms, "train", args, device, tokenizer,
                    mask_id, model,
                )
                for m, X in sup_feature_sets(feat, ch, audit_layers).items():
                    tr_rows[m].append(X)
            y_tr_f = train_lofo_y[fname]
            sup_clfs = {}
            for m in sup_baseline_methods:
                Xm = np.vstack(tr_rows[m])
                if m == "TrainSup_ESM2_Hidden_Std":
                    sc = StandardScaler().fit(Xm)
                    sup_clfs[m] = (sc, fit_sup_head(sc.transform(Xm), y_tr_f))
                else:
                    sup_clfs[m] = (None, fit_sup_head(Xm, y_tr_f))
                sup_fit_info.setdefault(str(seed), {})[f"{fname}/{m}"] = {
                    "n_train_residues": int(Xm.shape[0]), "n_features": int(Xm.shape[1]),
                    "n_iter": int(sup_clfs[m][1].n_iter_[0]),
                }

            fam_models[fname] = dict(
                det=det, w_cas_tq=w_cas_tq, w_focal=w_focal,
                clf_atoms=clf_atoms, clf_full=clf_full, ip_atoms=ip_atoms, sup_clfs=sup_clfs,
            )

        # Pass 2: score all annotated test_remote proteins
        prot = {f: {m: {k: [] for k in EXP3_METRICS} for m in all_methods} for f in fam_names}
        for fname in fam_names:
            tf = time.time()
            fm = fam_models[fname]
            det, w_cas_tq, w_focal = fm["det"], fm["w_cas_tq"], fm["w_focal"]

            # Fit LOFO head strictly on OTHER families' train splits (zero residue labels from fname!)
            other_X = [train_lofo_X[f2] for f2 in fam_names if f2 != fname and len(train_lofo_y[f2]) > 0]
            other_y = [train_lofo_y[f2] for f2 in fam_names if f2 != fname and len(train_lofo_y[f2]) > 0]
            if other_X:
                X_lofo_tr = np.vstack(other_X)
                y_lofo_tr = np.concatenate(other_y)
                sc_lofo = StandardScaler().fit(X_lofo_tr)
                clf_lofo = LogisticRegression(C=0.1, max_iter=500, class_weight="balanced")
                clf_lofo.fit(sc_lofo.transform(X_lofo_tr), y_lofo_tr)
            else:
                sc_lofo, clf_lofo = None, None

            def layer_score_t(l, h):
                z = cas_saes[l].encode(h)
                pooled = topq_pool_t(z, args.top_q)
                s = (pooled[det[l]["top_atoms"]] * det[l]["w_atoms"]).sum()
                return (s - det[l]["mu"]) / (det[l]["sd"] + 1e-6)

            for idx_p, rec, feat, y_res in annotated_test[fname]:
                L = feat["length"]
                seq = rec["sequence"][:L]
                z_by_l = {l: enc(cas_saes[l], feat["layer_reps"][l]) for l in audit_layers}
                h_last = feat["layer_reps"][last_layer]
                orth_energy = np.linalg.norm(mb.project_orth_np(h_last, nuis[last_layer]), axis=1)
                cas_pure = np.mean([mb.zscore(z_by_l[l] @ w_cas_tq[l]) for l in audit_layers], axis=0)
                cas_full = 0.55 * mb.zscore(cas_pure) + 0.45 * mb.zscore(orth_energy)
                hc = hmm_cons_test[fname][idx_p][:L]
                wt_lo = feat["wt_logodds"]

                zc = mb.zscore(cas_full)
                zl = mb.zscore(wt_lo)
                zh = mb.zscore(hc)

                attrs = {}
                # ---- New Single-Pass CAS-SAE Scorers ----
                attrs["CAS_SAE_Constraint_1Pass"] = 0.5 * log_sigmoid_np(zc) + log_sigmoid_np(zl)
                attrs["CAS_SAE_Constraint_Zsum"] = 0.5 * zc + zl
                attrs["CAS_SAE_TriGate_1Pass"] = 0.5 * log_sigmoid_np(1.5 * zc) + log_sigmoid_np(1.5 * zl) + log_sigmoid_np(1.5 * zh)
                attrs["CAS_SAE_TriZsum_1Pass"] = 0.5 * zc + zl + zh

                if clf_lofo is not None:
                    fvec = build_scalar_residue_features(feat, z_by_l, w_cas_tq, w_focal, nuis, audit_layers, hc, cas_full)
                    attrs["CAS_SAE_LOFO_Head"] = clf_lofo.decision_function(sc_lofo.transform(fvec))
                else:
                    attrs["CAS_SAE_LOFO_Head"] = cas_full

                zc_cat = np.hstack([z_by_l[l] for l in audit_layers])
                attrs["CAS_SAE_TrainSup_Atoms"] = fm["clf_atoms"].decision_function(zc_cat)
                attrs["CAS_SAE_TrainSup_Full"] = fm["clf_full"].decision_function(
                    np.column_stack([zc_cat, zl, zh])
                )

                # ---- Baselines ----
                attrs["CAS_SAE_Full"] = cas_full
                attrs["HMM_Conservation"] = hc
                attrs["Unmasked_WT_LogOdds_1Pass"] = wt_lo

                # Gradient saliency
                gxi, gnm = [], []
                for l in audit_layers:
                    h = torch.from_numpy(feat["layer_reps"][l].astype(np.float32)).to(device).requires_grad_(True)
                    s = layer_score_t(l, h)
                    g, = torch.autograd.grad(s, h)
                    gxi.append(mb.zscore((g * h).sum(-1).detach().cpu().numpy().astype(np.float64)))
                    gnm.append(mb.zscore(g.norm(dim=-1).detach().cpu().numpy().astype(np.float64)))
                attrs["Gradient_Saliency_GxI"] = np.mean(gxi, axis=0)
                attrs["Gradient_Saliency_Norm"] = np.mean(gnm, axis=0)

                if not args.skip_occlusion:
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
                    ip_atoms = fm["ip_atoms"]
                    attrs["InterPLM_Contrastive"] = np.mean([
                        mb.zscore(iplm_codes[l][(fname, "test")][idx_p][:, ip_atoms[l][0]] @ ip_atoms[l][1])
                        for l in iplm_layers
                    ], axis=0)

                # ---- Matched supervised baselines ----
                ch_te = test_unsup_channels(attrs, feat)
                fsets = sup_feature_sets(feat, ch_te, audit_layers)
                for m in sup_baseline_methods:
                    sc, clf = fm["sup_clfs"][m]
                    Xm = fsets[m]
                    attrs[m] = clf.decision_function(sc.transform(Xm) if sc is not None else Xm)

                for m in all_methods:
                    pm = protein_metrics(y_res, attrs[m])
                    for k in EXP3_METRICS:
                        prot[fname][m][k].append(pm[k])
            print(f"[R7-Attr] seed {seed}: {fname} scored ({time.time() - tf:.1f}s)", flush=True)

        # ---------------- Protein-clustered bootstrap (identical to Round 3/4 Exp 3) ----------------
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

        # Paired differences vs MaskedLM_PLL and vs HMM_Conservation for every method
        paired_vs_pll = {}
        paired_vs_hmm = {}
        for m in all_methods:
            if m != "MaskedLM_PLL":
                paired_vs_pll[f"{m}_minus_MaskedLM_PLL"] = {}
                for k in EXP3_METRICS:
                    diff_pt = macro[m][k] - macro["MaskedLM_PLL"][k]
                    diff_d = macro_draws[m][k] - macro_draws["MaskedLM_PLL"][k]
                    c = ci(diff_d)
                    paired_vs_pll[f"{m}_minus_MaskedLM_PLL"][k] = {
                        "diff": round(float(diff_pt), 4),
                        "ci95": c,
                        "ci_excludes_zero_pos": bool(c[0] > 0.0),
                    }
            if m != "HMM_Conservation":
                paired_vs_hmm[f"{m}_minus_HMM_Conservation"] = {}
                for k in EXP3_METRICS:
                    diff_pt = macro[m][k] - macro["HMM_Conservation"][k]
                    diff_d = macro_draws[m][k] - macro_draws["HMM_Conservation"][k]
                    c = ci(diff_d)
                    paired_vs_hmm[f"{m}_minus_HMM_Conservation"][k] = {
                        "diff": round(float(diff_pt), 4),
                        "ci95": c,
                        "ci_excludes_zero_pos": bool(c[0] > 0.0),
                    }

        per_seed[str(seed)] = {
            "macro_exp3": macro,
            "paired_vs_MaskedLM_PLL": paired_vs_pll,
            "paired_vs_HMM_Conservation": paired_vs_hmm,
            "per_family": per_family,
            "seed_elapsed_sec": round(time.time() - ts, 1),
        }
        print(f"[R7-Attr] seed {seed} summary (AUPRC / AUROC / P@10):", flush=True)
        for m in new_methods + sup_baseline_methods + ["MaskedLM_PLL", "HMM_Conservation", "CAS_SAE_Full"]:
            mm = macro[m]
            print(f"  {m:28s} AUROC={mm['auroc']:.4f} AUPRC={mm['auprc']:.4f} P@10={mm['prec_at_10']:.4f}", flush=True)

    # ---------------- Across-seed summary ----------------
    across = {}
    for m in all_methods:
        across[m] = {}
        for k in EXP3_METRICS:
            vals = [per_seed[str(s)]["macro_exp3"][m][k] for s in seeds]
            across[m][k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "per_seed": [round(float(v), 4) for v in vals],
            }

    across_vs_pll = {}
    across_vs_hmm = {}
    for m in all_methods:
        if m != "MaskedLM_PLL":
            key = f"{m}_minus_MaskedLM_PLL"
            across_vs_pll[key] = {}
            for k in EXP3_METRICS:
                diffs = [per_seed[str(s)]["paired_vs_MaskedLM_PLL"][key][k]["diff"] for s in seeds]
                cis = [per_seed[str(s)]["paired_vs_MaskedLM_PLL"][key][k]["ci95"] for s in seeds]
                n_pos = sum(1 for s in seeds if per_seed[str(s)]["paired_vs_MaskedLM_PLL"][key][k]["ci_excludes_zero_pos"])
                across_vs_pll[key][k] = {
                    "mean_diff": round(float(np.mean(diffs)), 4),
                    "std_diff": round(float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0, 4),
                    "per_seed_ci95": cis,
                    "seeds_ci_gt_zero": f"{n_pos}/{len(seeds)}",
                }
        if m != "HMM_Conservation":
            key = f"{m}_minus_HMM_Conservation"
            across_vs_hmm[key] = {}
            for k in EXP3_METRICS:
                diffs = [per_seed[str(s)]["paired_vs_HMM_Conservation"][key][k]["diff"] for s in seeds]
                cis = [per_seed[str(s)]["paired_vs_HMM_Conservation"][key][k]["ci95"] for s in seeds]
                n_pos = sum(1 for s in seeds if per_seed[str(s)]["paired_vs_HMM_Conservation"][key][k]["ci_excludes_zero_pos"])
                across_vs_hmm[key][k] = {
                    "mean_diff": round(float(np.mean(diffs)), 4),
                    "std_diff": round(float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0, 4),
                    "per_seed_ci95": cis,
                    "seeds_ci_gt_zero": f"{n_pos}/{len(seeds)}",
                }

    report = {
        "script": "run_round7_attribution_supervised.py",
        "supervised_baseline_methods": sup_baseline_methods,
        "supervised_protocol": {
            "classifier": "sklearn LogisticRegression(C=0.1, max_iter=300, class_weight='balanced') per family",
            "fit_split": "annotated train-split residues of the same family (identical to CAS_SAE_TrainSup_*)",
            "eval_split": "annotated test_remote residues",
            "score": "decision_function",
            "window_radius": WIN_RADIUS,
            "scalar_channels": "per-protein z-scored (as zl, zh in CAS_SAE_TrainSup_Full)",
            "test_selection": "none",
        },
        "supervised_fit_info": sup_fit_info,
        "data": args.data,
        "model": args.model,
        "device": device,
        "seeds": seeds,
        "audit_layers": audit_layers,
        "config": {
            k: getattr(args, k)
            for k in ["d_nuis", "sae_mult", "sae_k", "sae_epochs", "top_q", "top_m", "n_boot", "max_len",
                      "max_families", "max_test_per_family", "max_train_per_family", "occ_batch", "skip_occlusion"]
        },
        "n_annotated_train": n_annot_train,
        "n_annotated_test_remote": n_annot_test,
        "new_methods": new_methods,
        "baseline_methods": base_methods,
        "methods": all_methods,
        "interplm": interplm_status,
        "across_seeds": {
            "macro_exp3": across,
            "paired_vs_MaskedLM_PLL": across_vs_pll,
            "paired_vs_HMM_Conservation": across_vs_hmm,
        },
        "per_seed": per_seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    n_nf = count_nonfinite(report)
    report["n_nonfinite"] = n_nf
    report["all_finite"] = (n_nf == 0)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\n=== ACROSS-SEED SUMMARY (Round 7 Attribution) ===")
    for m in all_methods:
        a = across[m]
        print(
            f"  {m:28s} AUROC={a['auroc']['mean']:.4f}+-{a['auroc']['std']:.4f} "
            f"AUPRC={a['auprc']['mean']:.4f}+-{a['auprc']['std']:.4f} "
            f"P@10={a['prec_at_10']['mean']:.4f}+-{a['prec_at_10']['std']:.4f} "
            f"Top10%={a['top10_enrich']['mean']:.2f}x"
        )
    print(f"all_finite={report['all_finite']} (n_nonfinite={n_nf}) elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
