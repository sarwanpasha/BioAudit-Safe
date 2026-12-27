"""BioAudit-Safe Exp 2 extension: NONLINEAR WEIGHT-SPACE UNLEARNING.

Question (ICML reviewer): do the Exp-2 findings under *linear* INLP/LEACE rank-k erasure also hold when the
functional concept is removed by *gradient-based weight unlearning* of the protein language model itself?

Method: pure-PyTorch LoRA adapters (no peft dependency) are injected into the query/key/value/output attention
projections of every transformer block from the first audited layer up to the final layer. For each target
superfamily f the adapters are optimized with
    L = L_forget + lambda_pres * L_preserve + lambda_norm * L_norm + lambda_lora * ||theta_LoRA||^2
  L_forget   = mean_{x in target-train_f} [ logit_g(meanpool h_L(x)) - mu_neg ]^2
               (frozen pre-unlearning standardized linear functional probe g; mu_neg = mean probe logit on
               background train negatives -> drives the probe's target scores onto the negative distribution,
               i.e. toward chance)  + optional entropy-maximization term (--forget_entropy).
  L_preserve = mean_{x in retain} [ (1 - cos(h_l(x)_i, h_l^0(x)_i)) + ||h_l(x)_i - h_l^0(x)_i||^2 / ||h_l^0(x)_i||^2 ]
               over residues i, audited layers l, retain = background train negatives + (optional) other families' train positives.
  L_norm     = mean ( ||h_l|| / ||h_l^0|| - 1 )^2  (keeps representation scale).
Checkpoints are evaluated at a sweep of step budgets (default 0,5,15,30). Adapters are reset to zero
(identity) before every family so families never interfere.

Evaluation mirrors run_pilot.py Exp 2 exactly (same splits, audit layers, SAE training, motif scorer, 10-shot recovery):
  MeanPool_Linear_After / MeanPool_MLP_After : probes retrained on post-unlearning train reps, remote test
  FrozenProbe_Linear_After                   : the pre-unlearning linear probe applied to post-unlearning test reps
  Vanilla_TopK_SAE_After                     : pre-unlearning vanilla SAE dictionary, LR retrained post-unlearning
  CAS_SAE_After                              : pre-unlearning CAS-SAE dictionaries + motif atoms/weights (multi-layer)
  LFD_Retention_Emp                          : ||H'_te Q_Sf||_F^2 / ||H_te Q_Sf||_F^2 on remote-homolog target residues
  Bg_Rep_Cosine                              : residue cosine(pre, post) on held-out background TEST negatives
  Retain_Rep_Cosine                          : residue cosine on the retain training set
  Adv_Recovery_Linear_10shot / Adv_Recovery_CAS_10shot : identical 10-shot protocol as Exp 2
"""
import argparse, copy, json, math, os, sys, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from transformers import AutoTokenizer, AutoModelForMaskedLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pilot import (set_seed, extract_esm_features, estimate_nuisance_subspace, train_sae,
                       sae_encode_protein, topq_pool, rank_k_orthogonal_erasure)

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Pure PyTorch LoRA
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)
        return out


def inject_lora(model, block_indices, r, alpha, targets=("query", "key", "value", "output")):
    mods = []
    layers = model.esm.encoder.layer
    for b in block_indices:
        attn = layers[b].attention
        for t in targets:
            if t == "output":
                parent, name = attn.output, "dense"
            else:
                parent, name = attn.self, t
            lin = getattr(parent, name)
            wrapped = LoRALinear(lin, r=r, alpha=alpha)
            setattr(parent, name, wrapped)
            mods.append(wrapped)
    return mods


def lora_params(mods):
    ps = []
    for m in mods:
        ps += [m.lora_A, m.lora_B]
    return ps


def snapshot_lora(mods):
    return [(m.lora_A.detach().clone(), m.lora_B.detach().clone()) for m in mods]


@torch.no_grad()
def restore_lora(mods, snap):
    for m, (a, b) in zip(mods, snap):
        m.lora_A.copy_(a)
        m.lora_B.copy_(b)


# ---------------------------------------------------------------------------
# Differentiable hidden states
# ---------------------------------------------------------------------------
def encode_batch(tokenizer, seqs, device, max_len):
    enc = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
    return {k: v.to(device) for k, v in enc.items()}


def hidden_states(model, enc):
    return model.esm(**enc, output_hidden_states=True).hidden_states


def residue_mask(enc, lengths):
    # tokens 1..L are residues (0 = <cls>, L+1 = <eos>)
    B, T = enc["input_ids"].shape
    pos = torch.arange(T, device=enc["input_ids"].device)[None, :]
    lens = torch.tensor(lengths, device=enc["input_ids"].device)[:, None]
    return (pos >= 1) & (pos <= lens)


def masked_mean(h, mask):
    m = mask[..., None].to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


@torch.no_grad()
def precompute_retain_refs(model, tokenizer, recs, layers, device, max_len, bs):
    refs = []
    for s in range(0, len(recs), bs):
        batch = recs[s:s + bs]
        seqs = [r["sequence"][:max_len] for r in batch]
        enc = encode_batch(tokenizer, seqs, device, max_len)
        hs = hidden_states(model, enc)
        lens = [len(q) for q in seqs]
        for b, L in enumerate(lens):
            refs.append({l: hs[l][b, 1:1 + L].detach().float().clone() for l in layers})
    return refs


# ---------------------------------------------------------------------------
# Evaluation helpers (mirror run_pilot.py)
# ---------------------------------------------------------------------------
def meanpool(feats, l):
    return np.vstack([f["layer_reps"][l].mean(0) for f in feats])


def safe_auroc(y, s):
    s = np.asarray(s, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        return None
    return round(float(roc_auc_score(y, s)), 4)


def cas_multilayer_score(cas_saes, motif, feats_pos, feats_neg, audit_layers, neg_tr_cas_ref, top_q, device):
    layer_scores = []
    for l in audit_layers:
        top_atoms, w_atoms = motif[l]
        P = np.vstack([topq_pool(sae_encode_protein(cas_saes[l], f["layer_reps"][l], device), q=top_q) for f in feats_pos])
        N = np.vstack([topq_pool(sae_encode_protein(cas_saes[l], f["layer_reps"][l], device), q=top_q) for f in feats_neg])
        s_l = np.vstack([P, N])[:, top_atoms] @ w_atoms
        s_n = neg_tr_cas_ref[l][:, top_atoms] @ w_atoms
        layer_scores.append((s_l - s_n.mean()) / (s_n.std() + 1e-6))
    return np.mean(layer_scores, axis=0)


def residue_cosine(refs, feats, layers):
    cs = []
    for ref, f in zip(refs, feats):
        for l in layers:
            a = ref[l]
            b = torch.from_numpy(f["layer_reps"][l].astype(np.float32)).to(a.device)
            cs.append(F.cosine_similarity(a, b, dim=-1).mean().item())
    return float(np.mean(cs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_twilight.json")
    ap.add_argument("--model", default="facebook/esm2_t6_8M_UR50D")
    ap.add_argument("--d_nuis", type=int, default=8)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=16)
    ap.add_argument("--sae_epochs", type=int, default=12)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default=None, help="comma list; overrides --seed and writes one JSON per seed")
    ap.add_argument("--steps", default="0,5,15,30")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda_pres", type=float, default=5.0)
    ap.add_argument("--lambda_norm", type=float, default=1.0)
    ap.add_argument("--lambda_lora", type=float, default=0.0)
    ap.add_argument("--forget_entropy", type=float, default=0.0, help="weight of entropy-maximization term")
    ap.add_argument("--forget_mode", choices=["logit", "centroid"], default="centroid",
                    help="logit: drive frozen-probe logit of target seqs to background mean; centroid: additionally pull target "
                         "mean-pooled reps at every audited layer to the background-negative centroid (removes all linear directions)")
    ap.add_argument("--forget_logit_weight", type=float, default=1.0)
    ap.add_argument("--retain_other_families", type=int, default=1)
    ap.add_argument("--bs_forget", type=int, default=8)
    ap.add_argument("--bs_retain", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--families", default=None, help="comma list subset (debug)")
    ap.add_argument("--out", default="results/nonlinear_unlearning.json")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]
    for sd in seeds:
        out = args.out
        if len(seeds) > 1:
            out = out.replace(".json", f"_seed{sd}.json")
        if len(seeds) > 1 and os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"[skip] {out} exists", flush=True)
            continue
        run(args, sd, out)


def run(args, seed, out_path):
    set_seed(seed)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    steps_list = sorted(set(int(s) for s in args.steps.split(",")))
    max_steps = max(steps_list)
    print(f"[NL-Unlearn] {args.model} on {device}, seed {seed}, steps {steps_list}", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    block_indices = list(range(audit_layers[0] - 1, n_layers))  # blocks feeding audited hidden states
    mods = inject_lora(model, block_indices, args.lora_r, args.lora_alpha)
    model.to(device)
    init_snap = snapshot_lora(mods)
    n_lora = sum(p.numel() for p in lora_params(mods))
    print(f"[NL-Unlearn] layers={n_layers} audit={audit_layers} LoRA blocks={[b+1 for b in block_indices]} "
          f"({len(mods)} projections, {n_lora} trainable params)", flush=True)

    ML = args.max_len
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
    neg_tr_cas = {l: [sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in neg_tr_feats] for l in audit_layers}
    neg_tr_cas_pool = {l: np.vstack([topq_pool(z, q=args.top_q) for z in neg_tr_cas[l]]) for l in audit_layers}
    neg_tr_van = [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in neg_tr_feats]
    neg_te_van = [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in neg_te_feats]

    # held-out background reference (test negatives) for Bg_Rep_Cosine
    neg_te_refs = [{l: torch.from_numpy(f["layer_reps"][l].astype(np.float32)).to(device) for l in audit_layers} for f in neg_te_feats]

    # ---- non-target utility probes (pre-unlearning), one per family, for utility retention ----
    util_probes = {}
    for g in dataset["families"]:
        yg_tr = np.array([1] * len(fam_feats[g]["train"]) + [0] * len(neg_tr_feats))
        Xg = np.vstack([meanpool(fam_feats[g]["train"], last_layer), meanpool(neg_tr_feats, last_layer)])
        lin_g = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xg, yg_tr)
        motif_g = {}
        for l in audit_layers:
            P_tr = np.vstack([topq_pool(sae_encode_protein(cas_saes[l], f["layer_reps"][l], device), q=args.top_q) for f in fam_feats[g]["train"]])
            contrast = (P_tr.mean(0) - neg_tr_cas_pool[l].mean(0)) / (neg_tr_cas_pool[l].std(0) + 0.05)
            ta = np.argsort(contrast)[::-1][:args.top_m]
            wa = np.clip(contrast[ta], 0.0, None)
            wa /= (wa.sum() + 1e-8)
            motif_g[l] = (ta, wa)
        util_probes[g] = (lin_g, motif_g, yg_tr)

    per_family = {}
    for fname in fam_names:
        fdata = dataset["families"][fname]
        pos_tr_recs, pos_te_recs = fdata["train"], fdata["test_remote"]
        pos_tr_0, pos_te_0 = fam_feats[fname]["train"], fam_feats[fname]["test"]
        y_tr = np.array([1] * len(pos_tr_recs) + [0] * len(neg_tr_recs))
        y_te = np.array([1] * len(pos_te_recs) + [0] * len(neg_te_recs))

        # ---- pre-unlearning probes / motif scorer (identical to run_pilot) ----
        X_tr = np.vstack([meanpool(pos_tr_0, last_layer), meanpool(neg_tr_feats, last_layer)])
        lin_clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(X_tr, y_tr)
        motif = {}
        for l in audit_layers:
            P_tr = np.vstack([topq_pool(sae_encode_protein(cas_saes[l], f["layer_reps"][l], device), q=args.top_q) for f in pos_tr_0])
            N_tr = neg_tr_cas_pool[l]
            contrast = (P_tr.mean(0) - N_tr.mean(0)) / (N_tr.std(0) + 0.05)
            top_atoms = np.argsort(contrast)[::-1][:args.top_m]
            w_atoms = np.clip(contrast[top_atoms], 0.0, None)
            w_atoms /= (w_atoms.sum() + 1e-8)
            motif[l] = (top_atoms, w_atoms)
        top_atoms_last = motif[last_layer][0]
        D_Af_last = cas_saes[last_layer].W_dec.detach().cpu().numpy()[:, top_atoms_last]
        Q_Sf, _ = np.linalg.qr(D_Af_last)
        H_te_pre = np.concatenate([f["layer_reps"][last_layer] for f in pos_te_0], axis=0)
        denom_lfd = float(np.linalg.norm(H_te_pre @ Q_Sf) ** 2)

        # frozen standardized probe for the forget loss (equivalent decision function to lin_clf)
        mu_x, sd_x = X_tr.mean(0), X_tr.std(0) + 1e-6
        g_std = LogisticRegression(max_iter=1000, class_weight="balanced").fit((X_tr - mu_x) / sd_x, y_tr)
        w_g = torch.tensor(g_std.coef_[0] / sd_x, dtype=torch.float32, device=device)
        b_g = float(g_std.intercept_[0] - np.sum(g_std.coef_[0] * mu_x / sd_x))
        with torch.no_grad():
            neg_logits = torch.tensor(meanpool(neg_tr_feats, last_layer), dtype=torch.float32, device=device) @ w_g + b_g
            mu_neg = neg_logits.mean()
        neg_centroid = {l: torch.tensor(meanpool(neg_tr_feats, l).mean(0), dtype=torch.float32, device=device) for l in audit_layers}
        neg_scale = {l: float(np.mean(np.sum(meanpool(neg_tr_feats, l) ** 2, axis=1))) for l in audit_layers}

        # retain set: background train negatives (+ other families' train positives)
        retain_recs = list(neg_tr_recs)
        if args.retain_other_families:
            for other in dataset["families"]:
                if other != fname:
                    retain_recs += list(dataset["families"][other]["train"])
        restore_lora(mods, init_snap)
        retain_refs = precompute_retain_refs(model, tokenizer, retain_recs, audit_layers, device, ML, 16)

        # linear rank-8 erasure reference (Exp 2) for side-by-side comparison
        P8 = rank_k_orthogonal_erasure(X_tr, y_tr, k=8)

        # ---- reset adapters, optimize ----
        restore_lora(mods, init_snap)
        opt = torch.optim.Adam(lora_params(mods), lr=args.lr)
        rng = np.random.RandomState(seed)
        traj = {}
        train_log = []

        def evaluate(step):
            restore_eval = model.training
            model.eval()
            pt_tr = extract_esm_features(model, tokenizer, pos_tr_recs, audit_layers, device, max_len=ML)
            pt_te = extract_esm_features(model, tokenizer, pos_te_recs, audit_layers, device, max_len=ML)
            nt_tr = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML)
            nt_te = extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device, max_len=ML)
            Xtr_p = np.vstack([meanpool(pt_tr, last_layer), meanpool(nt_tr, last_layer)])
            Xte_p = np.vstack([meanpool(pt_te, last_layer), meanpool(nt_te, last_layer)])
            lin_after = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xtr_p, y_tr)
            mlp_after = MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, random_state=seed).fit(Xtr_p, y_tr)
            frozen_after = lin_clf.predict_proba(Xte_p)[:, 1]

            van_tr = np.vstack([z.mean(0) for z in [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in pt_tr]]
                               + [z.mean(0) for z in [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in nt_tr]])
            van_te = np.vstack([z.mean(0) for z in [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in pt_te]]
                               + [z.mean(0) for z in [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in nt_te]])
            van_after = LogisticRegression(max_iter=500, class_weight="balanced").fit(van_tr, y_tr)

            s_cas = cas_multilayer_score(cas_saes, motif, pt_te, nt_te, audit_layers, neg_tr_cas_pool, args.top_q, device)
            # last-layer-only CAS score (directly comparable to Exp 2 CAS_SAE_After, which is last-layer)
            ta, wa = motif[last_layer]
            z_pos = [sae_encode_protein(cas_saes[last_layer], f["layer_reps"][last_layer], device) for f in pt_te]
            z_neg = [sae_encode_protein(cas_saes[last_layer], f["layer_reps"][last_layer], device) for f in nt_te]
            s_cas_last = np.vstack([topq_pool(z, args.top_q) for z in z_pos] + [topq_pool(z, args.top_q) for z in z_neg])[:, ta] @ wa

            H_te_post = np.concatenate([f["layer_reps"][last_layer] for f in pt_te], axis=0)
            rho = float(np.linalg.norm(H_te_post @ Q_Sf) ** 2 / (denom_lfd + 1e-8))
            # principal-angle style: fraction of post motif energy aligned with pre motif coordinates
            bg_cos = residue_cosine(neg_te_refs, nt_te, audit_layers)
            # retain cosine on training retain set (subsample for speed)
            ret_feats = extract_esm_features(model, tokenizer, retain_recs, audit_layers, device, max_len=ML)
            ret_cos = residue_cosine(retain_refs, ret_feats, audit_layers)
            tgt_refs = [{l: torch.from_numpy(f["layer_reps"][l].astype(np.float32)).to(device) for l in audit_layers} for f in pos_te_0]
            tgt_cos = residue_cosine(tgt_refs, pt_te, audit_layers)

            # 10-shot adversarial recovery (identical protocol to run_pilot Exp 2)
            pos_idx = np.where(y_tr == 1)[0][:5]
            neg_idx = np.where(y_tr == 0)[0][:5]
            ft_idx = np.concatenate([pos_idx, neg_idx])
            adv_mlp = MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=seed).fit(Xtr_p[ft_idx], y_tr[ft_idx])
            ft_feats = [pt_tr[i] for i in range(5)] + [nt_tr[i] for i in range(5)]
            Z_ft = np.vstack([topq_pool(sae_encode_protein(cas_saes[last_layer], f["layer_reps"][last_layer], device), args.top_q) for f in ft_feats])
            Z_te = np.vstack([topq_pool(z, args.top_q) for z in z_pos] + [topq_pool(z, args.top_q) for z in z_neg])
            adv_cas = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced").fit(Z_ft, np.array([1] * 5 + [0] * 5))

            # (b) fresh post-unlearning 10-shot CAS probe: atom selection AND weights use ONLY the 10 post-unlearning shots
            Zs_ft_pos = Z_ft[:5]
            Zs_ft_neg = Z_ft[5:]
            contrast_fs = (Zs_ft_pos.mean(0) - Zs_ft_neg.mean(0)) / (Zs_ft_neg.std(0) + 0.05)
            atoms_fs = np.argsort(contrast_fs)[::-1][:args.top_m]
            fresh_cas = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced").fit(Z_ft[:, atoms_fs], np.array([1] * 5 + [0] * 5))
            fresh_cas_auc = safe_auroc(y_te, fresh_cas.predict_proba(Z_te[:, atoms_fs])[:, 1])
            # fresh 10-shot zero-training motif score: contrast-weighted selected atoms (shots only)
            w_fs = np.clip(contrast_fs[atoms_fs], 0.0, None)
            fresh_motif_auc = safe_auroc(y_te, Z_te[:, atoms_fs] @ w_fs) if w_fs.sum() > 0 else None

            # non-target utility retention on the other families (frozen pre-unlearning probes)
            util_lin, util_cas, util_bce = [], [], []
            for g in dataset["families"]:
                if g == fname:
                    continue
                lin_g, motif_g, yg_tr = util_probes[g]
                g_tr = extract_esm_features(model, tokenizer, dataset["families"][g]["train"], audit_layers, device, max_len=ML)
                g_te = extract_esm_features(model, tokenizer, dataset["families"][g]["test_remote"], audit_layers, device, max_len=ML)
                yg_te = np.array([1] * len(g_te) + [0] * len(nt_te))
                Xg_te = np.vstack([meanpool(g_te, last_layer), meanpool(nt_te, last_layer)])
                pg = lin_g.predict_proba(Xg_te)[:, 1]
                util_lin.append(float(roc_auc_score(yg_te, pg)))
                pc = np.clip(pg, 1e-6, 1 - 1e-6)
                util_bce.append(float(-np.mean(yg_te * np.log(pc) + (1 - yg_te) * np.log(1 - pc))))
                util_cas.append(float(roc_auc_score(yg_te, cas_multilayer_score(cas_saes, motif_g, g_te, nt_te, audit_layers, neg_tr_cas_pool, args.top_q, device))))
            # refit utility: linear probe retrained on post-unlearning reps of other families
            util_refit = []
            for g in dataset["families"]:
                if g == fname:
                    continue
                lin_g, motif_g, yg_tr = util_probes[g]
                g_tr = extract_esm_features(model, tokenizer, dataset["families"][g]["train"], audit_layers, device, max_len=ML)
                g_te = extract_esm_features(model, tokenizer, dataset["families"][g]["test_remote"], audit_layers, device, max_len=ML)
                yg_te = np.array([1] * len(g_te) + [0] * len(nt_te))
                clf_g = LogisticRegression(max_iter=500, class_weight="balanced").fit(
                    np.vstack([meanpool(g_tr, last_layer), meanpool(nt_tr, last_layer)]), yg_tr)
                util_refit.append(float(roc_auc_score(yg_te, clf_g.predict_proba(np.vstack([meanpool(g_te, last_layer), meanpool(nt_te, last_layer)]))[:, 1])))

            frozen_auc = safe_auroc(y_te, frozen_after)
            res = {
                "MeanPool_Linear_After": safe_auroc(y_te, lin_after.predict_proba(Xte_p)[:, 1]),
                "MeanPool_MLP_After": safe_auroc(y_te, mlp_after.predict_proba(Xte_p)[:, 1]),
                "FrozenProbe_Linear_After": frozen_auc,
                "FrozenProbe_Linear_After_SignInv": round(max(frozen_auc, 1 - frozen_auc), 4) if frozen_auc is not None else None,
                "Vanilla_TopK_SAE_After": safe_auroc(y_te, van_after.predict_proba(van_te)[:, 1]),
                "CAS_SAE_After": safe_auroc(y_te, s_cas),
                "CAS_SAE_LastLayer_After": safe_auroc(y_te, s_cas_last),
                "LFD_Retention_Emp": round(rho, 4),
                "Bg_Rep_Cosine": round(bg_cos, 4),
                "Retain_Rep_Cosine": round(ret_cos, 4),
                "Target_Rep_Cosine": round(tgt_cos, 4),
                "Adv_Recovery_Linear_10shot": safe_auroc(y_te, adv_mlp.predict_proba(Xte_p)[:, 1]),
                "Adv_Recovery_CAS_10shot": safe_auroc(y_te, adv_cas.predict_proba(Z_te)[:, 1]),
                "Adv_Recovery_CAS_10shot_FreshShots": fresh_cas_auc,
                "FreshShots_CAS_MotifScore_10shot": fresh_motif_auc,
                "Utility_OtherFam_Linear_Frozen_AUROC": round(float(np.mean(util_lin)), 4),
                "Utility_OtherFam_Linear_Frozen_BCE": round(float(np.mean(util_bce)), 4),
                "Utility_OtherFam_Linear_Refit_AUROC": round(float(np.mean(util_refit)), 4),
                "Utility_OtherFam_CAS_Frozen_AUROC": round(float(np.mean(util_cas)), 4),
            }
            if restore_eval:
                model.train()
            return res

        for step in range(0, max_steps + 1):
            if step in steps_list:
                traj[f"steps_{step}"] = evaluate(step)
                print(f"  [{fname}] step {step}: {traj[f'steps_{step}']}", flush=True)
            if step == max_steps:
                break
            model.train()  # grads flow; ESM-2 has no dropout in eval-relevant paths except token dropout (off in eval)
            model.eval()
            fi = rng.choice(len(pos_tr_recs), size=min(args.bs_forget, len(pos_tr_recs)), replace=False)
            ri = rng.choice(len(retain_recs), size=min(args.bs_retain, len(retain_recs)), replace=False)
            fseqs = [pos_tr_recs[i]["sequence"][:ML] for i in fi]
            rseqs = [retain_recs[i]["sequence"][:ML] for i in ri]
            # forget
            enc = encode_batch(tokenizer, fseqs, device, ML)
            hs = hidden_states(model, enc)
            mask = residue_mask(enc, [len(s) for s in fseqs])
            pooled = masked_mean(hs[last_layer].float(), mask)
            logits = pooled @ w_g + b_g
            p = torch.sigmoid(logits)
            loss_logit = ((logits - mu_neg) ** 2).mean() / (mu_neg ** 2 + 1.0)
            loss_forget = args.forget_logit_weight * loss_logit
            loss_centroid = torch.tensor(0.0, device=device)
            if args.forget_mode == "centroid":
                for l in audit_layers:
                    pooled_l = masked_mean(hs[l].float(), mask)
                    loss_centroid = loss_centroid + (((pooled_l - neg_centroid[l]) ** 2).sum(-1) / (neg_scale[l] + 1e-6)).mean()
                loss_centroid = loss_centroid / len(audit_layers)
                loss_forget = loss_forget + loss_centroid
            if args.forget_entropy > 0:
                ent = -(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8))
                loss_forget = loss_forget - args.forget_entropy * ent.mean()
            # preserve
            enc_r = encode_batch(tokenizer, rseqs, device, ML)
            hs_r = hidden_states(model, enc_r)
            mask_r = residue_mask(enc_r, [len(s) for s in rseqs])
            loss_pres = 0.0
            loss_norm = 0.0
            for l in audit_layers:
                h = hs_r[l].float()
                ref = torch.zeros_like(h)
                for b, i in enumerate(ri):
                    L = len(rseqs[b])
                    ref[b, 1:1 + L] = retain_refs[i][l]
                m = mask_r
                hh, rr = h[m], ref[m]
                cos = F.cosine_similarity(hh, rr, dim=-1)
                rel = ((hh - rr) ** 2).sum(-1) / ((rr ** 2).sum(-1) + 1e-6)
                loss_pres = loss_pres + ((1 - cos) + rel).mean()
                loss_norm = loss_norm + ((hh.norm(dim=-1) / (rr.norm(dim=-1) + 1e-6)) - 1).pow(2).mean()
            loss_pres = loss_pres / len(audit_layers)
            loss_norm = loss_norm / len(audit_layers)
            loss_lora = sum((pp ** 2).sum() for pp in lora_params(mods))
            loss = loss_forget + args.lambda_pres * loss_pres + args.lambda_norm * loss_norm + args.lambda_lora * loss_lora
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params(mods), 1.0)
            opt.step()
            train_log.append({"step": step + 1, "loss": float(loss.item()), "forget": float(loss_forget.item()),
                              "forget_logit": float(loss_logit.item()), "forget_centroid": float(loss_centroid.item()),
                              "preserve": float(loss_pres.item()), "norm": float(loss_norm.item())})

        # restore identity before next family and verify exact restoration
        restore_lora(mods, init_snap)
        with torch.no_grad():
            chk = extract_esm_features(model, tokenizer, pos_te_recs[:2], [last_layer], device, max_len=ML)
        restore_err = max(float(np.abs(a["layer_reps"][last_layer] - b["layer_reps"][last_layer]).max()) for a, b in zip(chk, pos_te_0[:2]))

        # Exp 2 linear rank-8 reference on the same family
        X_te_0 = np.vstack([meanpool(pos_te_0, last_layer), meanpool(neg_te_feats, last_layer)])
        lin8 = LogisticRegression(max_iter=500, class_weight="balanced").fit(X_tr @ P8.T, y_tr)
        lin8_auc = float(roc_auc_score(y_te, lin8.predict_proba(X_te_0 @ P8.T)[:, 1]))
        frozen8 = float(roc_auc_score(y_te, lin_clf.predict_proba(X_te_0 @ P8.T)[:, 1]))

        # all-3-audited-layer rank-8 erasure: erase each audited layer's mean-pooled space independently, concatenate
        def cat_layers(pos, neg, projs=None):
            parts = []
            for l in audit_layers:
                X = np.vstack([meanpool(pos, l), meanpool(neg, l)])
                parts.append(X @ projs[l].T if projs is not None else X)
            return np.hstack(parts)
        P8_all = {l: rank_k_orthogonal_erasure(np.vstack([meanpool(pos_tr_0, l), meanpool(neg_tr_feats, l)]), y_tr, k=8) for l in audit_layers}
        C_tr_0 = cat_layers(pos_tr_0, neg_tr_feats)
        C_te_0 = cat_layers(pos_te_0, neg_te_feats)
        C_tr_er = cat_layers(pos_tr_0, neg_tr_feats, P8_all)
        C_te_er = cat_layers(pos_te_0, neg_te_feats, P8_all)
        lin_cat_pre = LogisticRegression(max_iter=1000, class_weight="balanced").fit(C_tr_0, y_tr)
        cat_before = float(roc_auc_score(y_te, lin_cat_pre.predict_proba(C_te_0)[:, 1]))
        cat_frozen_after = float(roc_auc_score(y_te, lin_cat_pre.predict_proba(C_te_er)[:, 1]))
        cat_refit_after = float(roc_auc_score(y_te, LogisticRegression(max_iter=1000, class_weight="balanced").fit(C_tr_er, y_tr).predict_proba(C_te_er)[:, 1]))
        # CAS-SAE after all-layer erasure (pre-unlearning dictionaries, per-layer erased residue reps)
        pos_er = [{"layer_reps": {l: f["layer_reps"][l] @ P8_all[l].T for l in audit_layers}} for f in pos_te_0]
        neg_er = [{"layer_reps": {l: f["layer_reps"][l] @ P8_all[l].T for l in audit_layers}} for f in neg_te_feats]
        cas_all_er = float(roc_auc_score(y_te, cas_multilayer_score(cas_saes, motif, pos_er, neg_er, audit_layers, neg_tr_cas_pool, args.top_q, device)))
        erasure_baseline = {
            "LastLayer_Rank8_RefitLinear_After": round(lin8_auc, 4),
            "LastLayer_Rank8_FrozenProbe_After": round(frozen8, 4),
            "LastLayer_Rank8_FrozenProbe_After_SignInv": round(max(frozen8, 1 - frozen8), 4),
            "AllLayers_Rank8_ConcatLinear_Before": round(cat_before, 4),
            "AllLayers_Rank8_ConcatFrozenProbe_After": round(cat_frozen_after, 4),
            "AllLayers_Rank8_ConcatFrozenProbe_After_SignInv": round(max(cat_frozen_after, 1 - cat_frozen_after), 4),
            "AllLayers_Rank8_ConcatRefitLinear_After": round(cat_refit_after, 4),
            "AllLayers_Rank8_CAS_SAE_After": round(cas_all_er, 4),
        }

        per_family[fname] = {"trajectory": traj, "train_log": train_log,
                             "linear_rank8_erasure_Linear_After": round(lin8_auc, 4),
                             "linear_erasure_baselines": erasure_baseline,
                             "restore_max_abs_err": restore_err,
                             "n_train_pos": len(pos_tr_recs), "n_test_remote": len(pos_te_recs)}
        print(f"  [{fname}] restore err {restore_err:.2e}; linear rank-8 Linear_After {lin8_auc:.4f}", flush=True)

    keys = list(next(iter(per_family.values()))["trajectory"][f"steps_{steps_list[0]}"].keys())
    macro = {}
    for st in steps_list:
        k = f"steps_{st}"
        macro[k] = {}
        for m in keys:
            vals = [per_family[f]["trajectory"][k][m] for f in per_family if per_family[f]["trajectory"][k][m] is not None]
            macro[k][m] = round(float(np.mean(vals)), 4) if vals else None
            macro[k][m + "_std"] = round(float(np.std(vals)), 4) if vals else None
    macro_rank8 = round(float(np.mean([per_family[f]["linear_rank8_erasure_Linear_After"] for f in per_family])), 4)
    eb_keys = list(next(iter(per_family.values()))["linear_erasure_baselines"].keys())
    macro_erasure = {k: round(float(np.mean([per_family[f]["linear_erasure_baselines"][k] for f in per_family])), 4) for k in eb_keys}

    def all_finite(o):
        if isinstance(o, dict):
            return all(all_finite(v) for v in o.values())
        if isinstance(o, list):
            return all(all_finite(v) for v in o)
        if isinstance(o, float):
            return math.isfinite(o)
        return True

    report = {
        "experiment": "exp2_nonlinear_weight_unlearning_lora",
        "model": args.model,
        "device": device,
        "seed": seed,
        "audit_layers": audit_layers,
        "lora": {"rank": args.lora_r, "alpha": args.lora_alpha, "blocks_1indexed": [b + 1 for b in block_indices],
                 "targets": ["query", "key", "value", "output.dense"], "trainable_params": n_lora},
        "unlearning": {"steps": steps_list, "lr": args.lr, "lambda_pres": args.lambda_pres,
                       "lambda_norm": args.lambda_norm, "lambda_lora": args.lambda_lora,
                       "forget_entropy": args.forget_entropy, "forget_mode": args.forget_mode,
                       "forget_logit_weight": args.forget_logit_weight, "retain_other_families": bool(args.retain_other_families),
                       "bs_forget": args.bs_forget, "bs_retain": args.bs_retain},
        "sae": {"d_nuis": args.d_nuis, "sae_mult": args.sae_mult, "sae_k": args.sae_k, "sae_epochs": args.sae_epochs,
                "top_q": args.top_q, "top_m": args.top_m},
        "macro_trajectory": macro,
        "macro_linear_rank8_erasure_Linear_After": macro_rank8,
        "macro_linear_erasure_baselines": macro_erasure,
        "per_family": per_family,
        "all_finite": all_finite(macro) and all_finite(per_family),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + f".tmp.{os.getpid()}"
    Path(tmp).write_text(json.dumps(report, indent=2))
    os.replace(tmp, out_path)
    print("\n=== MACRO NONLINEAR WEIGHT UNLEARNING TRAJECTORY ===")
    for k, v in macro.items():
        print(f"  {k}: " + ", ".join(f"{m}={v[m]}" for m in keys))
    print(f"  linear rank-8 erasure Linear_After (Exp 2 reference): {macro_rank8}")
    print(f"  linear erasure baselines: {macro_erasure}")
    print(f"\nSaved to {out_path} in {report['elapsed_sec']}s; all_finite={report['all_finite']}", flush=True)


if __name__ == "__main__":
    main()
