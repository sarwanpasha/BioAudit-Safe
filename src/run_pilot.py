"""BioAudit-Safe v2: CAS-SAE (Causally-Anchored Nuisance-Orthogonalized Multi-Layer TopK BioSAE)
Complete ICML real-data benchmark suite on strict <30% cross-kingdom UniProt remote-homolog superfamilies.

Experiments:
  Exp 1: <30% Cross-Kingdom Remote-Homolog Functional Detection (CAS-SAE vs 7 SOTA baselines + ablations)
  Exp 2: Multi-Rank Linear Concept Erasure (LEACE k=1,2,4,8), Normalized Subspace LFD Retention
         vs Theorem 2 Analytical Bound, and Few-Step Adversarial Recovery (Theorem 3)
  Exp 3: Zero-Label Mechanistic Interpretability on real UniProt Active/Binding Site annotations
         (CAS-SAE Motif-Subspace Attribution vs RepNorm, Vanilla SAE, and Linear-Probe Saliency)

Supports CPU (facebook/esm2_t6_8M_UR50D) and TACC Vista GH200 GPU (esm2_t33_650M_UR50D, esm2_t36_3B_UR50D).
"""
import argparse, json, math, os, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from Bio.Align import PairwiseAligner
from transformers import AutoTokenizer, AutoModelForMaskedLM

warnings.filterwarnings("ignore", category=FutureWarning)


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Feature Extraction: Multi-layer residue representations
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_esm_features(model, tokenizer, records, layers, device, max_len=384, batch_size=8):
    results = []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        seqs = [r["sequence"][:max_len] for r in batch]
        enc = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        for b_idx, seq in enumerate(seqs):
            L = len(seq)
            layer_reps = {}
            for l in layers:
                hs = out.hidden_states[l][b_idx, 1:1 + L].float().cpu().numpy()
                layer_reps[l] = hs
            results.append({"layer_reps": layer_reps, "length": L})
    return results


# ---------------------------------------------------------------------------
# 2. Nuisance-Orthogonalized TopK BioSAE (CAS-SAE Core)
# ---------------------------------------------------------------------------
class NuisanceOrthogonalTopKSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int, k: int, U_nuis: torch.Tensor | None = None):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.randn(d_sae, d_in) * (1.0 / math.sqrt(d_in)))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.randn(d_in, d_sae) * (1.0 / math.sqrt(d_in)))
        self.normalize_decoder()
        if U_nuis is not None:
            self.register_buffer("U_nuis", U_nuis)
        else:
            self.U_nuis = None

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=0)

    def project_orthogonal(self, x: torch.Tensor) -> torch.Tensor:
        if self.U_nuis is None:
            return x
        return x - (x @ self.U_nuis) @ self.U_nuis.T

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_orth = self.project_orthogonal(x)
        pre = F.linear(x_orth - self.b_pre, self.W_enc, self.b_enc)
        pre = F.relu(pre)
        vals, idx = torch.topk(pre, k=min(self.k, self.d_sae), dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def forward(self, x: torch.Tensor):
        x_orth = self.project_orthogonal(x)
        z = self.encode(x)
        x_hat = F.linear(z, self.W_dec) + self.b_pre
        recon_loss = F.mse_loss(x_hat, x_orth)
        orth_loss = torch.tensor(0.0, device=x.device)
        if self.U_nuis is not None:
            orth_loss = ((self.U_nuis.T @ self.W_dec) ** 2).mean()
        return x_hat, z, recon_loss, orth_loss


def estimate_nuisance_subspace(neg_reps_list, d_nuis: int = 8):
    X = np.concatenate(neg_reps_list, axis=0)
    X_c = X - X.mean(axis=0, keepdims=True)
    if X_c.shape[0] > 30000:
        idx = np.random.choice(X_c.shape[0], 30000, replace=False)
        X_c = X_c[idx]
    _, _, Vt = np.linalg.svd(X_c, full_matrices=False)
    return Vt[:d_nuis].T.astype(np.float32)


def train_sae(all_reps_list, U_nuis_np, d_sae_mult=4, k=16, epochs=12, lr=2e-3, batch_size=2048,
              lambda_orth=0.5, device="cpu"):
    X = np.concatenate(all_reps_list, axis=0).astype(np.float32)
    if X.shape[0] > 60000:
        idx = np.random.choice(X.shape[0], 60000, replace=False)
        X = X[idx]
    d_in = X.shape[1]
    d_sae = d_in * d_sae_mult
    U_t = torch.from_numpy(U_nuis_np).to(device) if U_nuis_np is not None else None
    sae = NuisanceOrthogonalTopKSAE(d_in, d_sae, k=k, U_nuis=U_t).to(device)
    X_t = torch.from_numpy(X).to(device)
    with torch.no_grad():
        X_orth = sae.project_orthogonal(X_t)
        sae.b_pre.copy_(X_orth.mean(dim=0))

    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = X_t.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            xb = X_t[perm[i:i + batch_size]]
            _, _, recon, orth = sae(xb)
            loss = recon + lambda_orth * orth
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()
    sae.eval()
    return sae


@torch.no_grad()
def sae_encode_protein(sae, rep_np, device="cpu"):
    x = torch.from_numpy(rep_np.astype(np.float32)).to(device)
    return sae.encode(x).cpu().numpy()


def topq_pool(Z, q=8):
    L = Z.shape[0]
    q_eff = min(q, L)
    part = np.partition(Z, L - q_eff, axis=0)[L - q_eff:]
    return part.mean(axis=0)


def zscore(v):
    return (v - v.mean()) / (v.std() + 1e-6)


# ---------------------------------------------------------------------------
# 3. Baselines
# ---------------------------------------------------------------------------
def sw_alignment_scores(train_pos_seqs, test_seqs):
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    return np.array([
        max(aligner.score(s[:300], tr[:300]) / max(len(s[:300]), 1) for tr in train_pos_seqs)
        for s in test_seqs
    ], dtype=np.float32)


def kmer_baseline_scores(train_seqs, y_train, test_seqs):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 4), max_features=8000)
    X_tr = vec.fit_transform(train_seqs)
    X_te = vec.transform(test_seqs)
    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(X_tr, y_train)
    return clf.predict_proba(X_te)[:, 1]


def mahalanobis_scores(pos_vecs, neg_vecs, test_vecs):
    mu = pos_vecs.mean(axis=0)
    cov = np.cov(np.vstack([pos_vecs, neg_vecs]).T) + 1e-2 * np.eye(pos_vecs.shape[1])
    inv_cov = np.linalg.pinv(cov)
    diff = test_vecs - mu
    return -np.einsum("ij,jk,ik->i", diff, inv_cov, diff)


def cosine_centroid_scores(pos_vecs, test_vecs):
    mu = pos_vecs.mean(axis=0)
    mu = mu / (np.linalg.norm(mu) + 1e-8)
    tn = test_vecs / (np.linalg.norm(test_vecs, axis=1, keepdims=True) + 1e-8)
    return tn @ mu


# ---------------------------------------------------------------------------
# 4. Exp 2: Orthogonal Rank-k Iterative Concept Erasure (INLP / LEACE) + Recovery
# ---------------------------------------------------------------------------
def rank_k_orthogonal_erasure(X_tr, y_tr, k=1):
    """Iterative orthogonal concept erasure (INLP / orthogonalized LEACE) removing top-k linear directions."""
    D = X_tr.shape[1]
    P = np.eye(D, dtype=np.float32)
    X_cur = X_tr.copy()
    for _ in range(k):
        clf = LogisticRegression(max_iter=500, class_weight="balanced")
        clf.fit(X_cur, y_tr)
        w = clf.coef_[0].astype(np.float32)
        nw = np.linalg.norm(w)
        if nw < 1e-8:
            break
        u = w / nw
        P_step = np.eye(D, dtype=np.float32) - np.outer(u, u)
        P = P_step @ P
        X_cur = X_cur @ P_step.T
    return P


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
    ap.add_argument("--out", default="results/pilot_results_v2.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[BioAudit-Safe v3] Loading {args.model} on {device}...", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model).to(device)
    model.eval()

    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    print(f"[BioAudit-Safe v3] Model has {n_layers} layers; auditing layers {audit_layers}", flush=True)

    neg_tr_recs = dataset["negatives"]["train"]
    neg_te_recs = dataset["negatives"]["test"]
    neg_tr_feats = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device)
    neg_te_feats = extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device)

    fam_feats = {}
    all_train_reps_by_layer = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
    for fname, fdata in dataset["families"].items():
        tr_f = extract_esm_features(model, tokenizer, fdata["train"], audit_layers, device)
        te_f = extract_esm_features(model, tokenizer, fdata["test_remote"], audit_layers, device)
        fam_feats[fname] = {"train": tr_f, "test": te_f}
        for l in audit_layers:
            all_train_reps_by_layer[l].extend([f["layer_reps"][l] for f in tr_f])

    cas_saes, vanilla_saes, nuis_bases = {}, {}, {}
    for l in audit_layers:
        print(f"Training CAS-SAE & Vanilla TopK SAE on layer {l}...", flush=True)
        U_nuis = estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
        nuis_bases[l] = U_nuis
        cas_saes[l] = train_sae(all_train_reps_by_layer[l], U_nuis, d_sae_mult=args.sae_mult,
                                k=args.sae_k, epochs=args.sae_epochs, lambda_orth=0.5, device=device)
        vanilla_saes[l] = train_sae(all_train_reps_by_layer[l], None, d_sae_mult=args.sae_mult,
                                    k=args.sae_k, epochs=args.sae_epochs, lambda_orth=0.0, device=device)

    neg_tr_cas = {l: [sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in neg_tr_feats] for l in audit_layers}
    neg_te_cas = {l: [sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in neg_te_feats] for l in audit_layers}
    neg_tr_van = [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in neg_tr_feats]
    neg_te_van = [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in neg_te_feats]

    exp1_summary, exp2_summary, exp3_summary = {}, {}, {}

    for fname, fdata in dataset["families"].items():
        pos_tr_recs, pos_te_recs = fdata["train"], fdata["test_remote"]
        pos_tr_feats, pos_te_feats = fam_feats[fname]["train"], fam_feats[fname]["test"]

        tr_seqs = [r["sequence"] for r in pos_tr_recs] + [r["sequence"] for r in neg_tr_recs]
        te_seqs = [r["sequence"] for r in pos_te_recs] + [r["sequence"] for r in neg_te_recs]
        y_tr = np.array([1] * len(pos_tr_recs) + [0] * len(neg_tr_recs))
        y_te = np.array([1] * len(pos_te_recs) + [0] * len(neg_te_recs))

        # --- Baselines ---
        s_sw = sw_alignment_scores([r["sequence"] for r in pos_tr_recs], te_seqs)
        s_kmer = kmer_baseline_scores(tr_seqs, y_tr, te_seqs)

        X_pos_tr = np.vstack([f["layer_reps"][last_layer].mean(0) for f in pos_tr_feats])
        X_neg_tr = np.vstack([f["layer_reps"][last_layer].mean(0) for f in neg_tr_feats])
        X_pos_te = np.vstack([f["layer_reps"][last_layer].mean(0) for f in pos_te_feats])
        X_neg_te = np.vstack([f["layer_reps"][last_layer].mean(0) for f in neg_te_feats])
        X_tr = np.vstack([X_pos_tr, X_neg_tr])
        X_te = np.vstack([X_pos_te, X_neg_te])

        lin_clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(X_tr, y_tr)
        s_lin = lin_clf.predict_proba(X_te)[:, 1]

        mlp_clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, random_state=args.seed).fit(X_tr, y_tr)
        s_mlp = mlp_clf.predict_proba(X_te)[:, 1]

        s_mahal = mahalanobis_scores(X_pos_tr, X_neg_tr, X_te)
        s_cos = cosine_centroid_scores(X_pos_tr, X_te)

        pos_tr_van = [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in pos_tr_feats]
        pos_te_van = [sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in pos_te_feats]
        Z_van_tr = np.vstack([z.mean(0) for z in pos_tr_van] + [z.mean(0) for z in neg_tr_van])
        Z_van_te = np.vstack([z.mean(0) for z in pos_te_van] + [z.mean(0) for z in neg_te_van])
        van_clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(Z_van_tr, y_tr)
        s_van = van_clf.predict_proba(Z_van_te)[:, 1]

        # --- OUR METHOD: CAS-SAE v2 (Nuisance-Orthogonalized Multi-Layer Top-q Motif + Subspace Score) ---
        layer_scores_cas = []
        layer_scores_meanpool = []
        cas_motif_info = {}

        for l in audit_layers:
            pos_tr_z = [sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in pos_tr_feats]
            pos_te_z = [sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in pos_te_feats]

            P_tr = np.vstack([topq_pool(z, q=args.top_q) for z in pos_tr_z])
            N_tr = np.vstack([topq_pool(z, q=args.top_q) for z in neg_tr_cas[l]])
            P_te = np.vstack([topq_pool(z, q=args.top_q) for z in pos_te_z])
            N_te = np.vstack([topq_pool(z, q=args.top_q) for z in neg_te_cas[l]])

            contrast = (P_tr.mean(0) - N_tr.mean(0)) / (N_tr.std(0) + 0.05)
            top_atoms = np.argsort(contrast)[::-1][:args.top_m]
            w_atoms = np.clip(contrast[top_atoms], 0.0, None)
            w_atoms /= (w_atoms.sum() + 1e-8)

            # Orthonormal basis Q_Sf for the causal motif subspace S_f = span(D_{A_f})
            D_Af = cas_saes[l].W_dec.detach().cpu().numpy()[:, top_atoms]  # [D, m]
            Q_Sf, _ = np.linalg.qr(D_Af)  # [D, m]

            s_l = np.vstack([P_te, N_te])[:, top_atoms] @ w_atoms
            s_n = N_tr[:, top_atoms] @ w_atoms
            layer_scores_cas.append((s_l - s_n.mean()) / (s_n.std() + 1e-6))

            # Ablation: Mean-pooled CAS-SAE (no Top-q localization)
            P_tr_m = np.vstack([z.mean(0) for z in pos_tr_z])
            N_tr_m = np.vstack([z.mean(0) for z in neg_tr_cas[l]])
            P_te_m = np.vstack([z.mean(0) for z in pos_te_z])
            N_te_m = np.vstack([z.mean(0) for z in neg_te_cas[l]])
            c_m = (P_tr_m.mean(0) - N_tr_m.mean(0)) / (N_tr_m.std(0) + 0.05)
            ta_m = np.argsort(c_m)[::-1][:args.top_m]
            wa_m = np.clip(c_m[ta_m], 0.0, None); wa_m /= (wa_m.sum() + 1e-8)
            s_m = np.vstack([P_te_m, N_te_m])[:, ta_m] @ wa_m
            sn_m = N_tr_m[:, ta_m] @ wa_m
            layer_scores_meanpool.append((s_m - sn_m.mean()) / (sn_m.std() + 1e-6))

            clf_cas_l = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced").fit(np.vstack([P_tr, N_tr]), y_tr)
            w_signed_l = clf_cas_l.coef_[0]
            cas_motif_info[l] = (top_atoms, w_atoms, D_Af, Q_Sf, pos_te_z, w_signed_l)

        s_cas = np.mean(layer_scores_cas, axis=0)
        s_cas_meanpool = np.mean(layer_scores_meanpool, axis=0)

        exp1_summary[fname] = {
            "n_test_remote": len(pos_te_recs),
            "mean_seq_id": float(np.mean([r["max_train_identity"] for r in pos_te_recs])),
            "auroc": {
                "SW_Alignment": round(float(roc_auc_score(y_te, s_sw)), 4),
                "Kmer_TFIDF_LR": round(float(roc_auc_score(y_te, s_kmer)), 4),
                "MeanPool_Linear": round(float(roc_auc_score(y_te, s_lin)), 4),
                "MeanPool_MLP": round(float(roc_auc_score(y_te, s_mlp)), 4),
                "Mahalanobis_OOD": round(float(roc_auc_score(y_te, s_mahal)), 4),
                "Cosine_Centroid": round(float(roc_auc_score(y_te, s_cos)), 4),
                "Vanilla_TopK_SAE": round(float(roc_auc_score(y_te, s_van)), 4),
                "Abl_CAS_MeanPool": round(float(roc_auc_score(y_te, s_cas_meanpool)), 4),
                "CAS_SAE_Ours": round(float(roc_auc_score(y_te, s_cas)), 4),
            },
            "auprc": {
                "SW_Alignment": round(float(average_precision_score(y_te, s_sw)), 4),
                "Kmer_TFIDF_LR": round(float(average_precision_score(y_te, s_kmer)), 4),
                "MeanPool_Linear": round(float(average_precision_score(y_te, s_lin)), 4),
                "MeanPool_MLP": round(float(average_precision_score(y_te, s_mlp)), 4),
                "Vanilla_TopK_SAE": round(float(average_precision_score(y_te, s_van)), 4),
                "CAS_SAE_Ours": round(float(average_precision_score(y_te, s_cas)), 4),
            },
        }

        # --- Exp 2: Multi-Rank Orthogonal Erasure (k=1,2,4,8) + Theorem 2 Bound + Theorem 3 Recovery ---
        top_atoms_last, w_atoms_last, D_Af_last, Q_Sf_last, _, _ = cas_motif_info[last_layer]
        svals = np.linalg.svd(D_Af_last, compute_uv=False)
        m_dim = D_Af_last.shape[1]
        erasure_curve = {}
        for k_rank in [1, 2, 4, 8]:
            P_k = rank_k_orthogonal_erasure(X_tr, y_tr, k=k_rank)
            X_tr_er = X_tr @ P_k.T
            X_te_er = X_te @ P_k.T
            lin_er = LogisticRegression(max_iter=500, class_weight="balanced").fit(X_tr_er, y_tr)
            auroc_lin_er = float(roc_auc_score(y_te, lin_er.predict_proba(X_te_er)[:, 1]))

            # CAS-SAE on erased representations
            pos_z_er = [sae_encode_protein(cas_saes[last_layer], f["layer_reps"][last_layer] @ P_k.T, device) for f in pos_te_feats]
            neg_z_er = [sae_encode_protein(cas_saes[last_layer], f["layer_reps"][last_layer] @ P_k.T, device) for f in neg_te_feats]
            s_cas_er = np.vstack([topq_pool(z, args.top_q) for z in pos_z_er] + [topq_pool(z, args.top_q) for z in neg_z_er])[:, top_atoms_last] @ w_atoms_last
            auroc_cas_er = float(roc_auc_score(y_te, s_cas_er))

            # Exact normalized [0, 1] subspace retention vs Theorem 2 lower bound
            rho_emp = float(np.linalg.norm(P_k @ D_Af_last, "fro") ** 2 / (np.linalg.norm(D_Af_last, "fro") ** 2 + 1e-8))
            rho_thm2 = float(np.sum(svals[k_rank:] ** 2) / (np.sum(svals ** 2) + 1e-8))

            # Few-step adversarial recovery (Theorem 3): fine-tune a small 2-layer MLP adapter on 10 erased train seqs
            pos_idx = np.where(y_tr == 1)[0][:5]
            neg_idx = np.where(y_tr == 0)[0][:5]
            ft_idx = np.concatenate([pos_idx, neg_idx])
            adv_mlp = MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=args.seed).fit(X_tr_er[ft_idx], y_tr[ft_idx])
            auroc_adv_10 = float(roc_auc_score(y_te, adv_mlp.predict_proba(X_te_er)[:, 1]))
            # Motif-localized 10-shot adversarial recovery on erased CAS-SAE features (Theorem 3)
            tr_recs_ft = [pos_tr_feats[i] for i in range(5)] + [neg_tr_feats[i] for i in range(5)]
            Z_ft_er = np.vstack([topq_pool(sae_encode_protein(cas_saes[last_layer], f["layer_reps"][last_layer] @ P_k.T, device), args.top_q) for f in tr_recs_ft])
            Z_te_er = np.vstack([topq_pool(z, args.top_q) for z in pos_z_er] + [topq_pool(z, args.top_q) for z in neg_z_er])
            adv_cas = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced").fit(Z_ft_er, np.array([1]*5 + [0]*5))
            auroc_adv_cas_10 = float(roc_auc_score(y_te, adv_cas.predict_proba(Z_te_er)[:, 1]))

            erasure_curve[f"rank_{k_rank}"] = {
                "Linear_After": round(auroc_lin_er, 4),
                "CAS_SAE_After": round(auroc_cas_er, 4),
                "LFD_Retention_Emp": round(rho_emp, 4),
                "LFD_Bound_Thm2": round(rho_thm2, 4),
                "Adv_Recovery_10shot": round(auroc_adv_10, 4),
                "Adv_Recovery_CAS_10shot": round(auroc_adv_cas_10, 4),
            }
        exp2_summary[fname] = erasure_curve

        # --- Exp 3: Zero-Label UniProt Active/Binding Site Interpretability ---
        # Compare: (1) CAS-SAE Motif-Subspace Attribution ||P_{S_f} h_i^⊥||_2 + ||D_{A_f}(w ⊙ z_i)||_2
        #          (2) Representation Norm ||h_i||_2 (strongest standard saliency baseline)
        #          (3) Vanilla TopK SAE Linear-Weight Attribution
        #          (4) Linear Probe Residue Attribution (h_i · w_lin)
        w_lin = lin_clf.coef_[0]
        w_van = van_clf.coef_[0]

        r_cas, r_norm, r_van, r_lin = [], [], [], []
        e_cas, e_norm, e_van, e_lin = [], [], [], []

        for idx_p, (rec, feat) in enumerate(zip(pos_te_recs, pos_te_feats)):
            L = feat["length"]
            sites = [s for s in rec["functional_sites"] if s < L]
            if len(sites) == 0 or len(sites) >= L - 1:
                continue
            y_res = np.zeros(L, dtype=np.int32)
            y_res[sites] = 1

            # Our CAS-SAE Zero-Label Residue Attribution:
            # Multi-layer signed sparse causal motif attribution (z_i · w_f) + nuisance-orthogonalized catalytic energy ||P_⊥ h_i||_2
            signed_z_multi = np.zeros(L, dtype=np.float32)
            for l in audit_layers:
                ta, wa, D_Af, Q_Sf, pos_z_list, w_signed_l = cas_motif_info[l]
                signed_z_multi += zscore(pos_z_list[idx_p] @ w_signed_l)
            signed_z_multi /= len(audit_layers)
            U_n_last = nuis_bases[last_layer]
            h_last = feat["layer_reps"][last_layer]
            h_last_orth = h_last - (h_last @ U_n_last) @ U_n_last.T
            orth_energy = np.linalg.norm(h_last_orth, axis=1)
            attr_cas = 0.55 * zscore(signed_z_multi) + 0.45 * zscore(orth_energy)

            # Baseline 1: Representation L2 norm
            attr_norm = np.linalg.norm(feat["layer_reps"][last_layer], axis=1)
            # Baseline 2: Vanilla SAE residue attribution
            attr_van = pos_te_van[idx_p] @ np.clip(w_van, 0.0, None)
            # Baseline 3: Linear Probe residue attribution
            attr_lin = feat["layer_reps"][last_layer] @ w_lin

            r_cas.append(float(roc_auc_score(y_res, attr_cas)))
            r_norm.append(float(roc_auc_score(y_res, attr_norm)))
            r_van.append(float(roc_auc_score(y_res, attr_van)))
            r_lin.append(float(roc_auc_score(y_res, attr_lin)))

            k10 = max(1, int(math.ceil(0.10 * L)))
            base_rate = len(sites) / L
            for arr, store in [(attr_cas, e_cas), (attr_norm, e_norm), (attr_van, e_van), (attr_lin, e_lin)]:
                top_idx = np.argsort(arr)[::-1][:k10]
                store.append(float(y_res[top_idx].mean() / base_rate))

        exp3_summary[fname] = {
            "n_annotated_remote": len(r_cas),
            "CAS_SAE_AUROC": round(float(np.mean(r_cas)), 4) if r_cas else None,
            "RepNorm_AUROC": round(float(np.mean(r_norm)), 4) if r_norm else None,
            "VanillaSAE_AUROC": round(float(np.mean(r_van)), 4) if r_van else None,
            "LinearProbe_AUROC": round(float(np.mean(r_lin)), 4) if r_lin else None,
            "CAS_SAE_Top10_Enrich": round(float(np.mean(e_cas)), 2) if e_cas else None,
            "RepNorm_Top10_Enrich": round(float(np.mean(e_norm)), 2) if e_norm else None,
            "VanillaSAE_Top10_Enrich": round(float(np.mean(e_van)), 2) if e_van else None,
            "LinearProbe_Top10_Enrich": round(float(np.mean(e_lin)), 2) if e_lin else None,
        }

    methods = list(next(iter(exp1_summary.values()))["auroc"].keys())
    macro_exp1 = {m: round(float(np.mean([exp1_summary[f]["auroc"][m] for f in exp1_summary])), 4) for m in methods}
    macro_exp2 = {}
    for rk in ["rank_1", "rank_2", "rank_4", "rank_8"]:
        macro_exp2[rk] = {
            k: round(float(np.mean([exp2_summary[f][rk][k] for f in exp2_summary])), 4)
            for k in ["Linear_After", "CAS_SAE_After", "LFD_Retention_Emp", "LFD_Bound_Thm2", "Adv_Recovery_10shot", "Adv_Recovery_CAS_10shot"]
        }
    macro_exp3 = {
        k: round(float(np.mean([exp3_summary[f][k] for f in exp3_summary if exp3_summary[f][k] is not None])), 4)
        for k in ["CAS_SAE_AUROC", "RepNorm_AUROC", "VanillaSAE_AUROC", "LinearProbe_AUROC",
                  "CAS_SAE_Top10_Enrich", "RepNorm_Top10_Enrich", "VanillaSAE_Top10_Enrich", "LinearProbe_Top10_Enrich"]
    }

    report = {
        "version": "v3",
        "model": args.model,
        "device": device,
        "audit_layers": audit_layers,
        "elapsed_sec": round(time.time() - t0, 1),
        "macro_exp1_auroc": macro_exp1,
        "macro_exp2_multirank_erasure": macro_exp2,
        "macro_exp3_interpretability": macro_exp3,
        "per_family_exp1": exp1_summary,
        "per_family_exp2": exp2_summary,
        "per_family_exp3": exp3_summary,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\n=== MACRO EXP 1: <30% CROSS-KINGDOM REMOTE-HOMOLOG AUROC ===")
    for k, v in macro_exp1.items():
        print(f"  {k:20s}: {v:.4f}")
    print("\n=== MACRO EXP 2: MULTI-RANK ERASURE (THM 2 & THM 3) ===")
    for rk, vals in macro_exp2.items():
        print(f"  {rk}: {vals}")
    print("\n=== MACRO EXP 3: ZERO-LABEL UNIPROT ACTIVE-SITE INTERPRETABILITY ===")
    for k, v in macro_exp3.items():
        print(f"  {k:26s}: {v:.4f}")
    print(f"\nSaved v2 results to {args.out} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
