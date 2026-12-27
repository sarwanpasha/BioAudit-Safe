"""BioAudit-Safe: Rigorous Matched-Baseline, 2x2x3 Factorial Ablation, and
Statistical-Uncertainty Evaluation Suite (Exp 1 & Exp 3).

Supports both the original twilight benchmark (bioaudit_uniprot_twilight.json)
and expanded hard-negative benchmarks (e.g. bioaudit_uniprot_expanded_v2.json)
via --data, plus CPU (esm2_t6_8M_UR50D) and TACC Vista GH200 GPU (esm2_t33_650M_UR50D).

Exp 1 (Remote-Homolog Detection — exact same split & 3 audit layers):
  - Profile_HMM_pyhmmer: 2-round HMMER3 profile HMM from train positives (pyhmmer; BLOSUM62 PSSM fallback)
  - ESM_kNN_Raw / ESM_kNN_Projected: 3-layer L2-norm cosine k-NN retrieval (k=5)
  - Raw_Topq_MIL_Probe / Proj_Topq_MIL_Probe: SAE-free matched 3-layer iterative Top-q MIL linear probe
  - Vanilla_SAE_Topq: matched 3-layer Vanilla TopK SAE + Top-q pooling
  - CAS_SAE_Contrastive & CAS_SAE_LR: full 3-layer nuisance-orthogonalized TopK SAE + Top-q
  - Full 2x2x3 Factorial Ablation: projection {off, on} x pooling {mean, topq} x rep {raw, pca, sae}
  - Metrics: AUROC, AUPRC, Sens@1%FPR, Sens@5%FPR with 1,000-draw stratified bootstrap 95% CIs
  - Evaluates on both standard negatives and hard-matched negatives (if present in JSON)

Exp 3 (Active-Site Attribution — exact same annotated remote-homolog proteins):
  - RepNorm_Pos (+||h||_2) and RepNorm_Flipped (-||h||_2)
  - AA_Propensity (zero-residue-label sequence AA log-odds from train pos vs neg)
  - LinearProbe_Saliency & Proj_Topq_MIL_Saliency
  - Vanilla_SAE_Topq (matched 3-layer)
  - CAS_SAE_PureSAE (alpha=1.0, beta=0.0), CAS_SAE_OrthEnergyOnly (alpha=0.0, beta=1.0), CAS_SAE_Full (0.55/0.45)
  - Metrics: Residue AUROC, AUPRC, Top-10% Enrichment, Precision@10 with 1,000-draw protein-clustered bootstrap 95% CIs
"""
import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForMaskedLM, AutoTokenizer

try:
    import pyhmmer
    HAS_PYHMMER = True
except ImportError:
    pyhmmer = None
    HAS_PYHMMER = False

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Fast Exact Metrics & Stratified / Protein-Clustered Bootstrap 95% CIs
# ---------------------------------------------------------------------------
def fast_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    u = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def fast_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0 or n_pos == len(y_true):
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def sens_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    if int((y_true == 1).sum()) == 0 or int((y_true == 0).sum()) == 0:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = fpr <= target_fpr + 1e-12
    return float(tpr[valid].max()) if np.any(valid) else 0.0


def bootstrap_exp1_metrics(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, rng=None):
    """Return point estimates, 95% CIs, and raw bootstrap arrays for macro CI propagation (vectorized)."""
    if rng is None:
        rng = np.random.default_rng(42)
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)

    pt_auroc = float(roc_auc_score(y_true, y_score))
    pt_auprc = float(average_precision_score(y_true, y_score))
    pt_s1 = sens_at_fpr(y_true, y_score, 0.01)
    pt_s5 = sens_at_fpr(y_true, y_score, 0.05)

    pos_scores = y_score[y_true == 1]
    neg_scores = y_score[y_true == 0]
    n_pos, n_neg = len(pos_scores), len(neg_scores)

    pos_b = pos_scores[rng.integers(0, n_pos, size=(n_boot, n_pos))]  # [B, n_pos]
    neg_b = neg_scores[rng.integers(0, n_neg, size=(n_boot, n_neg))]  # [B, n_neg]

    # Exact vectorized Mann-Whitney U AUROC (handles ties with 0.5)
    # Using sorted neg_b + searchsorted per draw is O(B * (n_neg log n_neg + n_pos log n_neg))
    neg_sorted = np.sort(neg_b, axis=1)
    b_auroc = np.empty(n_boot, dtype=np.float64)
    b_auprc = np.empty(n_boot, dtype=np.float64)
    b_s1 = np.empty(n_boot, dtype=np.float64)
    b_s5 = np.empty(n_boot, dtype=np.float64)

    y_boot = np.concatenate([np.ones(n_pos, dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
    # Threshold indices for Sens@1%FPR and Sens@5%FPR: at most floor(fpr * n_neg) false positives allowed
    k1 = int(math.floor(0.01 * n_neg))
    k5 = int(math.floor(0.05 * n_neg))

    for b in range(n_boot):
        ns = neg_sorted[b]
        ps = pos_b[b]
        lt = np.searchsorted(ns, ps, side="left")
        le = np.searchsorted(ns, ps, side="right")
        b_auroc[b] = float((lt.sum() + 0.5 * (le - lt).sum()) / (n_pos * n_neg))

        # Exact Sens@FPR: strictly greater than the (n_neg - k)-th largest negative
        t1 = ns[n_neg - 1 - k1] if k1 < n_neg else -np.inf
        t5 = ns[n_neg - 1 - k5] if k5 < n_neg else -np.inf
        b_s1[b] = float((ps > t1).mean())
        b_s5[b] = float((ps > t5).mean())

        # Exact Average Precision via descending sort
        sb = np.concatenate([ps, ns])
        order = np.argsort(-sb, kind="mergesort")
        ys = y_boot[order]
        tp = np.cumsum(ys)
        prec = tp / np.arange(1, len(ys) + 1, dtype=np.float64)
        b_auprc[b] = float(prec[ys == 1].sum() / n_pos)

    def ci95(arr):
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    summary = {
        "auroc": round(pt_auroc, 4),
        "auroc_ci95": ci95(b_auroc),
        "auprc": round(pt_auprc, 4),
        "auprc_ci95": ci95(b_auprc),
        "sens_at_1pct_fpr": round(pt_s1, 4),
        "sens_at_1pct_fpr_ci95": ci95(b_s1),
        "sens_at_5pct_fpr": round(pt_s5, 4),
        "sens_at_5pct_fpr_ci95": ci95(b_s5),
    }
    draws = {"auroc": b_auroc, "auprc": b_auprc, "sens_at_1pct_fpr": b_s1, "sens_at_5pct_fpr": b_s5}
    return summary, draws


def bootstrap_protein_clustered(values: list[float], n_boot: int = 1000, rng=None):
    """Protein-clustered bootstrap over per-protein metric values within a family."""
    if rng is None:
        rng = np.random.default_rng(42)
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return None, None, np.full(n_boot, np.nan)
    pt = float(arr.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    draws = arr[idx].mean(axis=1)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return round(pt, 4), [round(float(lo), 4), round(float(hi), 4)], draws


# ---------------------------------------------------------------------------
# 2. Feature Extraction & Core Nuisance-Orthogonal TopK SAE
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
                layer_reps[l] = out.hidden_states[l][b_idx, 1:1 + L].float().cpu().numpy()
            results.append({"layer_reps": layer_reps, "length": L})
    return results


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


def project_orth_np(H: np.ndarray, U_nuis: np.ndarray | None) -> np.ndarray:
    if U_nuis is None:
        return H
    return H - (H @ U_nuis) @ U_nuis.T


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


def topq_pool(Z: np.ndarray, q: int = 8) -> np.ndarray:
    L = Z.shape[0]
    q_eff = min(q, L)
    part = np.partition(Z, L - q_eff, axis=0)[L - q_eff:]
    return part.mean(axis=0)


def topq_pool_signed(H: np.ndarray, q: int = 8) -> np.ndarray:
    """Two-sided Top-q pooling for signed features (Raw/PCA) so negative motifs are not handicapped."""
    pos_part = topq_pool(np.maximum(H, 0.0), q=q)
    neg_part = topq_pool(np.maximum(-H, 0.0), q=q)
    return np.concatenate([pos_part, neg_part], axis=0)


def zscore(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() + 1e-6)


# ---------------------------------------------------------------------------
# 3. Strong Matched Baselines
# ---------------------------------------------------------------------------
def profile_hmm_scores(train_pos_recs, test_recs, family_name: str):
    """True 2-round HMMER3 profile HMM via pyhmmer (fallback: AA log-odds PSSM)."""
    if HAS_PYHMMER:
        alpha = pyhmmer.easel.Alphabet.amino()
        bg = pyhmmer.plan7.Background(alpha)
        builder = pyhmmer.plan7.Builder(alpha)

        def to_dig(recs):
            out = []
            for i, r in enumerate(recs):
                seq = "".join(c if c in "ACDEFGHIKLMNPQRSTVWYBXZJUO" else "X" for c in r["sequence"].upper())
                if not seq:
                    seq = "X"
                tb = pyhmmer.easel.TextSequence(name=f"s{i}".encode(), sequence=seq)
                out.append(tb.digitize(alpha))
            return out

        tr_dig = to_dig(train_pos_recs)
        te_dig = to_dig(test_recs)
        lens = [len(r["sequence"]) for r in train_pos_recs]
        seed_idx = int(np.argsort(lens)[len(lens) // 2])
        hmm, _, _ = builder.build(tr_dig[seed_idx], bg)
        for _ in range(2):
            msa = pyhmmer.hmmer.hmmalign(hmm, tr_dig, trim=False)
            msa.name = family_name.encode()
            hmm, _, _ = builder.build_msa(msa.digitize(alpha), bg)

        scores = {f"s{i}": -100.0 for i in range(len(te_dig))}
        for hits in pyhmmer.hmmer.hmmsearch(
            hmm, te_dig, cpus=1, E=1e9, domE=1e9, F1=1.0, F2=1.0, F3=1.0, bias_filter=False
        ):
            for hit in hits:
                nm = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
                scores[nm] = float(hit.score)
        return np.array([scores[f"s{i}"] for i in range(len(te_dig))], dtype=np.float64), f"pyhmmer_{pyhmmer.__version__}"

    # Fallback: AA composition log-odds profile if pyhmmer is absent
    pos_counts = np.ones(20, dtype=np.float64)
    for r in train_pos_recs:
        for c in r["sequence"].upper():
            if c in AA_TO_IDX:
                pos_counts[AA_TO_IDX[c]] += 1.0
    pos_p = pos_counts / pos_counts.sum()
    log_w = np.log(pos_p * 20.0)
    out = []
    for r in test_recs:
        s = [log_w[AA_TO_IDX[c]] for c in r["sequence"].upper() if c in AA_TO_IDX]
        out.append(float(np.mean(s)) if s else 0.0)
    return np.array(out, dtype=np.float64), "fallback_aa_pssm"


def esm_knn_scores(pos_tr_vecs: np.ndarray, test_vecs: np.ndarray, k: int = 5) -> np.ndarray:
    """Cosine-similarity k-NN retrieval score: mean of top-k cosine similarities to train positives."""
    p_norm = pos_tr_vecs / (np.linalg.norm(pos_tr_vecs, axis=1, keepdims=True) + 1e-8)
    t_norm = test_vecs / (np.linalg.norm(test_vecs, axis=1, keepdims=True) + 1e-8)
    sim = t_norm @ p_norm.T  # [N_te, N_pos_tr]
    k_eff = min(k, sim.shape[1])
    top_sim = np.partition(sim, sim.shape[1] - k_eff, axis=1)[:, -k_eff:]
    return top_sim.mean(axis=1)


def fit_and_score_topq_mil_probe(pos_tr_reps, neg_tr_reps, test_reps_dict, q: int = 8, n_em_rounds: int = 2):
    """SAE-free instance-level iterative Top-q MIL linear probe on residue representations.

    Round 0: fit linear probe on protein mean-pooled representations.
    Rounds 1..n_em_rounds: select the top-q highest-scoring residues per protein under the
    current probe, pool those top-q residues, and refit the linear probe.
    Scoring: mean of the top-q residue logits (h_i @ w + b) per test protein.
    Returns (scores_by_split_dict, w_final) where w_final can also be used for Exp 3 saliency.
    """
    y_tr = np.array([1] * len(pos_tr_reps) + [0] * len(neg_tr_reps), dtype=np.int32)
    all_tr = pos_tr_reps + neg_tr_reps

    # Round 0: mean pool
    X_tr = np.vstack([h.mean(axis=0) for h in all_tr])
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    clf.fit(X_tr_s, y_tr)

    # Convert back to input-space weights w, b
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

    out_scores = {}
    for split_name, reps_list in test_reps_dict.items():
        sc = []
        for h in reps_list:
            res_scores = h @ w + b
            q_eff = min(q, len(res_scores))
            top_vals = np.partition(res_scores, len(res_scores) - q_eff)[-q_eff:]
            sc.append(float(top_vals.mean()))
        out_scores[split_name] = np.array(sc, dtype=np.float64)
    return out_scores, w


def fit_lr_layer_scores(X_tr: np.ndarray, y_tr: np.ndarray, X_te_dict: dict[str, np.ndarray]):
    """Standardized L2 LogisticRegression returning decision-function scores per split."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    clf.fit(X_tr_s, y_tr)
    out = {}
    for name, X_te in X_te_dict.items():
        out[name] = clf.decision_function(scaler.transform(X_te))
    w_raw = clf.coef_[0] / (scaler.scale_ + 1e-8)
    return out, w_raw


def fit_aa_propensity(pos_tr_recs, neg_tr_recs):
    """Zero-residue-label AA log-odds propensity from train positive vs negative sequences."""
    c_pos = np.ones(20, dtype=np.float64)
    c_neg = np.ones(20, dtype=np.float64)
    for r in pos_tr_recs:
        for ch in r["sequence"].upper():
            if ch in AA_TO_IDX:
                c_pos[AA_TO_IDX[ch]] += 1.0
    for r in neg_tr_recs:
        for ch in r["sequence"].upper():
            if ch in AA_TO_IDX:
                c_neg[AA_TO_IDX[ch]] += 1.0
    p_pos = c_pos / c_pos.sum()
    p_neg = c_neg / c_neg.sum()
    return np.log(p_pos / p_neg)


def score_aa_propensity(seq: str, log_odds: np.ndarray) -> np.ndarray:
    return np.array([log_odds[AA_TO_IDX[ch]] if ch in AA_TO_IDX else 0.0 for ch in seq.upper()], dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Main Evaluation Pipeline
# ---------------------------------------------------------------------------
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
    ap.add_argument("--pca_dim", type=int, default=128)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", default="results/matched_baselines_8M.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[MatchedBaselines] Loading {args.model} on {device} (pyhmmer={HAS_PYHMMER})...", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model).to(device)
    model.eval()

    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    print(f"[MatchedBaselines] {n_layers} layers -> auditing {audit_layers}", flush=True)

    neg_tr_recs = dataset["negatives"]["train"]
    neg_te_recs = dataset["negatives"].get("test") or dataset["negatives"]["test_negatives_cross_kingdom"]
    neg_tr_feats = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device)
    neg_te_feats = extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device)

    # Support optional global or per-family hard-matched negatives
    global_hard_neg_recs = (
        dataset.get("test_negatives_hard_matched")
        or dataset.get("negatives", {}).get("test_negatives_hard_matched")
        or dataset.get("negatives", {}).get("test_hard_matched")
        or dataset.get("negatives", {}).get("hard_matched_test")
    )
    global_hard_neg_feats = (
        extract_esm_features(model, tokenizer, global_hard_neg_recs, audit_layers, device)
        if global_hard_neg_recs
        else None
    )

    fam_feats = {}
    fam_hard_neg_recs = {}
    fam_hard_neg_feats = {}
    all_train_reps_by_layer = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}

    for fname, fdata in dataset["families"].items():
        tr_f = extract_esm_features(model, tokenizer, fdata["train"], audit_layers, device)
        te_f = extract_esm_features(model, tokenizer, fdata["test_remote"], audit_layers, device)
        fam_feats[fname] = {"train": tr_f, "test": te_f}
        for l in audit_layers:
            all_train_reps_by_layer[l].extend([f["layer_reps"][l] for f in tr_f])
        f_hard = fdata.get("test_negatives_hard_matched") or fdata.get("hard_negatives_test")
        if f_hard:
            fam_hard_neg_recs[fname] = f_hard
            fam_hard_neg_feats[fname] = extract_esm_features(model, tokenizer, f_hard, audit_layers, device)
        elif global_hard_neg_recs is not None:
            fam_hard_neg_recs[fname] = global_hard_neg_recs
            fam_hard_neg_feats[fname] = global_hard_neg_feats

    has_hard_neg = len(fam_hard_neg_recs) == len(dataset["families"]) and len(fam_hard_neg_recs) > 0
    eval_splits = ["standard", "hard_matched"] if has_hard_neg else ["standard"]
    print(f"[MatchedBaselines] Families={len(dataset['families'])}, eval_splits={eval_splits}", flush=True)

    # Train per-layer nuisance bases, PCAs (raw & proj), Vanilla SAEs, and CAS-SAEs
    nuis_bases, cas_saes, van_saes = {}, {}, {}
    pca_raw, pca_proj = {}, {}

    for l in audit_layers:
        print(f"[MatchedBaselines] Fitting nuisance subspace, PCA, Vanilla SAE & CAS-SAE on layer {l}...", flush=True)
        U_nuis = estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
        nuis_bases[l] = U_nuis

        X_all = np.concatenate(all_train_reps_by_layer[l], axis=0).astype(np.float32)
        if X_all.shape[0] > 40000:
            sub = np.random.choice(X_all.shape[0], 40000, replace=False)
            X_pca_fit = X_all[sub]
        else:
            X_pca_fit = X_all
        n_comp = min(args.pca_dim, X_pca_fit.shape[1], X_pca_fit.shape[0] - 1)
        pca_raw[l] = PCA(n_components=n_comp, random_state=args.seed).fit(X_pca_fit)
        pca_proj[l] = PCA(n_components=n_comp, random_state=args.seed).fit(project_orth_np(X_pca_fit, U_nuis))

        cas_saes[l] = train_sae(
            all_train_reps_by_layer[l], U_nuis,
            d_sae_mult=args.sae_mult, k=args.sae_k, epochs=args.sae_epochs,
            lambda_orth=0.5, device=device,
        )
        van_saes[l] = train_sae(
            all_train_reps_by_layer[l], None,
            d_sae_mult=args.sae_mult, k=args.sae_k, epochs=args.sae_epochs,
            lambda_orth=0.0, device=device,
        )

    # Pre-encode negative sets across all 3 layers
    neg_tr_cas = {l: [sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in neg_tr_feats] for l in audit_layers}
    neg_te_cas = {l: [sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in neg_te_feats] for l in audit_layers}
    neg_tr_van = {l: [sae_encode_protein(van_saes[l], f["layer_reps"][l], device) for f in neg_tr_feats] for l in audit_layers}
    neg_te_van = {l: [sae_encode_protein(van_saes[l], f["layer_reps"][l], device) for f in neg_te_feats] for l in audit_layers}

    global_hard_cas = (
        {l: [sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in global_hard_neg_feats] for l in audit_layers}
        if global_hard_neg_feats is not None
        else None
    )
    global_hard_van = (
        {l: [sae_encode_protein(van_saes[l], f["layer_reps"][l], device) for f in global_hard_neg_feats] for l in audit_layers}
        if global_hard_neg_feats is not None
        else None
    )

    exp1_per_family = {sp: {} for sp in eval_splits}
    exp1_boot_draws = {sp: {} for sp in eval_splits}
    exp3_per_family = {}
    exp3_boot_draws = {}
    profile_hmm_backend = None

    for fname, fdata in dataset["families"].items():
        print(f"[MatchedBaselines] Evaluating family: {fname}...", flush=True)
        pos_tr_recs, pos_te_recs = fdata["train"], fdata["test_remote"]
        pos_tr_feats, pos_te_feats = fam_feats[fname]["train"], fam_feats[fname]["test"]

        y_tr = np.array([1] * len(pos_tr_recs) + [0] * len(neg_tr_recs), dtype=np.int32)
        y_te_by_split = {
            "standard": np.array([1] * len(pos_te_recs) + [0] * len(neg_te_recs), dtype=np.int32)
        }
        neg_recs_by_split = {"standard": neg_te_recs}
        neg_feats_by_split = {"standard": neg_te_feats}

        if has_hard_neg:
            h_recs = fam_hard_neg_recs[fname]
            h_feats = fam_hard_neg_feats[fname]
            y_te_by_split["hard_matched"] = np.array([1] * len(pos_te_recs) + [0] * len(h_recs), dtype=np.int32)
            neg_recs_by_split["hard_matched"] = h_recs
            neg_feats_by_split["hard_matched"] = h_feats

        # Scores accumulator: method -> split -> score vector
        scores = {sp: {} for sp in eval_splits}

        # --- (A) Profile HMM (pyhmmer) ---
        for sp in eval_splits:
            s_hmm, backend = profile_hmm_scores(pos_tr_recs, pos_te_recs + neg_recs_by_split[sp], fname)
            profile_hmm_backend = backend
            scores[sp]["Profile_HMM_pyhmmer"] = s_hmm

        # --- (B) ESM-2 k-NN Retrieval (Raw & Projected, 3-layer mean-pooled) ---
        knn_raw_layers = {sp: [] for sp in eval_splits}
        knn_proj_layers = {sp: [] for sp in eval_splits}
        mil_raw_layers = {sp: [] for sp in eval_splits}
        mil_proj_layers = {sp: [] for sp in eval_splits}
        cas_contrast_layers = {sp: [] for sp in eval_splits}

        # 2x2x3 factorial accumulators
        fac_keys = [
            f"Fac_proj{p}_{pool}_{rep}"
            for p in (0, 1)
            for pool in ("mean", "topq")
            for rep in ("raw", "pca", "sae")
        ]
        fac_layers = {k: {sp: [] for sp in eval_splits} for k in fac_keys}

        # Per-layer artifacts for Exp 3
        exp3_artifacts = {}

        for l in audit_layers:
            U_n = nuis_bases[l]
            pos_tr_raw = [f["layer_reps"][l] for f in pos_tr_feats]
            neg_tr_raw = [f["layer_reps"][l] for f in neg_tr_feats]
            pos_te_raw = [f["layer_reps"][l] for f in pos_te_feats]

            pos_tr_orth = [project_orth_np(h, U_n) for h in pos_tr_raw]
            neg_tr_orth = [project_orth_np(h, U_n) for h in neg_tr_raw]
            pos_te_orth = [project_orth_np(h, U_n) for h in pos_te_raw]

            pos_tr_z_cas = [sae_encode_protein(cas_saes[l], h, device) for h in pos_tr_raw]
            pos_te_z_cas = [sae_encode_protein(cas_saes[l], h, device) for h in pos_te_raw]
            pos_tr_z_van = [sae_encode_protein(van_saes[l], h, device) for h in pos_tr_raw]
            pos_te_z_van = [sae_encode_protein(van_saes[l], h, device) for h in pos_te_raw]

            # Build per-split test lists
            te_raw_dict, te_orth_dict, te_cas_dict, te_van_dict = {}, {}, {}, {}
            for sp in eval_splits:
                if sp == "standard":
                    n_raw = [f["layer_reps"][l] for f in neg_te_feats]
                    n_cas = neg_te_cas[l]
                    n_van = neg_te_van[l]
                else:
                    n_raw = [f["layer_reps"][l] for f in neg_feats_by_split[sp]]
                    if global_hard_cas is not None and fam_hard_neg_feats[fname] is global_hard_neg_feats:
                        n_cas = global_hard_cas[l]
                        n_van = global_hard_van[l]
                    else:
                        n_cas = [sae_encode_protein(cas_saes[l], h, device) for h in n_raw]
                        n_van = [sae_encode_protein(van_saes[l], h, device) for h in n_raw]
                te_raw_dict[sp] = pos_te_raw + n_raw
                te_orth_dict[sp] = pos_te_orth + [project_orth_np(h, U_n) for h in n_raw]
                te_cas_dict[sp] = pos_te_z_cas + n_cas
                te_van_dict[sp] = pos_te_z_van + n_van

            # (B) ESM k-NN (raw & projected)
            X_pos_tr_raw_m = np.vstack([h.mean(0) for h in pos_tr_raw])
            X_pos_tr_orth_m = np.vstack([h.mean(0) for h in pos_tr_orth])
            for sp in eval_splits:
                X_te_raw_m = np.vstack([h.mean(0) for h in te_raw_dict[sp]])
                X_te_orth_m = np.vstack([h.mean(0) for h in te_orth_dict[sp]])
                knn_raw_layers[sp].append(esm_knn_scores(X_pos_tr_raw_m, X_te_raw_m, k=5))
                knn_proj_layers[sp].append(esm_knn_scores(X_pos_tr_orth_m, X_te_orth_m, k=5))

            # (C) Instance-level Top-q MIL Linear Probes (SAE-free matched baseline!)
            mil_raw_sc, w_mil_raw = fit_and_score_topq_mil_probe(pos_tr_raw, neg_tr_raw, te_raw_dict, q=args.top_q)
            mil_proj_sc, w_mil_proj = fit_and_score_topq_mil_probe(pos_tr_orth, neg_tr_orth, te_orth_dict, q=args.top_q)
            for sp in eval_splits:
                mil_raw_layers[sp].append(zscore(mil_raw_sc[sp]))
                mil_proj_layers[sp].append(zscore(mil_proj_sc[sp]))

            # (D) CAS-SAE Contrastive Scoring (original run_pilot.py score)
            P_tr_cas = np.vstack([topq_pool(z, q=args.top_q) for z in pos_tr_z_cas])
            N_tr_cas = np.vstack([topq_pool(z, q=args.top_q) for z in neg_tr_cas[l]])
            contrast = (P_tr_cas.mean(0) - N_tr_cas.mean(0)) / (N_tr_cas.std(0) + 0.05)
            top_atoms = np.argsort(contrast)[::-1][:args.top_m]
            w_atoms = np.clip(contrast[top_atoms], 0.0, None)
            w_atoms /= (w_atoms.sum() + 1e-8)
            s_n = N_tr_cas[:, top_atoms] @ w_atoms
            for sp in eval_splits:
                Z_te_tq = np.vstack([topq_pool(z, q=args.top_q) for z in te_cas_dict[sp]])
                s_l = Z_te_tq[:, top_atoms] @ w_atoms
                cas_contrast_layers[sp].append((s_l - s_n.mean()) / (s_n.std() + 1e-6))

            # (E) Full 2x2x3 Factorial Ablation (projection x pooling x representation)
            # Prepare representation lists for raw, pca, sae under proj=0 and proj=1
            rep_bundles = {
                (0, "raw"): (pos_tr_raw + neg_tr_raw, te_raw_dict, True),
                (1, "raw"): (pos_tr_orth + neg_tr_orth, te_orth_dict, True),
                (0, "pca"): (
                    [pca_raw[l].transform(h) for h in (pos_tr_raw + neg_tr_raw)],
                    {sp: [pca_raw[l].transform(h) for h in te_raw_dict[sp]] for sp in eval_splits},
                    True,
                ),
                (1, "pca"): (
                    [pca_proj[l].transform(h) for h in (pos_tr_orth + neg_tr_orth)],
                    {sp: [pca_proj[l].transform(h) for h in te_orth_dict[sp]] for sp in eval_splits},
                    True,
                ),
                (0, "sae"): (pos_tr_z_van + neg_tr_van[l], te_van_dict, False),
                (1, "sae"): (pos_tr_z_cas + neg_tr_cas[l], te_cas_dict, False),
            }

            w_van_tq_l = None
            w_cas_tq_l = None
            w_raw_mean_l = None

            for (p_flag, rep_name), (tr_list, te_dict, is_signed) in rep_bundles.items():
                for pool_name in ("mean", "topq"):
                    if pool_name == "mean":
                        X_tr_f = np.vstack([h.mean(0) for h in tr_list])
                        X_te_f = {sp: np.vstack([h.mean(0) for h in te_dict[sp]]) for sp in eval_splits}
                    else:
                        pool_fn = (lambda h: topq_pool_signed(h, q=args.top_q)) if is_signed else (lambda h: topq_pool(h, q=args.top_q))
                        X_tr_f = np.vstack([pool_fn(h) for h in tr_list])
                        X_te_f = {sp: np.vstack([pool_fn(h) for h in te_dict[sp]]) for sp in eval_splits}
                    sc_dict, w_f = fit_lr_layer_scores(X_tr_f, y_tr, X_te_f)
                    fk = f"Fac_proj{p_flag}_{pool_name}_{rep_name}"
                    for sp in eval_splits:
                        fac_layers[fk][sp].append(zscore(sc_dict[sp]))
                    if p_flag == 0 and pool_name == "topq" and rep_name == "sae":
                        w_van_tq_l = w_f
                    if p_flag == 1 and pool_name == "topq" and rep_name == "sae":
                        w_cas_tq_l = w_f
                    if p_flag == 0 and pool_name == "mean" and rep_name == "raw":
                        w_raw_mean_l = w_f

            exp3_artifacts[l] = {
                "pos_te_z_cas": pos_te_z_cas,
                "pos_te_z_van": pos_te_z_van,
                "pos_te_orth": pos_te_orth,
                "w_cas_tq": w_cas_tq_l,
                "w_van_tq": w_van_tq_l,
                "w_mil_proj": w_mil_proj,
                "w_raw_mean": w_raw_mean_l,
            }

        # Aggregate 3-layer scores
        for sp in eval_splits:
            scores[sp]["ESM_kNN_Raw"] = np.mean(knn_raw_layers[sp], axis=0)
            scores[sp]["ESM_kNN_Projected"] = np.mean(knn_proj_layers[sp], axis=0)
            scores[sp]["Raw_Topq_MIL_Probe"] = np.mean(mil_raw_layers[sp], axis=0)
            scores[sp]["Proj_Topq_MIL_Probe"] = np.mean(mil_proj_layers[sp], axis=0)
            scores[sp]["Vanilla_SAE_Topq"] = np.mean(fac_layers["Fac_proj0_topq_sae"][sp], axis=0)
            scores[sp]["CAS_SAE_Contrastive"] = np.mean(cas_contrast_layers[sp], axis=0)
            scores[sp]["CAS_SAE_LR"] = np.mean(fac_layers["Fac_proj1_topq_sae"][sp], axis=0)
            for fk in fac_keys:
                scores[sp][fk] = np.mean(fac_layers[fk][sp], axis=0)

        # Compute Exp 1 metrics + 1,000-draw stratified bootstrap CIs
        for sp in eval_splits:
            y_te = y_te_by_split[sp]
            exp1_per_family[sp][fname] = {
                "n_train_pos": len(pos_tr_recs),
                "n_test_pos": len(pos_te_recs),
                "n_test_neg": int((y_te == 0).sum()),
                "methods": {},
            }
            exp1_boot_draws[sp][fname] = {}
            for m_idx, (mname, mscore) in enumerate(scores[sp].items()):
                rng_m = np.random.default_rng(args.seed + 1000 * m_idx)
                summ, draws = bootstrap_exp1_metrics(y_te, mscore, n_boot=args.n_boot, rng=rng_m)
                exp1_per_family[sp][fname]["methods"][mname] = summ
                exp1_boot_draws[sp][fname][mname] = draws

        # --- Exp 3: Fair Active-Site Attribution Baselines ---
        aa_log_odds = fit_aa_propensity(pos_tr_recs, neg_tr_recs)
        exp3_methods = [
            "RepNorm_Pos",
            "RepNorm_Flipped",
            "AA_Propensity",
            "LinearProbe_Saliency",
            "Proj_Topq_MIL_Saliency",
            "Vanilla_SAE_Topq",
            "CAS_SAE_PureSAE",
            "CAS_SAE_OrthEnergyOnly",
            "CAS_SAE_Full",
        ]
        per_prot_metrics = {
            m: {"auroc": [], "auprc": [], "top10_enrich": [], "prec_at_10": []}
            for m in exp3_methods
        }

        for idx_p, (rec, feat) in enumerate(zip(pos_te_recs, pos_te_feats)):
            L = feat["length"]
            sites = [s for s in rec.get("functional_sites", []) if 0 <= s < L]
            if len(sites) == 0 or len(sites) >= L - 1:
                continue
            y_res = np.zeros(L, dtype=np.int32)
            y_res[sites] = 1

            h_last = feat["layer_reps"][last_layer]
            norm_last = np.linalg.norm(h_last, axis=1)
            h_last_orth = exp3_artifacts[last_layer]["pos_te_orth"][idx_p]
            orth_energy = np.linalg.norm(h_last_orth, axis=1)

            cas_pure = np.mean(
                [zscore(exp3_artifacts[l]["pos_te_z_cas"][idx_p] @ exp3_artifacts[l]["w_cas_tq"]) for l in audit_layers],
                axis=0,
            )
            van_sae = np.mean(
                [zscore(exp3_artifacts[l]["pos_te_z_van"][idx_p] @ exp3_artifacts[l]["w_van_tq"]) for l in audit_layers],
                axis=0,
            )
            mil_proj_sal = np.mean(
                [zscore(exp3_artifacts[l]["pos_te_orth"][idx_p] @ exp3_artifacts[l]["w_mil_proj"]) for l in audit_layers],
                axis=0,
            )
            lin_sal = h_last @ exp3_artifacts[last_layer]["w_raw_mean"]
            aa_sal = score_aa_propensity(rec["sequence"][:L], aa_log_odds)
            cas_full = 0.55 * zscore(cas_pure) + 0.45 * zscore(orth_energy)

            attr_map = {
                "RepNorm_Pos": norm_last,
                "RepNorm_Flipped": -norm_last,
                "AA_Propensity": aa_sal,
                "LinearProbe_Saliency": lin_sal,
                "Proj_Topq_MIL_Saliency": mil_proj_sal,
                "Vanilla_SAE_Topq": van_sae,
                "CAS_SAE_PureSAE": cas_pure,
                "CAS_SAE_OrthEnergyOnly": orth_energy,
                "CAS_SAE_Full": cas_full,
            }

            k10 = max(1, int(math.ceil(0.10 * L)))
            k_p10 = min(10, L)
            base_rate = len(sites) / L

            for mname, arr in attr_map.items():
                per_prot_metrics[mname]["auroc"].append(float(roc_auc_score(y_res, arr)))
                per_prot_metrics[mname]["auprc"].append(float(average_precision_score(y_res, arr)))
                top10_idx = np.argsort(arr)[::-1][:k10]
                per_prot_metrics[mname]["top10_enrich"].append(float(y_res[top10_idx].mean() / base_rate))
                p10_idx = np.argsort(arr)[::-1][:k_p10]
                per_prot_metrics[mname]["prec_at_10"].append(float(y_res[p10_idx].mean()))

        n_ann = len(per_prot_metrics["CAS_SAE_Full"]["auroc"])
        exp3_per_family[fname] = {"n_annotated_remote": n_ann, "methods": {}}
        exp3_boot_draws[fname] = {}
        for m_idx, mname in enumerate(exp3_methods):
            exp3_per_family[fname]["methods"][mname] = {}
            exp3_boot_draws[fname][mname] = {}
            for k_idx, metric_k in enumerate(["auroc", "auprc", "top10_enrich", "prec_at_10"]):
                rng_e3 = np.random.default_rng(args.seed + 5000 + 100 * m_idx + k_idx)
                pt, ci, draws = bootstrap_protein_clustered(per_prot_metrics[mname][metric_k], n_boot=args.n_boot, rng=rng_e3)
                exp3_per_family[fname]["methods"][mname][metric_k] = pt
                exp3_per_family[fname]["methods"][mname][f"{metric_k}_ci95"] = ci
                exp3_boot_draws[fname][mname][metric_k] = draws

    # --- Macro aggregation with propagated 95% CIs ---
    fnames = list(dataset["families"].keys())
    macro_exp1 = {}
    for sp in eval_splits:
        macro_exp1[sp] = {}
        method_names = list(exp1_per_family[sp][fnames[0]]["methods"].keys())
        for mname in method_names:
            macro_exp1[sp][mname] = {}
            for mk in ["auroc", "auprc", "sens_at_1pct_fpr", "sens_at_5pct_fpr"]:
                pt = float(np.mean([exp1_per_family[sp][f]["methods"][mname][mk] for f in fnames]))
                macro_draws = np.mean([exp1_boot_draws[sp][f][mname][mk] for f in fnames], axis=0)
                lo, hi = np.nanpercentile(macro_draws, [2.5, 97.5])
                macro_exp1[sp][mname][mk] = round(pt, 4)
                macro_exp1[sp][mname][f"{mk}_ci95"] = [round(float(lo), 4), round(float(hi), 4)]

    macro_exp3 = {}
    e3_method_names = list(exp3_per_family[fnames[0]]["methods"].keys())
    valid_e3_fams = [f for f in fnames if exp3_per_family[f]["n_annotated_remote"] > 0]
    for mname in e3_method_names:
        macro_exp3[mname] = {}
        for mk in ["auroc", "auprc", "top10_enrich", "prec_at_10"]:
            pt = float(np.mean([exp3_per_family[f]["methods"][mname][mk] for f in valid_e3_fams]))
            macro_draws = np.mean([exp3_boot_draws[f][mname][mk] for f in valid_e3_fams], axis=0)
            lo, hi = np.nanpercentile(macro_draws, [2.5, 97.5])
            macro_exp3[mname][mk] = round(pt, 4)
            macro_exp3[mname][f"{mk}_ci95"] = [round(float(lo), 4), round(float(hi), 4)]

    report = {
        "script": "run_matched_baselines.py",
        "data": args.data,
        "model": args.model,
        "device": device,
        "seed": args.seed,
        "audit_layers": audit_layers,
        "profile_hmm_backend": profile_hmm_backend,
        "config": {
            "d_nuis": args.d_nuis,
            "sae_mult": args.sae_mult,
            "sae_k": args.sae_k,
            "sae_epochs": args.sae_epochs,
            "top_q": args.top_q,
            "top_m": args.top_m,
            "pca_dim": args.pca_dim,
            "n_boot": args.n_boot,
        },
        "eval_splits": eval_splits,
        "elapsed_sec": round(time.time() - t0, 1),
        "macro_exp1": macro_exp1,
        "macro_exp3": macro_exp3,
        "per_family_exp1": exp1_per_family,
        "per_family_exp3": exp3_per_family,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    print(f"\n=== MACRO EXP 1 (standard) — {args.model} (elapsed {report['elapsed_sec']}s) ===")
    for mname, vals in macro_exp1["standard"].items():
        print(
            f"  {mname:24s}: AUROC={vals['auroc']:.4f} {vals['auroc_ci95']} | "
            f"AUPRC={vals['auprc']:.4f} | S@1%={vals['sens_at_1pct_fpr']:.4f} | S@5%={vals['sens_at_5pct_fpr']:.4f}"
        )
    print(f"\n=== MACRO EXP 3 (Active-Site Attribution) — {args.model} ===")
    for mname, vals in macro_exp3.items():
        print(
            f"  {mname:24s}: AUROC={vals['auroc']:.4f} {vals['auroc_ci95']} | "
            f"AUPRC={vals['auprc']:.4f} | Top10={vals['top10_enrich']:.2f}x | P@10={vals['prec_at_10']:.4f}"
        )
    print(f"\nSaved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
