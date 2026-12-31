"""BioAudit-Safe Round-10 Core Library (v2): Low-Memory Streaming Scaler, Batched GPU L-BFGS, LOFO Global Selection."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import run_matched_baselines as mb
from run_round7_attribution_supervised import EXP3_METRICS, protein_metrics

C_GRID_R10 = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
GAMMA_GRID_R10 = [0.0, 0.5, 1.0, 2.0]


def atomic_write_json(path: Path, obj: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp_name, str(path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def kmer_set(seq: str, k: int = 3) -> set:
    return {seq[i:i + k] for i in range(max(0, len(seq) - k + 1))}


def make_cluster_folds(seqs, n_folds: int = 5):
    """Pure-NumPy average-linkage agglomerative clustering on 3-mer Jaccard distance,
    bin-packed into n_folds balanced sequence-cluster-grouped folds.
    """
    n = len(seqs)
    n_folds = min(n_folds, n)
    if n_folds <= 1:
        idx = np.arange(n, dtype=np.int64)
        return [(idx, idx)]
    ks = [kmer_set(s, 3) for s in seqs]
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            u = len(ks[i] | ks[j])
            jac = len(ks[i] & ks[j]) / u if u > 0 else 0.0
            dist[i, j] = dist[j, i] = 1.0 - jac

    n_micro = min(n, max(n_folds, n_folds * 2))
    clusters = [[i] for i in range(n)]
    while len(clusters) > n_micro:
        best_d = 2.0
        best_pair = (0, 1)
        m = len(clusters)
        for a in range(m):
            ca = clusters[a]
            for b in range(a + 1, m):
                cb = clusters[b]
                dab = float(dist[np.ix_(ca, cb)].mean())
                if dab < best_d:
                    best_d = dab
                    best_pair = (a, b)
        a, b = best_pair
        clusters[a] = clusters[a] + clusters[b]
        clusters.pop(b)

    fold_bins = [[] for _ in range(n_folds)]
    for cl in sorted(clusters, key=len, reverse=True):
        best_b = min(range(n_folds), key=lambda b: len(fold_bins[b]))
        fold_bins[best_b].extend(cl)

    all_idx = set(range(n))
    folds = []
    for b in range(n_folds):
        va = sorted(fold_bins[b])
        tr = sorted(all_idx - set(va))
        folds.append((np.array(tr, dtype=np.int64), np.array(va, dtype=np.int64)))
    return folds


def train_full_sae(
    all_reps_list,
    U_nuis_np,
    d_sae_mult: int = 4,
    k: int = 24,
    epochs: int = 30,
    lr: float = 2e-3,
    batch_size: int = 4096,
    lambda_orth: float = 0.5,
    device: str = "cuda",
):
    """Full-data NuisanceOrthogonalTopKSAE (no 60k subsampling cap) with cosine LR."""
    X = np.concatenate(all_reps_list, axis=0).astype(np.float32)
    d_in = X.shape[1]
    d_sae = d_in * d_sae_mult
    U_t = torch.from_numpy(U_nuis_np).to(device) if U_nuis_np is not None else None
    sae = mb.NuisanceOrthogonalTopKSAE(d_in, d_sae, k=k, U_nuis=U_t).to(device)
    X_t = torch.from_numpy(X).to(device)
    del X
    with torch.no_grad():
        X_orth = sae.project_orthogonal(X_t)
        sae.b_pre.copy_(X_orth.mean(dim=0))
        del X_orth

    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)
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
        sched.step()
    del X_t, opt, sched
    sae.eval()
    return sae


@torch.no_grad()
def encode_sae_decomposed(sae, rep_np, device: str = "cuda", k_wide: int = 128):
    """Encode a protein into decomposed information-preserving channels."""
    x = torch.from_numpy(rep_np.astype(np.float32)).to(device)
    if sae.U_nuis is not None:
        x_nuis = x @ sae.U_nuis
        x_orth = x - x_nuis @ sae.U_nuis.T
    else:
        x_nuis = torch.zeros((x.shape[0], 0), dtype=torch.float32, device=device)
        x_orth = x
    pre = F.relu(F.linear(x_orth - sae.b_pre, sae.W_enc, sae.b_enc))
    d_sae = pre.shape[-1]

    k24 = min(sae.k, d_sae)
    v24, i24 = torch.topk(pre, k=k24, dim=-1)
    z24 = torch.zeros_like(pre)
    z24.scatter_(-1, i24, v24)

    kw = min(k_wide, d_sae)
    vw, iw = torch.topk(pre, k=kw, dim=-1)
    zw = torch.zeros_like(pre)
    zw.scatter_(-1, iw, vw)

    x_hat = F.linear(z24, sae.W_dec) + sae.b_pre
    resid = x_orth - x_hat
    recon_err = resid.norm(dim=-1)
    orth_e = x_orth.norm(dim=-1)
    return (
        z24.cpu().numpy().astype(np.float32),
        zw.cpu().numpy().astype(np.float32),
        x_nuis.cpu().numpy().astype(np.float32),
        resid.cpu().numpy().astype(np.float32),
        recon_err.cpu().numpy().astype(np.float64),
        orth_e.cpu().numpy().astype(np.float64),
    )


def clone_sae(sae, device="cuda"):
    new_sae = mb.NuisanceOrthogonalTopKSAE(
        sae.d_in, sae.d_sae, k=sae.k,
        U_nuis=sae.U_nuis.clone() if sae.U_nuis is not None else None,
    ).to(device)
    new_sae.load_state_dict(sae.state_dict())
    return new_sae


def finetune_task_aware_sae(
    base_sae,
    other_reps_list,
    other_y_list,
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 2048,
    lambda_orth: float = 0.5,
    lambda_site: float = 0.5,
    device: str = "cuda",
):
    sae = clone_sae(base_sae, device=device)
    sae.train()
    X_np = np.concatenate(other_reps_list, axis=0).astype(np.float32)
    y_np = np.concatenate(other_y_list, axis=0).astype(np.float32)
    X_t = torch.from_numpy(X_np).to(device)
    y_t = torch.from_numpy(y_np).to(device)
    del X_np, y_np
    n_pos = float((y_t == 1).sum().item())
    n_neg = float((y_t == 0).sum().item())
    pos_w = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)

    aux_head = nn.Linear(sae.d_sae, 1).to(device)
    nn.init.zeros_(aux_head.weight)
    nn.init.zeros_(aux_head.bias)

    opt = torch.optim.Adam(list(sae.parameters()) + list(aux_head.parameters()), lr=lr)
    n = X_t.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = X_t[idx]
            yb = y_t[idx]
            _, z, recon, orth = sae(xb)
            logits = aux_head(torch.log1p(z)).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w)
            loss = recon + lambda_orth * orth + lambda_site * bce
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()

    del X_t, y_t, aux_head, opt
    sae.eval()
    return sae


class TaskAwareDenseAdapter(nn.Module):
    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_in)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.relu(self.fc1(self.norm(x))))


def train_task_aware_dense_adapter(
    other_reps_list,
    other_y_list,
    d_hidden_mult: int = 2,
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 2048,
    device: str = "cuda",
):
    X_np = np.concatenate(other_reps_list, axis=0).astype(np.float32)
    y_np = np.concatenate(other_y_list, axis=0).astype(np.float32)
    d_in = X_np.shape[1]
    adapter = TaskAwareDenseAdapter(d_in, d_in * d_hidden_mult).to(device)
    aux_head = nn.Linear(d_in, 1).to(device)
    nn.init.zeros_(aux_head.weight)
    nn.init.zeros_(aux_head.bias)

    X_t = torch.from_numpy(X_np).to(device)
    y_t = torch.from_numpy(y_np).to(device)
    del X_np, y_np
    n_pos = float((y_t == 1).sum().item())
    n_neg = float((y_t == 0).sum().item())
    pos_w = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)

    opt = torch.optim.Adam(list(adapter.parameters()) + list(aux_head.parameters()), lr=lr, weight_decay=1e-4)
    n = X_t.shape[0]
    adapter.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = X_t[idx]
            yb = y_t[idx]
            h = adapter(xb)
            logits = aux_head(h).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()

    del X_t, y_t, aux_head, opt
    adapter.eval()
    return adapter


@torch.no_grad()
def apply_dense_adapter(adapter, rep_np, device: str = "cuda"):
    x = torch.from_numpy(rep_np.astype(np.float32)).to(device)
    return adapter(x).cpu().numpy().astype(np.float32)


class BlockScaler:
    """Streaming block-wise feature scaler (zero full-matrix vstack during fit):
      - 'sparse_rms': log1p(max(x,0)) / sqrt(mean(x^2) + floor^2)
      - 'standard': (x - mean) / std with std floor
    """
    def __init__(self, block_specs):
        self.block_specs = block_specs
        self.params = []

    def fit_iter(self, X_iter):
        n_total = 0
        sums = [np.zeros(dim, dtype=np.float64) for dim, _, _ in self.block_specs]
        sq_sums = [np.zeros(dim, dtype=np.float64) for dim, _, _ in self.block_specs]
        for X in X_iter:
            n_total += X.shape[0]
            off = 0
            for bi, (dim, mode, _) in enumerate(self.block_specs):
                blk = X[:, off:off + dim]
                if mode == "sparse_rms":
                    bp = np.log1p(np.maximum(blk, 0.0)).astype(np.float64, copy=False)
                    sq_sums[bi] += (bp * bp).sum(axis=0)
                elif mode == "standard":
                    bf = blk.astype(np.float64, copy=False)
                    sums[bi] += bf.sum(axis=0)
                    sq_sums[bi] += (bf * bf).sum(axis=0)
                else:
                    raise ValueError(f"Unknown mode: {mode}")
                off += dim

        self.params = []
        denom = max(n_total, 1)
        for bi, (dim, mode, floor) in enumerate(self.block_specs):
            if mode == "sparse_rms":
                rms = np.sqrt(sq_sums[bi] / denom + floor * floor).astype(np.float32)[None, :]
                self.params.append((None, rms))
            else:
                mu = (sums[bi] / denom).astype(np.float32)[None, :]
                var = np.maximum(sq_sums[bi] / denom - (sums[bi] / denom) ** 2, 0.0)
                sd = np.sqrt(var).astype(np.float32)[None, :]
                sd = np.where(sd < floor, 1.0, sd).astype(np.float32)
                self.params.append((mu, sd))
        return self

    def fit(self, X_list):
        return self.fit_iter(X_list)

    def transform_one(self, X: np.ndarray) -> np.ndarray:
        out = np.empty_like(X, dtype=np.float32)
        off = 0
        for (dim, mode, _), (mu, sd) in zip(self.block_specs, self.params):
            blk = X[:, off:off + dim].astype(np.float32, copy=False)
            if mode == "sparse_rms":
                np.maximum(blk, 0.0, out=out[:, off:off + dim])
                np.log1p(out[:, off:off + dim], out=out[:, off:off + dim])
                out[:, off:off + dim] /= sd
            else:
                out[:, off:off + dim] = (blk - mu) / sd
            off += dim
        return out


def make_balanced_weights(y_t: torch.Tensor) -> torch.Tensor:
    n = float(y_t.shape[0])
    n_pos = float((y_t == 1).sum().item())
    n_neg = float((y_t == 0).sum().item())
    w_pos = n / (2.0 * max(n_pos, 1.0))
    w_neg = n / (2.0 * max(n_neg, 1.0))
    return torch.where(y_t == 1, torch.full_like(y_t, w_pos), torch.full_like(y_t, w_neg))


def fit_l2_logreg_eb_gpu(
    X: torch.Tensor,
    y: torch.Tensor,
    sw: torch.Tensor,
    C: float,
    prior_w: torch.Tensor | None = None,
    gamma: float = 0.0,
    w_init: torch.Tensor | None = None,
    b_init: float = 0.0,
    max_iter: int = 55,
):
    """Exact L2 / Empirical-Bayes prior-centered LogisticRegression on GPU via L-BFGS."""
    n, d = X.shape
    if w_init is not None:
        w = w_init.detach().clone().to(dtype=torch.float32, device=X.device).requires_grad_(True)
    else:
        w = torch.zeros(d, dtype=torch.float32, device=X.device, requires_grad=True)
    b = torch.tensor([b_init], dtype=torch.float32, device=X.device, requires_grad=True)

    target_w = (gamma * prior_w) if (prior_w is not None and gamma != 0.0) else None
    inv_Cn = 1.0 / (C * n)
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=max_iter, history_size=20,
        tolerance_grad=1e-5, tolerance_change=1e-7, line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        logits = X @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, y, weight=sw, reduction="mean")
        diff = w - target_w if target_w is not None else w
        loss = bce + 0.5 * inv_Cn * (diff @ diff)
        loss.backward()
        return loss

    opt.step(closure)
    w_out = w.detach().clone()
    b_out = float(b.detach().cpu().item())
    del w, b, opt
    return w_out, b_out


def fit_cross_family_prior_streaming(
    other_fams_gen_fn,
    other_fams_y: list,
    scaler: BlockScaler,
    d_total: int,
    C_prior: float = 0.01,
    device: str = "cuda",
):
    """Single-allocation cross-family prior fit (avoids holding multiple 10 GB copies)."""
    n_total = sum(int(y.shape[0]) for yf in other_fams_y for y in yf)
    X_all = np.empty((n_total, d_total), dtype=np.float32)
    y_all = np.empty(n_total, dtype=np.float32)
    sw_all = np.empty(n_total, dtype=np.float32)

    row = 0
    for fi, yf_list in enumerate(other_fams_y):
        yf = np.concatenate(yf_list).astype(np.float32)
        n_pos = float((yf == 1).sum())
        n_neg = float((yf == 0).sum())
        w_pos = 0.5 / max(n_pos, 1.0)
        w_neg = 0.5 / max(n_neg, 1.0)
        swf = np.where(yf == 1, w_pos, w_neg).astype(np.float32)
        m = yf.shape[0]
        y_all[row:row + m] = yf
        sw_all[row:row + m] = swf
        sub_row = row
        for X_raw in other_fams_gen_fn(fi):
            L = X_raw.shape[0]
            X_all[sub_row:sub_row + L] = scaler.transform_one(X_raw)
            sub_row += L
        assert sub_row == row + m
        row += m

    sw_all *= float(n_total) / max(float(sw_all.sum()), 1e-12)
    Xt = torch.from_numpy(X_all).to(device)
    yt = torch.from_numpy(y_all).to(device)
    swt = torch.from_numpy(sw_all).to(device)
    del X_all, y_all, sw_all
    mu_w, mu_b = fit_l2_logreg_eb_gpu(Xt, yt, swt, C=C_prior, prior_w=None, gamma=0.0, max_iter=80)
    del Xt, yt, swt
    return mu_w, mu_b


def eval_grid_cluster_cv_eb(
    X_fam_scaled: list,
    y_fam: list,
    folds: list,
    c_grid=C_GRID_R10,
    gamma_grid=GAMMA_GRID_R10,
    prior_w: torch.Tensor | None = None,
    device: str = "cuda",
    max_iter: int = 55,
):
    """Evaluate every (C, gamma) across 5 sequence-cluster-grouped folds with warm-starting
    and batched GPU validation scoring. Returns per-(C, gamma) mean metrics across all proteins.
    """
    eff_gammas = list(gamma_grid) if prior_w is not None else [0.0]
    c_sorted = sorted(c_grid)
    acc = {(c, g): {k: [] for k in EXP3_METRICS} for c in c_sorted for g in eff_gammas}

    for tr_idx, va_idx in folds:
        X_f_tr = np.vstack([X_fam_scaled[i] for i in tr_idx]).astype(np.float32, copy=False)
        y_f_tr = np.concatenate([y_fam[i] for i in tr_idx]).astype(np.float32, copy=False)
        Xt = torch.from_numpy(X_f_tr).to(device)
        yt = torch.from_numpy(y_f_tr).to(device)
        sw = make_balanced_weights(yt)
        del X_f_tr, y_f_tr

        # Batched validation tensor on GPU
        X_va_cat = np.vstack([X_fam_scaled[vi] for vi in va_idx]).astype(np.float32, copy=False)
        Xv_t = torch.from_numpy(X_va_cat).to(device)
        del X_va_cat
        slices = []
        pos = 0
        for vi in va_idx:
            L = y_fam[vi].shape[0]
            slices.append((pos, pos + L, y_fam[vi]))
            pos += L

        for g in eff_gammas:
            w_prev = (g * prior_w) if (prior_w is not None and g != 0.0) else None
            b_prev = 0.0
            for c in c_sorted:
                w_t, b_val = fit_l2_logreg_eb_gpu(
                    Xt, yt, sw, C=c, prior_w=prior_w, gamma=g,
                    w_init=w_prev, b_init=b_prev, max_iter=max_iter,
                )
                w_prev, b_prev = w_t, b_val
                with torch.no_grad():
                    all_sc = (Xv_t @ w_t + b_val).cpu().numpy()
                for s0, s1, yv in slices:
                    pm = protein_metrics(yv, all_sc[s0:s1])
                    for k in EXP3_METRICS:
                        acc[(c, g)][k].append(pm[k])
            del w_prev

        del Xt, yt, sw, Xv_t

    grid_metrics = {}
    for (c, g), d in acc.items():
        key = f"{c}|{g}"
        grid_metrics[key] = {k: round(float(np.mean(d[k])), 5) for k in EXP3_METRICS}
    return grid_metrics


def eval_grid_cluster_cv_per_family_std(
    X_fam_raw: list,
    y_fam: list,
    folds: list,
    c_grid=C_GRID_R10,
    device: str = "cuda",
    max_iter: int = 55,
):
    """Evaluate every C across 5 cluster folds with fold-internal GPU standardization."""
    c_sorted = sorted(c_grid)
    acc = {c: {k: [] for k in EXP3_METRICS} for c in c_sorted}

    for tr_idx, va_idx in folds:
        X_f_tr = np.vstack([X_fam_raw[i] for i in tr_idx]).astype(np.float32, copy=False)
        y_f_tr = np.concatenate([y_fam[i] for i in tr_idx]).astype(np.float32, copy=False)
        Xt = torch.from_numpy(X_f_tr).to(device)
        yt = torch.from_numpy(y_f_tr).to(device)
        del X_f_tr, y_f_tr
        mu = Xt.mean(dim=0, keepdim=True)
        sd = Xt.std(dim=0, unbiased=False, keepdim=True)
        sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
        Xt = (Xt - mu) / sd
        sw = make_balanced_weights(yt)

        X_va_cat = np.vstack([X_fam_raw[vi] for vi in va_idx]).astype(np.float32, copy=False)
        Xv_t = (torch.from_numpy(X_va_cat).to(device) - mu) / sd
        del X_va_cat
        slices = []
        pos = 0
        for vi in va_idx:
            L = y_fam[vi].shape[0]
            slices.append((pos, pos + L, y_fam[vi]))
            pos += L

        w_prev, b_prev = None, 0.0
        for c in c_sorted:
            w_t, b_val = fit_l2_logreg_eb_gpu(Xt, yt, sw, C=c, w_init=w_prev, b_init=b_prev, max_iter=max_iter)
            w_prev, b_prev = w_t, b_val
            with torch.no_grad():
                all_sc = (Xv_t @ w_t + b_val).cpu().numpy()
            for s0, s1, yv in slices:
                pm = protein_metrics(yv, all_sc[s0:s1])
                for k in EXP3_METRICS:
                    acc[c][k].append(pm[k])
        del Xt, yt, sw, Xv_t, mu, sd, w_prev

    return {f"{c}|0.0": {k: round(float(np.mean(acc[c][k])), 5) for k in EXP3_METRICS} for c in c_sorted}


def refit_and_score_eb(X_tr_scaled, y_tr_list, X_te_scaled, C, gamma, prior_w, device="cuda"):
    X_full = np.vstack(X_tr_scaled).astype(np.float32, copy=False)
    y_full = np.concatenate(y_tr_list).astype(np.float32, copy=False)
    Xt = torch.from_numpy(X_full).to(device)
    yt = torch.from_numpy(y_full).to(device)
    sw = make_balanced_weights(yt)
    del X_full, y_full
    w_init = (gamma * prior_w) if (prior_w is not None and gamma != 0.0) else None
    w_t, b_val = fit_l2_logreg_eb_gpu(Xt, yt, sw, C=C, prior_w=prior_w, gamma=gamma, w_init=w_init, max_iter=80)
    w_np = w_t.cpu().numpy().astype(np.float32)
    del Xt, yt, sw, w_t
    return [(X @ w_np + b_val).astype(np.float64) for X in X_te_scaled]


def refit_and_score_per_family_std(X_tr_raw, y_tr_list, X_te_raw, C, device="cuda"):
    X_full = np.vstack(X_tr_raw).astype(np.float32, copy=False)
    y_full = np.concatenate(y_tr_list).astype(np.float32, copy=False)
    Xt = torch.from_numpy(X_full).to(device)
    yt = torch.from_numpy(y_full).to(device)
    del X_full, y_full
    mu = Xt.mean(dim=0, keepdim=True)
    sd = Xt.std(dim=0, unbiased=False, keepdim=True)
    sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
    Xt = (Xt - mu) / sd
    sw = make_balanced_weights(yt)
    w_t, b_val = fit_l2_logreg_eb_gpu(Xt, yt, sw, C=C, max_iter=80)
    mu_np = mu.cpu().numpy()
    sd_np = sd.cpu().numpy()
    w_np = w_t.cpu().numpy().astype(np.float32)
    del Xt, yt, sw, w_t, mu, sd
    return [(((X - mu_np) / sd_np) @ w_np + b_val).astype(np.float64) for X in X_te_raw]


def select_lofo_global_dev_results(raw_grid_by_family: dict) -> dict:
    """Apply strict Leave-One-Family-Out (LOFO) global (C, gamma) selection on a dev seed's
    per-family 5-fold cluster-CV grid. For target family f, select the (C*, gamma*) that
    maximizes mean cluster-CV AUPRC across the OTHER 14 families, then read family f's
    held-out out-of-fold metrics at (C*, gamma*).
    Also forms CV_ESM2_Best by choosing between CV_ESM2_Hidden and CV_ESM2_Motif via LOFO.
    """
    fam_names = list(raw_grid_by_family.keys())
    base_arms = [
        "CV_ESM2_Hidden",
        "CV_ESM2_Motif",
        "EB_ESM2_Hidden",
        "TaskAware_ESM2_EB",
        "EB_CAS_SAE_Full",
        "EB_CAS_SAE_Residual",
        "TaskAware_CAS_SAE_EB",
    ]
    per_family = {f: {} for f in fam_names}
    selected_lofo = {f: {} for f in fam_names}

    for f in fam_names:
        others = [f2 for f2 in fam_names if f2 != f]
        for arm in base_arms:
            keys = list(raw_grid_by_family[f][arm].keys())
            best_key = max(
                keys,
                key=lambda k: float(np.mean([raw_grid_by_family[f2][arm][k]["auprc"] for f2 in others])),
            )
            best_other_mean = float(np.mean([raw_grid_by_family[f2][arm][best_key]["auprc"] for f2 in others]))
            per_family[f][arm] = raw_grid_by_family[f][arm][best_key]
            c_str, g_str = best_key.split("|")
            selected_lofo[f][arm] = {
                "best_C": float(c_str),
                "best_gamma": float(g_str),
                "other14_mean_auprc": round(best_other_mean, 5),
            }

        # CV_ESM2_Best: choose Hidden vs Motif strictly using the OTHER 14 families' LOFO mean
        h_mean = selected_lofo[f]["CV_ESM2_Hidden"]["other14_mean_auprc"]
        m_mean = selected_lofo[f]["CV_ESM2_Motif"]["other14_mean_auprc"]
        chosen = "CV_ESM2_Hidden" if h_mean >= m_mean else "CV_ESM2_Motif"
        per_family[f]["CV_ESM2_Best"] = per_family[f][chosen]
        selected_lofo[f]["CV_ESM2_Best"] = {"chosen_arm": chosen, **selected_lofo[f][chosen]}

    out_methods = [
        "CV_ESM2_Hidden",
        "CV_ESM2_Best",
        "EB_ESM2_Hidden",
        "TaskAware_ESM2_EB",
        "EB_CAS_SAE_Full",
        "EB_CAS_SAE_Residual",
        "TaskAware_CAS_SAE_EB",
    ]
    macro = {
        m: {k: round(float(np.mean([per_family[f][m][k] for f in fam_names])), 5) for k in EXP3_METRICS}
        for m in out_methods
    }
    return {"macro": macro, "per_family": per_family, "selected_lofo": selected_lofo}


def evaluate_gate(dev_results_by_seed: dict, gate_spec: dict) -> dict:
    """Evaluate the pre-registered gate on 2-dev-seed held-out train cluster-CV results."""
    seeds = [str(s) for s in gate_spec["dev_seeds"]]
    criteria = gate_spec["gate_criteria"]
    min_margin = float(criteria["min_macro_auprc_margin_over_strongest_opponent"])
    req_both_seeds = bool(criteria["require_positive_in_both_dev_seeds"])
    min_fams = int(criteria["min_families_beating_strongest_opponent"])

    fam_names = list(dev_results_by_seed[seeds[0]]["per_family"].keys())
    cand_evals = {}
    passing = []

    for cname, cspec in gate_spec["candidates"].items():
        opps = cspec["opponents"]
        opp_means = {
            o: float(np.mean([dev_results_by_seed[s]["macro"][o]["auprc"] for s in seeds]))
            for o in opps
        }
        strongest_opp = max(opps, key=lambda o: opp_means[o])
        strongest_opp_mean = opp_means[strongest_opp]

        cand_per_seed = [dev_results_by_seed[s]["macro"][cname]["auprc"] for s in seeds]
        opp_per_seed = [dev_results_by_seed[s]["macro"][strongest_opp]["auprc"] for s in seeds]
        cand_mean = float(np.mean(cand_per_seed))
        margin = cand_mean - strongest_opp_mean
        diffs_per_seed = [c - o for c, o in zip(cand_per_seed, opp_per_seed)]
        both_pos = all(d > 0.0 for d in diffs_per_seed)

        n_fams_beat = 0
        fam_diffs = {}
        for f in fam_names:
            cf = float(np.mean([dev_results_by_seed[s]["per_family"][f][cname]["auprc"] for s in seeds]))
            of = float(np.mean([dev_results_by_seed[s]["per_family"][f][strongest_opp]["auprc"] for s in seeds]))
            fam_diffs[f] = round(cf - of, 5)
            if cf > of:
                n_fams_beat += 1

        passed = (
            (margin >= min_margin)
            and ((not req_both_seeds) or both_pos)
            and (n_fams_beat >= min_fams)
        )
        cand_evals[cname] = {
            "candidate_mean_auprc": round(cand_mean, 5),
            "candidate_per_seed": [round(x, 5) for x in cand_per_seed],
            "strongest_opponent": strongest_opp,
            "strongest_opponent_mean_auprc": round(strongest_opp_mean, 5),
            "opponent_means": {k: round(v, 5) for k, v in opp_means.items()},
            "margin": round(margin, 5),
            "diffs_per_seed": [round(x, 5) for x in diffs_per_seed],
            "positive_in_all_dev_seeds": bool(both_pos),
            "n_families_beating_strongest_opp": int(n_fams_beat),
            "n_families_total": len(fam_names),
            "per_family_diff_vs_strongest_opp": fam_diffs,
            "passed_gate": bool(passed),
        }
        if passed:
            passing.append((margin, cand_mean, cname))

    if passing:
        passing.sort(reverse=True)
        selected = passing[0][2]
        status = "GATE_PASSED"
        reason = f"Selected {selected} (margin={passing[0][0]:+.4f} AUPRC over strongest dense opponent)."
    else:
        selected = None
        status = "GATE_FAILED"
        reason = "NO_CANDIDATE_PASSED_GATE"

    return {
        "status": status,
        "passed": bool(selected is not None),
        "selected_candidate": selected,
        "reason": reason,
        "candidate_evaluations": cand_evals,
    }
