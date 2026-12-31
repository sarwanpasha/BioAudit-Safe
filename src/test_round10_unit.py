"""Cheap CPU unit tests for BioAudit-Safe Round-10 v2 (safe to run on Vista login node)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb
from round10_core import (
    BlockScaler,
    apply_dense_adapter,
    encode_sae_decomposed,
    eval_grid_cluster_cv_eb,
    eval_grid_cluster_cv_per_family_std,
    evaluate_gate,
    finetune_task_aware_sae,
    fit_cross_family_prior_streaming,
    fit_l2_logreg_eb_gpu,
    make_balanced_weights,
    make_cluster_folds,
    refit_and_score_eb,
    refit_and_score_per_family_std,
    select_lofo_global_dev_results,
    train_full_sae,
    train_task_aware_dense_adapter,
)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = "cpu"

    # 1. Cluster folds
    seqs = ["ACDEFGHIKLMNPQ" + ("A" * (i % 3)) + ("W" * (i // 4)) for i in range(18)]
    folds = make_cluster_folds(seqs, n_folds=5)
    assert len(folds) == 5
    assert sorted(int(i) for _, va in folds for i in va) == list(range(18))
    print("[Unit 1/7] make_cluster_folds PASSED", flush=True)

    # 2. Full-data SAE + lossless decomposition
    reps = [rng.standard_normal((25, 16)).astype(np.float32) for _ in range(8)]
    U = mb.estimate_nuisance_subspace(reps[:3], d_nuis=4)
    sae = train_full_sae(reps, U, d_sae_mult=2, k=6, epochs=3, batch_size=64, device=device)
    z24, z128, x_nuis, resid, r_err, orth_e = encode_sae_decomposed(sae, reps[0], device=device, k_wide=12)
    with torch.no_grad():
        x_hat = (torch.from_numpy(z24) @ sae.W_dec.T + sae.b_pre).numpy()
    max_err = float(np.max(np.abs(x_hat + resid + x_nuis @ U.T - reps[0])))
    assert max_err < 1e-4, f"Lossless decomposition error too high: {max_err}"
    print(f"[Unit 2/7] train_full_sae + lossless decomposition PASSED (max_err={max_err:.2e})", flush=True)

    # 3. Streaming BlockScaler matches exact numpy stats
    X_blk = [np.hstack([np.abs(rng.standard_normal((20, 8))), rng.standard_normal((20, 4))]).astype(np.float32) for _ in range(5)]
    sc = BlockScaler([(8, "sparse_rms", 0.1), (4, "standard", 1e-6)]).fit_iter(iter(X_blk))
    X_cat = np.vstack(X_blk)
    mu_ref = X_cat[:, 8:].mean(axis=0, keepdims=True)
    sd_ref = X_cat[:, 8:].std(axis=0, keepdims=True)
    assert np.allclose(sc.params[1][0], mu_ref, atol=1e-5)
    assert np.allclose(sc.params[1][1], sd_ref, atol=1e-5)
    X_t = sc.transform_one(X_blk[0])
    assert X_t.shape == (20, 12) and np.all(np.isfinite(X_t))
    print("[Unit 3/7] Streaming BlockScaler PASSED", flush=True)

    # 4. EB L-BFGS prior shrinkage
    Xt = torch.from_numpy(rng.standard_normal((80, 12)).astype(np.float32))
    yt = (Xt[:, 0] > 0.5).to(torch.float32)
    sw = make_balanced_weights(yt)
    prior_w = torch.ones(12, dtype=torch.float32) * 0.5
    w0, _ = fit_l2_logreg_eb_gpu(Xt, yt, sw, C=1e-3, prior_w=prior_w, gamma=0.0, max_iter=55)
    w1, _ = fit_l2_logreg_eb_gpu(Xt, yt, sw, C=1e-3, prior_w=prior_w, gamma=1.0, max_iter=55)
    assert float((w1 - prior_w).norm()) < float((w0 - prior_w).norm())
    print("[Unit 4/7] fit_l2_logreg_eb_gpu prior shrinkage PASSED", flush=True)

    # 5. Streaming cross-family prior + batched GPU grid CV + refit + TaskAware
    other_X = [[rng.standard_normal((20, 16)).astype(np.float32) for _ in range(3)] for _ in range(2)]
    other_y = [[(rng.random(20) > 0.8).astype(np.int32) for _ in range(3)] for _ in range(2)]
    for fam_y in other_y:
        for y in fam_y:
            y[0] = 1
            y[-1] = 0
    sc16 = BlockScaler([(16, "standard", 1e-6)]).fit_iter(x for lst in other_X for x in lst)
    mu_w, _ = fit_cross_family_prior_streaming(lambda i: iter(other_X[i]), other_y, sc16, 16, C_prior=0.01, device=device)
    assert mu_w.shape == (16,)
    f3 = make_cluster_folds(["ACDEF", "ACDEG", "WWWYY"], 3)
    X0_sc = [sc16.transform_one(x) for x in other_X[0]]
    g_eb = eval_grid_cluster_cv_eb(X0_sc, other_y[0], f3, c_grid=[1e-3, 1e-1], gamma_grid=[0.0, 1.0], prior_w=mu_w, device=device, max_iter=30)
    assert set(g_eb.keys()) == {"0.001|0.0", "0.001|1.0", "0.1|0.0", "0.1|1.0"}
    g_std = eval_grid_cluster_cv_per_family_std(other_X[0], other_y[0], f3, c_grid=[1e-3, 1e-1], device=device, max_iter=30)
    assert set(g_std.keys()) == {"0.001|0.0", "0.1|0.0"}
    p_eb = refit_and_score_eb(X0_sc, other_y[0], X0_sc, 1e-2, 1.0, mu_w, device=device)
    p_std = refit_and_score_per_family_std(other_X[0], other_y[0], other_X[0], 1e-2, device=device)
    assert len(p_eb) == 3 and len(p_std) == 3
    ta_sae = finetune_task_aware_sae(sae, [x for l in other_X for x in l], [y for l in other_y for y in l], epochs=2, batch_size=32, device=device)
    ta_adp = train_task_aware_dense_adapter([x for l in other_X for x in l], [y for l in other_y for y in l], d_hidden_mult=2, epochs=2, batch_size=32, device=device)
    assert apply_dense_adapter(ta_adp, other_X[0][0], device=device).shape == (20, 16)
    print("[Unit 5/7] Streaming prior + batched CV grid + TaskAware PASSED", flush=True)

    # 6. LOFO global selection (zero target-family leakage)
    base_arms = ["CV_ESM2_Hidden", "CV_ESM2_Motif", "EB_ESM2_Hidden", "TaskAware_ESM2_EB", "EB_CAS_SAE_Full", "EB_CAS_SAE_Residual", "TaskAware_CAS_SAE_EB"]
    raw_grid = {}
    for fi in range(4):
        f = f"fam_{fi}"
        raw_grid[f] = {}
        for arm in base_arms:
            # Make 0.01|1.0 best on all other families, 0.1|0.0 best ONLY on fam_0 (must NOT be chosen for fam_0!)
            raw_grid[f][arm] = {
                "0.01|1.0": {"auroc": 0.9, "auprc": 0.80, "top10_enrich": 7.0, "prec_at_10": 0.5, "prec_at_10pct": 0.4},
                "0.1|0.0": {"auroc": 0.9, "auprc": 0.99 if fi == 0 else 0.50, "top10_enrich": 7.0, "prec_at_10": 0.5, "prec_at_10pct": 0.4},
            }
    lofo = select_lofo_global_dev_results(raw_grid)
    assert lofo["selected_lofo"]["fam_0"]["EB_CAS_SAE_Full"]["best_C"] == 0.01
    assert lofo["per_family"]["fam_0"]["EB_CAS_SAE_Full"]["auprc"] == 0.80
    print("[Unit 6/7] select_lofo_global_dev_results (zero leakage) PASSED", flush=True)

    # 7. Pre-registered gate v2 PASS & FAIL logic
    gate_spec = json.loads(Path("results/round10_preregistered_gate_v2.json").read_text())
    fams = [f"fam_{i}" for i in range(15)]

    def make_mock(boost_cand):
        out = {}
        for s in ("101", "102"):
            macro = {m: {"auprc": 0.75} for m in ("CV_ESM2_Hidden", "CV_ESM2_Best", "EB_ESM2_Hidden", "TaskAware_ESM2_EB", "EB_CAS_SAE_Full", "EB_CAS_SAE_Residual", "TaskAware_CAS_SAE_EB")}
            macro["EB_CAS_SAE_Full"]["auprc"] = 0.75 + boost_cand
            pf = {}
            for idx, f in enumerate(fams):
                pf[f] = {m: {"auprc": 0.75} for m in macro}
                pf[f]["EB_CAS_SAE_Full"]["auprc"] = 0.75 + (boost_cand if idx < 10 else -0.001)
            out[s] = {"macro": macro, "per_family": pf}
        return out

    g_pass = evaluate_gate(make_mock(0.015), gate_spec)
    assert g_pass["status"] == "GATE_PASSED" and g_pass["selected_candidate"] == "EB_CAS_SAE_Full"
    g_fail = evaluate_gate(make_mock(0.005), gate_spec)
    assert g_fail["status"] == "GATE_FAILED" and g_fail["selected_candidate"] is None
    print("[Unit 7/7] evaluate_gate v2 PASS & FAIL logic PASSED", flush=True)
    print("ALL ROUND-10 v2 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
