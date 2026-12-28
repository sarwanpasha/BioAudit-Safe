"""BioAudit-Safe Round 5 (Wave 2): Near-Miss Pfam Clan / Superfamily Adversarial Decoys.

Evaluates all 8 Round-4 Part A methods across seeds 42/43/44 (1,000-draw paired bootstrap)
against 519 newly curated Swiss-Prot near-miss Pfam clan decoys (sibling Pfam families in the
same Pfam clan/fold, strictly excluding target Pfam IDs and all existing benchmark accessions):
  1. adv_near_miss_clan_only: all remote test positives vs ONLY same-clan near-miss decoys (15 fams)
  2. adv_near_miss_plus_hard: all remote test positives vs hard_matched (300) + same-clan decoys (15 fams)
  3. combined_low_leakage_near_miss: UR50 < 0.90 test positives vs same-clan decoys (15 fams)
  4. combined_id020_near_miss: <=0.20 train-test identity positives vs same-clan decoys (12 fams)
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pilot import (
    estimate_nuisance_subspace,
    extract_esm_features,
    set_seed,
    topq_pool,
    train_sae,
)
from run_matched_baselines import (
    project_orth_np,
    topq_pool_signed,
)
from run_round4_necessity import (
    EXP1_METRICS,
    PAIRED_METRICS,
    _prep,
    all_finite,
    build_random_topk_dict,
    ci95,
    contrastive_readout_layer,
    multiplicity,
    weighted_curve_metrics,
)
from run_round5_harder_benchmark import (
    load_leakage_metadata,
    sae_encode_protein_chunked,
)

warnings.filterwarnings("ignore")


def run_nearmiss(args):
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"[Round5-NM] device={device} model={args.model} n_train_pos={args.n_train_pos} seeds={args.seeds}", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    nm_data = json.loads(Path(args.near_miss_json).read_text())
    leakage_meta = load_leakage_metadata(args.leakage_json)

    fam_names = list(dataset["families"].keys())
    if args.max_families is not None:
        fam_names = fam_names[: args.max_families]

    neg_tr_recs = dataset["negatives"]["train"]
    hard_neg_recs = dataset["negatives"]["test_negatives_hard_matched"]
    if args.max_neg is not None:
        neg_tr_recs = neg_tr_recs[: args.max_neg]
        hard_neg_recs = hard_neg_recs[: args.max_neg]

    fam_train_recs, fam_test_recs, fam_nm_recs = {}, {}, {}
    for f in fam_names:
        fd = dataset["families"][f]
        fam_train_recs[f] = fd["train"][: args.max_pos] if args.max_pos is not None else fd["train"]
        fam_test_recs[f] = fd["test_remote"][: args.max_pos] if args.max_pos is not None else fd["test_remote"]
        nm_list = nm_data["decoys_by_family"].get(f, [])
        fam_nm_recs[f] = nm_list[: args.max_neg] if args.max_neg is not None else nm_list

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model).to(device).eval()
    n_layers = model.config.num_hidden_layers
    audit_layers = [16, 24, 33] if n_layers >= 33 else sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))

    ML, BS = args.max_len, args.batch_size
    t_ext = time.time()
    neg_tr_feats = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML, batch_size=BS)
    hard_neg_feats = extract_esm_features(model, tokenizer, hard_neg_recs, audit_layers, device, max_len=ML, batch_size=BS)
    fam_feats = {}
    for f in fam_names:
        fam_feats[f] = {
            "train": extract_esm_features(model, tokenizer, fam_train_recs[f], audit_layers, device, max_len=ML, batch_size=BS),
            "test": extract_esm_features(model, tokenizer, fam_test_recs[f], audit_layers, device, max_len=ML, batch_size=BS),
            "near_miss": extract_esm_features(model, tokenizer, fam_nm_recs[f], audit_layers, device, max_len=ML, batch_size=BS),
        }
    print(f"[Round5-NM] Feature extraction done in {time.time() - t_ext:.1f}s", flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    # Build regimes
    def _pos_all(f):
        return list(range(len(fam_test_recs[f])))
    def _pos_ur90(f):
        return [i for i, r in enumerate(fam_test_recs[f]) if (leakage_meta.get(r["accession"]) or {}).get("ur50_max_id", 1.0) < 0.90]
    def _pos_id20(f):
        return [i for i, r in enumerate(fam_test_recs[f]) if (leakage_meta.get(r["accession"]) or {}).get("train_max_id", 1.0) <= 0.20]

    regime_defs = {
        "adv_near_miss_clan_only": ("All remote test positives vs ONLY same-Pfam-clan near-miss superfamily decoys.", _pos_all, "nm_only"),
        "adv_near_miss_plus_hard": ("All remote test positives vs hard_matched (300) + same-Pfam-clan near-miss decoys.", _pos_all, "nm_plus_hard"),
        "combined_low_leakage_near_miss": ("UR50 < 0.90 test positives vs ONLY same-Pfam-clan near-miss decoys.", _pos_ur90, "nm_only"),
        "combined_id020_near_miss": ("<=0.20 train-test identity positives vs ONLY same-Pfam-clan near-miss decoys.", _pos_id20, "nm_only"),
    }
    regimes = {}
    for rname, (desc, pfn, nkind) in regime_defs.items():
        pos_idx, rfams = {}, []
        for f in fam_names:
            pi = pfn(f)
            if len(pi) >= 1 and len(fam_nm_recs[f]) >= 1:
                rfams.append(f)
                pos_idx[f] = pi
        if rfams:
            regimes[rname] = {
                "description": desc,
                "families": rfams,
                "pos_indices": pos_idx,
                "neg_kind": nkind,
                "total_test_pos": int(sum(len(pos_idx[f]) for f in rfams)),
                "mean_test_neg_per_family": round(float(np.mean([len(fam_nm_recs[f]) + (len(hard_neg_recs) if nkind == "nm_plus_hard" else 0) for f in rfams])), 1),
            }

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [
        "CAS_SAE_Contrastive",
        "Vanilla_SAE_Contrastive",
        "Contrastive_on_Raw",
        "Contrastive_on_ProjRaw",
        "Contrastive_on_PCA",
        "Contrastive_on_ProjPCA",
        "Random_Dict_Topq",
        "Random_Dict_Proj_Topq",
    ]
    controls = [m for m in methods if m != "CAS_SAE_Contrastive"]
    kind_map = {
        "CAS_SAE_Contrastive": "cas_sae",
        "Vanilla_SAE_Contrastive": "van_sae",
        "Contrastive_on_Raw": "raw",
        "Contrastive_on_ProjRaw": "proj_raw",
        "Contrastive_on_PCA": "pca",
        "Contrastive_on_ProjPCA": "proj_pca",
        "Random_Dict_Topq": "rand_dict",
        "Random_Dict_Proj_Topq": "rand_dict_proj",
    }

    per_seed = {}
    for seed in seeds:
        ts = time.time()
        set_seed(seed)
        selected_train_idx = {}
        for fi, f in enumerate(fam_names):
            n_avail = len(fam_feats[f]["train"])
            if args.n_train_pos is not None and args.n_train_pos < n_avail:
                rng_sub = np.random.default_rng(seed * 10007 + fi * 31 + args.n_train_pos)
                selected_train_idx[f] = sorted(rng_sub.choice(n_avail, size=args.n_train_pos, replace=False).tolist())
            else:
                selected_train_idx[f] = list(range(n_avail))

        all_train_reps = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
        for f in fam_names:
            for i in selected_train_idx[f]:
                for l in audit_layers:
                    all_train_reps[l].append(fam_feats[f]["train"][i]["layer_reps"][l])

        nuis, cas_saes, van_saes, rand_saes, rand_proj_saes, pca_raw, pca_proj = {}, {}, {}, {}, {}, {}, {}
        for l in audit_layers:
            U = estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
            nuis[l] = U
            X_all = np.concatenate(all_train_reps[l], axis=0).astype(np.float32)
            X_fit = X_all[np.random.choice(X_all.shape[0], 40000, replace=False)] if X_all.shape[0] > 40000 else X_all
            n_comp = min(X_fit.shape[1], X_fit.shape[0] - 1)
            pca_raw[l] = PCA(n_components=n_comp, random_state=seed).fit(X_fit)
            pca_proj[l] = PCA(n_components=n_comp, random_state=seed).fit(project_orth_np(X_fit, U))
            cas_saes[l] = train_sae(all_train_reps[l], U, d_sae_mult=args.sae_mult, k=args.sae_k, epochs=args.sae_epochs, lambda_orth=0.5, device=device)
            van_saes[l] = train_sae(all_train_reps[l], None, d_sae_mult=args.sae_mult, k=args.sae_k, epochs=args.sae_epochs, lambda_orth=0.0, device=device)
            rand_saes[l] = build_random_topk_dict(all_train_reps[l], None, args.sae_mult, args.sae_k, device)
            rand_proj_saes[l] = build_random_topk_dict(all_train_reps[l], U, args.sae_mult, args.sae_k, device)

        TQ, TM = args.top_q, args.top_m

        def pool_list(reps_list, kind, l):
            if kind == "raw":
                return np.vstack([topq_pool_signed(h, q=TQ) for h in reps_list])
            if kind == "proj_raw":
                return np.vstack([topq_pool_signed(project_orth_np(h, nuis[l]), q=TQ) for h in reps_list])
            if kind == "pca":
                return np.vstack([topq_pool_signed(pca_raw[l].transform(h), q=TQ) for h in reps_list])
            if kind == "proj_pca":
                return np.vstack([topq_pool_signed(pca_proj[l].transform(project_orth_np(h, nuis[l])), q=TQ) for h in reps_list])
            if kind == "cas_sae":
                return np.vstack([topq_pool(sae_encode_protein_chunked(cas_saes[l], h, device), q=TQ) for h in reps_list])
            if kind == "van_sae":
                return np.vstack([topq_pool(sae_encode_protein_chunked(van_saes[l], h, device), q=TQ) for h in reps_list])
            if kind == "rand_dict":
                return np.vstack([topq_pool(sae_encode_protein_chunked(rand_saes[l], h, device), q=TQ) for h in reps_list])
            if kind == "rand_dict_proj":
                return np.vstack([topq_pool(sae_encode_protein_chunked(rand_proj_saes[l], h, device), q=TQ) for h in reps_list])
            raise ValueError(kind)

        neg_tr_pooled = {m: {} for m in methods}
        hard_neg_pooled = {m: {} for m in methods}
        for l in audit_layers:
            ntr = [f["layer_reps"][l] for f in neg_tr_feats]
            hneg = [f["layer_reps"][l] for f in hard_neg_feats]
            for m, kn in kind_map.items():
                neg_tr_pooled[m][l] = pool_list(ntr, kn, l)
                hard_neg_pooled[m][l] = pool_list(hneg, kn, l)

        scores_fam = {f: {m: {} for m in methods} for f in fam_names}
        for f in fam_names:
            for m, kn in kind_map.items():
                sc_pos_l, sc_nm_l, sc_hard_l = [], [], []
                for l in audit_layers:
                    P_tr = pool_list([fam_feats[f]["train"][i]["layer_reps"][l] for i in selected_train_idx[f]], kn, l)
                    P_te = pool_list([x["layer_reps"][l] for x in fam_feats[f]["test"]], kn, l)
                    N_nm = pool_list([x["layer_reps"][l] for x in fam_feats[f]["near_miss"]], kn, l)
                    te_dict = {"pos": P_te, "nm": N_nm, "hard": hard_neg_pooled[m][l]}
                    sc, _, _ = contrastive_readout_layer(P_tr, neg_tr_pooled[m][l], te_dict, TM)
                    sc_pos_l.append(sc["pos"])
                    sc_nm_l.append(sc["nm"])
                    sc_hard_l.append(sc["hard"])
                scores_fam[f][m] = {
                    "pos": np.mean(sc_pos_l, axis=0),
                    "nm": np.mean(sc_nm_l, axis=0),
                    "hard": np.mean(sc_hard_l, axis=0),
                }

        B = args.n_boot
        regime_macro, regime_paired, regime_per_family = {}, {}, {}
        for ri, (rname, rinfo) in enumerate(regimes.items()):
            rfams = rinfo["families"]
            rng = np.random.default_rng(seed * 2000 + 41 * ri + 1)
            per_fam = {}
            draws = {f: {} for f in rfams}
            for f in rfams:
                p_idx = rinfo["pos_indices"][f]
                n_pos = len(p_idx)
                n_nm = len(fam_nm_recs[f])
                n_neg = n_nm + (len(hard_neg_recs) if rinfo["neg_kind"] == "nm_plus_hard" else 0)
                y = np.array([1] * n_pos + [0] * n_neg, dtype=np.int32)
                pos_w = [multiplicity(rng.integers(0, n_pos, size=n_pos), n_pos) for _ in range(B)]
                neg_w = [multiplicity(rng.integers(0, n_neg, size=n_neg), n_neg) for _ in range(B)]
                W = [np.concatenate([pos_w[b], neg_w[b]]) for b in range(B)]
                per_fam[f] = {"n_train_pos": len(selected_train_idx[f]), "n_test_pos": n_pos, "n_test_neg": n_neg, "methods": {}}
                for m in methods:
                    sp = scores_fam[f][m]["pos"][p_idx]
                    sn = scores_fam[f][m]["nm"] if rinfo["neg_kind"] == "nm_only" else np.concatenate([scores_fam[f][m]["nm"], scores_fam[f][m]["hard"]])
                    s = np.concatenate([sp, sn]).astype(np.float64)
                    prep = _prep(y, s)
                    pt = weighted_curve_metrics(prep, np.ones(len(y)))
                    bd = {k: np.empty(B) for k in EXP1_METRICS}
                    for b in range(B):
                        r = weighted_curve_metrics(prep, W[b])
                        for k in EXP1_METRICS:
                            bd[k][b] = r[k]
                    draws[f][m] = bd
                    per_fam[f]["methods"][m] = {**{k: round(pt[k], 4) for k in EXP1_METRICS}, **{f"{k}_ci95": ci95(bd[k]) for k in EXP1_METRICS}}

            macro, macro_draws = {}, {}
            for m in methods:
                macro[m], macro_draws[m] = {}, {}
                for k in EXP1_METRICS:
                    ptv = float(np.mean([per_fam[f]["methods"][m][k] for f in rfams]))
                    md = np.mean([draws[f][m][k] for f in rfams], axis=0)
                    macro_draws[m][k] = md
                    macro[m][k] = round(ptv, 4)
                    macro[m][f"{k}_ci95"] = ci95(md)

            paired = {}
            for base in controls:
                key = f"CAS_SAE_Contrastive_minus_{base}"
                paired[key] = {}
                for k in PAIRED_METRICS:
                    diff = macro_draws["CAS_SAE_Contrastive"][k] - macro_draws[base][k]
                    pt = macro["CAS_SAE_Contrastive"][k] - macro[base][k]
                    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                    p_le = float(np.mean(diff <= 0))
                    p_ge = float(np.mean(diff >= 0))
                    paired[key][k] = {
                        "diff": round(float(pt), 4),
                        "diff_ci95": [round(float(lo), 4), round(float(hi), 4)],
                        "p_two_sided": round(float(min(1.0, 2.0 * min(p_le, p_ge))), 4),
                        "ci_excludes_zero": bool((lo > 0) or (hi < 0)),
                        "cas_sae_wins_ci": bool(lo > 0),
                    }
            regime_macro[rname], regime_paired[rname], regime_per_family[rname] = macro, paired, per_fam

        per_seed[str(seed)] = {"macro": regime_macro, "paired_vs_cas_sae": regime_paired, "per_family": regime_per_family, "elapsed_sec": round(time.time() - ts, 1)}
        print(f"[Round5-NM] seed {seed} done ({per_seed[str(seed)]['elapsed_sec']}s)", flush=True)
        for rname in regimes:
            c = regime_macro[rname]["CAS_SAE_Contrastive"]
            v = regime_macro[rname]["Vanilla_SAE_Contrastive"]
            rp = regime_macro[rname]["Random_Dict_Proj_Topq"]
            dv = regime_paired[rname]["CAS_SAE_Contrastive_minus_Vanilla_SAE_Contrastive"]["auroc"]
            dr = regime_paired[rname]["CAS_SAE_Contrastive_minus_Random_Dict_Proj_Topq"]["auroc"]
            print(f"  {rname:32s} | CAS={c['auroc']:.4f}/{c['auprc']:.4f}/{c['sens_at_1pct_fpr']:.4f} | Van={v['auroc']:.4f} (d={dv['diff']:+.4f}, excl0={dv['ci_excludes_zero']}) | RandP={rp['auroc']:.4f} (d={dr['diff']:+.4f}, excl0={dr['ci_excludes_zero']})", flush=True)

    multiseed_macro, multiseed_paired = {}, {}
    for rname in regimes:
        multiseed_macro[rname] = {}
        for m in methods:
            multiseed_macro[rname][m] = {}
            for k in EXP1_METRICS:
                vals = [per_seed[str(s)]["macro"][rname][m][k] for s in seeds]
                multiseed_macro[rname][m][f"{k}_mean"] = round(float(np.mean(vals)), 4)
                multiseed_macro[rname][m][f"{k}_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
                multiseed_macro[rname][m][f"{k}_per_seed"] = vals
        multiseed_paired[rname] = {}
        for base in controls:
            key = f"CAS_SAE_Contrastive_minus_{base}"
            multiseed_paired[rname][key] = {}
            for k in PAIRED_METRICS:
                diffs = [per_seed[str(s)]["paired_vs_cas_sae"][rname][key][k]["diff"] for s in seeds]
                lo_vals = [per_seed[str(s)]["paired_vs_cas_sae"][rname][key][k]["diff_ci95"][0] for s in seeds]
                hi_vals = [per_seed[str(s)]["paired_vs_cas_sae"][rname][key][k]["diff_ci95"][1] for s in seeds]
                excl = [per_seed[str(s)]["paired_vs_cas_sae"][rname][key][k]["ci_excludes_zero"] for s in seeds]
                wins = [per_seed[str(s)]["paired_vs_cas_sae"][rname][key][k]["cas_sae_wins_ci"] for s in seeds]
                multiseed_paired[rname][key][k] = {
                    "diff_mean": round(float(np.mean(diffs)), 4),
                    "diff_sd": round(float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0, 4),
                    "mean_ci95": [round(float(np.mean(lo_vals)), 4), round(float(np.mean(hi_vals)), 4)],
                    "seeds_ci_excludes_zero": int(sum(excl)),
                    "seeds_cas_sae_wins_ci": int(sum(wins)),
                    "n_seeds": len(seeds),
                    "per_seed_diff": diffs,
                }

    out_obj = {
        "experiment": "round5_nearmiss_pfam_clan_adversarial_necessity",
        "model": args.model,
        "device": device,
        "audit_layers": audit_layers,
        "n_train_pos": args.n_train_pos,
        "seeds": seeds,
        "n_boot": args.n_boot,
        "regimes_summary": {k: {kk: vv for kk, vv in v.items() if kk != "pos_indices"} for k, v in regimes.items()},
        "multiseed_macro": multiseed_macro,
        "multiseed_paired_vs_cas_sae": multiseed_paired,
        "per_seed": per_seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    assert all_finite(out_obj), "Non-finite value detected!"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"[Round5-NM] Saved finite results to {out_path} ({out_obj['elapsed_sec']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--near_miss_json", default="data/bioaudit_near_miss_clan_decoys.json")
    ap.add_argument("--leakage_json", default="results/vista_round4_leakage_utility_safety_650M.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--n_train_pos", type=int, default=40)
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=20)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--max_families", type=int, default=None)
    ap.add_argument("--max_pos", type=int, default=None)
    ap.add_argument("--max_neg", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", required=True)
    run_nearmiss(ap.parse_args())


if __name__ == "__main__":
    main()
