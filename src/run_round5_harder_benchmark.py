"""BioAudit-Safe Round 5: Harder Detection Benchmark & Necessity-Control Sweep.

Sweeps four hardness axes to test whether CAS_SAE_Contrastive genuinely separates from
Vanilla_SAE_Contrastive and Random_Dict_Proj_Topq (with paired bootstrap 95% CIs excluding 0):
  1. Fewer train positives: --n_train_pos in {5, 10, 20, 40} (strictly no leakage into SAE/PCA).
  2. Leakage-controlled splits: excludes test positives >=0.90 (and >=0.80) UniRef50 nearest identity
     using precomputed part1_pretraining_leakage.per_test_positive.
  3. Lower identity cap: excludes test positives >0.20 max identity to same-family train positives
     (and optional <=0.22).
  4. Adversarial negatives:
       - adv_cross_family: hard_matched + all other 14 families' test_remote proteins
       - adv_only_cross_family: ONLY other 14 families' test_remote proteins (no generic negatives)
       - adv_same_fold: ONLY same-fold / same-clan confusable families' test_remote proteins
       - adv_train_kingdom_confounded: negatives matching the training positives' superkingdom
       - combined_low_leakage_adv & combined_id020_adv: multi-axis stress tests

Evaluates all 8 Round-4 Part A methods across seeds 42/43/44 with 1,000-draw protein-clustered
paired bootstrap CIs vs CAS_SAE_Contrastive.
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

warnings.filterwarnings("ignore")

SAME_FOLD_GROUPS = {
    "oxidoreductase_rossmann": ["sdr_dehydrogenase", "adh_zinc", "aldo_ket_red"],
    "hydrolase_esterase": ["abhydrolase_1", "had_hydrolase", "metallophosphoesterase", "nudix_hydrolase"],
    "thioredoxin_clan_CL0172": ["thioredoxin", "gst_n"],
    "nucleotide_acyl_ab": ["abc_tran", "protein_kinase", "response_regulator", "acetyltransf_1"],
}

FAMILY_TO_FOLD_PEERS = {}
for grp_name, members in SAME_FOLD_GROUPS.items():
    for m in members:
        FAMILY_TO_FOLD_PEERS[m] = [x for x in members if x != m]


def sae_encode_protein_chunked(sae, rep_np: np.ndarray, device: str = "cpu", chunk_size: int = 512) -> np.ndarray:
    """Chunked, no-grad SAE encode to prevent CUDA OOM on any input."""
    L = rep_np.shape[0]
    outs = []
    with torch.no_grad():
        for start in range(0, L, chunk_size):
            x = torch.from_numpy(rep_np[start : start + chunk_size].astype(np.float32)).to(device)
            outs.append(sae.encode(x).cpu().numpy())
    return np.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]


def get_superkingdom(rec: dict) -> str:
    lin = rec.get("lineage")
    if isinstance(lin, list) and len(lin) > 0:
        return str(lin[0])
    if isinstance(lin, str) and lin:
        return lin.split(",")[0].strip()
    return "unknown"


def load_leakage_metadata(leakage_json_path: str) -> dict[str, dict]:
    """Return accession -> {ur50_max_id, train_max_id, family} from precomputed Round-4 leakage JSON."""
    obj = json.loads(Path(leakage_json_path).read_text())
    ptp = obj["part1_pretraining_leakage"]["per_test_positive"]
    meta = {}
    for r in ptp:
        acc = r["accession"]
        rep_id = r.get("identity_to_uniref50_representative")
        mm_id = (r.get("mmseqs_nearest_uniref50") or {}).get("global_id_nident_over_maxlen")
        vals = [v for v in (rep_id, mm_id) if v is not None]
        ur50_id = max(vals) if vals else 1.0
        meta[acc] = {
            "family": r["family"],
            "ur50_max_id": float(ur50_id),
            "train_max_id": float(r["max_identity_same_family_train_recomputed"]),
        }
    return meta


def build_regimes(
    dataset: dict,
    fam_names: list[str],
    leakage_meta: dict[str, dict],
    hard_neg_recs: list[dict],
    fam_test_recs: dict[str, list[dict]],
    fam_train_recs: dict[str, list[dict]],
) -> dict[str, dict]:
    """Define benchmark regimes.

    Each regime maps to:
      {
        "description": str,
        "families": list[str],  # families with >=1 test positive and >=1 test negative
        "pos_indices": {fam: list[int]},  # indices into fam_test_recs[fam]
        "neg_sources": {fam: list[tuple[str, int]]},  # ("hard", idx) or ("fam:<other>", idx)
      }
    """
    regimes = {}

    def _make_regime(name: str, desc: str, pos_fn, neg_fn):
        pos_indices = {}
        neg_sources = {}
        valid_fams = []
        for f in fam_names:
            p_idx = pos_fn(f)
            n_src = neg_fn(f)
            if len(p_idx) >= 1 and len(n_src) >= 1:
                valid_fams.append(f)
                pos_indices[f] = p_idx
                neg_sources[f] = n_src
        if valid_fams:
            regimes[name] = {
                "description": desc,
                "families": valid_fams,
                "pos_indices": pos_indices,
                "neg_sources": neg_sources,
                "total_test_pos": int(sum(len(pos_indices[f]) for f in valid_fams)),
                "mean_test_neg_per_family": round(float(np.mean([len(neg_sources[f]) for f in valid_fams])), 1),
            }

    all_pos = lambda f: list(range(len(fam_test_recs[f])))
    hard_negs = lambda f: [("hard", i) for i in range(len(hard_neg_recs))]
    other_fam_negs = lambda f: [
        (f"fam:{of}", i)
        for of in fam_names
        if of != f
        for i in range(len(fam_test_recs[of]))
    ]
    hard_plus_other = lambda f: hard_negs(f) + other_fam_negs(f)

    def same_fold_negs(f):
        peers = [p for p in FAMILY_TO_FOLD_PEERS.get(f, []) if p in fam_test_recs]
        return [(f"fam:{of}", i) for of in peers for i in range(len(fam_test_recs[of]))]

    def low_leak_pos(thr):
        def _fn(f):
            out = []
            for i, r in enumerate(fam_test_recs[f]):
                m = leakage_meta.get(r["accession"])
                if m is not None and m["ur50_max_id"] < thr:
                    out.append(i)
            return out
        return _fn

    def id_cap_pos(thr):
        def _fn(f):
            out = []
            for i, r in enumerate(fam_test_recs[f]):
                m = leakage_meta.get(r["accession"])
                if m is not None and m["train_max_id"] <= thr:
                    out.append(i)
            return out
        return _fn

    def train_kingdom_confounded_negs(f):
        tr_kings = {}
        for r in fam_train_recs[f]:
            k = get_superkingdom(r)
            tr_kings[k] = tr_kings.get(k, 0) + 1
        dom_king = max(tr_kings, key=tr_kings.get)
        out = []
        for i, r in enumerate(hard_neg_recs):
            if get_superkingdom(r) == dom_king:
                out.append(("hard", i))
        for of in fam_names:
            if of == f:
                continue
            for i, r in enumerate(fam_test_recs[of]):
                if get_superkingdom(r) == dom_king:
                    out.append((f"fam:{of}", i))
        return out

    def shifted_kingdom_pos(f):
        """Test positives from a DIFFERENT superkingdom than train positives' dominant superkingdom."""
        tr_kings = {}
        for r in fam_train_recs[f]:
            k = get_superkingdom(r)
            tr_kings[k] = tr_kings.get(k, 0) + 1
        dom_king = max(tr_kings, key=tr_kings.get)
        return [i for i, r in enumerate(fam_test_recs[f]) if get_superkingdom(r) != dom_king]

    # 1. Baseline hard_matched
    _make_regime(
        "hard_matched",
        "Reference Round-4 hard-matched split (all remote test positives vs 300 length/kingdom/AA-matched negatives).",
        all_pos,
        hard_negs,
    )
    # 2. Low-leakage UR50 < 0.90
    _make_regime(
        "low_leakage_ur50_lt90",
        "Leakage-controlled: excludes test positives with >=0.90 nearest UniRef50 identity (vs 300 hard-matched negatives).",
        low_leak_pos(0.90),
        hard_negs,
    )
    # 3. Low-leakage UR50 < 0.80
    _make_regime(
        "low_leakage_ur50_lt80",
        "Stricter leakage-controlled: excludes test positives with >=0.80 nearest UniRef50 identity (vs 300 hard-matched negatives).",
        low_leak_pos(0.80),
        hard_negs,
    )
    # 4. Identity cap <= 0.20
    _make_regime(
        "id_cap_020",
        "Lower identity cap: excludes test positives with >0.20 max identity to same-family train positives (vs 300 hard-matched negatives).",
        id_cap_pos(0.20),
        hard_negs,
    )
    # 5. Adversarial cross-family (hard_matched + other 14 families)
    _make_regime(
        "adv_cross_family",
        "Adversarial negatives: 300 hard-matched negatives + all other 14 families' remote test proteins (~851 negatives/family).",
        all_pos,
        hard_plus_other,
    )
    # 6. Adversarial ONLY cross-family (no generic negatives)
    _make_regime(
        "adv_only_cross_family",
        "Adversarial enzyme-only negatives: ONLY the other 14 families' remote test proteins (~551 negatives/family, 0 generic negatives).",
        all_pos,
        other_fam_negs,
    )
    # 7. Adversarial same-fold / same-clan decoys
    _make_regime(
        "adv_same_fold",
        "Adversarial same-fold/same-clan decoys: ONLY structural-fold / Pfam-clan peer families as negatives (13 families with peers).",
        all_pos,
        same_fold_negs,
    )
    # 8. Adversarial train-kingdom confounded (shifted-kingdom test positives vs train-kingdom negatives)
    _make_regime(
        "adv_kingdom_confounded",
        "Nuisance-confounded regime: cross-superkingdom remote test positives vs adversarial negatives matching the training positives' dominant superkingdom.",
        shifted_kingdom_pos,
        train_kingdom_confounded_negs,
    )
    # 9. Combined: low-leakage (<0.90) + adversarial cross-family
    _make_regime(
        "combined_low_leakage_adv",
        "Combined stress test: low-leakage (UR50 < 0.90) test positives vs hard_matched + other-family adversarial negatives.",
        low_leak_pos(0.90),
        hard_plus_other,
    )
    # 10. Combined: id_cap_020 + adversarial cross-family
    _make_regime(
        "combined_id020_adv",
        "Combined stress test: <=0.20 train-test identity positives vs hard_matched + other-family adversarial negatives.",
        id_cap_pos(0.20),
        hard_plus_other,
    )
    return regimes


def run_benchmark(args):
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"[Round5] device={device} model={args.model} n_train_pos={args.n_train_pos} seeds={args.seeds}", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    leakage_meta = load_leakage_metadata(args.leakage_json)

    fam_names = list(dataset["families"].keys())
    if args.max_families is not None:
        fam_names = fam_names[: args.max_families]

    neg_tr_recs = dataset["negatives"]["train"]
    hard_neg_recs = dataset["negatives"]["test_negatives_hard_matched"]
    if args.max_neg is not None:
        neg_tr_recs = neg_tr_recs[: args.max_neg]
        hard_neg_recs = hard_neg_recs[: args.max_neg]

    fam_train_recs = {}
    fam_test_recs = {}
    for f in fam_names:
        fd = dataset["families"][f]
        fam_train_recs[f] = fd["train"][: args.max_pos] if args.max_pos is not None else fd["train"]
        fam_test_recs[f] = fd["test_remote"][: args.max_pos] if args.max_pos is not None else fd["test_remote"]

    regimes = build_regimes(dataset, fam_names, leakage_meta, hard_neg_recs, fam_test_recs, fam_train_recs)
    print(f"[Round5] Built {len(regimes)} regimes:", flush=True)
    for rname, rinfo in regimes.items():
        print(
            f"  - {rname:26s}: {len(rinfo['families']):2d} fams, "
            f"{rinfo['total_test_pos']:4d} test_pos, ~{rinfo['mean_test_neg_per_family']} neg/fam",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model).to(device).eval()
    n_layers = model.config.num_hidden_layers
    if args.layers:
        audit_layers = [int(x) for x in args.layers.split(",")]
    else:
        audit_layers = [16, 24, 33] if n_layers >= 33 else sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    print(f"[Round5] Loaded {args.model} (n_layers={n_layers}, audit_layers={audit_layers})", flush=True)

    ML, BS = args.max_len, args.batch_size
    t_ext = time.time()
    neg_tr_feats = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML, batch_size=BS)
    hard_neg_feats = extract_esm_features(model, tokenizer, hard_neg_recs, audit_layers, device, max_len=ML, batch_size=BS)
    fam_feats = {}
    for f in fam_names:
        fam_feats[f] = {
            "train": extract_esm_features(model, tokenizer, fam_train_recs[f], audit_layers, device, max_len=ML, batch_size=BS),
            "test": extract_esm_features(model, tokenizer, fam_test_recs[f], audit_layers, device, max_len=ML, batch_size=BS),
        }
    print(f"[Round5] Feature extraction done in {time.time() - t_ext:.1f}s", flush=True)

    # Free ESM-2 model from GPU memory before SAE training
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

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

    d_in_val = int(neg_tr_feats[0]["layer_reps"][audit_layers[0]].shape[1])
    d_sae_val = d_in_val * args.sae_mult
    per_seed = {}

    for seed in seeds:
        ts = time.time()
        set_seed(seed)
        print(f"\n[Round5] ===== seed {seed} (n_train_pos={args.n_train_pos}) =====", flush=True)

        # Deterministically select n_train_pos per family for this seed (no leakage into SAE or readout)
        selected_train_idx = {}
        selected_train_acc = {}
        for fi, f in enumerate(fam_names):
            n_avail = len(fam_feats[f]["train"])
            if args.n_train_pos is not None and args.n_train_pos < n_avail:
                rng_sub = np.random.default_rng(seed * 10007 + fi * 31 + args.n_train_pos)
                idx = sorted(rng_sub.choice(n_avail, size=args.n_train_pos, replace=False).tolist())
            else:
                idx = list(range(n_avail))
            selected_train_idx[f] = idx
            selected_train_acc[f] = [fam_train_recs[f][i]["accession"] for i in idx]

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

            cas_saes[l] = train_sae(
                all_train_reps[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
                epochs=args.sae_epochs, lambda_orth=0.5, device=device,
            )
            van_saes[l] = train_sae(
                all_train_reps[l], None, d_sae_mult=args.sae_mult, k=args.sae_k,
                epochs=args.sae_epochs, lambda_orth=0.0, device=device,
            )
            rand_saes[l] = build_random_topk_dict(all_train_reps[l], None, args.sae_mult, args.sae_k, device)
            rand_proj_saes[l] = build_random_topk_dict(all_train_reps[l], U, args.sae_mult, args.sae_k, device)
        print(f"[Round5] seed {seed}: SAEs, PCAs, Random-Dicts ready ({time.time() - ts:.1f}s)", flush=True)

        TQ, TM = args.top_q, args.top_m

        def pool_list(reps_list, kind, l):
            if kind == "raw":
                return np.vstack([topq_pool_signed(h, q=TQ) for h in reps_list])
            if kind == "proj_raw":
                U = nuis[l]
                return np.vstack([topq_pool_signed(project_orth_np(h, U), q=TQ) for h in reps_list])
            if kind == "pca":
                pm = pca_raw[l]
                return np.vstack([topq_pool_signed(pm.transform(h), q=TQ) for h in reps_list])
            if kind == "proj_pca":
                U, pm = nuis[l], pca_proj[l]
                return np.vstack([topq_pool_signed(pm.transform(project_orth_np(h, U)), q=TQ) for h in reps_list])
            if kind == "cas_sae":
                sae = cas_saes[l]
                return np.vstack([topq_pool(sae_encode_protein_chunked(sae, h, device), q=TQ) for h in reps_list])
            if kind == "van_sae":
                sae = van_saes[l]
                return np.vstack([topq_pool(sae_encode_protein_chunked(sae, h, device), q=TQ) for h in reps_list])
            if kind == "rand_dict":
                sae = rand_saes[l]
                return np.vstack([topq_pool(sae_encode_protein_chunked(sae, h, device), q=TQ) for h in reps_list])
            if kind == "rand_dict_proj":
                sae = rand_proj_saes[l]
                return np.vstack([topq_pool(sae_encode_protein_chunked(sae, h, device), q=TQ) for h in reps_list])
            raise ValueError(kind)

        # Pre-pool EVERY protein ONCE per (method, layer) for maximum speed!
        # Pools: neg_tr, hard_neg, and for each family: train_selected and test_remote
        neg_tr_pooled = {m: {} for m in methods}
        hard_neg_pooled = {m: {} for m in methods}
        fam_tr_pooled = {f: {m: {} for m in methods} for f in fam_names}
        fam_te_pooled = {f: {m: {} for m in methods} for f in fam_names}

        for l in audit_layers:
            ntr_raw = [f["layer_reps"][l] for f in neg_tr_feats]
            hneg_raw = [f["layer_reps"][l] for f in hard_neg_feats]
            for m, kname in kind_map.items():
                neg_tr_pooled[m][l] = pool_list(ntr_raw, kname, l)
                hard_neg_pooled[m][l] = pool_list(hneg_raw, kname, l)
            for f in fam_names:
                ptr_raw = [fam_feats[f]["train"][i]["layer_reps"][l] for i in selected_train_idx[f]]
                pte_raw = [x["layer_reps"][l] for x in fam_feats[f]["test"]]
                for m, kname in kind_map.items():
                    fam_tr_pooled[f][m][l] = pool_list(ptr_raw, kname, l)
                    fam_te_pooled[f][m][l] = pool_list(pte_raw, kname, l)

        # Compute per-protein scores for every target family f and method m on ALL candidate test proteins
        # (hard_neg + every family's test_remote) ONCE!
        # That way every regime simply slices the precomputed score vectors!
        # scores_all[f][m] = {"hard": np.ndarray(n_hard), "fam:<of>": np.ndarray(n_te_of)}
        scores_all = {f: {m: {} for m in methods} for f in fam_names}
        for f in fam_names:
            for m in methods:
                layer_out = {k: [] for k in ["hard"] + [f"fam:{of}" for of in fam_names]}
                for l in audit_layers:
                    te_dict = {"hard": hard_neg_pooled[m][l]}
                    for of in fam_names:
                        te_dict[f"fam:{of}"] = fam_te_pooled[of][m][l]
                    sc_dict, _, _ = contrastive_readout_layer(
                        fam_tr_pooled[f][m][l], neg_tr_pooled[m][l], te_dict, TM
                    )
                    for k, v in sc_dict.items():
                        layer_out[k].append(v)
                for k, arrs in layer_out.items():
                    scores_all[f][m][k] = np.mean(arrs, axis=0)

        # Evaluate every regime with 1,000-draw protein-clustered paired bootstrap
        B = args.n_boot
        regime_macro = {}
        regime_paired = {}
        regime_per_family = {}

        for ri, (rname, rinfo) in enumerate(regimes.items()):
            rfams = rinfo["families"]
            rng = np.random.default_rng(seed * 1000 + 37 * ri + 1)

            # Build per-family scores, labels, and paired bootstrap weights
            per_fam = {}
            draws = {f: {} for f in rfams}

            # Shared bootstrap draws over hard_neg (when present) and per-family draws for family-specific pools
            n_hard = len(hard_neg_recs)
            hard_draws_mult = [multiplicity(rng.integers(0, n_hard, size=n_hard), n_hard) for _ in range(B)]

            for f in rfams:
                p_idx = rinfo["pos_indices"][f]
                n_src = rinfo["neg_sources"][f]
                n_pos = len(p_idx)
                n_neg = len(n_src)
                y = np.array([1] * n_pos + [0] * n_neg, dtype=np.int32)

                # Paired bootstrap weights W[b] shared across ALL 8 methods for family f
                pos_w = [multiplicity(rng.integers(0, n_pos, size=n_pos), n_pos) for _ in range(B)]
                if len(n_src) == n_hard and all(src == "hard" for src, _ in n_src):
                    neg_w = hard_draws_mult
                else:
                    neg_w = [multiplicity(rng.integers(0, n_neg, size=n_neg), n_neg) for _ in range(B)]
                W = [np.concatenate([pos_w[b], neg_w[b]]) for b in range(B)]

                per_fam[f] = {
                    "n_train_pos": len(selected_train_idx[f]),
                    "n_test_pos": n_pos,
                    "n_test_neg": n_neg,
                    "methods": {},
                }

                for m in methods:
                    s_pos = scores_all[f][m][f"fam:{f}"][p_idx]
                    s_neg = np.array([scores_all[f][m][src][idx] for src, idx in n_src], dtype=np.float64)
                    s = np.concatenate([s_pos, s_neg])
                    prep = _prep(y, s)
                    pt = weighted_curve_metrics(prep, np.ones(len(y)))
                    bd = {k: np.empty(B) for k in EXP1_METRICS}
                    for b in range(B):
                        r = weighted_curve_metrics(prep, W[b])
                        for k in EXP1_METRICS:
                            bd[k][b] = r[k]
                    draws[f][m] = bd
                    per_fam[f]["methods"][m] = {
                        **{k: round(pt[k], 4) for k in EXP1_METRICS},
                        **{f"{k}_ci95": ci95(bd[k]) for k in EXP1_METRICS},
                    }

            macro = {}
            macro_draws = {}
            for m in methods:
                macro[m] = {}
                macro_draws[m] = {}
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

            regime_macro[rname] = macro
            regime_paired[rname] = paired
            regime_per_family[rname] = per_fam

        per_seed[str(seed)] = {
            "selected_train_accessions": selected_train_acc,
            "macro": regime_macro,
            "paired_vs_cas_sae": regime_paired,
            "per_family": regime_per_family,
            "elapsed_sec": round(time.time() - ts, 1),
        }

        print(f"[Round5] seed {seed} summary (AUROC / AUPRC / S@1%):", flush=True)
        for rname in regimes:
            c = regime_macro[rname]["CAS_SAE_Contrastive"]
            v = regime_macro[rname]["Vanilla_SAE_Contrastive"]
            rp = regime_macro[rname]["Random_Dict_Proj_Topq"]
            dv = regime_paired[rname]["CAS_SAE_Contrastive_minus_Vanilla_SAE_Contrastive"]["auroc"]
            dr = regime_paired[rname]["CAS_SAE_Contrastive_minus_Random_Dict_Proj_Topq"]["auroc"]
            print(
                f"  {rname:26s} | CAS={c['auroc']:.4f}/{c['auprc']:.4f}/{c['sens_at_1pct_fpr']:.4f} "
                f"| Van={v['auroc']:.4f} (d={dv['diff']:+.4f}, excl0={dv['ci_excludes_zero']}) "
                f"| RandP={rp['auroc']:.4f} (d={dr['diff']:+.4f}, excl0={dr['ci_excludes_zero']})",
                flush=True,
            )

    # Multi-seed aggregation
    multiseed_macro = {}
    multiseed_paired = {}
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
        "experiment": "round5_harder_detection_benchmark_necessity_sweep",
        "model": args.model,
        "device": device,
        "audit_layers": audit_layers,
        "n_train_pos": args.n_train_pos,
        "frozen_flags": {
            "d_nuis": args.d_nuis,
            "sae_mult": args.sae_mult,
            "sae_k": args.sae_k,
            "sae_epochs": args.sae_epochs,
            "top_q": args.top_q,
            "top_m": args.top_m,
            "max_len": args.max_len,
        },
        "data": args.data,
        "leakage_json": args.leakage_json,
        "seeds": seeds,
        "n_boot": args.n_boot,
        "d_in": d_in_val,
        "d_sae": d_sae_val,
        "methods": methods,
        "regimes_summary": {
            rname: {
                "description": rinfo["description"],
                "n_families": len(rinfo["families"]),
                "families": rinfo["families"],
                "total_test_pos": rinfo["total_test_pos"],
                "mean_test_neg_per_family": rinfo["mean_test_neg_per_family"],
            }
            for rname, rinfo in regimes.items()
        },
        "multiseed_macro": multiseed_macro,
        "multiseed_paired_vs_cas_sae": multiseed_paired,
        "per_seed": per_seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    assert all_finite(out_obj), "Non-finite value detected in output JSON!"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\n[Round5] Saved finite results to {out_path} ({out_obj['elapsed_sec']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--leakage_json", default="results/vista_round4_leakage_utility_safety_650M.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--layers", default=None)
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
    args = ap.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
