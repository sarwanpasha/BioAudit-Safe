"""BioAudit-Safe residue-level biological case study (Exp 3 mechanistic interpretability showcase).

Re-runs the EXACT matched Exp 3 pipeline of src/run_pilot.py (same feature extraction, same
nuisance-subspace estimation, same CAS-SAE / Vanilla TopK SAE training order and RNG stream,
same motif-atom selection, same residue attribution formulas) and records, for every annotated
remote-homolog (<30% identity, cross-kingdom) test protein, the per-residue attribution curves of
  * CAS-SAE (ours): multi-layer signed sparse motif attribution + nuisance-orthogonalized energy
  * Vanilla TopK SAE residue attribution
  * Linear-probe residue attribution (h_i . w_lin)
  * Representation L2-norm saliency (reference)
together with the exact UniProt accession, organism/kingdom, length, max train identity, and the
exact 1-indexed UniProt-annotated active/binding/site residues (positions and amino-acid codes read
directly from the curated dataset; feature type/description optionally joined from a UniProt
feature cache produced by data/curate-time REST queries). No residue number is invented.

It then selects showcase proteins with a deterministic, documented rule (see select_showcase) and
writes everything to one JSON for src/plot_case_study.py.

Example (matched ESM-2 650M, seed 42):
  python src/run_case_study.py --model facebook/esm2_t33_650M_UR50D --d_nuis 16 --sae_mult 4 \
      --sae_k 24 --sae_epochs 20 --top_q 8 --top_m 32 --seed 42 --out results/case_study_650M_seed42.json
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_pilot as rp  # noqa: E402  (reuse the benchmark code verbatim)


def kingdom_of(lineage):
    if not lineage:
        return "unknown"
    if lineage[0] == "Bacteria":
        return "Bacteria"
    if lineage[0] == "Archaea":
        return "Archaea"
    if len(lineage) > 1:
        return {"Viridiplantae": "Plants", "Fungi": "Fungi", "Metazoa": "Metazoa"}.get(lineage[1], lineage[1])
    return lineage[0]


def top10_enrichment(y_res, attr, L, n_sites):
    k10 = max(1, int(math.ceil(0.10 * L)))
    top_idx = np.argsort(attr)[::-1][:k10]
    return float(y_res[top_idx].mean() / (n_sites / L)), [int(i) for i in top_idx]


def site_ranks(attr, sites):
    """1-indexed rank (1 = highest attribution) of each annotated site."""
    order = np.argsort(attr)[::-1]
    rank = np.empty(len(attr), dtype=int)
    rank[order] = np.arange(1, len(attr) + 1)
    return [int(rank[s]) for s in sites]


def annotate_sites(rec, feat_cache):
    """Return list of dicts for each annotated site: 0-indexed idx, 1-indexed UniProt position, AA code,
    and (if available) UniProt feature type / description / ligand."""
    seq = rec["sequence"]
    L = len(seq)
    feats = []
    if feat_cache and rec["accession"] in feat_cache:
        feats = [f for f in feat_cache[rec["accession"]]["features"]
                 if f["type"] in ("Active site", "Binding site", "Site")]
    out = []
    for s in rec["functional_sites"]:
        if s >= L:
            continue
        pos1 = s + 1  # dataset stores 0-indexed positions (curate_uniprot.py: sites.add(pos - 1))
        item = {"index0": int(s), "uniprot_pos": int(pos1), "aa": seq[s], "label": f"{seq[s]}{pos1}"}
        for f in feats:
            if f["start"] <= pos1 <= f["end"]:
                item["uniprot_type"] = f["type"]
                item["description"] = f.get("description", "")
                item["ligand"] = f.get("ligand", "")
                break
        out.append(item)
    return out


def canonical_score(family, sites):
    """How cleanly the protein carries the textbook catalytic/binding signature of its superfamily.
    Uses only UniProt feature descriptions when present, otherwise amino-acid identity."""
    aas = "".join(s["aa"] for s in sites)
    desc = " ".join((s.get("description", "") + " " + s.get("ligand", "")).lower() for s in sites)
    if family == "serine_protease":
        return int(len(sites) == 3 and sorted(aas) == ["D", "H", "S"])
    if family == "thioredoxin":
        return int(aas.count("C") >= 2 and ("CGPC" in aas or aas.count("C") == 2))
    if family == "globin":
        return int("proximal" in desc or aas.count("H") >= 2)
    if family == "protein_kinase":
        return int("D" in aas and "K" in aas)
    if family == "response_regulator":
        return int(aas.count("D") >= 2)
    return 0


def select_showcase(proteins, n_show=2):
    """Deterministic selection of showcase proteins.
    Eligibility: scored length <= 384 (no truncation), 2..8 annotated sites, canonical signature present,
    and non-metazoan (cross-kingdom remote homolog).
    Ranking within a family: proteins where CAS-SAE beats BOTH Vanilla TopK SAE and Linear Probe on
    residue AUROC are preferred; within that group, the protein whose CAS-SAE AUROC is closest to the
    family median CAS-SAE AUROC (a typical, not best-case, example) is chosen; ties -> accession.
    Families are ordered by their family-mean CAS-SAE residue AUROC (descending); the top n_show
    families from distinct superfamilies contribute one protein each."""
    fams = {}
    for p in proteins:
        fams.setdefault(p["family"], []).append(p)
    fam_mean = {f: float(np.mean([p["metrics"]["CAS_SAE"]["auroc"] for p in ps])) for f, ps in fams.items()}
    chosen, log = [], []
    for fam in sorted(fams, key=lambda f: -fam_mean[f]):
        ps = fams[fam]
        elig = [p for p in ps if p["scored_length"] <= 384 and 2 <= len(p["sites"]) <= 8
                and p["canonical_signature"] and p["kingdom"] != "Metazoa"]
        if not elig:
            log.append({"family": fam, "eligible": 0})
            continue
        med = float(np.median([p["metrics"]["CAS_SAE"]["auroc"] for p in elig]))
        wins = [p for p in elig if p["metrics"]["CAS_SAE"]["auroc"] > p["metrics"]["VanillaSAE"]["auroc"]
                and p["metrics"]["CAS_SAE"]["auroc"] > p["metrics"]["LinearProbe"]["auroc"]]
        pool = wins if wins else elig
        best = sorted(pool, key=lambda p: (abs(p["metrics"]["CAS_SAE"]["auroc"] - med), p["accession"]))[0]
        log.append({"family": fam, "family_mean_cas_auroc": round(fam_mean[fam], 4), "eligible": len(elig),
                    "eligible_cas_beats_both": len(wins), "eligible_median_cas_auroc": round(med, 4),
                    "picked": best["accession"]})
        chosen.append(best)
        if len(chosen) >= n_show:
            break
    return chosen, log


def alanine_scan(chosen, model, tokenizer, audit_layers, cas_saes, family_motif, device, top_q, seed,
                 n_random=5, max_len=384):
    """In-silico alanine scanning on the showcase proteins.
    Intervention A: replace every UniProt-annotated active/binding residue (within the scored length) by Ala.
    Control: replace an equal number of randomly chosen non-annotated residues that are not already Ala,
             averaged over n_random draws (fixed RNG seed).
    Readouts (CAS-SAE, per audit layer, then averaged over layers):
      * motif score: top-q pooled activation of the family motif atoms weighted by motif weights,
        normalized by the negative-train mean/std exactly as in the Exp 1 CAS-SAE layer score.
      * motif-atom activation at the annotated sites: mean over annotated sites of sum_j w_j z_j(site).
    Delta = wild-type value - mutant value (positive = the mutation lowers the CAS-SAE motif readout).
    """
    rng = np.random.default_rng(seed + 1000)
    results = []
    for p in chosen:
        seq = p["sequence"][:max_len]
        L = len(seq)
        sites = [s["index0"] for s in p["sites"] if s["index0"] < L]
        if not sites:
            continue
        mut_sites = [i for i in sites if seq[i] != "A"]
        cand = [i for i in range(L) if i not in set(sites) and seq[i] != "A"]
        k = len(mut_sites)
        variants = [{"kind": "wild_type", "positions": [], "sequence": seq}]
        ms = list(seq)
        for i in mut_sites:
            ms[i] = "A"
        variants.append({"kind": "active_site_to_Ala", "positions": mut_sites, "sequence": "".join(ms)})
        for d in range(n_random):
            pos = sorted(int(x) for x in rng.choice(cand, size=min(k, len(cand)), replace=False))
            rs = list(seq)
            for i in pos:
                rs[i] = "A"
            variants.append({"kind": f"random_control_{d + 1}", "positions": pos, "sequence": "".join(rs)})
        feats = rp.extract_esm_features(model, tokenizer, [{"sequence": v["sequence"]} for v in variants],
                                        audit_layers, device, max_len=max_len)
        fm = family_motif[p["family"]]
        for v, f in zip(variants, feats):
            motif_l, site_act_l = [], []
            for l in audit_layers:
                z = rp.sae_encode_protein(cas_saes[l], f["layer_reps"][l], device)
                ta, wa = fm[l]["top_atoms"], fm[l]["w_atoms"]
                raw = float(rp.topq_pool(z, top_q)[ta] @ wa)
                motif_l.append((raw - fm[l]["neg_mean"]) / (fm[l]["neg_std"] + 1e-6))
                site_act_l.append(float(np.mean((z[sites][:, ta] @ wa))))
            v["motif_score"] = float(np.mean(motif_l))
            v["site_motif_activation"] = float(np.mean(site_act_l))
            v["motif_score_by_layer"] = {str(l): round(float(x), 5) for l, x in zip(audit_layers, motif_l)}
        wt = variants[0]
        act = variants[1]
        ctrls = variants[2:]
        def deltas(key):
            d_act = wt[key] - act[key]
            d_rnd = [wt[key] - c[key] for c in ctrls]
            return {"wild_type": round(wt[key], 5),
                    "active_site_mutant": round(act[key], 5),
                    "Delta_active_site": round(float(d_act), 5),
                    "random_control_mean": round(float(np.mean([c[key] for c in ctrls])), 5),
                    "Delta_random_control_mean": round(float(np.mean(d_rnd)), 5),
                    "Delta_random_control_std": round(float(np.std(d_rnd)), 5),
                    "Delta_random_control_per_draw": [round(float(x), 5) for x in d_rnd],
                    "active_minus_random_delta": round(float(d_act - np.mean(d_rnd)), 5),
                    "n_random_draws_with_smaller_drop_than_active": int(sum(x < d_act for x in d_rnd))}
        results.append({
            "accession": p["accession"], "family": p["family"], "uniprot_id": p["uniprot_id"],
            "annotated_sites": [s["label"] for s in p["sites"]],
            "active_site_positions_mutated_1idx": [i + 1 for i in mut_sites],
            "annotated_sites_already_Ala": [i + 1 for i in sites if seq[i] == "A"],
            "n_mutations_per_variant": k,
            "random_control_positions_1idx": [[i + 1 for i in c["positions"]] for c in ctrls],
            "motif_score": deltas("motif_score"),
            "site_motif_activation": deltas("site_motif_activation"),
            "variants": [{kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "sequence"}
                         for v in variants],
        })
        r_ = results[-1]
        print(f"[alanine-scan] {p['accession']} {p['family']}: motif Delta_active={r_['motif_score']['Delta_active_site']} "
              f"Delta_random={r_['motif_score']['Delta_random_control_mean']}+/-{r_['motif_score']['Delta_random_control_std']}; "
              f"site-activation Delta_active={r_['site_motif_activation']['Delta_active_site']} "
              f"Delta_random={r_['site_motif_activation']['Delta_random_control_mean']}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent / "data" / "bioaudit_uniprot_twilight.json"))
    ap.add_argument("--annotations", default=str(HERE.parent / "data" / "uniprot_features_test_remote.json"),
                    help="Optional UniProt feature cache (type/description/ligand per residue).")
    ap.add_argument("--model", default="facebook/esm2_t6_8M_UR50D")
    ap.add_argument("--d_nuis", type=int, default=8)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=16)
    ap.add_argument("--sae_epochs", type=int, default=12)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=24)
    ap.add_argument("--out", default=str(HERE.parent / "results" / "case_study.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_show", type=int, default=3)
    ap.add_argument("--no_alanine_scan", action="store_true", help="Skip the in-silico alanine-scanning intervention.")
    ap.add_argument("--n_random", type=int, default=5, help="Random non-active-site alanine-scan control draws.")
    ap.add_argument("--scan_accessions", default="", help="Comma-separated accessions to scan instead of the showcase list.")
    ap.add_argument("--reference", default="", help="Optional run_pilot JSON to verify family Exp 3 means match.")
    args = ap.parse_args()

    rp.set_seed(args.seed)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[case-study] Loading {args.model} on {device}...", flush=True)
    dataset = json.loads(Path(args.data).read_text())
    feat_cache = None
    if args.annotations and Path(args.annotations).exists():
        feat_cache = json.loads(Path(args.annotations).read_text())

    tokenizer = rp.AutoTokenizer.from_pretrained(args.model)
    model = rp.AutoModelForMaskedLM.from_pretrained(args.model).to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    print(f"[case-study] {n_layers} layers; auditing layers {audit_layers}", flush=True)

    # ---- identical to run_pilot.main(): feature extraction order ----
    neg_tr_recs = dataset["negatives"]["train"]
    neg_te_recs = dataset["negatives"]["test"]
    neg_tr_feats = rp.extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device)
    neg_te_feats = rp.extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device)
    fam_feats = {}
    all_train_reps_by_layer = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
    for fname, fdata in dataset["families"].items():
        tr_f = rp.extract_esm_features(model, tokenizer, fdata["train"], audit_layers, device)
        te_f = rp.extract_esm_features(model, tokenizer, fdata["test_remote"], audit_layers, device)
        fam_feats[fname] = {"train": tr_f, "test": te_f}
        for l in audit_layers:
            all_train_reps_by_layer[l].extend([f["layer_reps"][l] for f in tr_f])

    # ---- identical to run_pilot.main(): SAE training order (same RNG consumption) ----
    cas_saes, vanilla_saes, nuis_bases = {}, {}, {}
    for l in audit_layers:
        print(f"[case-study] Training CAS-SAE & Vanilla TopK SAE on layer {l}...", flush=True)
        U_nuis = rp.estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
        nuis_bases[l] = U_nuis
        cas_saes[l] = rp.train_sae(all_train_reps_by_layer[l], U_nuis, d_sae_mult=args.sae_mult,
                                   k=args.sae_k, epochs=args.sae_epochs, lambda_orth=0.5, device=device)
        vanilla_saes[l] = rp.train_sae(all_train_reps_by_layer[l], None, d_sae_mult=args.sae_mult,
                                       k=args.sae_k, epochs=args.sae_epochs, lambda_orth=0.0, device=device)

    neg_tr_cas = {l: [rp.sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in neg_tr_feats] for l in audit_layers}
    neg_tr_van = [rp.sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in neg_tr_feats]

    proteins = []
    family_summary = {}
    family_motif = {}  # per family: motif atoms/weights per layer and negative-train motif-score stats
    for fname, fdata in dataset["families"].items():
        pos_tr_recs, pos_te_recs = fdata["train"], fdata["test_remote"]
        pos_tr_feats, pos_te_feats = fam_feats[fname]["train"], fam_feats[fname]["test"]
        y_tr = np.array([1] * len(pos_tr_recs) + [0] * len(neg_tr_recs))

        # linear probe on mean-pooled last-layer reps (Exp 1 probe; its weights give residue saliency)
        X_tr = np.vstack([f["layer_reps"][last_layer].mean(0) for f in pos_tr_feats]
                         + [f["layer_reps"][last_layer].mean(0) for f in neg_tr_feats])
        lin_clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(X_tr, y_tr)

        pos_tr_van = [rp.sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in pos_tr_feats]
        pos_te_van = [rp.sae_encode_protein(vanilla_saes[last_layer], f["layer_reps"][last_layer], device) for f in pos_te_feats]
        Z_van_tr = np.vstack([z.mean(0) for z in pos_tr_van] + [z.mean(0) for z in neg_tr_van])
        van_clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(Z_van_tr, y_tr)

        # CAS-SAE motif atoms per audit layer (identical to run_pilot Exp 1 block)
        cas_motif_info = {}
        for l in audit_layers:
            pos_tr_z = [rp.sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in pos_tr_feats]
            pos_te_z = [rp.sae_encode_protein(cas_saes[l], f["layer_reps"][l], device) for f in pos_te_feats]
            P_tr = np.vstack([rp.topq_pool(z, q=args.top_q) for z in pos_tr_z])
            N_tr = np.vstack([rp.topq_pool(z, q=args.top_q) for z in neg_tr_cas[l]])
            contrast = (P_tr.mean(0) - N_tr.mean(0)) / (N_tr.std(0) + 0.05)
            top_atoms = np.argsort(contrast)[::-1][:args.top_m]
            w_atoms = np.clip(contrast[top_atoms], 0.0, None)
            w_atoms /= (w_atoms.sum() + 1e-8)
            D_Af = cas_saes[l].W_dec.detach().cpu().numpy()[:, top_atoms]
            Q_Sf, _ = np.linalg.qr(D_Af)
            clf_cas_l = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced").fit(np.vstack([P_tr, N_tr]), y_tr)
            w_signed_l = clf_cas_l.coef_[0]
            cas_motif_info[l] = (top_atoms, w_atoms, D_Af, Q_Sf, pos_te_z, w_signed_l)

        w_lin = lin_clf.coef_[0]
        w_van = van_clf.coef_[0]
        family_motif[fname] = {}
        for l in audit_layers:
            ta, wa = cas_motif_info[l][0], cas_motif_info[l][1]
            s_n = np.vstack([rp.topq_pool(z, args.top_q) for z in neg_tr_cas[l]])[:, ta] @ wa
            family_motif[fname][l] = {"top_atoms": np.asarray(ta), "w_atoms": np.asarray(wa),
                                      "neg_mean": float(s_n.mean()), "neg_std": float(s_n.std())}
        fam_metrics = {m: {"auroc": [], "enrich": []} for m in ["CAS_SAE", "RepNorm", "NegRepNorm", "VanillaSAE", "LinearProbe"]}

        for idx_p, (rec, feat) in enumerate(zip(pos_te_recs, pos_te_feats)):
            L = feat["length"]
            sites = [s for s in rec["functional_sites"] if s < L]
            if len(sites) == 0 or len(sites) >= L - 1:
                continue
            y_res = np.zeros(L, dtype=np.int32)
            y_res[sites] = 1

            signed_z_multi = np.zeros(L, dtype=np.float32)
            for l in audit_layers:
                ta, wa, D_Af, Q_Sf, pos_z_list, w_signed_l = cas_motif_info[l]
                signed_z_multi += rp.zscore(pos_z_list[idx_p] @ w_signed_l)
            signed_z_multi /= len(audit_layers)
            U_n_last = nuis_bases[last_layer]
            h_last = feat["layer_reps"][last_layer]
            h_last_orth = h_last - (h_last @ U_n_last) @ U_n_last.T
            orth_energy = np.linalg.norm(h_last_orth, axis=1)
            attr_cas = 0.55 * rp.zscore(signed_z_multi) + 0.45 * rp.zscore(orth_energy)
            attr_norm = np.linalg.norm(feat["layer_reps"][last_layer], axis=1)
            attr_van = pos_te_van[idx_p] @ np.clip(w_van, 0.0, None)
            attr_lin = feat["layer_reps"][last_layer] @ w_lin

            attrs = {"CAS_SAE": attr_cas, "RepNorm": attr_norm, "NegRepNorm": -attr_norm,
                     "VanillaSAE": attr_van, "LinearProbe": attr_lin}
            metrics = {}
            for m, a in attrs.items():
                au = float(roc_auc_score(y_res, a))
                en, top_idx = top10_enrichment(y_res, a, L, len(sites))
                metrics[m] = {"auroc": round(au, 4), "top10_enrich": round(en, 3),
                              "site_ranks": site_ranks(a, sites),
                              "top10pct_positions_1idx": sorted(int(i) + 1 for i in top_idx)}
                fam_metrics[m]["auroc"].append(au)
                fam_metrics[m]["enrich"].append(en)

            site_info = annotate_sites(rec, feat_cache)
            site_info = [s for s in site_info if s["index0"] < L]
            proteins.append({
                "family": fname,
                "pfam": fdata["pfam"],
                "accession": rec["accession"],
                "uniprot_id": rec["id"],
                "protein_name": (feat_cache or {}).get(rec["accession"], {}).get("protein_name", ""),
                "organism": rec["organism"],
                "lineage": rec["lineage"],
                "kingdom": kingdom_of(rec["lineage"]),
                "length": rec["length"],
                "scored_length": int(L),
                "max_train_identity": rec["max_train_identity"],
                "sequence": rec["sequence"][:L],
                "sites": site_info,
                "canonical_signature": canonical_score(fname, site_info),
                "metrics": metrics,
                "curves": {m: [round(float(v), 5) for v in a] for m, a in attrs.items()},
            })

        family_summary[fname] = {
            "n_annotated_remote": len(fam_metrics["CAS_SAE"]["auroc"]),
            **{f"{m}_AUROC": round(float(np.mean(fam_metrics[m]["auroc"])), 4) for m in fam_metrics},
            **{f"{m}_Top10_Enrich": round(float(np.mean(fam_metrics[m]["enrich"])), 2) for m in fam_metrics},
        }
        print(f"[case-study] {fname}: {family_summary[fname]}", flush=True)

    chosen, sel_log = select_showcase(proteins, n_show=args.n_show)
    scan_targets = list(chosen)
    if args.scan_accessions:
        by_acc = {p["accession"]: p for p in proteins}
        scan_targets = [by_acc[a.strip()] for a in args.scan_accessions.split(",") if a.strip() in by_acc]
    alanine = [] if args.no_alanine_scan else alanine_scan(
        scan_targets, model, tokenizer, audit_layers, cas_saes, family_motif, device, args.top_q, args.seed,
        n_random=args.n_random)

    verification = None
    if args.reference and Path(args.reference).exists():
        ref = json.loads(Path(args.reference).read_text()).get("per_family_exp3", {})
        verification = {}
        for f, s in family_summary.items():
            if f in ref:
                verification[f] = {k: {"case_study": s[k], "reference": ref[f].get(k),
                                       "match": (ref[f].get(k) is not None and abs(float(ref[f][k]) - float(s[k])) < 1e-6)}
                                   for k in s if k != "n_annotated_remote"}
        n_ok = sum(v["match"] for f in verification for v in verification[f].values())
        n_all = sum(len(verification[f]) for f in verification)
        print(f"[case-study] reference check vs {args.reference}: {n_ok}/{n_all} family Exp 3 values identical", flush=True)
        verification["_summary"] = f"{n_ok}/{n_all} identical"

    report = {
        "task": "residue-level biological case study (Exp 3)",
        "model": args.model,
        "device": device,
        "audit_layers": audit_layers,
        "seed": args.seed,
        "hyperparameters": {"d_nuis": args.d_nuis, "sae_mult": args.sae_mult, "sae_k": args.sae_k,
                            "sae_epochs": args.sae_epochs, "top_q": args.top_q, "top_m": args.top_m},
        "site_indexing": "sites[].uniprot_pos is 1-indexed UniProt numbering; dataset functional_sites are 0-indexed",
        "family_summary_exp3": family_summary,
        "reference_verification": verification,
        "selection_rule": ("eligible: scored_length<=384, 2..8 annotated sites, canonical superfamily signature, non-Metazoa; "
                           "prefer proteins where CAS-SAE residue AUROC beats both Vanilla TopK SAE and Linear Probe; "
                           "pick the one closest to the eligible-family median CAS-SAE AUROC; families ordered by family-mean CAS-SAE AUROC"),
        "selection_log": sel_log,
        "showcase_accessions": [p["accession"] for p in chosen],
        "alanine_scanning": {
            "description": ("In-silico alanine scanning: UniProt annotated active/binding residues mutated to Ala vs "
                            "an equal number of random non-annotated, non-Ala residues (mean over n random draws). "
                            "Delta = wild type - mutant for the CAS-SAE motif score (negative-normalized, layer-averaged) "
                            "and for the weighted motif-atom activation at the annotated sites."),
            "n_random_draws": args.n_random,
            "results": alanine,
        },
        "proteins": proteins,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(out)
    print("\n=== SHOWCASE PROTEINS ===")
    for p in chosen:
        m = p["metrics"]
        print(f"  {p['family']:18s} {p['accession']} {p['uniprot_id']} {p['organism']} ({p['kingdom']}), L={p['length']}, "
              f"max train id={p['max_train_identity']}, sites={' '.join(s['label'] for s in p['sites'])}")
        for k in ["CAS_SAE", "VanillaSAE", "LinearProbe", "RepNorm"]:
            print(f"      {k:12s} AUROC={m[k]['auroc']:.4f} Top10%Enrich={m[k]['top10_enrich']:.2f} site ranks={m[k]['site_ranks']}")
    print(f"\nSaved case study to {out} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
