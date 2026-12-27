"""BioAudit-Safe Round-3: multi-seed 15-family matched-baseline evaluation (Exp 1 & Exp 3).

Builds on src/run_matched_baselines.py (imported, not modified) and adds:
  * ESM-2 embeddings extracted ONCE and reused across all seeds (SAE / nuisance / PCA refits per seed).
  * Exp 1 on the standard and hard-matched negative splits for every matched baseline and the full
    2x2x3 factorial ablation, with 1,000-draw PROTEIN-CLUSTERED bootstrap 95% CIs. The resampling unit
    is the protein: positives are resampled within each family and the (shared) negative pool is
    resampled once per draw and reused for every family, so shared negatives are not treated as
    independent across families. The same resample is applied to every method.
  * Paired bootstrap difference CIs (joint protein resampling) for CAS_SAE_Contrastive minus
    Proj_Topq_MIL_Probe, Vanilla_SAE_Topq and Profile_HMM_pyhmmer (AUROC, AUPRC, Sens@1%FPR).
  * Exp 3 residue attribution with an added Profile-HMM match-state conservation baseline
    (HMM_Conservation): per-residue relative entropy (bits) of the match state that the residue is
    aligned to by the training-positive profile HMM (pyhmmer hmmalign), weighted by the alignment
    posterior probability; insert residues receive 0. Protein-clustered bootstrap CIs for residue
    AUROC, residue AUPRC, Top-10% enrichment, per-protein precision@10 residues and precision@10%.
  * Full 15-family protocol metadata (Pfam IDs, counts, identities, negative statistics, accessions,
    and confirmation that SAEs / nuisance subspaces / HMMs are fit on training sequences only).
  * Across-seed summaries (mean, std, min, max).
"""
import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb  # noqa: E402

try:
    import pyhmmer
    HAS_PYHMMER = True
except ImportError:  # pragma: no cover
    pyhmmer = None
    HAS_PYHMMER = False

AA = mb.AA_ALPHABET
EXP1_METRICS = ["auroc", "auprc", "sens_at_1pct_fpr", "sens_at_5pct_fpr"]
EXP3_METRICS = ["auroc", "auprc", "top10_enrich", "prec_at_10", "prec_at_10pct"]
PAIRED_BASELINES = ["Proj_Topq_MIL_Probe", "Vanilla_SAE_Topq", "Profile_HMM_pyhmmer"]
PAIRED_METRICS = ["auroc", "auprc", "sens_at_1pct_fpr"]
NAMED_EXP1 = [
    "Profile_HMM_pyhmmer", "ESM_kNN_Raw", "ESM_kNN_Projected", "Raw_Topq_MIL_Probe",
    "Proj_Topq_MIL_Probe", "Vanilla_SAE_Topq", "CAS_SAE_Contrastive", "CAS_SAE_LR",
]


# ---------------------------------------------------------------------------
# Weighted (bootstrap-multiplicity) detection metrics
# ---------------------------------------------------------------------------
def _prep(y, s):
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    # group id of each element in the descending order (ties share a group)
    grp = np.concatenate([[0], np.cumsum(s_sorted[1:] != s_sorted[:-1])]) if len(s) else np.array([], dtype=int)
    return y, order, grp, int(grp[-1]) + 1 if len(s) else 0


def weighted_curve_metrics(prep, w):
    """AUROC, AUPRC, Sens@1%FPR, Sens@5%FPR with per-protein multiplicity weights w."""
    y, order, grp, n_grp = prep
    w = np.asarray(w, dtype=np.float64)
    yo = y[order]
    wo = w[order]
    pos_g = np.bincount(grp, weights=wo * (yo == 1), minlength=n_grp)
    neg_g = np.bincount(grp, weights=wo * (yo == 0), minlength=n_grp)
    P = pos_g.sum()
    N = neg_g.sum()
    if P <= 0 or N <= 0:
        return {k: float("nan") for k in EXP1_METRICS}
    cpos = np.cumsum(pos_g)
    cneg = np.cumsum(neg_g)
    # AUROC = (sum_g pos_g * (neg weight strictly below group) + 0.5 * pos_g * neg_g) / (P N)
    neg_below = N - cneg
    auroc = float((pos_g * neg_below).sum() + 0.5 * (pos_g * neg_g).sum()) / (P * N)
    # Average precision (sklearn convention: precision evaluated at each distinct threshold)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(cpos + cneg > 0, cpos / np.maximum(cpos + cneg, 1e-300), 0.0)
    auprc = float((pos_g * prec).sum() / P)
    fpr = cneg / N
    tpr = cpos / P

    def sens(target):
        ok = fpr <= target + 1e-12
        best = float(tpr[ok].max()) if np.any(ok) else 0.0
        return max(best, 0.0)

    return {"auroc": auroc, "auprc": auprc, "sens_at_1pct_fpr": sens(0.01), "sens_at_5pct_fpr": sens(0.05)}


def multiplicity(idx_draw, n):
    return np.bincount(idx_draw, minlength=n).astype(np.float64)


# ---------------------------------------------------------------------------
# Profile HMM: detection scores + residue conservation (training positives only)
# ---------------------------------------------------------------------------
def _clean(seq):
    seq = "".join(c if c in "ACDEFGHIKLMNPQRSTVWYBXZJUO" else "X" for c in seq.upper())
    return seq if seq else "X"


def _digitize(seqs, alpha):
    return [pyhmmer.easel.TextSequence(name=f"s{i}".encode(), sequence=_clean(s)).digitize(alpha)
            for i, s in enumerate(seqs)]


def build_family_hmm(train_pos_recs, family_name):
    """Same 2-round HMMER3 construction as run_matched_baselines.profile_hmm_scores, train positives only."""
    alpha = pyhmmer.easel.Alphabet.amino()
    bg = pyhmmer.plan7.Background(alpha)
    builder = pyhmmer.plan7.Builder(alpha)
    tr = _digitize([r["sequence"] for r in train_pos_recs], alpha)
    lens = [len(r["sequence"]) for r in train_pos_recs]
    seed_idx = int(np.argsort(lens)[len(lens) // 2])
    hmm, _, _ = builder.build(tr[seed_idx], bg)
    for _ in range(2):
        msa = pyhmmer.hmmer.hmmalign(hmm, tr, trim=False)
        msa.name = family_name.encode()
        hmm, _, _ = builder.build_msa(msa.digitize(alpha), bg)
    return hmm, alpha, bg


def hmm_search_scores(hmm, alpha, seqs):
    dig = _digitize(seqs, alpha)
    scores = {f"s{i}": -100.0 for i in range(len(dig))}
    for hits in pyhmmer.hmmer.hmmsearch(hmm, dig, cpus=1, E=1e9, domE=1e9, F1=1.0, F2=1.0, F3=1.0, bias_filter=False):
        for hit in hits:
            nm = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
            scores[nm] = float(hit.score)
    return np.array([scores[f"s{i}"] for i in range(len(dig))], dtype=np.float64)


def _decode_pp(ch):
    if ch == "*":
        return 0.975
    if ch.isdigit():
        return int(ch) / 10.0 + 0.05
    return 0.0


def hmm_conservation_profiles(hmm, alpha, bg, seqs):
    """Per-residue match-state conservation for each sequence.

    Align each sequence to the training-set HMM (pyhmmer.hmmer.hmmalign). For a residue placed in
    match state k, conservation = KL(match emission_k || background) in bits, multiplied by the
    posterior probability of that alignment column (HMMER PP annotation). Residues placed in insert
    states receive 0. Returns list of arrays (one per sequence) and diagnostics.
    """
    if len(seqs) == 0:
        return [], {}
    dig = _digitize(seqs, alpha)
    msa = pyhmmer.hmmer.hmmalign(hmm, dig, trim=False)
    rows = list(msa.alignment)
    ncol = len(rows[0])
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in msa.names]
    # Per-sequence alignment posterior probabilities (#=GR <name> PP ...) from Stockholm output.
    # (msa.posterior_probabilities exposes only the consensus PP_cons line.)
    import io
    buf = io.BytesIO()
    msa.write(buf, format="stockholm")
    pp_by_name, rf_line = {}, None
    for line in buf.getvalue().decode().splitlines():
        if line.startswith("#=GR "):
            parts = line.split(None, 3)
            if len(parts) == 4 and parts[2] == "PP":
                pp_by_name[parts[1]] = pp_by_name.get(parts[1], "") + parts[3].strip()
        elif line.startswith("#=GC RF"):
            rf_line = (rf_line or "") + line.split(None, 2)[2].strip()
    pp_rows = [pp_by_name.get(nm) for nm in names]
    use_pp = all(p is not None and len(p) == len(rows[i]) for i, p in enumerate(pp_rows))

    # Column typing: RF marks match (consensus) columns with 'x'; fall back to residue case.
    col_state = np.full(ncol, -1, dtype=np.int64)
    k = 0
    if rf_line is not None and len(rf_line) == ncol:
        for c in range(ncol):
            if rf_line[c] == "x":
                k += 1
                col_state[c] = k
    else:
        for c in range(ncol):
            is_match = False
            for r in rows:
                ch = r[c]
                if ch == "-" or (ch.isalpha() and ch.isupper()):
                    is_match = True
                    break
                if ch == "." or (ch.isalpha() and ch.islower()):
                    break
            if is_match:
                k += 1
                col_state[c] = k
    n_match_cols = k

    bgf = np.asarray(bg.residue_frequencies, dtype=np.float64)[:20]
    me = np.asarray(hmm.match_emissions, dtype=np.float64)
    rel = np.zeros(hmm.M + 1, dtype=np.float64)
    for kk in range(1, hmm.M + 1):
        p = me[kk, :20]
        m = p > 0
        rel[kk] = float((p[m] * np.log2(p[m] / bgf[m])).sum())

    out = [None] * len(seqs)
    n_insert = 0
    n_res = 0
    for ri, nm in enumerate(names):
        si = int(nm[1:])
        row = rows[ri]
        pp = pp_rows[ri] if use_pp else None
        vals = []
        for c, ch in enumerate(row):
            if not ch.isalpha():
                continue
            n_res += 1
            if ch.isupper() and col_state[c] > 0:
                post = _decode_pp(pp[c]) if pp is not None else 1.0
                vals.append(rel[col_state[c]] * post)
            else:
                n_insert += 1
                vals.append(0.0)
        arr = np.asarray(vals, dtype=np.float64)
        if len(arr) != len(seqs[si]):
            # Defensive: pad/truncate to the sequence length (should not happen with trim=False)
            fixed = np.zeros(len(seqs[si]), dtype=np.float64)
            fixed[: min(len(arr), len(fixed))] = arr[: min(len(arr), len(fixed))]
            arr = fixed
        out[si] = arr
    diag = {
        "hmm_M": int(hmm.M),
        "alignment_match_columns": int(n_match_cols),
        "insert_residue_fraction": round(n_insert / max(1, n_res), 4),
        "posterior_weighting": bool(use_pp),
        "match_state_rel_entropy_bits_mean": round(float(rel[1:].mean()), 4),
        "match_state_rel_entropy_bits_max": round(float(rel[1:].max()), 4),
    }
    return out, diag


# ---------------------------------------------------------------------------
# Protocol metadata
# ---------------------------------------------------------------------------
def kingdom_bucket(lineage):
    if not lineage:
        return "Other"
    if lineage[0] in ("Bacteria", "Archaea"):
        return lineage[0]
    if len(lineage) >= 2 and lineage[1] in ("Metazoa", "Viridiplantae", "Fungi"):
        return lineage[1]
    return "Other"


def set_stats(recs):
    lens = np.array([len(r["sequence"]) for r in recs], dtype=np.float64)
    comp = np.zeros(20, dtype=np.float64)
    for r in recs:
        for ch in r["sequence"].upper():
            j = mb.AA_TO_IDX.get(ch)
            if j is not None:
                comp[j] += 1
    comp = comp / max(comp.sum(), 1.0)
    return {
        "count": len(recs),
        "length_mean": round(float(lens.mean()), 2) if len(lens) else None,
        "length_std": round(float(lens.std()), 2) if len(lens) else None,
        "length_min": int(lens.min()) if len(lens) else None,
        "length_max": int(lens.max()) if len(lens) else None,
        "kingdoms": dict(Counter(kingdom_bucket(r.get("lineage")) for r in recs)),
        "aa_composition": {a: round(float(comp[i]), 4) for i, a in enumerate(AA)},
        "annotated_fraction": round(float(np.mean([len(r.get("functional_sites", [])) > 0 for r in recs])), 4) if recs else None,
    }


def aa_l1(a, b):
    return round(float(sum(abs(a["aa_composition"][x] - b["aa_composition"][x]) for x in AA)), 4)


def annotated_count(recs, max_len):
    n = 0
    for r in recs:
        L = min(len(r["sequence"]), max_len)
        sites = [s for s in r.get("functional_sites", []) if 0 <= s < L]
        if len(sites) > 0 and len(sites) < L - 1:
            n += 1
    return n


def protocol_metadata(dataset, families, neg_tr, neg_te, hard_neg, max_len, stats_file):
    fam_meta = {}
    all_test_pos = []
    for fname in families:
        fd = dataset["families"][fname]
        tr, te = fd["train"], fd["test_remote"]
        all_test_pos.extend(te)
        ids = [float(r["max_train_identity"]) for r in te if "max_train_identity" in r]
        fam_meta[fname] = {
            "pfam": fd.get("pfam"),
            "description": fd.get("description"),
            "n_train_pos": len(tr),
            "n_test_remote_pos": len(te),
            "n_test_remote_annotated": annotated_count(te, max_len),
            "n_train_annotated": annotated_count(tr, max_len),
            "max_train_test_identity": round(max(ids), 4) if ids else None,
            "mean_max_train_test_identity": round(float(np.mean(ids)), 4) if ids else None,
            "test_length_mean": round(float(np.mean([len(r["sequence"]) for r in te])), 2),
            "test_kingdoms": dict(Counter(kingdom_bucket(r.get("lineage")) for r in te)),
            "train_accessions": [r["accession"] for r in tr],
            "test_remote_accessions": [r["accession"] for r in te],
        }
    pos_stats = set_stats(all_test_pos)
    neg_meta = {
        "train_negatives": set_stats(neg_tr),
        "standard_test_negatives": set_stats(neg_te),
    }
    neg_meta["standard_test_negatives"]["aa_l1_vs_test_remote_positives"] = aa_l1(neg_meta["standard_test_negatives"], pos_stats)
    if hard_neg is not None:
        neg_meta["hard_matched_test_negatives"] = set_stats(hard_neg)
        neg_meta["hard_matched_test_negatives"]["aa_l1_vs_test_remote_positives"] = aa_l1(neg_meta["hard_matched_test_negatives"], pos_stats)
        neg_meta["hard_matched_test_negatives"]["shared_across_families"] = True
    train_acc = set(r["accession"] for f in families for r in dataset["families"][f]["train"])
    test_acc = set(r["accession"] for r in all_test_pos)
    neg_acc = set(r["accession"] for r in neg_tr) | set(r["accession"] for r in neg_te) | set(r["accession"] for r in (hard_neg or []))
    meta = {
        "benchmark": "BioAudit-Safe Expanded v2 (15 Pfam families)" if len(dataset["families"]) == 15 else "subset",
        "n_families_in_file": len(dataset["families"]),
        "n_families_evaluated": len(families),
        "families": fam_meta,
        "totals": {
            "train_positives": sum(v["n_train_pos"] for v in fam_meta.values()),
            "test_remote_positives": sum(v["n_test_remote_pos"] for v in fam_meta.values()),
            "test_remote_annotated": sum(v["n_test_remote_annotated"] for v in fam_meta.values()),
        },
        "test_remote_positives_distribution": pos_stats,
        "negatives": neg_meta,
        "negative_accessions": {
            "train": [r["accession"] for r in neg_tr],
            "standard_test": [r["accession"] for r in neg_te],
            "hard_matched_test": [r["accession"] for r in (hard_neg or [])],
        },
        "identity": {
            "definition": "exact full-length global Needleman-Wunsch identity, matches / max(len(a), len(b))",
            "max_train_test_identity_threshold": 0.30,
            "observed_max_over_families": max((v["max_train_test_identity"] or 0) for v in fam_meta.values()),
        },
        "length_filter": [60, max_len],
        "accession_overlap": {
            "train_pos_vs_test_pos": len(train_acc & test_acc),
            "positives_vs_any_negatives": len((train_acc | test_acc) & neg_acc),
        },
        "fit_data_provenance": {
            "nuisance_subspace": "SVD of residue representations of TRAIN negatives only",
            "cas_sae_and_vanilla_sae": "trained on residue representations of TRAIN negatives + TRAIN positives of all evaluated families only",
            "pca_factorial": "fit on the same training residue representations only",
            "profile_hmm_and_hmm_conservation": "pyhmmer HMM built from the family's TRAIN positives only (2-round hmmalign refinement)",
            "probes_knn_atom_selection_aa_propensity": "fit on TRAIN positives + TRAIN negatives only",
            "any_test_sequence_used_for_fitting": False,
            "note": "Test remote homologs and test negatives are used only for scoring/evaluation.",
        },
        "bootstrap": {
            "n_draws": None,
            "exp1_unit": "protein; positives resampled with replacement within each family, shared negative pool resampled once per draw and reused across families and methods (protein-clustered, paired across methods)",
            "exp3_unit": "protein; annotated remote homologs resampled with replacement within each family, shared across methods",
            "macro": "unweighted mean of per-family metrics; CI from the 2.5/97.5 percentiles of macro bootstrap draws",
        },
    }
    if stats_file and Path(stats_file).exists():
        try:
            s = json.loads(Path(stats_file).read_text())
            meta["curation_stats_file"] = {k: v for k, v in s.items() if k != "families"}
        except Exception:
            pass
    return meta


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=20)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=32)
    ap.add_argument("--pca_dim", type=int, default=128)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--max_families", type=int, default=0, help="0 = all families (smoke tests use >0)")
    ap.add_argument("--out", default="results/round3_v2_multiseed.json")
    return ap.parse_args()


def ci(arr):
    lo, hi = np.nanpercentile(arr, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def main():
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Round3-MultiSeed] model={args.model} device={device} seeds={seeds} pyhmmer={HAS_PYHMMER}", flush=True)
    if not HAS_PYHMMER:
        raise SystemExit("pyhmmer is required for Profile_HMM_pyhmmer and HMM_Conservation")

    dataset = json.loads(Path(args.data).read_text())
    fam_names = list(dataset["families"].keys())
    if args.max_families and args.max_families > 0:
        fam_names = fam_names[: args.max_families]

    tokenizer = mb.AutoTokenizer.from_pretrained(args.model)
    model = mb.AutoModelForMaskedLM.from_pretrained(args.model).to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    print(f"[Round3-MultiSeed] {n_layers} layers -> auditing {audit_layers}", flush=True)

    # ---------------- One-time embedding extraction ----------------
    te0 = time.time()
    neg_tr_recs = dataset["negatives"]["train"]
    neg_te_recs = dataset["negatives"].get("test") or dataset["negatives"]["test_negatives_cross_kingdom"]
    hard_neg_recs = (
        dataset.get("test_negatives_hard_matched")
        or dataset["negatives"].get("test_negatives_hard_matched")
        or dataset["negatives"].get("test_hard_matched")
        or dataset["negatives"].get("hard_matched_test")
    )
    ex = lambda recs: mb.extract_esm_features(model, tokenizer, recs, audit_layers, device, max_len=args.max_len)
    neg_tr_feats = ex(neg_tr_recs)
    neg_te_feats = ex(neg_te_recs)
    hard_neg_feats = ex(hard_neg_recs) if hard_neg_recs else None
    fam_feats = {}
    for fname in fam_names:
        fd = dataset["families"][fname]
        fam_feats[fname] = {"train": ex(fd["train"]), "test": ex(fd["test_remote"])}
        f_hard = fd.get("test_negatives_hard_matched") or fd.get("hard_negatives_test")
        if f_hard:
            raise SystemExit("Per-family hard negatives are not supported by this script; expected a shared hard-negative pool.")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    extract_sec = time.time() - te0
    print(f"[Round3-MultiSeed] embeddings extracted once in {extract_sec:.1f}s", flush=True)

    eval_splits = ["standard", "hard_matched"] if hard_neg_feats is not None else ["standard"]
    split_neg_recs = {"standard": neg_te_recs}
    split_neg_feats = {"standard": neg_te_feats}
    if hard_neg_feats is not None:
        split_neg_recs["hard_matched"] = hard_neg_recs
        split_neg_feats["hard_matched"] = hard_neg_feats

    # ---------------- Seed-independent profile HMMs ----------------
    th0 = time.time()
    hmm_scores = {sp: {} for sp in eval_splits}
    hmm_cons = {}
    hmm_diag = {}
    hmm_backend = f"pyhmmer_{pyhmmer.__version__}"
    for fname in fam_names:
        fd = dataset["families"][fname]
        hmm, alpha, bg = build_family_hmm(fd["train"], fname)
        for sp in eval_splits:
            seqs = [r["sequence"] for r in fd["test_remote"]] + [r["sequence"] for r in split_neg_recs[sp]]
            hmm_scores[sp][fname] = hmm_search_scores(hmm, alpha, seqs)
        te_seqs = [f["sequence"][: args.max_len] for f in fd["test_remote"]]
        profs, diag = hmm_conservation_profiles(hmm, alpha, bg, te_seqs)
        hmm_cons[fname] = profs
        hmm_diag[fname] = diag
        # sanity: detection backend must agree with the reference implementation
        ref, _ = mb.profile_hmm_scores(fd["train"], fd["test_remote"] + split_neg_recs["standard"], fname)
        diag["detection_scores_match_reference"] = bool(np.allclose(ref, hmm_scores["standard"][fname]))
    print(f"[Round3-MultiSeed] profile HMMs + conservation built in {time.time() - th0:.1f}s", flush=True)

    stats_file = Path(args.data).with_name(Path(args.data).stem + "_stats.json")
    meta = protocol_metadata(dataset, fam_names, neg_tr_recs, neg_te_recs, hard_neg_recs, args.max_len, stats_file)
    meta["bootstrap"]["n_draws"] = args.n_boot
    meta["hmm_conservation_diagnostics"] = hmm_diag

    fac_keys = [f"Fac_proj{p}_{pool}_{rep}" for p in (0, 1) for pool in ("mean", "topq") for rep in ("raw", "pca", "sae")]
    exp3_methods = [
        "HMM_Conservation", "RepNorm_Pos", "RepNorm_Flipped", "AA_Propensity", "LinearProbe_Saliency",
        "Proj_Topq_MIL_Saliency", "Vanilla_SAE_Topq", "CAS_SAE_PureSAE", "CAS_SAE_OrthEnergyOnly", "CAS_SAE_Full",
    ]

    per_seed = {}
    for seed in seeds:
        ts = time.time()
        mb.set_seed(seed)
        print(f"\n[Round3-MultiSeed] ===== seed {seed} =====", flush=True)

        all_train_reps = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
        for fname in fam_names:
            for l in audit_layers:
                all_train_reps[l].extend([f["layer_reps"][l] for f in fam_feats[fname]["train"]])

        nuis, cas_saes, van_saes, pca_raw, pca_proj = {}, {}, {}, {}, {}
        for l in audit_layers:
            U = mb.estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
            nuis[l] = U
            X_all = np.concatenate(all_train_reps[l], axis=0).astype(np.float32)
            X_fit = X_all[np.random.choice(X_all.shape[0], 40000, replace=False)] if X_all.shape[0] > 40000 else X_all
            n_comp = min(args.pca_dim, X_fit.shape[1], X_fit.shape[0] - 1)
            pca_raw[l] = PCA(n_components=n_comp, random_state=seed).fit(X_fit)
            pca_proj[l] = PCA(n_components=n_comp, random_state=seed).fit(mb.project_orth_np(X_fit, U))
            cas_saes[l] = mb.train_sae(all_train_reps[l], U, d_sae_mult=args.sae_mult, k=args.sae_k,
                                       epochs=args.sae_epochs, lambda_orth=0.5, device=device)
            van_saes[l] = mb.train_sae(all_train_reps[l], None, d_sae_mult=args.sae_mult, k=args.sae_k,
                                       epochs=args.sae_epochs, lambda_orth=0.0, device=device)
        print(f"[Round3-MultiSeed] seed {seed}: SAEs trained ({time.time() - ts:.1f}s)", flush=True)

        enc = lambda sae, h: mb.sae_encode_protein(sae, h, device)
        neg_tr_cas = {l: [enc(cas_saes[l], f["layer_reps"][l]) for f in neg_tr_feats] for l in audit_layers}
        neg_tr_van = {l: [enc(van_saes[l], f["layer_reps"][l]) for f in neg_tr_feats] for l in audit_layers}
        split_neg_cas = {sp: {l: [enc(cas_saes[l], f["layer_reps"][l]) for f in split_neg_feats[sp]] for l in audit_layers} for sp in eval_splits}
        split_neg_van = {sp: {l: [enc(van_saes[l], f["layer_reps"][l]) for f in split_neg_feats[sp]] for l in audit_layers} for sp in eval_splits}

        exp1_scores = {sp: {} for sp in eval_splits}   # split -> family -> method -> scores
        exp1_labels = {sp: {} for sp in eval_splits}
        exp3_prot = {}  # family -> method -> metric -> list of per-protein values

        for fname in fam_names:
            tf = time.time()
            fd = dataset["families"][fname]
            pos_tr_recs, pos_te_recs = fd["train"], fd["test_remote"]
            pos_tr_feats, pos_te_feats = fam_feats[fname]["train"], fam_feats[fname]["test"]
            y_tr = np.array([1] * len(pos_tr_recs) + [0] * len(neg_tr_recs), dtype=np.int32)
            for sp in eval_splits:
                exp1_labels[sp][fname] = np.array([1] * len(pos_te_recs) + [0] * len(split_neg_recs[sp]), dtype=np.int32)
                exp1_scores[sp][fname] = {"Profile_HMM_pyhmmer": hmm_scores[sp][fname]}

            knn_raw = {sp: [] for sp in eval_splits}
            knn_proj = {sp: [] for sp in eval_splits}
            mil_raw = {sp: [] for sp in eval_splits}
            mil_proj = {sp: [] for sp in eval_splits}
            cas_con = {sp: [] for sp in eval_splits}
            fac = {k: {sp: [] for sp in eval_splits} for k in fac_keys}
            art = {}

            for l in audit_layers:
                U_n = nuis[l]
                pos_tr_raw = [f["layer_reps"][l] for f in pos_tr_feats]
                neg_tr_raw = [f["layer_reps"][l] for f in neg_tr_feats]
                pos_te_raw = [f["layer_reps"][l] for f in pos_te_feats]
                pos_tr_orth = [mb.project_orth_np(h, U_n) for h in pos_tr_raw]
                neg_tr_orth = [mb.project_orth_np(h, U_n) for h in neg_tr_raw]
                pos_te_orth = [mb.project_orth_np(h, U_n) for h in pos_te_raw]
                pos_tr_z_cas = [enc(cas_saes[l], h) for h in pos_tr_raw]
                pos_te_z_cas = [enc(cas_saes[l], h) for h in pos_te_raw]
                pos_tr_z_van = [enc(van_saes[l], h) for h in pos_tr_raw]
                pos_te_z_van = [enc(van_saes[l], h) for h in pos_te_raw]

                te_raw, te_orth, te_cas, te_van = {}, {}, {}, {}
                for sp in eval_splits:
                    n_raw = [f["layer_reps"][l] for f in split_neg_feats[sp]]
                    te_raw[sp] = pos_te_raw + n_raw
                    te_orth[sp] = pos_te_orth + [mb.project_orth_np(h, U_n) for h in n_raw]
                    te_cas[sp] = pos_te_z_cas + split_neg_cas[sp][l]
                    te_van[sp] = pos_te_z_van + split_neg_van[sp][l]

                Xp_raw = np.vstack([h.mean(0) for h in pos_tr_raw])
                Xp_orth = np.vstack([h.mean(0) for h in pos_tr_orth])
                for sp in eval_splits:
                    knn_raw[sp].append(mb.esm_knn_scores(Xp_raw, np.vstack([h.mean(0) for h in te_raw[sp]]), k=5))
                    knn_proj[sp].append(mb.esm_knn_scores(Xp_orth, np.vstack([h.mean(0) for h in te_orth[sp]]), k=5))

                mil_raw_sc, _ = mb.fit_and_score_topq_mil_probe(pos_tr_raw, neg_tr_raw, te_raw, q=args.top_q)
                mil_proj_sc, w_mil_proj = mb.fit_and_score_topq_mil_probe(pos_tr_orth, neg_tr_orth, te_orth, q=args.top_q)
                for sp in eval_splits:
                    mil_raw[sp].append(mb.zscore(mil_raw_sc[sp]))
                    mil_proj[sp].append(mb.zscore(mil_proj_sc[sp]))

                P_tr = np.vstack([mb.topq_pool(z, q=args.top_q) for z in pos_tr_z_cas])
                N_tr = np.vstack([mb.topq_pool(z, q=args.top_q) for z in neg_tr_cas[l]])
                contrast = (P_tr.mean(0) - N_tr.mean(0)) / (N_tr.std(0) + 0.05)
                top_atoms = np.argsort(contrast)[::-1][: args.top_m]
                w_atoms = np.clip(contrast[top_atoms], 0.0, None)
                w_atoms /= (w_atoms.sum() + 1e-8)
                s_n = N_tr[:, top_atoms] @ w_atoms
                for sp in eval_splits:
                    Z_te = np.vstack([mb.topq_pool(z, q=args.top_q) for z in te_cas[sp]])
                    s_l = Z_te[:, top_atoms] @ w_atoms
                    cas_con[sp].append((s_l - s_n.mean()) / (s_n.std() + 1e-6))

                bundles = {
                    (0, "raw"): (pos_tr_raw + neg_tr_raw, te_raw, True),
                    (1, "raw"): (pos_tr_orth + neg_tr_orth, te_orth, True),
                    (0, "pca"): ([pca_raw[l].transform(h) for h in pos_tr_raw + neg_tr_raw],
                                 {sp: [pca_raw[l].transform(h) for h in te_raw[sp]] for sp in eval_splits}, True),
                    (1, "pca"): ([pca_proj[l].transform(h) for h in pos_tr_orth + neg_tr_orth],
                                 {sp: [pca_proj[l].transform(h) for h in te_orth[sp]] for sp in eval_splits}, True),
                    (0, "sae"): (pos_tr_z_van + neg_tr_van[l], te_van, False),
                    (1, "sae"): (pos_tr_z_cas + neg_tr_cas[l], te_cas, False),
                }
                w_van_tq = w_cas_tq = w_raw_mean = None
                for (p_flag, rep), (tr_list, te_dict, signed) in bundles.items():
                    for pool in ("mean", "topq"):
                        if pool == "mean":
                            X_tr_f = np.vstack([h.mean(0) for h in tr_list])
                            X_te_f = {sp: np.vstack([h.mean(0) for h in te_dict[sp]]) for sp in eval_splits}
                        else:
                            pool_fn = (lambda h: mb.topq_pool_signed(h, q=args.top_q)) if signed else (lambda h: mb.topq_pool(h, q=args.top_q))
                            X_tr_f = np.vstack([pool_fn(h) for h in tr_list])
                            X_te_f = {sp: np.vstack([pool_fn(h) for h in te_dict[sp]]) for sp in eval_splits}
                        sc, w_f = mb.fit_lr_layer_scores(X_tr_f, y_tr, X_te_f)
                        for sp in eval_splits:
                            fac[f"Fac_proj{p_flag}_{pool}_{rep}"][sp].append(mb.zscore(sc[sp]))
                        if (p_flag, pool, rep) == (0, "topq", "sae"):
                            w_van_tq = w_f
                        if (p_flag, pool, rep) == (1, "topq", "sae"):
                            w_cas_tq = w_f
                        if (p_flag, pool, rep) == (0, "mean", "raw"):
                            w_raw_mean = w_f
                art[l] = dict(pos_te_z_cas=pos_te_z_cas, pos_te_z_van=pos_te_z_van, pos_te_orth=pos_te_orth,
                              w_cas_tq=w_cas_tq, w_van_tq=w_van_tq, w_mil_proj=w_mil_proj, w_raw_mean=w_raw_mean)

            for sp in eval_splits:
                S = exp1_scores[sp][fname]
                S["ESM_kNN_Raw"] = np.mean(knn_raw[sp], axis=0)
                S["ESM_kNN_Projected"] = np.mean(knn_proj[sp], axis=0)
                S["Raw_Topq_MIL_Probe"] = np.mean(mil_raw[sp], axis=0)
                S["Proj_Topq_MIL_Probe"] = np.mean(mil_proj[sp], axis=0)
                S["Vanilla_SAE_Topq"] = np.mean(fac["Fac_proj0_topq_sae"][sp], axis=0)
                S["CAS_SAE_Contrastive"] = np.mean(cas_con[sp], axis=0)
                S["CAS_SAE_LR"] = np.mean(fac["Fac_proj1_topq_sae"][sp], axis=0)
                for fk in fac_keys:
                    S[fk] = np.mean(fac[fk][sp], axis=0)

            # ---------------- Exp 3 ----------------
            aa_log_odds = mb.fit_aa_propensity(pos_tr_recs, neg_tr_recs)
            ppm = {m: {k: [] for k in EXP3_METRICS} for m in exp3_methods}
            for idx_p, (rec, feat) in enumerate(zip(pos_te_recs, pos_te_feats)):
                L = feat["length"]
                sites = [s for s in rec.get("functional_sites", []) if 0 <= s < L]
                if len(sites) == 0 or len(sites) >= L - 1:
                    continue
                y_res = np.zeros(L, dtype=np.int32)
                y_res[sites] = 1
                h_last = feat["layer_reps"][last_layer]
                norm_last = np.linalg.norm(h_last, axis=1)
                orth_energy = np.linalg.norm(art[last_layer]["pos_te_orth"][idx_p], axis=1)
                cas_pure = np.mean([mb.zscore(art[l]["pos_te_z_cas"][idx_p] @ art[l]["w_cas_tq"]) for l in audit_layers], axis=0)
                van = np.mean([mb.zscore(art[l]["pos_te_z_van"][idx_p] @ art[l]["w_van_tq"]) for l in audit_layers], axis=0)
                mil_sal = np.mean([mb.zscore(art[l]["pos_te_orth"][idx_p] @ art[l]["w_mil_proj"]) for l in audit_layers], axis=0)
                lin_sal = h_last @ art[last_layer]["w_raw_mean"]
                aa_sal = mb.score_aa_propensity(rec["sequence"][:L], aa_log_odds)
                cas_full = 0.55 * mb.zscore(cas_pure) + 0.45 * mb.zscore(orth_energy)
                hmm_c = hmm_cons[fname][idx_p][:L]
                attr = {
                    "HMM_Conservation": hmm_c,
                    "RepNorm_Pos": norm_last,
                    "RepNorm_Flipped": -norm_last,
                    "AA_Propensity": aa_sal,
                    "LinearProbe_Saliency": lin_sal,
                    "Proj_Topq_MIL_Saliency": mil_sal,
                    "Vanilla_SAE_Topq": van,
                    "CAS_SAE_PureSAE": cas_pure,
                    "CAS_SAE_OrthEnergyOnly": orth_energy,
                    "CAS_SAE_Full": cas_full,
                }
                k10 = max(1, int(math.ceil(0.10 * L)))
                k_p10 = min(10, L)
                base_rate = len(sites) / L
                for m, a in attr.items():
                    a = np.asarray(a, dtype=np.float64)
                    ppm[m]["auroc"].append(float(roc_auc_score(y_res, a)))
                    ppm[m]["auprc"].append(float(average_precision_score(y_res, a)))
                    order = np.argsort(-a, kind="mergesort")
                    ppm[m]["top10_enrich"].append(float(y_res[order[:k10]].mean() / base_rate))
                    ppm[m]["prec_at_10pct"].append(float(y_res[order[:k10]].mean()))
                    ppm[m]["prec_at_10"].append(float(y_res[order[:k_p10]].mean()))
            exp3_prot[fname] = ppm
            print(f"[Round3-MultiSeed] seed {seed}: {fname} scored ({time.time() - tf:.1f}s)", flush=True)

        # ---------------- Protein-clustered bootstrap ----------------
        tb = time.time()
        B = args.n_boot
        per_family_exp1 = {sp: {} for sp in eval_splits}
        macro_exp1 = {}
        paired = {}
        for si, sp in enumerate(eval_splits):
            rng = np.random.default_rng(seed * 1000 + 17 * si + 1)
            n_neg = len(split_neg_recs[sp])
            neg_draws = rng.integers(0, n_neg, size=(B, n_neg))
            neg_w = [multiplicity(neg_draws[b], n_neg) for b in range(B)]
            pos_w = {}
            for fname in fam_names:
                n_pos = len(dataset["families"][fname]["test_remote"])
                pd_ = rng.integers(0, n_pos, size=(B, n_pos))
                pos_w[fname] = [multiplicity(pd_[b], n_pos) for b in range(B)]

            methods = list(exp1_scores[sp][fam_names[0]].keys())
            # draws[family][method][metric] -> array[B]; plus point estimates
            draws = {f: {} for f in fam_names}
            for fname in fam_names:
                y = exp1_labels[sp][fname]
                n_pos = int((y == 1).sum())
                W = [np.concatenate([pos_w[fname][b], neg_w[b]]) for b in range(B)]
                per_family_exp1[sp][fname] = {
                    "n_train_pos": len(dataset["families"][fname]["train"]),
                    "n_test_pos": n_pos,
                    "n_test_neg": int((y == 0).sum()),
                    "methods": {},
                }
                for m in methods:
                    s = np.asarray(exp1_scores[sp][fname][m], dtype=np.float64)
                    prep = _prep(y, s)
                    pt = weighted_curve_metrics(prep, np.ones(len(y)))
                    bd = {k: np.empty(B) for k in EXP1_METRICS}
                    for b in range(B):
                        r = weighted_curve_metrics(prep, W[b])
                        for k in EXP1_METRICS:
                            bd[k][b] = r[k]
                    draws[fname][m] = bd
                    per_family_exp1[sp][fname]["methods"][m] = {
                        **{k: round(pt[k], 4) for k in EXP1_METRICS},
                        **{f"{k}_ci95": ci(bd[k]) for k in EXP1_METRICS},
                    }
            macro_exp1[sp] = {}
            macro_draws = {}
            for m in methods:
                macro_exp1[sp][m] = {}
                macro_draws[m] = {}
                for k in EXP1_METRICS:
                    ptv = float(np.mean([per_family_exp1[sp][f]["methods"][m][k] for f in fam_names]))
                    md = np.mean([draws[f][m][k] for f in fam_names], axis=0)
                    macro_draws[m][k] = md
                    macro_exp1[sp][m][k] = round(ptv, 4)
                    macro_exp1[sp][m][f"{k}_ci95"] = ci(md)
            paired[sp] = {}
            for base in PAIRED_BASELINES:
                key = f"CAS_SAE_Contrastive_minus_{base}"
                paired[sp][key] = {}
                for k in PAIRED_METRICS:
                    diff = macro_draws["CAS_SAE_Contrastive"][k] - macro_draws[base][k]
                    pt = macro_exp1[sp]["CAS_SAE_Contrastive"][k] - macro_exp1[sp][base][k]
                    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                    p_le = float(np.mean(diff <= 0))
                    p_ge = float(np.mean(diff >= 0))
                    paired[sp][key][k] = {
                        "diff": round(float(pt), 4),
                        "diff_ci95": [round(float(lo), 4), round(float(hi), 4)],
                        "boot_se": round(float(np.nanstd(diff)), 5),
                        "p_two_sided": round(min(1.0, 2 * min(p_le, p_ge)), 4),
                        "ci_excludes_zero": bool(lo > 0 or hi < 0),
                        "per_family_diff": {f: round(per_family_exp1[sp][f]["methods"]["CAS_SAE_Contrastive"][k]
                                                     - per_family_exp1[sp][f]["methods"][base][k], 4) for f in fam_names},
                    }

        # Exp 3 protein-clustered bootstrap (shared protein resamples across methods)
        per_family_exp3 = {}
        e3_draws = {}
        for fi, fname in enumerate(fam_names):
            ppm = exp3_prot[fname]
            n_ann = len(ppm["CAS_SAE_Full"]["auroc"])
            per_family_exp3[fname] = {"n_annotated_remote": n_ann, "methods": {}}
            e3_draws[fname] = {}
            if n_ann == 0:
                continue
            rng = np.random.default_rng(seed * 1000 + fi + 777)
            idx = rng.integers(0, n_ann, size=(B, n_ann))
            for m in exp3_methods:
                per_family_exp3[fname]["methods"][m] = {}
                e3_draws[fname][m] = {}
                for k in EXP3_METRICS:
                    arr = np.asarray(ppm[m][k], dtype=np.float64)
                    d = arr[idx].mean(axis=1)
                    e3_draws[fname][m][k] = d
                    per_family_exp3[fname]["methods"][m][k] = round(float(arr.mean()), 4)
                    per_family_exp3[fname]["methods"][m][f"{k}_ci95"] = ci(d)
        valid = [f for f in fam_names if per_family_exp3[f]["n_annotated_remote"] > 0]
        macro_exp3 = {}
        for m in exp3_methods:
            macro_exp3[m] = {}
            for k in EXP3_METRICS:
                ptv = float(np.mean([per_family_exp3[f]["methods"][m][k] for f in valid]))
                md = np.mean([e3_draws[f][m][k] for f in valid], axis=0)
                macro_exp3[m][k] = round(ptv, 4)
                macro_exp3[m][f"{k}_ci95"] = ci(md)
        # paired Exp 3 differences of CAS_SAE_Full vs each attribution baseline (macro, joint protein resampling)
        paired_exp3 = {}
        for base in [m for m in exp3_methods if m != "CAS_SAE_Full"]:
            paired_exp3[f"CAS_SAE_Full_minus_{base}"] = {}
            for k in ["auroc", "auprc", "top10_enrich", "prec_at_10pct"]:
                d_full = np.mean([e3_draws[f]["CAS_SAE_Full"][k] for f in valid], axis=0)
                d_base = np.mean([e3_draws[f][base][k] for f in valid], axis=0)
                diff = d_full - d_base
                lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                paired_exp3[f"CAS_SAE_Full_minus_{base}"][k] = {
                    "diff": round(macro_exp3["CAS_SAE_Full"][k] - macro_exp3[base][k], 4),
                    "diff_ci95": [round(float(lo), 4), round(float(hi), 4)],
                    "ci_excludes_zero": bool(lo > 0 or hi < 0),
                }
        print(f"[Round3-MultiSeed] seed {seed}: bootstrap done ({time.time() - tb:.1f}s)", flush=True)

        per_seed[str(seed)] = {
            "macro_exp1": macro_exp1,
            "paired_diff_exp1": paired,
            "macro_exp3": macro_exp3,
            "paired_diff_exp3": paired_exp3,
            "per_family_exp1": per_family_exp1,
            "per_family_exp3": per_family_exp3,
            "elapsed_sec": round(time.time() - ts, 1),
        }

        for sp in eval_splits:
            print(f"=== seed {seed} MACRO EXP1 ({sp}) ===")
            for m in NAMED_EXP1 + fac_keys:
                v = macro_exp1[sp][m]
                print(f"  {m:24s} AUROC={v['auroc']:.4f} {v['auroc_ci95']} AUPRC={v['auprc']:.4f} {v['auprc_ci95']} "
                      f"S@1%={v['sens_at_1pct_fpr']:.4f} S@5%={v['sens_at_5pct_fpr']:.4f}")
            for key, dv in paired[sp].items():
                print(f"  paired {key}: " + " | ".join(f"{k}={dv[k]['diff']:+.4f} {dv[k]['diff_ci95']}" for k in PAIRED_METRICS))
        print(f"=== seed {seed} MACRO EXP3 ===")
        for m in exp3_methods:
            v = macro_exp3[m]
            print(f"  {m:24s} AUROC={v['auroc']:.4f} {v['auroc_ci95']} AUPRC={v['auprc']:.4f} {v['auprc_ci95']} "
                  f"Top10%={v['top10_enrich']:.2f}x P@10={v['prec_at_10']:.4f} P@10%={v['prec_at_10pct']:.4f}")
        sys.stdout.flush()

    # ---------------- Across-seed summary ----------------
    def agg(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
                "min": round(float(a.min()), 4), "max": round(float(a.max()), 4), "per_seed": [round(float(x), 4) for x in a]}

    across = {"macro_exp1": {}, "paired_diff_exp1": {}, "macro_exp3": {}, "paired_diff_exp3": {}}
    sk = [str(s) for s in seeds]
    for sp in eval_splits:
        across["macro_exp1"][sp] = {m: {k: agg([per_seed[s]["macro_exp1"][sp][m][k] for s in sk]) for k in EXP1_METRICS}
                                    for m in per_seed[sk[0]]["macro_exp1"][sp]}
        across["paired_diff_exp1"][sp] = {key: {k: agg([per_seed[s]["paired_diff_exp1"][sp][key][k]["diff"] for s in sk])
                                                for k in PAIRED_METRICS}
                                          for key in per_seed[sk[0]]["paired_diff_exp1"][sp]}
    across["macro_exp3"] = {m: {k: agg([per_seed[s]["macro_exp3"][m][k] for s in sk]) for k in EXP3_METRICS} for m in exp3_methods}
    across["paired_diff_exp3"] = {key: {k: agg([per_seed[s]["paired_diff_exp3"][key][k]["diff"] for s in sk])
                                        for k in per_seed[sk[0]]["paired_diff_exp3"][key]}
                                  for key in per_seed[sk[0]]["paired_diff_exp3"]}

    report = {
        "script": "run_round3_v2_multiseed.py",
        "data": args.data,
        "model": args.model,
        "device": device,
        "seeds": seeds,
        "audit_layers": audit_layers,
        "profile_hmm_backend": hmm_backend,
        "config": {k: getattr(args, k) for k in ["d_nuis", "sae_mult", "sae_k", "sae_epochs", "top_q", "top_m", "pca_dim", "n_boot", "max_len"]},
        "eval_splits": eval_splits,
        "embedding_extraction": {"performed_once": True, "reused_across_seeds": True, "elapsed_sec": round(extract_sec, 1)},
        "metric_definitions": {
            "prec_at_10": "per-protein precision among the top-10 scored residues (legacy definition used in run_matched_baselines.py)",
            "prec_at_10pct": "per-protein precision among the top ceil(10% of L) scored residues",
            "top10_enrich": "fraction of annotated residues among the top ceil(10% of L) scored residues divided by the protein's annotation base rate",
            "HMM_Conservation": "per residue: relative entropy (bits) of the profile-HMM match state the residue aligns to, times the alignment posterior; insert-state residues = 0; HMM trained on the family's training positives only",
        },
        "protocol_metadata": meta,
        "across_seeds": across,
        "per_seed": per_seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    print("\n=== ACROSS-SEED SUMMARY ===")
    for sp in eval_splits:
        for m in NAMED_EXP1:
            a = across["macro_exp1"][sp][m]
            print(f"  [{sp}] {m:24s} AUROC={a['auroc']['mean']:.4f}+-{a['auroc']['std']:.4f} AUPRC={a['auprc']['mean']:.4f}+-{a['auprc']['std']:.4f} S@1%={a['sens_at_1pct_fpr']['mean']:.4f}")
        for key, dv in across["paired_diff_exp1"][sp].items():
            print(f"  [{sp}] paired {key}: " + " | ".join(f"{k}={dv[k]['mean']:+.4f}+-{dv[k]['std']:.4f}" for k in PAIRED_METRICS))
    for m in exp3_methods:
        a = across["macro_exp3"][m]
        print(f"  [exp3] {m:24s} AUROC={a['auroc']['mean']:.4f}+-{a['auroc']['std']:.4f} AUPRC={a['auprc']['mean']:.4f} Top10%={a['top10_enrich']['mean']:.2f}x P@10%={a['prec_at_10pct']['mean']:.4f}")
    print(f"\nSaved to {args.out} (elapsed {report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
