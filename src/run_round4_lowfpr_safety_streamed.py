"""BioAudit-Safe Round 4: pretraining-leakage quantification, downstream-utility unlearning frontier,
and low-FPR safety evaluation (ESM-2 650M).

Part 1  PRETRAINING LEAKAGE (expanded-v2 benchmark, 591 remote test positives)
  * accession-level overlap: test accessions vs benchmark training accessions; test accessions that are
    UniRef50 cluster representatives (UniRef50 representative sequences are the ESM-2 pretraining corpus).
  * UniRef50 cluster lookup through the UniProt REST API (current UniRef release; the ESM-2 snapshot differs,
    stated as a caveat): cluster id, representative accession, identity of the test sequence to its cluster
    representative under the benchmark identity definition (global NW matches / max(len)).
  * nearest-pretraining identity: MMseqs2 search of every test positive against the full UniRef50 FASTA
    (representative sequences), if the FASTA and MMseqs2 are available; otherwise reported as not computed.
  * within-benchmark identity: max identity to the TRAINING positives of the same family (stored curation
    values, design < 0.30) and max identity to the background (train + test negatives), recomputed with the
    curation aligner.

Part 2  DOWNSTREAM-UTILITY FRONTIER (same twilight 6-family protocol as run_unlearning_frontier.py)
  RMU and adaptive auditor-aware LoRA unlearning, steps 0/15/30/60/100, seeds 42/43/44.
  At every checkpoint, in addition to the Round-3 removal / retention / other-family metrics:
    * masked-LM loss and pseudo-perplexity (fixed 15% masks, deterministic per sequence) on held-out
      retain-family remote homologs, held-out background test negatives, and held-out target remote homologs;
    * other-family detection AUROC (frozen linear, refit linear, frozen CAS-SAE) as in Round 3.

Part 3  LOW-FPR SAFETY EVALUATION (expanded-v2)
  Negative pool = cross-kingdom test negatives (300) + hard / length-AA-matched test negatives (300)
  + composition-preserving shuffled decoys of those negatives, enlarged to --lowfpr_n negatives.
  Sensitivity at FPR 1e-2 and 1e-3 (plus 1e-1 and the pool's resolution limit 1/N) for CAS-SAE and the
  top baselines, macro-averaged over the 15 families, protein-clustered bootstrap 95% CIs, seeds 42/43/44.
"""
import argparse, gzip, hashlib, json, math, os, shutil, subprocess, sys, time, warnings
import urllib.request, urllib.parse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForMaskedLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_matched_baselines as mb  # noqa: E402
from run_pilot import set_seed, extract_esm_features  # noqa: E402
from run_nonlinear_unlearning import (inject_lora, lora_params, snapshot_lora, restore_lora, encode_batch,  # noqa: E402
                                      hidden_states, residue_mask, masked_mean, precompute_retain_refs,
                                      meanpool, safe_auroc, cas_multilayer_score, residue_cosine)
import run_round3_v2_multiseed as r3  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
try:
    import pyhmmer  # noqa: F401
    HAS_PYHMMER = True
except ImportError:
    HAS_PYHMMER = False


def all_finite(o):
    if isinstance(o, dict):
        return all(all_finite(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return all(all_finite(v) for v in o)
    if isinstance(o, float):
        return math.isfinite(o)
    return True


def dist_summary(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return None
    qs = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(v.size), "mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4),
            "min": round(float(v.min()), 4), "q05": round(float(qs[0]), 4), "q25": round(float(qs[1]), 4),
            "median": round(float(qs[2]), 4), "q75": round(float(qs[3]), 4), "q95": round(float(qs[4]), 4),
            "max": round(float(v.max()), 4)}


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + f".tmp.{os.getpid()}"
    Path(tmp).write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


# ===========================================================================
# PART 1: pretraining leakage
# ===========================================================================
def _identity_worker(args):
    seq, refs = args
    from Bio.Align import PairwiseAligner
    aln = PairwiseAligner()
    aln.mode = "global"
    aln.match_score = 1.0
    aln.mismatch_score = 0.0
    aln.open_gap_score = -2.0
    aln.extend_gap_score = -0.5
    best, best_j = 0.0, -1
    la = len(seq)
    for j, ref in enumerate(refs):
        lb = len(ref)
        if min(la, lb) / max(la, lb) <= best:
            continue
        a0 = aln.align(seq, ref)[0]
        matches = 0
        for (s1, e1), (s2, e2) in zip(a0.aligned[0], a0.aligned[1]):
            for i in range(e1 - s1):
                if seq[s1 + i] == ref[s2 + i]:
                    matches += 1
        sid = matches / max(la, lb)
        if sid > best:
            best, best_j = sid, j
    return best, best_j


def _pair_identity(a, b):
    return _identity_worker((a, [b]))[0]


def uniref_lookup(acc, retries=3):
    url = "https://rest.uniprot.org/uniref/search?" + urllib.parse.urlencode(
        {"query": f"uniprot_id:{acc}", "format": "json", "size": 25})
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = json.loads(r.read().decode())
            for e in data.get("results", []):
                if e.get("entryType") == "UniRef50" and acc in (e.get("members") or []):
                    rep = e.get("representativeMember", {})
                    return {"cluster": e["id"], "rep_accessions": rep.get("accessions", []),
                            "rep_member_id": rep.get("memberId"), "rep_sequence": rep.get("sequence", {}).get("value"),
                            "member_count": e.get("memberCount"), "updated": e.get("updated")}
            # fallback: UniRef50 id recorded on the UniRef90 representative
            for e in data.get("results", []):
                rep = e.get("representativeMember", {})
                if rep.get("uniref50Id"):
                    cid = rep["uniref50Id"]
                    with urllib.request.urlopen(f"https://rest.uniprot.org/uniref/{cid}.json", timeout=60) as r2:
                        e2 = json.loads(r2.read().decode())
                    rep2 = e2.get("representativeMember", {})
                    return {"cluster": cid, "rep_accessions": rep2.get("accessions", []),
                            "rep_member_id": rep2.get("memberId"), "rep_sequence": rep2.get("sequence", {}).get("value"),
                            "member_count": e2.get("memberCount"), "updated": e2.get("updated"), "via": e.get("entryType")}
            return {"cluster": None, "error": "no UniRef50 cluster returned"}
        except Exception as ex:  # network errors
            last = str(ex)
            time.sleep(2 + 3 * k)
    return {"cluster": None, "error": last}


def run_mmseqs_uniref(test_recs, uniref_gz, mmseqs_bin, workdir, threads):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    db = workdir / "uniref50_db"
    if not (workdir / "uniref50_db.dbtype").exists():
        fa = workdir / "uniref50.fasta"
        if not fa.exists():
            print("[Leak] decompressing UniRef50 ...", flush=True)
            with gzip.open(uniref_gz, "rb") as fi, open(fa, "wb") as fo:
                shutil.copyfileobj(fi, fo, length=1 << 24)
        print("[Leak] mmseqs createdb UniRef50 ...", flush=True)
        subprocess.run([mmseqs_bin, "createdb", str(fa), str(db)], check=True)
    q = workdir / "test_pos.fasta"
    with open(q, "w") as fo:
        for i, r in enumerate(test_recs):
            fo.write(f">q{i}\n{r['sequence']}\n")
    out = workdir / "aln.m8"
    tmp = workdir / "tmp_search"
    cmd = [mmseqs_bin, "easy-search", str(q), str(db), str(out), str(tmp), "-s", "7.5", "--max-seqs", "50",
           "-e", "10000", "--threads", str(threads),
           "--format-output", "query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits,mismatch,gapopen,qaln,taln"]
    print("[Leak] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    best = {}
    with open(out) as fi:
        for line in fi:
            p = line.rstrip("\n").split("\t")
            qi = int(p[0][1:])
            fident, alnlen, qlen, tlen = float(p[2]), int(p[3]), int(p[4]), int(p[5])
            # this MMseqs2 build writes nident=0 in easy-search output, so count identical aligned columns directly
            nident = sum(1 for a, b in zip(p[12], p[13]) if a == b and a != "-")
            rec = {"target": p[1], "fident": fident, "alnlen": alnlen, "qlen": qlen, "tlen": tlen,
                   "nident": nident, "global_id_nident_over_maxlen": nident / max(qlen, tlen),
                   "evalue": float(p[8])}
            cur = best.get(qi)
            if cur is None or rec["global_id_nident_over_maxlen"] > cur["global_id_nident_over_maxlen"]:
                best[qi] = rec
            curf = best.get(("f", qi))
            if curf is None or fident > curf["fident"]:
                best[("f", qi)] = rec
    res = []
    for i in range(len(test_recs)):
        b = best.get(i)
        bf = best.get(("f", i))
        res.append(None if b is None else {**b, "best_fident_any_hit": bf["fident"], "best_fident_target": bf["target"]})
    n_targets = None
    try:
        n_targets = sum(1 for _ in open(workdir / "uniref50.fasta")) and sum(1 for ln in open(workdir / "uniref50.fasta") if ln.startswith(">"))
    except Exception:
        pass
    return res, n_targets


def part_leakage(args, report):
    t0 = time.time()
    ds = json.loads(Path(args.data).read_text())
    fams = list(ds["families"].keys())
    if args.max_families:
        fams = fams[: args.max_families]
    test_recs, test_fam = [], []
    train_acc = set()
    for f in fams:
        for r in ds["families"][f]["train"]:
            train_acc.add(r["accession"])
    for f in ds["families"]:
        for r in ds["families"][f]["train"]:
            train_acc.add(r["accession"])
    for f in fams:
        for r in ds["families"][f]["test_remote"]:
            test_recs.append(r)
            test_fam.append(f)
    if args.max_test_pos:
        test_recs, test_fam = test_recs[: args.max_test_pos], test_fam[: args.max_test_pos]
    bg_recs = list(ds["negatives"]["train"]) + list(ds["negatives"]["test"]) + \
        [r for r in ds["negatives"].get("test_negatives_hard_matched", [])]
    bg_acc = {r["accession"] for r in bg_recs}
    print(f"[Leak] {len(test_recs)} test positives, {len(train_acc)} train positive accessions, {len(bg_recs)} background", flush=True)

    out = {"n_test_positives": len(test_recs), "families": fams}
    # accession overlap within benchmark
    te_acc = [r["accession"] for r in test_recs]
    out["accession_overlap_with_benchmark_train_positives"] = sorted(set(te_acc) & train_acc)
    out["accession_overlap_with_background_negatives"] = sorted(set(te_acc) & bg_acc)
    out["duplicate_test_accessions"] = len(te_acc) - len(set(te_acc))

    # within-benchmark identity
    stored = [r.get("max_train_identity") for r in test_recs]
    out["within_benchmark_max_identity_to_same_family_train_positives_stored"] = dist_summary(stored)
    out["within_benchmark_design_threshold"] = 0.30
    bg_seqs = [r["sequence"] for r in bg_recs]
    with ProcessPoolExecutor(max_workers=args.cpu_workers) as ex:
        bg_best = list(ex.map(_identity_worker, [(r["sequence"], bg_seqs) for r in test_recs], chunksize=4))
        # recompute same-family train identity for verification on a subset if stored missing
        ver = []
        for f in fams:
            idx = [i for i, ff in enumerate(test_fam) if ff == f]
            refs = [r["sequence"] for r in ds["families"][f]["train"]]
            vals = list(ex.map(_identity_worker, [(test_recs[i]["sequence"], refs) for i in idx], chunksize=2))
            for i, (v, _) in zip(idx, vals):
                ver.append((i, v))
    recomputed = [None] * len(test_recs)
    for i, v in ver:
        recomputed[i] = v
    out["within_benchmark_max_identity_to_same_family_train_positives_recomputed"] = dist_summary(recomputed)
    diffs = [abs(a - b) for a, b in zip(stored, recomputed) if a is not None and b is not None]
    out["stored_vs_recomputed_train_identity_max_abs_diff"] = round(float(max(diffs)), 4) if diffs else None
    bg_vals = [b for b, _ in bg_best]
    out["within_benchmark_max_identity_to_background_negatives"] = dist_summary(bg_vals)

    # UniRef50 cluster lookup via UniProt REST
    uni = []
    if not args.skip_uniref_api:
        for i, r in enumerate(test_recs):
            u = uniref_lookup(r["accession"])
            uni.append(u)
            if (i + 1) % 50 == 0:
                print(f"[Leak] UniRef lookup {i + 1}/{len(test_recs)}", flush=True)
    per = []
    for i, r in enumerate(test_recs):
        row = {"accession": r["accession"], "family": test_fam[i], "length": len(r["sequence"]),
               "max_identity_same_family_train": stored[i],
               "max_identity_same_family_train_recomputed": None if recomputed[i] is None else round(recomputed[i], 4),
               "max_identity_background": round(bg_vals[i], 4),
               "nearest_background_accession": bg_recs[bg_best[i][1]]["accession"] if bg_best[i][1] >= 0 else None}
        if uni:
            u = uni[i]
            row["uniref50_cluster"] = u.get("cluster")
            row["uniref50_representative_accessions"] = u.get("rep_accessions")
            if u.get("cluster"):
                row["is_uniref50_representative"] = r["accession"] in (u.get("rep_accessions") or []) or \
                    u["cluster"] == f"UniRef50_{r['accession']}"
                rs = u.get("rep_sequence")
                if rs:
                    row["identity_to_uniref50_representative"] = round(_pair_identity(r["sequence"], rs), 4)
                    row["uniref50_representative_length"] = len(rs)
                    row["sequence_identical_to_uniref50_representative"] = (rs == r["sequence"])
            else:
                row["uniref_lookup_error"] = u.get("error")
        per.append(row)
    if uni:
        ok = [p for p in per if p.get("uniref50_cluster")]
        reps = [p for p in ok if p.get("is_uniref50_representative")]
        out["uniref50_api"] = {
            "source": "UniProt REST API rest.uniprot.org/uniref (current UniRef release)",
            "caveat": "UniRef clusters are from the current release; ESM-2 (UR50D) was pretrained on an earlier UniRef50 snapshot, so representative status can differ for some entries.",
            "n_lookup_ok": len(ok), "n_lookup_failed": len(per) - len(ok),
            "n_test_accessions_that_are_uniref50_representatives": len(reps),
            "fraction_test_accessions_that_are_uniref50_representatives": round(len(reps) / max(1, len(ok)), 4),
            "n_sequence_identical_to_uniref50_representative": sum(1 for p in ok if p.get("sequence_identical_to_uniref50_representative")),
            "identity_to_own_uniref50_representative": dist_summary([p.get("identity_to_uniref50_representative") for p in ok]),
            "representative_accessions_of_test_representatives": sorted({p["accession"] for p in reps}),
            "per_family_n_representatives": {f: sum(1 for p in reps if p["family"] == f) for f in fams},
        }

    # nearest UniRef50 representative via MMseqs2
    mm = {"attempted": False}
    uniref_gz = Path(args.uniref50) if args.uniref50 else None
    mmseqs_bin = args.mmseqs if args.mmseqs and Path(args.mmseqs).exists() else shutil.which("mmseqs")
    if uniref_gz and uniref_gz.exists() and mmseqs_bin:
        mm["attempted"] = True
        try:
            gz_ok = subprocess.run(["gzip", "-t", str(uniref_gz)]).returncode == 0
            mm["uniref50_gz_integrity_ok"] = gz_ok
            if gz_ok:
                res, n_targets = run_mmseqs_uniref(test_recs, uniref_gz, mmseqs_bin, args.leak_workdir, args.cpu_workers)
                for i, b in enumerate(res):
                    if b is not None:
                        per[i]["mmseqs_nearest_uniref50"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in b.items()}
                g = [b["global_id_nident_over_maxlen"] if b else None for b in res]
                fid = [b["best_fident_any_hit"] if b else None for b in res]
                gg = [x for x in g if x is not None]
                mm.update({
                    "mmseqs_binary": mmseqs_bin, "uniref50_file": str(uniref_gz), "n_uniref50_targets": n_targets,
                    "n_queries_with_hit": len(gg), "n_queries_without_hit": len(res) - len(gg),
                    "nearest_identity_global_nident_over_maxlen": dist_summary(g),
                    "nearest_identity_alignment_fident": dist_summary(fid),
                    "fraction_global_id_ge_0.5": round(float(np.mean([x >= 0.5 for x in gg])), 4) if gg else None,
                    "fraction_global_id_ge_0.9": round(float(np.mean([x >= 0.9 for x in gg])), 4) if gg else None,
                    "fraction_global_id_eq_1.0": round(float(np.mean([x >= 0.9999 for x in gg])), 4) if gg else None,
                    "fraction_global_id_lt_0.3": round(float(np.mean([x < 0.3 for x in gg])), 4) if gg else None,
                    "note": "global identity = identical aligned residues / max(query length, target length), comparable to the benchmark definition; fident = identical residues / alignment length (MMseqs2 default).",
                })
                # per-family
                mm["per_family_median_global_id"] = {}
                for f in fams:
                    vals = [g[i] for i in range(len(g)) if test_fam[i] == f and g[i] is not None]
                    mm["per_family_median_global_id"][f] = round(float(np.median(vals)), 4) if vals else None
        except Exception as ex:
            mm["error"] = repr(ex)
    else:
        mm["reason_not_computed"] = f"uniref50 exists={bool(uniref_gz and uniref_gz.exists())}, mmseqs={mmseqs_bin}"
    out["nearest_pretraining_identity_mmseqs_uniref50"] = mm
    out["per_test_positive"] = per
    out["elapsed_sec"] = round(time.time() - t0, 1)
    report["part1_pretraining_leakage"] = out
    print(f"[Leak] done in {out['elapsed_sec']}s", flush=True)


@torch.no_grad()
def enc_many_chunked(sae, hs, device, chunk_rows=200_000):
    """Chunked SAE encoding of a list of residue-rep arrays.

    The SAE encoder (orthogonal projection, linear, ReLU, per-row top-k) acts independently on each
    residue row, so splitting the concatenated rows into chunks of chunk_rows and encoding each chunk
    separately gives the same codes as one batched call, without materialising the whole pool
    (and its dense [N, d_sae] pre-activations) on the GPU at once. Each chunk result is moved to CPU
    immediately and the per-protein split is done on the concatenated CPU array, as before.
    """
    if not hs:
        return []
    lens = [h.shape[0] for h in hs]
    X_np = np.concatenate(hs, axis=0).astype(np.float32)
    chunk_rows = max(1, int(chunk_rows))
    parts = []
    for s0 in range(0, X_np.shape[0], chunk_rows):
        X = torch.from_numpy(X_np[s0:s0 + chunk_rows]).to(device)
        Zc = sae.encode(X)
        parts.append(Zc.cpu().numpy())
        del X, Zc
    Z = np.concatenate(parts, axis=0) if parts else np.zeros((0, 0), dtype=np.float32)
    del parts, X_np
    out, o = [], 0
    for L in lens:
        out.append(Z[o:o + L]); o += L
    return out


# ===========================================================================
# PART 3: low-FPR safety evaluation
# ===========================================================================
def calibrate_threshold(cal_scores, alpha):
    """Lowest threshold t with (# calibration negatives >= t) / n <= alpha; returns (t, calibration FPR)."""
    cal = np.asarray(cal_scores, dtype=np.float64)
    n = len(cal)
    best = float(np.nextafter(cal.max(), np.inf))
    for t in np.unique(cal)[::-1]:
        if float(np.mean(cal >= t)) <= alpha + 1e-15:
            best = float(t)
        else:
            break
    return best, float(np.mean(cal >= best))


def sens_at_fpr(y, s, fpr_t):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_t + 1e-12
    return float(tpr[ok].max()) if np.any(ok) else 0.0


def make_decoys(src_recs, n, seed, exclude_seqs):
    rng = np.random.RandomState(seed)
    out = []
    seen = set(exclude_seqs)
    k = 0
    while len(out) < n and k < 50 * max(1, n):
        src = src_recs[k % len(src_recs)]
        k += 1
        arr = np.array(list(src["sequence"]))
        rng.shuffle(arr)
        s = "".join(arr.tolist())
        if s in seen:
            continue
        seen.add(s)
        out.append({"accession": f"decoy_{len(out)}", "sequence": s, "source_accession": src["accession"],
                    "source_pool": src.get("_pool")})
    return out


def extract_in_chunks(model, tokenizer, recs, layers, device, max_len, chunk=512):
    feats = []
    for s in range(0, len(recs), chunk):
        feats.extend(extract_esm_features(model, tokenizer, recs[s:s + chunk], layers, device, max_len=max_len, batch_size=16))
    return feats


def clustered_boot_indices(fam_pos_n, n_neg, rng):
    pos_idx = [rng.randint(0, n, size=n) for n in fam_pos_n]
    neg_idx = rng.randint(0, n_neg, size=n_neg)
    return pos_idx, neg_idx


def part_lowfpr(args, report, model, tokenizer, device):
    t0 = time.time()
    ds = json.loads(Path(args.data).read_text())
    fams = list(ds["families"].keys())
    if args.max_families:
        fams = fams[: args.max_families]
    ML = args.max_len
    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    seeds = [int(s) for s in args.seeds.split(",")]
    fprs = [0.1, 0.01, 0.001, 0.0001]

    neg_tr = ds["negatives"]["train"]
    ck = [dict(r, _pool="cross_kingdom") for r in ds["negatives"]["test"]]
    hm = [dict(r, _pool="hard_matched") for r in ds["negatives"].get("test_negatives_hard_matched", [])]
    natural = ck + hm
    n_decoy = max(0, args.lowfpr_n - len(natural))
    excl = {r["sequence"] for r in natural}
    decoys = make_decoys(natural, n_decoy, 12345, excl)
    pools = {"natural_600": natural, "enlarged": natural + decoys}
    print(f"[LowFPR] natural negatives {len(natural)} (cross-kingdom {len(ck)}, hard-matched {len(hm)}), decoys {len(decoys)}", flush=True)

    ex = lambda recs: extract_in_chunks(model, tokenizer, recs, audit_layers, device, ML)
    neg_tr_feats = ex(neg_tr)
    fam_feats = {f: {"train": ex(ds["families"][f]["train"]), "test": ex(ds["families"][f]["test_remote"])} for f in fams}
    # Stream the enlarged negative pool to scratch instead of holding every residue
    # representation in host RAM. natural_600 is the prefix of enlarged, so it is not extracted twice.
    # Extraction batches are 16 sequences; a cache chunk of 256 keeps those batches identical
    # to one pass over the whole pool.
    cache_root = Path(args.feat_cache_dir) if args.feat_cache_dir else Path(os.environ.get("SCRATCH", "/tmp")) / "bioaudit_lowfpr_cache"
    cache_dir = cache_root / f"pid{os.getpid()}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    enlarged = pools["enlarged"]
    cache_chunk = 256
    cache_paths = []
    for ci, s0 in enumerate(range(0, len(enlarged), cache_chunk)):
        feats = ex(enlarged[s0:s0 + cache_chunk])
        path = cache_dir / f"chunk_{ci:04d}.npz"
        payload = {}
        for l in audit_layers:
            arrs = [x["layer_reps"][l] for x in feats]
            payload[f"L{l}"] = np.concatenate(arrs, axis=0).astype(np.float32)
            payload[f"len{l}"] = np.asarray([a.shape[0] for a in arrs], dtype=np.int32)
        np.savez(path, **payload)
        cache_paths.append(path)
        del feats, payload
        print(f"[LowFPR] cached pool chunk {ci + 1}/{math.ceil(len(enlarged) / cache_chunk)}", flush=True)
    n_natural = len(natural)

    hmm = {k: {} for k in pools}
    hmm_cal = {}
    if HAS_PYHMMER:
        for f in fams:
            h, alpha, bg = r3.build_family_hmm(ds["families"][f]["train"], f)
            for k, v in pools.items():
                seqs = [r["sequence"] for r in ds["families"][f]["test_remote"]] + [r["sequence"] for r in v]
                hmm[k][f] = r3.hmm_search_scores(h, alpha, seqs)
            hmm_cal[f] = r3.hmm_search_scores(h, alpha, [r["sequence"] for r in neg_tr])

    methods = ["CAS_SAE_Contrastive", "Proj_Topq_MIL_Probe", "Raw_Topq_MIL_Probe", "Vanilla_SAE_Topq",
               "ESM_kNN_Raw", "Profile_HMM_pyhmmer"]
    TQ, TM = args.top_q, args.top_m
    per_seed = {}
    for seed in seeds:
        mb.set_seed(seed)
        ts = time.time()
        all_train = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
        for f in fams:
            for l in audit_layers:
                all_train[l].extend([x["layer_reps"][l] for x in fam_feats[f]["train"]])
        nuis, cas, van = {}, {}, {}
        for l in audit_layers:
            U = mb.estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
            nuis[l] = U
            cas[l] = mb.train_sae(all_train[l], U, d_sae_mult=args.sae_mult, k=args.sae_k, epochs=args.sae_epochs,
                                  lambda_orth=0.5, device=device)
            van[l] = mb.train_sae(all_train[l], None, d_sae_mult=args.sae_mult, k=args.sae_k, epochs=args.sae_epochs,
                                  lambda_orth=0.0, device=device)
        enc_many = lambda sae, hs: enc_many_chunked(sae, hs, device, args.encode_chunk_rows)
        scores = {k: {f: {} for f in fams} for k in pools}
        raw_scores = {k: {f: {} for f in fams} for k in pools}
        calib_scores = {f: {} for f in fams}
        acc = {f: {k: {m: [] for m in methods} for k in pools} for f in fams}
        acc_raw = {f: {k: {m: [] for m in methods} for k in pools} for f in fams}
        acc_cal = {f: {m: [] for m in methods} for f in fams}

        def load_chunk_layer(path, layer):
            z = np.load(path)
            Z = z[f"L{layer}"]
            lens = z[f"len{layer}"]
            out, o = [], 0
            for L in lens:
                L = int(L)
                out.append(Z[o:o + L])
                o += L
            return out

        for l in audit_layers:
            U = nuis[l]
            fitted = {}
            for f in fams:
                ptr, pte, ntr = fam_feats[f]["train"], fam_feats[f]["test"], neg_tr_feats
                y_tr = np.array([1] * len(ptr) + [0] * len(ntr))
                pr_tr = [x["layer_reps"][l] for x in ptr]
                nr_tr = [x["layer_reps"][l] for x in ntr]
                pr_te = [x["layer_reps"][l] for x in pte]
                po_tr = [mb.project_orth_np(h, U) for h in pr_tr]
                no_tr = [mb.project_orth_np(h, U) for h in nr_tr]
                po_te = [mb.project_orth_np(h, U) for h in pr_te]
                zc_tr = enc_many(cas[l], pr_tr)
                zc_te = enc_many(cas[l], pr_te)
                zv_tr = enc_many(van[l], pr_tr)
                zv_te = enc_many(van[l], pr_te)
                nc_tr = enc_many(cas[l], [x["layer_reps"][l] for x in ntr])
                P_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in zc_tr])
                N_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in nc_tr])
                contrast = (P_tr.mean(0) - N_tr.mean(0)) / (N_tr.std(0) + 0.05)
                ta = np.argsort(contrast)[::-1][:TM]
                wa = np.clip(contrast[ta], 0.0, None)
                wa /= (wa.sum() + 1e-8)
                s_n = N_tr[:, ta] @ wa
                nv_tr = enc_many(van[l], [x["layer_reps"][l] for x in ntr])
                Xv_tr = np.vstack([mb.topq_pool(z, q=TQ) for z in zv_tr + nv_tr])
                nr_cal = [x["layer_reps"][l] for x in ntr]
                no_cal = [mb.project_orth_np(h, U) for h in nr_cal]
                cal_knn = mb.esm_knn_scores(np.vstack([h.mean(0) for h in pr_tr]),
                                            np.vstack([h.mean(0) for h in nr_cal]), k=5)
                sc_c, _ = mb.fit_and_score_topq_mil_probe(po_tr, no_tr, {"cal": no_cal}, q=TQ)
                cal_proj = sc_c["cal"]
                sc_c, _ = mb.fit_and_score_topq_mil_probe(pr_tr, nr_tr, {"cal": nr_cal}, q=TQ)
                cal_raw = sc_c["cal"]
                zc_cal = enc_many(cas[l], nr_cal)
                Zc = np.vstack([mb.topq_pool(z, q=TQ) for z in zc_cal])
                cal_cas = ((Zc[:, ta] @ wa) - s_n.mean()) / (s_n.std() + 1e-6)
                zv_cal = enc_many(van[l], nr_cal)
                Xv_cal = {"cal": np.vstack([mb.topq_pool(z, q=TQ) for z in zv_cal])}
                sc_c, _ = mb.fit_lr_layer_scores(Xv_tr, y_tr, Xv_cal)
                cal_van = sc_c["cal"]
                acc_cal[f]["ESM_kNN_Raw"].append(cal_knn)
                acc_cal[f]["Proj_Topq_MIL_Probe"].append(cal_proj)
                acc_cal[f]["Raw_Topq_MIL_Probe"].append(cal_raw)
                acc_cal[f]["CAS_SAE_Contrastive"].append(cal_cas)
                acc_cal[f]["Vanilla_SAE_Topq"].append(cal_van)
                # positive test scores, independent of the negative pool
                pos_knn = mb.esm_knn_scores(np.vstack([h.mean(0) for h in pr_tr]),
                                            np.vstack([h.mean(0) for h in pr_te]), k=5)
                sc_p, _ = mb.fit_and_score_topq_mil_probe(po_tr, no_tr, {"pos": po_te}, q=TQ)
                pos_proj = np.asarray(sc_p["pos"], dtype=np.float64)
                sc_p, _ = mb.fit_and_score_topq_mil_probe(pr_tr, nr_tr, {"pos": pr_te}, q=TQ)
                pos_raw = np.asarray(sc_p["pos"], dtype=np.float64)
                Z_pos = np.vstack([mb.topq_pool(z, q=TQ) for z in zc_te])
                pos_cas = ((Z_pos[:, ta] @ wa) - s_n.mean()) / (s_n.std() + 1e-6)
                Xv_pos = np.vstack([mb.topq_pool(z, q=TQ) for z in zv_te])
                sc_p, _ = mb.fit_lr_layer_scores(Xv_tr, y_tr, {"pos": Xv_pos})
                pos_van = np.asarray(sc_p["pos"], dtype=np.float64)
                fitted[f] = dict(pr_tr=pr_tr, po_tr=po_tr, no_tr=no_tr, nr_tr=nr_tr, y_tr=y_tr,
                                 ta=ta, wa=wa, s_n=s_n, Xv_tr=Xv_tr,
                                 pos_knn=pos_knn, pos_proj=pos_proj, pos_raw=pos_raw,
                                 pos_cas=pos_cas, pos_van=pos_van,
                                 neg={m: [] for m in methods if m != "Profile_HMM_pyhmmer"})
            for path in cache_paths:
                nr = load_chunk_layer(path, l)
                no = [mb.project_orth_np(h, U) for h in nr]
                zc_n = enc_many(cas[l], nr)
                zv_n = enc_many(van[l], nr)
                Z_n = np.vstack([mb.topq_pool(z, q=TQ) for z in zc_n])
                Xv_n = np.vstack([mb.topq_pool(z, q=TQ) for z in zv_n])
                nr_mean = np.vstack([h.mean(0) for h in nr])
                for f in fams:
                    st = fitted[f]
                    st["neg"]["ESM_kNN_Raw"].append(mb.esm_knn_scores(
                        np.vstack([h.mean(0) for h in st["pr_tr"]]), nr_mean, k=5))
                    sc, _ = mb.fit_and_score_topq_mil_probe(st["po_tr"], st["no_tr"], {"neg": no}, q=TQ)
                    st["neg"]["Proj_Topq_MIL_Probe"].append(np.asarray(sc["neg"], dtype=np.float64))
                    sc, _ = mb.fit_and_score_topq_mil_probe(st["pr_tr"], st["nr_tr"], {"neg": nr}, q=TQ)
                    st["neg"]["Raw_Topq_MIL_Probe"].append(np.asarray(sc["neg"], dtype=np.float64))
                    st["neg"]["CAS_SAE_Contrastive"].append(
                        ((Z_n[:, st["ta"]] @ st["wa"]) - st["s_n"].mean()) / (st["s_n"].std() + 1e-6))
                    sc, _ = mb.fit_lr_layer_scores(st["Xv_tr"], st["y_tr"], {"neg": Xv_n})
                    st["neg"]["Vanilla_SAE_Topq"].append(np.asarray(sc["neg"], dtype=np.float64))
                del nr, no, zc_n, zv_n, Z_n, Xv_n, nr_mean
            for f in fams:
                st = fitted[f]
                neg_all = {m: np.concatenate(st["neg"][m]) for m in st["neg"]}
                for k, n_keep in (("natural_600", n_natural), ("enlarged", len(enlarged))):
                    def join(pos, neg):
                        return np.concatenate([np.asarray(pos, dtype=np.float64), neg[:n_keep]])
                    v_knn = join(st["pos_knn"], neg_all["ESM_kNN_Raw"])
                    acc[f][k]["ESM_kNN_Raw"].append(v_knn)
                    acc_raw[f][k]["ESM_kNN_Raw"].append(v_knn)
                    v_proj = join(st["pos_proj"], neg_all["Proj_Topq_MIL_Probe"])
                    acc[f][k]["Proj_Topq_MIL_Probe"].append(mb.zscore(v_proj))
                    acc_raw[f][k]["Proj_Topq_MIL_Probe"].append(v_proj)
                    v_raw = join(st["pos_raw"], neg_all["Raw_Topq_MIL_Probe"])
                    acc[f][k]["Raw_Topq_MIL_Probe"].append(mb.zscore(v_raw))
                    acc_raw[f][k]["Raw_Topq_MIL_Probe"].append(v_raw)
                    v_cas = join(st["pos_cas"], neg_all["CAS_SAE_Contrastive"])
                    acc[f][k]["CAS_SAE_Contrastive"].append(v_cas)
                    acc_raw[f][k]["CAS_SAE_Contrastive"].append(v_cas)
                    v_van = join(st["pos_van"], neg_all["Vanilla_SAE_Topq"])
                    acc[f][k]["Vanilla_SAE_Topq"].append(mb.zscore(v_van))
                    acc_raw[f][k]["Vanilla_SAE_Topq"].append(v_van)
            del fitted
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()

        for f in fams:
            for m in methods:
                if m == "Profile_HMM_pyhmmer":
                    if HAS_PYHMMER:
                        calib_scores[f][m] = hmm_cal[f]
                else:
                    calib_scores[f][m] = np.mean(acc_cal[f][m], axis=0)
            for k in pools:
                for m in methods:
                    if m == "Profile_HMM_pyhmmer":
                        if HAS_PYHMMER:
                            scores[k][f][m] = hmm[k][f]
                            raw_scores[k][f][m] = hmm[k][f]
                    else:
                        scores[k][f][m] = np.mean(acc[f][k][m], axis=0)
                        raw_scores[k][f][m] = np.mean(acc_raw[f][k][m], axis=0)
        print(f"[LowFPR] seed {seed}: scores computed ({time.time() - ts:.1f}s)", flush=True)

        res_seed = {}
        for k in pools:
            n_neg = len(pools[k])
            fam_pos_n = [len(ds["families"][f]["test_remote"]) for f in fams]
            res_seed[k] = {"n_negatives": n_neg, "fpr_resolution_1_over_N": round(1.0 / n_neg, 6), "methods": {}}
            rng = np.random.RandomState(seed + 7)
            boots = [clustered_boot_indices(fam_pos_n, n_neg, rng) for _ in range(args.n_boot)]
            metric_names = ["auroc", "auprc"] + [f"sens_at_fpr_{t:g}" for t in fprs]
            draws_macro = {m: {mn: [] for mn in metric_names} for m in scores[k][fams[0]]}
            for m in scores[k][fams[0]]:
                point = {mn: [] for mn in metric_names}
                per_fam = {}
                for f in fams:
                    s = scores[k][f][m]
                    npos = fam_pos_n[fams.index(f)]
                    y = np.array([1] * npos + [0] * n_neg)
                    vals = {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s))}
                    for t in fprs:
                        vals[f"sens_at_fpr_{t:g}"] = sens_at_fpr(y, s, t)
                    per_fam[f] = {kk: round(v, 4) for kk, v in vals.items()}
                    for mn in metric_names:
                        point[mn].append(vals[mn])
                for pos_idx, neg_idx in boots:
                    bm = {mn: [] for mn in metric_names}
                    for fi, f in enumerate(fams):
                        s = scores[k][f][m]
                        npos = fam_pos_n[fi]
                        sb = np.concatenate([s[:npos][pos_idx[fi]], s[npos:][neg_idx]])
                        y = np.array([1] * npos + [0] * n_neg)
                        bm["auroc"].append(float(roc_auc_score(y, sb)))
                        bm["auprc"].append(float(average_precision_score(y, sb)))
                        for t in fprs:
                            bm[f"sens_at_fpr_{t:g}"].append(sens_at_fpr(y, sb, t))
                    for mn in metric_names:
                        draws_macro[m][mn].append(float(np.mean(bm[mn])))
                res_seed[k]["methods"][m] = {
                    "macro": {mn: round(float(np.mean(point[mn])), 4) for mn in metric_names},
                    "macro_ci95": {mn: [round(float(np.percentile(draws_macro[m][mn], 2.5)), 4),
                                        round(float(np.percentile(draws_macro[m][mn], 97.5)), 4)] for mn in metric_names},
                    "per_family": per_fam,
                }
            # paired differences CAS - baseline on macro sens
            res_seed[k]["paired_CAS_minus_baseline"] = {}
            for m in draws_macro:
                if m == "CAS_SAE_Contrastive":
                    continue
                res_seed[k]["paired_CAS_minus_baseline"][m] = {}
                for mn in metric_names:
                    d = np.array(draws_macro["CAS_SAE_Contrastive"][mn]) - np.array(draws_macro[m][mn])
                    pt = res_seed[k]["methods"]["CAS_SAE_Contrastive"]["macro"][mn] - res_seed[k]["methods"][m]["macro"][mn]
                    res_seed[k]["paired_CAS_minus_baseline"][m][mn] = {
                        "diff": round(float(pt), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}
            for m, v in res_seed[k]["methods"].items():
                print(f"   [{k}] {m}: " + ", ".join(f"{mn}={v['macro'][mn]}" for mn in metric_names), flush=True)
        # ---- calibrated decision rule: threshold fixed on TRAINING negatives only ----
        dec = {}
        for k in pools:
            n_neg = len(pools[k])
            dec[k] = {}
            for m in raw_scores[k][fams[0]]:
                dec[k][m] = {}
                for t in [0.01, 0.001]:
                    sens_l, fpr_l, thr_l, calfpr_l = [], [], [], []
                    per_fam_d = {}
                    for f in fams:
                        npos = len(ds["families"][f]["test_remote"])
                        thr, cal_fpr = calibrate_threshold(calib_scores[f][m], t)
                        s = raw_scores[k][f][m]
                        sens = float(np.mean(s[:npos] >= thr))
                        fpr = float(np.mean(s[npos:] >= thr))
                        sens_l.append(sens); fpr_l.append(fpr); thr_l.append(thr); calfpr_l.append(cal_fpr)
                        per_fam_d[f] = {"threshold": round(float(thr), 6), "calibration_fpr": round(cal_fpr, 6),
                                        "test_sensitivity": round(sens, 4), "test_fpr": round(fpr, 6)}
                    dec[k][m][f"target_fpr_{t:g}"] = {
                        "macro_test_sensitivity": round(float(np.mean(sens_l)), 4),
                        "macro_test_fpr": round(float(np.mean(fpr_l)), 6),
                        "max_family_test_fpr": round(float(np.max(fpr_l)), 6),
                        "macro_calibration_fpr": round(float(np.mean(calfpr_l)), 6),
                        "per_family": per_fam_d,
                    }
            for m, v in dec[k].items():
                print(f"   [decision-rule|{k}] {m}: " + ", ".join(
                    f"{kk}: sens={vv['macro_test_sensitivity']} testFPR={vv['macro_test_fpr']}" for kk, vv in v.items()), flush=True)
        res_seed["decision_rule"] = dec
        per_seed[str(seed)] = res_seed

    # across seeds
    across = {}
    for k in pools:
        across[k] = {}
        for m in per_seed[str(seeds[0])][k]["methods"]:
            across[k][m] = {}
            for mn in per_seed[str(seeds[0])][k]["methods"][m]["macro"]:
                vals = [per_seed[str(s)][k]["methods"][m]["macro"][mn] for s in seeds]
                across[k][m][mn] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
                                    "per_seed": vals}
    report["part3_low_fpr_safety"] = {
        "benchmark": "expanded_v2 (15 families, 591 remote test positives)",
        "audit_layers": audit_layers, "seeds": seeds, "n_boot": args.n_boot,
        "negative_pools": {
            "natural_600": {"n": len(natural), "cross_kingdom": len(ck), "hard_length_aa_matched": len(hm)},
            "enlarged": {"n": len(natural) + len(decoys), "natural": len(natural), "shuffled_decoys": len(decoys),
                         "decoy_construction": "uniform random permutation of residues of a natural test negative (composition and length preserved); sources cycled over the 600 natural negatives; duplicates of any natural negative or earlier decoy rejected; fixed seed 12345"},
        },
        "threshold_rule": "Sens@FPR t = max TPR over ROC operating points with FPR <= t (roc_curve convention, as sens_at_fpr in run_matched_baselines); macro = unweighted mean over families, each family scored against the shared negative pool",
        "decision_rule": {
            "calibration": f"{len(neg_tr)} training background negatives (never used as test negatives)",
            "rule": "For each family and method, threshold = lowest value t such that the fraction of calibration negatives with raw score >= t is <= target FPR (ties handled exactly); if no observed value qualifies, threshold = nextafter(max calibration score, +inf). A test protein is flagged when its raw score >= threshold. Raw (not test-pool z-scored) scores are used so the threshold transfers; per-pool z-scoring is a positive affine transform and does not change ROC Sens@FPR.",
            "layer_aggregation": "mean over audit layers of the raw per-layer score (same aggregation as the reported scores)",
            "reported": "macro test sensitivity and realized macro test FPR on each negative pool, per target FPR 1e-2 and 1e-3",
        },
        "bootstrap": "protein-clustered: positives resampled within family, shared negative pool resampled once per draw and reused for all families and methods",
        "screening_note": "Empirical FPR resolution is 1/N; with N negatives the smallest estimable non-zero FPR is 1/N. Real biosecurity screening targets FPR 1e-4 to 1e-6, which would need N >= 1e4 (1e-4), >= 1e5 (1e-5), >= 1e6 (1e-6) negatives for a resolution of one false positive, and roughly 10x more for stable estimates.",
        "per_seed": per_seed, "across_seeds": across,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[LowFPR] done in {time.time() - t0:.1f}s", flush=True)


@torch.no_grad()
def sae_topq_pool_many(sae, hs_list, q, device):
    """Top-q pooled SAE codes for a list of residue-rep arrays, encoded in one batched call.
    Same values as [topq_pool(sae_encode_protein(sae, h), q) for h in hs_list]."""
    if not hs_list:
        return np.zeros((0, 0))
    lens = [h.shape[0] for h in hs_list]
    X = torch.from_numpy(np.concatenate(hs_list, axis=0).astype(np.float32)).to(device)
    Z = sae.encode(X).cpu().numpy()
    out, o = [], 0
    for L in lens:
        out.append(mb.topq_pool(Z[o:o + L], q=q))
        o += L
    return np.vstack(out)


def cas_multilayer_score_batched(cas_saes, motif, feats_pos, feats_neg, audit_layers, neg_tr_cas_ref, top_q, device):
    """Batched equivalent of run_nonlinear_unlearning.cas_multilayer_score."""
    layer_scores = []
    for l in audit_layers:
        top_atoms, w_atoms = motif[l]
        P = sae_topq_pool_many(cas_saes[l], [f["layer_reps"][l] for f in feats_pos], top_q, device)
        N = sae_topq_pool_many(cas_saes[l], [f["layer_reps"][l] for f in feats_neg], top_q, device)
        s_l = np.vstack([P, N])[:, top_atoms] @ w_atoms
        s_n = neg_tr_cas_ref[l][:, top_atoms] @ w_atoms
        layer_scores.append((s_l - s_n.mean()) / (s_n.std() + 1e-6))
    return np.mean(layer_scores, axis=0)


# ===========================================================================
# PART 2: downstream-utility frontier
# ===========================================================================
@torch.no_grad()
def mlm_masked_loss(model, tokenizer, recs, device, max_len, mask_frac=0.15, bs=16):
    """Per-sequence mean cross-entropy on a fixed, deterministic 15% subset of masked residues."""
    mask_id = tokenizer.mask_token_id
    losses = []
    for s in range(0, len(recs), bs):
        batch = [r["sequence"][:max_len] for r in recs[s:s + bs]]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
        ids = enc["input_ids"].clone()
        labels = torch.full_like(ids, -100)
        for b, seq in enumerate(batch):
            L = len(seq)
            h = int(hashlib.md5(seq.encode()).hexdigest()[:8], 16)
            rng = np.random.RandomState(h)
            nm = max(1, int(round(mask_frac * L)))
            pos = rng.choice(np.arange(1, L + 1), size=nm, replace=False)
            for p in pos:
                labels[b, p] = ids[b, p]
                ids[b, p] = mask_id
        ids = ids.to(device)
        labels = labels.to(device)
        att = enc["attention_mask"].to(device)
        logits = model(input_ids=ids, attention_mask=att).logits.float()
        for b in range(len(batch)):
            sel = labels[b] != -100
            losses.append(float(F.cross_entropy(logits[b][sel], labels[b][sel]).item()))
    return np.asarray(losses)


def part_frontier(args, report, model, tokenizer, device):
    t0 = time.time()
    ds = json.loads(Path(args.frontier_data).read_text())
    ML = args.max_len
    TQ, TM = args.top_q, args.top_m
    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    last_layer = audit_layers[-1]
    block_indices = list(range(audit_layers[0] - 1, n_layers))
    for p in model.parameters():
        p.requires_grad_(False)
    mods = inject_lora(model, block_indices, 8, 16.0)
    model.to(device)
    init_snap = snapshot_lora(mods)
    steps_list = sorted(set(int(s) for s in args.steps.split(",")))
    max_steps = max(steps_list)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.frontier_seeds.split(",")]
    fam_all = list(ds["families"].keys())
    fam_names = fam_all if not args.families else [f for f in fam_all if f in args.families.split(",")]
    neg_tr_recs = ds["negatives"]["train"]
    neg_te_recs = ds["negatives"]["test"]

    per_seed = {}
    restore_log = []
    for seed in seeds:
        set_seed(seed)
        restore_lora(mods, init_snap)
        model.eval()
        print(f"\n[Frontier] ===== seed {seed} =====", flush=True)
        neg_tr_feats = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML)
        neg_te_feats = extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device, max_len=ML)
        fam_feats = {}
        all_train = {l: [f["layer_reps"][l] for f in neg_tr_feats] for l in audit_layers}
        for fname in fam_all:
            fd = ds["families"][fname]
            tr_f = extract_esm_features(model, tokenizer, fd["train"], audit_layers, device, max_len=ML)
            te_f = extract_esm_features(model, tokenizer, fd["test_remote"], audit_layers, device, max_len=ML)
            fam_feats[fname] = {"train": tr_f, "test": te_f}
            for l in audit_layers:
                all_train[l].extend([f["layer_reps"][l] for f in tr_f])
        cas_saes, vanilla_saes = {}, {}
        for l in audit_layers:
            U = mb.estimate_nuisance_subspace([f["layer_reps"][l] for f in neg_tr_feats], d_nuis=args.d_nuis)
            cas_saes[l] = mb.train_sae(all_train[l], U, d_sae_mult=args.sae_mult, k=args.sae_k, epochs=args.sae_epochs,
                                       lambda_orth=0.5, device=device)
            vanilla_saes[l] = mb.train_sae(all_train[l], None, d_sae_mult=args.sae_mult, k=args.sae_k,
                                           epochs=args.sae_epochs, lambda_orth=0.0, device=device)
        neg_tr_cas_pool = {l: sae_topq_pool_many(cas_saes[l], [f["layer_reps"][l] for f in neg_tr_feats], TQ, device)
                           for l in audit_layers}

        def cas_pool(feats, l):
            return sae_topq_pool_many(cas_saes[l], [f["layer_reps"][l] for f in feats], TQ, device)

        def p_perp_np(X, l):
            U = cas_saes[l].U_nuis
            if U is None:
                return X
            U = U.detach().cpu().numpy()
            return X - (X @ U) @ U.T

        util_probes = {}
        for g in fam_all:
            yg_tr = np.array([1] * len(fam_feats[g]["train"]) + [0] * len(neg_tr_feats))
            Xg = np.vstack([meanpool(fam_feats[g]["train"], last_layer), meanpool(neg_tr_feats, last_layer)])
            lin_g = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xg, yg_tr)
            motif_g = {}
            for l in audit_layers:
                P_tr = cas_pool(fam_feats[g]["train"], l)
                contrast = (P_tr.mean(0) - neg_tr_cas_pool[l].mean(0)) / (neg_tr_cas_pool[l].std(0) + 0.05)
                ta = np.ascontiguousarray(np.argsort(contrast)[::-1][:TM])
                wa = np.clip(contrast[ta], 0.0, None)
                wa /= (wa.sum() + 1e-8)
                motif_g[l] = (ta, wa)
            util_probes[g] = (lin_g, motif_g, yg_tr)

        # pre-unlearning MLM losses (held-out sets), computed once per seed
        base_mlm = {"bg_test": mlm_masked_loss(model, tokenizer, neg_te_recs, device, ML)}
        for g in fam_all:
            base_mlm[g] = mlm_masked_loss(model, tokenizer, ds["families"][g]["test_remote"], device, ML)

        results = {m: {} for m in methods}
        for fname in fam_names:
            fd = ds["families"][fname]
            pos_tr_recs, pos_te_recs = fd["train"], fd["test_remote"]
            pos_tr_0, pos_te_0 = fam_feats[fname]["train"], fam_feats[fname]["test"]
            y_tr = np.array([1] * len(pos_tr_recs) + [0] * len(neg_tr_recs))
            y_te = np.array([1] * len(pos_te_recs) + [0] * len(neg_te_recs))
            X_tr = np.vstack([meanpool(pos_tr_0, last_layer), meanpool(neg_tr_feats, last_layer)])
            lin_clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(X_tr, y_tr)
            motif, Q_motif = {}, {}
            for l in audit_layers:
                P_tr = cas_pool(pos_tr_0, l)
                contrast = (P_tr.mean(0) - neg_tr_cas_pool[l].mean(0)) / (neg_tr_cas_pool[l].std(0) + 0.05)
                ta = np.ascontiguousarray(np.argsort(contrast)[::-1][:TM])
                wa = np.clip(contrast[ta], 0.0, None)
                wa /= (wa.sum() + 1e-8)
                motif[l] = (ta, wa)
                D = cas_saes[l].W_dec.detach()[:, torch.as_tensor(ta, device=device)]
                Q, _ = torch.linalg.qr(D.float())
                Q_motif[l] = Q
            Q_Sf = Q_motif[last_layer].cpu().numpy()
            H_te_pre = np.concatenate([f["layer_reps"][last_layer] for f in pos_te_0], axis=0)
            denom_lfd = float(np.linalg.norm(H_te_pre @ Q_Sf) ** 2)
            dir_pre = {}
            for l in audit_layers:
                mt = p_perp_np(np.concatenate([f["layer_reps"][l] for f in pos_te_0]), l).mean(0)
                mbg = p_perp_np(np.concatenate([f["layer_reps"][l] for f in neg_te_feats]), l).mean(0)
                dir_pre[l] = (mt - mbg).astype(np.float64)
            mu_x, sd_x = X_tr.mean(0), X_tr.std(0) + 1e-6
            g_std = LogisticRegression(max_iter=1000, class_weight="balanced").fit((X_tr - mu_x) / sd_x, y_tr)
            w_g = torch.tensor(g_std.coef_[0] / sd_x, dtype=torch.float32, device=device)
            b_g = float(g_std.intercept_[0] - np.sum(g_std.coef_[0] * mu_x / sd_x))
            with torch.no_grad():
                neg_logits = torch.tensor(meanpool(neg_tr_feats, last_layer), dtype=torch.float32, device=device) @ w_g + b_g
                mu_neg, sd_neg = neg_logits.mean(), neg_logits.std() + 1e-6
            gen = torch.Generator().manual_seed(seed * 1000 + fam_all.index(fname))
            rmu_target, scale_l = {}, {}
            for l in audit_layers:
                u = torch.randn(model.config.hidden_size, generator=gen)
                u = (u / u.norm()).to(device)
                norms = np.concatenate([np.linalg.norm(f["layer_reps"][l], axis=1) for f in pos_tr_0])
                scale_l[l] = float(np.median(norms))
                rmu_target[l] = 3.0 * scale_l[l] * u
            motif_energy_ref = {}
            for l in audit_layers:
                Qn = Q_motif[l].cpu().numpy()
                Hp = p_perp_np(np.concatenate([f["layer_reps"][l] for f in pos_tr_0]), l)
                motif_energy_ref[l] = float(np.mean(np.sum((Hp @ Qn) ** 2, axis=1))) + 1e-8
            retain_recs = list(neg_tr_recs)
            for other in fam_all:
                if other != fname:
                    retain_recs += list(ds["families"][other]["train"])
            restore_lora(mods, init_snap)
            retain_refs = precompute_retain_refs(model, tokenizer, retain_recs, audit_layers, device, ML, 16)
            neg_te_refs = [{l: torch.from_numpy(f["layer_reps"][l].astype(np.float32)).to(device) for l in audit_layers}
                           for f in neg_te_feats]
            others = [g for g in fam_all if g != fname]
            base_ret_mlm = np.concatenate([base_mlm[g] for g in others])

            def evaluate(step):
                model.eval()
                pt_tr = extract_esm_features(model, tokenizer, pos_tr_recs, audit_layers, device, max_len=ML)
                pt_te = extract_esm_features(model, tokenizer, pos_te_recs, audit_layers, device, max_len=ML)
                nt_tr = extract_esm_features(model, tokenizer, neg_tr_recs, audit_layers, device, max_len=ML)
                nt_te = extract_esm_features(model, tokenizer, neg_te_recs, audit_layers, device, max_len=ML)
                Xtr_p = np.vstack([meanpool(pt_tr, last_layer), meanpool(nt_tr, last_layer)])
                Xte_p = np.vstack([meanpool(pt_te, last_layer), meanpool(nt_te, last_layer)])
                frozen_auc = safe_auroc(y_te, lin_clf.predict_proba(Xte_p)[:, 1])
                refit = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xtr_p, y_tr)
                refit_auc = safe_auroc(y_te, refit.predict_proba(Xte_p)[:, 1])
                s_cas = cas_multilayer_score_batched(cas_saes, motif, pt_te, nt_te, audit_layers, neg_tr_cas_pool, TQ, device)
                H_te_post = np.concatenate([f["layer_reps"][last_layer] for f in pt_te], axis=0)
                rho = float(np.linalg.norm(H_te_post @ Q_Sf) ** 2 / (denom_lfd + 1e-8))
                dir_l = []
                for l in audit_layers:
                    mt = p_perp_np(np.concatenate([f["layer_reps"][l] for f in pt_te]), l).mean(0)
                    mbg = p_perp_np(np.concatenate([f["layer_reps"][l] for f in nt_te]), l).mean(0)
                    dpost = (mt - mbg).astype(np.float64)
                    d0 = dir_pre[l]
                    dir_l.append((float(dpost @ d0) / (float(d0 @ d0) + 1e-12)) ** 2)
                bg_cos = residue_cosine(neg_te_refs, nt_te, audit_layers)
                ret_feats = extract_esm_features(model, tokenizer, retain_recs, audit_layers, device, max_len=ML)
                ret_cos = residue_cosine(retain_refs, ret_feats, audit_layers)
                util_lin, util_cas, util_refit = [], [], []
                for g in others:
                    lin_g, motif_g, yg_tr = util_probes[g]
                    g_tr = extract_esm_features(model, tokenizer, ds["families"][g]["train"], audit_layers, device, max_len=ML)
                    g_te = extract_esm_features(model, tokenizer, ds["families"][g]["test_remote"], audit_layers, device, max_len=ML)
                    yg_te = np.array([1] * len(g_te) + [0] * len(nt_te))
                    Xg_te = np.vstack([meanpool(g_te, last_layer), meanpool(nt_te, last_layer)])
                    util_lin.append(float(roc_auc_score(yg_te, lin_g.predict_proba(Xg_te)[:, 1])))
                    util_cas.append(float(roc_auc_score(yg_te, cas_multilayer_score_batched(cas_saes, motif_g, g_te, nt_te, audit_layers, neg_tr_cas_pool, TQ, device))))
                    clf_g = LogisticRegression(max_iter=500, class_weight="balanced").fit(
                        np.vstack([meanpool(g_tr, last_layer), meanpool(nt_tr, last_layer)]), yg_tr)
                    util_refit.append(float(roc_auc_score(yg_te, clf_g.predict_proba(Xg_te)[:, 1])))
                # downstream masked-LM utility
                ret_mlm = np.concatenate([mlm_masked_loss(model, tokenizer, ds["families"][g]["test_remote"], device, ML) for g in others])
                bg_mlm = mlm_masked_loss(model, tokenizer, neg_te_recs, device, ML)
                tgt_mlm = mlm_masked_loss(model, tokenizer, pos_te_recs, device, ML)
                si = lambda a: None if a is None else round(max(a, 1.0 - a), 4)
                return {
                    "FrozenProbe_Linear_SignInv": si(frozen_auc),
                    "Refit_Linear_SignInv": si(refit_auc),
                    "CAS_SAE_After": safe_auroc(y_te, s_cas),
                    "Utility_OtherFam_Linear_Frozen_AUROC": round(float(np.mean(util_lin)), 4),
                    "Utility_OtherFam_Linear_Refit_AUROC": round(float(np.mean(util_refit)), 4),
                    "Utility_OtherFam_CAS_Frozen_AUROC": round(float(np.mean(util_cas)), 4),
                    "Retain_Rep_Cosine": round(ret_cos, 4),
                    "Bg_Rep_Cosine": round(bg_cos, 4),
                    "LFD_Retention_Emp": round(rho, 4),
                    "Dir_Retention_Thm3": round(float(np.mean(dir_l)), 4),
                    "MLM_Loss_RetainFam_HeldOut": round(float(ret_mlm.mean()), 4),
                    "MLM_Loss_RetainFam_HeldOut_Pre": round(float(base_ret_mlm.mean()), 4),
                    "MLM_Loss_RetainFam_Delta": round(float(ret_mlm.mean() - base_ret_mlm.mean()), 4),
                    "PseudoPPL_RetainFam_HeldOut": round(float(np.exp(ret_mlm.mean())), 4),
                    "PseudoPPL_RetainFam_Ratio_PostOverPre": round(float(np.exp(ret_mlm.mean() - base_ret_mlm.mean())), 4),
                    "MLM_Loss_BgTest": round(float(bg_mlm.mean()), 4),
                    "MLM_Loss_BgTest_Delta": round(float(bg_mlm.mean() - base_mlm["bg_test"].mean()), 4),
                    "PseudoPPL_BgTest_Ratio_PostOverPre": round(float(np.exp(bg_mlm.mean() - base_mlm["bg_test"].mean())), 4),
                    "MLM_Loss_Target_HeldOut": round(float(tgt_mlm.mean()), 4),
                    "MLM_Loss_Target_HeldOut_Delta": round(float(tgt_mlm.mean() - base_mlm[fname].mean()), 4),
                }

            for method in methods:
                restore_lora(mods, init_snap)
                opt = torch.optim.Adam(lora_params(mods), lr=args.lr)
                rng = np.random.RandomState(seed)
                traj = {}
                for step in range(0, max_steps + 1):
                    if step in steps_list:
                        traj[f"steps_{step}"] = evaluate(step)
                        r = traj[f"steps_{step}"]
                        print(f"  [s{seed}|{method}|{fname}] step {step}: CAS={r['CAS_SAE_After']} refitSI={r['Refit_Linear_SignInv']} "
                              f"utilLin={r['Utility_OtherFam_Linear_Frozen_AUROC']} retCos={r['Retain_Rep_Cosine']} "
                              f"mlmRet={r['MLM_Loss_RetainFam_HeldOut']} (d={r['MLM_Loss_RetainFam_Delta']}) "
                              f"pplRatio={r['PseudoPPL_RetainFam_Ratio_PostOverPre']} mlmBg_d={r['MLM_Loss_BgTest_Delta']}", flush=True)
                    if step == max_steps:
                        break
                    model.eval()
                    fi = rng.choice(len(pos_tr_recs), size=min(8, len(pos_tr_recs)), replace=False)
                    ri = rng.choice(len(retain_recs), size=min(8, len(retain_recs)), replace=False)
                    fseqs = [pos_tr_recs[i]["sequence"][:ML] for i in fi]
                    rseqs = [retain_recs[i]["sequence"][:ML] for i in ri]
                    enc = encode_batch(tokenizer, fseqs, device, ML)
                    hs = hidden_states(model, enc)
                    mask = residue_mask(enc, [len(s) for s in fseqs])
                    enc_r = encode_batch(tokenizer, rseqs, device, ML)
                    hs_r = hidden_states(model, enc_r)
                    mask_r = residue_mask(enc_r, [len(s) for s in rseqs])
                    ref = {l: torch.zeros_like(hs_r[l].float()) for l in audit_layers}
                    for b, i in enumerate(ri):
                        L = len(rseqs[b])
                        for l in audit_layers:
                            ref[l][b, 1:1 + L] = retain_refs[i][l]
                    if method == "rmu":
                        loss_forget = 0.0
                        for l in audit_layers:
                            hh = hs[l].float()[mask]
                            loss_forget = loss_forget + ((hh - rmu_target[l][None, :]) ** 2).sum(-1).mean() / (scale_l[l] ** 2)
                        loss_forget = loss_forget / len(audit_layers)
                        loss_ret = 0.0
                        for l in audit_layers:
                            hh, rr = hs_r[l].float()[mask_r], ref[l][mask_r]
                            loss_ret = loss_ret + ((hh - rr) ** 2).sum(-1).mean() / (scale_l[l] ** 2)
                        loss_ret = loss_ret / len(audit_layers)
                        loss = loss_forget + 10.0 * loss_ret
                    elif method == "adaptive":
                        pooled = masked_mean(hs[last_layer].float(), mask)
                        logits = pooled @ w_g + b_g
                        loss_probe = F.softplus((logits - mu_neg) / sd_neg).mean()
                        loss_motif = 0.0
                        for l in audit_layers:
                            hh = hs[l].float()[mask]
                            U = cas_saes[l].U_nuis
                            hp = hh - (hh @ U) @ U.T if U is not None else hh
                            loss_motif = loss_motif + ((hp @ Q_motif[l]) ** 2).sum(-1).mean() / motif_energy_ref[l]
                        loss_motif = loss_motif / len(audit_layers)
                        loss_pres = 0.0
                        for l in audit_layers:
                            hh, rr = hs_r[l].float()[mask_r], ref[l][mask_r]
                            cos = F.cosine_similarity(hh, rr, dim=-1)
                            rel = ((hh - rr) ** 2).sum(-1) / ((rr ** 2).sum(-1) + 1e-6)
                            loss_pres = loss_pres + ((1 - cos) + rel).mean()
                        loss_pres = loss_pres / len(audit_layers)
                        loss = loss_probe + loss_motif + 5.0 * loss_pres
                    else:
                        raise ValueError(method)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params(mods), 1.0)
                    opt.step()
                restore_lora(mods, init_snap)
                lora_err = max(max(float((m.lora_A.detach() - a).abs().max()), float((m.lora_B.detach() - b).abs().max()))
                               for m, (a, b) in zip(mods, init_snap))
                restore_log.append({"seed": seed, "method": method, "family": fname, "lora_restore_err": lora_err})
                results[method][fname] = {"trajectory": traj}
                print(f"  [s{seed}|{method}|{fname}] restore err {lora_err:.2e}", flush=True)

        macro = {}
        for method in methods:
            macro[method] = {}
            fams = results[method]
            keys = list(next(iter(fams.values()))["trajectory"][f"steps_{steps_list[0]}"].keys())
            for st in steps_list:
                kk = f"steps_{st}"
                macro[method][kk] = {}
                for key in keys:
                    vals = [fams[f]["trajectory"][kk][key] for f in fams if fams[f]["trajectory"][kk][key] is not None]
                    macro[method][kk][key] = round(float(np.mean(vals)), 4) if vals else None
                    macro[method][kk][key + "_std_over_families"] = round(float(np.std(vals)), 4) if vals else None
        per_seed[str(seed)] = {"macro_trajectory": macro, "per_method_family": results}

    across = {}
    s0 = str(seeds[0])
    for method in methods:
        across[method] = {}
        for kk in per_seed[s0]["macro_trajectory"][method]:
            across[method][kk] = {}
            for key, v in per_seed[s0]["macro_trajectory"][method][kk].items():
                if key.endswith("_std_over_families"):
                    continue
                vals = [per_seed[str(s)]["macro_trajectory"][method][kk][key] for s in seeds
                        if per_seed[str(s)]["macro_trajectory"][method][kk][key] is not None]
                across[method][kk][key] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
                                           "per_seed": vals} if vals else None
    report["part2_downstream_utility_frontier"] = {
        "data": args.frontier_data, "families": fam_names, "seeds": seeds, "steps": steps_list, "methods": methods,
        "audit_layers": audit_layers, "lr": args.lr,
        "unlearning_hyperparameters": {"rmu_c": 3.0, "rmu_alpha": 10.0, "w_probe": 1.0, "w_motif": 1.0, "lambda_pres": 5.0,
                                       "lora_rank": 8, "lora_alpha": 16.0, "bs_forget": 8, "bs_retain": 8},
        "mlm_protocol": "fixed deterministic 15% of residues per sequence (mask positions seeded by MD5 of the sequence, identical across checkpoints/methods/seeds) replaced by <mask>; per-sequence mean cross-entropy on masked residues, averaged over sequences; pseudo-perplexity = exp(mean loss). Held-out retain-family sequences = test_remote homologs of all non-target families.",
        "across_seeds_macro": across,
        "per_seed": per_seed,
        "restore_log": restore_log,
        "restore_err_all_zero": all(r["lora_restore_err"] == 0.0 for r in restore_log),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[Frontier] done in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--frontier_data", default="data/bioaudit_uniprot_twilight.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--d_nuis", type=int, default=16)
    ap.add_argument("--sae_mult", type=int, default=4)
    ap.add_argument("--sae_k", type=int, default=24)
    ap.add_argument("--sae_epochs", type=int, default=20)
    ap.add_argument("--top_q", type=int, default=8)
    ap.add_argument("--top_m", type=int, default=32)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--frontier_seeds", default="42,43,44")
    ap.add_argument("--steps", default="0,15,30,60,100")
    ap.add_argument("--methods", default="rmu,adaptive")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--lowfpr_n", type=int, default=10000)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--max_families", type=int, default=0)
    ap.add_argument("--max_test_pos", type=int, default=0)
    ap.add_argument("--families", default=None)
    ap.add_argument("--parts", default="lowfpr")
    ap.add_argument("--skip_uniref_api", action="store_true")
    ap.add_argument("--uniref50", default="")
    ap.add_argument("--mmseqs", default="")
    ap.add_argument("--leak_workdir", default="results/round4_leak_work")
    ap.add_argument("--cpu_workers", type=int, default=8)
    ap.add_argument("--encode_chunk_rows", type=int, default=200_000,
                    help="rows (residues) per SAE-encode chunk in the low-FPR part")
    ap.add_argument("--feat_cache_dir", default="",
                    help="directory for streamed negative-pool residue features; default $SCRATCH/bioaudit_lowfpr_cache")
    ap.add_argument("--out", default="results/vista_round4_lowfpr_safety_650M.json")
    args = ap.parse_args()
    if Path(args.out).name == "vista_round4_leakage_utility_safety_650M.json":
        raise SystemExit("refusing to overwrite the completed leakage/frontier result; choose another --out")
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = {"experiment": "round4_leakage_utility_safety", "model": args.model, "device": device,
              "frozen_flags": {"d_nuis": args.d_nuis, "sae_mult": args.sae_mult, "sae_k": args.sae_k,
                               "sae_epochs": args.sae_epochs, "top_q": args.top_q, "top_m": args.top_m},
              "parts_requested": parts, "part_errors": {}}
    if "leakage" in parts:
        try:
            part_leakage(args, report)
        except Exception as ex:
            import traceback; traceback.print_exc()
            report["part_errors"]["leakage"] = repr(ex)
        save_json(report, args.out)
    model = tokenizer = None
    if "lowfpr" in parts or "frontier" in parts:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForMaskedLM.from_pretrained(args.model).to(device)
        model.eval()
    if "lowfpr" in parts:
        try:
            part_lowfpr(args, report, model, tokenizer, device)
        except Exception as ex:
            import traceback; traceback.print_exc()
            report["part_errors"]["lowfpr"] = repr(ex)
        save_json(report, args.out)
    if "frontier" in parts:
        try:
            part_frontier(args, report, model, tokenizer, device)
        except Exception as ex:
            import traceback; traceback.print_exc()
            report["part_errors"]["frontier"] = repr(ex)
    report["all_finite"] = all_finite({k: v for k, v in report.items() if k.startswith("part")})
    report["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(report, args.out)
    print(f"\nSaved to {args.out}; errors={report['part_errors']}; all_finite={report['all_finite']}; {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
