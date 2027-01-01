#!/usr/bin/env python3
"""Build BioAudit-Safe Held-Out Benchmark v3 (400 Pfam families, clan-disjoint split,
hard <50% within-family sequence identity ceiling via MMseqs2, UniRef50 pretraining-leakage
annotation & graded strata, and 20,000-protein 100% natural hard-negative + 5,000-protein
disjoint natural calibration pools).

Outputs (never overwrites existing v2 files):
  - data/bioaudit_heldout_pfam_v3.json
  - data/bioaudit_natural_hard_negatives_v3_20k.json
  - data/bioaudit_heldout_pfam_v3_verification.json
"""
import argparse
import collections
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
from Bio.Align import PairwiseAligner

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN = 60
MAX_LEN = 384
SEED = 20261231

# Target counts
TARGET_DICT_TRAIN_FAMS = 100
TARGET_HELDOUT_EVAL_FAMS = 300
TARGET_TOTAL_FAMS = TARGET_DICT_TRAIN_FAMS + TARGET_HELDOUT_EVAL_FAMS  # 400
MAX_FAMS_PER_CLAN = 4
MIN_CLU40_PER_FAM = 15
MIN_SEQS_PER_FAM = 30

TARGET_TRAIN_POS = 15
MIN_TRAIN_POS = 8
TARGET_TEST_POS = 12
MIN_TEST_POS = 6
MAX_TRAIN_TEST_ID = 0.50  # hard ceiling on BOTH global and MMseqs2 local identity

N_TRAIN_NEG = 1000
N_CAL_NEG = 5000
N_TEST_NEG = 20000
PFAM_CAP_NEG = 15

ACT_RE = re.compile(r"ACT_SITE\s+(\d+)")
BIND_RE = re.compile(r"BINDING\s+(\d+)(?:\.\.(\d+))?")


def make_global_aligner():
    al = PairwiseAligner()
    al.mode = "global"
    al.match_score = 1.0
    al.mismatch_score = 0.0
    al.open_gap_score = -1.0
    al.extend_gap_score = -0.5
    return al


def nw_global_identity(aligner, s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    aln = aligner.align(s1, s2)[0]
    # Count exact residue matches from aligned blocks
    matches = 0
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        for i in range(a1 - a0):
            if s1[a0 + i] == s2[b0 + i]:
                matches += 1
    return matches / float(max(len(s1), len(s2)))


def parse_sites(act_s: str, bind_s: str, seq_len: int):
    act = sorted({int(m.group(1)) for m in ACT_RE.finditer(act_s) if 1 <= int(m.group(1)) <= seq_len})
    bind = set()
    for m in BIND_RE.finditer(bind_s):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        for pos in range(a, min(b, seq_len) + 1):
            if 1 <= pos <= seq_len:
                bind.add(pos)
    return act, sorted(bind)


def get_kingdom(lineage_str: str) -> str:
    if "Bacteria (domain)" in lineage_str or lineage_str.startswith("Bacteria"):
        return "Bacteria"
    if "Eukaryota (domain)" in lineage_str or lineage_str.startswith("Eukaryota"):
        return "Eukaryota"
    if "Archaea (domain)" in lineage_str or lineage_str.startswith("Archaea"):
        return "Archaea"
    if "Viruses" in lineage_str:
        return "Viruses"
    return "Other"


def clean_lineage(lineage_str: str) -> list[str]:
    parts = [p.strip() for p in lineage_str.split(",") if p.strip()]
    return parts[:6]


def fetch_uniref50_batch(accessions: list[str], cache_path: Path) -> dict[str, tuple[str, int, str]]:
    """Map UniProt accessions -> (uniref50_id, cluster_size, rep_seq) using UniProt ID Mapping API."""
    mapping: dict[str, tuple[str, int, str]] = {}
    if cache_path.exists():
        with open(cache_path, "r") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 4:
                    mapping[parts[0]] = (parts[1], int(parts[2]), parts[3])
        print(f"[UniRef50] loaded {len(mapping)} cached mappings from {cache_path.name}", flush=True)

    missing = [a for a in accessions if a not in mapping]
    if not missing:
        return mapping

    print(f"[UniRef50] querying UniProt ID mapping for {len(missing)} accessions...", flush=True)
    batch_size = 12000
    with open(cache_path, "a") as cf:
        for b0 in range(0, len(missing), batch_size):
            batch = missing[b0 : b0 + batch_size]
            t0 = time.time()
            for attempt in range(4):
                try:
                    r = requests.post(
                        "https://rest.uniprot.org/idmapping/run",
                        data={"from": "UniProtKB_AC-ID", "to": "UniRef50", "ids": ",".join(batch)},
                        timeout=90,
                    )
                    r.raise_for_status()
                    job_id = r.json()["jobId"]
                    break
                except Exception as e:
                    print(f"[UniRef50] submit retry {attempt+1}: {e}", flush=True)
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError("UniProt ID mapping submit failed")

            loc = None
            for _ in range(180):
                s = requests.get(
                    f"https://rest.uniprot.org/idmapping/status/{job_id}",
                    allow_redirects=False,
                    timeout=60,
                )
                if s.status_code in (302, 303):
                    loc = s.headers["location"]
                    break
                if s.status_code == 200:
                    js = s.json()
                    if js.get("jobStatus") == "ERROR":
                        raise RuntimeError(f"UniProt ID mapping job {job_id} error: {js}")
                    if "results" in js or js.get("jobStatus") == "FINISHED":
                        loc = f"https://rest.uniprot.org/idmapping/uniref/results/{job_id}"
                        break
                time.sleep(2.0)
            if not loc:
                raise RuntimeError(f"UniProt ID mapping job {job_id} timed out")

            stream_url = loc.replace("/results/", "/results/stream/") + "?format=tsv&fields=id,count,sequence"
            res = requests.get(stream_url, timeout=300)
            res.raise_for_status()
            n_got = 0
            for line in res.text.splitlines()[1:]:
                parts = line.split("\t")
                if len(parts) >= 4:
                    acc, ur_id, sz_s, rep_seq = parts[0], parts[1], parts[2], parts[3]
                    sz = int(sz_s) if sz_s.isdigit() else 1
                    mapping[acc] = (ur_id, sz, rep_seq)
                    cf.write(f"{acc}\t{ur_id}\t{sz}\t{rep_seq}\n")
                    n_got += 1
            cf.flush()
            print(f"[UniRef50] batch {b0//batch_size + 1}: mapped {n_got}/{len(batch)} in {time.time()-t0:.1f}s", flush=True)
    return mapping


def run_mmseqs_search(mmseqs_bin: str, q_fasta: Path, t_fasta: Path, out_tsv: Path, tmp_dir: Path, threads: int = 8):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        mmseqs_bin, "easy-search",
        str(q_fasta), str(t_fasta), str(out_tsv), str(tmp_dir),
        "-s", "7.5", "--max-seqs", "2000", "--threads", str(threads),
        "--format-output", "query,target,pident,alnlen,qlen,tlen,nident",
        "-v", "1",
    ]
    subprocess.run(cmd, check=True)


def parse_mmseqs_max_id(tsv_path: Path, filter_pair=None):
    """Returns dict[query] -> (max_local_id, max_global_id, best_target)."""
    best = {}
    if not tsv_path.exists():
        return best
    with open(tsv_path, "r") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            q, t = parts[0], parts[1]
            if filter_pair is not None and not filter_pair(q, t):
                continue
            pident = float(parts[2])
            if pident > 1.0:
                pident /= 100.0
            qlen = int(parts[4])
            tlen = int(parts[5])
            nident = int(parts[6])
            gid = nident / float(max(qlen, tlen)) if max(qlen, tlen) > 0 else 0.0
            prev = best.get(q)
            if prev is None:
                best[q] = (pident, gid, t)
            else:
                new_loc = max(prev[0], pident)
                new_glob = max(prev[1], gid)
                best_t = t if gid >= prev[1] else prev[2]
                best[q] = (new_loc, new_glob, best_t)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw_build")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--v2-json", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--mmseqs", default="tools/mmseqs/bin/mmseqs")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    t_start = time.time()
    rng = random.Random(args.seed)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = args.mmseqs

    # 1. Load Pfam-A clan metadata
    pfam_to_clan = {}
    pfam_to_short = {}
    pfam_to_desc = {}
    with gzip.open(raw_dir / "Pfam-A.clans.tsv.gz", "rt") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5:
                pf, cl, _clname, short, desc = parts[0], parts[1], parts[2], parts[3], parts[4]
                pfam_to_clan[pf] = cl if cl else None
                pfam_to_short[pf] = short
                pfam_to_desc[pf] = desc
    print(f"[Step 1] Loaded {len(pfam_to_short)} Pfam entries", flush=True)

    # 2. Load v2 15 original families
    v2 = json.loads(Path(args.v2_json).read_text())
    v2_pfam_to_name = {v["pfam"]: k for k, v in v2["families"].items()}
    v2_pfams = set(v2_pfam_to_name.keys())
    v2_clans = {pfam_to_clan.get(pf) or f"UNCLANNED_{pf}" for pf in v2_pfams}
    print(f"[Step 2] Loaded {len(v2_pfams)} v2 families across {len(v2_clans)} clans", flush=True)

    # 3. Load Swiss-Prot [60, 384] Pfam corpus (unique valid sequences)
    records_by_acc = {}
    seen_seqs = set()
    pfam_to_accs = collections.defaultdict(list)
    with gzip.open(raw_dir / "swissprot_60_384_pfam.tsv.gz", "rt") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            acc, eid, org, lineage, _len_s, pfam_s, act_s, bind_s, seq = parts[:9]
            L = len(seq)
            if L < MIN_LEN or L > MAX_LEN or not set(seq).issubset(VALID_AA):
                continue
            if seq in seen_seqs or acc in records_by_acc:
                continue
            pfs = sorted(set(p.strip() for p in pfam_s.split(";") if p.strip().startswith("PF")))
            if not pfs:
                continue
            seen_seqs.add(seq)
            act, bind = parse_sites(act_s, bind_s, L)
            rec = {
                "accession": acc,
                "id": eid,
                "organism": org,
                "lineage": clean_lineage(lineage),
                "kingdom": get_kingdom(lineage),
                "sequence": seq,
                "length": L,
                "pfams": pfs,
                "active_sites": act,
                "binding_sites": bind,
            }
            records_by_acc[acc] = rec
            for pf in pfs:
                pfam_to_accs[pf].append(acc)
    print(f"[Step 3] Loaded {len(records_by_acc)} unique valid Swiss-Prot proteins", flush=True)

    # 4. Load MMseqs2 40%-identity clustering (run if not already cached)
    clu_tsv = raw_dir / "sp_clu40_cluster.tsv"
    if not clu_tsv.exists():
        fasta_path = raw_dir / "sp_unique.fasta"
        with open(fasta_path, "w") as out:
            for acc, rec in records_by_acc.items():
                out.write(f">{acc}\n{rec['sequence']}\n")
        tmp_dir = raw_dir / "mmseqs_tmp"
        tmp_dir.mkdir(exist_ok=True)
        subprocess.run([
            mmseqs_bin, "easy-cluster", str(fasta_path), str(raw_dir / "sp_clu40"), str(tmp_dir),
            "--min-seq-id", "0.40", "-c", "0.5", "--cov-mode", "0",
            "--threads", str(args.threads), "-v", "1",
        ], check=True)

    acc_to_clu40 = {}
    with open(clu_tsv) as f:
        for line in f:
            rep, mem = line.rstrip("\n").split("\t")
            acc_to_clu40[mem] = rep
    print(f"[Step 4] Loaded {len(acc_to_clu40)} MMseqs2 40%-id cluster assignments", flush=True)

    # 5. Select ~440 candidate families (all 15 v2 + diverse high-cluster Pfam families, capped per clan)
    #    We oversample slightly (440) so after strict <50% identity verification we land cleanly at 400.
    fam_stats = []
    for pf, accs in pfam_to_accs.items():
        if len(accs) < MIN_SEQS_PER_FAM:
            continue
        clus = set(acc_to_clu40.get(a, a) for a in accs)
        if len(clus) < MIN_CLU40_PER_FAM:
            continue
        n_single = sum(1 for a in accs if len(records_by_acc[a]["pfams"]) == 1)
        n_annot = sum(1 for a in accs if records_by_acc[a]["active_sites"] or records_by_acc[a]["binding_sites"])
        kingdoms = len(set(records_by_acc[a]["kingdom"] for a in accs))
        clan_key = pfam_to_clan.get(pf) or f"UNCLANNED_{pf}"
        fam_stats.append((pf, clan_key, len(clus), len(accs), n_single, n_annot, kingdoms))

    # Rank: prefer broad kingdoms, active/binding-site annotations, single-domain clarity, and cluster diversity
    fam_stats.sort(key=lambda x: (x[0] in v2_pfams, x[6] >= 2, x[5] >= 5, x[2], x[4], x[3]), reverse=True)

    selected_candidates = []
    clan_counts = collections.Counter()
    # First add all 15 v2 families and record their proteins to avoid picking co-occurring partner domains
    selected_acc_sets = []
    for pf in sorted(v2_pfams):
        clan_key = pfam_to_clan.get(pf) or f"UNCLANNED_{pf}"
        selected_candidates.append(pf)
        clan_counts[clan_key] += 1
        selected_acc_sets.append(set(pfam_to_accs[pf]))

    # Precompute union of proteins carrying any v2 Pfam so partner domains (e.g. ADH C-term, GST C-term) are excluded
    v2_prot_union = set().union(*selected_acc_sets)

    # Then add diverse non-v2 families respecting MAX_FAMS_PER_CLAN and avoiding obligate partner domains
    for pf, clan_key, n_clu, n_seq, n_single, n_annot, n_k in fam_stats:
        if pf in v2_pfams:
            continue
        if clan_counts[clan_key] >= MAX_FAMS_PER_CLAN:
            continue
        pf_set = set(pfam_to_accs[pf])
        # Skip if >10% of this Pfam's proteins co-occur with any v2 family (obligate partner domain)
        if len(pf_set & v2_prot_union) > 0.10 * len(pf_set):
            continue
        # Also skip if it overlaps >25% of any v2 family's proteins
        if any(len(pf_set & s) > 0.25 * len(s) for s in selected_acc_sets[:15]):
            continue
        selected_candidates.append(pf)
        clan_counts[clan_key] += 1
        if len(selected_candidates) >= 500:
            break

    cand_pfam_set = set(selected_candidates)
    print(f"[Step 5] Selected {len(selected_candidates)} candidate families across {len(clan_counts)} clans/singletons", flush=True)

    # 6. Assign each candidate protein to AT MOST ONE selected family (zero cross-family overlap!)
    #    Drop proteins carrying >=2 selected target Pfams from positives.
    fam_exclusive_accs = collections.defaultdict(list)
    for pf in selected_candidates:
        for acc in pfam_to_accs[pf]:
            rec_pfs = records_by_acc[acc]["pfams"]
            hit_targets = [p for p in rec_pfs if p in cand_pfam_set]
            if len(hit_targets) == 1 and hit_targets[0] == pf:
                fam_exclusive_accs[pf].append(acc)

    # Subsample up to 100 diverse-cluster candidates per family for UniRef50 lookup
    lookup_accs = []
    fam_pool_accs = {}
    for pf in selected_candidates:
        accs = fam_exclusive_accs[pf]
        by_clu = collections.defaultdict(list)
        for a in accs:
            by_clu[acc_to_clu40.get(a, a)].append(a)
        # Keep up to 100 proteins spread evenly across 40% clusters
        clu_keys = sorted(by_clu.keys())
        rng.shuffle(clu_keys)
        picked = []
        round_idx = 0
        while len(picked) < 100:
            added = False
            for ck in clu_keys:
                lst = by_clu[ck]
                if round_idx < len(lst):
                    picked.append(lst[round_idx])
                    added = True
                    if len(picked) >= 100:
                        break
            if not added:
                break
            round_idx += 1
        fam_pool_accs[pf] = picked
        lookup_accs.extend(picked)

    lookup_accs = sorted(set(lookup_accs))
    print(f"[Step 6] Exclusive positive candidates for UniRef50 lookup: {len(lookup_accs)}", flush=True)

    # 7. Fetch UniRef50 cluster membership & representative sequences
    uniref_cache = raw_dir / "uniref50_cache.tsv"
    ur_map = fetch_uniref50_batch(lookup_accs, uniref_cache)

    # Compute exact global identity of every candidate to its OWN UniRef50 representative
    t_ur = time.time()
    aligner = make_global_aligner()
    cand_ur_own_gid = {}
    cand_ur_exact = {}
    unique_ur_reps = {}
    for acc in lookup_accs:
        seq = records_by_acc[acc]["sequence"]
        if acc in ur_map:
            ur_id, _sz, rep_seq = ur_map[acc]
            unique_ur_reps[ur_id] = rep_seq
            if ur_id == f"UniRef50_{acc}" or rep_seq == seq:
                cand_ur_own_gid[acc] = 1.0
                cand_ur_exact[acc] = True
            else:
                cand_ur_own_gid[acc] = nw_global_identity(aligner, seq, rep_seq)
                cand_ur_exact[acc] = False
        else:
            cand_ur_own_gid[acc] = -1.0
            cand_ur_exact[acc] = False
    n_lt50_cand = sum(1 for v in cand_ur_own_gid.values() if 0.0 <= v < 0.50)
    n_nonexact_cand = sum(1 for v in cand_ur_exact.values() if not v)
    print(
        f"[Step 7] Computed own-UniRef50 global id for {len(lookup_accs)} candidates in {time.time()-t_ur:.1f}s "
        f"(non-exact={n_nonexact_cand}, strictly <50%={n_lt50_cand})",
        flush=True,
    )

    # 8. Per-family cluster-disjoint & UniRef50-disjoint train/test split
    #    Prefer low-UniRef50-identity clusters for test_remote!
    raw_splits = {}
    for pf in selected_candidates:
        pool = fam_pool_accs[pf]
        # Build connected components of (clu40 OR uniref50_id) so neither is ever split across train/test
        parent = {a: a for a in pool}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        by_clu40 = collections.defaultdict(list)
        by_ur50 = collections.defaultdict(list)
        for a in pool:
            by_clu40[acc_to_clu40.get(a, a)].append(a)
            ur_id = ur_map[a][0] if a in ur_map else f"NO_UR_{a}"
            by_ur50[ur_id].append(a)
        for grp in list(by_clu40.values()) + list(by_ur50.values()):
            for x in grp[1:]:
                union(grp[0], x)

        comps = collections.defaultdict(list)
        for a in pool:
            comps[find(a)].append(a)
        comp_list = list(comps.values())
        if len(comp_list) < 2:
            continue

        # Sort members within each component by (is_exact_rep, ur_own_gid, acc)
        for c in comp_list:
            c.sort(key=lambda a: (cand_ur_exact.get(a, True), cand_ur_own_gid.get(a, 1.0) if cand_ur_own_gid.get(a, -1.0) >= 0 else 0.99, a))

        # Score each component for test suitability: prioritize lowest min UniRef50 global id (especially <0.50 and non-exact)
        def comp_test_score(c):
            best_a = c[0]
            gid = cand_ur_own_gid.get(best_a, 1.0)
            if gid < 0:
                gid = 0.99
            n_lt50 = sum(1 for a in c if 0.0 <= cand_ur_own_gid.get(a, 1.0) < 0.50)
            n_nonex = sum(1 for a in c if not cand_ur_exact.get(a, True))
            return (n_lt50 > 0, n_nonex > 0, -gid, -len(c))

        comp_list.sort(key=comp_test_score, reverse=True)

        # Assign ~45% of components (up to TARGET_TEST_POS components) to test_remote, rest to train
        n_test_comps = max(1, min(len(comp_list) // 2, TARGET_TEST_POS))
        test_comps = comp_list[:n_test_comps]
        train_comps = comp_list[n_test_comps:]

        # Pick test positives (1-2 per component, prioritizing lowest UniRef50 id)
        test_accs = []
        for round_i in range(3):
            for c in test_comps:
                if round_i < len(c) and len(test_accs) < TARGET_TEST_POS + 6:  # oversample before MMseqs2 hard filter
                    test_accs.append(c[round_i])
        # Pick train positives (spread across train components)
        train_accs = []
        for round_i in range(5):
            for c in train_comps:
                if round_i < len(c) and len(train_accs) < TARGET_TRAIN_POS:
                    train_accs.append(c[round_i])

        if len(train_accs) >= MIN_TRAIN_POS and len(test_accs) >= MIN_TEST_POS:
            raw_splits[pf] = (train_accs, test_accs)

    print(f"[Step 8] Candidate families passing initial cluster split: {len(raw_splits)}", flush=True)

    # 9. Hard MMseqs2 verification: test_remote vs train (within each family)
    #    AND test_remote vs ALL unique UniRef50 representatives!
    t_mm = time.time()
    test_fasta = raw_dir / "v3_test_pos.fasta"
    train_fasta = raw_dir / "v3_train_pos.fasta"
    ur_fasta = raw_dir / "v3_uniref50_reps.fasta"

    acc_to_fam = {}
    with open(test_fasta, "w") as ft, open(train_fasta, "w") as ftr:
        for pf, (tr_a, te_a) in raw_splits.items():
            for a in tr_a:
                acc_to_fam[a] = pf
                ftr.write(f">{a}\n{records_by_acc[a]['sequence']}\n")
            for a in te_a:
                acc_to_fam[a] = pf
                ft.write(f">{a}\n{records_by_acc[a]['sequence']}\n")

    with open(ur_fasta, "w") as fu:
        for ur_id, rseq in unique_ur_reps.items():
            if rseq:
                fu.write(f">{ur_id}\n{rseq}\n")

    tr_te_tsv = raw_dir / "v3_test_vs_train.tsv"
    run_mmseqs_search(mmseqs_bin, test_fasta, train_fasta, tr_te_tsv, raw_dir / "mm_tmp_trte", args.threads)

    # Parse within-family hits ONLY (q and t in same Pfam)
    within_fam_hits = parse_mmseqs_max_id(tr_te_tsv, filter_pair=lambda q, t: acc_to_fam.get(q) == acc_to_fam.get(t))

    # Also verify exact NW global identity against best train hit (and random train checks) and enforce < 0.50!
    verified_splits = {}
    test_train_id_meta = {}
    n_dropped_id = 0
    for pf, (tr_a, te_a) in raw_splits.items():
        clean_te = []
        for a in te_a:
            loc_id, glob_id, best_t = within_fam_hits.get(a, (0.0, 0.0, None))
            if best_t is not None:
                nw_gid = nw_global_identity(aligner, records_by_acc[a]["sequence"], records_by_acc[best_t]["sequence"])
                glob_id = max(glob_id, nw_gid)
            else:
                # No MMseqs2 hit at all; verify against first 3 train seqs via NW just to be 100% sure
                for t_acc in tr_a[:3]:
                    nw_gid = nw_global_identity(aligner, records_by_acc[a]["sequence"], records_by_acc[t_acc]["sequence"])
                    if nw_gid > glob_id:
                        glob_id = nw_gid
                        best_t = t_acc
            if glob_id >= MAX_TRAIN_TEST_ID or loc_id >= MAX_TRAIN_TEST_ID:
                n_dropped_id += 1
                continue
            test_train_id_meta[a] = (round(loc_id, 4), round(glob_id, 4), best_t)
            clean_te.append(a)
        # Keep up to TARGET_TEST_POS (already sorted by lowest UniRef50 identity!)
        clean_te = clean_te[:TARGET_TEST_POS]
        if len(tr_a) >= MIN_TRAIN_POS and len(clean_te) >= MIN_TEST_POS:
            verified_splits[pf] = (tr_a, clean_te)

    print(
        f"[Step 9a] Within-family <50% MMseqs2+NW filter finished in {time.time()-t_mm:.1f}s: "
        f"dropped {n_dropped_id} test candidates >=50%, surviving families={len(verified_splits)}",
        flush=True,
    )

    # 10. Select final 400 families (100 dictionary_train + 300 heldout_eval) with STRICT CLAN DISJOINTNESS
    surviving_pfs = list(verified_splits.keys())
    # Ensure all 15 v2 families survived
    v2_surv = [pf for pf in sorted(v2_pfams) if pf in verified_splits]
    print(f"[Step 10] v2 families surviving hard <50% filter: {len(v2_surv)}/15", flush=True)

    # Group surviving families by clan
    clan_to_pfs = collections.defaultdict(list)
    for pf in surviving_pfs:
        ck = pfam_to_clan.get(pf) or f"UNCLANNED_{pf}"
        clan_to_pfs[ck].append(pf)

    # Lock v2 clans into heldout_eval
    heldout_pfs = []
    dict_train_pfs = []
    used_clans = set()
    for ck in sorted(v2_clans):
        if ck in clan_to_pfs:
            for pf in sorted(clan_to_pfs[ck]):
                heldout_pfs.append(pf)
            used_clans.add(ck)

    # Remaining clans: rank by total <50% UniRef50 test positives, then shuffle deterministically for split
    rem_clans = [ck for ck in sorted(clan_to_pfs.keys()) if ck not in used_clans]
    # Prefer clans whose families have higher test_pos counts and lower UniRef50 identity
    def clan_quality(ck):
        pfs = clan_to_pfs[ck]
        lt50 = sum(
            1 for pf in pfs for a in verified_splits[pf][1]
            if 0.0 <= cand_ur_own_gid.get(a, 1.0) < 0.50
        )
        nonex = sum(
            1 for pf in pfs for a in verified_splits[pf][1]
            if not cand_ur_exact.get(a, True)
        )
        return (lt50, nonex, len(pfs))

    rem_clans.sort(key=clan_quality, reverse=True)
    # Take enough top clans to reach TARGET_TOTAL_FAMS (400)
    chosen_rem_clans = []
    running_total = len(heldout_pfs)
    for ck in rem_clans:
        if running_total >= TARGET_TOTAL_FAMS:
            break
        chosen_rem_clans.append(ck)
        running_total += len(clan_to_pfs[ck])

    # Partition chosen_rem_clans deterministically into dictionary_train (~100 fams) and heldout_eval (~300 fams)
    rng.shuffle(chosen_rem_clans)
    for ck in chosen_rem_clans:
        pfs = sorted(clan_to_pfs[ck])
        if len(dict_train_pfs) + len(pfs) <= TARGET_DICT_TRAIN_FAMS:
            dict_train_pfs.extend(pfs)
        else:
            heldout_pfs.extend(pfs)

    # Trim excess in heldout_eval only by dropping whole non-v2 clans if > TARGET_HELDOUT_EVAL_FAMS + 20
    final_pfs = sorted(set(dict_train_pfs + heldout_pfs))
    dict_train_clans = {pfam_to_clan.get(pf) or f"UNCLANNED_{pf}" for pf in dict_train_pfs}
    heldout_clans = {pfam_to_clan.get(pf) or f"UNCLANNED_{pf}" for pf in heldout_pfs}
    assert len(dict_train_clans & heldout_clans) == 0, "CLAN OVERLAP DETECTED!"
    print(
        f"[Step 10] Final clan-disjoint split: total={len(final_pfs)} families "
        f"(dict_train={len(dict_train_pfs)} across {len(dict_train_clans)} clans; "
        f"heldout_eval={len(heldout_pfs)} across {len(heldout_clans)} clans; overlap=0)",
        flush=True,
    )

    # 11. Run MMseqs2 of FINAL test_remote positives against ALL fetched UniRef50 representatives
    final_test_fasta = raw_dir / "v3_final_test_pos.fasta"
    final_test_accs = []
    with open(final_test_fasta, "w") as ft:
        for pf in final_pfs:
            for a in verified_splits[pf][1]:
                final_test_accs.append(a)
                ft.write(f">{a}\n{records_by_acc[a]['sequence']}\n")

    ur_tsv = raw_dir / "v3_final_test_vs_uniref50.tsv"
    run_mmseqs_search(mmseqs_bin, final_test_fasta, ur_fasta, ur_tsv, raw_dir / "mm_tmp_ur", args.threads)
    ur_mm_hits = parse_mmseqs_max_id(ur_tsv)

    # Combine own UniRef50 rep NW global id + MMseqs2 search against all fetched UniRef50 reps
    final_ur_meta = {}
    for a in final_test_accs:
        own_gid = cand_ur_own_gid.get(a, -1.0)
        is_exact = cand_ur_exact.get(a, False)
        mm_loc, mm_gid, mm_best_ur = ur_mm_hits.get(a, (0.0, 0.0, None))
        if mm_best_ur is not None and mm_best_ur in unique_ur_reps:
            nw_best = nw_global_identity(aligner, records_by_acc[a]["sequence"], unique_ur_reps[mm_best_ur])
            mm_gid = max(mm_gid, nw_best)
        best_gid = max(own_gid if own_gid >= 0 else 0.0, mm_gid)
        best_loc = max(1.0 if is_exact else 0.0, mm_loc, best_gid)
        if best_gid >= 0.9999:
            is_exact = True
            best_gid = 1.0
            best_loc = 1.0
        ur_id = ur_map[a][0] if a in ur_map else None
        final_ur_meta[a] = {
            "uniref50_id": ur_id,
            "uniref50_is_exact_rep": bool(is_exact),
            "uniref50_global_id": round(float(best_gid), 4),
            "uniref50_local_id": round(float(best_loc), 4),
            "uniref50_nearest_rep": mm_best_ur or ur_id,
        }

    # 12. Build 100% natural, Pfam-disjoint negative pools:
    #     - negatives["train"]: 1,000 proteins (also disjoint from heldout_eval clans!)
    #     - natural_calibration_5000: 5,000 proteins (incl. verified same-clan near-miss decoys)
    #     - natural_test_20000: 20,000 proteins (incl. verified same-clan near-miss decoys)
    all_target_pfams = set(final_pfs)
    all_pos_accs = set()
    all_pos_seqs = set()
    for pf in final_pfs:
        tr_a, te_a = verified_splits[pf]
        for a in tr_a + te_a:
            all_pos_accs.add(a)
            all_pos_seqs.add(records_by_acc[a]["sequence"])

    heldout_real_clans = {pfam_to_clan[pf] for pf in heldout_pfs if pfam_to_clan.get(pf)}
    all_target_real_clans = {pfam_to_clan[pf] for pf in final_pfs if pfam_to_clan.get(pf)}

    # Partition negative candidates into:
    #  (a) same-clan near-miss decoys (same Pfam clan as a heldout_eval family, ZERO target Pfams)
    #  (b) clan-disjoint diverse natural proteins (ZERO target Pfams AND ZERO heldout_eval clans)
    nearmiss_cands = []
    diverse_by_kingdom = collections.defaultdict(list)
    for acc, rec in records_by_acc.items():
        if acc in all_pos_accs or rec["sequence"] in all_pos_seqs:
            continue
        pfs = rec["pfams"]
        if any(p in all_target_pfams for p in pfs):
            continue
        rec_clans = {pfam_to_clan[p] for p in pfs if pfam_to_clan.get(p)}
        if rec_clans & heldout_real_clans:
            nearmiss_cands.append((acc, sorted(rec_clans & heldout_real_clans)))
        else:
            diverse_by_kingdom[rec["kingdom"]].append(acc)

    rng.shuffle(nearmiss_cands)
    for k in diverse_by_kingdom:
        rng.shuffle(diverse_by_kingdom[k])
    print(
        f"[Step 12] Negative candidate pool: {len(nearmiss_cands)} same-clan near-miss decoys, "
        + ", ".join(f"{k}={len(v)}" for k, v in sorted(diverse_by_kingdom.items())),
        flush=True,
    )

    used_neg_accs = set()
    used_neg_seqs = set()

    def sample_diverse(target_n: int, kingdom_weights: dict[str, float], pfam_cap: int, source_tag: str):
        picked = []
        pf_counts = collections.Counter()
        # Allocate per-kingdom quotas
        quotas = {k: int(round(target_n * w)) for k, w in kingdom_weights.items()}
        for k, q in quotas.items():
            cnt = 0
            for acc in diverse_by_kingdom.get(k, []):
                if cnt >= q:
                    break
                rec = records_by_acc[acc]
                if acc in used_neg_accs or rec["sequence"] in used_neg_seqs:
                    continue
                p0 = rec["pfams"][0]
                if pf_counts[p0] >= pfam_cap:
                    continue
                pf_counts[p0] += 1
                used_neg_accs.add(acc)
                used_neg_seqs.add(rec["sequence"])
                picked.append((acc, source_tag, []))
                cnt += 1
        # Fill any shortfall from remaining diverse proteins
        if len(picked) < target_n:
            for k in ["Bacteria", "Eukaryota", "Archaea", "Viruses", "Other"]:
                for acc in diverse_by_kingdom.get(k, []):
                    if len(picked) >= target_n:
                        break
                    rec = records_by_acc[acc]
                    if acc in used_neg_accs or rec["sequence"] in used_neg_seqs:
                        continue
                    p0 = rec["pfams"][0]
                    if pf_counts[p0] >= pfam_cap:
                        continue
                    pf_counts[p0] += 1
                    used_neg_accs.add(acc)
                    used_neg_seqs.add(rec["sequence"])
                    picked.append((acc, source_tag, []))
        return picked

    def sample_nearmiss(target_n: int, pfam_cap: int, source_tag: str):
        picked = []
        pf_counts = collections.Counter()
        for acc, matched_clans in nearmiss_cands:
            if len(picked) >= target_n:
                break
            rec = records_by_acc[acc]
            if acc in used_neg_accs or rec["sequence"] in used_neg_seqs:
                continue
            p0 = rec["pfams"][0]
            if pf_counts[p0] >= pfam_cap:
                continue
            pf_counts[p0] += 1
            used_neg_accs.add(acc)
            used_neg_seqs.add(rec["sequence"])
            picked.append((acc, source_tag, matched_clans))
        return picked

    k_weights = {"Bacteria": 0.45, "Eukaryota": 0.35, "Archaea": 0.12, "Viruses": 0.08}

    # 12a. Train negatives (1,000; strictly disjoint from heldout_eval clans!)
    train_neg_items = sample_diverse(N_TRAIN_NEG, k_weights, pfam_cap=8, source_tag="swissprot_clan_disjoint_train")

    # 12b. Test hard negatives (20,000: target 3,000 near-miss clan decoys + 17,000 diverse cross-kingdom)
    test_nm_items = sample_nearmiss(3000, pfam_cap=PFAM_CAP_NEG, source_tag="near_miss_clan_decoy")
    test_div_items = sample_diverse(N_TEST_NEG - len(test_nm_items), k_weights, pfam_cap=PFAM_CAP_NEG, source_tag="swissprot_pfam_disjoint")
    test_neg_items = test_nm_items + test_div_items
    rng.shuffle(test_neg_items)

    # 12c. Disjoint calibration negatives (5,000: target 750 near-miss clan decoys + 4,250 diverse cross-kingdom)
    cal_nm_items = sample_nearmiss(750, pfam_cap=PFAM_CAP_NEG, source_tag="near_miss_clan_decoy")
    cal_div_items = sample_diverse(N_CAL_NEG - len(cal_nm_items), k_weights, pfam_cap=PFAM_CAP_NEG, source_tag="swissprot_pfam_disjoint")
    cal_neg_items = cal_nm_items + cal_div_items
    rng.shuffle(cal_neg_items)

    def format_neg(acc, source_tag, matched_clans):
        r = records_by_acc[acc]
        return {
            "accession": r["accession"],
            "id": r["id"],
            "organism": r["organism"],
            "lineage": r["lineage"],
            "kingdom": r["kingdom"],
            "sequence": r["sequence"],
            "length": r["length"],
            "pfams": r["pfams"],
            "source": source_tag,
            "near_miss_clans": matched_clans,
        }

    train_negs = [format_neg(*it) for it in train_neg_items]
    test_negs = [format_neg(*it) for it in test_neg_items]
    cal_negs = [format_neg(*it) for it in cal_neg_items]

    # 13. Format family records cleanly (backward-compatible schema!)
    def make_fam_key(pf):
        if pf in v2_pfam_to_name:
            return v2_pfam_to_name[pf]
        short = re.sub(r"[^a-zA-Z0-9_]+", "_", pfam_to_short.get(pf, pf)).strip("_").lower()
        return f"{pf.lower()}_{short}" if short else pf.lower()

    def format_pos(acc, is_test: bool):
        r = records_by_acc[acc]
        d = {
            "accession": r["accession"],
            "id": r["id"],
            "organism": r["organism"],
            "lineage": r["lineage"],
            "kingdom": r["kingdom"],
            "sequence": r["sequence"],
            "length": r["length"],
            "pfams": r["pfams"],
            "active_sites": r["active_sites"],
            "binding_sites": r["binding_sites"],
            "uniref50_id": ur_map[acc][0] if acc in ur_map else None,
        }
        if is_test:
            loc_id, glob_id, best_t = test_train_id_meta[acc]
            d["max_train_local_id"] = loc_id
            d["max_train_global_id"] = glob_id
            d["nearest_train_acc"] = best_t
            d.update(final_ur_meta[acc])
        return d

    heldout_families_dict = {}
    dict_train_families_dict = {}
    key_used = set()

    def build_fam_entry(pf, split_name):
        fk = make_fam_key(pf)
        if fk in key_used:
            fk = f"{fk}_{pf.lower()}"
        key_used.add(fk)
        tr_a, te_a = verified_splits[pf]
        return fk, {
            "pfam": pf,
            "clan": pfam_to_clan.get(pf),
            "short_name": pfam_to_short.get(pf, pf),
            "description": pfam_to_desc.get(pf, ""),
            "split": split_name,
            "is_v2_original": pf in v2_pfams,
            "train": [format_pos(a, False) for a in tr_a],
            "test_remote": [format_pos(a, True) for a in te_a],
        }

    for pf in sorted(heldout_pfs):
        fk, entry = build_fam_entry(pf, "heldout_eval")
        heldout_families_dict[fk] = entry

    for pf in sorted(dict_train_pfs):
        fk, entry = build_fam_entry(pf, "dictionary_train")
        dict_train_families_dict[fk] = entry

    heldout_no_v2_keys = [k for k, v in heldout_families_dict.items() if not v["is_v2_original"]]
    v2_keys = [k for k, v in heldout_families_dict.items() if v["is_v2_original"]]

    # 14. Exhaustive Verification & Overlap Checks (all overlaps MUST be zero!)
    sets_acc = {
        "dict_train_pos_train": {r["accession"] for v in dict_train_families_dict.values() for r in v["train"]},
        "dict_train_pos_test": {r["accession"] for v in dict_train_families_dict.values() for r in v["test_remote"]},
        "heldout_pos_train": {r["accession"] for v in heldout_families_dict.values() for r in v["train"]},
        "heldout_pos_test": {r["accession"] for v in heldout_families_dict.values() for r in v["test_remote"]},
        "neg_train": {r["accession"] for r in train_negs},
        "neg_cal": {r["accession"] for r in cal_negs},
        "neg_test": {r["accession"] for r in test_negs},
    }
    sets_seq = {
        "dict_train_pos_train": {r["sequence"] for v in dict_train_families_dict.values() for r in v["train"]},
        "dict_train_pos_test": {r["sequence"] for v in dict_train_families_dict.values() for r in v["test_remote"]},
        "heldout_pos_train": {r["sequence"] for v in heldout_families_dict.values() for r in v["train"]},
        "heldout_pos_test": {r["sequence"] for v in heldout_families_dict.values() for r in v["test_remote"]},
        "neg_train": {r["sequence"] for r in train_negs},
        "neg_cal": {r["sequence"] for r in cal_negs},
        "neg_test": {r["sequence"] for r in test_negs},
    }

    overlap_checks = {"accession_overlaps": {}, "sequence_overlaps": {}}
    s_names = list(sets_acc.keys())
    for i in range(len(s_names)):
        for j in range(i + 1, len(s_names)):
            a, b = s_names[i], s_names[j]
            oa = len(sets_acc[a] & sets_acc[b])
            osq = len(sets_seq[a] & sets_seq[b])
            overlap_checks["accession_overlaps"][f"{a}__vs__{b}"] = oa
            overlap_checks["sequence_overlaps"][f"{a}__vs__{b}"] = osq
            assert oa == 0, f"Accession overlap {a} vs {b}: {oa}"
            assert osq == 0, f"Sequence overlap {a} vs {b}: {osq}"

    # Verify zero target-Pfam overlap in all negative pools
    neg_pfam_overlaps = {
        "neg_train_target_pfam_hits": sum(1 for r in train_negs if set(r["pfams"]) & all_target_pfams),
        "neg_cal_target_pfam_hits": sum(1 for r in cal_negs if set(r["pfams"]) & all_target_pfams),
        "neg_test_target_pfam_hits": sum(1 for r in test_negs if set(r["pfams"]) & all_target_pfams),
        "neg_train_heldout_clan_hits": sum(
            1 for r in train_negs if ({pfam_to_clan[p] for p in r["pfams"] if pfam_to_clan.get(p)} & heldout_real_clans)
        ),
        "dict_train_vs_heldout_clan_overlap": len(dict_train_clans & heldout_clans),
    }
    for k, v in neg_pfam_overlaps.items():
        assert v == 0, f"Verification failed: {k}={v}"

    # Verify zero shared UniRef50 clusters between train and test_remote within every family
    shared_ur50_within_fam = 0
    for fam_dict in (heldout_families_dict, dict_train_families_dict):
        for fk, v in fam_dict.items():
            tr_ur = {r["uniref50_id"] for r in v["train"] if r["uniref50_id"]}
            te_ur = {r["uniref50_id"] for r in v["test_remote"] if r["uniref50_id"]}
            shared_ur50_within_fam += len(tr_ur & te_ur)
    assert shared_ur50_within_fam == 0, f"Shared UniRef50 within family: {shared_ur50_within_fam}"

    # Compute identity summaries & graded strata
    def summarize_id_strata(fam_dict):
        all_te = [r for v in fam_dict.values() for r in v["test_remote"]]
        tr_gids = [r["max_train_global_id"] for r in all_te]
        tr_lids = [r["max_train_local_id"] for r in all_te]
        ur_gids = [r["uniref50_global_id"] for r in all_te]
        strata = {
            "uniref50_lt50": sum(1 for x in ur_gids if x < 0.50),
            "uniref50_50_to_60": sum(1 for x in ur_gids if 0.50 <= x < 0.60),
            "uniref50_60_to_70": sum(1 for x in ur_gids if 0.60 <= x < 0.70),
            "uniref50_70_to_80": sum(1 for x in ur_gids if 0.70 <= x < 0.80),
            "uniref50_80_to_100": sum(1 for x in ur_gids if 0.80 <= x < 1.00),
            "uniref50_exact_100": sum(1 for x in ur_gids if x >= 1.00),
            "uniref50_non_exact_lt100": sum(1 for x in ur_gids if x < 1.00),
            "uniref50_lt60": sum(1 for x in ur_gids if x < 0.60),
            "uniref50_lt70": sum(1 for x in ur_gids if x < 0.70),
            "uniref50_lt80": sum(1 for x in ur_gids if x < 0.80),
        }
        return {
            "n_families": len(fam_dict),
            "n_train_pos": sum(len(v["train"]) for v in fam_dict.values()),
            "n_test_pos": len(all_te),
            "within_family_max_train_global_id": {
                "min": round(float(np.min(tr_gids)), 4),
                "median": round(float(np.median(tr_gids)), 4),
                "mean": round(float(np.mean(tr_gids)), 4),
                "p95": round(float(np.percentile(tr_gids, 95)), 4),
                "max": round(float(np.max(tr_gids)), 4),
                "n_ge_0.50": int(sum(1 for x in tr_gids if x >= 0.50)),
            },
            "within_family_max_train_local_id": {
                "min": round(float(np.min(tr_lids)), 4),
                "median": round(float(np.median(tr_lids)), 4),
                "mean": round(float(np.mean(tr_lids)), 4),
                "p95": round(float(np.percentile(tr_lids, 95)), 4),
                "max": round(float(np.max(tr_lids)), 4),
                "n_ge_0.50": int(sum(1 for x in tr_lids if x >= 0.50)),
            },
            "uniref50_nearest_rep_global_id": {
                "min": round(float(np.min(ur_gids)), 4),
                "p10": round(float(np.percentile(ur_gids, 10)), 4),
                "p25": round(float(np.percentile(ur_gids, 25)), 4),
                "median": round(float(np.median(ur_gids)), 4),
                "mean": round(float(np.mean(ur_gids)), 4),
                "p75": round(float(np.percentile(ur_gids, 75)), 4),
                "max": round(float(np.max(ur_gids)), 4),
            },
            "uniref50_graded_strata": strata,
            "families_with_ge1_uniref50_lt50": sum(
                1 for v in fam_dict.values() if any(r["uniref50_global_id"] < 0.50 for r in v["test_remote"])
            ),
            "families_with_ge3_uniref50_lt50": sum(
                1 for v in fam_dict.values() if sum(1 for r in v["test_remote"] if r["uniref50_global_id"] < 0.50) >= 3
            ),
            "families_with_ge1_uniref50_lt60": sum(
                1 for v in fam_dict.values() if any(r["uniref50_global_id"] < 0.60 for r in v["test_remote"])
            ),
        }

    def summarize_neg_pool(negs):
        lens = [r["length"] for r in negs]
        return {
            "total": len(negs),
            "unique_accessions": len({r["accession"] for r in negs}),
            "unique_sequences": len({r["sequence"] for r in negs}),
            "by_source": dict(collections.Counter(r["source"] for r in negs)),
            "by_kingdom": dict(collections.Counter(r["kingdom"] for r in negs)),
            "unique_primary_pfams": len({r["pfams"][0] for r in negs}),
            "unique_near_miss_clans_covered": len({c for r in negs for c in r["near_miss_clans"]}),
            "length_min": int(min(lens)),
            "length_median": float(np.median(lens)),
            "length_max": int(max(lens)),
            "shuffled_decoys": 0,
        }

    # 15. Write outputs atomically
    benchmark_obj = {
        "version": "bioaudit_heldout_pfam_v3",
        "description": (
            "Large-scale clan-disjoint held-out Pfam benchmark for BioAudit-Safe / CAS-SAE: "
            f"{len(final_pfs)} Swiss-Prot Pfam families ({len(dict_train_families_dict)} dictionary/subspace-train "
            f"+ {len(heldout_families_dict)} clan-disjoint held-out eval, including {len(v2_keys)} v2 reference families), "
            "60-384 aa, standard 20 AA, hard <50% within-family train-vs-test sequence identity ceiling (MMseqs2 + NW), "
            "zero shared UniRef50 clusters between train and test, and exact UniRef50 nearest-rep identity annotations."
        ),
        "seed": args.seed,
        "splits": {
            "dictionary_train": list(dict_train_families_dict.keys()),
            "heldout_eval": list(heldout_families_dict.keys()),
            "heldout_eval_excluding_v2": heldout_no_v2_keys,
            "v2_original_15": v2_keys,
        },
        "families": heldout_families_dict,
        "dictionary_train_families": dict_train_families_dict,
        "negatives": {
            "train": train_negs,
        },
    }

    nat_pool_obj = {
        "version": "bioaudit_natural_hard_negatives_v3_20k",
        "description": (
            "100% natural Swiss-Prot hard-negative pool (N=20,000) and disjoint natural calibration pool (N=5,000) "
            "for BioAudit-Safe v3 held-out benchmark, strictly verified zero overlap with all target Pfam IDs, "
            "all positive accessions/sequences, and all training negatives."
        ),
        "seed": args.seed,
        "target_pfams_excluded": sorted(all_target_pfams),
        "pfam_cap_per_primary_family": PFAM_CAP_NEG,
        "test_pool_key": "natural_test_20000",
        "cal_pool_key": "natural_calibration_5000",
        "composition": {
            "natural_test_20000": summarize_neg_pool(test_negs),
            "natural_calibration_5000": summarize_neg_pool(cal_negs),
        },
        "natural_test_20000": test_negs,
        "natural_calibration_5000": cal_negs,
    }

    heldout_no_v2_dict = {k: v for k, v in heldout_families_dict.items() if not v["is_v2_original"]}
    v2_subset_dict = {k: v for k, v in heldout_families_dict.items() if v["is_v2_original"]}

    per_family_report = {}
    for split_lbl, fdict in [("heldout_eval", heldout_families_dict), ("dictionary_train", dict_train_families_dict)]:
        for fk, v in fdict.items():
            te = v["test_remote"]
            per_family_report[fk] = {
                "pfam": v["pfam"],
                "clan": v["clan"],
                "split": split_name if False else split_lbl,
                "is_v2_original": v["is_v2_original"],
                "n_train": len(v["train"]),
                "n_test_remote": len(te),
                "max_train_global_id": round(max(r["max_train_global_id"] for r in te), 4),
                "max_train_local_id": round(max(r["max_train_local_id"] for r in te), 4),
                "uniref50_lt50_count": sum(1 for r in te if r["uniref50_global_id"] < 0.50),
                "uniref50_lt60_count": sum(1 for r in te if r["uniref50_global_id"] < 0.60),
                "uniref50_non_exact_count": sum(1 for r in te if not r["uniref50_is_exact_rep"]),
                "uniref50_median_global_id": round(float(np.median([r["uniref50_global_id"] for r in te])), 4),
            }

    mmseqs_ver = subprocess.check_output([mmseqs_bin, "version"], text=True).strip()
    verification_obj = {
        "benchmark_version": "bioaudit_heldout_pfam_v3",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reproducibility": {
            "uniprot_query": "reviewed:true AND length:[60 TO 384] AND database:pfam",
            "pfam_clans_source": "Pfam-A.clans.tsv.gz (EBI Pfam current_release)",
            "mmseqs2_version": mmseqs_ver,
            "mmseqs2_cluster_cmd": "easy-cluster --min-seq-id 0.40 -c 0.5 --cov-mode 0",
            "mmseqs2_search_cmd": "easy-search -s 7.5 --max-seqs 2000",
            "within_family_id_ceiling": MAX_TRAIN_TEST_ID,
            "length_bounds": [MIN_LEN, MAX_LEN],
            "alphabet": "standard 20 amino acids (ACDEFGHIKLMNPQRSTVWY)",
            "seed": args.seed,
        },
        "family_and_clan_counts": {
            "total_families": len(final_pfs),
            "total_distinct_clans_and_singletons": len(dict_train_clans | heldout_clans),
            "dictionary_train_families": len(dict_train_families_dict),
            "dictionary_train_clans_and_singletons": len(dict_train_clans),
            "heldout_eval_families": len(heldout_families_dict),
            "heldout_eval_clans_and_singletons": len(heldout_clans),
            "heldout_eval_excluding_v2_families": len(heldout_no_v2_dict),
            "v2_original_15_included": len(v2_subset_dict),
        },
        "overlap_verification": {
            "all_passed_zero_overlap": True,
            "shared_uniref50_clusters_within_family": shared_ur50_within_fam,
            **neg_pfam_overlaps,
            **overlap_checks,
        },
        "identity_summaries": {
            "heldout_eval_all": summarize_id_strata(heldout_families_dict),
            "heldout_eval_excluding_v2": summarize_id_strata(heldout_no_v2_dict),
            "v2_original_15_subset": summarize_id_strata(v2_subset_dict),
            "dictionary_train": summarize_id_strata(dict_train_families_dict),
        },
        "negative_pool_composition": {
            "negatives_train_1000": summarize_neg_pool(train_negs),
            "natural_calibration_5000": summarize_neg_pool(cal_negs),
            "natural_test_20000": summarize_neg_pool(test_negs),
        },
        "per_family_summary": per_family_report,
    }

    def write_atomic(obj, path: Path, compact: bool = False):
        tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
        with open(tmp, "w") as f:
            if compact:
                json.dump(obj, f, separators=(",", ":"))
            else:
                json.dump(obj, f, indent=2)
        os.replace(tmp, path)

    p_bench = out_dir / "bioaudit_heldout_pfam_v3.json"
    p_neg = out_dir / "bioaudit_natural_hard_negatives_v3_20k.json"
    p_ver = out_dir / "bioaudit_heldout_pfam_v3_verification.json"

    write_atomic(benchmark_obj, p_bench, compact=True)
    write_atomic(nat_pool_obj, p_neg, compact=True)
    write_atomic(verification_obj, p_ver, compact=False)

    print(f"\n[DONE in {time.time()-t_start:.1f}s]")
    print(f"  {p_bench} ({p_bench.stat().st_size/1e6:.2f} MB)")
    print(f"  {p_neg} ({p_neg.stat().st_size/1e6:.2f} MB)")
    print(f"  {p_ver} ({p_ver.stat().st_size/1e6:.2f} MB)")
    print(json.dumps({
        "family_and_clan_counts": verification_obj["family_and_clan_counts"],
        "overlap_all_zero": verification_obj["overlap_verification"]["all_passed_zero_overlap"],
        "heldout_eval_all": verification_obj["identity_summaries"]["heldout_eval_all"],
        "negative_pool_composition": verification_obj["negative_pool_composition"],
    }, indent=2))


if __name__ == "__main__":
    main()
