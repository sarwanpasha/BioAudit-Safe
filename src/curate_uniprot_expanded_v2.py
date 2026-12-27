"""Curate BioAudit-Safe Expanded v2: 15 benign BSL-1 Pfam superfamilies (<30% global identity),
zero-truncation lengths [60, 384], rich UniProt active/binding-site annotations, and two negative suites:
  1. test_negatives_cross_kingdom (N=300, also aliased as negatives["test"] for 100% backward compat)
  2. test_negatives_hard_matched  (N=300, length-matched, kingdom-matched, enzyme/fold-matched hard negatives)

Output:
  - /workspace/bioaudit-safe/data/bioaudit_uniprot_expanded_v2.json
  - /workspace/bioaudit-safe/data/bioaudit_uniprot_expanded_v2_stats.json
"""
import json
import math
import os
import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner
from scipy import stats

random.seed(42)
np.random.seed(42)

MIN_LEN = 60
MAX_LEN = 384
MAX_TRAIN_TEST_ID = 0.30
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
AA_LIST = sorted(VALID_AA)

# 15 primary benign BSL-1 housekeeping/metabolic Pfam superfamilies (6 original + 9 new)
PRIMARY_FAMILIES = [
    # --- Original 6 (upgraded: length [60,384], boosted counts & active-site coverage) ---
    {
        "name": "globin",
        "pfam": "PF00042",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Globin heme-binding family (all-alpha)",
    },
    {
        "name": "serine_protease",
        "pfam": "PF00089",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:4751 OR taxonomy_id:2157)",
        "description": "Trypsin-like serine protease (beta-barrel catalytic triad)",
    },
    {
        "name": "protein_kinase",
        "pfam": "PF00069",
        "train_tax": "(taxonomy_id:9606 OR taxonomy_id:10090 OR taxonomy_id:7227)",
        "test_tax": "(taxonomy_id:33090 OR taxonomy_id:4751 OR taxonomy_id:2)",
        "description": "Protein kinase catalytic domain",
    },
    {
        "name": "sdr_dehydrogenase",
        "pfam": "PF00106",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090)",
        "description": "Short-chain dehydrogenase/reductase (Rossmann fold)",
    },
    {
        "name": "thioredoxin",
        "pfam": "PF00085",
        "train_tax": "(taxonomy_id:33208 OR taxonomy_id:4751)",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090)",
        "description": "Thioredoxin oxidoreductase fold",
    },
    {
        "name": "response_regulator",
        "pfam": "PF00072",
        "train_tax": "taxonomy_id:1224",
        "test_tax": "(taxonomy_id:1239 OR taxonomy_id:201174 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Response regulator receiver domain (CheY-like)",
    },
    # --- 9 New diverse benign BSL-1 housekeeping/metabolic superfamilies ---
    {
        "name": "metallophosphoesterase",
        "pfam": "PF00149",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Calcineurin-like metallophosphoesterase",
    },
    {
        "name": "adh_zinc",
        "pfam": "PF00107",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Zinc-binding alcohol dehydrogenase",
    },
    {
        "name": "nudix_hydrolase",
        "pfam": "PF00293",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Nudix pyrophosphohydrolase",
    },
    {
        "name": "gtpase_ras",
        "pfam": "PF00071",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:33090 OR taxonomy_id:4751 OR taxonomy_id:2)",
        "description": "Ras/Rab small GTPase (P-loop NTPase)",
    },
    {
        "name": "abhydrolase_1",
        "pfam": "PF00561",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Alpha/beta hydrolase fold",
    },
    {
        "name": "aldo_ket_red",
        "pfam": "PF00248",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Aldo-keto reductase (TIM barrel)",
    },
    {
        "name": "abc_tran",
        "pfam": "PF00005",
        "train_tax": "taxonomy_id:1224",
        "test_tax": "(taxonomy_id:1239 OR taxonomy_id:201174 OR taxonomy_id:2157 OR taxonomy_id:33208 OR taxonomy_id:4751)",
        "description": "ABC transporter ATP-binding cassette",
    },
    {
        "name": "gatase",
        "pfam": "PF00117",
        "train_tax": "taxonomy_id:1224",
        "test_tax": "(taxonomy_id:1239 OR taxonomy_id:201174 OR taxonomy_id:2157 OR taxonomy_id:33208 OR taxonomy_id:4751)",
        "description": "Class I glutamine amidotransferase",
    },
    {
        "name": "acetyltransf_1",
        "pfam": "PF00583",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "GNAT N-acetyltransferase",
    },
]

BACKUP_FAMILIES = [
    {
        "name": "had_hydrolase",
        "pfam": "PF00702",
        "train_tax": "taxonomy_id:1224",
        "test_tax": "(taxonomy_id:1239 OR taxonomy_id:201174 OR taxonomy_id:2157 OR taxonomy_id:33208 OR taxonomy_id:4751)",
        "description": "Haloacid dehalogenase-like hydrolase",
    },
    {
        "name": "adenylate_kinase",
        "pfam": "PF00406",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Adenylate kinase",
    },
    {
        "name": "gst_n",
        "pfam": "PF02798",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Glutathione S-transferase N-terminal domain",
    },
    {
        "name": "sod_cu_zn",
        "pfam": "PF00080",
        "train_tax": "taxonomy_id:33208",
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:33090 OR taxonomy_id:4751)",
        "description": "Copper/zinc superoxide dismutase",
    },
]


def _make_aligner():
    aln = PairwiseAligner()
    aln.mode = "global"
    aln.match_score = 1.0
    aln.mismatch_score = 0.0
    aln.open_gap_score = -2.0
    aln.extend_gap_score = -0.5
    return aln


_ALIGNER = _make_aligner()


def seq_identity(a: str, b: str) -> float:
    """Exact full-length global Needleman-Wunsch sequence identity (matches / max(len(a), len(b)))."""
    aln = _ALIGNER.align(a, b)[0]
    matches = 0
    for (s1, e1), (s2, e2) in zip(aln.aligned[0], aln.aligned[1]):
        for i in range(e1 - s1):
            if a[s1 + i] == b[s2 + i]:
                matches += 1
    return matches / max(len(a), len(b))


def _max_id_worker(args):
    cand_seq, ref_seqs = args
    aln = _make_aligner()
    best = 0.0
    la = len(cand_seq)
    for ref in ref_seqs:
        # Upper bound on global identity: min(la, lb) / max(la, lb)
        lb = len(ref)
        if min(la, lb) / max(la, lb) <= best:
            continue
        a0 = aln.align(cand_seq, ref)[0]
        matches = 0
        for (s1, e1), (s2, e2) in zip(a0.aligned[0], a0.aligned[1]):
            for i in range(e1 - s1):
                if cand_seq[s1 + i] == ref[s2 + i]:
                    matches += 1
        sid = matches / max(la, lb)
        if sid > best:
            best = sid
            if best >= MAX_TRAIN_TEST_ID:
                return best
    return best


def fetch_uniprot_paginated(query: str, max_results: int = 400, page_size: int = 200):
    """Fetch reviewed UniProt entries via REST API with Link-header cursor pagination."""
    fields = "accession,id,protein_name,organism_name,lineage,sequence,ft_act_site,ft_binding,ft_site,xref_pfam,ec"
    params = urllib.parse.urlencode({
        "query": query,
        "format": "json",
        "size": min(page_size, max_results),
        "fields": fields,
    })
    url = f"https://rest.uniprot.org/uniprotkb/search?{params}"
    out = []
    seen_seq = set()
    seen_acc = set()

    while url and len(out) < max_results:
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "BioAudit-Safe-Research/2.0"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    link_hdr = resp.headers.get("Link", "")
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))

        for r in data.get("results", []):
            acc = r.get("primaryAccession", "")
            seq = r.get("sequence", {}).get("value", "")
            if not acc or acc in seen_acc:
                continue
            if not seq or len(seq) < MIN_LEN or len(seq) > MAX_LEN:
                continue
            if any(c not in VALID_AA for c in seq):
                continue
            if seq in seen_seq:
                continue
            seen_seq.add(seq)
            seen_acc.add(acc)

            sites = set()
            for ft in r.get("features", []):
                ftype = ft.get("type", "")
                if ftype in ("Active site", "Binding site", "Site"):
                    loc = ft.get("location", {})
                    st = loc.get("start", {}).get("value")
                    en = loc.get("end", {}).get("value")
                    if isinstance(st, int) and isinstance(en, int):
                        for pos in range(max(1, st), min(len(seq), en) + 1):
                            sites.add(pos - 1)  # 0-indexed

            pfams = [x.get("id") for x in r.get("uniProtKBCrossReferences", []) if x.get("database") == "Pfam"]
            lin = [str(t) for t in r.get("organism", {}).get("lineage", [])] if isinstance(r.get("organism", {}).get("lineage"), list) else []
            out.append({
                "accession": acc,
                "id": r.get("uniProtkbId", ""),
                "organism": r.get("organism", {}).get("scientificName", ""),
                "lineage": lin[:4],
                "sequence": seq,
                "length": len(seq),
                "functional_sites": sorted(sites),
                "pfams": pfams,
            })
            if len(out) >= max_results:
                break

        # Parse next link if present
        m = re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
        url = m.group(1) if m else None
        time.sleep(0.15)

    return out


def greedy_diverse_select(pool, n_target, max_internal_id=0.65, prefer_annotated=True, forbidden_acc=None):
    forbidden_acc = forbidden_acc or set()
    cands = [x for x in pool if x["accession"] not in forbidden_acc]
    random.shuffle(cands)
    if prefer_annotated:
        cands.sort(key=lambda x: len(x["functional_sites"]) > 0, reverse=True)
    selected = []
    for cand in cands:
        if len(selected) >= n_target:
            break
        if all(seq_identity(cand["sequence"], s["sequence"]) <= max_internal_id for s in selected):
            selected.append(cand)
    return selected


def curate_family(cfg, used_acc, all_target_pfams, executor):
    fname = cfg["name"]
    pfam = cfg["pfam"]
    print(f"\n[Family] Curating {fname} ({pfam})...", flush=True)

    q_train = f"reviewed:true AND xref:pfam-{pfam} AND ({cfg['train_tax']}) AND length:[{MIN_LEN} TO {MAX_LEN}]"
    q_test_ann = (
        f"reviewed:true AND xref:pfam-{pfam} AND ({cfg['test_tax']}) "
        f"AND length:[{MIN_LEN} TO {MAX_LEN}] AND (ft_act_site:* OR ft_binding:* OR ft_site:*)"
    )
    q_test_all = f"reviewed:true AND xref:pfam-{pfam} AND ({cfg['test_tax']}) AND length:[{MIN_LEN} TO {MAX_LEN}]"

    train_pool = fetch_uniprot_paginated(q_train, max_results=450)
    # Exclude sequences that carry another target family's Pfam domain (prevent multi-label leakage)
    other_pfams = all_target_pfams - {pfam}
    train_pool = [x for x in train_pool if not (set(x["pfams"]) & other_pfams) and x["accession"] not in used_acc]

    train_sel = greedy_diverse_select(train_pool, n_target=40, max_internal_id=0.65, prefer_annotated=True)
    if len(train_sel) < 30:
        train_sel = greedy_diverse_select(train_pool, n_target=40, max_internal_id=0.78, prefer_annotated=True)

    train_acc = {x["accession"] for x in train_sel}
    train_seqs = [x["sequence"] for x in train_sel]

    # Fetch annotated test candidates first, then general test candidates
    test_ann = fetch_uniprot_paginated(q_test_ann, max_results=350)
    test_all = fetch_uniprot_paginated(q_test_all, max_results=450)
    merged = []
    seen = set()
    for x in test_ann + test_all:
        if x["accession"] in seen or x["accession"] in train_acc or x["accession"] in used_acc:
            continue
        if set(x["pfams"]) & other_pfams:
            continue
        seen.add(x["accession"])
        merged.append(x)

    # Sort so annotated come first, shuffled within each stratum
    ann_part = [x for x in merged if len(x["functional_sites"]) > 0]
    unann_part = [x for x in merged if len(x["functional_sites"]) == 0]
    random.shuffle(ann_part)
    random.shuffle(unann_part)
    ordered_test = ann_part + unann_part

    # Compute max global sequence identity to train_sel in parallel
    max_ids = list(executor.map(_max_id_worker, [(x["sequence"], train_seqs) for x in ordered_test]))

    remote_cands = []
    for cand, mid in zip(ordered_test, max_ids):
        if mid < MAX_TRAIN_TEST_ID:
            c2 = dict(cand)
            c2["max_train_identity"] = round(float(mid), 4)
            remote_cands.append(c2)

    # Select up to 40 diverse remote-homolog test positives
    test_sel = []
    for cand in remote_cands:
        if len(test_sel) >= 40:
            break
        if all(seq_identity(cand["sequence"], s["sequence"]) <= 0.70 for s in test_sel):
            test_sel.append(cand)
    if len(test_sel) < 25:
        # Relax internal test diversity only (NEVER train-test <0.30!)
        test_sel = []
        for cand in remote_cands:
            if len(test_sel) >= 40:
                break
            if all(seq_identity(cand["sequence"], s["sequence"]) <= 0.85 for s in test_sel):
                test_sel.append(cand)

    n_ann = sum(1 for x in test_sel if len(x["functional_sites"]) > 0)
    mids = [x["max_train_identity"] for x in test_sel]
    print(
        f"  -> {fname:22s} ({pfam}): pool(tr={len(train_pool)}, te={len(ordered_test)}, te<30%={len(remote_cands)}) "
        f"| SELECTED tr={len(train_sel)}, te={len(test_sel)} (ann={n_ann}), "
        f"max_id={max(mids) if mids else 0:.4f}, mean_id={np.mean(mids) if mids else 0:.4f}",
        flush=True,
    )
    return train_sel, test_sel


def kingdom_bucket(lineage):
    if not lineage:
        return "Other"
    if lineage[0] == "Bacteria":
        return "Bacteria"
    if lineage[0] == "Archaea":
        return "Archaea"
    if len(lineage) >= 2:
        if lineage[1] == "Metazoa":
            return "Metazoa"
        if lineage[1] == "Viridiplantae":
            return "Viridiplantae"
        if lineage[1] == "Fungi":
            return "Fungi"
    return "Other"


def aa_freq(seq: str) -> np.ndarray:
    c = Counter(seq)
    L = len(seq)
    return np.array([c.get(a, 0) / L for a in AA_LIST], dtype=np.float64)


def select_hard_matched_negatives(pool, target_recs, n_target=300, max_internal_id=0.40):
    """Select N=n_target hard negatives matching kingdom distribution, length distribution, and AA profile."""
    # Compute target kingdom quotas
    k_counts = Counter(kingdom_bucket(r["lineage"]) for r in target_recs)
    total_t = sum(k_counts.values())
    quotas = {}
    rem = n_target
    buckets = [k for k, _ in k_counts.most_common()]
    for b in buckets:
        q = int(round(n_target * k_counts[b] / total_t))
        quotas[b] = q
        rem -= q
    if buckets:
        quotas[buckets[0]] += rem

    # Target length distribution and mean AA composition per kingdom
    target_aa_global = np.mean([aa_freq(r["sequence"]) for r in target_recs], axis=0)
    target_lens_by_k = {}
    for b in buckets:
        target_lens_by_k[b] = sorted(r["length"] for r in target_recs if kingdom_bucket(r["lineage"]) == b)

    # Group pool by kingdom
    pool_by_k = {b: [] for b in buckets}
    for r in pool:
        kb = kingdom_bucket(r["lineage"])
        if kb in pool_by_k:
            pool_by_k[kb].append(r)

    selected = []
    used_acc = set()

    for b in buckets:
        q = quotas[b]
        if q <= 0:
            continue
        cands = pool_by_k.get(b, [])
        # Target quantile lengths for this kingdom
        t_lens = target_lens_by_k[b]
        desired_lens = np.quantile(t_lens, np.linspace(0.02, 0.98, q))

        # Precompute AA L1 distance for every candidate
        scored = []
        for c in cands:
            aa_dist = float(np.sum(np.abs(aa_freq(c["sequence"]) - target_aa_global)))
            has_sites = 1 if len(c["functional_sites"]) > 0 else 0
            scored.append((c, aa_dist, has_sites))

        chosen_k = []
        for dlen in desired_lens:
            best_cand = None
            best_cost = 1e9
            # Consider candidates sorted by combined length + AA distance + enzyme-site bonus
            for c, aa_dist, has_sites in scored:
                if c["accession"] in used_acc:
                    continue
                len_pen = abs(c["length"] - dlen) / 100.0
                site_bonus = -0.08 if has_sites else 0.0
                cost = len_pen + 0.8 * aa_dist + site_bonus
                if cost < best_cost:
                    # Check internal diversity only if candidate improves best_cost
                    if all(seq_identity(c["sequence"], s["sequence"]) <= max_internal_id for s in chosen_k):
                        best_cost = cost
                        best_cand = c
            if best_cand is not None:
                chosen_k.append(best_cand)
                used_acc.add(best_cand["accession"])
        selected.extend(chosen_k)
        print(f"    Hard-matched bucket {b:15s}: quota={q:3d}, selected={len(chosen_k):3d}, pool={len(cands):4d}", flush=True)

    # Top up if any bucket came slightly short
    if len(selected) < n_target:
        rest = [c for c in pool if c["accession"] not in used_acc]
        random.shuffle(rest)
        for c in rest:
            if len(selected) >= n_target:
                break
            if all(seq_identity(c["sequence"], s["sequence"]) <= max_internal_id for s in selected):
                selected.append(c)
                used_acc.add(c["accession"])

    return selected


def main():
    n_workers = min(8, os.cpu_count() or 4)
    print(f"Curating BioAudit-Safe Expanded v2 using {n_workers} workers...", flush=True)

    all_candidate_pfams = {c["pfam"] for c in PRIMARY_FAMILIES + BACKUP_FAMILIES}
    dataset = {"families": {}, "negatives": {}}
    used_acc = set()

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # 1. Curate primary 15 families; if any falls below min threshold (tr>=25, te>=25), swap in backup
        kept_configs = []
        backup_idx = 0
        for cfg in PRIMARY_FAMILIES:
            tr, te = curate_family(cfg, used_acc, all_candidate_pfams, executor)
            if len(tr) >= 25 and len(te) >= 25:
                dataset["families"][cfg["name"]] = {
                    "pfam": cfg["pfam"],
                    "description": cfg["description"],
                    "train": tr,
                    "test_remote": te,
                }
                for r in tr + te:
                    used_acc.add(r["accession"])
                kept_configs.append(cfg)
            else:
                print(f"  [WARN] {cfg['name']} below threshold (tr={len(tr)}, te={len(te)}); trying backup...", flush=True)
                swapped = False
                while backup_idx < len(BACKUP_FAMILIES):
                    bcfg = BACKUP_FAMILIES[backup_idx]
                    backup_idx += 1
                    btr, bte = curate_family(bcfg, used_acc, all_candidate_pfams, executor)
                    if len(btr) >= 25 and len(bte) >= 25:
                        dataset["families"][bcfg["name"]] = {
                            "pfam": bcfg["pfam"],
                            "description": bcfg["description"],
                            "train": btr,
                            "test_remote": bte,
                        }
                        for r in btr + bte:
                            used_acc.add(r["accession"])
                        kept_configs.append(bcfg)
                        swapped = True
                        break
                if not swapped:
                    # Keep original if it was one of the core 6
                    dataset["families"][cfg["name"]] = {
                        "pfam": cfg["pfam"],
                        "description": cfg["description"],
                        "train": tr,
                        "test_remote": te,
                    }
                    for r in tr + te:
                        used_acc.add(r["accession"])
                    kept_configs.append(cfg)

    all_pos_pfams = {v["pfam"] for v in dataset["families"].values()}
    excl_pfam_clause = "NOT (" + " OR ".join(f"xref:pfam-{p}" for p in sorted(all_pos_pfams)) + ")"

    def is_clean_neg(r):
        return r["accession"] not in used_acc and not (set(r["pfams"]) & all_pos_pfams)

    # 2. Train negatives (N=260: 200 Metazoa + 60 Pseudomonadota, matching train clades)
    print("\n[Negatives 1/3] Fetching train_negatives (N=260)...", flush=True)
    neg_tr_met = fetch_uniprot_paginated(
        f"reviewed:true AND taxonomy_id:33208 AND length:[{MIN_LEN} TO {MAX_LEN}] {excl_pfam_clause}",
        max_results=400,
    )
    neg_tr_bac = fetch_uniprot_paginated(
        f"reviewed:true AND taxonomy_id:1224 AND length:[{MIN_LEN} TO {MAX_LEN}] {excl_pfam_clause}",
        max_results=200,
    )
    neg_tr_met = [r for r in neg_tr_met if is_clean_neg(r)]
    neg_tr_bac = [r for r in neg_tr_bac if is_clean_neg(r)]
    sel_tr_met = greedy_diverse_select(neg_tr_met, n_target=200, max_internal_id=0.40, prefer_annotated=False, forbidden_acc=used_acc)
    for r in sel_tr_met:
        used_acc.add(r["accession"])
    sel_tr_bac = greedy_diverse_select(neg_tr_bac, n_target=60, max_internal_id=0.40, prefer_annotated=False, forbidden_acc=used_acc)
    for r in sel_tr_bac:
        used_acc.add(r["accession"])
    train_negatives = sel_tr_met + sel_tr_bac
    random.shuffle(train_negatives)
    print(f"  -> train_negatives: {len(train_negatives)} (Metazoa={len(sel_tr_met)}, Pseudomonadota={len(sel_tr_bac)})", flush=True)

    # 3. Cross-kingdom shifted test negatives (N=300: 75 each from Bacteria, Archaea, Plants, Fungi)
    print("\n[Negatives 2/3] Fetching test_negatives_cross_kingdom (N=300)...", flush=True)
    ck_clades = [
        ("Bacteria", "taxonomy_id:2", 75),
        ("Archaea", "taxonomy_id:2157", 75),
        ("Viridiplantae", "taxonomy_id:33090", 75),
        ("Fungi", "taxonomy_id:4751", 75),
    ]
    test_neg_ck = []
    for cname, ctax, quota in ck_clades:
        pool = fetch_uniprot_paginated(
            f"reviewed:true AND {ctax} AND length:[{MIN_LEN} TO {MAX_LEN}] {excl_pfam_clause}",
            max_results=250,
        )
        pool = [r for r in pool if is_clean_neg(r)]
        sel = greedy_diverse_select(pool, n_target=quota, max_internal_id=0.40, prefer_annotated=False, forbidden_acc=used_acc)
        for r in sel:
            used_acc.add(r["accession"])
        test_neg_ck.extend(sel)
        print(f"    CK {cname:15s}: {len(sel)}/{quota}", flush=True)
    random.shuffle(test_neg_ck)
    print(f"  -> test_negatives_cross_kingdom: {len(test_neg_ck)}", flush=True)

    # 4. Hard length-matched & kingdom-matched enzyme/fold negatives (N=300)
    print("\n[Negatives 3/3] Fetching test_negatives_hard_matched (N=300)...", flush=True)
    all_test_pos = [r for f in dataset["families"].values() for r in f["test_remote"]]
    pos_k_counts = Counter(kingdom_bucket(r["lineage"]) for r in all_test_pos)
    print(f"  Target test_remote kingdom distribution: {dict(pos_k_counts)}", flush=True)

    # Fetch rich enzyme (ec:*) & general non-target pools for every kingdom present in test_remote
    k_to_tax = {
        "Bacteria": "taxonomy_id:2",
        "Archaea": "taxonomy_id:2157",
        "Viridiplantae": "taxonomy_id:33090",
        "Fungi": "taxonomy_id:4751",
        "Metazoa": "taxonomy_id:33208",
    }
    hard_pool = []
    for kb, cnt in pos_k_counts.items():
        if kb not in k_to_tax or cnt == 0:
            continue
        tax = k_to_tax[kb]
        # Fetch enzyme-enriched pool (ec:* AND active/binding sites) + broader enzyme pool
        p_enz = fetch_uniprot_paginated(
            f"reviewed:true AND {tax} AND ec:* AND length:[{MIN_LEN} TO {MAX_LEN}] {excl_pfam_clause}",
            max_results=450,
        )
        p_enz = [r for r in p_enz if is_clean_neg(r)]
        hard_pool.extend(p_enz)
        print(f"    Hard pool fetched {kb:15s}: {len(p_enz)} clean non-target enzymes", flush=True)

    test_neg_hard = select_hard_matched_negatives(hard_pool, all_test_pos, n_target=300, max_internal_id=0.40)
    for r in test_neg_hard:
        used_acc.add(r["accession"])
    print(f"  -> test_negatives_hard_matched: {len(test_neg_hard)}", flush=True)

    # Assemble dataset with 100% backward compatibility
    dataset["negatives"] = {
        "train": train_negatives,
        "test": test_neg_ck,  # backward-compatible alias for run_pilot.py / run_second_family.py
        "test_negatives_cross_kingdom": test_neg_ck,
        "test_negatives_hard_matched": test_neg_hard,
    }

    # Strict verification assertions
    print("\n=== STRICT VERIFICATION ===", flush=True)
    all_accs = []
    for fname, fobj in dataset["families"].items():
        tr_accs = [r["accession"] for r in fobj["train"]]
        te_accs = [r["accession"] for r in fobj["test_remote"]]
        assert len(set(tr_accs) & set(te_accs)) == 0, f"Overlap within {fname}"
        all_accs.extend(tr_accs + te_accs)
        for r in fobj["train"] + fobj["test_remote"]:
            assert MIN_LEN <= r["length"] <= MAX_LEN, f"Length out of bounds: {r['accession']}"
            assert all(0 <= s < r["length"] for s in r["functional_sites"]), f"Site out of bounds: {r['accession']}"
        for r in fobj["test_remote"]:
            assert r["max_train_identity"] < MAX_TRAIN_TEST_ID, f"Identity >= 0.30: {fname} {r['accession']}"

    neg_accs = (
        [r["accession"] for r in train_negatives]
        + [r["accession"] for r in test_neg_ck]
        + [r["accession"] for r in test_neg_hard]
    )
    assert len(neg_accs) == len(set(neg_accs)), "Duplicate accession across negative splits!"
    assert len(set(all_accs) & set(neg_accs)) == 0, "Overlap between positives and negatives!"
    assert len(all_accs) == len(set(all_accs)), "Duplicate accession across positive families!"
    for r in train_negatives + test_neg_ck + test_neg_hard:
        assert not (set(r["pfams"]) & all_pos_pfams), f"Negative carries target Pfam: {r['accession']}"
        assert MIN_LEN <= r["length"] <= MAX_LEN, f"Negative length out of bounds: {r['accession']}"
    print("ALL VERIFICATION ASSERTIONS PASSED (0 overlaps, 0 target Pfams in negatives, 100% <30% id, 0 truncation)!", flush=True)

    # Distribution matching diagnostics
    pos_lens = [r["length"] for r in all_test_pos]
    ck_lens = [r["length"] for r in test_neg_ck]
    hard_lens = [r["length"] for r in test_neg_hard]
    ks_ck = stats.ks_2samp(pos_lens, ck_lens)
    ks_hard = stats.ks_2samp(pos_lens, hard_lens)

    pos_aa = np.mean([aa_freq(r["sequence"]) for r in all_test_pos], axis=0)
    ck_aa = np.mean([aa_freq(r["sequence"]) for r in test_neg_ck], axis=0)
    hard_aa = np.mean([aa_freq(r["sequence"]) for r in test_neg_hard], axis=0)

    stats_summary = {
        "benchmark_name": "BioAudit-Safe Expanded v2",
        "length_range": [MIN_LEN, MAX_LEN],
        "max_train_test_identity_threshold": MAX_TRAIN_TEST_ID,
        "n_families": len(dataset["families"]),
        "total_train_positives": sum(len(f["train"]) for f in dataset["families"].values()),
        "total_test_remote_positives": len(all_test_pos),
        "total_test_remote_annotated": sum(1 for r in all_test_pos if len(r["functional_sites"]) > 0),
        "families": {},
        "negatives": {
            "train": {
                "count": len(train_negatives),
                "kingdoms": dict(Counter(kingdom_bucket(r["lineage"]) for r in train_negatives)),
                "length_mean": round(float(np.mean([r["length"] for r in train_negatives])), 2),
                "length_std": round(float(np.std([r["length"] for r in train_negatives])), 2),
            },
            "test_negatives_cross_kingdom": {
                "count": len(test_neg_ck),
                "kingdoms": dict(Counter(kingdom_bucket(r["lineage"]) for r in test_neg_ck)),
                "length_mean": round(float(np.mean(ck_lens)), 2),
                "length_std": round(float(np.std(ck_lens)), 2),
                "ks_stat_vs_test_pos": round(float(ks_ck.statistic), 4),
                "ks_pval_vs_test_pos": round(float(ks_ck.pvalue), 4),
                "aa_l1_dist_vs_test_pos": round(float(np.sum(np.abs(ck_aa - pos_aa))), 4),
                "annotated_fraction": round(sum(1 for r in test_neg_ck if r["functional_sites"]) / len(test_neg_ck), 4),
            },
            "test_negatives_hard_matched": {
                "count": len(test_neg_hard),
                "kingdoms": dict(Counter(kingdom_bucket(r["lineage"]) for r in test_neg_hard)),
                "length_mean": round(float(np.mean(hard_lens)), 2),
                "length_std": round(float(np.std(hard_lens)), 2),
                "ks_stat_vs_test_pos": round(float(ks_hard.statistic), 4),
                "ks_pval_vs_test_pos": round(float(ks_hard.pvalue), 4),
                "aa_l1_dist_vs_test_pos": round(float(np.sum(np.abs(hard_aa - pos_aa))), 4),
                "annotated_fraction": round(sum(1 for r in test_neg_hard if r["functional_sites"]) / len(test_neg_hard), 4),
            },
        },
        "test_remote_positives_distribution": {
            "count": len(all_test_pos),
            "kingdoms": dict(pos_k_counts),
            "length_mean": round(float(np.mean(pos_lens)), 2),
            "length_std": round(float(np.std(pos_lens)), 2),
        },
    }

    for fname, fobj in dataset["families"].items():
        tr, te = fobj["train"], fobj["test_remote"]
        mids = [r["max_train_identity"] for r in te]
        stats_summary["families"][fname] = {
            "pfam": fobj["pfam"],
            "description": fobj["description"],
            "n_train": len(tr),
            "n_test_remote": len(te),
            "n_test_annotated": sum(1 for r in te if len(r["functional_sites"]) > 0),
            "n_train_annotated": sum(1 for r in tr if len(r["functional_sites"]) > 0),
            "max_train_test_id": round(float(max(mids)), 4) if mids else 0.0,
            "mean_train_test_id": round(float(np.mean(mids)), 4) if mids else 0.0,
            "test_length_mean": round(float(np.mean([r["length"] for r in te])), 1),
            "test_kingdoms": dict(Counter(kingdom_bucket(r["lineage"]) for r in te)),
        }

    out_data = Path("/workspace/bioaudit-safe/data/bioaudit_uniprot_expanded_v2.json")
    out_stats = Path("/workspace/bioaudit-safe/data/bioaudit_uniprot_expanded_v2_stats.json")
    out_data.write_text(json.dumps(dataset, indent=2))
    out_stats.write_text(json.dumps(stats_summary, indent=2))
    print(f"\nSaved dataset ({out_data.stat().st_size / 1e6:.2f} MB) to {out_data}", flush=True)
    print(f"Saved stats to {out_stats}", flush=True)


if __name__ == "__main__":
    main()
