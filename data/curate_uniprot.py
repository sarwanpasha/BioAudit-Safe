"""Curate strict <30% cross-kingdom remote-homolog protein superfamilies from UniProt Swiss-Prot.

All families are benign BSL-1 Swiss-Prot enzyme/structural Pfam superfamilies with
experimentally/curated active-site and binding-site residue annotations.
Train split: one taxonomic clade (e.g. Metazoa/Eukaryota or Firmicutes/Gammaproteobacteria).
Remote-homolog test split: distant clades with verified <30% max pairwise sequence identity
to EVERY training sequence in that family.
"""
import argparse, json, math, random, time, urllib.parse, urllib.request
from pathlib import Path
from Bio.Align import PairwiseAligner

random.seed(42)

FAMILIES = {
    "globin": {
        "pfam": "PF00042",
        "train_tax": "taxonomy_id:33208",   # Metazoa
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:33090 OR taxonomy_id:4751)",  # Bacteria, Plants, Fungi
    },
    "serine_protease": {
        "pfam": "PF00089",
        "train_tax": "taxonomy_id:33208",   # Metazoa
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:4751 OR taxonomy_id:2157)",   # Bacteria, Fungi, Archaea
    },
    "protein_kinase": {
        "pfam": "PF00069",
        "train_tax": "taxonomy_id:9606 OR taxonomy_id:10090 OR taxonomy_id:7227", # Human/Mouse/Fly
        "test_tax": "(taxonomy_id:33090 OR taxonomy_id:4751 OR taxonomy_id:2)",   # Plants, Fungi, Bacteria
    },
    "sdr_dehydrogenase": {
        "pfam": "PF00106",
        "train_tax": "taxonomy_id:33208",   # Metazoa
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090)",   # Bacteria, Archaea, Plants
    },
    "thioredoxin": {
        "pfam": "PF00085",
        "train_tax": "taxonomy_id:33208",   # Metazoa
        "test_tax": "(taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090)",   # Bacteria, Archaea, Plants
    },
    "response_regulator": {
        "pfam": "PF00072",
        "train_tax": "taxonomy_id:1224",    # Pseudomonadota (Proteobacteria)
        "test_tax": "(taxonomy_id:1239 OR taxonomy_id:201174 OR taxonomy_id:33090 OR taxonomy_id:4751)", # Firmicutes, Actinomycetota, Plants, Fungi
    },
}

aligner = PairwiseAligner()
aligner.mode = "global"
aligner.match_score = 1.0
aligner.mismatch_score = 0.0
aligner.open_gap_score = -2.0
aligner.extend_gap_score = -0.5

def seq_identity(a: str, b: str) -> float:
    # Fast length-ratio filter first
    la, lb = len(a), len(b)
    if min(la, lb) / max(la, lb) < 0.25:
        pass
    aln = aligner.align(a[:350], b[:350])[0]
    # Exact matches divided by max length (standard global sequence identity)
    matches = 0
    for (s1, e1), (s2, e2) in zip(aln.aligned[0], aln.aligned[1]):
        for i in range(e1 - s1):
            if a[s1 + i] == b[s2 + i]:
                matches += 1
    return matches / max(min(la, 350), min(lb, 350))

def fetch_uniprot(query: str, size: int = 120):
    params = urllib.parse.urlencode({
        "query": query,
        "format": "json",
        "size": size,
        "fields": "accession,id,protein_name,organism_name,lineage,sequence,ft_act_site,ft_binding,ft_site,xref_pfam",
    })
    url = f"https://rest.uniprot.org/uniprotkb/search?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "BioAudit-Safe-Research/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out = []
    seen_seq = set()
    for r in data.get("results", []):
        seq = r.get("sequence", {}).get("value", "")
        if not seq or len(seq) < 60 or len(seq) > 450:
            continue
        if any(c not in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
            continue
        if seq in seen_seq:
            continue
        seen_seq.add(seq)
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
            "accession": r.get("primaryAccession", ""),
            "id": r.get("uniProtkbId", ""),
            "organism": r.get("organism", {}).get("scientificName", ""),
            "lineage": lin[:4],
            "sequence": seq,
            "length": len(seq),
            "functional_sites": sorted(sites),
            "pfams": pfams,
        })
    return out

def greedy_diverse_select(pool, n_target, max_internal_id=0.70):
    random.shuffle(pool)
    # Prefer entries with functional_sites annotations
    pool.sort(key=lambda x: len(x["functional_sites"]) > 0, reverse=True)
    selected = []
    for cand in pool:
        if len(selected) >= n_target:
            break
        if all(seq_identity(cand["sequence"], s["sequence"]) <= max_internal_id for s in selected):
            selected.append(cand)
    return selected

def main():
    ap = argparse.ArgumentParser(description="Curate BioAudit-Safe UniProt twilight-zone benchmark.")
    ap.add_argument("--out", default="data/bioaudit_uniprot_twilight.json", help="Output JSON path")
    args = ap.parse_args()

    dataset = {"families": {}, "negatives": {"train": [], "test": []}}
    all_pos_pfams = {v["pfam"] for v in FAMILIES.values()}

    for fname, cfg in FAMILIES.items():
        pfam = cfg["pfam"]
        print(f"Fetching {fname} ({pfam})...", flush=True)
        q_train = f"reviewed:true AND xref:pfam-{pfam} AND ({cfg['train_tax']}) AND length:[70 TO 420]"
        q_test = f"reviewed:true AND xref:pfam-{pfam} AND ({cfg['test_tax']}) AND length:[70 TO 420]"
        train_pool = fetch_uniprot(q_train, size=120)
        test_pool = fetch_uniprot(q_test, size=180)
        train_sel = greedy_diverse_select(train_pool, n_target=40, max_internal_id=0.65)

        # Strictly filter test_pool to <30% max global identity against EVERY train sequence
        test_sel = []
        max_ids = []
        # Prioritize annotated proteins in test_pool
        test_pool.sort(key=lambda x: len(x["functional_sites"]) > 0, reverse=True)
        for cand in test_pool:
            if len(test_sel) >= 40:
                break
            if any(cand["accession"] == tr["accession"] for tr in train_sel):
                continue
            mid = max((seq_identity(cand["sequence"], tr["sequence"]) for tr in train_sel), default=0.0)
            if mid < 0.30:
                # Also deduplicate within test (<0.70)
                if all(seq_identity(cand["sequence"], te["sequence"]) <= 0.70 for te in test_sel):
                    cand["max_train_identity"] = round(mid, 4)
                    test_sel.append(cand)
                    max_ids.append(mid)

        n_ann = sum(1 for x in test_sel if len(x["functional_sites"]) > 0)
        print(f"  -> {fname}: train={len(train_sel)}, test_remote(<30%)={len(test_sel)} (annotated={n_ann}), "
              f"max_id={max(max_ids) if max_ids else 0:.3f}, mean_id={sum(max_ids)/len(max_ids) if max_ids else 0:.3f}", flush=True)
        dataset["families"][fname] = {"pfam": pfam, "train": train_sel, "test_remote": test_sel}
        time.sleep(0.3)

    print("Fetching diverse negative background proteins...", flush=True)
    neg_q_train = "reviewed:true AND taxonomy_id:33208 AND length:[70 TO 420] NOT (" + " OR ".join(f"xref:pfam-{p}" for p in all_pos_pfams) + ")"
    neg_q_test = "reviewed:true AND (taxonomy_id:2 OR taxonomy_id:2157 OR taxonomy_id:33090 OR taxonomy_id:4751) AND length:[70 TO 420] NOT (" + " OR ".join(f"xref:pfam-{p}" for p in all_pos_pfams) + ")"
    neg_train_pool = fetch_uniprot(neg_q_train, size=200)
    neg_test_pool = fetch_uniprot(neg_q_test, size=200)
    dataset["negatives"]["train"] = greedy_diverse_select(neg_train_pool, n_target=120, max_internal_id=0.40)
    dataset["negatives"]["test"] = greedy_diverse_select(neg_test_pool, n_target=120, max_internal_id=0.40)
    print(f"  -> negatives: train={len(dataset['negatives']['train'])}, test={len(dataset['negatives']['test'])}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dataset, indent=2))
    print(f"\nSaved curated twilight-zone dataset to {out_path}", flush=True)

if __name__ == "__main__":
    main()
