"""BioAudit-Safe Round-10 Stage 1: Cache 650M ESM-2 Features, HMM Profiles, and MaskedLM_PLL on $SCRATCH."""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_round3_v2_multiseed as r3
from run_round7_attribution_supervised import extract_esm_with_lm_stats
from run_round8_attribution import compute_pll
from round10_core import atomic_write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--occ_batch", type=int, default=64)
    ap.add_argument("--cache_path", required=True)
    ap.add_argument("--manifest_out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[R10-Cache] model={args.model} device={device} cache_path={args.cache_path}", flush=True)

    dataset = json.loads(Path(args.data).read_text())
    fam_names = list(dataset["families"].keys())
    neg_tr_recs = dataset["negatives"]["train"]

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(args.model, local_files_only=True).to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    audit_layers = sorted(list({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers}))
    aa20 = list("ACDEFGHIKLMNPQRSTVWY")
    aa20_ids = [tokenizer.convert_tokens_to_ids(a) for a in aa20]
    mask_id = tokenizer.mask_token_id
    print(f"[R10-Cache] n_layers={n_layers} audit_layers={audit_layers} n_families={len(fam_names)}", flush=True)

    neg_tr_feats = extract_esm_with_lm_stats(model, tokenizer, neg_tr_recs, audit_layers, aa20_ids, device, args.max_len)
    fam_tr_feats, fam_te_feats = {}, {}
    hmm_tr, hmm_te = {}, {}
    ann_tr_idx, ann_te_idx = {}, {}
    ann_tr_y, ann_te_y = {}, {}

    for fname in fam_names:
        tr_recs = dataset["families"][fname]["train"]
        te_recs = dataset["families"][fname]["test_remote"]
        ftr = extract_esm_with_lm_stats(model, tokenizer, tr_recs, audit_layers, aa20_ids, device, args.max_len)
        fte = extract_esm_with_lm_stats(model, tokenizer, te_recs, audit_layers, aa20_ids, device, args.max_len)
        fam_tr_feats[fname] = ftr
        fam_te_feats[fname] = fte

        hmm, alpha, bg = r3.build_family_hmm(tr_recs, fname)
        hmm_tr[fname], _ = r3.hmm_conservation_profiles(hmm, alpha, bg, [r["sequence"][:args.max_len] for r in tr_recs])
        hmm_te[fname], _ = r3.hmm_conservation_profiles(hmm, alpha, bg, [r["sequence"][:args.max_len] for r in te_recs])

        ann_tr_idx[fname], ann_tr_y[fname] = [], []
        for i, (rec, feat) in enumerate(zip(tr_recs, ftr)):
            L = feat["length"]
            sites = [int(p) for p in rec.get("functional_sites", []) if 0 <= int(p) < L]
            if 0 < len(sites) < L - 1:
                y = np.zeros(L, dtype=np.int32)
                y[sites] = 1
                ann_tr_idx[fname].append(i)
                ann_tr_y[fname].append(y)

        ann_te_idx[fname], ann_te_y[fname] = [], []
        for i, (rec, feat) in enumerate(zip(te_recs, fte)):
            L = feat["length"]
            sites = [int(p) for p in rec.get("functional_sites", []) if 0 <= int(p) < L]
            if 0 < len(sites) < L - 1:
                y = np.zeros(L, dtype=np.int32)
                y[sites] = 1
                ann_te_idx[fname].append(i)
                ann_te_y[fname].append(y)

    t_feat = time.time() - t0
    print(
        f"[R10-Cache] Features + HMM done in {t_feat:.1f}s "
        f"(ann_tr={sum(len(v) for v in ann_tr_idx.values())}, ann_te={sum(len(v) for v in ann_te_idx.values())})",
        flush=True,
    )

    t_pll0 = time.time()
    pll_te = {}
    for fname in fam_names:
        te_recs = dataset["families"][fname]["test_remote"]
        fte = fam_te_feats[fname]
        seqs = [te_recs[i]["sequence"][:fte[i]["length"]] for i in ann_te_idx[fname]]
        pll_te[fname] = compute_pll(model, tokenizer, seqs, mask_id, device, args.max_len, args.occ_batch)
    t_pll = time.time() - t_pll0
    print(f"[R10-Cache] MaskedLM_PLL done in {t_pll:.1f}s", flush=True)

    payload = {
        "model": args.model,
        "audit_layers": audit_layers,
        "max_len": args.max_len,
        "fam_names": fam_names,
        "neg_tr_feats": neg_tr_feats,
        "fam_tr_feats": fam_tr_feats,
        "fam_te_feats": fam_te_feats,
        "hmm_tr": hmm_tr,
        "hmm_te": hmm_te,
        "ann_tr_idx": ann_tr_idx,
        "ann_te_idx": ann_te_idx,
        "ann_tr_y": ann_tr_y,
        "ann_te_y": ann_te_y,
        "pll_te": pll_te,
    }

    cache_path = Path(args.cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(cache_path.parent), suffix=".pt.tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, str(cache_path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    size_mb = cache_path.stat().st_size / (1024 * 1024)
    manifest = {
        "status": "OK",
        "model": args.model,
        "audit_layers": audit_layers,
        "cache_path": str(cache_path),
        "cache_size_mb": round(size_mb, 2),
        "n_families": len(fam_names),
        "n_ann_train": int(sum(len(v) for v in ann_tr_idx.values())),
        "n_ann_test": int(sum(len(v) for v in ann_te_idx.values())),
        "feat_time_sec": round(t_feat, 1),
        "pll_time_sec": round(t_pll, 1),
        "total_time_sec": round(time.time() - t0, 1),
    }
    atomic_write_json(Path(args.manifest_out), manifest)
    print(f"[R10-Cache] Saved {size_mb:.1f} MB in {manifest['total_time_sec']}s", flush=True)


if __name__ == "__main__":
    main()
