#!/usr/bin/env python
"""Round-4 extended homology baselines: structural homology (Foldseek on AlphaFold DB models).

Companion to src/run_round4_homology_baselines.py (sequence-homology baselines: pyhmmer profile HMM,
MMseqs2, jackhmmer, PSI-BLAST, HHsearch, HHalign). This script adds the structure-based baseline

  Foldseek_best_train   foldseek easy-search (3Di+AA structural alignment), query = AlphaFold DB model of
                        each test sequence, target DB = AlphaFold DB models of the family's TRAIN positives;
                        score = maximum Foldseek bit score over hits to the train positives.

It runs the sequence-homology script first (unless --skip_sequence_run points at its JSON), then adds the
Foldseek scores and recomputes, with exactly the same metric and protein-clustered bootstrap code
(imported from run_round4_homology_baselines), per-family and macro AUROC, AUPRC, Sens@1%FPR, Sens@5%FPR
with 95% CIs and paired bootstrap differences vs the pyhmmer profile-HMM anchor, for both the standard
(cross-kingdom negatives) and hard-matched negative splits.

Structures: AlphaFold DB monomer models (latest version reported by the AlphaFold DB API) keyed by UniProt
accession. Sequences without an available model are recorded and receive the no-hit floor; coverage is
reported per family and split. If Foldseek or the structures are unavailable, the structural baseline is
recorded as unavailable and the sequence-homology results are still written (no numbers are invented).
"""
import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_round4_homology_baselines as base  # noqa: E402

EXP1_METRICS = base.EXP1_METRICS
PAIRED_METRICS = base.PAIRED_METRICS
UA = {"User-Agent": "bioaudit-research/1.0"}


def http_get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_structures(accs, sdir, workers=8):
    sdir = Path(sdir)
    sdir.mkdir(parents=True, exist_ok=True)
    status_path = sdir / "fetch_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}

    def one(acc):
        pdb = sdir / f"{acc}.pdb"
        if pdb.exists() and pdb.stat().st_size > 0:
            prev = status.get(acc, {})
            return acc, {"status": "ok", "model": prev.get("model")}
        try:
            meta = json.loads(http_get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}"))
        except Exception as e:
            return acc, {"status": "no_model", "error": str(e)[:120]}
        if not meta:
            return acc, {"status": "no_model", "error": "empty API response"}
        ent = sorted(meta, key=lambda m: (m.get("modelEntityId", "") != f"AF-{acc}-F1", m.get("modelEntityId", "")))[0]
        url = ent.get("pdbUrl")
        if not url:
            return acc, {"status": "no_pdb", "model": ent.get("modelEntityId")}
        err = None
        for _ in range(3):
            try:
                pdb.write_bytes(http_get(url, timeout=120))
                return acc, {"status": "ok", "model": ent.get("modelEntityId")}
            except Exception as e:
                err = str(e)[:120]
                time.sleep(2)
        return acc, {"status": "download_failed", "error": err}

    with ThreadPoolExecutor(workers) as ex:
        for acc, st in ex.map(one, sorted(accs)):
            status[acc] = st
    status_path.write_text(json.dumps(status, indent=1))
    return status


def foldseek_scores(foldseek, train_acc, eval_acc, sdir, workdir, threads):
    """Return dict eval_index -> best bit score, and number of eval structures missing."""
    sdir = Path(sdir)
    wd = Path(tempfile.mkdtemp(prefix="fs_", dir=workdir))
    tdir, qdir = wd / "targets", wd / "queries"
    tdir.mkdir()
    qdir.mkdir()
    n_t = 0
    for a in train_acc:
        p = sdir / f"{a}.pdb"
        if p.exists() and p.stat().st_size > 0:
            shutil.copy(p, tdir / f"{a}.pdb")
            n_t += 1
    qmap = {}
    for i, a in enumerate(eval_acc):
        p = sdir / f"{a}.pdb"
        if p.exists() and p.stat().st_size > 0:
            shutil.copy(p, qdir / f"q{i}.pdb")
            qmap[i] = a
    best = {}
    if n_t and qmap:
        out = wd / "res.tsv"
        cmd = [foldseek, "easy-search", str(qdir), str(tdir), str(out), str(wd / "tmp"),
               "-e", "10000", "--max-seqs", "2000", "--threads", str(threads),
               "--format-output", "query,target,bits,evalue", "-v", "1"]
        base.run(cmd)
        if out.exists():
            for line in out.read_text().splitlines():
                if not line.strip():
                    continue
                q, t, bits = line.split("\t")[:3]
                qi = int(q[1:])
                best[qi] = max(best.get(qi, -np.inf), float(bits))
    shutil.rmtree(wd, ignore_errors=True)
    return best, len(eval_acc) - len(qmap), n_t


def ci(arr):
    return base.ci(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--reference", default="results/vista_round3_v2_multiseed_650M.json")
    ap.add_argument("--seq_json", default="", help="existing output of run_round4_homology_baselines.py")
    ap.add_argument("--skip_sequence_run", action="store_true")
    ap.add_argument("--bin_dir", default=os.path.expandvars("$WORK/bin"))
    ap.add_argument("--workdir", default="")
    ap.add_argument("--structure_dir", default="")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", "8")))
    ap.add_argument("--tools", default="pyhmmer,mmseqs,jackhmmer,psiblast,hhsearch,hhalign")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--boot_seed", type=int, default=42)
    ap.add_argument("--max_families", type=int, default=0)
    ap.add_argument("--no_download", action="store_true", help="use only structures already in --structure_dir")
    ap.add_argument("--out", default="results/vista_round4_homology_baselines_650M.json")
    args = ap.parse_args()
    t0 = time.time()

    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="r4_homology_"))
    workdir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seq_json = Path(args.seq_json) if args.seq_json else out_path.with_suffix(".sequence_only.json")

    if not args.skip_sequence_run:
        cmd = [sys.executable, "-u", str(Path(__file__).resolve().parent / "run_round4_homology_baselines.py"),
               "--data", args.data, "--reference", args.reference, "--bin_dir", args.bin_dir,
               "--workdir", str(workdir / "seq"), "--threads", str(args.threads), "--tools", args.tools,
               "--n_boot", str(args.n_boot), "--boot_seed", str(args.boot_seed),
               "--max_families", str(args.max_families), "--out", str(seq_json)]
        print("[R4-Homology+FS] running sequence-homology baselines:", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise SystemExit(f"sequence-homology script failed with exit code {rc}")
    report = json.loads(seq_json.read_text())

    dataset = json.loads(Path(args.data).read_text())
    fam_names = list(report["families"])
    neg = dataset["negatives"]
    neg_std = neg.get("test") or neg["test_negatives_cross_kingdom"]
    neg_hard = (dataset.get("test_negatives_hard_matched") or neg.get("test_negatives_hard_matched")
                or neg.get("test_hard_matched") or neg.get("hard_matched_test"))
    split_neg = {"standard": neg_std}
    if neg_hard:
        split_neg["hard_matched"] = neg_hard
    eval_splits = list(report["eval_splits"])

    foldseek = base.which("foldseek", [args.bin_dir, os.path.expanduser("~/bin")])
    fs_status = {"available": bool(foldseek), "path": foldseek}
    sdir = Path(args.structure_dir or (workdir / "afdb"))

    all_acc = set()
    for f in fam_names:
        fd = dataset["families"][f]
        all_acc |= {r["accession"] for r in fd["train"]} | {r["accession"] for r in fd["test_remote"]}
    for sp in eval_splits:
        all_acc |= {r["accession"] for r in split_neg[sp]}

    if foldseek and not args.no_download:
        try:
            fetch_structures(all_acc, sdir)
        except Exception as e:
            fs_status["download_error"] = str(e)[:200]
    st = json.loads((sdir / "fetch_status.json").read_text()) if (sdir / "fetch_status.json").exists() else {}
    have = {a for a in all_acc if (sdir / f"{a}.pdb").exists() and (sdir / f"{a}.pdb").stat().st_size > 0}
    fs_status["n_accessions"] = len(all_acc)
    fs_status["n_structures"] = len(have)
    fs_status["missing_accessions"] = sorted(all_acc - have)
    fs_status["fetch_status_counts"] = dict(collections.Counter(v.get("status") for a, v in st.items() if a in all_acc))
    if foldseek:
        fs_status["version"] = "Foldseek " + base.version_of([foldseek, "version"])
    run_fs = bool(foldseek) and len(have) > 0
    if not run_fs:
        fs_status["note"] = "Foldseek baseline not run: " + ("binary unavailable" if not foldseek else "no structures available")
    print(f"[R4-Homology+FS] foldseek={foldseek}; structures {len(have)}/{len(all_acc)}", flush=True)

    # rebuild labels exactly as the sequence script does
    labels = {sp: {} for sp in eval_splits}
    fs_scores = {sp: {} for sp in eval_splits}
    fs_diag = {}
    tfs = time.time()
    if run_fs:
        for f in fam_names:
            fd = dataset["families"][f]
            train_acc = [r["accession"] for r in fd["train"]]
            pos_acc = [r["accession"] for r in fd["test_remote"]]
            eval_acc = list(pos_acc)
            offsets = {}
            for sp in eval_splits:
                s0 = len(eval_acc)
                eval_acc += [r["accession"] for r in split_neg[sp]]
                offsets[sp] = (s0, len(eval_acc))
            best, n_missing_struct, n_t = foldseek_scores(foldseek, train_acc, eval_acc, sdir, workdir, args.threads)
            arr, n_nohit = base.dict_to_array(best, len(eval_acc))
            fs_diag[f] = {"n_eval": len(eval_acc), "n_no_hit_or_no_structure": n_nohit,
                          "n_eval_without_structure": n_missing_struct,
                          "n_train": len(train_acc),
                          "n_train_with_structure": n_t}
            for sp in eval_splits:
                s0, s1 = offsets[sp]
                fs_scores[sp][f] = np.concatenate([arr[: len(pos_acc)], arr[s0:s1]])
            y = np.array([1] * len(pos_acc) + [0] * len(split_neg[eval_splits[-1]]), dtype=np.int32)
            s_last = fs_scores[eval_splits[-1]][f]
            r = base.weighted_curve_metrics(base._prep(y, s_last), np.ones(len(y)))
            print(f"[R4-Homology+FS] {f}: Foldseek_best_train[{eval_splits[-1]}] AUROC={r['auroc']:.4f} "
                  f"(no-hit {n_nohit}/{len(eval_acc)}, missing structures {n_missing_struct})", flush=True)
    fs_elapsed = time.time() - tfs

    # ---------------- bootstrap identical to the sequence script ----------------
    B = args.n_boot
    results = {}
    for si, sp in enumerate(eval_splits):
        rng = np.random.default_rng(args.boot_seed * 1000 + 17 * si + 1)
        n_neg = len(split_neg[sp])
        neg_draws = rng.integers(0, n_neg, size=(B, n_neg))
        neg_w = [base.multiplicity(neg_draws[b], n_neg) for b in range(B)]
        pos_w = {}
        for f in fam_names:
            n_pos = len(dataset["families"][f]["test_remote"])
            pd_ = rng.integers(0, n_pos, size=(B, n_pos))
            pos_w[f] = [base.multiplicity(pd_[b], n_pos) for b in range(B)]
            labels[sp][f] = np.array([1] * n_pos + [0] * n_neg, dtype=np.int32)
        scores = {}
        for f in fam_names:
            scores[f] = {m: np.asarray(v, dtype=np.float64)
                         for m, v in report["per_sequence_scores"][sp][f].items()}
            if run_fs:
                scores[f]["Foldseek_best_train"] = np.asarray(fs_scores[sp][f], dtype=np.float64)
        methods = list(scores[fam_names[0]].keys())
        per_family, draws = {}, {f: {} for f in fam_names}
        for f in fam_names:
            y = labels[sp][f]
            W = [np.concatenate([pos_w[f][b], neg_w[b]]) for b in range(B)]
            per_family[f] = {"n_train_pos": len(dataset["families"][f]["train"]),
                             "n_test_pos": int((y == 1).sum()), "n_test_neg": int((y == 0).sum()), "methods": {}}
            for m in methods:
                s = scores[f][m]
                if len(s) != len(y):
                    raise RuntimeError(f"score length mismatch {sp} {f} {m}: {len(s)} vs {len(y)}")
                prep = base._prep(y, s)
                pt = base.weighted_curve_metrics(prep, np.ones(len(y)))
                bd = {k: np.empty(B) for k in EXP1_METRICS}
                for b in range(B):
                    rr = base.weighted_curve_metrics(prep, W[b])
                    for k in EXP1_METRICS:
                        bd[k][b] = rr[k]
                draws[f][m] = bd
                per_family[f]["methods"][m] = {**{k: round(pt[k], 4) for k in EXP1_METRICS},
                                               **{f"{k}_ci95": ci(bd[k]) for k in EXP1_METRICS}}
        macro, macro_draws = {}, {}
        for m in methods:
            macro[m], macro_draws[m] = {}, {}
            for k in EXP1_METRICS:
                macro[m][k] = round(float(np.mean([per_family[f]["methods"][m][k] for f in fam_names])), 4)
                md = np.mean([draws[f][m][k] for f in fam_names], axis=0)
                macro_draws[m][k] = md
                macro[m][f"{k}_ci95"] = ci(md)

        def paired(a, b):
            out = {}
            for k in PAIRED_METRICS:
                diff = macro_draws[a][k] - macro_draws[b][k]
                pt = macro[a][k] - macro[b][k]
                lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                p_le, p_ge = float(np.mean(diff <= 0)), float(np.mean(diff >= 0))
                out[k] = {"diff": round(float(pt), 4), "diff_ci95": [round(float(lo), 4), round(float(hi), 4)],
                          "boot_se": round(float(np.nanstd(diff)), 5),
                          "p_two_sided": round(min(1.0, 2 * min(p_le, p_ge)), 4),
                          "ci_excludes_zero": bool(lo > 0 or hi < 0)}
            return out

        paired_vs_pyhmmer = {}
        if "Profile_HMM_pyhmmer" in methods:
            for m in methods:
                if m != "Profile_HMM_pyhmmer":
                    paired_vs_pyhmmer[f"{m}_minus_Profile_HMM_pyhmmer"] = paired(m, "Profile_HMM_pyhmmer")
        results[sp] = {"macro": macro, "per_family": per_family, "paired_vs_pyhmmer": paired_vs_pyhmmer}

    # sanity: sequence-method macro metrics must match the sequence script's own computation
    repro = {}
    for sp in eval_splits:
        repro[sp] = {}
        for m, v in report["results"][sp]["macro"].items():
            repro[sp][m] = {k: bool(abs(results[sp]["macro"][m][k] - v[k]) < 1e-9) for k in EXP1_METRICS}

    out = dict(report)
    out["script"] = "run_round4_homology_foldseek.py (wraps run_round4_homology_baselines.py)"
    out["sequence_script_json"] = str(seq_json)
    out["results"] = results
    out["sequence_macro_reproduced"] = repro
    out["foldseek_status"] = fs_status
    out["foldseek_diagnostics"] = fs_diag
    out.setdefault("protocols", {})
    out["protocols"]["Foldseek_best_train"] = (
        "foldseek easy-search (default 3Di+AA mode), query = AlphaFold DB monomer model (latest version) of each "
        "test sequence, targets = AlphaFold DB models of the family's TRAIN positives; -e 10000, --max-seqs 2000; "
        "score = maximum Foldseek bit score over hits to train positives; sequences with no hit or without an "
        "available model receive the no-hit floor (min observed score - 1 within family).")
    out["tools_active"] = list(report.get("tools_active", [])) + (["foldseek"] if run_fs else [])
    out["tool_status"] = dict(report.get("tool_status", {}))
    out["tool_status"]["foldseek"] = fs_status
    out.setdefault("tool_elapsed_sec", {})
    out["tool_elapsed_sec"]["foldseek"] = round(fs_elapsed, 1)
    out["per_sequence_scores"] = {
        sp: {f: {**report["per_sequence_scores"][sp][f],
                 **({"Foldseek_best_train": [round(float(x), 4) for x in fs_scores[sp][f]]} if run_fs else {})}
             for f in fam_names} for sp in eval_splits}
    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(out, indent=2))

    print("\n=== ROUND-4 HOMOLOGY BASELINES incl. Foldseek (macro over families) ===")
    for sp in eval_splits:
        for m, v in results[sp]["macro"].items():
            print(f"  [{sp}] {m:28s} AUROC={v['auroc']:.4f} {v['auroc_ci95']} AUPRC={v['auprc']:.4f} "
                  f"{v['auprc_ci95']} S@1%={v['sens_at_1pct_fpr']:.4f} {v['sens_at_1pct_fpr_ci95']}")
        for m, v in report.get("round3_reference", {}).get(sp, {}).items():
            if isinstance(v, dict) and "auroc" in v:
                print(f"  [{sp}] REF {m:24s} AUROC={v['auroc']:.4f} AUPRC={v['auprc']:.4f} S@1%={v['sens_at_1pct_fpr']:.4f}")
    print(f"\nSaved to {out_path} (elapsed {out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
