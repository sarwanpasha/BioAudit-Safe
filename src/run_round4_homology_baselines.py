#!/usr/bin/env python
"""Round-4 extended homology-search baselines for the 15-family remote-homolog detection benchmark.

Baselines (all built ONLY from each family's TRAIN positives; scored on the remote test positives
plus the test negatives, exactly the sequences scored by the pyhmmer Profile_HMM baseline in
src/run_round3_v2_multiseed.py):

  Profile_HMM_pyhmmer   recomputed with the identical Round-3 construction (sanity anchor)
  MMseqs2_iter          MMseqs2 iterative profile search, query = test sequence, target DB = train positives
  Jackhmmer_iter        HMMER jackhmmer iterative search, query = test sequence, DB = train positives
  PSIBLAST_iter         NCBI PSI-BLAST iterative search, query = test sequence, DB = train positives
  HHsearch_familyHMM    HH-suite HHsearch, query = test sequence (single sequence), DB = one HMM built
                        from the family's train-positive MSA (same 2-round hmmalign MSA as pyhmmer)
  HHblits_iter          HH-suite HHblits iterative search, query = test sequence, DB = train positives
                        (one single-sequence HMM per train positive); score = best hit

Score of a test sequence = best hit (maximum bit score; HHsearch: maximum raw score) against the
family's train-positive set. Sequences with no reported hit receive a floor below every observed hit
of that family/tool (ties among no-hit sequences).

Metrics: detection AUROC, AUPRC, Sens@1%FPR, Sens@5%FPR per family and macro-averaged over families,
with the Round-3 protein-clustered bootstrap (positives resampled within family, shared negative pool
resampled once per draw and reused across families and methods), plus paired bootstrap differences
CAS-SAE minus baseline when per-sequence CAS-SAE scores are supplied.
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
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    import pyhmmer
    HAS_PYHMMER = True
except Exception:  # pragma: no cover
    pyhmmer = None
    HAS_PYHMMER = False

EXP1_METRICS = ["auroc", "auprc", "sens_at_1pct_fpr", "sens_at_5pct_fpr"]
PAIRED_METRICS = ["auroc", "auprc", "sens_at_1pct_fpr"]
FLOOR = -1e9


# ---------------------------------------------------------------------------
# Metrics (identical to run_round3_v2_multiseed.py)
# ---------------------------------------------------------------------------
def _prep(y, s):
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    grp = np.concatenate([[0], np.cumsum(s_sorted[1:] != s_sorted[:-1])]) if len(s) else np.array([], dtype=int)
    return y, order, grp, int(grp[-1]) + 1 if len(s) else 0


def weighted_curve_metrics(prep, w):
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
    neg_below = N - cneg
    auroc = float((pos_g * neg_below).sum() + 0.5 * (pos_g * neg_g).sum()) / (P * N)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(cpos + cneg > 0, cpos / np.maximum(cpos + cneg, 1e-300), 0.0)
    auprc = float((pos_g * prec).sum() / P)
    fpr = cneg / N
    tpr = cpos / P

    def sens(target):
        ok = fpr <= target + 1e-12
        return max(float(tpr[ok].max()) if np.any(ok) else 0.0, 0.0)

    return {"auroc": auroc, "auprc": auprc, "sens_at_1pct_fpr": sens(0.01), "sens_at_5pct_fpr": sens(0.05)}


def multiplicity(idx_draw, n):
    return np.bincount(idx_draw, minlength=n).astype(np.float64)


def ci(arr):
    lo, hi = np.nanpercentile(arr, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


# ---------------------------------------------------------------------------
# Sequence helpers
# ---------------------------------------------------------------------------
def _clean(seq):
    seq = "".join(c if c in "ACDEFGHIKLMNPQRSTVWYBXZJUO" else "X" for c in seq.upper())
    return seq if seq else "X"


def write_fasta(path, seqs, prefix):
    with open(path, "w") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">{prefix}{i}\n{_clean(s)}\n")


def run(cmd, **kw):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    if res.returncode != 0:
        raise RuntimeError(f"command failed ({res.returncode}): {' '.join(map(str, cmd))}\n{res.stderr[-2000:]}")
    return res


def which(name, extra_dirs):
    for d in extra_dirs:
        p = Path(d) / name
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    return shutil.which(name)


def version_of(cmd):
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        return res.stdout.strip().splitlines()[0] if res.stdout.strip() else "unknown"
    except Exception as e:  # pragma: no cover
        return f"unknown ({e})"


# ---------------------------------------------------------------------------
# pyhmmer anchor (identical to run_round3_v2_multiseed.build_family_hmm / hmm_search_scores)
# ---------------------------------------------------------------------------
def _digitize(seqs, alpha):
    return [pyhmmer.easel.TextSequence(name=f"s{i}".encode(), sequence=_clean(s)).digitize(alpha)
            for i, s in enumerate(seqs)]


def build_family_hmm(train_seqs, family_name):
    alpha = pyhmmer.easel.Alphabet.amino()
    bg = pyhmmer.plan7.Background(alpha)
    builder = pyhmmer.plan7.Builder(alpha)
    tr = _digitize(train_seqs, alpha)
    lens = [len(s) for s in train_seqs]
    seed_idx = int(np.argsort(lens)[len(lens) // 2])
    hmm, _, _ = builder.build(tr[seed_idx], bg)
    msa = None
    for _ in range(2):
        msa = pyhmmer.hmmer.hmmalign(hmm, tr, trim=False)
        msa.name = family_name.encode()
        hmm, _, _ = builder.build_msa(msa.digitize(alpha), bg)
    return hmm, alpha, bg, msa


def pyhmmer_scores(train_seqs, test_seqs, family_name):
    hmm, alpha, _, _ = build_family_hmm(train_seqs, family_name)
    dig = _digitize(test_seqs, alpha)
    scores = {f"s{i}": -100.0 for i in range(len(dig))}
    for hits in pyhmmer.hmmer.hmmsearch(hmm, dig, cpus=1, E=1e9, domE=1e9, F1=1.0, F2=1.0, F3=1.0, bias_filter=False):
        for hit in hits:
            nm = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
            scores[nm] = float(hit.score)
    return np.array([scores[f"s{i}"] for i in range(len(dig))], dtype=np.float64)


# ---------------------------------------------------------------------------
# MMseqs2 iterative profile search
# ---------------------------------------------------------------------------
def mmseqs_scores(mmseqs, train_seqs, test_seqs, workdir, threads, n_iter, sens):
    wd = Path(tempfile.mkdtemp(prefix="mmseqs_", dir=workdir))
    write_fasta(wd / "train.fa", train_seqs, "tr")
    write_fasta(wd / "test.fa", test_seqs, "q")
    out = wd / "res.tsv"
    cmd = [mmseqs, "easy-search", str(wd / "test.fa"), str(wd / "train.fa"), str(out), str(wd / "tmp"),
           "--num-iterations", str(n_iter), "-e", "10000", "--max-seqs", "2000", "-s", str(sens),
           "--prefilter-mode", "2", "--threads", str(threads),
           "--format-output", "query,target,bits,evalue", "-v", "1"]
    run(cmd)
    best = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if not line.strip():
                continue
            q, t, bits, ev = line.split("\t")[:4]
            qi = int(q[1:])
            best[qi] = max(best.get(qi, -np.inf), float(bits))
    shutil.rmtree(wd, ignore_errors=True)
    return best


# ---------------------------------------------------------------------------
# jackhmmer iterative search (one query per test sequence)
# ---------------------------------------------------------------------------
def jackhmmer_scores(jackhmmer, train_seqs, test_seqs, workdir, workers, n_iter):
    wd = Path(tempfile.mkdtemp(prefix="jack_", dir=workdir))
    db = wd / "train.fa"
    write_fasta(db, train_seqs, "tr")

    def one(i):
        qf = wd / f"q{i}.fa"
        write_fasta(qf, [test_seqs[i]], "q")
        tbl = wd / f"q{i}.tbl"
        cmd = [jackhmmer, "-N", str(n_iter), "-E", "10000", "--incE", "10000", "--domE", "10000",
               "--incdomE", "10000", "--F1", "1.0", "--F2", "1.0", "--F3", "1.0", "--nobias",
               "--cpu", "1", "--tblout", str(tbl), "--noali", str(qf), str(db)]
        run(cmd)
        best = None
        rounds = 0
        if tbl.exists():
            for line in tbl.read_text().splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                sc = float(line.split()[5])
                best = sc if best is None else max(best, sc)
        out = wd / f"q{i}.out"
        if out.exists():
            rounds = out.read_text().count("@@ Round:")
        qf.unlink(missing_ok=True)
        tbl.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        return i, best, rounds

    best, rounds = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, b, r in ex.map(one, range(len(test_seqs))):
            if b is not None:
                best[i] = b
            rounds[i] = r
    shutil.rmtree(wd, ignore_errors=True)
    return best, rounds


# ---------------------------------------------------------------------------
# PSI-BLAST iterative search (all test sequences as queries in one run)
# ---------------------------------------------------------------------------
def psiblast_scores(psiblast, makeblastdb, train_seqs, test_seqs, workdir, threads, n_iter, inclusion):
    wd = Path(tempfile.mkdtemp(prefix="psi_", dir=workdir))
    write_fasta(wd / "train.fa", train_seqs, "tr")
    write_fasta(wd / "test.fa", test_seqs, "q")
    run([makeblastdb, "-in", str(wd / "train.fa"), "-dbtype", "prot", "-out", str(wd / "traindb")])
    xml = wd / "out.xml"
    cmd = [psiblast, "-query", str(wd / "test.fa"), "-db", str(wd / "traindb"),
           "-num_iterations", str(n_iter), "-evalue", "10000", "-inclusion_ethresh", str(inclusion),
           "-num_threads", str(threads), "-outfmt", "5", "-out", str(xml)]
    run(cmd)
    groups = collections.OrderedDict()
    for it in ET.parse(xml).getroot().findall(".//Iteration"):
        q = it.findtext("Iteration_query-def").strip().split()[0]
        groups.setdefault(q, []).append(it)
    best, rounds = {}, {}
    for q, its in groups.items():
        qi = int(q[1:])
        rounds[qi] = len(its)
        last = its[-1]  # hits of the final PSI-BLAST round (PSSM built from previous rounds)
        b = None
        for hit in last.findall(".//Hit"):
            for hsp in hit.findall(".//Hsp"):
                sc = float(hsp.findtext("Hsp_bit-score"))
                b = sc if b is None else max(b, sc)
        if b is not None:
            best[qi] = b
    shutil.rmtree(wd, ignore_errors=True)
    return best, rounds


# ---------------------------------------------------------------------------
# HH-suite helpers
# ---------------------------------------------------------------------------
def _stockholm_alignment(msa):
    with tempfile.NamedTemporaryFile(suffix=".sto", delete=False) as tf:
        path = tf.name
    with open(path, "wb") as fh:
        msa.write(fh, format="stockholm")
    rf, seqs, order = "", {}, []
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("#=GC RF"):
            rf += line.split()[2]
            continue
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        p = line.split()
        if len(p) == 2:
            if p[0] not in seqs:
                seqs[p[0]] = ""
                order.append(p[0])
            seqs[p[0]] += p[1]
    os.unlink(path)
    return rf, [(n, seqs[n]) for n in order]


def family_a3m_from_stockholm(msa):
    """Convert the pyhmmer hmmalign Stockholm MSA to A3M with a gapless consensus as first sequence."""
    rf, recs = _stockholm_alignment(msa)
    L = len(recs[0][1])
    if len(rf) != L:  # fall back to case-based column typing
        rf = ""
        for j in range(L):
            col = [r[1][j] for r in recs]
            up = sum(c.isupper() for c in col)
            lo = sum(c.islower() for c in col)
            rf += "x" if (up >= lo and (up + sum(c in "-." for c in col)) > lo) else "."
    match = [c == "x" for c in rf]
    cons = []
    for j in range(L):
        if not match[j]:
            continue
        col = [r[1][j].upper() for r in recs if r[1][j].isalpha()]
        cons.append(collections.Counter(col).most_common(1)[0][0] if col else "X")
    out = [">consensus", "".join(cons)]
    for n, s in recs:
        t = []
        for j, c in enumerate(s):
            if match[j]:
                t.append("-" if c in "-." else c.upper())
            elif c.isalpha():
                t.append(c.lower())
        out += [">" + n, "".join(t)]
    return "\n".join(out) + "\n", int(sum(match))


def _ffindex_single(prefix, name, content_path):
    data = Path(str(prefix) + ".ffdata")
    index = Path(str(prefix) + ".ffindex")
    shutil.copy(content_path, data)
    index.write_text(f"{name}\t0\t{os.path.getsize(content_path)}\n")


def _parse_hhr(path):
    """Return (max raw Score, max probability) over hits in an HHsearch/HHblits .hhr file."""
    if not os.path.exists(path):
        return None, None
    lines = Path(path).read_text().splitlines()
    best_s, best_p = None, None
    start = None
    for k, l in enumerate(lines):
        if l.startswith(" No Hit") or l.startswith("No Hit"):
            start = k + 1
            break
    if start is None:
        return None, None
    for l in lines[start:]:
        if not l.strip():
            break
        parts = l.split()
        if len(parts) < 6 or not parts[0].isdigit():
            continue
        # columns: No Hit Prob E-value P-value Score SS Cols Query-HMM Template-HMM (Template-HMM
        # length is a separate parenthesised token, e.g. "80-223 (331)"), so counted from the right:
        # ... Prob(-9) E-value(-8) P-value(-7) Score(-6) SS(-5) Cols(-4) Query(-3) Tmpl(-2) (len)(-1)
        try:
            prob = float(parts[-9])
            score = float(parts[-6])
        except ValueError:
            continue
        best_s = score if best_s is None else max(best_s, score)
        best_p = prob if best_p is None else max(best_p, prob)
    return best_s, best_p


def hhsearch_scores(tools, train_seqs, test_seqs, family_name, workdir, workers):
    wd = Path(tempfile.mkdtemp(prefix="hhs_", dir=workdir))
    _, _, _, msa = build_family_hmm(train_seqs, family_name)
    a3m, ncol = family_a3m_from_stockholm(msa)
    (wd / "fam.a3m").write_text(a3m)
    run([tools["hhmake"], "-i", str(wd / "fam.a3m"), "-o", str(wd / "fam.hhm"), "-v", "0"])
    db = wd / "famdb"
    db.mkdir()
    _ffindex_single(db / "famdb_a3m", "fam", wd / "fam.a3m")
    _ffindex_single(db / "famdb_hhm", "fam", wd / "fam.hhm")
    run([tools["cstranslate"], "-f", "-x", "0.3", "-c", "4", "-I", "a3m", "-i", str(db / "famdb_a3m"),
         "-o", str(db / "famdb_cs219")])

    def one(i):
        qf = wd / f"q{i}.fa"
        write_fasta(qf, [test_seqs[i]], "q")
        hhr = wd / f"q{i}.hhr"
        run([tools["hhsearch"], "-i", str(qf), "-d", str(db / "famdb"), "-o", str(hhr),
             "-E", "1000000", "-Z", "50", "-B", "50", "-cpu", "1", "-v", "0"])
        s, p = _parse_hhr(hhr)
        qf.unlink(missing_ok=True)
        hhr.unlink(missing_ok=True)
        return i, s, p

    best, prob = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, s, p in ex.map(one, range(len(test_seqs))):
            if s is not None:
                best[i] = s
            if p is not None:
                prob[i] = p
    shutil.rmtree(wd, ignore_errors=True)
    return best, prob, ncol


def hhalign_scores(tools, train_seqs, test_seqs, workdir, workers):
    """HH-suite pairwise HMM-HMM alignment of each test sequence (single-sequence HMM) against each
    single-sequence HMM of the family's train positives; score = best (max) raw hhalign Score.
    Used in place of HHblits, which segfaults on many queries with single-sequence database entries
    in HH-suite 3.3.0 (bioconda builds 10 and 15, x86_64 and aarch64)."""
    wd = Path(tempfile.mkdtemp(prefix="hha_", dir=workdir))
    tdir = wd / "train"
    tdir.mkdir()
    for j, s in enumerate(train_seqs):
        write_fasta(tdir / f"tr{j}.fa", [s], "tr")

    def one(i):
        qf = wd / f"q{i}.fa"
        write_fasta(qf, [test_seqs[i]], "q")
        best_s, best_p = None, None
        for j in range(len(train_seqs)):
            hhr = wd / f"q{i}_tr{j}.hhr"
            run([tools["hhalign"], "-i", str(qf), "-t", str(tdir / f"tr{j}.fa"), "-o", str(hhr)])
            s_, p_ = _parse_hhr(hhr)
            hhr.unlink(missing_ok=True)
            if s_ is not None:
                best_s = s_ if best_s is None else max(best_s, s_)
            if p_ is not None:
                best_p = p_ if best_p is None else max(best_p, p_)
        qf.unlink(missing_ok=True)
        return i, best_s, best_p

    best, prob = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, s_, p_ in ex.map(one, range(len(test_seqs))):
            if s_ is not None:
                best[i] = s_
            if p_ is not None:
                prob[i] = p_
    shutil.rmtree(wd, ignore_errors=True)
    return best, prob


def dict_to_array(best, n):
    arr = np.full(n, np.nan)
    for i, v in best.items():
        arr[i] = v
    n_missing = int(np.isnan(arr).sum())
    if n_missing:
        obs = arr[~np.isnan(arr)]
        floor = (float(obs.min()) - 1.0) if len(obs) else 0.0
        arr[np.isnan(arr)] = floor
    return arr, n_missing


# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bioaudit_uniprot_expanded_v2.json")
    ap.add_argument("--reference", default="results/vista_round3_v2_multiseed_650M.json",
                    help="Round-3 multiseed JSON with pyhmmer and CAS-SAE macro metrics")
    ap.add_argument("--cas_scores", default="", help="optional npz with per-sequence CAS-SAE scores for paired CIs")
    ap.add_argument("--tools", default="pyhmmer,mmseqs,jackhmmer,psiblast,hhsearch,hhalign")
    ap.add_argument("--bin_dir", default=os.path.expandvars("$WORK/bin"))
    ap.add_argument("--workdir", default="")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", "8")))
    ap.add_argument("--mmseqs_iterations", type=int, default=3)
    ap.add_argument("--mmseqs_sens", type=float, default=7.5)
    ap.add_argument("--jackhmmer_iterations", type=int, default=5)
    ap.add_argument("--psiblast_iterations", type=int, default=3)
    ap.add_argument("--psiblast_inclusion", type=float, default=0.002)
    ap.add_argument("--hhblits_iterations", type=int, default=2)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--boot_seed", type=int, default=42, help="bootstrap draws follow the Round-3 seed-42 RNG")
    ap.add_argument("--max_families", type=int, default=0)
    ap.add_argument("--out", default="results/vista_round4_homology_baselines_650M.json")
    return ap.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    dataset = json.loads(Path(args.data).read_text())
    fam_names = list(dataset["families"].keys())
    if args.max_families > 0:
        fam_names = fam_names[: args.max_families]
    neg = dataset["negatives"]
    neg_std = neg.get("test") or neg["test_negatives_cross_kingdom"]
    neg_hard = (dataset.get("test_negatives_hard_matched") or neg.get("test_negatives_hard_matched")
                or neg.get("test_hard_matched") or neg.get("hard_matched_test"))
    split_neg = {"standard": neg_std}
    if neg_hard:
        split_neg["hard_matched"] = neg_hard
    eval_splits = list(split_neg.keys())

    extra = [args.bin_dir, os.path.expanduser("~/bin")]
    bins = {
        "mmseqs": which("mmseqs", extra),
        "jackhmmer": which("jackhmmer", extra),
        "psiblast": which("psiblast", extra),
        "makeblastdb": which("makeblastdb", extra),
        "hhsearch": which("hhsearch", extra),
        "hhalign": which("hhalign", extra),
        "hhmake": which("hhmake", extra),
        "cstranslate": which("cstranslate", extra),
        "ffindex_from_fasta": which("ffindex_from_fasta", extra),
        "ffindex_apply": which("ffindex_apply", extra),
    }
    requested = [t.strip() for t in args.tools.split(",") if t.strip()]
    need = {"mmseqs": ["mmseqs"], "jackhmmer": ["jackhmmer"], "psiblast": ["psiblast", "makeblastdb"],
            "hhsearch": ["hhsearch", "hhmake", "cstranslate"],
            "hhalign": ["hhalign"]}
    tool_status = {}
    active = []
    for t in requested:
        if t == "pyhmmer":
            ok = HAS_PYHMMER
            tool_status[t] = {"available": ok, "version": f"pyhmmer {pyhmmer.__version__}" if ok else None}
        else:
            missing = [b for b in need[t] if not bins.get(b)]
            ok = not missing
            tool_status[t] = {"available": ok, "missing_binaries": missing, "path": bins.get(need[t][0])}
        if ok:
            active.append(t)
        else:
            print(f"[R4-Homology] tool {t} NOT available: {tool_status[t]}", flush=True)
    if "mmseqs" in active:
        tool_status["mmseqs"]["version"] = "MMseqs2 " + version_of([bins["mmseqs"], "version"])
    if "jackhmmer" in active:
        tool_status["jackhmmer"]["version"] = subprocess.run([bins["jackhmmer"], "-h"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.splitlines()[1].strip()
    if "psiblast" in active:
        tool_status["psiblast"]["version"] = version_of([bins["psiblast"], "-version"])
    if "hhsearch" in active or "hhalign" in active:
        v = subprocess.run([bins.get("hhsearch") or bins["hhalign"], "-h"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.splitlines()[0]
        for t in ("hhsearch", "hhalign"):
            if t in active:
                tool_status[t]["version"] = "HH-suite " + v
    print(f"[R4-Homology] active tools: {active}; threads={args.threads}", flush=True)

    workdir = args.workdir or tempfile.mkdtemp(prefix="r4_homology_")
    Path(workdir).mkdir(parents=True, exist_ok=True)

    # Evaluation sequences per family: remote test positives followed by each split's negatives.
    scores = {sp: {f: {} for f in fam_names} for sp in eval_splits}
    labels = {sp: {} for sp in eval_splits}
    diag = {f: {} for f in fam_names}
    tool_time = collections.defaultdict(float)

    for fname in fam_names:
        fd = dataset["families"][fname]
        train = [r["sequence"] for r in fd["train"]]
        pos_te = [r["sequence"] for r in fd["test_remote"]]
        # score each unique evaluation sequence once per family (positives + both negative pools)
        eval_recs = list(pos_te)
        offsets = {}
        for sp in eval_splits:
            start = len(eval_recs)
            eval_recs += [r["sequence"] for r in split_neg[sp]]
            offsets[sp] = (start, len(eval_recs))
            labels[sp][fname] = np.array([1] * len(pos_te) + [0] * len(split_neg[sp]), dtype=np.int32)
        n_eval = len(eval_recs)

        def store(method, arr):
            for sp in eval_splits:
                s0, s1 = offsets[sp]
                scores[sp][fname][method] = np.concatenate([arr[: len(pos_te)], arr[s0:s1]])

        tf = time.time()
        if "pyhmmer" in active:
            store("Profile_HMM_pyhmmer", pyhmmer_scores(train, eval_recs, fname))
            tool_time["pyhmmer"] += time.time() - tf
        if "mmseqs" in active:
            tt = time.time()
            best = mmseqs_scores(bins["mmseqs"], train, eval_recs, workdir, args.threads,
                                 args.mmseqs_iterations, args.mmseqs_sens)
            arr, miss = dict_to_array(best, n_eval)
            store("MMseqs2_iter", arr)
            diag[fname]["MMseqs2_iter"] = {"n_no_hit": miss, "n_eval": n_eval}
            tool_time["mmseqs"] += time.time() - tt
        if "jackhmmer" in active:
            tt = time.time()
            best, rounds = jackhmmer_scores(bins["jackhmmer"], train, eval_recs, workdir, args.threads,
                                            args.jackhmmer_iterations)
            arr, miss = dict_to_array(best, n_eval)
            store("Jackhmmer_iter", arr)
            diag[fname]["Jackhmmer_iter"] = {"n_no_hit": miss, "n_eval": n_eval,
                                             "rounds_hist": dict(collections.Counter(rounds.values()))}
            tool_time["jackhmmer"] += time.time() - tt
        if "psiblast" in active:
            tt = time.time()
            best, rounds = psiblast_scores(bins["psiblast"], bins["makeblastdb"], train, eval_recs, workdir,
                                           args.threads, args.psiblast_iterations, args.psiblast_inclusion)
            arr, miss = dict_to_array(best, n_eval)
            store("PSIBLAST_iter", arr)
            diag[fname]["PSIBLAST_iter"] = {"n_no_hit": miss, "n_eval": n_eval,
                                            "rounds_hist": dict(collections.Counter(rounds.values()))}
            tool_time["psiblast"] += time.time() - tt
        if "hhsearch" in active:
            tt = time.time()
            best, prob, ncol = hhsearch_scores(bins, train, eval_recs, fname, workdir, args.threads)
            arr, miss = dict_to_array(best, n_eval)
            store("HHsearch_familyHMM", arr)
            parr, _ = dict_to_array(prob, n_eval)
            store("HHsearch_familyHMM_prob", parr)
            diag[fname]["HHsearch_familyHMM"] = {"n_no_hit": miss, "n_eval": n_eval, "family_hmm_match_cols": ncol}
            tool_time["hhsearch"] += time.time() - tt
        if "hhalign" in active:
            tt = time.time()
            best, prob = hhalign_scores(bins, train, eval_recs, workdir, args.threads)
            arr, miss = dict_to_array(best, n_eval)
            store("HHalign_best_train", arr)
            parr, _ = dict_to_array(prob, n_eval)
            store("HHalign_best_train_prob", parr)
            diag[fname]["HHalign_best_train"] = {"n_no_hit": miss, "n_eval": n_eval}
            tool_time["hhalign"] += time.time() - tt
        msg = []
        for sp in ["hard_matched" if "hard_matched" in eval_splits else eval_splits[0]]:
            y = labels[sp][fname]
            for m, s in scores[sp][fname].items():
                r = weighted_curve_metrics(_prep(y, s), np.ones(len(y)))
                msg.append(f"{m}={r['auroc']:.4f}")
        print(f"[R4-Homology] {fname}: " + " ".join(msg) + f" ({time.time() - tf:.1f}s)", flush=True)

    # optional CAS-SAE per-sequence scores
    cas = None
    if args.cas_scores and Path(args.cas_scores).exists():
        cas = np.load(args.cas_scores, allow_pickle=True)

    # ---------------- protein-clustered bootstrap (Round-3 scheme) ----------------
    B = args.n_boot
    results = {}
    for si, sp in enumerate(eval_splits):
        rng = np.random.default_rng(args.boot_seed * 1000 + 17 * si + 1)
        n_neg = len(split_neg[sp])
        neg_draws = rng.integers(0, n_neg, size=(B, n_neg))
        neg_w = [multiplicity(neg_draws[b], n_neg) for b in range(B)]
        pos_w = {}
        for fname in fam_names:
            n_pos = len(dataset["families"][fname]["test_remote"])
            pd_ = rng.integers(0, n_pos, size=(B, n_pos))
            pos_w[fname] = [multiplicity(pd_[b], n_pos) for b in range(B)]
        methods = list(scores[sp][fam_names[0]].keys())
        if cas is not None:
            for fname in fam_names:
                for seed_key in [k for k in cas.files if k.startswith(f"{sp}|{fname}|CAS")]:
                    scores[sp][fname][seed_key.split("|")[-1]] = np.asarray(cas[seed_key], dtype=np.float64)
            methods = list(scores[sp][fam_names[0]].keys())
        per_family = {}
        draws = {f: {} for f in fam_names}
        for fname in fam_names:
            y = labels[sp][fname]
            W = [np.concatenate([pos_w[fname][b], neg_w[b]]) for b in range(B)]
            per_family[fname] = {"n_train_pos": len(dataset["families"][fname]["train"]),
                                 "n_test_pos": int((y == 1).sum()), "n_test_neg": int((y == 0).sum()), "methods": {}}
            for m in methods:
                s = np.asarray(scores[sp][fname][m], dtype=np.float64)
                prep = _prep(y, s)
                pt = weighted_curve_metrics(prep, np.ones(len(y)))
                bd = {k: np.empty(B) for k in EXP1_METRICS}
                for b in range(B):
                    r = weighted_curve_metrics(prep, W[b])
                    for k in EXP1_METRICS:
                        bd[k][b] = r[k]
                draws[fname][m] = bd
                per_family[fname]["methods"][m] = {**{k: round(pt[k], 4) for k in EXP1_METRICS},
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
        paired_cas = {}
        for m in methods:
            if m.startswith("CAS_SAE"):
                for b in methods:
                    if not b.startswith("CAS_SAE"):
                        paired_cas[f"{m}_minus_{b}"] = paired(m, b)
        results[sp] = {"macro": macro, "per_family": per_family,
                       "paired_vs_pyhmmer": paired_vs_pyhmmer, "paired_cas_minus_baseline": paired_cas}

    # ---------------- reference numbers from Round-3 ----------------
    reference = {}
    if args.reference and Path(args.reference).exists():
        ref = json.loads(Path(args.reference).read_text())
        for sp in eval_splits:
            reference[sp] = {}
            for m in ["Profile_HMM_pyhmmer", "CAS_SAE_Contrastive", "Proj_Topq_MIL_Probe", "Vanilla_SAE_Topq",
                      "ESM_kNN_Projected"]:
                a = ref["across_seeds"]["macro_exp1"][sp].get(m)
                if a:
                    reference[sp][m] = {k: a[k]["mean"] for k in EXP1_METRICS}
                    reference[sp][m]["per_seed_auroc"] = a["auroc"]["per_seed"]
                s42 = ref["per_seed"].get("42", {}).get("macro_exp1", {}).get(sp, {}).get(m)
                if s42:
                    reference[sp].setdefault(m, {})["seed42_ci95"] = {k: s42[f"{k}_ci95"] for k in EXP1_METRICS}
        # check anchor reproduction
        if "pyhmmer" in active:
            for sp in eval_splits:
                if sp in reference and "Profile_HMM_pyhmmer" in reference[sp]:
                    reference[sp]["pyhmmer_anchor_reproduced"] = {
                        k: bool(abs(results[sp]["macro"]["Profile_HMM_pyhmmer"][k] - reference[sp]["Profile_HMM_pyhmmer"][k]) < 1e-3)
                        for k in EXP1_METRICS}

    protocols = {
        "Profile_HMM_pyhmmer": "Round-3 construction: seed = median-length train positive; profile HMM built with pyhmmer Builder, refined by 2 rounds of hmmalign of the family's train positives + build_msa; hmmsearch of the family HMM against test sequences with E=1e9, domE=1e9, F1=F2=F3=1.0, bias filter off; score = full-sequence bit score, -100 if unreported.",
        "MMseqs2_iter": f"mmseqs easy-search <test seqs> <family train positives>; --num-iterations {args.mmseqs_iterations} (iterative profile search: profile built from the query and its hits among train positives with profile E-value < 0.1 default --e-profile), -e 10000 (report), --prefilter-mode 2 (no prefilter, exhaustive), -s {args.mmseqs_sens}, --max-seqs 2000; score = maximum bit score over hits to train positives in the final iteration; no hit -> floor.",
        "Jackhmmer_iter": f"jackhmmer -N {args.jackhmmer_iterations} -E 10000 --incE 10000 --domE 10000 --incdomE 10000 --F1 1 --F2 1 --F3 1 --nobias, one run per test sequence (query) against the family's train positives (database); tblout = hits of the final iteration; score = maximum full-sequence bit score; no hit -> floor.",
        "PSIBLAST_iter": f"psiblast -num_iterations {args.psiblast_iterations} -evalue 10000 -inclusion_ethresh {args.psiblast_inclusion} (default inclusion), query = each test sequence, DB = makeblastdb of the family's train positives; XML output; score = maximum HSP bit score among hits of the final completed round; no hit -> floor.",
        "HHsearch_familyHMM": "Family HMM: same 2-round pyhmmer hmmalign MSA of the family's train positives, converted to A3M (match columns = Stockholm RF) with a gapless consensus as first sequence, hhmake; HH-suite ffindex DB with this single family HMM; hhsearch -E 1000000 -Z 50 -B 50, query = each test sequence as a single sequence; score = maximum raw HHsearch Score over hits (secondary: maximum HHsearch probability, *_prob); no hit -> floor.",
        "HHalign_best_train": "HH-suite hhalign (default options) of each test sequence against each single-sequence HMM of the family's train positives; score = maximum raw hhalign Score over the train positives (secondary: maximum hhalign probability, *_prob); no hit -> floor. Replaces HHblits iterative search, which segfaults (exit 139) on a large fraction of queries when the database consists of single-sequence entries (HH-suite 3.3.0 bioconda builds 10 and 15; reproduced on x86_64 and aarch64).",
        "floor": "sequences without a reported hit receive min(observed score) - 1 within the same family and tool",
        "evaluation": "per family: remote test positives (label 1) vs the split's test negatives (label 0); macro = unweighted mean over 15 families; protein-clustered bootstrap with the Round-3 resampling scheme and seed-42 draws",
        "training_only": "every profile/HMM/database is built exclusively from the family's TRAIN positives; test sequences are only queries/targets for scoring",
    }

    report = {
        "script": "run_round4_homology_baselines.py",
        "data": args.data,
        "families": fam_names,
        "eval_splits": eval_splits,
        "tools_requested": requested,
        "tools_active": active,
        "tool_status": tool_status,
        "protocols": protocols,
        "bootstrap": {"n_draws": B, "seed": args.boot_seed,
                      "unit": "protein; positives resampled within family, shared negatives resampled once per draw"},
        "results": results,
        "round3_reference": reference,
        "diagnostics": diag,
        "tool_elapsed_sec": {k: round(v, 1) for k, v in tool_time.items()},
        "per_sequence_scores": {sp: {f: {m: [round(float(x), 4) for x in np.asarray(s)] for m, s in scores[sp][f].items()}
                                     for f in fam_names} for sp in eval_splits},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    print("\n=== ROUND-4 HOMOLOGY BASELINES (macro over families) ===")
    for sp in eval_splits:
        for m, v in results[sp]["macro"].items():
            print(f"  [{sp}] {m:28s} AUROC={v['auroc']:.4f} {v['auroc_ci95']} AUPRC={v['auprc']:.4f} {v['auprc_ci95']} "
                  f"S@1%={v['sens_at_1pct_fpr']:.4f} {v['sens_at_1pct_fpr_ci95']}")
        for m, v in reference.get(sp, {}).items():
            if isinstance(v, dict) and "auroc" in v:
                print(f"  [{sp}] REF {m:24s} AUROC={v['auroc']:.4f} AUPRC={v['auprc']:.4f} S@1%={v['sens_at_1pct_fpr']:.4f}")
        print(f"  [{sp}] anchor: {reference.get(sp, {}).get('pyhmmer_anchor_reproduced')}")
    print(f"\nSaved to {args.out} (elapsed {report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
