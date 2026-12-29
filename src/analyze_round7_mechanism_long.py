#!/usr/bin/env python3
"""Analysis of the Round 7 Experiment D long run (vista_round7_atom_mechanism_650M.long.json).

Read-only analysis: recomputes per-seed / per-family aggregates from the stored per_seed
records, checks them against the stored summaries, and flags anomalies.
Writes tables to stdout (markdown) for the digest.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results" / "vista_round7_atom_mechanism_650M.long.json"
d = json.load(open(P))
SEEDS = [str(s) for s in d["seeds"]]
FAMS = d["families"]


def ms(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def f(x, n=4):
    return f"{x:.{n}f}"


out = []
def pr(s=""):
    out.append(s)


# ---------------- consistency checks ----------------
checks = []

# Part 1
p1 = d["part1_atom_enrichment_and_detection"]
pr("## Part 1: atom enrichment and detection")
pr("| variant | rule | top5 enrich (s42/s43/s44) | mean+-sd | best-atom enrich mean+-sd | top5 prec mean | det AUROC hard | det AUROC ck |")
pr("|---|---|---|---|---|---|---|---|")
for v, rules in p1["summary"].items():
    for rule, s in rules.items():
        per = [p1["per_seed"][v][rule][sd]["top5_mean_enrich_top10pct"] for sd in SEEDS]
        m, sd_ = ms(per)
        if abs(m - s["top5_mean_enrich_top10pct"]["mean"]) > 1e-4:
            checks.append(f"P1 mismatch {v}/{rule}: recomputed {m} vs stored {s['top5_mean_enrich_top10pct']['mean']}")
        best = [p1["per_seed"][v][rule][sd]["best_atom_per_fam_mean_enrich"] for sd in SEEDS]
        bm, bsd = ms(best)
        pr(f"| {v} | {rule} | {'/'.join(f(x,3) for x in per)} | {f(m,3)}+-{f(sd_,3)} | {f(bm,3)}+-{f(bsd,3)} | "
           f"{f(s['top5_mean_prec_top10pct']['mean'],4)} | {f(s['det_auroc_hard']['mean'],6)} | {f(s['det_auroc_cross_kingdom']['mean'],6)} |")
pr()
pr("Layer-wise top-5 enrichment (mean over seeds):")
pr("| variant | rule | L16 | L24 | L33 |")
pr("|---|---|---|---|---|")
for v, rules in p1["summary"].items():
    for rule, s in rules.items():
        al = s["all_layers_mean_enrich"]
        pr(f"| {v} | {rule} | " + " | ".join(f(al[l]["mean"], 3) for l in ["16", "24", "33"]) + " |")
pr()
pr("SAE health (layer 24):")
pr("| variant | seed | R2_orth | cos | L0 | dead frac |")
pr("|---|---|---|---|---|---|")
for v, sd_ in p1["sae_health"].items():
    for s in SEEDS:
        h = sd_[s]["24"]
        pr(f"| {v} | {s} | {f(h['reconstruction_r2_orth'],4)} | {f(h['mean_cosine_orth'],4)} | {f(h['mean_l0'],2)} | {f(h['dead_latent_fraction'],4)} |")
pr()

# Part 2
p2 = d["part2_cross_seed_stability"]
pr("## Part 2: cross-seed stability")
pr("| variant | n_pairs | mean max cosine | CI95 | grassmann | CI95 |")
pr("|---|---|---|---|---|---|")
for v in ["baseline_topk", "sparse_decorr", "matryoshka_topk", "anchored_decorr"]:
    s = p2[v]
    pr(f"| {v} | {s['n_pairs']} | {f(s['mean_max_cosine']['mean'])} (sd {f(s['mean_max_cosine']['sd'])}) | "
       f"[{f(s['max_cosine_ci95']['ci_lo'])}, {f(s['max_cosine_ci95']['ci_hi'])}] | {f(s['grassmann_affinity']['mean'])} | "
       f"[{f(s['grassmann_ci95']['ci_lo'])}, {f(s['grassmann_ci95']['ci_hi'])}] |")
ini = p2["anchored_decorr_init_diagnostic"]
pr(f"anchored init columnwise cosine across seeds: {ini['init_columnwise_cosine_across_seeds']} (sigma={ini['anchor_sigma']})")
for k, v in p2["baseline_unanchored_effective_subspace"].items():
    pr(f"baseline unanchored {k}: {v['summary']} CI {v['ci95']['ci_lo']}-{v['ci95']['ci_hi']}")
pr()

# Part 3A
p3 = d["part3_causal_circuit_suite"]
a = p3["part3a_subspace_ablation"]
conds_a = list(a["summary"].keys())
pr("## Part 3A: subspace ablation (drop = base logit - ablated logit; positive = decrease)")
pr("| condition | lin drop s42/s43/s44 | lin mean+-sd | mil drop s42/s43/s44 | mil mean+-sd | lin AUROC | mil AUROC | stored lin mean |")
pr("|---|---|---|---|---|---|---|---|")
A = {}
for c in conds_a:
    row = {}
    for m in ["lin_drop", "mil_drop", "lin_auroc", "mil_auroc"]:
        per_seed = []
        for s in SEEDS:
            vals = [a["per_seed"][s][fam][c][m] for fam in FAMS if m in a["per_seed"][s][fam][c]]
            per_seed.append(float(np.mean(vals)) if vals else float("nan"))
        row[m] = per_seed
    A[c] = row
    lm, ls = ms(row["lin_drop"]); mm, msd = ms(row["mil_drop"])
    st = a["summary"][c]["lin_drop"]["across_seeds"]["mean"]
    if abs(lm - st) > 1e-4:
        checks.append(f"3A mismatch {c}: {lm} vs {st}")
    la = np.nanmean(row["lin_auroc"]); ma = np.nanmean(row["mil_auroc"])
    pr(f"| {c} | {'/'.join(f(x,3) for x in row['lin_drop'])} | {f(lm,3)}+-{f(ls,3)} | {'/'.join(f(x,3) for x in row['mil_drop'])} | "
       f"{f(mm,3)}+-{f(msd,3)} | {f(la,4) if np.isfinite(la) else 'n/a'} | {f(ma,4) if np.isfinite(ma) else 'n/a'} | {f(st,4)} |")
pr()
# base logits
base_lin = {s: [a["per_seed"][s][fam]["base"]["lin_logit"] for fam in FAMS] for s in SEEDS}
base_mil = {s: [a["per_seed"][s][fam]["base"]["mil_logit"] for fam in FAMS] for s in SEEDS}
pr("Base positive logits (mean over families), per seed: lin " + ", ".join(f"{s}: {f(np.mean(base_lin[s]),3)}" for s in SEEDS)
   + "; mil " + ", ".join(f"{s}: {f(np.mean(base_mil[s]),3)}" for s in SEEDS))
pr()
pr("Per-family 3A (mean over seeds): base lin/mil logit; drops lin: top1, top5, r1, r8, r32, direct r8, nontarget sae r8, rand direct r8")
pr("| family | base lin | base mil | top1 | top5 | r1 | r8 | r32 | direct r8 | nt sae r8 | rand dir r8 | mil top5 | mil r8 | mil r32 |")
pr("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for i, fam in enumerate(FAMS):
    g = lambda c, m: float(np.mean([a["per_seed"][s][fam][c][m] for s in SEEDS]))
    pr(f"| {fam} | {f(np.mean([base_lin[s][i] for s in SEEDS]),2)} | {f(np.mean([base_mil[s][i] for s in SEEDS]),2)} | "
       + " | ".join(f(g(c, "lin_drop"), 2) for c in ["top1_atom", "top5_atoms", "sae_subspace_r1", "sae_subspace_r8", "sae_subspace_r32", "direct_subspace_r8", "ctrl_nontarget_sae_r8", "ctrl_random_direct_r8"])
       + " | " + " | ".join(f(g(c, "mil_drop"), 2) for c in ["top5_atoms", "sae_subspace_r8", "sae_subspace_r32"]) + " |")
pr()
# random sae ctrl exact zeros?
rz = [a["per_seed"][s][fam]["ctrl_random_sae_r8"] for s in SEEDS for fam in FAMS]
pr(f"ctrl_random_sae_r8 per (seed,fam): n={len(rz)}, lin values unique={sorted(set(round(x['lin_drop'],6) for x in rz))[:10]}, "
   f"mil unique={sorted(set(round(x['mil_drop'],6) for x in rz))[:10]}")
pr()

# Part 3B
b = p3["part3b_cross_family_patching"]
pairs = list(b["per_seed"][SEEDS[0]].keys())
pr("## Part 3B: cross-family patching (15 directed pairs fA->fB per seed)")
pr("pairs: " + ", ".join(pairs))
pr("| metric | s42 | s43 | s44 | mean+-sd | stored mean |")
pr("|---|---|---|---|---|---|")
B = {}
for m in b["summary"].keys():
    per_seed = [float(np.mean([b["per_seed"][s][p][m] for p in pairs])) for s in SEEDS]
    B[m] = per_seed
    mm_, ss_ = ms(per_seed)
    st = b["summary"][m]["across_seeds"]["mean"]
    if abs(mm_ - st) > 1e-4:
        checks.append(f"3B mismatch {m}: {mm_} vs {st}")
    pr(f"| {m} | " + " | ".join(f(x, 4) for x in per_seed) + f" | {f(mm_,4)}+-{f(ss_,4)} | {f(st,4)} |")
pr()
pr("Per-pair 3B (mean over seeds):")
keys_b = ["base_donor_lin", "replace_donor_lin_gain", "replace_donor_mil_gain", "replace_donor_lin_flip0", "replace_donor_mil_flip0",
          "replace_recip_lin_drop", "replace_unrel_lin_shift", "replace_unrel_mil_shift", "add_donor_lin_gain", "add_donor_lin_flip0",
          "add_unrel_lin_shift", "ctrl_rand_donor_lin_gain"]
pr("| pair | " + " | ".join(keys_b) + " |")
pr("|---|" + "---|" * len(keys_b))
for p in pairs:
    pr(f"| {p} | " + " | ".join(f(float(np.mean([b['per_seed'][s][p][k] for s in SEEDS])), 3) for k in keys_b) + " |")
pr()
# counts of pairs where donor gain flips / positive
for k in ["replace_donor_lin_gain", "add_donor_lin_gain", "replace_donor_mil_gain"]:
    vals = [float(np.mean([b['per_seed'][s][p][k] for s in SEEDS])) for p in pairs]
    pr(f"{k}: pairs with positive gain {sum(v > 0 for v in vals)}/{len(vals)}; min {f(min(vals),3)}, max {f(max(vals),3)}")
for k in ["replace_donor_lin_flip0", "replace_donor_mil_flip0", "add_donor_lin_flip0"]:
    vals = [float(np.mean([b['per_seed'][s][p][k] for s in SEEDS])) for p in pairs]
    pr(f"{k}: pairs with flip rate > 0: {sum(v > 0 for v in vals)}/{len(vals)}; pairs >= 0.1: {sum(v >= 0.1 for v in vals)}")
pr()

# Part 3C
c3 = p3["part3c_sufficiency_nonmembers"]
pr("## Part 3C: sufficiency (patch family delta into 60 non-member hard negatives)")
conds_c = list(c3["summary"].keys())
metrics_c = ["lin_gain", "mil_gain", "lin_flip_0", "mil_flip_0", "lin_flip_fpr5", "mil_flip_fpr5", "lin_auroc_vs_unpatched", "mil_auroc_vs_unpatched"]
pr("| condition | metric | s42 | s43 | s44 | mean+-sd |")
pr("|---|---|---|---|---|---|")
C = {}
for c in conds_c:
    for m in metrics_c:
        if m not in c3["per_seed"][SEEDS[0]][FAMS[0]][c]:
            continue
        per_seed = [float(np.mean([c3["per_seed"][s][fam][c][m] for fam in FAMS])) for s in SEEDS]
        C[(c, m)] = per_seed
        mm_, ss_ = ms(per_seed)
        st = c3["summary"][c][m]["across_seeds"]["mean"]
        if abs(mm_ - st) > 1e-4:
            checks.append(f"3C mismatch {c}/{m}: {mm_} vs {st}")
        pr(f"| {c} | {m} | " + " | ".join(f(x, 4) for x in per_seed) + f" | {f(mm_,4)}+-{f(ss_,4)} |")
pr()
pr("Per-family 3C (mean over seeds): base lin/mil logit; lin gain top1, r4, r8, Sf, nontarget, rand r8; lin flip0 r8; lin flip_fpr5 base, r8; lin auroc r8")
pr("| family | base lin | base mil | g top1 | g r4 | g r8 | g Sf | g nt | g rand r8 | flip0 base | flip0 r8 | flip0 Sf | fpr5 base | fpr5 r8 | auroc r8 | mil g r8 | mil flip0 r8 |")
pr("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for fam in FAMS:
    g = lambda c, m: float(np.mean([c3["per_seed"][s][fam][c][m] for s in SEEDS]))
    pr(f"| {fam} | {f(g('base_unpatched','lin_logit'),2)} | {f(g('base_unpatched','mil_logit'),2)} | "
       + " | ".join(f(g(c, "lin_gain"), 2) for c in ["suff_top1_atom", "suff_subspace_r4", "suff_subspace_r8", "suff_full_Sf", "ctrl_nontarget_Sf", "ctrl_random_norm_matched_r8"])
       + f" | {f(g('base_unpatched','lin_flip_0'),3)} | {f(g('suff_subspace_r8','lin_flip_0'),3)} | {f(g('suff_full_Sf','lin_flip_0'),3)}"
       + f" | {f(g('base_unpatched','lin_flip_fpr5'),3)} | {f(g('suff_subspace_r8','lin_flip_fpr5'),3)} | {f(g('suff_subspace_r8','lin_auroc_vs_unpatched'),3)}"
       + f" | {f(g('suff_subspace_r8','mil_gain'),2)} | {f(g('suff_subspace_r8','mil_flip_0'),3)} |")
pr()
# patched mean logit = base + gain, compare to 0
for c in ["suff_top1_atom", "suff_subspace_r4", "suff_subspace_r8", "suff_full_Sf"]:
    pl = [np.mean([c3["per_seed"][s][fam]["base_unpatched"]["lin_logit"] + c3["per_seed"][s][fam][c]["lin_gain"] for fam in FAMS]) for s in SEEDS]
    pm = [np.mean([c3["per_seed"][s][fam]["base_unpatched"]["mil_logit"] + c3["per_seed"][s][fam][c]["mil_gain"] for fam in FAMS]) for s in SEEDS]
    pr(f"{c}: mean patched lin logit {f(np.mean(pl),3)}; mil {f(np.mean(pm),3)}")
bl = np.mean([c3["per_seed"][s][fam]["base_unpatched"]["lin_logit"] for s in SEEDS for fam in FAMS])
bm = np.mean([c3["per_seed"][s][fam]["base_unpatched"]["mil_logit"] for s in SEEDS for fam in FAMS])
pr(f"base unpatched non-member mean lin logit {f(bl,3)}; mil {f(bm,3)}")
pr()
pr("## Consistency checks (recomputed from per_seed vs stored summaries)")
pr("\n".join(checks) if checks else "All stored summary means match recomputation from per_seed records (tol 1e-4).")
pr(f"all_finite={d['all_finite']} n_nonfinite={d['n_nonfinite']} elapsed_sec={d['elapsed_sec']}")

txt = "\n".join(out)
Path(ROOT / "scratch_r7_mech_long" / "analysis_tables.md").write_text(txt)
print(txt)
