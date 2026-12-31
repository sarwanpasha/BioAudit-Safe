"""BioAudit-Safe Round-10 Stage 2b: Short Gate Job.

Reads per-seed dev JSONs (seeds 101, 102), evaluates the pre-registered gate
(results/round10_preregistered_gate_v2.json), writes results/round10_gate_decision.json
atomically in BOTH pass and fail cases, and exits:
  - 0  = GATE_PASSED (unblocks downstream test seed jobs)
  - 42 = GATE_FAILED (cleanly blocks downstream test seed jobs via afterok; distinguishable from crash)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_round7_attribution_supervised import EXP3_METRICS
from round10_core import atomic_write_json, evaluate_gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev_inputs", nargs="+", required=True)
    ap.add_argument("--gate_spec", default="results/round10_preregistered_gate_v2.json")
    ap.add_argument("--out", default="results/round10_gate_decision.json")
    args = ap.parse_args()

    gate_spec = json.loads(Path(args.gate_spec).read_text())
    dev_results = {}
    for p in args.dev_inputs:
        d = json.loads(Path(p).read_text())
        dev_results[str(d["seed"])] = d

    expected_seeds = [str(s) for s in gate_spec["dev_seeds"]]
    for s in expected_seeds:
        if s not in dev_results:
            raise RuntimeError(f"Missing required dev seed {s} in {args.dev_inputs}")

    gate_eval = evaluate_gate(dev_results, gate_spec)
    methods = list(dev_results[expected_seeds[0]]["macro"].keys())
    macro_2seed = {
        m: {k: round(float(np.mean([dev_results[s]["macro"][m][k] for s in expected_seeds])), 5) for k in EXP3_METRICS}
        for m in methods
    }

    decision_payload = {
        "experiment": "BioAudit-Safe Round-10 Train-Only LOFO Global Cluster-CV Gate Decision (v2)",
        "model": dev_results[expected_seeds[0]]["model"],
        "audit_layers": dev_results[expected_seeds[0]]["audit_layers"],
        "gate_spec_path": args.gate_spec,
        "dev_inputs": args.dev_inputs,
        **gate_eval,
        "macro_2seed_full_data": macro_2seed,
    }
    atomic_write_json(Path(args.out), decision_payload)

    print(f"=== ROUND 10 GATE DECISION: {gate_eval['status']} ({gate_eval['reason']}) ===", flush=True)
    for m in methods:
        s = macro_2seed[m]
        print(f"  {m:24s} Full AUPRC={s['auprc']:.4f} AUROC={s['auroc']:.4f}", flush=True)
    for cname, ce in gate_eval["candidate_evaluations"].items():
        print(
            f"  [Gate] {cname:24s} vs {ce['strongest_opponent']:18s}: "
            f"margin={ce['margin']:+.4f} seeds={ce['diffs_per_seed']} fams={ce['n_families_beating_strongest_opp']}/15 "
            f"-> {'PASS' if ce['passed_gate'] else 'FAIL'}",
            flush=True,
        )

    if gate_eval["passed"]:
        sys.exit(0)
    else:
        print("[R10-Gate] Exiting with code 42 (clean GATE_FAILED; downstream test jobs blocked).", flush=True)
        sys.exit(42)


if __name__ == "__main__":
    main()
