#!/usr/bin/env python3
"""Render Figure 7: removal-utility frontier under RMU and auditor-aware adaptive LoRA unlearning (ESM-2 650M).

Reads the unlearning-frontier result JSON and plots, for each unlearning method,
multi-layer CAS-SAE AUROC against the frozen linear probe AUROC, empirical
rho_LFD retention, and empirical directional retention (Theorem 4.3).
All plotted values are read from the JSON; nothing is hard-coded.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SERIES = [
    ("CAS_SAE_After", "CAS-SAE (multi-layer) AUROC", "#0072B2", "o", "-", 3.0),
    ("FrozenProbe_Linear_After", "Frozen linear probe AUROC", "#D55E00", "X", "-", 2.4),
    ("LFD_Retention_Emp", r"Empirical $\rho_{\mathrm{LFD}}$ retention", "#009E73", "s", "--", 2.4),
    ("Dir_Retention_Thm3", r"Directional retention $\tilde{\rho}_{\mathrm{dir}}$ (Thm. 4.3)", "#CC79A7", "D", "-.", 2.4),
]
TITLES = {"rmu": "(a) RMU", "adaptive": "(b) Adaptive LoRA"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/round3_unlearning_frontier_650M.json")
    ap.add_argument("--out", default="figures/fig7_removal_utility_frontier.pdf")
    ap.add_argument("--png", default=None)
    args = ap.parse_args()

    d = json.loads(Path(args.json).read_text())
    steps = d["steps"]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 4.2), sharey=True)
    handles = None
    for ax, method in zip(axes, ["rmu", "adaptive"]):
        traj = d["macro_trajectory"][method]
        for key, label, color, marker, ls, lw in SERIES:
            ys = [traj[f"steps_{s}"][key] for s in steps]
            ax.plot(steps, ys, label=label, color=color, marker=marker, linestyle=ls,
                    linewidth=lw, markersize=6.5)
        ax.axhline(0.5, color="#888888", ls=":", lw=1.4)
        ax.set_title(TITLES[method], fontsize=18, fontweight="bold", pad=10)
        ax.set_xlabel("Unlearning steps", fontsize=16)
        ax.set_xticks(steps)
        ax.tick_params(axis="both", labelsize=14)
        ax.grid(axis="y", alpha=0.25, ls="--", lw=0.8)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
    axes[0].set_ylabel("Macro AUROC / retention", fontsize=16)
    axes[0].set_ylim(-0.03, 1.55)
    axes[0].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True,
               fontsize=14, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    if args.png:
        fig.savefig(args.png, dpi=110, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
