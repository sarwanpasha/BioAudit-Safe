#!/usr/bin/env python3
"""Render Figure 6: Nonlinear LoRA Weight Unlearning & All-Layer Erasure Audit (ESM-2 650M)."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.2,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.2,
    "legend.fontsize": 9.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_CAS = "#0072B2"
C_LAST = "#56B4E9"
C_FRESH = "#CC79A7"
C_VAN = "#E69F00"
C_SINV = "#009E73"
C_RAW = "#D55E00"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/nonlinear_unlearning_esm2_650M_seed42.json")
    ap.add_argument("--out", default="figures/fig6_nonlinear_unlearning.pdf")
    ap.add_argument("--png", default="figures/fig6_nonlinear_unlearning.png")
    args = ap.parse_args()

    d = json.loads(Path(args.json).read_text())
    traj = d["macro_trajectory"]
    lin = d["macro_linear_erasure_baselines"]

    steps = [0, 5, 15, 30]
    keys = [f"steps_{s}" for s in steps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 3.65), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # (a) LoRA nonlinear unlearning trajectory
    series = [
        ("CAS_SAE_After", "CAS-SAE (3-layer)", C_CAS, "o", "-", 2.2),
        ("CAS_SAE_LastLayer_After", "CAS-SAE (Last layer)", C_LAST, "s", "--", 1.8),
        ("Adv_Recovery_CAS_10shot_FreshShots", "Fresh 10-shot CAS-SAE", C_FRESH, "^", ":", 2.0),
        ("Vanilla_TopK_SAE_After", "Vanilla TopK SAE", C_VAN, "D", "-.", 1.8),
        ("FrozenProbe_Linear_After_SignInv", "Frozen Probe (Sign-Inv)", C_SINV, "v", "--", 1.9),
        ("FrozenProbe_Linear_After", "Frozen Probe (Raw)", C_RAW, "X", "-", 2.0),
    ]
    for k, lbl, col, mk, ls, lw in series:
        ys = [traj[sk][k] for sk in keys]
        ax1.plot(steps, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0)

    ax1.axhline(0.5, color="#888888", ls=":", lw=1.0)
    ax1.set_title("(a) LoRA Unlearning (Blocks 16–33)", fontsize=12.0, fontweight="bold", pad=8)
    ax1.set_xlabel("LoRA Unlearning Steps", fontsize=11.5)
    ax1.set_ylabel("Macro AUROC", fontsize=11.5)
    ax1.set_xticks(steps)
    ax1.set_ylim(0.45, 1.04)
    ax1.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.grid(axis="y", alpha=0.25, ls="--", lw=0.6)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94,
               fontsize=9.3, borderpad=0.35, labelspacing=0.26, handlelength=1.9)

    # (b) Horizontal bars: Step-30 Utility Preservation + Rank-8 Linear Erasure
    s30 = traj["steps_30"]
    items = [
        ("Retain Rep. Cosine", s30["Retain_Rep_Cosine"], "#4C78A8"),
        ("Other-Fam CAS-SAE", s30["Utility_OtherFam_CAS_Frozen_AUROC"], C_CAS),
        ("Other-Fam Linear", s30["Utility_OtherFam_Linear_Frozen_AUROC"], "#72B7B2"),
        ("All-Lyr R8 CAS-SAE", lin["AllLayers_Rank8_CAS_SAE_After"], C_CAS),
        ("All-Lyr R8 Refit Lin", lin["AllLayers_Rank8_ConcatRefitLinear_After"], C_VAN),
        ("All-Lyr R8 Sign-Inv", lin["AllLayers_Rank8_ConcatFrozenProbe_After_SignInv"], C_SINV),
        ("Last-Lyr R8 Refit Lin", lin["LastLayer_Rank8_RefitLinear_After"], C_RAW),
    ]
    # Put top-to-bottom with gap between utility (top 3) and erasure (bottom 4)
    y_pos = np.array([7.0, 6.0, 5.0, 3.0, 2.0, 1.0, 0.0])
    labels_b = [it[0] for it in items]
    vals_b = [it[1] for it in items]
    cols_b = [it[2] for it in items]

    ax2.barh(y_pos, vals_b, height=0.70, color=cols_b, edgecolor="black", linewidth=0.65, zorder=3)
    ax2.axhline(4.25, color="#555555", ls="--", lw=1.0, zorder=2)

    for y, v in zip(y_pos, vals_b):
        ax2.text(v + 0.02, y, f"{v:.3f}", va="center", ha="left",
                 fontsize=10.0, fontweight="bold" if v >= 0.999 else "normal")

    ax2.text(0.42, 7.60, "Step-30 Non-Target Utility", fontsize=9.8, fontweight="bold", color="#333333", va="bottom")
    ax2.text(0.42, 3.58, "Rank-8 Linear Erasure", fontsize=9.8, fontweight="bold", color="#333333", va="bottom")

    ax2.set_title("(b) Utility & All-Layer Erasure", fontsize=11.5, fontweight="bold", pad=8, x=0.22)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_b, fontsize=9.8)
    ax2.set_xlabel("Score (Cosine / AUROC)", fontsize=11.5)
    ax2.set_xlim(0.40, 1.18)
    ax2.set_xticks([0.5, 0.7, 0.9, 1.0])
    ax2.set_ylim(-0.6, 8.3)
    ax2.grid(axis="x", alpha=0.25, ls="--", lw=0.6, zorder=0)

    fig.tight_layout(pad=0.6, w_pad=1.2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if args.png:
        Path(args.png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.png, dpi=180)
    print(f"Saved {out} (6.75 x 3.65 in)")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t, t.get_window_extent(renderer=renderer)) for t in texts]
    fb = fig.bbox
    clipped = [t.get_text() for t, b in boxes if b.x0 < fb.x0 - 2 or b.y0 < fb.y0 - 2 or b.x1 > fb.x1 + 2 or b.y1 > fb.y1 + 2]
    overlaps = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                overlaps.append((boxes[i][0].get_text(), boxes[j][0].get_text()))
    print(f"fig6: text_objs={len(texts)} clipped={clipped} overlaps={overlaps}")


if __name__ == "__main__":
    main()
