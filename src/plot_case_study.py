#!/usr/bin/env python3
"""Render Figure 5: Residue-level attribution case study + in-silico alanine scanning."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_CAS = "#0072B2"
C_VAN = "#E69F00"
C_LIN = "#009E73"
C_SITE = "#D55E00"
C_RAND = "#7F8C8D"

TRACKS = [
    ("CAS_SAE", "CAS-SAE (Ours)", C_CAS),
    ("VanillaSAE", "Vanilla TopK SAE", C_VAN),
    ("LinearProbe", "Linear Probe", C_LIN),
]

SHORT_ORG = {
    "Arabidopsis thaliana": "A. thaliana",
    "Staphylococcus aureus": "S. aureus",
    "Clostridioides difficile": "C. difficile",
}

FAM_TITLE = {
    "thioredoxin": "Thioredoxin",
    "serine_protease": "Serine Protease",
    "response_regulator": "Response Regulator",
}


def minmax(arr):
    a = np.asarray(arr, dtype=float)
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo + 1e-12)


def spread(centers, widths, xlo, xhi, gap):
    order = np.argsort(centers)
    c = np.array([centers[i] for i in order], dtype=float)
    w = np.array([widths[i] for i in order], dtype=float)
    pos = c.copy()
    for _ in range(30):
        pos[0] = max(pos[0], xlo + w[0] / 2)
        pos[-1] = min(pos[-1], xhi - w[-1] / 2)
        for i in range(1, len(pos)):
            need = pos[i - 1] + (w[i - 1] + w[i]) / 2 + gap
            if pos[i] < need:
                pos[i] = need
        for i in range(len(pos) - 2, -1, -1):
            need = pos[i + 1] - (w[i + 1] + w[i]) / 2 - gap
            if pos[i] > need:
                pos[i] = need
    out = np.empty_like(pos)
    for idx, i in enumerate(order):
        out[i] = pos[idx]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/case_study_esm2_650M_seed42.json")
    ap.add_argument("--out", default="figures/fig5_case_study_residues.pdf")
    ap.add_argument("--png", default="figures/fig5_case_study_residues.png")
    ap.add_argument("--accessions", nargs="+", default=["Q93VQ9", "A5JJ15"])
    args = ap.parse_args()

    d = json.loads(Path(args.json).read_text())
    prot_map = {p["accession"]: p for p in d["proteins"]}
    prots = [prot_map[a] for a in args.accessions]
    ala_results = d["alanine_scanning"]["results"]

    FIG_W = 6.75
    LEFT = 0.72
    RIGHT = 6.58

    TITLE_H = 0.44
    LABEL_H = 0.28
    TRACK_H = 0.52
    PANEL_H = TITLE_H + LABEL_H + 3 * TRACK_H  # 2.28 in
    GAP_AB = 0.42
    MID_LEG_H = 0.30
    GAP_BC = 0.44
    ALA_TITLE_H = 0.28
    ALA_AX_H = 1.62
    BOT_PAD = 0.46

    FIG_H = 0.08 + PANEL_H + GAP_AB + PANEL_H + MID_LEG_H + GAP_BC + ALA_TITLE_H + ALA_AX_H + BOT_PAD
    assert FIG_H <= 8.20, f"FIG_H={FIG_H:.2f}"

    fig = plt.figure(figsize=(FIG_W, FIG_H))

    def rect(x_in, y_in, w_in, h_in):
        return [x_in / FIG_W, y_in / FIG_H, w_in / FIG_W, h_in / FIG_H]

    LABEL_FS = 10.5

    for pi, p in enumerate(prots):
        top_in = FIG_H - 0.06 - pi * (PANEL_H + GAP_AB)
        L = p["scored_length"]
        xs = np.arange(1, L + 1)
        sites = sorted(p["sites"], key=lambda s: s["uniprot_pos"])

        axes = []
        for k in range(3):
            y_top = top_in - TITLE_H - LABEL_H - k * TRACK_H
            ax = fig.add_axes(rect(LEFT, y_top - TRACK_H + 0.05, RIGHT - LEFT, TRACK_H - 0.08))
            axes.append(ax)

        for k, (key, name, col) in enumerate(TRACKS):
            ax = axes[k]
            y = minmax(p["curves"][key])
            for s in sites:
                ax.axvspan(s["uniprot_pos"] - 0.6, s["uniprot_pos"] + 0.6, color=C_SITE, alpha=0.16, lw=0, zorder=0)
                ax.axvline(s["uniprot_pos"], color=C_SITE, lw=0.9, ls=(0, (2, 2)), alpha=0.75, zorder=1)
            ax.fill_between(xs, 0, y, color=col, alpha=0.20, lw=0, zorder=2)
            ax.plot(xs, y, color=col, lw=1.4, zorder=3)
            ax.scatter([s["uniprot_pos"] for s in sites], [y[s["index0"]] for s in sites],
                       s=30, color=C_SITE, edgecolor="white", linewidth=0.6, zorder=4)
            m = p["metrics"][key]
            ax.set_ylim(-0.05, 1.48)
            ax.set_yticks([0.0, 1.0])
            ax.set_xlim(0.5, L + 0.5)
            ax.tick_params(axis="both", labelsize=10.5)
            if k == 1:
                ax.set_ylabel("Norm. Attribution", fontsize=11.5, labelpad=6)
            ax.grid(axis="y", alpha=0.22, ls="--", lw=0.6)
            lbl = f"{name}: AUROC {m['auroc']:.3f}, Enrich. {m['top10_enrich']:.2f}x"
            thirds = [y[: L // 3].mean(), y[L // 3: 2 * L // 3].mean(), y[2 * L // 3:].mean()]
            where = int(np.argmin(thirds))
            xpos, ha = [(0.015, "left"), (0.50, "center"), (0.985, "right")][where]
            ax.text(xpos, 0.94, lbl, transform=ax.transAxes, ha=ha, va="top", fontsize=10.5,
                    fontweight="bold" if key == "CAS_SAE" else "normal", color=col,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90), zorder=5)
            if k < 2:
                ax.tick_params(labelbottom=False)
        axes[-1].set_xlabel("Residue position (UniProt numbering)", fontsize=11.5, labelpad=2)

        band_bottom = top_in - TITLE_H - LABEL_H
        lab_ax = fig.add_axes(rect(LEFT, band_bottom, RIGHT - LEFT, LABEL_H), frameon=False)
        lab_ax.set_xlim(0.5, L + 0.5)
        lab_ax.set_ylim(0, 1)
        lab_ax.set_xticks([])
        lab_ax.set_yticks([])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv = lab_ax.transData.inverted()
        widths = []
        for s in sites:
            t = lab_ax.text(0, 0, s["label"], fontsize=LABEL_FS, fontweight="bold")
            bb = t.get_window_extent(renderer=renderer)
            (x0, _), (x1, _) = inv.transform([(bb.x0, 0), (bb.x1, 0)])
            widths.append(x1 - x0)
            t.remove()
        centers = [float(s["uniprot_pos"]) for s in sites]
        placed = spread(centers, widths, 0.5, L + 0.5, 0.015 * L)
        for s, cx in zip(sites, placed):
            x = s["uniprot_pos"]
            lab_ax.annotate("", xy=(x, 0.0), xytext=(cx, 0.36),
                            arrowprops=dict(arrowstyle="-", color=C_SITE, lw=0.85, shrinkA=0, shrinkB=0),
                            annotation_clip=False)
            lab_ax.text(cx, 0.40, s["label"], ha="center", va="bottom", fontsize=LABEL_FS,
                        fontweight="bold", color=C_SITE, clip_on=False)

        org_full = p["organism"].split(" (")[0]
        org = SHORT_ORG.get(org_full, org_full)
        fam = FAM_TITLE.get(p["family"], p["family"])
        site_str = ", ".join(s["label"] for s in sites)
        line1 = f"({chr(97 + pi)}) {fam} ({p['pfam']}): {p['accession']} ({org}, {p['kingdom']})"
        line2 = f"Length {p['length']} aa | Max train id. {100 * p['max_train_identity']:.1f}% | Active sites: {site_str}"
        fig.text(0.015, top_in / FIG_H, line1, ha="left", va="top", fontsize=12.8, fontweight="bold")
        fig.text(0.015, (top_in - 0.22) / FIG_H, line2, ha="left", va="top", fontsize=10.5, color="#333333")

    # Legend for panels (a)-(b) placed cleanly between (b) and (c)
    mid_leg_y = (BOT_PAD + ALA_AX_H + ALA_TITLE_H + GAP_BC * 0.50) / FIG_H
    handles = [
        Patch(facecolor=C_SITE, alpha=0.25, edgecolor=C_SITE, label="UniProt active / binding site"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_SITE, markeredgecolor="white",
               markersize=7.5, label="Attribution at annotated site"),
    ]
    fig.legend(handles=handles, loc="center", ncol=2, frameon=False, fontsize=10.8,
               bbox_to_anchor=(0.52, mid_leg_y))

    # Panel (c): Alanine scanning bar chart
    ala_title_y = (BOT_PAD + ALA_AX_H + ALA_TITLE_H) / FIG_H
    fig.text(0.015, ala_title_y,
             "(c) Causal In-Silico Alanine Scanning (ESM-2 650M; 15/15 Beaten)",
             ha="left", va="top", fontsize=12.5, fontweight="bold")

    ax_ala = fig.add_axes(rect(LEFT, BOT_PAD, RIGHT - LEFT, ALA_AX_H - 0.08))
    labels_c = [
        "Thioredoxin\nQ93VQ9 (CGPC)",
        "Serine Protease\nA5JJ15 (H74/D113/S189)",
        "Response Reg.\nP52938 (D15/D16/D61)",
    ]
    d_act = [r["motif_score"]["Delta_active_site"] for r in ala_results]
    d_rnd = [r["motif_score"]["Delta_random_control_mean"] for r in ala_results]
    s_rnd = [r["motif_score"]["Delta_random_control_std"] for r in ala_results]
    ratios = [a / max(b, 1e-9) for a, b in zip(d_act, d_rnd)]

    x = np.arange(len(labels_c))
    w = 0.34
    ax_ala.bar(x - w / 2, d_act, width=w, color=C_CAS, edgecolor="black", linewidth=0.7,
               label="Active-Site $\\to$ Ala", zorder=3)
    ax_ala.bar(x + w / 2, d_rnd, width=w, yerr=s_rnd, capsize=4, color=C_RAND, alpha=0.85,
               edgecolor="black", linewidth=0.7, error_kw=dict(lw=1.2, ecolor="black"),
               label="Random Non-Site $\\to$ Ala (5 draws)", zorder=3)

    for i in range(len(labels_c)):
        ax_ala.text(x[i] - w / 2, d_act[i] + 0.16, f"{d_act[i]:.2f} ({ratios[i]:.1f}x)",
                    ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=C_CAS)
        ax_ala.text(x[i] + w / 2, d_rnd[i] + s_rnd[i] + 0.16, f"{d_rnd[i]:.2f}",
                    ha="center", va="bottom", fontsize=10.5, color="#444444")

    ax_ala.set_xticks(x)
    ax_ala.set_xticklabels(labels_c, fontsize=10.5)
    ax_ala.set_ylabel("CAS-SAE Drop ($\\Delta$)", fontsize=11.5)
    ax_ala.set_ylim(0, 7.6)
    ax_ala.set_yticks([0, 2, 4, 6])
    ax_ala.grid(axis="y", alpha=0.25, ls="--", lw=0.6, zorder=0)
    ax_ala.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95,
                  fontsize=10.5, borderpad=0.3, columnspacing=1.2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if args.png:
        Path(args.png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.png, dpi=180)
    print(f"Saved {out} ({FIG_W:.2f} x {FIG_H:.2f} in)")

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
    print(f"fig5: text_objs={len(texts)} clipped={clipped} overlaps={overlaps}")


if __name__ == "__main__":
    main()
