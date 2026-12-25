"""MemoryEC panel (c): relation probability composition for three ROI pairs.

Usage:
  python memoryec_panel_c_soft_axes.py MemoryEC_Case_Study_Data.xlsx --outdir .
Dependencies: pandas, openpyxl, numpy, matplotlib.

The six stacked bars are original group means from 'Relation Plot'.
Every segment is annotated with its raw mean (%).
ASD-minus-HC percentage-point differences and adjusted Reciprocal FDR q
are reported in the caption/text rather than crowding the figure.
The third pair does not pass the global-centering sensitivity test.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

INK = "#293B4A"
RELATIONS = ("Null", "Forward", "Reverse", "Reciprocal")
# Light, low-saturation categorical palette, coordinated with A and B.
REL_COLORS = {
    "Null": "#E1E4EB",
    "Forward": "#E9B1C7",
    "Reverse": "#AED0E4",
    "Reciprocal": "#B8D2B2",
}
# Exactly the pair-specific badge colours used in panels A and B.
PAIR_COLORS = {1: "#6B8E5D", 2: "#B36C9B", 3: "#7A67A8"}
REC_INK = "#5D4C7D"
EXPECTED_PAIRS = {
    1: ("Postcentral_L", "Paracentral_Lobule_R"),
    2: ("Temporal_Mid_L", "Temporal_Pole_Mid_R"),
    3: ("Precuneus_R", "Frontal_Med_Orb_R"),
}

def read_relation(path):
    frame = pd.read_excel(path, sheet_name="Relation Plot", header=5)
    frame = frame.dropna(subset=["Pair", "Group"]).copy()
    frame["Pair"] = frame["Pair"].astype(int)
    frame = frame.set_index(["Pair", "Group"], verify_integrity=True).sort_index()
    expected = pd.MultiIndex.from_product([[1, 2, 3], ["ASD", "HC"]],
                                          names=["Pair", "Group"])
    if not frame.index.equals(expected):
        raise ValueError("Unexpected pair/group records in Relation Plot.")
    if not np.allclose(frame[list(RELATIONS)].sum(axis=1), 1, atol=1e-9):
        raise ValueError("Relation probabilities must sum to one per group.")
    if not frame[list(RELATIONS)].ge(0).all().all():
        raise ValueError("Relation probability cannot be negative.")
    for p, expected_roi in EXPECTED_PAIRS.items():
        subset = frame.loc[p]
        if not all(tuple(row) == expected_roi for row in
                   subset[["Source ROI", "Target ROI"]].to_numpy()):
            raise ValueError(f"ROI identity mismatch for pair {p}.")
        if subset["Reciprocal FDR q"].nunique() != 1:
            raise ValueError(f"Inconsistent FDR q values for pair {p}.")
    return frame

def q_label(q):
    if q >= 0.001:
        return rf"$q={q:.4f}$"
    exponent = int(np.floor(np.log10(q)))
    mantissa = q / 10.0**exponent
    return rf"$q={mantissa:.2f}\times10^{{{exponent}}}$"

def render(frame, outdir):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(3.50, 1.65))
    ax = fig.add_axes([.112, .197, .868, .685])
    centers = np.array([0.0, 2.30, 4.60])
    offsets = {"HC": -.405, "ASD": .405}
    width = .66

    # The exact workbook values are plotted directly, without rounding or
    # normalization. Only displayed annotations are rounded.
    for i, pair in enumerate([1, 2, 3]):
        for group in ("HC", "ASD"):
            x = centers[i] + offsets[group]
            bottom = 0.0
            row = frame.loc[(pair, group)]
            for rel in RELATIONS:
                value = float(row[rel]) * 100
                ax.bar(x, value, width, bottom=bottom, color=REL_COLORS[rel],
                       edgecolor="white", linewidth=.35, zorder=3)
                ax.text(x, bottom + value/2, f"{value:.1f}%",
                        ha="center", va="center",
                        color="#151515",
                        fontsize=5.65, fontweight="medium", zorder=4)
                bottom += value

        x = centers[i]
        hc = float(frame.loc[(pair, "HC"), "Reciprocal"])
        asd = float(frame.loc[(pair, "ASD"), "Reciprocal"])
        delta = 100*(asd-hc)
        q = float(frame.loc[(pair, "ASD"), "Reciprocal FDR q"])

        # The numbered badges alone identify the three ROI pairs.
        # Delta and FDR q values are provided in the figure caption/text.
        ax.scatter([x], [-6.7], s=55, c=[PAIR_COLORS[pair]],
                   edgecolors="white", linewidths=.4, clip_on=False, zorder=5)
        ax.text(x, -6.7, str(pair), ha="center", va="center",
                color="white", fontsize=6.4, fontweight="bold", clip_on=False, zorder=6)
        print(f"pair {pair}: HC={hc:.10f} ASD={asd:.10f} delta={delta:.6f} pp q={q:.12g}")

    ax.set_xlim(-.91, 5.51)
    ax.set_ylim(0, 100)
    xticks = [x+offsets[g] for x in centers for g in ("HC","ASD")]
    ax.set_xticks(xticks, ["HC","ASD"]*3)
    ax.set_yticks(np.arange(0,101,20))
    ax.set_ylabel("Relation probability (%)", fontsize=6.4, labelpad=2.5)
    ax.tick_params(axis="x", labelsize=6.2, length=0, pad=3.0)
    ax.tick_params(axis="y", labelsize=6.0, length=2.3, width=.60, color="#273445", pad=2)
    # Axis frame, tick strokes, and grid color sampled from sensitivity.pdf.
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#68747B")
        spine.set_linewidth(.65)
        spine.set_zorder(10)
    ax.grid(axis="y", color="#DDE3E6", linewidth=.58,
            linestyle="-", zorder=0)
    ax.set_axisbelow(True)

    fig.legend(handles=[Patch(facecolor=REL_COLORS[r], edgecolor="none", label=r)
                        for r in RELATIONS],
               loc="upper center", bbox_to_anchor=(.55,.988), ncol=4,
               frameon=False, fontsize=6.2, handlelength=.95,
               handletextpad=.35, columnspacing=.85, borderaxespad=0)
    fig.text(.5,.052,"(c) Relational pattern analysis", ha="center", va="center",
             fontsize=6.8, color=INK)
    outdir.mkdir(parents=True,exist_ok=True)
    fig.savefig(outdir/"memoryec_panel_c_soft_axes.pdf", dpi=600)
    fig.savefig(outdir/"memoryec_panel_c_soft_axes.png", dpi=600)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--outdir", type=Path, default=Path("."))
    args = parser.parse_args()
    render(read_relation(args.workbook), args.outdir)
