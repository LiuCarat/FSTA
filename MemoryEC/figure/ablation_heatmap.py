#!/usr/bin/env python3
"""Four-metric single-column ablation heatmaps with a 2-by-3 numbered key beneath the plots.

Source: results_ablation_refined.xlsx, Ablation / Table II, rows 15–63, columns D–L.
All six ablated settings are included in the revised workbook order.
MemoryEC is retained only as the hidden reference; the Average column is excluded.
Scores are signed absolute-unit differences (percentage points for scores,
original units for SHD), positive values favor the full model. Cell labels
are black, uniformly normal weight, without bold winners.

Run: python ablation_heatmap_key_tight.py
Dependencies: numpy, matplotlib.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import Rectangle

METHODS = ['Direct Query',
 'Shared Memory',
 'Fixed Assignment',
 'w/o Raw Lag',
 'w/o Interaction',
 'Shared Head',
 'MemoryEC']
NETWORKS = ["N1","N2","N3","N4","N5","N6","N7","N8","N9"]
# Each cell stores (reported mean, reported SD), embedded for standalone use.
DATA = {'Precision': [[(0.82, 0.17),
                (0.7, 0.07),
                (0.96, 0.07),
                (0.71, 0.09),
                (0.98, 0.04),
                (0.85, 0.03),
                (0.71, 0.11),
                (0.72, 0.06),
                (0.7, 0.12)],
               [(0.81, 0.02),
                (0.78, 0.09),
                (0.95, 0.08),
                (0.83, 0.12),
                (0.96, 0.04),
                (0.83, 0.1),
                (0.65, 0.04),
                (0.65, 0.1),
                (0.64, 0.2)],
               [(0.81, 0.02),
                (0.74, 0.12),
                (0.9, 0.08),
                (0.71, 0.08),
                (0.97, 0.06),
                (0.89, 0.04),
                (0.72, 0.05),
                (0.69, 0.01),
                (0.79, 0.07)],
               [(0.94, 0.1),
                (0.68, 0.08),
                (1.0, 0.0),
                (0.74, 0.1),
                (1.0, 0.0),
                (0.77, 0.14),
                (0.69, 0.07),
                (0.6, 0.05),
                (0.69, 0.1)],
               [(0.94, 0.1),
                (0.72, 0.03),
                (0.87, 0.12),
                (0.85, 0.07),
                (0.98, 0.03),
                (0.69, 0.12),
                (0.69, 0.14),
                (0.68, 0.07),
                (0.64, 0.06)],
               [(0.9, 0.16),
                (0.87, 0.12),
                (0.93, 0.13),
                (0.72, 0.11),
                (0.97, 0.05),
                (0.9, 0.03),
                (0.8, 0.02),
                (0.73, 0.04),
                (0.68, 0.06)],
               [(0.94, 0.1),
                (0.85, 0.13),
                (0.95, 0.08),
                (0.77, 0.02),
                (1.0, 0.0),
                (0.92, 0.03),
                (0.75, 0.04),
                (0.66, 0.04),
                (0.7, 0.08)]],
 'F1': [[(0.77, 0.13),
         (0.83, 0.05),
         (0.9, 0.06),
         (0.75, 0.04),
         (0.85, 0.05),
         (0.82, 0.02),
         (0.72, 0.08),
         (0.76, 0.05),
         (0.76, 0.06)],
        [(0.76, 0.06),
         (0.85, 0.07),
         (0.87, 0.05),
         (0.77, 0.05),
         (0.83, 0.01),
         (0.82, 0.04),
         (0.71, 0.12),
         (0.73, 0.04),
         (0.71, 0.12)],
        [(0.76, 0.06),
         (0.81, 0.11),
         (0.85, 0.01),
         (0.79, 0.08),
         (0.83, 0.02),
         (0.89, 0.04),
         (0.76, 0.05),
         (0.75, 0.01),
         (0.81, 0.03)],
        [(0.81, 0.02),
         (0.78, 0.06),
         (0.83, 0.0),
         (0.8, 0.02),
         (0.87, 0.02),
         (0.83, 0.07),
         (0.71, 0.03),
         (0.7, 0.01),
         (0.75, 0.06)],
        [(0.81, 0.02),
         (0.82, 0.01),
         (0.86, 0.08),
         (0.78, 0.05),
         (0.84, 0.01),
         (0.79, 0.07),
         (0.7, 0.04),
         (0.74, 0.02),
         (0.74, 0.02)],
        [(0.78, 0.12),
         (0.88, 0.12),
         (0.85, 0.02),
         (0.77, 0.01),
         (0.76, 0.05),
         (0.85, 0.02),
         (0.74, 0.03),
         (0.74, 0.03),
         (0.74, 0.04)],
        [(0.88, 0.04),
         (0.83, 0.09),
         (0.87, 0.05),
         (0.79, 0.04),
         (0.88, 0.0),
         (0.92, 0.02),
         (0.77, 0.07),
         (0.73, 0.03),
         (0.76, 0.04)]],
 'Accuracy': [[(0.87, 0.08),
               (0.85, 0.05),
               (0.93, 0.03),
               (0.89, 0.03),
               (0.94, 0.02),
               (0.95, 0.01),
               (0.87, 0.03),
               (0.92, 0.02),
               (0.92, 0.03)],
              [(0.87, 0.03),
               (0.88, 0.06),
               (0.92, 0.03),
               (0.91, 0.01),
               (0.93, 0.01),
               (0.95, 0.02),
               (0.87, 0.03),
               (0.89, 0.03),
               (0.89, 0.08)],
              [(0.87, 0.03),
               (0.85, 0.09),
               (0.9, 0.0),
               (0.9, 0.04),
               (0.93, 0.01),
               (0.97, 0.01),
               (0.88, 0.02),
               (0.91, 0.0),
               (0.94, 0.01)],
              [(0.9, 0.0),
               (0.82, 0.06),
               (0.9, 0.0),
               (0.9, 0.02),
               (0.95, 0.01),
               (0.94, 0.03),
               (0.87, 0.0),
               (0.88, 0.01),
               (0.92, 0.03)],
              [(0.9, 0.0),
               (0.85, 0.0),
               (0.9, 0.05),
               (0.91, 0.02),
               (0.93, 0.01),
               (0.91, 0.05),
               (0.87, 0.03),
               (0.9, 0.02),
               (0.91, 0.01)],
              [(0.88, 0.06),
               (0.92, 0.08),
               (0.9, 0.0),
               (0.89, 0.02),
               (0.91, 0.01),
               (0.96, 0.01),
               (0.89, 0.01),
               (0.91, 0.01),
               (0.92, 0.02)],
              [(0.93, 0.03),
               (0.88, 0.03),
               (0.92, 0.03),
               (0.91, 0.01),
               (0.95, 0.0),
               (0.98, 0.01),
               (0.89, 0.02),
               (0.9, 0.01),
               (0.92, 0.02)]],
 'SHD': [[(2.67, 1.53),
          (3.0, 1.0),
          (1.33, 0.58),
          (10.33, 2.52),
          (1.25, 0.43),
          (2.67, 0.29),
          (4.0, 1.0),
          (4.67, 0.88),
          (5.89, 2.41)],
         [(2.67, 0.58),
          (2.33, 1.15),
          (1.67, 0.58),
          (8.33, 1.15),
          (1.42, 0.14),
          (2.83, 1.04),
          (4.0, 0.87),
          (5.89, 1.5),
          (7.89, 5.67)],
         [(2.67, 0.58),
          (3.0, 1.73),
          (2.0, 0.0),
          (9.0, 3.61),
          (1.42, 0.14),
          (1.67, 0.58),
          (3.5, 0.5),
          (5.22, 0.19),
          (4.11, 0.84)],
         [(2.0, 0.0),
          (3.67, 1.15),
          (2.0, 0.0),
          (8.67, 2.08),
          (1.08, 0.14),
          (3.33, 1.61),
          (4.0, 0.0),
          (6.67, 0.67),
          (6.0, 1.86)],
         [(2.0, 0.0),
          (3.0, 0.0),
          (2.0, 1.0),
          (7.67, 1.53),
          (1.33, 0.14),
          (4.83, 2.84),
          (4.0, 1.0),
          (5.33, 0.88),
          (6.44, 1.07)],
         [(2.33, 1.15),
          (1.67, 1.53),
          (2.0, 0.0),
          (9.67, 2.08),
          (1.83, 0.29),
          (2.17, 0.29),
          (3.33, 0.29),
          (5.0, 0.67),
          (6.0, 1.2)],
         [(1.33, 0.58),
          (2.33, 0.58),
          (1.67, 0.58),
          (8.0, 1.0),
          (1.0, 0.0),
          (1.33, 0.29),
          (3.33, 0.58),
          (5.67, 0.58),
          (5.67, 1.45)]]}

# Same muted blue-white-orange gradient as the uploaded reference.
CMAP = LinearSegmentedColormap.from_list(
    "ablation_blue_white_orange",
    ["#4195AE", "#B5D0DB", "#FAF9F5", "#F8D0BA", "#EA966F"], N=256)
SPECS = [
    ("Precision", "↑", (0.60, 1.00), [0.60,0.80,1.00], 25),
    ("F1", "↑", (0.70, 0.95), [0.70,0.85,0.95], 15),
    ("Accuracy", "↑", (0.80, 1.00), [0.80,0.90,1.00], 8),
    ("SHD", "↓", (0, 12), [0,6,12], 4),
]


def delta(v, direction, metric):
    if direction == "↓":
        return np.round(v-v[-1,:], 2)
    return np.rint(100*(v[-1,:]-v)).astype(int)


def plot_key(ax):
    """Bottom dashed box with the six settings arranged in two rows and three columns."""
    ax.set_axis_off()
    ax.add_patch(Rectangle((0.001, 0.005), 0.998, 0.99, transform=ax.transAxes,
                           facecolor="none", edgecolor="#626E73",
                           linewidth=0.85, linestyle=(0, (4, 2))))
    for i, method in enumerate(METHODS[:-1]):
        r, c = divmod(i, 3)
        x = 0.027 + c/3
        y = 0.73 - r*0.46
        ax.text(x, y, f"({i+1})  {method}", transform=ax.transAxes,
                fontsize=11.0, ha="left", va="center", color="black")


def draw(output_dir, signed):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titleweight": "semibold", "axes.edgecolor": "#5C666A",
        "axes.linewidth": 0.75, "xtick.color": "black", "ytick.color": "black",
        "text.color": "black", "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    # Four equal heatmaps; the compact settings key spans both columns beneath them.
    fig = plt.figure(figsize=(7.8, 6.65), facecolor="white")
    outer = fig.add_gridspec(2, 2, left=0.045, right=0.988, top=0.925,
                             bottom=0.205, wspace=0.13, hspace=0.30)
    # Move the key closer to the lower color bars and reduce its row spacing.
    # The heatmaps, colors, fonts and panel positions are unchanged.
    plot_key(fig.add_axes([0.045, 0.090, 0.943, 0.075]))
    rows, cols = len(METHODS)-1, len(NETWORKS)

    for k, (metric, direction, bounds, ticks, span) in enumerate(SPECS):
        slot = outer[k//2,k%2].subgridspec(2,1, height_ratios=[6,0.24], hspace=0.15)
        ax = fig.add_subplot(slot[0])
        raw = np.asarray(DATA[metric], dtype=float)[:,:,0]
        assert raw.shape == (len(METHODS),len(NETWORKS))
        if signed:
            values = delta(raw, direction, metric)[:-1,:]
            cmap = CMAP  # Warm positive values always favor the full model.
            norm = TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span)
            cb_ticks = [-span,0,span]
            title = f"Δ {metric}" if metric=="SHD" else f"Δ {metric} (pp)"
        else:
            values = raw[:-1,:]
            cmap = CMAP.reversed() if direction=="↓" else CMAP
            norm = Normalize(*bounds)
            cb_ticks = ticks
            title = f"{metric} {direction}"

        mesh=ax.pcolormesh(np.arange(cols+1),np.arange(rows+1),values,
                           shading="flat",cmap=cmap,norm=norm,
                           edgecolors="white",linewidth=0.55)
        ax.set_xlim(0,cols); ax.set_ylim(rows,0)
        ax.set_title(title, fontsize=12.5, pad=16)
        ax.set_xticks(np.arange(cols)+0.5, NETWORKS)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x",length=0,pad=3,labelsize=9)
        ax.set_yticks(np.arange(rows)+0.5,[f"({i+1})" for i in range(rows)])
        ax.tick_params(axis="y",length=0,pad=3,labelsize=9.1)
        # Thin group separators between memory, query, and decoder variants.
        for y in (3,5):
            ax.axhline(y,color="#8C9CA2",linewidth=0.8)

        for r in range(rows):
            for c in range(cols):
                p=values[r,c]
                if signed:
                    if metric=="SHD":
                        label="0" if abs(p)<1e-10 else f"{p:.2f}"
                    else:
                        label="0" if p==0 else f"{int(p):+d}"
                else:
                    label=f"{p:.2f}"
                # Preserve 2-decimal SHD values without crossing cell borders.
                fontsize=(9.2 if len(label)>=5 else
                          10.1 if len(label)==4 else 10.8)
                if signed and metric=="SHD":
                    fontsize=min(fontsize,9.5) if len(label)>=4 else fontsize
                ax.text(c+0.5,r+0.5,label,ha="center",va="center",
                        fontsize=fontsize,color="black",
                        fontweight="normal")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.65)
        cb_ax=fig.add_subplot(slot[1])
        cb=fig.colorbar(mesh,cax=cb_ax,orientation="horizontal",ticks=cb_ticks)
        if signed:
            cb.ax.set_xticklabels([f"{-span:g}","0",f"+{span:g}"])
        else:
            cb.ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f" if metric=="SHD" else "%.2f"))
        cb.ax.tick_params(labelsize=8.5,length=2.1,width=0.6,pad=1.8)
        cb.outline.set_linewidth(0.6)

    output_dir.mkdir(parents=True,exist_ok=True)
    stem="ablation_heatmap_key_tight" if signed else "ablation_heatmap_key_tight_raw"
    fig.savefig(output_dir/f"{stem}.png",dpi=300,bbox_inches="tight",pad_inches=0.055,
                facecolor="white")
    fig.savefig(output_dir/f"{stem}.pdf",bbox_inches="tight",pad_inches=0.055,
                facecolor="white")
    if plt.get_backend().lower()!="agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["delta","raw","both"],default="delta")
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    for mode in (["delta","raw"] if args.mode=="both" else [args.mode]):
        draw(args.output_dir, mode=="delta")
