#!/usr/bin/env python3
"""Grouped normalized heatmap of network-wise memory-capacity sensitivity.

Source: results_ablation_refined.xlsx, Sensitivity, rows 12–20,
network-wise Precision (I:M), Recall (P:T), F1 (B:F), Accuracy (W:AA),
Displayed numbers are the reported means.
Colors represent per-network, per-metric min–max normalized means across
five memory capacities (0 = minimum, 1 = maximum). Raw means are
annotated in the cells, with tied best values also bold.
If all five values are identical, their colors are neutral (0.5).
All four displayed metrics are maximized.

Run: python sensitivity_network_normalized.py
Dependencies: numpy, matplotlib.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable

DATA = {'Precision': [[(0.87, 0.12), (0.93, 0.12), (0.94, 0.1), (0.93, 0.12), (0.88, 0.11)],
               [(0.62, 0.02), (0.78, 0.15), (0.85, 0.13), (0.71, 0.06), (0.7, 0.06)],
               [(0.9, 0.08), (0.95, 0.08), (0.95, 0.08), (0.95, 0.08), (1.0, 0.0)],
               [(0.78, 0.14), (0.74, 0.17), (0.77, 0.02), (0.77, 0.03), (0.74, 0.04)],
               [(0.96, 0.03), (0.97, 0.06), (1.0, 0.0), (0.94, 0.1), (0.98, 0.04)],
               [(0.88, 0.08), (0.86, 0.02), (0.92, 0.03), (0.83, 0.1), (0.85, 0.07)],
               [(0.57, 0.01), (0.66, 0.15), (0.75, 0.04), (0.65, 0.04), (0.68, 0.09)],
               [(0.64, 0.12), (0.7, 0.09), (0.66, 0.04), (0.6, 0.07), (0.71, 0.09)],
               [(0.62, 0.01), (0.73, 0.02), (0.7, 0.08), (0.74, 0.09), (0.58, 0.03)]],
 'Recall': [[(0.67, 0.0), (0.78, 0.1), (0.83, 0.0), (0.72, 0.1), (0.78, 0.1)],
            [(0.86, 0.14), (0.9, 0.08), (0.86, 0.25), (0.95, 0.08), (0.9, 0.08)],
            [(0.81, 0.08), (0.81, 0.08), (0.81, 0.08), (0.81, 0.08), (0.86, 0.0)],
            [(0.82, 0.11), (0.67, 0.08), (0.82, 0.11), (0.77, 0.08), (0.7, 0.21)],
            [(0.73, 0.03), (0.78, 0.03), (0.8, 0.0), (0.75, 0.05), (0.77, 0.03)],
            [(0.92, 0.07), (0.9, 0.07), (0.92, 0.04), (0.9, 0.07), (0.88, 0.0)],
            [(0.81, 0.1), (0.81, 0.05), (0.89, 0.13), (0.89, 0.13), (0.89, 0.05)],
            [(0.83, 0.09), (0.8, 0.08), (0.84, 0.04), (0.85, 0.04), (0.78, 0.1)],
            [(0.87, 0.03), (0.88, 0.02), (0.86, 0.02), (0.86, 0.05), (0.9, 0.03)]],
 'F1': [[(0.75, 0.04), (0.85, 0.1), (0.88, 0.04), (0.81, 0.09), (0.82, 0.09)],
        [(0.72, 0.06), (0.83, 0.12), (0.83, 0.09), (0.82, 0.06), (0.79, 0.07)],
        [(0.85, 0.01), (0.87, 0.05), (0.87, 0.05), (0.87, 0.05), (0.92, 0.0)],
        [(0.79, 0.05), (0.69, 0.05), (0.79, 0.04), (0.77, 0.05), (0.71, 0.13)],
        [(0.83, 0.02), (0.86, 0.02), (0.88, 0.0), (0.83, 0.07), (0.85, 0.03)],
        [(0.89, 0.02), (0.87, 0.04), (0.92, 0.02), (0.85, 0.04), (0.86, 0.04)],
        [(0.65, 0.04), (0.69, 0.1), (0.77, 0.07), (0.73, 0.06), (0.75, 0.06)],
        [(0.7, 0.05), (0.74, 0.04), (0.73, 0.03), (0.7, 0.06), (0.72, 0.03)],
        [(0.71, 0.01), (0.79, 0.01), (0.76, 0.04), (0.79, 0.06), (0.7, 0.03)]],
 'Accuracy': [[(0.87, 0.03), (0.92, 0.06), (0.93, 0.03), (0.9, 0.05), (0.9, 0.05)],
              [(0.77, 0.03), (0.87, 0.1), (0.88, 0.03), (0.85, 0.05), (0.83, 0.06)],
              [(0.9, 0.0), (0.92, 0.03), (0.92, 0.03), (0.92, 0.03), (0.95, 0.0)],
              [(0.91, 0.03), (0.87, 0.03), (0.91, 0.01), (0.9, 0.02), (0.89, 0.04)],
              [(0.93, 0.01), (0.94, 0.01), (0.95, 0.0), (0.93, 0.03), (0.94, 0.01)],
              [(0.96, 0.02), (0.96, 0.01), (0.98, 0.01), (0.96, 0.02), (0.96, 0.01)],
              [(0.83, 0.0), (0.86, 0.05), (0.89, 0.02), (0.87, 0.02), (0.88, 0.03)],
              [(0.88, 0.03), (0.91, 0.02), (0.9, 0.01), (0.88, 0.03), (0.9, 0.02)],
              [(0.9, 0.01), (0.94, 0.0), (0.92, 0.02), (0.93, 0.02), (0.89, 0.01)]]}
METRICS = ["Precision", "Recall", "F1", "Accuracy"]
CAPACITIES = [4, 8, 16, 32, 64]
NETWORKS = [f"N{i}" for i in range(1,10)]
# A continuous muted sequential blue palette preserves the previous visual style.
COLORS = ["#79B0C1", "#A8CCD6", "#C9DFE4", "#E2ECEE", "#F7F9F8"]
ACCENT = "#D58F71"
CMAP = LinearSegmentedColormap.from_list("capacity_minmax", COLORS[::-1], N=256)
NORM = Normalize(vmin=0.0, vmax=1.0)

def normalize_within_network(means):
    values = np.asarray(means, dtype=float)
    low = values.min(axis=1, keepdims=True)
    high = values.max(axis=1, keepdims=True)
    span = high - low
    scaled = np.divide(values-low, span,
                       out=np.full_like(values, 0.5), where=span>1e-12)
    return scaled

def draw(output_dir):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titleweight": "semibold", "axes.titlesize": 13.5,
        "axes.edgecolor": "#71848B", "axes.linewidth": 0.75,
        "xtick.color": "#243238", "ytick.color": "#243238",
        "text.color": "#243238", "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1,4, figsize=(11.8,4.2), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.045, right=0.905, bottom=0.055, top=0.835, wspace=0.075)
    for i, (metric, ax) in enumerate(zip(METRICS, axes)):
        means = np.asarray(DATA[metric], dtype=float)[:,:,0]
        assert means.shape == (len(NETWORKS), len(CAPACITIES))
        scaled = normalize_within_network(means)
        best = np.isclose(means, means.max(axis=1,keepdims=True),rtol=0,atol=1e-12)
        ax.pcolormesh(np.arange(6), np.arange(10), scaled, cmap=CMAP, norm=NORM,
                      shading="flat", edgecolors="#FFFFFF", linewidth=0.85)
        ax.set_xlim(0,5); ax.set_ylim(9,0)
        ax.set_xticks(np.arange(5)+.5, [str(k) for k in CAPACITIES])
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=5, labelsize=11)
        ax.set_yticks(np.arange(9)+.5, NETWORKS)
        ax.tick_params(axis="y", length=0, pad=5, labelsize=11, labelleft=i==0)
        ax.set_title(metric + (" ↓" if metric=="SHD" else " ↑"), pad=25)
        # Distinguish the default capacity with a narrow muted coral frame.
        ax.add_patch(Rectangle((2.025,.025),.95,8.95,fill=False,
                               edgecolor=ACCENT,linewidth=1.55,zorder=4))
        ax.get_xticklabels()[2].set_color(ACCENT)
        ax.get_xticklabels()[2].set_fontweight("semibold")
        for r in range(9):
            for c in range(5):
                ax.text(c+.5,r+.5,f"{means[r,c]:.2f}",ha="center",va="center",
                        fontsize=10.6 if means[r,c]<10 else 10.0,
                        fontweight="bold" if best[r,c] else "normal",color="#18282F",zorder=3)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.75)
    # Shared vertical 0–1 scale, aligned to the heatmap height.
    cax=fig.add_axes([.921,.055,.017,.780])
    cb=fig.colorbar(ScalarMappable(norm=NORM,cmap=CMAP),cax=cax,
                    orientation="vertical",ticks=np.linspace(0,1,6))
    cb.ax.set_yticklabels([f"{v:.1f}" for v in np.linspace(0,1,6)])
    cb.ax.tick_params(labelsize=10.5,length=2,pad=4,width=.6)
    cb.outline.set_linewidth(.65)
    output_dir.mkdir(parents=True,exist_ok=True)
    stem="sensitivity_network_normalized"
    fig.savefig(output_dir/(stem+".png"),dpi=300,bbox_inches="tight",
                pad_inches=.07,facecolor="white")
    fig.savefig(output_dir/(stem+".pdf"),bbox_inches="tight",
                pad_inches=.07,facecolor="white")
    if plt.get_backend().lower()!="agg":plt.show()
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent)
    draw(parser.parse_args().output_dir)
