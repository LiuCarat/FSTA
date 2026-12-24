#!/usr/bin/env python3
"""MemoryEC sensitivity: classification performance and structural recovery.

Source: the prior sensitivity lineplot data from the Sensitivity worksheet,
Table I (capacity K) and Table VI (threshold ratio eta).
All reported means and sample standard deviations are retained. Shading is
mean ± SD; stars indicate the best mean (minimum for SHD).
Capacity is plotted on a log2 x-axis so doubling has equal spacing.

Run: python sensitivity_grouped_single_tight.py
Dependencies: numpy, matplotlib.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FormatStrFormatter

DATA = {'capacity': {'x': [4, 8, 16, 32, 64],
              'Precision': [(0.76, 0.01), (0.81, 0.03), (0.84, 0.02), (0.79, 0.02), (0.79, 0.02)],
              'Recall': [(0.81, 0.02), (0.81, 0.03), (0.85, 0.05), (0.83, 0.01), (0.83, 0.03)],
              'F1': [(0.76, 0.0), (0.8, 0.03), (0.83, 0.02), (0.8, 0.01), (0.79, 0.02)],
              'Accuracy': [(0.88, 0.0), (0.91, 0.02), (0.92, 0.01), (0.9, 0.0), (0.9, 0.01)],
              'SHD': [(4.45, 0.12), (3.9, 0.55), (3.37, 0.29), (3.86, 0.23), (4.13, 0.34)]},
 'threshold': {'x': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
               'Precision': [(0.41, 0.0),
                             (0.53, 0.01),
                             (0.63, 0.02),
                             (0.72, 0.02),
                             (0.84, 0.02),
                             (0.91, 0.0),
                             (0.94, 0.01),
                             (0.96, 0.01),
                             (0.97, 0.01)],
               'Recall': [(0.98, 0.0),
                          (0.97, 0.0),
                          (0.96, 0.0),
                          (0.89, 0.03),
                          (0.85, 0.05),
                          (0.71, 0.03),
                          (0.55, 0.02),
                          (0.41, 0.02),
                          (0.31, 0.02)],
               'F1': [(0.56, 0.0),
                      (0.67, 0.01),
                      (0.74, 0.01),
                      (0.78, 0.0),
                      (0.83, 0.02),
                      (0.78, 0.02),
                      (0.68, 0.01),
                      (0.55, 0.02),
                      (0.45, 0.01)],
               'Accuracy': [(0.66, 0.01),
                            (0.79, 0.01),
                            (0.85, 0.01),
                            (0.89, 0.0),
                            (0.92, 0.01),
                            (0.91, 0.01),
                            (0.88, 0.0),
                            (0.86, 0.0),
                            (0.84, 0.0)],
               'SHD': [(14.93, 0.99),
                       (9.81, 0.75),
                       (6.65, 0.68),
                       (4.83, 0.1),
                       (3.37, 0.29),
                       (3.39, 0.25),
                       (4.37, 0.17),
                       (5.44, 0.16),
                       (6.24, 0.04)]}}


METRICS = ["Precision", "Accuracy", "F1", "Recall"]
COLORS = {
    "Precision": "#D77B65",
    "Recall": "#B67D98",
    "F1": "#D99A53",
    "Accuracy": "#5B9B83",
    "SHD": "#4195AE",
}
MARKERS = {"Precision":"o", "Accuracy":"s", "F1":"D", "Recall":"^", "SHD":"o"}
SCALES = {"capacity": {"classification": (0.75,0.95,0.05), "structure": (3.0,5.0,0.5)},
          "threshold": {"classification": (0.20,1.00,0.20), "structure": (2.0,18.0,4.0)}}
INK="#273445"; EDGE="#68747B"; GRID="#DDE3E6"

def plot_metric(ax, key, metric):
    xs=np.asarray(DATA[key]["x"],dtype=float)
    mean,sd=np.asarray(DATA[key][metric],dtype=float).T
    color=COLORS[metric]
    ax.fill_between(xs,mean-sd,mean+sd,color=color,alpha=.115,
                    linewidth=0,zorder=1)
    ax.plot(xs,mean,color=color,lw=1.10,marker=MARKERS[metric],
            markersize=2.5,markerfacecolor="white",markeredgecolor=color,
            markeredgewidth=.65,solid_capstyle="round",zorder=3,
            label=metric)
    best_val=mean.min() if metric=="SHD" else mean.max()
    best=np.flatnonzero(np.isclose(mean,best_val,rtol=0,atol=1e-10))
    # The three close classification optima at K=16 require smaller stars
    # than in the former single-metric panels.
    size=18 if key=="capacity" and metric!="SHD" else 27
    ax.scatter(xs[best],mean[best],marker="*",s=size,
               facecolor=color,edgecolor="white",linewidth=.45,
               zorder=4,clip_on=False)

def style_axis(ax,key,kind):
    lo,hi,step=SCALES[key][kind]
    ax.set_ylim(lo,hi)
    ax.set_yticks(np.linspace(lo,hi,round((hi-lo)/step)+1))
    ax.yaxis.set_major_formatter(FormatStrFormatter(
        "%.1f" if kind=="structure" and step<1 else
        "%.0f" if kind=="structure" else "%.2f"))
    xs=np.asarray(DATA[key]["x"],dtype=float)
    if key=="capacity":
        ax.set_xscale("log",base=2)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(3.55,72)
        ax.set_xticks(xs,[str(int(v)) for v in xs])
    else:
        ax.set_xlim(.065,.935)
        ax.set_xticks(xs[::2],[f"{v:.1f}" for v in xs[::2]])
        ax.set_xticks(xs[1::2],minor=True)
        ax.grid(which="minor",axis="x",color="#EBEEF0",lw=.44)
        ax.tick_params(axis="x",which="minor",length=1.7,width=.55)
    ax.set_ylabel("Score" if kind=="classification" else "SHD",labelpad=2.8)
    ax.set_axisbelow(True)
    ax.grid(True,color=GRID,lw=.58)
    ax.tick_params(axis="both",labelsize=7.1,length=2.1,width=.6,pad=2.0)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(EDGE); sp.set_linewidth(.65)
    for metric in (METRICS if kind=="classification" else ["SHD"]):
        mean,sd=np.asarray(DATA[key][metric]).T
        assert (mean-sd).min()>=lo-1e-10 and (mean+sd).max()<=hi+1e-10

def draw(dest):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5,
        "axes.labelsize":8.0,"axes.edgecolor":EDGE,"xtick.color":INK,
        "ytick.color":INK,"text.color":INK,"pdf.fonttype":42,"ps.fonttype":42,
        "mathtext.fontset":"dejavusans"})
    # Exact 3.5-inch single-column page. Both plot columns have equal width.
    fig=plt.figure(figsize=(3.50,3.37),facecolor="white")
    yscale=3.45/3.37
    left,width_l=.142,.340
    right,width_r=.613,.340
    for key,y in zip(["capacity","threshold"],[.550,.125]):
        ax=fig.add_axes([left,y*yscale,width_l,.290*yscale])
        for metric in METRICS:
            plot_metric(ax,key,metric)
        style_axis(ax,key,"classification")
        ax=fig.add_axes([right,y*yscale,width_r,.290*yscale])
        plot_metric(ax,key,"SHD")
        style_axis(ax,key,"structure")
    center_l=left+width_l/2
    center_r=right+width_r/2
    fig.text(center_l,.882*yscale,"Classification Performance",ha="center",
             va="center",fontsize=7.9,fontweight="normal")
    fig.text(center_r,.882*yscale,"Structural Recovery",ha="center",
             va="center",fontsize=7.9,fontweight="normal")
    # One shared top legend saves vertical space and avoids duplicating labels.
    handles=[Line2D([],[],color=COLORS[m],lw=1.10,marker=MARKERS[m],
             markersize=3,markerfacecolor="white",markeredgewidth=.65,label=m)
             for m in METRICS+["SHD"]]
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.53,.934*yscale),
               ncol=5,frameon=False,fontsize=7.0,handlelength=1.15,
               columnspacing=.64,handletextpad=.27,borderaxespad=0)
    fig.text(.53,.468*yscale,r"(a) Influence of memory capacity $K$",ha="center",
             va="center",fontsize=8.1)
    fig.text(.53,.043*yscale,r"(b) Influence of threshold ratio $\eta$",ha="center",
             va="center",fontsize=8.1)
    dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/"sensitivity_grouped_single_tight.pdf",facecolor="white")
    fig.savefig(dest/"sensitivity_grouped_single_tight.png",dpi=450,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent)
    draw(parser.parse_args().output_dir)
