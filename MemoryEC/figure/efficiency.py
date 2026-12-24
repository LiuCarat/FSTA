#!/usr/bin/env python3
"""Single-column bubble chart of efficiency vs F1 (Sanchez dataset).

Coordinates are the reported mean total time and F1. No error bars are
drawn; the sample standard deviations remain in the numerical table.
Bubble area is affine in log10(parameter count in K), not proportional to
the raw parameter count. The two protocols report end-to-end time under
their respective workflows, not single-instance inference latency.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

METHODS = ["FSTA-EC", "F-SRNGC", "Transformer", "ProtoNet", "ACD",
           "Diff-prior", "MemoryEC"]
TIME = np.array([10.13, 114.45, 14.33, 7.77, 65.79, 127.20, 8.60])
TIME_SD = np.array([.16, 8.63, 2.90, .44, 2.01, 16.35, 3.80])
PARAMS = np.array([116.760, 16.400, 14.370, 10.820, 1053.190, 2800.400, 21.540])
F1 = np.array([.609, .692, .491, .388, .384, .533, .826])
GROUPS = ["Within network"]*2 + ["Cross network"]*4 + ["MemoryEC"]
FILL = {"Within network":"#C6E2FB","Cross network":"#DAE7C7","MemoryEC":"#EDC3CB"}
EDGE = {"Within network":"#729DBD","Cross network":"#92AD7E","MemoryEC":"#B96A80"}
INK="#273445"; SPINE="#6C7685"; GRID="#E4E8EC"

def area(p):
    return 20+46*np.log10(np.asarray(p)/10)

def draw(dest):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,
        "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":SPINE,
        "xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42,"ps.fonttype":42})
    # Finished PDF is exactly 3.5 inches wide, appropriate for one paper column.
    fig=plt.figure(figsize=(3.50,2.95),facecolor="white")
    ax=fig.add_axes([.140,.145,.805,.655])
    ax.set_xscale("log")
    ax.set_xlim(5,200)
    ticks=[5,10,20,50,100,200]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(x) for x in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(.30,.90)
    ax.set_yticks(np.arange(.3,.91,.1),[f"{y:.1f}" for y in np.arange(.3,.91,.1)])
    ax.set_xlabel("Total time (min)",fontsize=8.5,labelpad=4)
    ax.set_ylabel("F1",fontsize=9,labelpad=4)
    ax.set_axisbelow(True)
    ax.grid(True,color=GRID,lw=.55)
    for sp in ax.spines.values():
        sp.set_color(SPINE);sp.set_linewidth(.72);sp.set_visible(True)
    ax.tick_params(length=2.5,width=.65,pad=2.5,labelsize=7.8)
    for i,g in enumerate(GROUPS):
        ax.scatter(TIME[i],F1[i],s=area(PARAMS[i]),facecolor=FILL[g],edgecolor=EDGE[g],
                   linewidth=1.15 if i==len(METHODS)-1 else .75,zorder=3)
    offsets=[(7,1,"left"),(-6,8,"right"),(5,7,"left"),
             (5,1,"left"),(-7,8,"right"),(-8,9,"right"),(7,7,"left")]
    for i,name in enumerate(METHODS):
        dx,dy,ha=offsets[i]
        ax.annotate(name,(TIME[i],F1[i]),xytext=(dx,dy),textcoords="offset points",
                    ha=ha,va="center",fontsize=8.0 if i==len(METHODS)-1 else 7.4,
                    fontweight="bold" if i==len(METHODS)-1 else "normal",
                    color=EDGE["MemoryEC"] if i==len(METHODS)-1 else INK,zorder=4)
    handles=[Line2D([],[],ls="none",marker="o",markersize=5.5,
                    markerfacecolor=FILL[g],markeredgecolor=EDGE[g],
                    markeredgewidth=.75,label=g) for g in FILL]
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.54,.955),
               ncol=3,frameon=False,fontsize=7.4,handlelength=.8,
               handletextpad=.32,columnspacing=.85,borderaxespad=0)
    # A second compact row provides the marker-size mapping.
    sizes=[10,100,1000,3000]
    size_handles=[Line2D([],[],ls="none",marker="o",markersize=np.sqrt(area(p)),
                          markerfacecolor="#EEF1F3",markeredgecolor="#82909B",
                          markeredgewidth=.7,label=str(p)) for p in sizes]
    fig.text(.14,.875,"Params (K):",ha="left",va="center",fontsize=7.4)
    fig.legend(handles=size_handles,loc="center",bbox_to_anchor=(.665,.875),
               frameon=False,ncol=4,fontsize=7.3,handlelength=1.28,
               handletextpad=.25,columnspacing=.6,borderaxespad=0)
    dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/"efficiency_single_column_final.png",dpi=450,facecolor="white")
    fig.savefig(dest/"efficiency_single_column_final.pdf",facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent)
    draw(ap.parse_args().output_dir)
