#!/usr/bin/env python3
"""Double-column horizontal memory-analysis figure for MemoryEC: combined luminous palette.

Source: 1. results.xlsx, Memory Analysis:
(a) A3:D10, F3:I10; (b) A17:D22; (c) A30:I56.
Representative checkpoint: Seed 2024 / Fold 2, held-out network N2.

Data are embedded at the supplied precision. Stacked proportions are
normalized only for geometry to compensate for rounding in reported
retrieval weights; numerical labels retain the original weights.
Very small stacked segments are deliberately not labeled at single-column
size. Missing reciprocal samples are explicitly hatched as N/A.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ORGANIZATION = [[0.10845592617988586, 0.4292468726634979, 0.4622972905635834],
 [0.8047170042991638, 0.10142821818590164, 0.09385478496551514],
 [0.11019894480705261, 0.34004560112953186, 0.5497555136680603],
 [0.09526645392179489, 0.34562113881111145, 0.5591124296188354],
 [0.09778924286365509, 0.34922003746032715, 0.552990734577179],
 [0.1307067573070526, 0.28755316138267517, 0.5817400813102722],
 [0.09938343614339828, 0.36310315132141113, 0.5375134348869324],
 [0.0989152193069458, 0.39771926403045654, 0.5033655166625977],
 [0.21596328914165497, 0.301453173160553, 0.48258355259895325],
 [0.09444170445203781, 0.34057265520095825, 0.5649856925010681],
 [0.07061031460762024, 0.1704483926296234, 0.7589412927627563],
 [0.08377254754304886, 0.42099612951278687, 0.4952313005924225],
 [0.09349144995212555, 0.37029600143432617, 0.5362126231193542],
 [0.0712672546505928, 0.8279711604118347, 0.10076157748699188],
 [0.09183468669652939, 0.2712676227092743, 0.6368977427482605],
 [0.0825151726603508, 0.6879891753196716, 0.22949567437171936]]
N2_RETRIEVAL = [[0.603, 0.325, 0.064],
 [0.085, 0.039, 0.82],
 [0.271, 0.578, 0.032],
 [0.003, 0.0031, 0.008100000000000001],
 [0.01, 0.017, 0.0049],
 [0.027000000000000003, 0.038, 0.071]]
CROSS_NETWORK = {'Null': [[0.7190000000000001,
           0.008100000000000001,
           0.24100000000000002,
           0.0025,
           0.013999999999999999,
           0.016],
          [0.603, 0.085, 0.271, 0.003, 0.01, 0.027000000000000003],
          [0.7240000000000001, 0.0039000000000000003, 0.24, 0.0025, 0.013999999999999999, 0.016],
          [0.8029999999999999, 0.0022, 0.147, 0.0025, 0.028999999999999998, 0.016],
          [0.865, 0.003, 0.05, 0.012, 0.040999999999999995, 0.027999999999999997],
          [0.8340000000000001,
           0.0039000000000000003,
           0.07200000000000001,
           0.013000000000000001,
           0.051,
           0.026000000000000002],
          [0.856, 0.0021, 0.08, 0.0077, 0.035, 0.019],
          [0.8340000000000001, 0.0018, 0.099, 0.0042, 0.043, 0.018000000000000002],
          [0.818, 0.002, 0.11800000000000001, 0.0037, 0.042, 0.017]],
 'Directed': [[0.239, 0.036000000000000004, 0.647, 0.0037, 0.033, 0.040999999999999995],
              [0.325, 0.039, 0.578, 0.0031, 0.017, 0.038],
              [0.373, 0.011000000000000001, 0.547, 0.0034999999999999996, 0.03, 0.035],
              [0.49700000000000005, 0.012, 0.37200000000000005, 0.0038, 0.075, 0.040999999999999995],
              [0.057, 0.013000000000000001, 0.402, 0.008, 0.39799999999999996, 0.122],
              [0.065, 0.024, 0.517, 0.005699999999999999, 0.304, 0.084],
              [0.10800000000000001, 0.024, 0.498, 0.02, 0.215, 0.135],
              [0.135, 0.023, 0.541, 0.011000000000000001, 0.17800000000000002, 0.113],
              [0.11, 0.031, 0.5660000000000001, 0.013000000000000001, 0.159, 0.122]],
 'Reciprocal': [[0.0011, 0.9259999999999999, 0.0042, 0.0068000000000000005, 0.0017000000000000001, 0.06],
                [0.064, 0.82, 0.032, 0.008100000000000001, 0.0049, 0.071],
                [0.013000000000000001, 0.7170000000000001, 0.168, 0.0074, 0.0089, 0.086],
                [0.081, 0.41100000000000003, 0.373, 0.012, 0.015, 0.106],
                [0.05, 0.171, 0.039, 0.575, 0.015, 0.149],
                [0.19,
                 0.40399999999999997,
                 0.059000000000000004,
                 0.13699999999999998,
                 0.07400000000000001,
                 0.13699999999999998],
                [None, None, None, None, None, None],
                [None, None, None, None, None, None],
                [None, None, None, None, None, None]]}

RELATIONS = ["Null", "Directed", "Reciprocal"]
SLOTS = ["M2", "M11", "M14", "M15", "M16", "Other"]
# (a,b) keep palette 02. Panel (c) combines the relation colors of
# palettes 01 and 02; Other uses a lighter, more neutral blue to avoid
# confusion with the M2 blue. Experimental data are unchanged.
PALETTES = {"combined": {
    "relations": ["#C6E2FB", "#EDC3CB", "#DAE7C7"],
    "slots": ["#BBD8F2", "#C6E0C6", "#FDD4C2", "#EDC3CB", "#DAE7C7", "#E7EDF3"],
}}
EDGE = "#6C7685"
GRID = "#E4E8EC"
INK = "#273445"

def style_axis(ax, x=False, y=True):
    ax.set_axisbelow(True)
    if x: ax.grid(axis="x", color=GRID, linewidth=.65, zorder=0)
    if y: ax.grid(axis="y", color=GRID, linewidth=.65, zorder=0)
    for sp in ax.spines.values():
        sp.set_color(EDGE)
        sp.set_linewidth(.75)
        sp.set_visible(True)
    ax.tick_params(axis="both", colors=INK, length=2.8, width=.75, pad=2.5)

def bar_stack(ax, arr, keys, colors, labels, min_label=18, missing=None):
    arr=np.asarray(arr,dtype=float)
    n=len(labels)
    if missing is None: missing=np.zeros(n,dtype=bool)
    safe=np.where(np.isnan(arr),0,arr)
    sums=safe.sum(axis=1,keepdims=True)
    geometry=np.divide(safe,sums,out=np.zeros_like(safe),where=sums>0)*100
    raw=100*safe
    xs=np.arange(n)
    bottom=np.zeros(n)
    for j,key in enumerate(keys):
        ax.bar(xs,geometry[:,j],width=.79,bottom=bottom,color=colors[key],
               edgecolor="white",linewidth=.45,zorder=2)
        for i in range(n):
            if not missing[i] and raw[i,j]>=min_label:
                ax.text(i,bottom[i]+geometry[i,j]/2,f"{raw[i,j]:.1f}",
                        ha="center",va="center",color="#172331",fontsize=9.2,zorder=3)
        bottom+=geometry[:,j]
    for i in np.flatnonzero(missing):
        ax.add_patch(Rectangle((i-.395,0),.79,100,facecolor="#F4F6F6",
                               edgecolor="#C9D2D4",linewidth=.55,hatch="///",zorder=2))
        ax.text(i,50,"N/A",ha="center",va="center",rotation=90,color="#78868B",
                fontsize=8.2,zorder=3)
    ax.set_xlim(-.58,n-.42);ax.set_ylim(0,100)
    ax.set_xticks(xs,labels)
    ax.set_yticks([0,50,100],["0%","50%","100%"])
    ax.tick_params(axis="x",labelsize=10.0,length=2)
    ax.tick_params(axis="y",labelsize=9.8)
    style_axis(ax)

def caption(fig,x,y,text):
    fig.text(x,y,text,ha="center",va="center",color=INK,fontsize=12.0,
             fontweight="normal")

def draw(output_dir, palette_name):
    palette = PALETTES[palette_name]
    REL_COLORS = dict(zip(RELATIONS, palette["relations"]))
    SLOT_COLORS = dict(zip(SLOTS, palette["slots"]))
    plt.rcParams.update({
        "font.family":"DejaVu Sans","font.size":11,"text.color":INK,
        "axes.labelsize":11,"axes.edgecolor":EDGE,"pdf.fonttype":42,
        "ps.fonttype":42,"hatch.linewidth":.45,
    })
    fig=plt.figure(figsize=(12.8,4.55),facecolor="white")
    # Three major panels in a single horizontal row, with aligned captions.
    # Give the cross-network section more width, as it has nine network columns.
    l1,w1=.055,.265
    l2,w2=.382,.235
    l3,w3=.690,.300
    caption(fig,l1+w1/2,.0245,"(a) Relation specialization of memory slots")
    caption(fig,l2+w2/2,.0245,"(b) Selective retrieval on unseen N2")
    caption(fig,l3+w3/2,.0245,"(c) Retrieval patterns across networks")
    # The first two panels use the same relation palette; the slot legend is distinct.
    handles=[Patch(facecolor=REL_COLORS[r],edgecolor="none",label=r) for r in RELATIONS]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.337,.930),
               ncol=3,frameon=False,fontsize=10.8,handlelength=1.30,
               handletextpad=.42,columnspacing=1.18,borderaxespad=0)

    org=np.asarray(ORGANIZATION,dtype=float)
    for i,y in enumerate([.532,.149]):
        ax=fig.add_axes([l1,y,w1,.326])
        bar_stack(ax,org[8*i:8*i+8],RELATIONS,REL_COLORS,
                  [f"M{k}" for k in range(8*i+1,8*i+9)],min_label=16)
        ax.set_yticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
    fig.text(.014,.505,"Assignment weight",rotation=90,ha="center",va="center",
             fontsize=11)

    # (b) Group the three relation-specific weights for each memory slot.
    # Horizontal orientation leaves room for all eighteen exact displayed means.
    ax=fig.add_axes([l2,.149,w2,.709])
    bdata=np.asarray(N2_RETRIEVAL,dtype=float)*100
    yy=np.arange(len(SLOTS),dtype=float)*3.75
    for j,relation in enumerate(RELATIONS):
        vals=bdata[:,j]
        pos=yy+j-1
        ax.barh(pos,vals,height=.83,color=REL_COLORS[relation],
                edgecolor="white",linewidth=.35,zorder=2)
        for p,v in zip(pos,vals):
            label=f"{v:.2f}" if v<1 else f"{v:.1f}"
            if v>=83:
                ax.text(v-1.5,p,label,ha="right",va="center",fontsize=9.7,color=INK)
            else:
                ax.text(v+1.7,p,label,ha="left",va="center",fontsize=9.7,color=INK)
    ax.set_xlim(0,100); ax.set_ylim(yy[-1]+1.65,-1.65)
    ax.set_yticks(yy,SLOTS)
    ax.set_xticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
    ax.set_xlabel("Retrieval weight",labelpad=4)
    ax.tick_params(axis="y",labelsize=10.2,length=0)
    ax.tick_params(axis="x",labelsize=9.8)
    style_axis(ax,x=True,y=False)

    # (c) Three relation rows across the same nine networks, common x axis.
    slot_handles=[Patch(facecolor=SLOT_COLORS[slot],edgecolor="none",label=slot)
                  for slot in SLOTS]
    fig.legend(handles=slot_handles,loc="upper center",bbox_to_anchor=(.844,.930),
               ncol=6,frameon=False,fontsize=9.2,handlelength=1.0,
               handletextpad=.32,columnspacing=.65,borderaxespad=0)
    net_labels=[f"N{i}" for i in range(1,10)]
    # Split types are identified by prefix dots; network text stays neutral.
    split_colors={"Train":"#426B91", "Test":"#BC5369", "Validation":"#45846D"}
    splits=["Train","Test","Validation","Validation","Train","Train","Train","Train","Train"]
    split_handles=[
        Line2D([], [], marker="o", linestyle="None", color="none",
               markerfacecolor=color, markeredgecolor="none", markersize=5.6,
               label=label)
        for label,color in split_colors.items()
    ]
    # The network-role legend occupies the open space below panel (c).
    fig.legend(handles=split_handles,loc="center",bbox_to_anchor=(.844,.082),
               frameon=False,ncol=3,fontsize=9.2,handlelength=.8,
               handletextpad=.35,columnspacing=1.1,borderaxespad=0)
    for j,(relation,y) in enumerate(zip(RELATIONS,[.646,.398,.150])):
        ax=fig.add_axes([l3,y,w3,.212])
        values=np.array(CROSS_NETWORK[relation],dtype=float)
        missing=np.isnan(values).all(axis=1)
        bar_stack(ax,values,SLOTS,SLOT_COLORS,net_labels,min_label=20,
                  missing=missing)
        ax.set_ylabel(relation,labelpad=4,fontsize=10.0)
        if j<2: ax.tick_params(axis="x",labelbottom=False)
        else:
            # Anchor one pair of annotations to each network tick.
            # Fixed point offsets keep the circle and number aligned in PNG/PDF.
            ax.set_xticklabels([""]*len(net_labels))
            for i,(label,split) in enumerate(zip(net_labels,splits)):
                ax.annotate("●",xy=(i,0),xycoords=ax.get_xaxis_transform(),
                            xytext=(-7.8,-9.0),textcoords="offset points",
                            ha="center",va="center",fontsize=7.4,
                            color=split_colors[split],annotation_clip=False,
                            clip_on=False)
                ax.annotate(label,xy=(i,0),xycoords=ax.get_xaxis_transform(),
                            xytext=(3.6,-9.0),textcoords="offset points",
                            ha="center",va="center",fontsize=10.0,
                            color=INK,annotation_clip=False,clip_on=False)
    output_dir.mkdir(parents=True,exist_ok=True)
    stem="memory_analysis_paper_compact"
    fig.savefig(output_dir/(stem+".png"),dpi=350,bbox_inches="tight",
                pad_inches=.055,facecolor="white")
    fig.savefig(output_dir/(stem+".pdf"),bbox_inches="tight",pad_inches=.055,facecolor="white")
    if plt.get_backend().lower()!="agg":plt.show()
    plt.close(fig)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    draw(args.output_dir, "combined")
