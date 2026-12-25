"""MemoryEC case study: finalized panel (a), Robust EC alterations.

Reproduces the A panel of the approved ABC figure at its native size
(147 x 142.5 PDF points). Use --full-column for standalone 3.5-inch width.

Usage:
    python case_study_a.py results_with_case_study.xlsx --outdir .
    python case_study_a.py 4.case_study.xlsx --outdir . --full-column

Dependencies: pandas, numpy, matplotlib, openpyxl, pymupdf.

The 172 originally significant directed EC edges are filtered to the 44
robust edges: 41 ASD higher, 3 ASD lower. Source-ribbon numbers count edges
exactly once. Each arc width counts both incoming and outgoing endpoints.
The colored outlines and badges identify the three representative ROI-pair
network categories; no extra edges are added.
"""
import argparse
from io import BytesIO
import fitz
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Wedge, Polygon, Circle, Patch

NETWORKS=[
    "Frontal_Executive","Orbitofrontal_Limbic","Limbic","Salience",
    "Cingulo_Default","Subcortical","Sensorimotor","Parietal_Attention",
    "Visual","Auditory","Temporal_Association",
]
COLORS={
    "Frontal_Executive":"#86ACC7","Orbitofrontal_Limbic":"#E2B68B",
    "Limbic":"#C8A0B7","Salience":"#DBA49E","Cingulo_Default":"#AAA5D2",
    "Subcortical":"#C3AB93","Sensorimotor":"#91BBA9",
    "Parietal_Attention":"#86C2C6","Visual":"#9CAECC",
    "Auditory":"#E1C47E","Temporal_Association":"#B3A0C9",
}
LABELS={
    "Frontal_Executive":"Frontal\nexecutive",
    "Orbitofrontal_Limbic":"Orbitofrontal\nlimbic",
    "Cingulo_Default":"Cingulo\ndefault",
    "Parietal_Attention":"Parietal\nattention",
    "Temporal_Association":"Temporal\nassociation",
}
# Source-network colors from the previous BrainNet panel. Reuse these
# exact values in future B/C figures for the representative pair number.
PAIR_COLORS={1:"#6B8E5D",2:"#B36C9B",3:"#7A67A8"}
PAIR_ROIS=[
    ("Postcentral_L","Paracentral_Lobule_R"),
    ("Temporal_Mid_L","Temporal_Pole_Mid_R"),
    ("Precuneus_R","Frontal_Med_Orb_R"),
]
EFFECT={"increase":"#C16D7B","decrease":"#477BAB"}
INK="#293B4A"

def read_data(path):
    # Accept the original case-study source workbook or the consolidated
    # results workbook containing the full original EC edge table.
    with pd.ExcelFile(path) as workbook:
        if "EC Edges" in workbook.sheet_names:
            edges = pd.read_excel(workbook, sheet_name="EC Edges", header=5)
        elif "case_study" in workbook.sheet_names:
            raw = pd.read_excel(workbook, sheet_name="case_study", header=None)
            required = {"source_roi", "target_roi", "source_label", "target_label",
                        "source_network", "target_network",
                        "effect_direction_original", "robust_significant"}
            matches = []
            for idx, line in raw.iterrows():
                labels = {str(v).strip() for v in line if pd.notna(v)}
                if required.issubset(labels):
                    matches.append(idx)
            if len(matches) != 1:
                raise ValueError("Expected one original EC Edges table in case_study.")
            i = matches[0]
            columns = {str(v).strip(): j for j, v in enumerate(raw.iloc[i])
                       if pd.notna(v)}
            source_col = columns["source_roi"]
            stop = i + 1
            while stop < len(raw) and pd.notna(raw.iat[stop, source_col]):
                stop += 1
            # Select only the EC table's actual headers, not empty spacer cells.
            edges = raw.iloc[i+1:stop, list(columns.values())].copy()
            edges.columns = list(columns)
        else:
            raise ValueError("Workbook must contain EC Edges or case_study.")
    edges=edges.dropna(subset=["source_roi","target_roi"]).copy()
    robust=edges.robust_significant.astype(str).str.strip().str.lower().map(
        {"true":True,"false":False,"1":True,"0":False,"1.0":True,"0.0":False})
    if robust.isna().any(): raise ValueError("Invalid robust_significant value")
    if edges.duplicated(["source_roi","target_roi"]).any(): raise ValueError("Duplicate EC edges")
    r=edges.loc[robust].copy()
    if not edges.effect_direction_original.isin(EFFECT).all():
        raise ValueError("Unknown effect direction")
    totals=(len(edges),len(r),int((r.effect_direction_original=="increase").sum()),
            int((r.effect_direction_original=="decrease").sum()))
    if totals != (172,44,41,3):
        raise ValueError(f"Expected 172 significant and 44 robust (41 higher, 3 lower); got {totals}")
    agg=r.groupby(["source_network","target_network","effect_direction_original"],as_index=False).size()
    agg=agg.rename(columns={"size":"count"})
    assert int(agg["count"].sum())==len(r)
    pairs=[]
    for number,(s,t) in enumerate(PAIR_ROIS,1):
        m=r[(r.source_label==s)&(r.target_label==t)]
        if len(m)!=1: raise ValueError(f"Selected representative pair {number} is not uniquely robust")
        row=m.iloc[0]
        pairs.append((number,row.source_network,row.target_network,row.effect_direction_original))
    return edges,r,agg,pairs

def polar(a,r):
    return np.array([r*np.cos(a),r*np.sin(a)])

def configure():
    plt.rcParams.update({
        "font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
        "font.size":10.0,"text.color":INK,"pdf.fonttype":42,"ps.fonttype":42,
        "figure.facecolor":"white","savefig.facecolor":"white",
    })

def make_plot(edges, robust, agg, pairs, outdir, *, full_column=False):
    configure()
    groups=list(agg.itertuples(index=False))
    nset=set(robust.source_network)|set(robust.target_network)
    nodes=[n for n in NETWORKS if n in nset]
    assert set(nodes)==nset
    # Networks with no robust endpoint do not receive a zero-width sector.
    index={n:i for i,n in enumerate(nodes)}
    endpoint_counts={n:int((robust.source_network==n).sum()+(robust.target_network==n).sum()) for n in nodes}
    # Sector widths use endpoints; within-network edges contribute twice.
    # These counts are validated but are not printed beside network labels.
    signed_counts={}
    for n in nodes:
        signed_counts[n]={}
        for effect in EFFECT:
            rr=robust[robust.effect_direction_original==effect]
            signed_counts[n][effect]=int((rr.source_network==n).sum()+(rr.target_network==n).sum())
        assert sum(signed_counts[n].values())==endpoint_counts[n]
    assert sum(x["increase"] for x in signed_counts.values())==2*(robust.effect_direction_original=="increase").sum()
    assert sum(x["decrease"] for x in signed_counts.values())==2*(robust.effect_direction_original=="decrease").sum()
    gaps={n:np.deg2rad(3.15) for n in nodes}
    gaps.update({"Salience":np.deg2rad(8.5),"Cingulo_Default":np.deg2rad(8.5)})
    scale=(2*np.pi-sum(gaps.values()))/(2*len(robust))
    sectors,attach,slots={}, {n:[] for n in nodes}, {}
    start=np.deg2rad(101)
    for n in nodes:
        end=start-scale*endpoint_counts[n]
        sectors[n]=(end,start); start=end-gaps[n]
    for i,g in enumerate(groups):
        attach[g.source_network].append((i,"source",g.target_network,int(g.count)))
        attach[g.target_network].append((i,"target",g.source_network,int(g.count)))
    for n,items in attach.items():
        items.sort(key=lambda a:((index[a[2]]-index[n])%len(nodes),a[0],a[1]),reverse=True)
        cursor=sectors[n][1]
        for i,role,other,count in items:
            slots[i,role]=(cursor-count*scale,cursor); cursor-=count*scale
        assert abs(cursor-sectors[n][0])<1e-8

    fig=plt.figure(figsize=(3.50,2.25))
    # Preserve the finalized AB canvas geometry so native panel A is identical.
    ax=fig.add_axes([.001,.085,.619,.84])
    ax.set_aspect("equal"); ax.axis("off")
    outer,ring_inner=1,.928
    inner=ring_inner-.023  # uniform radial air gap between all ribbons and sectors
    ar=inner-.058
    anchors={}
    selected_outlines={}
    count_labels=[]
    for i in sorted(range(len(groups)),key=lambda i:(groups[i].effect_direction_original=="decrease",-groups[i].count)):
        g=groups[i]
        sa,sb=slots[i,"source"]; ta,tb=slots[i,"target"]
        sm,tm=(sa+sb)/2,(ta+tb)/2
        trim=(sb-sa)*.055; sa+=trim;sb-=trim;ta+=trim;tb-=trim
        dist=abs(np.angle(np.exp(1j*(sm-tm))))
        c=.60 if g.source_network==g.target_network else .235+.44*np.exp(-dist/.78)
        s0=polar(sa,inner);t0=polar(ta,ar);t1=polar(tb,ar);tip=polar(tm,inner)
        source_arc=[polar(a,inner) for a in np.linspace(sa,sb,max(3,int((sb-sa)*55)))]
        verts=source_arc+[polar(sb,c),polar(ta,c),t0,tip,t1,polar(tb,c),polar(sa,c),s0,s0]
        codes=[MplPath.MOVETO]+[MplPath.LINETO]*(len(source_arc)-1)+[MplPath.CURVE4]*3+[MplPath.LINETO]*2+[MplPath.CURVE4]*3+[MplPath.CLOSEPOLY]
        color=EFFECT[g.effect_direction_original]
        z=3 if g.effect_direction_original=="decrease" else 2
        ax.add_patch(PathPatch(MplPath(verts,codes),facecolor=color,edgecolor="white",
                               alpha=.75 if g.effect_direction_original=="decrease" else .58,
                               linewidth=.25,zorder=z))
        ax.add_patch(Polygon([t0,tip,t1],closed=True,facecolor=color,edgecolor="none",alpha=.98,zorder=4))
        count_labels.append((sm,int(g.count)))
        for num,s,t,e in pairs:
            if (s,t,e)==(g.source_network,g.target_network,g.effect_direction_original):
                selected_outlines[num]=MplPath(verts,codes)
                p=[(polar(sa,inner)+polar(sb,inner))/2,
                   (polar(sa,c)+polar(sb,c))/2,
                   (polar(ta,c)+polar(tb,c))/2,(t0+t1)/2]
                tt={1:.48,2:.415,3:.415}[num]
                anchors[num]=(1-tt)**3*p[0]+3*(1-tt)**2*tt*p[1]+3*(1-tt)*tt**2*p[2]+tt**3*p[3]
    # Redraw only the three selected ribbon contours above all overlaps.
    # Stroke hue matches the corresponding interior number; fill remains
    # the original ASD-higher/ASD-lower colour.
    for num,shape in selected_outlines.items():
        ax.add_patch(PathPatch(shape,facecolor="none",edgecolor=PAIR_COLORS[num],
                               linewidth=.49,joinstyle="round",capstyle="round",zorder=5.5))
    # Draw individual network sectors and labels.
    for n,(lo,hi) in sectors.items():
        ax.add_patch(Wedge((0,0),outer,np.rad2deg(lo),np.rad2deg(hi),width=outer-ring_inner,
                           facecolor=COLORS[n],edgecolor="white",linewidth=.43,zorder=5))
        mid=(lo+hi)/2
        mid+=np.deg2rad({"Salience":2.0}.get(n,0.0))
        # All text has the same radial inset from the sector: anchor the
        # inward-facing edge of every label (rather than its bounding-box center).
        # The text follows the tangent and is flipped on the lower semicircle.
        rot=(np.rad2deg(mid)-90+180)%360-180
        flip=rot>90 or rot<-90
        if rot>90: rot-=180
        if rot<-90: rot+=180
        label_radius=1.025
        x,y=polar(mid,label_radius)
        label=LABELS.get(n,n.replace("_"," "))
        ax.text(x,y,label,ha="center",va="top" if flip else "bottom",rotation=rot,
                rotation_mode="anchor",fontsize=5.5,linespacing=.96,zorder=8)
    # Put a compact, upright vector-text count inside each source ribbon.
    # No halo, callout box, or duplicated target label is needed.
    assert sum(count for _,count in count_labels)==len(robust)
    for theta,count in count_labels:
        x,y=polar(theta,inner-.042)
        ax.text(x,y,str(count),ha="center",va="center",fontsize=4.2,
                fontweight="medium",color="#253440",zorder=8.5)
    # Place the three marker numbers inside the circle, using short leaders
    # to the centerline of their own aggregate network ribbon.
    marker_positions={1:(.453,-.376),2:(-.153,.602),3:(.292,.047)}
    for num,s,t,e in pairs:
        p0=anchors[num]
        p1=np.array(marker_positions[num])
        col=PAIR_COLORS[num]
        ax.plot([p0[0],p1[0]],[p0[1],p1[1]],color=col,lw=.43,zorder=6,solid_capstyle="round")
        ax.scatter([p0[0]],[p0[1]],s=2.8,c=[col],edgecolors="white",linewidths=.25,zorder=7)
        ax.add_patch(Circle(p1,.052,facecolor=col,edgecolor="white",lw=.3,zorder=9))
        ax.text(*p1,str(num),ha="center",va="center",color="white",fontsize=5.1,
                fontweight="bold",zorder=10)
        # Marker positions, contours and label placements match the final ABC figure.
    ax.set_xlim(-1.34,1.37);ax.set_ylim(-1.33,1.33)

    fig.text(.31,.077,"(a) Robust EC alterations",ha="center",va="center",
             fontsize=6.8,color=INK)
    # Render directly as vector PDF. In the approved ABC layout the legend
    # is positioned in PDF coordinates; reproduce those exact coordinates.
    buf = BytesIO()
    fig.savefig(buf, format="pdf", dpi=600)
    plt.close(fig)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with fitz.open(stream=buf.getvalue(), filetype="pdf") as dst:
        page = dst[0]
        font_path = findfont("Liberation Sans", fallback_to_default=True)
        page.insert_font(fontname="LegendSans", fontfile=font_path)
        ink = tuple(int(INK[i:i+2],16)/255 for i in (1,3,5))
        for i,(key,label) in enumerate([("increase","ASD higher"),
                                        ("decrease","ASD lower")]):
            x,y=8.0,16.28+i*7.8
            col=tuple(int(EFFECT[key][j:j+2],16)/255 for j in (1,3,5))
            page.draw_rect(fitz.Rect(x,y,x+5.5,y+4.4),color=None,fill=col,overlay=True)
            page.insert_text((x+7.8,y+4.4),label,fontsize=6.0,
                             fontname="LegendSans",color=ink,overlay=True)
        # The approved two-panel row is cropped vertically to 142.5 pt;
        # panel B starts at x=147 pt. Its region is not part of this script.
        page.set_cropbox(fitz.Rect(0,12.5,147.0,155.0))
        stem = "case_study_a"
        if full_column:
            # Optional standalone single-column export: vector scaling, no
            # rasterization or modification of the native label placements.
            with fitz.open() as wide:
                width = 252.0
                height = width * page.rect.height / page.rect.width
                dest = wide.new_page(width=width,height=height)
                dest.show_pdf_page(dest.rect,dst,0,keep_proportion=True)
                wide.save(outdir/f"{stem}.pdf",garbage=4,deflate=True)
        else:
            dst.save(outdir/f"{stem}.pdf",garbage=4,deflate=True)
    with fitz.open(outdir/f"{stem}.pdf") as check:
        check[0].get_pixmap(dpi=600,alpha=False).save(
            str(outdir/f"{stem}.png"))
    print(f"Saved {outdir/stem}.pdf and .png")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="Original or consolidated case-study XLSX")
    parser.add_argument("--outdir",type=Path,default=Path("."))
    parser.add_argument("--full-column",action="store_true",
                        help="Scale native A panel to 3.5-inch standalone width (vector PDF)")
    args=parser.parse_args()
    make_plot(*read_data(args.input),args.outdir,full_column=args.full_column)
