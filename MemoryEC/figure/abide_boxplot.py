#!/usr/bin/env python3
"""Empirical box plots for ABIDE-I (five outer folds, seed 42).

Source: MemoryEC_ABIDE-I_results_data.zip, ABIDE-I/<method>/classification_metrics.csv.
Each raw metric value is preserved at full CSV precision. CR-VAE is excluded.
Run: python abide_boxplot_double_column.py
To read an updated archive: python abide_boxplot_double_column.py --input path/to/results.zip
Dependencies: matplotlib, numpy.
"""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

# Each list contains the five observed outer-fold results, ordered by fold 1–5.
RAW_DATA = {'FSTA-EC': {'accuracy': [0.5988372093023255, 0.4713375796178344, 0.6187845303867403, 0.615, 0.577639751552795],
             'precision': [0.6124031007751938,
                           0.4645161290322581,
                           0.6302521008403361,
                           0.6351351351351351,
                           0.5656565656565656],
             'f1': [0.6960352422907489, 0.6343612334801763, 0.684931506849315, 0.7094339622641509, 0.6222222222222222],
             'auroc': [0.6061086596800882, 0.5248366013071896, 0.6171604938271605, 0.6295953042940995, 0.5810956790123457],
             'auprc': [0.6552275651522985, 0.5271375906011337, 0.6354599965266148, 0.7141030038132925, 0.5962262584358831]},
 'SRNGC_F-SRNGC': {'accuracy': [0.5697674418604651, 0.45222929936305734, 0.5524861878453039, 0.53, 0.4782608695652174],
                   'precision': [0.5697674418604651,
                                 0.45394736842105265,
                                 0.5524861878453039,
                                 0.5761589403973509,
                                 0.4900662251655629],
                   'f1': [0.725925925925926, 0.6160714285714286, 0.7117437722419929, 0.6492537313432836, 0.6379310344827587],
                   'auroc': [0.46897407611693326,
                             0.5058823529411764,
                             0.5276543209876544,
                             0.4787354546390691,
                             0.5270833333333333],
                   'auprc': [0.5439115457636834,
                             0.476016758216403,
                             0.5850736976140637,
                             0.5969398115841773,
                             0.5663318192292196]},
 'Transformer': {'accuracy': [0.5290697674418605, 0.45222929936305734, 0.5027624309392266, 0.59, 0.484472049689441],
                 'precision': [0.5648854961832062,
                               0.4513888888888889,
                               0.5373134328358209,
                               0.5988700564971752,
                               0.49324324324324326],
                 'f1': [0.6462882096069869, 0.6018518518518519, 0.6153846153846154, 0.7210884353741497, 0.6375545851528385],
                 'auroc': [0.5164092664092664,
                           0.5701797385620915,
                           0.5037037037037037,
                           0.5793430130779528,
                           0.5543209876543209],
                 'auprc': [0.6149872074717382,
                           0.533774193464023,
                           0.5904273372607373,
                           0.6553986115056749,
                           0.5437066368895198]},
 'ProtoNet': {'accuracy': [0.5058139534883721, 0.4585987261146497, 0.5911602209944752, 0.585, 0.5093167701863354],
              'precision': [0.5488721804511278, 0.43434343434343436, 0.5878378378378378, 0.6011904761904762, 0.50625],
              'f1': [0.6320346320346321, 0.5029239766081871, 0.7016129032258065, 0.7087719298245614, 0.6721991701244814],
              'auroc': [0.46118312189740757, 0.4493464052287582, 0.5451851851851852, 0.5226032334466069, 0.5299382716049382],
              'auprc': [0.5805849891056833, 0.441953757175747, 0.5847593821248707, 0.6177311609772913, 0.5539044136837373]},
 'ACD': {'accuracy': [0.563953488372093, 0.46496815286624205, 0.5248618784530387, 0.52, 0.5031055900621118],
         'precision': [0.5672514619883041, 0.46153846153846156, 0.5460526315789473, 0.5813953488372093, 0.5031055900621118],
         'f1': [0.7211895910780669, 0.631578947368421, 0.6587301587301587, 0.6097560975609756, 0.6694214876033058],
         'auroc': [0.5452289023717596, 0.4985294117647059, 0.4559259259259259, 0.50777468849758, 0.5990740740740741],
         'auprc': [0.5977261186455831, 0.4641735721890161, 0.5267162433276459, 0.5851456814033459, 0.590193021300255]},
 'Diff-prior': {'accuracy': [0.5406976744186046, 0.4840764331210191, 0.5524861878453039, 0.585, 0.5031055900621118],
                    'precision': [0.5714285714285714, 0.4628099173553719, 0.5549132947976878, 0.585, 0.5031055900621118],
                    'f1': [0.658008658008658,
                           0.5803108808290155,
                           0.7032967032967034,
                           0.7381703470031545,
                           0.6694214876033058],
                    'auroc': [0.4935190292333149,
                              0.4624183006535948,
                              0.6004938271604938,
                              0.5507156832458037,
                              0.38271604938271603],
                    'auprc': [0.5859955343199947,
                              0.42202950739548867,
                              0.6481821611900377,
                              0.6654699871196619,
                              0.44732051046293325]},
 'MemoryEC': {'accuracy': [0.7093023255813954, 0.6751592356687898, 0.6464088397790055, 0.615, 0.5093167701863354],
              'precision': [0.7142857142857143, 0.6842105263157895, 0.6764705882352942, 0.6470588235294118, 0.5078125],
              'f1': [0.7619047619047619, 0.6046511627906976, 0.6831683168316832, 0.6956521739130435, 0.6220095693779905],
              'auroc': [0.795642581356867, 0.7065359477124182, 0.6717901234567901, 0.6456595613222119, 0.612962962962963],
              'auprc': [0.8032584540509007, 0.684676421785455, 0.7393619845896786, 0.7283907486699935, 0.6336748507867236]}}

METHODS = [
    ("FSTA-EC", "FSTA-EC"),
    ("SRNGC_F-SRNGC", "F-SRNGC"),
    ("Transformer", "Transformer"),
    ("ProtoNet", "ProtoNet"),
    ("ACD", "ACD"),
    ("Diff-prior", "Diff-prior"),
    ("MemoryEC", "MemoryEC"),
]
# Axis ranges in percent units: all observations are included.
METRICS = [
    ("accuracy", "Accuracy", (40, 75), 5),
    ("precision", "Precision", (40, 75), 5),
    ("f1", "F1", (45, 80), 5),
    ("auroc", "AUROC", (35, 85), 5),
    ("auprc", "AUPRC", (40, 85), 5),
]
COLORS = ["#83C9BE", "#EEE1A1", "#B9AFDA", "#F1A29A",
          "#82B8D7", "#F0BC80", "#E8A0BC"]


def read_archive(path):
    """Read the actual fold-level CSVs from the original results ZIP."""
    data = {}
    with ZipFile(path) as archive:
        for key, _ in METHODS:
            filename = f"ABIDE-I/{key}/classification_metrics.csv"
            rows = list(csv.DictReader(io.StringIO(
                archive.read(filename).decode("utf-8-sig")
            )))
            rows.sort(key=lambda r: (int(r["seed"]), int(r["fold"])))
            if len(rows) != 5 or [int(r["fold"]) for r in rows] != list(range(1, 6)):
                raise ValueError(f"{key}: expected five folds.")
            if len({r["seed"] for r in rows}) != 1:
                raise ValueError(f"{key}: expected one random seed.")
            data[key] = {
                metric: [float(row[metric]) for row in rows]
                for metric, *_ in METRICS
            }
    return data


def draw(data, output_dir, notched=False, show_points=True):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.8,
        "axes.titlesize": 9.4,
        "axes.titleweight": "semibold",
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#42474C",
        "xtick.color": "#383E44",
        "ytick.color": "#383E44",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    # Five full-frame panels in the original reference layout.
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.55))
    fig.patch.set_facecolor("white")
    positions = np.arange(1, len(METHODS) + 1)
    labels = [label for _, label in METHODS]
    edge = "#41474D"
    ours_edge = "#8A3C61"
    # Fixed horizontal offsets make repeated folds visible without altering y values.
    offsets = np.array([-0.12, -0.06, 0.0, 0.06, 0.12])

    for ax, (metric, title, limits, step) in zip(axes, METRICS):
        vals = [np.asarray(data[key][metric], dtype=float) * 100
                for key, _ in METHODS]
        for label, v in zip(labels, vals):
            if v.size != 5 or not np.isfinite(v).all():
                raise ValueError(f"{label}/{metric}: expected five finite fold scores.")

        bp = ax.boxplot(
            vals, positions=positions, widths=0.56, patch_artist=True,
            notch=notched, whis=1.5, showfliers=not show_points,
            manage_ticks=False,
            boxprops=dict(edgecolor=edge, linewidth=0.82),
            medianprops=dict(color="#25292C", linewidth=1.05),
            whiskerprops=dict(color=edge, linewidth=0.73),
            capprops=dict(color=edge, linewidth=0.73),
            flierprops=dict(marker="o", markerfacecolor="white",
                            markeredgecolor=edge, markersize=2.65, linestyle="none"),
        )
        for i, (box, color, v) in enumerate(zip(bp["boxes"], COLORS, vals)):
            is_ours = i == len(METHODS) - 1
            ink = ours_edge if is_ours else edge
            box.set_facecolor(color)
            box.set_alpha(0.92)
            box.set_edgecolor(ink)
            if is_ours:
                box.set_linewidth(1.0)
                bp["medians"][i].set_color(ink)
                for ln in bp["whiskers"][2*i:2*i+2] + bp["caps"][2*i:2*i+2]:
                    ln.set_color(ink)
            if show_points:
                # Mark observations outside Tukey's 1.5-IQR fences with open circles.
                q1, q3 = np.percentile(v, [25, 75])
                iqr = q3 - q1
                outlier = (v < q1 - 1.5*iqr) | (v > q3 + 1.5*iqr)
                xs = positions[i] + offsets
                ax.scatter(xs[~outlier], v[~outlier], s=7, color=ink,
                           alpha=0.62, edgecolors="white", linewidths=0.24,
                           zorder=4)
                ax.scatter(xs[outlier], v[outlier], s=10.5, facecolors="white",
                           edgecolors=ink, linewidths=0.6, zorder=5)

        ax.set_title(f"{title} ↑", pad=5)
        ax.set_xlim(0.47, len(METHODS) + 0.53)
        # Fixed comparison-friendly limits; extend only if new input exceeds them.
        lo, hi = limits
        min_value = min(v.min() for v in vals)
        max_value = max(v.max() for v in vals)
        if min_value < lo + 1.0:
            lo = int(np.floor((min_value - 1.5) / step) * step)
        if max_value > hi - 1.0:
            hi = int(np.ceil((max_value + 1.5) / step) * step)
        ax.set_ylim(lo, hi)
        # Explicit ticks include both closed-frame endpoints.
        ax.set_yticks(np.arange(lo, hi + step / 2, step))
        ax.set_ylim(lo, hi)
        ax.set_xticks(positions, labels, rotation=58, ha="right",
                      rotation_mode="anchor", fontsize=7.25)
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.get_xticklabels()[-1].set_color(ours_edge)
        ax.tick_params(axis="x", length=2.15, width=0.65, pad=2.4)
        ax.tick_params(axis="y", length=2.3, width=0.65, pad=2.0, labelsize=7.3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D7DADD", linestyle="--", linewidth=0.5)
        # Keep all four edges visible; each panel is enclosed in a rectangular frame.
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(edge)
            spine.set_linewidth(0.72)

    axes[0].set_ylabel("Score (%)", fontsize=8.3, labelpad=3)
    # Keep only the five panels and their axis/tick labels.
    fig.subplots_adjust(left=0.069, right=0.990, bottom=0.315, top=0.900, wspace=0.27)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "abide_boxplot_double_column.png", dpi=450, facecolor="white")
    fig.savefig(output_dir / "abide_boxplot_double_column.pdf", facecolor="white")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional original results ZIP")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--notched", action="store_true",
                        help="Show notches (not recommended for only five folds)")
    parser.add_argument("--no-points", action="store_true",
                        help="Show classic boxplots without individual fold dots")
    args = parser.parse_args()
    draw(read_archive(args.input) if args.input else RAW_DATA,
         args.output_dir, args.notched, not args.no_points)
