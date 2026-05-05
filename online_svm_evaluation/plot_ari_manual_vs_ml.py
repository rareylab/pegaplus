import argparse
import csv
import re
import sys
import math
from pathlib import Path
from itertools import product as iterproduct

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from src.constants import TARGET_LABELS

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+", metavar="FILE")
parser.add_argument("-o", "--output", default=".", metavar="OUTPUT_DIR")
parser.add_argument("--no-runs", action="store_true",
                    help="Show only mean ± std, hide individual run traces.")
args = parser.parse_args()

out_dir = Path(args.output)
out_dir.mkdir(parents=True, exist_ok=True)

FILE_REGEX = re.compile(
    r"^(manual|ml)_ari_result_([a-z0-9]+)[._]sdf[._](strat_\d+)_method_(\w+?)"
    r"_(descriptor_MorganFingerprint\d+)\.csv$", re.IGNORECASE,
)

data = {}
for f in sorted(args.files):
    path = Path(f)
    if not path.exists():
        print(f"Warning: not found – {f}", file=sys.stderr); continue
    m = FILE_REGEX.match(path.name)
    if not m:
        print(f"Warning: pattern mismatch – {path.name}", file=sys.stderr); continue
    source, target, strat, method, descriptor = m.groups()
    with open(path) as fh:
        rows = list(csv.reader(fh))
    if not rows: continue
    runs = [[float(x) for x in r[1:]] for r in rows if len(r) > 1]
    data[(source.lower(), target.upper(), strat, method, descriptor)] = runs

if not data:
    sys.exit("Error: no valid data loaded.")

targets     = sorted({k[1] for k in data})
strats      = sorted({k[2] for k in data})
methods     = sorted({k[3] for k in data})
descriptors = sorted({k[4] for k in data})

PALETTE = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B3",
           "#937860","#DA8BC3","#8C8C8C","#CCB974","#64B5CD"]
TARGET_COLORS = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(targets)}

STRAT_LABELS = {
    "strat_1": "All Constraints Learning Strategy",
    "strat_2": "Single Constraint Learning Strategy",
}
SOURCE_CONFIG = {
    "manual": dict(ls="-",  lw=3.2, marker="o", alpha_run=0.08, alpha_fill=0.18),
    "ml":     dict(ls="--", lw=3.2, marker="s", alpha_run=0.06, alpha_fill=0.12),
}

def plot_source(ax, runs, color, source):
    cfg  = SOURCE_CONFIG[source]
    maxl = max(len(r) for r in runs)
    # To avoid misleading drops caused by completed runs, the last observation is carried forward once a run finishes
    pad  = np.full((len(runs), maxl), np.nan)
    for i, r in enumerate(runs):
        pad[i, :len(r)] = r
        pad[i, len(r):] = r[-1]   # hold last value for remaining iterations
    if not args.no_runs:
        for run in runs:
            ax.plot(np.arange(len(run)), run, color=color, lw=0.6,
                    alpha=cfg["alpha_run"], ls=cfg["ls"], zorder=1)
    mean_c = np.mean(pad, axis=0)
    std_c  = np.std(pad,  axis=0)
    xm     = np.arange(maxl)
    ax.fill_between(xm, mean_c-std_c, mean_c+std_c,
                    color=color, alpha=cfg["alpha_fill"], zorder=2)
    ax.plot(xm, mean_c, color=color, lw=cfg["lw"], ls=cfg["ls"], alpha=0.95,
            zorder=3)

def style_ax(ax, title):
    ax.set_facecolor("white")
    ax.grid(True, color="#cccccc", lw=0.9, zorder=0)
    ax.set_title(title, fontsize=20, fontweight="bold", pad=10)
    ax.set_xlabel("Iteration", fontsize=15)
    ax.set_ylabel("ARI", fontsize=15)
    ax.tick_params(labelsize=13)
    ax.set_ylim(0.0, 1.10)
    for sp in ax.spines.values(): sp.set_edgecolor("#aaaaaa")

for strat, method, descriptor in iterproduct(strats, methods, descriptors):

    valid_targets = [t for t in targets
                     if ("manual", t, strat, method, descriptor) in data
                     and ("ml",    t, strat, method, descriptor) in data]
    if not valid_targets:
        continue

    n      = len(valid_targets)
    n_cols = 2 if n > 1 else 1
    n_rows = math.ceil(n / n_cols)

    padding_top   = 2.6
    padding_bottom   = 0.5
    fig_w = 10.0 * n_cols
    fig_h = 5.8 * n_rows + padding_top + padding_bottom

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    top_frac = 1.0 - padding_top / fig_h
    bot_frac = padding_bottom / fig_h

    gs = gridspec.GridSpec(
        n_rows, n_cols, figure=fig,
        top=top_frac, bottom=bot_frac,
        left=0.06, right=0.98,
        hspace=0.45, wspace=0.18,
    )

    axes = np.empty((n_rows, n_cols), dtype=object)
    for ri in range(n_rows):
        for ci in range(n_cols):
            axes[ri, ci] = fig.add_subplot(gs[ri, ci])

    for idx, target in enumerate(valid_targets):
        ri, ci = divmod(idx, n_cols)
        ax     = axes[ri, ci]
        color  = TARGET_COLORS[target]
        style_ax(ax, TARGET_LABELS.get(target, target))
        for source in ("manual", "ml"):
            runs = data[(source, target, strat, method, descriptor)]
            plot_source(ax, runs, color, source)
        if ci == 1:
            ax.set_ylabel("")

    for idx in range(n, n_rows * n_cols):
        ri, ci = divmod(idx, n_cols)
        axes[ri, ci].set_visible(False)

    target_handles = [
        Line2D([0],[0], color=TARGET_COLORS[t], lw=3.5,
               label=TARGET_LABELS.get(t, t))
        for t in valid_targets
    ]
    source_handles = [
        Line2D([0],[0], color="#444444",
               ls=SOURCE_CONFIG[s]["ls"], lw=3.0,
               label=lbl)
        for s, lbl in (("manual","Manual"),("ml","ML"))
    ]

    # Legend Target protein
    leg1_y = 1.0 - 0.3 / fig_h
    leg1 = fig.legend(
        handles=target_handles,
        loc="upper center", bbox_to_anchor=(0.5, leg1_y),
        ncol=min(n, 8),
        frameon=True, framealpha=0.95, facecolor="white", edgecolor="#aaaaaa",
        fontsize=15, handlelength=3, columnspacing=1.5,
        title="Target protein", title_fontsize=14,
    )
    fig.add_artist(leg1)

    # Legend Method
    leg2_y = 1.0 - 1.1 / fig_h
    fig.legend(
        handles=source_handles,
        loc="upper center", bbox_to_anchor=(0.5, leg2_y),
        ncol=2,
        frameon=True, framealpha=0.95, facecolor="white", edgecolor="#aaaaaa",
        fontsize=15, handlelength=3, columnspacing=2.5,
        title="Method", title_fontsize=14,
    )

    fname    = f"ari_manual_vs_ml_{strat}_{method}_{descriptor}.jpg"
    out_path = out_dir / fname
    fig.savefig(out_path, dpi=300, bbox_inches="tight",
                facecolor="white", format="jpeg", pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved: {out_path}")

print("Done")
