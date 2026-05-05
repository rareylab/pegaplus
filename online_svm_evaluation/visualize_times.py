import os, re, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from src.constants import TARGET_LABELS

DATASET_ORDER = ["P38", "AR", "ACHE", "COX2", "FGFR1", "INHA", "PDGFRB", "SRC"]

ALL_STRATEGIES = {1: "All Constraints", 2: "Single Constraint"}
ALL_METHODS    = ["pegasos", "modifiedPegasos"]

STRAT_COLORS  = {1: "lightblue", 2: "lightgreen"}
METHOD_HATCH  = {"pegasos": "", "modifiedPegasos": "/////"}
STRAT_ALPHA   = {1: 1.0, 2: 0.55}
MISSING_COLOR = "#CCCCCC"

file_name_regex = re.compile(
    r"time_(.+?)\.sdf_strat_(\d+)_method_(.+?)_descriptor_(.+?)\.csv$"
)

def parse_filename(path):
    m = file_name_regex.match(os.path.basename(path))
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3), m.group(4)

def load_files(paths):
    data        = {}
    descriptors = set()

    for path in sorted(paths):
        if not os.path.isfile(path):
            print(f"  [WARN] File not found: {path}")
            continue
        parsed = parse_filename(path)
        if parsed is None:
            print(f"  [WARN] Unrecognized filename: {os.path.basename(path)}")
            continue
        label, strat, method, descriptor = parsed
        label = label.upper()
        descriptors.add(descriptor)

        rows = []
        with open(path, "r") as fh:
            for line in fh:
                parts = line.rstrip("\n").split(",")
                # Skip label (col=0), since there are no timing information
                values = []
                for v in parts[1:]:
                    v = v.strip()
                    try:
                        values.append(float(v))
                    except ValueError:
                        pass
                if values:
                    rows.append(values)

        total_times = np.array([sum(r) for r in rows])

        data.setdefault(label, {}).setdefault(strat, {})[method] = {
            "total_times": total_times,
            "source_file": os.path.basename(path),
        }

    #maximum total time across all runs and files (max_time, filename, dataset, strat, method)
    best = None
    for label, ds in data.items():
        for strat, strat_data in ds.items():
            for method, entry in strat_data.items():
                row_max = entry["total_times"].max()
                if best is None or row_max > best[0]:
                    best = (row_max, entry["source_file"],
                            TARGET_LABELS.get(label, label),
                            strat, method)
    if best:
        print(f"\nMax total time (longest run): {best[0]*1000:.2f} ms"
              f"\n  File    : {best[1]}"
              f"\n  Dataset : {best[2]}"
              f"\n  Strategy: {best[3]} ({ALL_STRATEGIES[best[3]]})"
              f"\n  Method  : {best[4]}\n")

    return data, descriptors


def make_legend_handles():
    h = []
    h.append(mpatches.Patch(facecolor="lightblue",
                             label="All Constraints Learning Strategy"))
    h.append(mpatches.Patch(facecolor="lightgreen",
                             label="Single Constraint Learning Strategy"))
    h.append(mpatches.Patch(facecolor="white", edgecolor="black",
                             hatch="", label="pegasos"))
    h.append(mpatches.Patch(facecolor="white", edgecolor="black",
                             hatch="/////", label="modifiedPegasos"))

    return h


def draw_grouped_boxplot(data, ax, value_key, ylabel, title):
    n_ds    = len(DATASET_ORDER)
    n_cfg   = len(ALL_METHODS) * len(ALL_STRATEGIES)   # 4
    width   = 0.15
    offsets = np.linspace(-(n_cfg - 1) / 2 * width,
                           (n_cfg - 1) / 2 * width, n_cfg)
    cfg     = [(m, s) for m in ALL_METHODS for s in sorted(ALL_STRATEGIES)]

    for di, label_key in enumerate(DATASET_ORDER):
        for ci, (method, strat) in enumerate(cfg):
            x     = di + offsets[ci]
            entry = data.get(label_key, {}).get(strat, {}).get(method)

            if entry is None:
                # Placeholder for missing data
                ax.add_patch(mpatches.FancyBboxPatch(
                    (x - width / 2.2, 0), width / 1.1, 0.02,
                    boxstyle="square,pad=0", linewidth=0.8,
                    edgecolor="#999999", facecolor=MISSING_COLOR,
                    linestyle="--", transform=ax.transData, zorder=2))
                continue

            vals = entry[value_key] * 1000 # ms
            if len(vals) == 0:
                continue

            bp = ax.boxplot(
                vals,
                positions=[x],
                widths=width * 0.85,
                patch_artist=True,
                medianprops=dict(color="white", linewidth=1.5),
                whiskerprops=dict(linewidth=0.9),
                capprops=dict(linewidth=0.9),
                flierprops=dict(marker=".", markersize=2, alpha=0.4),
                zorder=3,
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(STRAT_COLORS[strat])
                patch.set_alpha(STRAT_ALPHA[strat])
                patch.set_hatch(METHOD_HATCH[method])

    xlabels = [TARGET_LABELS.get(k, k) for k in DATASET_ORDER]
    ax.set_xticks(range(n_ds))
    ax.set_xticklabels(xlabels, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=18, labelpad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_xlim(-0.6, n_ds - 0.4)
    ax.tick_params(axis="both", labelsize=15)
    ax.set_facecolor("white")
    ax.legend(handles=make_legend_handles(), fontsize=14,
              loc="upper right", framealpha=0.9, ncol=1,
              borderpad=0.5, labelspacing=0.3)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize experiment timing measurements.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-f", "--files",
        nargs="+",
        required=True,
        metavar="FILE",
        help="Timing files in csv format.",
    )
    parser.add_argument(
        "-o1", "--output-run",
        default="timing_run.jpg",
        metavar="FILE",
        help="Output path for the mean total runtime per run figure.",
    )
    return parser.parse_args()

def main():
    args = parse_args()

    data, descriptors = load_files(args.files)
    if not data:
        print("[ERROR] No valid CSV files could be loaded.")
        return

    fig1, ax1 = plt.subplots(figsize=(12.8, 7.2), facecolor="white")
    fig1.subplots_adjust(left=0.08, right=0.97, top=0.97, bottom=0.10)

    draw_grouped_boxplot(
        data, ax1,
        value_key="total_times",
        ylabel="Total time per run (ms)",
        title="",
    )

    fig1.savefig(args.output_run, dpi=300, format='jpg', facecolor=fig1.get_facecolor())
    print(f"Saved: {args.output_run}")
    plt.close(fig1)


if __name__ == "__main__":
    main()
