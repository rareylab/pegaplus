import argparse
import os
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from src.helperFunctions import read_classes
from src.constants import FINGERPRINT_BITS
from src.molecule_io import count_entries_sdf, read_sdf


import re as _re

def order(s):
    return [int(c) if c.isdigit() else c.lower() for c in _re.split(r"(\d+)", str(s))]


def calculate_Fingerprints(mols, radius=4, n_bits=FINGERPRINT_BITS):
    fps = []
    for mol in mols:
        if mol is None:
            fps.append(None)
        else:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
    return fps

def tanimoto_distance(fp_a, fp_b_list):
    sims = DataStructs.BulkTanimotoSimilarity(fp_a, fp_b_list)
    return [1.0 - s for s in sims]


def compute_silhouette(fps, clusters):
    cluster_ids = sorted(set(clusters), key=order)
    cluster_idx = defaultdict(list)
    for i, (fp, cl) in enumerate(zip(fps, clusters)):
        if fp is not None:
            cluster_idx[cl].append(i)

    records = []

    for i, (fp, cl) in enumerate(zip(fps, clusters)):
        if fp is None:
            records.append({"molecule_idx": i, "cluster": cl,
                            "a": np.nan, "b": np.nan, "silhouette": np.nan})
            continue

        same = [j for j in cluster_idx[cl] if j != i]
        a = float(np.mean(tanimoto_distance(fp, [fps[j] for j in same]))) if same else 0.0

        b_values = []
        for other_cl in cluster_ids:
            if other_cl == cl:
                continue
            other_idx = cluster_idx[other_cl]
            if not other_idx:
                continue
            b_values.append(float(np.mean(tanimoto_distance(fp, [fps[j] for j in other_idx]))))

        b = float(np.min(b_values)) if b_values else np.nan

        if np.isnan(b) or (a == 0.0 and b == 0.0):
            s = 0.0
        else:
            s = (b - a) / max(a, b)

        records.append({"molecule_idx": i, "cluster": cl, "a": a, "b": b, "silhouette": s})

    return pd.DataFrame(records)


CLUSTER_COLORS = [
    "#67B35A",
    "#B35981",
    "#589CB3",
    "#B2B059",
    "#E69F00",
    "#56B4E9",
    "#CC79A7",
    "#D55E00",
    "#009E73",
    "#F0E442",
]

def _cluster_color(idx):
    return CLUSTER_COLORS[idx % len(CLUSTER_COLORS)]

def plot_ab_scatter(mol_df, output_path, name=""):
    cluster_ids = sorted(mol_df["cluster"].unique(), key=order)
    fig, ax = plt.subplots(figsize=(12.8, 7.2))

    for idx, cl in enumerate(cluster_ids):
        sub = mol_df[mol_df["cluster"] == cl].dropna(subset=["a", "b"])
        ax.scatter(sub["a"], sub["b"], color=_cluster_color(idx),
                   alpha=0.75, s=120, label=f"C{cl}", edgecolors="none")

    lim = max(mol_df[["a", "b"]].max().max() * 1.05, 0.1)
    ax.plot([0, lim], [0, lim], color="#888888", linewidth=0.9, linestyle="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("mean intra-cluster distance", fontsize=28)
    ax.set_ylabel("mean nearest-cluster distance", fontsize=28)
    ax.tick_params(axis="both", labelsize=22)
    ax.legend(title="Cluster", fontsize=28, title_fontsize=32,
              bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(linestyle="--", linewidth=0.4, alpha=0.5)
    ax.text(lim * 0.28, lim * 0.72, "s > 0", fontsize=28,
            color="#555555", ha="center")
    ax.text(lim * 0.62, lim * 0.32, "s < 0", fontsize=28,
            color="#555555", ha="center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, format="jpeg", bbox_inches="tight")
    plt.close(fig)

def run_single(sdf_path, csv_path, name, radius, n_bits, output_dir):
    prefix = f"{name.replace(' ', '_')}_" if name else ""

    mols = list(read_sdf(sdf_path))
    with open(csv_path, 'r') as file:
        clusters, nof_classes = read_classes(file)

    if len(mols) != len(clusters):
        sys.exit(f"ERROR: len(mols)={len(mols)} != len(clusters)={len(clusters)}")

    fingerprints = calculate_Fingerprints(mols, radius, n_bits)

    mol_df = compute_silhouette(fingerprints, clusters)

    plot_ab_scatter(
        mol_df,
        os.path.join(output_dir, f"{prefix}silhouette_scatter.jpg"),
        name=name
    )

    # Negative silhouette report
    valid = mol_df.dropna(subset=["silhouette"])
    n_total = len(valid)
    n_negative = int((valid["silhouette"] < 0).sum())
    pct = n_negative / n_total * 100 if n_total > 0 else 0.0
    print(f"\nMolecules with negative silhouette coefficient (s < 0):")
    print(f"{'Cluster':<12} {'n_negative':>10} {'n_total':>8} {'%':>7}")
    for cl in sorted(valid["cluster"].unique(), key=order):
        cl_df = valid[valid["cluster"] == cl]
        n_neg = int((cl_df["silhouette"] < 0).sum())
        n_tot = len(cl_df)
        pct_cl = n_neg / n_tot * 100 if n_tot > 0 else 0.0
        print(f"  {str(cl):<12} {n_neg:>10} {n_tot:>8} {pct_cl:>6.1f}%")
    print(f"-------------------------------------------------")
    print(f"{'TOTAL':<12} {n_negative:>10} {n_total:>8} {pct:>6.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Silhouette scatter plot from SDF + cluster CSV. "
            "One dataset per run. Use --name to prefix all output files."
        )
    )
    parser.add_argument("--sdf",    required=True, help="SDF file containing the molecules")
    parser.add_argument("--csv",    required=True, help="Cluster label CSV (one column, no header)")
    parser.add_argument("--name",   default="",    help="Dataset name — used as filename prefix")
    parser.add_argument("--radius", type=int, default=4,    help="Morgan fingerprint radius (default: 4)")
    parser.add_argument("--n_bits", type=int, default=1024, help="Fingerprint bits (default: 1024)")
    parser.add_argument("--output", default=".",   help="Output directory (default: '.')")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    run_single(args.sdf, args.csv, args.name, args.radius, args.n_bits, args.output)
    print("\nDone.")


if __name__ == "__main__":
    main()
