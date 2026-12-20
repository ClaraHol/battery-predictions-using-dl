"""Plot lifetime ratios against mean cross-chemistry neighbour distances.

Run with python3 project/src/report/plot_lifetime_ratios.py [--k 3].
Uses the saved ranks and distances from nearest_neighbor_analysis.py.
Requires numpy, pandas and matplotlib. No model fitting is performed.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

PROJECT = Path("/zhome/e3/5/167986/Desktop/battery-predictions-using-dl/project")
ROOT = PROJECT / "models/report/nearest_neighbors"
MODELS = {
    "mlp_original": "Original RNR",
    "mlp_v3": "Refined RNR",
    "nsf_original": "Original NSF",
    "nsf_v3": "Refined NSF",
    "pca14": "PCA embedding",
}
WEIGHTS = {"uniform": "Equal weights", "svr": "SVR weights"}
KEY = ["representation", "distance", "cell_id"]


def cell_averages(path, k):
    """Use each weighting's own nearest neighbours, including operating conditions."""
    selected = []
    for part in pd.read_csv(path, chunksize=120_000, dtype={"cell_id": str, "neighbor_id": str}):
        rows = part.loc[
            (part.scope == "loco") & (part.features == "combined")
            & part.distance.isin(WEIGHTS) & part.representation.isin(MODELS)
            & (part.rank_min <= k)
        ]
        if not rows.empty:
            selected.append(rows)
    if not selected:
        raise ValueError(f"No cross-chemistry pairs with operating conditions in {path}")
    pairs = pd.concat(selected, ignore_index=True)
    if pairs.duplicated(KEY + ["neighbor_id"]).any():
        raise ValueError("Duplicate neighbours in the saved pairs")
    if not np.isfinite(pairs[["feature_distance", "gap_log"]]).all().all():
        raise ValueError("Nonfinite distance or lifetime gap")
    mapping = pairs[["cell_id", "chemistry"]].drop_duplicates().set_index("cell_id").chemistry
    if not mapping.index.is_unique or (pairs.neighbor_id.map(mapping) == pairs.chemistry).any():
        raise ValueError("Inconsistent chemistry or within-chemistry neighbour")
    if (pairs.rank_max > k).any():
        raise ValueError(f"A distance tie crosses rank {k}. Choose another --k.")
    counts = pairs.groupby(KEY).size()
    expected = len(MODELS) * len(WEIGHTS) * pairs.cell_id.nunique()
    if len(counts) != expected or not counts.eq(k).all():
        raise ValueError(f"Expected {k} neighbours per cell, representation and weighting")

    df = pairs.groupby(KEY, as_index=False).agg(
        mean_distance=("feature_distance", "mean"),
        mean_log_gap=("gap_log", "mean"),
    )
    # gap_log = |log10(L_cell) - log10(L_neighbour)|, so this gives the
    # geometric mean of max(L_cell, L_neighbour) / min(L_cell, L_neighbour).
    df["lifetime_ratio"] = 10 ** df.mean_log_gap
    return df


def points(ax, cells, color, marker, size):
    ax.set_axisbelow(True)
    ax.grid(color="#e1e7eb", lw=.65)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#90a1b0")
    ax.tick_params(colors="#465d70", length=0, pad=5, labelsize=10)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}×"))
    ax.scatter(cells.mean_distance, cells.lifetime_ratio, s=size, marker=marker,
               color=color, alpha=.7, edgecolors="white", linewidths=.35)


def draw(df, key, k, out, xmax, ymax):
    ink, muted = "#172f46", "#465d70"
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.14, top=.75, wspace=.09)
    fig.suptitle(f"{MODELS[key]}  ·  {k} nearest cells from other chemistries",
                 y=.967, color=ink, fontsize=16, weight="bold")
    fig.text(.5, .864, f"{df.cell_id.nunique()} cells   ·   Operating conditions included",
             ha="center", color=muted, fontsize=11)
    axes[0].set_ylabel("Lifetime ratio (geometric mean)", labelpad=9, color=ink, fontsize=12)
    axes[0].set_xlim(0, xmax)
    axes[0].set_ylim(.72, ymax)
    axes[0].set_yticks([1, 2, *range(4, int(ymax) + 1, 2)])

    styles = [("uniform", "#1967ad", "o", 24), ("svr", "#cd531a", "^", 31)]
    for ax, (metric, color, marker, size) in zip(axes, styles):
        cells = df.loc[df.distance == metric]
        ax.set_title(WEIGHTS[metric], color=color, fontsize=13, weight="bold", pad=10)
        ax.set_xlabel("Mean feature distance", labelpad=8, color=ink, fontsize=11)
        points(ax, cells, color, marker, size)

    fig.savefig(out / f"{key}_lifetime_ratio_{k}.png", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT, help="Folder containing pairs.csv.gz")
    parser.add_argument("--output-dir", type=Path, help="Defaults to figures/lifetime_ratio under input-dir")
    parser.add_argument("--k", type=int, default=5, help="Number of neighbours per cell (default 5)")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("Use a positive k")
    data = cell_averages(args.input_dir / "pairs.csv.gz", args.k)
    out = args.output_dir or args.input_dir / "figures" / "lifetime_ratio"
    out.mkdir(parents=True, exist_ok=True)

    # Keep both axes identical across all five figures.
    xmax = max(6, np.ceil(data.mean_distance.max() * 1.04))
    ymax = max(22.3, np.ceil(data.lifetime_ratio.max()) + .3)
    for key, df in data.groupby("representation"):
        draw(df, key, args.k, out, xmax, ymax)
    print(f"Saved {len(MODELS)} PNGs for {data.cell_id.nunique()} cells in {out}")


if __name__ == "__main__":
    main()
