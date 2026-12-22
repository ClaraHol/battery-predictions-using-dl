"""Plot lifetime ratios against mean cross-chemistry neighbour distances.

Run with python3 project/src/report/plot_lifetime_ratios.py [--k 3].
Uses the saved equal-weight ranks and distances from nearest_neighbor_analysis.py.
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
    "mlp_v3": "Revised RNR",
    "nsf_original": "Original NSF",
    "nsf_v3": "Revised NSF",
    "pca14": "PCA embedding",
}
# Colours refer to the query cell, independent of neighbour identity.
COLOURS = {
    "25R": "#1565bc", "HG2": "#e47708", "M1A": "#008663",
    "MJ1": "#c42946", "VTC5A": "#7f4eb5", "VTC6": "#73432d",
    "PA": "#ce559e", "PBC": "#019dbd", "PD": "#a99800",
}
KEY = ["representation", "cell_id"]


def cell_averages(path, k):
    """Use equally weighted standardized features, including operating conditions."""
    selected = []
    for part in pd.read_csv(path, chunksize=120_000, dtype={"cell_id": str, "neighbor_id": str}):
        rows = part.loc[
            (part.scope == "loco") & (part.features == "combined")
            & (part.distance == "uniform") & part.representation.isin(MODELS)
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
    expected = len(MODELS) * pairs.cell_id.nunique()
    if len(counts) != expected or not counts.eq(k).all():
        raise ValueError(f"Expected {k} neighbours per cell and representation")

    df = pairs.groupby(KEY, as_index=False).agg(
        mean_distance=("feature_distance", "mean"),
        mean_log_gap=("gap_log", "mean"),
    )
    # gap_log = |log10(L_cell) - log10(L_neighbour)|, so this gives the
    # geometric mean of max(L_cell, L_neighbour) / min(L_cell, L_neighbour).
    df["lifetime_ratio"] = 10 ** df.mean_log_gap
    df["chemistry"] = df.cell_id.map(mapping)
    if not df.chemistry.isin(COLOURS).all():
        raise ValueError("Missing or unknown chemistry. Check pairs.csv.gz and COLOURS.")
    return df


def draw(df, key, k, out, xmax, ymax):
    ink, muted = "#172f46", "#465d70"
    fig, ax = plt.subplots(figsize=(8, 6.3))
    fig.subplots_adjust(left=.11, right=.97, top=.83, bottom=.24)
    fig.text(.055, .935, f"{MODELS[key]}  ·  {k} nearest cells from other chemistries",
             color=ink, fontsize=15, weight="bold")
    fig.text(.055, .875, f"{len(df)} cells   ·   Equal weights   ·   Operating conditions included",
             color=muted, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(color="#e1e7eb", lw=.65)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#90a1b0")
    ax.tick_params(colors=muted, length=0, pad=5, labelsize=10)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}×"))
    ax.set_xlim(0, xmax)
    ax.set_ylim(.72, ymax)
    ax.set_yticks([1, 2, *range(4, int(ymax) + 1, 2)])
    ax.set_xlabel("Mean feature distance", labelpad=8, color=ink, fontsize=11)
    ax.set_ylabel("Lifetime ratio (geometric mean)", labelpad=9, color=ink, fontsize=11)
    for chemistry, colour in COLOURS.items():
        cells = df[df.chemistry == chemistry]
        if not cells.empty:
            ax.scatter(cells.mean_distance, cells.lifetime_ratio, s=30, color=colour,
                       label=chemistry, alpha=.84, edgecolors="white", linewidths=.4)
    fig.legend(loc="lower center", ncol=9, frameon=False, fontsize=9,
               handlelength=1, handletextpad=.3, columnspacing=1.2,
               title="Query cell chemistry", title_fontsize=10, labelcolor=ink)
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
    xmax = np.ceil(data.mean_distance.max() * 2.08) / 2
    ymax = max(2, np.ceil(data.lifetime_ratio.max() * 1.04))
    for key, df in data.groupby("representation"):
        draw(df, key, args.k, out, xmax, ymax)
    print(f"Saved {len(MODELS)} PNGs for {data.cell_id.nunique()} cells in {out}")


if __name__ == "__main__":
    main()
