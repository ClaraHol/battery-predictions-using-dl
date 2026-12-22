"""Across-population neighbours using the released paper SBI point estimates."""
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

COLOURS = {"25R": "#1565bc", "HG2": "#e47708", "M1A": "#008663",
           "MJ1": "#c42946", "VTC5A": "#7f4eb5", "VTC6": "#73432d", "POUCH": "#ce559e"}


def load(root):
    frames, matrices = [], []
    for pop in COLOURS:
        pouch = pop == "POUCH"
        template = "test_data_efc{}_37groups.npy" if pouch else f"data_{pop.lower()}_efc{{}}.npy"
        a, b = [np.load(root / template.format(k), allow_pickle=False) for k in (0, 50)]
        if a.shape != (len(a), 77 if pouch else 75) or b.shape != (len(a), 74):
            raise ValueError(f"{pop}: unexpected array shapes {a.shape}, {b.shape}")
        if not np.allclose(a[:, 56:74], b[:, 56:74], equal_nan=True):
            raise ValueError(f"{pop}: EFC0 and EFC50 conditions disagree")
        rows = np.arange(len(a)) if pouch else np.flatnonzero(a[:, 74] >= 70)
        a, b = a[rows], b[rows]
        ids = a[:, 76].astype(int) if pouch else rows
        frames.append(pd.DataFrame(dict(cell_id=[f"{pop}_{i:04d}" for i in ids],
                         chemistry=pop, source_row=rows, lifetime=a[:, 74])))
        # Collapse nonzero SOC bands using the paper-feature regression bins.
        conditions = [5 * np.round((a[:, 56] + 1e-9) / 5)]
        for col in (58, 66):
            bands = a[:, col:col+8:2]
            valid = np.isfinite(bands) & (bands != 0)
            n = valid.sum(axis=1)
            rate = np.where(valid, bands, 0).sum(axis=1) / np.maximum(n, 1)
            if (n == 0).any():
                print(pop, "No nonzero rates, using 0.5 C for column", col, "rows", rows[n == 0])
            rate = .5 * np.round((rate + 1e-9) / .5)
            conditions.append(np.where(rate == 0, .5, rate))
        matrices.append(np.column_stack([a[:, :14], b[:, :14] - a[:, :14], *conditions]))
    df = pd.concat(frames, ignore_index=True)
    x = np.vstack(matrices)
    if df.cell_id.duplicated().any() or not np.isfinite(x).all():
        raise ValueError("Duplicate IDs or invalid paper features")
    if not np.isfinite(df.lifetime).all() or (df.lifetime <= 0).any():
        raise ValueError("Invalid lifetimes")
    scale = x.std(axis=0)
    return df, (x - x.mean(axis=0)) / np.where(scale == 0, 1, scale)


def neighbours(df, x, k):
    pop = df.chemistry.to_numpy()
    d = np.array([np.sqrt(np.mean((x - row)**2, axis=1)) for row in x])
    d[pop[:, None] == pop[None, :]] = np.inf
    if k < 1 or k > np.isfinite(d).sum(axis=1).min():
        raise ValueError("Invalid neighbour count")
    order = np.argsort(d, axis=1)
    distances = np.take_along_axis(d, order, axis=1)
    if np.any(distances[:, k-1] == distances[:, k]):
        raise ValueError(f"Distance tie across rank {k}")
    idx = order[:, :k]
    y = np.log10(df.lifetime.to_numpy())
    df["mean_distance"] = distances[:, :k].mean(axis=1)
    df["lifetime_ratio"] = 10 ** np.abs(y[:, None] - y[idx]).mean(axis=1)
    df["neighbours"] = [" ".join(row) for row in df.cell_id.to_numpy()[idx]]


def draw(df, k, out, xmax, ymax):
    ink, muted = "#172f46", "#465d70"
    fig, ax = plt.subplots(figsize=(8, 6.3))
    fig.subplots_adjust(left=.11, right=.97, top=.83, bottom=.24)
    fig.text(.055, .935, f"Paper inference  ·  {k} nearest cells from other populations",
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
               title="Query cell population", title_fontsize=10, labelcolor=ink)
    fig.savefig(out / f"paper_inference_lifetime_ratio_{k}.png", dpi=300, facecolor="white")
    plt.close(fig)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT / "src/reproduction/data/raw_feature")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/lifetime_ratio")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    df, x = load(args.input_dir)
    neighbours(df, x, args.k)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"paper_inference_lifetime_ratio_{args.k}.csv", index=False)
    draw(df, args.k, out, np.ceil(df.mean_distance.max()*2.08)/2,
         max(2, np.ceil(df.lifetime_ratio.max()*1.04)))
    print(df.chemistry.value_counts(), out)
