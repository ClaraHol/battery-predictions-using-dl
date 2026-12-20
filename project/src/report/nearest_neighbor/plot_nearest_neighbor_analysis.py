"""Plot saved distance diagnostics without fitting models."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from neighbor_data import REPRESENTATIONS, LABELS, OUTPUT

SCOPES = {"within_chemistry": "Same chemistry", "same_protocol": "Same chemistry & protocol",
          "loco": "Other chemistries"}
METRICS = {"uniform": "Equal weights", "svr": "SVR weights"}
COLORS = ["#1465a5", "#008477", "#b74721", "#7848a1", "#bd8310"]


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rank_plot(d, title, path):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey="col")
    fig.subplots_adjust(hspace=.40, wspace=.23, top=.82, bottom=.18, left=.10)
    fig.suptitle(title, y=.98, fontsize=14)
    for i, (metric, label) in enumerate(METRICS.items()):
        for j, (scope, subtitle) in enumerate(SCOPES.items()):
            ax = axes[i, j]
            part = d[(d.scope == scope) & (d.distance == metric)]
            if i == 0:
                ax.set_title(subtitle, fontsize=11, pad=23)
            if j == 0:
                ax.set_ylabel(label + "\nMean |Δ log₁₀(EFC)|")
            if i == 1:
                ax.set_xlabel("Neighbour rank")
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=.2)
            if part.empty:
                ax.text(.5, .5, "No shared queries", ha="center", transform=ax.transAxes)
                continue
            base = part[part.representation == "mlp_original"].sort_values("rank")
            for key, color in zip(REPRESENTATIONS, COLORS):
                p = part[part.representation == key].sort_values("rank")
                ax.plot(p["rank"], p.gap_log, ".-", lw=1.5, color=color)
            ax.plot(base["rank"], base.random_log, ".--", color="#333333", lw=1.4)
            ticks = MaxNLocator(4, integer=True).tick_values(1, len(base))
            ax.set_xticks(sorted({1, len(base), *ticks[(ticks > 2) & (ticks < len(base)-1)]}))
            ax.text(.5, 1.03, f"Queries at ranks 1 and {len(base)}  ·  {base.n.iloc[0]} and {base.n.iloc[-1]}"
                    if len(base)>1 else f"{base.n.iloc[0]} queries", fontsize=8,
                    ha="center", transform=ax.transAxes, color="#555555")
    for j, scope in enumerate(SCOPES):
        peak = d.loc[d.scope == scope, ["gap_log", "random_log"]].max().max()
        if np.isfinite(peak) and peak > 0:
            axes[0, j].set_ylim(0, peak*1.12)
    legend = [Line2D([], [], color=c, label=LABELS[k]) for k, c in zip(REPRESENTATIONS, COLORS)]
    legend.append(Line2D([], [], color="#333333", ls="--", label="Random candidate"))
    fig.legend(handles=legend, loc="lower center", ncol=6, frameon=False, fontsize=8.5, columnspacing=1.2)
    save(fig, path)


def heatmap(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.7), sharey=True, layout="constrained")
    fig.suptitle("Feature distance and absolute log-lifetime difference", fontsize=14)
    keys = [(k, "features") for k in REPRESENTATIONS] + [(k, "combined") for k in REPRESENTATIONS]
    keys.append(("conditions", "conditions"))
    names = [LABELS[k] + (" + conditions" if m == "combined" else "") for k, m in keys]
    for ax, (metric, title) in zip(axes, METRICS.items()):
        d = df[df.distance == metric].set_index(["representation", "features", "scope"])
        values = np.full((len(keys), 3), np.nan)
        for i, key in enumerate(keys):
            for j, scope in enumerate(SCOPES):
                idx = (*key, scope)
                if idx in d.index:
                    r = d.loc[idx]
                    val = values[i, j] = r.mean_spearman_log
                    if np.isfinite(val):
                        ax.text(j, i, f"{val:.2f}  ({int(r.n_correlations)})", ha="center", va="center",
                                color="white" if abs(val) > .62 else "#20252a", fontsize=9)
                        continue
                ax.text(j, i, "—", ha="center", va="center")
        im = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_facecolor("#ececec")
        ax.set_yticks(range(len(names)), names, fontsize=9)
        ax.set_xticks(range(3), ["Same\nchemistry", "Same chemistry\n& protocol", "Other\nchemistries"], fontsize=9)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=11)
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes, shrink=.85, label="Mean per-cell Spearman ρ")
    fig.supxlabel("Parentheses give the number of cells with a defined correlation. A dash means unavailable.", fontsize=9)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    folder = args.input_dir / "figures"
    folder.mkdir(exist_ok=True)
    data = pd.read_csv(args.input_dir / "matched_rank_curves.csv")
    for mode, title in [("features", "Physical features and voltage PCA"),
                        ("combined", "Physical features and voltage PCA, each with operating conditions")]:
        rank_plot(data[data.features == mode], title, folder / f"rank_{mode}.png")
    heatmap(pd.read_csv(args.input_dir / "summary.csv"), folder / "distance_correlations.png")


if __name__ == "__main__":
    main()
