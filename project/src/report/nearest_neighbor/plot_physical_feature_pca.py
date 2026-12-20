"""Descriptive PCA of four inferred feature sets. No neighbour ranking uses these scores."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from neighbor_data import FILES, LABELS, LIFE, OUTPUT


def project(features, weights, mode, root):
    panels, vectors, scores = {}, [], []
    for key in FILES:
        frame = features[key].loc[:, weights.loc[weights.representation == key, "column"]]
        z = StandardScaler().fit_transform(frame)
        if mode == "svr":
            w = weights.loc[weights.representation == key].set_index("column").weight
            z *= np.sqrt(w.loc[frame.columns].to_numpy())
        if not np.isfinite(z).all() or np.linalg.matrix_rank(z) < 2:
            continue
        model = PCA(svd_solver="full")
        pc = model.fit_transform(z)
        panels[key] = (pc, model.explained_variance_ratio_)
        scores.append(pd.DataFrame(dict(representation=key, cell_id=frame.index,
                                         PC1=pc[:, 0], PC2=pc[:, 1])))
        for i, vector in enumerate(model.components_):
            vectors.append(pd.DataFrame(dict(representation=key, component=i+1,
                           variance_ratio=model.explained_variance_ratio_[i],
                           feature=frame.columns, coefficient=vector,
                           loading=vector*np.sqrt(model.explained_variance_[i]))))
    if panels:
        pd.concat(vectors).to_csv(root / f"pca_{mode}_loadings.csv", index=False)
        pd.concat(scores).to_csv(root / f"pca_{mode}_scores.csv", index=False)
    return panels


def draw(panels, meta, mode, color_by, folder):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.3))
    fig.subplots_adjust(left=.1, right=.95, top=.87, bottom=.16, wspace=.28, hspace=.45)
    title = "Standardized features" if mode == "uniform" else "SVR-weighted features (exploratory)"
    fig.suptitle(f"{title}  ·  {color_by}", fontsize=14, y=.97)
    chemistry = meta.chemistry
    styles = dict(zip(sorted(chemistry.unique()), plt.get_cmap("tab20").colors[::2]))
    norm = LogNorm(vmin=meta[LIFE].min(), vmax=meta[LIFE].max())
    for key, ax in zip(FILES, axes.flat):
        ax.set_title(LABELS[key], fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        if key not in panels:
            ax.text(.5, .5, "Fewer than two usable dimensions", ha="center", transform=ax.transAxes)
            continue
        pc, variance = panels[key]
        ax.set_xlabel(f"PC1  ({variance[0]:.1%})")
        ax.set_ylabel(f"PC2  ({variance[1]:.1%})")
        style = dict(s=21, edgecolors="white", linewidths=.35, alpha=.86)
        if color_by == "Chemistry":
            ax.scatter(pc[:, 0], pc[:, 1], c=chemistry.map(styles).tolist(), **style)
        else:
            ax.scatter(pc[:, 0], pc[:, 1], c=meta[LIFE], cmap="viridis", norm=norm, **style)
    if color_by == "Chemistry":
        handles = [Line2D([], [], marker="o", color=c, ls="", label=k) for k, c in styles.items()]
        fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    else:
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"),
                           cax=fig.add_axes([.28, .068, .48, .021]), orientation="horizontal")
        ticks = np.geomspace(norm.vmin, norm.vmax, 5)
        bar.set_ticks(ticks, labels=[f"{t:.0f}" for t in ticks])
        bar.minorticks_off()
        bar.set_label("Measured lifetime (EFC, logarithmic scale)")
    fig.savefig(folder / f"pca_{mode}_{color_by.lower()}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUTPUT)
    root = parser.parse_args().input_dir
    meta = pd.read_csv(root / "cells.csv", dtype={"cell_id": str}).set_index("cell_id")
    data = pd.read_csv(root / "features.csv", dtype={"cell_id": str})
    x = {name: group.drop(columns="representation").set_index("cell_id")
         for name, group in data.groupby("representation")}
    if any(not frame.index.equals(meta.index) for frame in x.values()):
        raise ValueError("PCA cell IDs differ from saved metadata")
    weights = pd.read_csv(root / "pca_weights.csv")
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    for mode in ("uniform", "svr"):
        panels = project(x, weights, mode, root)
        for label in ("Chemistry", "Lifetime"):
            draw(panels, meta, mode, label, folder)


if __name__ == "__main__":
    main()
