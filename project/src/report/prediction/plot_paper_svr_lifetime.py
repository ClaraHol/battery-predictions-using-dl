"""Plot saved SVR lifetime predictions from the released paper features."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("project/models/report/paper_prediction")
REGIMES = {"within_chemistry": "Within chemistry", "loocv": "LOOCV", "loco": "LOCO"}
# Preserve colors and markers from the corresponding plots of our data.
CHEMISTRIES = ["25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6", "POUCH"]
STYLE = dict(zip(CHEMISTRIES, [(0, "o"), (1, "s"), (2, "^"), (3, "D"),
                              (7, "<"), (8, ">"), (9, "P")]))


def read_predictions(root, regime, feature):
    path = root / regime / "cell_predictions.csv"
    if not path.exists():
        path = root / f"paper_{regime}_cell_predictions.csv"
    if not path.exists():
        path = root / f"cell_predictions_{regime}.csv"
    df = pd.read_csv(path)
    d = df.loc[(df.model == "SVR") & (df.feature == feature)]
    if d.empty:
        raise ValueError(f"No SVR predictions for {regime}/{feature}")
    d = d.set_index("cell_id", verify_integrity=True).sort_index()
    if not np.isfinite(d[["y_true", "y_pred"]]).all().all() or (d.y_true <= 0).any():
        raise ValueError(f"Invalid lifetimes for {regime}/{feature}")
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--features-only", action="store_true",
                        help="Omit operating conditions (included by default)")
    parser.add_argument("--scale", choices=["auto", "log", "linear"], default="auto")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    feature = "paper_signed" if args.features_only else "paper_signed_conditions"
    data = {r: read_predictions(args.input_dir, r, feature) for r in REGIMES}
    reference = next(iter(data.values()))
    for r, d in data.items():
        if not (d.index.equals(reference.index)
                and d.chemistry.equals(reference.chemistry)
                and np.allclose(d.y_true, reference.y_true)):
            raise ValueError(f"Different evaluation cells in {r}")
    unexpected = set(reference.chemistry) - set(CHEMISTRIES)
    if unexpected:
        raise ValueError(f"Unknown chemistries: {unexpected}")

    values = np.concatenate([d[["y_true", "y_pred"]].to_numpy().ravel()
                             for d in data.values()])
    scale = args.scale
    if scale == "auto":
        scale = "log" if values.min() > 0 else "linear"
    if scale == "log":
        if values.min() <= 0:
            raise ValueError("Nonpositive predictions cannot be shown on log axes.")
        limits = (values.min() / 1.15, values.max() * 1.15)
    else:
        span = max(values.max() - min(0, values.min()), 1)
        limits = (min(0, values.min() - 0.03 * span), values.max() + 0.04 * span)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 4.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.77, bottom=0.23, wspace=0.10)
    fig.suptitle("SVR — Released physical features", fontsize=12, y=0.97)

    for ax, (regime, label) in zip(axes, REGIMES.items()):
        d = data[regime]
        ax.set(xscale=scale, yscale=scale, xlim=limits, ylim=limits)
        ax.set_aspect("equal", adjustable="box")
        ax.plot(limits, limits, "--", color="#777777", linewidth=1.1, zorder=1)
        for chemistry in CHEMISTRIES:
            group = d[d.chemistry == chemistry]
            if group.empty:
                continue
            color, marker = STYLE[chemistry]
            ax.scatter(group.y_true, group.y_pred, s=22, alpha=0.8,
                       color=colors[color], marker=marker, edgecolors="white",
                       linewidths=0.3, label=chemistry, zorder=3)
        mape = 100 * np.mean(np.abs(d.y_pred - d.y_true) / d.y_true)
        ax.set_title(f"{label}\nMAPE: {mape:.1f}%", fontsize=11, pad=8)
        ax.grid(color="#e5e5e5", linewidth=0.7)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Predicted lifetime (EFC)")
    fig.supxlabel("Measured lifetime (EFC)", y=0.115)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=len(labels), frameon=False, handletextpad=0.3,
               columnspacing=1.0, fontsize=9)

    tag = "features" if args.features_only else "conditions"
    for ext in ("pdf", "png"):
        path = args.output_dir / f"paper_svr_lifetime_{tag}.{ext}"
        fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.1)
        print(f"Saved {path}")
    plt.close(fig)
    print(f"{scale} axes; {len(reference)} cells in each panel")


if __name__ == "__main__":
    main()
