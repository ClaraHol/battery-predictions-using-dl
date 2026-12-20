"""Plot saved SVR lifetime predictions for three validation protocols."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("project/models/report/prediction")
REGIMES = {
    "within_chemistry": "Leave one cell out within each chemistry",
    "loocv": "Leave one cell out across all chemistries",
    "loco": "Leave one chemistry out (LOCO)",
}
FEATURES = {"mlp_v3": "RNR Revised", "nsf_v3": "NSF Revised", "pca14": "PCA embedding"}
CHEMISTRIES = ["25R", "HG2", "M1A", "MJ1", "PA", "PBC", "PD", "VTC5A", "VTC6"]


def read_predictions(root, regime):
    paths = [root / regime / "cell_predictions.csv", root / f"cell_predictions_{regime}.csv"]
    if regime == "within_chemistry":
        paths.append(root / "cell_predictions_within_chemestry.csv")
    for path in paths:
        if path.is_file():
            return pd.read_csv(path, dtype={"cell_id": str})
    raise FileNotFoundError("Missing predictions. Checked " + ", ".join(map(str, paths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--conditions", action="store_true", help="Include operating conditions")
    parser.add_argument("--scale", choices=["auto", "log", "linear"], default="auto")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    suffix = "_conditions" if args.conditions else ""
    panels = {}
    reference = None
    for regime in REGIMES:
        df = read_predictions(args.input_dir, regime)
        for feature in FEATURES:
            key = feature + suffix
            d = df.loc[(df.model == "SVR") & (df.feature == key)]
            if d.empty:
                raise ValueError(f"No SVR predictions for {regime}/{key}")
            if d.cell_id.duplicated().any() or d[["cell_id", "chemistry"]].isna().any().any():
                raise ValueError(f"Duplicate cells or missing identifiers in {regime}/{key}")
            d = d.set_index("cell_id").sort_index()
            if not np.isfinite(d[["y_true", "y_pred"]]).all().all() or (d.y_true <= 0).any():
                raise ValueError(f"Invalid lifetimes for {regime}/{key}")
            if reference is None:
                reference = d[["chemistry", "y_true"]]
            elif not (d.index.equals(reference.index)
                      and d.chemistry.equals(reference.chemistry)
                      and np.allclose(d.y_true, reference.y_true)):
                raise ValueError(f"Different evaluation cells for {regime}/{key}")
            panels[regime, feature] = d

    values = np.concatenate([d[["y_true", "y_pred"]].to_numpy().ravel()
                             for d in panels.values()])
    scale = args.scale
    if scale == "auto":
        scale = "log" if values.min() > 0 else "linear"
        if scale == "linear":
            print(f"Minimum prediction {values.min():g} EFC. Using linear axes for all figures.")
    if scale == "log":
        if values.min() <= 0:
            raise ValueError("Nonpositive predictions cannot be shown on log axes. Use --scale linear.")
        limits = (values.min() / 1.15, values.max() * 1.15)
    else:
        span = max(values.max() - min(0, values.min()), 1)
        limits = (min(0, values.min() - 0.03 * span), values.max() + 0.04 * span)

    present = reference.chemistry.unique()
    chemistries = [c for c in CHEMISTRIES if c in present]
    chemistries += sorted(set(present) - set(chemistries))
    colors = plt.get_cmap("tab10").colors
    markers = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "h"]
    styles = {c: (colors[i % len(colors)], markers[i % len(markers)])
              for i, c in enumerate(chemistries)}

    tag = "conditions" if args.conditions else "features"
    inputs = "Features + operating conditions" if args.conditions else "Features only"
    for regime, title in REGIMES.items():
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.65), sharex=True, sharey=True)
        fig.subplots_adjust(left=.09, right=.985, top=.755, bottom=.22, wspace=.12)
        fig.suptitle(f"SVR lifetime prediction — {title}", fontsize=13, y=.985)
        fig.text(.5, .896, inputs, ha="center", color="#455568", fontsize=10)
        for ax, (feature, label) in zip(axes, FEATURES.items()):
            d = panels[regime, feature]
            ax.set(xscale=scale, yscale=scale, xlim=limits, ylim=limits)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=9)
            ax.plot(limits, limits, "--", color="#777777", linewidth=1.1, zorder=1)
            for chemistry in chemistries:
                group = d[d.chemistry == chemistry]
                color, marker = styles[chemistry]
                ax.scatter(group.y_true, group.y_pred, s=22, alpha=.8,
                           color=color, marker=marker, edgecolors="white",
                           linewidths=.3, label=chemistry, zorder=3)
            mape = 100 * np.mean(np.abs(d.y_pred - d.y_true) / d.y_true)
            ax.grid(color="#e5e5e5", linewidth=.7)
            ax.set_axisbelow(True)
            ax.set_title(f"{label}\nMAPE {mape:.1f}%", fontsize=11, pad=8)

        axes[0].set_ylabel("Predicted lifetime (EFC)")
        fig.supxlabel("Measured lifetime (EFC)", y=.11, fontsize=11)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .012),
                   ncol=len(chemistries), frameon=False, handletextpad=.3,
                   columnspacing=1., fontsize=9)
        path = args.output_dir / f"svr_lifetime_{regime}_{tag}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.1)
        print(f"Saved {path}")
        plt.close(fig)
    print(f"{scale} axes, {len(reference)} cells in each panel")


if __name__ == "__main__":
    main()
