"""Generate lifetime-prediction report figures from the three completed searches."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path("project/models/report/prediction")
REGIMES = {"within_chemistry": "Within chemistry", "loocv": "Global LOOCV", "loco": "LOCO"}
FEATURES = {
    "mlp_original": "RNR Original", "mlp_v3": "RNR Revised",
    "nsf_original": "NSF Original", "nsf_v3": "NSF Revised",
    "raw100": "Paper embedding", "pca14": "PCA embedding",
    "voltage_duration": "Voltage + duration",
}
MODELS = ["OLS", "Ridge", "ElasticNet", "PLS", "SVR", "GP", "RF", "GB"]
MODEL_LABELS = ["OLS", "Ridge", "Elastic\nNet", "PLS", "SVR", "GP", "RF", "GB"]
CHEMISTRIES = ["25R", "HG2", "M1A", "MJ1", "PA", "PBC", "PD", "VTC5A", "VTC6"]
SHORT_LABELS = [label.replace(" ", "\n", 1) if label != "Voltage + duration"
                else "Voltage +\nduration" for label in FEATURES.values()]
BLUE, ORANGE, GRAY = "#2876a6", "#d27b29", "#777777"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": "white", "figure.facecolor": "white",
})


def read_results(root, regime, kind, index):
    # Native benchmark directory layout; also accepts the exported flat files.
    path = root / regime / (kind + ".csv")
    if not path.exists():
        path = root / f"{kind}_{regime}.csv"
    if not path.exists() and regime == "within_chemistry":
        path = root / f"{kind}_within_chemestry.csv"
    data = pd.read_csv(path).set_index(index)
    if not data.index.is_unique:
        raise ValueError(f"Duplicate entries for {index} in {path}")
    return data


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def annotated_heatmap(ax, values, row_labels, column_labels, cmap, norm, fmt=".1f"):
    image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(column_labels)), column_labels)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(column_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for (row, col), value in np.ndenumerate(values):
        r, g, b, _ = image.cmap(image.norm(value))
        text_color = "white" if 0.2126*r + 0.7152*g + 0.0722*b < 0.48 else "#202020"
        ax.text(col, row, format(value, fmt), ha="center", va="center",
                color=text_color, fontsize=9)
    return image


def regression_heatmaps(summary, out, metric, suffix):
    for regime, title in REGIMES.items():
        # In-distribution plots share a scale; LOCO has its own wider scale.
        lo, hi = (40, 200) if regime == "loco" else (15, 70)
        for conditions in (False, True):
            keys = [f + ("_conditions" if conditions else "") for f in FEATURES] + ["conditions"]
            table = summary[regime][metric].unstack("model").loc[keys, MODELS]
            fig, ax = plt.subplots(figsize=(8.5, 4.9), layout="constrained")
            image = annotated_heatmap(ax, table.to_numpy(),
                                      list(FEATURES.values()) + ["Conditions only"],
                                      MODEL_LABELS, "YlOrRd", Normalize(lo, hi, clip=True))
            ax.axhline(len(FEATURES)-0.5, color="#666666", lw=1.5)
            ax.set_title(f"{title} — " + ("Features + conditions" if conditions else "Features only"),
                         loc="left", pad=12)
            cbar = fig.colorbar(image, ax=ax, shrink=0.9, pad=0.02,
                                extend="max" if table.to_numpy().max() > hi else "neither")
            cbar.set_label(("Macro MAPE" if metric == "macro_mape" else "MAPE") + " (%)")
            tag = "conditions" if conditions else "features"
            save(fig, out, f"heatmap_{regime}_{tag}{suffix}")


def regression_comparison(summary, out, metric, suffix):
    """Fixed SVR: compare validation strategies without choosing models on test errors."""
    keys = list(FEATURES)
    y = np.arange(len(keys))
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(9.0, 4.0),
                                     gridspec_kw={"width_ratios": [1.22, 1]},
                                     layout="constrained")
    for regime, color, shift, marker in [
        ("within_chemistry", BLUE, -0.17, "o"), ("loocv", ORANGE, 0.17, "s")
    ]:
        values = summary[regime].xs("SVR", level="model").loc[keys, metric]
        left.scatter(values, y+shift, color=color, marker=marker, s=43,
                     label=REGIMES[regime], zorder=3)
    values = summary["loco"].xs("SVR", level="model").loc[keys, metric]
    right.scatter(values, y, color=GRAY, s=43, zorder=3)
    baseline = summary["within_chemistry"].loc[("baseline", "mean_training"), metric]
    loco_baseline = summary["loco"].loc[("baseline", "mean_training"), metric]
    left.axvline(baseline, color="#818181", linestyle="--", linewidth=1.3,
                 label="Chemistry mean")
    right.axvline(loco_baseline, color="#818181", linestyle="--", linewidth=1.3,
                  label="Training mean")
    left.set_yticks(y, FEATURES.values())
    left.invert_yaxis()
    ylabel = "Macro MAPE (%)" if metric == "macro_mape" else "MAPE (%)"
    for ax, title in [(left, "Known chemistries"), (right, "Unseen chemistries (LOCO)")]:
        ax.set_title(title, loc="left")
        ax.set_xlabel(ylabel)
        ax.set_xlim(left=0)
        ax.grid(axis="x", color="#dedede", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2),
                  frameon=False, fontsize=9, ncol=1)
    left.set_xlim(0, max(52, baseline*1.12))
    right.set_xlim(0, max(loco_baseline*1.12, values.max()*1.12))
    fig.suptitle("RBF-SVR — features only", fontsize=11)
    save(fig, out, "validation_strategy_comparison"+suffix)


def sampling_comparison(summary, out, metric, suffix):
    """Positive difference = the revised prior worsens the error."""
    rows = [("mlp", ""), ("mlp", "_conditions"), ("nsf", ""), ("nsf", "_conditions")]
    labels = ["RNR", "RNR + conditions", "NSF", "NSF + conditions"]
    delta = {}
    for regime in REGIMES:
        s = summary[regime].xs("SVR", level="model")[metric]
        delta[regime] = np.array([s[f"{p}_v3{c}"] - s[f"{p}_original{c}"] for p, c in rows])
    y = np.arange(len(rows))
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(8.8, 3.6),
                                     gridspec_kw={"width_ratios": [1.25, 1]},
                                     layout="constrained")
    # Independent scales preserve small within/global changes.
    for regime, color, marker, shift in [
        ("within_chemistry", BLUE, "o", -0.14), ("loocv", ORANGE, "s", 0.14)
    ]:
        values = delta[regime]
        left.scatter(values, y+shift, marker=marker, color=color, s=45,
                     label=REGIMES[regime], zorder=3)
        for x, yy in zip(values, y+shift):
            left.annotate(f"{x:+.2f}", (x, yy), xytext=(6, 0), textcoords="offset points",
                          ha="left", va="center", fontsize=8, color=color)
    values = delta["loco"]
    right.scatter(values, y, color=GRAY, s=45, zorder=3)
    for x, yy in zip(values, y):
        right.annotate(f"{x:+.2f}", (x, yy), xytext=(6, 0), textcoords="offset points",
                       ha="left", va="center", fontsize=8, color="#444444")
    left.set_yticks(y, labels)
    left.invert_yaxis()
    a = max(np.abs(delta["within_chemistry"]).max(), np.abs(delta["loocv"]).max())
    b = np.abs(values).max()
    left.set_xlim(-a*1.55, a*1.55)
    right.set_xlim(-b*1.3, b*1.35)
    for ax, title in [(left, "Known chemistries"), (right, "Unseen chemistries (LOCO)")]:
        ax.axvline(0, color="#656565", linewidth=1.0)
        ax.set_title(title, loc="left")
        ax.set_xlabel(("Macro MAPE" if metric == "macro_mape" else "MAPE") + " difference (pp)")
        ax.grid(axis="x", color="#e1e1e1", linewidth=0.8)
        ax.set_axisbelow(True)
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False,
                fontsize=9, ncol=2)
    fig.suptitle("RBF-SVR — Revised minus Original (negative values indicate lower error)", fontsize=11)
    save(fig, out, "sampling_strategy_comparison"+suffix)


def transfer_heatmap(chemistry, out):
    """Positive = global training hurts, negative = global training helps."""
    for conditions in (False, True):
        keys = [f + ("_conditions" if conditions else "") for f in FEATURES]
        data = {}
        for regime in ["loocv", "within_chemistry"]:
            data[regime] = chemistry[regime].xs("SVR", level="model").mape.unstack("feature")
        table = (data["loocv"] - data["within_chemistry"]).loc[CHEMISTRIES, keys]
        labels = SHORT_LABELS
        n = chemistry["loocv"].xs(("mlp_original", "SVR"), level=("feature", "model")).n
        rows = [f"{c} ({n[c]})" for c in CHEMISTRIES]
        fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
        image = annotated_heatmap(ax, table.to_numpy(), rows, labels, "RdBu_r",
                                  TwoSlopeNorm(vmin=-20, vcenter=0, vmax=20), fmt="+.1f")
        ax.set_title("Knowledge transfer (RBF-SVR) — " + ("features + conditions" if conditions else "features only"),
                     loc="left", pad=12)
        ax.set_ylabel("Chemistry (number of cells)")
        cbar = fig.colorbar(image, ax=ax, shrink=0.90, pad=0.03, extend="both")
        cbar.set_label("Global − within MAPE (pp)")
        ax.set_xlabel("Negative: global training helps   |   Positive: global training hurts",
                      labelpad=12)
        save(fig, out, "knowledge_transfer_" + ("conditions" if conditions else "features"))


def loco_chemistry_heatmap(chemistry, out):
    """Absolute per-chemistry LOCO error and the training-mean baseline."""
    d = chemistry["loco"]
    table = d.xs("SVR", level="model").mape.unstack("feature").loc[CHEMISTRIES, list(FEATURES)]
    table["mean_training"] = d.xs(("baseline", "mean_training"), level=("feature", "model")).mape
    n = d.xs(("mlp_original", "SVR"), level=("feature", "model")).n
    fig, ax = plt.subplots(figsize=(8.8, 5), layout="constrained")
    image = annotated_heatmap(ax, table.to_numpy(), [f"{c} ({n[c]})" for c in CHEMISTRIES],
                              SHORT_LABELS + ["Training\nmean"], "YlOrRd", Normalize(0, 200, clip=True))
    ax.axvline(len(FEATURES)-0.5, color="#666666", lw=1.5)
    ax.set_title("LOCO by chemistry (RBF-SVR) — features only", loc="left", pad=12)
    ax.set_ylabel("Chemistry (number of cells)")
    fig.colorbar(image, ax=ax, shrink=0.90, pad=0.03, extend="max").set_label("MAPE (%)")
    save(fig, out, "loco_by_chemistry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--metric", choices=["mape", "macro_mape"], default="mape")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {k: read_results(args.input_dir, k, "summary", ["feature", "model"])
               for k in REGIMES}
    chemistry = {k: read_results(args.input_dir, k, "chemistry_metrics",
                                ["feature", "model", "chemistry"]) for k in REGIMES}
    suffix = "_macro" if args.metric == "macro_mape" else ""
    regression_heatmaps(summary, args.output_dir, args.metric, suffix)
    regression_comparison(summary, args.output_dir, args.metric, suffix)
    sampling_comparison(summary, args.output_dir, args.metric, suffix)
    if args.metric == "mape":
        transfer_heatmap(chemistry, args.output_dir)
        loco_chemistry_heatmap(chemistry, args.output_dir)
    print("Saved figures to", args.output_dir)


if __name__ == "__main__":
    main()
