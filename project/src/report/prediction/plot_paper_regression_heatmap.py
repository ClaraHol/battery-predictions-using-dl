"""Heatmap of regression errors on the paper's released signed physical features."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

ROOT = Path("project/models/report/paper_prediction")
REGIMES = {"loco": "LOCO", "loocv": "LOOCV", "within_chemistry": "Within chemistry"}
MODELS = ["OLS", "Ridge", "ElasticNet", "PLS", "SVR", "GP", "RF", "GB"]
MODEL_LABELS = ["OLS", "Ridge", "Elastic\nNet", "PLS", "SVR", "GP", "RF", "GB"]
FEATURES = {"paper_signed": "Features only", "paper_signed_conditions": "+ Conditions"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows, labels = [], []
    for regime, title in REGIMES.items():
        path = args.input_dir / regime / "summary.csv"
        if not path.exists():
            path = args.input_dir / f"paper_{regime}_summary.csv"
        table = pd.read_csv(path).pivot(index="feature", columns="model", values="mape")
        for feature, label in FEATURES.items():
            rows.append(table.loc[feature, MODELS].to_numpy())
            labels.append(f"{title} — {label}")
    values = np.asarray(rows)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "xtick.labelsize": 9, "ytick.labelsize": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(8.8, 3.9), layout="constrained")
    # Use one shared scale, identical to the earlier LOCO heatmaps.
    image = ax.imshow(values, cmap="YlOrRd", norm=Normalize(40, 200, clip=True), aspect="auto")
    ax.set_xticks(np.arange(len(MODELS)), MODEL_LABELS)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(MODELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for y in (1.5, 3.5):
        ax.axhline(y, color="#666666", lw=1.5)

    for (row, col), value in np.ndenumerate(values):
        r, g, b, _ = image.cmap(image.norm(value))
        color = "white" if 0.2126*r + 0.7152*g + 0.0722*b < 0.48 else "#202020"
        ax.text(col, row, f"{value:.1f}", ha="center", va="center", color=color, fontsize=9)

    ax.set_title("Released physical features — signed difference", loc="left", pad=12)
    cbar = fig.colorbar(image, ax=ax, shrink=0.9, pad=0.02, extend="max")
    cbar.set_label("MAPE (%)")
    for ext in ("png", "pdf"):
        fig.savefig(args.output_dir / f"paper_signed_regression_heatmap.{ext}",
                    dpi=220, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


if __name__ == "__main__":
    main()
