"""Plot the measured lifetimes and operating conditions of the prediction cohort.

Place this script in project/src/report/data and run it from any directory. The matching benchmark.npz and benchmark.json
are written together by prepare_prediction_data.py.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
BENCHMARK = PROJECT / "models/report/prediction/benchmark.npz"
OUTPUT = PROJECT / "reports/figures/all_cells"
PANELS = [
    ("cycle_life_efc", "Cycle life", "EFC"),
    ("temperature_C", "Temperature", "°C"),
    ("charge_c_rate", "Charge C-rate", "C"),
    ("discharge_c_rate", "Discharge C-rate", "C"),
]


def load_cells(path):
    manifest = json.loads(path.with_suffix(".json").read_text())
    spec = manifest["feature_sets"]["conditions"]
    with np.load(path, allow_pickle=False) as data:
        ids = pd.Index(data["cell_id"].astype(str), name="cell_id")
        if not ids.is_unique or len(ids) != manifest["n_cells"]:
            raise ValueError("Check cell IDs and the matching benchmark.json")
        # Undo the global standardization used for the regression inputs.
        values = data["conditions"] * np.asarray(spec["scale"]) + np.asarray(spec["mean"])
        values[np.abs(values) < 1e-12] = 0.0  # Remove floating-point residue at zero.
        cells = pd.DataFrame(values, index=ids, columns=spec["columns"])
        cells["cycle_life_efc"] = data["y"]
        cells["chemistry"] = data["chemistry"].astype(str)
    if not np.isfinite(cells[[key for key, _, _ in PANELS]]).all().all():
        raise ValueError("Nonfinite lifetime or operating conditions")
    # Keep pouch sources separate, pooling batches such as PC-b1 and PC-b2.
    cells["source"] = ids.str.split("_").str[0].str.replace(r"-b\d+$", "", regex=True)
    cells["source"] = cells.source.replace({"cmu": "CMU", "samsung": "Samsung",
                                           "tum": "TUM", "vito": "VITO"})
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--group-by", choices=["source", "chemistry"], default="chemistry")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cells = load_cells(args.benchmark)
    groups = list(cells.groupby(args.group_by, sort=True))
    print(f"{len(cells)} unique cells")
    print(cells.groupby(args.group_by).cycle_life_efc.agg(["size", "median"]))
    labels = [f"{name}\n(n={len(group)})" for name, group in groups]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, (key, title, unit) in zip(axes.flat, PANELS):
        ax.boxplot([group[key].to_numpy() for _, group in groups],
                   widths=0.56, patch_artist=True,
                   boxprops=dict(facecolor="#d9eaf4", edgecolor="#285574"),
                   medianprops=dict(color="#b84a0a", linewidth=1.8),
                   flierprops=dict(marker="o", markersize=4, markerfacecolor="none",
                                   markeredgecolor="#285574"))
        ax.set_xticks(range(1, len(groups) + 1), labels, fontsize=8)
        ax.set_title(title, fontsize=13)
        ax.set_ylabel(unit)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e6eb", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"metadata_boxplot_by_{args.group_by}.png"
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
