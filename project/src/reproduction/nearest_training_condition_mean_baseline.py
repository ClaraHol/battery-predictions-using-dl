#!/usr/bin/env python3
"""
Nearest-training-condition mean-lifetime baseline for Case 1 pouch cells.

Run from project/src/reproduction:

    python3 nearest_training_condition_mean_baseline.py

The primary baseline uses only the public operating-condition clusters that
survive the paper's >=7-cell filter, i.e. the coordinates used to train the
final SVR meta-predictor. For every pouch operating-condition cluster:

  1. Standardize (temperature, charge C-rate, discharge C-rate) using a
     StandardScaler fitted on the retained public training coordinates,
     exactly as the Oracle does for f_ope.
  2. Find the nearest retained public training coordinate in standardized
     Euclidean distance.
  3. Predict every pouch cell at that condition with the mean lifetime of
     that public training cluster.

No pouch lifetime labels are used to choose the neighbour or construct the
prediction. Pouch labels are used only after prediction for evaluation.

For comparison, the script also computes the same nearest-condition baseline
using all public clusters before the >=7-cell filter.

Outputs:
    nearest_training_condition_mean_summary.json
    nearest_training_condition_mean_cells.csv
    nearest_training_condition_mean_conditions.csv
    nearest_training_condition_mean_groups.csv
"""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.preprocessing import StandardScaler

from case1_data_preparation import generate_data_list_group_mape


OUT_SUMMARY = Path("nearest_training_condition_mean_summary.json")
OUT_CELLS = Path("nearest_training_condition_mean_cells.csv")
OUT_CONDITIONS = Path("nearest_training_condition_mean_conditions.csv")
OUT_GROUPS = Path("nearest_training_condition_mean_groups.csv")

ORACLE_CELL_MAPE_REFERENCE = 0.09128645286871812
ORACLE_GROUP_MAPE_REFERENCE = 0.06351251018336462


def environment_info():
    return {
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs(y_true - y_pred) / y_true
    return {
        "n": int(len(y_true)),
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
    }


def build_baseline(train_coords, train_data, test_coords, test_data, label):
    train_coords = np.asarray(train_coords, dtype=float)
    test_coords = np.asarray(test_coords, dtype=float)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_coords)
    test_scaled = scaler.transform(test_coords)

    train_means = np.asarray(
        [np.mean(np.asarray(cluster)[:, 28].astype(float)) for cluster in train_data],
        dtype=float,
    )
    train_sizes = np.asarray([len(cluster) for cluster in train_data], dtype=int)

    cell_rows = []
    condition_rows = []

    for test_idx, (test_coord, test_cluster) in enumerate(zip(test_coords, test_data)):
        distances = np.linalg.norm(train_scaled - test_scaled[test_idx], axis=1)
        nearest_idx = int(np.argmin(distances))

        nearest_coord = train_coords[nearest_idx]
        prediction = float(train_means[nearest_idx])
        distance = float(distances[nearest_idx])

        test_cluster = np.asarray(test_cluster)
        y_true = test_cluster[:, 28].astype(float)

        # Case 1 pouch cluster rows contain:
        # 28 features, lifetime, group id, cell id.
        group_ids = (
            test_cluster[:, 29].astype(float)
            if test_cluster.shape[1] > 29
            else np.full(len(test_cluster), np.nan)
        )
        cell_ids = (
            test_cluster[:, 30].astype(float)
            if test_cluster.shape[1] > 30
            else np.arange(len(test_cluster), dtype=float)
        )

        y_pred = np.full(len(y_true), prediction, dtype=float)
        ape = np.abs(y_true - y_pred) / y_true

        condition_rows.append(
            {
                "baseline": label,
                "test_condition_index": int(test_idx),
                "test_temperature": float(test_coord[0]),
                "test_charge_c": float(test_coord[1]),
                "test_discharge_c": float(test_coord[2]),
                "n_test_cells": int(len(y_true)),
                "test_mean_lifetime": float(np.mean(y_true)),
                "nearest_train_condition_index": nearest_idx,
                "nearest_train_temperature": float(nearest_coord[0]),
                "nearest_train_charge_c": float(nearest_coord[1]),
                "nearest_train_discharge_c": float(nearest_coord[2]),
                "nearest_train_n_cells": int(train_sizes[nearest_idx]),
                "nearest_train_mean_lifetime": prediction,
                "standardized_distance": distance,
                "condition_mape": float(np.mean(ape)),
                "condition_mae": float(np.mean(np.abs(y_true - y_pred))),
            }
        )

        for local_idx in range(len(y_true)):
            cell_rows.append(
                {
                    "baseline": label,
                    "test_condition_index": int(test_idx),
                    "test_temperature": float(test_coord[0]),
                    "test_charge_c": float(test_coord[1]),
                    "test_discharge_c": float(test_coord[2]),
                    "group_id": float(group_ids[local_idx]),
                    "cell_id": float(cell_ids[local_idx]),
                    "true_lifetime": float(y_true[local_idx]),
                    "predicted_lifetime": prediction,
                    "ape": float(ape[local_idx]),
                    "nearest_train_condition_index": nearest_idx,
                    "nearest_train_temperature": float(nearest_coord[0]),
                    "nearest_train_charge_c": float(nearest_coord[1]),
                    "nearest_train_discharge_c": float(nearest_coord[2]),
                    "nearest_train_n_cells": int(train_sizes[nearest_idx]),
                    "nearest_train_mean_lifetime": prediction,
                    "standardized_distance": distance,
                }
            )

    cells = pd.DataFrame(cell_rows)
    conditions = pd.DataFrame(condition_rows)

    cell_metrics = metrics(cells["true_lifetime"], cells["predicted_lifetime"])

    # Match the paper's group-level metric: average observed and predicted
    # lifetime within each of the 37 pouch group IDs, then compute MAPE.
    valid_groups = cells[np.isfinite(cells["group_id"])].copy()
    groups = (
        valid_groups.groupby("group_id", as_index=False)
        .agg(
            n_cells=("true_lifetime", "size"),
            true_group_mean=("true_lifetime", "mean"),
            predicted_group_mean=("predicted_lifetime", "mean"),
        )
    )
    groups["baseline"] = label
    groups["group_ape"] = (
        np.abs(groups["true_group_mean"] - groups["predicted_group_mean"])
        / groups["true_group_mean"]
    )

    group_metrics = metrics(
        groups["true_group_mean"],
        groups["predicted_group_mean"],
    )

    # Condition-level diagnostic: one point per distinct pouch operating
    # condition, comparing mean observed lifetime with the neighbour mean.
    condition_metrics = metrics(
        conditions["test_mean_lifetime"],
        conditions["nearest_train_mean_lifetime"],
    )

    return cells, conditions, groups, {
        "cell": cell_metrics,
        "group": group_metrics,
        "condition": condition_metrics,
        "n_train_clusters": int(len(train_coords)),
        "mean_nearest_standardized_distance": float(
            conditions["standardized_distance"].mean()
        ),
        "median_nearest_standardized_distance": float(
            conditions["standardized_distance"].median()
        ),
        "max_nearest_standardized_distance": float(
            conditions["standardized_distance"].max()
        ),
    }


def main():
    print("=== Environment ===")
    env = environment_info()
    for key, value in env.items():
        if key != "python_full":
            print(f"{key:14s}: {value}")
    print()

    # Coordinates and lifetime labels are the same at EFC0/EFC50; use EFC50
    # because it is the source used for the final model's coordinate lists.
    (
        train_coords,
        train_data,
        test_coords,
        test_data,
        _,
        _,
    ) = generate_data_list_group_mape(50)

    # Copy so this diagnostic never mutates the released data structures.
    train_coords_all = [np.asarray(x, dtype=float).copy() for x in train_coords]
    train_data_all = [np.asarray(x).copy() for x in train_data]
    test_coords = [np.asarray(x, dtype=float).copy() for x in test_coords]
    test_data = [np.asarray(x).copy() for x in test_data]

    keep = [i for i, cluster in enumerate(train_data_all) if len(cluster) >= 7]
    train_coords_retained = [train_coords_all[i] for i in keep]
    train_data_retained = [train_data_all[i] for i in keep]

    print(f"Raw public operating-condition clusters : {len(train_coords_all)}")
    print(f"Retained >=7 training clusters          : {len(train_coords_retained)}")
    print(f"Pouch operating-condition clusters      : {len(test_coords)}")
    print(f"Pouch cells                             : {sum(len(x) for x in test_data)}")
    print()

    retained = build_baseline(
        train_coords_retained,
        train_data_retained,
        test_coords,
        test_data,
        "nearest_retained_ge7",
    )
    all_clusters = build_baseline(
        train_coords_all,
        train_data_all,
        test_coords,
        test_data,
        "nearest_all_public_clusters",
    )

    cells = pd.concat([retained[0], all_clusters[0]], ignore_index=True)
    conditions = pd.concat([retained[1], all_clusters[1]], ignore_index=True)
    groups = pd.concat([retained[2], all_clusters[2]], ignore_index=True)

    cells.to_csv(OUT_CELLS, index=False)
    conditions.to_csv(OUT_CONDITIONS, index=False)
    groups.to_csv(OUT_GROUPS, index=False)

    summary = {
        "environment": env,
        "oracle_reference": {
            "cell_mape": ORACLE_CELL_MAPE_REFERENCE,
            "group_mape": ORACLE_GROUP_MAPE_REFERENCE,
        },
        "nearest_retained_ge7": retained[3],
        "nearest_all_public_clusters": all_clusters[3],
        "method": {
            "distance": (
                "Euclidean distance after StandardScaler fitted on the candidate "
                "public training operating-condition coordinates "
                "(temperature, charge C-rate, discharge C-rate)."
            ),
            "prediction": (
                "Mean lifetime of the single nearest public training condition "
                "cluster; no pouch lifetime is used to construct predictions."
            ),
            "primary_baseline": (
                "nearest_retained_ge7 uses only public clusters surviving the "
                "paper's >=7-cell filter, matching the coordinates available to "
                "the final SVR meta-predictor."
            ),
        },
    }

    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))

    print("=== Main baseline: nearest retained >=7 public condition ===")
    print(
        f"Cell MAPE      : {retained[3]['cell']['mape']:.6f} "
        f"({100*retained[3]['cell']['mape']:.2f}%)"
    )
    print(
        f"Group MAPE     : {retained[3]['group']['mape']:.6f} "
        f"({100*retained[3]['group']['mape']:.2f}%)"
    )
    print(
        f"Condition MAPE : {retained[3]['condition']['mape']:.6f} "
        f"({100*retained[3]['condition']['mape']:.2f}%)"
    )
    print(
        "Mean nearest standardized coordinate distance: "
        f"{retained[3]['mean_nearest_standardized_distance']:.4f}"
    )
    print()

    print("=== Diagnostic: nearest of ALL public condition clusters ===")
    print(
        f"Cell MAPE      : {all_clusters[3]['cell']['mape']:.6f} "
        f"({100*all_clusters[3]['cell']['mape']:.2f}%)"
    )
    print(
        f"Group MAPE     : {all_clusters[3]['group']['mape']:.6f} "
        f"({100*all_clusters[3]['group']['mape']:.2f}%)"
    )
    print(
        f"Condition MAPE : {all_clusters[3]['condition']['mape']:.6f} "
        f"({100*all_clusters[3]['condition']['mape']:.2f}%)"
    )
    print()

    print("=== Oracle reference ===")
    print(
        f"Cell MAPE  : {ORACLE_CELL_MAPE_REFERENCE:.6f} "
        f"({100*ORACLE_CELL_MAPE_REFERENCE:.2f}%)"
    )
    print(
        f"Group MAPE : {ORACLE_GROUP_MAPE_REFERENCE:.6f} "
        f"({100*ORACLE_GROUP_MAPE_REFERENCE:.2f}%)"
    )
    print()

    print("Saved:")
    print(f"  {OUT_SUMMARY}")
    print(f"  {OUT_CELLS}")
    print(f"  {OUT_CONDITIONS}")
    print(f"  {OUT_GROUPS}")


if __name__ == "__main__":
    main()
