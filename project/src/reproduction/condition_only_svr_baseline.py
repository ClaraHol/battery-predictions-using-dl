#!/usr/bin/env python3
"""
Condition-only SVR baseline for the released Case 1 pouch test.

Purpose
-------
Test whether the Oracle's ~9% pouch-cell MAPE can be explained largely by
operating conditions alone.

Primary baseline:
    retained public operating-condition clusters (>=7 cells)
        (temperature, charge C-rate, discharge C-rate)
                         |
                         v
              StandardScaler on X
                         |
                      RBF SVR
               C=1.4, epsilon=0.2
                         |
              cluster mean lifetime

The SVR target is the mean observed lifetime of each retained PUBLIC training
cluster. No pouch lifetime labels are used for training or model selection.

This mirrors the flexibility of the Oracle's operating-condition meta-model,
but removes the 28D physical-feature pathway entirely.

Run from:
    project/src/reproduction

Usage:
    python3 condition_only_svr_baseline.py

Outputs:
    condition_only_svr_summary.json
    condition_only_svr_cells.csv
    condition_only_svr_conditions.csv
    condition_only_svr_groups.csv
    condition_only_svr_training_clusters.csv
"""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from case1_data_preparation import generate_data_list_group_mape


# Same operating-condition SVR hyperparameters as the published Oracle.
C_F_OPE = 1.4
EPSILON_F_OPE = 0.2

ORACLE_CELL_MAPE_REFERENCE = 0.09128645286871812
ORACLE_GROUP_MAPE_REFERENCE = 0.06351251018336462

OUT_SUMMARY = Path("condition_only_svr_summary.json")
OUT_CELLS = Path("condition_only_svr_cells.csv")
OUT_CONDITIONS = Path("condition_only_svr_conditions.csv")
OUT_GROUPS = Path("condition_only_svr_groups.csv")
OUT_TRAIN = Path("condition_only_svr_training_clusters.csv")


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

    rho = spearmanr(y_true, y_pred).statistic
    if np.isnan(rho):
        rho = None
    else:
        rho = float(rho)

    return {
        "n": int(len(y_true)),
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "spearman": rho,
    }


def main():
    print("=== Environment ===")
    env = environment_info()
    for key, value in env.items():
        if key != "python_full":
            print(f"{key:14s}: {value}")
    print()

    (
        train_coords,
        train_data,
        test_coords,
        test_data,
        _,
        _,
    ) = generate_data_list_group_mape(50)

    train_coords = [np.asarray(x, dtype=float).copy() for x in train_coords]
    train_data = [np.asarray(x).copy() for x in train_data]
    test_coords = [np.asarray(x, dtype=float).copy() for x in test_coords]
    test_data = [np.asarray(x).copy() for x in test_data]

    # Paper's final base-model eligibility rule.
    keep = [i for i, cluster in enumerate(train_data) if len(cluster) >= 7]
    retained_coords = np.asarray([train_coords[i] for i in keep], dtype=float)
    retained_data = [train_data[i] for i in keep]

    y_train_mean = np.asarray(
        [np.mean(cluster[:, 28].astype(float)) for cluster in retained_data],
        dtype=float,
    )
    n_train_cells = np.asarray([len(cluster) for cluster in retained_data], dtype=int)

    print(f"Raw public operating-condition clusters : {len(train_coords)}")
    print(f"Retained >=7 public clusters           : {len(retained_coords)}")
    print(f"Pouch operating-condition clusters     : {len(test_coords)}")
    print(f"Pouch cells                            : {sum(len(x) for x in test_data)}")
    print()

    # --------------------------------------------------------------
    # Same style of operating-coordinate scaling as the Oracle.
    # Scale y as well, matching the Oracle's StandardScaler on its
    # 29-dimensional meta-model targets.
    # --------------------------------------------------------------
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train = x_scaler.fit_transform(retained_coords)
    X_test = x_scaler.transform(np.asarray(test_coords, dtype=float))

    y_train_scaled = y_scaler.fit_transform(
        y_train_mean.reshape(-1, 1)
    ).ravel()

    model = SVR(
        kernel="rbf",
        C=C_F_OPE,
        epsilon=EPSILON_F_OPE,
    )
    model.fit(X_train, y_train_scaled)

    y_test_condition_pred = y_scaler.inverse_transform(
        model.predict(X_test).reshape(-1, 1)
    ).ravel()

    # Also record training-coordinate resubstitution fit for context.
    y_train_pred = y_scaler.inverse_transform(
        model.predict(X_train).reshape(-1, 1)
    ).ravel()

    train_rows = []
    for i, (coord, n_cells, y_mean, y_pred) in enumerate(
        zip(retained_coords, n_train_cells, y_train_mean, y_train_pred)
    ):
        train_rows.append(
            {
                "train_condition_index": int(i),
                "temperature": float(coord[0]),
                "charge_c": float(coord[1]),
                "discharge_c": float(coord[2]),
                "n_cells": int(n_cells),
                "true_cluster_mean_lifetime": float(y_mean),
                "svr_predicted_cluster_mean_lifetime": float(y_pred),
                "ape": float(abs(y_mean - y_pred) / y_mean),
            }
        )

    train_df = pd.DataFrame(train_rows)
    train_df.to_csv(OUT_TRAIN, index=False)

    # --------------------------------------------------------------
    # Expand one condition-only prediction across all pouch cells at
    # that operating condition.
    # --------------------------------------------------------------
    cell_rows = []
    condition_rows = []

    for cond_idx, (coord, cluster, pred) in enumerate(
        zip(test_coords, test_data, y_test_condition_pred)
    ):
        cluster = np.asarray(cluster)
        y_true = cluster[:, 28].astype(float)

        group_ids = (
            cluster[:, 29].astype(float)
            if cluster.shape[1] > 29
            else np.full(len(cluster), np.nan)
        )
        cell_ids = (
            cluster[:, 30].astype(float)
            if cluster.shape[1] > 30
            else np.arange(len(cluster), dtype=float)
        )

        y_pred = np.full(len(y_true), float(pred), dtype=float)
        ape = np.abs(y_true - y_pred) / y_true

        condition_rows.append(
            {
                "test_condition_index": int(cond_idx),
                "temperature": float(coord[0]),
                "charge_c": float(coord[1]),
                "discharge_c": float(coord[2]),
                "n_cells": int(len(y_true)),
                "true_condition_mean_lifetime": float(np.mean(y_true)),
                "predicted_condition_mean_lifetime": float(pred),
                "condition_mape": float(np.mean(ape)),
                "condition_mean_ape": float(
                    abs(np.mean(y_true) - pred) / np.mean(y_true)
                ),
            }
        )

        for local_idx in range(len(y_true)):
            cell_rows.append(
                {
                    "test_condition_index": int(cond_idx),
                    "temperature": float(coord[0]),
                    "charge_c": float(coord[1]),
                    "discharge_c": float(coord[2]),
                    "group_id": float(group_ids[local_idx]),
                    "cell_id": float(cell_ids[local_idx]),
                    "true_lifetime": float(y_true[local_idx]),
                    "predicted_lifetime": float(pred),
                    "ape": float(ape[local_idx]),
                }
            )

    cells = pd.DataFrame(cell_rows)
    conditions = pd.DataFrame(condition_rows)

    # Paper-style 37-group aggregation.
    valid_groups = cells[np.isfinite(cells["group_id"])].copy()
    groups = (
        valid_groups.groupby("group_id", as_index=False)
        .agg(
            n_cells=("true_lifetime", "size"),
            true_group_mean=("true_lifetime", "mean"),
            predicted_group_mean=("predicted_lifetime", "mean"),
        )
    )
    groups["group_ape"] = (
        np.abs(groups["true_group_mean"] - groups["predicted_group_mean"])
        / groups["true_group_mean"]
    )

    cells.to_csv(OUT_CELLS, index=False)
    conditions.to_csv(OUT_CONDITIONS, index=False)
    groups.to_csv(OUT_GROUPS, index=False)

    train_metrics = metrics(
        train_df["true_cluster_mean_lifetime"],
        train_df["svr_predicted_cluster_mean_lifetime"],
    )
    cell_metrics = metrics(
        cells["true_lifetime"],
        cells["predicted_lifetime"],
    )
    group_metrics = metrics(
        groups["true_group_mean"],
        groups["predicted_group_mean"],
    )
    condition_mean_metrics = metrics(
        conditions["true_condition_mean_lifetime"],
        conditions["predicted_condition_mean_lifetime"],
    )

    summary = {
        "environment": env,
        "model": {
            "input": [
                "temperature",
                "charge_c_rate",
                "discharge_c_rate",
            ],
            "target": "mean lifetime of each retained public training cluster",
            "kernel": "rbf",
            "C": C_F_OPE,
            "epsilon": EPSILON_F_OPE,
            "x_scaling": "StandardScaler fitted on retained public coordinates",
            "y_scaling": "StandardScaler fitted on retained public cluster mean lifetimes",
            "n_retained_public_clusters": int(len(retained_coords)),
        },
        "training_cluster_resubstitution": train_metrics,
        "pouch_test_cell": cell_metrics,
        "pouch_test_group": group_metrics,
        "pouch_test_condition_mean": condition_mean_metrics,
        "oracle_reference": {
            "cell_mape": ORACLE_CELL_MAPE_REFERENCE,
            "group_mape": ORACLE_GROUP_MAPE_REFERENCE,
        },
        "comparison": {
            "cell_mape_difference_condition_only_minus_oracle": float(
                cell_metrics["mape"] - ORACLE_CELL_MAPE_REFERENCE
            ),
            "cell_mape_ratio_condition_only_over_oracle": float(
                cell_metrics["mape"] / ORACLE_CELL_MAPE_REFERENCE
            ),
            "group_mape_difference_condition_only_minus_oracle": float(
                group_metrics["mape"] - ORACLE_GROUP_MAPE_REFERENCE
            ),
            "group_mape_ratio_condition_only_over_oracle": float(
                group_metrics["mape"] / ORACLE_GROUP_MAPE_REFERENCE
            ),
        },
        "note": (
            "No pouch lifetime labels are used to train or select the model. "
            "Pouch labels are used only for final evaluation."
        ),
    }

    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))

    print("=== Condition-only SVR ===")
    print(
        f"Training-cluster resub MAPE : {train_metrics['mape']:.6f} "
        f"({100*train_metrics['mape']:.2f}%)"
    )
    print(
        f"Pouch cell MAPE             : {cell_metrics['mape']:.6f} "
        f"({100*cell_metrics['mape']:.2f}%)"
    )
    print(
        f"Pouch group MAPE            : {group_metrics['mape']:.6f} "
        f"({100*group_metrics['mape']:.2f}%)"
    )
    print(
        f"Pouch condition-mean MAPE   : {condition_mean_metrics['mape']:.6f} "
        f"({100*condition_mean_metrics['mape']:.2f}%)"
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

    print("=== Relative to Oracle ===")
    print(
        "Condition-only / Oracle cell-MAPE ratio: "
        f"{summary['comparison']['cell_mape_ratio_condition_only_over_oracle']:.3f}x"
    )
    print(
        "Condition-only / Oracle group-MAPE ratio: "
        f"{summary['comparison']['group_mape_ratio_condition_only_over_oracle']:.3f}x"
    )
    print()

    print("Saved:")
    print(f"  {OUT_SUMMARY}")
    print(f"  {OUT_CELLS}")
    print(f"  {OUT_CONDITIONS}")
    print(f"  {OUT_GROUPS}")
    print(f"  {OUT_TRAIN}")


if __name__ == "__main__":
    main()
