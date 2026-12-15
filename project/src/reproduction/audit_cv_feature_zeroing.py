#!/usr/bin/env python3
"""
Audit the mutual-information feature ranking / feature zeroing used inside the
released Case 1 5-fold CV objective.

Run from src/reproduction, in EACH environment:

    python3 audit_cv_feature_zeroing.py --prefix repro_env
    python3 audit_cv_feature_zeroing.py --prefix newer_env

The script imports the released preprocessing code and reproduces the CV
feature construction, transductive fold normalization, >=7-cell cluster filter,
and SelectKBest(mutual_info_regression) call used by train_validation().

It does NOT fit ElasticNet or SVR models because feature ranking/zeroing occurs
before those models and is independent of the Oracle hyperparameters.
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_selection import SelectKBest, mutual_info_regression

from case1_data_preparation import generate_data_list_group_mape
from data_preparation_k_fold import generate_data_list_k_fold


FEAT_NUM = 28


def env_info():
    info = {
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    try:
        import optuna
        info["optuna"] = optuna.__version__
    except Exception:
        pass
    return info


def feature_rank_desc(scores):
    # Exact ranking order used by the released code:
    # np.argsort(-scores)
    order = np.lexsort((np.arange(len(scores)), -scores))
    rank = np.empty_like(order)
    rank[order] = np.arange(1, len(scores) + 1)
    return order, rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prefix",
        default="cv_feature_zeroing",
        help="Output filename prefix (e.g. repro_env or newer_env).",
    )
    args = ap.parse_args()

    prefix = Path(args.prefix)

    print("=== Environment ===")
    for k, v in env_info().items():
        if k != "python_full":
            print(f"{k:14s}: {v}")
    print()

    # Same tuning population retrieved by released Case 1.
    _, _, _, _, train_feat_0, train_label_0 = generate_data_list_group_mape(0)
    _, _, _, _, train_feat_50, train_label_50 = generate_data_list_group_mape(50)

    print(f"Public tuning cells at EFC0 : {train_feat_0.shape[0]}")
    print(f"Public tuning cells at EFC50: {train_feat_50.shape[0]}")
    print()

    # EXACT call order from objective_linear_k_fold(). Each function resets
    # np.random.seed(k_fold_seed), so after these two calls the NumPy RNG state
    # matches the start of the fold loop in the released objective.
    (
        coordinate_train_0_folds,
        data_train_0_folds,
        coordinate_val_0_folds,
        data_val_0_folds,
    ) = generate_data_list_k_fold(0, 0, train_feat_0, train_label_0)

    (
        coordinate_train_50_folds,
        data_train_50_folds,
        coordinate_val_50_folds,
        data_val_50_folds,
    ) = generate_data_list_k_fold(50, 0, train_feat_50, train_label_50)

    cluster_rows = []
    feature_rows = []

    for fold in range(len(coordinate_train_0_folds)):
        # Match objective_linear_k_fold() data construction.
        coordinate_train = coordinate_train_50_folds[fold].copy()
        coordinate_val = coordinate_val_50_folds[fold].copy()

        data_train_0 = data_train_0_folds[fold]
        data_train_50 = data_train_50_folds[fold]
        data_val_0 = data_val_0_folds[fold]
        data_val_50 = data_val_50_folds[fold]

        # Deep-copy arrays before mutation; values and operation order are the
        # same as released code, but this keeps the audit outputs isolated.
        data_train = [x.copy() for x in data_train_50]
        data_val = [x.copy() for x in data_val_50]

        for i in range(len(data_val)):
            data_val[i][:, 14:28] = np.abs(
                data_val_50[i][:, :14] - data_val_0[i][:, :14]
            )

        for i in range(len(data_train)):
            data_train[i][:, 14:28] = np.abs(
                data_train_50[i][:, :14] - data_train_0[i][:, :14]
            )

        # Same transductive fold normalization as released objective.
        all_feature_val = np.vstack(data_val)
        all_feature_train = np.vstack(data_train)
        all_feature = np.vstack(
            (all_feature_train[:, :FEAT_NUM], all_feature_val[:, :FEAT_NUM])
        )
        mean_all = np.mean(all_feature, axis=0)
        std_all = np.std(all_feature, axis=0, ddof=1)

        for i in range(len(data_train)):
            data_train[i][:, :FEAT_NUM] = (
                data_train[i][:, :FEAT_NUM] - mean_all
            ) / std_all

        for i in range(len(data_val)):
            data_val[i][:, :FEAT_NUM] = (
                data_val[i][:, :FEAT_NUM] - mean_all
            ) / std_all

        # Same >=7-cell cluster filter as released objective.
        keep = [i for i, x in enumerate(data_train) if x.shape[0] >= 7]
        data_train = [data_train[i] for i in keep]
        coordinate_train = [coordinate_train[i] for i in keep]

        print(
            f"Fold {fold}: retained {len(data_train)} training clusters "
            f"after >=7-cell filter",
            flush=True,
        )

        # Same cluster iteration order and MI call used by train_validation().
        for cluster_order, (coord, train_data) in enumerate(
            zip(coordinate_train, data_train)
        ):
            train_feature = train_data[:, :FEAT_NUM].copy()
            train_efc = train_data[:, 28].copy()
            n_cells = int(train_feature.shape[0])

            k_value = (
                10
                if train_feature.shape[1] > 10
                else 5
                if train_feature.shape[1] > 6
                else 3
                if train_feature.shape[1] > 3
                else 1
            )

            selector = SelectKBest(
                score_func=mutual_info_regression,
                k=k_value,
            )
            selector.fit(train_feature, train_efc)

            scores = np.asarray(selector.scores_, dtype=float)
            order, ranks = feature_rank_desc(scores)

            # Exact released zeroing rule.
            zeroed = np.asarray(order[n_cells - 1 :], dtype=int)
            kept = np.asarray(order[: n_cells - 1], dtype=int)

            coord = np.asarray(coord, dtype=float)
            temp, charge, discharge = map(float, coord)

            cluster_key = (
                f"fold{fold}|T{temp:g}|C{charge:g}|D{discharge:g}|n{n_cells}"
            )

            cluster_row = {
                "fold": int(fold),
                "cluster_order": int(cluster_order),
                "cluster_key": cluster_key,
                "temperature": temp,
                "charge_c": charge,
                "discharge_c": discharge,
                "n_cells": n_cells,
                "k_value": int(k_value),
                "n_kept": int(len(kept)),
                "n_zeroed": int(len(zeroed)),
                "kept_features": ";".join(map(str, kept.tolist())),
                "zeroed_features": ";".join(map(str, zeroed.tolist())),
            }
            for j, score in enumerate(scores):
                cluster_row[f"mi_{j:02d}"] = float(score)
                cluster_row[f"rank_{j:02d}"] = int(ranks[j])
            cluster_rows.append(cluster_row)

            zeroed_set = set(zeroed.tolist())
            for feature_idx in range(FEAT_NUM):
                feature_rows.append(
                    {
                        "fold": int(fold),
                        "cluster_order": int(cluster_order),
                        "cluster_key": cluster_key,
                        "temperature": temp,
                        "charge_c": charge,
                        "discharge_c": discharge,
                        "n_cells": n_cells,
                        "feature_idx": int(feature_idx),
                        "mi_score": float(scores[feature_idx]),
                        "rank": int(ranks[feature_idx]),
                        "zeroed": int(feature_idx in zeroed_set),
                    }
                )

    clusters = pd.DataFrame(cluster_rows)
    features = pd.DataFrame(feature_rows)

    clusters_path = Path(f"{prefix}_clusters.csv")
    features_path = Path(f"{prefix}_features.csv")
    summary_path = Path(f"{prefix}_summary.json")

    clusters.to_csv(clusters_path, index=False)
    features.to_csv(features_path, index=False)

    summary = {
        "environment": env_info(),
        "public_tuning_cells_efc0": int(train_feat_0.shape[0]),
        "public_tuning_cells_efc50": int(train_feat_50.shape[0]),
        "n_folds": int(clusters["fold"].nunique()),
        "n_cluster_instances": int(len(clusters)),
        "n_feature_decisions": int(len(features)),
        "mean_retained_clusters_per_fold": float(
            clusters.groupby("fold").size().mean()
        ),
        "mean_cells_per_retained_cluster": float(clusters["n_cells"].mean()),
        "mean_zeroed_features_per_cluster": float(clusters["n_zeroed"].mean()),
        "notes": {
            "rng": (
                "generate_data_list_k_fold(0,0,...) and then "
                "generate_data_list_k_fold(50,0,...) are called in the same "
                "order as objective_linear_k_fold; both reset NumPy seed to 0. "
                "MI calls then proceed in the same fold/cluster order as "
                "train_validation."
            ),
            "zeroing_rule": (
                "Exact released rule: np.argsort(-scores)[n_cells-1:] is "
                "zeroed."
            ),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    print()
    print("Saved:")
    print(f"  {clusters_path}")
    print(f"  {features_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
