#!/usr/bin/env python3
"""
Audit Oracle training-vs-test accuracy using the released Case 1 pipeline.

Purpose
-------
Run inside the authors' reproduction environment (Python 3.9.x,
scikit-learn 1.3.2, NumPy 1.23.5, etc.) without modifying the released
paper files.

The audit uses the published hyperparameters:
    alpha_f_sbi=0.8, C_f_ope=1.4, epsilon_f_ope=0.2, l1_ratio=0.8

It reports:
  1. Direct base-ElasticNet resubstitution error on retained public clusters.
  2. Full Oracle (SVR -> ElasticNet parameters) resubstitution error on the
     same retained public clusters.
  3. Full Oracle predictions on all eligible public training clusters,
     including clusters excluded from base-model fitting because n < 7.
  4. Full Oracle error on the 123-cell / 37-group pouch test set.
  5. Label-derived operating-condition mean baselines for public and pouch
     data, as an intrinsic within-condition heterogeneity diagnostic.
  6. Leave-one-out condition-mean baselines where possible.

Outputs
-------
  training_fit_audit_summary.json
  training_fit_audit_predictions.csv
  training_fit_audit_cluster_metrics.csv

Run from src/reproduction so the released relative data paths resolve:
    python3 audit_training_vs_test_reproduction_env.py

This script imports, but does not modify, the released paper code.
"""

from __future__ import annotations

import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import openpyxl
import optuna
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import case1_main
from case1_data_preparation import generate_data_list_group_mape


# Published / reported Oracle hyperparameters.
ALPHA_F_SBI = 0.8
C_F_OPE = 1.4
EPSILON_F_OPE = 0.2
L1_RATIO = 0.8
FEAT_NUM = 28
MIN_CLUSTER_SIZE = 7

OUT_SUMMARY = Path("training_fit_audit_summary.json")
OUT_PREDICTIONS = Path("training_fit_audit_predictions.csv")
OUT_CLUSTERS = Path("training_fit_audit_cluster_metrics.csv")


def environment_info():
    return {
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "optuna": optuna.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "openpyxl": openpyxl.__version__,
    }


def metric_dict(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs(y_true - y_pred) / y_true
    rho = spearmanr(y_true, y_pred).statistic if len(y_true) > 1 else np.nan
    return {
        "n": int(len(y_true)),
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "spearman": float(rho) if np.isfinite(rho) else None,
    }


def prepare_case1_data():
    """Reproduce objective_linear_test feature construction and normalization."""
    (
        coord_train_0,
        data_train_0,
        coord_test_0,
        data_test_0,
        train_feat_0,
        train_label_0,
    ) = generate_data_list_group_mape(0)

    (
        coord_train_50,
        data_train_50,
        coord_test_50,
        data_test_50,
        train_feat_50,
        train_label_50,
    ) = generate_data_list_group_mape(50)

    # Deep-copy arrays because the released code mutates feature columns in place.
    coord_train = [np.array(c, copy=True) for c in coord_train_50]
    coord_test = [np.array(c, copy=True) for c in coord_test_50]
    train = [np.array(d, copy=True) for d in data_train_50]
    test = [np.array(d, copy=True) for d in data_test_50]

    train0 = [np.array(d, copy=True) for d in data_train_0]
    test0 = [np.array(d, copy=True) for d in data_test_0]

    if len(train) != len(train0):
        raise RuntimeError("EFC0/EFC50 training cluster counts differ")
    if len(test) != len(test0):
        raise RuntimeError("EFC0/EFC50 test cluster counts differ")

    # 28-D representation used by released Case 1:
    # cols 0:14 = EFC50 means; cols 14:28 = abs(EFC50 - EFC0).
    for i in range(len(train)):
        train[i][:, 14:28] = np.abs(train[i][:, :14] - train0[i][:, :14])
    for i in range(len(test)):
        test[i][:, 14:28] = np.abs(test[i][:, :14] - test0[i][:, :14])

    # Released transductive normalization: train + test features together.
    all_train = np.vstack(train)
    all_test = np.vstack(test)
    all_feature = np.vstack((all_train[:, :28], all_test[:, :28]))
    mean_all = np.mean(all_feature, axis=0)
    std_all = np.std(all_feature, axis=0, ddof=1)

    for d in train:
        d[:, :28] = (d[:, :28] - mean_all) / std_all
    for d in test:
        d[:, :28] = (d[:, :28] - mean_all) / std_all

    return {
        "coord_train_all": coord_train,
        "data_train_all": train,
        "coord_test": coord_test,
        "data_test": test,
        "train_feat_0": train_feat_0,
        "train_label_0": train_label_0,
        "train_feat_50": train_feat_50,
        "train_label_50": train_label_50,
    }


def prime_rng_like_released_cv(data):
    """
    Prime NumPy's global RNG by executing one released 5-fold objective.

    generate_data_list_k_fold(..., seed=0) resets NumPy's RNG inside the
    objective, and the subsequent MI calls consume RNG in the same pattern as
    a normal trial. Because every grid trial has the same fold/cluster shapes,
    this approximates the RNG state immediately before the released final test
    without rerunning all 192 trials.
    """
    trial = optuna.trial.FixedTrial(
        {
            "alpha_f_sbi": ALPHA_F_SBI,
            "C_f_ope": C_F_OPE,
            "epsilon_f_ope": EPSILON_F_OPE,
            "l1_ratio": L1_RATIO,
        }
    )
    score = case1_main.objective_linear_k_fold(
        trial,
        data["train_feat_0"],
        data["train_label_0"],
        data["train_feat_50"],
        data["train_label_50"],
    )
    return -float(score)


def fit_base_models(coords, clusters):
    """Fit released cluster-specific ElasticNets and return 29-D parameters."""
    params = []
    direct_rows = []

    for cluster_idx, (coord, arr) in enumerate(zip(coords, clusters)):
        x = arr[:, :FEAT_NUM].copy()
        y = arr[:, 28].copy()

        # Exactly mirror released feature-zeroing logic.
        k_value = 10 if x.shape[1] > 10 else 5 if x.shape[1] > 6 else 3 if x.shape[1] > 3 else 1
        selector = SelectKBest(score_func=mutual_info_regression, k=k_value)
        selector.fit(x, y)
        feat_ex = np.argsort(-selector.scores_)[x.shape[0] - 1 :]
        x[:, feat_ex] = 0

        model = linear_model.ElasticNet(
            alpha=ALPHA_F_SBI,
            random_state=0,
            l1_ratio=L1_RATIO,
        )
        model.fit(x, y)

        parameter = np.insert(model.coef_, 0, model.intercept_)
        params.append(parameter)

        # Released prediction code uses the un-zeroed 28-D cell feature vector
        # with the learned coefficient vector. Coefficients of suppressed
        # constant-zero features are zero, so this is equivalent.
        pred = np.abs(model.intercept_ + arr[:, :FEAT_NUM] @ model.coef_)
        for cell_idx, (yt, yp) in enumerate(zip(y, pred)):
            direct_rows.append(
                {
                    "dataset": "public_train_retained",
                    "prediction_type": "direct_base_resub",
                    "cluster_index": cluster_idx,
                    "cell_index_within_cluster": cell_idx,
                    "temperature": float(coord[0]),
                    "charge_c": float(coord[1]),
                    "discharge_c": float(coord[2]),
                    "true_efc": float(yt),
                    "pred_efc": float(yp),
                }
            )

    return np.asarray(params), direct_rows


def fit_meta_predictor(coords, parameter_matrix):
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    x = np.asarray(coords, dtype=float)
    x_scaled = scaler_x.fit_transform(x)
    y_scaled = scaler_y.fit_transform(parameter_matrix)

    svr = SVR(kernel="rbf", C=C_F_OPE, epsilon=EPSILON_F_OPE)
    model = MultiOutputRegressor(svr)
    model.fit(x_scaled, y_scaled)

    return scaler_x, scaler_y, model


def predict_oracle(coords, clusters, scaler_x, scaler_y, meta_model, dataset_name, prediction_type):
    xcoord = scaler_x.transform(np.asarray(coords, dtype=float))
    params = scaler_y.inverse_transform(meta_model.predict(xcoord))

    rows = []
    for cluster_idx, (coord, arr, param) in enumerate(zip(coords, clusters, params)):
        pred = np.abs(param[0] + arr[:, :FEAT_NUM] @ param[1:])
        y = arr[:, 28]

        for cell_idx, (yt, yp) in enumerate(zip(y, pred)):
            row = {
                "dataset": dataset_name,
                "prediction_type": prediction_type,
                "cluster_index": cluster_idx,
                "cell_index_within_cluster": cell_idx,
                "temperature": float(coord[0]),
                "charge_c": float(coord[1]),
                "discharge_c": float(coord[2]),
                "true_efc": float(yt),
                "pred_efc": float(yp),
            }
            # Test data contain group id and cell id in cols 29 and 30.
            if arr.shape[1] > 29:
                row["group_id"] = float(arr[cell_idx, 29])
            if arr.shape[1] > 30:
                row["cell_id"] = float(arr[cell_idx, 30])
            rows.append(row)

    return rows


def condition_mean_rows(coords, clusters, dataset_name, leave_one_out=False):
    rows = []
    for cluster_idx, (coord, arr) in enumerate(zip(coords, clusters)):
        y = np.asarray(arr[:, 28], dtype=float)
        n = len(y)

        if leave_one_out:
            if n < 2:
                continue
            preds = (np.sum(y) - y) / (n - 1)
            ptype = "condition_mean_leave_one_out"
        else:
            preds = np.full(n, np.mean(y))
            ptype = "condition_mean_in_sample"

        for cell_idx, (yt, yp) in enumerate(zip(y, preds)):
            row = {
                "dataset": dataset_name,
                "prediction_type": ptype,
                "cluster_index": cluster_idx,
                "cell_index_within_cluster": cell_idx,
                "temperature": float(coord[0]),
                "charge_c": float(coord[1]),
                "discharge_c": float(coord[2]),
                "true_efc": float(yt),
                "pred_efc": float(yp),
            }
            if arr.shape[1] > 29:
                row["group_id"] = float(arr[cell_idx, 29])
            if arr.shape[1] > 30:
                row["cell_id"] = float(arr[cell_idx, 30])
            rows.append(row)
    return rows


def summarize_rows(rows):
    y = [r["true_efc"] for r in rows]
    p = [r["pred_efc"] for r in rows]
    return metric_dict(y, p)


def pouch_group_metrics(rows):
    sums_true = defaultdict(float)
    sums_pred = defaultdict(float)
    counts = defaultdict(int)
    for r in rows:
        gid = r.get("group_id")
        if gid is None:
            continue
        sums_true[gid] += r["true_efc"]
        sums_pred[gid] += r["pred_efc"]
        counts[gid] += 1

    gids = sorted(counts)
    y = np.array([sums_true[g] / counts[g] for g in gids])
    p = np.array([sums_pred[g] / counts[g] for g in gids])
    out = metric_dict(y, p)
    out["n_groups"] = len(gids)
    return out


def cluster_metrics(all_rows):
    df = pd.DataFrame(all_rows)
    records = []
    keys = ["dataset", "prediction_type", "cluster_index", "temperature", "charge_c", "discharge_c"]
    for key, g in df.groupby(keys, dropna=False):
        metrics = metric_dict(g["true_efc"].to_numpy(), g["pred_efc"].to_numpy())
        rec = dict(zip(keys, key))
        rec.update(metrics)
        rec["true_mean_efc"] = float(g["true_efc"].mean())
        rec["true_sd_efc"] = float(g["true_efc"].std(ddof=1)) if len(g) > 1 else np.nan
        rec["true_cv"] = (
            float(rec["true_sd_efc"] / rec["true_mean_efc"])
            if len(g) > 1 and rec["true_mean_efc"] != 0
            else np.nan
        )
        records.append(rec)
    return pd.DataFrame(records)


def main():
    print("=== Environment ===")
    env = environment_info()
    for k, v in env.items():
        if k != "python_full":
            print(f"{k:16s}: {v}")

    print("\n=== Published hyperparameters ===")
    print(f"alpha_f_sbi   = {ALPHA_F_SBI}")
    print(f"C_f_ope       = {C_F_OPE}")
    print(f"epsilon_f_ope = {EPSILON_F_OPE}")
    print(f"l1_ratio      = {L1_RATIO}")

    print("\nPreparing released Case 1 data ...")
    data = prepare_case1_data()

    print("Priming RNG with one released 5-fold objective evaluation ...")
    cv_mape = prime_rng_like_released_cv(data)
    print(f"Published-config public CV MAPE during priming: {cv_mape:.12f}")

    coords_all = data["coord_train_all"]
    clusters_all = data["data_train_all"]
    coords_test = data["coord_test"]
    clusters_test = data["data_test"]

    retained_indices = [i for i, arr in enumerate(clusters_all) if arr.shape[0] >= MIN_CLUSTER_SIZE]
    coords_ret = [coords_all[i] for i in retained_indices]
    clusters_ret = [clusters_all[i] for i in retained_indices]

    print("\n=== Data counts ===")
    print(f"Public training clusters, raw     : {len(clusters_all)}")
    print(f"Public training cells, raw        : {sum(len(x) for x in clusters_all)}")
    print(f"Retained training clusters (>=7)  : {len(clusters_ret)}")
    print(f"Retained training cells           : {sum(len(x) for x in clusters_ret)}")
    print(f"Pouch test condition clusters     : {len(clusters_test)}")
    print(f"Pouch test cells                  : {sum(len(x) for x in clusters_test)}")

    # Fit released base predictors on retained clusters.
    parameter_matrix, direct_rows = fit_base_models(coords_ret, clusters_ret)
    scaler_x, scaler_y, meta_model = fit_meta_predictor(coords_ret, parameter_matrix)

    # Full Oracle resubstitution on retained base-training cells.
    oracle_ret_rows = predict_oracle(
        coords_ret,
        clusters_ret,
        scaler_x,
        scaler_y,
        meta_model,
        "public_train_retained",
        "full_oracle_resub",
    )

    # Full Oracle predictions for every public training cluster, including <7.
    oracle_all_rows = predict_oracle(
        coords_all,
        clusters_all,
        scaler_x,
        scaler_y,
        meta_model,
        "public_train_all",
        "full_oracle_all_public",
    )

    # Pouch test predictions using the exact same fitted Oracle.
    pouch_rows = predict_oracle(
        coords_test,
        clusters_test,
        scaler_x,
        scaler_y,
        meta_model,
        "pouch_test",
        "full_oracle_test",
    )

    # Intrinsic condition-mean diagnostics. These use true labels and are NOT
    # deployable predictors; they measure within-condition lifetime dispersion.
    public_condition_rows = condition_mean_rows(coords_all, clusters_all, "public_train_all", False)
    public_condition_loo_rows = condition_mean_rows(coords_all, clusters_all, "public_train_all", True)
    pouch_condition_rows = condition_mean_rows(coords_test, clusters_test, "pouch_test", False)
    pouch_condition_loo_rows = condition_mean_rows(coords_test, clusters_test, "pouch_test", True)

    summary = {
        "environment": env,
        "published_hyperparameters": {
            "alpha_f_sbi": ALPHA_F_SBI,
            "C_f_ope": C_F_OPE,
            "epsilon_f_ope": EPSILON_F_OPE,
            "l1_ratio": L1_RATIO,
        },
        "rng_priming_public_cv_mape": cv_mape,
        "counts": {
            "public_clusters_raw": len(clusters_all),
            "public_cells_raw": int(sum(len(x) for x in clusters_all)),
            "public_clusters_retained": len(clusters_ret),
            "public_cells_retained": int(sum(len(x) for x in clusters_ret)),
            "pouch_condition_clusters": len(clusters_test),
            "pouch_cells": int(sum(len(x) for x in clusters_test)),
        },
        "direct_base_resub_retained_public": summarize_rows(direct_rows),
        "full_oracle_resub_retained_public": summarize_rows(oracle_ret_rows),
        "full_oracle_all_public": summarize_rows(oracle_all_rows),
        "full_oracle_pouch_test_cell": summarize_rows(pouch_rows),
        "full_oracle_pouch_test_group": pouch_group_metrics(pouch_rows),
        "condition_mean_public_in_sample": summarize_rows(public_condition_rows),
        "condition_mean_public_leave_one_out": summarize_rows(public_condition_loo_rows),
        "condition_mean_pouch_in_sample": summarize_rows(pouch_condition_rows),
        "condition_mean_pouch_leave_one_out": summarize_rows(pouch_condition_loo_rows),
        "notes": {
            "condition_mean": "Uses observed labels within each operating-condition cluster; diagnostic only, not a deployable predictor.",
            "normalization": "Matches released Case 1 transductive normalization using public-train + pouch-test features together.",
            "feature_zeroing": "Matches released mutual_info_regression ranking and cluster-size-dependent feature suppression.",
            "rng_priming": "One released 5-fold objective is run first to reproduce the MI RNG-state pattern before final fitting without rerunning all 192 trials.",
        },
    }

    all_rows = (
        direct_rows
        + oracle_ret_rows
        + oracle_all_rows
        + pouch_rows
        + public_condition_rows
        + public_condition_loo_rows
        + pouch_condition_rows
        + pouch_condition_loo_rows
    )

    pd.DataFrame(all_rows).to_csv(OUT_PREDICTIONS, index=False)
    cluster_metrics(all_rows).to_csv(OUT_CLUSTERS, index=False)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))

    print("\n=== Main results ===")
    display = [
        ("Direct base resub, retained public", summary["direct_base_resub_retained_public"]),
        ("Full Oracle resub, retained public", summary["full_oracle_resub_retained_public"]),
        ("Full Oracle, all public", summary["full_oracle_all_public"]),
        ("Full Oracle, pouch test", summary["full_oracle_pouch_test_cell"]),
        ("Condition mean, public", summary["condition_mean_public_in_sample"]),
        ("Condition mean LOO, public", summary["condition_mean_public_leave_one_out"]),
        ("Condition mean, pouch", summary["condition_mean_pouch_in_sample"]),
        ("Condition mean LOO, pouch", summary["condition_mean_pouch_leave_one_out"]),
    ]
    for name, m in display:
        print(
            f"{name:38s} "
            f"n={m['n']:3d}  "
            f"MAPE={100*m['mape']:8.3f}%  "
            f"MdAPE={100*m['mdape']:8.3f}%  "
            f"MAE={m['mae']:9.3f}  "
            f"RMSE={m['rmse']:9.3f}  "
            f"rho={m['spearman']}"
        )

    gm = summary["full_oracle_pouch_test_group"]
    print(
        f"{'Full Oracle, pouch group':38s} "
        f"n={gm['n']:3d}  MAPE={100*gm['mape']:8.3f}%  "
        f"MAE={gm['mae']:9.3f}  RMSE={gm['rmse']:9.3f}  rho={gm['spearman']}"
    )

    print("\nSaved:")
    print(f"  {OUT_SUMMARY}")
    print(f"  {OUT_PREDICTIONS}")
    print(f"  {OUT_CLUSTERS}")


if __name__ == "__main__":
    main()
