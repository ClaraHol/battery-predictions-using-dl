#!/usr/bin/env python3
"""
Trace the released Case 1 5-fold CV pipeline through feature zeroing,
ElasticNet base models, SVR meta-model parameters, and validation predictions.

Run mode (normally called by run_cv_validation_both_envs.sh):

    python3 diagnose_cv_validation_propagation.py run \
        --label reproduction \
        --output-dir outputs/cv_validation_compare/reproduction \
        --ordering native

Comparison mode:

    python3 diagnose_cv_validation_propagation.py compare \
        --a-dir outputs/cv_validation_compare/newer \
        --b-dir outputs/cv_validation_compare/reproduction \
        --a-label newer \
        --b-label reproduction \
        --output-dir outputs/cv_validation_compare/comparison

The default configurations are:
  paper_reported             = (0.8, 1.4, 0.2, 0.8)
  previous_new_env_cv_best   = (1.1, 0.9, 0.1, 0.4)

"native" ordering reproduces the released line:
    np.argsort(-mi_scores)

"deterministic" ordering uses:
    np.lexsort((feature_index, -mi_scores))

No released source file is modified.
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
from scipy.stats import spearmanr
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from case1_data_preparation import generate_data_list_group_mape
from data_preparation_k_fold import generate_data_list_k_fold


FEAT_NUM = 28

CONFIGS = {
    "paper_reported": {
        "alpha_f_sbi": 0.8,
        "C_f_ope": 1.4,
        "epsilon_f_ope": 0.2,
        "l1_ratio": 0.8,
    },
    "previous_new_env_cv_best": {
        "alpha_f_sbi": 1.1,
        "C_f_ope": 0.9,
        "epsilon_f_ope": 0.1,
        "l1_ratio": 0.4,
    },
}


def environment_info():
    out = {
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
        out["optuna"] = optuna.__version__
    except Exception:
        pass
    return out


def coordinate_tuple(coord):
    x = np.asarray(coord, dtype=float).ravel()
    if len(x) != 3:
        raise ValueError("Expected 3D operating coordinate, got %r" % (coord,))
    return float(x[0]), float(x[1]), float(x[2])


def mi_order(scores, ordering):
    scores = np.asarray(scores, dtype=float)
    if ordering == "native":
        return np.argsort(-scores)
    if ordering == "deterministic":
        return np.lexsort((np.arange(len(scores)), -scores))
    raise ValueError("Unknown ordering: %s" % ordering)


def safe_mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred) / y_true))


def build_folds(train_feat_0, train_label_0, train_feat_50, train_label_50):
    # Exact call order from released objective_linear_k_fold(). Each call uses
    # k_fold_seed=0; this also reproduces the NumPy RNG state entering the fold loop.
    folds_0 = generate_data_list_k_fold(
        0, 0, train_feat_0, train_label_0
    )
    folds_50 = generate_data_list_k_fold(
        50, 0, train_feat_50, train_label_50
    )
    return folds_0, folds_50


def prepare_fold(fold, folds_0, folds_50):
    (
        coord_train_0_folds,
        data_train_0_folds,
        coord_val_0_folds,
        data_val_0_folds,
    ) = folds_0
    (
        coord_train_50_folds,
        data_train_50_folds,
        coord_val_50_folds,
        data_val_50_folds,
    ) = folds_50

    # Follow released objective closely, including shallow list copies.
    coordinate_val = coord_val_50_folds[fold].copy()
    data_val_0 = data_val_0_folds[fold]
    data_val_50 = data_val_50_folds[fold]
    data_val = data_val_50.copy()
    for x in range(len(data_val_50)):
        data_val[x][:, 14:28] = np.abs(
            data_val_50[x][:, :14] - data_val_0[x][:, :14]
        )

    coordinate_train = coord_train_50_folds[fold].copy()
    data_train_0 = data_train_0_folds[fold]
    data_train_50 = data_train_50_folds[fold]
    data_train = data_train_50.copy()
    for x in range(len(data_train_50)):
        data_train[x][:, 14:28] = np.abs(
            data_train_50[x][:, :14] - data_train_0[x][:, :14]
        )

    all_feature_val = np.vstack(data_val)
    all_feature_train = np.vstack(data_train)
    all_feature = np.vstack(
        (all_feature_train[:, :FEAT_NUM], all_feature_val[:, :FEAT_NUM])
    )

    mean_all = np.mean(all_feature, axis=0)
    std_all = np.std(all_feature, axis=0, ddof=1)

    for ind in range(len(data_train)):
        data_train[ind][:, :FEAT_NUM] = (
            data_train[ind][:, :FEAT_NUM] - mean_all
        ) / std_all
    for ind in range(len(data_val)):
        data_val[ind][:, :FEAT_NUM] = (
            data_val[ind][:, :FEAT_NUM] - mean_all
        ) / std_all

    # Same >=7-cell filter as released code.
    delete_indices = []
    for x in range(len(data_train)):
        if data_train[x].shape[0] < 7:
            delete_indices.append(x)
    for index in sorted(delete_indices, reverse=True):
        del coordinate_train[index]
        del data_train[index]

    return coordinate_train, data_train, coordinate_val, data_val


def run_one_config(
    config_name,
    params,
    ordering,
    train_feat_0,
    train_label_0,
    train_feat_50,
    train_label_50,
):
    # Rebuild folds for every configuration. This matches the released objective,
    # resets the fold RNG, and prevents one config's in-place feature zeroing from
    # contaminating the next config.
    folds_0, folds_50 = build_folds(
        train_feat_0, train_label_0, train_feat_50, train_label_50
    )

    fold_rows = []
    mi_rows = []
    base_rows = []
    svr_rows = []
    pred_rows = []
    condition_rows = []

    n_folds = len(folds_0[0])

    for fold in range(n_folds):
        coordinate_train, data_train, coordinate_val, data_val = prepare_fold(
            fold, folds_0, folds_50
        )

        model_parameters_train = []

        # --------------------------------------------------------------
        # Base ElasticNet models: exact released feature-zeroing pipeline.
        # --------------------------------------------------------------
        for cluster_order, (coord, train_data) in enumerate(
            zip(coordinate_train, data_train)
        ):
            temp, charge, discharge = coordinate_tuple(coord)
            train_feature = train_data[:, :FEAT_NUM]  # view, as released
            train_efc = train_data[:, 28]
            n_cells = int(train_feature.shape[0])

            k_value = (
                10 if train_feature.shape[1] > 10
                else 5 if train_feature.shape[1] > 6
                else 3 if train_feature.shape[1] > 3
                else 1
            )
            selector = SelectKBest(
                score_func=mutual_info_regression,
                k=k_value,
            )
            selector.fit(train_feature, train_efc)
            scores = np.asarray(selector.scores_, dtype=float)
            order = mi_order(scores, ordering)
            feat_ex = np.asarray(order[n_cells - 1 :], dtype=int)
            kept = np.asarray(order[: n_cells - 1], dtype=int)

            zeroed_set = set(feat_ex.tolist())
            ranks = np.empty(len(scores), dtype=int)
            ranks[order] = np.arange(1, len(scores) + 1)

            for feature_idx in range(FEAT_NUM):
                mi_rows.append(
                    {
                        "config": config_name,
                        "fold": fold,
                        "cluster_order": cluster_order,
                        "temperature": temp,
                        "charge_c": charge,
                        "discharge_c": discharge,
                        "n_cells": n_cells,
                        "feature_idx": feature_idx,
                        "mi_score": float(scores[feature_idx]),
                        "rank": int(ranks[feature_idx]),
                        "zeroed": int(feature_idx in zeroed_set),
                    }
                )

            train_feature[:, feat_ex] = 0

            model = linear_model.ElasticNet(
                alpha=params["alpha_f_sbi"],
                random_state=0,
                l1_ratio=params["l1_ratio"],
            )
            model.fit(train_feature, train_efc)

            parameter = np.insert(model.coef_, 0, model.intercept_)
            model_parameters_train.append(parameter)

            base_pred = np.abs(model.predict(train_feature))
            base_row = {
                "config": config_name,
                "fold": fold,
                "cluster_order": cluster_order,
                "temperature": temp,
                "charge_c": charge,
                "discharge_c": discharge,
                "n_cells": n_cells,
                "n_kept": int(len(kept)),
                "n_zeroed": int(len(feat_ex)),
                "kept_features": ";".join(map(str, kept.tolist())),
                "zeroed_features": ";".join(map(str, feat_ex.tolist())),
                "base_train_mape": safe_mape(train_efc, base_pred),
                "intercept": float(model.intercept_),
            }
            for j, coef in enumerate(model.coef_):
                base_row["coef_%02d" % j] = float(coef)
            base_rows.append(base_row)

        # --------------------------------------------------------------
        # SVR meta-model: exact released construction.
        # --------------------------------------------------------------
        f_ope_output = np.asarray(model_parameters_train, dtype=float)
        f_ope_input = np.asarray(coordinate_train, dtype=float)
        val_coordinate_input = np.asarray(coordinate_val, dtype=float)

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        X_train = scaler_X.fit_transform(f_ope_input)
        X_val = scaler_X.transform(val_coordinate_input)
        y_train = scaler_y.fit_transform(f_ope_output)

        svr = SVR(
            kernel="rbf",
            C=params["C_f_ope"],
            epsilon=params["epsilon_f_ope"],
        )
        f_ope = MultiOutputRegressor(svr)
        f_ope.fit(X_train, y_train)

        y_pred_scaled = f_ope.predict(X_val)
        model_parameters_val = scaler_y.inverse_transform(y_pred_scaled)

        fold_true = []
        fold_pred = []

        for val_order, (coord, cur_parameter, cur_val_data) in enumerate(
            zip(coordinate_val, model_parameters_val, data_val)
        ):
            temp, charge, discharge = coordinate_tuple(coord)

            svr_row = {
                "config": config_name,
                "fold": fold,
                "validation_cluster_order": val_order,
                "temperature": temp,
                "charge_c": charge,
                "discharge_c": discharge,
                "n_cells": int(cur_val_data.shape[0]),
            }
            for j, value in enumerate(cur_parameter):
                svr_row["param_%02d" % j] = float(value)
            svr_rows.append(svr_row)

            test_model = linear_model.ElasticNet(alpha=1, random_state=0)
            test_model.coef_ = cur_parameter[1:]
            test_model.intercept_ = cur_parameter[0]

            cur_feature = cur_val_data[:, :FEAT_NUM]
            cur_true = np.asarray(cur_val_data[:, 28], dtype=float)
            cur_pred = np.abs(test_model.predict(cur_feature))
            cur_ape = np.abs(cur_true - cur_pred) / cur_true

            condition_rows.append(
                {
                    "config": config_name,
                    "fold": fold,
                    "validation_cluster_order": val_order,
                    "temperature": temp,
                    "charge_c": charge,
                    "discharge_c": discharge,
                    "n_cells": int(len(cur_true)),
                    "condition_mape": float(np.mean(cur_ape)),
                    "condition_mae": float(np.mean(np.abs(cur_true - cur_pred))),
                    "mean_true": float(np.mean(cur_true)),
                    "mean_pred": float(np.mean(cur_pred)),
                }
            )

            for cell_idx in range(len(cur_true)):
                pred_rows.append(
                    {
                        "config": config_name,
                        "fold": fold,
                        "validation_cluster_order": val_order,
                        "temperature": temp,
                        "charge_c": charge,
                        "discharge_c": discharge,
                        "cell_index_within_cluster": cell_idx,
                        "y_true": float(cur_true[cell_idx]),
                        "y_pred": float(cur_pred[cell_idx]),
                        "ape": float(cur_ape[cell_idx]),
                    }
                )

            fold_true.extend(cur_true.tolist())
            fold_pred.extend(cur_pred.tolist())

        fold_mape = safe_mape(fold_true, fold_pred)
        fold_rows.append(
            {
                "config": config_name,
                "fold": fold,
                "mape": fold_mape,
                "n_validation_cells": int(len(fold_true)),
                "n_training_clusters_retained": int(len(coordinate_train)),
                "n_validation_clusters": int(len(coordinate_val)),
            }
        )
        print(
            "%s | fold %d | MAPE %.12f | train clusters %d | val cells %d"
            % (
                config_name,
                fold,
                fold_mape,
                len(coordinate_train),
                len(fold_true),
            ),
            flush=True,
        )

    fold_df = pd.DataFrame(fold_rows)
    objective_mape = float(fold_df["mape"].mean())

    return {
        "objective_mape": objective_mape,
        "folds": fold_df,
        "mi": pd.DataFrame(mi_rows),
        "base": pd.DataFrame(base_rows),
        "svr": pd.DataFrame(svr_rows),
        "predictions": pd.DataFrame(pred_rows),
        "conditions": pd.DataFrame(condition_rows),
    }


def write_df(df, path):
    df.to_csv(path, index=False, float_format="%.17g")


def run_command(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = environment_info()
    print("=== Environment: %s ===" % args.label)
    for key, value in env.items():
        if key != "python_full":
            print("%-14s: %s" % (key, value))
    print("ordering      : %s" % args.ordering)
    print()

    _, _, _, _, train_feat_0, train_label_0 = generate_data_list_group_mape(0)
    _, _, _, _, train_feat_50, train_label_50 = generate_data_list_group_mape(50)

    print("EFC0 tuning cells : %d" % train_feat_0.shape[0])
    print("EFC50 tuning cells: %d" % train_feat_50.shape[0])
    print()

    all_folds = []
    all_mi = []
    all_base = []
    all_svr = []
    all_preds = []
    all_conditions = []
    config_summary = {}

    selected_configs = CONFIGS
    if args.config == "paper":
        selected_configs = {"paper_reported": CONFIGS["paper_reported"]}
    elif args.config == "previous":
        selected_configs = {
            "previous_new_env_cv_best": CONFIGS["previous_new_env_cv_best"]
        }

    for config_name, params in selected_configs.items():
        print("=== %s ===" % config_name)
        result = run_one_config(
            config_name,
            params,
            args.ordering,
            train_feat_0,
            train_label_0,
            train_feat_50,
            train_label_50,
        )
        print(
            "%s mean 5-fold CV MAPE = %.12f\n"
            % (config_name, result["objective_mape"])
        )

        all_folds.append(result["folds"])
        all_mi.append(result["mi"])
        all_base.append(result["base"])
        all_svr.append(result["svr"])
        all_preds.append(result["predictions"])
        all_conditions.append(result["conditions"])
        config_summary[config_name] = {
            "params": params,
            "mean_5fold_mape": result["objective_mape"],
            "fold_mapes": result["folds"]["mape"].tolist(),
        }

    fold_df = pd.concat(all_folds, ignore_index=True)
    mi_df = pd.concat(all_mi, ignore_index=True)
    base_df = pd.concat(all_base, ignore_index=True)
    svr_df = pd.concat(all_svr, ignore_index=True)
    pred_df = pd.concat(all_preds, ignore_index=True)
    condition_df = pd.concat(all_conditions, ignore_index=True)

    write_df(fold_df, output_dir / "fold_summary.csv")
    write_df(mi_df, output_dir / "training_mi_features.csv")
    write_df(base_df, output_dir / "training_base_models.csv")
    write_df(svr_df, output_dir / "validation_svr_parameters.csv")
    write_df(pred_df, output_dir / "validation_predictions.csv")
    write_df(condition_df, output_dir / "validation_condition_summary.csv")

    summary = {
        "label": args.label,
        "environment": env,
        "ordering": args.ordering,
        "configs": config_summary,
        "counts": {
            "mi_feature_rows": int(len(mi_df)),
            "base_model_rows": int(len(base_df)),
            "svr_parameter_rows": int(len(svr_df)),
            "validation_prediction_rows": int(len(pred_df)),
        },
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))

    print("Saved detailed outputs to %s" % output_dir)


def vector_diff_metrics(merged, cols_a, cols_b):
    a = merged[cols_a].to_numpy(dtype=float)
    b = merged[cols_b].to_numpy(dtype=float)
    diff = a - b
    return np.sqrt(np.sum(diff * diff, axis=1)), np.max(np.abs(diff), axis=1)


def compare_command(args):
    a_dir = Path(args.a_dir)
    b_dir = Path(args.b_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_a = pd.read_csv(a_dir / "fold_summary.csv")
    fold_b = pd.read_csv(b_dir / "fold_summary.csv")
    base_a = pd.read_csv(a_dir / "training_base_models.csv")
    base_b = pd.read_csv(b_dir / "training_base_models.csv")
    svr_a = pd.read_csv(a_dir / "validation_svr_parameters.csv")
    svr_b = pd.read_csv(b_dir / "validation_svr_parameters.csv")
    pred_a = pd.read_csv(a_dir / "validation_predictions.csv")
    pred_b = pd.read_csv(b_dir / "validation_predictions.csv")
    cond_a = pd.read_csv(a_dir / "validation_condition_summary.csv")
    cond_b = pd.read_csv(b_dir / "validation_condition_summary.csv")
    mi_a = pd.read_csv(a_dir / "training_mi_features.csv")
    mi_b = pd.read_csv(b_dir / "training_mi_features.csv")

    # Fold-level MAPE comparison.
    fold_key = ["config", "fold"]
    folds = fold_a.merge(
        fold_b,
        on=fold_key,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    folds["mape_b_minus_a"] = folds["mape_b"] - folds["mape_a"]
    folds["abs_mape_difference"] = folds["mape_b_minus_a"].abs()
    write_df(folds, out_dir / "comparison_folds.csv")

    # MI and zeroing comparison.
    mi_key = [
        "config",
        "fold",
        "temperature",
        "charge_c",
        "discharge_c",
        "n_cells",
        "feature_idx",
    ]
    mi = mi_a.merge(
        mi_b,
        on=mi_key,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    mi["mi_delta_b_minus_a"] = mi["mi_score_b"] - mi["mi_score_a"]
    mi["zeroing_changed"] = mi["zeroed_a"] != mi["zeroed_b"]
    write_df(mi, out_dir / "comparison_mi_features.csv")

    # Base ElasticNet parameter comparison.
    base_key = [
        "config",
        "fold",
        "temperature",
        "charge_c",
        "discharge_c",
        "n_cells",
    ]
    base = base_a.merge(
        base_b,
        on=base_key,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    base["zeroed_set_changed"] = (
        base["zeroed_features_a"].fillna("")
        != base["zeroed_features_b"].fillna("")
    )
    param_names = ["intercept"] + ["coef_%02d" % j for j in range(FEAT_NUM)]
    base_cols_a = [x + "_a" for x in param_names]
    base_cols_b = [x + "_b" for x in param_names]
    l2, max_abs = vector_diff_metrics(base, base_cols_a, base_cols_b)
    base["parameter_l2_difference"] = l2
    base["parameter_max_abs_difference"] = max_abs
    base["base_train_mape_b_minus_a"] = (
        base["base_train_mape_b"] - base["base_train_mape_a"]
    )
    write_df(base, out_dir / "comparison_base_models.csv")

    # SVR-predicted 29-parameter vector comparison.
    svr_key = [
        "config",
        "fold",
        "temperature",
        "charge_c",
        "discharge_c",
        "n_cells",
    ]
    svr = svr_a.merge(
        svr_b,
        on=svr_key,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    svr_names = ["param_%02d" % j for j in range(FEAT_NUM + 1)]
    svr_l2, svr_max = vector_diff_metrics(
        svr,
        [x + "_a" for x in svr_names],
        [x + "_b" for x in svr_names],
    )
    svr["parameter_l2_difference"] = svr_l2
    svr["parameter_max_abs_difference"] = svr_max
    write_df(svr, out_dir / "comparison_svr_parameters.csv")

    # Cell prediction comparison.
    pred_key = [
        "config",
        "fold",
        "temperature",
        "charge_c",
        "discharge_c",
        "cell_index_within_cluster",
    ]
    preds = pred_a.merge(
        pred_b,
        on=pred_key,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    preds["y_pred_b_minus_a"] = preds["y_pred_b"] - preds["y_pred_a"]
    preds["abs_prediction_difference"] = preds["y_pred_b_minus_a"].abs()
    preds["ape_b_minus_a"] = preds["ape_b"] - preds["ape_a"]
    preds["abs_ape_difference"] = preds["ape_b_minus_a"].abs()
    write_df(preds, out_dir / "comparison_validation_predictions.csv")

    # Validation condition comparison.
    cond_key = [
        "config",
        "fold",
        "temperature",
        "charge_c",
        "discharge_c",
        "n_cells",
    ]
    cond = cond_a.merge(
        cond_b,
        on=cond_key,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    cond["condition_mape_b_minus_a"] = (
        cond["condition_mape_b"] - cond["condition_mape_a"]
    )
    cond["abs_condition_mape_difference"] = cond[
        "condition_mape_b_minus_a"
    ].abs()
    write_df(cond, out_dir / "comparison_validation_conditions.csv")

    # Per-cluster MI score rank agreement, useful to confirm that numerical MI
    # values are identical even when native tie order changes.
    mi_cluster_key = [
        "config",
        "fold",
        "temperature",
        "charge_c",
        "discharge_c",
        "n_cells",
    ]
    mi_cluster_rows = []
    for key_vals, g in mi.groupby(mi_cluster_key, sort=True):
        rho = spearmanr(g["mi_score_a"], g["mi_score_b"]).statistic
        if np.isnan(rho):
            rho = 1.0 if np.allclose(g["mi_score_a"], g["mi_score_b"]) else np.nan
        row = dict(zip(mi_cluster_key, key_vals))
        row.update(
            {
                "mi_score_spearman": float(rho),
                "max_abs_mi_difference": float(
                    np.max(np.abs(g["mi_delta_b_minus_a"]))
                ),
                "n_zeroing_decisions_changed": int(g["zeroing_changed"].sum()),
            }
        )
        mi_cluster_rows.append(row)
    mi_clusters = pd.DataFrame(mi_cluster_rows)
    write_df(mi_clusters, out_dir / "comparison_mi_clusters.csv")

    # Compact JSON summary with the largest propagation effects.
    top_folds = folds.sort_values("abs_mape_difference", ascending=False).head(10)
    top_base = base.sort_values("parameter_l2_difference", ascending=False).head(10)
    top_svr = svr.sort_values("parameter_l2_difference", ascending=False).head(10)
    top_preds = preds.sort_values("abs_prediction_difference", ascending=False).head(10)
    top_cond = cond.sort_values("abs_condition_mape_difference", ascending=False).head(10)

    summary = {
        "label_a": args.a_label,
        "label_b": args.b_label,
        "direction": "all signed differences are b_minus_a",
        "counts": {
            "fold_rows": int(len(folds)),
            "mi_feature_rows": int(len(mi)),
            "base_model_rows": int(len(base)),
            "svr_parameter_rows": int(len(svr)),
            "validation_prediction_rows": int(len(preds)),
            "validation_condition_rows": int(len(cond)),
        },
        "mi": {
            "max_abs_score_difference": float(
                np.max(np.abs(mi["mi_delta_b_minus_a"]))
            ),
            "zeroing_decision_change_fraction": float(mi["zeroing_changed"].mean()),
            "clusters_with_any_zeroing_change": int(
                (mi_clusters["n_zeroing_decisions_changed"] > 0).sum()
            ),
        },
        "base_models": {
            "models_with_changed_zeroed_set": int(base["zeroed_set_changed"].sum()),
            "max_parameter_l2_difference": float(base["parameter_l2_difference"].max()),
            "median_parameter_l2_difference": float(base["parameter_l2_difference"].median()),
        },
        "svr_outputs": {
            "max_parameter_l2_difference": float(svr["parameter_l2_difference"].max()),
            "median_parameter_l2_difference": float(svr["parameter_l2_difference"].median()),
        },
        "predictions": {
            "max_abs_prediction_difference": float(preds["abs_prediction_difference"].max()),
            "median_abs_prediction_difference": float(preds["abs_prediction_difference"].median()),
            "max_abs_ape_difference": float(preds["abs_ape_difference"].max()),
        },
        "folds": {
            "max_abs_mape_difference": float(folds["abs_mape_difference"].max()),
            "top_by_abs_difference": top_folds[
                ["config", "fold", "mape_a", "mape_b", "mape_b_minus_a"]
            ].to_dict(orient="records"),
        },
        "top_base_models": top_base[
            base_key
            + [
                "zeroed_set_changed",
                "parameter_l2_difference",
                "base_train_mape_a",
                "base_train_mape_b",
            ]
        ].to_dict(orient="records"),
        "top_svr_validation_conditions": top_svr[
            svr_key + ["parameter_l2_difference", "parameter_max_abs_difference"]
        ].to_dict(orient="records"),
        "top_validation_conditions_by_mape_shift": top_cond[
            cond_key
            + [
                "condition_mape_a",
                "condition_mape_b",
                "condition_mape_b_minus_a",
            ]
        ].to_dict(orient="records"),
        "top_validation_cells_by_prediction_shift": top_preds[
            pred_key
            + [
                "y_true_a",
                "y_pred_a",
                "y_pred_b",
                "y_pred_b_minus_a",
                "ape_a",
                "ape_b",
            ]
        ].to_dict(orient="records"),
    }

    (out_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2))

    print("=== Cross-environment comparison ===")
    print("%s -> %s" % (args.a_label, args.b_label))
    print(
        "MI zeroing decision change fraction: %.6f"
        % summary["mi"]["zeroing_decision_change_fraction"]
    )
    print(
        "Base models with changed zeroed set: %d / %d"
        % (summary["base_models"]["models_with_changed_zeroed_set"], len(base))
    )
    print(
        "Max base parameter L2 difference: %.12g"
        % summary["base_models"]["max_parameter_l2_difference"]
    )
    print(
        "Max SVR output parameter L2 difference: %.12g"
        % summary["svr_outputs"]["max_parameter_l2_difference"]
    )
    print(
        "Max validation prediction difference: %.12g"
        % summary["predictions"]["max_abs_prediction_difference"]
    )
    print(
        "Max fold MAPE difference: %.12g"
        % summary["folds"]["max_abs_mape_difference"]
    )
    print("Saved comparison outputs to %s" % out_dir)


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run")
    run_p.add_argument("--label", required=True)
    run_p.add_argument("--output-dir", required=True)
    run_p.add_argument(
        "--ordering",
        choices=["native", "deterministic"],
        default="native",
    )
    run_p.add_argument(
        "--config",
        choices=["both", "paper", "previous"],
        default="both",
    )

    cmp_p = sub.add_parser("compare")
    cmp_p.add_argument("--a-dir", required=True)
    cmp_p.add_argument("--b-dir", required=True)
    cmp_p.add_argument("--a-label", default="newer")
    cmp_p.add_argument("--b-label", default="reproduction")
    cmp_p.add_argument("--output-dir", required=True)

    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "run":
        run_command(args)
    else:
        compare_command(args)


if __name__ == "__main__":
    main()
