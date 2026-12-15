#!/usr/bin/env python3
"""Shared utilities for pouch-only Oracle stability experiments.

This module intentionally reuses the released paper preprocessing and model
functions. It must live next to the released reproduction files:
    case1_main.py
    case1_data_preparation.py
    data_preparation_k_fold.py
and be run in the paper environment (NumPy 1.23.5, sklearn 1.3.2, Optuna 3.1.0).
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(_SCRIPT_DIR)
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import case1_main as paper_case1
import case1_data_preparation as paper_prep

# Reuse the already-audited pouch/public preprocessing helper. Keeping this as
# an import avoids silently creating a second interpretation of the released
# source-specific preprocessing.
import run_paper_oracle_loco_exact as loco_exact

PAPER_PARAMS = {
    "alpha_f_sbi": 0.8,
    "C_f_ope": 1.4,
    "epsilon_f_ope": 0.2,
    "l1_ratio": 0.8,
}
REFERENCE_CELL_MAPE = 0.091286
REFERENCE_GROUP_MAPE = 0.063513
REFERENCE_TOL = 8e-4


def require_paper_numpy(allow_mismatch: bool = False) -> None:
    if np.__version__ != "1.23.5" and not allow_mismatch:
        raise RuntimeError(
            f"Expected NumPy 1.23.5 for paper-faithful MI/argsort behavior; got {np.__version__}."
        )


def params_match(a: dict, b: dict = PAPER_PARAMS) -> bool:
    return all(np.isclose(float(a[k]), float(v)) for k, v in b.items())


def get_pouch_outer_raw_training():
    """Return the exact public-only training rows used by the paper's pouch CV."""
    return loco_exact.make_outer_training_raw("POUCH")


def score_public_cv_direct(params: dict, train_feat_0, train_label_0, train_feat_50, train_label_50) -> float:
    """Paper 5-fold objective for explicit hyperparameters.

    This is the body of case1_main.objective_linear_k_fold(), except parameters
    are supplied directly instead of being requested from an Optuna trial.
    The fold construction, RNG reset, feature construction, transductive
    normalization, >=7 rule, train_validation(), and MAPE aggregation are kept
    in the same order as the released implementation.
    """
    c_tr0_folds, d_tr0_folds, c_va0_folds, d_va0_folds = paper_case1.generate_data_list_k_fold(
        0, 0, train_feat_0, train_label_0
    )
    c_tr50_folds, d_tr50_folds, c_va50_folds, d_va50_folds = paper_case1.generate_data_list_k_fold(
        50, 0, train_feat_50, train_label_50
    )

    mape_records = []
    for i in range(len(c_tr50_folds)):
        coordinate_train = [np.array(x, copy=True) for x in c_tr50_folds[i]]
        coordinate_test = [np.array(x, copy=True) for x in c_va50_folds[i]]
        data_train_0 = [np.array(x, copy=True) for x in d_tr0_folds[i]]
        data_train_50 = [np.array(x, copy=True) for x in d_tr50_folds[i]]
        data_test_0 = [np.array(x, copy=True) for x in d_va0_folds[i]]
        data_test_50 = [np.array(x, copy=True) for x in d_va50_folds[i]]

        data_train = [np.array(x, copy=True) for x in data_train_50]
        for x in range(len(data_train)):
            data_train[x][:, 14:28] = np.abs(data_train_50[x][:, :14] - data_train_0[x][:, :14])

        data_test = [np.array(x, copy=True) for x in data_test_50]
        for x in range(len(data_test)):
            data_test[x][:, 14:28] = np.abs(data_test_50[x][:, :14] - data_test_0[x][:, :14])

        all_feature_train = np.vstack(data_train)
        all_feature_test = np.vstack(data_test)
        all_feature = np.vstack((all_feature_train[:, :28], all_feature_test[:, :28]))
        mean_all = np.mean(all_feature, axis=0)
        std_all = np.std(all_feature, axis=0, ddof=1)

        for ind in range(len(data_train)):
            data_train[ind][:, :28] = (data_train[ind][:, :28] - mean_all) / std_all
        for ind in range(len(data_test)):
            data_test[ind][:, :28] = (data_test[ind][:, :28] - mean_all) / std_all

        delete_idx = [x for x in range(len(data_train)) if data_train[x].shape[0] < 7]
        for index in sorted(delete_idx, reverse=True):
            del coordinate_train[index]
            del data_train[index]

        mape = paper_case1.train_validation(
            coordinate_train,
            data_train,
            coordinate_test,
            data_test,
            float(params["alpha_f_sbi"]),
            float(params["C_f_ope"]),
            float(params["epsilon_f_ope"]),
            28,
            float(params["l1_ratio"]),
        )
        mape_records.append(float(mape))

    return float(np.mean(np.asarray(mape_records)))


def run_exact_paper_search_and_capture_rng_state():
    """Run the released 192-trial pouch CV and capture NumPy state afterward."""
    f0, l0, f50, l50 = get_pouch_outer_raw_training()
    params, cv_mape, study = loco_exact.optimize_paper_hyperparameters(
        "POUCH", f0, l0, f50, l50
    )
    if not params_match(params):
        raise RuntimeError(
            f"Paper search did not recover published parameters: got {params}, expected {PAPER_PARAMS}"
        )
    state = np.random.get_state()
    return params, float(cv_mape), study, state


def save_rng_state(path: Path, state) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_rng_state(path: Path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def _construct_pouch_outer_data():
    """Return paper public-train / pouch-test clusters at EFC0 and EFC50."""
    out0 = loco_exact.call_released_prep(0, set(loco_exact.PUBLIC_CHEMISTRIES))
    out50 = loco_exact.call_released_prep(50, set(loco_exact.PUBLIC_CHEMISTRIES))
    train_c0, train_d0, test_c0, test_d0, _, _ = out0
    train_c50, train_d50, test_c50, test_d50, _, _ = out50
    loco_exact._assert_cluster_pair(train_c0, train_d0, train_c50, train_d50, "pouch train")
    loco_exact._assert_cluster_pair(test_c0, test_d0, test_c50, test_d50, "pouch test")
    return train_c50, train_d0, train_d50, test_c50, test_d0, test_d50


def evaluate_pouch(
    params: dict,
    rng_state,
    noise_sigma: float = 0.0,
    noise_seed: int = 0,
    noise_mode: str = "both",
):
    """Evaluate pouch with optional Gaussian feature perturbation.

    Noise is injected into the RAW constructed 28-D representation before the
    paper's train+test transductive normalization. For feature j, the raw-noise
    standard deviation is:

        noise_sigma * clean_combined_std[j]

    where clean_combined_std is computed across the same public-train + pouch-
    test cells used by the paper. Thus noise_sigma=0.01 means 1% of one feature
    standard deviation.

    noise_mode:
      - "test": perturb only pouch test features.
      - "both": perturb public training and pouch test features independently.
      - "train": perturb only public training features.

    A private RandomState generates perturbations, so the global NumPy state
    used by mutual_info_regression is NOT advanced by noise generation. Before
    the first MI fit, the global RNG is reset to rng_state, allowing sigma=0 to
    reproduce the clean reference calculation.
    """
    if noise_sigma < 0:
        raise ValueError("noise_sigma must be >= 0")
    if noise_mode not in {"test", "both", "train"}:
        raise ValueError("noise_mode must be one of: test, both, train")

    coordinate_train, train_d0, train_d50, coordinate_test, test_d0, test_d50 = _construct_pouch_outer_data()
    coordinate_train = [np.array(x, copy=True) for x in coordinate_train]
    coordinate_test = [np.array(x, copy=True) for x in coordinate_test]
    data_train = loco_exact._construct_28d(train_d0, train_d50)
    data_test = loco_exact._construct_28d(test_d0, test_d50)

    clean_train = np.vstack([x[:, :28] for x in data_train])
    clean_test = np.vstack([x[:, :28] for x in data_test])
    clean_all = np.vstack((clean_train, clean_test))
    clean_std = np.std(clean_all, axis=0, ddof=1)
    if np.any(clean_std == 0):
        raise ValueError(f"Zero clean feature std at {np.where(clean_std == 0)[0].tolist()}")

    noise_rng = np.random.RandomState(int(noise_seed))
    train_noise_sq = 0.0
    train_noise_n = 0
    test_noise_sq = 0.0
    test_noise_n = 0

    if noise_sigma > 0 and noise_mode in {"both", "train"}:
        for arr in data_train:
            z = noise_rng.normal(size=(len(arr), 28))
            delta = float(noise_sigma) * clean_std * z
            arr[:, :28] += delta
            train_noise_sq += float(np.sum((delta / clean_std) ** 2))
            train_noise_n += delta.size

    if noise_sigma > 0 and noise_mode in {"both", "test"}:
        for arr in data_test:
            z = noise_rng.normal(size=(len(arr), 28))
            delta = float(noise_sigma) * clean_std * z
            arr[:, :28] += delta
            test_noise_sq += float(np.sum((delta / clean_std) ** 2))
            test_noise_n += delta.size

    # Paper transductive normalization, now using the perturbed data.
    all_feature_train = np.vstack(data_train)
    all_feature_test = np.vstack(data_test)
    all_feature = np.vstack((all_feature_train[:, :28], all_feature_test[:, :28]))
    mean_all = np.mean(all_feature, axis=0)
    std_all = np.std(all_feature, axis=0, ddof=1)
    if np.any(std_all == 0):
        raise ValueError(f"Zero perturbed feature std at {np.where(std_all == 0)[0].tolist()}")

    for arr in data_train:
        arr[:, :28] = (arr[:, :28] - mean_all) / std_all
    for arr in data_test:
        arr[:, :28] = (arr[:, :28] - mean_all) / std_all

    delete_idx = [i for i, x in enumerate(data_train) if x.shape[0] < 7]
    for i in sorted(delete_idx, reverse=True):
        del coordinate_train[i]
        del data_train[i]

    # Restore the same global RNG state immediately before MI feature selection.
    np.random.set_state(rng_state)

    model_parameters_train = []
    for train_data in data_train:
        train_feature = train_data[:, :28]
        train_efc = train_data[:, 28]
        k_value = 10 if train_feature.shape[1] > 10 else 5 if train_feature.shape[1] > 6 else 3 if train_feature.shape[1] > 3 else 1
        selector = SelectKBest(score_func=mutual_info_regression, k=k_value)
        selector.fit(train_feature, train_efc)
        feat_ex = np.argsort(-selector.scores_)[train_feature.shape[0] - 1 :]
        train_feature[:, feat_ex] = 0

        f_sbi = linear_model.ElasticNet(
            alpha=float(params["alpha_f_sbi"]),
            random_state=0,
            l1_ratio=float(params["l1_ratio"]),
        )
        f_sbi.fit(train_feature, train_efc)
        model_parameters_train.append(np.insert(f_sbi.coef_, 0, f_sbi.intercept_))

    f_ope_input = np.asarray(coordinate_train)
    f_ope_output = np.asarray(model_parameters_train)
    test_coordinate_input = np.asarray(coordinate_test)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_train = scaler_X.fit_transform(f_ope_input)
    X_test = scaler_X.transform(test_coordinate_input)
    y_train = scaler_y.fit_transform(f_ope_output)

    svr = SVR(
        kernel="rbf",
        C=float(params["C_f_ope"]),
        epsilon=float(params["epsilon_f_ope"]),
    )
    f_ope = MultiOutputRegressor(svr)
    f_ope.fit(X_train, y_train)
    model_parameters_test = scaler_y.inverse_transform(f_ope.predict(X_test))

    rows = []
    for j, cur_test_data in enumerate(data_test):
        p = model_parameters_test[j]
        x = cur_test_data[:, :28]
        y_true = cur_test_data[:, 28]
        group_id = cur_test_data[:, 29]
        cell_id = cur_test_data[:, 30]
        y_pred = np.abs(x @ p[1:] + p[0])
        coord = coordinate_test[j]
        for k in range(len(y_true)):
            rows.append({
                "cell_id": int(cell_id[k]),
                "paper_group_id": int(group_id[k]),
                "temperature": float(coord[0]),
                "charge_c_rate": float(coord[1]),
                "discharge_c_rate": float(coord[2]),
                "cycle_life": float(y_true[k]),
                "prediction": float(y_pred[k]),
            })

    pred = pd.DataFrame(rows)
    pred["absolute_error"] = np.abs(pred["cycle_life"] - pred["prediction"])
    pred["ape"] = pred["absolute_error"] / pred["cycle_life"]
    pred["ape_percent"] = 100.0 * pred["ape"]
    cell_mape = float(pred["ape"].mean())

    grp = pred.groupby("paper_group_id", as_index=False).agg(
        cycle_life=("cycle_life", "mean"),
        prediction=("prediction", "mean"),
        n_cells=("cell_id", "size"),
    )
    grp["ape"] = np.abs(grp["cycle_life"] - grp["prediction"]) / grp["cycle_life"]
    group_mape = float(grp["ape"].mean())

    realized_train = np.sqrt(train_noise_sq / train_noise_n) if train_noise_n else 0.0
    realized_test = np.sqrt(test_noise_sq / test_noise_n) if test_noise_n else 0.0
    diagnostics = {
        "noise_sigma": float(noise_sigma),
        "noise_seed": int(noise_seed),
        "noise_mode": noise_mode,
        "realized_train_noise_rms_sd": float(realized_train),
        "realized_test_noise_rms_sd": float(realized_test),
        "n_train_clusters": int(len(data_train)),
        "n_test_cells": int(len(pred)),
        "n_test_groups": int(len(grp)),
    }
    return cell_mape, group_mape, pred, grp, diagnostics


def assert_clean_reference(cell_mape: float, group_mape: float) -> None:
    if abs(cell_mape - REFERENCE_CELL_MAPE) > REFERENCE_TOL or abs(group_mape - REFERENCE_GROUP_MAPE) > REFERENCE_TOL:
        raise RuntimeError(
            "Clean custom evaluator failed the pouch reproduction check: "
            f"cell={100*cell_mape:.4f}%, group={100*group_mape:.4f}% versus "
            f"reference ~{100*REFERENCE_CELL_MAPE:.4f}% / {100*REFERENCE_GROUP_MAPE:.4f}%."
        )
