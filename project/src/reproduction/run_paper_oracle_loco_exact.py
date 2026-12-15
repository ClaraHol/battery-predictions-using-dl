#!/usr/bin/env python3
"""
Paper-faithful leave-one-chemistry-out (LOCO) Oracle experiment.

Design goals
------------
1. Run in the ORIGINAL PAPER ENVIRONMENT, next to the released files:
       case1_main.py
       case1_data_preparation.py
       data_preparation_k_fold.py
   and from a working directory containing:
       data/raw_feature/*.npy

2. Treat the 123 pouch cells as ONE held-out chemistry called POUCH.

3. For POUCH, execute the released paper path for BOTH:
       - 5-fold hyperparameter search
       - final open-loop evaluation
   This is the reproduction control and should recover the released paper result
   (about 9.127% cell MAPE and 6.350% 37-group MAPE in the paper environment).

4. For public held-out chemistries, change only the OUTER population split.
   The inner CV objective is the released case1_main.objective_linear_k_fold()
   unchanged. Final Oracle mechanics mirror case1_main:
       - [EFC50 first 14, abs(EFC50-EFC0) first 14]
       - transductive train+test feature normalization, ddof=1
       - drop training operating-condition clusters with <7 cells
       - released MI feature-zeroing rule
       - ElasticNet on raw cycle life
       - StandardScaler -> RBF SVR -> 29 ElasticNet parameters
       - abs(linear prediction)

5. Preserve the paper's source-specific preprocessing by CALLING the released
   case1_data_preparation.generate_data_list_group_mape() with selected public
   sources temporarily replaced by empty arrays. This avoids reimplementing the
   long source-specific preprocessing logic.

Important extension choice for public LOCO folds
-------------------------------------------------
The paper never trained on the pouch cells. When a PUBLIC chemistry is held out,
POUCH is included in the outer training set because this is symmetric LOCO over
7 populations. Pouch operating-condition clusters are constructed using the
released pouch TEST preprocessing, then used as training clusters. For inner CV,
pouch rows are appended to the processed public training rows and passed through
the released generate_data_list_k_fold() via the unchanged paper objective.

Public released .npy arrays contain lifetime only (no paper group/cell IDs), so
for PUBLIC test folds the reported group MAPE is an OPERATING-CONDITION-cluster
MAPE. POUCH retains the paper's true 37 group IDs and therefore reproduces the
paper group metric exactly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

# The released paper modules use paths such as ``data/raw_feature/...`` at
# import time, so they implicitly assume that the current working directory is
# this reproduction directory. Make that assumption explicit so this wrapper
# can be launched from anywhere (including an LSF job started at the repo root).
_LAUNCH_CWD = Path.cwd().resolve()
_SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(_SCRIPT_DIR)
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import optuna
import sklearn
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Released paper modules. Keep these imports unchanged and run this script in
# the paper environment / paper code directory.
import case1_main as paper_case1
import case1_data_preparation as paper_prep


# -----------------------------------------------------------------------------
# Populations and released module globals
# -----------------------------------------------------------------------------
PUBLIC_CHEMISTRIES = ("25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6")
ALL_CHEMISTRIES = PUBLIC_CHEMISTRIES + ("POUCH",)

PUBLIC_GLOBALS = {
    "25R": ("data_tongji_efc0", "data_tongji_efc50"),
    "HG2": ("data_snl_b_efc0", "data_snl_b_efc50"),
    "M1A": ("data_snl_a_efc0", "data_snl_a_efc50"),
    "MJ1": ("data_elt_efc0", "data_elt_efc50"),
    "VTC5A": ("data_tum_efc0", "data_tum_efc50"),
    "VTC6": ("data_cmu_efc0", "data_cmu_efc50"),
}

# The released GridSampler lists. Do NOT replace with a cleaned/full grid.
# The paper code asks Optuna for only 192 trials even though these lists contain
# 240 possible tuples. GridSampler(seed=0) + 192 trials is part of reproduction.
PAPER_SEARCH_SPACE = {
    "alpha_f_sbi": np.arange(0.8, 1.2, 0.1).tolist(),
    "C_f_ope": np.arange(0.9, 1.5, 0.1).tolist(),
    "epsilon_f_ope": np.arange(0.1, 0.3, 0.1).tolist(),
    "l1_ratio": np.arange(0.4, 0.9, 0.1).tolist(),
}
PAPER_N_TRIALS = 192
PAPER_PUBLISHED_PARAMS = {
    "alpha_f_sbi": 0.8,
    "C_f_ope": 1.4,
    "epsilon_f_ope": 0.2,
    "l1_ratio": 0.8,
}

# Previous direct reproduction of released case1 code in the paper environment.
POUCH_REFERENCE_CELL_MAPE = 0.09127
POUCH_REFERENCE_GROUP_MAPE = 0.06350
POUCH_REFERENCE_TOL = 5e-4  # fraction = 0.05 percentage points

# Snapshot the arrays loaded by the released preprocessing module.
_ORIGINAL_ARRAYS = {}
for _chem, (_n0, _n50) in PUBLIC_GLOBALS.items():
    _ORIGINAL_ARRAYS[_n0] = getattr(paper_prep, _n0)
    _ORIGINAL_ARRAYS[_n50] = getattr(paper_prep, _n50)
_ORIGINAL_ARRAYS["test_data_efc0"] = paper_prep.test_data_efc0
_ORIGINAL_ARRAYS["test_data_efc50"] = paper_prep.test_data_efc50


def _empty_like_rows(a: np.ndarray) -> np.ndarray:
    return np.empty((0, a.shape[1]), dtype=a.dtype)


@contextmanager
def _active_public_sources(active_public: set[str]):
    """Temporarily make only selected public arrays visible to paper_prep."""
    old = {}
    try:
        for chem, (name0, name50) in PUBLIC_GLOBALS.items():
            for name in (name0, name50):
                old[name] = getattr(paper_prep, name)
                original = _ORIGINAL_ARRAYS[name]
                setattr(
                    paper_prep,
                    name,
                    original if chem in active_public else _empty_like_rows(original),
                )
        yield
    finally:
        for name, value in old.items():
            setattr(paper_prep, name, value)


def _copy_prep_output(output):
    coords_train, data_train, coords_test, data_test, train_feat, train_label = output
    return (
        [np.array(x, copy=True) for x in coords_train],
        [np.array(x, copy=True) for x in data_train],
        [np.array(x, copy=True) for x in coords_test],
        [np.array(x, copy=True) for x in data_test],
        np.array(train_feat, copy=True),
        np.array(train_label, copy=True),
    )


def call_released_prep(efc: int, active_public: set[str]):
    """
    Run the released case1 preprocessing while retaining only active public
    populations. Pouch remains in the released test slot.
    """
    with _active_public_sources(active_public):
        return _copy_prep_output(paper_prep.generate_data_list_group_mape(efc))


def _assert_cluster_pair(coords0, data0, coords50, data50, label: str):
    if len(coords0) != len(coords50) or len(data0) != len(data50):
        raise AssertionError(f"{label}: EFC0/EFC50 cluster counts differ")
    for i, (c0, c50, d0, d50) in enumerate(zip(coords0, coords50, data0, data50)):
        if not np.array_equal(c0, c50):
            raise AssertionError(f"{label}: coordinate mismatch at cluster {i}: {c0} vs {c50}")
        if len(d0) != len(d50):
            raise AssertionError(f"{label}: row-count mismatch at cluster {i}")


def _stable_sort_by_temperature(coords, data):
    combined = list(zip(coords, data))
    combined = sorted(combined, key=lambda x: x[0][0])  # exact released key
    if not combined:
        return [], []
    c, d = zip(*combined)
    return list(c), list(d)


def _pouch_rows_for_inner_cv(efc: int):
    """
    Convert released pouch TEST raw arrays into training rows for public LOCO
    inner CV. This follows the released pouch preprocessing before clustering:
    nearest-5 C temperature, lifetime from EFC0, and a dummy training flag.
    """
    p0 = _ORIGINAL_ARRAYS["test_data_efc0"]
    p50 = _ORIGINAL_ARRAYS["test_data_efc50"]

    if efc == 0:
        feat = p0[:, :74].copy()
    elif efc == 50:
        feat = p50.copy()
    else:
        raise ValueError(efc)

    feat[:, 56] = 5 * np.round((feat[:, 56] + 1e-9) / 5)
    life = p0[:, 74].copy()
    keep = life >= 70
    feat = feat[keep]
    life = life[keep]
    labels = np.column_stack((life, np.ones(len(life), dtype=int)))
    return feat, labels


def make_outer_training_raw(heldout: str):
    """Raw processed rows used by the released inner 5-fold objective."""
    if heldout == "POUCH":
        # EXACT paper path: all public, no pouch training rows.
        _, _, _, _, f0, l0 = call_released_prep(0, set(PUBLIC_CHEMISTRIES))
        _, _, _, _, f50, l50 = call_released_prep(50, set(PUBLIC_CHEMISTRIES))
        return f0, l0, f50, l50

    active_public = set(PUBLIC_CHEMISTRIES) - {heldout}
    _, _, _, _, pub_f0, pub_l0 = call_released_prep(0, active_public)
    _, _, _, _, pub_f50, pub_l50 = call_released_prep(50, active_public)

    pouch_f0, pouch_l0 = _pouch_rows_for_inner_cv(0)
    pouch_f50, pouch_l50 = _pouch_rows_for_inner_cv(50)

    return (
        np.vstack((pub_f0, pouch_f0)),
        np.vstack((pub_l0, pouch_l0)),
        np.vstack((pub_f50, pouch_f50)),
        np.vstack((pub_l50, pouch_l50)),
    )


def optimize_paper_hyperparameters(heldout: str, train_feat_0, train_label_0, train_feat_50, train_label_50):
    """Exact released Optuna/GridSampler pattern using the unchanged objective."""
    sampler = optuna.samplers.GridSampler(PAPER_SEARCH_SPACE, seed=0)
    study = optuna.create_study(
        study_name=f"paper_loco_{heldout}",
        direction="maximize",
        sampler=sampler,
    )
    objective = lambda trial: paper_case1.objective_linear_k_fold(
        trial,
        train_feat_0,
        train_label_0,
        train_feat_50,
        train_label_50,
    )
    study.optimize(objective, n_trials=PAPER_N_TRIALS)
    t = study.best_trial
    params = {
        "alpha_f_sbi": t.params["alpha_f_sbi"],
        "C_f_ope": t.params["C_f_ope"],
        "epsilon_f_ope": t.params["epsilon_f_ope"],
        "l1_ratio": t.params["l1_ratio"],
    }
    return params, -float(t.value), study


def _pouch_clusters_as_training(data_list):
    # Public training clusters have 30 columns = 28 features + lifetime + flag.
    # Released pouch test clusters have 32 = 28 + lifetime + paper_group + cell_id + flag.
    # The Oracle training code only uses cols 0:29, so trim to 30 for stack compatibility.
    return [np.array(x[:, :30], copy=True) for x in data_list]


def _public_clusters_as_test(data_list):
    """
    Public released arrays have no group/cell identifiers. Add a synthetic group
    ID equal to the held-out operating-condition cluster and a unique row ID.
    """
    out = []
    next_cell = 1
    for group_id, arr in enumerate(data_list, start=1):
        base = np.array(arr[:, :29], copy=True)  # 28 features + lifetime
        n = len(base)
        groups = np.full((n, 1), float(group_id))
        ids = np.arange(next_cell, next_cell + n, dtype=float).reshape(-1, 1)
        next_cell += n
        out.append(np.hstack((base, groups, ids)))
    return out


def _build_public_test_clusters(chemistry: str, efc: int):
    """
    Generalize the released TEST-side preprocessing to a held-out public source.

    Public TRAIN branches delete rows with zero selected charge/discharge rate.
    VTC6 has zero in the selected charge column for every row, so using the
    TRAIN branch as a test constructor would remove the entire chemistry.

    Policy:
      - lifetime >= 70, matching public eligibility in the released code;
      - same nearest-5 C temperature transform;
      - VTC5A uses the released mean-nonzero SOC-bin C-rate rule;
      - other sources use released fields 58 and 72, rounded to 0.5 C;
      - no training-only low-rate deletion on held-out test cells;
      - groups are held-out operating-condition clusters.
    """
    name0, name50 = PUBLIC_GLOBALS[chemistry]
    raw0 = _ORIGINAL_ARRAYS[name0]
    raw50 = _ORIGINAL_ARRAYS[name50]

    if efc == 0:
        raw = raw0
    elif efc == 50:
        raw = raw50
    else:
        raise ValueError(efc)

    feat = np.array(raw[:, :74], copy=True)
    life = np.array(raw0[:, 74], copy=True)
    keep = life >= 70
    feat = feat[keep]
    life = life[keep]

    temp = 5 * np.round((feat[:, 56] + 1e-9) / 5)
    temp[temp == -5] = 5
    temp[temp == 13.75] = 15
    temp[temp == 32.5] = 35

    if chemistry == "VTC5A":
        mean_in_charge = np.array([58, 60, 62, 64])
        mean_in_discharge = np.array([66, 68, 70, 72])
        ch = np.where(feat[:, mean_in_charge] != 0, feat[:, mean_in_charge], np.nan)
        dis = np.where(feat[:, mean_in_discharge] != 0, feat[:, mean_in_discharge], np.nan)
        charge = 0.5 * np.round((np.nanmean(ch, axis=1) + 1e-9) / 0.5)
        discharge = 0.5 * np.round((np.nanmean(dis, axis=1) + 1e-9) / 0.5)
        charge[charge == 0] = 0.5
        discharge[discharge == 0] = 0.5
    else:
        charge = np.round(feat[:, 58] * 2) / 2
        discharge = np.round(feat[:, 72] * 2) / 2

    target_temperature_mesh = np.array([5, 15, 20, 25, 30, 35, 40, 45, 50])
    coords = []
    data = []
    next_cell = 1
    group_id = 1

    for t in target_temperature_mesh:
        idx_t = np.where(temp == t)[0]
        if len(idx_t) == 0:
            continue
        pairs = np.column_stack((charge[idx_t], discharge[idx_t]))
        unique_pairs = np.unique(pairs, axis=0)
        for chg, dchg in unique_pairs:
            local = idx_t[(charge[idx_t] == chg) & (discharge[idx_t] == dchg)]
            if len(local) == 0:
                continue
            base = np.column_stack((feat[local, :28], life[local]))
            groups = np.full((len(local), 1), float(group_id))
            ids = np.arange(next_cell, next_cell + len(local), dtype=float).reshape(-1, 1)
            next_cell += len(local)
            coords.append(np.array([float(t), float(chg), float(dchg)]))
            data.append(np.hstack((base, groups, ids)))
            group_id += 1

    coords, data = _stable_sort_by_temperature(coords, data)
    return coords, data


def make_outer_clusters_for_public_holdout(heldout: str):
    if heldout not in PUBLIC_CHEMISTRIES:
        raise ValueError(heldout)

    active_public = set(PUBLIC_CHEMISTRIES) - {heldout}

    # Outer training public + released pouch-test clusters repurposed as training.
    tr0 = call_released_prep(0, active_public)
    tr50 = call_released_prep(50, active_public)
    pub_c0, pub_d0, pouch_c0, pouch_d0, _, _ = tr0
    pub_c50, pub_d50, pouch_c50, pouch_d50, _, _ = tr50
    _assert_cluster_pair(pub_c0, pub_d0, pub_c50, pub_d50, "outer public train")
    _assert_cluster_pair(pouch_c0, pouch_d0, pouch_c50, pouch_d50, "outer pouch train")

    train_c0 = pub_c0 + pouch_c0
    train_d0 = pub_d0 + _pouch_clusters_as_training(pouch_d0)
    train_c50 = pub_c50 + pouch_c50
    train_d50 = pub_d50 + _pouch_clusters_as_training(pouch_d50)
    train_c0, train_d0 = _stable_sort_by_temperature(train_c0, train_d0)
    train_c50, train_d50 = _stable_sort_by_temperature(train_c50, train_d50)
    _assert_cluster_pair(train_c0, train_d0, train_c50, train_d50, "combined outer train")

    # Held-out public source: use TEST-side semantics. The released public
    # TRAIN branches contain eligibility deletions (notably zero charge-rate
    # deletion, which removes all VTC6 rows). Applying those deletions to the
    # held-out test population would make LOCO undefined. We therefore keep
    # eligible test cells and apply the same source-specific condition
    # transformation + paper rounding, but no training-only low-rate deletion.
    test_c0, test_d0 = _build_public_test_clusters(heldout, 0)
    test_c50, test_d50 = _build_public_test_clusters(heldout, 50)
    _assert_cluster_pair(test_c0, test_d0, test_c50, test_d50, f"{heldout} outer test")

    return train_c0, train_d0, train_c50, train_d50, test_c0, test_d0, test_c50, test_d50


def _construct_28d(data0, data50):
    out = [np.array(x, copy=True) for x in data50]
    for i in range(len(out)):
        out[i][:, 14:28] = np.abs(data50[i][:, :14] - data0[i][:, :14])
    return out


def evaluate_generalized_outer_fold(
    heldout: str,
    params: dict,
):
    """Paper-identical final Oracle mechanics for a PUBLIC outer holdout."""
    (
        train_c0, train_d0, train_c50, train_d50,
        test_c0, test_d0, test_c50, test_d50,
    ) = make_outer_clusters_for_public_holdout(heldout)

    # Same choice as released case1_main.objective_linear_test(): coordinates from EFC50.
    coordinate_train = [np.array(x, copy=True) for x in train_c50]
    coordinate_test = [np.array(x, copy=True) for x in test_c50]
    data_train = _construct_28d(train_d0, train_d50)
    data_test = _construct_28d(test_d0, test_d50)

    # Released transductive scaling: train + held-out features, sample std ddof=1.
    all_feature_train = np.vstack(data_train)
    all_feature_test = np.vstack(data_test)
    all_feature = np.vstack((all_feature_train[:, :28], all_feature_test[:, :28]))
    mean_all = np.mean(all_feature, axis=0)
    std_all = np.std(all_feature, axis=0, ddof=1)

    if np.any(std_all == 0):
        raise ValueError(f"{heldout}: zero feature std at {np.where(std_all == 0)[0].tolist()}")

    for i in range(len(data_train)):
        data_train[i][:, :28] = (data_train[i][:, :28] - mean_all) / std_all
    for i in range(len(data_test)):
        data_test[i][:, :28] = (data_test[i][:, :28] - mean_all) / std_all

    # Exact paper >=7 training-cluster rule, after scaling.
    delete_idx = [i for i, x in enumerate(data_train) if x.shape[0] < 7]
    for i in sorted(delete_idx, reverse=True):
        del coordinate_train[i]
        del data_train[i]

    if len(coordinate_train) < 2:
        raise ValueError(f"{heldout}: only {len(coordinate_train)} training clusters survive min-7")

    # ------------------------------------------------------------------
    # Released train_test_linear_model(), without plotting/file side effects.
    # ------------------------------------------------------------------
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
            alpha=params["alpha_f_sbi"],
            random_state=0,
            l1_ratio=params["l1_ratio"],
        )
        f_sbi.fit(train_feature, train_efc)
        model_parameters_train.append(np.insert(f_sbi.coef_, 0, f_sbi.intercept_))

    f_ope_output = np.asarray(model_parameters_train)
    f_ope_input = np.asarray(coordinate_train)
    test_coordinate_input = np.asarray(coordinate_test)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_train = scaler_X.fit_transform(f_ope_input)
    X_test = scaler_X.transform(test_coordinate_input)
    y_train = scaler_y.fit_transform(f_ope_output)

    svr = SVR(
        kernel="rbf",
        C=params["C_f_ope"],
        epsilon=params["epsilon_f_ope"],
    )
    f_ope = MultiOutputRegressor(svr)
    f_ope.fit(X_train, y_train)
    model_parameters_test = scaler_y.inverse_transform(f_ope.predict(X_test))

    rows = []
    for j, cur_test_data in enumerate(data_test):
        cur_parameter = model_parameters_test[j]
        cur_test_sbi = cur_test_data[:, :28]
        y_true = cur_test_data[:, 28]
        group_id = cur_test_data[:, 29]
        cell_id = cur_test_data[:, 30]
        y_pred = np.abs(cur_test_sbi @ cur_parameter[1:] + cur_parameter[0])

        coord = coordinate_test[j]
        for k in range(len(y_true)):
            rows.append({
                "heldout": heldout,
                "cell_id": int(cell_id[k]),
                "test_condition_group": int(group_id[k]),
                "temperature": float(coord[0]),
                "charge_c_rate": float(coord[1]),
                "discharge_c_rate": float(coord[2]),
                "cycle_life": float(y_true[k]),
                "prediction": float(y_pred[k]),
            })

    pred = pd.DataFrame(rows)
    pred["ape"] = np.abs(pred["cycle_life"] - pred["prediction"]) / pred["cycle_life"]
    cell_mape = float(pred["ape"].mean())

    grp = pred.groupby("test_condition_group", as_index=False).agg(
        cycle_life=("cycle_life", "mean"),
        prediction=("prediction", "mean"),
        n_cells=("cell_id", "size"),
    )
    grp["ape"] = np.abs(grp["cycle_life"] - grp["prediction"]) / grp["cycle_life"]
    group_mape = float(grp["ape"].mean())

    diagnostics = {
        "n_test_cells": int(len(pred)),
        "n_test_condition_groups": int(len(grp)),
        "n_raw_training_clusters": int(len(train_c50)),
        "n_retained_training_clusters": int(len(data_train)),
    }
    return cell_mape, group_mape, pred, grp, diagnostics


def _params_match_published(params):
    return all(np.isclose(params[k], v) for k, v in PAPER_PUBLISHED_PARAMS.items())


def run_one(heldout: str, out_dir: Path, optimize: bool = True):
    heldout = heldout.upper()
    if heldout not in ALL_CHEMISTRIES:
        raise ValueError(f"Unknown heldout {heldout}; expected one of {ALL_CHEMISTRIES}")

    print("\n" + "=" * 88)
    print(f"HELD OUT CHEMISTRY: {heldout}")
    print("=" * 88)

    train_feat_0, train_label_0, train_feat_50, train_label_50 = make_outer_training_raw(heldout)
    print(f"Inner-CV training rows: {len(train_feat_0)}")

    if optimize:
        params, cv_mape, study = optimize_paper_hyperparameters(
            heldout, train_feat_0, train_label_0, train_feat_50, train_label_50
        )
    else:
        params = dict(PAPER_PUBLISHED_PARAMS)
        cv_mape = np.nan
        study = None

    print("Selected parameters:", params)
    if np.isfinite(cv_mape):
        print(f"Paper-style 5-fold CV MAPE: {100 * cv_mape:.4f}%")

    fold_dir = out_dir / heldout.lower()
    fold_dir.mkdir(parents=True, exist_ok=True)

    if study is not None:
        study.trials_dataframe().to_csv(fold_dir / "hyperparameter_trials.csv", index=False)

    if heldout == "POUCH":
        # CRITICAL: do not use generalized code here. Execute the released final
        # paper function unchanged so this fold is an exact reproduction control.
        if optimize and not _params_match_published(params):
            raise RuntimeError(
                "POUCH reproduction failed before final evaluation: the paper 5-fold "
                f"search selected {params}, expected {PAPER_PUBLISHED_PARAMS}. "
                "Check that you are running in the paper environment."
            )

        cell_mape, group_mape = paper_case1.objective_linear_test(
            params["alpha_f_sbi"],
            params["C_f_ope"],
            params["epsilon_f_ope"],
            params["l1_ratio"],
        )

        # Released final function writes observed/predicted cell arrays in the
        # current directory. Reconstruct the paper group and cell identifiers
        # from the released pouch preprocessing in the exact same iteration
        # order used by objective_linear_test(). This does not alter the paper
        # calculation; it only enriches the saved prediction table.
        p_pred = Path("cell_predicted_value_63.npy")
        p_true = Path("cell_observed_value_63.npy")
        if p_pred.exists() and p_true.exists():
            yp = np.load(p_pred)
            yt = np.load(p_true)

            _, _, _, pouch_test_groups, _, _ = paper_prep.generate_data_list_group_mape(0)
            pouch_group_id = np.concatenate([g[:, 29] for g in pouch_test_groups])
            pouch_cell_id = np.concatenate([g[:, 30] for g in pouch_test_groups])

            if not (len(yp) == len(yt) == len(pouch_group_id) == len(pouch_cell_id)):
                raise RuntimeError(
                    "POUCH prediction export alignment failed: "
                    f"pred={len(yp)}, true={len(yt)}, groups={len(pouch_group_id)}, "
                    f"cell_ids={len(pouch_cell_id)}"
                )
            if not np.allclose(yt, np.concatenate([g[:, 28] for g in pouch_test_groups])):
                raise RuntimeError(
                    "POUCH prediction export alignment failed: reconstructed true "
                    "lifetimes do not match the released objective output order."
                )

            pouch_pred = pd.DataFrame({
                "heldout": "POUCH",
                "cell_id": pouch_cell_id.astype(int),
                "paper_group_id": pouch_group_id.astype(int),
                "cycle_life": yt,
                "prediction": yp,
            })
            pouch_pred["absolute_error"] = np.abs(
                pouch_pred["cycle_life"] - pouch_pred["prediction"]
            )
            pouch_pred["ape"] = pouch_pred["absolute_error"] / pouch_pred["cycle_life"]
            pouch_pred["ape_percent"] = 100.0 * pouch_pred["ape"]
            pouch_pred["alpha_f_sbi"] = float(params["alpha_f_sbi"])
            pouch_pred["C_f_ope"] = float(params["C_f_ope"])
            pouch_pred["epsilon_f_ope"] = float(params["epsilon_f_ope"])
            pouch_pred["l1_ratio"] = float(params["l1_ratio"])
            pouch_pred.to_csv(fold_dir / "cell_predictions.csv", index=False)

        # Hard reproduction check. The tolerance only allows tiny numeric noise.
        if abs(cell_mape - POUCH_REFERENCE_CELL_MAPE) > POUCH_REFERENCE_TOL or abs(group_mape - POUCH_REFERENCE_GROUP_MAPE) > POUCH_REFERENCE_TOL:
            raise RuntimeError(
                "POUCH final result does not reproduce the released paper run: "
                f"got cell={100*cell_mape:.4f}%, group={100*group_mape:.4f}%; "
                f"expected about {100*POUCH_REFERENCE_CELL_MAPE:.3f}% and "
                f"{100*POUCH_REFERENCE_GROUP_MAPE:.3f}%."
            )

        diagnostics = {
            "n_test_cells": 123,
            "n_test_paper_groups": 37,
            "reproduction_control": True,
        }

    else:
        cell_mape, group_mape, pred, grp, diagnostics = evaluate_generalized_outer_fold(
            heldout, params
        )
        pred["absolute_error"] = np.abs(pred["cycle_life"] - pred["prediction"])
        pred["ape_percent"] = 100.0 * pred["ape"]
        pred["alpha_f_sbi"] = float(params["alpha_f_sbi"])
        pred["C_f_ope"] = float(params["C_f_ope"])
        pred["epsilon_f_ope"] = float(params["epsilon_f_ope"])
        pred["l1_ratio"] = float(params["l1_ratio"])
        pred.to_csv(fold_dir / "cell_predictions.csv", index=False)
        grp.to_csv(fold_dir / "condition_group_predictions.csv", index=False)
        diagnostics["reproduction_control"] = False

    summary = {
        "heldout": heldout,
        "alpha_f_sbi": float(params["alpha_f_sbi"]),
        "C_f_ope": float(params["C_f_ope"]),
        "epsilon_f_ope": float(params["epsilon_f_ope"]),
        "l1_ratio": float(params["l1_ratio"]),
        "cv_cell_mape": None if not np.isfinite(cv_mape) else float(cv_mape),
        "cell_mape": float(cell_mape),
        "group_mape": float(group_mape),
        "group_metric": "paper_37_groups" if heldout == "POUCH" else "operating_condition_clusters",
        **diagnostics,
    }

    with open(fold_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{heldout} cell MAPE:  {100 * cell_mape:.4f}%")
    print(f"{heldout} group MAPE: {100 * group_mape:.4f}% ({summary['group_metric']})")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--heldout",
        default="POUCH",
        choices=list(ALL_CHEMISTRIES) + ["ALL"],
        help="Outer held-out chemistry. Run POUCH first as the reproduction control.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("paper_oracle_loco_exact_results"),
    )
    parser.add_argument(
        "--fixed-paper-params",
        action="store_true",
        help="Skip the 192-trial inner search and use (0.8,1.4,0.2,0.8). Useful only for quick checks.",
    )
    parser.add_argument(
        "--allow-numpy-mismatch",
        action="store_true",
        help="Allow execution outside NumPy 1.23.5. Exact pouch reproduction is then not guaranteed.",
    )
    args = parser.parse_args()

    # Keep user-facing outputs relative to the directory from which the wrapper
    # was launched, even though the paper code itself must run from _SCRIPT_DIR.
    if not args.out_dir.is_absolute():
        args.out_dir = (_LAUNCH_CWD / args.out_dir).resolve()

    print("Python:", sys.version.replace("\n", " "))
    print("NumPy:", np.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("Optuna:", optuna.__version__)

    if np.__version__ != "1.23.5" and not args.allow_numpy_mismatch:
        raise RuntimeError(
            "Exact released MI tie-order behavior was established under NumPy 1.23.5. "
            f"Current NumPy is {np.__version__}. Run in the paper environment, or pass "
            "--allow-numpy-mismatch only for a non-reproduction diagnostic."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    heldouts = list(ALL_CHEMISTRIES) if args.heldout == "ALL" else [args.heldout]

    summaries = []
    for heldout in heldouts:
        summary = run_one(
            heldout,
            args.out_dir,
            optimize=not args.fixed_paper_params,
        )
        summaries.append(summary)
        pd.DataFrame(summaries).to_csv(args.out_dir / "loco_summary.csv", index=False)

    print("\n" + "=" * 88)
    print("FINAL SUMMARY")
    print("=" * 88)
    result = pd.DataFrame(summaries)
    cols = [
        "heldout", "cell_mape", "group_mape", "group_metric",
        "alpha_f_sbi", "C_f_ope", "epsilon_f_ope", "l1_ratio",
    ]
    print(result[cols].to_string(index=False))


if __name__ == "__main__":
    main()
