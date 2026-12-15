"""
Oracle audit on the ORIGINAL PAPER feature arrays.

This script runs TWO related experiments with the released
`case1_data_preparation.py` logic and the released Oracle equations.

Experiment A -- original 37-group pouch test
---------------------------------------------
Train the Oracle on the three historical/core public datasets:
    M1A + HG2 + VTC5A
and evaluate on:
    test_data_efc0_37groups.npy / test_data_efc50_37groups.npy

The script reports both:
    * cell-level MAPE across the 123 pouch cells
    * group-level MAPE across the 37 paper test groups

Experiment B -- leave-one-training-chemistry-out
------------------------------------------------
Each of the three core public chemistries is held out once. The other two
public chemistries PLUS the 37-group pouch test data are used as Oracle
training data.

Folds:
    hold out M1A   -> train HG2 + VTC5A + test_data
    hold out HG2   -> train M1A + VTC5A + test_data
    hold out VTC5A -> train M1A + HG2 + test_data

For these public-chemistry holdouts the released arrays do not contain the
paper's 37 pouch-group labels, so the primary metric is cell-level MAPE.
A condition-cluster MAPE is also reported as a diagnostic; it must NOT be
confused with the paper's 37-group MAPE.

Implementation strategy
-----------------------
The large released data-preparation file is NOT rewritten. Instead this script
imports it and calls it with controlled globals:

* For Experiment A, only M1A/HG2/VTC5A are enabled as public training data,
  and the original `test_data_*_37groups.npy` arrays remain the test set.

* For Experiment B, the released test-side data preparation for the original
  pouch test data is re-used and then reinterpreted as an additional training
  source. The held-out public chemistry is inserted into the released
  `test_data_*` globals for evaluation.

This preserves the paper's source-specific feature filtering, operating-
condition grouping, <7-cells training-cluster rule, ElasticNet base models,
and RBF-SVR meta-model as closely as possible while allowing the requested
split.

By default only the paper's transductive normalization is run. Add
`"train_only"` to NORMALIZATION_MODES if you also want the strict zero-shot
normalization audit.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# =============================================================================
# EDITABLE CONSTANTS
# =============================================================================

DATA_DIR = Path("/work3/claho/battery_datasets/pouch_cells/raw_feature_data")
OUTPUT_DIR = Path(
    "/work3/s214728/battery-predictions/models/oracle2/"
    "paper_oracle_test_and_training_loco"
)

# Search order: explicit path, script directory, current working directory.
ORIGINAL_DATA_PREP = Path("original_paper_case1_data_preparation.py")

CORE_CHEMISTRIES = ("M1A", "HG2", "VTC5A")
LOO_CHEMISTRIES = CORE_CHEMISTRIES

# Public cells with lifetime <70 EFC are removed by the released training data
# preparation. Apply the same eligibility criterion when a public chemistry is
# held out, so the held-out population is the population that could otherwise
# have participated in Oracle training.
MIN_PUBLIC_LIFETIME_EFC = 70.0

# "paper" = released transductive standardization using train + test physics.
# Add "train_only" here for the strict zero-shot normalization comparison.
NORMALIZATION_MODES = ("paper",)

# Fixed values used in the prior released-code / Oracle2 validation.
ALPHA_F_SBI = 0.8
C_F_OPE = 1.4
EPSILON_F_OPE = 0.2
L1_RATIO = 0.8

MIN_TRAIN_CLUSTER_SIZE = 7
RANDOM_SEED = 0

# =============================================================================
# PAPER FILE/GLOBAL MAPPINGS
# =============================================================================

FILE_STEMS = {
    "25R": "25r",
    "HG2": "hg2",
    "M1A": "m1a",
    "MJ1": "mj1",
    "VTC5A": "vtc5a",
    "VTC6": "vtc6",
}

GLOBAL_PREFIX = {
    "25R": "data_tongji",
    "HG2": "data_snl_b",
    "M1A": "data_snl_a",
    "MJ1": "data_elt",
    "VTC5A": "data_tum",
    "VTC6": "data_cmu",
}

ALL_PUBLIC_CHEMISTRIES = tuple(FILE_STEMS)


# =============================================================================
# IO / released-module helpers
# =============================================================================


def find_original_data_prep() -> Path:
    candidates = [
        ORIGINAL_DATA_PREP,
        Path(__file__).resolve().parent / ORIGINAL_DATA_PREP.name,
        Path.cwd() / ORIGINAL_DATA_PREP.name,
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError(
        "Could not find original_paper_case1_data_preparation.py. Tried:\n  "
        + "\n  ".join(str(p) for p in candidates)
    )


def import_released_data_prep(path: Path):
    """Import released data-preparation code while remapping /data/raw_feature/."""
    real_np_load = np.load

    def mapped_load(file, *args, **kwargs):
        p = Path(str(file))
        if str(p).startswith("/data/raw_feature/"):
            p = DATA_DIR / p.name
        return real_np_load(p, *args, **kwargs)

    np.load = mapped_load
    try:
        spec = importlib.util.spec_from_file_location(
            "paper_case1_data_prep_combined_audit", path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not build import spec for {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        np.load = real_np_load

    return module


def snapshot_globals(module) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for prefix in GLOBAL_PREFIX.values():
        for efc in (0, 50):
            name = f"{prefix}_efc{efc}"
            out[name] = np.asarray(getattr(module, name)).copy()
    out["test_data_efc0"] = np.asarray(module.test_data_efc0).copy()
    out["test_data_efc50"] = np.asarray(module.test_data_efc50).copy()
    return out


def restore_globals(module, snapshot: dict[str, np.ndarray]) -> None:
    for name, value in snapshot.items():
        setattr(module, name, value.copy())


def empty_public_chemistry(module, chem: str) -> None:
    prefix = GLOBAL_PREFIX[chem]
    for efc in (0, 50):
        name = f"{prefix}_efc{efc}"
        arr = np.asarray(getattr(module, name))
        setattr(module, name, np.empty((0, arr.shape[1]), dtype=arr.dtype))


def restrict_public_training(module, active: tuple[str, ...]) -> None:
    active = set(active)
    for chem in ALL_PUBLIC_CHEMISTRIES:
        if chem not in active:
            empty_public_chemistry(module, chem)


# =============================================================================
# Construction of held-out public test arrays
# =============================================================================


def preprocess_vtc5a_operation_columns(features: np.ndarray) -> np.ndarray:
    """Mirror the released TUM/VTC5A operation-coordinate preprocessing."""
    x = features.copy()
    x[:, 56] = 5 * np.round((x[:, 56] + 1e-9) / 5)

    charge_cols = np.array([58, 60, 62, 64])
    discharge_cols = np.array([66, 68, 70, 72])
    charge_values = np.where(x[:, charge_cols] != 0, x[:, charge_cols], np.nan)
    discharge_values = np.where(x[:, discharge_cols] != 0, x[:, discharge_cols], np.nan)

    with np.errstate(all="ignore"):
        charge_c = 0.5 * np.round((np.nanmean(charge_values, axis=1) + 1e-9) / 0.5)
        discharge_c = 0.5 * np.round(
            (np.nanmean(discharge_values, axis=1) + 1e-9) / 0.5
        )

    charge_c[charge_c == 0] = 0.5
    discharge_c[discharge_c == 0] = 0.5
    x[:, 58] = charge_c
    x[:, 72] = discharge_c
    return x


def generic_test_coordinates(features: np.ndarray) -> np.ndarray:
    """Coordinates used by the released test-data branch after preprocessing."""
    x = features.copy()
    temp = 5 * np.round((x[:, 56] + 1e-9) / 5)
    temp[temp == -5] = 5
    temp[temp == 13.75] = 15
    temp[temp == 32.5] = 35
    charge = np.round(x[:, 58] * 2) / 2
    discharge = np.round(x[:, 72] * 2) / 2
    return np.column_stack((temp, charge, discharge))


def make_public_chemistry_test_arrays(
    snapshot: dict[str, np.ndarray], chem: str
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """
    Convert one public chemistry into the 37-group test-array schema expected by
    the released test-side data-preparation branch.

    Returns EFC0 test array, EFC50 test array, and cell_id -> original row.
    """
    prefix = GLOBAL_PREFIX[chem]
    a0 = snapshot[f"{prefix}_efc0"].copy()
    a50 = snapshot[f"{prefix}_efc50"].copy()

    life = a0[:, 74].astype(float)
    original_rows = np.arange(len(a0), dtype=int)
    mask = np.isfinite(life) & (life >= MIN_PUBLIC_LIFETIME_EFC)
    a0 = a0[mask]
    a50 = a50[mask]
    original_rows = original_rows[mask]

    f0 = a0[:, :74].copy()
    f50 = a50[:, :74].copy()

    # The released TUM source branch first collapses its multiple operation
    # columns to the representative charge/discharge C-rates. Do this before
    # routing VTC5A through the generic released test branch.
    if chem == "VTC5A":
        f0 = preprocess_vtc5a_operation_columns(f0)
        f50 = preprocess_vtc5a_operation_columns(f50)

    coords = generic_test_coordinates(f0)
    _, local_group = np.unique(coords, axis=0, return_inverse=True)
    group_id = local_group.astype(float) + 1.0
    cell_id = np.arange(1, len(f0) + 1, dtype=float)

    test0 = np.column_stack((f0, a0[:, 74], group_id, cell_id))
    test50 = f50
    lookup = {int(cid): int(row) for cid, row in zip(cell_id, original_rows)}
    return test0, test50, lookup


# =============================================================================
# Released feature construction
# =============================================================================


def deep_copy_list(xs):
    return [np.asarray(x).copy() for x in xs]


def assert_matching_coordinates(c0, c50, label: str) -> None:
    if len(c0) != len(c50):
        raise RuntimeError(
            f"{label}: EFC0/EFC50 cluster-count mismatch {len(c0)} != {len(c50)}"
        )
    for i, (a, b) in enumerate(zip(c0, c50)):
        if not np.allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-12):
            raise RuntimeError(
                f"{label}: EFC0/EFC50 coordinate mismatch at cluster {i}: {a} vs {b}"
            )


def build_28d_features(module):
    tr_c0, tr_d0, te_c0, te_d0, _, _ = module.generate_data_list_group_mape(0)
    tr_c50, tr_d50, te_c50, te_d50, _, _ = module.generate_data_list_group_mape(50)

    assert_matching_coordinates(tr_c0, tr_c50, "training")
    assert_matching_coordinates(te_c0, te_c50, "test")

    train_coords = [np.asarray(c).copy() for c in tr_c50]
    test_coords = [np.asarray(c).copy() for c in te_c50]
    train0 = deep_copy_list(tr_d0)
    train50 = deep_copy_list(tr_d50)
    test0 = deep_copy_list(te_d0)
    test50 = deep_copy_list(te_d50)

    train = deep_copy_list(train50)
    test = deep_copy_list(test50)

    for i in range(len(train)):
        if train0[i].shape[0] != train50[i].shape[0]:
            raise RuntimeError(f"Training row mismatch in cluster {i}")
        train[i][:, 14:28] = np.abs(train50[i][:, :14] - train0[i][:, :14])

    for i in range(len(test)):
        if test0[i].shape[0] != test50[i].shape[0]:
            raise RuntimeError(f"Test row mismatch in cluster {i}")
        test[i][:, 14:28] = np.abs(test50[i][:, :14] - test0[i][:, :14])

    return train_coords, train, test_coords, test


# =============================================================================
# Oracle
# =============================================================================


def normalize_features(train, test, mode: str):
    train = deep_copy_list(train)
    test = deep_copy_list(test)

    train_matrix = np.vstack([x[:, :28] for x in train])
    if mode == "paper":
        test_matrix = np.vstack([x[:, :28] for x in test])
        scale_matrix = np.vstack((train_matrix, test_matrix))
    elif mode == "train_only":
        scale_matrix = train_matrix
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")

    mean = np.mean(scale_matrix, axis=0)
    std = np.std(scale_matrix, axis=0, ddof=1)
    bad = np.where((~np.isfinite(std)) | (std == 0))[0]
    if len(bad):
        raise RuntimeError(f"Non-finite/zero feature std for columns {bad.tolist()}")

    for x in train:
        x[:, :28] = (x[:, :28] - mean) / std
    for x in test:
        x[:, :28] = (x[:, :28] - mean) / std
    return train, test, mean, std


def apply_min_cluster_rule(train_coords, train_data):
    kept_coords, kept_data, audit = [], [], []
    for i, (coord, data) in enumerate(zip(train_coords, train_data)):
        n = int(data.shape[0])
        keep = n >= MIN_TRAIN_CLUSTER_SIZE
        audit.append(
            {
                "raw_cluster_index": i,
                "temperature": float(coord[0]),
                "charge_c": float(coord[1]),
                "discharge_c": float(coord[2]),
                "n_cells": n,
                "retained": bool(keep),
            }
        )
        if keep:
            kept_coords.append(np.asarray(coord).copy())
            kept_data.append(np.asarray(data).copy())
    return kept_coords, kept_data, audit


def fit_and_predict_reference(train_coords, train_data, test_coords, test_data):
    np.random.seed(RANDOM_SEED)

    base_parameters = []
    base_rows = []
    for i, (coord, data) in enumerate(zip(train_coords, train_data)):
        x = data[:, :28].copy()
        y = data[:, 28].copy()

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
        params = np.insert(model.coef_.copy(), 0, model.intercept_)
        base_parameters.append(params)

        row = {
            "base_cluster_index": i,
            "temperature": float(coord[0]),
            "charge_c": float(coord[1]),
            "discharge_c": float(coord[2]),
            "n_cells": int(data.shape[0]),
            "suppressed_feature_indices": ";".join(map(str, feat_ex.tolist())),
        }
        for j, value in enumerate(params):
            row[f"param_{j:02d}"] = float(value)
        base_rows.append(row)

    f_ope_input = np.asarray(train_coords, dtype=float)
    f_ope_output = np.asarray(base_parameters, dtype=float)
    test_coordinate_input = np.asarray(test_coords, dtype=float)

    if len(f_ope_input) < 2:
        raise RuntimeError(
            f"Only {len(f_ope_input)} training clusters survived n>={MIN_TRAIN_CLUSTER_SIZE}"
        )

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_train = scaler_x.fit_transform(f_ope_input)
    x_test = scaler_x.transform(test_coordinate_input)
    y_train = scaler_y.fit_transform(f_ope_output)

    svr = SVR(kernel="rbf", C=C_F_OPE, epsilon=EPSILON_F_OPE)
    meta = MultiOutputRegressor(svr)
    meta.fit(x_train, y_train)
    predicted_parameters = scaler_y.inverse_transform(meta.predict(x_test))

    prediction_rows = []
    test_parameter_rows = []
    for j, (coord, data, params) in enumerate(
        zip(test_coords, test_data, predicted_parameters)
    ):
        pred = np.abs(params[0] + data[:, :28] @ params[1:])

        prow = {
            "test_cluster_index": j,
            "temperature": float(coord[0]),
            "charge_c": float(coord[1]),
            "discharge_c": float(coord[2]),
            "n_cells": int(data.shape[0]),
        }
        for k, value in enumerate(params):
            prow[f"param_{k:02d}"] = float(value)
        test_parameter_rows.append(prow)

        for k in range(data.shape[0]):
            true = float(data[k, 28])
            group_id = int(round(float(data[k, 29]))) if data.shape[1] > 29 else -1
            cell_id = int(round(float(data[k, 30]))) if data.shape[1] > 30 else -1
            p = float(pred[k])
            prediction_rows.append(
                {
                    "test_cluster_index": j,
                    "temperature": float(coord[0]),
                    "charge_c": float(coord[1]),
                    "discharge_c": float(coord[2]),
                    "group_id": group_id,
                    "cell_id": cell_id,
                    "true_efc": true,
                    "predicted_efc": p,
                    "ape": abs(p - true) / true,
                }
            )

    return prediction_rows, base_rows, test_parameter_rows


# =============================================================================
# Metrics
# =============================================================================


def summarize_cells(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    y = df["true_efc"].to_numpy(float)
    p = df["predicted_efc"].to_numpy(float)
    ape = np.abs(p - y) / y
    rho = spearmanr(y, p).statistic if len(y) >= 2 else np.nan
    return {
        "n_test_cells": int(len(df)),
        "cell_mape": float(np.mean(ape)),
        "cell_mdape": float(np.median(ape)),
        "cell_spearman": float(rho) if np.isfinite(rho) else np.nan,
    }


def aggregate_predictions(rows: list[dict], key: str, id_name: str) -> list[dict]:
    df = pd.DataFrame(rows)
    out = []
    for value, g in df.groupby(key, sort=True):
        true_mean = float(g["true_efc"].mean())
        pred_mean = float(g["predicted_efc"].mean())
        out.append(
            {
                id_name: int(value),
                "n_cells": int(len(g)),
                "true_efc_mean": true_mean,
                "predicted_efc_mean": pred_mean,
                "ape_of_means": abs(pred_mean - true_mean) / true_mean,
            }
        )
    return out


def mean_ape_of_aggregates(rows: list[dict]) -> float:
    if not rows:
        return np.nan
    return float(np.mean([r["ape_of_means"] for r in rows]))


# =============================================================================
# Experiments
# =============================================================================


def run_original_test_experiment(module, original_globals, normalization: str):
    """M1A + HG2 + VTC5A -> original 123-cell / 37-group test_data."""
    restore_globals(module, original_globals)
    restrict_public_training(module, CORE_CHEMISTRIES)

    train_coords, train_raw, test_coords, test_raw = build_28d_features(module)
    train, test, _, _ = normalize_features(train_raw, test_raw, normalization)
    kept_coords, kept_train, cluster_audit = apply_min_cluster_rule(train_coords, train)

    pred_rows, base_rows, test_param_rows = fit_and_predict_reference(
        kept_coords, kept_train, test_coords, test
    )

    for row in pred_rows:
        row.update(
            {
                "experiment": "paper_test_37groups",
                "heldout": "test_data_37groups",
                "normalization": normalization,
            }
        )

    group_rows = aggregate_predictions(pred_rows, "group_id", "group_id")
    for row in group_rows:
        row.update(
            {
                "experiment": "paper_test_37groups",
                "heldout": "test_data_37groups",
                "normalization": normalization,
            }
        )

    condition_rows = aggregate_predictions(
        pred_rows, "test_cluster_index", "test_cluster_index"
    )
    for row in condition_rows:
        row.update(
            {
                "experiment": "paper_test_37groups",
                "heldout": "test_data_37groups",
                "normalization": normalization,
            }
        )

    metrics = summarize_cells(pred_rows)
    metrics.update(
        {
            "experiment": "paper_test_37groups",
            "heldout": "test_data_37groups",
            "normalization": normalization,
            "n_paper_groups": len(group_rows),
            "paper_group_mape": mean_ape_of_aggregates(group_rows),
            "n_condition_clusters": len(condition_rows),
            "condition_cluster_mape": mean_ape_of_aggregates(condition_rows),
            "n_raw_train_clusters": len(train_coords),
            "n_retained_train_clusters": len(kept_coords),
            "n_test_condition_clusters": len(test_coords),
        }
    )

    for row in cluster_audit:
        row.update(
            {
                "experiment": "paper_test_37groups",
                "heldout": "test_data_37groups",
                "normalization": normalization,
            }
        )
    for row in base_rows:
        row.update(
            {
                "experiment": "paper_test_37groups",
                "heldout": "test_data_37groups",
                "normalization": normalization,
            }
        )
    for row in test_param_rows:
        row.update(
            {
                "experiment": "paper_test_37groups",
                "heldout": "test_data_37groups",
                "normalization": normalization,
            }
        )

    return metrics, pred_rows, group_rows, condition_rows, cluster_audit, base_rows, test_param_rows


def run_training_loco_fold(module, original_globals, heldout: str, normalization: str):
    """
    Hold out one core chemistry. Train on the other two core chemistries PLUS
    the original 37-group pouch test data.
    """
    remaining = tuple(c for c in CORE_CHEMISTRIES if c != heldout)

    # First pass: remaining public chemistries are normal training data and the
    # original pouch test_data is processed by the released test branch. We
    # reinterpret those pouch test-side clusters as an additional training source.
    restore_globals(module, original_globals)
    restrict_public_training(module, remaining)
    public_train_coords, public_train, pouch_coords, pouch_as_train = build_28d_features(module)

    # Second pass: route the held-out public chemistry through the released test
    # branch. Keep the remaining public globals active only so the released
    # function has a non-empty training side; that side is ignored here.
    held0, held50, cell_lookup = make_public_chemistry_test_arrays(
        original_globals, heldout
    )
    module.test_data_efc0 = held0.copy()
    module.test_data_efc50 = held50.copy()
    _, _, heldout_coords, heldout_test = build_28d_features(module)

    # Training sources are kept as separate condition clusters, just as the
    # released code keeps separate public sources as separate base-model clusters.
    combined_train_coords = [np.asarray(c).copy() for c in public_train_coords] + [
        np.asarray(c).copy() for c in pouch_coords
    ]
    combined_train = deep_copy_list(public_train) + deep_copy_list(pouch_as_train)

    train, test, _, _ = normalize_features(combined_train, heldout_test, normalization)
    kept_coords, kept_train, cluster_audit = apply_min_cluster_rule(
        combined_train_coords, train
    )

    pred_rows, base_rows, test_param_rows = fit_and_predict_reference(
        kept_coords, kept_train, heldout_coords, test
    )

    for row in pred_rows:
        cid = int(row["cell_id"])
        row.update(
            {
                "experiment": "training_chemistry_loco",
                "heldout": heldout,
                "normalization": normalization,
                "original_row": cell_lookup.get(cid, -1),
            }
        )

    condition_rows = aggregate_predictions(
        pred_rows, "test_cluster_index", "test_cluster_index"
    )
    for row in condition_rows:
        row.update(
            {
                "experiment": "training_chemistry_loco",
                "heldout": heldout,
                "normalization": normalization,
            }
        )

    metrics = summarize_cells(pred_rows)
    metrics.update(
        {
            "experiment": "training_chemistry_loco",
            "heldout": heldout,
            "normalization": normalization,
            "n_paper_groups": np.nan,
            "paper_group_mape": np.nan,
            "n_condition_clusters": len(condition_rows),
            "condition_cluster_mape": mean_ape_of_aggregates(condition_rows),
            "n_raw_train_clusters": len(combined_train_coords),
            "n_retained_train_clusters": len(kept_coords),
            "n_test_condition_clusters": len(heldout_coords),
            "train_sources": "+".join(remaining) + "+test_data_37groups",
        }
    )

    for row in cluster_audit:
        row.update(
            {
                "experiment": "training_chemistry_loco",
                "heldout": heldout,
                "normalization": normalization,
            }
        )
    for row in base_rows:
        row.update(
            {
                "experiment": "training_chemistry_loco",
                "heldout": heldout,
                "normalization": normalization,
            }
        )
    for row in test_param_rows:
        row.update(
            {
                "experiment": "training_chemistry_loco",
                "heldout": heldout,
                "normalization": normalization,
            }
        )

    return metrics, pred_rows, condition_rows, cluster_audit, base_rows, test_param_rows


# =============================================================================
# Main
# =============================================================================


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prep_path = find_original_data_prep()
    module = import_released_data_prep(prep_path)
    original_globals = snapshot_globals(module)

    print(f"Using released data preparation: {prep_path}")
    print(f"Using paper feature arrays:      {DATA_DIR}")
    print(f"Writing outputs:                 {OUTPUT_DIR}")
    print(f"Core chemistries:                {', '.join(CORE_CHEMISTRIES)}")
    print(f"Normalization modes:             {', '.join(NORMALIZATION_MODES)}")

    all_summary = []
    all_predictions = []
    all_group_predictions = []
    all_condition_predictions = []
    all_clusters = []
    all_base_params = []
    all_test_params = []

    for norm in NORMALIZATION_MODES:
        print(f"\n=== ORIGINAL 37-GROUP TEST | normalization={norm} ===")
        (
            metrics,
            preds,
            groups,
            conds,
            clusters,
            base_params,
            test_params,
        ) = run_original_test_experiment(module, original_globals, norm)

        all_summary.append(metrics)
        all_predictions.extend(preds)
        all_group_predictions.extend(groups)
        all_condition_predictions.extend(conds)
        all_clusters.extend(clusters)
        all_base_params.extend(base_params)
        all_test_params.extend(test_params)

        print(
            f"cells={metrics['n_test_cells']} | "
            f"cell MAPE={metrics['cell_mape']:.4f} | "
            f"37-group MAPE={metrics['paper_group_mape']:.4f} | "
            f"retained train clusters={metrics['n_retained_train_clusters']}"
        )

        for heldout in LOO_CHEMISTRIES:
            print(f"\n=== TRAINING-SOURCE LOO: hold out {heldout} | normalization={norm} ===")
            (
                metrics,
                preds,
                conds,
                clusters,
                base_params,
                test_params,
            ) = run_training_loco_fold(module, original_globals, heldout, norm)

            all_summary.append(metrics)
            all_predictions.extend(preds)
            all_condition_predictions.extend(conds)
            all_clusters.extend(clusters)
            all_base_params.extend(base_params)
            all_test_params.extend(test_params)

            print(
                f"train={metrics['train_sources']} | "
                f"cells={metrics['n_test_cells']} | "
                f"cell MAPE={metrics['cell_mape']:.4f} | "
                f"condition-cluster MAPE={metrics['condition_cluster_mape']:.4f} | "
                f"retained train clusters={metrics['n_retained_train_clusters']}"
            )

    summary_df = pd.DataFrame(all_summary)
    pred_df = pd.DataFrame(all_predictions)
    group_df = pd.DataFrame(all_group_predictions)
    condition_df = pd.DataFrame(all_condition_predictions)
    clusters_df = pd.DataFrame(all_clusters)
    base_df = pd.DataFrame(all_base_params)
    test_params_df = pd.DataFrame(all_test_params)

    summary_path = OUTPUT_DIR / "oracle_audit_summary.csv"
    pred_path = OUTPUT_DIR / "oracle_audit_cell_predictions.csv"
    group_path = OUTPUT_DIR / "paper_test_group_predictions.csv"
    condition_path = OUTPUT_DIR / "condition_cluster_predictions.csv"
    cluster_path = OUTPUT_DIR / "oracle_audit_training_clusters.csv"
    base_path = OUTPUT_DIR / "oracle_audit_base_model_parameters.csv"
    test_param_path = OUTPUT_DIR / "oracle_audit_test_model_parameters.csv"

    summary_df.to_csv(summary_path, index=False)
    pred_df.to_csv(pred_path, index=False)
    group_df.to_csv(group_path, index=False)
    condition_df.to_csv(condition_path, index=False)
    clusters_df.to_csv(cluster_path, index=False)
    base_df.to_csv(base_path, index=False)
    test_params_df.to_csv(test_param_path, index=False)

    run_summary = {
        "purpose": "paper 37-group test plus leave-one-core-training-chemistry-out Oracle audit",
        "data_dir": str(DATA_DIR),
        "released_data_preparation": str(prep_path),
        "output_dir": str(OUTPUT_DIR),
        "core_chemistries": list(CORE_CHEMISTRIES),
        "loo_chemistries": list(LOO_CHEMISTRIES),
        "paper_test_training_sources": list(CORE_CHEMISTRIES),
        "training_loco_design": {
            chem: [c for c in CORE_CHEMISTRIES if c != chem] + ["test_data_37groups"]
            for chem in LOO_CHEMISTRIES
        },
        "normalization_modes": list(NORMALIZATION_MODES),
        "min_public_lifetime_efc": MIN_PUBLIC_LIFETIME_EFC,
        "min_train_cluster_size": MIN_TRAIN_CLUSTER_SIZE,
        "fixed_hyperparameters": {
            "alpha_f_sbi": ALPHA_F_SBI,
            "C_f_ope": C_F_OPE,
            "epsilon_f_ope": EPSILON_F_OPE,
            "l1_ratio": L1_RATIO,
        },
        "metrics": summary_df.to_dict(orient="records"),
        "metric_note": (
            "paper_group_mape is defined only for the original 37-group pouch test. "
            "condition_cluster_mape for public-chemistry LOO folds averages within "
            "operating-condition clusters and is not the paper's pouch-group metric."
        ),
    }

    run_summary_path = OUTPUT_DIR / "oracle_audit_run_summary.json"
    with open(run_summary_path, "w") as f:
        json.dump(run_summary, f, indent=2, allow_nan=True)

    print("\n=== FINAL SUMMARY ===")
    show_cols = [
        "experiment",
        "heldout",
        "normalization",
        "n_test_cells",
        "cell_mape",
        "cell_mdape",
        "cell_spearman",
        "paper_group_mape",
        "condition_cluster_mape",
        "n_retained_train_clusters",
    ]
    print(summary_df[show_cols].to_string(index=False))

    print(
        "\nSaved:\n"
        f"  {summary_path}\n"
        f"  {pred_path}\n"
        f"  {group_path}\n"
        f"  {condition_path}\n"
        f"  {cluster_path}\n"
        f"  {base_path}\n"
        f"  {test_param_path}\n"
        f"  {run_summary_path}"
    )


if __name__ == "__main__":
    main()
