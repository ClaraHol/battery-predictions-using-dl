"""
Independent LOCO audit using the ORIGINAL PAPER data-preparation code.

Purpose
-------
This script answers a narrow implementation question:

    Does the released paper Oracle itself fail when one complete PUBLIC chemistry
    is held out, or is the catastrophic LOCO result specific to Oracle2?

It deliberately does NOT use Oracle2. Instead it:
  1. imports the released case1_data_preparation.py unchanged;
  2. removes one public chemistry from its training globals;
  3. inserts that chemistry into the released code's test-data globals;
  4. calls generate_data_list_group_mape() for EFC0 and EFC50;
  5. constructs the paper's 28 physics features [f50, abs(f50-f0)];
  6. applies the paper's <7-cells-per-training-cluster rule;
  7. trains the paper's ElasticNet base models and RBF-SVR meta-model;
  8. predicts the held-out public chemistry;
  9. saves detailed intermediates for comparison with Oracle2.

Two normalization modes are run by default:
  - train_only: valid zero-shot LOCO normalization; matches the intended Oracle2 LOCO audit.
  - paper:      released transductive normalization using train + held-out features.

The default hyperparameters are the fixed paper values previously used to validate
Oracle2 against the released open-loop implementation:
    alpha_f_sbi=0.8, C_f_ope=1.4, epsilon_f_ope=0.2, l1_ratio=0.8

This is intentionally a FIXED-hyperparameter implementation audit. Hyperparameter
search is a separate issue and should not be allowed to obscure whether the two
implementations make the same kind of LOCO prediction.

Expected companion file
-----------------------
Place the released data-preparation script next to this file, or edit
ORIGINAL_DATA_PREP below. The uploaded project copy was named:
    original_paper_case1_data_preparation.py

Data layout
-----------
The original paper arrays are expected under DATA_DIR:
    data_25r_efc0.npy, data_25r_efc50.npy, ...

The script uses the six public chemistries only:
    25R, HG2, M1A, MJ1, VTC5A, VTC6

Outputs
-------
OUTPUT_DIR/
  reference_loco_summary.csv
  reference_loco_cell_predictions.csv
  reference_training_clusters.csv
  reference_base_model_parameters.csv
  reference_test_model_parameters.csv
  reference_run_summary.json

Interpretation
--------------
If this released-code-based reference also fails catastrophically under LOCO,
then the Oracle2 LOCO failure is very unlikely to be caused by a gross Oracle2
implementation error. If this script performs well while Oracle2 fails on the
same paper-feature LOCO experiment, then Oracle2 should be audited at the first
intermediate quantity where the two pipelines diverge.
"""

from __future__ import annotations

import copy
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
    "paper_oracle_loco_reference"
)

# Search order is: this explicit path, same directory as this script, current cwd.
ORIGINAL_DATA_PREP = Path("original_paper_case1_data_preparation.py")

CHEMISTRIES = ("25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6")
HOLDOUTS = CHEMISTRIES

# Match the public-data lifetime exclusion used by the released data preparation.
# We also apply it to the held-out chemistry so train/test cell eligibility is symmetric.
MIN_LIFETIME_EFC = 70.0

# Run both to separate a genuine Oracle failure from the paper's transductive scaling.
NORMALIZATION_MODES = ("train_only", "paper")

# Fixed values used in the previous Oracle2-vs-paper open-loop validation.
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

# Names used by the released case1_data_preparation.py module.
GLOBAL_PREFIX = {
    "25R": "data_tongji",
    "HG2": "data_snl_b",
    "M1A": "data_snl_a",
    "MJ1": "data_elt",
    "VTC5A": "data_tum",
    "VTC6": "data_cmu",
}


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
        "Could not find the released case1 data-preparation script. Tried:\n  "
        + "\n  ".join(str(p) for p in candidates)
        + "\nEdit ORIGINAL_DATA_PREP at the top of this script."
    )


def load_paper_arrays() -> dict[str, dict[int, np.ndarray]]:
    arrays: dict[str, dict[int, np.ndarray]] = {}
    for chem, stem in FILE_STEMS.items():
        p0 = DATA_DIR / f"data_{stem}_efc0.npy"
        p50 = DATA_DIR / f"data_{stem}_efc50.npy"
        if not p0.exists() or not p50.exists():
            raise FileNotFoundError(f"Missing paper arrays for {chem}: {p0}, {p50}")
        a0 = np.load(p0)
        a50 = np.load(p50)
        if a0.ndim != 2 or a0.shape[1] < 75:
            raise ValueError(f"Unexpected EFC0 shape for {chem}: {a0.shape}")
        if a50.ndim != 2 or a50.shape[1] < 74:
            raise ValueError(f"Unexpected EFC50 shape for {chem}: {a50.shape}")
        if a0.shape[0] != a50.shape[0]:
            raise ValueError(f"EFC0/EFC50 row mismatch for {chem}: {a0.shape} vs {a50.shape}")
        arrays[chem] = {0: a0.copy(), 50: a50.copy()}
    return arrays


def import_released_data_prep(path: Path):
    """Import the released module while remapping /data/raw_feature/*.npy to DATA_DIR."""
    real_np_load = np.load

    def mapped_load(file, *args, **kwargs):
        p = Path(str(file))
        if str(p).startswith("/data/raw_feature/"):
            p = DATA_DIR / p.name
        return real_np_load(p, *args, **kwargs)

    np.load = mapped_load
    try:
        spec = importlib.util.spec_from_file_location("paper_case1_data_prep_audit", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not build import spec for {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        np.load = real_np_load
    return module


def snapshot_public_globals(module) -> dict[str, np.ndarray]:
    snapshot: dict[str, np.ndarray] = {}
    for prefix in GLOBAL_PREFIX.values():
        for efc in (0, 50):
            name = f"{prefix}_efc{efc}"
            snapshot[name] = np.asarray(getattr(module, name)).copy()
    snapshot["test_data_efc0"] = np.asarray(module.test_data_efc0).copy()
    snapshot["test_data_efc50"] = np.asarray(module.test_data_efc50).copy()
    return snapshot


def restore_globals(module, snapshot: dict[str, np.ndarray]) -> None:
    for name, value in snapshot.items():
        setattr(module, name, value.copy())


def preprocess_vtc5a_operation_columns(features: np.ndarray) -> np.ndarray:
    """Apply the released TUM/VTC5A special C-rate preprocessing before using it as test data."""
    x = features.copy()
    x[:, 56] = 5 * np.round((x[:, 56] + 1e-9) / 5)

    charge_cols = np.array([58, 60, 62, 64])
    discharge_cols = np.array([66, 68, 70, 72])

    charge_values = np.where(x[:, charge_cols] != 0, x[:, charge_cols], np.nan)
    discharge_values = np.where(x[:, discharge_cols] != 0, x[:, discharge_cols], np.nan)

    with np.errstate(all="ignore"):
        charge_c = 0.5 * np.round((np.nanmean(charge_values, axis=1) + 1e-9) / 0.5)
        discharge_c = 0.5 * np.round((np.nanmean(discharge_values, axis=1) + 1e-9) / 0.5)

    charge_c[charge_c == 0] = 0.5
    discharge_c[discharge_c == 0] = 0.5
    x[:, 58] = charge_c
    x[:, 72] = discharge_c
    return x


def operating_coordinates_for_group_ids(chem: str, features: np.ndarray) -> np.ndarray:
    """Coordinates used only to assign synthetic public-test group IDs for diagnostics."""
    x = features.copy()
    if chem == "VTC5A":
        x = preprocess_vtc5a_operation_columns(x)

    temp = 5 * np.round((x[:, 56] + 1e-9) / 5)
    temp[temp == -5] = 5
    temp[temp == 13.75] = 15
    temp[temp == 32.5] = 35
    charge = np.round(x[:, 58] * 2) / 2
    discharge = np.round(x[:, 72] * 2) / 2
    return np.column_stack((temp, charge, discharge))


def prepare_heldout_arrays(
    chem: str, arrays: dict[str, dict[int, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create released-code-compatible test EFC0/EFC50 arrays and return original row IDs."""
    a0 = arrays[chem][0].copy()
    a50 = arrays[chem][50].copy()

    original_row = np.arange(a0.shape[0], dtype=int)
    life = a0[:, 74]
    mask = np.isfinite(life) & (life >= MIN_LIFETIME_EFC)
    a0 = a0[mask]
    a50 = a50[mask]
    original_row = original_row[mask]

    # The released VTC5A training branch rewrites operating-condition columns.
    # Once VTC5A is moved to the generic test branch, perform that chemistry-specific
    # preprocessing explicitly so its condition coordinates stay faithful.
    f0 = a0[:, :74].copy()
    f50 = a50[:, :74].copy()
    if chem == "VTC5A":
        f0 = preprocess_vtc5a_operation_columns(f0)
        f50 = preprocess_vtc5a_operation_columns(f50)

    coords = operating_coordinates_for_group_ids(chem, f0)
    _, group_ids = np.unique(coords, axis=0, return_inverse=True)

    life = a0[:, 74].copy()
    # Released test labels need: lifetime, group_id, cell_index.
    test0 = np.column_stack((f0, life, group_ids.astype(float), original_row.astype(float)))
    test50 = f50
    return test0, test50, original_row


def empty_training_chemistry(module, chem: str) -> None:
    prefix = GLOBAL_PREFIX[chem]
    a0 = np.asarray(getattr(module, f"{prefix}_efc0"))
    a50 = np.asarray(getattr(module, f"{prefix}_efc50"))
    setattr(module, f"{prefix}_efc0", np.empty((0, a0.shape[1]), dtype=a0.dtype))
    setattr(module, f"{prefix}_efc50", np.empty((0, a50.shape[1]), dtype=a50.dtype))


def deep_copy_list(xs):
    return [np.asarray(x).copy() for x in xs]


def assert_matching_coordinates(c0, c50, label: str) -> None:
    if len(c0) != len(c50):
        raise RuntimeError(f"{label}: EFC0/EFC50 cluster-count mismatch {len(c0)} != {len(c50)}")
    for i, (a, b) in enumerate(zip(c0, c50)):
        if not np.allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-12):
            raise RuntimeError(f"{label}: EFC0/EFC50 coordinate mismatch at cluster {i}: {a} vs {b}")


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

    if len(train0) != len(train50) or len(test0) != len(test50):
        raise RuntimeError("EFC0/EFC50 data-list length mismatch")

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
    if np.any(~np.isfinite(std)) or np.any(std == 0):
        bad = np.where((~np.isfinite(std)) | (std == 0))[0]
        raise RuntimeError(f"Non-finite/zero feature std for columns {bad.tolist()}")

    for x in train:
        x[:, :28] = (x[:, :28] - mean) / std
    for x in test:
        x[:, :28] = (x[:, :28] - mean) / std
    return train, test, mean, std


def apply_min_cluster_rule(train_coords, train_data):
    kept_coords, kept_data = [], []
    audit_rows = []
    for i, (coord, data) in enumerate(zip(train_coords, train_data)):
        n = int(data.shape[0])
        keep = n >= MIN_TRAIN_CLUSTER_SIZE
        audit_rows.append(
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
    return kept_coords, kept_data, audit_rows


def fit_and_predict_reference(train_coords, train_data, test_coords, test_data):
    np.random.seed(RANDOM_SEED)

    base_parameters = []
    base_rows = []

    for i, (coord, data) in enumerate(zip(train_coords, train_data)):
        train_feature = data[:, :28].copy()
        train_efc = data[:, 28].copy()

        # Preserve the released feature-suppression rule exactly.
        k_value = (
            10
            if train_feature.shape[1] > 10
            else 5
            if train_feature.shape[1] > 6
            else 3
            if train_feature.shape[1] > 3
            else 1
        )
        selector = SelectKBest(score_func=mutual_info_regression, k=k_value)
        selector.fit(train_feature, train_efc)
        feat_ex = np.argsort(-selector.scores_)[train_feature.shape[0] - 1 :]
        train_feature[:, feat_ex] = 0

        model = linear_model.ElasticNet(
            alpha=ALPHA_F_SBI,
            random_state=0,
            l1_ratio=L1_RATIO,
        )
        model.fit(train_feature, train_efc)
        parameter = np.insert(model.coef_.copy(), 0, model.intercept_)
        base_parameters.append(parameter)

        row = {
            "base_cluster_index": i,
            "temperature": float(coord[0]),
            "charge_c": float(coord[1]),
            "discharge_c": float(coord[2]),
            "n_cells": int(data.shape[0]),
            "n_suppressed_features": int(len(feat_ex)),
            "suppressed_feature_indices": ";".join(map(str, feat_ex.tolist())),
        }
        for j, v in enumerate(parameter):
            row[f"param_{j:02d}"] = float(v)
        base_rows.append(row)

    f_ope_input = np.asarray(train_coords, dtype=float)
    f_ope_output = np.asarray(base_parameters, dtype=float)
    test_coordinate_input = np.asarray(test_coords, dtype=float)

    if len(f_ope_input) < 2:
        raise RuntimeError(
            f"Only {len(f_ope_input)} training clusters survived; SVR meta-model cannot be audited reliably"
        )

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_train = scaler_x.fit_transform(f_ope_input)
    x_test = scaler_x.transform(test_coordinate_input)
    y_train = scaler_y.fit_transform(f_ope_output)

    svr = SVR(kernel="rbf", C=C_F_OPE, epsilon=EPSILON_F_OPE)
    f_ope = MultiOutputRegressor(svr)
    f_ope.fit(x_train, y_train)
    predicted_parameters = scaler_y.inverse_transform(f_ope.predict(x_test))

    prediction_rows = []
    test_parameter_rows = []

    for j, (coord, data, params) in enumerate(zip(test_coords, test_data, predicted_parameters)):
        # The released code creates an ElasticNet object and assigns coef/intercept directly.
        # Prediction is simply intercept + X @ coef, followed by abs().
        coef = params[1:]
        intercept = params[0]
        pred = np.abs(intercept + data[:, :28] @ coef)

        prow = {
            "test_cluster_index": j,
            "temperature": float(coord[0]),
            "charge_c": float(coord[1]),
            "discharge_c": float(coord[2]),
            "n_cells": int(data.shape[0]),
        }
        for k, v in enumerate(params):
            prow[f"param_{k:02d}"] = float(v)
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
                    "cell_row": cell_id,
                    "true_efc": true,
                    "predicted_efc": p,
                    "ape": abs(p - true) / true,
                }
            )

    return prediction_rows, base_rows, test_parameter_rows


def summarize_predictions(rows):
    df = pd.DataFrame(rows)
    y = df["true_efc"].to_numpy(float)
    p = df["predicted_efc"].to_numpy(float)
    ape = np.abs(p - y) / y
    rho = spearmanr(y, p).statistic if len(y) >= 2 else np.nan
    return {
        "n_test_cells": int(len(df)),
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "spearman": float(rho) if np.isfinite(rho) else np.nan,
        "true_mean": float(np.mean(y)),
        "pred_mean": float(np.mean(p)),
        "true_geomean": float(np.exp(np.mean(np.log(y)))),
        "pred_geomean": float(np.exp(np.mean(np.log(np.maximum(p, 1e-12))))),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prep_path = find_original_data_prep()
    arrays = load_paper_arrays()

    print(f"Using released data preparation: {prep_path}")
    print(f"Using paper feature arrays:      {DATA_DIR}")
    print(f"Writing audit outputs:           {OUTPUT_DIR}")

    module = import_released_data_prep(prep_path)
    original_globals = snapshot_public_globals(module)

    all_summary = []
    all_predictions = []
    all_cluster_rows = []
    all_base_rows = []
    all_test_param_rows = []

    for holdout in HOLDOUTS:
        print(f"\n=== HOLDOUT {holdout} ===")
        restore_globals(module, original_globals)

        test0, test50, heldout_rows = prepare_heldout_arrays(holdout, arrays)
        empty_training_chemistry(module, holdout)
        module.test_data_efc0 = test0.copy()
        module.test_data_efc50 = test50.copy()

        train_coords_raw, train_raw, test_coords_raw, test_raw = build_28d_features(module)

        print(
            f"Held-out cells: {len(heldout_rows)} | raw train clusters: {len(train_coords_raw)} "
            f"| test clusters: {len(test_coords_raw)}"
        )

        for norm_mode in NORMALIZATION_MODES:
            train, test, mean, std = normalize_features(train_raw, test_raw, norm_mode)
            kept_coords, kept_train, cluster_audit = apply_min_cluster_rule(
                train_coords_raw, train
            )

            print(
                f"  {norm_mode}: {len(kept_coords)}/{len(train_coords_raw)} training clusters "
                f"survive n>={MIN_TRAIN_CLUSTER_SIZE}"
            )

            pred_rows, base_rows, test_param_rows = fit_and_predict_reference(
                kept_coords, kept_train, test_coords_raw, test
            )
            metrics = summarize_predictions(pred_rows)
            metrics.update(
                {
                    "holdout_chemistry": holdout,
                    "normalization": norm_mode,
                    "n_raw_train_clusters": len(train_coords_raw),
                    "n_retained_train_clusters": len(kept_coords),
                    "n_test_clusters": len(test_coords_raw),
                    "alpha_f_sbi": ALPHA_F_SBI,
                    "C_f_ope": C_F_OPE,
                    "epsilon_f_ope": EPSILON_F_OPE,
                    "l1_ratio": L1_RATIO,
                }
            )
            all_summary.append(metrics)

            for row in pred_rows:
                row.update({"holdout_chemistry": holdout, "normalization": norm_mode})
                all_predictions.append(row)

            for row in cluster_audit:
                row.update({"holdout_chemistry": holdout, "normalization": norm_mode})
                all_cluster_rows.append(row)

            for row in base_rows:
                row.update({"holdout_chemistry": holdout, "normalization": norm_mode})
                all_base_rows.append(row)

            for row in test_param_rows:
                row.update({"holdout_chemistry": holdout, "normalization": norm_mode})
                all_test_param_rows.append(row)

            print(
                f"    MAPE={metrics['mape']:.3f}, MdAPE={metrics['mdape']:.3f}, "
                f"Spearman={metrics['spearman']:.3f}"
            )

    summary_df = pd.DataFrame(all_summary)
    pred_df = pd.DataFrame(all_predictions)
    clusters_df = pd.DataFrame(all_cluster_rows)
    base_df = pd.DataFrame(all_base_rows)
    test_params_df = pd.DataFrame(all_test_param_rows)

    summary_path = OUTPUT_DIR / "reference_loco_summary.csv"
    pred_path = OUTPUT_DIR / "reference_loco_cell_predictions.csv"
    cluster_path = OUTPUT_DIR / "reference_training_clusters.csv"
    base_path = OUTPUT_DIR / "reference_base_model_parameters.csv"
    test_param_path = OUTPUT_DIR / "reference_test_model_parameters.csv"

    summary_df.to_csv(summary_path, index=False)
    pred_df.to_csv(pred_path, index=False)
    clusters_df.to_csv(cluster_path, index=False)
    base_df.to_csv(base_path, index=False)
    test_params_df.to_csv(test_param_path, index=False)

    macro = {}
    for mode in NORMALIZATION_MODES:
        d = summary_df[summary_df["normalization"] == mode]
        macro[mode] = {
            "macro_mape": float(d["mape"].mean()),
            "macro_mdape": float(d["mdape"].mean()),
            "macro_spearman": float(d["spearman"].mean()),
            "median_retained_train_clusters": float(d["n_retained_train_clusters"].median()),
        }

    run_summary = {
        "purpose": "released-code-based public-chemistry LOCO Oracle audit",
        "data_dir": str(DATA_DIR),
        "released_data_preparation": str(prep_path),
        "output_dir": str(OUTPUT_DIR),
        "chemistries": list(HOLDOUTS),
        "normalization_modes": list(NORMALIZATION_MODES),
        "min_lifetime_efc": MIN_LIFETIME_EFC,
        "min_train_cluster_size": MIN_TRAIN_CLUSTER_SIZE,
        "fixed_hyperparameters": {
            "alpha_f_sbi": ALPHA_F_SBI,
            "C_f_ope": C_F_OPE,
            "epsilon_f_ope": EPSILON_F_OPE,
            "l1_ratio": L1_RATIO,
        },
        "macro": macro,
    }
    with open(OUTPUT_DIR / "reference_run_summary.json", "w") as f:
        json.dump(run_summary, f, indent=2)

    print("\n=== MACRO SUMMARY ===")
    print(summary_df.groupby("normalization")[["mape", "mdape", "spearman", "n_retained_train_clusters"]].mean())
    print(f"\nSaved:\n  {summary_path}\n  {pred_path}\n  {cluster_path}\n  {base_path}\n  {test_param_path}")


if __name__ == "__main__":
    main()
