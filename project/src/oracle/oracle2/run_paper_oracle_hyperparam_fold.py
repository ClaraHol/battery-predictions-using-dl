"""
Nested hyperparameter audit for the ORIGINAL PAPER Oracle features.

Outer experiments
-----------------
POUCH:
    Final train = M1A + HG2 + VTC5A
    Final test  = test_data_*_37groups.npy
    Hyperparameter pool = ALL SIX public datasets.

    This reproduces the released paper hyperparameter-optimization population:
        25R + HG2 + M1A + MJ1 + VTC5A + VTC6
    and deliberately excludes the pouch test data from tuning.

M1A / HG2 / VTC5A:
    Final train = the other two core public datasets + test_data_37groups
    Final test  = the held-out public chemistry
    Hyperparameter pool = every available source population except the held-out
    chemistry, i.e. the five remaining public datasets + test_data_37groups.

Hyperparameter search
---------------------
The search mirrors original_paper_case1_main.py:
    * Optuna GridSampler(seed=0)
    * 5-fold random cell validation via the released data_preparation_k_fold.py
    * the released parameter ranges
    * 192 trials (matching the released code, even though the nominal product of
      the values produced by np.arange is larger)
    * train+validation feature normalization within each inner fold
    * minimum 7 cells per base-model operating-condition cluster

The outer held-out population is never used in hyperparameter optimization.

Dependency
----------
This script intentionally reuses run_paper_oracle_test_and_training_loco.py for
FINAL Oracle fitting/evaluation so that the only change from the previous audit
is hyperparameter selection. Keep these files in the same oracle2 directory:
    run_paper_oracle_test_and_training_loco.py
    original_paper_case1_data_preparation.py
    original_paper_data_preparation_k_fold.py   (or data_preparation_k_fold.py)
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# =============================================================================
# EDITABLE DEFAULTS
# =============================================================================

DATA_DIR = Path("/work3/claho/battery_datasets/pouch_cells/raw_feature_data")
DEFAULT_OUTPUT_DIR = Path(
    "/work3/s214728/battery-predictions/models/oracle2/"
    "paper_oracle_nested_hyperparams"
)

OUTER_HOLDOUTS = ("POUCH", "M1A", "HG2", "VTC5A")
ALL_PUBLIC = ("25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6")
CORE_PUBLIC = ("M1A", "HG2", "VTC5A")

DEFAULT_MAX_TRIALS = 192
INNER_FOLD_SEED = 0
MIN_TRAIN_CLUSTER_SIZE = 7

SEARCH_SPACE = {
    "alpha_f_sbi": np.arange(0.8, 1.2, 0.1).tolist(),
    "C_f_ope": np.arange(0.9, 1.5, 0.1).tolist(),
    "epsilon_f_ope": np.arange(0.1, 0.3, 0.1).tolist(),
    "l1_ratio": np.arange(0.4, 0.9, 0.1).tolist(),
}

# =============================================================================
# Local module loading
# =============================================================================


def find_neighbor(names: tuple[str, ...]) -> Path:
    roots = (Path(__file__).resolve().parent, Path.cwd())
    for root in roots:
        for name in names:
            p = root / name
            if p.exists():
                return p.resolve()
    raise FileNotFoundError(
        "Could not find any of: " + ", ".join(names) +
        " next to this script or in the current working directory."
    )


def import_file(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_audit_helper():
    path = find_neighbor(("run_paper_oracle_test_and_training_loco.py",))
    module = import_file(path, "paper_oracle_audit_helper_nested")
    module.DATA_DIR = DATA_DIR
    module.MIN_TRAIN_CLUSTER_SIZE = MIN_TRAIN_CLUSTER_SIZE
    return module, path


def load_kfold_module():
    path = find_neighbor(
        ("original_paper_data_preparation_k_fold.py", "data_preparation_k_fold.py")
    )
    return import_file(path, "paper_kfold_prep_nested"), path


# =============================================================================
# Hyperparameter optimization population
# =============================================================================


def pouch_rows_for_inner_cv(original_globals: dict[str, np.ndarray], efc: int):
    """Return pouch data in the same pre-clustering format as public train_feat."""
    if efc == 0:
        features = original_globals["test_data_efc0"][:, :74].copy()
    else:
        features = original_globals["test_data_efc50"].copy()

    # This is exactly the preprocessing performed on the paper test branch before
    # redundant columns are deleted / condition clusters are constructed.
    features[:, 56] = 5 * np.round((features[:, 56] + 1e-9) / 5)

    lifetime = original_globals["test_data_efc0"][:, 74].astype(float)
    labels_flagged = np.column_stack((lifetime, np.ones(len(lifetime), dtype=int)))
    return features, labels_flagged


def build_inner_pool(audit, data_module, original_globals, heldout: str, efc: int):
    """
    Build the rows consumed by the RELEASED generate_data_list_k_fold().

    POUCH reproduces the paper exactly: all six public datasets, no pouch rows.
    Reverse folds: every source except the held-out public chemistry, including
    pouch rows because they are available training data in that outer fold.
    """
    audit.restore_globals(data_module, original_globals)

    if heldout == "POUCH":
        # No public source is removed. The returned train_feat/train_label from
        # released case1 prep pools all six public datasets, exactly as the paper.
        *_, train_feat, train_label = data_module.generate_data_list_group_mape(efc)
        return np.asarray(train_feat).copy(), np.asarray(train_label).copy()

    # Remove ONLY the outer held-out public chemistry. 25R/MJ1/VTC6 remain in
    # the hyperparameter pool even though they are not used for final Oracle fit.
    audit.restrict_public_training(
        data_module, tuple(c for c in ALL_PUBLIC if c != heldout)
    )
    *_, public_feat, public_label = data_module.generate_data_list_group_mape(efc)

    pouch_feat, pouch_label = pouch_rows_for_inner_cv(original_globals, efc)
    return (
        np.vstack((np.asarray(public_feat), pouch_feat)),
        np.vstack((np.asarray(public_label), pouch_label)),
    )


# =============================================================================
# Released inner-CV objective
# =============================================================================


def deep_copy_nested(xs):
    return [np.asarray(x).copy() for x in xs]


def train_validation(
    coordinate_3d_list_train,
    data_list_train,
    coordinate_3d_list_test,
    data_list_test,
    alpha_f_sbi,
    C_f_ope,
    epsilon_f_ope,
    l1_ratio,
):
    """Released Oracle validation equations, without plotting/saving side effects."""
    feat_num = 28
    model_parameters_train = []

    for train_data in data_list_train:
        train_feature = train_data[:, :feat_num].copy()
        train_efc = train_data[:, 28].copy()

        k_value = (
            10 if train_feature.shape[1] > 10
            else 5 if train_feature.shape[1] > 6
            else 3 if train_feature.shape[1] > 3
            else 1
        )
        selector = SelectKBest(score_func=mutual_info_regression, k=k_value)
        selector.fit(train_feature, train_efc)
        feat_ex = np.argsort(-selector.scores_)[train_feature.shape[0] - 1 :]
        train_feature[:, feat_ex] = 0

        base = linear_model.ElasticNet(
            alpha=alpha_f_sbi, random_state=0, l1_ratio=l1_ratio
        )
        base.fit(train_feature, train_efc)
        model_parameters_train.append(
            np.insert(base.coef_.copy(), 0, base.intercept_)
        )

    f_ope_input = np.asarray(coordinate_3d_list_train, dtype=float)
    f_ope_output = np.asarray(model_parameters_train, dtype=float)
    test_coordinate_input = np.asarray(coordinate_3d_list_test, dtype=float)

    if len(f_ope_input) < 2 or len(test_coordinate_input) == 0:
        return np.inf

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_train = scaler_x.fit_transform(f_ope_input)
    x_test = scaler_x.transform(test_coordinate_input)
    y_train = scaler_y.fit_transform(f_ope_output)

    meta = MultiOutputRegressor(
        SVR(kernel="rbf", C=C_f_ope, epsilon=epsilon_f_ope)
    )
    meta.fit(x_train, y_train)
    model_parameters_test = scaler_y.inverse_transform(meta.predict(x_test))

    true_values = []
    predicted_values = []
    for data, params in zip(data_list_test, model_parameters_test):
        pred = np.abs(params[0] + data[:, :feat_num] @ params[1:])
        true_values.extend(data[:, 28].tolist())
        predicted_values.extend(pred.tolist())

    y = np.asarray(true_values, dtype=float)
    p = np.asarray(predicted_values, dtype=float)
    if len(y) == 0:
        return np.inf
    return float(np.mean(np.abs(y - p) / y))


def evaluate_inner_grid_point(
    kfold_module,
    train_feat_0,
    train_label_0,
    train_feat_50,
    train_label_50,
    params,
):
    """Faithful equivalent of original objective_linear_k_fold()."""
    # The released objective reconstructs folds on every trial. Do the same.
    (
        coord_train_0_folds,
        data_train_0_folds,
        coord_val_0_folds,
        data_val_0_folds,
    ) = kfold_module.generate_data_list_k_fold(
        0, INNER_FOLD_SEED, train_feat_0.copy(), train_label_0.copy()
    )
    (
        coord_train_50_folds,
        data_train_50_folds,
        coord_val_50_folds,
        data_val_50_folds,
    ) = kfold_module.generate_data_list_k_fold(
        50, INNER_FOLD_SEED, train_feat_50.copy(), train_label_50.copy()
    )

    fold_mapes = []
    for i in range(len(coord_train_0_folds)):
        train_coords = [np.asarray(c).copy() for c in coord_train_50_folds[i]]
        val_coords = [np.asarray(c).copy() for c in coord_val_50_folds[i]]
        tr0 = deep_copy_nested(data_train_0_folds[i])
        tr50 = deep_copy_nested(data_train_50_folds[i])
        va0 = deep_copy_nested(data_val_0_folds[i])
        va50 = deep_copy_nested(data_val_50_folds[i])

        if len(tr50) != len(tr0) or len(va50) != len(va0):
            return np.inf

        train = deep_copy_nested(tr50)
        val = deep_copy_nested(va50)
        for j in range(len(train)):
            train[j][:, 14:28] = np.abs(tr50[j][:, :14] - tr0[j][:, :14])
        for j in range(len(val)):
            val[j][:, 14:28] = np.abs(va50[j][:, :14] - va0[j][:, :14])

        # EXACT released CV normalization: train + validation together.
        all_train = np.vstack([x[:, :28] for x in train])
        all_val = np.vstack([x[:, :28] for x in val])
        scale = np.vstack((all_train, all_val))
        mean = np.mean(scale, axis=0)
        std = np.std(scale, axis=0, ddof=1)
        if np.any((~np.isfinite(std)) | (std == 0)):
            return np.inf
        for x in train:
            x[:, :28] = (x[:, :28] - mean) / std
        for x in val:
            x[:, :28] = (x[:, :28] - mean) / std

        # Released >=7 rule applies only to inner-training clusters.
        keep = [j for j, x in enumerate(train) if x.shape[0] >= MIN_TRAIN_CLUSTER_SIZE]
        train_coords = [train_coords[j] for j in keep]
        train = [train[j] for j in keep]

        mape = train_validation(
            train_coords,
            train,
            val_coords,
            val,
            params["alpha_f_sbi"],
            params["C_f_ope"],
            params["epsilon_f_ope"],
            params["l1_ratio"],
        )
        fold_mapes.append(mape)

    return float(np.mean(fold_mapes))


def optimize_hyperparameters(
    kfold_module,
    train_feat_0,
    train_label_0,
    train_feat_50,
    train_label_50,
    max_trials: int,
):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.GridSampler(SEARCH_SPACE, seed=0)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial):
        params = {
            "alpha_f_sbi": trial.suggest_float("alpha_f_sbi", 0.8, 1.2, step=0.1),
            "C_f_ope": trial.suggest_float("C_f_ope", 0.9, 1.5, step=0.1),
            "epsilon_f_ope": trial.suggest_float("epsilon_f_ope", 0.1, 0.3, step=0.1),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.4, 0.9, step=0.1),
        }
        mape = evaluate_inner_grid_point(
            kfold_module,
            train_feat_0,
            train_label_0,
            train_feat_50,
            train_label_50,
            params,
        )
        # Released code maximizes negative MAPE.
        return -mape

    study.optimize(objective, n_trials=max_trials)
    return study


# =============================================================================
# Final outer evaluation
# =============================================================================


def final_outer_evaluation(audit, data_module, original_globals, heldout, best):
    # Reuse the exact final fitting/evaluation logic from our already-validated
    # audit script, changing only the four hyperparameters.
    audit.ALPHA_F_SBI = float(best["alpha_f_sbi"])
    audit.C_F_OPE = float(best["C_f_ope"])
    audit.EPSILON_F_OPE = float(best["epsilon_f_ope"])
    audit.L1_RATIO = float(best["l1_ratio"])
    audit.NORMALIZATION_MODES = ("paper",)

    if heldout == "POUCH":
        (
            metrics,
            preds,
            groups,
            conds,
            clusters,
            base_params,
            test_params,
        ) = audit.run_original_test_experiment(
            data_module, original_globals, "paper"
        )
        metrics["heldout"] = "POUCH"
        metrics["outer_test"] = "test_data_37groups"
        return metrics, preds, groups, conds, clusters, base_params, test_params

    (
        metrics,
        preds,
        conds,
        clusters,
        base_params,
        test_params,
    ) = audit.run_training_loco_fold(
        data_module, original_globals, heldout, "paper"
    )
    metrics["outer_test"] = heldout
    return metrics, preds, [], conds, clusters, base_params, test_params


# =============================================================================
# Saving
# =============================================================================


def trials_dataframe(study, heldout):
    rows = []
    for t in study.trials:
        row = {
            "heldout": heldout,
            "trial": int(t.number),
            "state": str(t.state.name),
            "objective": float(t.value) if t.value is not None else np.nan,
            "cv_mape": float(-t.value) if t.value is not None else np.nan,
        }
        row.update(t.params)
        rows.append(row)
    return pd.DataFrame(rows)


def save_rows(path: Path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout", required=True, choices=OUTER_HOLDOUTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-trials", type=int, default=DEFAULT_MAX_TRIALS)
    args = parser.parse_args()

    heldout = args.heldout
    fold_dir = args.output_dir / f"heldout_{heldout.lower()}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    audit, audit_path = load_audit_helper()
    kfold_module, kfold_path = load_kfold_module()

    # Load the released case1 data-preparation module through the validated audit
    # helper so /data/raw_feature is remapped to DATA_DIR exactly as before.
    prep_path = audit.find_original_data_prep()
    data_module = audit.import_released_data_prep(prep_path)
    original_globals = audit.snapshot_globals(data_module)

    print(f"Outer holdout:       {heldout}")
    print(f"Data:                {DATA_DIR}")
    print(f"Case1 prep:          {prep_path}")
    print(f"K-fold prep:         {kfold_path}")
    print(f"Final audit helper:  {audit_path}")
    print(f"Trials:              {args.max_trials}")
    print(f"Output:              {fold_dir}")

    train_feat_0, train_label_0 = build_inner_pool(
        audit, data_module, original_globals, heldout, 0
    )
    train_feat_50, train_label_50 = build_inner_pool(
        audit, data_module, original_globals, heldout, 50
    )

    if train_feat_0.shape[0] != train_feat_50.shape[0]:
        raise RuntimeError(
            f"Inner EFC0/EFC50 row mismatch: {train_feat_0.shape} vs {train_feat_50.shape}"
        )

    print(
        f"Inner hyperparameter pool: {train_feat_0.shape[0]} cells, "
        f"{train_feat_0.shape[1]} raw feature columns"
    )

    start = time.time()
    study = optimize_hyperparameters(
        kfold_module,
        train_feat_0,
        train_label_0,
        train_feat_50,
        train_label_50,
        args.max_trials,
    )
    elapsed = time.time() - start

    best = {k: float(v) for k, v in study.best_trial.params.items()}
    best_cv_mape = float(-study.best_value)
    print(f"Best inner CV MAPE: {best_cv_mape:.6f}")
    print(f"Best parameters:    {best}")

    metrics, preds, groups, conds, clusters, base_params, test_params = (
        final_outer_evaluation(audit, data_module, original_globals, heldout, best)
    )
    metrics.update(
        {
            "outer_holdout": heldout,
            "inner_n_cells": int(train_feat_0.shape[0]),
            "inner_best_cv_mape": best_cv_mape,
            "n_hyperparameter_trials": int(len(study.trials)),
            "optimization_seconds": float(elapsed),
            **{f"best_{k}": v for k, v in best.items()},
        }
    )

    # Annotate detailed outputs.
    for rows in (preds, groups, conds, clusters, base_params, test_params):
        for row in rows:
            row["outer_holdout"] = heldout
            row.update({f"best_{k}": v for k, v in best.items()})

    trials_dataframe(study, heldout).to_csv(
        fold_dir / "hyperparameter_trials.csv", index=False
    )
    save_rows(fold_dir / "summary.csv", [metrics])
    save_rows(fold_dir / "cell_predictions.csv", preds)
    save_rows(fold_dir / "group_predictions.csv", groups)
    save_rows(fold_dir / "condition_cluster_predictions.csv", conds)
    save_rows(fold_dir / "training_clusters.csv", clusters)
    save_rows(fold_dir / "base_model_parameters.csv", base_params)
    save_rows(fold_dir / "test_model_parameters.csv", test_params)

    run_summary = {
        "outer_holdout": heldout,
        "data_dir": str(DATA_DIR),
        "output_dir": str(fold_dir),
        "hyperparameter_population_rule": (
            "POUCH: all six public datasets exactly as released paper; "
            "public holdout: all remaining public datasets plus test_data_37groups"
        ),
        "inner_n_cells": int(train_feat_0.shape[0]),
        "max_trials": int(args.max_trials),
        "actual_trials": int(len(study.trials)),
        "best_cv_mape": best_cv_mape,
        "best_hyperparameters": best,
        "outer_metrics": metrics,
    }
    with open(fold_dir / "run_summary.json", "w") as f:
        json.dump(run_summary, f, indent=2, allow_nan=True)

    if heldout == "POUCH":
        print(
            f"Outer POUCH: cell MAPE={metrics['cell_mape']:.6f}, "
            f"37-group MAPE={metrics['paper_group_mape']:.6f}"
        )
    else:
        print(
            f"Outer {heldout}: cell MAPE={metrics['cell_mape']:.6f}, "
            f"Spearman={metrics['cell_spearman']:.6f}"
        )


if __name__ == "__main__":
    main()
