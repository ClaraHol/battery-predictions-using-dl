"""
Compare standard 5-fold validation objectives for the released Oracle hyperparameter grid.

For exactly the hyperparameter configurations already evaluated in the paper-style
POUCH search, this script reconstructs the same released 5-fold validation pipeline
and obtains cell-level validation predictions. From the SAME predictions it computes:

  * MAPE = mean(|y - yhat| / y)
  * MAE  = mean(|y - yhat|)
  * RMSE = sqrt(mean((y - yhat)^2))

Each metric is computed per fold and then averaged across the five folds, matching
the released objective's fold-aggregation convention. Pooled-across-fold diagnostics
are also saved but are not used for the primary ranking.

The script reports the rank of the published/Table-S13 hyperparameters
(alpha=0.8, C=1.4, epsilon=0.2, l1_ratio=0.8) under all three metrics and whether
any metric selects them exactly.

Run from repository root, e.g.:

python3 -u -m project.src.oracle.oracle2.run_validation_metric_sweep \
  --trials-csv project/models/oracle2/paper_oracle_nested_hyperparams/heldout_pouch/hyperparameter_trials.csv \
  --output-dir /work3/s214728/battery-predictions/models/oracle2/validation_metric_sweep \
  --data-dir /work3/claho/battery_datasets/pouch_cells/raw_feature_data \
  --kfold-script project/src/oracle/oracle2/original_paper_data_preparation_k_fold.py \
  --case1-prep project/src/oracle/oracle2/original_paper_case1_data_preparation.py \
  --max-workers 12
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Prevent nested BLAS/OpenMP parallelism inside worker processes.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

PUBLISHED = {
    "alpha_f_sbi": 0.8,
    "C_f_ope": 1.4,
    "epsilon_f_ope": 0.2,
    "l1_ratio": 0.8,
}
MIN_TRAIN_CLUSTER_SIZE = 7
INNER_FOLD_SEED = 0

# Globals initialized before ProcessPoolExecutor is created. On Linux/LSF the
# workers inherit these efficiently via fork.
FOLDS = None
RNG_STATE_AFTER_FOLD_BUILD = None


def import_module_from_file(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def import_case1_prep(path: Path, data_dir: Path):
    """Import released prep while remapping its /data/raw_feature/*.npy paths."""
    real_np_load = np.load

    def mapped_load(file, *args, **kwargs):
        s = str(file)
        if s.startswith("/data/raw_feature/"):
            file = data_dir / Path(s).name
        return real_np_load(file, *args, **kwargs)

    np.load = mapped_load
    try:
        return import_module_from_file(path, "case1_data_preparation")
    finally:
        np.load = real_np_load


def copy_rng_state(state):
    return (state[0], state[1].copy(), state[2], state[3], state[4])


def build_folds(kfold_module, prep_module):
    """Build exact released POUCH hyperparameter-CV fold inputs once."""
    *_, feat0, label0 = prep_module.generate_data_list_group_mape(0)
    *_, feat50, label50 = prep_module.generate_data_list_group_mape(50)

    feat0 = np.asarray(feat0).copy()
    label0 = np.asarray(label0).copy()
    feat50 = np.asarray(feat50).copy()
    label50 = np.asarray(label50).copy()

    print("Optimization pool EFC0 :", feat0.shape, label0.shape, flush=True)
    print("Optimization pool EFC50:", feat50.shape, label50.shape, flush=True)

    ctr0, dtr0, cva0, dva0 = kfold_module.generate_data_list_k_fold(
        0, INNER_FOLD_SEED, feat0.copy(), label0.copy()
    )
    ctr50, dtr50, cva50, dva50 = kfold_module.generate_data_list_k_fold(
        50, INNER_FOLD_SEED, feat50.copy(), label50.copy()
    )

    if len(ctr0) != len(ctr50):
        raise RuntimeError("EFC0/EFC50 fold count mismatch")

    folds = []
    for i in range(len(ctr0)):
        train_coords = [np.asarray(x).copy() for x in ctr50[i]]
        val_coords = [np.asarray(x).copy() for x in cva50[i]]
        tr0 = [np.asarray(x).copy() for x in dtr0[i]]
        tr50 = [np.asarray(x).copy() for x in dtr50[i]]
        va0 = [np.asarray(x).copy() for x in dva0[i]]
        va50 = [np.asarray(x).copy() for x in dva50[i]]

        if len(tr0) != len(tr50) or len(va0) != len(va50):
            raise RuntimeError(f"EFC0/EFC50 cluster mismatch in fold {i}")

        train = [x.copy() for x in tr50]
        val = [x.copy() for x in va50]
        for j in range(len(train)):
            train[j][:, 14:28] = np.abs(tr50[j][:, :14] - tr0[j][:, :14])
        for j in range(len(val)):
            val[j][:, 14:28] = np.abs(va50[j][:, :14] - va0[j][:, :14])

        # Exact released transductive inner-CV normalization: training and
        # validation cells jointly define the normalization in each fold.
        all_train = np.vstack([x[:, :28] for x in train])
        all_val = np.vstack([x[:, :28] for x in val])
        scale = np.vstack((all_train, all_val))
        mean = np.mean(scale, axis=0)
        std = np.std(scale, axis=0, ddof=1)
        if np.any((~np.isfinite(std)) | (std == 0)):
            raise RuntimeError(f"Invalid feature standard deviation in fold {i}")

        for x in train:
            x[:, :28] = (x[:, :28] - mean) / std
        for x in val:
            x[:, :28] = (x[:, :28] - mean) / std

        # Exact released >=7 rule: filter INNER-TRAINING clusters only.
        keep = [j for j, x in enumerate(train) if x.shape[0] >= MIN_TRAIN_CLUSTER_SIZE]
        train_coords = [train_coords[j] for j in keep]
        train = [train[j] for j in keep]

        folds.append((train_coords, train, val_coords, val))

    # generate_data_list_k_fold(seed=0) resets NumPy's global RNG. The released
    # objective therefore enters mutual_info_regression from this deterministic
    # state on every trial. Capture it and restore it per configuration.
    rng_state = copy_rng_state(np.random.get_state())
    return folds, rng_state


def predict_validation(
    coordinate_train,
    data_train,
    coordinate_val,
    data_val,
    alpha,
    C,
    epsilon,
    l1_ratio,
):
    """Released train_validation equations, returning y and prediction arrays."""
    feat_num = 28
    model_parameters_train = []

    for train_data in data_train:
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

        # Preserve the unusual released indexing literally.
        feat_ex = np.argsort(-selector.scores_)[train_feature.shape[0] - 1 :]
        train_feature[:, feat_ex] = 0

        base = linear_model.ElasticNet(
            alpha=alpha,
            random_state=0,
            l1_ratio=l1_ratio,
        )
        base.fit(train_feature, train_efc)
        model_parameters_train.append(np.insert(base.coef_.copy(), 0, base.intercept_))

    f_ope_input = np.asarray(coordinate_train, dtype=float)
    f_ope_output = np.asarray(model_parameters_train, dtype=float)
    val_coordinate_input = np.asarray(coordinate_val, dtype=float)

    if len(f_ope_input) < 2 or len(val_coordinate_input) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_train = scaler_x.fit_transform(f_ope_input)
    x_val = scaler_x.transform(val_coordinate_input)
    y_train = scaler_y.fit_transform(f_ope_output)

    meta = MultiOutputRegressor(SVR(kernel="rbf", C=C, epsilon=epsilon))
    meta.fit(x_train, y_train)
    model_parameters_val = scaler_y.inverse_transform(meta.predict(x_val))

    true_values = []
    predicted_values = []
    for data, params in zip(data_val, model_parameters_val):
        pred = np.abs(params[0] + data[:, :feat_num] @ params[1:])
        true_values.extend(data[:, 28].tolist())
        predicted_values.extend(pred.tolist())

    return np.asarray(true_values, dtype=float), np.asarray(predicted_values, dtype=float)


def metric_values(y, p):
    err = p - y
    abs_err = np.abs(err)
    return {
        "mape": float(np.mean(abs_err / y)),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
    }


def evaluate_trial(task):
    """Evaluate one hyperparameter setting on all five released validation folds."""
    global FOLDS, RNG_STATE_AFTER_FOLD_BUILD
    if FOLDS is None or RNG_STATE_AFTER_FOLD_BUILD is None:
        raise RuntimeError("Worker fold state was not initialized")

    (
        row_index,
        trial,
        alpha,
        C,
        epsilon,
        l1_ratio,
        source_cv_mape,
    ) = task

    # Restore exactly the same RNG state for every trial, matching the state
    # after released fold generation. This matters because mutual_info_regression
    # has stochastic tie/noise handling when random_state is omitted.
    np.random.set_state(copy_rng_state(RNG_STATE_AFTER_FOLD_BUILD))

    fold_metrics = []
    all_y = []
    all_p = []
    for fold_idx, (trc, tr, vac, va) in enumerate(FOLDS):
        y, p = predict_validation(trc, tr, vac, va, alpha, C, epsilon, l1_ratio)
        if len(y) == 0:
            raise RuntimeError(f"No validation predictions for trial {trial}, fold {fold_idx}")
        m = metric_values(y, p)
        m["fold"] = fold_idx
        m["n"] = len(y)
        fold_metrics.append(m)
        all_y.append(y)
        all_p.append(p)

    y_all = np.concatenate(all_y)
    p_all = np.concatenate(all_p)
    pooled = metric_values(y_all, p_all)

    result = {
        "row_index": row_index,
        "trial": trial,
        "alpha_f_sbi": alpha,
        "C_f_ope": C,
        "epsilon_f_ope": epsilon,
        "l1_ratio": l1_ratio,
        "source_cv_mape": source_cv_mape,
        "cv_mape": float(np.mean([m["mape"] for m in fold_metrics])),
        "cv_mae": float(np.mean([m["mae"] for m in fold_metrics])),
        "cv_rmse": float(np.mean([m["rmse"] for m in fold_metrics])),
        "pooled_mape": pooled["mape"],
        "pooled_mae": pooled["mae"],
        "pooled_rmse": pooled["rmse"],
        "n_validation_predictions": int(len(y_all)),
    }
    for m in fold_metrics:
        f = int(m["fold"]) + 1
        result[f"fold{f}_n"] = int(m["n"])
        result[f"fold{f}_mape"] = m["mape"]
        result[f"fold{f}_mae"] = m["mae"]
        result[f"fold{f}_rmse"] = m["rmse"]
    return result


def published_mask(df: pd.DataFrame):
    mask = np.ones(len(df), dtype=bool)
    for key, value in PUBLISHED.items():
        mask &= np.isclose(df[key].to_numpy(float), value)
    return mask


def row_as_jsonable(row):
    out = {}
    for key, value in row.items():
        if isinstance(value, (np.integer,)):
            out[key] = int(value)
        elif isinstance(value, (np.floating,)):
            out[key] = None if not np.isfinite(value) else float(value)
        else:
            out[key] = value
    return out


def summarize(df: pd.DataFrame):
    summary_rows = []
    published_rows = df[published_mask(df)]
    if len(published_rows) != 1:
        raise RuntimeError(
            f"Expected exactly one published parameter row; found {len(published_rows)}"
        )
    published = published_rows.iloc[0]

    details = {
        "published_parameters": PUBLISHED,
        "n_configurations": int(len(df)),
        "mape_reproduction_max_abs_difference": float(
            np.max(np.abs(df["cv_mape"] - df["source_cv_mape"]))
        ),
        "metrics": {},
    }

    for metric in ("cv_mape", "cv_mae", "cv_rmse"):
        rank_col = metric + "_rank"
        df[rank_col] = df[metric].rank(method="min", ascending=True).astype(int)
        best = df.nsmallest(1, metric).iloc[0]
        pub_rank = int(df.loc[published.name, rank_col])
        pub_value = float(published[metric])
        exact = bool(pub_rank == 1)

        summary_rows.append(
            {
                "metric": metric.removeprefix("cv_").upper(),
                "best_trial": int(best["trial"]),
                "best_alpha_f_sbi": float(best["alpha_f_sbi"]),
                "best_C_f_ope": float(best["C_f_ope"]),
                "best_epsilon_f_ope": float(best["epsilon_f_ope"]),
                "best_l1_ratio": float(best["l1_ratio"]),
                "best_value": float(best[metric]),
                "published_value": pub_value,
                "published_rank": pub_rank,
                "n_configurations": int(len(df)),
                "published_is_optimum": exact,
                "relative_gap_to_best": float((pub_value - float(best[metric])) / float(best[metric])),
            }
        )

        details["metrics"][metric.removeprefix("cv_")] = {
            "best": row_as_jsonable(best),
            "published_value": pub_value,
            "published_rank": pub_rank,
            "published_is_optimum": exact,
        }

    return pd.DataFrame(summary_rows), details


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-csv", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--kfold-script", type=Path, required=True)
    p.add_argument("--case1-prep", type=Path, required=True)
    p.add_argument("--max-workers", type=int, default=12)
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional smoke-test limit after sorting by trial.",
    )
    return p.parse_args()


def main():
    global FOLDS, RNG_STATE_AFTER_FOLD_BUILD
    args = parse_args()

    for p, label in (
        (args.trials_csv, "trials CSV"),
        (args.kfold_script, "k-fold script"),
        (args.case1_prep, "case1 data preparation"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}: {p}")
    if not args.data_dir.is_dir():
        raise FileNotFoundError(f"Missing data directory: {args.data_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    trials = pd.read_csv(args.trials_csv)
    required = {
        "trial", "alpha_f_sbi", "C_f_ope", "epsilon_f_ope", "l1_ratio", "cv_mape"
    }
    missing = required - set(trials.columns)
    if missing:
        raise ValueError(f"Trials CSV missing columns: {sorted(missing)}")
    trials = trials.sort_values("trial").reset_index(drop=True)
    if args.limit is not None:
        trials = trials.head(args.limit).copy()

    kfold = import_module_from_file(args.kfold_script.resolve(), "data_preparation_k_fold")
    prep = import_case1_prep(args.case1_prep.resolve(), args.data_dir.resolve())
    FOLDS, RNG_STATE_AFTER_FOLD_BUILD = build_folds(kfold, prep)

    tasks = []
    for i, r in trials.iterrows():
        tasks.append(
            (
                int(i),
                int(r["trial"]),
                float(r["alpha_f_sbi"]),
                float(r["C_f_ope"]),
                float(r["epsilon_f_ope"]),
                float(r["l1_ratio"]),
                float(r["cv_mape"]),
            )
        )

    results = []
    workers = max(1, min(args.max_workers, len(tasks)))
    if workers == 1:
        for i, task in enumerate(tasks, start=1):
            results.append(evaluate_trial(task))
            print(f"Completed {i}/{len(tasks)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(evaluate_trial, task): task[1] for task in tasks}
            completed = 0
            for fut in as_completed(futures):
                trial = futures[fut]
                try:
                    results.append(fut.result())
                except Exception as exc:
                    raise RuntimeError(f"Trial {trial} failed") from exc
                completed += 1
                if completed % 10 == 0 or completed == len(tasks):
                    print(f"Completed {completed}/{len(tasks)}", flush=True)

    out = pd.DataFrame(results).sort_values("trial").reset_index(drop=True)

    # With --limit, the published point may not be present, so smoke tests only
    # write raw results. Full runs produce the ranking summaries.
    sweep_path = args.output_dir / "validation_metric_sweep.csv"
    out.to_csv(sweep_path, index=False)

    max_diff = float(np.max(np.abs(out["cv_mape"] - out["source_cv_mape"])))
    print(f"Max |recomputed MAPE - source MAPE| = {max_diff:.12g}", flush=True)

    if args.limit is None:
        summary_df, summary_json = summarize(out)
        # summarize() adds rank columns to out in place.
        out.to_csv(sweep_path, index=False)
        summary_df.to_csv(args.output_dir / "validation_metric_sweep_summary.csv", index=False)
        with open(args.output_dir / "validation_metric_sweep_summary.json", "w") as f:
            json.dump(summary_json, f, indent=2, allow_nan=False)

        # Convenient top-10 table for each metric.
        tops = []
        for metric in ("cv_mape", "cv_mae", "cv_rmse"):
            x = out.nsmallest(10, metric).copy()
            x.insert(0, "selection_metric", metric.removeprefix("cv_").upper())
            x.insert(1, "selection_rank", np.arange(1, len(x) + 1))
            tops.append(x)
        pd.concat(tops, ignore_index=True).to_csv(
            args.output_dir / "validation_metric_top10.csv", index=False
        )

        print("\n=== Metric selection summary ===", flush=True)
        print(summary_df.to_string(index=False), flush=True)
        selected = summary_df[summary_df["published_is_optimum"]]
        if len(selected):
            print(
                "\nRESULT: published hyperparameters are selected exactly by: "
                + ", ".join(selected["metric"].tolist()),
                flush=True,
            )
        else:
            print(
                "\nRESULT: none of MAPE, MAE, or RMSE selects the published hyperparameters exactly.",
                flush=True,
            )

    print(f"\nSaved outputs to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
