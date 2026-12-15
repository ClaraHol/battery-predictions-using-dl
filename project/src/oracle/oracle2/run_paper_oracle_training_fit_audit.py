"""
Audit how well the released/published Oracle fits its OWN public training data.

Primary question
----------------
The published/Table-S13 hyperparameters give very strong performance on the
123-cell pouch test set, while the released public-data CV objective is very
poor. This script asks whether the same final Oracle can even predict the data
it was trained from.

Using the published hyperparameters
    alpha_f_sbi   = 0.8
    C_f_ope       = 1.4
    epsilon_f_ope = 0.2
    l1_ratio      = 0.8

it reports four conceptually different errors:

1. direct_base_train
   In-sample predictions for cells in retained (n>=7) operating-condition
   clusters using the ElasticNet base model fitted directly to that cluster.

2. oracle_resub_retained
   The full Oracle is trained normally: cluster ElasticNet parameters are
   learned, the RBF-SVR maps operating conditions -> model parameters, and the
   SVR is then queried at the retained TRAINING operating conditions. This
   measures how faithfully the meta-model reconstructs its own base models.

3. oracle_resub_all_eligible
   The same fitted Oracle is evaluated on ALL eligible final-training cells,
   including cells in condition clusters with <7 cells that were not used to
   fit a base model. This measures performance on the entire public population
   designated as final Oracle training data.

4. 5-fold CV diagnostics
   (a) CV on exactly the final training sources M1A+HG2+VTC5A.
   (b) CV on all six public datasets, matching the released hyperparameter
       validation population.

For reference, the same fitted final Oracle is also evaluated on the original
123-cell / 37-group pouch test set.

The script preserves the released feature construction, transductive
train+pouch normalization for the final-model fit, >=7 cluster rule, unusual
mutual-information feature suppression, ElasticNet equations, and RBF-SVR
meta-model.

Run from repository root, e.g.:

python3 -u -m project.src.oracle.oracle2.run_paper_oracle_training_fit_audit \
  --output-dir /work3/s214728/battery-predictions/models/oracle2/training_fit_audit \
  --data-dir /work3/claho/battery_datasets/pouch_cells/raw_feature_data \
  --oracle-helper project/src/oracle/oracle2/run_paper_oracle_test_and_training_loco.py \
  --case1-prep project/src/oracle/oracle2/original_paper_case1_data_preparation.py \
  --kfold-script project/src/oracle/oracle2/original_paper_data_preparation_k_fold.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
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

PUBLISHED = {
    "alpha_f_sbi": 0.8,
    "C_f_ope": 1.4,
    "epsilon_f_ope": 0.2,
    "l1_ratio": 0.8,
}
CORE = ("M1A", "HG2", "VTC5A")
ALL_PUBLIC = ("25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6")
MIN_CLUSTER_SIZE = 7
SEED = 0


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve(path: str | Path, description: str) -> Path:
    p = Path(path)
    candidates = [p]
    if not p.is_absolute():
        candidates += [Path.cwd() / p, Path(__file__).resolve().parent / p.name]
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(
        f"Could not find {description}. Tried:\n  " + "\n  ".join(str(x) for x in candidates)
    )


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    err = p - y
    abs_err = np.abs(err)
    rho = spearmanr(y, p).statistic if len(y) >= 2 else np.nan
    return {
        "n_cells": int(len(y)),
        "mape": float(np.mean(abs_err / y)),
        "mdape": float(np.median(abs_err / y)),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "spearman": float(rho) if np.isfinite(rho) else np.nan,
        "mean_true_efc": float(np.mean(y)),
        "mean_predicted_efc": float(np.mean(p)),
    }


def row_signature(row: np.ndarray) -> tuple:
    # Pre-normalization 28 physics features + lifetime. 10 decimals is enough to
    # survive ordinary copies while remaining far tighter than experimental noise.
    return tuple(np.round(np.asarray(row[:29], float), 10).tolist())


def build_chemistry_lookup(helper, prep, snapshot):
    """Map each prepared final-training row to its original chemistry."""
    lookup: dict[tuple, set[str]] = {}
    for chem in CORE:
        helper.restore_globals(prep, snapshot)
        helper.restrict_public_training(prep, (chem,))
        _, train, _, _ = helper.build_28d_features(prep)
        for cluster in train:
            for row in cluster:
                lookup.setdefault(row_signature(row), set()).add(chem)
    return lookup


def assign_chemistries(train_raw, lookup):
    labels = []
    n_missing = 0
    n_ambiguous = 0
    for cluster in train_raw:
        cur = []
        for row in cluster:
            candidates = lookup.get(row_signature(row), set())
            if len(candidates) == 1:
                cur.append(next(iter(candidates)))
            elif len(candidates) == 0:
                cur.append("UNKNOWN")
                n_missing += 1
            else:
                cur.append("AMBIGUOUS:" + "+".join(sorted(candidates)))
                n_ambiguous += 1
        labels.append(cur)
    return labels, n_missing, n_ambiguous


def fit_base_models(train_coords, train_data, reset_rng=True):
    """Exact released base-predictor equations + direct in-sample predictions."""
    if reset_rng:
        np.random.seed(SEED)
    params = []
    param_rows = []
    direct_predictions = []

    for i, (coord, data) in enumerate(zip(train_coords, train_data)):
        x = data[:, :28].copy()
        y = data[:, 28].copy()

        k_value = 10 if x.shape[1] > 10 else 5 if x.shape[1] > 6 else 3 if x.shape[1] > 3 else 1
        selector = SelectKBest(score_func=mutual_info_regression, k=k_value)
        selector.fit(x, y)
        feat_ex = np.argsort(-selector.scores_)[x.shape[0] - 1 :]
        x_fit = x.copy()
        x_fit[:, feat_ex] = 0

        model = linear_model.ElasticNet(
            alpha=PUBLISHED["alpha_f_sbi"],
            random_state=0,
            l1_ratio=PUBLISHED["l1_ratio"],
        )
        model.fit(x_fit, y)
        par = np.insert(model.coef_.copy(), 0, model.intercept_)
        params.append(par)

        # Suppressed coefficients are zero, so prediction on original x is equivalent.
        signed = par[0] + x @ par[1:]
        pred = np.abs(signed)
        direct_predictions.append(pred)

        r = {
            "retained_cluster_index": i,
            "temperature": float(coord[0]),
            "charge_c": float(coord[1]),
            "discharge_c": float(coord[2]),
            "n_cells": int(len(data)),
            "suppressed_feature_indices": ";".join(map(str, feat_ex.tolist())),
        }
        for j, v in enumerate(par):
            r[f"param_{j:02d}"] = float(v)
        param_rows.append(r)

    return np.asarray(params), direct_predictions, param_rows


def fit_meta(train_coords, base_params):
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_train = scaler_x.fit_transform(np.asarray(train_coords, float))
    y_train = scaler_y.fit_transform(np.asarray(base_params, float))
    meta = MultiOutputRegressor(
        SVR(
            kernel="rbf",
            C=PUBLISHED["C_f_ope"],
            epsilon=PUBLISHED["epsilon_f_ope"],
        )
    )
    meta.fit(x_train, y_train)
    return scaler_x, scaler_y, meta


def meta_parameters(coords, scaler_x, scaler_y, meta):
    return scaler_y.inverse_transform(meta.predict(scaler_x.transform(np.asarray(coords, float))))


def prediction_rows(
    mode: str,
    coords,
    data,
    predictions,
    chemistry_labels=None,
    cluster_index_name="cluster_index",
):
    rows = []
    for i, (coord, cluster, pred) in enumerate(zip(coords, data, predictions)):
        chems = chemistry_labels[i] if chemistry_labels is not None else [""] * len(cluster)
        for j in range(len(cluster)):
            y = float(cluster[j, 28])
            p = float(pred[j])
            rows.append(
                {
                    "evaluation": mode,
                    "cluster_index": i,
                    cluster_index_name: i,
                    "row_in_cluster": j,
                    "temperature": float(coord[0]),
                    "charge_c": float(coord[1]),
                    "discharge_c": float(coord[2]),
                    "chemistry": chems[j],
                    "true_efc": y,
                    "predicted_efc": p,
                    "ape": abs(p - y) / y,
                    "absolute_error": abs(p - y),
                    "squared_error": (p - y) ** 2,
                }
            )
    return rows


def aggregate_prediction_rows(rows: list[dict], group_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for keys, g in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        r = dict(zip(group_cols, keys))
        m = metrics(g["true_efc"].to_numpy(float), g["predicted_efc"].to_numpy(float))
        r.update(m)
        out.append(r)
    return pd.DataFrame(out)


def build_pouch_rows(test_coords, test_data, predicted_params):
    rows = []
    for i, (coord, data, par) in enumerate(zip(test_coords, test_data, predicted_params)):
        pred = np.abs(par[0] + data[:, :28] @ par[1:])
        for j in range(len(data)):
            y = float(data[j, 28])
            p = float(pred[j])
            rows.append(
                {
                    "test_cluster_index": i,
                    "row_in_cluster": j,
                    "temperature": float(coord[0]),
                    "charge_c": float(coord[1]),
                    "discharge_c": float(coord[2]),
                    "group_id": int(round(float(data[j, 29]))),
                    "cell_id": int(round(float(data[j, 30]))),
                    "true_efc": y,
                    "predicted_efc": p,
                    "ape": abs(p - y) / y,
                }
            )
    return rows


def aggregate_means(df: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    for value, g in df.groupby(key, sort=True):
        yt = float(g.true_efc.mean())
        yp = float(g.predicted_efc.mean())
        rows.append(
            {
                key: value,
                "n_cells": int(len(g)),
                "true_efc_mean": yt,
                "predicted_efc_mean": yp,
                "ape_of_means": abs(yp - yt) / yt,
            }
        )
    return pd.DataFrame(rows)


def copy_rng_state(state):
    return (state[0], state[1].copy(), state[2], state[3], state[4])


def build_cv_folds(kfold, feat0, label0, feat50, label50):
    ctr0, dtr0, cva0, dva0 = kfold.generate_data_list_k_fold(
        0, SEED, np.asarray(feat0).copy(), np.asarray(label0).copy()
    )
    ctr50, dtr50, cva50, dva50 = kfold.generate_data_list_k_fold(
        50, SEED, np.asarray(feat50).copy(), np.asarray(label50).copy()
    )
    folds = []
    for f in range(len(ctr0)):
        trc = [np.asarray(x).copy() for x in ctr50[f]]
        vac = [np.asarray(x).copy() for x in cva50[f]]
        tr0 = [np.asarray(x).copy() for x in dtr0[f]]
        tr50 = [np.asarray(x).copy() for x in dtr50[f]]
        va0 = [np.asarray(x).copy() for x in dva0[f]]
        va50 = [np.asarray(x).copy() for x in dva50[f]]

        train = [x.copy() for x in tr50]
        val = [x.copy() for x in va50]
        for i in range(len(train)):
            train[i][:, 14:28] = np.abs(tr50[i][:, :14] - tr0[i][:, :14])
        for i in range(len(val)):
            val[i][:, 14:28] = np.abs(va50[i][:, :14] - va0[i][:, :14])

        scale = np.vstack(
            (np.vstack([x[:, :28] for x in train]), np.vstack([x[:, :28] for x in val]))
        )
        mean = np.mean(scale, axis=0)
        std = np.std(scale, axis=0, ddof=1)
        if np.any((~np.isfinite(std)) | (std == 0)):
            raise RuntimeError(f"Invalid CV feature std in fold {f}")
        for x in train:
            x[:, :28] = (x[:, :28] - mean) / std
        for x in val:
            x[:, :28] = (x[:, :28] - mean) / std

        keep = [i for i, x in enumerate(train) if len(x) >= MIN_CLUSTER_SIZE]
        folds.append(([trc[i] for i in keep], [train[i] for i in keep], vac, val))

    return folds, copy_rng_state(np.random.get_state())


def cv_predict_fold(train_coords, train_data, val_coords, val_data):
    base_params, _, _ = fit_base_models(train_coords, train_data, reset_rng=False)
    sx, sy, meta = fit_meta(train_coords, base_params)
    pars = meta_parameters(val_coords, sx, sy, meta)
    ys, ps = [], []
    for data, par in zip(val_data, pars):
        p = np.abs(par[0] + data[:, :28] @ par[1:])
        ys.extend(data[:, 28].tolist())
        ps.extend(p.tolist())
    return np.asarray(ys, float), np.asarray(ps, float)


def evaluate_cv_population(name, folds, rng_state):
    fold_rows = []
    all_y, all_p = [], []
    # Match the released objective: one RNG stream proceeds through all five folds.
    np.random.set_state(copy_rng_state(rng_state))
    for f, (trc, tr, vac, va) in enumerate(folds, start=1):
        y, p = cv_predict_fold(trc, tr, vac, va)
        m = metrics(y, p)
        m.update({"cv_population": name, "fold": f, "n_retained_train_clusters": len(trc), "n_validation_clusters": len(vac)})
        fold_rows.append(m)
        all_y.append(y)
        all_p.append(p)
    pooled = metrics(np.concatenate(all_y), np.concatenate(all_p))
    summary = {
        "evaluation": f"cv_{name}",
        "n_cells": int(sum(r["n_cells"] for r in fold_rows)),
        "mape": float(np.mean([r["mape"] for r in fold_rows])),
        "mdape": pooled["mdape"],
        "mae": float(np.mean([r["mae"] for r in fold_rows])),
        "rmse": float(np.mean([r["rmse"] for r in fold_rows])),
        "spearman": pooled["spearman"],
        "mean_true_efc": pooled["mean_true_efc"],
        "mean_predicted_efc": pooled["mean_predicted_efc"],
        "pooled_mape": pooled["mape"],
        "pooled_mae": pooled["mae"],
        "pooled_rmse": pooled["rmse"],
    }
    return summary, fold_rows


def get_cv_pool(helper, prep, snapshot, active):
    helper.restore_globals(prep, snapshot)
    helper.restrict_public_training(prep, tuple(active))
    *_, feat0, label0 = prep.generate_data_list_group_mape(0)
    *_, feat50, label50 = prep.generate_data_list_group_mape(50)
    return np.asarray(feat0).copy(), np.asarray(label0).copy(), np.asarray(feat50).copy(), np.asarray(label50).copy()


def safe_json(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: safe_json(x) for k, x in v.items()}
    if isinstance(v, list):
        return [safe_json(x) for x in v]
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="project/models/oracle2/training_fit_audit")
    ap.add_argument("--data-dir", default="/work3/claho/battery_datasets/pouch_cells/raw_feature_data")
    ap.add_argument("--oracle-helper", default="project/src/oracle/oracle2/run_paper_oracle_test_and_training_loco.py")
    ap.add_argument("--case1-prep", default="project/src/oracle/oracle2/original_paper_case1_data_preparation.py")
    ap.add_argument("--kfold-script", default="project/src/oracle/oracle2/original_paper_data_preparation_k_fold.py")
    args = ap.parse_args()

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir).resolve()
    helper_path = resolve(args.oracle_helper, "Oracle audit helper")
    prep_path = resolve(args.case1_prep, "released case1 data preparation")
    kfold_path = resolve(args.kfold_script, "released k-fold data preparation")

    helper = import_module(helper_path, "training_fit_oracle_helper")
    helper.DATA_DIR = data_dir
    helper.ORIGINAL_DATA_PREP = prep_path
    prep = helper.import_released_data_prep(prep_path)
    snapshot = helper.snapshot_globals(prep)
    kfold = import_module(kfold_path, "training_fit_kfold")

    print("Data directory:       ", data_dir, flush=True)
    print("Oracle helper:        ", helper_path, flush=True)
    print("Case1 preparation:    ", prep_path, flush=True)
    print("K-fold preparation:   ", kfold_path, flush=True)
    print("Published parameters: ", PUBLISHED, flush=True)

    # ------------------------------------------------------------------
    # Final model data: M1A + HG2 + VTC5A -> original pouch test.
    # ------------------------------------------------------------------
    helper.restore_globals(prep, snapshot)
    helper.restrict_public_training(prep, CORE)
    train_coords, train_raw, pouch_coords, pouch_raw = helper.build_28d_features(prep)

    chemistry_lookup = build_chemistry_lookup(helper, prep, snapshot)
    chemistry_labels, n_missing, n_ambiguous = assign_chemistries(train_raw, chemistry_lookup)
    if n_missing or n_ambiguous:
        raise RuntimeError(f"Training chemistry mapping failed: missing={n_missing}, ambiguous={n_ambiguous}")

    # Restore final-model globals because chemistry lookup changed them.
    helper.restore_globals(prep, snapshot)
    helper.restrict_public_training(prep, CORE)
    train_coords, train_raw, pouch_coords, pouch_raw = helper.build_28d_features(prep)

    train, pouch, norm_mean, norm_std = helper.normalize_features(train_raw, pouch_raw, "paper")
    keep_idx = [i for i, x in enumerate(train) if len(x) >= MIN_CLUSTER_SIZE]
    kept_coords = [train_coords[i] for i in keep_idx]
    kept_train = [train[i] for i in keep_idx]
    kept_chems = [chemistry_labels[i] for i in keep_idx]

    print(f"Final training cells: {sum(len(x) for x in train)} across {len(train)} raw clusters", flush=True)
    print(f"Retained base cells:  {sum(len(x) for x in kept_train)} across {len(kept_train)} clusters", flush=True)
    print(f"Pouch test cells:     {sum(len(x) for x in pouch)} across {len(pouch_coords)} condition clusters", flush=True)

    base_params, direct_preds, base_param_rows = fit_base_models(kept_coords, kept_train)
    sx, sy, meta = fit_meta(kept_coords, base_params)

    # Direct base-model training fit on cells actually used by base models.
    direct_rows = prediction_rows(
        "direct_base_train", kept_coords, kept_train, direct_preds, kept_chems, "retained_cluster_index"
    )

    # Full Oracle reconstruction at retained training coordinates.
    retained_pars = meta_parameters(kept_coords, sx, sy, meta)
    retained_preds = [np.abs(par[0] + data[:, :28] @ par[1:]) for data, par in zip(kept_train, retained_pars)]
    retained_rows = prediction_rows(
        "oracle_resub_retained", kept_coords, kept_train, retained_preds, kept_chems, "retained_cluster_index"
    )

    # Full Oracle at ALL final-training coordinates, including <7 clusters.
    all_pars = meta_parameters(train_coords, sx, sy, meta)
    all_preds = [np.abs(par[0] + data[:, :28] @ par[1:]) for data, par in zip(train, all_pars)]
    all_rows = prediction_rows(
        "oracle_resub_all_eligible", train_coords, train, all_preds, chemistry_labels, "raw_cluster_index"
    )

    training_rows = direct_rows + retained_rows + all_rows
    train_pred_df = pd.DataFrame(training_rows)
    train_pred_df.to_csv(out / "training_cell_predictions.csv", index=False)

    train_summary = []
    for name, rows in [
        ("direct_base_train", direct_rows),
        ("oracle_resub_retained", retained_rows),
        ("oracle_resub_all_eligible", all_rows),
    ]:
        df = pd.DataFrame(rows)
        r = {"evaluation": name, **metrics(df.true_efc.to_numpy(float), df.predicted_efc.to_numpy(float))}
        train_summary.append(r)
    pd.DataFrame(train_summary).to_csv(out / "training_fit_summary.csv", index=False)

    chemistry_summary = aggregate_prediction_rows(training_rows, ["evaluation", "chemistry"])
    chemistry_summary.to_csv(out / "training_chemistry_summary.csv", index=False)
    cluster_summary = aggregate_prediction_rows(
        training_rows, ["evaluation", "cluster_index", "temperature", "charge_c", "discharge_c"]
    )
    cluster_summary.to_csv(out / "training_cluster_summary.csv", index=False)

    # Parameter reconstruction diagnostics.
    reconstructed_rows = []
    for i, (coord, original, reconstructed) in enumerate(zip(kept_coords, base_params, retained_pars)):
        r = {
            "retained_cluster_index": i,
            "temperature": float(coord[0]),
            "charge_c": float(coord[1]),
            "discharge_c": float(coord[2]),
            "parameter_rmse": float(np.sqrt(np.mean((reconstructed - original) ** 2))),
            "parameter_mae": float(np.mean(np.abs(reconstructed - original))),
        }
        for j, (a, b) in enumerate(zip(original, reconstructed)):
            r[f"base_param_{j:02d}"] = float(a)
            r[f"meta_param_{j:02d}"] = float(b)
        reconstructed_rows.append(r)
    pd.DataFrame(base_param_rows).to_csv(out / "base_model_parameters.csv", index=False)
    pd.DataFrame(reconstructed_rows).to_csv(out / "meta_parameter_reconstruction.csv", index=False)

    # ------------------------------------------------------------------
    # Pouch reference using the SAME final fitted Oracle.
    # ------------------------------------------------------------------
    pouch_pars = meta_parameters(pouch_coords, sx, sy, meta)
    pouch_rows = build_pouch_rows(pouch_coords, pouch, pouch_pars)
    pouch_df = pd.DataFrame(pouch_rows)
    pouch_df.to_csv(out / "pouch_cell_predictions.csv", index=False)
    pouch_metric = {"evaluation": "pouch_test", **metrics(pouch_df.true_efc.to_numpy(float), pouch_df.predicted_efc.to_numpy(float))}
    pouch_group = aggregate_means(pouch_df, "group_id")
    pouch_cond = aggregate_means(pouch_df, "test_cluster_index")
    pouch_group.to_csv(out / "pouch_group_predictions.csv", index=False)
    pouch_cond.to_csv(out / "pouch_condition_predictions.csv", index=False)
    pouch_metric["group_mape"] = float(pouch_group.ape_of_means.mean())
    pouch_metric["condition_cluster_mape"] = float(pouch_cond.ape_of_means.mean())

    # ------------------------------------------------------------------
    # CV controls: core-only and all-six-public populations.
    # ------------------------------------------------------------------
    cv_summaries = []
    cv_fold_rows = []
    for name, active in [("core_train_only", CORE), ("all_six_public", ALL_PUBLIC)]:
        feat0, label0, feat50, label50 = get_cv_pool(helper, prep, snapshot, active)
        print(f"CV population {name}: EFC0 {feat0.shape}, EFC50 {feat50.shape}", flush=True)
        folds, rng_state = build_cv_folds(kfold, feat0, label0, feat50, label50)
        summary, fold_rows = evaluate_cv_population(name, folds, rng_state)
        cv_summaries.append(summary)
        cv_fold_rows.extend(fold_rows)

    pd.DataFrame(cv_summaries).to_csv(out / "cv_summary.csv", index=False)
    pd.DataFrame(cv_fold_rows).to_csv(out / "cv_fold_metrics.csv", index=False)

    # Main comparison table.
    comparison = pd.DataFrame(train_summary + cv_summaries + [pouch_metric])
    comparison.to_csv(out / "comparison_summary.csv", index=False)

    run_summary = {
        "purpose": "Training-fit / potential data-mixing diagnostic for the released Oracle",
        "published_parameters": PUBLISHED,
        "normalization": "paper (final fit uses train+pouch features, no pouch labels)",
        "final_training_sources": list(CORE),
        "final_test": "test_data_37groups",
        "n_final_training_cells": int(sum(len(x) for x in train)),
        "n_raw_training_clusters": int(len(train)),
        "n_retained_training_cells": int(sum(len(x) for x in kept_train)),
        "n_retained_training_clusters": int(len(kept_train)),
        "n_pouch_cells": int(len(pouch_df)),
        "chemistry_mapping_missing": n_missing,
        "chemistry_mapping_ambiguous": n_ambiguous,
        "comparison": comparison.to_dict(orient="records"),
        "pouch_group_mape": pouch_metric["group_mape"],
        "pouch_condition_cluster_mape": pouch_metric["condition_cluster_mape"],
        "files": {
            "comparison_summary": "comparison_summary.csv",
            "training_fit_summary": "training_fit_summary.csv",
            "training_cell_predictions": "training_cell_predictions.csv",
            "training_chemistry_summary": "training_chemistry_summary.csv",
            "training_cluster_summary": "training_cluster_summary.csv",
            "cv_summary": "cv_summary.csv",
            "cv_fold_metrics": "cv_fold_metrics.csv",
            "pouch_cell_predictions": "pouch_cell_predictions.csv",
            "pouch_group_predictions": "pouch_group_predictions.csv",
            "pouch_condition_predictions": "pouch_condition_predictions.csv",
            "base_model_parameters": "base_model_parameters.csv",
            "meta_parameter_reconstruction": "meta_parameter_reconstruction.csv",
        },
    }
    with open(out / "run_summary.json", "w") as f:
        json.dump(safe_json(run_summary), f, indent=2, allow_nan=False)

    print("\n=== COMPARISON ===", flush=True)
    cols = ["evaluation", "n_cells", "mape", "mae", "rmse", "spearman"]
    print(comparison[cols].to_string(index=False), flush=True)
    print(f"\nPouch group MAPE: {pouch_metric['group_mape']:.6f}", flush=True)
    print(f"Outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
