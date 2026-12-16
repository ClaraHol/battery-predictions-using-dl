#!/usr/bin/env python3
"""Benchmark the precomputed PCA-v1 inference representation for lifetime prediction.

This script is the PCA analogue of the MLP3/NSF3 inference-analysis Oracle
benchmark.  It consumes ``experimental_inference_pca14_all.csv`` produced by
``extract_features_pcav1.py`` and constructs, for each cell,

    physical = [PC(EFC0), abs(PC(EFC50) - PC(EFC0))]   # 28-D

The PCA basis has already been fitted globally by the inference script.  This
Oracle never refits PCA and never uses lifetime labels to define the PCA basis.

Validation schemes
------------------
within
    5-fold chemistry/population-stratified cell CV.
condition
    Grouped CV holding out coarse operating-condition bins.
loco
    Leave-one-population-out.  PA/PBC/PD are merged into POUCH.

Feature modes
-------------
physical
    28-D PCA representation only.
conditions
    Temperature, charge C-rate, discharge C-rate only.
combined
    PCA representation + operating conditions.
residual
    Ridge condition baseline + a model trained on PCA features to predict the
    remaining target residual.
interaction
    Ridge only: PCA + conditions + PCA*condition interaction terms.

Models
------
Ridge, ElasticNet, PLS, RBF kernel ridge, RBF SVR, and MLP.  A train-mean
DummyRegressor is also reported for the physical feature mode.

The output tables intentionally mirror the earlier MLP3/NSF3 benchmark so the
PCA results can be concatenated with ``model_comparison_summary.csv`` and the
population-metric tables for direct comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "models"
    / "inference_results"
    / "pca_v1"
    / "experimental_inference_pca14_all.csv"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "pca_oracle"

PCA_FEATURES = [f"pc{i:02d}_feature" for i in range(1, 15)]
CONDITION_FEATURES = ["temperature_C", "charge_c_rate", "discharge_c_rate"]
DEFAULT_MODELS = ["ridge", "elasticnet", "pls", "krr_rbf", "svr_rbf", "mlp"]
DEFAULT_SCHEMES = ["within", "condition", "loco"]
DEFAULT_FEATURE_MODES = ["physical", "conditions", "combined", "residual", "interaction"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=DEFAULT_MODELS)
    p.add_argument("--schemes", nargs="+", choices=DEFAULT_SCHEMES, default=DEFAULT_SCHEMES)
    p.add_argument(
        "--feature-modes",
        nargs="+",
        choices=DEFAULT_FEATURE_MODES,
        default=DEFAULT_FEATURE_MODES,
    )
    p.add_argument("--target", choices=["log10", "raw"], default="log10")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--random-state", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="Reduced grids for smoke tests.")
    p.add_argument(
        "--signed-change",
        action="store_true",
        help="Use PC(EFC50)-PC(EFC0) instead of absolute change.",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.n_jobs < 1:
        p.error("--n-jobs must be positive")
    return args


def population_label(s: pd.Series) -> pd.Series:
    return s.replace({"PA": "POUCH", "PBC": "POUCH", "PD": "POUCH"})


def bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def make_condition_key(df: pd.DataFrame) -> pd.Series:
    def rounded(value, step):
        if pd.isna(value):
            return "NA"
        return f"{round(float(value) / step) * step:.3f}"

    keys = []
    for _, row in df.iterrows():
        parts = [
            f"T{rounded(row['temperature_C'], 5.0)}",
            f"Ch{rounded(row['charge_c_rate'], 0.25)}",
            f"Dch{rounded(row['discharge_c_rate'], 0.25)}",
        ]
        if "soc_lower_pct" in df.columns:
            parts.append(f"Lo{rounded(row.get('soc_lower_pct', np.nan), 5.0)}")
        if "soc_upper_pct" in df.columns:
            parts.append(f"Hi{rounded(row.get('soc_upper_pct', np.nan), 5.0)}")
        keys.append("|".join(parts))
    return pd.Series(keys, index=df.index)


def load_pca_inference(path: Path, signed_change: bool) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PCA inference file not found: {path}")

    d = pd.read_csv(path)
    required = {
        "cell_id",
        "chemistry",
        "curve_type",
        "cycle_life_efc",
        "cycle_life_censored",
        *CONDITION_FEATURES,
        *PCA_FEATURES,
    }
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    d = d.copy()
    d["cell_id"] = d["cell_id"].astype(str)
    d["curve_type"] = d["curve_type"].astype(str).str.lower()

    e0 = d[d.curve_type.eq("efc0")].drop_duplicates("cell_id").set_index("cell_id")
    e50 = d[d.curve_type.eq("efc50")].drop_duplicates("cell_id").set_index("cell_id")
    ids = e0.index.intersection(e50.index)
    if len(ids) == 0:
        raise RuntimeError("No cells have both efc0 and efc50 PCA rows")
    e0 = e0.loc[ids]
    e50 = e50.loc[ids]

    pc0 = e0[PCA_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    pc50 = e50[PCA_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    delta = pc50 - pc0
    if not signed_change:
        delta = np.abs(delta)
    physical = np.column_stack([pc0, delta])

    conditions = e50[CONDITION_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    meta_cols = [
        "chemistry",
        "cycle_life_efc",
        "cycle_life_censored",
        *CONDITION_FEATURES,
    ]
    for col in [
        "soc_lower_pct",
        "soc_upper_pct",
        "source_family",
        "source_chemistry",
        "direction",
        "inference_version",
        "model_type",
        "model_file",
    ]:
        if col in e50.columns:
            meta_cols.append(col)

    meta = e50[meta_cols].copy()
    meta.insert(0, "cell_id", meta.index.astype(str))
    meta.reset_index(drop=True, inplace=True)
    meta["cycle_life_efc"] = pd.to_numeric(meta["cycle_life_efc"], errors="coerce")
    meta["cycle_life_censored"] = bool_series(meta["cycle_life_censored"])
    meta["population"] = population_label(meta["chemistry"].astype(str))
    meta["condition_group"] = make_condition_key(meta)

    finite = (
        np.isfinite(meta["cycle_life_efc"].to_numpy(float))
        & (meta["cycle_life_efc"].to_numpy(float) > 0)
        & (~meta["cycle_life_censored"].to_numpy(bool))
        & np.isfinite(physical).all(axis=1)
        & np.isfinite(conditions).all(axis=1)
    )
    meta = meta.loc[finite].reset_index(drop=True)
    physical = physical[finite]
    conditions = conditions[finite]

    if len(meta) < 20:
        raise RuntimeError(f"Only {len(meta)} valid uncensored PCA cells remain")
    return meta, physical, conditions


def outer_splits(meta: pd.DataFrame, scheme: str, seed: int):
    idx = np.arange(len(meta))
    if scheme == "within":
        labels = meta["population"].astype(str).to_numpy()
        counts = pd.Series(labels).value_counts()
        n_splits = min(5, int(counts.min()))
        if n_splits < 2:
            raise RuntimeError("Not enough cells per population for within-population CV")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(idx, labels)):
            yield fold, tr, te, f"fold_{fold}"
        return

    if scheme == "condition":
        groups = meta["condition_group"].astype(str).to_numpy()
        n_splits = min(5, len(np.unique(groups)))
        if n_splits < 2:
            raise RuntimeError("Not enough condition groups for grouped CV")
        cv = GroupKFold(n_splits=n_splits)
        for fold, (tr, te) in enumerate(cv.split(idx, groups=groups)):
            yield fold, tr, te, f"condition_fold_{fold}"
        return

    if scheme == "loco":
        pops = meta["population"].astype(str).to_numpy()
        for fold, pop in enumerate(sorted(np.unique(pops))):
            te = np.where(pops == pop)[0]
            tr = np.where(pops != pop)[0]
            yield fold, tr, te, pop
        return

    raise KeyError(scheme)


def inner_splits(meta_train: pd.DataFrame, scheme: str, seed: int):
    idx = np.arange(len(meta_train))
    if scheme == "within":
        labels = meta_train["population"].astype(str).to_numpy()
        counts = pd.Series(labels).value_counts()
        n_splits = max(2, min(4, int(counts.min())))
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(idx, labels))

    if scheme == "condition":
        groups = meta_train["condition_group"].astype(str).to_numpy()
        n_splits = min(4, len(np.unique(groups)))
        if n_splits < 2:
            return inner_splits(meta_train, "within", seed)
        return list(GroupKFold(n_splits).split(idx, groups=groups))

    if scheme == "loco":
        groups = meta_train["population"].astype(str).to_numpy()
        if len(np.unique(groups)) < 2:
            return inner_splits(meta_train, "within", seed)
        return list(LeaveOneGroupOut().split(idx, groups=groups))

    raise KeyError(scheme)


def transform_target(y: np.ndarray, mode: str) -> np.ndarray:
    return np.log10(y) if mode == "log10" else np.asarray(y, float)


def inverse_target(y: np.ndarray, mode: str) -> np.ndarray:
    y = np.asarray(y, float)
    if mode == "log10":
        return np.power(10.0, np.clip(y, -6.0, 12.0))
    return y


def param_grid(model: str, n_features: int, min_train: int, quick: bool) -> list[dict]:
    if model == "ridge":
        vals = [0.1, 1.0, 10.0] if quick else [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        return [{"alpha": a} for a in vals]
    if model == "elasticnet":
        alphas = [0.01, 0.1] if quick else [0.001, 0.01, 0.1, 1.0]
        ratios = [0.5, 0.9] if quick else [0.1, 0.5, 0.9]
        return [{"alpha": a, "l1_ratio": r} for a in alphas for r in ratios]
    if model == "pls":
        vals = [1, 2, 5] if quick else [1, 2, 3, 5, 8, 10, 15]
        max_components = max(1, min(n_features, min_train - 1))
        return [{"n_components": c} for c in vals if c <= max_components]
    if model == "krr_rbf":
        alphas = [0.1, 1.0] if quick else [0.01, 0.1, 1.0, 10.0]
        mults = [1.0] if quick else [0.1, 1.0, 10.0]
        return [
            {"alpha": a, "gamma": m / max(1, n_features)}
            for a in alphas
            for m in mults
        ]
    if model == "svr_rbf":
        cs = [1.0, 10.0] if quick else [0.1, 1.0, 10.0, 100.0]
        eps = [0.05, 0.1] if quick else [0.02, 0.05, 0.1, 0.2]
        gammas = ["scale"] if quick else ["scale", 0.1 / max(1, n_features), 1.0 / max(1, n_features)]
        return [{"C": c, "epsilon": e, "gamma": g} for c in cs for e in eps for g in gammas]
    if model == "mlp":
        hidden = [(32,)] if quick else [(16,), (32,), (64,), (32, 16)]
        alphas = [0.01] if quick else [1e-4, 1e-2]
        return [{"hidden_layer_sizes": h, "alpha": a} for h in hidden for a in alphas]
    raise KeyError(model)


def make_estimator(model: str, params: dict, seed: int):
    if model == "ridge":
        reg = Ridge(alpha=float(params["alpha"]))
    elif model == "elasticnet":
        reg = ElasticNet(
            alpha=float(params["alpha"]),
            l1_ratio=float(params["l1_ratio"]),
            max_iter=20000,
            random_state=seed,
        )
    elif model == "pls":
        reg = PLSRegression(n_components=int(params["n_components"]), scale=False, max_iter=1000)
    elif model == "krr_rbf":
        reg = KernelRidge(alpha=float(params["alpha"]), kernel="rbf", gamma=float(params["gamma"]))
    elif model == "svr_rbf":
        reg = SVR(
            kernel="rbf",
            C=float(params["C"]),
            epsilon=float(params["epsilon"]),
            gamma=params["gamma"],
        )
    elif model == "mlp":
        reg = MLPRegressor(
            hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
            alpha=float(params["alpha"]),
            solver="lbfgs",
            max_iter=3000,
            random_state=seed,
        )
    else:
        raise KeyError(model)
    return Pipeline([("scale", StandardScaler()), ("reg", reg)])


def as1d(x) -> np.ndarray:
    return np.asarray(x, float).reshape(-1)


def interaction_features(physical: np.ndarray, conditions: np.ndarray) -> np.ndarray:
    interactions = np.einsum("ij,ik->ijk", physical, conditions).reshape(len(physical), -1)
    return np.column_stack([physical, conditions, interactions])


def select_feature_matrix(
    feature_mode: str,
    physical: np.ndarray,
    conditions: np.ndarray,
) -> np.ndarray:
    if feature_mode == "physical":
        return physical
    if feature_mode == "conditions":
        return conditions
    if feature_mode == "combined":
        return np.column_stack([physical, conditions])
    if feature_mode == "interaction":
        return interaction_features(physical, conditions)
    if feature_mode == "residual":
        return physical
    raise KeyError(feature_mode)


def metrics(y_raw, pred_raw, y_t, pred_t) -> dict:
    y_raw = np.asarray(y_raw, float)
    pred_raw = np.asarray(pred_raw, float)
    y_t = np.asarray(y_t, float)
    pred_t = np.asarray(pred_t, float)
    mask = np.isfinite(y_raw) & np.isfinite(pred_raw) & (y_raw > 0)
    yr, pr, yt, pt = y_raw[mask], pred_raw[mask], y_t[mask], pred_t[mask]
    if len(yr) == 0:
        return {k: np.nan for k in ["n", "mape", "mae", "rmse", "r2", "log_rmse", "log_r2", "spearman"]}
    rho = spearmanr(yr, pr).statistic if len(yr) >= 3 and np.std(yr) > 0 and np.std(pr) > 0 else np.nan
    return {
        "n": int(len(yr)),
        "mape": float(np.mean(np.abs(pr - yr) / yr) * 100.0),
        "mae": float(mean_absolute_error(yr, pr)),
        "rmse": float(math.sqrt(mean_squared_error(yr, pr))),
        "r2": float(r2_score(yr, pr)) if len(yr) > 1 else np.nan,
        "log_rmse": float(math.sqrt(mean_squared_error(yt, pt))),
        "log_r2": float(r2_score(yt, pt)) if len(yr) > 1 else np.nan,
        "spearman": float(rho) if np.isfinite(rho) else np.nan,
    }


def ridge_condition_baseline(
    c_train: np.ndarray,
    y_train: np.ndarray,
    c_eval: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    est = Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=alpha))])
    est.fit(c_train, y_train)
    return as1d(est.predict(c_train)), as1d(est.predict(c_eval))


def score_candidate(
    model: str,
    params: dict,
    feature_mode: str,
    inner,
    physical: np.ndarray,
    conditions: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> float:
    vals = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in inner:
            try:
                if feature_mode == "residual":
                    base_tr, base_va = ridge_condition_baseline(
                        conditions[tr], y[tr], conditions[va], alpha=1.0
                    )
                    target_resid = y[tr] - base_tr
                    est = make_estimator(model, params, seed)
                    est.fit(physical[tr], target_resid)
                    pred = base_va + as1d(est.predict(physical[va]))
                else:
                    X = select_feature_matrix(feature_mode, physical, conditions)
                    est = make_estimator(model, params, seed)
                    est.fit(X[tr], y[tr])
                    pred = as1d(est.predict(X[va]))
                if not np.isfinite(pred).all():
                    return np.inf
                vals.append(mean_squared_error(y[va], pred))
            except Exception:
                return np.inf
    return float(np.mean(vals)) if vals else np.inf


def select_params(
    model: str,
    feature_mode: str,
    inner,
    physical: np.ndarray,
    conditions: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_jobs: int,
    quick: bool,
) -> tuple[dict, float]:
    min_train = min(len(tr) for tr, _ in inner)
    n_features = select_feature_matrix(feature_mode, physical, conditions).shape[1]
    grid = param_grid(model, n_features, min_train, quick)
    scores = Parallel(n_jobs=n_jobs)(
        delayed(score_candidate)(
            model, params, feature_mode, inner, physical, conditions, y, seed
        )
        for params in grid
    )
    best = int(np.argmin(scores))
    return grid[best], float(scores[best])


def fit_predict_outer(
    model: str,
    feature_mode: str,
    params: dict,
    p_train: np.ndarray,
    c_train: np.ndarray,
    y_train: np.ndarray,
    p_test: np.ndarray,
    c_test: np.ndarray,
    seed: int,
) -> np.ndarray:
    if feature_mode == "residual":
        base_train, base_test = ridge_condition_baseline(c_train, y_train, c_test, alpha=1.0)
        est = make_estimator(model, params, seed)
        est.fit(p_train, y_train - base_train)
        return base_test + as1d(est.predict(p_test))

    X_train = select_feature_matrix(feature_mode, p_train, c_train)
    X_test = select_feature_matrix(feature_mode, p_test, c_test)
    est = make_estimator(model, params, seed)
    est.fit(X_train, y_train)
    return as1d(est.predict(X_test))


def run_task(
    meta: pd.DataFrame,
    physical: np.ndarray,
    conditions: np.ndarray,
    scheme: str,
    model: str,
    feature_mode: str,
    target_mode: str,
    seed: int,
    n_jobs: int,
    quick: bool,
):
    y_raw = meta["cycle_life_efc"].to_numpy(float)
    y_all = transform_target(y_raw, target_mode)
    pred_rows, fold_rows, hp_rows = [], [], []

    for fold, tr, te, heldout in outer_splits(meta, scheme, seed):
        ytr = y_all[tr]

        if model == "dummy":
            dummy = DummyRegressor(strategy="mean")
            dummy.fit(physical[tr], ytr)
            pred_t = as1d(dummy.predict(physical[te]))
            params = {"strategy": "mean"}
            inner_mse = np.nan
        else:
            train_meta = meta.iloc[tr].reset_index(drop=True)
            inner = inner_splits(train_meta, scheme, seed + fold)
            params, inner_mse = select_params(
                model,
                feature_mode,
                inner,
                physical[tr],
                conditions[tr],
                ytr,
                seed + fold,
                n_jobs,
                quick,
            )
            pred_t = fit_predict_outer(
                model,
                feature_mode,
                params,
                physical[tr],
                conditions[tr],
                ytr,
                physical[te],
                conditions[te],
                seed + fold,
            )

        pred_raw = inverse_target(pred_t, target_mode)
        if target_mode == "raw":
            pred_raw = np.maximum(pred_raw, 1e-9)

        m = metrics(y_raw[te], pred_raw, y_all[te], pred_t)
        fold_rows.append(
            {
                "inference": "pca14",
                "scheme": scheme,
                "model": model,
                "feature_mode": feature_mode,
                "fold": fold,
                "heldout": heldout,
                "n_train": len(tr),
                "n_test": len(te),
                "inner_mse": inner_mse,
                **m,
            }
        )
        hp_rows.append(
            {
                "inference": "pca14",
                "scheme": scheme,
                "model": model,
                "feature_mode": feature_mode,
                "fold": fold,
                "heldout": heldout,
                "selected_params": json.dumps(params, sort_keys=True),
                "inner_mse": inner_mse,
            }
        )

        for j, gi in enumerate(te):
            row = meta.iloc[gi]
            pred_rows.append(
                {
                    "inference": "pca14",
                    "scheme": scheme,
                    "model": model,
                    "feature_mode": feature_mode,
                    "fold": fold,
                    "heldout": heldout,
                    "cell_id": row.cell_id,
                    "chemistry": row.chemistry,
                    "population": row.population,
                    "condition_group": row.condition_group,
                    "cycle_life_efc": y_raw[gi],
                    "prediction_efc": pred_raw[j],
                    "target_value": y_all[gi],
                    "prediction_target": pred_t[j],
                    "ape_pct": abs(pred_raw[j] - y_raw[gi]) / y_raw[gi] * 100.0,
                }
            )

    return pred_rows, fold_rows, hp_rows


def summarize(pred: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    keys = ["inference", "scheme", "model", "feature_mode"]
    rows = []
    for key, g in pred.groupby(keys, sort=True):
        m = metrics(
            g.cycle_life_efc.to_numpy(float),
            g.prediction_efc.to_numpy(float),
            g.target_value.to_numpy(float),
            g.prediction_target.to_numpy(float),
        )
        rows.append(dict(zip(keys, key), **{f"pooled_{k}": v for k, v in m.items()}))
    out = pd.DataFrame(rows)
    macro = (
        folds.groupby(keys)
        .agg(
            macro_fold_mape=("mape", "mean"),
            median_fold_mape=("mape", "median"),
            macro_fold_log_r2=("log_r2", "mean"),
            macro_fold_spearman=("spearman", "mean"),
        )
        .reset_index()
    )
    return out.merge(macro, on=keys, how="left")


def population_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["inference", "scheme", "model", "feature_mode", "population"]
    for key, g in pred.groupby(keys, sort=True):
        m = metrics(
            g.cycle_life_efc.to_numpy(float),
            g.prediction_efc.to_numpy(float),
            g.target_value.to_numpy(float),
            g.prediction_target.to_numpy(float),
        )
        rows.append(dict(zip(keys, key), **m))
    return pd.DataFrame(rows)


def valid_tasks(args: argparse.Namespace):
    tasks = []
    for scheme in args.schemes:
        tasks.append((scheme, "dummy", "physical"))
        for model in args.models:
            for mode in args.feature_modes:
                # Match the earlier benchmark: explicit interaction expansion is
                # tested only with Ridge to avoid a huge nonlinear feature search.
                if mode == "interaction" and model != "ridge":
                    continue
                tasks.append((scheme, model, mode))
    return tasks


def main() -> None:
    args = parse_args()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    meta, physical, conditions = load_pca_inference(args.input, args.signed_change)
    meta.to_csv(out / "analysis_cells.csv", index=False)
    (
        meta.groupby(["population", "chemistry"], dropna=False)
        .size()
        .rename("n_cells")
        .reset_index()
        .to_csv(out / "cohort_counts.csv", index=False)
    )

    print(f"Loaded {len(meta)} uncensored PCA cells from {args.input}")
    print("\nCells by population:\n" + meta.groupby("population").size().to_string())
    print(f"\nPhysical PCA representation: {physical.shape[1]} dimensions")
    print(f"Definition: [PC(EFC0), {'signed' if args.signed_change else 'abs'}(PC(EFC50)-PC(EFC0))]")

    all_pred: list[dict] = []
    all_fold: list[dict] = []
    all_hp: list[dict] = []
    completed: set[tuple[str, str, str]] = set()

    pred_path = out / "cell_predictions.csv"
    fold_path = out / "fold_metrics.csv"
    hp_path = out / "selected_hyperparameters.csv"

    if args.resume and fold_path.exists():
        old_fold = pd.read_csv(fold_path)
        old_pred = pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame()
        old_hp = pd.read_csv(hp_path) if hp_path.exists() else pd.DataFrame()
        all_fold = old_fold.to_dict("records")
        all_pred = old_pred.to_dict("records")
        all_hp = old_hp.to_dict("records")
        completed = set(
            map(
                tuple,
                old_fold[["scheme", "model", "feature_mode"]]
                .drop_duplicates()
                .to_numpy(),
            )
        )
        print(f"Resume: {len(completed)} completed tasks")

    tasks = valid_tasks(args)
    for i, (scheme, model, mode) in enumerate(tasks, 1):
        key = (scheme, model, mode)
        if key in completed:
            print(f"[{i}/{len(tasks)}] SKIP {scheme} {model} {mode}", flush=True)
            continue
        print(f"[{i}/{len(tasks)}] {scheme} {model} {mode}", flush=True)
        pred, folds, hp = run_task(
            meta,
            physical,
            conditions,
            scheme,
            model,
            mode,
            args.target,
            args.random_state,
            args.n_jobs,
            args.quick,
        )
        all_pred += pred
        all_fold += folds
        all_hp += hp
        pd.DataFrame(all_pred).to_csv(pred_path, index=False)
        pd.DataFrame(all_fold).to_csv(fold_path, index=False)
        pd.DataFrame(all_hp).to_csv(hp_path, index=False)

    pred_df = pd.DataFrame(all_pred)
    fold_df = pd.DataFrame(all_fold)
    summary = summarize(pred_df, fold_df)
    summary.to_csv(out / "model_comparison_summary.csv", index=False)
    population_metrics(pred_df).to_csv(out / "pca_population_metrics.csv", index=False)

    run_summary = {
        "input": str(args.input.expanduser().resolve()),
        "output_dir": str(out),
        "inference": "pca14",
        "n_cells": int(len(meta)),
        "cells_by_population": {str(k): int(v) for k, v in meta.groupby("population").size().items()},
        "state_features": PCA_FEATURES,
        "physical_definition": (
            "14 PC(EFC0) + abs(14 PC(EFC50)-14 PC(EFC0))"
            if not args.signed_change
            else "14 PC(EFC0) + signed(14 PC(EFC50)-14 PC(EFC0))"
        ),
        "pca_basis": "precomputed globally by extract_features_pcav1.py; Oracle does not refit PCA",
        "target": args.target,
        "schemes": args.schemes,
        "models": args.models,
        "feature_modes": args.feature_modes,
        "condition_features": CONDITION_FEATURES,
        "condition_grouping": "temperature nearest 5 C; charge/discharge nearest 0.25 C; SOC nearest 5% when available",
        "residual_definition": "Ridge(alpha=1) condition baseline + selected PCA residual model",
        "interaction_definition": "Ridge on [PCA28, conditions3, PCA28 x conditions3]",
        "random_state": int(args.random_state),
        "quick": bool(args.quick),
    }
    (out / "run_summary.json").write_text(json.dumps(run_summary, indent=2))

    best = (
        summary.sort_values("pooled_mape")
        .groupby(["scheme", "feature_mode"], as_index=False)
        .first()
    )
    print("\nBest model per scheme / feature mode:")
    print(
        best[
            [
                "scheme",
                "feature_mode",
                "model",
                "pooled_mape",
                "pooled_log_r2",
                "pooled_spearman",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
