#!/usr/bin/env python3
"""Benchmark alternative lifetime Oracle models on the 28-D inference representation.

The script builds one cell-level vector per battery:
  [14 EFC50 inferred features, abs(14 EFC50 - 14 EFC0 features)]

It compares predictor families and feature structures under three validation settings:
  1) within: chemistry-stratified cell CV (all chemistries represented in train/test)
  2) condition: grouped CV holding out coarse operating-condition bins
  3) loco: leave-one-chemistry/population-out (PA/PBC/PD merged as POUCH)

Feature modes:
  - physical: 28-D inference vector only
  - conditions: temperature, charge C-rate, discharge C-rate only
  - combined: 28-D inference + 3 conditions
  - residual: condition Ridge baseline + physical-feature residual predictor
  - interaction: Ridge only; physical + conditions + physical*condition interactions

All learned models predict log10(cycle life) by default. Hyperparameters are selected
inside each outer training fold using validation splits aligned with the outer scheme.

Censored lifetime labels are excluded. By default, the two previously identified NSF
outliers are removed when --name contains "nsf"; use --keep-nsf-outliers to retain them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.base import clone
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


FEATURE_COLS = [
    "D_s_n [m2/s]_feature",
    "D_s_p [m2/s]_feature",
    "k_n [(A/m2)(mol/m3)^(-1.5)]_feature",
    "k_p [(A/m2)(mol/m3)^(-1.5)]_feature",
    "D_e_feature",
    "sigma_e [S/m]_feature",
    "R_f [ohm*m^2]_feature",
    "eps_s_n_feature",
    "eps_s_p_feature",
    "theta_h_n_feature",
    "theta_l_n_feature",
    "theta_h_p_feature",
    "theta_l_p_feature",
    "theta_off_feature",
]

NSF_OUTLIERS = {
    "SNL_18650_NMC_25C_0-100_0.5-0.5C_a",
    "PC-b2_080",
}

DEFAULT_MODELS = ["ridge", "elasticnet", "pls", "krr_rbf", "svr_rbf", "mlp"]
DEFAULT_MODES = ["physical", "conditions", "combined", "residual", "interaction"]
DEFAULT_SCHEMES = ["within", "condition", "loco"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="Inference CSV (MLP3 or NSF3).")
    p.add_argument("--name", required=True, help="Short output/model label, e.g. mlp3 or nsf3.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    p.add_argument("--feature-modes", nargs="+", default=DEFAULT_MODES,
                   choices=DEFAULT_MODES)
    p.add_argument("--schemes", nargs="+", default=DEFAULT_SCHEMES,
                   choices=DEFAULT_SCHEMES)
    p.add_argument("--target", choices=["log10", "raw"], default="log10")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="Parallel workers for hyperparameter candidates within a fold.")
    p.add_argument("--random-state", type=int, default=0)
    p.add_argument("--keep-nsf-outliers", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="Reduced grids for smoke tests; not intended for final results.")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Resume from completed task-level checkpoints in output-dir.")
    return p.parse_args()


def population_label(chem: pd.Series) -> pd.Series:
    return chem.replace({"PA": "POUCH", "PBC": "POUCH", "PD": "POUCH"})


def _fmt_bin(x: float, step: float) -> str:
    if not np.isfinite(x):
        return "NA"
    return f"{round(x / step) * step:.3f}"


def make_condition_key(df: pd.DataFrame) -> pd.Series:
    """Coarse condition groups for leave-condition-out validation.

    Binning avoids treating tiny metadata/instrument differences as distinct protocols.
    Temperature: nearest 5 C. Charge/discharge: nearest 0.25 C.
    SOC limits are included when available, nearest 5%.
    """
    keys = []
    for _, r in df.iterrows():
        parts = [
            f"T{_fmt_bin(float(r['temperature_C']), 5.0)}",
            f"Ch{_fmt_bin(float(r['charge_c_rate']), 0.25)}",
            f"Dch{_fmt_bin(float(r['discharge_c_rate']), 0.25)}",
        ]
        lo = r.get("soc_lower_pct", np.nan)
        hi = r.get("soc_upper_pct", np.nan)
        if pd.notna(lo) or pd.notna(hi):
            parts += [
                f"SOClo{_fmt_bin(float(lo) if pd.notna(lo) else np.nan, 5.0)}",
                f"SOChi{_fmt_bin(float(hi) if pd.notna(hi) else np.nan, 5.0)}",
            ]
        keys.append("|".join(parts))
    return pd.Series(keys, index=df.index, dtype="object")


def load_cell_table(path: str, name: str, keep_nsf_outliers: bool) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, List[str]]:
    df = pd.read_csv(path)
    missing = [c for c in ["cell_id", "chemistry", "curve_type", "cycle_life_efc",
                            "cycle_life_censored", "temperature_C", "charge_c_rate",
                            "discharge_c_rate", *FEATURE_COLS] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    efc0 = df[df["curve_type"].astype(str).str.lower() == "efc0"].copy().set_index("cell_id")
    efc50 = df[df["curve_type"].astype(str).str.lower() == "efc50"].copy().set_index("cell_id")
    common = efc50.index.intersection(efc0.index)
    efc0 = efc0.loc[common]
    efc50 = efc50.loc[common]

    # Labels/metadata are taken from the EFC50 row; they should be cell-level constants.
    meta_cols = [
        "chemistry", "cycle_life_efc", "cycle_life_censored", "temperature_C",
        "charge_c_rate", "discharge_c_rate",
    ]
    for optional in ["soc_lower_pct", "soc_upper_pct", "source_family", "source_dataset", "condition"]:
        if optional in efc50.columns:
            meta_cols.append(optional)
    meta = efc50[meta_cols].copy()
    meta.insert(0, "cell_id", meta.index.astype(str))
    meta.reset_index(drop=True, inplace=True)
    meta["population"] = population_label(meta["chemistry"].astype(str))
    meta["inference"] = name

    x0 = efc0[FEATURE_COLS].to_numpy(float)
    x50 = efc50[FEATURE_COLS].to_numpy(float)
    x_phys = np.column_stack([x50, np.abs(x50 - x0)])
    phys_names = [f"efc50::{c.replace('_feature','')}" for c in FEATURE_COLS] + [
        f"abs_delta::{c.replace('_feature','')}" for c in FEATURE_COLS
    ]

    x_cond = meta[["temperature_C", "charge_c_rate", "discharge_c_rate"]].to_numpy(float)

    finite = np.isfinite(x_phys).all(axis=1) & np.isfinite(x_cond).all(axis=1)
    finite &= np.isfinite(pd.to_numeric(meta["cycle_life_efc"], errors="coerce").to_numpy(float))
    finite &= pd.to_numeric(meta["cycle_life_efc"], errors="coerce").to_numpy(float) > 0
    cens = meta["cycle_life_censored"].fillna(True).astype(bool).to_numpy()
    finite &= ~cens

    # Maintain the prior NSF sensitivity-clean convention unless explicitly disabled.
    if ("nsf" in name.lower()) and not keep_nsf_outliers:
        finite &= ~meta["cell_id"].isin(NSF_OUTLIERS).to_numpy()

    meta = meta.loc[finite].reset_index(drop=True)
    x_phys = x_phys[finite]
    x_cond = x_cond[finite]
    meta["condition_group"] = make_condition_key(meta)

    return meta, x_phys, x_cond, phys_names


def transform_target(y_raw: np.ndarray, target: str) -> np.ndarray:
    if target == "log10":
        return np.log10(y_raw)
    return y_raw.astype(float)


def inverse_target(y: np.ndarray, target: str) -> np.ndarray:
    if target == "log10":
        return np.power(10.0, y)
    return y


def build_interactions(x_phys: np.ndarray, x_cond: np.ndarray) -> np.ndarray:
    # Cross-block interactions only; no physical-physical or condition-condition products.
    cross = np.einsum("ij,ik->ijk", x_phys, x_cond).reshape(len(x_phys), -1)
    return np.column_stack([x_phys, x_cond, cross])


def feature_matrix(mode: str, x_phys: np.ndarray, x_cond: np.ndarray) -> np.ndarray:
    if mode == "physical":
        return x_phys
    if mode == "conditions":
        return x_cond
    if mode == "combined":
        return np.column_stack([x_phys, x_cond])
    if mode == "interaction":
        return build_interactions(x_phys, x_cond)
    if mode == "residual":
        return x_phys
    raise KeyError(mode)


def outer_splits(meta: pd.DataFrame, scheme: str, seed: int):
    n = len(meta)
    idx = np.arange(n)
    if scheme == "within":
        y = meta["population"].astype(str).to_numpy()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(idx, y)):
            yield k, tr, te, f"fold_{k}"
    elif scheme == "condition":
        groups = meta["condition_group"].astype(str).to_numpy()
        n_splits = min(5, len(np.unique(groups)))
        cv = GroupKFold(n_splits=n_splits)
        for k, (tr, te) in enumerate(cv.split(idx, groups=groups)):
            yield k, tr, te, f"condition_fold_{k}"
    elif scheme == "loco":
        pops = meta["population"].astype(str).to_numpy()
        for k, pop in enumerate(sorted(np.unique(pops))):
            te = np.where(pops == pop)[0]
            tr = np.where(pops != pop)[0]
            yield k, tr, te, pop
    else:
        raise KeyError(scheme)


def inner_splits(meta_train: pd.DataFrame, scheme: str, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    n = len(meta_train)
    idx = np.arange(n)
    if scheme == "within":
        labels = meta_train["population"].astype(str).to_numpy()
        counts = pd.Series(labels).value_counts()
        ns = max(2, min(4, int(counts.min())))
        cv = StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed)
        return list(cv.split(idx, labels))
    if scheme == "condition":
        groups = meta_train["condition_group"].astype(str).to_numpy()
        ns = min(4, len(np.unique(groups)))
        if ns < 2:
            # Extremely unlikely; fallback to chemistry-stratified splits.
            return inner_splits(meta_train, "within", seed)
        cv = GroupKFold(n_splits=ns)
        return list(cv.split(idx, groups=groups))
    if scheme == "loco":
        groups = meta_train["population"].astype(str).to_numpy()
        if len(np.unique(groups)) < 2:
            return inner_splits(meta_train, "within", seed)
        cv = LeaveOneGroupOut()
        return list(cv.split(idx, groups=groups))
    raise KeyError(scheme)


def param_grid(model: str, n_features: int, min_train_size: int, quick: bool) -> List[Dict[str, object]]:
    if model == "ridge":
        vals = [0.1, 1.0, 10.0] if quick else [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        return [{"alpha": a} for a in vals]
    if model == "elasticnet":
        alphas = [0.01, 0.1] if quick else [0.001, 0.01, 0.1, 1.0]
        ratios = [0.5, 0.9] if quick else [0.1, 0.5, 0.9]
        return [{"alpha": a, "l1_ratio": r} for a, r in product(alphas, ratios)]
    if model == "pls":
        candidates = [1, 2, 5] if quick else [1, 2, 3, 5, 8, 10, 15]
        max_comp = max(1, min(n_features, min_train_size - 1))
        return [{"n_components": c} for c in candidates if c <= max_comp]
    if model == "krr_rbf":
        alphas = [0.1, 1.0] if quick else [0.01, 0.1, 1.0, 10.0]
        mults = [1.0] if quick else [0.1, 1.0, 10.0]
        return [{"alpha": a, "gamma": m / max(1, n_features)} for a, m in product(alphas, mults)]
    if model == "svr_rbf":
        cs = [1.0, 10.0] if quick else [0.1, 1.0, 10.0, 100.0]
        eps = [0.05, 0.1] if quick else [0.02, 0.05, 0.1, 0.2]
        gammas = ["scale"] if quick else ["scale", 0.1 / max(1, n_features), 1.0 / max(1, n_features)]
        return [{"C": c, "epsilon": e, "gamma": g} for c, e, g in product(cs, eps, gammas)]
    if model == "mlp":
        hidden = [(32,)] if quick else [(16,), (32,), (64,), (32, 16)]
        alphas = [0.01] if quick else [1e-4, 1e-2]
        return [{"hidden_layer_sizes": h, "alpha": a} for h, a in product(hidden, alphas)]
    raise KeyError(model)


def make_estimator(model: str, params: Dict[str, object], seed: int):
    if model == "ridge":
        reg = Ridge(alpha=float(params["alpha"]))
    elif model == "elasticnet":
        reg = ElasticNet(alpha=float(params["alpha"]), l1_ratio=float(params["l1_ratio"]),
                         max_iter=20000, random_state=seed)
    elif model == "pls":
        reg = PLSRegression(n_components=int(params["n_components"]), scale=False, max_iter=1000)
    elif model == "krr_rbf":
        reg = KernelRidge(alpha=float(params["alpha"]), kernel="rbf", gamma=float(params["gamma"]))
    elif model == "svr_rbf":
        reg = SVR(kernel="rbf", C=float(params["C"]), epsilon=float(params["epsilon"]),
                  gamma=params["gamma"])
    elif model == "mlp":
        reg = MLPRegressor(hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
                           alpha=float(params["alpha"]), solver="lbfgs", max_iter=3000,
                           random_state=seed)
    else:
        raise KeyError(model)
    return Pipeline([("scale", StandardScaler()), ("reg", reg)])


def _as_1d(pred) -> np.ndarray:
    return np.asarray(pred, dtype=float).reshape(-1)


def score_params(model: str, params: Dict[str, object], X: np.ndarray, y: np.ndarray,
                 splits: Sequence[Tuple[np.ndarray, np.ndarray]], seed: int) -> float:
    vals = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in splits:
            est = make_estimator(model, params, seed)
            try:
                est.fit(X[tr], y[tr])
                pred = _as_1d(est.predict(X[va]))
                if not np.isfinite(pred).all():
                    return np.inf
                vals.append(mean_squared_error(y[va], pred))
            except Exception:
                return np.inf
    return float(np.mean(vals)) if vals else np.inf


def select_params(model: str, X: np.ndarray, y: np.ndarray,
                  splits: Sequence[Tuple[np.ndarray, np.ndarray]], seed: int,
                  n_jobs: int, quick: bool) -> Tuple[Dict[str, object], float]:
    min_train = min(len(tr) for tr, _ in splits)
    grid = param_grid(model, X.shape[1], min_train, quick)
    if not grid:
        raise RuntimeError(f"Empty parameter grid for {model}")
    scores = Parallel(n_jobs=n_jobs)(
        delayed(score_params)(model, p, X, y, splits, seed) for p in grid
    )
    best_i = int(np.argmin(scores))
    return grid[best_i], float(scores[best_i])


def select_condition_baseline(x_cond: np.ndarray, y: np.ndarray,
                              splits: Sequence[Tuple[np.ndarray, np.ndarray]], seed: int,
                              n_jobs: int, quick: bool) -> Tuple[Dict[str, object], float]:
    return select_params("ridge", x_cond, y, splits, seed, n_jobs, quick)


def crossfit_predictions(model: str, params: Dict[str, object], X: np.ndarray, y: np.ndarray,
                         splits: Sequence[Tuple[np.ndarray, np.ndarray]], seed: int) -> np.ndarray:
    pred = np.full(len(y), np.nan, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in splits:
            est = make_estimator(model, params, seed)
            est.fit(X[tr], y[tr])
            pred[va] = _as_1d(est.predict(X[va]))
    if not np.isfinite(pred).all():
        raise RuntimeError("Cross-fitted predictions contain missing/nonfinite values")
    return pred


def fit_predict_standard(model: str, X_train: np.ndarray, y_train: np.ndarray,
                         X_test: np.ndarray, splits, seed: int, n_jobs: int, quick: bool):
    params, inner_mse = select_params(model, X_train, y_train, splits, seed, n_jobs, quick)
    est = make_estimator(model, params, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(X_train, y_train)
        pred = _as_1d(est.predict(X_test))
    return pred, params, inner_mse


def fit_predict_residual(model: str, x_phys_tr: np.ndarray, x_cond_tr: np.ndarray,
                         y_tr: np.ndarray, x_phys_te: np.ndarray, x_cond_te: np.ndarray,
                         splits, seed: int, n_jobs: int, quick: bool):
    # 1) Select a low-complexity condition baseline on outer-training data only.
    base_params, base_inner_mse = select_condition_baseline(
        x_cond_tr, y_tr, splits, seed, n_jobs, quick
    )
    # 2) Build leakage-safe cross-fitted residuals for residual-model selection.
    base_oof = crossfit_predictions("ridge", base_params, x_cond_tr, y_tr, splits, seed)
    residual_oof = y_tr - base_oof
    res_params, res_inner_mse = select_params(
        model, x_phys_tr, residual_oof, splits, seed, n_jobs, quick
    )
    # 3) Refit both pieces on the complete outer-training set.
    base = make_estimator("ridge", base_params, seed)
    base.fit(x_cond_tr, y_tr)
    base_train = _as_1d(base.predict(x_cond_tr))
    residual_full = y_tr - base_train
    res = make_estimator(model, res_params, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res.fit(x_phys_tr, residual_full)
        pred = _as_1d(base.predict(x_cond_te)) + _as_1d(res.predict(x_phys_te))
    params = {"condition_baseline": base_params, "residual_model": res_params}
    return pred, params, float(res_inner_mse), float(base_inner_mse)


def metric_dict(y_true_raw: np.ndarray, y_pred_raw: np.ndarray,
                y_true_t: np.ndarray, y_pred_t: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(y_true_raw) & np.isfinite(y_pred_raw) & (y_true_raw > 0)
    yt = y_true_raw[mask]
    yp = y_pred_raw[mask]
    ytt = y_true_t[mask]
    ypt = y_pred_t[mask]
    if len(yt) == 0:
        return {k: np.nan for k in ["n", "mape", "mae", "rmse", "r2", "log_rmse", "log_r2", "spearman"]}
    mape = np.mean(np.abs((yp - yt) / yt)) * 100.0
    if len(yt) >= 3 and np.std(yt) > 0 and np.std(yp) > 0:
        rho = spearmanr(yt, yp).statistic
    else:
        rho = np.nan
    return {
        "n": int(len(yt)),
        "mape": float(mape),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(math.sqrt(mean_squared_error(yt, yp))),
        "r2": float(r2_score(yt, yp)) if len(yt) >= 2 else np.nan,
        "log_rmse": float(math.sqrt(mean_squared_error(ytt, ypt))),
        "log_r2": float(r2_score(ytt, ypt)) if len(yt) >= 2 else np.nan,
        "spearman": float(rho) if np.isfinite(rho) else np.nan,
    }


def run_experiment(meta: pd.DataFrame, x_phys: np.ndarray, x_cond: np.ndarray,
                   name: str, model: str, mode: str, scheme: str, target: str,
                   seed: int, n_jobs: int, quick: bool):
    if mode == "interaction" and model != "ridge":
        return [], [], []

    y_raw_all = meta["cycle_life_efc"].to_numpy(float)
    y_all = transform_target(y_raw_all, target)
    pred_rows, fold_rows, hp_rows = [], [], []

    for fold_idx, tr, te, fold_label in outer_splits(meta, scheme, seed):
        mtr = meta.iloc[tr].reset_index(drop=True)
        inner = inner_splits(mtr, scheme, seed + fold_idx)
        y_tr = y_all[tr]
        y_te = y_all[te]

        if model == "dummy":
            est = DummyRegressor(strategy="mean")
            est.fit(np.zeros((len(tr), 1)), y_tr)
            pred_t = _as_1d(est.predict(np.zeros((len(te), 1))))
            params = {"strategy": "mean"}
            inner_mse = np.nan
            baseline_inner_mse = np.nan
        elif mode == "residual":
            pred_t, params, inner_mse, baseline_inner_mse = fit_predict_residual(
                model, x_phys[tr], x_cond[tr], y_tr,
                x_phys[te], x_cond[te], inner,
                seed + fold_idx, n_jobs, quick,
            )
        else:
            X_all = feature_matrix(mode, x_phys, x_cond)
            pred_t, params, inner_mse = fit_predict_standard(
                model, X_all[tr], y_tr, X_all[te], inner,
                seed + fold_idx, n_jobs, quick,
            )
            baseline_inner_mse = np.nan

        pred_raw = inverse_target(pred_t, target)
        # Guard against pathological negative raw-target predictions.
        if target == "raw":
            pred_raw = np.maximum(pred_raw, 1e-9)
        metrics = metric_dict(y_raw_all[te], pred_raw, y_te, pred_t)
        fold_rows.append({
            "inference": name, "scheme": scheme, "model": model,
            "feature_mode": mode, "fold": fold_idx, "heldout": fold_label,
            "n_train": len(tr), "n_test": len(te), "inner_mse": inner_mse,
            "baseline_inner_mse": baseline_inner_mse, **metrics,
        })
        hp_rows.append({
            "inference": name, "scheme": scheme, "model": model,
            "feature_mode": mode, "fold": fold_idx, "heldout": fold_label,
            "selected_params": json.dumps(params, sort_keys=True),
            "inner_mse": inner_mse, "baseline_inner_mse": baseline_inner_mse,
        })
        for local_i, global_i in enumerate(te):
            r = meta.iloc[global_i]
            pred_rows.append({
                "inference": name, "scheme": scheme, "model": model,
                "feature_mode": mode, "fold": fold_idx, "heldout": fold_label,
                "cell_id": r["cell_id"], "chemistry": r["chemistry"],
                "population": r["population"], "condition_group": r["condition_group"],
                "temperature_C": r["temperature_C"], "charge_c_rate": r["charge_c_rate"],
                "discharge_c_rate": r["discharge_c_rate"],
                "cycle_life_efc": y_raw_all[global_i],
                "prediction_efc": pred_raw[local_i],
                "target_value": y_all[global_i], "prediction_target": pred_t[local_i],
                "ape_pct": abs(pred_raw[local_i] - y_raw_all[global_i]) / y_raw_all[global_i] * 100.0,
            })
    return pred_rows, fold_rows, hp_rows


def summarize_predictions(pred: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    keys = ["inference", "scheme", "model", "feature_mode"]
    for key, g in pred.groupby(keys, sort=True):
        yt_raw = g["cycle_life_efc"].to_numpy(float)
        yp_raw = g["prediction_efc"].to_numpy(float)
        yt = g["target_value"].to_numpy(float)
        yp = g["prediction_target"].to_numpy(float)
        m = metric_dict(yt_raw, yp_raw, yt, yp)
        rows.append(dict(zip(keys, key), **{f"pooled_{k}": v for k, v in m.items()}))
    return pd.DataFrame(rows)


def population_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["inference", "scheme", "model", "feature_mode", "population"]
    for key, g in pred.groupby(keys, sort=True):
        m = metric_dict(
            g["cycle_life_efc"].to_numpy(float), g["prediction_efc"].to_numpy(float),
            g["target_value"].to_numpy(float), g["prediction_target"].to_numpy(float),
        )
        rows.append(dict(zip(keys, key), **m))
    return pd.DataFrame(rows)


def add_fold_macro(summary: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    keys = ["inference", "scheme", "model", "feature_mode"]
    agg = folds.groupby(keys).agg(
        macro_fold_mape=("mape", "mean"),
        median_fold_mape=("mape", "median"),
        macro_fold_log_r2=("log_r2", "mean"),
        macro_fold_spearman=("spearman", "mean"),
    ).reset_index()
    return summary.merge(agg, on=keys, how="left")


def make_plots(summary: pd.DataFrame, outdir: Path):
    import matplotlib.pyplot as plt
    for scheme in sorted(summary["scheme"].unique()):
        sub = summary[summary["scheme"] == scheme].copy()
        if sub.empty:
            continue
        # MAPE plot, one line per model and feature mode represented as categorical x.
        fig, ax = plt.subplots(figsize=(11, 6))
        sub["label"] = sub["model"] + " / " + sub["feature_mode"]
        sub = sub.sort_values("pooled_mape")
        ax.barh(sub["label"], sub["pooled_mape"])
        ax.set_xlabel("Pooled cell MAPE (%)")
        ax.set_title(f"{scheme}: Oracle benchmark")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(outdir / f"{scheme}_mape_comparison.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 6))
        sub = sub.sort_values("pooled_log_r2")
        ax.barh(sub["label"], sub["pooled_log_r2"])
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Pooled target-space $R^2$")
        ax.set_title(f"{scheme}: Oracle benchmark")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(outdir / f"{scheme}_log_r2_comparison.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def main():
    args = parse_args()
    outdir = Path(args.output_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    meta, x_phys, x_cond, phys_names = load_cell_table(
        args.input, args.name, args.keep_nsf_outliers
    )
    print(f"Loaded {len(meta)} uncensored cells for {args.name}")
    print(meta.groupby("population").size().to_string())
    print(f"Condition groups: {meta['condition_group'].nunique()}")

    # Save the exact analysis population/metadata for auditability.
    meta.to_csv(outdir / "analysis_cells.csv", index=False)
    pd.DataFrame({"feature_index": range(28), "feature_name": phys_names}).to_csv(
        outdir / "physical_feature_names.csv", index=False
    )

    all_pred, all_folds, all_hp = [], [], []
    completed = set()
    if args.resume and (outdir / "fold_metrics.csv").exists():
        old_folds = pd.read_csv(outdir / "fold_metrics.csv")
        old_pred = pd.read_csv(outdir / "cell_predictions.csv") if (outdir / "cell_predictions.csv").exists() else pd.DataFrame()
        old_hp = pd.read_csv(outdir / "selected_hyperparameters.csv") if (outdir / "selected_hyperparameters.csv").exists() else pd.DataFrame()
        all_folds = old_folds.to_dict("records")
        all_pred = old_pred.to_dict("records")
        all_hp = old_hp.to_dict("records")
        if not old_folds.empty:
            completed = set(map(tuple, old_folds[["model", "feature_mode", "scheme"]].drop_duplicates().to_numpy()))
        print(f"Resume mode: found {len(completed)} completed tasks")

    tasks = []
    for scheme in args.schemes:
        # Always include a global-mean baseline once per scheme.
        tasks.append(("dummy", "physical", scheme))
        for model in args.models:
            for mode in args.feature_modes:
                if mode == "interaction" and model != "ridge":
                    continue
                tasks.append((model, mode, scheme))

    total = len(tasks)
    for i, (model, mode, scheme) in enumerate(tasks, 1):
        if (model, mode, scheme) in completed:
            print(f"[{i}/{total}] SKIP completed: {args.name} scheme={scheme} model={model} mode={mode}", flush=True)
            continue
        print(f"[{i}/{total}] {args.name}: scheme={scheme} model={model} mode={mode}", flush=True)
        p, f, h = run_experiment(
            meta, x_phys, x_cond, args.name, model, mode, scheme,
            args.target, args.random_state, args.n_jobs, args.quick,
        )
        all_pred.extend(p); all_folds.extend(f); all_hp.extend(h)
        # Checkpoint after every task.
        pd.DataFrame(all_pred).to_csv(outdir / "cell_predictions.csv", index=False)
        pd.DataFrame(all_folds).to_csv(outdir / "fold_metrics.csv", index=False)
        pd.DataFrame(all_hp).to_csv(outdir / "selected_hyperparameters.csv", index=False)

    pred = pd.DataFrame(all_pred)
    folds = pd.DataFrame(all_folds)
    hp = pd.DataFrame(all_hp)
    summary = summarize_predictions(pred, args.target)
    summary = add_fold_macro(summary, folds)
    pop = population_metrics(pred)

    summary.to_csv(outdir / "benchmark_summary.csv", index=False)
    pop.to_csv(outdir / "population_metrics.csv", index=False)
    folds.to_csv(outdir / "fold_metrics.csv", index=False)
    hp.to_csv(outdir / "selected_hyperparameters.csv", index=False)
    pred.to_csv(outdir / "cell_predictions.csv", index=False)

    config = {
        "input": str(Path(args.input).resolve()),
        "name": args.name,
        "n_cells": int(len(meta)),
        "population_counts": meta["population"].value_counts().sort_index().to_dict(),
        "n_condition_groups": int(meta["condition_group"].nunique()),
        "target": args.target,
        "models": args.models,
        "feature_modes": args.feature_modes,
        "schemes": args.schemes,
        "quick": bool(args.quick),
        "resume": bool(args.resume),
        "nsf_outliers_removed": bool(("nsf" in args.name.lower()) and not args.keep_nsf_outliers),
        "condition_group_definition": {
            "temperature_bin_C": 5.0,
            "charge_c_rate_bin": 0.25,
            "discharge_c_rate_bin": 0.25,
            "soc_bin_pct_if_available": 5.0,
        },
    }
    (outdir / "benchmark_config.json").write_text(json.dumps(config, indent=2))

    if not args.no_plots:
        make_plots(summary, outdir)

    print("\nTop results by validation scheme (pooled MAPE):")
    for scheme, g in summary.groupby("scheme"):
        print(f"\n{scheme}")
        cols = ["model", "feature_mode", "pooled_mape", "pooled_log_r2", "pooled_spearman", "macro_fold_mape"]
        print(g.sort_values("pooled_mape")[cols].head(10).to_string(index=False))
    print(f"\nSaved results to {outdir}")


if __name__ == "__main__":
    main()
