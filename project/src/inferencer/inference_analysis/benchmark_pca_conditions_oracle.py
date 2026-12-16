#!/usr/bin/env python3
"""Within-chemistry PCA + cycling-condition lifetime benchmark.

Purpose
-------
Test whether the information available by EFC50 is sufficient for useful
cell-level lifetime prediction when chemistry and cycling conditions are known.

Input
-----
``experimental_inference_pca14_all.csv`` produced by ``extract_features_pcav1.py``.
Each cell must have an ``efc0`` and ``efc50`` row with 14 PCA coordinates.

PCA representation
------------------
    [PC(EFC0), abs(PC(EFC50) - PC(EFC0))]                  # 28 D

Condition representation
------------------------
Default:
    [temperature_C, log2(charge_c_rate), log2(discharge_c_rate)]

The estimator pipeline StandardScales these three values using training data
only.  ``--condition-encoding raw`` instead uses raw C-rates.

Feature modes
-------------
pca
    PCA28 only.
conditions
    Cycling conditions only.
combined
    PCA28 + cycling conditions.
residual
    Ridge condition baseline, then the selected model predicts the remaining
    target residual from PCA28.

Validation
----------
Models are trained SEPARATELY for each canonical chemistry population.  The
``chemistry`` column written by the PCA inference stage is the production-model
chemistry and is used directly as the population key.  ``source_family`` is
retained only for audit reporting.  The primary ``cell`` scheme is nested
K-fold held-out-cell validation within each chemistry population.  The optional ``condition`` scheme holds out complete operating-
condition groups within each population.

Models
------
Ridge, PLS, RBF kernel ridge, and RBF SVR.  No MLP or NSF models are run.
A training-mean dummy baseline is included once per population/scheme.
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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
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
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "pca_conditions_oracle"

PCA_FEATURES = [f"pc{i:02d}_feature" for i in range(1, 15)]
RAW_CONDITION_FEATURES = ["temperature_C", "charge_c_rate", "discharge_c_rate"]
MODELS = ["ridge", "pls", "krr_rbf", "svr_rbf"]
FEATURE_MODES = ["pca", "conditions", "combined", "residual"]
SCHEMES = ["cell", "condition"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--feature-modes", nargs="+", choices=FEATURE_MODES, default=FEATURE_MODES)
    p.add_argument("--schemes", nargs="+", choices=SCHEMES, default=["cell"])
    p.add_argument("--condition-encoding", choices=["log2", "raw"], default="raw")
    p.add_argument("--target", choices=["log10", "raw"], default="log10")
    p.add_argument("--signed-change", action="store_true")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--random-state", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--min-cells", type=int, default=6)
    args = p.parse_args()
    if args.n_jobs < 1:
        p.error("--n-jobs must be positive")
    if args.min_cells < 4:
        p.error("--min-cells must be >= 4")
    return args


def _bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def _round_key(v: float, step: float) -> str:
    if not np.isfinite(v):
        return "NA"
    return f"{round(float(v) / step) * step:.3f}"


def make_condition_key(df: pd.DataFrame) -> pd.Series:
    out = []
    for _, r in df.iterrows():
        parts = [
            "T" + _round_key(float(r["temperature_C"]), 5.0),
            "Ch" + _round_key(float(r["charge_c_rate"]), 0.25),
            "Dch" + _round_key(float(r["discharge_c_rate"]), 0.25),
        ]
        if "soc_lower_pct" in df.columns:
            parts.append("Lo" + _round_key(float(r.get("soc_lower_pct", np.nan)), 5.0))
        if "soc_upper_pct" in df.columns:
            parts.append("Hi" + _round_key(float(r.get("soc_upper_pct", np.nan)), 5.0))
        out.append("|".join(parts))
    return pd.Series(out, index=df.index)


def encode_conditions(raw: np.ndarray, mode: str) -> np.ndarray:
    raw = np.asarray(raw, float)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f"Expected Nx3 raw conditions, got {raw.shape}")
    if mode == "raw":
        return raw.copy()
    if np.any(raw[:, 1:] <= 0):
        bad = np.where((raw[:, 1:] <= 0).any(axis=1))[0][:10].tolist()
        raise ValueError(
            "log2 condition encoding requires positive charge/discharge C-rates; "
            f"bad row indices include {bad}"
        )
    return np.column_stack([raw[:, 0], np.log2(raw[:, 1]), np.log2(raw[:, 2])])


def load_data(path: Path, signed_change: bool, condition_encoding: str):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    d = pd.read_csv(path)
    required = {
        "cell_id", "chemistry", "curve_type", "cycle_life_efc",
        "cycle_life_censored", *RAW_CONDITION_FEATURES, *PCA_FEATURES,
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
        raise RuntimeError("No paired EFC0/EFC50 cells")
    e0, e50 = e0.loc[ids], e50.loc[ids]

    z0 = e0[PCA_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    z50 = e50[PCA_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    dz = z50 - z0
    if not signed_change:
        dz = np.abs(dz)
    pca = np.column_stack([z0, dz])

    raw_c = e50[RAW_CONDITION_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    meta_cols = [
        "chemistry", "cycle_life_efc", "cycle_life_censored", *RAW_CONDITION_FEATURES
    ]
    for c in ["source_family", "source_chemistry", "soc_lower_pct", "soc_upper_pct"]:
        if c in e50.columns:
            meta_cols.append(c)
    meta = e50[meta_cols].copy()
    meta.insert(0, "cell_id", meta.index.astype(str))
    meta.reset_index(drop=True, inplace=True)
    meta["cycle_life_efc"] = pd.to_numeric(meta["cycle_life_efc"], errors="coerce")
    meta["cycle_life_censored"] = _bool_series(meta["cycle_life_censored"])

    # Canonical within-chemistry benchmark: source datasets/batches that use
    # the same production chemistry model belong to the same population.
    # Examples include lg_mj1 + samsung_mj1 -> MJ1 and PB/PC sources -> PBC
    # when their inference rows carry chemistry="PBC".  Keep source_family in
    # metadata only so the merge remains auditable.
    meta["population"] = meta["chemistry"].astype(str).str.strip().str.upper()
    meta["condition_group"] = make_condition_key(meta)

    finite = (
        np.isfinite(meta["cycle_life_efc"].to_numpy(float))
        & (meta["cycle_life_efc"].to_numpy(float) > 0)
        & (~meta["cycle_life_censored"].to_numpy(bool))
        & np.isfinite(pca).all(axis=1)
        & np.isfinite(raw_c).all(axis=1)
    )
    meta = meta.loc[finite].reset_index(drop=True)
    pca = pca[finite]
    raw_c = raw_c[finite]
    conditions = encode_conditions(raw_c, condition_encoding)
    return meta, pca, conditions


def target_transform(y: np.ndarray, mode: str) -> np.ndarray:
    y = np.asarray(y, float)
    return np.log10(y) if mode == "log10" else y


def target_inverse(y: np.ndarray, mode: str) -> np.ndarray:
    y = np.asarray(y, float)
    return np.power(10.0, np.clip(y, -6.0, 12.0)) if mode == "log10" else y


def as1d(x) -> np.ndarray:
    return np.asarray(x, float).reshape(-1)


def metrics(y_raw, p_raw, y_t, p_t) -> dict:
    y_raw, p_raw = np.asarray(y_raw, float), np.asarray(p_raw, float)
    y_t, p_t = np.asarray(y_t, float), np.asarray(p_t, float)
    mask = np.isfinite(y_raw) & np.isfinite(p_raw) & (y_raw > 0)
    yr, pr, yt, pt = y_raw[mask], p_raw[mask], y_t[mask], p_t[mask]
    if len(yr) == 0:
        return {k: np.nan for k in ["n", "mape", "mae", "rmse", "r2", "log_rmse", "log_r2", "spearman"]}
    rho = np.nan
    if len(yr) >= 3 and np.ptp(yr) > 1e-12 and np.ptp(pr) > 1e-12:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho = spearmanr(yr, pr).statistic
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


def model_grid(model: str, n_features: int, min_train: int, quick: bool) -> list[dict]:
    if model == "ridge":
        vals = [0.1, 1.0, 10.0] if quick else [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        return [{"alpha": v} for v in vals]
    if model == "pls":
        vals = [1, 2, 5] if quick else [1, 2, 3, 5, 8, 10, 15]
        cap = max(1, min(n_features, min_train - 1))
        return [{"n_components": v} for v in vals if v <= cap]
    if model == "krr_rbf":
        alphas = [0.1, 1.0] if quick else [0.01, 0.1, 1.0, 10.0]
        mults = [1.0] if quick else [0.1, 1.0, 10.0]
        return [{"alpha": a, "gamma": m / max(1, n_features)} for a in alphas for m in mults]
    if model == "svr_rbf":
        cs = [1.0, 10.0] if quick else [0.1, 1.0, 10.0, 100.0]
        eps = [0.05, 0.1] if quick else [0.02, 0.05, 0.1, 0.2]
        gammas = ["scale"] if quick else ["scale", 0.1/max(1, n_features), 1.0/max(1, n_features)]
        return [{"C": c, "epsilon": e, "gamma": g} for c in cs for e in eps for g in gammas]
    raise KeyError(model)


def make_estimator(model: str, params: dict):
    if model == "ridge":
        reg = Ridge(alpha=float(params["alpha"]))
    elif model == "pls":
        reg = PLSRegression(n_components=int(params["n_components"]), scale=False, max_iter=1000)
    elif model == "krr_rbf":
        reg = KernelRidge(alpha=float(params["alpha"]), kernel="rbf", gamma=float(params["gamma"]))
    elif model == "svr_rbf":
        reg = SVR(kernel="rbf", C=float(params["C"]), epsilon=float(params["epsilon"]), gamma=params["gamma"])
    else:
        raise KeyError(model)
    return Pipeline([("scale", StandardScaler()), ("reg", reg)])


def feature_matrix(mode: str, pca: np.ndarray, cond: np.ndarray) -> np.ndarray:
    if mode == "pca":
        return pca
    if mode == "conditions":
        return cond
    if mode == "combined":
        return np.column_stack([pca, cond])
    if mode == "residual":
        return pca
    raise KeyError(mode)


def condition_baseline(c_tr, y_tr, c_ev):
    est = Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=1.0))])
    est.fit(c_tr, y_tr)
    return as1d(est.predict(c_tr)), as1d(est.predict(c_ev))


def make_outer_splits(meta_pop: pd.DataFrame, scheme: str, seed: int):
    n = len(meta_pop)
    idx = np.arange(n)
    if scheme == "cell":
        n_splits = min(5, n)
        if n_splits < 2:
            return []
        return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(idx))
    groups = meta_pop["condition_group"].astype(str).to_numpy()
    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups)
    if n_splits < 2:
        return []
    return list(GroupKFold(n_splits=n_splits).split(idx, groups=groups))


def make_inner_splits(meta_train: pd.DataFrame, scheme: str, seed: int):
    n = len(meta_train)
    idx = np.arange(n)
    if scheme == "condition":
        groups = meta_train["condition_group"].astype(str).to_numpy()
        n_groups = len(np.unique(groups))
        if n_groups >= 2:
            return list(GroupKFold(n_splits=min(4, n_groups)).split(idx, groups=groups))
    n_splits = min(4, n)
    if n_splits < 2:
        return []
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(idx))


def candidate_score(model, params, mode, inner, pca, cond, y):
    vals = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in inner:
            try:
                if mode == "residual":
                    base_tr, base_va = condition_baseline(cond[tr], y[tr], cond[va])
                    est = make_estimator(model, params)
                    est.fit(pca[tr], y[tr] - base_tr)
                    pred = base_va + as1d(est.predict(pca[va]))
                else:
                    X = feature_matrix(mode, pca, cond)
                    est = make_estimator(model, params)
                    est.fit(X[tr], y[tr])
                    pred = as1d(est.predict(X[va]))
                if not np.isfinite(pred).all():
                    return np.inf
                vals.append(mean_squared_error(y[va], pred))
            except Exception:
                return np.inf
    return float(np.mean(vals)) if vals else np.inf


def select_params(model, mode, inner, pca, cond, y, n_jobs, quick):
    min_train = min(len(tr) for tr, _ in inner)
    nf = feature_matrix(mode, pca, cond).shape[1]
    grid = model_grid(model, nf, min_train, quick)
    scores = Parallel(n_jobs=n_jobs)(
        delayed(candidate_score)(model, par, mode, inner, pca, cond, y) for par in grid
    )
    best = int(np.argmin(scores))
    return grid[best], float(scores[best])


def fit_predict(model, mode, params, p_tr, c_tr, y_tr, p_te, c_te):
    if mode == "residual":
        base_tr, base_te = condition_baseline(c_tr, y_tr, c_te)
        est = make_estimator(model, params)
        est.fit(p_tr, y_tr - base_tr)
        return base_te + as1d(est.predict(p_te))
    Xtr = feature_matrix(mode, p_tr, c_tr)
    Xte = feature_matrix(mode, p_te, c_te)
    est = make_estimator(model, params)
    est.fit(Xtr, y_tr)
    return as1d(est.predict(Xte))


def run_population(meta, pca, cond, pop, scheme, model, mode, target_mode, seed, n_jobs, quick):
    mask = meta["population"].astype(str).eq(pop).to_numpy()
    mp = meta.loc[mask].reset_index(drop=True)
    pp, cc = pca[mask], cond[mask]
    y_raw = mp["cycle_life_efc"].to_numpy(float)
    y = target_transform(y_raw, target_mode)
    outer = make_outer_splits(mp, scheme, seed)
    pred_rows, fold_rows, hp_rows = [], [], []

    for fold, (tr, te) in enumerate(outer):
        heldout = f"fold_{fold}"
        if scheme == "condition":
            heldout = ";".join(sorted(mp.iloc[te]["condition_group"].astype(str).unique()))
        if model == "dummy":
            est = DummyRegressor(strategy="mean")
            est.fit(pp[tr], y[tr])
            pred_t = as1d(est.predict(pp[te]))
            params, inner_mse = {"strategy": "mean"}, np.nan
        else:
            inner = make_inner_splits(mp.iloc[tr].reset_index(drop=True), scheme, seed + fold)
            if len(inner) < 2:
                continue
            params, inner_mse = select_params(model, mode, inner, pp[tr], cc[tr], y[tr], n_jobs, quick)
            pred_t = fit_predict(model, mode, params, pp[tr], cc[tr], y[tr], pp[te], cc[te])

        pred_raw = target_inverse(pred_t, target_mode)
        if target_mode == "raw":
            pred_raw = np.maximum(pred_raw, 1e-9)
        m = metrics(y_raw[te], pred_raw, y[te], pred_t)
        fold_rows.append({
            "population": pop, "scheme": scheme, "model": model, "feature_mode": mode,
            "fold": fold, "heldout": heldout, "n_train": len(tr), "n_test": len(te),
            "inner_mse": inner_mse, **m,
        })
        hp_rows.append({
            "population": pop, "scheme": scheme, "model": model, "feature_mode": mode,
            "fold": fold, "heldout": heldout,
            "selected_params": json.dumps(params, sort_keys=True), "inner_mse": inner_mse,
        })
        for j, gi in enumerate(te):
            r = mp.iloc[gi]
            pred_rows.append({
                "population": pop, "scheme": scheme, "model": model, "feature_mode": mode,
                "fold": fold, "heldout": heldout, "cell_id": r.cell_id,
                "chemistry": r.chemistry, "condition_group": r.condition_group,
                "temperature_C": r.temperature_C, "charge_c_rate": r.charge_c_rate,
                "discharge_c_rate": r.discharge_c_rate,
                "cycle_life_efc": y_raw[gi], "prediction_efc": pred_raw[j],
                "target_value": y[gi], "prediction_target": pred_t[j],
                "ape_pct": abs(pred_raw[j] - y_raw[gi]) / y_raw[gi] * 100.0,
            })
    return pred_rows, fold_rows, hp_rows


def summarize_population(pred: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    keys = ["population", "scheme", "model", "feature_mode"]
    rows = []
    for key, g in pred.groupby(keys, sort=True):
        m = metrics(g.cycle_life_efc, g.prediction_efc, g.target_value, g.prediction_target)
        rows.append(dict(zip(keys, key), **m))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    macro = folds.groupby(keys).agg(
        macro_fold_mape=("mape", "mean"),
        median_fold_mape=("mape", "median"),
        macro_fold_log_r2=("log_r2", "mean"),
        macro_fold_spearman=("spearman", "mean"),
    ).reset_index()
    return out.merge(macro, on=keys, how="left")


def summarize_macro(pop_summary: pd.DataFrame) -> pd.DataFrame:
    keys = ["scheme", "model", "feature_mode"]
    if pop_summary.empty:
        return pd.DataFrame()
    return pop_summary.groupby(keys).agg(
        n_populations=("population", "nunique"),
        macro_population_mape=("mape", "mean"),
        median_population_mape=("mape", "median"),
        macro_population_log_r2=("log_r2", "mean"),
        macro_population_spearman=("spearman", "mean"),
    ).reset_index()


def main():
    args = parse_args()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta, pca, cond = load_data(args.input, args.signed_change, args.condition_encoding)

    counts = meta.groupby(["population", "chemistry"], dropna=False).size().rename("n_cells").reset_index()
    counts.to_csv(out / "cohort_counts_all.csv", index=False)

    audit_cols = ["population", "chemistry"]
    if "source_family" in meta.columns:
        audit_cols.append("source_family")
    mapping_audit = (
        meta.groupby(audit_cols, dropna=False)
        .size()
        .rename("n_cells")
        .reset_index()
        .sort_values(audit_cols)
    )
    mapping_audit.to_csv(out / "population_mapping_audit.csv", index=False)
    valid_pops = sorted(counts.groupby("population")["n_cells"].sum().loc[lambda s: s >= args.min_cells].index)
    used = meta[meta.population.astype(str).isin(valid_pops)].copy()
    used.to_csv(out / "analysis_cells.csv", index=False)
    counts[counts.population.astype(str).isin(valid_pops)].to_csv(out / "cohort_counts_used.csv", index=False)

    print(f"Loaded {len(meta)} uncensored cells; using {len(used)} across {len(valid_pops)} populations")
    print("Populations:", ", ".join(valid_pops))
    print(f"Condition encoding: {args.condition_encoding}")
    print("Condition variables: temperature_C, charge_c_rate, discharge_c_rate")
    print(f"PCA representation: {pca.shape[1]} D")

    all_pred, all_fold, all_hp = [], [], []
    pred_path = out / "cell_predictions.csv"
    fold_path = out / "fold_metrics.csv"
    hp_path = out / "selected_hyperparameters.csv"
    completed = set()
    if args.resume and fold_path.exists():
        oldf = pd.read_csv(fold_path)
        oldp = pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame()
        oldh = pd.read_csv(hp_path) if hp_path.exists() else pd.DataFrame()
        all_fold, all_pred, all_hp = oldf.to_dict("records"), oldp.to_dict("records"), oldh.to_dict("records")
        completed = set(map(tuple, oldf[["population", "scheme", "model", "feature_mode"]].drop_duplicates().to_numpy()))
        print(f"Resume: {len(completed)} completed tasks")

    tasks = []
    for pop in valid_pops:
        for scheme in args.schemes:
            tasks.append((pop, scheme, "dummy", "pca"))
            for model in args.models:
                for mode in args.feature_modes:
                    tasks.append((pop, scheme, model, mode))

    for i, (pop, scheme, model, mode) in enumerate(tasks, 1):
        key = (pop, scheme, model, mode)
        if key in completed:
            print(f"[{i}/{len(tasks)}] SKIP {pop} {scheme} {model} {mode}", flush=True)
            continue
        print(f"[{i}/{len(tasks)}] {pop} {scheme} {model} {mode}", flush=True)
        pr, fr, hr = run_population(
            meta, pca, cond, pop, scheme, model, mode, args.target,
            args.random_state, args.n_jobs, args.quick,
        )
        all_pred += pr; all_fold += fr; all_hp += hr
        pd.DataFrame(all_pred).to_csv(pred_path, index=False)
        pd.DataFrame(all_fold).to_csv(fold_path, index=False)
        pd.DataFrame(all_hp).to_csv(hp_path, index=False)

    pred_df, fold_df = pd.DataFrame(all_pred), pd.DataFrame(all_fold)
    pop_summary = summarize_population(pred_df, fold_df)
    macro_summary = summarize_macro(pop_summary)
    pop_summary.to_csv(out / "population_summary.csv", index=False)
    macro_summary.to_csv(out / "representation_summary.csv", index=False)

    run = {
        "input": str(args.input.expanduser().resolve()),
        "output_dir": str(out),
        "purpose": "canonical-chemistry PCA+conditions information sufficiency benchmark",
        "n_cells": int(len(meta)),
        "populations": valid_pops,
        "min_cells": int(args.min_cells),
        "pca_definition": "PC(EFC0) + " + ("signed" if args.signed_change else "absolute") + " PC change to EFC50",
        "condition_encoding": args.condition_encoding,
        "condition_raw_features": RAW_CONDITION_FEATURES,
        "condition_transformed_features": ["temperature_C", "log2_charge_c_rate", "log2_discharge_c_rate"] if args.condition_encoding == "log2" else RAW_CONDITION_FEATURES,
        "feature_modes": args.feature_modes,
        "models": args.models,
        "schemes": args.schemes,
        "target": args.target,
        "validation": "separate nested CV inside each canonical chemistry population; source families sharing chemistry are pooled; no cross-chemistry training for cell scheme",
        "residual_definition": "Ridge condition baseline + PCA residual model",
        "random_state": int(args.random_state),
    }
    (out / "run_summary.json").write_text(json.dumps(run, indent=2))

    if not macro_summary.empty:
        best = macro_summary.sort_values("macro_population_mape").groupby(["scheme", "feature_mode"], as_index=False).first()
        print("\nBest model by scheme/feature mode:")
        print(best[["scheme", "feature_mode", "model", "macro_population_mape", "median_population_mape", "macro_population_spearman"]].to_string(index=False))
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
