#!/usr/bin/env python3
"""Within-chemistry raw-curve + cycling-condition lifetime benchmark.

Purpose
-------
Estimate how much lifetime-predictive information is available by EFC50 when
chemistry, cycling conditions, and the two encoded voltage curves are known.

Input
-----
``experimental_inference_raw100_all.csv`` produced by ``extract_features_rawv1.py``.
Each cell must have paired ``efc0`` and ``efc50`` rows containing the exact
100-D observation vectors used by the v3 inferencers.

Raw-curve representations
-------------------------
states:
    [x(EFC0), x(EFC50)]                                  # 200 D
change:
    [x(EFC0), x(EFC50) - x(EFC0)]                       # 200 D

Condition representation
------------------------
Default:
    [temperature_C, charge_c_rate, discharge_c_rate]

The estimator pipeline StandardScales all inputs using training data only.
``--condition-encoding log2`` instead uses
[T, log2(charge C-rate), log2(discharge C-rate)] and therefore requires
strictly positive charge/discharge rates.

Feature modes
-------------
curves:
    Raw 200-D curve representation only.
conditions:
    Cycling conditions only.
combined:
    Raw 200-D curves + cycling conditions.
residual:
    Tuned Ridge condition baseline + raw-curve model for the remaining
    lifetime residual.  The condition-baseline alpha and raw-model
    hyperparameters are selected JOINTLY inside each inner CV.

Validation
----------
Models are trained separately for each canonical chemistry population using
``chemistry`` as the grouping key.  The primary ``cell`` scheme is nested
held-out-cell K-fold validation within chemistry.  The optional ``condition``
scheme holds out complete operating-condition groups within chemistry.

Models
------
Ridge, PLS, RBF kernel ridge, and RBF SVR.  A chemistry-specific training-mean
baseline is included once per population/scheme.  Hyperparameters are selected
using only the outer-training data via inner CV.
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
    / "raw_v1"
    / "experimental_inference_raw100_all.csv"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "raw_conditions_oracle"

OBS_FEATURES = [f"obs{i:03d}_feature" for i in range(1, 101)]
RAW_CONDITION_FEATURES = ["temperature_C", "charge_c_rate", "discharge_c_rate"]
REPRESENTATIONS = ["states", "change"]
FEATURE_MODES = ["curves", "conditions", "combined", "residual"]
MODELS = ["ridge", "pls", "krr_rbf", "svr_rbf"]
SCHEMES = ["cell", "condition"]
CONDITION_ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--representations", nargs="+", choices=REPRESENTATIONS, default=["states"])
    p.add_argument("--feature-modes", nargs="+", choices=FEATURE_MODES, default=FEATURE_MODES)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--schemes", nargs="+", choices=SCHEMES, default=["cell"])
    p.add_argument("--condition-encoding", choices=["raw", "log2"], default="raw")
    p.add_argument("--target", choices=["log10", "raw"], default="log10")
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


def bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def round_key(v: float, step: float) -> str:
    if not np.isfinite(v):
        return "NA"
    return f"{round(float(v) / step) * step:.3f}"


def make_condition_key(df: pd.DataFrame) -> pd.Series:
    out = []
    for _, r in df.iterrows():
        parts = [
            "T" + round_key(float(r["temperature_C"]), 5.0),
            "Ch" + round_key(float(r["charge_c_rate"]), 0.25),
            "Dch" + round_key(float(r["discharge_c_rate"]), 0.25),
        ]
        if "soc_lower_pct" in df.columns:
            parts.append("Lo" + round_key(float(r.get("soc_lower_pct", np.nan)), 5.0))
        if "soc_upper_pct" in df.columns:
            parts.append("Hi" + round_key(float(r.get("soc_upper_pct", np.nan)), 5.0))
        out.append("|".join(parts))
    return pd.Series(out, index=df.index)


def encode_conditions(raw: np.ndarray, mode: str) -> np.ndarray:
    raw = np.asarray(raw, float)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f"Expected Nx3 conditions, got {raw.shape}")
    if mode == "raw":
        return raw.copy()
    if np.any(raw[:, 1:] <= 0):
        bad = np.where((raw[:, 1:] <= 0).any(axis=1))[0][:10].tolist()
        raise ValueError(
            "log2 condition encoding requires positive charge/discharge C-rates; "
            f"bad row indices include {bad}"
        )
    return np.column_stack([raw[:, 0], np.log2(raw[:, 1]), np.log2(raw[:, 2])])


def load_data(path: Path, condition_encoding: str):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    d = pd.read_csv(path)
    required = {
        "cell_id", "chemistry", "curve_type", "cycle_life_efc",
        "cycle_life_censored", *RAW_CONDITION_FEATURES, *OBS_FEATURES,
    }
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    d = d.copy()
    d["cell_id"] = d["cell_id"].astype(str)
    d["curve_type"] = d["curve_type"].astype(str).str.lower()

    dup = d.groupby(["cell_id", "curve_type"]).size()
    bad_dup = dup[dup > 1]
    if len(bad_dup):
        raise ValueError(
            "Duplicate cell_id/curve_type rows found; raw representations are ambiguous. "
            f"Examples: {bad_dup.head().to_dict()}"
        )

    e0 = d[d.curve_type.eq("efc0")].set_index("cell_id")
    e50 = d[d.curve_type.eq("efc50")].set_index("cell_id")
    ids = e0.index.intersection(e50.index)
    if len(ids) == 0:
        raise RuntimeError("No cells have both efc0 and efc50 rows")
    e0, e50 = e0.loc[ids], e50.loc[ids]

    x0 = e0[OBS_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    x50 = e50[OBS_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    raw_conditions = e50[RAW_CONDITION_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    meta_cols = [
        "chemistry", "cycle_life_efc", "cycle_life_censored", *RAW_CONDITION_FEATURES
    ]
    for c in [
        "source_family", "source_chemistry", "direction",
        "soc_lower_pct", "soc_upper_pct", "inference_version",
    ]:
        if c in e50.columns:
            meta_cols.append(c)

    meta = e50[meta_cols].copy()
    meta.insert(0, "cell_id", meta.index.astype(str))
    meta.reset_index(drop=True, inplace=True)
    meta["cycle_life_efc"] = pd.to_numeric(meta["cycle_life_efc"], errors="coerce")
    meta["cycle_life_censored"] = bool_series(meta["cycle_life_censored"])
    meta["population"] = meta["chemistry"].astype(str).str.strip().str.upper()
    meta["condition_group"] = make_condition_key(meta)

    valid = (
        np.isfinite(meta["cycle_life_efc"].to_numpy(float))
        & (meta["cycle_life_efc"].to_numpy(float) > 0)
        & (~meta["cycle_life_censored"].to_numpy(bool))
        & np.isfinite(x0).all(axis=1)
        & np.isfinite(x50).all(axis=1)
        & np.isfinite(raw_conditions).all(axis=1)
    )
    meta = meta.loc[valid].reset_index(drop=True)
    x0, x50, raw_conditions = x0[valid], x50[valid], raw_conditions[valid]
    conditions = encode_conditions(raw_conditions, condition_encoding)

    representations = {
        "states": np.column_stack([x0, x50]),
        "change": np.column_stack([x0, x50 - x0]),
    }
    return meta, representations, conditions


def target_transform(y: np.ndarray, mode: str) -> np.ndarray:
    y = np.asarray(y, float)
    return np.log10(y) if mode == "log10" else y


def target_inverse(y: np.ndarray, mode: str) -> np.ndarray:
    y = np.asarray(y, float)
    if mode == "log10":
        return np.power(10.0, np.clip(y, -6.0, 12.0))
    return np.maximum(y, 1e-9)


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
        vals = [0.1, 10.0] if quick else [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        return [{"alpha": v} for v in vals]
    if model == "pls":
        vals = [1, 3] if quick else [1, 2, 3, 5, 8, 10, 15, 20]
        cap = max(1, min(n_features, min_train - 1))
        return [{"n_components": v} for v in vals if v <= cap]
    if model == "krr_rbf":
        alphas = [0.1, 1.0] if quick else [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        mults = [1.0] if quick else [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
        return [
            {"alpha": a, "gamma": m / max(1, n_features)}
            for a in alphas for m in mults
        ]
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


def make_condition_baseline(alpha: float):
    return Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=float(alpha)))])


def feature_matrix(mode: str, curves: np.ndarray, cond: np.ndarray) -> np.ndarray:
    if mode == "curves":
        return curves
    if mode == "conditions":
        return cond
    if mode == "combined":
        return np.column_stack([curves, cond])
    if mode == "residual":
        return curves
    raise KeyError(mode)


def make_outer_splits(meta_pop: pd.DataFrame, scheme: str, seed: int):
    n = len(meta_pop)
    idx = np.arange(n)
    if scheme == "cell":
        n_splits = min(5, max(2, n // 2))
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
    if n < 4:
        return []
    n_splits = min(4, max(2, n // 2))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(idx))


def residual_grid(model: str, n_features: int, min_train: int, quick: bool) -> list[dict]:
    base = model_grid(model, n_features, min_train, quick)
    alphas = [1.0] if quick else CONDITION_ALPHA_GRID
    out = []
    for ca in alphas:
        for par in base:
            q = dict(par)
            q["condition_alpha"] = ca
            out.append(q)
    return out


def candidate_score(model, params, mode, inner, curves, cond, y):
    vals = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in inner:
            try:
                if mode == "residual":
                    ca = float(params["condition_alpha"])
                    raw_params = {k: v for k, v in params.items() if k != "condition_alpha"}
                    base = make_condition_baseline(ca)
                    base.fit(cond[tr], y[tr])
                    base_tr = as1d(base.predict(cond[tr]))
                    base_va = as1d(base.predict(cond[va]))
                    est = make_estimator(model, raw_params)
                    est.fit(curves[tr], y[tr] - base_tr)
                    pred = base_va + as1d(est.predict(curves[va]))
                else:
                    X = feature_matrix(mode, curves, cond)
                    est = make_estimator(model, params)
                    est.fit(X[tr], y[tr])
                    pred = as1d(est.predict(X[va]))
                if not np.isfinite(pred).all():
                    return np.inf
                vals.append(mean_squared_error(y[va], pred))
            except Exception:
                return np.inf
    return float(np.mean(vals)) if vals else np.inf


def select_params(model, mode, inner, curves, cond, y, n_jobs, quick):
    min_train = min(len(tr) for tr, _ in inner)
    n_features = curves.shape[1] if mode == "residual" else feature_matrix(mode, curves, cond).shape[1]
    grid = (
        residual_grid(model, curves.shape[1], min_train, quick)
        if mode == "residual"
        else model_grid(model, n_features, min_train, quick)
    )
    scores = Parallel(n_jobs=n_jobs)(
        delayed(candidate_score)(model, par, mode, inner, curves, cond, y)
        for par in grid
    )
    best = int(np.argmin(scores))
    return grid[best], float(scores[best])


def fit_predict(model, mode, params, curves_tr, cond_tr, y_tr, curves_te, cond_te):
    if mode == "residual":
        ca = float(params["condition_alpha"])
        raw_params = {k: v for k, v in params.items() if k != "condition_alpha"}
        base = make_condition_baseline(ca)
        base.fit(cond_tr, y_tr)
        base_tr = as1d(base.predict(cond_tr))
        base_te = as1d(base.predict(cond_te))
        est = make_estimator(model, raw_params)
        est.fit(curves_tr, y_tr - base_tr)
        return base_te + as1d(est.predict(curves_te))

    Xtr = feature_matrix(mode, curves_tr, cond_tr)
    Xte = feature_matrix(mode, curves_te, cond_te)
    est = make_estimator(model, params)
    est.fit(Xtr, y_tr)
    return as1d(est.predict(Xte))


def run_population(meta, curves, cond, pop, representation, scheme, model, mode,
                   target_mode, seed, n_jobs, quick):
    mask = meta["population"].astype(str).eq(pop).to_numpy()
    mp = meta.loc[mask].reset_index(drop=True)
    xx, cc = curves[mask], cond[mask]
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
            est.fit(xx[tr], y[tr])
            pred_t = as1d(est.predict(xx[te]))
            params, inner_mse = {"strategy": "mean"}, np.nan
        else:
            inner = make_inner_splits(mp.iloc[tr].reset_index(drop=True), scheme, seed + fold)
            if len(inner) < 2:
                continue
            params, inner_mse = select_params(
                model, mode, inner, xx[tr], cc[tr], y[tr], n_jobs, quick
            )
            pred_t = fit_predict(
                model, mode, params,
                xx[tr], cc[tr], y[tr],
                xx[te], cc[te],
            )

        pred_raw = target_inverse(pred_t, target_mode)
        m = metrics(y_raw[te], pred_raw, y[te], pred_t)
        fold_rows.append({
            "population": pop, "representation": representation, "scheme": scheme,
            "model": model, "feature_mode": mode, "fold": fold, "heldout": heldout,
            "n_train": len(tr), "n_test": len(te), "inner_mse": inner_mse, **m,
        })
        hp_rows.append({
            "population": pop, "representation": representation, "scheme": scheme,
            "model": model, "feature_mode": mode, "fold": fold, "heldout": heldout,
            "selected_params": json.dumps(params, sort_keys=True), "inner_mse": inner_mse,
        })
        for j, gi in enumerate(te):
            r = mp.iloc[gi]
            pred_rows.append({
                "population": pop, "representation": representation, "scheme": scheme,
                "model": model, "feature_mode": mode, "fold": fold, "heldout": heldout,
                "cell_id": r.cell_id, "chemistry": r.chemistry,
                "condition_group": r.condition_group,
                "temperature_C": r.temperature_C,
                "charge_c_rate": r.charge_c_rate,
                "discharge_c_rate": r.discharge_c_rate,
                "cycle_life_efc": y_raw[gi], "prediction_efc": pred_raw[j],
                "target_value": y[gi], "prediction_target": pred_t[j],
                "ape_pct": abs(pred_raw[j] - y_raw[gi]) / y_raw[gi] * 100.0,
            })
    return pred_rows, fold_rows, hp_rows


def summarize_population(pred: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    keys = ["population", "representation", "scheme", "model", "feature_mode"]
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
    keys = ["representation", "scheme", "model", "feature_mode"]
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

    meta, representations, cond = load_data(args.input, args.condition_encoding)

    counts = meta.groupby(["population", "chemistry"], dropna=False).size().rename("n_cells").reset_index()
    counts.to_csv(out / "cohort_counts_all.csv", index=False)

    audit_cols = ["population", "chemistry"]
    if "source_family" in meta.columns:
        audit_cols.append("source_family")
    mapping_audit = (
        meta.groupby(audit_cols, dropna=False)
        .size().rename("n_cells").reset_index().sort_values(audit_cols)
    )
    mapping_audit.to_csv(out / "population_mapping_audit.csv", index=False)

    valid_pops = sorted(
        counts.groupby("population")["n_cells"].sum().loc[lambda s: s >= args.min_cells].index
    )
    used = meta[meta.population.astype(str).isin(valid_pops)].copy()
    used.to_csv(out / "analysis_cells.csv", index=False)
    counts[counts.population.astype(str).isin(valid_pops)].to_csv(out / "cohort_counts_used.csv", index=False)

    print(f"Loaded {len(meta)} uncensored cells; using {len(used)} across {len(valid_pops)} chemistries")
    print("Populations:", ", ".join(valid_pops))
    print(f"Condition encoding: {args.condition_encoding}")
    print("Representations:", ", ".join(args.representations))
    print("Feature modes:", ", ".join(args.feature_modes))
    print("Models:", ", ".join(args.models))

    pred_path = out / "cell_predictions.csv"
    fold_path = out / "fold_metrics.csv"
    hp_path = out / "selected_hyperparameters.csv"
    all_pred, all_fold, all_hp = [], [], []
    completed = set()

    if args.resume and fold_path.exists():
        oldf = pd.read_csv(fold_path)
        oldp = pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame()
        oldh = pd.read_csv(hp_path) if hp_path.exists() else pd.DataFrame()
        all_fold = oldf.to_dict("records")
        all_pred = oldp.to_dict("records")
        all_hp = oldh.to_dict("records")
        completed = set(map(tuple, oldf[["population", "representation", "scheme", "model", "feature_mode"]].drop_duplicates().to_numpy()))
        print(f"Resume: {len(completed)} completed tasks")

    tasks = []
    for rep in args.representations:
        for pop in valid_pops:
            for scheme in args.schemes:
                tasks.append((pop, rep, scheme, "dummy", "curves"))
                for model in args.models:
                    for mode in args.feature_modes:
                        tasks.append((pop, rep, scheme, model, mode))

    for i, (pop, rep, scheme, model, mode) in enumerate(tasks, 1):
        key = (pop, rep, scheme, model, mode)
        if key in completed:
            print(f"[{i}/{len(tasks)}] SKIP {pop} {rep} {scheme} {model} {mode}", flush=True)
            continue
        print(f"[{i}/{len(tasks)}] {pop} {rep} {scheme} {model} {mode}", flush=True)
        pr, fr, hr = run_population(
            meta, representations[rep], cond, pop, rep, scheme, model, mode,
            args.target, args.random_state, args.n_jobs, args.quick,
        )
        all_pred += pr
        all_fold += fr
        all_hp += hr
        pd.DataFrame(all_pred).to_csv(pred_path, index=False)
        pd.DataFrame(all_fold).to_csv(fold_path, index=False)
        pd.DataFrame(all_hp).to_csv(hp_path, index=False)

    pred_df = pd.DataFrame(all_pred)
    fold_df = pd.DataFrame(all_fold)
    pop_summary = summarize_population(pred_df, fold_df)
    rep_summary = summarize_macro(pop_summary)
    pop_summary.to_csv(out / "population_summary.csv", index=False)
    rep_summary.to_csv(out / "representation_summary.csv", index=False)

    run_summary = {
        "input": str(args.input.expanduser().resolve()),
        "output_dir": str(out),
        "purpose": "within-chemistry raw curves + cycling conditions with nested hyperparameter tuning",
        "n_cells": int(len(meta)),
        "populations": valid_pops,
        "min_cells": int(args.min_cells),
        "representations": args.representations,
        "representation_definitions": {
            "states": "x(EFC0) concatenated with x(EFC50)",
            "change": "x(EFC0) concatenated with x(EFC50)-x(EFC0)",
        },
        "condition_encoding": args.condition_encoding,
        "condition_features": RAW_CONDITION_FEATURES,
        "feature_modes": args.feature_modes,
        "models": args.models,
        "schemes": args.schemes,
        "target": args.target,
        "validation": "nested CV separately within each canonical chemistry population",
        "hyperparameter_selection": "inner-CV target MSE; residual mode jointly tunes condition Ridge alpha and curve-model hyperparameters",
        "residual_definition": "tuned Ridge conditions baseline + raw-curve residual model",
        "random_state": int(args.random_state),
    }
    (out / "run_summary.json").write_text(json.dumps(run_summary, indent=2))

    if not rep_summary.empty:
        best = (
            rep_summary.sort_values("macro_population_mape")
            .groupby(["representation", "scheme", "feature_mode"], as_index=False)
            .first()
        )
        print("\nBest model by representation/scheme/feature mode:")
        print(best[[
            "representation", "scheme", "feature_mode", "model",
            "macro_population_mape", "median_population_mape",
            "macro_population_spearman",
        ]].to_string(index=False))
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
