#!/usr/bin/env python3
"""Test how much lifetime information is present in the two encoded voltage curves.

This benchmark deliberately bypasses the physical inferencers and PCA.  It uses
the exact 100-D observation vectors presented to the v3 inferencers and asks an
easier question first:

    Can lifetime be predicted accurately when training and testing only within
    the same battery chemistry/population?

Two 200-D representations are compared:

    states : [x(EFC0), x(EFC50)]
    change : [x(EFC0), x(EFC50) - x(EFC0)]

For every population a completely separate regression problem is solved.  No
cells from other chemistries are added to training.  Outer held-out-cell CV is
nested with an inner CV used only for hyperparameter selection.

Models: mean baseline, Ridge, PLS, RBF Kernel Ridge, and MLP.
Default target: log10(cycle life).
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
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "models"
    / "inference_results"
    / "raw_v1"
    / "experimental_inference_raw100_all.csv"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "raw_curve_information"

OBS_FEATURES = [f"obs{i:03d}_feature" for i in range(1, 101)]
REPRESENTATIONS = ["states", "change"]
MODELS = ["ridge", "pls", "krr_rbf", "mlp"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--representations", nargs="+", choices=REPRESENTATIONS, default=REPRESENTATIONS)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--target", choices=["log10", "raw"], default="log10")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--random-state", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--min-cells",
        type=int,
        default=6,
        help="Minimum uncensored cells required to benchmark a population.",
    )
    args = p.parse_args()
    if args.n_jobs < 1:
        p.error("--n-jobs must be positive")
    if args.min_cells < 4:
        p.error("--min-cells must be at least 4")
    return args


def bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def population_label(s: pd.Series) -> pd.Series:
    # For this upper-bound diagnostic, keep every chemistry/family separate.
    # In particular PA/PBC/PD are NOT merged into POUCH: combining them would
    # make the nominally "within-chemistry" task harder than necessary.
    return s.astype(str)


def load_raw_inference(path: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Raw encoded inference file not found: {path}")

    d = pd.read_csv(path)
    required = {
        "cell_id",
        "chemistry",
        "curve_type",
        "cycle_life_efc",
        "cycle_life_censored",
        *OBS_FEATURES,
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
            "Duplicate cell_id/curve_type rows found; raw representations would be ambiguous. "
            f"Examples: {bad_dup.head().to_dict()}"
        )

    e0 = d[d.curve_type.eq("efc0")].set_index("cell_id")
    e50 = d[d.curve_type.eq("efc50")].set_index("cell_id")
    ids = e0.index.intersection(e50.index)
    if len(ids) == 0:
        raise RuntimeError("No cells have both efc0 and efc50 rows")
    e0 = e0.loc[ids]
    e50 = e50.loc[ids]

    x0 = e0[OBS_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    x50 = e50[OBS_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    meta_cols = ["chemistry", "cycle_life_efc", "cycle_life_censored"]
    for col in [
        "source_family",
        "source_chemistry",
        "direction",
        "temperature_C",
        "charge_c_rate",
        "discharge_c_rate",
        "soc_lower_pct",
        "soc_upper_pct",
        "inference_version",
    ]:
        if col in e50.columns:
            meta_cols.append(col)

    meta = e50[meta_cols].copy()
    meta.insert(0, "cell_id", meta.index.astype(str))
    meta.reset_index(drop=True, inplace=True)
    meta["cycle_life_efc"] = pd.to_numeric(meta["cycle_life_efc"], errors="coerce")
    meta["cycle_life_censored"] = bool_series(meta["cycle_life_censored"])
    meta["population"] = population_label(meta["chemistry"].astype(str))

    valid = (
        np.isfinite(meta["cycle_life_efc"].to_numpy(float))
        & (meta["cycle_life_efc"].to_numpy(float) > 0)
        & (~meta["cycle_life_censored"].to_numpy(bool))
        & np.isfinite(x0).all(axis=1)
        & np.isfinite(x50).all(axis=1)
    )
    meta = meta.loc[valid].reset_index(drop=True)
    x0 = x0[valid]
    x50 = x50[valid]

    reps = {
        "states": np.column_stack([x0, x50]),
        "change": np.column_stack([x0, x50 - x0]),
    }
    return meta, reps


def transform_target(y: np.ndarray, mode: str) -> np.ndarray:
    return np.log10(y) if mode == "log10" else np.asarray(y, float)


def inverse_target(y: np.ndarray, mode: str) -> np.ndarray:
    y = np.asarray(y, float)
    if mode == "log10":
        return np.power(10.0, np.clip(y, -6.0, 12.0))
    return np.maximum(y, 1e-9)


def outer_splits(n: int, seed: int):
    # Keep at least two cells per outer-training fold where possible.  Small
    # populations such as 25R therefore use 3-fold rather than unstable 5-fold.
    n_splits = min(5, max(2, n // 2))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.arange(n)))


def inner_splits(n: int, seed: int):
    if n < 4:
        return []
    n_splits = min(4, max(2, n // 2))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.arange(n)))


def param_grid(model: str, n_features: int, min_train: int, quick: bool) -> list[dict]:
    if model == "ridge":
        vals = [0.1, 10.0] if quick else [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        return [{"alpha": a} for a in vals]
    if model == "pls":
        vals = [1, 3] if quick else [1, 2, 3, 5, 8, 10, 15, 20]
        max_components = max(1, min(n_features, min_train - 1))
        return [{"n_components": c} for c in vals if c <= max_components]
    if model == "krr_rbf":
        alphas = [0.1, 1.0] if quick else [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        # StandardScaler makes gamma~1/n_features a natural central scale.
        mults = [1.0] if quick else [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
        return [
            {"alpha": a, "gamma": m / max(1, n_features)}
            for a in alphas
            for m in mults
        ]
    if model == "mlp":
        hidden = [(32,)] if quick else [(16,), (32,), (64,), (128,), (64, 32), (128, 64)]
        alphas = [1e-2] if quick else [1e-4, 1e-3, 1e-2, 1e-1]
        return [{"hidden_layer_sizes": h, "alpha": a} for h in hidden for a in alphas]
    raise KeyError(model)


def make_estimator(model: str, params: dict, seed: int):
    if model == "ridge":
        reg = Ridge(alpha=float(params["alpha"]))
    elif model == "pls":
        reg = PLSRegression(
            n_components=int(params["n_components"]),
            scale=False,
            max_iter=1000,
        )
    elif model == "krr_rbf":
        reg = KernelRidge(
            alpha=float(params["alpha"]),
            kernel="rbf",
            gamma=float(params["gamma"]),
        )
    elif model == "mlp":
        reg = MLPRegressor(
            hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
            alpha=float(params["alpha"]),
            solver="lbfgs",
            max_iter=4000,
            random_state=seed,
        )
    else:
        raise KeyError(model)
    return Pipeline([("scale", StandardScaler()), ("reg", reg)])


def as1d(x) -> np.ndarray:
    return np.asarray(x, float).reshape(-1)


def score_candidate(model, params, inner, X, y, seed) -> float:
    vals = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in inner:
            try:
                est = make_estimator(model, params, seed)
                est.fit(X[tr], y[tr])
                pred = as1d(est.predict(X[va]))
                if not np.isfinite(pred).all():
                    return np.inf
                vals.append(mean_squared_error(y[va], pred))
            except Exception:
                return np.inf
    return float(np.mean(vals)) if vals else np.inf


def select_params(model, inner, X, y, seed, n_jobs, quick) -> tuple[dict, float]:
    if not inner:
        # Only relevant for extremely small outer-training sets.  Use the first
        # regularized configuration rather than tuning on the outer test set.
        min_train = max(2, len(y) - 1)
        grid = param_grid(model, X.shape[1], min_train, quick)
        return grid[0], np.nan
    min_train = min(len(tr) for tr, _ in inner)
    grid = param_grid(model, X.shape[1], min_train, quick)
    scores = Parallel(n_jobs=n_jobs)(
        delayed(score_candidate)(model, params, inner, X, y, seed)
        for params in grid
    )
    best = int(np.argmin(scores))
    return grid[best], float(scores[best])


def metrics(y_raw, pred_raw, y_t, pred_t) -> dict:
    y_raw = np.asarray(y_raw, float)
    pred_raw = np.asarray(pred_raw, float)
    y_t = np.asarray(y_t, float)
    pred_t = np.asarray(pred_t, float)
    mask = np.isfinite(y_raw) & np.isfinite(pred_raw) & (y_raw > 0)
    yr, pr, yt, pt = y_raw[mask], pred_raw[mask], y_t[mask], pred_t[mask]
    if len(yr) == 0:
        return {k: np.nan for k in ["n", "mape", "mae", "rmse", "r2", "log_rmse", "log_r2", "spearman"]}
    # np.ptp avoids scipy ConstantInputWarning caused by tiny floating-point std.
    rho = (
        spearmanr(yr, pr).statistic
        if len(yr) >= 3 and np.ptp(yr) > 0 and np.ptp(pr) > 0
        else np.nan
    )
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


def run_population(
    meta_pop: pd.DataFrame,
    X: np.ndarray,
    population: str,
    representation: str,
    model: str,
    target_mode: str,
    seed: int,
    n_jobs: int,
    quick: bool,
):
    y_raw = meta_pop["cycle_life_efc"].to_numpy(float)
    y = transform_target(y_raw, target_mode)
    pred_rows, fold_rows, hp_rows = [], [], []

    for fold, (tr, te) in enumerate(outer_splits(len(meta_pop), seed)):
        if model == "dummy":
            est = DummyRegressor(strategy="mean")
            est.fit(X[tr], y[tr])
            pred_t = as1d(est.predict(X[te]))
            params = {"strategy": "mean"}
            inner_mse = np.nan
        else:
            inner = inner_splits(len(tr), seed + fold)
            params, inner_mse = select_params(
                model,
                inner,
                X[tr],
                y[tr],
                seed + fold,
                n_jobs,
                quick,
            )
            est = make_estimator(model, params, seed + fold)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(X[tr], y[tr])
            pred_t = as1d(est.predict(X[te]))

        pred_raw = inverse_target(pred_t, target_mode)
        m = metrics(y_raw[te], pred_raw, y[te], pred_t)
        fold_rows.append(
            {
                "population": population,
                "representation": representation,
                "model": model,
                "fold": fold,
                "n_train": len(tr),
                "n_test": len(te),
                "inner_mse": inner_mse,
                **m,
            }
        )
        hp_rows.append(
            {
                "population": population,
                "representation": representation,
                "model": model,
                "fold": fold,
                "selected_params": json.dumps(params, sort_keys=True),
                "inner_mse": inner_mse,
            }
        )
        for j, gi in enumerate(te):
            row = meta_pop.iloc[gi]
            pred_rows.append(
                {
                    "population": population,
                    "representation": representation,
                    "model": model,
                    "fold": fold,
                    "cell_id": row.cell_id,
                    "chemistry": row.chemistry,
                    "cycle_life_efc": y_raw[gi],
                    "prediction_efc": pred_raw[j],
                    "target_value": y[gi],
                    "prediction_target": pred_t[j],
                    "ape_pct": abs(pred_raw[j] - y_raw[gi]) / y_raw[gi] * 100.0,
                }
            )
    return pred_rows, fold_rows, hp_rows


def population_summary(pred: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    keys = ["population", "representation", "model"]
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


def representation_summary(pop_summary: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (rep, model), gsum in pop_summary.groupby(["representation", "model"], sort=True):
        gp = pred[(pred.representation == rep) & (pred.model == model)]
        pooled = metrics(
            gp.cycle_life_efc.to_numpy(float),
            gp.prediction_efc.to_numpy(float),
            gp.target_value.to_numpy(float),
            gp.prediction_target.to_numpy(float),
        )
        rows.append(
            {
                "representation": rep,
                "model": model,
                "n_populations": int(gsum.population.nunique()),
                "macro_population_mape": float(gsum.pooled_mape.mean()),
                "median_population_mape": float(gsum.pooled_mape.median()),
                "macro_population_log_r2": float(gsum.pooled_log_r2.mean()),
                "macro_population_spearman": float(gsum.pooled_spearman.mean()),
                **{f"pooled_all_cells_{k}": v for k, v in pooled.items()},
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    meta_all, representations_all = load_raw_inference(args.input)
    counts = meta_all.groupby("population").size().sort_index()
    eligible_pops = counts[counts >= args.min_cells].index.tolist()
    excluded_pops = counts[counts < args.min_cells].index.tolist()
    eligible_mask = meta_all.population.isin(eligible_pops).to_numpy()
    meta = meta_all.loc[eligible_mask].reset_index(drop=True)
    representations = {k: v[eligible_mask] for k, v in representations_all.items()}

    meta.to_csv(out / "analysis_cells.csv", index=False)
    counts.reset_index(name="n_uncensored_cells").to_csv(out / "cohort_counts_all.csv", index=False)
    meta.groupby("population").size().reset_index(name="n_cells").to_csv(
        out / "cohort_counts_used.csv", index=False
    )

    print(f"Loaded {len(meta)} eligible uncensored cells from {args.input}")
    print("\nCells used by population:\n" + meta.groupby("population").size().to_string())
    if excluded_pops:
        print(f"\nExcluded populations with < {args.min_cells} cells: {excluded_pops}")
    print("\nRepresentations:")
    print("  states = [x(EFC0), x(EFC50)]")
    print("  change = [x(EFC0), x(EFC50)-x(EFC0)]")
    print("Each population is trained and evaluated completely separately.")

    pred_path = out / "cell_predictions.csv"
    fold_path = out / "fold_metrics.csv"
    hp_path = out / "selected_hyperparameters.csv"

    all_pred, all_fold, all_hp = [], [], []
    completed: set[tuple[str, str, str]] = set()
    if args.resume and fold_path.exists():
        old_fold = pd.read_csv(fold_path)
        old_pred = pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame()
        old_hp = pd.read_csv(hp_path) if hp_path.exists() else pd.DataFrame()
        all_fold = old_fold.to_dict("records")
        all_pred = old_pred.to_dict("records")
        all_hp = old_hp.to_dict("records")
        completed = set(
            map(tuple, old_fold[["population", "representation", "model"]].drop_duplicates().to_numpy())
        )
        print(f"Resume: {len(completed)} completed tasks")

    tasks = []
    for pop in eligible_pops:
        for rep in args.representations:
            tasks.append((pop, rep, "dummy"))
            for model in args.models:
                tasks.append((pop, rep, model))

    for i, (pop, rep, model) in enumerate(tasks, 1):
        key = (pop, rep, model)
        if key in completed:
            print(f"[{i}/{len(tasks)}] SKIP {pop} {rep} {model}", flush=True)
            continue

        pop_idx = np.where(meta.population.to_numpy() == pop)[0]
        meta_pop = meta.iloc[pop_idx].reset_index(drop=True)
        X = representations[rep][pop_idx]
        print(f"[{i}/{len(tasks)}] {pop} {rep} {model} n={len(meta_pop)}", flush=True)
        pred, folds, hp = run_population(
            meta_pop,
            X,
            pop,
            rep,
            model,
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
    pop_summary = population_summary(pred_df, fold_df)
    rep_summary = representation_summary(pop_summary, pred_df)
    pop_summary.to_csv(out / "population_summary.csv", index=False)
    rep_summary.to_csv(out / "representation_summary.csv", index=False)

    run_summary = {
        "purpose": "within-chemistry upper-bound diagnostic for information in EFC0/EFC50 encoded curves",
        "input": str(args.input.expanduser().resolve()),
        "output_dir": str(out),
        "n_cells": int(len(meta)),
        "populations": eligible_pops,
        "excluded_populations": excluded_pops,
        "cells_by_population": {str(k): int(v) for k, v in meta.groupby("population").size().items()},
        "representations": {
            "states": "100-D EFC0 + 100-D EFC50",
            "change": "100-D EFC0 + signed 100-D (EFC50-EFC0)",
        },
        "models": ["dummy", *args.models],
        "target": args.target,
        "outer_validation": "separate KFold held-out-cell CV inside each population; no other populations in training",
        "inner_validation": "KFold only within the outer-training cells of the same population",
        "random_state": int(args.random_state),
        "min_cells": int(args.min_cells),
        "quick": bool(args.quick),
    }
    (out / "run_summary.json").write_text(json.dumps(run_summary, indent=2))

    best = (
        pop_summary[pop_summary.model.ne("dummy")]
        .sort_values("pooled_mape")
        .groupby(["population", "representation"], as_index=False)
        .first()
    )
    print("\nBest model per population / representation:")
    print(
        best[[
            "population",
            "representation",
            "model",
            "pooled_mape",
            "pooled_log_r2",
            "pooled_spearman",
        ]].to_string(index=False)
    )
    print("\nOverall representation summary:")
    print(rep_summary.sort_values("macro_population_mape").to_string(index=False))
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
