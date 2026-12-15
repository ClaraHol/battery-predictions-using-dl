#!/usr/bin/env python3
"""Final matched comparison of early-voltage lifetime representations.

This benchmark is designed to answer one narrow question:

    Does the physics inferencer add lifetime-predictive value beyond direct
    representations of the same EFC0/EFC50 voltage observations?

Representations
---------------
mlp_physics       14 MLP-derived physics features at EFC0 and EFC50.
nsf_physics       14 NSF-derived physics features at EFC0 and EFC50.
pca14             14 globally fitted PCA coordinates at EFC0 and EFC50.
embedded100       The paper-style 100-D radial voltage/time encoding.
voltage_duration  100 normalized voltage samples + normalized final duration.

The primary representation form is ``states``:

    [state(EFC0), state(EFC50)]

which preserves all information available in each representation.  Signed- and
absolute-change forms are available as diagnostics, but ``states`` is preferred
for the final information comparison because absolute change is itself
information-destroying.

Fairness controls
-----------------
* The exact INTERSECTION of usable cell IDs across all five representations is
  determined before any validation split is created.
* Lifetime, chemistry and operating-condition metadata are checked for
  consistency across files.
* Every representation uses the same outer and inner validation folds.
* Every representation uses the same model families and structurally identical
  hyperparameter grids.
* Conditions-only and chemistry-specific mean baselines are run once, rather
  than duplicated for every representation.

Validation
----------
within:
    Nested held-out-cell K-fold validation independently within each chemistry.
loco:
    Leave-one-chemistry-out validation.  Hyperparameters are selected using
    leave-one-training-chemistry-out inner folds.

Feature modes
-------------
representation:
    Representation only.
combined:
    Representation + [temperature, charge C-rate, discharge C-rate].
conditions:
    Conditions only (run once as a control).

Models
------
Ridge, PLS, RBF kernel ridge and RBF SVR, all with training-fold scaling and
nested hyperparameter selection.  A train-mean baseline is also reported.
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]

DEFAULT_MLP = PROJECT_ROOT / "models/inference_results/mlp_v3/experimental_inference_mlp3_all.csv"
DEFAULT_NSF = PROJECT_ROOT / "models/inference_results/nsf_v3_direct/experimental_inference_nsf3_all.csv"
DEFAULT_PCA = PROJECT_ROOT / "models/inference_results/pca_v1/experimental_inference_pca14_all.csv"
DEFAULT_EMBEDDED = PROJECT_ROOT / "models/inference_results/raw_v1/experimental_inference_raw100_all.csv"
DEFAULT_VD = PROJECT_ROOT / "models/inference_results/voltage_duration_v1/experimental_inference_voltage_duration101_all.csv"
DEFAULT_OUTPUT = SCRIPT_DIR / "final_representation_comparison"

CONDITION_COLUMNS = ["temperature_C", "charge_c_rate", "discharge_c_rate"]
MODELS = ["ridge", "pls", "krr_rbf", "svr_rbf"]
SCHEMES = ["within", "loco"]
FORMS = ["states", "signed_change", "abs_change"]

PHYSICAL_FEATURES = [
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
PCA_FEATURES = [f"pc{i:02d}_feature" for i in range(1, 15)]
EMBEDDED_FEATURES = [f"obs{i:03d}_feature" for i in range(1, 101)]
VD_FEATURES = [f"voltage{i:03d}_feature" for i in range(1, 101)] + ["duration_norm_feature"]

REP_SPECS = {
    "mlp_physics": ("mlp", PHYSICAL_FEATURES),
    "nsf_physics": ("nsf", PHYSICAL_FEATURES),
    "pca14": ("pca", PCA_FEATURES),
    "embedded100": ("embedded", EMBEDDED_FEATURES),
    "voltage_duration101": ("voltage_duration", VD_FEATURES),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mlp", type=Path, default=DEFAULT_MLP)
    p.add_argument("--nsf", type=Path, default=DEFAULT_NSF)
    p.add_argument("--pca", type=Path, default=DEFAULT_PCA)
    p.add_argument("--embedded", type=Path, default=DEFAULT_EMBEDDED)
    p.add_argument("--voltage-duration", type=Path, default=DEFAULT_VD)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--schemes", nargs="+", choices=SCHEMES, default=SCHEMES)
    p.add_argument("--form", choices=FORMS, default="states")
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--target", choices=["log10", "raw"], default="log10")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--random-state", type=int, default=0)
    p.add_argument("--min-cells", type=int, default=6)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--resume", action="store_true")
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


def as1d(x) -> np.ndarray:
    return np.asarray(x, float).reshape(-1)


def representation_form(x0: np.ndarray, x50: np.ndarray, form: str) -> np.ndarray:
    if form == "states":
        return np.column_stack([x0, x50])
    if form == "signed_change":
        return np.column_stack([x0, x50 - x0])
    if form == "abs_change":
        return np.column_stack([x0, np.abs(x50 - x0)])
    raise KeyError(form)


def read_two_state(path: Path, feature_cols: list[str], label: str):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} input: {path}")
    d = pd.read_csv(path)
    required = {
        "cell_id", "chemistry", "curve_type", "cycle_life_efc",
        "cycle_life_censored", *CONDITION_COLUMNS, *feature_cols,
    }
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"{label}: {path} missing columns {sorted(missing)}")

    d = d.copy()
    d["cell_id"] = d["cell_id"].astype(str)
    d["curve_type"] = d["curve_type"].astype(str).str.strip().str.lower()
    dup = d.groupby(["cell_id", "curve_type"]).size()
    bad = dup[dup > 1]
    if len(bad):
        raise ValueError(f"{label}: duplicate cell/curve rows, examples={bad.head().to_dict()}")

    e0 = d[d.curve_type.eq("efc0")].set_index("cell_id")
    e50 = d[d.curve_type.eq("efc50")].set_index("cell_id")
    ids = e0.index.intersection(e50.index)
    e0, e50 = e0.loc[ids], e50.loc[ids]

    x0 = e0[feature_cols].apply(pd.to_numeric, errors="coerce")
    x50 = e50[feature_cols].apply(pd.to_numeric, errors="coerce")

    meta_cols = ["chemistry", "cycle_life_efc", "cycle_life_censored", *CONDITION_COLUMNS]
    for c in ["source_family", "source_chemistry", "direction", "soc_lower_pct", "soc_upper_pct"]:
        if c in e50.columns:
            meta_cols.append(c)
    meta = e50[meta_cols].copy()
    meta["chemistry"] = meta["chemistry"].astype(str).str.strip().str.upper()
    meta["cycle_life_efc"] = pd.to_numeric(meta["cycle_life_efc"], errors="coerce")
    meta["cycle_life_censored"] = bool_series(meta["cycle_life_censored"])
    for c in CONDITION_COLUMNS:
        meta[c] = pd.to_numeric(meta[c], errors="coerce")

    valid = (
        np.isfinite(x0.to_numpy(float)).all(axis=1)
        & np.isfinite(x50.to_numpy(float)).all(axis=1)
        & np.isfinite(meta["cycle_life_efc"].to_numpy(float))
        & (meta["cycle_life_efc"].to_numpy(float) > 0)
        & (~meta["cycle_life_censored"].to_numpy(bool))
        & np.isfinite(meta[CONDITION_COLUMNS].to_numpy(float)).all(axis=1)
    )
    ids_valid = ids[valid]
    return {
        "path": path,
        "ids_all_paired": ids,
        "ids_valid": pd.Index(ids_valid),
        "meta": meta.loc[ids_valid].copy(),
        "x0": x0.loc[ids_valid].copy(),
        "x50": x50.loc[ids_valid].copy(),
        "dimension_per_state": len(feature_cols),
    }


def validate_metadata(reference, other, label: str, ids: pd.Index) -> None:
    a = reference["meta"].loc[ids]
    b = other["meta"].loc[ids]
    chem_bad = a["chemistry"].astype(str).to_numpy() != b["chemistry"].astype(str).to_numpy()
    if chem_bad.any():
        examples = ids[np.where(chem_bad)[0][:5]].tolist()
        raise ValueError(f"{label}: chemistry mismatch for common cells {examples}")

    ya = a["cycle_life_efc"].to_numpy(float)
    yb = b["cycle_life_efc"].to_numpy(float)
    life_bad = ~np.isclose(ya, yb, rtol=1e-8, atol=1e-8, equal_nan=False)
    if life_bad.any():
        examples = ids[np.where(life_bad)[0][:5]].tolist()
        raise ValueError(f"{label}: lifetime mismatch for common cells {examples}")

    ca = a[CONDITION_COLUMNS].to_numpy(float)
    cb = b[CONDITION_COLUMNS].to_numpy(float)
    cond_bad = ~np.isclose(ca, cb, rtol=1e-7, atol=1e-8, equal_nan=False)
    if cond_bad.any():
        rows = np.where(cond_bad.any(axis=1))[0][:5]
        examples = ids[rows].tolist()
        raise ValueError(f"{label}: operating-condition mismatch for common cells {examples}")


def load_matched_data(args):
    loaded = {
        "mlp_physics": read_two_state(args.mlp, PHYSICAL_FEATURES, "MLP"),
        "nsf_physics": read_two_state(args.nsf, PHYSICAL_FEATURES, "NSF"),
        "pca14": read_two_state(args.pca, PCA_FEATURES, "PCA"),
        "embedded100": read_two_state(args.embedded, EMBEDDED_FEATURES, "embedded raw"),
        "voltage_duration101": read_two_state(args.voltage_duration, VD_FEATURES, "voltage+duration"),
    }

    common = None
    for data in loaded.values():
        common = data["ids_valid"] if common is None else common.intersection(data["ids_valid"])
    common = pd.Index(sorted(common.astype(str)))
    if len(common) == 0:
        raise RuntimeError("No common valid cells across all five representations")

    reference = loaded["embedded100"]
    for name, data in loaded.items():
        if name != "embedded100":
            validate_metadata(reference, data, name, common)

    meta = reference["meta"].loc[common].copy()
    meta.insert(0, "cell_id", common.astype(str))
    meta.reset_index(drop=True, inplace=True)
    meta["population"] = meta["chemistry"].astype(str).str.strip().str.upper()

    representations = {}
    for name, data in loaded.items():
        x0 = data["x0"].loc[common].to_numpy(float)
        x50 = data["x50"].loc[common].to_numpy(float)
        representations[name] = representation_form(x0, x50, args.form)

    conditions = meta[CONDITION_COLUMNS].to_numpy(float)
    return meta, representations, conditions, loaded, common


def target_transform(y: np.ndarray, mode: str) -> np.ndarray:
    y = np.asarray(y, float)
    return np.log10(y) if mode == "log10" else y


def target_inverse(y: np.ndarray, mode: str) -> np.ndarray:
    y = np.asarray(y, float)
    if mode == "log10":
        return np.power(10.0, np.clip(y, -6.0, 12.0))
    return np.maximum(y, 1e-9)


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
        multipliers = [1.0] if quick else [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
        return [
            {"alpha": a, "gamma": m / max(1, n_features)}
            for a in alphas for m in multipliers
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


def within_outer(meta_pop: pd.DataFrame, seed: int):
    n = len(meta_pop)
    n_splits = min(5, max(2, n // 2))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n)))


def within_inner(n: int, seed: int):
    if n < 4:
        return []
    n_splits = min(4, max(2, n // 2))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n)))


def loco_inner(meta_train: pd.DataFrame):
    groups = meta_train["population"].astype(str).to_numpy()
    unique = sorted(np.unique(groups))
    splits = []
    idx = np.arange(len(meta_train))
    for held in unique:
        va = idx[groups == held]
        tr = idx[groups != held]
        if len(tr) and len(va):
            splits.append((tr, va))
    return splits


def candidate_score(model: str, params: dict, inner, X: np.ndarray, y: np.ndarray) -> float:
    vals = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in inner:
            try:
                est = make_estimator(model, params)
                est.fit(X[tr], y[tr])
                pred = as1d(est.predict(X[va]))
                if not np.isfinite(pred).all():
                    return np.inf
                vals.append(mean_squared_error(y[va], pred))
            except Exception:
                return np.inf
    return float(np.mean(vals)) if vals else np.inf


def select_params(model: str, inner, X: np.ndarray, y: np.ndarray, n_jobs: int, quick: bool):
    min_train = min(len(tr) for tr, _ in inner)
    grid = model_grid(model, X.shape[1], min_train, quick)
    scores = Parallel(n_jobs=n_jobs)(
        delayed(candidate_score)(model, params, inner, X, y) for params in grid
    )
    best = int(np.argmin(scores))
    return grid[best], float(scores[best])


def fit_predict(model: str, params: dict, Xtr, ytr, Xte):
    est = make_estimator(model, params)
    est.fit(Xtr, ytr)
    return as1d(est.predict(Xte))


def make_design(rep: np.ndarray | None, cond: np.ndarray, mode: str):
    if mode == "baseline":
        return np.zeros((len(cond), 1), dtype=float)
    if mode == "conditions":
        return cond
    if mode == "representation":
        return rep
    if mode == "combined":
        return np.column_stack([rep, cond])
    raise KeyError(mode)


def run_fold(meta_local, rep_local, cond_local, tr, te, scheme, heldout, fold,
             representation, feature_mode, model, target_mode, seed, n_jobs, quick):
    y_raw = meta_local["cycle_life_efc"].to_numpy(float)
    y = target_transform(y_raw, target_mode)
    X = make_design(rep_local, cond_local, feature_mode)

    if model == "dummy":
        est = DummyRegressor(strategy="mean")
        est.fit(X[tr], y[tr])
        pred_t = as1d(est.predict(X[te]))
        params, inner_mse = {"strategy": "mean"}, np.nan
    else:
        if scheme == "within":
            inner = within_inner(len(tr), seed + fold)
            # inner indices are relative to the outer-training subset
            Xtrain = X[tr]
            ytrain = y[tr]
        else:
            mt = meta_local.iloc[tr].reset_index(drop=True)
            inner = loco_inner(mt)
            Xtrain = X[tr]
            ytrain = y[tr]
        if len(inner) < 2:
            return [], [], []
        params, inner_mse = select_params(model, inner, Xtrain, ytrain, n_jobs, quick)
        pred_t = fit_predict(model, params, X[tr], y[tr], X[te])

    pred_raw = target_inverse(pred_t, target_mode)
    m = metrics(y_raw[te], pred_raw, y[te], pred_t)
    population = str(meta_local.iloc[te[0]]["population"]) if scheme == "within" else heldout
    fold_row = {
        "population": population, "scheme": scheme, "representation": representation,
        "feature_mode": feature_mode, "model": model, "fold": fold, "heldout": heldout,
        "n_train": len(tr), "n_test": len(te), "inner_mse": inner_mse, **m,
    }
    hp_row = {
        "population": population, "scheme": scheme, "representation": representation,
        "feature_mode": feature_mode, "model": model, "fold": fold, "heldout": heldout,
        "selected_params": json.dumps(params, sort_keys=True), "inner_mse": inner_mse,
    }
    pred_rows = []
    for j, gi in enumerate(te):
        r = meta_local.iloc[gi]
        pred_rows.append({
            "population": population, "scheme": scheme, "representation": representation,
            "feature_mode": feature_mode, "model": model, "fold": fold, "heldout": heldout,
            "cell_id": r.cell_id, "chemistry": r.chemistry,
            "temperature_C": r.temperature_C, "charge_c_rate": r.charge_c_rate,
            "discharge_c_rate": r.discharge_c_rate,
            "cycle_life_efc": y_raw[gi], "prediction_efc": pred_raw[j],
            "target_value": y[gi], "prediction_target": pred_t[j],
            "ape_pct": abs(pred_raw[j] - y_raw[gi]) / y_raw[gi] * 100.0,
        })
    return pred_rows, [fold_row], [hp_row]


def summarize_population(pred: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    keys = ["population", "scheme", "representation", "feature_mode", "model"]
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


def summarize_macro(pop: pd.DataFrame) -> pd.DataFrame:
    keys = ["scheme", "representation", "feature_mode", "model"]
    if pop.empty:
        return pd.DataFrame()
    return pop.groupby(keys).agg(
        n_populations=("population", "nunique"),
        macro_population_mape=("mape", "mean"),
        median_population_mape=("mape", "median"),
        macro_population_log_r2=("log_r2", "mean"),
        macro_population_spearman=("spearman", "mean"),
    ).reset_index()


def build_pairwise(summary: pd.DataFrame) -> pd.DataFrame:
    q = summary[summary["feature_mode"].isin(["representation", "combined"])].copy()
    if q.empty:
        return pd.DataFrame()
    piv = q.pivot_table(
        index=["scheme", "feature_mode", "model"],
        columns="representation", values="macro_population_mape", aggfunc="first"
    ).reset_index()
    for ref in ["mlp_physics", "nsf_physics", "embedded100"]:
        if ref in piv.columns:
            for rep in ["pca14", "embedded100", "voltage_duration101", "mlp_physics", "nsf_physics"]:
                if rep in piv.columns and rep != ref:
                    piv[f"{rep}_minus_{ref}_mape"] = piv[rep] - piv[ref]
    return piv


def main() -> None:
    args = parse_args()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    meta, reps, cond, loaded, common = load_matched_data(args)

    # Cohort/intersection audit.
    audit = []
    for name, data in loaded.items():
        audit.append({
            "representation": name,
            "path": str(data["path"]),
            "paired_cells_before_validity": int(len(data["ids_all_paired"])),
            "valid_uncensored_cells": int(len(data["ids_valid"])),
            "common_intersection_cells": int(len(common)),
            "dimension_per_state": int(data["dimension_per_state"]),
            "dimension_per_cell": int(reps[name].shape[1]),
        })
    pd.DataFrame(audit).to_csv(out / "cohort_intersection_audit.csv", index=False)

    counts = meta.groupby("population").size().rename("n_cells").reset_index()
    valid_pops = sorted(counts.loc[counts.n_cells >= args.min_cells, "population"].astype(str))
    use_mask = meta["population"].astype(str).isin(valid_pops).to_numpy()
    meta = meta.loc[use_mask].reset_index(drop=True)
    cond = cond[use_mask]
    reps = {k: v[use_mask] for k, v in reps.items()}
    counts = meta.groupby("population").size().rename("n_cells").reset_index()
    counts.to_csv(out / "cohort_counts_used.csv", index=False)
    meta.to_csv(out / "analysis_cells.csv", index=False)

    dims = [{"representation": k, "dimension": int(v.shape[1])} for k, v in reps.items()]
    pd.DataFrame(dims).to_csv(out / "representation_dimensions.csv", index=False)

    print(f"Common valid cohort: {len(meta)} cells across {len(valid_pops)} chemistries")
    print("Populations:", ", ".join(valid_pops))
    print("Representation form:", args.form)
    for k, v in reps.items():
        print(f"  {k:22s} {v.shape[1]:4d} D")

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
        completed = set(map(tuple, oldf[["population", "scheme", "representation", "feature_mode", "model"]].drop_duplicates().to_numpy()))
        print(f"Resume: {len(completed)} completed task groups")

    def persist():
        pd.DataFrame(all_pred).to_csv(pred_path, index=False)
        pd.DataFrame(all_fold).to_csv(fold_path, index=False)
        pd.DataFrame(all_hp).to_csv(hp_path, index=False)

    # WITHIN-CHEMISTRY tasks.
    if "within" in args.schemes:
        for pop in valid_pops:
            mask = meta.population.astype(str).eq(pop).to_numpy()
            mp = meta.loc[mask].reset_index(drop=True)
            cp = cond[mask]
            rp = {k: v[mask] for k, v in reps.items()}
            outer = within_outer(mp, args.random_state)

            task_defs = [("baseline", "baseline", "dummy", None)]
            task_defs += [("conditions", "conditions", m, None) for m in args.models]
            for rep_name in reps:
                for mode in ["representation", "combined"]:
                    for model in args.models:
                        task_defs.append((rep_name, mode, model, rep_name))

            for representation, mode, model, rep_name in task_defs:
                key = (pop, "within", representation, mode, model)
                if key in completed:
                    continue
                for fold, (tr, te) in enumerate(outer):
                    rep_arr = rp[rep_name] if rep_name is not None else np.zeros((len(mp), 1))
                    pr, fr, hr = run_fold(
                        mp, rep_arr, cp, tr, te, "within", f"fold_{fold}", fold,
                        representation, mode, model, args.target,
                        args.random_state, args.n_jobs, args.quick,
                    )
                    all_pred += pr; all_fold += fr; all_hp += hr
                persist()
                print(f"WITHIN {pop:8s} {representation:22s} {mode:14s} {model}", flush=True)

    # LOCO tasks: one outer fold per held-out chemistry.
    if "loco" in args.schemes:
        for heldout in valid_pops:
            te = np.where(meta.population.astype(str).eq(heldout).to_numpy())[0]
            tr = np.where(~meta.population.astype(str).eq(heldout).to_numpy())[0]
            if len(te) == 0 or len(tr) == 0:
                continue
            task_defs = [("baseline", "baseline", "dummy", None)]
            task_defs += [("conditions", "conditions", m, None) for m in args.models]
            for rep_name in reps:
                for mode in ["representation", "combined"]:
                    for model in args.models:
                        task_defs.append((rep_name, mode, model, rep_name))

            for representation, mode, model, rep_name in task_defs:
                key = (heldout, "loco", representation, mode, model)
                if key in completed:
                    continue
                rep_arr = reps[rep_name] if rep_name is not None else np.zeros((len(meta), 1))
                pr, fr, hr = run_fold(
                    meta, rep_arr, cond, tr, te, "loco", heldout, 0,
                    representation, mode, model, args.target,
                    args.random_state, args.n_jobs, args.quick,
                )
                all_pred += pr; all_fold += fr; all_hp += hr
                persist()
                print(f"LOCO   {heldout:8s} {representation:22s} {mode:14s} {model}", flush=True)

    pred_df = pd.DataFrame(all_pred)
    fold_df = pd.DataFrame(all_fold)
    pop_summary = summarize_population(pred_df, fold_df)
    rep_summary = summarize_macro(pop_summary)
    pop_summary.to_csv(out / "population_summary.csv", index=False)
    rep_summary.to_csv(out / "representation_summary.csv", index=False)

    if not rep_summary.empty:
        best = (
            rep_summary.sort_values("macro_population_mape")
            .groupby(["scheme", "representation", "feature_mode"], as_index=False)
            .first()
        )
        best.to_csv(out / "best_by_representation.csv", index=False)
        pairwise = build_pairwise(rep_summary)
        pairwise.to_csv(out / "paired_representation_deltas.csv", index=False)
        print("\nBest model per scheme/representation/mode:")
        print(best[[
            "scheme", "representation", "feature_mode", "model",
            "macro_population_mape", "median_population_mape",
            "macro_population_spearman",
        ]].to_string(index=False))

    run_summary = {
        "purpose": "final matched comparison of inferred, PCA, paper-embedded raw, and voltage+duration representations",
        "representation_form": args.form,
        "schemes": args.schemes,
        "models": args.models,
        "target": args.target,
        "conditions": CONDITION_COLUMNS,
        "common_intersection_cells_before_min_population_filter": int(len(common)),
        "analysis_cells": int(len(meta)),
        "populations": valid_pops,
        "validation": {
            "within": "nested held-out-cell K-fold independently within chemistry",
            "loco": "leave-one-chemistry-out; inner tuning leaves one training chemistry out",
        },
        "input_paths": {
            "mlp_physics": str(args.mlp.expanduser().resolve()),
            "nsf_physics": str(args.nsf.expanduser().resolve()),
            "pca14": str(args.pca.expanduser().resolve()),
            "embedded100": str(args.embedded.expanduser().resolve()),
            "voltage_duration101": str(args.voltage_duration.expanduser().resolve()),
        },
        "physical_features": PHYSICAL_FEATURES,
        "notes": [
            "All representations are evaluated on the exact same valid cell intersection.",
            "The primary states form preserves both EFC0 and EFC50 states without an absolute-difference transform.",
            "Conditions-only is evaluated once as a common control.",
        ],
    }
    (out / "run_summary.json").write_text(json.dumps(run_summary, indent=2))
    print(f"\nSaved final comparison to {out}")


if __name__ == "__main__":
    main()
