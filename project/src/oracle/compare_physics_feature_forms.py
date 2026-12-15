#!/usr/bin/env python3
"""Controlled diagnostic for MLP3/NSF3 physical-feature construction.

Purpose
-------
Reconcile the large difference between earlier and later LOCO MAPE results by
changing *only* the way the two physical states are assembled into the 28-D
regression input.

The two tested forms are:

    states:
        [f(EFC0), f(EFC50)]

    paper:
        [f(EFC50), abs(f(EFC50) - f(EFC0))]

The second form matches the downstream physical representation used by the
released Discovery Learning Oracle code.  Importantly, it is NOT the same as
the ``abs_change`` diagnostic in ``benchmark_final_representation_comparison``
(which is [f0, abs(f50-f0)]).

Fairness controls
-----------------
* MLP3 and NSF3 are restricted to the exact same cell IDs.
* By default, the script tries to use the final matched benchmark's
  ``analysis_cells.csv``.  This is the preferred route because it reproduces
  the 280-cell cohort used for the PCA/raw/physics comparison.
* Alternatively, the 280-cell cohort can be rebuilt from the same five source
  files used by the final benchmark.
* Same lifetime target, chemistry labels, outer folds, inner folds, scaling,
  hyperparameter grids, and scoring are used for all four source/form pairs.
* Hyperparameters are selected using training data only.

Models
------
Only the two regressors needed for this diagnostic are included:
* Ridge
* RBF-SVR

Their grids and scaling match the final representation benchmark.

Outputs
-------
cell_predictions.csv
fold_metrics.csv
selected_hyperparameters.csv
summary.csv
paired_form_deltas.csv
cohort_audit.csv
run_summary.json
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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


SCRIPT_DIR = Path(__file__).resolve().parent
# Keep the same project-root convention as benchmark_final_representation_comparison.py.
PROJECT_ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 else SCRIPT_DIR

DEFAULT_MLP = PROJECT_ROOT / "models/inference_results/mlp_v3/experimental_inference_mlp3_all.csv"
DEFAULT_NSF = PROJECT_ROOT / "models/inference_results/nsf_v3_direct/experimental_inference_nsf3_all.csv"
DEFAULT_PCA = PROJECT_ROOT / "models/inference_results/pca_v1/experimental_inference_pca14_all.csv"
DEFAULT_EMBEDDED = PROJECT_ROOT / "models/inference_results/raw_v1/experimental_inference_raw100_all.csv"
DEFAULT_VD = PROJECT_ROOT / "models/inference_results/voltage_duration_v1/experimental_inference_voltage_duration101_all.csv"
DEFAULT_OUTPUT = SCRIPT_DIR / "physics_feature_form_diagnostic"

CONDITION_COLUMNS = ["temperature_C", "charge_c_rate", "discharge_c_rate"]
MODELS = ["ridge", "svr_rbf"]
SCHEMES = ["within", "loco"]
FORMS = ["states", "paper"]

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mlp", type=Path, default=DEFAULT_MLP)
    p.add_argument("--nsf", type=Path, default=DEFAULT_NSF)

    # Preferred way to reproduce the exact 280-cell final-comparison cohort.
    p.add_argument(
        "--cohort-file",
        type=Path,
        default=None,
        help="CSV containing a cell_id column, preferably the analysis_cells.csv from the final matched benchmark.",
    )

    # If --cohort-file is omitted, these are used to rebuild the same five-way
    # valid-cell intersection as the final benchmark.
    p.add_argument("--pca", type=Path, default=DEFAULT_PCA)
    p.add_argument("--embedded", type=Path, default=DEFAULT_EMBEDDED)
    p.add_argument("--voltage-duration", type=Path, default=DEFAULT_VD)

    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--schemes", nargs="+", choices=SCHEMES, default=SCHEMES)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--targets", nargs="+", choices=["log10", "raw"], default=["log10", "raw"])
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--random-state", type=int, default=0)
    p.add_argument("--min-cells", type=int, default=6)
    p.add_argument("--quick", action="store_true")
    p.add_argument(
        "--allow-mlp-nsf-only-cohort",
        action="store_true",
        help=(
            "Fallback/debug option. If no cohort file and auxiliary representation files are unavailable, "
            "use the MLP/NSF common valid cohort. This will usually be 281 rather than the final 280 cells."
        ),
    )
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

    meta = e50[["chemistry", "cycle_life_efc", "cycle_life_censored", *CONDITION_COLUMNS]].copy()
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
    ids_valid = pd.Index(ids[valid].astype(str))

    return {
        "path": path,
        "ids_all_paired": pd.Index(ids.astype(str)),
        "ids_valid": ids_valid,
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


def physical_form(x0: np.ndarray, x50: np.ndarray, form: str) -> np.ndarray:
    if form == "states":
        return np.column_stack([x0, x50])
    if form == "paper":
        return np.column_stack([x50, np.abs(x50 - x0)])
    raise KeyError(form)


def load_cohort_ids(args, mlp, nsf) -> tuple[pd.Index, str, list[dict]]:
    """Return exact cohort IDs and an audit trail."""
    audit = [
        {
            "source": "mlp_physics",
            "path": str(mlp["path"]),
            "paired_cells": len(mlp["ids_all_paired"]),
            "valid_cells": len(mlp["ids_valid"]),
        },
        {
            "source": "nsf_physics",
            "path": str(nsf["path"]),
            "paired_cells": len(nsf["ids_all_paired"]),
            "valid_cells": len(nsf["ids_valid"]),
        },
    ]

    physical_common = mlp["ids_valid"].intersection(nsf["ids_valid"])

    if args.cohort_file is not None:
        cohort_path = args.cohort_file.expanduser().resolve()
        if not cohort_path.is_file():
            raise FileNotFoundError(f"Cohort file not found: {cohort_path}")
        c = pd.read_csv(cohort_path)
        if "cell_id" not in c.columns:
            raise ValueError(f"Cohort file {cohort_path} does not contain a cell_id column")
        ids = pd.Index(c["cell_id"].astype(str).drop_duplicates())
        missing = ids.difference(physical_common)
        if len(missing):
            raise ValueError(
                f"Cohort file contains {len(missing)} cells not valid in both MLP/NSF; examples={missing[:5].tolist()}"
            )
        source = f"cohort_file:{cohort_path}"
        audit.append({
            "source": "requested_cohort",
            "path": str(cohort_path),
            "paired_cells": len(ids),
            "valid_cells": len(ids),
        })
        return pd.Index(sorted(ids.astype(str))), source, audit

    # Rebuild the exact five-way final-benchmark intersection if possible.
    aux_specs = [
        ("pca14", args.pca, PCA_FEATURES),
        ("embedded100", args.embedded, EMBEDDED_FEATURES),
        ("voltage_duration101", args.voltage_duration, VD_FEATURES),
    ]
    if all(Path(p).expanduser().is_file() for _, p, _ in aux_specs):
        common = physical_common
        for label, path, features in aux_specs:
            data = read_two_state(path, features, label)
            audit.append({
                "source": label,
                "path": str(data["path"]),
                "paired_cells": len(data["ids_all_paired"]),
                "valid_cells": len(data["ids_valid"]),
            })
            common = common.intersection(data["ids_valid"])
        return pd.Index(sorted(common.astype(str))), "rebuilt_five_way_intersection", audit

    if args.allow_mlp_nsf_only_cohort:
        warnings.warn(
            "Using MLP/NSF-only common cohort because no --cohort-file was supplied and auxiliary "
            "representation files were unavailable. This is NOT guaranteed to be the final 280-cell cohort."
        )
        return pd.Index(sorted(physical_common.astype(str))), "mlp_nsf_only_fallback", audit

    missing_aux = [str(Path(p).expanduser()) for _, p, _ in aux_specs if not Path(p).expanduser().is_file()]
    raise FileNotFoundError(
        "Cannot reproduce the exact final matched cohort. Supply --cohort-file pointing to the final "
        "benchmark analysis_cells.csv, or make the PCA/raw/voltage-duration files available. "
        f"Missing auxiliary files: {missing_aux}"
    )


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


def model_grid(model: str, n_features: int, quick: bool) -> list[dict]:
    if model == "ridge":
        vals = [0.1, 10.0] if quick else [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        return [{"alpha": v} for v in vals]
    if model == "svr_rbf":
        cs = [1.0, 10.0] if quick else [0.1, 1.0, 10.0, 100.0]
        eps = [0.05, 0.1] if quick else [0.02, 0.05, 0.1, 0.2]
        gammas = ["scale"] if quick else ["scale", 0.1 / max(1, n_features), 1.0 / max(1, n_features)]
        return [{"C": c, "epsilon": e, "gamma": g} for c in cs for e in eps for g in gammas]
    raise KeyError(model)


def make_estimator(model: str, params: dict):
    if model == "ridge":
        reg = Ridge(alpha=float(params["alpha"]))
    elif model == "svr_rbf":
        reg = SVR(
            kernel="rbf",
            C=float(params["C"]),
            epsilon=float(params["epsilon"]),
            gamma=params["gamma"],
        )
    else:
        raise KeyError(model)
    return Pipeline([("scale", StandardScaler()), ("reg", reg)])


def within_outer(n: int, seed: int):
    n_splits = min(5, max(2, n // 2))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n)))


def within_inner(n: int, seed: int):
    if n < 4:
        return []
    n_splits = min(4, max(2, n // 2))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n)))


def loco_inner(populations: np.ndarray):
    groups = np.asarray(populations, str)
    idx = np.arange(len(groups))
    splits = []
    for held in sorted(np.unique(groups)):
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
    grid = model_grid(model, X.shape[1], quick)
    scores = Parallel(n_jobs=n_jobs)(
        delayed(candidate_score)(model, params, inner, X, y) for params in grid
    )
    best = int(np.argmin(scores))
    return grid[best], float(scores[best])


def fit_predict(model: str, params: dict, Xtr, ytr, Xte):
    est = make_estimator(model, params)
    est.fit(Xtr, ytr)
    return as1d(est.predict(Xte))


def run_one_outer_fold(
    *,
    meta: pd.DataFrame,
    X: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    source: str,
    form: str,
    model: str,
    scheme: str,
    population: str,
    fold: int,
    target_mode: str,
    seed: int,
    n_jobs: int,
    quick: bool,
):
    y_raw = meta["cycle_life_efc"].to_numpy(float)
    y = target_transform(y_raw, target_mode)

    Xtr = X[train_idx]
    ytr = y[train_idx]

    if scheme == "within":
        inner_local = within_inner(len(train_idx), seed + fold)
    elif scheme == "loco":
        inner_local = loco_inner(meta.iloc[train_idx]["population"].astype(str).to_numpy())
    else:
        raise KeyError(scheme)

    if not inner_local:
        raise RuntimeError(f"No inner folds for {scheme=} {population=}")

    params, inner_mse = select_params(model, inner_local, Xtr, ytr, n_jobs, quick)
    pred_t = fit_predict(model, params, Xtr, ytr, X[test_idx])
    pred_raw = target_inverse(pred_t, target_mode)

    m = metrics(y_raw[test_idx], pred_raw, y[test_idx], pred_t)
    fold_row = {
        "population": population,
        "scheme": scheme,
        "source": source,
        "form": form,
        "model": model,
        "target_mode": target_mode,
        "fold": fold,
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "inner_mse": inner_mse,
        **m,
    }
    hp_row = {
        "population": population,
        "scheme": scheme,
        "source": source,
        "form": form,
        "model": model,
        "target_mode": target_mode,
        "fold": fold,
        "inner_mse": inner_mse,
        "params_json": json.dumps(params, sort_keys=True),
    }

    pred_rows = []
    for j, gi in enumerate(test_idx):
        pred_rows.append({
            "cell_id": meta.iloc[gi]["cell_id"],
            "population": population,
            "chemistry": meta.iloc[gi]["population"],
            "scheme": scheme,
            "source": source,
            "form": form,
            "model": model,
            "target_mode": target_mode,
            "fold": fold,
            "cycle_life_efc": y_raw[gi],
            "prediction_efc": pred_raw[j],
            "target_value": y[gi],
            "prediction_target": pred_t[j],
            "ape_percent": abs(pred_raw[j] - y_raw[gi]) / y_raw[gi] * 100.0,
        })

    return pred_rows, [fold_row], [hp_row]


def summarize_predictions(pred: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["scheme", "source", "form", "model", "target_mode"]

    for key, g in pred.groupby(keys, sort=True):
        m = metrics(
            g["cycle_life_efc"].to_numpy(float),
            g["prediction_efc"].to_numpy(float),
            g["target_value"].to_numpy(float),
            g["prediction_target"].to_numpy(float),
        )
        row = dict(zip(keys, key))
        row.update({f"pooled_{k}": v for k, v in m.items()})

        fg = folds
        for c, v in row.items():
            if c in keys:
                fg = fg[fg[c].eq(v)]

        # Primary quantity: equal-weight macro mean across held-out chemistries.
        # For within-chemistry, first aggregate all outer folds within each chemistry.
        pop_metrics = []
        for pop, pg in g.groupby("population", sort=True):
            pm = metrics(
                pg["cycle_life_efc"].to_numpy(float),
                pg["prediction_efc"].to_numpy(float),
                pg["target_value"].to_numpy(float),
                pg["prediction_target"].to_numpy(float),
            )
            pop_metrics.append((pop, pm))

        row["n_populations"] = len(pop_metrics)
        for metric_name in ["mape", "mae", "rmse", "r2", "log_r2", "spearman"]:
            vals = np.asarray([pm[metric_name] for _, pm in pop_metrics], float)
            row[f"macro_population_{metric_name}"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            row[f"median_population_{metric_name}"] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else np.nan

        rows.append(row)

    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def build_form_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "macro_population_mape",
        "macro_population_mae",
        "macro_population_r2",
        "macro_population_log_r2",
        "macro_population_spearman",
    ]
    q = summary.pivot_table(
        index=["scheme", "source", "model", "target_mode"],
        columns="form",
        values=metric_cols,
        aggfunc="first",
    )
    if q.empty:
        return pd.DataFrame()

    out = q.copy()
    out.columns = [f"{metric}_{form}" for metric, form in out.columns]
    out = out.reset_index()
    for metric in metric_cols:
        a = f"{metric}_states"
        b = f"{metric}_paper"
        if a in out.columns and b in out.columns:
            out[f"paper_minus_states_{metric}"] = out[b] - out[a]
    return out


def main() -> None:
    args = parse_args()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    mlp = read_two_state(args.mlp, PHYSICAL_FEATURES, "MLP3")
    nsf = read_two_state(args.nsf, PHYSICAL_FEATURES, "NSF3")

    physical_common = mlp["ids_valid"].intersection(nsf["ids_valid"])
    validate_metadata(mlp, nsf, "MLP/NSF", physical_common)

    cohort_ids, cohort_source, audit = load_cohort_ids(args, mlp, nsf)
    validate_metadata(mlp, nsf, "MLP/NSF", cohort_ids)

    meta = mlp["meta"].loc[cohort_ids].copy()
    meta.insert(0, "cell_id", cohort_ids.astype(str))
    meta.reset_index(drop=True, inplace=True)
    meta["population"] = meta["chemistry"].astype(str).str.strip().str.upper()

    # Match the final benchmark's min-population filter exactly.
    counts = meta.groupby("population").size().rename("n_cells").reset_index()
    valid_pops = sorted(counts.loc[counts.n_cells >= args.min_cells, "population"].astype(str))
    keep = meta["population"].isin(valid_pops).to_numpy()
    meta = meta.loc[keep].reset_index(drop=True)
    cohort_ids = pd.Index(meta["cell_id"].astype(str))

    # Reindex both sources after filtering.
    arrays = {}
    for source, data in [("MLP3", mlp), ("NSF3", nsf)]:
        x0 = data["x0"].loc[cohort_ids].to_numpy(float)
        x50 = data["x50"].loc[cohort_ids].to_numpy(float)
        arrays[(source, "states")] = physical_form(x0, x50, "states")
        arrays[(source, "paper")] = physical_form(x0, x50, "paper")

    counts = meta.groupby("population").size().rename("n_cells").reset_index()
    counts.to_csv(out / "cohort_counts_used.csv", index=False)
    meta.to_csv(out / "analysis_cells.csv", index=False)

    for row in audit:
        row["final_analysis_cells"] = len(meta)
        row["cohort_source"] = cohort_source
    pd.DataFrame(audit).to_csv(out / "cohort_audit.csv", index=False)

    print(f"Cohort source: {cohort_source}")
    print(f"Analysis cohort: {len(meta)} cells across {len(valid_pops)} chemistries")
    print(counts.to_string(index=False))
    print(f"Targets: {', '.join(args.targets)}")
    print(f"Models: {', '.join(args.models)}")
    print("Forms: states=[f0,f50], paper=[f50,abs(f50-f0)]")

    all_pred, all_fold, all_hp = [], [], []

    # Within-chemistry: same deterministic outer and inner fold construction as
    # the final matched representation benchmark.
    if "within" in args.schemes:
        for pop in valid_pops:
            idx_global = np.where(meta["population"].eq(pop).to_numpy())[0]
            outer_local = within_outer(len(idx_global), args.random_state)
            for source in ["MLP3", "NSF3"]:
                for form in FORMS:
                    X_all = arrays[(source, form)]
                    X_pop = X_all[idx_global]
                    # run_one_outer_fold expects indices in the passed meta/X space.
                    meta_pop = meta.iloc[idx_global].reset_index(drop=True)
                    for model in args.models:
                        for target_mode in args.targets:
                            for fold, (tr, te) in enumerate(outer_local):
                                pr, fr, hr = run_one_outer_fold(
                                    meta=meta_pop,
                                    X=X_pop,
                                    train_idx=np.asarray(tr),
                                    test_idx=np.asarray(te),
                                    source=source,
                                    form=form,
                                    model=model,
                                    scheme="within",
                                    population=pop,
                                    fold=fold,
                                    target_mode=target_mode,
                                    seed=args.random_state,
                                    n_jobs=args.n_jobs,
                                    quick=args.quick,
                                )
                                all_pred += pr; all_fold += fr; all_hp += hr
                            print(f"WITHIN {pop:8s} {source:4s} {form:6s} {model:7s} {target_mode}", flush=True)

    # LOCO: same train/test membership for all source/form/model combinations;
    # inner tuning leaves one training chemistry out at a time.
    if "loco" in args.schemes:
        for heldout in valid_pops:
            te = np.where(meta["population"].eq(heldout).to_numpy())[0]
            tr = np.where(~meta["population"].eq(heldout).to_numpy())[0]
            for source in ["MLP3", "NSF3"]:
                for form in FORMS:
                    X = arrays[(source, form)]
                    for model in args.models:
                        for target_mode in args.targets:
                            pr, fr, hr = run_one_outer_fold(
                                meta=meta,
                                X=X,
                                train_idx=tr,
                                test_idx=te,
                                source=source,
                                form=form,
                                model=model,
                                scheme="loco",
                                population=heldout,
                                fold=0,
                                target_mode=target_mode,
                                seed=args.random_state,
                                n_jobs=args.n_jobs,
                                quick=args.quick,
                            )
                            all_pred += pr; all_fold += fr; all_hp += hr
                            print(f"LOCO   {heldout:8s} {source:4s} {form:6s} {model:7s} {target_mode}", flush=True)

    pred_df = pd.DataFrame(all_pred)
    fold_df = pd.DataFrame(all_fold)
    hp_df = pd.DataFrame(all_hp)

    pred_df.to_csv(out / "cell_predictions.csv", index=False)
    fold_df.to_csv(out / "fold_metrics.csv", index=False)
    hp_df.to_csv(out / "selected_hyperparameters.csv", index=False)

    summary = summarize_predictions(pred_df, fold_df)
    summary.to_csv(out / "summary.csv", index=False)

    deltas = build_form_deltas(summary)
    deltas.to_csv(out / "paired_form_deltas.csv", index=False)

    run_summary = {
        "purpose": "controlled MLP3/NSF3 physical-feature-form diagnostic",
        "cohort_source": cohort_source,
        "analysis_cells": int(len(meta)),
        "populations": valid_pops,
        "population_counts": {str(r.population): int(r.n_cells) for r in counts.itertuples(index=False)},
        "forms": {
            "states": "[f(EFC0), f(EFC50)]",
            "paper": "[f(EFC50), abs(f(EFC50)-f(EFC0))]",
        },
        "models": args.models,
        "schemes": args.schemes,
        "targets": args.targets,
        "validation": {
            "within": "nested K-fold within each chemistry; same deterministic folds for all source/form pairs",
            "loco": "leave-one-chemistry-out; inner hyperparameter tuning leaves one training chemistry out",
        },
        "model_grids": {
            "ridge_alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0] if not args.quick else [0.1, 10.0],
            "svr_C": [0.1, 1.0, 10.0, 100.0] if not args.quick else [1.0, 10.0],
            "svr_epsilon": [0.02, 0.05, 0.1, 0.2] if not args.quick else [0.05, 0.1],
            "svr_gamma": "scale, 0.1/n_features, 1.0/n_features" if not args.quick else "scale",
        },
        "inputs": {
            "mlp": str(args.mlp.expanduser().resolve()),
            "nsf": str(args.nsf.expanduser().resolve()),
            "cohort_file": str(args.cohort_file.expanduser().resolve()) if args.cohort_file else None,
        },
        "notes": [
            "The paper form is [f50, abs(f50-f0)], not the benchmark's previous [f0, abs(f50-f0)] diagnostic.",
            "All MLP3/NSF3 source/form pairs use identical cells, folds, target transform, scaling, and hyperparameter grids.",
            "Macro population MAPE gives equal weight to each chemistry and is the primary comparison metric.",
        ],
    }
    (out / "run_summary.json").write_text(json.dumps(run_summary, indent=2))

    cols = [
        "scheme", "source", "form", "model", "target_mode", "n_populations",
        "macro_population_mape", "median_population_mape",
        "macro_population_log_r2", "macro_population_spearman",
    ]
    print("\nControlled comparison:")
    print(summary[cols].sort_values(["scheme", "target_mode", "model", "source", "form"]).to_string(index=False))

    if not deltas.empty:
        delta_cols = [c for c in deltas.columns if c in ["scheme", "source", "model", "target_mode"] or "mape" in c]
        print("\nPaper form minus states form (negative MAPE delta = paper form is better):")
        print(deltas[delta_cols].to_string(index=False))

    print(f"\nSaved diagnostic outputs to {out}")


if __name__ == "__main__":
    main()
