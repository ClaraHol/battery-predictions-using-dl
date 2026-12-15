#!/usr/bin/env python3
"""Simple leave-one-chemistry-out regression for MLP-v3 and NSF-v3 features.

This is a control experiment for the Oracle LOCO test.  It asks whether the
inferred physical representation itself transfers to a completely unseen
chemistry when the Oracle's condition->coefficient SVR layer is removed.

For every held-out chemistry and inference source (MLP / NSF), the script fits
regularized linear models to log cycle life using the same ElasticNet family
and search grid as the earlier simple-regression analysis.

Evaluated input sets:
  * efc50: EFC50 physical features only (14)
  * abs_change: abs(EFC50 - EFC0) only (14)
  * physics_full: EFC50 + abs change (28)
  * condition_only: temperature + charge/discharge C-rate (3)
  * physics_full_plus_condition: 28 physics + 3 conditions

By default MLP and NSF are restricted to their common usable cells so that the
comparison is paired.  Use --allow-different-cells to evaluate each source on
all of its available cells instead.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import OracleConfig
from .data import feature_columns, prepare_oracle_table
from .run_loco import _physics_ood_table


DEFAULT_L1_RATIOS = (0.05, 0.25, 0.5, 0.75, 0.95)
DEFAULT_ALPHA_GRID = np.logspace(-3, 0.7, 25)
CONDITION_COLUMNS = (
    "condition_temperature_C",
    "condition_charge_c_rate",
    "condition_discharge_c_rate",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Leave-one-chemistry-out ElasticNet regression for MLP and NSF features"
    )
    p.add_argument("mlp_csv", type=Path, help="MLP-v3 inference CSV")
    p.add_argument("nsf_csv", type=Path, help="NSF-v3 inference CSV")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--temperature-col", default="temperature_C")
    p.add_argument("--charge-rate-col", default="charge_c_rate")
    p.add_argument("--discharge-rate-col", default="discharge_c_rate")
    p.add_argument("--target-col", default="cycle_life_efc")
    p.add_argument("--censored-col", default="cycle_life_censored")
    p.add_argument("--include-censored", action="store_true")
    p.add_argument(
        "--allow-different-cells",
        action="store_true",
        help="Do not restrict MLP/NSF to the common chemistry+cell_id population",
    )
    p.add_argument(
        "--chemistries",
        nargs="+",
        default=None,
        help="Optional subset of chemistry holdouts (default: all common chemistries)",
    )
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--max-iter", type=int, default=30000)
    p.add_argument("--tol", type=float, default=2e-5)
    return p.parse_args()


def _prepare(path: Path, args: argparse.Namespace, source: str) -> pd.DataFrame:
    # Match the current Oracle LOCO population: >=70 EFC and uncensored by default.
    config = OracleConfig(
        normalization_mode="train_only",
        drop_censored=not args.include_censored,
    )
    table = prepare_oracle_table(
        path,
        config,
        temperature_col=args.temperature_col,
        charge_rate_col=args.charge_rate_col,
        discharge_rate_col=args.discharge_rate_col,
        target_col=args.target_col,
        censored_col=args.censored_col,
    )
    table["inference_source"] = source

    # Carry the same prior-support diagnostics as the Oracle LOCO run when available.
    ood = _physics_ood_table(path)
    table = table.merge(ood, on="cell_id", how="left", suffixes=("", "_ood"))
    return table


def _common_population(mlp: pd.DataFrame, nsf: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = ["chemistry", "cell_id"]
    common = mlp[key].drop_duplicates().merge(nsf[key].drop_duplicates(), on=key, how="inner")
    if common.empty:
        raise RuntimeError("MLP and NSF have no common chemistry+cell_id rows")

    mlp2 = mlp.merge(common, on=key, how="inner")
    nsf2 = nsf.merge(common, on=key, how="inner")

    # Validate that the paired labels agree.  A disagreement would invalidate a
    # direct MLP-vs-NSF comparison and should not be hidden by averaging.
    paired = mlp2[key + [target_col]].merge(
        nsf2[key + [target_col]], on=key, suffixes=("_mlp", "_nsf")
    )
    a = pd.to_numeric(paired[f"{target_col}_mlp"], errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(paired[f"{target_col}_nsf"], errors="coerce").to_numpy(dtype=float)
    if not np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True):
        n_bad = int(np.sum(~np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)))
        raise ValueError(f"MLP/NSF lifetime labels disagree for {n_bad} common cells")
    return mlp2, nsf2


def _feature_sets(table: pd.DataFrame) -> dict[str, list[str]]:
    full = feature_columns(table)
    f50 = [c for c in full if c.startswith("f50_")]
    delta = [c for c in full if c.startswith("delta_abs_")]
    cond = list(CONDITION_COLUMNS)
    return {
        "efc50": f50,
        "abs_change": delta,
        "physics_full": full,
        "condition_only": cond,
        "physics_full_plus_condition": full + cond,
    }


def _safe_spearman(y: np.ndarray, pred: np.ndarray) -> float:
    if len(y) < 2 or np.unique(y).size < 2 or np.unique(pred).size < 2:
        return np.nan
    return float(spearmanr(y, pred).statistic)


def _metrics(y: np.ndarray, log_pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    log_pred = np.asarray(log_pred, dtype=float)
    pred = np.exp(np.clip(log_pred, -50.0, 50.0))
    ape = np.abs(pred - y) / y
    log_y = np.log(y)
    return {
        "r2_log": float(r2_score(log_y, log_pred)) if len(y) >= 2 else np.nan,
        "r2_raw": float(r2_score(y, pred)) if len(y) >= 2 else np.nan,
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "mae_efc": float(mean_absolute_error(y, pred)),
        "rmse_efc": float(np.sqrt(np.mean((pred - y) ** 2))),
        "spearman": _safe_spearman(y, pred),
    }


def _fit_elasticnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    cv_folds: int,
    n_jobs: int,
    max_iter: int,
    tol: float,
) -> Pipeline:
    n_cv = min(int(cv_folds), len(y_train))
    if n_cv < 2:
        raise ValueError("At least two training cells are required")

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "elasticnet",
                ElasticNetCV(
                    l1_ratio=list(DEFAULT_L1_RATIOS),
                    alphas=DEFAULT_ALPHA_GRID,
                    cv=n_cv,
                    max_iter=max_iter,
                    tol=tol,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, np.log(y_train))
    return model


def _condition_ood(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Nearest-neighbour condition distance after training-only standardization."""
    tr = train[list(CONDITION_COLUMNS)].to_numpy(dtype=float)
    te = test[list(CONDITION_COLUMNS)].to_numpy(dtype=float)
    mean = tr.mean(axis=0)
    std = tr.std(axis=0, ddof=1) if len(tr) > 1 else np.ones(tr.shape[1])
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    tr_z = (tr - mean) / std
    te_z = (te - mean) / std
    distances = np.sqrt(((te_z[:, None, :] - tr_z[None, :, :]) ** 2).sum(axis=2))
    return distances.min(axis=1)


def _requested_holdouts(tables: Iterable[pd.DataFrame], requested: list[str] | None) -> list[str]:
    chemistry_sets = [set(t["chemistry"].astype(str).unique()) for t in tables]
    common = sorted(set.intersection(*chemistry_sets))
    if requested is None:
        return common
    missing = [c for c in requested if c not in common]
    if missing:
        raise ValueError(f"Requested chemistries not available in both sources: {missing}; available={common}")
    return list(requested)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mlp = _prepare(args.mlp_csv, args, "MLP")
    nsf = _prepare(args.nsf_csv, args, "NSF")
    if not args.allow_different_cells:
        mlp, nsf = _common_population(mlp, nsf, args.target_col)

    tables = {"MLP": mlp, "NSF": nsf}
    holdouts = _requested_holdouts(tables.values(), args.chemistries)

    print(
        "LOCO regression input: "
        + ", ".join(f"{name}={len(table)}" for name, table in tables.items())
    )
    print("Holdout chemistries: " + ", ".join(holdouts))
    print("Target: log(cycle life); model: StandardScaler -> ElasticNetCV")

    summaries: list[dict] = []
    predictions: list[pd.DataFrame] = []
    hyperparameters: list[dict] = []

    for source, table in tables.items():
        feature_sets = _feature_sets(table)
        for fold_idx, held_out in enumerate(holdouts, start=1):
            train = table.loc[~table["chemistry"].astype(str).eq(held_out)].copy()
            test = table.loc[table["chemistry"].astype(str).eq(held_out)].copy()
            if train.empty or test.empty:
                continue

            y_train = pd.to_numeric(train[args.target_col], errors="coerce").to_numpy(dtype=float)
            y_test = pd.to_numeric(test[args.target_col], errors="coerce").to_numpy(dtype=float)
            condition_ood = _condition_ood(train, test)

            print(
                f"[{source} {fold_idx}/{len(holdouts)}] hold out {held_out}: "
                f"train={len(train)}, test={len(test)}"
            )

            # Geometric-mean lifetime is a useful zero-feature reference because
            # all learned models are trained on log lifetime.
            baseline_log = np.full(len(test), np.mean(np.log(y_train)), dtype=float)
            baseline_metrics = _metrics(y_test, baseline_log)
            support_mean = (
                float(pd.to_numeric(test["parameter_support_violation_fraction"], errors="coerce").mean())
                if "parameter_support_violation_fraction" in test.columns else np.nan
            )
            nsf_leak_mean = (
                float(pd.to_numeric(test["nsf_prior_outside_fraction"], errors="coerce").mean())
                if "nsf_prior_outside_fraction" in test.columns else np.nan
            )
            summaries.append(
                {
                    "inference_source": source,
                    "held_out_chemistry": held_out,
                    "feature_set": "constant_baseline",
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_features": 0,
                    "alpha": np.nan,
                    "l1_ratio": np.nan,
                    "mean_condition_ood": float(np.mean(condition_ood)),
                    "mean_parameter_support_violation_fraction": support_mean,
                    "mean_nsf_prior_outside_fraction": nsf_leak_mean,
                    **baseline_metrics,
                }
            )

            baseline_pred = np.exp(np.clip(baseline_log, -50.0, 50.0))
            baseline_meta_cols = [
                "cell_id", "chemistry", args.target_col,
                "parameter_support_violation_fraction",
                "parameter_support_max_excursion",
                "nsf_prior_outside_fraction",
            ]
            baseline_meta_cols = [c for c in baseline_meta_cols if c in test.columns]
            baseline_df = test[baseline_meta_cols].copy()
            baseline_df.insert(0, "inference_source", source)
            baseline_df.insert(1, "held_out_chemistry", held_out)
            baseline_df.insert(2, "feature_set", "constant_baseline")
            baseline_df["true_efc"] = y_test
            baseline_df["predicted_efc"] = baseline_pred
            baseline_df["predicted_log_efc"] = baseline_log
            baseline_df["absolute_error_efc"] = np.abs(baseline_pred - y_test)
            baseline_df["absolute_percentage_error"] = np.abs(baseline_pred - y_test) / y_test
            baseline_df["condition_ood_nn_distance"] = condition_ood
            predictions.append(baseline_df)

            for feature_set, columns in feature_sets.items():
                X_train = train[columns].to_numpy(dtype=float)
                X_test = test[columns].to_numpy(dtype=float)
                if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
                    raise ValueError(f"{source}/{held_out}/{feature_set}: non-finite input features")

                model = _fit_elasticnet(
                    X_train,
                    y_train,
                    cv_folds=args.cv_folds,
                    n_jobs=args.n_jobs,
                    max_iter=args.max_iter,
                    tol=args.tol,
                )
                log_pred = model.predict(X_test)
                pred = np.exp(np.clip(log_pred, -50.0, 50.0))
                metrics = _metrics(y_test, log_pred)
                enet = model.named_steps["elasticnet"]

                record = {
                    "inference_source": source,
                    "held_out_chemistry": held_out,
                    "feature_set": feature_set,
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_features": len(columns),
                    "alpha": float(enet.alpha_),
                    "l1_ratio": float(enet.l1_ratio_),
                    "mean_condition_ood": float(np.mean(condition_ood)),
                    "mean_parameter_support_violation_fraction": support_mean,
                    "mean_nsf_prior_outside_fraction": nsf_leak_mean,
                    **metrics,
                }
                summaries.append(record)
                hyperparameters.append(
                    {
                        "inference_source": source,
                        "held_out_chemistry": held_out,
                        "feature_set": feature_set,
                        "alpha": float(enet.alpha_),
                        "l1_ratio": float(enet.l1_ratio_),
                    }
                )

                meta_cols = [
                    "cell_id",
                    "chemistry",
                    args.target_col,
                    "parameter_support_violation_fraction",
                    "parameter_support_max_excursion",
                    "nsf_prior_outside_fraction",
                ]
                meta_cols = [c for c in meta_cols if c in test.columns]
                pred_df = test[meta_cols].copy()
                pred_df.insert(0, "inference_source", source)
                pred_df.insert(1, "held_out_chemistry", held_out)
                pred_df.insert(2, "feature_set", feature_set)
                pred_df["true_efc"] = y_test
                pred_df["predicted_efc"] = pred
                pred_df["predicted_log_efc"] = log_pred
                pred_df["absolute_error_efc"] = np.abs(pred - y_test)
                pred_df["absolute_percentage_error"] = np.abs(pred - y_test) / y_test
                pred_df["condition_ood_nn_distance"] = condition_ood
                predictions.append(pred_df)

                print(
                    f"  {feature_set:27s} "
                    f"MAPE={metrics['mape']:.3f} MdAPE={metrics['mdape']:.3f} "
                    f"R2log={metrics['r2_log']:.3f} rho={metrics['spearman']:.3f}"
                )

    if not summaries:
        raise RuntimeError("No regression folds completed")

    summary_df = pd.DataFrame.from_records(summaries)
    pred_df = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    hp_df = pd.DataFrame.from_records(hyperparameters)

    summary_df.to_csv(args.output_dir / "loco_regression_summary.csv", index=False)
    pred_df.to_csv(args.output_dir / "loco_regression_cell_predictions.csv", index=False)
    hp_df.to_csv(args.output_dir / "loco_regression_hyperparameters.csv", index=False)

    # Macro summaries give each held-out chemistry equal weight.  Pooled metrics
    # are also useful, but can be dominated by the 90-cell chemistries.
    macro_rows: list[dict] = []
    for (source, feature_set), part in summary_df.groupby(
        ["inference_source", "feature_set"], sort=False
    ):
        macro_rows.append(
            {
                "inference_source": source,
                "feature_set": feature_set,
                "n_folds": int(len(part)),
                "macro_mape": float(part["mape"].mean()),
                "macro_mdape": float(part["mdape"].mean()),
                "median_fold_mape": float(part["mape"].median()),
                "macro_r2_log": float(part["r2_log"].mean()),
                "macro_spearman": float(part["spearman"].mean()),
            }
        )
    macro_df = pd.DataFrame.from_records(macro_rows)

    if not pred_df.empty:
        pooled = []
        for (source, feature_set), part in pred_df.groupby(
            ["inference_source", "feature_set"], sort=False
        ):
            y = part["true_efc"].to_numpy(dtype=float)
            p = part["predicted_efc"].to_numpy(dtype=float)
            lp = part["predicted_log_efc"].to_numpy(dtype=float)
            z = _metrics(y, lp)
            pooled.append(
                {
                    "inference_source": source,
                    "feature_set": feature_set,
                    "n_predictions": int(len(part)),
                    **{f"pooled_{k}": v for k, v in z.items()},
                }
            )
        macro_df = macro_df.merge(
            pd.DataFrame.from_records(pooled),
            on=["inference_source", "feature_set"],
            how="left",
        )

    macro_df.to_csv(args.output_dir / "loco_regression_macro_summary.csv", index=False)

    run_summary = {
        "mlp_csv": str(args.mlp_csv),
        "nsf_csv": str(args.nsf_csv),
        "paired_common_cells": not args.allow_different_cells,
        "n_mlp_cells": int(len(mlp)),
        "n_nsf_cells": int(len(nsf)),
        "holdout_chemistries": holdouts,
        "feature_sets": list(_feature_sets(mlp).keys()),
        "target": "log_cycle_life_efc",
        "model": "StandardScaler + ElasticNetCV",
        "l1_ratios": list(DEFAULT_L1_RATIOS),
        "alpha_min": float(DEFAULT_ALPHA_GRID.min()),
        "alpha_max": float(DEFAULT_ALPHA_GRID.max()),
        "alpha_count": int(len(DEFAULT_ALPHA_GRID)),
        "cv_folds": int(args.cv_folds),
    }
    with open(args.output_dir / "loco_regression_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    print("\nMacro LOCO results")
    display_cols = [
        "inference_source",
        "feature_set",
        "macro_mape",
        "macro_mdape",
        "macro_r2_log",
        "macro_spearman",
    ]
    print(macro_df[display_cols].to_string(index=False))
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
