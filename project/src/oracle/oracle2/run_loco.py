#!/usr/bin/env python3
"""Leave-one-chemistry-out evaluation for Oracle2.

Each outer fold holds out one chemistry completely.  The Oracle is trained on
all remaining chemistries and evaluated on the held-out chemistry.  Feature
normalization is train-only by default so that the held-out chemistry does not
influence preprocessing.

This is an initial cross-chemistry transfer test.  It intentionally does not
modify/project inferred parameters back into their simulation priors; instead,
it records physics-support and operating-condition OOD diagnostics alongside
prediction error so that those relationships can be inspected first.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .config import HyperParameters, OracleConfig
from .data import ConditionCluster, build_condition_clusters, prepare_oracle_table
from .model import (
    evaluate_predictions,
    fit_oracle,
    predict_oracle,
    standardize_cluster_pair,
)
from .run_oracle import tune_hyperparameters


CONDITION_COLUMNS = (
    "condition_temperature_C",
    "condition_charge_c_rate",
    "condition_discharge_c_rate",
)


def _as_bool(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.to_numpy(dtype=bool)
    return series.astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y"}
    ).to_numpy(dtype=bool)


def _physics_ood_table(inference_csv: Path) -> pd.DataFrame:
    """Return one row per cell with support-mismatch diagnostics.

    Two diagnostics are kept when available:

    ``parameter_support_violation_fraction``
        Fraction of inferred normalized parameter means outside [0, 1], pooled
        over EFC0/EFC50 and all normalized inferred parameters.

    ``nsf_prior_outside_fraction``
        Mean direct NSF posterior-sample leakage outside the active production
        prior, averaged over EFC0/EFC50.  NaN for non-NSF files.
    """
    raw = pd.read_csv(inference_csv)
    if "cell_id" not in raw.columns:
        raise ValueError("Inference CSV has no cell_id column")

    normalized_cols = [
        c for c in raw.columns
        if c.endswith("_normalized")
        and not c.startswith(("theta_h_", "theta_l_", "theta_off"))
    ]

    records: list[dict] = []
    for cell_id, part in raw.groupby("cell_id", sort=False):
        rec: dict[str, object] = {"cell_id": str(cell_id)}

        if normalized_cols:
            values = part[normalized_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(values)
            if finite.any():
                outside = ((values < 0.0) | (values > 1.0)) & finite
                rec["parameter_support_violation_fraction"] = float(outside.sum() / finite.sum())
                rec["parameter_support_max_excursion"] = float(
                    np.nanmax(
                        np.maximum(
                            np.where(finite, -values, np.nan),
                            np.where(finite, values - 1.0, np.nan),
                        )
                    )
                )
                rec["parameter_support_max_excursion"] = max(
                    0.0, float(rec["parameter_support_max_excursion"])
                )
            else:
                rec["parameter_support_violation_fraction"] = np.nan
                rec["parameter_support_max_excursion"] = np.nan
        else:
            rec["parameter_support_violation_fraction"] = np.nan
            rec["parameter_support_max_excursion"] = np.nan

        if "direct_nsf_prior_outside_fraction" in part.columns:
            leakage = pd.to_numeric(
                part["direct_nsf_prior_outside_fraction"], errors="coerce"
            ).to_numpy(dtype=float)
            rec["nsf_prior_outside_fraction"] = (
                float(np.nanmean(leakage)) if np.isfinite(leakage).any() else np.nan
            )
        else:
            rec["nsf_prior_outside_fraction"] = np.nan

        if "model_type" in part.columns:
            values = part["model_type"].dropna().astype(str).unique()
            rec["model_type"] = values[0] if len(values) else "unknown"
        else:
            rec["model_type"] = "unknown"
        records.append(rec)

    return pd.DataFrame.from_records(records)


def build_loco_training_clusters(
    train_df: pd.DataFrame,
    config: OracleConfig,
) -> list[ConditionCluster]:
    """Construct final training clusters separately for each chemistry.

    The released final Oracle constructs condition clusters separately for each
    source family.  For LOCO, chemistry is the natural source-family analogue:
    no base ElasticNet is fit to a mixture of different chemistries at the same
    operating coordinate.
    """
    clusters: list[ConditionCluster] = []
    for chemistry, part in train_df.groupby("chemistry", sort=True):
        part = part.copy()
        part.attrs.update(train_df.attrs)
        chem_clusters = build_condition_clusters(part, config, mode="train_cv")
        for cluster in chem_clusters:
            cluster.rows["oracle_source_family"] = str(chemistry)
        clusters.extend(chem_clusters)

    clusters.sort(key=lambda c: c.coordinate[0])
    return clusters


def add_condition_ood(
    predictions: pd.DataFrame,
    train_coordinates: np.ndarray,
) -> pd.DataFrame:
    """Attach nearest-neighbour condition-space OOD diagnostics.

    Distances are measured against the coordinates that actually survive the
    minimum-size filter and are used to fit the SVR meta-predictor.
    """
    result = predictions.copy()
    train_coords = np.asarray(train_coordinates, dtype=float)
    if train_coords.ndim != 2 or train_coords.shape[1] != 3 or len(train_coords) == 0:
        raise ValueError("No valid Oracle training operating-condition coordinates")
    train_coords = np.unique(train_coords, axis=0)

    mean = np.mean(train_coords, axis=0)
    std = np.std(train_coords, axis=0, ddof=1) if len(train_coords) > 1 else np.ones(3)
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    train_z = (train_coords - mean) / std

    test_coords = result[["temperature_C", "charge_c_rate", "discharge_c_rate"]].to_numpy(dtype=float)
    test_z = (test_coords - mean) / std
    # Dataset is small enough that an explicit pairwise matrix is clearer than
    # adding a nearest-neighbour dependency.
    distances = np.sqrt(((test_z[:, None, :] - train_z[None, :, :]) ** 2).sum(axis=2))
    result["condition_ood_nn_distance"] = distances.min(axis=1)

    lo = np.min(train_coords, axis=0)
    hi = np.max(train_coords, axis=0)
    result["condition_outside_train_range"] = (
        ((test_coords < lo) | (test_coords > hi)).any(axis=1)
    )
    return result


def _extra_metrics(pred: pd.DataFrame) -> dict[str, float | int]:
    true = pred["true_efc"].to_numpy(dtype=float)
    predicted = pred["predicted_efc"].to_numpy(dtype=float)
    error = predicted - true
    ape = np.abs(error) / true

    if len(true) >= 2 and np.std(true) > 0 and np.std(predicted) > 0:
        pearson = float(np.corrcoef(true, predicted)[0, 1])
        spearman = float(pd.Series(true).corr(pd.Series(predicted), method="spearman"))
        r2 = float(r2_score(true, predicted))
    else:
        pearson = np.nan
        spearman = np.nan
        r2 = np.nan

    def error_spearman(column: str) -> float:
        if column not in pred.columns:
            return np.nan
        x = pd.to_numeric(pred[column], errors="coerce")
        y = pd.Series(ape, index=pred.index)
        mask = x.notna() & np.isfinite(x.to_numpy(dtype=float)) & np.isfinite(y.to_numpy(dtype=float))
        if int(mask.sum()) < 3 or x.loc[mask].nunique() < 2 or y.loc[mask].nunique() < 2:
            return np.nan
        return float(x.loc[mask].corr(y.loc[mask], method="spearman"))

    return {
        "cell_mdape": float(np.median(ape)),
        "cell_mae_efc": float(np.mean(np.abs(error))),
        "cell_rmse_efc": float(np.sqrt(np.mean(error ** 2))),
        "cell_r2": r2,
        "cell_pearson": pearson,
        "cell_spearman": spearman,
        "mean_condition_ood_nn_distance": float(pred["condition_ood_nn_distance"].mean()),
        "fraction_condition_outside_train_range": float(pred["condition_outside_train_range"].mean()),
        "mean_parameter_support_violation_fraction": float(
            pred["parameter_support_violation_fraction"].mean()
        ) if "parameter_support_violation_fraction" in pred else np.nan,
        "mean_nsf_prior_outside_fraction": float(
            pred["nsf_prior_outside_fraction"].mean()
        ) if "nsf_prior_outside_fraction" in pred else np.nan,
        "spearman_error_vs_condition_ood": error_spearman("condition_ood_nn_distance"),
        "spearman_error_vs_parameter_support_violation": error_spearman(
            "parameter_support_violation_fraction"
        ),
        "spearman_error_vs_nsf_prior_outside": error_spearman(
            "nsf_prior_outside_fraction"
        ),
    }


def _eligible_chemistries(table: pd.DataFrame, requested: Sequence[str] | None) -> list[str]:
    available = sorted(table["chemistry"].dropna().astype(str).unique().tolist())
    if not requested:
        return available
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ValueError(f"Requested chemistries not present in input: {missing}; available={available}")
    return [c for c in requested if c in available]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Leave-one-chemistry-out cross-chemistry validation for Oracle2"
    )
    p.add_argument("inference_csv", type=Path, help="Combined EFC0/EFC50 inference CSV")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--temperature-col", default="temperature_C")
    p.add_argument("--charge-rate-col", default="charge_c_rate")
    p.add_argument("--discharge-rate-col", default="discharge_c_rate")
    p.add_argument("--target-col", default="cycle_life_efc")
    p.add_argument("--censored-col", default="cycle_life_censored")
    p.add_argument("--group-col", default=None)
    p.add_argument(
        "--chemistries",
        nargs="+",
        default=None,
        help="Optional subset of chemistries to hold out (default: all present)",
    )
    p.add_argument("--include-censored", action="store_true")
    p.add_argument("--grid-mode", choices=["released", "full"], default="released")
    p.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Use fixed hyperparameters instead of inner 5-fold tuning",
    )
    p.add_argument("--alpha", type=float, default=0.8)
    p.add_argument("--C", type=float, default=1.4)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--l1-ratio", type=float, default=0.8)
    p.add_argument("--min-training-cluster-size", type=int, default=7)
    p.add_argument("--no-training-temperature-overlap", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = OracleConfig(
        normalization_mode="train_only",
        drop_censored=not args.include_censored,
        min_training_cluster_size=args.min_training_cluster_size,
        training_temperature_overlap=not args.no_training_temperature_overlap,
    )
    config.validate()

    table = prepare_oracle_table(
        args.inference_csv,
        config,
        temperature_col=args.temperature_col,
        charge_rate_col=args.charge_rate_col,
        discharge_rate_col=args.discharge_rate_col,
        target_col=args.target_col,
        censored_col=args.censored_col,
        explicit_group_col=args.group_col,
    )
    table.attrs["target_column"] = args.target_col

    ood = _physics_ood_table(args.inference_csv)
    table = table.merge(ood, on="cell_id", how="left", suffixes=("", "_ood"))
    table.attrs["target_column"] = args.target_col

    holdouts = _eligible_chemistries(table, args.chemistries)
    if len(holdouts) < 1:
        raise RuntimeError("No chemistry folds available")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "loco_input_cells.csv", index=False)

    all_predictions: list[pd.DataFrame] = []
    all_groups: list[pd.DataFrame] = []
    summaries: list[dict] = []
    hp_records: list[dict] = []
    cv_records: list[pd.DataFrame] = []

    fixed_hp = HyperParameters(args.alpha, args.C, args.epsilon, args.l1_ratio)

    print(f"LOCO input cells after label/censor filtering: {len(table)}")
    print("Holdout chemistries: " + ", ".join(holdouts))
    print("Normalization: train_only")

    for fold_index, held_out in enumerate(holdouts, start=1):
        train_df = table.loc[~table["chemistry"].astype(str).eq(held_out)].copy()
        test_df = table.loc[table["chemistry"].astype(str).eq(held_out)].copy()
        train_df.attrs.update(table.attrs)
        test_df.attrs.update(table.attrs)

        if test_df.empty:
            print(f"[{fold_index}/{len(holdouts)}] {held_out}: no test cells, skipping")
            continue

        print(
            f"[{fold_index}/{len(holdouts)}] hold out {held_out}: "
            f"train={len(train_df)}, test={len(test_df)}"
        )

        if args.skip_tuning:
            hp = fixed_hp
            cv_results = pd.DataFrame()
        else:
            hp, cv_results = tune_hyperparameters(
                train_df,
                config,
                target_col=args.target_col,
                grid_mode=args.grid_mode,
            )
            cv_results = cv_results.copy()
            cv_results.insert(0, "held_out_chemistry", held_out)
            cv_records.append(cv_results)
            print(
                "  best inner-CV: "
                f"MAPE={cv_results.iloc[0]['cv_mape']:.4f}, hp={hp}"
            )

        hp_records.append({"held_out_chemistry": held_out, **asdict(hp)})

        train_clusters = build_loco_training_clusters(train_df, config)
        test_clusters = build_condition_clusters(test_df, config, mode="test")
        raw_train_clusters = len(train_clusters)
        raw_test_clusters = len(test_clusters)
        if not train_clusters:
            raise RuntimeError(f"{held_out}: no training condition clusters")
        if not test_clusters:
            raise RuntimeError(f"{held_out}: no test condition clusters")

        train_clusters, test_clusters, mean, std = standardize_cluster_pair(
            train_clusters, test_clusters, config
        )
        model = fit_oracle(
            train_clusters,
            hp,
            config,
            target_col=args.target_col,
            feature_mean=mean,
            feature_std=std,
        )
        pred = predict_oracle(model, test_clusters, target_col=args.target_col)
        if pred.empty:
            raise RuntimeError(f"{held_out}: Oracle produced zero predictions")

        meta_cols = [
            "cell_id",
            "chemistry",
            "source_chemistry",
            "source_family",
            "parameter_support_violation_fraction",
            "parameter_support_max_excursion",
            "nsf_prior_outside_fraction",
            "model_type",
        ]
        meta_cols = [c for c in meta_cols if c in test_df.columns]
        pred = pred.merge(test_df[meta_cols].drop_duplicates("cell_id"), on="cell_id", how="left")
        pred.insert(0, "held_out_chemistry", held_out)
        pred = add_condition_ood(pred, model.training_coordinates)
        pred["absolute_error_efc"] = np.abs(pred["predicted_efc"] - pred["true_efc"])
        pred["absolute_percentage_error"] = pred["absolute_error_efc"] / pred["true_efc"]

        metrics, groups = evaluate_predictions(pred)
        groups.insert(0, "held_out_chemistry", held_out)
        extra = _extra_metrics(pred)

        summaries.append(
            {
                "held_out_chemistry": held_out,
                "n_train_cells": int(len(train_df)),
                "n_test_cells_available": int(len(test_df)),
                "n_test_cells_predicted": int(len(pred)),
                "n_train_chemistries": int(train_df["chemistry"].nunique()),
                "raw_training_condition_clusters": int(raw_train_clusters),
                "training_condition_clusters_after_min_size": int(len(model.training_coordinates)),
                "raw_test_condition_clusters": int(raw_test_clusters),
                **asdict(hp),
                **metrics,
                **extra,
            }
        )
        all_predictions.append(pred)
        all_groups.append(groups)

        print(
            f"  result: MAPE={metrics['cell_mape']:.4f}, "
            f"MdAPE={extra['cell_mdape']:.4f}, R2={extra['cell_r2']:.3f}, "
            f"condition-OOD={extra['mean_condition_ood_nn_distance']:.3f}"
        )

    if not all_predictions:
        raise RuntimeError("No LOCO folds completed")

    summary_df = pd.DataFrame.from_records(summaries)
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    groups_df = pd.concat(all_groups, ignore_index=True)
    hp_df = pd.DataFrame.from_records(hp_records)

    summary_df.to_csv(args.output_dir / "loco_summary.csv", index=False)
    predictions_df.to_csv(args.output_dir / "loco_cell_predictions.csv", index=False)
    groups_df.to_csv(args.output_dir / "loco_group_predictions.csv", index=False)
    hp_df.to_csv(args.output_dir / "loco_hyperparameters.csv", index=False)
    if cv_records:
        pd.concat(cv_records, ignore_index=True).to_csv(
            args.output_dir / "loco_inner_cv.csv", index=False
        )

    macro = {
        "n_completed_folds": int(len(summary_df)),
        "macro_cell_mape": float(summary_df["cell_mape"].mean()),
        "macro_cell_mdape": float(summary_df["cell_mdape"].mean()),
        "macro_cell_r2": float(summary_df["cell_r2"].mean()),
        "macro_cell_spearman": float(summary_df["cell_spearman"].mean()),
    }
    true = predictions_df["true_efc"].to_numpy(dtype=float)
    predicted = predictions_df["predicted_efc"].to_numpy(dtype=float)
    macro["pooled_cell_mape"] = float(np.mean(np.abs(predicted - true) / true))
    pooled_ape = np.abs(predicted - true) / true
    macro["pooled_cell_mdape"] = float(np.median(pooled_ape))
    macro["n_total_predictions"] = int(len(predictions_df))

    def pooled_spearman(column: str) -> float:
        if column not in predictions_df.columns:
            return np.nan
        x = pd.to_numeric(predictions_df[column], errors="coerce")
        y = pd.Series(pooled_ape, index=predictions_df.index)
        mask = x.notna() & np.isfinite(x.to_numpy(dtype=float)) & np.isfinite(y.to_numpy(dtype=float))
        if int(mask.sum()) < 3 or x.loc[mask].nunique() < 2 or y.loc[mask].nunique() < 2:
            return np.nan
        return float(x.loc[mask].corr(y.loc[mask], method="spearman"))

    macro["pooled_spearman_error_vs_condition_ood"] = pooled_spearman(
        "condition_ood_nn_distance"
    )
    macro["pooled_spearman_error_vs_parameter_support_violation"] = pooled_spearman(
        "parameter_support_violation_fraction"
    )
    macro["pooled_spearman_error_vs_nsf_prior_outside"] = pooled_spearman(
        "nsf_prior_outside_fraction"
    )

    run_summary = {
        "inference_csv": str(args.inference_csv),
        "config": asdict(config),
        "holdout_chemistries": holdouts,
        "tuning": "fixed" if args.skip_tuning else f"inner_5fold_{args.grid_mode}",
        **macro,
    }
    with open(args.output_dir / "loco_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    print("\nLOCO complete")
    print(f"  macro cell MAPE:  {macro['macro_cell_mape']:.4f}")
    print(f"  pooled cell MAPE: {macro['pooled_cell_mape']:.4f}")
    print(f"  predictions:      {macro['n_total_predictions']}")
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
