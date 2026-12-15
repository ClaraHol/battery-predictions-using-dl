#!/usr/bin/env python3
"""Deeper analysis of LOCO regression results.

This script consumes the outputs produced by ``run_loco_regression.py`` and
separates cross-chemistry prediction failure into two components:

1. chemistry-level lifetime-scale / intercept error; and
2. within-chemistry cell-to-cell structure.

It also compares MLP vs NSF, compares feature subsets, and tests whether
condition OOD or prior/support mismatch is associated with prediction error.

IMPORTANT: the scale-corrected metrics are diagnostic only.  The correction
uses the held-out chemistry's true lifetimes to fit one log-intercept, so it is
not a valid zero-shot prediction procedure.

Expected files in --results-dir:
  * loco_regression_summary.csv
  * loco_regression_cell_predictions.csv

Outputs are written to --output-dir (default: <results-dir>/analysis):
  * scale_decomposition.csv
  * scale_decomposition_macro.csv
  * feature_comparisons.csv
  * source_comparisons.csv
  * fold_ood_correlations.csv
  * cell_ood_correlations.csv
  * cell_ood_correlation_summary.csv
  * diagnostic_cell_predictions.csv
  * analysis_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import r2_score


DEFAULT_FEATURE_SETS = ("efc50", "abs_change", "physics_full")
OOD_COLUMNS = (
    "condition_ood_nn_distance",
    "parameter_support_violation_fraction",
    "parameter_support_max_excursion",
    "nsf_prior_outside_fraction",
)
FOLD_OOD_COLUMNS = (
    "mean_condition_ood",
    "mean_parameter_support_violation_fraction",
    "mean_nsf_prior_outside_fraction",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Analyze chemistry-held-out regression results: scale vs within-chemistry transfer"
    )
    p.add_argument(
        "results_dir",
        type=Path,
        help="Directory containing loco_regression_summary.csv and loco_regression_cell_predictions.csv",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <results_dir>/analysis)",
    )
    p.add_argument(
        "--feature-sets",
        nargs="+",
        default=list(DEFAULT_FEATURE_SETS),
        help="Feature sets to emphasize in pairwise comparisons",
    )
    return p.parse_args()


def _safe_spearman(a: Iterable[float], b: Iterable[float]) -> tuple[float, float]:
    x = np.asarray(list(a), dtype=float)
    y = np.asarray(list(b), dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan, np.nan
    res = spearmanr(x, y)
    return float(res.statistic), float(res.pvalue)


def _safe_wilcoxon(a: Iterable[float], b: Iterable[float]) -> tuple[float, float, int]:
    x = np.asarray(list(a), dtype=float)
    y = np.asarray(list(b), dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) == 0:
        return np.nan, np.nan, 0
    diff = x - y
    nonzero = np.abs(diff) > 1e-15
    if nonzero.sum() == 0:
        return 0.0, 1.0, int(len(x))
    try:
        res = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
        return float(res.statistic), float(res.pvalue), int(len(x))
    except ValueError:
        return np.nan, np.nan, int(len(x))


def _metric_block(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(pred) & (y > 0) & (pred > 0)
    y = y[mask]
    pred = pred[mask]
    if len(y) == 0:
        return {
            "mape": np.nan,
            "mdape": np.nan,
            "mae_efc": np.nan,
            "rmse_efc": np.nan,
            "r2_raw": np.nan,
            "r2_log": np.nan,
            "spearman": np.nan,
        }
    ape = np.abs(pred - y) / y
    log_y = np.log(y)
    log_p = np.log(pred)
    rho, _ = _safe_spearman(y, pred)
    return {
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "mae_efc": float(np.mean(np.abs(pred - y))),
        "rmse_efc": float(np.sqrt(np.mean((pred - y) ** 2))),
        "r2_raw": float(r2_score(y, pred)) if len(y) >= 2 else np.nan,
        "r2_log": float(r2_score(log_y, log_p)) if len(y) >= 2 else np.nan,
        "spearman": rho,
    }


def _optimal_log_offset(y: np.ndarray, pred: np.ndarray) -> float:
    """Least-squares optimal intercept in log space: mean(log y - log pred)."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(pred) & (y > 0) & (pred > 0)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.log(y[mask]) - np.log(pred[mask])))


def _fold_scale_decomposition(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    corrected_parts: list[pd.DataFrame] = []

    keys = ["inference_source", "held_out_chemistry", "feature_set"]
    for key, part in pred.groupby(keys, sort=False):
        source, chemistry, feature_set = key
        y = pd.to_numeric(part["true_efc"], errors="coerce").to_numpy(dtype=float)
        p = pd.to_numeric(part["predicted_efc"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(y) & np.isfinite(p) & (y > 0) & (p > 0)
        if not valid.any():
            continue
        yv = y[valid]
        pv = p[valid]

        raw = _metric_block(yv, pv)
        offset = _optimal_log_offset(yv, pv)
        factor = float(np.exp(np.clip(offset, -50.0, 50.0)))
        corrected = pv * factor
        cor = _metric_block(yv, corrected)

        true_log = np.log(yv)
        pred_log = np.log(pv)
        residual = true_log - pred_log
        centered_true = true_log - true_log.mean()
        centered_pred = pred_log - pred_log.mean()
        centered_rmse_log = float(np.sqrt(np.mean((centered_true - centered_pred) ** 2)))
        residual_sd_log = float(np.std(residual, ddof=1)) if len(residual) > 1 else 0.0

        true_gmean = float(np.exp(true_log.mean()))
        pred_gmean = float(np.exp(pred_log.mean()))
        chemistry_constant = np.full_like(yv, true_gmean, dtype=float)
        chemistry_constant_metrics = _metric_block(yv, chemistry_constant)

        # Fraction of raw log-MSE attributable to the chemistry-level intercept.
        # MSE(residual) = mean(residual)^2 + variance(residual) exactly up to
        # population-variance convention.
        raw_log_mse = float(np.mean(residual**2))
        offset_component = float(offset**2)
        scale_fraction = offset_component / raw_log_mse if raw_log_mse > 0 else 0.0

        row = {
            "inference_source": source,
            "held_out_chemistry": chemistry,
            "feature_set": feature_set,
            "n_test": int(len(yv)),
            "true_geometric_mean_efc": true_gmean,
            "predicted_geometric_mean_efc": pred_gmean,
            "optimal_log_offset": offset,
            "optimal_multiplicative_scale": factor,
            "raw_log_residual_mean": float(residual.mean()),
            "raw_log_residual_sd": residual_sd_log,
            "fraction_log_mse_from_scale_offset": scale_fraction,
            "centered_rmse_log": centered_rmse_log,
            **{f"raw_{k}": v for k, v in raw.items()},
            **{f"scale_corrected_{k}": v for k, v in cor.items()},
            "chemistry_constant_mape": chemistry_constant_metrics["mape"],
            "chemistry_constant_mdape": chemistry_constant_metrics["mdape"],
            "chemistry_constant_rmse_efc": chemistry_constant_metrics["rmse_efc"],
        }
        rows.append(row)

        out = part.copy()
        out["optimal_log_offset"] = offset
        out["optimal_multiplicative_scale"] = factor
        out["scale_corrected_predicted_efc"] = pd.to_numeric(
            out["predicted_efc"], errors="coerce"
        ) * factor
        out["raw_log_error"] = np.log(pd.to_numeric(out["predicted_efc"], errors="coerce")) - np.log(
            pd.to_numeric(out["true_efc"], errors="coerce")
        )
        out["scale_corrected_log_error"] = (
            np.log(pd.to_numeric(out["scale_corrected_predicted_efc"], errors="coerce"))
            - np.log(pd.to_numeric(out["true_efc"], errors="coerce"))
        )
        out["scale_corrected_absolute_percentage_error"] = (
            np.abs(out["scale_corrected_predicted_efc"] - out["true_efc"]) / out["true_efc"]
        )
        corrected_parts.append(out)

    return pd.DataFrame.from_records(rows), pd.concat(corrected_parts, ignore_index=True)


def _macro_scale_summary(scale: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (source, feature_set), part in scale.groupby(["inference_source", "feature_set"], sort=False):
        rows.append(
            {
                "inference_source": source,
                "feature_set": feature_set,
                "n_folds": int(len(part)),
                "macro_raw_mape": float(part["raw_mape"].mean()),
                "macro_scale_corrected_mape": float(part["scale_corrected_mape"].mean()),
                "macro_raw_mdape": float(part["raw_mdape"].mean()),
                "macro_scale_corrected_mdape": float(part["scale_corrected_mdape"].mean()),
                "macro_chemistry_constant_mape": float(part["chemistry_constant_mape"].mean()),
                "macro_spearman": float(part["raw_spearman"].mean()),
                "median_scale_factor": float(part["optimal_multiplicative_scale"].median()),
                "median_fraction_log_mse_from_scale_offset": float(
                    part["fraction_log_mse_from_scale_offset"].median()
                ),
                "mean_fraction_log_mse_from_scale_offset": float(
                    part["fraction_log_mse_from_scale_offset"].mean()
                ),
            }
        )
    return pd.DataFrame.from_records(rows)


def _feature_comparisons(scale: pd.DataFrame, requested: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    available = set(scale["feature_set"].astype(str))
    baseline_name = "constant_baseline"

    for source, src in scale.groupby("inference_source", sort=False):
        # Compare each requested feature set with the train-only constant baseline.
        if baseline_name in available:
            base = src.loc[src["feature_set"].eq(baseline_name), ["held_out_chemistry", "raw_mape"]]
            base = base.rename(columns={"raw_mape": "mape_b"})
            for feat in requested:
                if feat not in available:
                    continue
                cur = src.loc[src["feature_set"].eq(feat), ["held_out_chemistry", "raw_mape"]]
                cur = cur.rename(columns={"raw_mape": "mape_a"})
                pair = cur.merge(base, on="held_out_chemistry", how="inner")
                stat, pval, n = _safe_wilcoxon(pair["mape_a"], pair["mape_b"])
                rows.append(
                    {
                        "comparison_type": "feature_vs_train_constant",
                        "inference_source": source,
                        "feature_a": feat,
                        "feature_b": baseline_name,
                        "n_folds": n,
                        "mean_mape_a": float(pair["mape_a"].mean()),
                        "mean_mape_b": float(pair["mape_b"].mean()),
                        "median_difference_a_minus_b": float((pair["mape_a"] - pair["mape_b"]).median()),
                        "folds_a_better": int((pair["mape_a"] < pair["mape_b"]).sum()),
                        "wilcoxon_statistic": stat,
                        "wilcoxon_pvalue": pval,
                    }
                )

        # Pairwise requested feature-set comparisons.
        for i, feat_a in enumerate(requested):
            if feat_a not in available:
                continue
            for feat_b in requested[i + 1 :]:
                if feat_b not in available:
                    continue
                a = src.loc[src["feature_set"].eq(feat_a), ["held_out_chemistry", "raw_mape"]].rename(
                    columns={"raw_mape": "mape_a"}
                )
                b = src.loc[src["feature_set"].eq(feat_b), ["held_out_chemistry", "raw_mape"]].rename(
                    columns={"raw_mape": "mape_b"}
                )
                pair = a.merge(b, on="held_out_chemistry", how="inner")
                stat, pval, n = _safe_wilcoxon(pair["mape_a"], pair["mape_b"])
                rows.append(
                    {
                        "comparison_type": "feature_vs_feature",
                        "inference_source": source,
                        "feature_a": feat_a,
                        "feature_b": feat_b,
                        "n_folds": n,
                        "mean_mape_a": float(pair["mape_a"].mean()),
                        "mean_mape_b": float(pair["mape_b"].mean()),
                        "median_difference_a_minus_b": float((pair["mape_a"] - pair["mape_b"]).median()),
                        "folds_a_better": int((pair["mape_a"] < pair["mape_b"]).sum()),
                        "wilcoxon_statistic": stat,
                        "wilcoxon_pvalue": pval,
                    }
                )
    return pd.DataFrame.from_records(rows)


def _source_comparisons(scale: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    sources = list(scale["inference_source"].dropna().astype(str).unique())
    if len(sources) < 2:
        return pd.DataFrame()

    # Prefer the intended MLP-vs-NSF comparison, otherwise compare first two.
    if "MLP" in sources and "NSF" in sources:
        source_a, source_b = "NSF", "MLP"
    else:
        source_a, source_b = sources[0], sources[1]

    for feature_set, part in scale.groupby("feature_set", sort=False):
        a = part.loc[part["inference_source"].eq(source_a), [
            "held_out_chemistry", "raw_mape", "scale_corrected_mape", "raw_spearman"
        ]].rename(columns={
            "raw_mape": "raw_mape_a",
            "scale_corrected_mape": "corrected_mape_a",
            "raw_spearman": "spearman_a",
        })
        b = part.loc[part["inference_source"].eq(source_b), [
            "held_out_chemistry", "raw_mape", "scale_corrected_mape", "raw_spearman"
        ]].rename(columns={
            "raw_mape": "raw_mape_b",
            "scale_corrected_mape": "corrected_mape_b",
            "raw_spearman": "spearman_b",
        })
        pair = a.merge(b, on="held_out_chemistry", how="inner")
        if pair.empty:
            continue
        raw_stat, raw_p, n = _safe_wilcoxon(pair["raw_mape_a"], pair["raw_mape_b"])
        cor_stat, cor_p, _ = _safe_wilcoxon(pair["corrected_mape_a"], pair["corrected_mape_b"])
        rho_stat, rho_p, _ = _safe_wilcoxon(pair["spearman_a"], pair["spearman_b"])
        rows.append(
            {
                "feature_set": feature_set,
                "source_a": source_a,
                "source_b": source_b,
                "n_folds": n,
                "raw_mape_a": float(pair["raw_mape_a"].mean()),
                "raw_mape_b": float(pair["raw_mape_b"].mean()),
                "raw_mape_folds_a_better": int((pair["raw_mape_a"] < pair["raw_mape_b"]).sum()),
                "raw_mape_wilcoxon_statistic": raw_stat,
                "raw_mape_wilcoxon_pvalue": raw_p,
                "corrected_mape_a": float(pair["corrected_mape_a"].mean()),
                "corrected_mape_b": float(pair["corrected_mape_b"].mean()),
                "corrected_mape_folds_a_better": int(
                    (pair["corrected_mape_a"] < pair["corrected_mape_b"]).sum()
                ),
                "corrected_mape_wilcoxon_statistic": cor_stat,
                "corrected_mape_wilcoxon_pvalue": cor_p,
                "mean_spearman_a": float(pair["spearman_a"].mean()),
                "mean_spearman_b": float(pair["spearman_b"].mean()),
                "spearman_folds_a_better": int((pair["spearman_a"] > pair["spearman_b"]).sum()),
                "spearman_wilcoxon_statistic": rho_stat,
                "spearman_wilcoxon_pvalue": rho_p,
            }
        )
    return pd.DataFrame.from_records(rows)


def _fold_ood_correlations(summary: pd.DataFrame, scale: pd.DataFrame) -> pd.DataFrame:
    keys = ["inference_source", "held_out_chemistry", "feature_set"]
    cols = keys + [c for c in FOLD_OOD_COLUMNS if c in summary.columns]
    merged = scale.merge(summary[cols].drop_duplicates(keys), on=keys, how="left")

    target_metrics = (
        "raw_mape",
        "scale_corrected_mape",
        "raw_spearman",
        "fraction_log_mse_from_scale_offset",
        "centered_rmse_log",
    )
    rows: list[dict] = []
    for (source, feature_set), part in merged.groupby(["inference_source", "feature_set"], sort=False):
        for ood in FOLD_OOD_COLUMNS:
            if ood not in part.columns:
                continue
            for metric in target_metrics:
                rho, pval = _safe_spearman(part[ood], part[metric])
                n = int((pd.to_numeric(part[ood], errors="coerce").notna() & pd.to_numeric(part[metric], errors="coerce").notna()).sum())
                rows.append(
                    {
                        "inference_source": source,
                        "feature_set": feature_set,
                        "ood_measure": ood,
                        "outcome": metric,
                        "n_folds": n,
                        "spearman_rho": rho,
                        "pvalue": pval,
                    }
                )
    return pd.DataFrame.from_records(rows)


def _cell_ood_correlations(corrected: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    for (source, chemistry, feature_set), part in corrected.groupby(
        ["inference_source", "held_out_chemistry", "feature_set"], sort=False
    ):
        raw_abs_log = np.abs(pd.to_numeric(part["raw_log_error"], errors="coerce"))
        corrected_abs_log = np.abs(pd.to_numeric(part["scale_corrected_log_error"], errors="coerce"))
        outcomes = {
            "raw_absolute_log_error": raw_abs_log,
            "scale_corrected_absolute_log_error": corrected_abs_log,
            "raw_absolute_percentage_error": pd.to_numeric(part["absolute_percentage_error"], errors="coerce"),
            "scale_corrected_absolute_percentage_error": pd.to_numeric(
                part["scale_corrected_absolute_percentage_error"], errors="coerce"
            ),
        }
        for ood in OOD_COLUMNS:
            if ood not in part.columns:
                continue
            x = pd.to_numeric(part[ood], errors="coerce")
            for outcome_name, outcome in outcomes.items():
                rho, pval = _safe_spearman(x, outcome)
                n = int((x.notna() & pd.Series(outcome).notna()).sum())
                rows.append(
                    {
                        "inference_source": source,
                        "held_out_chemistry": chemistry,
                        "feature_set": feature_set,
                        "ood_measure": ood,
                        "outcome": outcome_name,
                        "n_cells": n,
                        "spearman_rho": rho,
                        "pvalue": pval,
                    }
                )
    detail = pd.DataFrame.from_records(rows)
    if detail.empty:
        return detail, pd.DataFrame()

    summary_rows: list[dict] = []
    for (source, feature_set, ood, outcome), part in detail.groupby(
        ["inference_source", "feature_set", "ood_measure", "outcome"], sort=False
    ):
        vals = pd.to_numeric(part["spearman_rho"], errors="coerce").dropna().to_numpy(dtype=float)
        summary_rows.append(
            {
                "inference_source": source,
                "feature_set": feature_set,
                "ood_measure": ood,
                "outcome": outcome,
                "n_chemistries": int(len(vals)),
                "mean_within_chemistry_rho": float(np.mean(vals)) if len(vals) else np.nan,
                "median_within_chemistry_rho": float(np.median(vals)) if len(vals) else np.nan,
                "chemistries_positive_rho": int(np.sum(vals > 0)),
                "chemistries_negative_rho": int(np.sum(vals < 0)),
            }
        )
    return detail, pd.DataFrame.from_records(summary_rows)


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    output_dir = (args.output_dir or (results_dir / "analysis")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "loco_regression_summary.csv"
    pred_path = results_dir / "loco_regression_cell_predictions.csv"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)

    summary = pd.read_csv(summary_path)
    pred = pd.read_csv(pred_path)

    required_summary = {"inference_source", "held_out_chemistry", "feature_set", "mape", "spearman"}
    required_pred = {
        "inference_source",
        "held_out_chemistry",
        "feature_set",
        "true_efc",
        "predicted_efc",
    }
    missing_summary = sorted(required_summary - set(summary.columns))
    missing_pred = sorted(required_pred - set(pred.columns))
    if missing_summary:
        raise ValueError(f"Summary is missing required columns: {missing_summary}")
    if missing_pred:
        raise ValueError(f"Cell predictions are missing required columns: {missing_pred}")

    scale, corrected = _fold_scale_decomposition(pred)
    macro = _macro_scale_summary(scale)
    feature_cmp = _feature_comparisons(scale, args.feature_sets)
    source_cmp = _source_comparisons(scale)
    fold_ood = _fold_ood_correlations(summary, scale)
    cell_ood, cell_ood_summary = _cell_ood_correlations(corrected)

    scale.to_csv(output_dir / "scale_decomposition.csv", index=False)
    macro.to_csv(output_dir / "scale_decomposition_macro.csv", index=False)
    feature_cmp.to_csv(output_dir / "feature_comparisons.csv", index=False)
    source_cmp.to_csv(output_dir / "source_comparisons.csv", index=False)
    fold_ood.to_csv(output_dir / "fold_ood_correlations.csv", index=False)
    cell_ood.to_csv(output_dir / "cell_ood_correlations.csv", index=False)
    cell_ood_summary.to_csv(output_dir / "cell_ood_correlation_summary.csv", index=False)
    corrected.to_csv(output_dir / "diagnostic_cell_predictions.csv", index=False)

    # Concise machine-readable highlights, emphasizing the full 28-D representation.
    highlights: dict[str, object] = {
        "results_dir": str(results_dir),
        "output_dir": str(output_dir),
        "scale_correction_is_diagnostic_only": True,
        "n_cell_prediction_rows": int(len(pred)),
        "n_scale_decomposition_rows": int(len(scale)),
        "sources": sorted(scale["inference_source"].dropna().astype(str).unique().tolist()),
        "chemistries": sorted(scale["held_out_chemistry"].dropna().astype(str).unique().tolist()),
        "feature_sets": sorted(scale["feature_set"].dropna().astype(str).unique().tolist()),
        "physics_full": {},
    }
    full = scale.loc[scale["feature_set"].eq("physics_full")]
    for source, part in full.groupby("inference_source", sort=False):
        highlights["physics_full"][str(source)] = {
            "macro_raw_mape": float(part["raw_mape"].mean()),
            "macro_scale_corrected_mape": float(part["scale_corrected_mape"].mean()),
            "macro_chemistry_constant_mape": float(part["chemistry_constant_mape"].mean()),
            "macro_spearman": float(part["raw_spearman"].mean()),
            "median_fraction_log_mse_from_scale_offset": float(
                part["fraction_log_mse_from_scale_offset"].median()
            ),
            "median_scale_factor": float(part["optimal_multiplicative_scale"].median()),
        }

    with open(output_dir / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(highlights, f, indent=2)

    print("\nScale/intercept decomposition (macro across held-out chemistries)")
    display = macro.loc[macro["feature_set"].isin(args.feature_sets)].copy()
    cols = [
        "inference_source",
        "feature_set",
        "macro_raw_mape",
        "macro_scale_corrected_mape",
        "macro_chemistry_constant_mape",
        "macro_spearman",
        "median_fraction_log_mse_from_scale_offset",
    ]
    if not display.empty:
        print(display[cols].to_string(index=False))

    print("\nFull-physics fold details")
    full_cols = [
        "inference_source",
        "held_out_chemistry",
        "raw_mape",
        "scale_corrected_mape",
        "chemistry_constant_mape",
        "raw_spearman",
        "optimal_multiplicative_scale",
        "fraction_log_mse_from_scale_offset",
    ]
    if not full.empty:
        print(full[full_cols].to_string(index=False))

    print(f"\nSaved additional LOCO regression analyses to {output_dir}")


if __name__ == "__main__":
    main()
