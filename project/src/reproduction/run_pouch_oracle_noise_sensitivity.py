#!/usr/bin/env python3
"""Noise-sensitivity experiment for the paper pouch Oracle.

Each replicate evaluates the published Oracle parameters after adding Gaussian
noise to the constructed 28-D SBI representation. Noise is specified in units
of each feature's clean train+pouch standard deviation and is injected before
the paper's transductive normalization.

A saved post-hyperparameter-search NumPy RNG state is used so every replicate
starts the mutual-information stage from the same state. Noise generation uses
an independent RandomState and therefore does not advance the MI RNG.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(_SCRIPT_DIR)
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import numpy as np
import pandas as pd

from pouch_oracle_experiment_common import (
    PAPER_PARAMS,
    assert_clean_reference,
    evaluate_pouch,
    load_rng_state,
    require_paper_numpy,
    run_exact_paper_search_and_capture_rng_state,
    save_rng_state,
)


def sigma_tag(x: float) -> str:
    return f"{x:.6f}".rstrip("0").rstrip(".").replace(".", "p") or "0"


def prepare(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    params, cv_mape, study, state = run_exact_paper_search_and_capture_rng_state()
    state_path = out_dir / "paper_postsearch_numpy_rng_state.pkl"
    save_rng_state(state_path, state)
    study.trials_dataframe().to_csv(out_dir / "paper_reference_hyperparameter_trials.csv", index=False)

    cell, group, pred, grp, diag = evaluate_pouch(PAPER_PARAMS, state, 0.0, 0, "both")
    assert_clean_reference(cell, group)
    pred.to_csv(out_dir / "baseline_cell_predictions.csv", index=False)
    grp.to_csv(out_dir / "baseline_group_predictions.csv", index=False)
    payload = {
        "public_cv_cell_mape": float(cv_mape),
        "pouch_cell_mape": float(cell),
        "pouch_group_mape": float(group),
        **PAPER_PARAMS,
        **diag,
    }
    with (out_dir / "baseline_summary.json").open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"Prepared reference state: {state_path}")
    print(f"Clean pouch reference: {100*cell:.4f}% / {100*group:.4f}%")


def run_one(out_dir: Path, state_path: Path, sigma: float, seed: int, noise_mode: str):
    if not state_path.exists():
        raise FileNotFoundError(f"Missing RNG state: {state_path}")
    baseline_path = out_dir / "baseline_cell_predictions.csv"
    if not baseline_path.exists():
        raise FileNotFoundError(f"Missing baseline predictions: {baseline_path}; run --mode prepare first")

    state = load_rng_state(state_path)
    cell, group, pred, grp, diag = evaluate_pouch(
        PAPER_PARAMS,
        state,
        noise_sigma=float(sigma),
        noise_seed=int(seed),
        noise_mode=noise_mode,
    )

    baseline = pd.read_csv(baseline_path)[["cell_id", "prediction"]].rename(columns={"prediction": "baseline_prediction"})
    pred = pred.merge(baseline, on="cell_id", how="left", validate="one_to_one")
    pred["prediction_change"] = pred["prediction"] - pred["baseline_prediction"]
    pred["abs_prediction_change"] = np.abs(pred["prediction_change"])
    pred["relative_prediction_change"] = pred["abs_prediction_change"] / pred["baseline_prediction"]
    pred["noise_sigma"] = float(sigma)
    pred["noise_seed"] = int(seed)
    pred["noise_mode"] = noise_mode

    run_dir = out_dir / "runs" / noise_mode / f"sigma_{sigma_tag(sigma)}" / f"seed_{seed:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(run_dir / "cell_predictions.csv", index=False)
    grp.to_csv(run_dir / "group_predictions.csv", index=False)

    summary = {
        "noise_mode": noise_mode,
        "noise_sigma": float(sigma),
        "noise_seed": int(seed),
        "cell_mape": float(cell),
        "group_mape": float(group),
        "mean_abs_prediction_change": float(pred["abs_prediction_change"].mean()),
        "median_abs_prediction_change": float(pred["abs_prediction_change"].median()),
        "mean_relative_prediction_change": float(pred["relative_prediction_change"].mean()),
        "prediction_change_rmse": float(np.sqrt(np.mean(pred["prediction_change"] ** 2))),
        **diag,
    }
    with (run_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"mode={noise_mode} sigma={sigma:g} seed={seed} "
        f"cell={100*cell:.4f}% group={100*group:.4f}% "
        f"pred_RMSE_delta={summary['prediction_change_rmse']:.3f}"
    )


def aggregate(out_dir: Path):
    files = sorted((out_dir / "runs").glob("*/*/*/summary.json"))
    if not files:
        raise FileNotFoundError(f"No replicate summaries under {out_dir / 'runs'}")

    rows = []
    for p in files:
        with p.open() as f:
            rows.append(json.load(f))
    all_runs = pd.DataFrame(rows).sort_values(["noise_mode", "noise_sigma", "noise_seed"]).reset_index(drop=True)
    all_runs["cell_mape_percent"] = 100 * all_runs["cell_mape"]
    all_runs["group_mape_percent"] = 100 * all_runs["group_mape"]
    all_runs["mean_relative_prediction_change_percent"] = 100 * all_runs["mean_relative_prediction_change"]
    all_runs.to_csv(out_dir / "noise_all_runs.csv", index=False)

    grouped = all_runs.groupby(["noise_mode", "noise_sigma"], as_index=False).agg(
        n_repeats=("noise_seed", "size"),
        cell_mape_mean=("cell_mape", "mean"),
        cell_mape_std=("cell_mape", "std"),
        cell_mape_min=("cell_mape", "min"),
        cell_mape_max=("cell_mape", "max"),
        group_mape_mean=("group_mape", "mean"),
        group_mape_std=("group_mape", "std"),
        group_mape_min=("group_mape", "min"),
        group_mape_max=("group_mape", "max"),
        mean_abs_prediction_change=("mean_abs_prediction_change", "mean"),
        prediction_change_rmse=("prediction_change_rmse", "mean"),
        mean_relative_prediction_change=("mean_relative_prediction_change", "mean"),
        realized_train_noise_rms_sd=("realized_train_noise_rms_sd", "mean"),
        realized_test_noise_rms_sd=("realized_test_noise_rms_sd", "mean"),
    )
    for col in [
        "cell_mape_mean", "cell_mape_std", "cell_mape_min", "cell_mape_max",
        "group_mape_mean", "group_mape_std", "group_mape_min", "group_mape_max",
        "mean_relative_prediction_change",
    ]:
        grouped[col + "_percent"] = 100 * grouped[col]
    grouped.to_csv(out_dir / "noise_summary_by_level.csv", index=False)

    print("\nNOISE SENSITIVITY SUMMARY")
    show = [
        "noise_mode", "noise_sigma", "n_repeats",
        "cell_mape_mean_percent", "cell_mape_std_percent",
        "group_mape_mean_percent", "group_mape_std_percent",
        "mean_relative_prediction_change_percent",
    ]
    print(grouped[show].to_string(index=False))
    print(f"\nSaved: {out_dir / 'noise_summary_by_level.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prepare", "run", "aggregate"], required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("pouch_noise_sensitivity_results"))
    ap.add_argument("--paper-rng-state", type=Path, default=None)
    ap.add_argument("--noise-sigma", type=float, default=0.0)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--noise-mode", choices=["test", "both", "train"], default="both")
    ap.add_argument("--allow-numpy-mismatch", action="store_true")
    args = ap.parse_args()

    require_paper_numpy(args.allow_numpy_mismatch)
    args.out_dir = args.out_dir.resolve()
    state_path = args.paper_rng_state.resolve() if args.paper_rng_state else args.out_dir / "paper_postsearch_numpy_rng_state.pkl"

    if args.mode == "prepare":
        prepare(args.out_dir)
    elif args.mode == "run":
        run_one(args.out_dir, state_path, args.noise_sigma, args.noise_seed, args.noise_mode)
    else:
        aggregate(args.out_dir)


if __name__ == "__main__":
    main()
