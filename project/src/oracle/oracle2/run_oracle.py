#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from .config import HyperParameters, OracleConfig
from .data import build_condition_clusters, prepare_oracle_table
from .model import (
    evaluate_predictions,
    fit_oracle,
    predict_oracle,
    standardize_cluster_pair,
)

optuna.logging.set_verbosity(optuna.logging.ERROR)


def split_cv_indices(n: int, n_folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.RandomState(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    return [np.asarray(x, dtype=int) for x in np.array_split(indices, n_folds)]


def cv_mape(
    public: pd.DataFrame,
    hp: HyperParameters,
    config: OracleConfig,
    *,
    target_col: str,
) -> float:
    folds = split_cv_indices(len(public), config.cv_folds, config.cv_seed)
    losses = []

    for val_idx in folds:
        is_val = np.zeros(len(public), dtype=bool)
        is_val[val_idx] = True
        train_df = public.loc[~is_val].copy()
        val_df = public.loc[is_val].copy()
        train_df.attrs.update(public.attrs)
        val_df.attrs.update(public.attrs)

        train_clusters = build_condition_clusters(train_df, config, mode="train_cv")
        val_clusters = build_condition_clusters(val_df, config, mode="validation")
        train_clusters, val_clusters, mean, std = standardize_cluster_pair(
            train_clusters, val_clusters, config
        )

        # Match released behavior: validation cells in condition clusters are
        # evaluated even when the corresponding training coordinate itself was
        # removed for having <7 training cells; the meta-predictor extrapolates.
        model = fit_oracle(
            train_clusters,
            hp,
            config,
            target_col=target_col,
            feature_mean=mean,
            feature_std=std,
        )
        pred = predict_oracle(model, val_clusters, target_col=target_col)
        if pred.empty:
            raise ValueError("A CV fold produced zero validation predictions")
        losses.append(float(np.mean(np.abs(pred.true_efc - pred.predicted_efc) / pred.true_efc)))

    return float(np.mean(losses))


def tune_hyperparameters(
    public: pd.DataFrame,
    config: OracleConfig,
    *,
    target_col: str,
    grid_mode: str,
) -> tuple[HyperParameters, pd.DataFrame]:
    search_space = {
        "alpha_f_sbi": list(config.alpha_grid),
        "C_f_ope": list(config.C_grid),
        "epsilon_f_ope": list(config.epsilon_grid),
        "l1_ratio": list(config.l1_ratio_grid),
    }
    sampler = optuna.samplers.GridSampler(search_space, seed=0)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    records: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        hp = HyperParameters(
            alpha_f_sbi=trial.suggest_categorical("alpha_f_sbi", search_space["alpha_f_sbi"]),
            C_f_ope=trial.suggest_categorical("C_f_ope", search_space["C_f_ope"]),
            epsilon_f_ope=trial.suggest_categorical("epsilon_f_ope", search_space["epsilon_f_ope"]),
            l1_ratio=trial.suggest_categorical("l1_ratio", search_space["l1_ratio"]),
        )
        mape = cv_mape(public, hp, config, target_col=target_col)
        records.append({**asdict(hp), "cv_mape": mape})
        return -mape

    total = int(np.prod([len(v) for v in search_space.values()]))
    n_trials = config.released_n_trials if grid_mode == "released" else total
    study.optimize(objective, n_trials=n_trials)

    best = study.best_params
    hp = HyperParameters(
        alpha_f_sbi=float(best["alpha_f_sbi"]),
        C_f_ope=float(best["C_f_ope"]),
        epsilon_f_ope=float(best["epsilon_f_ope"]),
        l1_ratio=float(best["l1_ratio"]),
    )
    return hp, pd.DataFrame.from_records(records).sort_values("cv_mape").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run adapted Discovery Learning open-loop Oracle")
    p.add_argument("inference_csv", type=Path, help="Combined EFC0/EFC50 inference CSV")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--temperature-col", default="temperature_C")
    p.add_argument("--charge-rate-col", default="charge_c_rate")
    p.add_argument("--discharge-rate-col", default="discharge_c_rate")
    p.add_argument("--target-col", default="cycle_life_efc")
    p.add_argument("--censored-col", default="cycle_life_censored")
    p.add_argument("--group-col", default=None, help="Use an existing evaluation-group column instead of constructing one")
    p.add_argument("--normalization", choices=["paper", "train_only"], default="paper")
    p.add_argument("--include-censored", action="store_true")
    p.add_argument("--grid-mode", choices=["released", "full"], default="released")
    p.add_argument("--skip-tuning", action="store_true")
    p.add_argument("--alpha", type=float, default=0.8)
    p.add_argument("--C", type=float, default=1.4)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--l1-ratio", type=float, default=0.8)
    p.add_argument("--no-training-temperature-overlap", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = OracleConfig(
        normalization_mode=args.normalization,
        drop_censored=not args.include_censored,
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

    public = table.loc[table["split"].eq("train")].copy()
    pouch = table.loc[table["split"].eq("test")].copy()
    public.attrs.update(table.attrs)
    pouch.attrs.update(table.attrs)

    if public.empty or pouch.empty:
        raise RuntimeError(f"Need both public and pouch cells; found train={len(public)}, test={len(pouch)}")

    print(f"Public cells available for Oracle training/CV: {len(public)}")
    print(f"Pouch cells available for Oracle test: {len(pouch)}")
    print(f"Constructed pouch evaluation groups: {pouch['evaluation_group'].nunique()}")

    if args.skip_tuning:
        hp = HyperParameters(args.alpha, args.C, args.epsilon, args.l1_ratio)
        cv_results = pd.DataFrame()
    else:
        hp, cv_results = tune_hyperparameters(
            public, config, target_col=args.target_col, grid_mode=args.grid_mode
        )
        print(f"Best hyperparameters: {hp}")
        print(f"Best 5-fold cell MAPE: {cv_results.iloc[0]['cv_mape']:.6f}")

    train_clusters = build_condition_clusters(public, config, mode="train_final")
    test_clusters = build_condition_clusters(pouch, config, mode="test")
    raw_train_cluster_count = len(train_clusters)
    raw_test_cluster_count = len(test_clusters)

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
    metrics, groups = evaluate_predictions(pred)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "oracle_input_cells.csv", index=False)
    pred.to_csv(args.output_dir / "cell_predictions.csv", index=False)
    groups.to_csv(args.output_dir / "group_predictions.csv", index=False)
    if not cv_results.empty:
        cv_results.to_csv(args.output_dir / "hyperparameter_cv.csv", index=False)

    summary = {
        "inference_csv": str(args.inference_csv),
        "config": asdict(config),
        "hyperparameters": asdict(hp),
        "n_public_cells": int(len(public)),
        "n_pouch_cells": int(len(pouch)),
        "raw_training_condition_clusters": raw_train_cluster_count,
        "raw_test_condition_clusters": raw_test_cluster_count,
        "training_condition_clusters_after_min_size": int(len(model.training_coordinates)),
        **metrics,
    }
    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nOpen-loop Oracle2")
    print(f"  cell-level MAPE:  {metrics['cell_mape']:.6f}")
    print(f"  group-level MAPE: {metrics['group_mape']:.6f}")
    print(f"  evaluation groups: {metrics['n_evaluation_groups']}")
    print(f"  test condition clusters: {metrics['n_condition_clusters']}")
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
