#!/usr/bin/env python3
"""Run Oracle2 leave-one-chemistry-out folds in parallel.

This wrapper intentionally delegates each chemistry fold to the existing
``run_loco`` module in a separate Python process.  That keeps the tested LOCO
logic unchanged while allowing the nine independent outer folds to run
concurrently on one compute node.

Each worker writes to::

    <output-dir>/folds/<CHEMISTRY>/

After all requested folds complete, their CSV outputs are merged into the same
combined filenames produced by the serial runner.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Oracle2 LOCO chemistry folds concurrently"
    )
    p.add_argument("inference_csv", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--max-workers",
        type=int,
        default=9,
        help="Maximum concurrent chemistry folds (default: 9)",
    )
    p.add_argument(
        "--chemistries",
        nargs="+",
        default=None,
        help="Optional subset of held-out chemistries",
    )
    p.add_argument("--temperature-col", default="temperature_C")
    p.add_argument("--charge-rate-col", default="charge_c_rate")
    p.add_argument("--discharge-rate-col", default="discharge_c_rate")
    p.add_argument("--target-col", default="cycle_life_efc")
    p.add_argument("--censored-col", default="cycle_life_censored")
    p.add_argument("--group-col", default=None)
    p.add_argument("--include-censored", action="store_true")
    p.add_argument("--grid-mode", choices=["released", "full"], default="released")
    p.add_argument("--skip-tuning", action="store_true")
    p.add_argument("--alpha", type=float, default=0.8)
    p.add_argument("--C", type=float, default=1.4)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--l1-ratio", type=float, default=0.8)
    p.add_argument("--min-training-cluster-size", type=int, default=7)
    p.add_argument("--no-training-temperature-overlap", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse folds that already contain loco_summary.csv",
    )
    return p.parse_args()


def _module_name() -> str:
    # When invoked as ``python -m project.src.oracle.oracle2.run_loco_parallel``
    # __package__ is ``project.src.oracle.oracle2``.  This also works for the
    # local development package ``oracle2``.
    if __package__:
        return f"{__package__}.run_loco"
    return "project.src.oracle.oracle2.run_loco"


def _discover_chemistries(path: Path) -> list[str]:
    header = pd.read_csv(path, nrows=0)
    if "chemistry" not in header.columns:
        raise ValueError(f"{path} has no chemistry column")
    values = pd.read_csv(path, usecols=["chemistry"])["chemistry"]
    chemistries = sorted(values.dropna().astype(str).unique().tolist())
    if not chemistries:
        raise ValueError("No chemistry values found in inference CSV")
    return chemistries


def _base_child_args(args: argparse.Namespace) -> list[str]:
    child = [
        sys.executable,
        "-u",
        "-m",
        _module_name(),
        str(args.inference_csv),
        "--temperature-col",
        args.temperature_col,
        "--charge-rate-col",
        args.charge_rate_col,
        "--discharge-rate-col",
        args.discharge_rate_col,
        "--target-col",
        args.target_col,
        "--censored-col",
        args.censored_col,
        "--grid-mode",
        args.grid_mode,
        "--alpha",
        str(args.alpha),
        "--C",
        str(args.C),
        "--epsilon",
        str(args.epsilon),
        "--l1-ratio",
        str(args.l1_ratio),
        "--min-training-cluster-size",
        str(args.min_training_cluster_size),
    ]
    if args.group_col:
        child.extend(["--group-col", args.group_col])
    if args.include_censored:
        child.append("--include-censored")
    if args.skip_tuning:
        child.append("--skip-tuning")
    if args.no_training_temperature_overlap:
        child.append("--no-training-temperature-overlap")
    return child


def _run_fold(
    chemistry: str,
    fold_dir: Path,
    base_args: list[str],
    resume: bool,
) -> dict:
    fold_dir.mkdir(parents=True, exist_ok=True)
    summary_path = fold_dir / "loco_summary.csv"
    if resume and summary_path.is_file():
        return {
            "chemistry": chemistry,
            "returncode": 0,
            "status": "reused",
            "fold_dir": str(fold_dir),
        }

    command = base_args + [
        "--output-dir",
        str(fold_dir),
        "--chemistries",
        chemistry,
    ]

    stdout_path = fold_dir / "stdout.log"
    stderr_path = fold_dir / "stderr.log"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        proc = subprocess.run(command, stdout=stdout, stderr=stderr, check=False)

    return {
        "chemistry": chemistry,
        "returncode": int(proc.returncode),
        "status": "completed" if proc.returncode == 0 else "failed",
        "fold_dir": str(fold_dir),
        "command": command,
    }


def _read_existing(paths: Iterable[Path]) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    for path in paths:
        if path.is_file():
            frames.append(pd.read_csv(path))
    return frames


def _merge_outputs(output_dir: Path, chemistries: list[str]) -> dict:
    folds_root = output_dir / "folds"
    fold_dirs = [folds_root / chemistry for chemistry in chemistries]

    file_map = {
        "loco_summary.csv": "concat",
        "loco_cell_predictions.csv": "concat",
        "loco_group_predictions.csv": "concat",
        "loco_hyperparameters.csv": "concat",
        "loco_inner_cv.csv": "concat",
    }

    merged: dict[str, pd.DataFrame] = {}
    for filename in file_map:
        frames = _read_existing(d / filename for d in fold_dirs)
        if frames:
            merged_df = pd.concat(frames, ignore_index=True)
            merged_df.to_csv(output_dir / filename, index=False)
            merged[filename] = merged_df

    # Every fold writes the same fully prepared input table; keep one copy at
    # the combined output root for compatibility with the serial runner.
    for fold_dir in fold_dirs:
        source = fold_dir / "loco_input_cells.csv"
        if source.is_file():
            shutil.copy2(source, output_dir / "loco_input_cells.csv")
            break

    if "loco_summary.csv" not in merged or "loco_cell_predictions.csv" not in merged:
        raise RuntimeError("Cannot build combined summary: required fold outputs are missing")

    summary_df = merged["loco_summary.csv"]
    predictions_df = merged["loco_cell_predictions.csv"]
    true = predictions_df["true_efc"].to_numpy(dtype=float)
    predicted = predictions_df["predicted_efc"].to_numpy(dtype=float)
    pooled_ape = np.abs(predicted - true) / true

    combined = {
        "n_completed_folds": int(len(summary_df)),
        "holdout_chemistries": summary_df["held_out_chemistry"].astype(str).tolist(),
        "macro_cell_mape": float(summary_df["cell_mape"].mean()),
        "macro_cell_mdape": float(summary_df["cell_mdape"].mean()),
        "macro_cell_r2": float(summary_df["cell_r2"].mean()),
        "macro_cell_spearman": float(summary_df["cell_spearman"].mean()),
        "pooled_cell_mape": float(np.mean(pooled_ape)),
        "pooled_cell_mdape": float(np.median(pooled_ape)),
        "n_total_predictions": int(len(predictions_df)),
        "parallel": True,
    }

    with (output_dir / "loco_run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(combined, handle, indent=2)
    return combined


def main() -> None:
    args = parse_args()
    if args.max_workers < 1:
        raise ValueError("--max-workers must be at least 1")

    available = _discover_chemistries(args.inference_csv)
    if args.chemistries:
        missing = sorted(set(args.chemistries) - set(available))
        if missing:
            raise ValueError(
                f"Requested chemistries not in input: {missing}; available={available}"
            )
        chemistries = list(args.chemistries)
    else:
        chemistries = available

    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds_root = args.output_dir / "folds"
    folds_root.mkdir(parents=True, exist_ok=True)

    worker_count = min(args.max_workers, len(chemistries))
    base_args = _base_child_args(args)

    # Prevent each child from spawning its own BLAS/OpenMP thread pool.  The
    # intended parallelism is one chemistry fold per process.
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"

    print(f"Parallel LOCO: {len(chemistries)} folds, {worker_count} workers")
    print("Chemistries: " + ", ".join(chemistries))

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(
                _run_fold,
                chemistry,
                folds_root / chemistry,
                base_args,
                args.resume,
            ): chemistry
            for chemistry in chemistries
        }
        for future in as_completed(futures):
            chemistry = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # pragma: no cover - defensive wrapper
                result = {
                    "chemistry": chemistry,
                    "returncode": -1,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            results.append(result)
            print(
                f"[{len(results)}/{len(chemistries)}] {chemistry}: "
                f"{result['status']}"
            )

    status_df = pd.DataFrame.from_records(results).sort_values("chemistry")
    status_df.to_csv(args.output_dir / "parallel_fold_status.csv", index=False)

    failed = status_df.loc[status_df["returncode"].ne(0)]
    if not failed.empty:
        print("\nFailed folds:")
        for _, row in failed.iterrows():
            print(
                f"  {row['chemistry']}: see "
                f"{folds_root / str(row['chemistry']) / 'stderr.log'}"
            )
        raise RuntimeError(f"{len(failed)} LOCO chemistry fold(s) failed")

    combined = _merge_outputs(args.output_dir, chemistries)
    print("\nParallel LOCO complete")
    print(f"  folds:            {combined['n_completed_folds']}")
    print(f"  macro cell MAPE:  {combined['macro_cell_mape']:.4f}")
    print(f"  pooled cell MAPE: {combined['pooled_cell_mape']:.4f}")
    print(f"  predictions:      {combined['n_total_predictions']}")
    print(f"Saved merged results to {args.output_dir}")


if __name__ == "__main__":
    main()
