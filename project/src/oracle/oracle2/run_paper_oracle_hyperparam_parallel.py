"""
Parallel launcher/merger for run_paper_oracle_hyperparam_fold.py.

Runs the four outer tests concurrently:
    POUCH, M1A, HG2, VTC5A

Each worker performs its own 192-trial Optuna grid search and then one final
outer evaluation. The wrapper merges fold-level CSV/JSON outputs afterward.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HOLDOUTS = ("POUCH", "M1A", "HG2", "VTC5A")
DEFAULT_OUTPUT_DIR = Path(
    "/work3/s214728/battery-predictions/models/oracle2/"
    "paper_oracle_nested_hyperparams"
)


def find_worker() -> Path:
    candidates = [
        Path(__file__).resolve().with_name("run_paper_oracle_hyperparam_fold.py"),
        Path.cwd() / "run_paper_oracle_hyperparam_fold.py",
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError("Could not find run_paper_oracle_hyperparam_fold.py")


def run_fold(worker: Path, heldout: str, output_dir: Path, max_trials: int):
    cmd = [
        sys.executable,
        "-u",
        str(worker),
        "--heldout",
        heldout,
        "--output-dir",
        str(output_dir),
        "--max-trials",
        str(max_trials),
    ]
    print("Launching:", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Fold {heldout} failed with exit code {result.returncode}")
    return heldout


def merge_csv(output_dir: Path, filename: str, merged_name: str):
    frames = []
    for heldout in HOLDOUTS:
        p = output_dir / f"heldout_{heldout.lower()}" / filename
        if p.exists() and p.stat().st_size > 0:
            try:
                frames.append(pd.read_csv(p))
            except pd.errors.EmptyDataError:
                pass
    if frames:
        pd.concat(frames, ignore_index=True, sort=False).to_csv(
            output_dir / merged_name, index=False
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-trials", type=int, default=192)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    worker = find_worker()

    failures = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {
            pool.submit(run_fold, worker, h, args.output_dir, args.max_trials): h
            for h in HOLDOUTS
        }
        for future in as_completed(futures):
            heldout = futures[future]
            try:
                future.result()
                print(f"Completed {heldout}", flush=True)
            except Exception as exc:
                failures.append((heldout, str(exc)))
                print(f"FAILED {heldout}: {exc}", file=sys.stderr, flush=True)

    if failures:
        raise RuntimeError("One or more folds failed: " + repr(failures))

    merges = [
        ("summary.csv", "nested_hyperparam_summary.csv"),
        ("hyperparameter_trials.csv", "nested_hyperparameter_trials.csv"),
        ("cell_predictions.csv", "nested_cell_predictions.csv"),
        ("group_predictions.csv", "nested_group_predictions.csv"),
        ("condition_cluster_predictions.csv", "nested_condition_cluster_predictions.csv"),
        ("training_clusters.csv", "nested_training_clusters.csv"),
        ("base_model_parameters.csv", "nested_base_model_parameters.csv"),
        ("test_model_parameters.csv", "nested_test_model_parameters.csv"),
    ]
    for src, dst in merges:
        merge_csv(args.output_dir, src, dst)

    summaries = []
    for heldout in HOLDOUTS:
        p = args.output_dir / f"heldout_{heldout.lower()}" / "run_summary.json"
        with open(p) as f:
            summaries.append(json.load(f))
    with open(args.output_dir / "nested_run_summary.json", "w") as f:
        json.dump(
            {
                "holdouts": list(HOLDOUTS),
                "max_workers": args.max_workers,
                "max_trials_per_fold": args.max_trials,
                "folds": summaries,
            },
            f,
            indent=2,
            allow_nan=True,
        )

    print(f"Merged outputs written to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
