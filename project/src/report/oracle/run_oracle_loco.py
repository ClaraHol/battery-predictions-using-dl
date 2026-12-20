"""Case 1 reproduction and leave-one-population-out evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import optuna
import pandas as pd
import sklearn

from case1_groups import prepare_fold
from case1_oracle import predict, tune
from oracle_data import (BENCHMARK, INFERENCE, LABELS, OUTPUT, PAPER, POPS,
                         inferred_cells, paper_cells)

PILOT = [("paper", "POUCH"), ("paper", "HG2"), ("mlp_original", "POUCH")]
REFERENCE = {"python": "3.9.19", "numpy": "1.23.5", "sklearn": "1.3.2", "optuna": "3.1.0"}


def mape(frame):
    return float(100 * ((frame.lifetime - frame.prediction).abs() / frame.lifetime).mean())


def evaluate(job):
    name, pop, args = job
    start = time.monotonic()
    label = LABELS[name]
    folder = args.output_dir / name / pop
    folder.mkdir(parents=True, exist_ok=True)
    data = (paper_cells(args.paper_dir) if name == "paper" else
            inferred_cells(args.inference_dir, name, args.benchmark))
    meta = data.meta
    if set(meta.population) != set(POPS) or meta.cell_id.duplicated().any():
        raise ValueError(f"{label}: expected seven populations and unique IDs")
    if not np.isfinite(meta.lifetime).all() or (meta.lifetime <= 0).any():
        raise ValueError(f"{label}: invalid lifetime")
    stages, test, groups, audit = prepare_fold(data, pop)
    audit.to_csv(folder / "membership.csv", index=False)
    groups.to_csv(folder / "clusters.csv", index=False)
    missed = int((audit.role == "outside_test_grid").sum())
    if missed:
        print(f"WARNING: {label} {pop}: {missed} cells outside the released test grid. "
              f"See {folder}/membership.csv", flush=True)
    print(f"{label} {pop}: {len(test)} test cells, {groups.retained.sum()} retained clusters, "
          f"{args.trials} trials", flush=True)
    study = tune(*stages, trials=args.trials)
    # No reseeding between the last CV trial and fitting the final predictors.
    estimates = predict(*stages, **study.best_params)
    if not np.isfinite(estimates).all() or len(estimates) != len(test):
        raise ValueError(f"{label} {pop}: invalid predictions")
    pd.DataFrame([dict(trial=t.number, inner_mape_pct=-100*t.value, **t.params)
                  for t in study.trials]).to_csv(folder / "trials.csv", index=False)
    pred = meta.iloc[test].copy()
    pred.insert(0, "features", label)
    pred["prediction"] = estimates
    pred["ape_pct"] = 100 * (pred.lifetime - estimates).abs() / pred.lifetime
    pred.to_csv(folder / "predictions.csv", index=False)
    summary = dict(features=label, population=pop, n_train=int((audit.role == "train").sum()),
                   n_train_used=int((audit.retained_training_memberships > 0).sum()),
                   n_training_memberships=int(audit.retained_training_memberships.sum()),
                   n_clusters=len(groups), n_clusters_used=int(groups.retained.sum()),
                   n_test=len(pred), n_outside_grid=missed,
                   n_trials=len(study.trials), best_trial=study.best_trial.number,
                   inner_mape_pct=-100*study.best_value, cell_mape_pct=mape(pred),
                   seconds=round(time.monotonic()-start, 1), **study.best_params)
    if name == "paper" and pop == "POUCH":
        by_group = pred.groupby("paper_group")[["lifetime", "prediction"]].mean()
        by_group["n_cells"] = pred.groupby("paper_group").size()
        by_group.to_csv(folder / "group_predictions.csv")
        summary.update(n_groups=len(by_group), group_mape_pct=mape(by_group))
        if args.trials == 192:
            checks = {
                "counts": len(pred) == 123 and len(by_group) == 37,
                "cell": abs(mape(pred)-9.13) < .02,
                "group": abs(mape(by_group)-6.35) < .02,
                "params": np.allclose([summary[k] for k in
                           ["alpha_f_sbi", "C_f_ope", "epsilon_f_ope", "l1_ratio"]], [.8, 1.4, .2, .8]),
            }
            summary["reference_check"] = "PASS" if all(checks.values()) else "REVIEW"
            print("Paper POUCH reference:", checks, flush=True)
    print(f"{label} {pop}: MAPE {mape(pred):.4f}%", flush=True)
    pd.DataFrame([summary]).to_csv(folder / "metrics.csv", index=False)
    return summary, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--only", nargs=2, metavar=("FEATURES", "POPULATION"),
                        help="Run one pair, e.g. --only paper POUCH")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--trials", type=int, default=192, help="Fewer trials for debugging only")
    parser.add_argument("--paper-dir", type=Path, default=PAPER)
    parser.add_argument("--inference-dir", type=Path, default=INFERENCE)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK if BENCHMARK.exists() else None)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or not 1 <= args.trials <= 192:
        parser.error("Use positive workers and 1 to 192 trials")
    jobs = PILOT if args.mode == "pilot" else list(product(LABELS, POPS))
    run = args.mode
    if args.only:
        name, pop = args.only
        if name not in LABELS or pop not in POPS:
            parser.error(f"Choose one of {list(LABELS)} and one of {POPS}")
        jobs, run = [(name, pop)], f"single_{name}_{pop}"
    if args.trials != 192:
        run += f"_debug_{args.trials}"
    out = args.output_dir or OUTPUT / run
    out.mkdir(parents=True, exist_ok=True)
    args.output_dir = out
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    sklearn=sklearn.__version__, optuna=optuna.__version__)
    print(sys.executable, versions, flush=True)
    if versions != REFERENCE:
        print("WARNING: reproduction versions differ from", REFERENCE, flush=True)
    (out / "settings.json").write_text(json.dumps(dict(
        versions=versions, reference_versions=REFERENCE, executable=sys.executable,
        jobs=jobs, arguments=vars(args), seed=0), default=str, indent=2))
    tasks = [(name, pop, args) for name, pop in jobs]
    if args.workers == 1:
        results = list(map(evaluate, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
            results = list(pool.map(evaluate, tasks))
    metrics = pd.DataFrame([m for m, _ in results])
    predictions = pd.concat([p for _, p in results], ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    if not args.only and args.mode == "full":
        macro = metrics.groupby("features").cell_mape_pct.mean().rename("macro_mape_pct")
        pooled = predictions.groupby("features").ape_pct.mean().rename("pooled_mape_pct")
        pd.concat([macro, pooled], axis=1).to_csv(out / "summary.csv")
    print(metrics.to_string(index=False), flush=True)
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
