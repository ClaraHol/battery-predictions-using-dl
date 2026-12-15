#!/usr/bin/env python3
"""Broad hyperparameter sensitivity test for the paper pouch Oracle.

The search is a deterministic, predefined coarse grid that contains the
published parameter tuple but extends far beyond the released bounds. The grid
can be split into independent shards for safe process-level parallelism.

Only PUBLIC 5-fold CV is used to rank hyperparameters. Pouch labels are touched
only after all shards are merged and the best public-CV tuple has been chosen.
"""
from __future__ import annotations

import argparse
import itertools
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
    get_pouch_outer_raw_training,
    load_rng_state,
    require_paper_numpy,
    run_exact_paper_search_and_capture_rng_state,
    save_rng_state,
    score_public_cv_direct,
)

# Broad but deliberately coarse. The published tuple (0.8, 1.4, 0.2, 0.8)
# is included exactly, while each regularization dimension spans orders of
# magnitude beyond the paper's narrow local range.
GRID_PROFILES = {
    "broad_v1": {
        "alpha_f_sbi": [0.05, 0.1, 0.3, 0.8, 1.5, 3.0, 10.0],
        "C_f_ope": [0.05, 0.1, 0.3, 1.0, 1.4, 3.0, 10.0, 30.0],
        "epsilon_f_ope": [0.01, 0.03, 0.1, 0.2, 0.4, 0.8],
        "l1_ratio": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    },
}


def enumerate_grid(profile: str):
    g = GRID_PROFILES[profile]
    keys = ["alpha_f_sbi", "C_f_ope", "epsilon_f_ope", "l1_ratio"]
    combos = []
    for i, vals in enumerate(itertools.product(*(g[k] for k in keys))):
        row = {k: float(v) for k, v in zip(keys, vals)}
        row["combo_index"] = i
        combos.append(row)
    return combos


def run_shard(profile: str, shard_index: int, num_shards: int, out_dir: Path):
    combos = enumerate_grid(profile)
    assigned = [x for x in combos if x["combo_index"] % num_shards == shard_index]
    if not assigned:
        raise RuntimeError(f"No combinations assigned to shard {shard_index}/{num_shards}")

    f0, l0, f50, l50 = get_pouch_outer_raw_training()
    rows = []
    print(f"Grid profile: {profile}")
    print(f"Total combinations: {len(combos)}")
    print(f"Shard {shard_index}/{num_shards}: {len(assigned)} combinations")

    for n, p in enumerate(assigned, start=1):
        params = {k: p[k] for k in PAPER_PARAMS}
        try:
            cv_mape = score_public_cv_direct(params, f0, l0, f50, l50)
            status = "ok"
            err = ""
        except Exception as exc:
            cv_mape = np.inf
            status = "failed"
            err = repr(exc)

        row = dict(p)
        row.update({
            "cv_cell_mape": float(cv_mape),
            "cv_cell_mape_percent": 100.0 * float(cv_mape) if np.isfinite(cv_mape) else np.inf,
            "status": status,
            "error": err,
        })
        rows.append(row)

        if n % 10 == 0 or n == len(assigned):
            best = min((r for r in rows if np.isfinite(r["cv_cell_mape"])), key=lambda x: x["cv_cell_mape"], default=None)
            if best is None:
                print(f"[{n}/{len(assigned)}] no successful trials yet", flush=True)
            else:
                print(
                    f"[{n}/{len(assigned)}] best CV={100*best['cv_cell_mape']:.3f}% "
                    f"params=({best['alpha_f_sbi']}, {best['C_f_ope']}, "
                    f"{best['epsilon_f_ope']}, {best['l1_ratio']})",
                    flush=True,
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"trials_shard_{shard_index:02d}_of_{num_shards:02d}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


def prepare_paper_state(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    params, cv_mape, study, state = run_exact_paper_search_and_capture_rng_state()
    state_path = out_dir / "paper_postsearch_numpy_rng_state.pkl"
    save_rng_state(state_path, state)
    study.trials_dataframe().to_csv(out_dir / "paper_reference_hyperparameter_trials.csv", index=False)

    cell, group, pred, grp, diag = evaluate_pouch(PAPER_PARAMS, state, noise_sigma=0.0, noise_seed=0, noise_mode="both")
    assert_clean_reference(cell, group)
    pred.to_csv(out_dir / "paper_reference_cell_predictions.csv", index=False)
    grp.to_csv(out_dir / "paper_reference_group_predictions.csv", index=False)
    summary = {
        "paper_cv_cell_mape": float(cv_mape),
        "paper_cell_mape": float(cell),
        "paper_group_mape": float(group),
        **PAPER_PARAMS,
        **diag,
    }
    with (out_dir / "paper_reference_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved reference RNG state: {state_path}")
    print(f"Paper reference: CV={100*cv_mape:.4f}% pouch={100*cell:.4f}% / {100*group:.4f}%")


def finalize(profile: str, num_shards: int, out_dir: Path, state_path: Path | None):
    parts = []
    for i in range(num_shards):
        p = out_dir / f"trials_shard_{i:02d}_of_{num_shards:02d}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing shard output: {p}")
        parts.append(pd.read_csv(p))
    trials = pd.concat(parts, ignore_index=True).sort_values("combo_index").reset_index(drop=True)
    trials.to_csv(out_dir / "wide_hyperparameter_trials.csv", index=False)

    valid = trials[np.isfinite(trials["cv_cell_mape"])].copy()
    if valid.empty:
        raise RuntimeError("No successful hyperparameter trials")
    best_row = valid.loc[valid["cv_cell_mape"].idxmin()]
    best = {k: float(best_row[k]) for k in PAPER_PARAMS}

    # Compare against the published tuple on the exact same direct scorer.
    f0, l0, f50, l50 = get_pouch_outer_raw_training()
    paper_cv = score_public_cv_direct(PAPER_PARAMS, f0, l0, f50, l50)

    if state_path is None:
        state_path = out_dir / "paper_postsearch_numpy_rng_state.pkl"
    if not state_path.exists():
        raise FileNotFoundError(
            f"Missing paper post-search RNG state: {state_path}. Run --mode prepare-paper-state first."
        )
    state = load_rng_state(state_path)

    # Pouch is evaluated only after public-CV selection is complete.
    best_cell, best_group, best_pred, best_grp, _ = evaluate_pouch(best, state, 0.0, 0, "both")
    paper_cell, paper_group, paper_pred, paper_grp, _ = evaluate_pouch(PAPER_PARAMS, state, 0.0, 0, "both")
    assert_clean_reference(paper_cell, paper_group)

    best_pred.to_csv(out_dir / "wide_best_cell_predictions.csv", index=False)
    best_grp.to_csv(out_dir / "wide_best_group_predictions.csv", index=False)
    paper_pred.to_csv(out_dir / "paper_params_cell_predictions_same_rng.csv", index=False)
    paper_grp.to_csv(out_dir / "paper_params_group_predictions_same_rng.csv", index=False)

    summary = pd.DataFrame([
        {
            "model": "published_parameters",
            **PAPER_PARAMS,
            "public_cv_cell_mape": float(paper_cv),
            "pouch_cell_mape": float(paper_cell),
            "pouch_group_mape": float(paper_group),
        },
        {
            "model": "wide_grid_public_cv_best",
            **best,
            "public_cv_cell_mape": float(best_row["cv_cell_mape"]),
            "pouch_cell_mape": float(best_cell),
            "pouch_group_mape": float(best_group),
        },
    ])
    summary["public_cv_cell_mape_percent"] = 100 * summary["public_cv_cell_mape"]
    summary["pouch_cell_mape_percent"] = 100 * summary["pouch_cell_mape"]
    summary["pouch_group_mape_percent"] = 100 * summary["pouch_group_mape"]
    summary.to_csv(out_dir / "wide_search_summary.csv", index=False)

    payload = {
        "profile": profile,
        "n_grid_combinations": int(len(trials)),
        "n_successful": int(len(valid)),
        "published": summary.iloc[0].to_dict(),
        "wide_best": summary.iloc[1].to_dict(),
    }
    with (out_dir / "wide_search_summary.json").open("w") as f:
        json.dump(payload, f, indent=2)

    print("\nWIDE SEARCH RESULT")
    print(summary.to_string(index=False))
    print(f"\nSaved: {out_dir / 'wide_search_summary.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shard", "prepare-paper-state", "finalize"], required=True)
    ap.add_argument("--profile", choices=sorted(GRID_PROFILES), default="broad_v1")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=Path("pouch_wide_search_results"))
    ap.add_argument("--paper-rng-state", type=Path, default=None)
    ap.add_argument("--allow-numpy-mismatch", action="store_true")
    args = ap.parse_args()

    require_paper_numpy(args.allow_numpy_mismatch)
    args.out_dir = args.out_dir.resolve()

    if args.mode == "shard":
        if not (0 <= args.shard_index < args.num_shards):
            raise ValueError("shard-index must satisfy 0 <= shard-index < num-shards")
        run_shard(args.profile, args.shard_index, args.num_shards, args.out_dir)
    elif args.mode == "prepare-paper-state":
        prepare_paper_state(args.out_dir)
    else:
        finalize(args.profile, args.num_shards, args.out_dir, args.paper_rng_state)


if __name__ == "__main__":
    main()
