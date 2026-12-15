#!/usr/bin/env python3
"""Expanded hyperparameter sweep for every Oracle LOCO fold.

Each invocation handles exactly one held-out chemistry and is process-isolated,
so the seven LOCO folds can be launched independently in parallel.

For a chemistry, the experiment is:
  1. Re-run the original narrow paper-style hyperparameter search. Besides
     providing the original LOCO reference parameters, this captures the exact
     NumPy RNG state that the original final evaluation would inherit.
  2. Score the predefined 2016-combination expanded grid using the same
     paper-style 5-fold inner-CV objective used in the pouch wide-search test.
  3. Select the minimum-CV-MAPE expanded-grid tuple.
  4. Reset NumPy to the captured reference RNG state before BOTH the original
     and expanded final held-out evaluations. This controls the known
     mutual-information RNG/tie sensitivity and isolates the parameter change.

The expanded grid is identical to the previous pouch-only experiment.
Run in the paper reproduction environment (NumPy 1.23.5).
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

import run_paper_oracle_loco_exact as loco_exact
from pouch_oracle_experiment_common import (
    evaluate_pouch,
    require_paper_numpy,
    save_rng_state,
    score_public_cv_direct,
)

GRID_PROFILES = {
    "broad_v1": {
        "alpha_f_sbi": [0.05, 0.1, 0.3, 0.8, 1.5, 3.0, 10.0],
        "C_f_ope": [0.05, 0.1, 0.3, 1.0, 1.4, 3.0, 10.0, 30.0],
        "epsilon_f_ope": [0.01, 0.03, 0.1, 0.2, 0.4, 0.8],
        "l1_ratio": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    },
}

PARAM_KEYS = ["alpha_f_sbi", "C_f_ope", "epsilon_f_ope", "l1_ratio"]
ALL_CHEMISTRIES = tuple(loco_exact.ALL_CHEMISTRIES)


def enumerate_grid(profile: str) -> list[dict]:
    grid = GRID_PROFILES[profile]
    combos = []
    for idx, vals in enumerate(itertools.product(*(grid[k] for k in PARAM_KEYS))):
        row = {k: float(v) for k, v in zip(PARAM_KEYS, vals)}
        row["combo_index"] = int(idx)
        combos.append(row)
    return combos


def _params_from_row(row) -> dict:
    return {k: float(row[k]) for k in PARAM_KEYS}


def _same_params(a: dict, b: dict) -> bool:
    return all(np.isclose(float(a[k]), float(b[k])) for k in PARAM_KEYS)


def _evaluate_outer(heldout: str, params: dict, rng_state):
    """Evaluate one parameter tuple with a controlled pre-MI NumPy state."""
    np.random.set_state(rng_state)

    if heldout == "POUCH":
        cell_mape, group_mape, pred, grp, diagnostics = evaluate_pouch(
            params=params,
            rng_state=rng_state,
            noise_sigma=0.0,
            noise_seed=0,
            noise_mode="both",
        )
        group_metric = "paper_37_groups"
    else:
        # evaluate_generalized_outer_fold consumes the global RNG during MI.
        # It therefore must be called only after the explicit reset above.
        cell_mape, group_mape, pred, grp, diagnostics = (
            loco_exact.evaluate_generalized_outer_fold(heldout, params)
        )
        group_metric = "operating_condition_clusters"

    return float(cell_mape), float(group_mape), pred, grp, diagnostics, group_metric


def _decorate_predictions(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    df = df.copy()
    if "absolute_error" not in df.columns and {"cycle_life", "prediction"}.issubset(df.columns):
        df["absolute_error"] = np.abs(df["cycle_life"] - df["prediction"])
    if "ape" not in df.columns and {"cycle_life", "prediction"}.issubset(df.columns):
        df["ape"] = np.abs(df["cycle_life"] - df["prediction"]) / df["cycle_life"]
    if "ape" in df.columns and "ape_percent" not in df.columns:
        df["ape_percent"] = 100.0 * df["ape"]
    for k in PARAM_KEYS:
        df[k] = float(params[k])
    return df


def _load_completed_trials(path: Path, profile: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if len(df) == 0:
        return df
    if "grid_profile" not in df.columns or not np.all(df["grid_profile"] == profile):
        raise RuntimeError(
            f"Existing trial file {path} was not generated with grid profile {profile}. "
            "Use --restart or a different output directory."
        )
    return df


def run_fold(
    heldout: str,
    out_root: Path,
    profile: str,
    checkpoint_every: int,
    restart: bool,
):
    heldout = heldout.upper()
    if heldout not in ALL_CHEMISTRIES:
        raise ValueError(f"Unknown heldout chemistry {heldout}")

    fold_dir = out_root / heldout.lower()
    fold_dir.mkdir(parents=True, exist_ok=True)
    trial_path = fold_dir / "expanded_hyperparameter_trials.csv"

    print("=" * 96)
    print(f"EXPANDED LOCO HYPERPARAMETER SWEEP: {heldout}")
    print("=" * 96)

    # ------------------------------------------------------------------
    # 1. Build the exact outer-training rows once for this chemistry.
    # ------------------------------------------------------------------
    f0, l0, f50, l50 = loco_exact.make_outer_training_raw(heldout)
    print(f"Inner-CV training rows: {len(f0)}")

    # ------------------------------------------------------------------
    # 2. Original/narrow LOCO search. This is both the reference and the RNG
    #    control for fair final-evaluation comparisons.
    # ------------------------------------------------------------------
    print("\nRunning original narrow-search reference...")
    reference_params, reference_cv_mape, reference_study = (
        loco_exact.optimize_paper_hyperparameters(heldout, f0, l0, f50, l50)
    )
    reference_state = np.random.get_state()
    save_rng_state(fold_dir / "reference_postsearch_numpy_rng_state.pkl", reference_state)
    reference_study.trials_dataframe().to_csv(
        fold_dir / "reference_narrow_hyperparameter_trials.csv", index=False
    )

    # Directly score the selected reference tuple using the same explicit
    # scorer used by every expanded-grid point. This keeps the reported CV
    # comparison on one implementation path.
    reference_cv_direct = score_public_cv_direct(reference_params, f0, l0, f50, l50)
    print(f"Reference params: {reference_params}")
    print(f"Reference Optuna CV MAPE: {100*reference_cv_mape:.4f}%")
    print(f"Reference direct CV MAPE: {100*reference_cv_direct:.4f}%")

    # ------------------------------------------------------------------
    # 3. Expanded deterministic grid, with checkpoint/resume support.
    # ------------------------------------------------------------------
    combos = enumerate_grid(profile)
    print(f"\nExpanded grid profile: {profile}")
    print(f"Expanded combinations: {len(combos)}")

    if restart and trial_path.exists():
        trial_path.unlink()

    existing = _load_completed_trials(trial_path, profile)
    completed = set()
    rows = []
    if len(existing):
        completed = set(existing["combo_index"].astype(int).tolist())
        rows = existing.to_dict("records")
        print(f"Resuming from {len(completed)} completed combinations.")

    pending = [c for c in combos if c["combo_index"] not in completed]
    for n, combo in enumerate(pending, start=1):
        params = {k: combo[k] for k in PARAM_KEYS}
        try:
            cv_mape = score_public_cv_direct(params, f0, l0, f50, l50)
            status = "ok"
            error = ""
        except Exception as exc:  # retain failed tuples rather than abort whole sweep
            cv_mape = np.inf
            status = "failed"
            error = repr(exc)

        rows.append({
            "grid_profile": profile,
            **combo,
            "cv_cell_mape": float(cv_mape),
            "cv_cell_mape_percent": (
                100.0 * float(cv_mape) if np.isfinite(cv_mape) else np.inf
            ),
            "status": status,
            "error": error,
        })

        done = len(completed) + n
        if n % checkpoint_every == 0 or n == len(pending):
            trial_df = pd.DataFrame(rows).sort_values("combo_index")
            trial_df.to_csv(trial_path, index=False)
            valid = trial_df[np.isfinite(trial_df["cv_cell_mape"])]
            if len(valid):
                best = valid.loc[valid["cv_cell_mape"].idxmin()]
                print(
                    f"[{done}/{len(combos)}] best CV={100*best['cv_cell_mape']:.3f}% "
                    f"params=({best['alpha_f_sbi']}, {best['C_f_ope']}, "
                    f"{best['epsilon_f_ope']}, {best['l1_ratio']})",
                    flush=True,
                )
            else:
                print(f"[{done}/{len(combos)}] no successful expanded trials", flush=True)

    trial_df = pd.DataFrame(rows).sort_values("combo_index").reset_index(drop=True)
    if len(trial_df) != len(combos):
        raise RuntimeError(
            f"Expected {len(combos)} expanded trials, found {len(trial_df)} in {trial_path}"
        )
    trial_df.to_csv(trial_path, index=False)

    successful = trial_df[
        (trial_df["status"] == "ok") & np.isfinite(trial_df["cv_cell_mape"])
    ].copy()
    if successful.empty:
        raise RuntimeError(f"{heldout}: every expanded-grid trial failed")

    best_row = successful.loc[successful["cv_cell_mape"].idxmin()]
    best_params = _params_from_row(best_row)
    best_cv_mape = float(best_row["cv_cell_mape"])
    print(f"\nExpanded best params: {best_params}")
    print(f"Expanded best CV MAPE: {100*best_cv_mape:.4f}%")

    # Rank the original reference tuple among expanded-grid trials only when it
    # is actually present in this coarse grid. Most LOCO reference optima use
    # values (e.g. alpha=0.9/1.0/1.1) that broad_v1 does not contain.
    ref_in_grid = successful[
        np.logical_and.reduce([
            np.isclose(successful[k].astype(float), float(reference_params[k]))
            for k in PARAM_KEYS
        ])
    ]
    reference_grid_rank = None
    if len(ref_in_grid) == 1:
        ordered = successful.sort_values(["cv_cell_mape", "combo_index"]).reset_index(drop=True)
        ref_idx = int(ref_in_grid.iloc[0]["combo_index"])
        reference_grid_rank = int(ordered.index[ordered["combo_index"] == ref_idx][0] + 1)

    # ------------------------------------------------------------------
    # 4. Final held-out evaluations with IDENTICAL pre-MI RNG state.
    # ------------------------------------------------------------------
    print("\nEvaluating reference and expanded optima with identical RNG state...")
    (
        ref_cell_mape,
        ref_group_mape,
        ref_pred,
        ref_grp,
        ref_diag,
        group_metric,
    ) = _evaluate_outer(heldout, reference_params, reference_state)

    (
        expanded_cell_mape,
        expanded_group_mape,
        expanded_pred,
        expanded_grp,
        expanded_diag,
        expanded_group_metric,
    ) = _evaluate_outer(heldout, best_params, reference_state)

    if group_metric != expanded_group_metric:
        raise AssertionError("Reference and expanded group metrics differ unexpectedly")

    _decorate_predictions(ref_pred, reference_params).to_csv(
        fold_dir / "reference_cell_predictions_same_rng.csv", index=False
    )
    _decorate_predictions(expanded_pred, best_params).to_csv(
        fold_dir / "expanded_best_cell_predictions.csv", index=False
    )
    _decorate_predictions(ref_grp, reference_params).to_csv(
        fold_dir / "reference_group_predictions_same_rng.csv", index=False
    )
    _decorate_predictions(expanded_grp, best_params).to_csv(
        fold_dir / "expanded_best_group_predictions.csv", index=False
    )

    summary = {
        "heldout": heldout,
        "grid_profile": profile,
        "n_expanded_combinations": int(len(combos)),
        "n_successful_expanded_trials": int(len(successful)),
        "group_metric": group_metric,
        "reference_alpha_f_sbi": float(reference_params["alpha_f_sbi"]),
        "reference_C_f_ope": float(reference_params["C_f_ope"]),
        "reference_epsilon_f_ope": float(reference_params["epsilon_f_ope"]),
        "reference_l1_ratio": float(reference_params["l1_ratio"]),
        "reference_cv_cell_mape": float(reference_cv_direct),
        "reference_optuna_cv_cell_mape": float(reference_cv_mape),
        "reference_cell_mape": float(ref_cell_mape),
        "reference_group_mape": float(ref_group_mape),
        "reference_grid_rank": reference_grid_rank,
        "expanded_alpha_f_sbi": float(best_params["alpha_f_sbi"]),
        "expanded_C_f_ope": float(best_params["C_f_ope"]),
        "expanded_epsilon_f_ope": float(best_params["epsilon_f_ope"]),
        "expanded_l1_ratio": float(best_params["l1_ratio"]),
        "expanded_cv_cell_mape": float(best_cv_mape),
        "expanded_cell_mape": float(expanded_cell_mape),
        "expanded_group_mape": float(expanded_group_mape),
        "cv_mape_change": float(best_cv_mape - reference_cv_direct),
        "cell_mape_change": float(expanded_cell_mape - ref_cell_mape),
        "group_mape_change": float(expanded_group_mape - ref_group_mape),
        "reference_diagnostics": ref_diag,
        "expanded_diagnostics": expanded_diag,
    }

    with (fold_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    pd.DataFrame([{
        k: v for k, v in summary.items()
        if not isinstance(v, (dict, list))
    }]).to_csv(fold_dir / "summary.csv", index=False)

    print("\n" + "-" * 96)
    print(f"{heldout} FINAL COMPARISON")
    print("-" * 96)
    print(f"Reference CV MAPE:      {100*reference_cv_direct:.4f}%")
    print(f"Expanded CV MAPE:       {100*best_cv_mape:.4f}%")
    print(f"Reference cell MAPE:    {100*ref_cell_mape:.4f}%")
    print(f"Expanded cell MAPE:     {100*expanded_cell_mape:.4f}%")
    print(f"Reference group MAPE:   {100*ref_group_mape:.4f}%")
    print(f"Expanded group MAPE:    {100*expanded_group_mape:.4f}%")
    print(f"Saved: {fold_dir}")


def aggregate(out_root: Path):
    rows = []
    missing = []
    for heldout in ALL_CHEMISTRIES:
        path = out_root / heldout.lower() / "summary.json"
        if not path.exists():
            missing.append(str(path))
            continue
        with path.open() as f:
            raw = json.load(f)
        rows.append({k: v for k, v in raw.items() if not isinstance(v, (dict, list))})

    if missing:
        raise FileNotFoundError("Missing fold summaries:\n  " + "\n  ".join(missing))

    order = {x: i for i, x in enumerate(ALL_CHEMISTRIES)}
    df = pd.DataFrame(rows)
    df["_order"] = df["heldout"].map(order)
    df = df.sort_values("_order").drop(columns="_order")
    df.to_csv(out_root / "loco_expanded_summary.csv", index=False)

    param_cols = [
        "heldout",
        "reference_alpha_f_sbi", "reference_C_f_ope",
        "reference_epsilon_f_ope", "reference_l1_ratio",
        "expanded_alpha_f_sbi", "expanded_C_f_ope",
        "expanded_epsilon_f_ope", "expanded_l1_ratio",
        "reference_cv_cell_mape", "expanded_cv_cell_mape",
        "reference_cell_mape", "expanded_cell_mape",
        "reference_group_mape", "expanded_group_mape",
    ]
    df[param_cols].to_csv(out_root / "loco_expanded_chosen_parameters.csv", index=False)

    print("\n" + "=" * 120)
    print("COMBINED EXPANDED LOCO SUMMARY")
    print("=" * 120)
    show = [
        "heldout",
        "reference_cv_cell_mape", "expanded_cv_cell_mape",
        "reference_cell_mape", "expanded_cell_mape",
        "reference_group_mape", "expanded_group_mape",
        "expanded_alpha_f_sbi", "expanded_C_f_ope",
        "expanded_epsilon_f_ope", "expanded_l1_ratio",
    ]
    printable = df[show].copy()
    for c in [x for x in printable.columns if "mape" in x]:
        printable[c] = 100.0 * printable[c]
    print(printable.to_string(index=False))
    print(f"\nSaved: {out_root / 'loco_expanded_summary.csv'}")
    print(f"Saved: {out_root / 'loco_expanded_chosen_parameters.csv'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--heldout",
        choices=list(ALL_CHEMISTRIES),
        help="Run one independent expanded LOCO fold.",
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Merge completed per-chemistry summary.json files and exit.",
    )
    parser.add_argument("--profile", choices=list(GRID_PROFILES), default="broad_v1")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("loco_expanded_hyperparameter_results"),
    )
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Discard an existing expanded trial checkpoint for this chemistry.",
    )
    parser.add_argument("--allow-numpy-mismatch", action="store_true")
    args = parser.parse_args()

    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be >= 1")

    require_paper_numpy(args.allow_numpy_mismatch)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate:
        aggregate(args.out_dir)
        return
    if args.heldout is None:
        parser.error("Provide --heldout CHEMISTRY, or use --aggregate")

    run_fold(
        heldout=args.heldout,
        out_root=args.out_dir,
        profile=args.profile,
        checkpoint_every=args.checkpoint_every,
        restart=args.restart,
    )


if __name__ == "__main__":
    main()
