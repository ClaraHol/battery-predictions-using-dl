"""
Audit the paper's released hyperparameter CV objective against our nested reimplementation.

Purpose
-------
The POUCH positive-control hyperparameter search selected parameters that gave much
worse pouch performance than the previously validated fixed configuration. This
script isolates whether our nested CV objective differs from the released paper code.

It evaluates fixed hyperparameter points through BOTH paths:

1. RELEASED path:
   original_paper_case1_main.objective_linear_k_fold(...)

2. NESTED path:
   run_paper_oracle_hyperparam_fold.evaluate_inner_grid_point(...)

Both paths receive the exact same train_feat/train_label arrays produced by the
released case1_data_preparation.py on the paper .npy files.

The script also instruments each path at the train_validation boundary and saves
per-fold hashes/counts/MAPEs. If the hashes match but the fold MAPE differs, the
problem is inside train_validation. If the hashes differ, the divergence occurs
upstream in fold construction / feature construction / normalization / cluster
filtering.

Expected usage from repository root
-----------------------------------
python3 -u -m project.src.oracle.oracle2.audit_paper_hyperparameter_objective

or

python3 -u project/src/oracle/oracle2/audit_paper_hyperparameter_objective.py

Required neighboring files
--------------------------
original_paper_case1_main.py
original_paper_case1_data_preparation.py
original_paper_data_preparation_k_fold.py
run_paper_oracle_hyperparam_fold.py
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

# =============================================================================
# EDITABLE DEFAULTS
# =============================================================================

DATA_DIR = Path("/work3/claho/battery_datasets/pouch_cells/raw_feature_data")
DEFAULT_OUTPUT_DIR = Path(
    "/work3/s214728/battery-predictions/models/oracle2/"
    "paper_hyperparameter_objective_audit"
)

DEFAULT_POINTS = (
    {
        "name": "known_good_fixed",
        "alpha_f_sbi": 0.8,
        "C_f_ope": 1.4,
        "epsilon_f_ope": 0.2,
        "l1_ratio": 0.8,
    },
    {
        "name": "nested_search_selected",
        "alpha_f_sbi": 1.1,
        "C_f_ope": 0.9,
        "epsilon_f_ope": 0.1,
        "l1_ratio": 0.4,
    },
)

# =============================================================================
# Path/module helpers
# =============================================================================


def candidate_roots() -> list[Path]:
    script = Path(__file__).resolve()
    roots = [script.parent, Path.cwd().resolve()]
    for i in range(1, min(len(script.parents), 7)):
        roots.append(script.parents[i])
    out: list[Path] = []
    seen: set[Path] = set()
    for r in roots:
        r = r.resolve()
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def resolve_file(explicit: Path | None, names: tuple[str, ...], label: str) -> Path:
    if explicit is not None:
        p = explicit.expanduser()
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Explicit {label} not found: {p}")
        return p

    attempted: list[Path] = []
    for root in candidate_roots():
        for name in names:
            for p in (
                root / name,
                root / "project" / "src" / "oracle" / "oracle2" / name,
                root / "src" / "oracle" / "oracle2" / name,
            ):
                p = p.resolve()
                attempted.append(p)
                if p.exists():
                    return p

    msg = "\n  ".join(str(p) for p in dict.fromkeys(attempted))
    raise FileNotFoundError(
        f"Could not find {label} ({', '.join(names)}). Tried:\n  {msg}"
    )


def import_module_from_file(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def import_case1_data_prep(path: Path, data_dir: Path):
    """Import released data prep while remapping /data/raw_feature/*.npy."""
    real_np_load = np.load

    def mapped_load(file, *args, **kwargs):
        s = str(file)
        if s.startswith("/data/raw_feature/"):
            file = data_dir / Path(s).name
        return real_np_load(file, *args, **kwargs)

    np.load = mapped_load
    try:
        # Use the exact module name expected by original_paper_case1_main.py.
        return import_module_from_file(path, "case1_data_preparation")
    finally:
        np.load = real_np_load


# =============================================================================
# Stable fingerprints of train_validation inputs
# =============================================================================


def array_digest(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
    h.update(a.tobytes())
    return h.hexdigest()


def nested_digest(xs) -> str:
    h = hashlib.sha256()
    for x in xs:
        h.update(array_digest(np.asarray(x)).encode())
    return h.hexdigest()


def coords_digest(xs) -> str:
    if len(xs) == 0:
        return hashlib.sha256(b"empty").hexdigest()
    return array_digest(np.asarray(xs, dtype=float))


def rng_state_copy():
    state = np.random.get_state()
    return (state[0], state[1].copy(), state[2], state[3], state[4])


def restore_rng_state(state) -> None:
    np.random.set_state((state[0], state[1].copy(), state[2], state[3], state[4]))


def summarize_boundary(path_name, call_index, coords_train, data_train, coords_test, data_test):
    train_sizes = [int(np.asarray(x).shape[0]) for x in data_train]
    test_sizes = [int(np.asarray(x).shape[0]) for x in data_test]
    return {
        "path": path_name,
        "fold": call_index,
        "n_train_clusters": len(data_train),
        "n_test_clusters": len(data_test),
        "n_train_cells": int(sum(train_sizes)),
        "n_test_cells": int(sum(test_sizes)),
        "train_cluster_sizes": json.dumps(train_sizes),
        "test_cluster_sizes": json.dumps(test_sizes),
        "train_coords_hash": coords_digest(coords_train),
        "test_coords_hash": coords_digest(coords_test),
        "train_data_hash": nested_digest(data_train),
        "test_data_hash": nested_digest(data_test),
    }


# =============================================================================
# Instrumented objective runners
# =============================================================================


def run_released_objective(original_main, params, train_arrays):
    records: list[dict] = []
    captured_inputs: list[dict] = []
    original_train_validation = original_main.train_validation

    def wrapped_train_validation(
        coordinate_3d_list_train,
        data_list_train,
        coordinate_3d_list_test,
        data_list_test,
        alpha_f_sbi,
        C_f_ope,
        epsilon_f_ope,
        feat_num,
        l1_ratio,
    ):
        fold = len(records)
        row = summarize_boundary(
            "released",
            fold,
            coordinate_3d_list_train,
            data_list_train,
            coordinate_3d_list_test,
            data_list_test,
        )
        state = rng_state_copy()
        captured_inputs.append(
            {
                "rng_state": state,
                "coords_train": copy.deepcopy(coordinate_3d_list_train),
                "data_train": [np.asarray(x).copy() for x in data_list_train],
                "coords_test": copy.deepcopy(coordinate_3d_list_test),
                "data_test": [np.asarray(x).copy() for x in data_list_test],
            }
        )
        mape = original_train_validation(
            coordinate_3d_list_train,
            data_list_train,
            coordinate_3d_list_test,
            data_list_test,
            alpha_f_sbi,
            C_f_ope,
            epsilon_f_ope,
            feat_num,
            l1_ratio,
        )
        row["fold_mape"] = float(mape)
        records.append(row)
        return mape

    original_main.train_validation = wrapped_train_validation
    try:
        trial = optuna.trial.FixedTrial(
            {
                "alpha_f_sbi": params["alpha_f_sbi"],
                "C_f_ope": params["C_f_ope"],
                "epsilon_f_ope": params["epsilon_f_ope"],
                "l1_ratio": params["l1_ratio"],
            }
        )
        t0, l0, t50, l50 = train_arrays
        objective = original_main.objective_linear_k_fold(
            trial, t0.copy(), l0.copy(), t50.copy(), l50.copy()
        )
    finally:
        original_main.train_validation = original_train_validation

    return float(-objective), records, captured_inputs, original_train_validation


def run_nested_objective(nested_module, kfold_module, params, train_arrays):
    records: list[dict] = []
    captured_inputs: list[dict] = []
    original_train_validation = nested_module.train_validation

    def wrapped_train_validation(
        coordinate_3d_list_train,
        data_list_train,
        coordinate_3d_list_test,
        data_list_test,
        alpha_f_sbi,
        C_f_ope,
        epsilon_f_ope,
        l1_ratio,
    ):
        fold = len(records)
        row = summarize_boundary(
            "nested",
            fold,
            coordinate_3d_list_train,
            data_list_train,
            coordinate_3d_list_test,
            data_list_test,
        )
        state = rng_state_copy()
        captured_inputs.append(
            {
                "rng_state": state,
                "coords_train": copy.deepcopy(coordinate_3d_list_train),
                "data_train": [np.asarray(x).copy() for x in data_list_train],
                "coords_test": copy.deepcopy(coordinate_3d_list_test),
                "data_test": [np.asarray(x).copy() for x in data_list_test],
            }
        )
        mape = original_train_validation(
            coordinate_3d_list_train,
            data_list_train,
            coordinate_3d_list_test,
            data_list_test,
            alpha_f_sbi,
            C_f_ope,
            epsilon_f_ope,
            l1_ratio,
        )
        row["fold_mape"] = float(mape)
        records.append(row)
        return mape

    nested_module.train_validation = wrapped_train_validation
    try:
        t0, l0, t50, l50 = train_arrays
        mape = nested_module.evaluate_inner_grid_point(
            kfold_module,
            t0.copy(),
            l0.copy(),
            t50.copy(),
            l50.copy(),
            {
                "alpha_f_sbi": params["alpha_f_sbi"],
                "C_f_ope": params["C_f_ope"],
                "epsilon_f_ope": params["epsilon_f_ope"],
                "l1_ratio": params["l1_ratio"],
            },
        )
    finally:
        nested_module.train_validation = original_train_validation

    return float(mape), records, captured_inputs, original_train_validation


def cross_evaluate_fold_inputs(
    params,
    released_inputs,
    nested_inputs,
    released_train_validation,
    nested_train_validation,
):
    """Run both train_validation implementations on each captured boundary input."""
    rows = []
    n = min(len(released_inputs), len(nested_inputs))
    for fold in range(n):
        for source_name, captured in (
            ("released_boundary", released_inputs[fold]),
            ("nested_boundary", nested_inputs[fold]),
        ):
            # Released train_validation signature includes feat_num.
            restore_rng_state(captured["rng_state"])
            r_mape = released_train_validation(
                copy.deepcopy(captured["coords_train"]),
                [x.copy() for x in captured["data_train"]],
                copy.deepcopy(captured["coords_test"]),
                [x.copy() for x in captured["data_test"]],
                params["alpha_f_sbi"],
                params["C_f_ope"],
                params["epsilon_f_ope"],
                28,
                params["l1_ratio"],
            )

            restore_rng_state(captured["rng_state"])
            n_mape = nested_train_validation(
                copy.deepcopy(captured["coords_train"]),
                [x.copy() for x in captured["data_train"]],
                copy.deepcopy(captured["coords_test"]),
                [x.copy() for x in captured["data_test"]],
                params["alpha_f_sbi"],
                params["C_f_ope"],
                params["epsilon_f_ope"],
                params["l1_ratio"],
            )

            rows.append(
                {
                    "fold": fold,
                    "source_boundary": source_name,
                    "released_train_validation_mape": float(r_mape),
                    "nested_train_validation_mape": float(n_mape),
                    "absolute_difference": float(abs(r_mape - n_mape)),
                }
            )
    return rows


# =============================================================================
# Main
# =============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--case1-main", type=Path, default=None)
    parser.add_argument("--case1-prep", type=Path, default=None)
    parser.add_argument("--kfold-script", type=Path, default=None)
    parser.add_argument("--nested-script", type=Path, default=None)
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    case1_main_path = resolve_file(
        args.case1_main,
        ("original_paper_case1_main.py",),
        "released case1 main",
    )
    case1_prep_path = resolve_file(
        args.case1_prep,
        ("original_paper_case1_data_preparation.py", "case1_data_preparation.py"),
        "released case1 data preparation",
    )
    kfold_path = resolve_file(
        args.kfold_script,
        ("original_paper_data_preparation_k_fold.py", "data_preparation_k_fold.py"),
        "released k-fold data preparation",
    )
    nested_path = resolve_file(
        args.nested_script,
        ("run_paper_oracle_hyperparam_fold.py",),
        "nested hyperparameter fold script",
    )

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    print("Data dir:", data_dir)
    print("Released case1 main:", case1_main_path)
    print("Released case1 prep:", case1_prep_path)
    print("Released k-fold prep:", kfold_path)
    print("Nested objective:", nested_path)

    # Import aliases required by the released case1 main.
    kfold_module = import_module_from_file(kfold_path, "data_preparation_k_fold")
    data_module = import_case1_data_prep(case1_prep_path, data_dir)
    original_main = import_module_from_file(case1_main_path, "paper_case1_main_objective_audit")
    nested_module = import_module_from_file(nested_path, "nested_hyperparam_objective_audit")

    # Generate the exact paper hyperparameter-optimization population once.
    *_, train_feat_0, train_label_0 = data_module.generate_data_list_group_mape(0)
    *_, train_feat_50, train_label_50 = data_module.generate_data_list_group_mape(50)
    train_arrays = (
        np.asarray(train_feat_0).copy(),
        np.asarray(train_label_0).copy(),
        np.asarray(train_feat_50).copy(),
        np.asarray(train_label_50).copy(),
    )

    print("Optimization pool EFC0:", train_arrays[0].shape, train_arrays[1].shape)
    print("Optimization pool EFC50:", train_arrays[2].shape, train_arrays[3].shape)

    summary_rows = []
    fold_rows = []
    cross_rows = []

    for point in DEFAULT_POINTS:
        params = {k: v for k, v in point.items() if k != "name"}
        name = point["name"]
        print("\n===", name, params, "===")

        # Each path gets the same RNG starting point. The released k-fold function
        # itself resets np.random.seed(0), but this also makes the audit explicit.
        np.random.seed(0)
        released_mape, released_records, released_inputs, released_tv = run_released_objective(
            original_main, params, train_arrays
        )

        np.random.seed(0)
        nested_mape, nested_records, nested_inputs, nested_tv = run_nested_objective(
            nested_module, kfold_module, params, train_arrays
        )

        print(f"Released CV MAPE: {released_mape:.12f}")
        print(f"Nested   CV MAPE: {nested_mape:.12f}")
        print(f"Absolute difference: {abs(released_mape - nested_mape):.12g}")

        summary_rows.append(
            {
                "parameter_point": name,
                **params,
                "released_cv_mape": released_mape,
                "nested_cv_mape": nested_mape,
                "absolute_difference": abs(released_mape - nested_mape),
            }
        )

        # Merge fold boundary diagnostics side-by-side.
        for fold in range(max(len(released_records), len(nested_records))):
            rr = released_records[fold] if fold < len(released_records) else {}
            nr = nested_records[fold] if fold < len(nested_records) else {}
            row = {
                "parameter_point": name,
                "fold": fold,
                "released_fold_mape": rr.get("fold_mape", np.nan),
                "nested_fold_mape": nr.get("fold_mape", np.nan),
            }
            for key in (
                "n_train_clusters",
                "n_test_clusters",
                "n_train_cells",
                "n_test_cells",
                "train_cluster_sizes",
                "test_cluster_sizes",
                "train_coords_hash",
                "test_coords_hash",
                "train_data_hash",
                "test_data_hash",
            ):
                row[f"released_{key}"] = rr.get(key)
                row[f"nested_{key}"] = nr.get(key)
            row["train_coords_match"] = rr.get("train_coords_hash") == nr.get("train_coords_hash")
            row["test_coords_match"] = rr.get("test_coords_hash") == nr.get("test_coords_hash")
            row["train_data_match"] = rr.get("train_data_hash") == nr.get("train_data_hash")
            row["test_data_match"] = rr.get("test_data_hash") == nr.get("test_data_hash")
            fold_rows.append(row)

        # If boundary inputs are the same, this proves whether train_validation
        # itself is equivalent. If they differ, the cross-evaluation still helps.
        for row in cross_evaluate_fold_inputs(
            params,
            released_inputs,
            nested_inputs,
            released_tv,
            nested_tv,
        ):
            row["parameter_point"] = name
            cross_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    fold_df = pd.DataFrame(fold_rows)
    cross_df = pd.DataFrame(cross_rows)

    summary_df.to_csv(out_dir / "objective_comparison.csv", index=False)
    fold_df.to_csv(out_dir / "fold_boundary_comparison.csv", index=False)
    cross_df.to_csv(out_dir / "train_validation_crosscheck.csv", index=False)

    run_summary = {
        "data_dir": str(data_dir),
        "case1_main": str(case1_main_path),
        "case1_prep": str(case1_prep_path),
        "kfold_script": str(kfold_path),
        "nested_script": str(nested_path),
        "optimization_pool": {
            "efc0_features_shape": list(train_arrays[0].shape),
            "efc0_labels_shape": list(train_arrays[1].shape),
            "efc50_features_shape": list(train_arrays[2].shape),
            "efc50_labels_shape": list(train_arrays[3].shape),
        },
        "parameter_points": DEFAULT_POINTS,
        "results": summary_rows,
        "numpy_version": np.__version__,
        "optuna_version": optuna.__version__,
    }
    try:
        import sklearn
        run_summary["sklearn_version"] = sklearn.__version__
    except Exception:
        pass

    with open(out_dir / "audit_run_summary.json", "w") as f:
        json.dump(run_summary, f, indent=2)

    print("\nSaved audit to", out_dir)
    print(summary_df.to_string(index=False))

    if np.allclose(
        summary_df["released_cv_mape"],
        summary_df["nested_cv_mape"],
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    ):
        print("\nRESULT: released and nested CV objectives agree numerically.")
    else:
        print("\nRESULT: released and nested CV objectives DIFFER. Inspect fold_boundary_comparison.csv.")


if __name__ == "__main__":
    main()
