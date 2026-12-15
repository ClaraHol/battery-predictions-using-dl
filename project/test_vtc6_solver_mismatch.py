"""
Paired VTC6 solver-mismatch test.

Purpose
-------
Compare the original PyBaMM CasadiSolver implementation against the current
IDAKLUSolver implementation using the EXACT SAME VTC6 parameter draws.

This isolates the solver as the only intended difference:
    - same VTC6 parameterization
    - same theta draws
    - same current (0.6 A)
    - same t_typ and t_sim
    - same DFN options
    - same mesh
    - same tolerances
    - same 3*t_sim simulation horizon

The script deliberately does NOT use the current battery_simulator.py because
that file currently evaluates to t_sim. Both test solvers below evaluate to
3*t_sim, matching the original implementation and making this a clean solver
comparison.

Edit the constants in the CONFIG section before running on HPC.
"""

from pathlib import Path
import csv
import importlib
import sys
import time

import numpy as np
import torch
import pybamm


# ============================================================================
# CONFIG
# ============================================================================

# Project root on HPC.

PROJECT_ROOT = Path(__file__).resolve().parent

# Existing full-curve dataset containing the theta draws.
DATASET_PATH = PROJECT_ROOT / "models" / "Full_simulations" / "dataset_VTC6_full_curves.pt"

# VTC6 parameter module used by the original simulation.
PARAMETER_MODULE = "src.simulation.parameters.parameter_VTC6"

# Existing duration summary from the 1000-simulation diagnostic.
# Used only to choose a representative subset. It is NOT used in the solver
# comparison itself.
DURATION_SUMMARY_PATH = Path("/zhome/e3/5/167986/Desktop/battery-predictions-using-dl/vtc6_full_curve_comparison/simulation_curve_summary.csv")

# Output.
OUTPUT_DIR = PROJECT_ROOT / "models" / "solver_mismatch_vtc6"
RESULTS_CSV = OUTPUT_DIR / "solver_mismatch_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "solver_mismatch_summary.csv"

# VTC6 operating conditions from the original generator.
Q_RATED = 3.0
CURRENT = 0.6
DOD = 1.0
T_TYP = abs(3600.0 * Q_RATED * DOD / CURRENT)  # 18000 s
T_SIM = abs(int(3700.0 * Q_RATED * DOD / CURRENT))  # 18500 s
T_END = 3.0 * T_SIM
N_EVAL = 1000

# Number of parameter draws to compare.
# All simulations reaching >= 0.99 t_typ are included, plus representative
# shorter cases and a deterministic random sample.
N_RANDOM = 40
RANDOM_SEED = 12345

# Threshold used to flag a meaningful solver duration mismatch.
DURATION_MISMATCH_ABS_S = 300.0
DURATION_MISMATCH_REL = 0.02


# ============================================================================
# PARAMETER / THETA LOADING
# ============================================================================


def load_theta(dataset_path):
    """Extract the Nx11 theta tensor from several possible torch-save layouts."""
    obj = torch.load(dataset_path, map_location="cpu")

    candidates = []

    def visit(x, path="root"):
        if isinstance(x, torch.Tensor):
            if x.ndim == 2 and x.shape[1] == 11:
                candidates.append((path, x))
            return
        if isinstance(x, np.ndarray):
            if x.ndim == 2 and x.shape[1] == 11:
                candidates.append((path, torch.as_tensor(x)))
            return
        if isinstance(x, (tuple, list)):
            for i, item in enumerate(x):
                visit(item, f"{path}[{i}]")
            return
        if isinstance(x, dict):
            for key, item in x.items():
                visit(item, f"{path}[{key!r}]")

    visit(obj)

    if not candidates:
        raise ValueError(
            "Could not find an Nx11 theta array in the saved dataset. "
            f"Dataset: {dataset_path}"
        )

    # Prefer a candidate whose name/path contains theta.
    theta_candidates = [
        (path, tensor) for path, tensor in candidates if "theta" in path.lower()
    ]
    if theta_candidates:
        path, theta = theta_candidates[0]
    else:
        path, theta = candidates[0]

    print(f"Loaded theta from {path}: shape={tuple(theta.shape)}")
    return theta.detach().cpu().numpy()


def load_parameter_module():
    module = importlib.import_module(PARAMETER_MODULE)
    return module


def theta_to_params(theta_row, parameter_module):
    """Convert the stored SBI theta representation into physical parameters."""
    params_log = parameter_module.params_log
    params_log_flag = parameter_module.params_log_flag
    params_setting = parameter_module.params_setting

    physical = []
    for j in range(11):
        if list(params_log_flag.values())[j] == 1:
            physical.append(10.0 ** float(theta_row[j]))
        else:
            physical.append(float(theta_row[j]))

    return params_setting(physical)


# ============================================================================
# EXACT SOLVER IMPLEMENTATIONS
# ============================================================================


def build_common_simulation(params):
    """Build the common DFN model, parameters, mesh, and t_eval."""
    options = {"SEI": "constant", "SEI film resistance": "distributed"}
    model = pybamm.lithium_ion.DFN(options=options)

    parameter_values = pybamm.ParameterValues(params)

    var_pts = {
        "x_n": 20,
        "x_s": 10,
        "x_p": 20,
        "r_n": 20,
        "r_p": 20,
    }

    t_eval = np.linspace(0, T_END, num=N_EVAL)
    return model, parameter_values, var_pts, t_eval


def run_casadi(theta_row, parameter_module):
    """Original Code Ocean solver path."""
    params = theta_to_params(theta_row, parameter_module)
    params["Current function [A]"] = CURRENT

    model, parameter_values, var_pts, t_eval = build_common_simulation(params)

    solver = pybamm.CasadiSolver(
        mode="safe",
        rtol=1e-3,
        atol=1e-3,
        return_solution_if_failed_early=True,
    )

    sim = pybamm.Simulation(
        model,
        parameter_values=parameter_values,
        solver=solver,
        var_pts=var_pts,
    )

    try:
        sim.solve(t_eval=t_eval)
        solution = sim.solution
        return extract_solution(solution), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def run_idaklu(theta_row, parameter_module):
    """Current solver path, with 3*t_sim for a fair solver-only comparison."""
    params = theta_to_params(theta_row, parameter_module)
    params["Current function [A]"] = CURRENT

    model, parameter_values, var_pts, t_eval = build_common_simulation(params)

    solver = pybamm.IDAKLUSolver(
        rtol=1e-3,
        atol=1e-3,
        options={"dt_min": 1e-6},
    )

    sim = pybamm.Simulation(
        model,
        parameter_values=parameter_values,
        solver=solver,
        var_pts=var_pts,
    )

    try:
        sim.solve(t_eval=t_eval)
        solution = sim.solution
        return extract_solution(solution), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


# ============================================================================
# SOLUTION COMPARISON
# ============================================================================


def extract_solution(solution):
    time_s = np.asarray(solution["Time [s]"].entries, dtype=float)
    voltage_v = np.asarray(solution["Terminal voltage [V]"].entries, dtype=float)

    if time_s.size == 0 or voltage_v.size == 0:
        raise ValueError("Empty PyBaMM solution")

    return {
        "time_s": time_s,
        "voltage_v": voltage_v,
    }


def compare_solutions(casadi, idaklu):
    if casadi is None or idaklu is None:
        return {
            "both_solved": False,
            "duration_diff_s": np.nan,
            "duration_diff_rel": np.nan,
            "voltage_rmse_v": np.nan,
            "voltage_max_abs_diff_v": np.nan,
            "common_end_s": np.nan,
        }

    t_c = casadi["time_s"]
    v_c = casadi["voltage_v"]
    t_i = idaklu["time_s"]
    v_i = idaklu["voltage_v"]

    end_c = float(t_c[-1])
    end_i = float(t_i[-1])
    common_end = min(end_c, end_i)

    # Compare both voltage curves only over their common physical interval.
    # Use the denser native solution points directly through interpolation.
    if common_end <= 0:
        rmse = np.nan
        max_abs = np.nan
    else:
        mask_c = t_c <= common_end
        mask_i = t_i <= common_end
        t_common = np.linspace(0.0, common_end, 500)
        vc = np.interp(t_common, t_c[mask_c], v_c[mask_c])
        vi = np.interp(t_common, t_i[mask_i], v_i[mask_i])
        delta = vc - vi
        rmse = float(np.sqrt(np.mean(delta**2)))
        max_abs = float(np.max(np.abs(delta)))

    duration_diff = end_i - end_c
    duration_diff_rel = duration_diff / T_TYP

    return {
        "both_solved": True,
        "duration_diff_s": duration_diff,
        "duration_diff_rel": duration_diff_rel,
        "voltage_rmse_v": rmse,
        "voltage_max_abs_diff_v": max_abs,
        "common_end_s": common_end,
    }


def is_duration_mismatch(end_c, end_i):
    diff = abs(end_i - end_c)
    return diff > DURATION_MISMATCH_ABS_S and diff / T_TYP > DURATION_MISMATCH_REL


# ============================================================================
# TEST CASE SELECTION
# ============================================================================


def choose_indices(theta):
    n = len(theta)
    selected = set()

    # Prefer the already-known long-duration simulations when the summary is
    # available. This stresses exactly the part of the distribution relevant
    # to the OOD hypothesis.
    if DURATION_SUMMARY_PATH.exists():
        import pandas as pd

        summary = pd.read_csv(DURATION_SUMMARY_PATH)
        summary = summary.sort_values("end_time_over_t_typ")

        # All simulations >= 0.99 t_typ.
        for idx in summary.loc[
            summary["end_time_over_t_typ"] >= 0.99, "simulation_index"
        ].astype(int):
            if 1 <= idx <= n:
                selected.add(idx - 1)

        # Representative bands.
        bands = [
            (0.90, 0.99),
            (0.70, 0.90),
            (0.00, 0.70),
        ]
        for lo, hi in bands:
            candidates = summary.loc[
                (summary["end_time_over_t_typ"] >= lo)
                & (summary["end_time_over_t_typ"] < hi),
                "simulation_index",
            ].astype(int).tolist()
            if candidates:
                rng = np.random.default_rng(RANDOM_SEED + int(lo * 100))
                take = min(10, len(candidates))
                selected.update((rng.choice(candidates, size=take, replace=False) - 1).tolist())

    # Add deterministic random cases from the complete theta set.
    rng = np.random.default_rng(RANDOM_SEED)
    remaining = np.array(sorted(set(range(n)) - selected), dtype=int)
    take = min(N_RANDOM, len(remaining))
    if take:
        selected.update(rng.choice(remaining, size=take, replace=False).tolist())

    return sorted(selected)


# ============================================================================
# MAIN
# ============================================================================


def main():
    print("VTC6 solver mismatch test")
    print(f"Q_rated = {Q_RATED} Ah")
    print(f"Current = {CURRENT} A")
    print(f"t_typ = {T_TYP:.1f} s")
    print(f"t_sim = {T_SIM:.1f} s")
    print(f"solver horizon = 3*t_sim = {T_END:.1f} s")
    print()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    theta = load_theta(DATASET_PATH)
    parameter_module = load_parameter_module()

    indices = choose_indices(theta)
    print(f"Testing {len(indices)} identical theta draws")
    print(f"Indices: {[i + 1 for i in indices]}")
    print()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    n_both = 0
    n_casadi_only = 0
    n_idaklu_only = 0
    n_both_failed = 0
    n_duration_mismatch = 0

    for count, idx in enumerate(indices, start=1):
        theta_row = theta[idx]
        print(f"[{count}/{len(indices)}] simulation index {idx + 1}")

        start = time.time()
        casadi, casadi_error = run_casadi(theta_row, parameter_module)
        casadi_runtime = time.time() - start

        start = time.time()
        idaklu, idaklu_error = run_idaklu(theta_row, parameter_module)
        idaklu_runtime = time.time() - start

        comparison = compare_solutions(casadi, idaklu)

        end_c = np.nan if casadi is None else float(casadi["time_s"][-1])
        end_i = np.nan if idaklu is None else float(idaklu["time_s"][-1])

        casadi_reaches_ttyp = bool(end_c >= T_TYP) if np.isfinite(end_c) else False
        idaklu_reaches_ttyp = bool(end_i >= T_TYP) if np.isfinite(end_i) else False

        mismatch = False
        if np.isfinite(end_c) and np.isfinite(end_i):
            mismatch = is_duration_mismatch(end_c, end_i)
            if mismatch:
                n_duration_mismatch += 1

        if casadi is not None and idaklu is not None:
            n_both += 1
        elif casadi is not None:
            n_casadi_only += 1
        elif idaklu is not None:
            n_idaklu_only += 1
        else:
            n_both_failed += 1

        row = {
            "simulation_index": idx + 1,
            "casadi_success": casadi is not None,
            "idaklu_success": idaklu is not None,
            "casadi_end_s": end_c,
            "idaklu_end_s": end_i,
            "casadi_end_ttyp": end_c / T_TYP if np.isfinite(end_c) else np.nan,
            "idaklu_end_ttyp": end_i / T_TYP if np.isfinite(end_i) else np.nan,
            "casadi_reaches_ttyp": casadi_reaches_ttyp,
            "idaklu_reaches_ttyp": idaklu_reaches_ttyp,
            "duration_diff_s_idaklu_minus_casadi": comparison["duration_diff_s"],
            "duration_diff_ttyp_idaklu_minus_casadi": comparison["duration_diff_rel"],
            "common_end_s": comparison["common_end_s"],
            "voltage_rmse_v": comparison["voltage_rmse_v"],
            "voltage_max_abs_diff_v": comparison["voltage_max_abs_diff_v"],
            "duration_mismatch_flag": mismatch,
            "casadi_runtime_s": casadi_runtime,
            "idaklu_runtime_s": idaklu_runtime,
            "casadi_error": casadi_error or "",
            "idaklu_error": idaklu_error or "",
        }
        rows.append(row)

        print(
            f"    Casadi:  {'OK' if casadi is not None else 'FAIL':4s} "
            f"end={end_c / T_TYP if np.isfinite(end_c) else np.nan:.4f} t_typ"
        )
        print(
            f"    IDAKLU:  {'OK' if idaklu is not None else 'FAIL':4s} "
            f"end={end_i / T_TYP if np.isfinite(end_i) else np.nan:.4f} t_typ"
        )
        if comparison["both_solved"]:
            print(
                f"    delta:   {comparison['duration_diff_rel']:.5f} t_typ, "
                f"RMSE={comparison['voltage_rmse_v']:.6f} V"
            )
        if mismatch:
            print("    *** DURATION MISMATCH ***")

    # Write detailed results.
    fieldnames = list(rows[0].keys()) if rows else []
    with RESULTS_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate only paired successful solutions.
    paired = [r for r in rows if r["casadi_success"] and r["idaklu_success"]]

    def arr(key):
        return np.asarray([r[key] for r in paired], dtype=float)

    summary_rows = []
    summary_rows.append({"metric": "n_tested", "value": len(rows)})
    summary_rows.append({"metric": "n_both_solved", "value": len(paired)})
    summary_rows.append({"metric": "n_casadi_only", "value": n_casadi_only})
    summary_rows.append({"metric": "n_idaklu_only", "value": n_idaklu_only})
    summary_rows.append({"metric": "n_both_failed", "value": n_both_failed})
    summary_rows.append({"metric": "n_duration_mismatch", "value": n_duration_mismatch})

    if paired:
        duration_diff = arr("duration_diff_s_idaklu_minus_casadi")
        duration_abs = np.abs(duration_diff)
        duration_rel = arr("duration_diff_ttyp_idaklu_minus_casadi")
        voltage_rmse = arr("voltage_rmse_v")
        voltage_max = arr("voltage_max_abs_diff_v")

        summary_rows.extend(
            [
                {"metric": "duration_diff_mean_s", "value": np.mean(duration_diff)},
                {"metric": "duration_diff_median_s", "value": np.median(duration_diff)},
                {"metric": "duration_abs_diff_max_s", "value": np.max(duration_abs)},
                {"metric": "duration_abs_diff_median_s", "value": np.median(duration_abs)},
                {"metric": "duration_diff_mean_ttyp", "value": np.mean(duration_rel)},
                {"metric": "duration_diff_abs_median_ttyp", "value": np.median(np.abs(duration_rel))},
                {"metric": "duration_diff_abs_max_ttyp", "value": np.max(np.abs(duration_rel))},
                {"metric": "voltage_rmse_median_v", "value": np.median(voltage_rmse)},
                {"metric": "voltage_rmse_max_v", "value": np.max(voltage_rmse)},
                {"metric": "voltage_max_abs_diff_median_v", "value": np.median(voltage_max)},
                {"metric": "voltage_max_abs_diff_max_v", "value": np.max(voltage_max)},
            ]
        )

        casadi_t = arr("casadi_end_ttyp")
        idaklu_t = arr("idaklu_end_ttyp")
        summary_rows.extend(
            [
                {"metric": "casadi_fraction_reaching_ttyp", "value": np.mean(casadi_t >= 1.0)},
                {"metric": "idaklu_fraction_reaching_ttyp", "value": np.mean(idaklu_t >= 1.0)},
                {"metric": "casadi_duration_median_ttyp", "value": np.median(casadi_t)},
                {"metric": "idaklu_duration_median_ttyp", "value": np.median(idaklu_t)},
            ]
        )

    with SUMMARY_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print()
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"Tested:              {len(rows)}")
    print(f"Both solved:         {n_both}")
    print(f"Casadi only:         {n_casadi_only}")
    print(f"IDAKLU only:         {n_idaklu_only}")
    print(f"Both failed:         {n_both_failed}")
    print(f"Duration mismatches:  {n_duration_mismatch}")

    if paired:
        print(f"Median |delta t|:    {np.median(np.abs(arr('duration_diff_s_idaklu_minus_casadi'))):.2f} s")
        print(f"Median |delta t|:    {np.median(np.abs(arr('duration_diff_ttyp_idaklu_minus_casadi'))):.5f} t_typ")
        print(f"Max |delta t|:       {np.max(np.abs(arr('duration_diff_ttyp_idaklu_minus_casadi'))):.5f} t_typ")
        print(f"Median voltage RMSE:  {np.median(arr('voltage_rmse_v')) * 1000:.2f} mV")
        print(f"Max voltage RMSE:     {np.max(arr('voltage_rmse_v')) * 1000:.2f} mV")
        print(f"Casadi >= t_typ:      {np.mean(arr('casadi_end_ttyp') >= 1.0):.3f}")
        print(f"IDAKLU >= t_typ:      {np.mean(arr('idaklu_end_ttyp') >= 1.0):.3f}")

    print()
    print(f"Detailed results: {RESULTS_CSV}")
    print(f"Summary:          {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
