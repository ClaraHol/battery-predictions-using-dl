#!/usr/bin/env python3
"""
Run 5k full-curve capacity-support pilot simulations for VTC6, VTC5A, or PA.

This pilot intentionally changes ONLY the sampling prior. The DFN,
params_setting(), current, voltage limits, mesh, solver, and simulation logic
remain unchanged.

Important:
- Uses the separate parameter_<CHEM>_pilot.py modules.
- Calls the current battery_simulator with 3*t_sim so the horizon matches the
  original Code Ocean simulator.
- Saves full [time_s, voltage_V] curves with NaN padding.
- Uses process-level parallelism across independent simulations.
- Writes checkpoint chunks and can resume an interrupted run.

Recommended location:
    project/src/simulation/SBI_construction/generate_capacity_prior_pilot.py

Output:
    project/models/Full_simulations/pilot_capacity_prior/
        dataset_<CHEM>_capacity_pilot_full_curves.pt

The saved object is:
    (theta, curves)

where:
    theta  : torch.float32, shape (N, 11), in prior coordinates
    curves : torch.float32, shape (N, 1000, 2), [time_s, voltage_V]
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CHEMISTRY_CONFIG = {
    "VTC6": {
        "params_module": "src.simulation.parameters.parameter_VTC6_pilot",
        "Q_rated": 3.0,
        "current": 0.6,
    },
    "VTC5A": {
        "params_module": "src.simulation.parameters.parameter_VTC5A_pilot",
        "Q_rated": 2.5,
        "current": 2.5,
    },
    "PA": {
        "params_module": "src.simulation.parameters.parameter_PA_pilot",
        "Q_rated": 74.273,
        "current": 24.33,
    },
}

N_POINTS = 1000
DEFAULT_N_SIMULATIONS = 5000
DEFAULT_CHUNK_SIZE = 250


def get_num_workers(default=4):
    n = os.environ.get("LSB_DJOB_NUMPROC")
    if n is not None:
        return max(1, int(n))
    return min(default, os.cpu_count() or default)


def _one_simulation(payload):
    """
    Worker entry point.

    Returns a fixed-size (1000, 2) array. A solver failure is represented by
    all NaNs, matching the existing full-curve diagnostics.
    """
    (
        theta_row,
        params_module_name,
        current,
        t_horizon_s,
    ) = payload

    # Imports inside the worker keep the process self-contained.
    from src.simulation.battery_simulator import simulator

    params_module = importlib.import_module(params_module_name)
    params_log_flag = list(params_module.params_log_flag.values())
    params_setting = params_module.params_setting

    theta_row = np.asarray(theta_row, dtype=float)

    physical = []
    for value, flag in zip(theta_row, params_log_flag):
        physical.append(10.0 ** value if int(flag) == 1 else value)

    params = params_setting(physical)
    result = simulator(params, current, t_horizon_s)

    output = np.full((N_POINTS, 2), np.nan, dtype=np.float32)

    if isinstance(result, str):
        return output

    try:
        time = np.asarray(
            result["Time [s]"].entries,
            dtype=float,
        ).reshape(-1)
        voltage = np.asarray(
            result["Terminal voltage [V]"].entries,
            dtype=float,
        ).reshape(-1)
    except Exception:
        return output

    finite = np.isfinite(time) & np.isfinite(voltage)
    time = time[finite]
    voltage = voltage[finite]

    if len(time) < 2:
        return output

    # Guarantee increasing time and preserve the true terminal point.
    keep = np.r_[True, np.diff(time) > 0]
    time = time[keep]
    voltage = voltage[keep]

    if len(time) < 2:
        return output

    if len(time) <= N_POINTS:
        n = len(time)
        output[:n, 0] = time.astype(np.float32)
        output[:n, 1] = voltage.astype(np.float32)
    else:
        # Very uncommon, but retain the first and terminal points exactly.
        idx = np.linspace(0, len(time) - 1, N_POINTS)
        idx = np.unique(np.round(idx).astype(int))
        if idx[-1] != len(time) - 1:
            idx[-1] = len(time) - 1
        sampled_t = time[idx]
        sampled_v = voltage[idx]
        n = min(len(sampled_t), N_POINTS)
        output[:n, 0] = sampled_t[:n].astype(np.float32)
        output[:n, 1] = sampled_v[:n].astype(np.float32)

    return output


def sample_prior(params_module, n, seed):
    bounds = list(params_module.params_log.values())

    low = np.asarray(
        [float(x[0]) for x in bounds],
        dtype=float,
    )
    high = np.asarray(
        [float(x[1]) for x in bounds],
        dtype=float,
    )

    if len(low) != 11:
        raise ValueError(
            f"Expected 11 prior dimensions, found {len(low)}"
        )

    rng = np.random.default_rng(seed)
    theta = rng.uniform(
        low=low,
        high=high,
        size=(n, len(low)),
    )

    return theta.astype(np.float32)


def load_or_run_chunk(
    executor,
    theta_chunk,
    chunk_path,
    params_module_name,
    current,
    t_horizon_s,
):
    if chunk_path.exists():
        try:
            saved = torch.load(
                chunk_path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            saved = torch.load(
                chunk_path,
                map_location="cpu",
            )

        if (
            isinstance(saved, (tuple, list))
            and len(saved) == 2
        ):
            theta_saved, curves_saved = saved

            if (
                len(theta_saved) == len(theta_chunk)
                and curves_saved.shape[1:] == (N_POINTS, 2)
            ):
                print(f"  Reusing {chunk_path.name}")
                return (
                    theta_saved.detach().cpu(),
                    curves_saved.detach().cpu(),
                )

    payloads = [
        (
            row,
            params_module_name,
            current,
            t_horizon_s,
        )
        for row in theta_chunk
    ]

    curves = list(
        executor.map(
            _one_simulation,
            payloads,
            chunksize=1,
        )
    )

    theta_tensor = torch.as_tensor(
        theta_chunk,
        dtype=torch.float32,
    )
    curve_tensor = torch.as_tensor(
        np.stack(curves, axis=0),
        dtype=torch.float32,
    )

    torch.save(
        (theta_tensor, curve_tensor),
        chunk_path,
    )

    return theta_tensor, curve_tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--chemistry",
        required=True,
        choices=CHEMISTRY_CONFIG.keys(),
    )
    parser.add_argument(
        "--num-simulations",
        type=int,
        default=DEFAULT_N_SIMULATIONS,
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261028,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
    )
    args = parser.parse_args()

    config = CHEMISTRY_CONFIG[args.chemistry]

    params_module = importlib.import_module(
        config["params_module"]
    )

    workers = (
        args.workers
        if args.workers is not None
        else get_num_workers(default=4)
    )

    Q_rated = float(config["Q_rated"])
    current = float(config["current"])

    t_typ_s = abs(
        3600.0 * Q_rated / current
    )
    t_sim_s = abs(
        int(3700.0 * Q_rated / current)
    )

    # battery_simulator.py currently uses the supplied argument as the final
    # simulation horizon. Passing 3*t_sim reproduces the original Code Ocean
    # simulator's horizon without modifying the shared simulator.
    t_horizon_s = 3.0 * t_sim_s

    theta = sample_prior(
        params_module,
        args.num_simulations,
        args.seed,
    )

    output_dir = (
        PROJECT_ROOT
        / "models"
        / "Full_simulations"
        / "pilot_capacity_prior"
    )
    checkpoint_dir = (
        PROJECT_ROOT
        / "models"
        / "sim_chunks"
        / "pilot_capacity_prior"
        / args.chemistry
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"dataset_{args.chemistry}_capacity_pilot_full_curves.pt"
    )

    print("=" * 72)
    print("Capacity-support pilot simulation")
    print("=" * 72)
    print(f"Chemistry:       {args.chemistry}")
    print(f"Parameter module:{config['params_module']}")
    print(f"Simulations:     {args.num_simulations}")
    print(f"Workers:         {workers}")
    print(f"t_typ:           {t_typ_s:.1f} s")
    print(f"t_sim:           {t_sim_s:.1f} s")
    print(f"Horizon:         {t_horizon_s:.1f} s = 3*t_sim")
    print(f"Output:          {output_path}")
    print()

    print("Pilot prior bounds:")
    for name, bounds in params_module.params_log.items():
        print(
            f"  {name:45s} "
            f"[{float(bounds[0]):.8g}, {float(bounds[1]):.8g}]"
        )
    print()

    theta_parts = []
    curve_parts = []

    with ProcessPoolExecutor(
        max_workers=workers
    ) as executor:
        for start in range(
            0,
            args.num_simulations,
            args.chunk_size,
        ):
            end = min(
                start + args.chunk_size,
                args.num_simulations,
            )

            chunk_path = (
                checkpoint_dir
                / f"chunk_{start:05d}_{end:05d}.pt"
            )

            print(
                f"[{start + 1:5d}-{end:5d}] "
                f"{args.chemistry}"
            )

            theta_chunk, curves_chunk = (
                load_or_run_chunk(
                    executor,
                    theta[start:end],
                    chunk_path,
                    config["params_module"],
                    current,
                    t_horizon_s,
                )
            )

            theta_parts.append(theta_chunk)
            curve_parts.append(curves_chunk)

            finite_time = torch.isfinite(
                curves_chunk[:, :, 0]
            )
            usable = finite_time.any(dim=1)
            print(
                f"  usable in chunk: "
                f"{int(usable.sum())}/{len(usable)}"
            )

    theta_final = torch.cat(
        theta_parts,
        dim=0,
    )
    curves_final = torch.cat(
        curve_parts,
        dim=0,
    )

    torch.save(
        (theta_final, curves_final),
        output_path,
    )

    times = curves_final[:, :, 0]
    finite = torch.isfinite(times)
    usable = finite.any(dim=1)

    end_time = torch.full(
        (len(times),),
        float("nan"),
    )

    for i in torch.nonzero(
        usable,
        as_tuple=False,
    ).flatten():
        values = times[i][finite[i]]
        end_time[i] = values[-1]

    duration = (
        end_time[usable]
        / t_typ_s
    )

    print()
    print("=" * 72)
    print("Pilot summary")
    print("=" * 72)
    print(
        f"Usable: {int(usable.sum())}/"
        f"{len(usable)}"
    )

    if int(usable.sum()) > 0:
        print(
            f"Median t_end/t_typ: "
            f"{float(torch.median(duration)):.4f}"
        )
        print(
            f"Fraction >= 0.90:   "
            f"{float((duration >= 0.90).float().mean()):.4f}"
        )
        print(
            f"Fraction >= 0.99:   "
            f"{float((duration >= 0.99).float().mean()):.4f}"
        )
        print(
            f"Fraction >= 1.00:   "
            f"{float((duration >= 1.00).float().mean()):.4f}"
        )
        print(
            f"Maximum:            "
            f"{float(torch.max(duration)):.4f}"
        )

    print()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
