#!/usr/bin/env python3
"""
Simulate the production 50k screened parameter sets for all battery chemistries.

This script NEVER resamples parameters. It loads the exact parameter file made by
sample_capacity_stratified_parameters_prior_override.py for the 0/70/30 run:

    capacity_stratified_<CHEM>_n50000_production_v1.pt

Before launching any expensive DFN solve it verifies that the sampled file is the
intended production dataset:
    - 50,000 saved draws
    - no below-capacity draws
    - 70% within / 30% above the experimental capacity band
    - initial equilibrium-OCV screening enabled
    - all saved initial OCV values finite and inside the recorded voltage window
    - all saved Q_inventory values at or above the experimental lower capacity bound
    - 25R contains the established log10(D_s_p) >= -14 prior override

Simulation behavior:
    - loads exact theta values; no resampling
    - converts log10 coordinates to physical values using the chemistry module
    - runs the current project DFN/IDAKLU simulator
    - passes 3*t_sim as the simulation horizon
    - treats voltage-event termination as a successful physical simulation
    - saves full [time_s, voltage_V] curves, NaN padded to 1000 points
    - saves solver/model failures rather than replacing failed draws
    - checkpoints every chunk and reuses valid chunks on restart
    - preserves all screening metadata, Q_n/Q_p/Q_inventory, stratum, and initial OCV

Recommended location:
    project/src/simulation_experiments/simulate_production_parameters.py
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch


N_CURVE_POINTS = 1000
DEFAULT_CHUNK_SIZE = 250
PRODUCTION_N = 50000
PRODUCTION_TAG = "production_v1"
EXPECTED_STRATUM_COUNTS = {0: 0, 1: 35000, 2: 15000}


CHEMISTRY_CONFIG = {
    "25R": {
        "params_module": "src.simulation.parameters.parameter_25R",
        "Q_rated_Ah": 2.5,
        "current_A": -1.25,
    },
    "HG2": {
        "params_module": "src.simulation.parameters.parameter_HG2",
        "Q_rated_Ah": 3.0,
        "current_A": -1.5,
    },
    "M1A": {
        "params_module": "src.simulation.parameters.parameter_M1A",
        "Q_rated_Ah": 1.1,
        "current_A": -0.55,
    },
    "MJ1": {
        "params_module": "src.simulation.parameters.parameter_MJ1",
        "Q_rated_Ah": 3.5,
        "current_A": 3.5,
    },
    "PA": {
        "params_module": "src.simulation.parameters.parameter_PA",
        "Q_rated_Ah": 74.273,
        "current_A": 24.33,
    },
    "PBC": {
        "params_module": "src.simulation.parameters.parameter_PBC",
        "Q_rated_Ah": 76.0,
        "current_A": 25.43,
    },
    "PD": {
        "params_module": "src.simulation.parameters.parameter_PD",
        "Q_rated_Ah": 83.456,
        "current_A": 28.0,
    },
    "VTC5A": {
        "params_module": "src.simulation.parameters.parameter_VTC5A",
        "Q_rated_Ah": 2.5,
        "current_A": 2.5,
    },
    "VTC6": {
        "params_module": "src.simulation.parameters.parameter_VTC6",
        "Q_rated_Ah": 3.0,
        "current_A": 0.6,
    },
}

STRATUM_NAMES = {0: "below", 1: "within", 2: "above"}


def find_project_root() -> Path:
    """Find the directory containing src/simulation/parameters."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "src" / "simulation" / "parameters").is_dir():
            return parent
    raise RuntimeError(
        "Could not locate project root containing src/simulation/parameters"
    )


PROJECT_ROOT = find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_PARAMETER_DIR = (
    PROJECT_ROOT
    / "models"
    / "simulation_experiments"
    / "capacity_stratified"
    / "parameters"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "simulation_experiments"
    / "capacity_stratified"
    / "simulations"
)
DEFAULT_CHECKPOINT_ROOT = (
    PROJECT_ROOT
    / "models"
    / "simulation_experiments"
    / "capacity_stratified"
    / "simulation_chunks"
)


def get_num_workers(requested=None, default=8):
    if requested is not None:
        return max(1, int(requested))

    lsf_workers = os.environ.get("LSB_DJOB_NUMPROC")
    if lsf_workers is not None:
        try:
            value = int(lsf_workers)
            if value > 0:
                return value
        except ValueError:
            pass

    return min(default, os.cpu_count() or default)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_torch(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def resolve_input_path(chemistry: str, input_path: Path | None, production_tag: str) -> Path:
    """Resolve the exact screened production parameter file."""
    if input_path is not None:
        path = input_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    path = (
        DEFAULT_PARAMETER_DIR
        / f"capacity_stratified_{chemistry}_n{PRODUCTION_N}_{production_tag}.pt"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Expected production parameter file not found: {path}\n"
            "Run the 0/70/30 parameter sampler first, or pass --input explicitly."
        )
    return path


def validate_input_payload(payload, chemistry, params_module):
    required = {
        "parameter_names",
        "theta",
        "stratum",
        "Q_n_Ah",
        "Q_p_Ah",
        "Q_inventory_Ah",
        "limiting_electrode",
        "metadata",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError(
            f"Sampled parameter payload is missing keys: {sorted(missing)}"
        )

    theta = torch.as_tensor(payload["theta"])
    if theta.ndim != 2 or theta.shape[1] != 11:
        raise ValueError(
            f"Expected theta shape (N,11), found {tuple(theta.shape)}"
        )

    n = len(theta)
    for key in (
        "stratum",
        "Q_n_Ah",
        "Q_p_Ah",
        "Q_inventory_Ah",
        "limiting_electrode",
    ):
        if len(payload[key]) != n:
            raise ValueError(
                f"{key} has length {len(payload[key])}; expected {n}"
            )

    input_names = list(payload["parameter_names"])
    module_names = list(params_module.params_log.keys())
    if input_names != module_names:
        raise ValueError(
            "Parameter ordering in sampled file does not match the chemistry "
            "parameter module.\n"
            f"sampled: {input_names}\nmodule:  {module_names}"
        )

    meta_chem = payload.get("metadata", {}).get("chemistry")
    if meta_chem is not None and str(meta_chem) != chemistry:
        raise ValueError(
            f"Input metadata chemistry={meta_chem!r}, requested {chemistry!r}"
        )



def validate_production_screening(payload, chemistry, params_module):
    """Fail loudly if the sampled file is not the intended screened 0/70/30 set."""
    meta = payload.get("metadata", {})
    theta = torch.as_tensor(payload["theta"])
    stratum = np.asarray(payload["stratum"], dtype=int)
    q_inventory = np.asarray(payload["Q_inventory_Ah"], dtype=float)

    if len(theta) != PRODUCTION_N:
        raise ValueError(
            f"Production input must contain {PRODUCTION_N} draws; found {len(theta)}"
        )

    counts = {code: int(np.count_nonzero(stratum == code)) for code in (0, 1, 2)}
    if counts != EXPECTED_STRATUM_COUNTS:
        raise ValueError(
            "Production stratum counts do not match 0/70/30 expectation: "
            f"found={counts}, expected={EXPECTED_STRATUM_COUNTS}"
        )

    if meta.get("sampling_mode") != "stratified":
        raise ValueError(
            f"Expected sampling_mode='stratified'; found {meta.get('sampling_mode')!r}"
        )

    quotas = meta.get("quotas", {})
    expected_named = {"below": 0, "within": 35000, "above": 15000}
    if quotas and {k: int(quotas.get(k, -1)) for k in expected_named} != expected_named:
        raise ValueError(
            f"Sampler metadata quotas do not match 0/70/30: {quotas}"
        )

    if not bool(meta.get("initial_voltage_check", False)):
        raise ValueError("Production input was not sampled with initial-voltage screening enabled")

    if "initial_ocv_V" not in payload:
        raise ValueError("Production input is missing initial_ocv_V")
    ocv = np.asarray(payload["initial_ocv_V"], dtype=float)
    if len(ocv) != PRODUCTION_N or not np.isfinite(ocv).all():
        raise ValueError("Production initial_ocv_V is missing or contains non-finite values")

    q_low = meta.get("capacity_low_Ah")
    if q_low is None:
        q_low = meta.get("observed_capacity_summary", {}).get("capacity_low_Ah")
    if q_low is None:
        raise ValueError("Could not determine production lower capacity bound from metadata")
    q_low = float(q_low)
    if np.any(q_inventory < q_low - 1e-6):
        bad = int(np.count_nonzero(q_inventory < q_low - 1e-6))
        raise ValueError(
            f"Production capacity screen violated: {bad} draws have Q_inventory < {q_low:.6g} Ah"
        )

    v_low = meta.get("voltage_cut_lower_V", getattr(params_module, "V_cut_lb", None))
    v_high = meta.get("voltage_cut_upper_V", getattr(params_module, "V_cut_ub", None))
    margin = float(meta.get("initial_voltage_margin_v", 0.0))
    if chemistry == "M1A":
        # The simulation module already uses 3.6 V; this also guards against the
        # historical 2.6 V normalization typo leaking into screening metadata.
        v_high = 3.6
    if v_low is None or v_high is None:
        raise ValueError("Could not determine voltage window for production OCV validation")
    v_low = float(v_low) + margin
    v_high = float(v_high) - margin
    if np.any((ocv <= v_low) | (ocv >= v_high)):
        bad = int(np.count_nonzero((ocv <= v_low) | (ocv >= v_high)))
        raise ValueError(
            f"Production OCV screen violated: {bad} draws outside ({v_low:.4f}, {v_high:.4f}) V"
        )

    if chemistry == "25R":
        overrides = meta.get("active_prior_overrides", {})
        dsp = overrides.get("D_s_p")
        if dsp is None:
            # Parameter names may include units; locate a unique prefix key.
            matches = [v for k, v in overrides.items() if str(k).startswith("D_s_p")]
            dsp = matches[0] if len(matches) == 1 else None
        if dsp is None or float(dsp.get("active_low", -np.inf)) < -14.0 - 1e-12:
            raise ValueError(
                "25R production input does not record the required log10(D_s_p) >= -14 override"
            )

    return {
        "stratum_counts": counts,
        "capacity_low_Ah": q_low,
        "ocv_window_V": [v_low, v_high],
    }

def theta_to_physical(theta_row, params_module):
    flags = list(params_module.params_log_flag.values())
    if len(flags) != len(theta_row):
        raise ValueError(
            f"params_log_flag has {len(flags)} entries but theta has "
            f"{len(theta_row)} dimensions"
        )

    physical = []
    for value, flag in zip(theta_row, flags):
        value = float(value)
        physical.append(10.0 ** value if int(flag) == 1 else value)
    return physical


def solution_to_curve(solution):
    """Convert a PyBaMM solution to fixed-size [time, voltage] curve."""
    output = np.full(
        (N_CURVE_POINTS, 2),
        np.nan,
        dtype=np.float32,
    )

    time = np.asarray(
        solution["Time [s]"].entries,
        dtype=float,
    ).reshape(-1)
    voltage = np.asarray(
        solution["Terminal voltage [V]"].entries,
        dtype=float,
    ).reshape(-1)

    finite = np.isfinite(time) & np.isfinite(voltage)
    time = time[finite]
    voltage = voltage[finite]

    if len(time) < 2:
        raise ValueError("solution contains fewer than two finite curve points")

    # Remove duplicate/non-increasing timestamps while preserving order.
    keep = np.r_[True, np.diff(time) > 0]
    time = time[keep]
    voltage = voltage[keep]

    if len(time) < 2:
        raise ValueError("solution has fewer than two unique timestamps")

    if len(time) <= N_CURVE_POINTS:
        n = len(time)
        output[:n, 0] = time.astype(np.float32)
        output[:n, 1] = voltage.astype(np.float32)
    else:
        # Preserve both endpoints exactly.
        index = np.linspace(0, len(time) - 1, N_CURVE_POINTS)
        index = np.round(index).astype(int)
        index[0] = 0
        index[-1] = len(time) - 1
        output[:, 0] = time[index].astype(np.float32)
        output[:, 1] = voltage[index].astype(np.float32)

    return output, float(time[-1])


def simulate_one(payload):
    """
    Worker entry point.

    Returns (curve, success, failure_reason, end_time_s).
    """
    (
        theta_row,
        params_module_name,
        current_A,
        t_horizon_s,
        project_root,
    ) = payload

    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from src.simulation.battery_simulator import simulator

    params_module = importlib.import_module(params_module_name)
    curve = np.full(
        (N_CURVE_POINTS, 2),
        np.nan,
        dtype=np.float32,
    )

    try:
        physical = theta_to_physical(theta_row, params_module)
        params = params_module.params_setting(physical)
        result = simulator(params, float(current_A), float(t_horizon_s))

        if isinstance(result, str):
            return curve, False, result, np.nan

        curve, end_time_s = solution_to_curve(result)
        return curve, True, "", end_time_s

    except Exception as error:
        return (
            curve,
            False,
            f"{type(error).__name__}: {error}",
            np.nan,
        )
    finally:
        gc.collect()


def chunk_output_path(checkpoint_dir: Path, start: int, end: int) -> Path:
    return checkpoint_dir / f"chunk_{start:05d}_{end:05d}.pt"


def run_or_load_chunk(
    executor,
    *,
    theta_chunk,
    start,
    end,
    checkpoint_dir,
    input_sha256,
    params_module_name,
    current_A,
    t_horizon_s,
):
    path = chunk_output_path(checkpoint_dir, start, end)

    checkpoint_signature = {
        "input_sha256": input_sha256,
        "params_module": params_module_name,
        "current_A": float(current_A),
        "t_horizon_s": float(t_horizon_s),
        "n_curve_points": int(N_CURVE_POINTS),
    }

    if path.exists():
        saved = load_torch(path)
        if (
            saved.get("checkpoint_signature") == checkpoint_signature
            and saved.get("start") == start
            and saved.get("end") == end
            and tuple(saved["curves"].shape) == (
                end - start,
                N_CURVE_POINTS,
                2,
            )
        ):
            print(f"  Reusing {path.name}", flush=True)
            return saved

        raise ValueError(
            f"Existing checkpoint does not match current input/config: {path}. "
            "Delete the checkpoint directory or use a different --tag."
        )

    work = [
        (
            row,
            params_module_name,
            current_A,
            t_horizon_s,
            str(PROJECT_ROOT),
        )
        for row in np.asarray(theta_chunk, dtype=np.float32)
    ]

    results = list(
        executor.map(
            simulate_one,
            work,
            chunksize=1,
        )
    )

    curves = torch.from_numpy(
        np.stack([item[0] for item in results], axis=0)
    )
    success = torch.tensor(
        [item[1] for item in results],
        dtype=torch.bool,
    )
    failure_reason = [item[2] for item in results]
    end_time_s = torch.tensor(
        [item[3] for item in results],
        dtype=torch.float32,
    )

    saved = {
        "checkpoint_signature": checkpoint_signature,
        "start": start,
        "end": end,
        "curves": curves,
        "success": success,
        "failure_reason": failure_reason,
        "end_time_s": end_time_s,
    }
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(saved, temp_path)
    temp_path.replace(path)
    return saved


def stratum_summary(
    stratum,
    success,
    end_ratio,
    q_inventory,
):
    rows = []
    stratum_np = np.asarray(stratum, dtype=int)
    success_np = np.asarray(success, dtype=bool)
    end_np = np.asarray(end_ratio, dtype=float)
    q_np = np.asarray(q_inventory, dtype=float)

    for code, name in STRATUM_NAMES.items():
        mask = stratum_np == code
        ok = mask & success_np & np.isfinite(end_np)
        n = int(mask.sum())
        n_success = int((mask & success_np).sum())

        row = {
            "stratum": name,
            "n_attempted": n,
            "n_success": n_success,
            "n_failed": n - n_success,
            "success_fraction": (
                n_success / n if n else np.nan
            ),
            "Q_inventory_median_Ah": (
                float(np.median(q_np[mask])) if n else np.nan
            ),
            "duration_median_ttyp": (
                float(np.median(end_np[ok])) if ok.any() else np.nan
            ),
            "fraction_duration_ge_0.90": (
                float(np.mean(end_np[ok] >= 0.90)) if ok.any() else np.nan
            ),
            "fraction_duration_ge_0.99": (
                float(np.mean(end_np[ok] >= 0.99)) if ok.any() else np.nan
            ),
            "fraction_duration_ge_1.00": (
                float(np.mean(end_np[ok] >= 1.00)) if ok.any() else np.nan
            ),
            "duration_max_ttyp": (
                float(np.max(end_np[ok])) if ok.any() else np.nan
            ),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Simulate saved capacity-stratified battery parameters and save "
            "full voltage-time curves."
        )
    )
    parser.add_argument(
        "--chemistry",
        required=True,
        choices=CHEMISTRY_CONFIG,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Sampled parameter .pt file. If omitted, require exactly one "
            "capacity_stratified_<CHEM>_n*.pt in the default parameter dir."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=DEFAULT_CHECKPOINT_ROOT,
    )
    parser.add_argument(
        "--production-tag",
        type=str,
        default=PRODUCTION_TAG,
        help="Tag used by the production parameter sampler.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=PRODUCTION_TAG,
        help="Output/checkpoint tag (default: same as production parameter tag).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    args = parser.parse_args()

    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    for label, value in (("--tag", args.tag), ("--production-tag", args.production_tag)):
        if value and not all(c.isalnum() or c in "-_" for c in value):
            parser.error(f"{label} may contain only letters, numbers, '-' and '_'")

    return args


def main():
    args = parse_args()
    config = CHEMISTRY_CONFIG[args.chemistry]

    input_path = resolve_input_path(args.chemistry, args.input, args.production_tag)
    input_sha256 = sha256_file(input_path)
    sampled = load_torch(input_path)

    params_module = importlib.import_module(config["params_module"])
    validate_input_payload(sampled, args.chemistry, params_module)
    screening_validation = validate_production_screening(
        sampled, args.chemistry, params_module
    )

    theta = torch.as_tensor(
        sampled["theta"],
        dtype=torch.float32,
    ).cpu()
    stratum = torch.as_tensor(
        sampled["stratum"],
        dtype=torch.int8,
    ).cpu()
    q_n = torch.as_tensor(
        sampled["Q_n_Ah"],
        dtype=torch.float32,
    ).cpu()
    q_p = torch.as_tensor(
        sampled["Q_p_Ah"],
        dtype=torch.float32,
    ).cpu()
    q_inventory = torch.as_tensor(
        sampled["Q_inventory_Ah"],
        dtype=torch.float32,
    ).cpu()
    limiting = torch.as_tensor(
        sampled["limiting_electrode"],
        dtype=torch.int8,
    ).cpu()
    initial_ocv = torch.as_tensor(
        sampled["initial_ocv_V"],
        dtype=torch.float32,
    ).cpu()

    n = len(theta)
    workers = get_num_workers(args.workers)

    Q_rated = float(config["Q_rated_Ah"])
    current_A = float(config["current_A"])

    t_typ_s = abs(3600.0 * Q_rated / current_A)
    t_sim_s = abs(int(3700.0 * Q_rated / current_A))
    t_horizon_s = 3.0 * t_sim_s

    tag_suffix = f"_{args.tag}" if args.tag else ""
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir
        / f"capacity_stratified_{args.chemistry}_n{n}_simulated{tag_suffix}.pt"
    )
    summary_path = output_path.with_name(
        output_path.stem + "_summary.csv"
    )
    stratum_summary_path = output_path.with_name(
        output_path.stem + "_stratum_summary.csv"
    )
    metadata_path = output_path.with_suffix(".json")

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Completed output exists: {output_path}; use --overwrite or --tag"
        )

    checkpoint_dir = (
        args.checkpoint_root.expanduser()
        / f"{args.chemistry}_{input_path.stem}{tag_suffix}"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Capacity-stratified full-curve simulation")
    print("=" * 78)
    print(f"Chemistry:      {args.chemistry}")
    print(f"Input:          {input_path}")
    print(f"Input SHA256:   {input_sha256[:16]}...")
    print(f"Draws:          {n}")
    print(f"Workers:        {workers}")
    print(f"Current:        {current_A:.6g} A")
    print(f"Q_rated:        {Q_rated:.6g} Ah")
    print(f"t_typ:          {t_typ_s:.3f} s")
    print(f"t_sim:          {t_sim_s:.3f} s")
    print(f"Horizon:        {t_horizon_s:.3f} s = 3*t_sim")
    print(f"Capacity >=:   {screening_validation['capacity_low_Ah']:.6g} Ah")
    print(f"Strata:         {screening_validation['stratum_counts']}")
    print(f"OCV window:     {screening_validation['ocv_window_V'][0]:.4f} .. {screening_validation['ocv_window_V'][1]:.4f} V")
    print(f"Output:         {output_path}")
    print()

    curves_parts = []
    success_parts = []
    failure_reasons = []
    end_time_parts = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for start in range(0, n, args.chunk_size):
            end = min(start + args.chunk_size, n)
            print(
                f"[{start + 1:5d}-{end:5d}] {args.chemistry}",
                flush=True,
            )

            chunk = run_or_load_chunk(
                executor,
                theta_chunk=theta[start:end].numpy(),
                start=start,
                end=end,
                checkpoint_dir=checkpoint_dir,
                input_sha256=input_sha256,
                params_module_name=config["params_module"],
                current_A=current_A,
                t_horizon_s=t_horizon_s,
            )

            curves_parts.append(chunk["curves"])
            success_parts.append(chunk["success"])
            failure_reasons.extend(chunk["failure_reason"])
            end_time_parts.append(chunk["end_time_s"])

            chunk_stratum = stratum[start:end].numpy()
            chunk_success = chunk["success"].numpy()
            pieces = []
            for code, name in STRATUM_NAMES.items():
                mask = chunk_stratum == code
                if mask.any():
                    pieces.append(
                        f"{name}={int(chunk_success[mask].sum())}/{int(mask.sum())}"
                    )
            print("  success: " + ", ".join(pieces), flush=True)

    curves = torch.cat(curves_parts, dim=0)
    success = torch.cat(success_parts, dim=0)
    end_time_s = torch.cat(end_time_parts, dim=0)
    end_ratio = end_time_s / float(t_typ_s)

    metadata = {
        "chemistry": args.chemistry,
        "params_module": config["params_module"],
        "source_parameter_file": str(input_path),
        "source_parameter_sha256": input_sha256,
        "n_attempted": int(n),
        "n_success": int(success.sum()),
        "n_failed": int((~success).sum()),
        "success_fraction": float(success.float().mean()),
        "Q_rated_Ah": Q_rated,
        "current_A": current_A,
        "t_typ_s": t_typ_s,
        "t_sim_s": t_sim_s,
        "t_horizon_s": t_horizon_s,
        "horizon_multiplier": 3.0,
        "curve_shape": list(curves.shape),
        "curve_columns": ["time_s", "voltage_V"],
        "curve_padding": "NaN after final valid solution point",
        "workers": int(workers),
        "chunk_size": int(args.chunk_size),
        "sampling_metadata": sampled.get("metadata", {}),
        "production_screening_validation": screening_validation,
        "production_tag": args.production_tag,
        "notes": [
            "No resampling occurs in this script.",
            "Early event termination at a voltage limit counts as a successful simulation.",
            "Only simulator/model/extraction exceptions count as failures.",
            "Full voltage-time curves are saved; no observation embedding is computed.",
        ],
    }

    output_payload = {
        "parameter_names": list(sampled["parameter_names"]),
        "theta": theta,
        "stratum": stratum,
        "Q_n_Ah": q_n,
        "Q_p_Ah": q_p,
        "Q_inventory_Ah": q_inventory,
        "limiting_electrode": limiting,
        "initial_ocv_V": initial_ocv,
        "curves": curves,
        "success": success,
        "failure_reason": failure_reasons,
        "end_time_s": end_time_s,
        "end_time_over_t_typ": end_ratio,
        "metadata": metadata,
    }

    temp_output = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(output_payload, temp_output)
    temp_output.replace(output_path)

    summary = pd.DataFrame(
        {
            "simulation_index": np.arange(n, dtype=int),
            "stratum": [STRATUM_NAMES[int(x)] for x in stratum.numpy()],
            "Q_n_Ah": q_n.numpy(),
            "Q_p_Ah": q_p.numpy(),
            "Q_inventory_Ah": q_inventory.numpy(),
            "initial_ocv_V": initial_ocv.numpy(),
            "limiting_electrode": np.where(
                limiting.numpy() == 0,
                "negative",
                "positive",
            ),
            "success": success.numpy(),
            "failure_reason": failure_reasons,
            "end_time_s": end_time_s.numpy(),
            "end_time_over_t_typ": end_ratio.numpy(),
        }
    )
    summary.to_csv(summary_path, index=False)

    per_stratum = stratum_summary(
        stratum.numpy(),
        success.numpy(),
        end_ratio.numpy(),
        q_inventory.numpy(),
    )
    per_stratum.to_csv(stratum_summary_path, index=False)

    with metadata_path.open("w") as handle:
        json.dump(metadata, handle, indent=2)

    print()
    print("=" * 78)
    print("Simulation summary")
    print("=" * 78)
    print(
        f"Overall success: {int(success.sum())}/{n} "
        f"({float(success.float().mean()):.2%})"
    )
    print()
    print(per_stratum.to_string(index=False))
    print()
    print(f"Curves:          {output_path}")
    print(f"Per-draw summary:{summary_path}")
    print(f"Stratum summary: {stratum_summary_path}")
    print(f"Metadata:        {metadata_path}")


if __name__ == "__main__":
    main()
