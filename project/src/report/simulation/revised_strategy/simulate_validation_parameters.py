#!/usr/bin/env python3
"""Independent 10k validation simulations with the original production settings."""
import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import simulate_production_parameters as prod

N = 10000
TAG = "validation_70_30_v1"
ROOT = prod.PROJECT_ROOT / "models/simulation_experiments/capacity_stratified/validation"


def check_match(reference, validation):
    """Check that the sampling distribution has not changed."""
    for key in (
        "chemistry", "params_module", "direction", "sampling_mode",
        "capacity_low_Ah", "capacity_high_Ah", "prior_parameter_names",
        "prior_low", "prior_high", "initial_voltage_check",
        "initial_voltage_margin_v", "voltage_cut_lower_V",
        "voltage_cut_upper_V",
    ):
        if reference[key] != validation[key]:
            raise ValueError(f"Validation sampling differs from production: {key}")
    if reference["seed"] == validation["seed"]:
        raise ValueError("Validation seed must differ from production seed")


def validate_validation_screening(payload, chemistry, module):
    """Validation-specific equivalent of the production screening guard."""
    meta = payload["metadata"]
    theta = np.asarray(payload["theta"], dtype=float)
    stratum = np.asarray(payload["stratum"], dtype=int)
    q = np.asarray(payload["Q_inventory_Ah"], dtype=float)
    ocv = np.asarray(payload["initial_ocv_V"], dtype=float)
    counts = {i: int(np.count_nonzero(stratum == i)) for i in range(3)}
    if len(theta) != N or counts != {0: 0, 1: 7000, 2: 3000}:
        raise ValueError(f"Incorrect validation draw count or strata: {counts}")
    if meta["sampling_mode"] != "stratified" or meta["quotas"] != {
        "below": 0, "within": 7000, "above": 3000
    } or not meta["initial_voltage_check"]:
        raise ValueError("Invalid validation screening metadata")
    low, high = meta["capacity_low_Ah"], meta["capacity_high_Ah"]
    if (not np.isfinite(q).all() or np.any(q < low - 1e-6)
            or np.any(q[stratum == 1] > high + 1e-6)
            or np.any(q[stratum == 2] < high - 1e-6)):
        raise ValueError("Validation inventory outside assigned stratum")
    margin = meta["initial_voltage_margin_v"]
    v_low = meta["voltage_cut_lower_V"] + margin
    v_high = meta["voltage_cut_upper_V"] - margin
    if len(ocv) != N or not np.isfinite(ocv).all() or np.any(
        (ocv <= v_low) | (ocv >= v_high)
    ):
        raise ValueError("Validation OCV outside permitted window")
    if not np.isfinite(theta).all() or np.any(
        (theta < np.asarray(meta["prior_low"]) - 1e-6)
        | (theta > np.asarray(meta["prior_high"]) + 1e-6)
    ):
        raise ValueError("Validation parameters outside active prior")
    return {"stratum_counts": counts, "capacity_low_Ah": low,
            "ocv_window_V": [v_low, v_high]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chemistry", required=True, choices=prod.CHEMISTRY_CONFIG)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    chem = args.chemistry
    seed = args.seed + list(prod.CHEMISTRY_CONFIG).index(chem)

    training_path = prod.DEFAULT_PARAMETER_DIR / (
        f"capacity_stratified_{chem}_n50000_production_v1.pt"
    )
    training = prod.load_torch(training_path)
    module = importlib.import_module(prod.CHEMISTRY_CONFIG[chem]["params_module"])
    prod.validate_input_payload(training, chem, module)
    prod.validate_production_screening(training, chem, module)
    meta = training["metadata"]
    if seed == meta["seed"]:
        raise ValueError("Choose a different validation seed")

    parameter_dir = ROOT / "parameters"
    parameter_path = parameter_dir / f"capacity_stratified_{chem}_n{N}_{TAG}.pt"
    if not parameter_path.exists():
        sampler = Path(__file__).with_name(
            "sample_capacity_stratified_parameters_prior_override.py"
        )
        command = [
            sys.executable, "-u", str(sampler), "--chemistry", chem,
            "--n", str(N), "--sampling-mode", "stratified",
            "--fractions", "0,7,3", "--initial-voltage-check",
            "--capacity-low", str(meta["capacity_low_Ah"]),
            "--capacity-high", str(meta["capacity_high_Ah"]),
            "--initial-voltage-margin-v", str(meta["initial_voltage_margin_v"]),
            "--seed", str(seed), "--output-dir", str(parameter_dir),
            "--tag", TAG, "--resume",
        ]
        # The 25R default override is applied automatically by the sampler.
        for name, info in meta["active_prior_overrides"].items():
            if info["source"] == "command_line":
                command += [
                    "--prior-override",
                    f"{name}:{info['active_low']}:{info['active_high']}",
                ]
        subprocess.run(command, check=True)

    validation = prod.load_torch(parameter_path)
    prod.validate_input_payload(validation, chem, module)
    check_match(meta, validation["metadata"])
    if validation["metadata"]["seed"] != seed:
        raise ValueError("Existing validation parameters use a different seed")
    train_rows = set(map(tuple, np.asarray(training["theta"], dtype=np.float32)))
    test_rows = set(map(tuple, np.asarray(validation["theta"], dtype=np.float32)))
    if len(test_rows) != N or train_rows.intersection(test_rows):
        raise ValueError("Duplicate validation draws or overlap with production draws")

    # Reuse the production simulator with a validation-specific input guard.
    # The original production source file remains unchanged.
    prod.validate_production_screening = validate_validation_screening
    output_dir = ROOT / "simulations"
    output = output_dir / f"capacity_stratified_{chem}_n{N}_simulated_{TAG}.pt"
    prod.validate_production_screening(validation, chem, module)
    if output.exists():
        saved = prod.load_torch(output)
        if saved["metadata"]["source_parameter_sha256"] != prod.sha256_file(parameter_path):
            raise ValueError("Completed validation simulation uses different parameters")
        if tuple(saved["curves"].shape) != (N, prod.N_CURVE_POINTS, 2):
            raise ValueError("Completed validation simulation has unexpected curve shape")
        print(f"Completed validation already exists: {output}", flush=True)
        return
    print(f"{chem}: {N} independent draws; zero overlap with production", flush=True)
    sys.argv = [
        str(Path(prod.__file__)), "--chemistry", chem,
        "--input", str(parameter_path), "--production-tag", TAG,
        "--tag", TAG, "--output-dir", str(output_dir),
        "--checkpoint-root", str(ROOT / "simulation_chunks"), "--chunk-size", "250",
    ]
    if args.workers is not None:
        sys.argv += ["--workers", str(args.workers)]
    prod.main()


if __name__ == "__main__":
    main()
