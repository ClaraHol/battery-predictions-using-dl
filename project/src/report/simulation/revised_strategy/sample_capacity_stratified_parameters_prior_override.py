#!/usr/bin/env python3
"""
Sample 11-D SBI parameters for production or diagnostic simulation runs.

Production mode conditions the chemistry prior on two cheap physical checks
before any expensive DFN simulation is launched:
    1. analytical usable inventory must reach at least the lower edge of the
       observed experimental-capacity support;
    2. equilibrium initial OCV must lie inside the chemistry voltage window.

Diagnostic stratified mode is retained for backwards-compatible pilot work.

This script is intentionally separate from the production SBI generators.
Recommended location:

    project/src/simulation_experiments/
        sample_capacity_stratified_parameters.py

It DOES NOT run PyBaMM.

Sampling strategy
-----------------
Production mode (default):
1. Sample all 11 SBI parameters from the active chemistry prior.
2. Apply chemistry-specific prior fixes established by the support experiments
   (currently 25R: log10(D_s_p) >= -14).
3. Compute Q_inventory = min(Q_n, Q_p).
4. Reject Q_inventory < Q_low, where Q_low is the lower edge of the processed
   experimental capacity support.  Draws within and above the observed band are
   retained in their natural conditional-prior proportions.
5. Reject draws whose initial equilibrium OCV is outside the chemistry voltage
   window.  M1A explicitly uses the corrected 3.6 V upper limit.
6. Save the exact accepted theta values and diagnostics for later simulation.

Diagnostic stratified mode:
The older below/within/above quota sampler is retained behind
--sampling-mode stratified for controlled support experiments.

The default observed capacity interval is calculated from all available
processed EFC0/EFC50 curves for the selected chemistry. The interval can be
overridden with --capacity-low/--capacity-high.

For the initial solver/failure-rate pilot, equal stratum quotas are useful:
    --fractions 1,1,1

For the proposed production prior:
    --fractions 1,2,1
which corresponds to 25% below / 50% within / 25% above.

Important
---------
The capacity filter is based only on analytical inventory. It does NOT reject
draws based on transport/kinetics or PyBaMM success. Those effects should be
measured later during the simulation stage.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def find_project_root() -> Path:
    """Locate the project directory containing src/simulation/parameters."""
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


CHEMISTRY_CONFIG = {
    "25R": {
        "params_module": "src.simulation.parameters.parameter_25R",
        "direction": "charge",
        "experimental_dirs": ["samsung_25r"],
        "default_prior_overrides": {"D_s_p": (-14.0, -10.0)},
    },
    "HG2": {
        "params_module": "src.simulation.parameters.parameter_HG2",
        "direction": "charge",
        "experimental_dirs": ["hg2"],
    },
    "M1A": {
        "params_module": "src.simulation.parameters.parameter_M1A",
        "direction": "charge",
        "experimental_dirs": ["m1a"],
        # The released reproduction used 2.6 V here, but the SNL LFP charge
        # observations and the intended M1A cutoff are ~3.6 V.  Keep the
        # production pre-check correct even if an old parameter module remains.
        "voltage_window_override": (None, 3.6),
    },
    "MJ1": {
        "params_module": "src.simulation.parameters.parameter_MJ1",
        "direction": "discharge",
        "experimental_dirs": ["lg_mj1", "samsung_mj1"],
    },
    "PA": {
        "params_module": "src.simulation.parameters.parameter_PA",
        "direction": "discharge",
        "experimental_dirs": [
            "pouch_cells/PA-b1",
            "pouch_cells/PA-b2",
            "pouch_cells/PA-b3",
        ],
    },
    "PBC": {
        "params_module": "src.simulation.parameters.parameter_PBC",
        "direction": "discharge",
        "experimental_dirs": [
            "pouch_cells/PB-b1",
            "pouch_cells/PB-b2",
            "pouch_cells/PC-b1",
            "pouch_cells/PC-b2",
        ],
    },
    "PD": {
        "params_module": "src.simulation.parameters.parameter_PD",
        "direction": "discharge",
        "experimental_dirs": ["pouch_cells/PD"],
    },
    "VTC5A": {
        "params_module": "src.simulation.parameters.parameter_VTC5A",
        "direction": "discharge",
        "experimental_dirs": ["vtc5a"],
    },
    "VTC6": {
        "params_module": "src.simulation.parameters.parameter_VTC6",
        "direction": "discharge",
        "experimental_dirs": ["vtc6"],
    },
}

DEFAULT_PROCESSED_ROOT = Path(
    "/work3/s214728/battery-predictions/processed_data"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "simulation_experiments"
    / "capacity_stratified"
    / "parameters"
)

STRATUM_NAMES = ("below", "within", "above")
STRATUM_TO_CODE = {"below": 0, "within": 1, "above": 2}


def parse_fraction_string(text: str) -> np.ndarray:
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "--fractions must contain three comma-separated nonnegative "
            "numbers: below,within,above"
        )
    arr = np.asarray(parts, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0) or arr.sum() <= 0:
        raise argparse.ArgumentTypeError(
            "--fractions must be finite, nonnegative, and not all zero"
        )
    return arr / arr.sum()


def parse_curve_types(text: str) -> tuple[str, ...]:
    values = tuple(x.strip() for x in text.split(",") if x.strip())
    if not values:
        raise argparse.ArgumentTypeError(
            "--curve-types must contain at least one curve type"
        )
    return values


def allocate_quotas(n: int, fractions: np.ndarray) -> np.ndarray:
    raw = fractions * n
    quotas = np.floor(raw).astype(int)
    remainder = n - int(quotas.sum())

    if remainder:
        order = np.argsort(-(raw - quotas))
        quotas[order[:remainder]] += 1

    if int(quotas.sum()) != n:
        raise RuntimeError("Internal quota allocation error")
    return quotas


def find_param_index(param_names: list[str], canonical: str) -> int:
    exact = [i for i, name in enumerate(param_names) if name == canonical]
    if len(exact) == 1:
        return exact[0]

    # Permit units or minor formatting after the canonical token.
    matches = [
        i for i, name in enumerate(param_names)
        if name.strip().lower().startswith(canonical.lower())
    ]
    if len(matches) != 1:
        raise KeyError(
            f"Could not uniquely identify {canonical!r} in params_log keys: "
            f"{param_names}"
        )
    return matches[0]


def prior_arrays(module):
    param_names = list(module.params_log.keys())
    bounds = np.asarray(
        [[float(v[0]), float(v[1])] for v in module.params_log.values()],
        dtype=float,
    )

    if bounds.shape != (11, 2):
        raise ValueError(
            f"{module.__name__}: expected 11-D params_log, got {bounds.shape}"
        )

    if np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError(f"{module.__name__}: invalid prior bounds")

    indices = {
        name: find_param_index(param_names, name)
        for name in (
            "eps_s_n",
            "eps_s_p",
            "theta_n_init",
            "theta_p_init",
        )
    }
    return param_names, bounds[:, 0], bounds[:, 1], indices


def inventory_capacity(theta, module, direction, indices):
    """
    Vectorized theoretical usable capacity [Ah].

    Positive/discharge direction:
        negative electrode delta = theta_n_init - theta_n_min
        positive electrode delta = theta_p_max - theta_p_init

    Charge direction:
        negative electrode delta = theta_n_max - theta_n_init
        positive electrode delta = theta_p_init - theta_p_min
    """
    eps_n = theta[:, indices["eps_s_n"]]
    eps_p = theta[:, indices["eps_s_p"]]
    theta_n = theta[:, indices["theta_n_init"]]
    theta_p = theta[:, indices["theta_p_init"]]

    if direction == "discharge":
        delta_n = theta_n - float(module.theta_n_min)
        delta_p = float(module.theta_p_max) - theta_p
    elif direction == "charge":
        delta_n = float(module.theta_n_max) - theta_n
        delta_p = theta_p - float(module.theta_p_min)
    else:
        raise ValueError(f"Unsupported direction: {direction}")

    F = float(getattr(module, "F", 96485.0))
    area = float(module.area)
    L_n = float(module.L_n)
    L_p = float(module.L_p)
    Cs_n = float(module.Cs_max_n)
    Cs_p = float(module.Cs_max_p)

    q_n = F * area * L_n * eps_n * Cs_n * delta_n / 3600.0
    q_p = F * area * L_p * eps_p * Cs_p * delta_p / 3600.0
    q_inv = np.minimum(q_n, q_p)

    limiting = np.where(q_n <= q_p, 0, 1).astype(np.int8)
    return q_n, q_p, q_inv, limiting


def as_float(value):
    """Convert scalar numpy/PyBaMM values to a Python float."""
    if hasattr(value, "evaluate"):
        value = value.evaluate()
    arr = np.asarray(value, dtype=float)
    if arr.size != 1:
        raise ValueError(f"Expected scalar OCP value, got shape {arr.shape}")
    return float(arr.reshape(-1)[0])


def initial_ocv_values(theta, module, indices):
    """Evaluate equilibrium initial cell voltage for selected draws.

    V_ocv = U_p(theta_p_init) - U_n(theta_n_init)

    This is deliberately a cheap pre-simulation consistency check. It does
    not include current-dependent overpotential, so a small number of draws
    can still fail the simulator's initial voltage event after passing here.
    """
    theta = np.asarray(theta, dtype=float)
    result = np.empty(len(theta), dtype=float)

    for row_index, row in enumerate(theta):
        theta_n = float(row[indices["theta_n_init"]])
        theta_p = float(row[indices["theta_p_init"]])
        u_n = as_float(module.anode_ocp(theta_n))
        u_p = as_float(module.cathode_ocp(theta_p))
        result[row_index] = u_p - u_n

    return result


def chemistry_voltage_window(module, config):
    """Return the voltage window used by the production initial-OCV check."""
    low = float(module.V_cut_lb)
    high = float(module.V_cut_ub)

    override = config.get("voltage_window_override")
    if override is not None:
        low_override, high_override = override
        if low_override is not None:
            low = float(low_override)
        if high_override is not None:
            high = float(high_override)

    if high <= low:
        raise ValueError(f"Invalid chemistry voltage window {low}..{high} V")
    return low, high


def voltage_valid_mask(initial_ocv, voltage_low_v, voltage_high_v, margin_v):
    """Return draws whose equilibrium initial voltage lies in the active window."""
    low = float(voltage_low_v) + float(margin_v)
    high = float(voltage_high_v) - float(margin_v)
    if high <= low:
        raise ValueError(
            f"Invalid voltage margin {margin_v}: usable window is {low}..{high} V"
        )
    initial_ocv = np.asarray(initial_ocv, dtype=float)
    return np.isfinite(initial_ocv) & (initial_ocv > low) & (initial_ocv < high)


def discover_curve_files(processed_root: Path, rel_dirs: list[str]):
    files = []
    for rel in rel_dirs:
        directory = processed_root / rel
        if not directory.is_dir():
            continue
        files.extend(sorted(directory.glob("*_all_curves.parquet")))

    # HG2/M1A etc. can be one canonical file in the folder.
    return sorted(set(files))


def curve_capacity_Ah(frame: pd.DataFrame) -> float:
    """
    Integrate the processed observation current over its extracted curve.

    All current signs are converted to magnitude. This is appropriate because
    the processed data represent a single charge or discharge reference curve.
    """
    required = {"time_s", "current_A"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Processed curve is missing columns {sorted(missing)}"
        )

    frame = frame.sort_values("time_s")
    t = pd.to_numeric(frame["time_s"], errors="coerce").to_numpy(dtype=float)
    i = pd.to_numeric(frame["current_A"], errors="coerce").to_numpy(dtype=float)

    finite = np.isfinite(t) & np.isfinite(i)
    t = t[finite]
    i = i[finite]

    if len(t) < 2:
        return np.nan

    keep = np.r_[True, np.diff(t) > 0]
    t = t[keep]
    i = i[keep]
    if len(t) < 2:
        return np.nan

    return float(np.trapezoid(np.abs(i), t) / 3600.0)


def load_observed_capacities(
    chemistry: str,
    processed_root: Path,
    curve_types: tuple[str, ...],
):
    config = CHEMISTRY_CONFIG[chemistry]
    files = discover_curve_files(
        processed_root,
        config["experimental_dirs"],
    )
    if not files:
        raise FileNotFoundError(
            f"{chemistry}: no processed experimental *_all_curves.parquet "
            f"files found under {processed_root}"
        )

    rows = []

    for path in files:
        df = pd.read_parquet(path)

        required = {"cell_id", "curve_type", "time_s", "current_A"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(
                f"{path}: missing processed curve columns {sorted(missing)}"
            )

        df = df.loc[df["curve_type"].isin(curve_types)].copy()

        for (cell_id, curve_type), frame in df.groupby(
            ["cell_id", "curve_type"],
            sort=False,
        ):
            capacity = curve_capacity_Ah(frame)
            if np.isfinite(capacity) and capacity > 0:
                rows.append(
                    {
                        "source_file": str(path),
                        "cell_id": str(cell_id),
                        "curve_type": str(curve_type),
                        "capacity_Ah": capacity,
                    }
                )

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError(
            f"{chemistry}: no valid capacities calculated from "
            f"curve types {curve_types}"
        )

    return result, [str(p) for p in files]


def observed_capacity_band(capacities, low_q, high_q, padding_frac):
    if not (0 <= low_q <= high_q <= 1):
        raise ValueError("Observed capacity quantiles must satisfy 0<=low<=high<=1")
    if padding_frac < 0:
        raise ValueError("capacity padding must be nonnegative")

    values = capacities["capacity_Ah"].to_numpy(dtype=float)
    low_raw = float(np.quantile(values, low_q))
    high_raw = float(np.quantile(values, high_q))

    low = low_raw * (1.0 - padding_frac)
    high = high_raw * (1.0 + padding_frac)

    if not (np.isfinite(low) and np.isfinite(high) and 0 < low <= high):
        raise ValueError(
            f"Invalid observed capacity band after quantile/padding: "
            f"{low}..{high}"
        )

    summary = {
        "n_observed_curves": int(len(values)),
        "observed_min_Ah": float(np.min(values)),
        "observed_p05_Ah": float(np.quantile(values, 0.05)),
        "observed_median_Ah": float(np.median(values)),
        "observed_p95_Ah": float(np.quantile(values, 0.95)),
        "observed_max_Ah": float(np.max(values)),
        "band_quantile_low": float(low_q),
        "band_quantile_high": float(high_q),
        "band_padding_fraction": float(padding_frac),
        "band_unpadded_low_Ah": low_raw,
        "band_unpadded_high_Ah": high_raw,
        "capacity_low_Ah": low,
        "capacity_high_Ah": high,
    }
    return low, high, summary


def classify(q_inv, q_low, q_high):
    codes = np.full(len(q_inv), STRATUM_TO_CODE["within"], dtype=np.int8)
    codes[q_inv < q_low] = STRATUM_TO_CODE["below"]
    codes[q_inv > q_high] = STRATUM_TO_CODE["above"]
    return codes


def atomic_torch_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temp)
    temp.replace(path)



def parse_prior_override(text: str):
    """
    Parse NAME:LOW:HIGH for a single prior-bound override.

    Overrides are constrained to be narrower than (or equal to) the chemistry's
    original prior. This keeps pilot experiments explicit and prevents accidental
    expansion outside the released prior support.
    """
    parts = text.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "Prior override must use NAME:LOW:HIGH, e.g. D_s_p:-14.5:-10"
        )

    name = parts[0].strip()
    if not name:
        raise argparse.ArgumentTypeError("Prior override parameter name is empty")

    try:
        low = float(parts[1])
        high = float(parts[2])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid numeric bounds in prior override {text!r}"
        ) from exc

    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise argparse.ArgumentTypeError(
            f"Prior override must satisfy finite LOW < HIGH, got {text!r}"
        )

    return (name, low, high)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sample physically screened 11-D battery parameter draws."
    )
    parser.add_argument(
        "--chemistry",
        required=True,
        choices=CHEMISTRY_CONFIG,
    )
    parser.add_argument(
        "--n",
        type=int,
        default=50000,
        help="Total accepted parameter draws (default: 50000).",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=("production", "stratified"),
        default="production",
        help=(
            "production (default): reject capacity-below and invalid-initial-OCV "
            "draws and preserve natural conditional-prior proportions; "
            "stratified: retain the legacy below/within/above quota sampler."
        ),
    )
    parser.add_argument(
        "--fractions",
        type=parse_fraction_string,
        default=parse_fraction_string("1,1,1"),
        help=(
            "Relative quotas below,within,above. Default 1,1,1 for the "
            "solver-failure pilot. Use 1,2,1 for 25/50/25."
        ),
    )
    parser.add_argument(
        "--curve-types",
        type=parse_curve_types,
        default=parse_curve_types("efc0,efc50_lower,efc50_upper"),
    )
    parser.add_argument(
        "--capacity-low",
        type=float,
        default=None,
        help="Manual lower capacity bound [Ah]. Must be paired with --capacity-high.",
    )
    parser.add_argument(
        "--capacity-high",
        type=float,
        default=None,
        help="Manual upper capacity bound [Ah]. Must be paired with --capacity-low.",
    )
    parser.add_argument(
        "--observed-low-quantile",
        type=float,
        default=0.0,
        help="Quantile used for automatic lower observed bound (default: min).",
    )
    parser.add_argument(
        "--observed-high-quantile",
        type=float,
        default=1.0,
        help="Quantile used for automatic upper observed bound (default: max).",
    )
    parser.add_argument(
        "--capacity-padding-frac",
        type=float,
        default=0.0,
        help="Fractional expansion of automatic capacity band (default: 0).",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=DEFAULT_PROCESSED_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261029,
    )
    parser.add_argument(
        "--proposal-batch-size",
        type=int,
        default=250000,
    )
    parser.add_argument(
        "--max-proposals",
        type=int,
        default=200_000_000,
        help=(
            "Stop after this many active-prior proposals if the requested accepted "
            "draws have not been obtained. Production 25R can require many proposals "
            "because the analytical capacity filter is selective."
        ),
    )
    parser.add_argument(
        "--checkpoint-every-batches",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--initial-voltage-check",
        dest="initial_voltage_check",
        action="store_true",
        default=True,
        help=(
            "Enable the equilibrium initial-OCV screen (default: enabled). "
            "Kept as an explicit flag for batch-script readability."
        ),
    )
    parser.add_argument(
        "--no-initial-voltage-check",
        dest="initial_voltage_check",
        action="store_false",
        help="Disable the initial-OCV screen (diagnostic use only).",
    )
    parser.add_argument(
        "--initial-voltage-margin-v",
        type=float,
        default=0.0,
        help=(
            "Optional inward margin [V] applied to both voltage limits for "
            "the initial OCV check (default: 0)."
        ),
    )
    parser.add_argument(
        "--prior-override",
        type=parse_prior_override,
        action="append",
        default=[],
        metavar="NAME:LOW:HIGH",
        help=(
            "Narrow one active sampling-prior bound without editing the chemistry "
            "parameter module. May be supplied multiple times. Example: "
            "--prior-override D_s_p:-14.5:-10"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="",
    )
    args = parser.parse_args()

    if args.n <= 0:
        parser.error("--n must be positive")
    if args.proposal_batch_size <= 0:
        parser.error("--proposal-batch-size must be positive")
    if args.max_proposals <= 0:
        parser.error("--max-proposals must be positive")
    if args.checkpoint_every_batches < 0:
        parser.error("--checkpoint-every-batches must be >=0")
    if not (0 <= args.observed_low_quantile <= args.observed_high_quantile <= 1):
        parser.error("observed quantiles must satisfy 0<=low<=high<=1")
    if args.capacity_padding_frac < 0:
        parser.error("--capacity-padding-frac must be nonnegative")
    if args.initial_voltage_margin_v < 0:
        parser.error("--initial-voltage-margin-v must be nonnegative")

    manual = (args.capacity_low is not None, args.capacity_high is not None)
    if manual[0] != manual[1]:
        parser.error("--capacity-low and --capacity-high must be provided together")
    if manual[0]:
        if args.capacity_low <= 0 or args.capacity_high <= args.capacity_low:
            parser.error("manual capacity bounds must satisfy 0 < low < high")

    if args.tag and not all(c.isalnum() or c in "-_" for c in args.tag):
        parser.error("--tag may contain only letters, numbers, '-' and '_'")

    return args


def main():
    args = parse_args()
    config = CHEMISTRY_CONFIG[args.chemistry]
    module = importlib.import_module(config["params_module"])
    voltage_low_v, voltage_high_v = chemistry_voltage_window(module, config)

    param_names, prior_low, prior_high, indices = prior_arrays(module)

    original_prior_low = prior_low.copy()
    original_prior_high = prior_high.copy()
    active_prior_overrides = {}

    requested_overrides = []
    for name, bounds in config.get("default_prior_overrides", {}).items():
        requested_overrides.append((name, float(bounds[0]), float(bounds[1]), "chemistry_default"))
    for name, low, high in args.prior_override:
        requested_overrides.append((name, low, high, "command_line"))

    for name, low, high, source in requested_overrides:
        idx = find_param_index(param_names, name)

        original_low = float(original_prior_low[idx])
        original_high = float(original_prior_high[idx])

        if low < original_low or high > original_high:
            raise ValueError(
                f"Prior override for {name} must stay inside the original range "
                f"[{original_low}, {original_high}], got [{low}, {high}]"
            )

        if name in active_prior_overrides:
            raise ValueError(
                f"Duplicate prior override for {name}; chemistry defaults are "
                "already applied automatically."
            )

        prior_low[idx] = low
        prior_high[idx] = high
        active_prior_overrides[name] = {
            "source": source,
            "original_low": original_low,
            "original_high": original_high,
            "active_low": float(low),
            "active_high": float(high),
        }

    observed_df = None
    source_files = []

    if args.capacity_low is not None:
        q_low = float(args.capacity_low)
        q_high = float(args.capacity_high)
        observed_summary = {
            "capacity_band_source": "manual",
            "capacity_low_Ah": q_low,
            "capacity_high_Ah": q_high,
        }
    else:
        observed_df, source_files = load_observed_capacities(
            args.chemistry,
            args.processed_root,
            args.curve_types,
        )
        q_low, q_high, observed_summary = observed_capacity_band(
            observed_df,
            args.observed_low_quantile,
            args.observed_high_quantile,
            args.capacity_padding_frac,
        )
        observed_summary["capacity_band_source"] = "processed_experimental_curves"

    fractions = np.asarray(args.fractions, dtype=float)
    if args.sampling_mode == "stratified":
        quotas = allocate_quotas(args.n, fractions)
    else:
        # Production accepts the natural conditional prior after Q_inventory >= Q_low.
        # Quotas are diagnostic only in this mode.
        quotas = np.asarray([0, 0, 0], dtype=int)

    suffix = f"_{args.tag}" if args.tag else ""
    output_path = (
        args.output_dir
        / f"capacity_stratified_{args.chemistry}_n{args.n}{suffix}.pt"
    )
    checkpoint_path = output_path.with_suffix(".partial.pt")
    csv_path = output_path.with_suffix(".csv")
    json_path = output_path.with_suffix(".json")
    observed_csv_path = output_path.with_name(
        output_path.stem + "_observed_capacities.csv"
    )

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Completed output exists: {output_path}; use --overwrite or --tag"
        )

    accepted_theta = [[], [], []]
    accepted_qn = [[], [], []]
    accepted_qp = [[], [], []]
    accepted_qinv = [[], [], []]
    accepted_limiting = [[], [], []]
    accepted_initial_ocv = [[], [], []]

    proposal_counts = np.zeros(3, dtype=np.int64)
    voltage_checked_counts = np.zeros(3, dtype=np.int64)
    voltage_rejected_counts = np.zeros(3, dtype=np.int64)
    capacity_rejected_count = 0
    total_proposals = 0
    batch_index = 0
    rng = np.random.default_rng(args.seed)

    signature = {
        "chemistry": args.chemistry,
        "params_module": config["params_module"],
        "direction": config["direction"],
        "n": int(args.n),
        "sampling_mode": args.sampling_mode,
        "fractions": fractions.tolist(),
        "quotas": {
            name: int(quotas[i])
            for i, name in enumerate(STRATUM_NAMES)
        },
        "capacity_low_Ah": float(q_low),
        "capacity_high_Ah": float(q_high),
        "curve_types": list(args.curve_types),
        "processed_root": str(args.processed_root),
        "source_files": source_files,
        "prior_parameter_names": param_names,
        "prior_low": prior_low.tolist(),
        "prior_high": prior_high.tolist(),
        "original_prior_low": original_prior_low.tolist(),
        "original_prior_high": original_prior_high.tolist(),
        "active_prior_overrides": active_prior_overrides,
        "inventory_indices": indices,
        "seed": int(args.seed),
        "proposal_batch_size": int(args.proposal_batch_size),
        "max_proposals": int(args.max_proposals),
        "observed_capacity_summary": observed_summary,
        "initial_voltage_check": bool(args.initial_voltage_check),
        "initial_voltage_margin_v": float(args.initial_voltage_margin_v),
        "voltage_cut_lower_V": float(voltage_low_v),
        "voltage_cut_upper_V": float(voltage_high_v),
        "parameter_module_voltage_cut_lower_V": float(module.V_cut_lb),
        "parameter_module_voltage_cut_upper_V": float(module.V_cut_ub),
        "initial_voltage_definition": (
            "U_p(theta_p_init)-U_n(theta_n_init) equilibrium OCV"
        ),
    }

    if checkpoint_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"Checkpoint exists: {checkpoint_path}; use --resume"
            )
        saved = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if saved["signature"] != signature:
            raise ValueError(
                "Checkpoint settings differ from requested run"
            )

        accepted_theta = saved["accepted_theta"]
        accepted_qn = saved["accepted_qn"]
        accepted_qp = saved["accepted_qp"]
        accepted_qinv = saved["accepted_qinv"]
        accepted_limiting = saved["accepted_limiting"]
        accepted_initial_ocv = saved.get(
            "accepted_initial_ocv", [[], [], []]
        )
        proposal_counts = np.asarray(saved["proposal_counts"], dtype=np.int64)
        voltage_checked_counts = np.asarray(
            saved.get("voltage_checked_counts", [0, 0, 0]), dtype=np.int64
        )
        voltage_rejected_counts = np.asarray(
            saved.get("voltage_rejected_counts", [0, 0, 0]), dtype=np.int64
        )
        capacity_rejected_count = int(saved.get("capacity_rejected_count", 0))
        total_proposals = int(saved["total_proposals"])
        batch_index = int(saved["batch_index"])
        rng.bit_generator.state = saved["rng_state"]

        print(
            f"Resumed {args.chemistry}: {sum(len(x) for x in accepted_theta)}/"
            f"{args.n} accepted after {total_proposals} proposals",
            flush=True,
        )

    def current_counts():
        return np.asarray([len(x) for x in accepted_theta], dtype=int)

    def total_accepted():
        return int(current_counts().sum())

    def sampling_complete():
        if args.sampling_mode == "production":
            return total_accepted() >= args.n
        return bool(np.all(current_counts() >= quotas))

    def save_checkpoint():
        atomic_torch_save(
            {
                "signature": signature,
                "accepted_theta": accepted_theta,
                "accepted_qn": accepted_qn,
                "accepted_qp": accepted_qp,
                "accepted_qinv": accepted_qinv,
                "accepted_limiting": accepted_limiting,
                "accepted_initial_ocv": accepted_initial_ocv,
                "proposal_counts": proposal_counts.tolist(),
                "voltage_checked_counts": voltage_checked_counts.tolist(),
                "voltage_rejected_counts": voltage_rejected_counts.tolist(),
                "capacity_rejected_count": int(capacity_rejected_count),
                "total_proposals": int(total_proposals),
                "batch_index": int(batch_index),
                "rng_state": rng.bit_generator.state,
            },
            checkpoint_path,
        )

    print("=" * 78)
    print("Capacity-stratified parameter sampler")
    print("=" * 78)
    print(f"Chemistry:     {args.chemistry}")
    print(f"Direction:     {config['direction']}")
    print(f"Sampling mode: {args.sampling_mode}")
    print(f"Prior module:  {config['params_module']}")
    if active_prior_overrides:
        print("Prior overrides:")
        for name, info in active_prior_overrides.items():
            print(
                f"  {name}: [{info['original_low']}, {info['original_high']}] "
                f"-> [{info['active_low']}, {info['active_high']}]"
            )
    else:
        print("Prior overrides: none")
    print(f"Capacity band: {q_low:.6g} .. {q_high:.6g} Ah")
    if args.initial_voltage_check:
        print(
            f"Voltage check: U_p(theta_p)-U_n(theta_n) in "
            f"({voltage_low_v + args.initial_voltage_margin_v:.4f}, "
            f"{voltage_high_v - args.initial_voltage_margin_v:.4f}) V"
        )
    else:
        print("Voltage check: disabled")
    if args.sampling_mode == "stratified":
        print(
            "Quotas:        "
            + ", ".join(
                f"{name}={quotas[i]}"
                for i, name in enumerate(STRATUM_NAMES)
            )
        )
    else:
        print(
            f"Capacity check: require Q_inventory >= {q_low:.6g} Ah; "
            "within/above retained at natural conditional-prior frequency"
        )
        print(f"Target accepted: {args.n}")
    print(f"Output:        {output_path}")
    print()

    while not sampling_complete():
        if total_proposals >= args.max_proposals:
            break

        batch_n = min(
            args.proposal_batch_size,
            args.max_proposals - total_proposals,
        )

        theta = rng.uniform(
            low=prior_low,
            high=prior_high,
            size=(batch_n, 11),
        ).astype(np.float32)

        qn, qp, qinv, limiting = inventory_capacity(
            theta,
            module,
            config["direction"],
            indices,
        )
        codes = classify(qinv, q_low, q_high)

        total_proposals += batch_n
        batch_index += 1

        for code in range(3):
            proposal_counts[code] += int(np.count_nonzero(codes == code))

        if args.sampling_mode == "production":
            # Capacity support is a hard production filter.  Do not force equal
            # within/above quotas; preserve the conditional prior naturally.
            capacity_valid = qinv >= q_low
            capacity_rejected_count += int((~capacity_valid).sum())
            candidate_indices = np.flatnonzero(capacity_valid)

            if args.initial_voltage_check and len(candidate_indices):
                candidate_ocv = initial_ocv_values(
                    theta[candidate_indices], module, indices
                )
                candidate_codes = codes[candidate_indices]
                for code in (1, 2):
                    voltage_checked_counts[code] += int(
                        np.count_nonzero(candidate_codes == code)
                    )
                valid_voltage = voltage_valid_mask(
                    candidate_ocv,
                    voltage_low_v,
                    voltage_high_v,
                    args.initial_voltage_margin_v,
                )
                for code in (1, 2):
                    voltage_rejected_counts[code] += int(
                        np.count_nonzero((candidate_codes == code) & (~valid_voltage))
                    )
                candidate_indices = candidate_indices[valid_voltage]
                candidate_ocv = candidate_ocv[valid_voltage]
            else:
                candidate_ocv = np.full(len(candidate_indices), np.nan, dtype=float)

            remaining = args.n - total_accepted()
            candidate_indices = candidate_indices[:remaining]
            candidate_ocv = candidate_ocv[:remaining]

            selected_codes = codes[candidate_indices]
            for code in (1, 2):
                pos = np.flatnonzero(selected_codes == code)
                if len(pos) == 0:
                    continue
                take = candidate_indices[pos]
                take_ocv = candidate_ocv[pos]
                accepted_theta[code].extend(theta[take].tolist())
                accepted_qn[code].extend(qn[take].astype(float).tolist())
                accepted_qp[code].extend(qp[take].astype(float).tolist())
                accepted_qinv[code].extend(qinv[take].astype(float).tolist())
                accepted_limiting[code].extend(limiting[take].astype(int).tolist())
                accepted_initial_ocv[code].extend(
                    np.asarray(take_ocv, dtype=float).tolist()
                )

        else:
            # Legacy diagnostic mode: fill explicit below/within/above quotas.
            for code in range(3):
                mask_indices = np.flatnonzero(codes == code)
                need = int(quotas[code] - len(accepted_theta[code]))
                if need <= 0 or len(mask_indices) == 0:
                    continue

                if args.initial_voltage_check:
                    candidate_indices = mask_indices
                    candidate_ocv = initial_ocv_values(
                        theta[candidate_indices], module, indices
                    )
                    voltage_checked_counts[code] += len(candidate_indices)
                    valid_voltage = voltage_valid_mask(
                        candidate_ocv,
                        voltage_low_v,
                        voltage_high_v,
                        args.initial_voltage_margin_v,
                    )
                    voltage_rejected_counts[code] += int((~valid_voltage).sum())
                    accepted_positions = np.flatnonzero(valid_voltage)[:need]
                    take = candidate_indices[accepted_positions]
                    take_ocv = candidate_ocv[accepted_positions]
                else:
                    take = mask_indices[:need]
                    take_ocv = np.full(len(take), np.nan, dtype=float)

                if len(take) == 0:
                    continue

                accepted_theta[code].extend(theta[take].tolist())
                accepted_qn[code].extend(qn[take].astype(float).tolist())
                accepted_qp[code].extend(qp[take].astype(float).tolist())
                accepted_qinv[code].extend(qinv[take].astype(float).tolist())
                accepted_limiting[code].extend(limiting[take].astype(int).tolist())
                accepted_initial_ocv[code].extend(
                    np.asarray(take_ocv, dtype=float).tolist()
                )

        counts = current_counts()
        if batch_index == 1 or batch_index % 5 == 0 or sampling_complete():
            rates = proposal_counts / max(total_proposals, 1)
            pieces = []
            for i in range(3):
                if args.sampling_mode == "stratified":
                    accepted_text = f"{counts[i]:5d}/{quotas[i]:5d}"
                else:
                    accepted_text = f"accepted={counts[i]:5d}"
                msg = (
                    f"{STRATUM_NAMES[i]} {accepted_text} "
                    f"(proposal mass~{rates[i]:.3%})"
                )
                if args.initial_voltage_check and voltage_checked_counts[i] > 0:
                    pass_fraction = (
                        1.0 - voltage_rejected_counts[i] / voltage_checked_counts[i]
                    )
                    msg += f", OCV pass~{pass_fraction:.1%}"
                pieces.append(msg)

            print(
                f"batch={batch_index:4d} proposals={total_proposals:10d} "
                f"accepted={total_accepted():6d}/{args.n:6d} | "
                + " | ".join(pieces),
                flush=True,
            )

        if (
            args.checkpoint_every_batches
            and batch_index % args.checkpoint_every_batches == 0
            and not sampling_complete()
        ):
            save_checkpoint()

    counts = current_counts()
    if not sampling_complete():
        save_checkpoint()
        rates = proposal_counts / max(total_proposals, 1)
        if args.sampling_mode == "production":
            raise RuntimeError(
                f"{args.chemistry}: only {total_accepted():,}/{args.n:,} production "
                f"draws passed the capacity + initial-OCV screens after "
                f"{total_proposals:,} proposals. Increase --max-proposals if needed. "
                f"Proposal stratum masses={dict(zip(STRATUM_NAMES, rates.tolist()))}."
            )
        missing = {
            STRATUM_NAMES[i]: int(quotas[i] - counts[i])
            for i in range(3)
            if counts[i] < quotas[i]
        }
        raise RuntimeError(
            f"{args.chemistry}: unable to fill quotas after "
            f"{total_proposals:,} proposals. Missing={missing}. "
            f"Estimated active-prior stratum masses="
            f"{dict(zip(STRATUM_NAMES, rates.tolist()))}."
        )

    theta_parts = []
    qn_parts = []
    qp_parts = []
    qinv_parts = []
    limiting_parts = []
    initial_ocv_parts = []
    stratum_parts = []

    for code in range(3):
        theta_arr = np.asarray(accepted_theta[code], dtype=np.float32).reshape(-1, 11)
        n_code = len(theta_arr)
        theta_parts.append(theta_arr)
        qn_parts.append(np.asarray(accepted_qn[code], dtype=np.float32))
        qp_parts.append(np.asarray(accepted_qp[code], dtype=np.float32))
        qinv_parts.append(np.asarray(accepted_qinv[code], dtype=np.float32))
        limiting_parts.append(
            np.asarray(accepted_limiting[code], dtype=np.int8)
        )
        initial_ocv_parts.append(
            np.asarray(accepted_initial_ocv[code], dtype=np.float32)
        )
        stratum_parts.append(
            np.full(n_code, code, dtype=np.int8)
        )

    theta_final = np.concatenate(theta_parts, axis=0)
    qn_final = np.concatenate(qn_parts)
    qp_final = np.concatenate(qp_parts)
    qinv_final = np.concatenate(qinv_parts)
    limiting_final = np.concatenate(limiting_parts)
    initial_ocv_final = np.concatenate(initial_ocv_parts)
    stratum_final = np.concatenate(stratum_parts)

    # Deterministically shuffle strata together so downstream simulation order
    # is not grouped by capacity class.
    shuffle_rng = np.random.default_rng(args.seed + 99173)
    order = shuffle_rng.permutation(len(theta_final))

    theta_final = theta_final[order]
    qn_final = qn_final[order]
    qp_final = qp_final[order]
    qinv_final = qinv_final[order]
    limiting_final = limiting_final[order]
    initial_ocv_final = initial_ocv_final[order]
    stratum_final = stratum_final[order]

    rates = proposal_counts / max(total_proposals, 1)
    metadata = {
        **signature,
        "total_proposals": int(total_proposals),
        "capacity_rejected_count": int(capacity_rejected_count),
        "capacity_pass_count_before_ocv": int(total_proposals - capacity_rejected_count),
        "production_capacity_rule": (
            f"Q_inventory_Ah >= {q_low:.12g}"
            if args.sampling_mode == "production"
            else "legacy stratum quotas"
        ),
        "proposal_stratum_counts": {
            STRATUM_NAMES[i]: int(proposal_counts[i])
            for i in range(3)
        },
        # These proposal frequencies are under the ACTIVE sampling prior. The
        # legacy key is retained so existing analysis scripts remain compatible.
        "estimated_active_prior_stratum_mass": {
            STRATUM_NAMES[i]: float(rates[i])
            for i in range(3)
        },
        "estimated_original_prior_stratum_mass": {
            STRATUM_NAMES[i]: float(rates[i])
            for i in range(3)
        },
        "initial_voltage_checked_counts": {
            STRATUM_NAMES[i]: int(voltage_checked_counts[i])
            for i in range(3)
        },
        "initial_voltage_rejected_counts": {
            STRATUM_NAMES[i]: int(voltage_rejected_counts[i])
            for i in range(3)
        },
        "initial_voltage_pass_fraction_among_checked": {
            STRATUM_NAMES[i]: (
                float(
                    1.0
                    - voltage_rejected_counts[i] / voltage_checked_counts[i]
                )
                if voltage_checked_counts[i] > 0
                else None
            )
            for i in range(3)
        },
        "n_saved": int(len(theta_final)),
        "stratum_code_map": STRATUM_TO_CODE,
        "limiting_electrode_code_map": {
            "negative": 0,
            "positive": 1,
        },
        "notes": [
            (
                "All 11 SBI parameters are sampled from the chemistry prior, "
                "with any explicitly recorded active_prior_overrides applied."
            ),
            (
                "estimated_original_prior_stratum_mass is a legacy compatibility "
                "field; when overrides are active it equals the ACTIVE proposal-"
                "prior stratum frequency, not the untouched original prior mass."
            ),
            (
                "In production mode analytical electrode inventory is a hard "
                "pre-simulation filter requiring Q_inventory >= capacity_low_Ah."
            ),
            "No PyBaMM simulation or solver-based rejection occurs in this stage.",
            (
                "When enabled, the initial-voltage filter uses equilibrium OCV "
                "only; it does not include current-dependent overpotential."
            ),
            "Saved theta values are in the same coordinates as params_log; log10 "
            "parameters remain in log10 coordinates.",
        ],
    }

    payload = {
        "parameter_names": param_names,
        "theta": torch.from_numpy(theta_final),
        "stratum": torch.from_numpy(stratum_final),
        "Q_n_Ah": torch.from_numpy(qn_final),
        "Q_p_Ah": torch.from_numpy(qp_final),
        "Q_inventory_Ah": torch.from_numpy(qinv_final),
        "limiting_electrode": torch.from_numpy(limiting_final),
        "initial_ocv_V": torch.from_numpy(initial_ocv_final),
        "metadata": metadata,
    }

    atomic_torch_save(payload, output_path)

    csv_df = pd.DataFrame(theta_final, columns=param_names)
    csv_df.insert(
        0,
        "stratum",
        [STRATUM_NAMES[int(x)] for x in stratum_final],
    )
    csv_df["Q_n_Ah"] = qn_final
    csv_df["Q_p_Ah"] = qp_final
    csv_df["Q_inventory_Ah"] = qinv_final
    csv_df["initial_ocv_V"] = initial_ocv_final
    csv_df["limiting_electrode"] = np.where(
        limiting_final == 0,
        "negative",
        "positive",
    )
    csv_df.to_csv(csv_path, index=False)

    with json_path.open("w") as f:
        json.dump(metadata, f, indent=2)

    if observed_df is not None:
        observed_csv_path.parent.mkdir(parents=True, exist_ok=True)
        observed_df.to_csv(observed_csv_path, index=False)

    checkpoint_path.unlink(missing_ok=True)

    print()
    print("=" * 78)
    print("Sampling complete")
    print("=" * 78)
    print(f"Saved draws: {len(theta_final)}")
    if args.sampling_mode == "production":
        print(
            f"Capacity rejected: {capacity_rejected_count:,}/"
            f"{total_proposals:,} proposals"
        )
        print(
            "Accepted stratum counts: "
            + ", ".join(
                f"{STRATUM_NAMES[i]}={counts[i]}" for i in range(3)
            )
        )
    print(
        "Active-prior estimated stratum mass: "
        + ", ".join(
            f"{STRATUM_NAMES[i]}={rates[i]:.3%}"
            for i in range(3)
        )
    )
    print(f"PT:   {output_path}")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    if observed_df is not None:
        print(f"Observed capacities: {observed_csv_path}")


if __name__ == "__main__":
    main()
