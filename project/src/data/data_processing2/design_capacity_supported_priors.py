#!/usr/bin/env python3
"""
Cheap prior-design screening for chemistries with poor experimental support.

No electrochemical simulations are run.

The script tests a simple family of revised *independent* priors.  Only the
four parameters that directly control electrode inventory are shifted toward
higher-capacity combinations:

    eps_s_n
    eps_s_p
    theta_n_init
    theta_p_init

A single shift parameter s in [0, 0.95] moves the unfavorable bound inward
while leaving the capacity-favorable bound unchanged.  The direction is
chosen from the PyBaMM current convention used by the simulation setup:

    current > 0  -> discharge
    current < 0  -> charge

For each candidate prior the script estimates, by cheap Monte Carlo sampling
of the parameter prior only:

    P(Q_inventory >= 0.8 Q_rated)
    P(Q_inventory >= 0.9 Q_rated)
    P(Q_inventory >= 1.0 Q_rated)

It also reports the fraction of the original 11-D prior hypervolume retained.

If an existing full-curve simulation dataset is available, the script also
checks how many existing parameter draws fall inside each candidate prior and
reports their observed terminal-duration distribution.  This is only a
screening diagnostic; it does not predict the duration distribution under a
new prior when the candidate region has little or no existing simulation
support.

The purpose is to answer:

    Can a broad independent prior be made to provide meaningful capacity
    support without collapsing the parameter space to a tiny corner?

If a chemistry requires an extremely small hypervolume to obtain reasonable
inventory support, that is evidence that independent bound adjustment is not
a good solution and a correlated/constrained prior or parameterization issue
should be investigated instead.

Run from the project environment, e.g.:

    python design_capacity_supported_priors.py

Output:
    capacity_prior_design_screen.xlsx
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CHEMISTRIES = {
    "25R": {
        "module": "src.simulation.parameters.parameter_25R",
        "Q_rated_Ah": 2.5,
        "current_A": -1.25,
    },
    "VTC5A": {
        "module": "src.simulation.parameters.parameter_VTC5A",
        "Q_rated_Ah": 2.5,
        "current_A": 2.5,
    },
    "VTC6": {
        "module": "src.simulation.parameters.parameter_VTC6",
        "Q_rated_Ah": 3.0,
        "current_A": 0.6,
    },
    "PA": {
        "module": "src.simulation.parameters.parameter_PA",
        "Q_rated_Ah": 74.273,
        "current_A": 24.33,
    },
}

SIMULATION_DIR = PROJECT_ROOT / "models" / "Full_simulations"
OUTPUT_FILE = PROJECT_ROOT / "capacity_prior_design_screen.xlsx"

# Monte Carlo sample size for prior-only screening. This is cheap because no
# PyBaMM model is evaluated.
MONTE_CARLO_N = 500_000
RANDOM_SEED = 20261028

# Candidate movement of the four capacity-controlling bounds.
SHIFT_GRID = np.arange(0.0, 0.951, 0.025)

INVENTORY_THRESHOLDS = (0.80, 0.90, 1.00)

CAPACITY_PARAMETERS = {
    "eps_s_n",
    "eps_s_p",
    "theta_n_init",
    "theta_p_init",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_parameter_module(chemistry):
    return importlib.import_module(CHEMISTRIES[chemistry]["module"])


def get_prior_definition(module):
    names = list(module.params_log.keys())
    bounds = np.asarray(
        [module.params_log[name] for name in names],
        dtype=float,
    )

    if len(names) != 11:
        raise ValueError(
            f"Expected 11 parameters, got {len(names)}: {names}"
        )

    missing = CAPACITY_PARAMETERS.difference(names)
    if missing:
        raise ValueError(
            f"Missing capacity parameters: {sorted(missing)}"
        )

    return names, bounds


def get_capacity_indices(names):
    return {
        name: names.index(name)
        for name in CAPACITY_PARAMETERS
    }


def make_candidate_bounds(
    bounds,
    names,
    shift,
    direction,
):
    """Move only the unfavorable capacity bounds inward."""
    candidate = bounds.copy()
    idx = get_capacity_indices(names)

    # Active-material fractions: higher is always capacity-favorable.
    for name in ("eps_s_n", "eps_s_p"):
        j = idx[name]
        lo, hi = bounds[j]
        candidate[j, 0] = lo + shift * (hi - lo)

    if direction == "discharge":
        # Discharge: more initial lithium in the negative electrode and more
        # room for lithium insertion in the positive electrode are favorable.
        j = idx["theta_n_init"]
        lo, hi = bounds[j]
        candidate[j, 0] = lo + shift * (hi - lo)

        j = idx["theta_p_init"]
        lo, hi = bounds[j]
        candidate[j, 1] = hi - shift * (hi - lo)

    elif direction == "charge":
        # Charge: negative electrode needs room to gain lithium; positive
        # electrode needs room to lose lithium.
        j = idx["theta_n_init"]
        lo, hi = bounds[j]
        candidate[j, 1] = hi - shift * (hi - lo)

        j = idx["theta_p_init"]
        lo, hi = bounds[j]
        candidate[j, 0] = lo + shift * (hi - lo)

    else:
        raise ValueError(f"Unknown current direction: {direction}")

    if np.any(candidate[:, 1] <= candidate[:, 0]):
        raise ValueError(
            f"Shift {shift} produced an invalid prior with non-positive width."
        )

    return candidate


def inventory_capacity(
    samples,
    module,
    names,
    chemistry,
):
    """Calculate theoretical electrode-inventory capacity for sampled theta."""
    idx = get_capacity_indices(names)

    area = float(module.area)
    L_n = float(module.L_n)
    L_p = float(module.L_p)
    Cs_max_n = float(module.Cs_max_n)
    Cs_max_p = float(module.Cs_max_p)

    eps_n = samples[:, idx["eps_s_n"]]
    eps_p = samples[:, idx["eps_s_p"]]
    theta_n = samples[:, idx["theta_n_init"]]
    theta_p = samples[:, idx["theta_p_init"]]

    current = CHEMISTRIES[chemistry]["current_A"]

    if current > 0:
        # PyBaMM convention: positive current is discharge.
        delta_n = theta_n - float(module.theta_n_min)
        delta_p = float(module.theta_p_max) - theta_p
    else:
        # Negative current is charge.
        delta_n = float(module.theta_n_max) - theta_n
        delta_p = theta_p - float(module.theta_p_min)

    q_n = (
        96485.0
        * area
        * L_n
        * eps_n
        * Cs_max_n
        * delta_n
        / 3600.0
    )
    q_p = (
        96485.0
        * area
        * L_p
        * eps_p
        * Cs_max_p
        * delta_p
        / 3600.0
    )

    return np.minimum(q_n, q_p), q_n, q_p


def sample_uniform_prior(bounds, n, rng):
    return rng.uniform(
        bounds[:, 0],
        bounds[:, 1],
        size=(n, bounds.shape[0]),
    )


def hypervolume_ratio(original, candidate):
    original_width = original[:, 1] - original[:, 0]
    candidate_width = candidate[:, 1] - candidate[:, 0]
    return float(np.prod(candidate_width / original_width))


def inside_prior(theta, bounds):
    return np.all(
        (theta >= bounds[:, 0])
        & (theta <= bounds[:, 1]),
        axis=1,
    )


def load_existing_simulation(chemistry):
    path = (
        SIMULATION_DIR
        / f"dataset_{chemistry}_full_curves.pt"
    )

    if not path.exists():
        return None

    try:
        theta, curves = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        theta, curves = torch.load(
            path,
            map_location="cpu",
        )

    if torch.is_tensor(theta):
        theta = theta.detach().cpu().numpy()
    else:
        theta = np.asarray(theta)

    if torch.is_tensor(curves):
        curves = curves.detach().cpu().numpy()
    else:
        curves = np.asarray(curves)

    times = curves[:, :, 0]
    finite = np.isfinite(times)
    end_time = np.full(len(times), np.nan)

    for i in np.flatnonzero(finite.any(axis=1)):
        end_time[i] = times[i, np.flatnonzero(finite[i])[-1]]

    q_rated = CHEMISTRIES[chemistry]["Q_rated_Ah"]
    current = abs(CHEMISTRIES[chemistry]["current_A"])
    t_typ = 3600.0 * q_rated / current

    return {
        "path": path,
        "theta": theta,
        "duration": end_time / t_typ,
        "usable": np.isfinite(end_time) & (end_time > 0),
    }


def format_bound(value, log_flag):
    if log_flag:
        return float(10.0 ** value)
    return float(value)


def add_bound_columns(row, names, original, candidate):
    for j, name in enumerate(names):
        key = name.replace(" ", "_").replace("/", "_")
        row[f"{key}_lower"] = candidate[j, 0]
        row[f"{key}_upper"] = candidate[j, 1]
        row[f"{key}_original_lower"] = original[j, 0]
        row[f"{key}_original_upper"] = original[j, 1]


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--chemistry",
        choices=list(CHEMISTRIES.keys()),
        default=None,
        help="Analyze one chemistry only; default is all target chemistries.",
    )
    args = parser.parse_args()

    chemistries = (
        {args.chemistry: CHEMISTRIES[args.chemistry]}
        if args.chemistry
        else CHEMISTRIES
    )

    rng = np.random.default_rng(RANDOM_SEED)

    candidate_rows = []
    baseline_rows = []
    parameter_rows = []

    print("=" * 80)
    print("Capacity-supported prior design screen")
    print("=" * 80)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Monte Carlo samples per candidate: {MONTE_CARLO_N:,}")
    print()

    for chemistry, config in chemistries.items():
        print(f"[{chemistry}]")

        module = load_parameter_module(chemistry)
        names, original_bounds = get_prior_definition(module)
        direction = (
            "discharge"
            if config["current_A"] > 0
            else "charge"
        )

        # Baseline prior-only inventory distribution.
        baseline_samples = sample_uniform_prior(
            original_bounds,
            MONTE_CARLO_N,
            rng,
        )
        q_inv, q_n, q_p = inventory_capacity(
            baseline_samples,
            module,
            names,
            chemistry,
        )
        q_rated = config["Q_rated_Ah"]

        baseline_rows.append(
            {
                "chemistry": chemistry,
                "direction": direction,
                "Q_rated_Ah": q_rated,
                "baseline_inventory_median_Ah": float(np.median(q_inv)),
                "baseline_inventory_p05_Ah": float(np.quantile(q_inv, 0.05)),
                "baseline_inventory_p95_Ah": float(np.quantile(q_inv, 0.95)),
                "baseline_inventory_max_Ah": float(np.max(q_inv)),
                "baseline_fraction_ge_0.8": float(np.mean(q_inv >= 0.8 * q_rated)),
                "baseline_fraction_ge_0.9": float(np.mean(q_inv >= 0.9 * q_rated)),
                "baseline_fraction_ge_1.0": float(np.mean(q_inv >= q_rated)),
                "baseline_negative_electrode_limiting": float(np.mean(q_n <= q_p)),
                "baseline_positive_electrode_limiting": float(np.mean(q_p < q_n)),
            }
        )

        existing = load_existing_simulation(chemistry)

        if existing is not None:
            usable = existing["usable"]
            theta_existing = existing["theta"][usable]
            duration_existing = existing["duration"][usable]
            existing_n = len(theta_existing)
        else:
            theta_existing = None
            duration_existing = None
            existing_n = 0

        for shift in SHIFT_GRID:
            candidate = make_candidate_bounds(
                original_bounds,
                names,
                shift,
                direction,
            )

            # Cheap prior-only Monte Carlo for the candidate.
            samples = sample_uniform_prior(
                candidate,
                MONTE_CARLO_N,
                rng,
            )
            q_inv_c, q_n_c, q_p_c = inventory_capacity(
                samples,
                module,
                names,
                chemistry,
            )

            row = {
                "chemistry": chemistry,
                "direction": direction,
                "shift": float(shift),
                "Q_rated_Ah": q_rated,
                "hypervolume_fraction": hypervolume_ratio(
                    original_bounds,
                    candidate,
                ),
                "inventory_median_Ah": float(np.median(q_inv_c)),
                "inventory_p05_Ah": float(np.quantile(q_inv_c, 0.05)),
                "inventory_p95_Ah": float(np.quantile(q_inv_c, 0.95)),
                "inventory_max_Ah": float(np.max(q_inv_c)),
                "fraction_inventory_ge_0.8": float(
                    np.mean(q_inv_c >= 0.8 * q_rated)
                ),
                "fraction_inventory_ge_0.9": float(
                    np.mean(q_inv_c >= 0.9 * q_rated)
                ),
                "fraction_inventory_ge_1.0": float(
                    np.mean(q_inv_c >= q_rated)
                ),
                "negative_electrode_limiting_fraction": float(
                    np.mean(q_n_c <= q_p_c)
                ),
                "positive_electrode_limiting_fraction": float(
                    np.mean(q_p_c < q_n_c)
                ),
            }

            # Existing-simulation diagnostic. This is useful only when the
            # candidate still overlaps a meaningful fraction of the existing
            # prior draws.
            if existing is not None:
                inside = inside_prior(
                    theta_existing,
                    candidate,
                )
                n_inside = int(inside.sum())
                row["existing_usable_n"] = existing_n
                row["existing_inside_n"] = n_inside
                row["existing_inside_fraction"] = (
                    n_inside / existing_n
                    if existing_n
                    else np.nan
                )

                if n_inside:
                    d = duration_existing[inside]
                    row["existing_inside_duration_median"] = float(np.median(d))
                    row["existing_inside_duration_p90"] = float(np.quantile(d, 0.90))
                    row["existing_inside_duration_p95"] = float(np.quantile(d, 0.95))
                    row["existing_inside_fraction_ge_0.9"] = float(np.mean(d >= 0.9))
                    row["existing_inside_fraction_ge_1.0"] = float(np.mean(d >= 1.0))
                else:
                    row["existing_inside_duration_median"] = np.nan
                    row["existing_inside_duration_p90"] = np.nan
                    row["existing_inside_duration_p95"] = np.nan
                    row["existing_inside_fraction_ge_0.9"] = np.nan
                    row["existing_inside_fraction_ge_1.0"] = np.nan
            else:
                row["existing_usable_n"] = 0
                row["existing_inside_n"] = 0
                row["existing_inside_fraction"] = np.nan
                row["existing_inside_duration_median"] = np.nan
                row["existing_inside_duration_p90"] = np.nan
                row["existing_inside_duration_p95"] = np.nan
                row["existing_inside_fraction_ge_0.9"] = np.nan
                row["existing_inside_fraction_ge_1.0"] = np.nan

            add_bound_columns(
                row,
                names,
                original_bounds,
                candidate,
            )

            candidate_rows.append(row)

        # Also export the original bounds in a compact, readable form.
        for j, name in enumerate(names):
            parameter_rows.append(
                {
                    "chemistry": chemistry,
                    "parameter": name,
                    "original_lower": original_bounds[j, 0],
                    "original_upper": original_bounds[j, 1],
                }
            )

        print(
            f"  direction={direction}; baseline P(Qinv>=Qrated)="
            f"{np.mean(q_inv >= q_rated):.4f}; "
            f"max Qinv/Qrated={np.max(q_inv) / q_rated:.3f}"
        )
        print()

    candidates = pd.DataFrame(candidate_rows)
    baselines = pd.DataFrame(baseline_rows)
    parameters = pd.DataFrame(parameter_rows)

    # Rank candidate shifts by proximity to useful inventory coverage while
    # preferring larger retained prior volume. The ranking is deliberately
    # diagnostic, not a claim that one candidate is optimal for SBI.
    ranked = []
    for chemistry in chemistries:
        sub = candidates.loc[candidates["chemistry"] == chemistry].copy()
        for target in (0.05, 0.10, 0.20):
            sub["distance_to_target"] = (
                sub["fraction_inventory_ge_1.0"] - target
            ).abs()
            # Prefer a candidate close to the target, then the broadest prior.
            best = sub.sort_values(
                ["distance_to_target", "hypervolume_fraction"],
                ascending=[True, False],
            ).iloc[0]
            out = best.to_dict()
            out["target_fraction_inventory_ge_1.0"] = target
            out["selection_note"] = (
                "Closest candidate to target inventory-support fraction; "
                "not a final prior recommendation."
            )
            ranked.append(out)

    ranked_df = pd.DataFrame(ranked)

    output_file = OUTPUT_FILE if args.chemistry is None else (
        PROJECT_ROOT / f"capacity_prior_design_screen_{args.chemistry}.xlsx"
    )

    with pd.ExcelWriter(
        output_file,
        engine="openpyxl",
    ) as writer:
        baselines.to_excel(
            writer,
            sheet_name="baseline_summary",
            index=False,
        )
        candidates.to_excel(
            writer,
            sheet_name="candidate_grid",
            index=False,
        )
        ranked_df.to_excel(
            writer,
            sheet_name="ranked_candidates",
            index=False,
        )
        parameters.to_excel(
            writer,
            sheet_name="original_bounds",
            index=False,
        )

    print("Saved:")
    print(output_file)
    print()
    print("=== Ranked candidate shifts ===")
    print(
        ranked_df[
            [
                "chemistry",
                "target_fraction_inventory_ge_1.0",
                "shift",
                "hypervolume_fraction",
                "fraction_inventory_ge_0.9",
                "fraction_inventory_ge_1.0",
                "existing_inside_n",
                "existing_inside_duration_median",
                "existing_inside_fraction_ge_1.0",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


if __name__ == "__main__":
    main()
