"""
Check whether early stopping is largely explained by insufficient
theoretical electrode inventory.

This uses ONLY the existing full-curve simulation datasets. No simulations
are run.

For each chemistry, the script:
1. Loads dataset_<CHEMISTRY>_full_curves.pt.
2. Determines the actual terminal time.
3. Reconstructs the theoretical electrode inventory from the sampled
   active-material fractions and initial stoichiometries.
4. Uses the PyBaMM current convention:
      positive current -> discharge
      negative current -> charge
5. Groups simulations by theoretical inventory relative to rated capacity:
      all usable
      Q_inventory < Q_rated
      Q_inventory >= 0.9 Q_rated
      Q_inventory >= Q_rated
6. Compares the terminal-time distribution between these groups.
7. Reports whether simulations with sufficient theoretical inventory still
   show substantial early stopping.

Run from:
    project/src/data/data_processing2/

Input:
    models/Full_simulations/dataset_<CHEMISTRY>_full_curves.pt

Output:
    all_chemistries_inventory_conditioning_check.xlsx
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Chemistry configuration
#
# These match the simulation-generation configuration.
# Positive current = discharge in PyBaMM.
# Negative current = charge in PyBaMM.
# ---------------------------------------------------------------------------

CHEMISTRY_CONFIG = {
    "25R": {
        "parameter_module": "src.simulation.parameters.parameter_25R",
        "Q_rated_Ah": 2.5,
        "current_A": -1.25,
    },
    "HG2": {
        "parameter_module": "src.simulation.parameters.parameter_HG2",
        "Q_rated_Ah": 3.0,
        "current_A": -1.5,
    },
    "M1A": {
        "parameter_module": "src.simulation.parameters.parameter_M1A",
        "Q_rated_Ah": 1.1,
        "current_A": -0.55,
    },
    "MJ1": {
        "parameter_module": "src.simulation.parameters.parameter_MJ1",
        "Q_rated_Ah": 3.5,
        "current_A": 3.5,
    },
    "PA": {
        "parameter_module": "src.simulation.parameters.parameter_PA",
        "Q_rated_Ah": 74.273,
        "current_A": 24.33,
    },
    "PBC": {
        "parameter_module": "src.simulation.parameters.parameter_PBC",
        "Q_rated_Ah": 76.0,
        "current_A": 25.43,
    },
    "PD": {
        "parameter_module": "src.simulation.parameters.parameter_PD",
        "Q_rated_Ah": 83.456,
        "current_A": 28.0,
    },
    "VTC5A": {
        "parameter_module": "src.simulation.parameters.parameter_VTC5A",
        "Q_rated_Ah": 2.5,
        "current_A": 2.5,
    },
    "VTC6": {
        "parameter_module": "src.simulation.parameters.parameter_VTC6",
        "Q_rated_Ah": 3.0,
        "current_A": 0.6,
    },
}

FARADAY = 96485.0
SEC_PER_HOUR = 3600.0

OUTPUT_FILE = (
    PROJECT_ROOT
    / "all_chemistries_inventory_conditioning_check.xlsx"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_parameter_module(chemistry):
    module_name = CHEMISTRY_CONFIG[chemistry]["parameter_module"]
    return importlib.import_module(module_name)


def load_dataset(chemistry):
    path = (
        PROJECT_ROOT
        / "models"
        / "Full_simulations"
        / f"dataset_{chemistry}_full_curves.pt"
    )

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    try:
        loaded = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        loaded = torch.load(path, map_location="cpu")

    if not isinstance(loaded, (tuple, list)) or len(loaded) != 2:
        raise ValueError(
            f"Expected (theta, curves) in {path}"
        )

    theta, curves = loaded

    if torch.is_tensor(theta):
        theta = theta.detach().cpu().numpy()
    else:
        theta = np.asarray(theta)

    if torch.is_tensor(curves):
        curves = curves.detach().cpu().numpy()
    else:
        curves = np.asarray(curves)

    theta = np.asarray(theta, dtype=float)
    curves = np.asarray(curves, dtype=float)

    if theta.ndim != 2 or theta.shape[1] != 11:
        raise ValueError(
            f"{chemistry}: expected theta shape (N, 11), got {theta.shape}"
        )

    if curves.ndim != 3 or curves.shape[2] != 2:
        raise ValueError(
            f"{chemistry}: expected curves shape (N, n_points, 2), "
            f"got {curves.shape}"
        )

    return theta, curves, path


def terminal_times(curves):
    """Return the last finite time for each curve."""
    times = curves[:, :, 0]
    finite = np.isfinite(times)

    has_time = finite.any(axis=1)
    end_time = np.full(len(times), np.nan)

    indices = np.flatnonzero(has_time)
    for i in indices:
        finite_indices = np.flatnonzero(finite[i])
        end_time[i] = times[i, finite_indices[-1]]

    return end_time


def get_parameter_indices(module):
    """
    Reproduce the positional convention used by generate_simulations.py:
    parameter values are taken from list(params_log.values()) in order.
    """
    names = list(module.params_log.keys())

    if len(names) != 11:
        raise ValueError(
            f"Expected 11 parameters, got {len(names)}: {names}"
        )

    required = {
        "eps_s_n",
        "eps_s_p",
        "theta_n_init",
        "theta_p_init",
    }

    missing = required.difference(names)
    if missing:
        raise ValueError(
            f"Missing required parameters: {sorted(missing)}"
        )

    return (
        names,
        names.index("eps_s_n"),
        names.index("eps_s_p"),
        names.index("theta_n_init"),
        names.index("theta_p_init"),
    )


def calculate_inventory(theta, module, chemistry):
    """
    Calculate the theoretical lithium inventory capacity of each electrode.

    PyBaMM convention:
        current > 0  -> discharge
        current < 0  -> charge

    For discharge:
        negative electrode loses lithium:
            theta_n_init -> theta_n_min
        positive electrode gains lithium:
            theta_p_init -> theta_p_max

    For charge:
        negative electrode gains lithium:
            theta_n_init -> theta_n_max
        positive electrode loses lithium:
            theta_p_init -> theta_p_min

    The cell inventory is limited by the smaller electrode capacity.
    """
    (
        names,
        i_eps_n,
        i_eps_p,
        i_theta_n,
        i_theta_p,
    ) = get_parameter_indices(module)

    area = float(module.area)
    L_n = float(module.L_n)
    L_p = float(module.L_p)
    Cs_max_n = float(module.Cs_max_n)
    Cs_max_p = float(module.Cs_max_p)

    theta_n = theta[:, i_theta_n]
    theta_p = theta[:, i_theta_p]
    eps_n = theta[:, i_eps_n]
    eps_p = theta[:, i_eps_p]

    current = CHEMISTRY_CONFIG[chemistry]["current_A"]

    if current > 0:
        # Discharge.
        delta_theta_n = theta_n - float(module.theta_n_min)
        delta_theta_p = float(module.theta_p_max) - theta_p
        direction = "discharge"
    elif current < 0:
        # Charge.
        delta_theta_n = float(module.theta_n_max) - theta_n
        delta_theta_p = theta_p - float(module.theta_p_min)
        direction = "charge"
    else:
        raise ValueError(f"{chemistry}: current cannot be zero.")

    Q_n = (
        FARADAY
        * area
        * L_n
        * eps_n
        * Cs_max_n
        * delta_theta_n
        / SEC_PER_HOUR
    )

    Q_p = (
        FARADAY
        * area
        * L_p
        * eps_p
        * Cs_max_p
        * delta_theta_p
        / SEC_PER_HOUR
    )

    Q_inventory = np.minimum(Q_n, Q_p)

    return {
        "Q_n_Ah": Q_n,
        "Q_p_Ah": Q_p,
        "Q_inventory_Ah": Q_inventory,
        "direction": direction,
    }


def quantile_or_nan(values, q):
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    return float(np.quantile(values, q))


def summarize_group(df, group_name):
    """Summarize one inventory-conditioned group."""
    if len(df) == 0:
        return {
            "group": group_name,
            "n": 0,
            "fraction_of_usable": np.nan,
            "median_Q_inventory_Ah": np.nan,
            "median_Q_delivered_Ah": np.nan,
            "median_inventory_over_rated": np.nan,
            "median_delivered_over_rated": np.nan,
            "median_delivered_over_inventory": np.nan,
            "median_remaining_inventory_Ah": np.nan,
            "median_t_end_over_t_typ": np.nan,
            "p10_t_end_over_t_typ": np.nan,
            "p25_t_end_over_t_typ": np.nan,
            "p50_t_end_over_t_typ": np.nan,
            "p75_t_end_over_t_typ": np.nan,
            "p90_t_end_over_t_typ": np.nan,
            "p95_t_end_over_t_typ": np.nan,
            "p99_t_end_over_t_typ": np.nan,
            "fraction_t_end_ge_0.9": np.nan,
            "fraction_t_end_ge_0.99": np.nan,
            "fraction_t_end_ge_1.0": np.nan,
        }

    duration = df["t_end_over_t_typ"].to_numpy()
    inventory = df["Q_inventory_Ah"].to_numpy()
    delivered = df["Q_delivered_Ah"].to_numpy()
    rated = df["Q_rated_Ah"].to_numpy()

    utilization = delivered / inventory

    return {
        "group": group_name,
        "n": len(df),
        "fraction_of_usable": np.nan,  # filled after all groups are known
        "median_Q_inventory_Ah": float(np.median(inventory)),
        "median_Q_delivered_Ah": float(np.median(delivered)),
        "median_inventory_over_rated": float(
            np.median(inventory / rated)
        ),
        "median_delivered_over_rated": float(
            np.median(delivered / rated)
        ),
        "median_delivered_over_inventory": float(
            np.median(utilization)
        ),
        "median_remaining_inventory_Ah": float(
            np.median(inventory - delivered)
        ),
        "median_t_end_over_t_typ": float(np.median(duration)),
        "p10_t_end_over_t_typ": quantile_or_nan(duration, 0.10),
        "p25_t_end_over_t_typ": quantile_or_nan(duration, 0.25),
        "p50_t_end_over_t_typ": quantile_or_nan(duration, 0.50),
        "p75_t_end_over_t_typ": quantile_or_nan(duration, 0.75),
        "p90_t_end_over_t_typ": quantile_or_nan(duration, 0.90),
        "p95_t_end_over_t_typ": quantile_or_nan(duration, 0.95),
        "p99_t_end_over_t_typ": quantile_or_nan(duration, 0.99),
        "fraction_t_end_ge_0.9": float(np.mean(duration >= 0.90)),
        "fraction_t_end_ge_0.99": float(np.mean(duration >= 0.99)),
        "fraction_t_end_ge_1.0": float(np.mean(duration >= 1.00)),
    }


def process_chemistry(chemistry):
    module = load_parameter_module(chemistry)
    theta, curves, path = load_dataset(chemistry)

    end_time = terminal_times(curves)
    usable = np.isfinite(end_time) & (end_time > 0)

    config = CHEMISTRY_CONFIG[chemistry]
    Q_rated = float(config["Q_rated_Ah"])
    current = float(config["current_A"])
    t_typ = SEC_PER_HOUR * Q_rated / abs(current)

    inventory = calculate_inventory(theta, module, chemistry)

    Q_delivered = abs(current) * end_time / SEC_PER_HOUR

    data = pd.DataFrame(
        {
            "chemistry": chemistry,
            "simulation_index": np.arange(len(theta)),
            "usable": usable,
            "direction": inventory["direction"],
            "Q_rated_Ah": Q_rated,
            "current_A": current,
            "t_typ_s": t_typ,
            "t_end_s": end_time,
            "t_end_over_t_typ": end_time / t_typ,
            "Q_delivered_Ah": Q_delivered,
            "Q_n_Ah": inventory["Q_n_Ah"],
            "Q_p_Ah": inventory["Q_p_Ah"],
            "Q_inventory_Ah": inventory["Q_inventory_Ah"],
        }
    )

    data["inventory_over_rated"] = (
        data["Q_inventory_Ah"] / Q_rated
    )
    data["delivered_over_rated"] = (
        data["Q_delivered_Ah"] / Q_rated
    )
    data["delivered_over_inventory"] = (
        data["Q_delivered_Ah"] / data["Q_inventory_Ah"]
    )
    data["remaining_inventory_Ah"] = (
        data["Q_inventory_Ah"] - data["Q_delivered_Ah"]
    )

    # Remove failed/empty simulations for the conditioning analysis.
    usable_df = data.loc[data["usable"]].copy()

    groups = {
        "all_usable": np.ones(len(usable_df), dtype=bool),
        "Q_inventory_lt_0.9_Q_rated": (
            usable_df["Q_inventory_Ah"].to_numpy()
            < 0.90 * Q_rated
        ),
        "Q_inventory_ge_0.9_Q_rated": (
            usable_df["Q_inventory_Ah"].to_numpy()
            >= 0.90 * Q_rated
        ),
        "Q_inventory_lt_Q_rated": (
            usable_df["Q_inventory_Ah"].to_numpy()
            < Q_rated
        ),
        "Q_inventory_ge_Q_rated": (
            usable_df["Q_inventory_Ah"].to_numpy()
            >= Q_rated
        ),
    }

    summary_rows = []

    for group_name, mask in groups.items():
        summary_rows.append(
            summarize_group(
                usable_df.loc[mask],
                group_name,
            )
        )

    summary = pd.DataFrame(summary_rows)
    summary["chemistry"] = chemistry
    summary["n_total"] = len(data)
    summary["n_usable"] = len(usable_df)
    summary["n_failed"] = int((~usable).sum())
    summary["failure_fraction"] = float((~usable).mean())

    for i in summary.index:
        if len(usable_df) > 0:
            summary.loc[i, "fraction_of_usable"] = (
                summary.loc[i, "n"] / len(usable_df)
            )

    # A compact conditioning diagnostic:
    # among simulations with sufficient inventory, how many still stop
    # substantially early?
    sufficient = usable_df["Q_inventory_Ah"] >= Q_rated
    sufficient_df = usable_df.loc[sufficient]

    if len(sufficient_df) > 0:
        sufficient_median_duration = float(
            sufficient_df["t_end_over_t_typ"].median()
        )
        sufficient_fraction_lt_0_8 = float(
            np.mean(
                sufficient_df["t_end_over_t_typ"].to_numpy()
                < 0.80
            )
        )
        sufficient_fraction_lt_0_9 = float(
            np.mean(
                sufficient_df["t_end_over_t_typ"].to_numpy()
                < 0.90
            )
        )
    else:
        sufficient_median_duration = np.nan
        sufficient_fraction_lt_0_8 = np.nan
        sufficient_fraction_lt_0_9 = np.nan

    conditioning_row = {
        "chemistry": chemistry,
        "direction": inventory["direction"],
        "n_total": len(data),
        "n_usable": len(usable_df),
        "n_sufficient_inventory": int(sufficient.sum()),
        "fraction_sufficient_inventory": (
            float(sufficient.mean())
            if len(sufficient) > 0
            else np.nan
        ),
        "median_t_end_over_t_typ_all": (
            float(usable_df["t_end_over_t_typ"].median())
            if len(usable_df)
            else np.nan
        ),
        "median_t_end_over_t_typ_sufficient": sufficient_median_duration,
        "fraction_sufficient_stopping_below_0.8_t_typ": (
            sufficient_fraction_lt_0_8
        ),
        "fraction_sufficient_stopping_below_0.9_t_typ": (
            sufficient_fraction_lt_0_9
        ),
        "median_inventory_over_rated_all": (
            float(usable_df["inventory_over_rated"].median())
            if len(usable_df)
            else np.nan
        ),
        "median_inventory_over_rated_sufficient": (
            float(sufficient_df["inventory_over_rated"].median())
            if len(sufficient_df)
            else np.nan
        ),
        "median_delivered_over_inventory_sufficient": (
            float(sufficient_df["delivered_over_inventory"].median())
            if len(sufficient_df)
            else np.nan
        ),
    }

    # Return all usable simulation rows, summary rows, and the key diagnostic.
    return data, summary, conditioning_row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("Inventory conditioning check using existing full-curve simulations")
    print("=" * 72)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output:       {OUTPUT_FILE}")
    print()

    all_simulation_rows = []
    all_summary_rows = []
    all_conditioning_rows = []

    for chemistry in CHEMISTRY_CONFIG:
        print(f"[{chemistry}]")

        data, summary, conditioning = process_chemistry(chemistry)

        all_simulation_rows.append(
            data.loc[data["usable"]].copy()
        )
        all_summary_rows.append(summary)
        all_conditioning_rows.append(conditioning)

        print(
            f"  usable: {conditioning['n_usable']}/"
            f"{conditioning['n_total']}"
        )
        print(
            f"  inventory >= rated: "
            f"{conditioning['fraction_sufficient_inventory']:.3f}"
        )
        print(
            f"  median t_end/t_typ, all: "
            f"{conditioning['median_t_end_over_t_typ_all']:.3f}"
        )
        print(
            f"  median t_end/t_typ, sufficient inventory: "
            f"{conditioning['median_t_end_over_t_typ_sufficient']:.3f}"
        )
        print(
            f"  sufficient-inventory fraction stopping <0.9 t_typ: "
            f"{conditioning['fraction_sufficient_stopping_below_0.9_t_typ']:.3f}"
        )
        print()

    simulation_level = pd.concat(
        all_simulation_rows,
        ignore_index=True,
    )
    group_summary = pd.concat(
        all_summary_rows,
        ignore_index=True,
    )
    conditioning_summary = pd.DataFrame(
        all_conditioning_rows
    )

    # A concise chemistry-level table showing exactly the decision criterion.
    decision_table = conditioning_summary[
        [
            "chemistry",
            "direction",
            "n_usable",
            "n_sufficient_inventory",
            "fraction_sufficient_inventory",
            "median_t_end_over_t_typ_all",
            "median_t_end_over_t_typ_sufficient",
            "fraction_sufficient_stopping_below_0.8_t_typ",
            "fraction_sufficient_stopping_below_0.9_t_typ",
            "median_delivered_over_inventory_sufficient",
        ]
    ].copy()

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl",
    ) as writer:
        decision_table.to_excel(
            writer,
            sheet_name="conditioning_summary",
            index=False,
        )
        group_summary.to_excel(
            writer,
            sheet_name="group_summary",
            index=False,
        )
        simulation_level.to_excel(
            writer,
            sheet_name="simulation_level",
            index=False,
        )

    print("Saved:")
    print(OUTPUT_FILE)
    print()
    print("=== Conditioning summary ===")
    print(
        decision_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


if __name__ == "__main__":
    main()
