"""
Stage 1 (corrected): determine whether early voltage stopping is primarily
explained by limited electrode lithium inventory across all full-curve
simulation datasets.

Important PyBaMM current convention:
    positive current = discharge
    negative current = charge

The simulation generator uses negative currents for 25R, HG2 and M1A, so
those three chemistries require the CHARGE stoichiometric direction when
calculating the available electrode inventory. The other chemistries use
positive current and therefore use the DISCHARGE direction.

Run from:
    project/src/data/data_processing2/

Expected simulation datasets:
    models/Full_simulations/dataset_<CHEMISTRY>_full_curves.pt

For each chemistry this script:
1. Loads the existing full voltage-time simulations.
2. Determines actual terminal time and delivered capacity.
3. Calculates the maximum stoichiometric inventory available in the
   direction actually simulated by PyBaMM.
4. Compares delivered capacity with that inventory upper bound.
5. Splits simulations into duration groups to determine whether short
   simulations are inventory-limited or stop with substantial inventory
   remaining.
6. Reports correlations between terminal duration and inventory capacity,
   plus inventory utilization.

For positive current (discharge):
    Q_n = F*A*L_n*eps_n*Cs_max_n
          *(theta_n_init - theta_n_min) / 3600
    Q_p = F*A*L_p*eps_p*Cs_max_p
          *(theta_p_max - theta_p_init) / 3600

For negative current (charge):
    Q_n = F*A*L_n*eps_n*Cs_max_n
          *(theta_n_max - theta_n_init) / 3600
    Q_p = F*A*L_p*eps_p*Cs_max_p
          *(theta_p_init - theta_p_min) / 3600

The cell-level inventory capacity is the smaller of the two electrode
capacities. This is a stoichiometric upper-bound diagnostic, not a claim that
the DFN must reach this capacity before voltage cutoff.

Outputs are combined into ONE Excel workbook:
    all_chemistries_inventory_capacity_analysis_corrected.xlsx

Sheets:
    chemistry_summary
    duration_bin_summary
    simulation_level
    inventory_correlations
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SIMULATION_DIR = PROJECT_ROOT / "models" / "Full_simulations"
OUTPUT_FILE = PROJECT_ROOT / "all_chemistries_inventory_capacity_analysis_corrected.xlsx"

CHEMISTRIES = [
    "25R",
    "HG2",
    "M1A",
    "MJ1",
    "PA",
    "PBC",
    "PD",
    "VTC5A",
    "VTC6",
]

# Must match generate_simulations.py.
CHEMISTRY_CONFIG = {
    "25R": {"Q_rated": 2.5, "current": -1.25},
    "HG2": {"Q_rated": 3.0, "current": -1.5},
    "M1A": {"Q_rated": 1.1, "current": -0.55},
    "MJ1": {"Q_rated": 3.5, "current": 3.5},
    "PA": {"Q_rated": 74.273, "current": 24.33},
    "PBC": {"Q_rated": 76.0, "current": 25.43},
    "PD": {"Q_rated": 83.456, "current": 28.0},
    "VTC5A": {"Q_rated": 2.5, "current": 2.5},
    "VTC6": {"Q_rated": 3.0, "current": 0.6},
}

FARADAY = 96485.0


def load_parameter_module(chemistry: str):
    module = importlib.import_module(
        f"src.simulation.parameters.parameter_{chemistry}"
    )

    required = [
        "area",
        "L_n",
        "L_p",
        "Cs_max_n",
        "Cs_max_p",
        "theta_n_min",
        "theta_n_max",
        "theta_p_min",
        "theta_p_max",
    ]
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(
            f"{chemistry}: parameter module is missing required attributes: {missing}"
        )
    return module


def load_dataset(chemistry: str):
    simulation_file = SIMULATION_DIR / f"dataset_{chemistry}_full_curves.pt"
    if not simulation_file.exists():
        raise FileNotFoundError(f"Simulation dataset not found:\n{simulation_file}")

    try:
        loaded = torch.load(
            simulation_file,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        loaded = torch.load(simulation_file, map_location="cpu")

    if not isinstance(loaded, (tuple, list)) or len(loaded) != 2:
        raise ValueError(f"{chemistry}: expected dataset to contain (theta, curves).")

    theta, curves = loaded
    theta = theta.detach().cpu().numpy() if torch.is_tensor(theta) else np.asarray(theta)
    curves = curves.detach().cpu().numpy() if torch.is_tensor(curves) else np.asarray(curves)

    theta = np.asarray(theta, dtype=float)
    curves = np.asarray(curves, dtype=float)

    if theta.ndim != 2 or theta.shape[1] != 11:
        raise ValueError(f"{chemistry}: expected theta shape (N, 11), got {theta.shape}")
    if curves.ndim != 3 or curves.shape[2] != 2:
        raise ValueError(
            f"{chemistry}: expected curves shape (N, n_points, 2), got {curves.shape}"
        )

    return theta, curves, simulation_file


def terminal_times(curves):
    times = curves[:, :, 0]
    finite = np.isfinite(times)
    has_time = finite.any(axis=1)
    end_time = np.full(len(times), np.nan, dtype=float)

    for i in np.flatnonzero(has_time):
        end_time[i] = times[i, np.flatnonzero(finite[i])[-1]]

    return end_time


def inventory_capacity(theta, module, current):
    """Calculate stoichiometric inventory in the actual PyBaMM current direction."""
    area = float(module.area)
    L_n = float(module.L_n)
    L_p = float(module.L_p)
    Cs_max_n = float(module.Cs_max_n)
    Cs_max_p = float(module.Cs_max_p)

    eps_n = theta[:, 7]
    eps_p = theta[:, 8]
    theta_n_init = theta[:, 9]
    theta_p_init = theta[:, 10]

    if current > 0:
        direction = "discharge"
        # Positive PyBaMM current: discharge.
        delta_theta_n = theta_n_init - float(module.theta_n_min)
        delta_theta_p = float(module.theta_p_max) - theta_p_init
    elif current < 0:
        direction = "charge"
        # Negative PyBaMM current: charge.
        delta_theta_n = float(module.theta_n_max) - theta_n_init
        delta_theta_p = theta_p_init - float(module.theta_p_min)
    else:
        raise ValueError("Current cannot be zero for an inventory calculation.")

    q_n = (
        FARADAY
        * area
        * L_n
        * eps_n
        * Cs_max_n
        * delta_theta_n
        / 3600.0
    )
    q_p = (
        FARADAY
        * area
        * L_p
        * eps_p
        * Cs_max_p
        * delta_theta_p
        / 3600.0
    )

    q_inventory = np.minimum(q_n, q_p)
    limiting = np.full(len(theta), "tie", dtype=object)
    limiting[q_n < q_p] = "negative"
    limiting[q_p < q_n] = "positive"

    return q_n, q_p, q_inventory, limiting, direction


def safe_corr(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
        return np.nan, np.nan
    result = pearsonr(x[mask], y[mask])
    return float(result.statistic), float(result.pvalue)


def safe_spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, np.nan
    result = spearmanr(x[mask], y[mask])
    return float(result.statistic), float(result.pvalue)


def duration_bin(duration):
    result = np.full(len(duration), "<0.50", dtype=object)
    result[(duration >= 0.50) & (duration < 0.90)] = "0.50-0.90"
    result[duration >= 0.90] = ">=0.90"
    return result


def analyze_chemistry(chemistry: str):
    module = load_parameter_module(chemistry)
    theta, curves, simulation_file = load_dataset(chemistry)

    q_rated = float(CHEMISTRY_CONFIG[chemistry]["Q_rated"])
    current = float(CHEMISTRY_CONFIG[chemistry]["current"])
    t_typ = 3600.0 * q_rated / abs(current)

    end_time = terminal_times(curves)
    usable = np.isfinite(end_time) & (end_time > 0)
    duration = end_time / t_typ
    q_delivered = abs(current) * end_time / 3600.0

    q_n, q_p, q_inventory, limiting, direction = inventory_capacity(
        theta, module, current
    )

    util = q_delivered / q_inventory
    margin = q_inventory - q_delivered
    margin_fraction = margin / q_inventory
    bins = duration_bin(duration)

    sim_rows = []
    for i in np.flatnonzero(usable):
        sim_rows.append(
            {
                "chemistry": chemistry,
                "direction": direction,
                "simulation_index": int(i),
                "t_end_s": float(end_time[i]),
                "t_end_over_t_typ": float(duration[i]),
                "q_rated_Ah": q_rated,
                "current_A": current,
                "q_delivered_Ah": float(q_delivered[i]),
                "q_delivered_over_q_rated": float(q_delivered[i] / q_rated),
                "q_inventory_negative_Ah": float(q_n[i]),
                "q_inventory_positive_Ah": float(q_p[i]),
                "q_inventory_Ah": float(q_inventory[i]),
                "q_inventory_over_q_rated": float(q_inventory[i] / q_rated),
                "q_delivered_over_inventory": float(util[i]),
                "inventory_margin_Ah": float(margin[i]),
                "inventory_margin_fraction": float(margin_fraction[i]),
                "limiting_electrode": limiting[i],
                "duration_bin": bins[i],
                "inventory_below_rated": bool(q_inventory[i] < q_rated),
                "reaches_90pct_ttyp": bool(duration[i] >= 0.90),
                "reaches_99pct_ttyp": bool(duration[i] >= 0.99),
                "reaches_ttyp": bool(duration[i] >= 1.00),
                "inventory_utilization_ge_0.90": bool(util[i] >= 0.90),
                "inventory_utilization_ge_0.95": bool(util[i] >= 0.95),
                "inventory_utilization_ge_0.99": bool(util[i] >= 0.99),
            }
        )

    usable_duration = duration[usable]
    usable_qd = q_delivered[usable]
    usable_qi = q_inventory[usable]
    usable_util = util[usable]
    usable_margin = margin[usable]
    usable_limiting = limiting[usable]

    summary = {
        "chemistry": chemistry,
        "direction": direction,
        "dataset": str(simulation_file),
        "q_rated_Ah": q_rated,
        "current_A": current,
        "t_typ_s": t_typ,
        "n_total": len(theta),
        "n_usable": int(usable.sum()),
        "n_failed": int((~usable).sum()),
        "failure_fraction": float((~usable).mean()),
        "duration_median_ttyp": float(np.median(usable_duration)),
        "duration_p95_ttyp": float(np.quantile(usable_duration, 0.95)),
        "duration_p99_ttyp": float(np.quantile(usable_duration, 0.99)),
        "duration_max_ttyp": float(np.max(usable_duration)),
        "q_delivered_median_Ah": float(np.median(usable_qd)),
        "q_inventory_median_Ah": float(np.median(usable_qi)),
        "q_inventory_p05_Ah": float(np.quantile(usable_qi, 0.05)),
        "q_inventory_p95_Ah": float(np.quantile(usable_qi, 0.95)),
        "inventory_utilization_median": float(np.median(usable_util)),
        "inventory_utilization_p05": float(np.quantile(usable_util, 0.05)),
        "inventory_utilization_p95": float(np.quantile(usable_util, 0.95)),
        "inventory_margin_median_Ah": float(np.median(usable_margin)),
        "fraction_inventory_below_rated": float(np.mean(usable_qi < q_rated)),
        "fraction_inventory_supports_rated": float(np.mean(usable_qi >= q_rated)),
        "fraction_inventory_utilization_ge_0.90": float(np.mean(usable_util >= 0.90)),
        "fraction_inventory_utilization_ge_0.95": float(np.mean(usable_util >= 0.95)),
        "fraction_inventory_utilization_ge_0.99": float(np.mean(usable_util >= 0.99)),
        "fraction_reaches_0.90_ttyp": float(np.mean(usable_duration >= 0.90)),
        "fraction_reaches_0.99_ttyp": float(np.mean(usable_duration >= 0.99)),
        "fraction_reaches_ttyp": float(np.mean(usable_duration >= 1.00)),
        "fraction_inventory_limited_negative": float(np.mean(usable_limiting == "negative")),
        "fraction_inventory_limited_positive": float(np.mean(usable_limiting == "positive")),
        "pearson_duration_vs_inventory": safe_corr(usable_duration, usable_qi)[0],
        "spearman_duration_vs_inventory": safe_spearman(usable_duration, usable_qi)[0],
        "pearson_duration_vs_inventory_utilization": safe_corr(usable_duration, usable_util)[0],
        "spearman_duration_vs_inventory_utilization": safe_spearman(usable_duration, usable_util)[0],
    }

    bin_rows = []
    for label in ["<0.50", "0.50-0.90", ">=0.90"]:
        mask = usable & (bins == label)
        if not np.any(mask):
            continue
        bin_rows.append(
            {
                "chemistry": chemistry,
                "direction": direction,
                "duration_bin": label,
                "n": int(mask.sum()),
                "fraction_of_usable": float(mask.sum() / usable.sum()),
                "duration_median_ttyp": float(np.median(duration[mask])),
                "q_delivered_median_Ah": float(np.median(q_delivered[mask])),
                "q_inventory_median_Ah": float(np.median(q_inventory[mask])),
                "q_inventory_over_q_rated_median": float(
                    np.median(q_inventory[mask] / q_rated)
                ),
                "q_delivered_over_inventory_median": float(np.median(util[mask])),
                "inventory_margin_median_Ah": float(np.median(margin[mask])),
                "fraction_inventory_supports_rated": float(
                    np.mean(q_inventory[mask] >= q_rated)
                ),
                "fraction_utilization_ge_0.90": float(np.mean(util[mask] >= 0.90)),
                "fraction_utilization_ge_0.95": float(np.mean(util[mask] >= 0.95)),
                "fraction_utilization_ge_0.99": float(np.mean(util[mask] >= 0.99)),
            }
        )

    return (
        pd.DataFrame(sim_rows),
        pd.DataFrame([summary]),
        pd.DataFrame(bin_rows),
    )


def main():
    print("Stage 1 corrected: inventory-vs-early-stopping analysis")
    print("=" * 78)
    print("PyBaMM convention: positive current = discharge, negative current = charge")
    print(f"Simulation directory: {SIMULATION_DIR}")
    print(f"Output workbook:      {OUTPUT_FILE}")
    print()

    all_sim = []
    all_summary = []
    all_bins = []

    for chemistry in CHEMISTRIES:
        print(f"Analyzing {chemistry}...")
        sim_df, summary_df, bin_df = analyze_chemistry(chemistry)
        all_sim.append(sim_df)
        all_summary.append(summary_df)
        all_bins.append(bin_df)

        row = summary_df.iloc[0]
        print(
            f"  direction={row['direction']}, "
            f"usable={int(row['n_usable'])}/{int(row['n_total'])}, "
            f"median duration={row['duration_median_ttyp']:.3f} t_typ, "
            f"median Qdel={row['q_delivered_median_Ah']:.4g} Ah, "
            f"median Qinv={row['q_inventory_median_Ah']:.4g} Ah, "
            f"median utilization={row['inventory_utilization_median']:.3f}"
        )

    simulation_level = pd.concat(all_sim, ignore_index=True)
    chemistry_summary = pd.concat(all_summary, ignore_index=True)
    duration_bin_summary = pd.concat(all_bins, ignore_index=True)

    correlation_columns = [
        "chemistry",
        "direction",
        "pearson_duration_vs_inventory",
        "spearman_duration_vs_inventory",
        "pearson_duration_vs_inventory_utilization",
        "spearman_duration_vs_inventory_utilization",
        "fraction_inventory_below_rated",
        "fraction_inventory_utilization_ge_0.90",
        "fraction_inventory_utilization_ge_0.95",
        "fraction_inventory_utilization_ge_0.99",
    ]
    inventory_correlations = chemistry_summary[correlation_columns].copy()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        chemistry_summary.to_excel(writer, sheet_name="chemistry_summary", index=False)
        duration_bin_summary.to_excel(writer, sheet_name="duration_bin_summary", index=False)
        simulation_level.to_excel(writer, sheet_name="simulation_level", index=False)
        inventory_correlations.to_excel(writer, sheet_name="inventory_correlations", index=False)

    print()
    print("=== Chemistry summary ===")
    print(
        chemistry_summary[
            [
                "chemistry",
                "direction",
                "n_usable",
                "duration_median_ttyp",
                "q_delivered_median_Ah",
                "q_inventory_median_Ah",
                "inventory_utilization_median",
                "fraction_inventory_below_rated",
                "fraction_inventory_utilization_ge_0.90",
                "fraction_reaches_ttyp",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4g}")
    )

    print()
    print("=== Duration-bin summary ===")
    print(duration_bin_summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    print()
    print("=== Inventory/duration correlations ===")
    print(inventory_correlations.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    print()
    print(f"Saved combined workbook: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
