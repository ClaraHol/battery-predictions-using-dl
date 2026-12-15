#!/usr/bin/env python3
"""
Check experimental prior support for the NEW capacity-supported pilot
simulations only: VTC6, VTC5A, and PA.

No simulations are run.

For each chemistry this script:
  1. Loads the 5k capacity-pilot full-curve dataset.
  2. Extracts t_end / t_typ for every usable simulation.
  3. Loads the currently available experimental RPT curves.
  4. Computes the empirical percentile of each experiment in the NEW pilot
     simulation distribution.
  5. Reports the number/fraction of simulations below and above each
     experiment and whether any experiments fall outside the simulated range.
  6. Writes the same core workbook sheets as the all-chemistry support script,
     making direct comparison straightforward.

Pilot simulation files expected at:
    models/Full_simulations/pilot_capacity_prior/
        dataset_VTC6_capacity_pilot_full_curves.pt
        dataset_VTC5A_capacity_pilot_full_curves.pt
        dataset_PA_capacity_pilot_full_curves.pt

Experimental mappings:
    VTC6 -> processed_data/vtc6
    VTC5A -> processed_data/vtc5a
    PA -> processed_data/pouch_cells/PA-b1, PA-b2, PA-b3

PA support will automatically use whichever of PA-b1/b2/b3 currently contain
*_all_curves.parquet outputs. Empty directories simply contribute no curves.

Output:
    capacity_pilot_prior_support_analysis.xlsx
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Paths and chemistry configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SIMULATION_DIR = (
    PROJECT_ROOT / "models" / "Full_simulations" / "pilot_capacity_prior"
)
EXPERIMENTAL_ROOT = Path("/work3/s214728/battery-predictions/processed_data")

CHEMISTRY_CONFIG = {
    "VTC6": {
        "parameter_module": "src.simulation.parameters.parameter_VTC6_pilot",
        "Q_rated_Ah": 3.0,
        "current_A": 0.6,
        "experimental_aliases": ["vtc6"],
    },
    "VTC5A": {
        "parameter_module": "src.simulation.parameters.parameter_VTC5A_pilot",
        "Q_rated_Ah": 2.5,
        "current_A": 2.5,
        "experimental_aliases": ["vtc5a"],
    },
    "PA": {
        "parameter_module": "src.simulation.parameters.parameter_PA_pilot",
        "Q_rated_Ah": 74.273,
        "current_A": 24.33,
        "experimental_aliases": ["pa"],
    },
}

# Leave empty to use recursive discovery. Exact paths can be supplied here
# when the processed-data locations differ from the standard project layout.
EXPERIMENTAL_DIRS = {
    "VTC6": [
        EXPERIMENTAL_ROOT / "vtc6",
    ],
    "VTC5A": [
        EXPERIMENTAL_ROOT / "vtc5a",
    ],
    "PA": [
        EXPERIMENTAL_ROOT / "pouch_cells" / "PA-b1",
        EXPERIMENTAL_ROOT / "pouch_cells" / "PA-b2",
        EXPERIMENTAL_ROOT / "pouch_cells" / "PA-b3",
    ],
}


OUTPUT_FILE = PROJECT_ROOT / "capacity_pilot_prior_support_analysis.xlsx"
SEC_PER_HOUR = 3600.0

# Duration bands are expressed as t_end / t_typ.
DURATION_BANDS = [
    ("lt_0.80", -np.inf, 0.80),
    ("0.80_to_0.90", 0.80, 0.90),
    ("0.90_to_1.00", 0.90, 1.00),
    ("1.00_to_1.10", 1.00, 1.10),
    ("1.10_to_1.20", 1.10, 1.20),
    ("ge_1.20", 1.20, np.inf),
]


# ---------------------------------------------------------------------------
# Loading utilities
# ---------------------------------------------------------------------------

def load_simulation_dataset(chemistry):
    path = (
        SIMULATION_DIR
        / f"dataset_{chemistry}_capacity_pilot_full_curves.pt"
    )
    if not path.exists():
        raise FileNotFoundError(f"Simulation dataset not found: {path}")

    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        loaded = torch.load(path, map_location="cpu")

    if not isinstance(loaded, (tuple, list)) or len(loaded) != 2:
        raise ValueError(f"Expected (theta, curves) in {path}")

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

    if curves.ndim != 3 or curves.shape[2] != 2:
        raise ValueError(f"{chemistry}: unexpected curve shape {curves.shape}")

    return theta, curves, path


def terminal_times(curves):
    times = curves[:, :, 0]
    finite = np.isfinite(times)
    end_time = np.full(len(times), np.nan)

    for i in np.flatnonzero(finite.any(axis=1)):
        idx = np.flatnonzero(finite[i])
        end_time[i] = times[i, idx[-1]]

    return end_time


def discover_experimental_files(chemistry):
    if chemistry not in EXPERIMENTAL_DIRS:
        return []

    candidates = []

    for root in EXPERIMENTAL_DIRS[chemistry]:
        if not root.exists():
            print(
                f"  warning: experimental directory does not exist, skipping: {root}"
            )
            continue

        candidates.extend(
            sorted(root.rglob("*_all_curves.parquet"))
        )

    unique = []
    seen = set()

    for path in candidates:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)

    return unique


def load_experimental_durations(chemistry):
    paths = discover_experimental_files(chemistry)

    # The other simulated chemistries currently have no processed experimental
    # data. Keep them in the simulation-only analysis instead of failing.
    if not paths:
        return pd.DataFrame(
            columns=[
                "chemistry",
                "cell_id",
                "curve_type",
                "experimental_t_end_s",
                "source_file",
            ]
        ), []

    rows = []

    for path in paths:
        df = pd.read_parquet(path)

        required = {"time_s", "cell_id"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(
                f"{chemistry}: missing required experimental columns "
                f"{sorted(missing)} in {path}"
            )

        if "curve_type" in df.columns:
            group_cols = ["cell_id", "curve_type"]
        else:
            group_cols = ["cell_id"]

        for keys, group in df.groupby(group_cols, sort=False):
            if not isinstance(keys, tuple):
                keys = (keys,)

            time = pd.to_numeric(
                group["time_s"],
                errors="coerce",
            ).to_numpy()

            time = time[np.isfinite(time)]
            if len(time) == 0:
                continue

            rows.append(
                {
                    "chemistry": chemistry,
                    "cell_id": keys[0],
                    "curve_type": (
                        keys[1] if len(keys) > 1 else "all"
                    ),
                    "experimental_t_end_s": float(
                        np.max(time)
                    ),
                    "source_file": str(path),
                }
            )

    if not rows:
        raise ValueError(
            f"No usable experimental curves found for {chemistry}."
        )

    return pd.DataFrame(rows), paths


# ---------------------------------------------------------------------------
# Support calculations
# ---------------------------------------------------------------------------

def empirical_percentile(simulated, observation):
    """
    Percentile of an experimental duration within the simulated distribution.

    Uses a mid-rank correction so that values outside the simulation range
    produce values close to 0 or 1 rather than exactly 0/1.
    """
    simulated = np.asarray(simulated, dtype=float)
    simulated = simulated[np.isfinite(simulated)]
    if len(simulated) == 0 or not np.isfinite(observation):
        return np.nan

    n_less = np.count_nonzero(simulated < observation)
    n_equal = np.count_nonzero(simulated == observation)
    return float((n_less + 0.5 * n_equal + 0.5) / (len(simulated) + 1.0))


def simulation_band_summary(simulated):
    rows = []
    n = len(simulated)
    for label, lo, hi in DURATION_BANDS:
        mask = (simulated >= lo) & (simulated < hi)
        rows.append(
            {
                "band": label,
                "n": int(mask.sum()),
                "fraction": float(mask.mean()) if n else np.nan,
                "lower": lo,
                "upper": hi,
            }
        )
    return pd.DataFrame(rows)


def load_parameter_definition(chemistry):
    module_name = CHEMISTRY_CONFIG[chemistry]["parameter_module"]
    module = importlib.import_module(module_name)
    return module


def make_experimental_support_rows(
    chemistry,
    experimental,
    simulated_duration,
    t_typ_s,
):
    rows = []
    sim = np.sort(simulated_duration[np.isfinite(simulated_duration)])

    for _, row in experimental.iterrows():
        ratio = row["experimental_t_end_s"] / t_typ_s
        n_below = int(np.count_nonzero(sim < ratio))
        n_above = int(np.count_nonzero(sim > ratio))
        n_equal = int(np.count_nonzero(sim == ratio))
        percentile = empirical_percentile(sim, ratio)

        rows.append(
            {
                "chemistry": chemistry,
                "prior": "capacity_pilot",
                "cell_id": row["cell_id"],
                "curve_type": row["curve_type"],
                "experimental_t_end_s": row["experimental_t_end_s"],
                "experimental_t_end_over_t_typ": ratio,
                "simulation_n": len(sim),
                "simulations_below_experiment": n_below,
                "simulations_above_experiment": n_above,
                "simulations_equal_experiment": n_equal,
                "fraction_simulations_below_experiment": (
                    n_below / len(sim) if len(sim) else np.nan
                ),
                "fraction_simulations_above_experiment": (
                    n_above / len(sim) if len(sim) else np.nan
                ),
                "empirical_simulation_percentile": percentile,
                "outside_simulation_min": bool(ratio < sim.min()),
                "outside_simulation_max": bool(ratio > sim.max()),
                "source_file": row["source_file"],
            }
        )

    return pd.DataFrame(rows)


def chemistry_summary(
    chemistry,
    simulated_duration,
    experimental_support,
    t_typ_s,
):
    sim = simulated_duration[np.isfinite(simulated_duration)]
    exp = experimental_support["experimental_t_end_over_t_typ"].to_numpy()

    summary = {
        "chemistry": chemistry,
        "prior": "capacity_pilot",
        "Q_rated_Ah": CHEMISTRY_CONFIG[chemistry]["Q_rated_Ah"],
        "current_A": CHEMISTRY_CONFIG[chemistry]["current_A"],
        "t_typ_s": t_typ_s,
        "simulation_n": len(sim),
        "simulation_median": float(np.median(sim)),
        "simulation_p05": float(np.quantile(sim, 0.05)),
        "simulation_p25": float(np.quantile(sim, 0.25)),
        "simulation_p75": float(np.quantile(sim, 0.75)),
        "simulation_p95": float(np.quantile(sim, 0.95)),
        "simulation_min": float(np.min(sim)),
        "simulation_max": float(np.max(sim)),
        "simulation_fraction_lt_1": float(np.mean(sim < 1.0)),
        "simulation_fraction_ge_1": float(np.mean(sim >= 1.0)),
        "simulation_fraction_0.9_to_1.1": float(
            np.mean((sim >= 0.9) & (sim <= 1.1))
        ),
        "simulation_fraction_0.8_to_1.2": float(
            np.mean((sim >= 0.8) & (sim <= 1.2))
        ),
        "experimental_n": len(exp),
        "experimental_median": float(np.median(exp)),
        "experimental_min": float(np.min(exp)),
        "experimental_max": float(np.max(exp)),
        "experimental_median_sim_percentile": float(
            np.median(
                experimental_support["empirical_simulation_percentile"].to_numpy()
            )
        ),
        "experimental_min_sim_percentile": float(
            np.min(
                experimental_support["empirical_simulation_percentile"].to_numpy()
            )
        ),
        "experimental_max_sim_percentile": float(
            np.max(
                experimental_support["empirical_simulation_percentile"].to_numpy()
            )
        ),
        "n_experimental_outside_simulation_range": int(
            np.sum(
                experimental_support["outside_simulation_min"].to_numpy()
                | experimental_support["outside_simulation_max"].to_numpy()
            )
        ),
        "fraction_experimental_outside_simulation_range": float(
            np.mean(
                experimental_support["outside_simulation_min"].to_numpy()
                | experimental_support["outside_simulation_max"].to_numpy()
            )
        ),
    }

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 78)
    print("Capacity-pilot prior support analysis: VTC6, VTC5A, PA")
    print("=" * 78)
    print(f"Project root:       {PROJECT_ROOT}")
    print(f"Simulation dir:     {SIMULATION_DIR}")
    print(f"Experimental root:  {EXPERIMENTAL_ROOT}")
    print(f"Output:             {OUTPUT_FILE}")
    print()

    summary_rows = []
    band_rows = []
    experimental_rows = []
    simulation_rows = []
    source_rows = []

    for chemistry, config in CHEMISTRY_CONFIG.items():
        print(f"[{chemistry}]")

        _, curves, simulation_path = load_simulation_dataset(chemistry)
        end_time = terminal_times(curves)
        usable = np.isfinite(end_time) & (end_time > 0)

        t_typ_s = SEC_PER_HOUR * config["Q_rated_Ah"] / abs(config["current_A"])
        simulated_duration = end_time[usable] / t_typ_s

        experimental, experimental_paths = load_experimental_durations(chemistry)
        support = make_experimental_support_rows(
            chemistry,
            experimental,
            simulated_duration,
            t_typ_s,
        )

        if support.empty:
            summary = {
                "chemistry": chemistry,
                "prior": "capacity_pilot",
                "Q_rated_Ah": config["Q_rated_Ah"],
                "current_A": config["current_A"],
                "t_typ_s": t_typ_s,
                "simulation_n": len(simulated_duration),
                "simulation_median": float(np.median(simulated_duration)),
                "simulation_p05": float(np.quantile(simulated_duration, 0.05)),
                "simulation_p25": float(np.quantile(simulated_duration, 0.25)),
                "simulation_p75": float(np.quantile(simulated_duration, 0.75)),
                "simulation_p95": float(np.quantile(simulated_duration, 0.95)),
                "simulation_min": float(np.min(simulated_duration)),
                "simulation_max": float(np.max(simulated_duration)),
                "simulation_fraction_lt_1": float(np.mean(simulated_duration < 1.0)),
                "simulation_fraction_ge_1": float(np.mean(simulated_duration >= 1.0)),
                "simulation_fraction_0.9_to_1.1": float(
                    np.mean(
                        (simulated_duration >= 0.9)
                        & (simulated_duration <= 1.1)
                    )
                ),
                "simulation_fraction_0.8_to_1.2": float(
                    np.mean(
                        (simulated_duration >= 0.8)
                        & (simulated_duration <= 1.2)
                    )
                ),
                "experimental_n": 0,
                "experimental_median": np.nan,
                "experimental_min": np.nan,
                "experimental_max": np.nan,
                "experimental_median_sim_percentile": np.nan,
                "experimental_min_sim_percentile": np.nan,
                "experimental_max_sim_percentile": np.nan,
                "n_experimental_outside_simulation_range": np.nan,
                "fraction_experimental_outside_simulation_range": np.nan,
            }
        else:
            summary = chemistry_summary(
                chemistry,
                simulated_duration,
                support,
                t_typ_s,
            )

        bands = simulation_band_summary(simulated_duration)
        bands.insert(0, "prior", "capacity_pilot")
        bands.insert(0, "chemistry", chemistry)

        # Keep a compact simulation-level table rather than the full voltage
        # curves. This is enough to reproduce all support statistics.
        sim_table = pd.DataFrame(
            {
                "chemistry": chemistry,
                "prior": "capacity_pilot",
                "simulation_index": np.flatnonzero(usable),
                "t_end_s": end_time[usable],
                "t_end_over_t_typ": simulated_duration,
            }
        )

        summary_rows.append(summary)
        band_rows.append(bands)
        experimental_rows.append(support)
        simulation_rows.append(sim_table)
        source_rows.append(
            {
                "chemistry": chemistry,
                "prior": "capacity_pilot",
                "simulation_file": str(simulation_path),
                "experimental_files": (
                    "; ".join(str(p) for p in experimental_paths)
                    if experimental_paths
                    else ""
                ),
                "n_sim_total": len(end_time),
                "n_sim_usable": int(usable.sum()),
                "n_sim_failed": int((~usable).sum()),
                "n_experimental_curves": len(experimental),
            }
        )

        print(
            f"  simulations: {usable.sum()}/{len(usable)} usable; "
            f"median={np.median(simulated_duration):.3f}; "
            f"P(>=1)={np.mean(simulated_duration >= 1):.4f}"
        )
        if support.empty:
            print("  experiments: not available")
        else:
            print(
                f"  experiments: {len(support)} curves; "
                f"median percentile="
                f"{np.median(support['empirical_simulation_percentile']):.4f}; "
                f"outside range="
                f"{support['outside_simulation_min'].sum() + support['outside_simulation_max'].sum()}"
            )
        print()

    summary_df = pd.DataFrame(summary_rows)
    band_df = pd.concat(band_rows, ignore_index=True)
    experimental_df = pd.concat(experimental_rows, ignore_index=True)
    simulation_df = pd.concat(simulation_rows, ignore_index=True)
    sources_df = pd.DataFrame(source_rows)

    # Sort by chemistry for easy comparison.
    order = list(CHEMISTRY_CONFIG.keys())
    categorical = pd.CategoricalDtype(order, ordered=True)
    for df in [summary_df, band_df, experimental_df, simulation_df, sources_df]:
        if "chemistry" in df.columns:
            df["chemistry"] = df["chemistry"].astype(categorical)
            df.sort_values("chemistry", inplace=True)

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="chemistry_summary", index=False)
        band_df.to_excel(writer, sheet_name="simulation_duration_bands", index=False)
        experimental_df.to_excel(
            writer,
            sheet_name="experimental_support",
            index=False,
        )
        simulation_df.to_excel(
            writer,
            sheet_name="simulation_durations",
            index=False,
        )
        sources_df.to_excel(writer, sheet_name="source_files", index=False)

    print("Saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
