"""
Compare simulation duration and parameter distributions across all chemistry
full-curve simulation datasets.

Run from:
    project/src/data/data_processing2/

Expected simulation datasets:
    models/Full_simulations/dataset_<CHEMISTRY>_full_curves.pt

The script analyzes the full-curve datasets for all chemistries used by the
simulation generator:
    25R, HG2, M1A, MJ1, PA, PBC, PD, VTC5A, VTC6

For each chemistry it:
1. Determines each simulation's actual terminal time.
2. Separates usable simulations from failed/empty simulations.
3. Calculates the fraction of usable simulations reaching t_typ, as well as
   the same 0.90/0.95/0.99/1.00/1.02 t_typ thresholds used in the VTC6
   analysis.
4. Reports Pearson and Spearman correlation between each parameter and
   terminal time.
5. Compares parameter distributions for long simulations against the full
   usable population using normalized-prior means/medians, Cohen's d and KS
   tests.
6. Records the actual parameter values for simulations reaching >= 0.90 t_typ.

All chemistry results are COMBINED. No per-chemistry result files are written.
The script writes three combined CSV files and one Excel workbook containing
all three result tables.

No simulations are run and the source datasets are not modified.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from scipy.stats import pearsonr, spearmanr, ks_2samp
except ImportError as exc:
    raise ImportError(
        "scipy is required for Pearson/Spearman correlations and KS tests."
    ) from exc


# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
print("Project ROOT:", PROJECT_ROOT)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# These are the same chemistry settings used by generate_simulations.py.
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

THRESHOLDS = {
    "gt_0.90_ttyp": 0.90,
    "gt_0.95_ttyp": 0.95,
    "gt_0.99_ttyp": 0.99,
    "ge_1.00_ttyp": 1.00,
    "gt_1.02_ttyp": 1.02,
}

SIMULATION_DIR = PROJECT_ROOT / "models" / "Full_simulations"
OUTPUT_DIR = PROJECT_ROOT / "all_chemistries_parameter_duration_analysis"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_parameter_definition(chemistry: str):
    """
    Load parameter names, bounds and log flags in the SAME positional order
    used by generate_simulations.py.

    The simulation generator uses list(params_log.values())[j] and
    list(params_log_flag.values())[j], so the flags are matched by position,
    not by parameter name.
    """
    module = importlib.import_module(
        f"src.simulation.parameters.parameter_{chemistry}"
    )

    params_log = module.params_log
    params_log_flag = module.params_log_flag

    names = list(params_log.keys())
    prior_min = np.asarray(
        [bounds[0] for bounds in params_log.values()],
        dtype=float,
    )
    prior_max = np.asarray(
        [bounds[1] for bounds in params_log.values()],
        dtype=float,
    )
    flags = list(params_log_flag.values())

    if len(names) != 11:
        raise ValueError(
            f"{chemistry}: expected 11 parameters in params_log, "
            f"got {len(names)}: {names}"
        )

    if len(flags) < len(names):
        raise ValueError(
            f"{chemistry}: params_log_flag has fewer entries than params_log: "
            f"{len(flags)} vs {len(names)}"
        )

    log_flags = np.asarray(flags[:len(names)], dtype=int)

    return names, prior_min, prior_max, log_flags


def load_dataset(chemistry: str):
    simulation_file = (
        SIMULATION_DIR / f"dataset_{chemistry}_full_curves.pt"
    )

    if not simulation_file.exists():
        raise FileNotFoundError(
            f"Simulation dataset not found for {chemistry}:\n{simulation_file}"
        )

    try:
        loaded = torch.load(
            simulation_file,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        loaded = torch.load(
            simulation_file,
            map_location="cpu",
        )

    if not isinstance(loaded, (tuple, list)) or len(loaded) != 2:
        raise ValueError(
            f"{chemistry}: expected dataset to contain (theta, x)."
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
            f"{chemistry}: expected curve shape (N, n_points, 2), "
            f"got {curves.shape}"
        )

    return theta, curves, simulation_file


# ---------------------------------------------------------------------------
# Duration extraction
# ---------------------------------------------------------------------------

def terminal_times(curves):
    """
    Determine terminal time from the last finite time value.

    Full-curve simulation output is padded with NaN after early termination.
    """
    times = curves[:, :, 0]
    finite = np.isfinite(times)
    has_time = finite.any(axis=1)

    end_time = np.full(len(times), np.nan, dtype=float)

    for i in np.flatnonzero(has_time):
        end_time[i] = times[i, np.flatnonzero(finite[i])[-1]]

    return end_time


def reconstruct_physical_parameters(theta, prior_min, prior_max, log_flags):
    """
    Convert theta into normalized-prior coordinates and simulator physical
    coordinates, matching generate_simulations.py.
    """
    prior_width = prior_max - prior_min
    if np.any(prior_width <= 0):
        raise ValueError("Invalid prior with non-positive parameter width.")

    normalized = (theta - prior_min) / prior_width

    physical = theta.copy()
    for j, flag in enumerate(log_flags):
        if flag == 1:
            physical[:, j] = 10.0 ** theta[:, j]

    return normalized, physical


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def safe_pearson(x, y):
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


def safe_ks(x, y):
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan

    result = ks_2samp(x, y)
    return float(result.statistic), float(result.pvalue)


def effect_size(mean_a, std_a, mean_b, std_b):
    """Cohen's d using the equal-weight pooled standard deviation."""
    if not all(np.isfinite([mean_a, std_a, mean_b, std_b])):
        return np.nan

    pooled = np.sqrt(
        max(0.0, (std_a**2 + std_b**2) / 2.0)
    )

    if pooled == 0:
        return np.nan

    return float((mean_a - mean_b) / pooled)


# ---------------------------------------------------------------------------
# Per-chemistry analysis
# ---------------------------------------------------------------------------

def analyze_chemistry(chemistry: str):
    config = CHEMISTRY_CONFIG[chemistry]
    q_rated = config["Q_rated"]
    current = config["current"]
    t_typ = 3600.0 * q_rated / abs(current)

    names, prior_min, prior_max, log_flags = load_parameter_definition(
        chemistry
    )
    theta, curves, simulation_file = load_dataset(chemistry)

    end_time = terminal_times(curves)
    usable = np.isfinite(end_time) & (end_time > 0)
    duration = end_time / t_typ

    normalized, physical = reconstruct_physical_parameters(
        theta,
        prior_min,
        prior_max,
        log_flags,
    )

    # ------------------------------------------------------------------
    # Duration summary: one row per chemistry.
    # ------------------------------------------------------------------
    usable_duration = duration[usable]

    summary = {
        "chemistry": chemistry,
        "dataset": str(simulation_file),
        "q_rated_Ah": q_rated,
        "current_A": current,
        "t_typ_s": t_typ,
        "n_total": len(theta),
        "n_usable": int(usable.sum()),
        "n_failed": int((~usable).sum()),
        "failure_fraction": float((~usable).mean()),
    }

    if len(usable_duration) > 0:
        summary.update(
            {
                "duration_mean_ttyp": float(np.mean(usable_duration)),
                "duration_median_ttyp": float(np.median(usable_duration)),
                "duration_p90_ttyp": float(np.quantile(usable_duration, 0.90)),
                "duration_p95_ttyp": float(np.quantile(usable_duration, 0.95)),
                "duration_p99_ttyp": float(np.quantile(usable_duration, 0.99)),
                "duration_max_ttyp": float(np.max(usable_duration)),
            }
        )
    else:
        summary.update(
            {
                "duration_mean_ttyp": np.nan,
                "duration_median_ttyp": np.nan,
                "duration_p90_ttyp": np.nan,
                "duration_p95_ttyp": np.nan,
                "duration_p99_ttyp": np.nan,
                "duration_max_ttyp": np.nan,
            }
        )

    for label, threshold in THRESHOLDS.items():
        threshold_mask = usable & (duration >= threshold)
        summary[f"n_{label}"] = int(threshold_mask.sum())
        summary[f"fraction_{label}"] = (
            float(threshold_mask.sum() / usable.sum())
            if usable.sum() > 0
            else np.nan
        )
        summary[f"fraction_total_{label}"] = float(
            threshold_mask.sum() / len(theta)
        )

    # ------------------------------------------------------------------
    # Parameter comparison: one row per chemistry x parameter.
    # ------------------------------------------------------------------
    parameter_rows = []

    for j, name in enumerate(names):
        pearson_r, pearson_p = safe_pearson(
            normalized[usable, j],
            duration[usable],
        )
        spearman_r, spearman_p = safe_spearman(
            normalized[usable, j],
            duration[usable],
        )

        all_values = normalized[usable, j]

        base_row = {
            "chemistry": chemistry,
            "parameter_index": j,
            "parameter": name,
            "all_n": int(usable.sum()),
            "all_norm_mean": float(np.mean(all_values)),
            "all_norm_median": float(np.median(all_values)),
            "all_norm_std": float(np.std(all_values)),
            "all_physical_mean": float(np.mean(physical[usable, j])),
            "all_physical_median": float(np.median(physical[usable, j])),
            "pearson_r_vs_end_t": pearson_r,
            "pearson_p_vs_end_t": pearson_p,
            "spearman_r_vs_end_t": spearman_r,
            "spearman_p_vs_end_t": spearman_p,
        }

        for label, threshold in THRESHOLDS.items():
            long_mask = usable & (duration >= threshold)
            short_mask = usable & ~long_mask

            if long_mask.sum() == 0:
                base_row[f"{label}_n"] = 0
                base_row[f"{label}_norm_mean"] = np.nan
                base_row[f"{label}_norm_median"] = np.nan
                base_row[f"{label}_norm_std"] = np.nan
                base_row[f"{label}_physical_mean"] = np.nan
                base_row[f"{label}_physical_median"] = np.nan
                base_row[f"{label}_effect_vs_all"] = np.nan
                base_row[f"{label}_ks_vs_short_stat"] = np.nan
                base_row[f"{label}_ks_vs_short_p"] = np.nan
                continue

            long_values = normalized[long_mask, j]
            short_values = normalized[short_mask, j]

            ks_stat, ks_p = safe_ks(long_values, short_values)

            base_row[f"{label}_n"] = int(long_mask.sum())
            base_row[f"{label}_norm_mean"] = float(np.mean(long_values))
            base_row[f"{label}_norm_median"] = float(np.median(long_values))
            base_row[f"{label}_norm_std"] = float(np.std(long_values))
            base_row[f"{label}_physical_mean"] = float(
                np.mean(physical[long_mask, j])
            )
            base_row[f"{label}_physical_median"] = float(
                np.median(physical[long_mask, j])
            )
            base_row[f"{label}_effect_vs_all"] = effect_size(
                float(np.mean(long_values)),
                float(np.std(long_values)),
                float(np.mean(all_values)),
                float(np.std(all_values)),
            )
            base_row[f"{label}_ks_vs_short_stat"] = ks_stat
            base_row[f"{label}_ks_vs_short_p"] = ks_p

        parameter_rows.append(base_row)

    # ------------------------------------------------------------------
    # Long-tail table: one row per simulation reaching >= 0.90 t_typ.
    # ------------------------------------------------------------------
    long_mask = usable & (duration >= 0.90)
    long_data = {
        "chemistry": np.full(long_mask.sum(), chemistry, dtype=object),
        "simulation_index": np.flatnonzero(long_mask),
        "end_time_s": end_time[long_mask],
        "end_time_over_t_typ": duration[long_mask],
    }

    for j, name in enumerate(names):
        safe_name = (
            name.replace(" ", "_")
            .replace("/", "_")
            .replace("[", "")
            .replace("]", "")
            .replace(".", "")
        )
        long_data[f"{safe_name}_normalized"] = normalized[long_mask, j]
        long_data[f"{safe_name}_physical"] = physical[long_mask, j]

    return (
        pd.DataFrame([summary]),
        pd.DataFrame(parameter_rows),
        pd.DataFrame(long_data),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("All-chemistry simulation parameter-duration analysis")
    print("=" * 70)

    summary_frames = []
    parameter_frames = []
    long_frames = []
    failed_chemistries = []

    for chemistry in CHEMISTRY_CONFIG:
        print(f"\n{'-' * 70}\n{chemistry}")
        try:
            summary, parameter_summary, long_table = analyze_chemistry(
                chemistry
            )
        except Exception as exc:
            failed_chemistries.append(
                {"chemistry": chemistry, "error": f"{type(exc).__name__}: {exc}"}
            )
            print(f"ERROR: {exc}")
            continue

        summary_frames.append(summary)
        parameter_frames.append(parameter_summary)
        long_frames.append(long_table)

        row = summary.iloc[0]
        print(
            f"n={int(row['n_total'])}, usable={int(row['n_usable'])}, "
            f"failed={int(row['n_failed'])}, "
            f"median={row['duration_median_ttyp']:.3f} t_typ, "
            f">=1.00 t_typ={row['fraction_ge_1.00_ttyp']:.3%}"
        )

    if not summary_frames:
        raise RuntimeError("No chemistry datasets could be analyzed.")

    simulation_summary = pd.concat(summary_frames, ignore_index=True)
    parameter_comparison = pd.concat(parameter_frames, ignore_index=True)
    long_simulation_parameters = (
        pd.concat(long_frames, ignore_index=True)
        if long_frames
        else pd.DataFrame()
    )

    failed_df = pd.DataFrame(failed_chemistries)

    # Combined CSVs. No per-chemistry output files are created.
    simulation_summary_path = (
        OUTPUT_DIR / "all_chemistries_simulation_duration_summary.csv"
    )
    parameter_comparison_path = (
        OUTPUT_DIR / "all_chemistries_parameter_duration_comparison.csv"
    )
    long_parameters_path = (
        OUTPUT_DIR / "all_chemistries_long_simulation_parameters.csv"
    )

    simulation_summary.to_csv(simulation_summary_path, index=False)
    parameter_comparison.to_csv(parameter_comparison_path, index=False)
    long_simulation_parameters.to_csv(long_parameters_path, index=False)

    # A single workbook is provided as the easiest upload/inspection format.
    workbook_path = (
        OUTPUT_DIR / "all_chemistries_parameter_duration_analysis.xlsx"
    )

    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        simulation_summary.to_excel(
            writer, sheet_name="duration_summary", index=False
        )
        parameter_comparison.to_excel(
            writer, sheet_name="parameter_comparison", index=False
        )
        long_simulation_parameters.to_excel(
            writer, sheet_name="long_simulations", index=False
        )
        if not failed_df.empty:
            failed_df.to_excel(
                writer, sheet_name="analysis_errors", index=False
            )

    # ------------------------------------------------------------------
    # Console summary focused on the question: is early stopping specific
    # to VTC6 or common across chemistries?
    # ------------------------------------------------------------------
    display_cols = [
        "chemistry",
        "n_total",
        "n_usable",
        "failure_fraction",
        "duration_median_ttyp",
        "duration_p95_ttyp",
        "duration_p99_ttyp",
        "fraction_ge_1.00_ttyp",
        "fraction_total_ge_1.00_ttyp",
    ]

    print("\n=== Cross-chemistry duration summary ===")
    print(
        simulation_summary[display_cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.4g}",
        )
    )

    print("\n=== Parameter correlations with terminal duration ===")
    corr_cols = [
        "chemistry",
        "parameter",
        "pearson_r_vs_end_t",
        "spearman_r_vs_end_t",
    ]
    print(
        parameter_comparison[corr_cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.4g}",
        )
    )

    print("\n=== Output files ===")
    print(simulation_summary_path.resolve())
    print(parameter_comparison_path.resolve())
    print(long_parameters_path.resolve())
    print(workbook_path.resolve())

    if not failed_df.empty:
        print("\n=== Chemistry analysis errors ===")
        print(failed_df.to_string(index=False))


if __name__ == "__main__":
    main()
