"""
Compare VTC6 parameter distributions for simulations that produce long
discharge curves versus the full prior simulation population.

Run from:
    project/src/data/data_processing2/

Expected simulation dataset:
    models/Full_simulations/dataset_VTC6_full_curves.pt

The dataset contains:
    theta: (N, 11) prior-normalized parameter draws used by SBI
    x:     (N, 1000, 2) [time_s, voltage_V] curves, padded with NaN

The script:
1. Determines each simulation's actual terminal time.
2. Separates usable simulations from failed/empty simulations.
3. Compares parameter distributions for:
       all usable simulations
       t_end > 0.90 t_typ
       t_end > 0.95 t_typ
       t_end > 0.99 t_typ
       t_end >= 1.00 t_typ
       t_end > 1.02 t_typ
4. Reports Pearson and Spearman correlation between each parameter and
   terminal time.
5. Reports long-vs-short effect sizes and distribution statistics.
6. Saves CSVs suitable for further analysis.

No simulations are run and the source dataset is not modified.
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
print("Project ROOT: ", PROJECT_ROOT)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SIMULATION_FILE = (
    PROJECT_ROOT
    / "models"
    / "Full_simulations"
    / "dataset_VTC6_full_curves.pt"
)

PARAMETER_MODULE = "project.src.simulation.parameters.parameter_VTC6"

Q_RATED_AH = 3.0
CURRENT_A = 0.6
T_TYP_S = 3600.0 * Q_RATED_AH / abs(CURRENT_A)

THRESHOLDS = {
    "gt_0.90_ttyp": 0.90,
    "gt_0.95_ttyp": 0.95,
    "gt_0.99_ttyp": 0.99,
    "ge_1.00_ttyp": 1.00,
    "gt_1.02_ttyp": 1.02,
}

OUTPUT_DIR = Path("./vtc6_parameter_duration_analysis")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_parameter_definition():
    """
    Load parameter names, bounds and log flags in the SAME positional order
    used by generate_simulations.py.

    The VTC6 parameter module's params_log_flag does not necessarily use
    exactly the same dictionary keys as params_log. The simulation generator
    itself uses list(params_log.values())[j] and
    list(params_log_flag.values())[j], so this diagnostic must reproduce that
    convention rather than indexing params_log_flag by parameter name.
    """
    import importlib

    module = importlib.import_module(
        "src.simulation.parameters.parameter_VTC6"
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
            f"Expected 11 VTC6 parameters in params_log, got {len(names)}: {names}"
        )

    if len(flags) < len(names):
        raise ValueError(
            "VTC6 params_log_flag has fewer entries than params_log: "
            f"{len(flags)} vs {len(names)}. "
            "This would not be compatible with the simulation generator."
        )
    if len(flags) > len(names):
        print(
            f"Warning: params_log_flag has {len(flags)} entries for "
            f"{len(names)} parameters; using the first {len(names)}, "
            "matching generate_simulations.py."
        )

    # Match generate_simulations.py exactly: flags are selected by position,
    # not by parameter-name lookup.
    log_flags = np.asarray(flags[:len(names)], dtype=int)

    print("\nParameter definition used by simulation:")
    for i, (name, lo, hi, flag) in enumerate(
        zip(names, prior_min, prior_max, log_flags)
    ):
        print(
            f"  {i:2d}: {name:45s} "
            f"prior=[{lo:.6g}, {hi:.6g}] log10={flag}"
        )

    return names, prior_min, prior_max, log_flags

def load_dataset():
    if not SIMULATION_FILE.exists():
        raise FileNotFoundError(
            f"Simulation dataset not found:\n{SIMULATION_FILE}"
        )

    try:
        loaded = torch.load(
            SIMULATION_FILE,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        # Compatibility with older PyTorch.
        loaded = torch.load(
            SIMULATION_FILE,
            map_location="cpu",
        )

    if not isinstance(loaded, (tuple, list)) or len(loaded) != 2:
        raise ValueError(
            "Expected dataset to contain (theta, x)."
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
            f"Expected theta shape (N, 11), got {theta.shape}"
        )

    if curves.ndim != 3 or curves.shape[2] != 2:
        raise ValueError(
            f"Expected curve shape (N, n_points, 2), got {curves.shape}"
        )

    return theta, curves


# ---------------------------------------------------------------------------
# Duration extraction
# ---------------------------------------------------------------------------

def terminal_times(curves):
    """
    Determine terminal time from the last finite time value.

    The simulation writer pads early-terminated curves with NaN, so this
    distinguishes normal early voltage termination from failed/empty curves.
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
    Convert prior-normalized theta to the parameter coordinates used by the
    simulator.

    The generated simulation script samples theta in BoxUniform coordinates
    given by params_log. For log-flagged parameters, the simulator then applies
    10**theta before passing the values to params_setting().
    """
    normalized = (theta - prior_min) / (prior_max - prior_min)

    physical_log_coordinates = theta.copy()

    physical = theta.copy()
    for j, flag in enumerate(log_flags):
        if flag == 1:
            physical[:, j] = 10.0 ** physical_log_coordinates[:, j]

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
    """
    Cohen's d using pooled standard deviation.
    """
    if not all(np.isfinite([mean_a, std_a, mean_b, std_b])):
        return np.nan

    pooled = np.sqrt(
        max(
            0.0,
            (
                (std_a ** 2)
                + (std_b ** 2)
            )
            / 2.0,
        )
    )

    if pooled == 0:
        return np.nan

    return float((mean_a - mean_b) / pooled)


def make_parameter_summary(
    names,
    normalized,
    physical,
    end_time,
    usable,
):
    rows = []

    all_mask = usable
    long_masks = {
        label: usable & (end_time / T_TYP_S >= threshold)
        for label, threshold in THRESHOLDS.items()
    }

    # Correlation with terminal time among all usable simulations.
    for j, name in enumerate(names):
        pearson_r, pearson_p = safe_pearson(
            normalized[usable, j],
            end_time[usable] / T_TYP_S,
        )
        spearman_r, spearman_p = safe_spearman(
            normalized[usable, j],
            end_time[usable] / T_TYP_S,
        )

        row = {
            "parameter": name,
            "all_n": int(all_mask.sum()),
            "all_norm_mean": float(np.mean(normalized[all_mask, j])),
            "all_norm_median": float(np.median(normalized[all_mask, j])),
            "all_norm_std": float(np.std(normalized[all_mask, j])),
            "all_physical_mean": float(np.mean(physical[all_mask, j])),
            "all_physical_median": float(np.median(physical[all_mask, j])),
            "pearson_r_vs_end_t": pearson_r,
            "pearson_p_vs_end_t": pearson_p,
            "spearman_r_vs_end_t": spearman_r,
            "spearman_p_vs_end_t": spearman_p,
        }

        for label, mask in long_masks.items():
            if mask.sum() == 0:
                row[f"{label}_n"] = 0
                row[f"{label}_norm_mean"] = np.nan
                row[f"{label}_norm_median"] = np.nan
                row[f"{label}_norm_std"] = np.nan
                row[f"{label}_physical_mean"] = np.nan
                row[f"{label}_physical_median"] = np.nan
                row[f"{label}_effect_vs_all"] = np.nan
                row[f"{label}_ks_vs_short_stat"] = np.nan
                row[f"{label}_ks_vs_short_p"] = np.nan
                continue

            long_values = normalized[mask, j]
            short_mask = usable & ~mask
            short_values = normalized[short_mask, j]

            row[f"{label}_n"] = int(mask.sum())
            row[f"{label}_norm_mean"] = float(np.mean(long_values))
            row[f"{label}_norm_median"] = float(np.median(long_values))
            row[f"{label}_norm_std"] = float(np.std(long_values))
            row[f"{label}_physical_mean"] = float(
                np.mean(physical[mask, j])
            )
            row[f"{label}_physical_median"] = float(
                np.median(physical[mask, j])
            )
            row[f"{label}_effect_vs_all"] = effect_size(
                float(np.mean(long_values)),
                float(np.std(long_values)),
                float(np.mean(normalized[all_mask, j])),
                float(np.std(normalized[all_mask, j])),
            )

            ks_stat, ks_p = safe_ks(long_values, short_values)
            row[f"{label}_ks_vs_short_stat"] = ks_stat
            row[f"{label}_ks_vs_short_p"] = ks_p

        rows.append(row)

    return pd.DataFrame(rows)


def make_simulation_summary(end_time, usable):
    duration = end_time[usable] / T_TYP_S

    rows = {
        "n_total": len(end_time),
        "n_usable": int(usable.sum()),
        "n_failed": int((~usable).sum()),
        "failure_fraction": float((~usable).mean()),
        "duration_median_ttyp": float(np.median(duration)),
        "duration_mean_ttyp": float(np.mean(duration)),
        "duration_p90_ttyp": float(np.quantile(duration, 0.90)),
        "duration_p95_ttyp": float(np.quantile(duration, 0.95)),
        "duration_p99_ttyp": float(np.quantile(duration, 0.99)),
        "duration_max_ttyp": float(np.max(duration)),
    }

    for label, threshold in THRESHOLDS.items():
        rows[f"n_{label}"] = int(
            np.sum(duration >= threshold)
        )
        rows[f"fraction_{label}"] = float(
            np.mean(duration >= threshold)
        )

    return pd.DataFrame([rows])


def make_long_parameter_table(
    names,
    normalized,
    physical,
    end_time,
    usable,
):
    """
    One row per simulation in the useful long-tail region, making it easy to
    inspect the actual parameter combinations that produce long curves.
    """
    mask = usable & (end_time / T_TYP_S >= 0.90)

    data = {
        "simulation_index": np.flatnonzero(mask),
        "end_time_s": end_time[mask],
        "end_time_over_t_typ": end_time[mask] / T_TYP_S,
    }

    for j, name in enumerate(names):
        safe_name = name.replace(" ", "_").replace("/", "_")
        data[f"{safe_name}_normalized"] = normalized[mask, j]
        data[f"{safe_name}_physical"] = physical[mask, j]

    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("VTC6 simulation parameter-duration analysis")
    print("=" * 60)
    print(f"Simulation dataset: {SIMULATION_FILE}")
    print(f"t_typ:              {T_TYP_S:.1f} s")
    print()

    names, prior_min, prior_max, log_flags = load_parameter_definition()
    theta, curves = load_dataset()

    end_time = terminal_times(curves)
    usable = np.isfinite(end_time) & (end_time > 0)

    normalized, physical = reconstruct_physical_parameters(
        theta,
        prior_min,
        prior_max,
        log_flags,
    )

    sim_summary = make_simulation_summary(
        end_time,
        usable,
    )

    parameter_summary = make_parameter_summary(
        names,
        normalized,
        physical,
        end_time,
        usable,
    )

    long_table = make_long_parameter_table(
        names,
        normalized,
        physical,
        end_time,
        usable,
    )

    sim_summary.to_csv(
        OUTPUT_DIR / "simulation_duration_summary.csv",
        index=False,
    )

    parameter_summary.to_csv(
        OUTPUT_DIR / "parameter_duration_comparison.csv",
        index=False,
    )

    long_table.to_csv(
        OUTPUT_DIR / "long_simulation_parameters.csv",
        index=False,
    )

    # A compact console report focused on the thresholds most useful for
    # diagnosing the VTC6 support problem.
    print("=== Simulation duration ===")
    print(sim_summary.to_string(index=False))

    print()
    print("=== Parameter correlation with terminal duration ===")
    print(
        parameter_summary[
            [
                "parameter",
                "pearson_r_vs_end_t",
                "pearson_p_vs_end_t",
                "spearman_r_vs_end_t",
                "spearman_p_vs_end_t",
            ]
        ].sort_values(
            "spearman_r_vs_end_t",
            key=lambda s: s.abs(),
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4g}",
        )
    )

    print()
    print("=== Parameters most different in simulations reaching >= 0.90 t_typ ===")
    cols = [
        "parameter",
        "gt_0.90_ttyp_n",
        "gt_0.90_ttyp_norm_mean",
        "all_norm_mean",
        "gt_0.90_ttyp_effect_vs_all",
        "gt_0.90_ttyp_ks_vs_short_p",
    ]
    print(
        parameter_summary.loc[
            parameter_summary["gt_0.90_ttyp_n"] > 0,
            cols,
        ].sort_values(
            "gt_0.90_ttyp_effect_vs_all",
            key=lambda s: s.abs(),
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4g}",
        )
    )

    print()
    print("=== Long simulations ===")
    print(f"Usable simulations >= 0.90 t_typ: {len(long_table)}")
    if not long_table.empty:
        print(long_table.to_string(index=False))

    print()
    print(f"Outputs: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
