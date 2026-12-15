"""
Compare the new full-curve VTC6 simulations against the processed experimental
RPT curves.

Run from:
    project/src/data/data_processing2/

The new simulation dataset contains:
    theta: (N, 11)
    x:     (N, 1000, 2) = [time_s, voltage_V]

The script performs four complementary comparisons:

1. Simulation end-time distribution relative to t_typ.
2. Experimental vs simulation end-time nearest-neighbour distances.
3. Voltage-shape nearest-neighbour distances after normalizing time by t_typ.
4. Voltage-shape nearest-neighbour distances after normalizing each curve
   by its own end time, using all usable simulations.
5. Combined curve comparison using duration + voltage-shape distance.

It also identifies the closest simulated curve for every experimental curve and
writes the pairings so individual curves can be inspected later.

Important:
- Duration and voltage shape are deliberately kept separate.
- Voltage-shape comparison uses normalized time t/t_typ and only compares the
  common interval [0, 1.0]. Curves that do not reach t/t_typ=1 are flagged.
- A second voltage-shape metric uses normalized discharge progress t/t_end,
  which removes duration completely. This helps distinguish duration mismatch
  from voltage-trajectory mismatch.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SIMULATION_FILE = Path(
    "/work3/s214728/battery-predictions/models/Full_simulations/"
    "dataset_VTC6_full_curves.pt"
)

EXPERIMENTAL_FILE = Path(
    "/work3/s214728/battery-predictions/processed_data/vtc6/"
    "vtc6_all_curves.parquet"
)

OUTPUT_DIR = Path("./vtc6_full_curve_comparison")


# ---------------------------------------------------------------------------
# VTC6 constants
# ---------------------------------------------------------------------------

Q_RATED_AH = 3.0
CURRENT_A = 0.6
T_TYP_S = 3600.0 * Q_RATED_AH / abs(CURRENT_A)

V_CUT_LB = 2.5
V_CUT_UB = 4.25

N_COMPARE_POINTS = 200

# Combined metric weights. These are diagnostic, not model-training weights.
# Duration is measured in units of t_typ; voltage is normalized to the
# simulation voltage range.
COMBINED_DURATION_WEIGHT = 1.0
COMBINED_VOLTAGE_WEIGHT = 1.0


def load_simulations():
    if not SIMULATION_FILE.exists():
        raise FileNotFoundError(f"Simulation file not found: {SIMULATION_FILE}")

    theta, curves = torch.load(SIMULATION_FILE, map_location="cpu")

    theta = theta.detach().cpu().numpy() if torch.is_tensor(theta) else np.asarray(theta)
    curves = curves.detach().cpu().numpy() if torch.is_tensor(curves) else np.asarray(curves)

    if curves.ndim != 3 or curves.shape[2] != 2:
        raise ValueError(
            f"Expected simulation curves with shape (N, points, 2), got {curves.shape}"
        )

    return np.asarray(theta), np.asarray(curves, dtype=float)


def get_simulation_curve(curve):
    time = np.asarray(curve[:, 0], dtype=float)
    voltage = np.asarray(curve[:, 1], dtype=float)

    valid = np.isfinite(time) & np.isfinite(voltage)
    time = time[valid]
    voltage = voltage[valid]

    if len(time) < 2:
        return None

    # Keep only the strictly increasing part.
    keep = np.r_[True, np.diff(time) > 0]
    time = time[keep]
    voltage = voltage[keep]

    if len(time) < 2:
        return None

    # The simulation should start at zero, but enforce this for comparison.
    time = time - time[0]

    return time, voltage


def load_experimental():
    if not EXPERIMENTAL_FILE.exists():
        raise FileNotFoundError(
            f"Experimental curve file not found: {EXPERIMENTAL_FILE}"
        )

    df = pd.read_parquet(EXPERIMENTAL_FILE)

    required = {"cell_id", "curve_type", "time_s", "voltage_V"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Experimental file missing columns: {sorted(missing)}")

    curves = []
    for (cell_id, curve_type), group in df.groupby(
        ["cell_id", "curve_type"], sort=True
    ):
        group = group.sort_values("time_s")
        time = group["time_s"].to_numpy(dtype=float)
        voltage = group["voltage_V"].to_numpy(dtype=float)

        valid = np.isfinite(time) & np.isfinite(voltage)
        time = time[valid]
        voltage = voltage[valid]

        if len(time) < 2:
            continue

        time = time - time[0]
        keep = np.r_[True, np.diff(time) > 0]
        time = time[keep]
        voltage = voltage[keep]

        if len(time) < 2:
            continue

        curves.append(
            {
                "cell_id": cell_id,
                "curve_type": curve_type,
                "time": time,
                "voltage": voltage,
            }
        )

    return curves


def end_time(time):
    return float(time[-1])


def normalized_time_shape(time, voltage, mode):
    """
    Return voltage sampled on a fixed 0..1 normalized coordinate.

    mode='typ':
        coordinate = t/t_typ. Duration is retained separately.
    mode='end':
        coordinate = t/t_end. Duration is removed completely.
    """
    if mode == "typ":
        coordinate = time / T_TYP_S
    elif mode == "end":
        if time[-1] <= 0:
            raise ValueError("Non-positive curve duration.")
        coordinate = time / time[-1]
    else:
        raise ValueError(mode)

    grid = np.linspace(0.0, 1.0, N_COMPARE_POINTS)

    # Interpolation requires coverage of the full comparison interval.
    if coordinate[-1] < 1.0:
        return None, grid

    voltage_grid = np.interp(grid, coordinate, voltage)

    # Normalize voltage using the same voltage range as the SBI observation.
    voltage_grid = (voltage_grid - V_CUT_LB) / (V_CUT_UB - V_CUT_LB)

    return voltage_grid, grid


def curve_shape_distance(a_time, a_voltage, b_time, b_voltage, mode):
    a, _ = normalized_time_shape(a_time, a_voltage, mode)
    b, _ = normalized_time_shape(b_time, b_voltage, mode)

    if a is None or b is None:
        return np.nan

    return float(np.sqrt(np.mean((a - b) ** 2)))


def build_simulation_records(sim_curves):
    records = []
    usable_curves = []

    for idx, raw in enumerate(sim_curves):
        curve = get_simulation_curve(raw)
        if curve is None:
            continue

        time, voltage = curve
        record = {
            "simulation_index": idx,
            "end_time_s": end_time(time),
            "end_time_over_t_typ": end_time(time) / T_TYP_S,
            "voltage_start_V": float(voltage[0]),
            "voltage_end_V": float(voltage[-1]),
        }

        voltage_typ, _ = normalized_time_shape(time, voltage, "typ")
        voltage_end, _ = normalized_time_shape(time, voltage, "end")

        record["reaches_t_typ"] = voltage_typ is not None
        record["reaches_full_normalized_duration"] = voltage_end is not None

        records.append(record)
        usable_curves.append((idx, time, voltage))

    return pd.DataFrame(records), usable_curves


def duration_nearest_neighbour(exp_end, sim_records):
    sim_end = sim_records["end_time_over_t_typ"].to_numpy()
    distances = np.abs(sim_end - exp_end)

    j = int(np.argmin(distances))
    return (
        float(distances[j]),
        int(sim_records.iloc[j]["simulation_index"]),
        float(sim_end[j]),
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("VTC6 full simulated-curve comparison")
    print("=" * 70)
    print(f"Simulation file:   {SIMULATION_FILE}")
    print(f"Experimental file: {EXPERIMENTAL_FILE}")
    print(f"t_typ:             {T_TYP_S:.1f} s ({T_TYP_S / 3600:.2f} h)")
    print()

    theta, sim_curves = load_simulations()
    exp_curves = load_experimental()

    print(f"Loaded simulations: {len(sim_curves)}")
    print(f"Loaded experimental curves: {len(exp_curves)}")

    sim_records, usable_sim = build_simulation_records(sim_curves)

    if sim_records.empty:
        raise RuntimeError("No usable simulation curves.")

    sim_records.to_csv(
        OUTPUT_DIR / "simulation_curve_summary.csv",
        index=False,
    )

    print()
    print("=== Simulation end-time distribution ===")
    print(
        sim_records[
            ["end_time_over_t_typ"]
        ].describe(
            percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
        ).to_string()
    )

    print()
    print(
        "Fraction simulations reaching >= t_typ: "
        f"{sim_records['reaches_t_typ'].mean():.3f}"
    )

    # -----------------------------------------------------------------------
    # Pair each experimental curve with the closest simulation.
    # -----------------------------------------------------------------------

    sim_lookup = {
        idx: (time, voltage)
        for idx, time, voltage in usable_sim
    }

    sim_end_values = sim_records["end_time_over_t_typ"].to_numpy()

    pair_rows = []

    for exp in exp_curves:
        exp_time = exp["time"]
        exp_voltage = exp["voltage"]

        exp_end = exp_time[-1] / T_TYP_S

        # Duration-only nearest simulation.
        duration_dist = np.abs(sim_end_values - exp_end)
        duration_pos = int(np.argmin(duration_dist))
        duration_sim_idx = int(
            sim_records.iloc[duration_pos]["simulation_index"]
        )

        # ---------------------------------------------------------------
        # Voltage-shape comparison 1: absolute t/t_typ coordinate.
        #
        # This is only defined when BOTH curves cover t/t_typ=1. For the
        # experimental EFC0 curves this is valid; EFC50 curves terminate
        # before t_typ and are therefore intentionally left as NaN.
        # ---------------------------------------------------------------
        eligible_typ = [
            (sim_idx, sim_time, sim_voltage)
            for sim_idx, sim_time, sim_voltage in usable_sim
            if sim_time[-1] >= T_TYP_S
        ]

        typ_distances = []
        for sim_idx, sim_time, sim_voltage in eligible_typ:
            d_typ = curve_shape_distance(
                exp_time,
                exp_voltage,
                sim_time,
                sim_voltage,
                "typ",
            )
            if np.isfinite(d_typ):
                typ_distances.append((d_typ, sim_idx))

        if typ_distances:
            typ_distance, typ_sim_idx = min(typ_distances)
        else:
            typ_distance, typ_sim_idx = np.nan, -1

        # ---------------------------------------------------------------
        # Voltage-shape comparison 2: t/t_end coordinate.
        #
        # IMPORTANT: duration is deliberately removed here. ALL usable
        # simulations are valid because every curve is normalized by its
        # own end time. This must NOT be restricted to simulations that
        # reach t_typ.
        # ---------------------------------------------------------------
        end_distances = []
        for sim_idx, sim_time, sim_voltage in usable_sim:
            d_end = curve_shape_distance(
                exp_time,
                exp_voltage,
                sim_time,
                sim_voltage,
                "end",
            )
            if np.isfinite(d_end):
                end_distances.append((d_end, sim_idx))

        if end_distances:
            end_distance, end_sim_idx = min(end_distances)
        else:
            end_distance, end_sim_idx = np.nan, -1

        # ---------------------------------------------------------------
        # Combined metric: only meaningful on the absolute t/t_typ
        # coordinate, so it requires both curves to reach t_typ.
        # ---------------------------------------------------------------
        combined_candidates = []

        for sim_idx, sim_time, sim_voltage in eligible_typ:
            shape_distance = curve_shape_distance(
                exp_time,
                exp_voltage,
                sim_time,
                sim_voltage,
                "typ",
            )

            if not np.isfinite(shape_distance):
                continue

            sim_end = sim_time[-1] / T_TYP_S
            duration_component = abs(sim_end - exp_end)

            combined = (
                COMBINED_DURATION_WEIGHT * duration_component
                + COMBINED_VOLTAGE_WEIGHT * shape_distance
            )

            combined_candidates.append((combined, sim_idx))

        if combined_candidates:
            combined_distance, combined_sim_idx = min(combined_candidates)
        else:
            combined_distance, combined_sim_idx = np.nan, -1

        duration_nn, _, duration_nn_end = duration_nearest_neighbour(
            exp_end,
            sim_records,
        )

        # Empirical percentile of the experimental duration within the full
        # simulated end-time distribution.
        duration_percentile = (
            np.searchsorted(
                sim_end_values,
                exp_end,
                side="right",
            )
            / len(sim_end_values)
            * 100.0
        )

        pair_rows.append(
            {
                "cell_id": exp["cell_id"],
                "curve_type": exp["curve_type"],
                "experimental_end_time_s": exp_time[-1],
                "experimental_end_over_t_typ": exp_end,
                "duration_nn_distance": duration_nn,
                "duration_nn_simulation_index": duration_sim_idx,
                "duration_nn_sim_end_over_t_typ": duration_nn_end,
                "experimental_duration_percentile": duration_percentile,
                "voltage_shape_typ_nn_rmse": typ_distance,
                "voltage_shape_typ_nn_simulation_index": typ_sim_idx,
                "voltage_shape_end_normalized_nn_rmse": end_distance,
                "voltage_shape_end_normalized_nn_simulation_index": end_sim_idx,
                "combined_nn_distance": combined_distance,
                "combined_nn_simulation_index": combined_sim_idx,
            }
        )

    pairs = pd.DataFrame(pair_rows)

    pairs.to_csv(
        OUTPUT_DIR / "experimental_simulation_curve_pairs.csv",
        index=False,
    )

    # -----------------------------------------------------------------------
    # Summary.
    # -----------------------------------------------------------------------

    summary_rows = []

    for curve_type, group in pairs.groupby("curve_type", sort=True):
        summary_rows.append(
            {
                "curve_type": curve_type,
                "n": len(group),
                "experimental_end_median_over_t_typ": group[
                    "experimental_end_over_t_typ"
                ].median(),
                "simulation_end_median_over_t_typ": sim_records[
                    "end_time_over_t_typ"
                ].median(),
                "duration_nn_median": group[
                    "duration_nn_distance"
                ].median(),
                "duration_nn_mean": group[
                    "duration_nn_distance"
                ].mean(),
                "experimental_duration_percentile_median": group[
                    "experimental_duration_percentile"
                ].median(),
                "experimental_duration_percentile_mean": group[
                    "experimental_duration_percentile"
                ].mean(),
                "voltage_shape_typ_nn_median_rmse": group[
                    "voltage_shape_typ_nn_rmse"
                ].median(),
                "voltage_shape_end_nn_median_rmse": group[
                    "voltage_shape_end_normalized_nn_rmse"
                ].median(),
                "combined_nn_median": group[
                    "combined_nn_distance"
                ].median(),
            }
        )

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUTPUT_DIR / "experimental_simulation_curve_summary.csv",
        index=False,
    )

    print()
    print("=== Simulation duration support ===")
    print(
        "Usable simulations: "
        f"{len(sim_records)}; reaching t_typ: "
        f"{int(sim_records['reaches_t_typ'].sum())} "
        f"({100*sim_records['reaches_t_typ'].mean():.2f}%)"
    )
    print(
        "Simulation end-time percentiles (t_end/t_typ): "
        + str(
            sim_records["end_time_over_t_typ"].quantile(
                [0.50, 0.90, 0.95, 0.99, 1.00]
            ).round(4).to_dict()
        )
    )

    print()
    print("=== Experimental vs simulation summary ===")
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    print()
    print("=== Experimental curves with closest duration ===")
    print(
        pairs[
            [
                "cell_id",
                "curve_type",
                "experimental_end_over_t_typ",
                "duration_nn_sim_end_over_t_typ",
                "duration_nn_distance",
                "experimental_duration_percentile",
                "voltage_shape_typ_nn_rmse",
                "voltage_shape_end_normalized_nn_rmse",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    # -----------------------------------------------------------------------
    # Find the closest voltage curve pair for a few representative cases.
    # -----------------------------------------------------------------------

    print()
    print("=== Best voltage-shape matches (normalized by t_typ) ===")
    best = pairs.sort_values("voltage_shape_typ_nn_rmse").head(15)
    print(
        best[
            [
                "cell_id",
                "curve_type",
                "experimental_end_over_t_typ",
                "voltage_shape_typ_nn_rmse",
                "voltage_shape_typ_nn_simulation_index",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    print()
    print(f"Results written to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
