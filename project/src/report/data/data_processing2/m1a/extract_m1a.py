
"""
Extract M1A (SNL 18650 LFP) charge curves around EFC0 and EFC50.

Dataset structure:
    <DATA_DIR>/
        query26_summary_all_cells.csv
        SNL_18650_LFP_*.csv

The per-cell voltage CSVs contain:
    cell_id, cycle, cycle_time, v, row_m, label, row

They do NOT contain current. The filename provides the cycling condition,
including the 0.5C charge rate used by the M1A simulator.

The query26 summary contains per-cycle charge/discharge Ah values. It is used
to reconstruct EFC and to identify the two standard charge cycles bracketing
EFC50.

Important data-specific choice:
The special doubled-capacity "capacity-test" cycles occur hundreds of EFCs
apart (for example cycle 4, 511, 1017, ... in the example cell), so they
cannot provide an EFC50 reference pair. The M1A public data instead provide
standardized 0.5C charge curves every ageing cycle. We therefore use:
    - cycle 1 as EFC0 baseline;
    - the two normal charge cycles whose cumulative cycle-end EFCs bracket 50
      as EFC50 lower/upper.

This follows the paper's use of the first 50 EFCs for the public datasets.
The selected curves are charge curves, matching the M1A simulation direction.

The extraction does not normalize or interpolate the voltage curves.\nThe terminal ~3.6 V voltage-hold tail is removed by truncating each\nselected charge curve at the first arrival at the upper-voltage cutoff.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


Q_NOM_AH = 1.1
TARGET_EFC = 50.0
LIFETIME_SOH_THRESHOLD = 0.90
STANDARD_CYCLE_CAPACITY_MAX_FACTOR = 1.35

# The SNL M1A charge trajectories include a terminal ~3.6 V hold after the
# constant-current portion reaches the upper voltage cutoff. The DFN
# observations terminate when the voltage cutoff is first reached, so the
# experimental curves must be truncated at the same event.
UPPER_VOLTAGE_CUTOFF_V = 3.6
UPPER_VOLTAGE_CUTOFF_TOLERANCE_V = 1e-3

FILENAME_RE = re.compile(
    r"^SNL_18650_LFP_"
    r"(?P<temperature>\d+(?:\.\d+)?)C_"
    r"(?P<soc_lo>\d+)-(?P<soc_hi>\d+)_"
    r"(?P<charge>[0-9.]+)_"
    r"(?P<discharge>[0-9.]+)C_"
    r"(?P<suffix>[A-Za-z0-9]+)\.csv$",
    re.IGNORECASE,
)


def parse_protocol(path: Path) -> dict:
    match = FILENAME_RE.match(path.name)
    if match is None:
        raise ValueError(
            f"Unexpected M1A filename: {path.name}"
        )

    return {
        "temperature_C": float(match.group("temperature")),
        "soc_lower_pct": float(match.group("soc_lo")),
        "soc_upper_pct": float(match.group("soc_hi")),
        "charge_c_rate": float(match.group("charge")),
        "discharge_c_rate": float(match.group("discharge")),
        "file_suffix": match.group("suffix"),
        "soc_window": f"{match.group('soc_lo')}-{match.group('soc_hi')}",
    }


def read_query26_summary(summary_path: Path, cell_id: str) -> pd.DataFrame:
    df = pd.read_csv(summary_path)

    required = {
        "cell_id",
        "cycle_index",
        "series",
        "test_time",
        "value",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"query26 summary missing columns: {sorted(missing)}"
        )

    cell = df.loc[df["cell_id"].eq(cell_id)].copy()
    if cell.empty:
        raise ValueError(
            f"No query26 summary rows found for {cell_id}"
        )

    cell["series_name"] = (
        cell["series"]
        .astype(str)
        .str.split(":", n=1)
        .str[0]
    )

    wide = cell.pivot_table(
        index="cycle_index",
        columns="series_name",
        values="value",
        aggfunc="first",
    )

    required_series = {"ah_c", "ah_d"}
    missing_series = required_series.difference(wide.columns)
    if missing_series:
        raise ValueError(
            f"{cell_id}: query26 summary missing series "
            f"{sorted(missing_series)}"
        )

    wide = wide.sort_index().copy()

    wide["ah_c"] = pd.to_numeric(wide["ah_c"], errors="coerce")
    wide["ah_d"] = pd.to_numeric(wide["ah_d"], errors="coerce")

    # query26 is a long-format summary and can contain an incomplete cycle
    # where one of ah_c/ah_d is missing. Do not discard the entire cell for
    # this. Such a cycle cannot contribute a valid bidirectional EFC, so it is
    # excluded from the cumulative EFC sequence and recorded for auditing.
    incomplete = wide[["ah_c", "ah_d"]].isna().any(axis=1)
    incomplete_cycles = wide.index[incomplete].astype(int).tolist()
    wide = wide.loc[~incomplete].copy()

    if wide.empty:
        raise ValueError(
            f"{cell_id}: no complete charge/discharge capacity cycles in query26 summary"
        )

    wide.attrs["incomplete_capacity_cycles"] = incomplete_cycles

    # Cycle-end EFC from total bidirectional throughput.
    wide["cycle_throughput_Ah"] = wide["ah_c"] + wide["ah_d"]
    wide["efc_end"] = (
        wide["cycle_throughput_Ah"].cumsum()
        / (2.0 * Q_NOM_AH)
    )
    wide["efc_start"] = (
        wide["efc_end"]
        - wide["cycle_throughput_Ah"] / (2.0 * Q_NOM_AH)
    )

    return wide


def select_reference_cycles(
    cycle_summary: pd.DataFrame,
    target_efc: float = TARGET_EFC,
) -> tuple[int, int, float, float]:
    """
    Select the normal charge cycles whose cycle-end EFC values bracket 50.

    Returns:
        lower_cycle, upper_cycle, lower_efc, upper_efc
    """
    valid = cycle_summary.loc[
        cycle_summary["cycle_throughput_Ah"] > 0
    ].copy()

    below = valid.loc[
        valid["efc_end"] < target_efc
    ]
    above = valid.loc[
        valid["efc_end"] >= target_efc
    ]

    if below.empty or above.empty:
        raise ValueError(
            f"EFC{target_efc:g} is not bracketed by available cycles"
        )

    lower = below.iloc[-1]
    upper = above.iloc[0]

    # Prefer ordinary ageing cycles. The special capacity-test cycles have
    # roughly twice the normal Ah throughput and should not be used as the
    # EFC50 charge observation if a normal cycle brackets the target.
    ordinary = valid.loc[
        valid["ah_d"] <= STANDARD_CYCLE_CAPACITY_MAX_FACTOR * Q_NOM_AH
    ]

    below_ordinary = ordinary.loc[
        ordinary["efc_end"] < target_efc
    ]
    above_ordinary = ordinary.loc[
        ordinary["efc_end"] >= target_efc
    ]

    if not below_ordinary.empty and not above_ordinary.empty:
        lower = below_ordinary.iloc[-1]
        upper = above_ordinary.iloc[0]

    return (
        int(lower.name),
        int(upper.name),
        float(lower["efc_end"]),
        float(upper["efc_end"]),
    )


def trim_terminal_voltage_hold(
    time_s: np.ndarray,
    voltage_v: np.ndarray,
    cutoff_v: float = UPPER_VOLTAGE_CUTOFF_V,
    tolerance_v: float = UPPER_VOLTAGE_CUTOFF_TOLERANCE_V,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Truncate a charge curve at the first arrival at the upper-voltage cutoff.

    The SNL M1A voltage CSVs contain a terminal ~3.6 V hold after the
    constant-current charge reaches the cutoff. The simulator instead stops
    when the voltage event is first reached, so retaining the hold would make
    the experimental observation inconsistent with the simulated observation.

    A small tolerance is used because the source data can plateau at values
    such as 3.599-3.600 V. The first cutoff-region point is retained; only the
    subsequent hold/tail is removed.
    """
    time_s = np.asarray(time_s, dtype=float)
    voltage_v = np.asarray(voltage_v, dtype=float)

    if len(time_s) != len(voltage_v):
        raise ValueError("time_s and voltage_v must have equal length")
    if len(time_s) < 2:
        raise ValueError("Need at least two samples to trim a charge curve")

    threshold_v = float(cutoff_v - tolerance_v)

    raw_points = int(len(time_s))
    raw_duration_s = float(time_s[-1] - time_s[0])

    cutoff_hits = np.flatnonzero(voltage_v >= threshold_v)

    if len(cutoff_hits) == 0:
        trim_index = raw_points - 1
        cutoff_reached = False
    else:
        trim_index = int(cutoff_hits[0])
        cutoff_reached = True

    trimmed_time = time_s[: trim_index + 1].copy()
    trimmed_voltage = voltage_v[: trim_index + 1].copy()

    # Re-zero after truncation for a standardized processed representation.
    trimmed_time = trimmed_time - trimmed_time[0]

    trimmed_points = int(len(trimmed_time))
    trimmed_duration_s = float(trimmed_time[-1])

    info = {
        "upper_voltage_cutoff_V": float(cutoff_v),
        "upper_voltage_cutoff_tolerance_V": float(tolerance_v),
        "upper_voltage_trigger_V": threshold_v,
        "upper_voltage_cutoff_reached": bool(cutoff_reached),
        "raw_points": raw_points,
        "trimmed_points": trimmed_points,
        "points_removed": raw_points - trimmed_points,
        "raw_duration_s": raw_duration_s,
        "trimmed_duration_s": trimmed_duration_s,
        "tail_removed_s": raw_duration_s - trimmed_duration_s,
        "tail_removed_fraction": (
            (raw_duration_s - trimmed_duration_s) / raw_duration_s
            if raw_duration_s > 0
            else 0.0
        ),
        "cutoff_voltage_at_trim_V": (
            float(voltage_v[trim_index])
            if cutoff_reached
            else np.nan
        ),
    }

    return trimmed_time, trimmed_voltage, info


def read_cycle_curve(
    csv_path: Path,
    cycle_index: int,
    *,
    trim_terminal_hold: bool = True,
    return_trim_info: bool = False,
):
    """
    Read one charge curve from the per-cell voltage CSV.

    The raw M1A CSV contains the charge voltage trajectory for each cycle.

    By default, the terminal ~3.6 V voltage-hold tail is removed so that the
    experimental curve terminates at the same upper-voltage event as the DFN
    simulation.
    """
    usecols = [
        "cell_id",
        "cycle",
        "cycle_time",
        "v",
        "row_m",
        "label",
        "row",
    ]

    df = pd.read_csv(
        csv_path,
        usecols=usecols,
    )

    curve = df.loc[
        df["cycle"].eq(cycle_index)
    ].copy()

    if curve.empty:
        raise ValueError(
            f"{csv_path.name}: cycle {cycle_index} not found"
        )

    curve = curve.sort_values(
        ["cycle_time", "row"]
    ).reset_index(drop=True)

    time = pd.to_numeric(
        curve["cycle_time"],
        errors="coerce",
    ).to_numpy(dtype=float)

    voltage = pd.to_numeric(
        curve["v"],
        errors="coerce",
    ).to_numpy(dtype=float)

    if not (
        np.isfinite(time).all()
        and np.isfinite(voltage).all()
    ):
        raise ValueError(
            f"{csv_path.name}: non-finite time/voltage in cycle {cycle_index}"
        )

    if np.any(np.diff(time) <= 0):
        raise ValueError(
            f"{csv_path.name}: non-increasing cycle_time in cycle {cycle_index}"
        )

    # Re-zero before recording raw duration.
    time = time - time[0]

    if trim_terminal_hold:
        time, voltage, trim_info = trim_terminal_voltage_hold(
            time,
            voltage,
        )
    else:
        trim_info = {
            "upper_voltage_cutoff_V": UPPER_VOLTAGE_CUTOFF_V,
            "upper_voltage_cutoff_tolerance_V": (
                UPPER_VOLTAGE_CUTOFF_TOLERANCE_V
            ),
            "upper_voltage_trigger_V": (
                UPPER_VOLTAGE_CUTOFF_V
                - UPPER_VOLTAGE_CUTOFF_TOLERANCE_V
            ),
            "upper_voltage_cutoff_reached": False,
            "raw_points": int(len(time)),
            "trimmed_points": int(len(time)),
            "points_removed": 0,
            "raw_duration_s": float(time[-1]),
            "trimmed_duration_s": float(time[-1]),
            "tail_removed_s": 0.0,
            "tail_removed_fraction": 0.0,
            "cutoff_voltage_at_trim_V": np.nan,
        }

    result = pd.DataFrame(
        {
            "time_s": time,
            "voltage_V": voltage,
            # Positive magnitude. The actual M1A model uses negative current
            # for charging, but the common experimental schema stores magnitude.
            #
            # IMPORTANT: the source voltage CSV does not contain measured
            # current. This value is protocol metadata, not a measured trace.
            "current_A": Q_NOM_AH * 0.5,
        }
    )

    if return_trim_info:
        return result, trim_info

    return result


def calculate_lifetime(
    cycle_summary: pd.DataFrame,
    threshold: float = LIFETIME_SOH_THRESHOLD,
) -> dict:
    """
    Calculate 90% SOH lifetime from ordinary cycling capacities.

    Special capacity-test cycles with approximately double the normal Ah are
    excluded from the SOH trajectory. EFC positions remain based on the full
    bidirectional throughput history.
    """
    standard = cycle_summary.loc[
        cycle_summary["ah_d"]
        <= STANDARD_CYCLE_CAPACITY_MAX_FACTOR * Q_NOM_AH
    ].copy()

    standard = standard.loc[
        standard["ah_d"] > 0
    ].sort_index()

    if standard.empty:
        raise ValueError(
            "No standard discharge-capacity cycles available for lifetime"
        )

    initial_capacity = float(
        standard.iloc[0]["ah_d"]
    )

    standard["soh"] = (
        standard["ah_d"] / initial_capacity
    )

    crossing = np.flatnonzero(
        standard["soh"].to_numpy() <= threshold
    )

    if len(crossing) == 0:
        return {
            "initial_capacity_Ah": initial_capacity,
            "cycle_life_efc": float(
                standard.iloc[-1]["efc_end"]
            ),
            "cycle_life_censored": True,
            "lifetime_status": "censored_end_of_observation",
            "last_observed_soh": float(
                standard.iloc[-1]["soh"]
            ),
        }

    upper_pos = int(crossing[0])

    if upper_pos == 0:
        return {
            "initial_capacity_Ah": initial_capacity,
            "cycle_life_efc": float(
                standard.iloc[0]["efc_end"]
            ),
            "cycle_life_censored": False,
            "lifetime_status": "threshold_at_initial_cycle",
            "last_observed_soh": float(
                standard.iloc[-1]["soh"]
            ),
        }

    lower = standard.iloc[upper_pos - 1]
    upper = standard.iloc[upper_pos]

    e0 = float(lower["efc_end"])
    e1 = float(upper["efc_end"])
    s0 = float(lower["soh"])
    s1 = float(upper["soh"])

    if np.isclose(s0, s1):
        life = e1
    else:
        weight = (threshold - s0) / (s1 - s0)
        life = e0 + weight * (e1 - e0)

    return {
        "initial_capacity_Ah": initial_capacity,
        "cycle_life_efc": float(life),
        "cycle_life_censored": False,
        "lifetime_status": "observed",
        "last_observed_soh": float(
            standard.iloc[-1]["soh"]
        ),
    }


def extract_cell(
    csv_path: Path,
    query26_path: Path,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    # Read one row to get the stable source cell ID.
    header = pd.read_csv(
        csv_path,
        nrows=1,
        usecols=["cell_id"],
    )
    if header.empty:
        raise ValueError(f"Empty cell CSV: {csv_path}")

    cell_id = str(header.iloc[0]["cell_id"])
    protocol = parse_protocol(csv_path)

    cycle_summary = read_query26_summary(
        query26_path,
        cell_id,
    )
    incomplete_capacity_cycles = list(
        cycle_summary.attrs.get("incomplete_capacity_cycles", [])
    )

    lower_cycle, upper_cycle, lower_efc, upper_efc = (
        select_reference_cycles(cycle_summary)
    )

    # EFC0 is defined by the first standard charge cycle. This is the
    # first-cycle reference used by the paper's first-50-EFC feature setup.
    efc0_cycle = 1
    if efc0_cycle not in cycle_summary.index:
        efc0_cycle = int(cycle_summary.index.min())

    efc0_curve, efc0_trim = read_cycle_curve(
        csv_path,
        efc0_cycle,
        return_trim_info=True,
    )

    lower_curve, lower_trim = read_cycle_curve(
        csv_path,
        lower_cycle,
        return_trim_info=True,
    )

    upper_curve, upper_trim = read_cycle_curve(
        csv_path,
        upper_cycle,
        return_trim_info=True,
    )

    curves = []

    for curve_type, cycle, efc, curve, trim_info in [
        (
            "efc0",
            efc0_cycle,
            0.0,
            efc0_curve,
            efc0_trim,
        ),
        (
            "efc50_lower",
            lower_cycle,
            lower_efc,
            lower_curve,
            lower_trim,
        ),
        (
            "efc50_upper",
            upper_cycle,
            upper_efc,
            upper_curve,
            upper_trim,
        ),
    ]:
        out = curve.copy()
        out.insert(0, "cell_id", cell_id)
        out.insert(1, "chemistry", "M1A")
        out.insert(2, "curve_type", curve_type)
        out["rpt_efc"] = float(efc)
        out["cycle_index"] = int(cycle)
        out["raw_duration_s"] = float(trim_info["raw_duration_s"])
        out["tail_removed_s"] = float(trim_info["tail_removed_s"])
        out["tail_removed_fraction"] = float(
            trim_info["tail_removed_fraction"]
        )
        out["upper_voltage_cutoff_reached"] = bool(
            trim_info["upper_voltage_cutoff_reached"]
        )
        curves.append(out)

    curves = pd.concat(
        curves,
        ignore_index=True,
    )

    weight_upper = (
        TARGET_EFC - lower_efc
    ) / (
        upper_efc - lower_efc
    )
    weight_lower = 1.0 - weight_upper

    lifetime = calculate_lifetime(
        cycle_summary
    )

    metadata = {
        "cell_id": cell_id,
        "chemistry": "M1A",
        "direction": "charge",
        "q_nom_Ah": Q_NOM_AH,
        "efc0": 0.0,
        "efc50_lower": lower_efc,
        "efc50_upper": upper_efc,
        "weight_lower": weight_lower,
        "weight_upper": weight_upper,
        "efc0_cycle_index": efc0_cycle,
        "efc50_lower_cycle_index": lower_cycle,
        "efc50_upper_cycle_index": upper_cycle,
        "temperature_C": protocol["temperature_C"],
        "soc_lower_pct": protocol["soc_lower_pct"],
        "soc_upper_pct": protocol["soc_upper_pct"],
        "charge_c_rate": protocol["charge_c_rate"],
        "discharge_c_rate": protocol["discharge_c_rate"],
        "current_A": Q_NOM_AH * protocol["charge_c_rate"],
        "rpt_definition": (
            "standardized 0.5C charge cycle; "
            "cycle 1 used for EFC0 and ordinary charge cycles bracketing "
            "cycle-end EFC50 used for EFC50"
        ),
        "efc_definition": (
            "cycle-end cumulative bidirectional Ah throughput divided by "
            "2*Q_nom; EFC50 uses the two ordinary cycles bracketing 50 EFC"
        ),
        "n_cycles": int(len(cycle_summary)),
        "n_incomplete_capacity_cycles": int(
            len(incomplete_capacity_cycles)
        ),
        "incomplete_capacity_cycles": ";".join(
            str(x) for x in incomplete_capacity_cycles
        ),
        "n_capacity_test_cycles": int(
            (
                cycle_summary["ah_d"]
                > STANDARD_CYCLE_CAPACITY_MAX_FACTOR * Q_NOM_AH
            ).sum()
        ),
        "source_file": csv_path.name,
        "source_query26": query26_path.name,
        "upper_voltage_cutoff_V": UPPER_VOLTAGE_CUTOFF_V,
        "upper_voltage_cutoff_tolerance_V": (
            UPPER_VOLTAGE_CUTOFF_TOLERANCE_V
        ),
        "efc0_raw_duration_s": efc0_trim["raw_duration_s"],
        "efc0_trimmed_duration_s": efc0_trim["trimmed_duration_s"],
        "efc0_tail_removed_s": efc0_trim["tail_removed_s"],
        "efc0_tail_removed_fraction": efc0_trim["tail_removed_fraction"],
        "efc0_raw_points": efc0_trim["raw_points"],
        "efc0_trimmed_points": efc0_trim["trimmed_points"],
        "efc50_lower_raw_duration_s": lower_trim["raw_duration_s"],
        "efc50_lower_trimmed_duration_s": lower_trim["trimmed_duration_s"],
        "efc50_lower_tail_removed_s": lower_trim["tail_removed_s"],
        "efc50_lower_tail_removed_fraction": lower_trim[
            "tail_removed_fraction"
        ],
        "efc50_lower_raw_points": lower_trim["raw_points"],
        "efc50_lower_trimmed_points": lower_trim["trimmed_points"],
        "efc50_upper_raw_duration_s": upper_trim["raw_duration_s"],
        "efc50_upper_trimmed_duration_s": upper_trim["trimmed_duration_s"],
        "efc50_upper_tail_removed_s": upper_trim["tail_removed_s"],
        "efc50_upper_tail_removed_fraction": upper_trim[
            "tail_removed_fraction"
        ],
        "efc50_upper_raw_points": upper_trim["raw_points"],
        "efc50_upper_trimmed_points": upper_trim["trimmed_points"],
        **lifetime,
    }

    audit = cycle_summary.reset_index().rename(
        columns={"cycle_index": "cycle_index"}
    )
    audit["is_standard_cycle"] = (
        audit["ah_d"]
        <= STANDARD_CYCLE_CAPACITY_MAX_FACTOR * Q_NOM_AH
    )
    audit["is_efc0_cycle"] = (
        audit["cycle_index"] == efc0_cycle
    )
    audit["is_efc50_lower_cycle"] = (
        audit["cycle_index"] == lower_cycle
    )
    audit["is_efc50_upper_cycle"] = (
        audit["cycle_index"] == upper_cycle
    )

    trim_by_cycle = {
        int(efc0_cycle): efc0_trim,
        int(lower_cycle): lower_trim,
        int(upper_cycle): upper_trim,
    }

    audit["extracted_raw_duration_s"] = audit["cycle_index"].map(
        lambda x: trim_by_cycle.get(int(x), {}).get(
            "raw_duration_s", np.nan
        )
    )
    audit["extracted_trimmed_duration_s"] = audit["cycle_index"].map(
        lambda x: trim_by_cycle.get(int(x), {}).get(
            "trimmed_duration_s", np.nan
        )
    )
    audit["extracted_tail_removed_s"] = audit["cycle_index"].map(
        lambda x: trim_by_cycle.get(int(x), {}).get(
            "tail_removed_s", np.nan
        )
    )
    audit["extracted_tail_removed_fraction"] = audit["cycle_index"].map(
        lambda x: trim_by_cycle.get(int(x), {}).get(
            "tail_removed_fraction", np.nan
        )
    )
    audit["extracted_raw_points"] = audit["cycle_index"].map(
        lambda x: trim_by_cycle.get(int(x), {}).get(
            "raw_points", np.nan
        )
    )
    audit["extracted_trimmed_points"] = audit["cycle_index"].map(
        lambda x: trim_by_cycle.get(int(x), {}).get(
            "trimmed_points", np.nan
        )
    )

    return curves, metadata, audit
