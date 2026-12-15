"""
Extract HG2 / SNL 18650 NMC charge curves and lifetime information.

Key definitions
---------------
EFC:
    Calculated directly from the raw timeseries current:

        EFC(t) = integral_0^t |I(tau)| dt / (2 * Q_nom)

    This means diagnostic/high-throughput cycles contribute their true
    throughput automatically.

SOH / lifetime:
    Calculated from discharge capacity in cycle_data, but ONLY for cycles
    whose discharge current matches the normal ageing discharge C-rate
    encoded in the filename. The first such normal ageing cycle is the
    SOH baseline.

Voltage observations:
    0.5C constant-current charge segments from the raw timeseries.
    Cycle 1 is used for EFC0 when available. EFC50 uses normal ageing cycles
    immediately below and above EFC=50 according to the timeseries-derived
    EFC axis.

Raw file pair:
    *_cycle_data.csv
    *_timeseries.csv

Common output schema is retained for compatibility with process_hg2.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


Q_NOM_AH = 3.0
TARGET_EFC = 50.0
LIFETIME_SOH_THRESHOLD = 0.90

# Exclude doubled-throughput / diagnostic composite cycles from the normal
# ageing trajectory even if their peak discharge current matches.
STANDARD_CYCLE_CAPACITY_MAX_FACTOR = 1.35

CURRENT_REL_TOL = 0.05
CURRENT_ABS_TOL_A = 0.05

FILENAME_RE = re.compile(
    r"^SNL_18650_NMC_"
    r"(?P<temperature>\d+(?:\.\d+)?)C_"
    r"(?P<soc_lo>\d+)-(?P<soc_hi>\d+)_"
    r"(?P<charge>[0-9.]+)-"
    r"(?P<discharge>[0-9.]+)C_"
    r"(?P<suffix>[A-Za-z0-9]+)_"
    r"(?P<kind>cycle_data|timeseries)\.csv$",
    re.IGNORECASE,
)


def parse_protocol(path: Path) -> dict:
    match = FILENAME_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected HG2/NMC filename: {path.name}")

    return {
        "temperature_C": float(match.group("temperature")),
        "soc_lower_pct": float(match.group("soc_lo")),
        "soc_upper_pct": float(match.group("soc_hi")),
        "charge_c_rate": float(match.group("charge")),
        "discharge_c_rate": float(match.group("discharge")),
        "file_suffix": match.group("suffix"),
        "file_kind": match.group("kind").lower(),
        "soc_window": f"{match.group('soc_lo')}-{match.group('soc_hi')}",
    }


def cell_key_from_path(path: Path) -> str:
    name = path.name
    for suffix in ("_cycle_data.csv", "_timeseries.csv"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    raise ValueError(f"Unexpected HG2 filename: {name}")


def _current_tolerance(target_A: float) -> float:
    return max(
        CURRENT_ABS_TOL_A,
        CURRENT_REL_TOL * abs(float(target_A)),
    )


def read_cycle_summary(cycle_data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(cycle_data_path)

    required = {
        "Cycle_Index",
        "Min_Current (A)",
        "Max_Current (A)",
        "Charge_Capacity (Ah)",
        "Discharge_Capacity (Ah)",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{cycle_data_path.name}: missing cycle-summary columns "
            f"{sorted(missing)}"
        )

    out = df.copy()

    mapping = {
        "Cycle_Index": "cycle_index",
        "Min_Current (A)": "min_current_A",
        "Max_Current (A)": "max_current_A",
        "Charge_Capacity (Ah)": "ah_c",
        "Discharge_Capacity (Ah)": "ah_d",
    }
    for src, dst in mapping.items():
        out[dst] = pd.to_numeric(out[src], errors="coerce")

    incomplete = out[
        [
            "cycle_index",
            "min_current_A",
            "max_current_A",
            "ah_c",
            "ah_d",
        ]
    ].isna().any(axis=1)

    incomplete_cycles = (
        out.loc[incomplete, "Cycle_Index"]
        .astype(str)
        .tolist()
    )

    out = out.loc[~incomplete].copy()
    out = out.loc[
        (out["ah_c"] >= 0)
        & (out["ah_d"] >= 0)
    ].copy()

    if out.empty:
        raise ValueError(
            f"{cycle_data_path.name}: no complete capacity cycles"
        )

    rounded = np.round(out["cycle_index"].to_numpy())
    if not np.allclose(
        out["cycle_index"].to_numpy(),
        rounded,
        atol=1e-8,
    ):
        raise ValueError(
            f"{cycle_data_path.name}: non-integer Cycle_Index values"
        )

    out["cycle_index"] = rounded.astype(int)

    if out["cycle_index"].duplicated().any():
        dupes = sorted(
            out.loc[
                out["cycle_index"].duplicated(keep=False),
                "cycle_index",
            ].unique()
        )
        raise ValueError(
            f"{cycle_data_path.name}: duplicate Cycle_Index values {dupes}"
        )

    out = out.sort_values("cycle_index").set_index("cycle_index")
    out.attrs["incomplete_capacity_cycles"] = incomplete_cycles
    return out


def read_timeseries(timeseries_path: Path) -> pd.DataFrame:
    required = [
        "Test_Time (s)",
        "Cycle_Index",
        "Current (A)",
        "Voltage (V)",
    ]

    df = pd.read_csv(timeseries_path, usecols=required)

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df.dropna(subset=required)
        .sort_values("Test_Time (s)")
        .reset_index(drop=True)
    )

    if len(df) < 2:
        raise ValueError(
            f"{timeseries_path.name}: insufficient timeseries rows"
        )

    time = df["Test_Time (s)"].to_numpy(dtype=float)

    if np.any(np.diff(time) < 0):
        raise ValueError(
            f"{timeseries_path.name}: Test_Time is not monotonic"
        )

    rounded_cycle = np.round(
        df["Cycle_Index"].to_numpy(dtype=float)
    )
    if not np.allclose(
        df["Cycle_Index"].to_numpy(dtype=float),
        rounded_cycle,
        atol=1e-8,
    ):
        raise ValueError(
            f"{timeseries_path.name}: non-integer Cycle_Index values"
        )
    df["cycle_index"] = rounded_cycle.astype(int)

    return df


def attach_timeseries_efc(
    cycle_summary: pd.DataFrame,
    timeseries: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """
    Calculate cumulative bidirectional Ah directly from |I(t)|.

    A trapezoidal integral is used because the SNL timeseries contains current
    samples at finite intervals rather than explicit step durations.
    """
    time = timeseries["Test_Time (s)"].to_numpy(dtype=float)
    current = timeseries["Current (A)"].to_numpy(dtype=float)

    dt = np.diff(time)

    if np.any(dt < 0):
        raise ValueError("Timeseries time is not monotonic")

    d_ah = (
        0.5
        * (np.abs(current[:-1]) + np.abs(current[1:]))
        * dt
        / 3600.0
    )

    cumulative_ah = np.r_[0.0, np.cumsum(d_ah)]

    ts = timeseries.copy()
    ts["cumulative_abs_Ah"] = cumulative_ah
    ts["efc_timeseries"] = cumulative_ah / (2.0 * Q_NOM_AH)

    cycle_efc = (
        ts.groupby("cycle_index", sort=True)
        .agg(
            efc_start=("efc_timeseries", "first"),
            efc_end=("efc_timeseries", "last"),
            throughput_start_Ah=("cumulative_abs_Ah", "first"),
            throughput_end_Ah=("cumulative_abs_Ah", "last"),
        )
    )
    cycle_efc["cycle_throughput_Ah_timeseries"] = (
        cycle_efc["throughput_end_Ah"]
        - cycle_efc["throughput_start_Ah"]
    )

    out = cycle_summary.join(
        cycle_efc[
            [
                "efc_start",
                "efc_end",
                "cycle_throughput_Ah_timeseries",
            ]
        ],
        how="left",
    )

    missing_efc = out["efc_end"].isna()
    if missing_efc.any():
        missing = out.index[missing_efc].tolist()
        raise ValueError(
            "Cycle summary contains cycles absent from timeseries EFC "
            f"integration: {missing[:20]}"
        )

    total_efc = float(cumulative_ah[-1] / (2.0 * Q_NOM_AH))
    return out, total_efc


def normal_ageing_cycles(
    cycle_summary: pd.DataFrame,
    discharge_c_rate: float,
) -> pd.DataFrame:
    """
    Identify cycles that use the filename-specified normal discharge current.

    Example:
        0.5-1C filename -> normal discharge target = -3.0 A
        0.5-3C filename -> normal discharge target = -9.0 A
    """
    target_discharge_A = -Q_NOM_AH * float(discharge_c_rate)
    tol = _current_tolerance(target_discharge_A)

    current_match = (
        np.abs(
            cycle_summary["min_current_A"].to_numpy(dtype=float)
            - target_discharge_A
        )
        <= tol
    )

    capacity_match = (
        (cycle_summary["ah_c"] > 0)
        & (cycle_summary["ah_d"] > 0)
        & (
            cycle_summary["ah_c"]
            <= STANDARD_CYCLE_CAPACITY_MAX_FACTOR * Q_NOM_AH
        )
        & (
            cycle_summary["ah_d"]
            <= STANDARD_CYCLE_CAPACITY_MAX_FACTOR * Q_NOM_AH
        )
    )

    out = cycle_summary.loc[
        current_match & capacity_match
    ].copy()

    if out.empty:
        raise ValueError(
            "No normal ageing cycles matched the filename-specified "
            f"discharge current {target_discharge_A:.3f} A"
        )

    return out


def select_reference_cycles(
    cycle_summary: pd.DataFrame,
    discharge_c_rate: float,
    target_efc: float = TARGET_EFC,
) -> tuple[int, int, float, float]:
    """
    Select normal ageing cycles bracketing target EFC on the timeseries EFC axis.
    """
    ordinary = normal_ageing_cycles(
        cycle_summary,
        discharge_c_rate,
    ).sort_values("efc_end")

    below = ordinary.loc[
        ordinary["efc_end"] < target_efc
    ]
    above = ordinary.loc[
        ordinary["efc_end"] >= target_efc
    ]

    if below.empty or above.empty:
        raise ValueError(
            f"EFC{target_efc:g} is not bracketed by normal ageing cycles"
        )

    lower = below.iloc[-1]
    upper = above.iloc[0]

    return (
        int(lower.name),
        int(upper.name),
        float(lower["efc_end"]),
        float(upper["efc_end"]),
    )


def _longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError(
            "No samples satisfy the requested current condition"
        )

    padded = np.r_[False, mask, False].astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    lengths = ends - starts
    j = int(np.argmax(lengths))
    return int(starts[j]), int(ends[j])


def extract_charge_curve_from_timeseries(
    timeseries: pd.DataFrame,
    timeseries_path: Path,
    cycle_index: int,
    charge_c_rate: float,
) -> pd.DataFrame:
    """
    Extract the longest constant-current charging segment from one cycle.

    SNL sign convention:
        positive current = charge
        negative current = discharge

    Processed output stores positive current magnitude, matching the existing
    M1A processed-data convention.
    """
    cycle = timeseries.loc[
        timeseries["cycle_index"].eq(int(cycle_index))
    ].copy()

    cycle = cycle.sort_values(
        "Test_Time (s)"
    ).reset_index(drop=True)

    if cycle.empty:
        raise ValueError(
            f"{timeseries_path.name}: cycle {cycle_index} not found"
        )

    target_current = Q_NOM_AH * float(charge_c_rate)
    tolerance = _current_tolerance(target_current)

    current = cycle["Current (A)"].to_numpy(dtype=float)
    cc_mask = (
        (current > 0)
        & (np.abs(current - target_current) <= tolerance)
    )

    start, end = _longest_true_run(cc_mask)
    curve = cycle.iloc[start:end].copy()

    if len(curve) < 20:
        raise ValueError(
            f"{timeseries_path.name}: cycle {cycle_index} CC charge "
            f"segment has only {len(curve)} points"
        )

    time = curve["Test_Time (s)"].to_numpy(dtype=float)
    voltage = curve["Voltage (V)"].to_numpy(dtype=float)

    if np.any(np.diff(time) <= 0):
        raise ValueError(
            f"{timeseries_path.name}: non-increasing time in cycle "
            f"{cycle_index} charge segment"
        )

    if voltage[-1] <= voltage[0]:
        raise ValueError(
            f"{timeseries_path.name}: selected cycle {cycle_index} "
            f"segment is not an increasing-voltage charge curve "
            f"({voltage[0]:.3f}->{voltage[-1]:.3f} V)"
        )

    time = time - time[0]

    return pd.DataFrame(
        {
            "time_s": time,
            "voltage_V": voltage,
            "current_A": np.full(
                len(time),
                target_current,
                dtype=float,
            ),
        }
    )


def calculate_lifetime(
    cycle_summary: pd.DataFrame,
    discharge_c_rate: float,
    threshold: float = LIFETIME_SOH_THRESHOLD,
) -> dict:
    """
    Estimate 90% SOH lifetime using only one consistent discharge protocol.

    Baseline:
        first normal ageing cycle whose discharge current matches the
        filename-specified discharge C-rate.

    Capacity:
        Discharge_Capacity (Ah) from cycle_data.

    EFC coordinate:
        timeseries-integrated EFC attached to each cycle.
    """
    standard = normal_ageing_cycles(
        cycle_summary,
        discharge_c_rate,
    ).sort_values("efc_end")

    baseline = standard.iloc[0]
    baseline_cycle = int(baseline.name)
    baseline_capacity = float(baseline["ah_d"])

    if baseline_capacity <= 0:
        raise ValueError(
            "Invalid non-positive SOH baseline discharge capacity"
        )

    standard = standard.copy()
    standard["soh"] = (
        standard["ah_d"] / baseline_capacity
    )

    crossing = np.flatnonzero(
        standard["soh"].to_numpy(dtype=float) <= threshold
    )

    if len(crossing) == 0:
        return {
            "initial_capacity_Ah": baseline_capacity,
            "soh_baseline_cycle_index": baseline_cycle,
            "soh_discharge_c_rate": float(discharge_c_rate),
            "soh_discharge_current_A": (
                Q_NOM_AH * float(discharge_c_rate)
            ),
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
            "initial_capacity_Ah": baseline_capacity,
            "soh_baseline_cycle_index": baseline_cycle,
            "soh_discharge_c_rate": float(discharge_c_rate),
            "soh_discharge_current_A": (
                Q_NOM_AH * float(discharge_c_rate)
            ),
            "cycle_life_efc": float(
                standard.iloc[0]["efc_end"]
            ),
            "cycle_life_censored": False,
            "lifetime_status": "threshold_at_baseline_cycle",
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
        w = (threshold - s0) / (s1 - s0)
        life = e0 + w * (e1 - e0)

    return {
        "initial_capacity_Ah": baseline_capacity,
        "soh_baseline_cycle_index": baseline_cycle,
        "soh_discharge_c_rate": float(discharge_c_rate),
        "soh_discharge_current_A": (
            Q_NOM_AH * float(discharge_c_rate)
        ),
        "cycle_life_efc": float(life),
        "cycle_life_censored": False,
        "lifetime_status": "observed",
        "last_observed_soh": float(
            standard.iloc[-1]["soh"]
        ),
    }


def extract_cell(
    cycle_data_path: Path,
    timeseries_path: Path,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    cycle_key = cell_key_from_path(cycle_data_path)
    ts_key = cell_key_from_path(timeseries_path)

    if cycle_key != ts_key:
        raise ValueError(
            f"Mismatched file pair: {cycle_data_path.name} vs "
            f"{timeseries_path.name}"
        )

    protocol = parse_protocol(cycle_data_path)

    if not (
        np.isclose(protocol["soc_lower_pct"], 0.0)
        and np.isclose(protocol["soc_upper_pct"], 100.0)
    ):
        raise ValueError(
            f"{cycle_key}: expected 0-100 SOC protocol, got "
            f"{protocol['soc_window']}"
        )

    cycle_summary = read_cycle_summary(cycle_data_path)
    incomplete_capacity_cycles = list(
        cycle_summary.attrs.get(
            "incomplete_capacity_cycles",
            [],
        )
    )

    timeseries = read_timeseries(timeseries_path)

    cycle_summary, total_efc = attach_timeseries_efc(
        cycle_summary,
        timeseries,
    )

    (
        lower_cycle,
        upper_cycle,
        lower_efc,
        upper_efc,
    ) = select_reference_cycles(
        cycle_summary,
        protocol["discharge_c_rate"],
    )

    # EFC0 observation is the initial 0.5C charge curve. It is intentionally
    # independent of which discharge protocol is used for SOH.
    efc0_cycle = (
        1
        if 1 in cycle_summary.index
        else int(cycle_summary.index.min())
    )

    efc0_curve = extract_charge_curve_from_timeseries(
        timeseries,
        timeseries_path,
        efc0_cycle,
        protocol["charge_c_rate"],
    )
    lower_curve = extract_charge_curve_from_timeseries(
        timeseries,
        timeseries_path,
        lower_cycle,
        protocol["charge_c_rate"],
    )
    upper_curve = extract_charge_curve_from_timeseries(
        timeseries,
        timeseries_path,
        upper_cycle,
        protocol["charge_c_rate"],
    )

    curves = []
    for curve_type, cycle, efc, curve in [
        ("efc0", efc0_cycle, 0.0, efc0_curve),
        (
            "efc50_lower",
            lower_cycle,
            lower_efc,
            lower_curve,
        ),
        (
            "efc50_upper",
            upper_cycle,
            upper_efc,
            upper_curve,
        ),
    ]:
        out = curve.copy()
        out.insert(0, "cell_id", cycle_key)
        out.insert(1, "chemistry", "HG2")
        out.insert(2, "curve_type", curve_type)
        out["rpt_efc"] = float(efc)
        out["cycle_index"] = int(cycle)
        curves.append(out)

    curves = pd.concat(curves, ignore_index=True)

    denom = upper_efc - lower_efc
    if denom <= 0:
        raise ValueError(
            f"{cycle_key}: invalid EFC50 bracket "
            f"{lower_efc}..{upper_efc}"
        )

    weight_upper = (
        TARGET_EFC - lower_efc
    ) / denom
    weight_lower = 1.0 - weight_upper

    lifetime = calculate_lifetime(
        cycle_summary,
        protocol["discharge_c_rate"],
    )

    normal = normal_ageing_cycles(
        cycle_summary,
        protocol["discharge_c_rate"],
    )

    metadata = {
        "cell_id": cycle_key,
        "chemistry": "HG2",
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
        "current_A": (
            Q_NOM_AH * protocol["charge_c_rate"]
        ),
        "total_observed_efc": total_efc,
        "n_normal_ageing_cycles": int(len(normal)),
        "rpt_definition": (
            "0.5C constant-current charge observations from raw timeseries; "
            "cycle 1 for EFC0 and normal ageing cycles bracketing "
            "timeseries-integrated EFC50"
        ),
        "efc_definition": (
            "direct trapezoidal integral of absolute raw timeseries current "
            "divided by 2*Q_nom"
        ),
        "soh_definition": (
            "cycle_data discharge capacity normalized to the first cycle "
            "whose discharge current matches the filename-specified normal "
            "ageing discharge C-rate; special/doubled-capacity cycles excluded"
        ),
        "n_cycles": int(len(cycle_summary)),
        "n_incomplete_capacity_cycles": int(
            len(incomplete_capacity_cycles)
        ),
        "incomplete_capacity_cycles": ";".join(
            str(x)
            for x in incomplete_capacity_cycles
        ),
        "source_cycle_data": cycle_data_path.name,
        "source_timeseries": timeseries_path.name,
        **lifetime,
    }

    audit = cycle_summary.reset_index()
    normal_ids = set(normal.index.tolist())

    audit["is_normal_ageing_cycle"] = (
        audit["cycle_index"].isin(normal_ids)
    )
    audit["is_soh_baseline_cycle"] = (
        audit["cycle_index"]
        == lifetime["soh_baseline_cycle_index"]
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

    audit["soh"] = np.nan
    baseline_capacity = lifetime["initial_capacity_Ah"]
    mask = audit["is_normal_ageing_cycle"]
    audit.loc[mask, "soh"] = (
        audit.loc[mask, "ah_d"]
        / baseline_capacity
    )

    return curves, metadata, audit
