"""
Extract Farasis pouch-cell reference-performance-test (RPT) curves.

The pouch-cell source consists of two complementary files per cell:

1. <cell>_dchg_cap_rpt.xlsx
   - authoritative RPT sequence
   - RPT timestamp
   - measured discharge capacity
   - capacity-loss information

2. <cell>_single_parquet_with_soc_and_corrections.parquet
   - point-level time series
   - current (A)
   - voltage (V)
   - time_stamp
   - RPT label
   - temperature, SOC and step information
   - cumulative throughput fields

The parquet `rpt` column is used to select the exact RPT blocks listed in
the XLSX. No RPT detector is run across the ageing history.

Within each RPT block, the discharge observation is selected as the active
current segment closest to C/3 and with a decreasing voltage. The XLSX
discharge capacity is used as an additional consistency/selection criterion.

Output uses the common project convention:
    current_A >= 0
    direction = "discharge"
    curve_type in {efc0, efc50_lower, efc50_upper}

PyBaMM's current convention is not used to interpret the raw experimental
sign; the raw discharge direction is identified from the RPT itself.
"""

from __future__ import annotations

from pathlib import Path
from collections import Counter
import re

import numpy as np
import pandas as pd

try:
    import pyarrow.parquet as pq
except ImportError as exc:
    raise ImportError(
        "pyarrow is required on the HPC environment for streaming parquet input."
    ) from exc


Q_NOM_BY_TYPE = {
    # Match the corresponding simulation Q_rated values.
    "PA-b1": 74.273,
    "PA-b2": 74.273,
    "PA-b3": 74.273,
    "PB-b1": 76.0,
    "PB-b2": 76.0,
    "PC-b1": 76.0,
    "PC-b2": 76.0,
    "PD": 83.456,
}

# Experimental observations should terminate at the same lower-voltage event
# as the DFN simulations. Some pouch RPTs continue into a low-voltage hold /
# current-decay segment after first reaching the cutoff; that tail is not part
# of the constant-current observation used for inference.
LOWER_VOLTAGE_CUTOFF_BY_TYPE = {
    "PA-b1": 2.75,
    "PA-b2": 2.75,
    "PA-b3": 2.75,
    "PB-b1": 2.75,
    "PB-b2": 2.75,
    "PC-b1": 2.75,
    "PC-b2": 2.75,
    "PD": 2.50,
}
LOWER_VOLTAGE_CUTOFF_TOLERANCE_V = 0.005

REQUIRED_PARQUET_COLUMNS = [
    "time_stamp",
    "del_time",
    "current (A)",
    "voltage (V)",
    "step_no",
    "temp",
    "rpt",
    "soc",
]

OPTIONAL_PARQUET_COLUMNS = [
    "source",
    "cv_hold",
    "net_thrgh_ah",
    "total_chg_thrgh_ah_rounded",
    "total_dischg_thrgh_ah_rounded",
    "total_energy_thrgh_kwh_rounded",
]

C3_TARGET = 1.0 / 3.0
ACTIVE_CURRENT_A = 0.05
MIN_RUN_ROWS = 20
MIN_VOLTAGE_DROP_V = 0.05


def _normalise_xlsx_header(value) -> str:
    """Normalise XLSX column names across pouch-data protocol variants."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""

    value = str(value).strip().lower()
    value = value.replace("%", " percent ")
    value = re.sub(r"\([^)]*\)", " ", value)
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def _xlsx_column_role(value) -> str | None:
    """Map common pouch RPT header variants to the three required roles."""
    name = _normalise_xlsx_header(value)

    if not name:
        return None

    rpt_aliases = {
        "rpt",
        "rpt_no",
        "rpt_num",
        "rpt_number",
        "rpt_index",
    }
    if name in rpt_aliases or ("rpt" in name and ("number" in name or "num" in name)):
        return "RPT Number"

    time_aliases = {
        "time_stamp",
        "timestamp",
        "date_time",
        "datetime",
        "rpt_time_stamp",
        "rpt_timestamp",
        "rpt_date_time",
    }
    if name in time_aliases:
        return "time_stamp"
    if ("time" in name and "stamp" in name and not any(token in name for token in ("dcr", "pulse"))):
        return "time_stamp"

    # Prefer an explicitly discharge-labelled capacity column. Units such as
    # '(Ah)' are removed by _normalise_xlsx_header(). Exclude loss/retention
    # fields, which occur in the same workbooks.
    is_capacity = "cap" in name or "capacity" in name
    is_discharge = any(token in name for token in ("discharge", "dchg", "dischg", "disch"))
    excluded = any(token in name for token in ("loss", "retention", "fade", "percent"))

    if is_capacity and is_discharge and not excluded:
        return "discharge_cap"

    # Some protocol variants use a generic capacity column in an XLSX whose
    # filename already identifies it as the discharge-capacity RPT table.
    generic_capacity_aliases = {
        "capacity",
        "capacity_ah",
        "cap",
        "cap_ah",
        "discharge_ah",
        "dchg_ah",
        "dischg_ah",
        "disch_ah",
        "q_discharge",
        "q_dchg",
    }
    if name in generic_capacity_aliases and not excluded:
        return "discharge_cap"

    return None


def _detect_xlsx_header_row(xlsx_path: Path, max_rows: int = 12) -> int:
    """Detect the header row in case a workbook has leading title rows."""
    preview = pd.read_excel(
        xlsx_path,
        header=None,
        nrows=max_rows,
    )

    best_row = 0
    best_roles: set[str] = set()

    for row_idx, row in preview.iterrows():
        roles = {
            role
            for value in row.tolist()
            if (role := _xlsx_column_role(value)) is not None
        }

        if len(roles) > len(best_roles):
            best_row = int(row_idx)
            best_roles = roles

        if {"RPT Number", "time_stamp", "discharge_cap"}.issubset(roles):
            return int(row_idx)

    # Returning the best row gives the caller a more informative column dump
    # if a required role still cannot be found.
    return best_row


def read_capacity_table(xlsx_path: Path) -> pd.DataFrame:
    """Read and canonicalise the RPT/capacity table across protocol variants."""
    header_row = _detect_xlsx_header_row(xlsx_path)
    df = pd.read_excel(
        xlsx_path,
        header=header_row,
    )

    rename = {}
    role_sources: dict[str, list[str]] = {}

    for column in df.columns:
        role = _xlsx_column_role(column)
        if role is None:
            continue
        role_sources.setdefault(role, []).append(str(column))

    # Ambiguity should fail loudly rather than silently selecting the wrong
    # capacity/timestamp column. Exact canonical names take precedence.
    for role in ("RPT Number", "time_stamp", "discharge_cap"):
        sources = role_sources.get(role, [])
        if role in df.columns:
            selected = role
        elif len(sources) == 1:
            selected = sources[0]
        elif len(sources) > 1:
            exact_normalised = [
                source for source in sources
                if _normalise_xlsx_header(source) == _normalise_xlsx_header(role)
            ]
            if len(exact_normalised) == 1:
                selected = exact_normalised[0]
            else:
                raise ValueError(
                    f"{xlsx_path}: ambiguous XLSX columns for {role!r}: {sources}"
                )
        else:
            selected = None

        if selected is not None and selected != role:
            rename[selected] = role

    if header_row != 0 or rename:
        mapping_text = ", ".join(
            f"{source!r} -> {target!r}"
            for source, target in rename.items()
        )
        print(
            f"    XLSX schema: header row {header_row + 1}; "
            f"{mapping_text if mapping_text else 'canonical column names'}"
        )

    df = df.rename(columns=rename)

    required = {"RPT Number", "time_stamp", "discharge_cap"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{xlsx_path}: missing required XLSX columns after header "
            f"normalisation: {sorted(missing)}; header_row={header_row}; "
            f"available columns={list(map(str, df.columns))}"
        )

    out = df.copy()

    # Some PB/PC capacity workbooks contain multiple measurements per RPT and
    # explicitly flag partial/invalid measurements. Prefer the non-outlier
    # observations before collapsing to one row per RPT.
    outlier_columns = [
        column for column in out.columns
        if _normalise_xlsx_header(column) in {"is_outlier", "outlier"}
    ]
    if len(outlier_columns) == 1:
        outlier_col = outlier_columns[0]
        raw_flag = out[outlier_col]
        if raw_flag.dtype == bool:
            is_outlier = raw_flag.fillna(False)
        else:
            normalised_flag = raw_flag.astype(str).str.strip().str.lower()
            is_outlier = normalised_flag.isin({"true", "1", "yes", "y"})
        out = out.loc[~is_outlier].copy()

    out["rpt_number"] = (
        out["RPT Number"]
        .astype(str)
        .str.extract(r"(\d+)", expand=False)
    )
    out["rpt_number"] = pd.to_numeric(
        out["rpt_number"], errors="coerce"
    )
    out["time_stamp"] = pd.to_datetime(
        out["time_stamp"], errors="coerce"
    )
    out["discharge_cap"] = pd.to_numeric(
        out["discharge_cap"], errors="coerce"
    )

    out = out.loc[
        out["rpt_number"].notna()
        & out["time_stamp"].notna()
        & out["discharge_cap"].notna()
    ].copy()

    out["rpt_number"] = out["rpt_number"].astype(int)
    out = (
        out.sort_values("rpt_number")
        .drop_duplicates("rpt_number", keep="first")
        .reset_index(drop=True)
    )

    if out.empty:
        raise ValueError(f"{xlsx_path}: no valid RPT rows")

    out["soh"] = (
        out["discharge_cap"] / float(out.iloc[0]["discharge_cap"])
    )

    return out


def _available_columns(parquet_path: Path) -> list[str]:
    return pq.ParquetFile(parquet_path).schema_arrow.names


def _select_columns(parquet_path: Path) -> list[str]:
    available = set(_available_columns(parquet_path))

    missing = set(REQUIRED_PARQUET_COLUMNS) - available
    if missing:
        raise ValueError(
            f"{parquet_path}: missing required parquet columns: "
            f"{sorted(missing)}"
        )

    return REQUIRED_PARQUET_COLUMNS + [
        c for c in OPTIONAL_PARQUET_COLUMNS
        if c in available
    ]


def _rpt_value_to_int(value) -> int | None:
    """Convert the parquet float RPT label to an integer RPT number."""
    if value is None:
        return None

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(value):
        return None

    rounded = int(round(value))
    if not np.isclose(value, rounded, atol=1e-8):
        return None

    return rounded


def _integrated_throughput(
    current: np.ndarray,
    del_time: np.ndarray,
    timestamps: pd.Series,
) -> np.ndarray:
    """
    Return per-row bidirectional Ah throughput increments.

    `del_time` is the preferred corrected interval. Timestamp differences are
    used when an interval is missing/invalid.
    """
    current = np.asarray(current, dtype=float)
    del_time = np.asarray(del_time, dtype=float)
    ts = pd.to_datetime(timestamps, errors="coerce")

    dt = del_time.copy()

    invalid = ~np.isfinite(dt) | (dt < 0)

    if np.any(invalid):
        ts_seconds = ts.astype("int64").to_numpy(dtype=float) / 1e9
        delta = np.diff(ts_seconds, prepend=np.nan)
        usable = np.isfinite(delta) & (delta >= 0)
        dt[invalid & usable] = delta[invalid & usable]

    dt = np.where(
        np.isfinite(dt) & (dt >= 0),
        dt,
        0.0,
    )

    # Associate each interval with the measured current at the end of it.
    return np.abs(current) * dt / 3600.0


def _active_runs(current: np.ndarray) -> list[tuple[int, int]]:
    """
    Find contiguous active-current runs, splitting when the current changes
    sign. RPT rest/charge portions therefore cannot be mistaken for the
    discharge segment.
    """
    active = np.abs(current) > ACTIVE_CURRENT_A

    runs = []
    start = None
    previous_sign = None

    for i, is_active in enumerate(active):
        if not is_active:
            if start is not None:
                runs.append((start, i))
                start = None
                previous_sign = None
            continue

        sign = np.sign(current[i])

        if start is None:
            start = i
            previous_sign = sign
        elif sign != previous_sign:
            runs.append((start, i))
            start = i
            previous_sign = sign

    if start is not None:
        runs.append((start, len(current)))

    return runs


def _candidate_from_run(
    frame: pd.DataFrame,
    start: int,
    end: int,
    q_nom_ah: float,
    xlsx_capacity_ah: float,
) -> dict | None:
    if end - start < MIN_RUN_ROWS:
        return None

    sub = frame.iloc[start:end].copy()

    time = pd.to_datetime(
        sub["time_stamp"], errors="coerce"
    )
    current = pd.to_numeric(
        sub["current (A)"], errors="coerce"
    ).to_numpy(dtype=float)
    voltage = pd.to_numeric(
        sub["voltage (V)"], errors="coerce"
    ).to_numpy(dtype=float)

    if (
        time.isna().any()
        or not np.isfinite(current).all()
        or not np.isfinite(voltage).all()
    ):
        return None

    t_s = (
        time - time.iloc[0]
    ).dt.total_seconds().to_numpy(dtype=float)

    if len(t_s) < MIN_RUN_ROWS or np.any(np.diff(t_s) <= 0):
        return None

    duration_s = float(t_s[-1])
    if duration_s <= 0:
        return None

    discharge_magnitude = np.abs(current)
    capacity_ah = float(
        np.trapezoid(
            discharge_magnitude,
            t_s,
        ) / 3600.0
    )

    median_current = float(
        np.median(discharge_magnitude)
    )
    c_rate = median_current / q_nom_ah

    # A discharge should have a positive voltage drop.
    n_edge = min(20, len(voltage))
    voltage_start = float(np.median(voltage[:n_edge]))
    voltage_end = float(np.median(voltage[-n_edge:]))
    voltage_drop = voltage_start - voltage_end

    # The XLSX capacity is the best available RPT-level reference.
    capacity_relative_error = (
        abs(capacity_ah - xlsx_capacity_ah)
        / max(abs(xlsx_capacity_ah), 1e-12)
    )

    # Score only after identifying a discharge-like segment. Lower is better.
    score = (
        abs(c_rate - C3_TARGET) / 0.10
        + 2.0 * capacity_relative_error
        + max(0.0, MIN_VOLTAGE_DROP_V - voltage_drop) / 0.05
    )

    return {
        "start": start,
        "end": end,
        "duration_s": duration_s,
        "capacity_Ah": capacity_ah,
        "median_current_A": median_current,
        "c_rate": c_rate,
        "voltage_start_V": voltage_start,
        "voltage_end_V": voltage_end,
        "voltage_drop_V": voltage_drop,
        "capacity_relative_error": capacity_relative_error,
        "score": float(score),
    }



def _trim_at_lower_voltage_cutoff(
    curve: pd.DataFrame,
    cutoff_v: float,
    tolerance_v: float = LOWER_VOLTAGE_CUTOFF_TOLERANCE_V,
) -> tuple[pd.DataFrame, dict]:
    """
    Truncate a discharge observation at first arrival at the lower cutoff.

    The first cutoff-region sample is retained. Only the subsequent low-voltage
    hold/current-decay tail is removed. If the curve never reaches the cutoff
    region, it is returned unchanged and the audit explicitly records that.
    """
    if curve.empty:
        raise ValueError("Cannot trim an empty discharge curve")

    out = curve.copy().reset_index(drop=True)
    voltage = pd.to_numeric(
        out["voltage_V"], errors="coerce"
    ).to_numpy(dtype=float)
    time_s = pd.to_numeric(
        out["time_s"], errors="coerce"
    ).to_numpy(dtype=float)
    current = pd.to_numeric(
        out["current_A"], errors="coerce"
    ).to_numpy(dtype=float)

    if not (
        np.isfinite(voltage).all()
        and np.isfinite(time_s).all()
        and np.isfinite(current).all()
    ):
        raise ValueError("Non-finite values in discharge curve before trimming")

    raw_points = int(len(out))
    raw_duration_s = float(time_s[-1])
    raw_capacity_ah = float(
        np.trapezoid(current, time_s) / 3600.0
    )

    trigger_v = float(cutoff_v + tolerance_v)
    hits = np.flatnonzero(voltage <= trigger_v)

    if len(hits):
        trim_index = int(hits[0])
        cutoff_reached = True
    else:
        trim_index = raw_points - 1
        cutoff_reached = False

    out = out.iloc[: trim_index + 1].copy().reset_index(drop=True)

    out["time_s"] = (
        pd.to_numeric(out["time_s"], errors="coerce")
        - float(out["time_s"].iloc[0])
    )

    trimmed_time = out["time_s"].to_numpy(dtype=float)
    trimmed_current = out["current_A"].to_numpy(dtype=float)
    trimmed_duration_s = float(trimmed_time[-1])
    trimmed_capacity_ah = float(
        np.trapezoid(trimmed_current, trimmed_time) / 3600.0
    )

    info = {
        "lower_voltage_cutoff_V": float(cutoff_v),
        "lower_voltage_cutoff_tolerance_V": float(tolerance_v),
        "lower_voltage_trigger_V": trigger_v,
        "lower_voltage_cutoff_reached": bool(cutoff_reached),
        "cutoff_voltage_at_trim_V": (
            float(voltage[trim_index]) if cutoff_reached else np.nan
        ),
        "raw_points": raw_points,
        "trimmed_points": int(len(out)),
        "points_removed": raw_points - int(len(out)),
        "raw_duration_s": raw_duration_s,
        "trimmed_duration_s": trimmed_duration_s,
        "tail_removed_s": raw_duration_s - trimmed_duration_s,
        "tail_removed_fraction": (
            (raw_duration_s - trimmed_duration_s) / raw_duration_s
            if raw_duration_s > 0 else 0.0
        ),
        "raw_capacity_Ah": raw_capacity_ah,
        "trimmed_capacity_Ah": trimmed_capacity_ah,
        "tail_capacity_removed_Ah": raw_capacity_ah - trimmed_capacity_ah,
    }

    return out, info

def _find_discharge_segment(
    frame: pd.DataFrame,
    q_nom_ah: float,
    xlsx_capacity_ah: float,
    lower_voltage_cutoff_v: float,
) -> tuple[pd.DataFrame, list[dict], dict]:
    """
    Select the C/3 discharge from one explicitly RPT-labelled parquet block.

    This is deliberately NOT an RPT detector. The parquet `rpt` column has
    already identified the RPT. We only select the discharge portion within
    that block.
    """
    if frame.empty:
        raise ValueError("Empty RPT frame")

    current = pd.to_numeric(
        frame["current (A)"], errors="coerce"
    ).to_numpy(dtype=float)

    candidates = []

    for start, end in _active_runs(current):
        candidate = _candidate_from_run(
            frame,
            start,
            end,
            q_nom_ah,
            xlsx_capacity_ah,
        )

        if candidate is None:
            continue

        # Require discharge-like voltage evolution.
        if candidate["voltage_drop_V"] <= MIN_VOLTAGE_DROP_V:
            continue

        candidates.append(candidate)

    if not candidates:
        raise ValueError(
            "No discharge segment found in RPT block "
            f"(expected approximately C/3 and decreasing voltage; "
            f"XLSX capacity={xlsx_capacity_ah:.3f} Ah)"
        )

    best = min(
        candidates,
        key=lambda x: x["score"],
    )

    result = frame.iloc[
        best["start"]:best["end"]
    ].copy()

    result["time_s"] = (
        pd.to_datetime(result["time_stamp"])
        - pd.to_datetime(result["time_stamp"]).iloc[0]
    ).dt.total_seconds()

    result["voltage_V"] = pd.to_numeric(
        result["voltage (V)"],
        errors="coerce",
    )

    result["current_A"] = np.abs(
        pd.to_numeric(
            result["current (A)"],
            errors="coerce",
        )
    )

    result = result[
        [
            "time_s",
            "voltage_V",
            "current_A",
            "soc",
            "temp",
            "step_no",
            "time_stamp",
        ]
    ].copy()

    result, trim_info = _trim_at_lower_voltage_cutoff(
        result,
        cutoff_v=lower_voltage_cutoff_v,
    )

    return result, candidates, trim_info


def _interpolate_lifetime(
    rpt_summary: pd.DataFrame,
    threshold: float = 0.90,
) -> dict:
    ordered = (
        rpt_summary
        .sort_values("rpt_efc")
        .reset_index(drop=True)
    )

    soh = ordered["soh"].to_numpy(dtype=float)
    efc = ordered["rpt_efc"].to_numpy(dtype=float)

    crossing = np.flatnonzero(soh <= threshold)

    if len(crossing) == 0:
        return {
            "cycle_life_efc": float(efc[-1]),
            "cycle_life_censored": True,
            "lifetime_status": "censored_end_of_observation",
            "last_observed_soh": float(soh[-1]),
        }

    upper = int(crossing[0])

    if upper == 0:
        return {
            "cycle_life_efc": float(efc[0]),
            "cycle_life_censored": False,
            "lifetime_status": "threshold_at_initial_rpt",
            "last_observed_soh": float(soh[-1]),
        }

    e0, e1 = efc[upper - 1], efc[upper]
    s0, s1 = soh[upper - 1], soh[upper]

    if np.isclose(s0, s1):
        life = e1
    else:
        weight = (threshold - s0) / (s1 - s0)
        life = e0 + weight * (e1 - e0)

    return {
        "cycle_life_efc": float(life),
        "cycle_life_censored": False,
        "lifetime_status": "observed",
        "last_observed_soh": float(soh[-1]),
    }


def _make_rpt_summary(
    xlsx: pd.DataFrame,
    rpt_efc: dict[int, float],
    extracted: dict[int, pd.DataFrame],
) -> pd.DataFrame:
    rows = []

    for _, row in xlsx.iterrows():
        rpt = int(row["rpt_number"])

        if rpt not in rpt_efc or rpt not in extracted:
            continue

        curve = extracted[rpt]

        rows.append(
            {
                "rpt_index": rpt,
                "rpt_efc": float(rpt_efc[rpt]),
                "capacity_Ah": float(row["discharge_cap"]),
                "soh": float(row["soh"]),
                "time_stamp": row["time_stamp"],
                "curve_duration_s": float(
                    curve["time_s"].iloc[-1]
                ),
                "curve_capacity_Ah": float(
                    np.trapezoid(
                        curve["current_A"].to_numpy(),
                        curve["time_s"].to_numpy(),
                    ) / 3600.0
                ),
                "median_current_A": float(
                    curve["current_A"].median()
                ),
                "mean_temperature_C": float(
                    pd.to_numeric(
                        curve["temp"],
                        errors="coerce",
                    ).median()
                ),
            }
        )

    result = (
        pd.DataFrame(rows)
        .sort_values("rpt_efc")
        .reset_index(drop=True)
    )

    if result.empty:
        raise ValueError(
            "No RPTs were successfully extracted"
        )

    return result


def _weighted_median_from_counts(counts: Counter) -> float:
    """Return the weighted median of a compact value->count table."""
    if not counts:
        return float("nan")

    items = sorted(counts.items())
    total = sum(count for _, count in items)
    midpoint = (total - 1) / 2.0
    cumulative = 0

    for value, count in items:
        cumulative += count
        if cumulative > midpoint:
            return float(value)

    return float(items[-1][0])


def extract_cell(
    parquet_path: Path,
    xlsx_path: Path,
    cell_id: str,
    chemistry: str,
    q_nom_ah: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    """
    Extract EFC0 and the two RPTs bracketing EFC50.

    The parquet is streamed once. Only rows belonging to RPT labels listed in
    the XLSX are retained.
    """
    xlsx = read_capacity_table(xlsx_path)

    if chemistry not in LOWER_VOLTAGE_CUTOFF_BY_TYPE:
        raise ValueError(
            f"No lower-voltage cutoff configured for pouch chemistry {chemistry!r}"
        )
    lower_voltage_cutoff_v = LOWER_VOLTAGE_CUTOFF_BY_TYPE[chemistry]

    target_rpts = set(
        int(x) for x in xlsx["rpt_number"]
    )

    columns = _select_columns(parquet_path)
    parquet = pq.ParquetFile(parquet_path)

    retained = {
        rpt: []
        for rpt in target_rpts
    }

    # The parquet `rpt` labels are not assumed to be chronological. In the
    # supplied pouch data they may be assigned in the opposite order to the
    # XLSX RPT numbers. We therefore record each label's actual first
    # timestamp and map it to the chronological XLSX RPT sequence later.
    rpt_start_efc = {}
    rpt_start_time = {}
    cumulative_throughput_ah = 0.0
    seen_rpts = set()

    # Keep a compact frequency table of active-current magnitudes instead of
    # storing millions of Python floats. Currents are quantized to 1 mA,
    # which is far more precise than needed for cycling C-rate metadata.
    full_file_charge_current_counts = Counter()
    full_file_discharge_current_counts = Counter()

    for batch in parquet.iter_batches(
        batch_size=250_000,
        columns=columns,
    ):
        frame = batch.to_pandas()

        frame["rpt_int"] = (
            pd.to_numeric(
                frame["rpt"],
                errors="coerce",
            )
            .round()
            .astype("Int64")
        )

        current = pd.to_numeric(
            frame["current (A)"],
            errors="coerce",
        ).to_numpy(dtype=float)

        del_time = pd.to_numeric(
            frame["del_time"],
            errors="coerce",
        ).to_numpy(dtype=float)

        increments = _integrated_throughput(
            current,
            del_time,
            frame["time_stamp"],
        )

        # Whole-file condition diagnostics.
        positive = np.abs(
            current[current > ACTIVE_CURRENT_A]
        )
        negative = np.abs(
            current[current < -ACTIVE_CURRENT_A]
        )

        if len(positive):
            values, counts = np.unique(
                np.round(positive, 3),
                return_counts=True,
            )
            full_file_charge_current_counts.update(
                {float(v): int(c) for v, c in zip(values, counts)}
            )

        if len(negative):
            values, counts = np.unique(
                np.round(negative, 3),
                return_counts=True,
            )
            full_file_discharge_current_counts.update(
                {float(v): int(c) for v, c in zip(values, counts)}
            )

        # Do not accumulate full-file temperature samples. Temperature used
        # in the output metadata is calculated from the extracted EFC0 RPT
        # curve below, so retaining the entire parquet temperature stream was
        # both unnecessary and extremely memory-intensive.

        # Assign EFC at the first row of each RPT block.
        for local_idx, rpt_value in enumerate(
            frame["rpt_int"].to_numpy()
        ):
            if pd.isna(rpt_value):
                cumulative_throughput_ah += (
                    increments[local_idx]
                )
                continue

            rpt = int(rpt_value)

            if (
                rpt in target_rpts
                and rpt not in seen_rpts
            ):
                # Do NOT use the rounded cumulative-throughput columns here.
                # They are coarse and, more importantly, are not the reliable
                # EFC coordinate for these processed files. Integrate the
                # actual current/time stream instead.
                rpt_start_efc[rpt] = (
                    cumulative_throughput_ah
                    / (2.0 * q_nom_ah)
                )
                rpt_start_time[rpt] = pd.to_datetime(
                    frame.iloc[local_idx]["time_stamp"]
                )
                seen_rpts.add(rpt)

            cumulative_throughput_ah += (
                increments[local_idx]
            )

        mask = frame["rpt_int"].isin(
            list(target_rpts)
        )

        if mask.any():
            selected = frame.loc[
                mask,
                [
                    "time_stamp",
                    "current (A)",
                    "voltage (V)",
                    "step_no",
                    "temp",
                    "rpt_int",
                    "soc",
                ],
            ].copy()

            for rpt, group in selected.groupby(
                "rpt_int"
            ):
                retained[int(rpt)].append(
                    group.drop(
                        columns="rpt_int"
                    )
                )

    missing_rpts = (
        target_rpts
        - set(retained)
    )
    missing_rpts = {
        rpt
        for rpt in missing_rpts
        if not retained.get(rpt)
    }

    if missing_rpts:
        raise ValueError(
            f"{cell_id}: RPT labels from XLSX missing in parquet: "
            f"{sorted(missing_rpts)}"
        )

    # Map parquet RPT labels to XLSX RPT numbers by chronological timestamp.
    # This is necessary because the parquet `rpt` labels are not guaranteed to
    # use the same numbering direction as the XLSX (the first PA-b1 result
    # demonstrates the reverse-order case).
    parquet_labels = sorted(
        rpt_start_time,
        key=lambda label: rpt_start_time[label],
    )
    xlsx_rows = list(
        xlsx.sort_values("time_stamp").itertuples(index=False)
    )

    if len(parquet_labels) != len(xlsx_rows):
        raise ValueError(
            f"{cell_id}: parquet contains {len(parquet_labels)} RPT labels "
            f"but XLSX contains {len(xlsx_rows)} RPT rows"
        )

    xlsx_to_parquet = {}
    mapping_rows = []
    for xlsx_row, parquet_label in zip(
        xlsx_rows, parquet_labels
    ):
        xlsx_rpt = int(xlsx_row.rpt_number)
        xlsx_to_parquet[xlsx_rpt] = int(parquet_label)
        offset_s = (
            rpt_start_time[parquet_label]
            - xlsx_row.time_stamp
        ).total_seconds()
        mapping_rows.append(
            {
                "rpt_index": xlsx_rpt,
                "parquet_rpt_label": int(parquet_label),
                "xlsx_timestamp": xlsx_row.time_stamp,
                "parquet_first_timestamp": rpt_start_time[parquet_label],
                "timestamp_offset_s": float(offset_s),
            }
        )

    extracted = {}
    extraction_audit = []

    for _, xlsx_row in xlsx.iterrows():
        rpt = int(xlsx_row["rpt_number"])
        parquet_rpt = xlsx_to_parquet[rpt]

        raw_rpt = pd.concat(
            retained[parquet_rpt],
            ignore_index=True,
        )

        raw_rpt = (
            raw_rpt
            .sort_values("time_stamp")
            .reset_index(drop=True)
        )

        curve, candidates, trim_info = _find_discharge_segment(
            raw_rpt,
            q_nom_ah,
            float(xlsx_row["discharge_cap"]),
            lower_voltage_cutoff_v,
        )

        extracted[rpt] = curve

        best = min(
            candidates,
            key=lambda x: x["score"],
        )

        extraction_audit.append(
            {
                "rpt_index": rpt,
                "parquet_rpt_label": parquet_rpt,
                "n_raw_rows": len(raw_rpt),
                "n_curve_rows": len(curve),
                "curve_duration_s": float(
                    curve["time_s"].iloc[-1]
                ),
                "curve_capacity_Ah": float(
                    np.trapezoid(
                        curve["current_A"].to_numpy(),
                        curve["time_s"].to_numpy(),
                    ) / 3600.0
                ),
                "xlsx_capacity_Ah": float(
                    xlsx_row["discharge_cap"]
                ),
                "capacity_relative_error": (
                    best["capacity_relative_error"]
                ),
                "median_current_A": float(
                    curve["current_A"].median()
                ),
                "c_rate": float(
                    curve["current_A"].median()
                    / q_nom_ah
                ),
                "start_voltage_V": float(
                    curve["voltage_V"].iloc[0]
                ),
                "end_voltage_V": float(
                    curve["voltage_V"].iloc[-1]
                ),
                "n_candidates": len(candidates),
                "selected_score": best["score"],
                "pretrim_run_capacity_Ah": best["capacity_Ah"],
                "pretrim_capacity_relative_error": best[
                    "capacity_relative_error"
                ],
                "lower_voltage_cutoff_V": trim_info[
                    "lower_voltage_cutoff_V"
                ],
                "lower_voltage_trigger_V": trim_info[
                    "lower_voltage_trigger_V"
                ],
                "lower_voltage_cutoff_reached": trim_info[
                    "lower_voltage_cutoff_reached"
                ],
                "raw_curve_rows": trim_info["raw_points"],
                "trimmed_curve_rows": trim_info["trimmed_points"],
                "points_removed_after_cutoff": trim_info["points_removed"],
                "raw_curve_duration_s": trim_info["raw_duration_s"],
                "trimmed_curve_duration_s": trim_info["trimmed_duration_s"],
                "tail_removed_s": trim_info["tail_removed_s"],
                "tail_removed_fraction": trim_info["tail_removed_fraction"],
                "raw_curve_capacity_Ah": trim_info["raw_capacity_Ah"],
                "trimmed_curve_capacity_Ah": trim_info["trimmed_capacity_Ah"],
                "tail_capacity_removed_Ah": trim_info[
                    "tail_capacity_removed_Ah"
                ],
            }
        )

    if 0 not in extracted:
        raise ValueError(
            f"{cell_id}: RPT0 was not successfully extracted"
        )

    # Shift the integrated-throughput coordinate so the beginning of XLSX
    # RPT0 is exactly EFC0. Use the chronological XLSX->parquet mapping.
    efc0_parquet_label = xlsx_to_parquet[0]
    efc0_raw = float(
        rpt_start_efc[efc0_parquet_label]
    )

    rpt_efc = {}
    for rpt, parquet_rpt in xlsx_to_parquet.items():
        rpt_efc[rpt] = float(
            rpt_start_efc[parquet_rpt] - efc0_raw
        )

    # The integrated throughput coordinate must be monotonic in chronological
    # RPT order. Fail loudly if the source time/current stream violates this.
    ordered_efc = np.array(
        [rpt_efc[int(r)] for r in xlsx["rpt_number"]],
        dtype=float,
    )
    if np.any(np.diff(ordered_efc) < -1e-8):
        raise ValueError(
            f"{cell_id}: integrated RPT EFC is not monotonic after timestamp "
            f"mapping: {np.round(ordered_efc, 3).tolist()}"
        )

    summary = _make_rpt_summary(
        xlsx,
        rpt_efc,
        extracted,
    )

    mapping_df = pd.DataFrame(mapping_rows)
    audit_df = pd.DataFrame(extraction_audit)
    if not mapping_df.empty and not audit_df.empty:
        audit_df = audit_df.merge(
            mapping_df[
                [
                    "rpt_index",
                    "xlsx_timestamp",
                    "parquet_first_timestamp",
                    "timestamp_offset_s",
                ]
            ],
            on="rpt_index",
            how="left",
        )

    if np.any(
        np.diff(
            summary["rpt_efc"].to_numpy(
                dtype=float
            )
        ) <= 0
    ):
        raise ValueError(
            f"{cell_id}: non-increasing RPT EFC values: "
            f"{summary['rpt_efc'].round(3).tolist()}"
        )

    below = summary.loc[
        summary["rpt_efc"] < 50.0
    ]
    above = summary.loc[
        summary["rpt_efc"] > 50.0
    ]

    if below.empty or above.empty:
        raise ValueError(
            f"{cell_id}: EFC50 is not bracketed by extracted RPTs; "
            f"EFCs={summary['rpt_efc'].round(3).tolist()}"
        )

    lower = below.iloc[-1]
    upper = above.iloc[0]

    weight_upper = (
        50.0 - float(lower["rpt_efc"])
    ) / (
        float(upper["rpt_efc"])
        - float(lower["rpt_efc"])
    )

    selected = {
        "efc0": int(
            summary.iloc[0]["rpt_index"]
        ),
        "efc50_lower": int(
            lower["rpt_index"]
        ),
        "efc50_upper": int(
            upper["rpt_index"]
        ),
    }

    curve_frames = []

    for curve_type, rpt in selected.items():
        curve = extracted[rpt].copy()

        curve["cell_id"] = cell_id
        curve["chemistry"] = chemistry
        curve["curve_type"] = curve_type
        curve["rpt_efc"] = float(
            summary.loc[
                summary["rpt_index"].eq(rpt),
                "rpt_efc",
            ].iloc[0]
        )
        curve["rpt_number"] = rpt
        curve["source_rpt"] = f"rpt{rpt}"

        curve_frames.append(
            curve[
                [
                    "cell_id",
                    "chemistry",
                    "curve_type",
                    "time_s",
                    "voltage_V",
                    "current_A",
                    "rpt_efc",
                    "rpt_number",
                    "source_rpt",
                ]
            ]
        )

    curves = pd.concat(
        curve_frames,
        ignore_index=True,
    )

    lifetime = _interpolate_lifetime(
        summary,
        threshold=0.90,
    )

    efc0_curve = extracted[
        selected["efc0"]
    ]

    temperature = float(
        pd.to_numeric(
            efc0_curve["temp"],
            errors="coerce",
        ).median()
    )

    rpt_current = float(
        efc0_curve["current_A"].median()
    )

    metadata = {
        "cell_id": cell_id,
        "chemistry": chemistry,
        "direction": "discharge",
        "q_nom_Ah": q_nom_ah,
        "lower_voltage_cutoff_V": float(lower_voltage_cutoff_v),
        "lower_voltage_cutoff_tolerance_V": (
            LOWER_VOLTAGE_CUTOFF_TOLERANCE_V
        ),
        "efc0": 0.0,
        "efc50_lower": float(
            lower["rpt_efc"]
        ),
        "efc50_upper": float(
            upper["rpt_efc"]
        ),
        "weight_lower": float(
            1.0 - weight_upper
        ),
        "weight_upper": float(
            weight_upper
        ),
        "efc0_rpt_index": selected[
            "efc0"
        ],
        "efc50_lower_rpt_index": selected[
            "efc50_lower"
        ],
        "efc50_upper_rpt_index": selected[
            "efc50_upper"
        ],
        "n_rpts_extracted": int(
            len(summary)
        ),
        "initial_capacity_Ah": float(
            summary.iloc[0]["capacity_Ah"]
        ),
        "temperature_C": temperature,
        "rpt_c_rate": rpt_current / q_nom_ah,
        "rpt_current_A": rpt_current,
        "charge_c_rate": (
            _weighted_median_from_counts(
                full_file_charge_current_counts
            ) / q_nom_ah
            if full_file_charge_current_counts
            else np.nan
        ),
        "discharge_c_rate": (
            _weighted_median_from_counts(
                full_file_discharge_current_counts
            ) / q_nom_ah
            if full_file_discharge_current_counts
            else rpt_current / q_nom_ah
        ),
        "cycling_condition_rate_source": (
            "median_active_current_over_full_parquet"
        ),
        "lifetime_soh_threshold": 0.90,
        **lifetime,
        "source_parquet": parquet_path.name,
        "source_capacity_xlsx": xlsx_path.name,
        "dataset_provenance": (
            "Farasis pouch-cell processed parquet + RPT capacity workbook"
        ),
        "efc_definition": (
            "bidirectional Ah throughput/(2*nominal capacity), "
            "assigned at the start of each RPT and zeroed at RPT0"
        ),
        "rpt_definition": (
            "parquet rows labelled by the XLSX RPT number; "
            "within each labelled RPT, the discharge segment closest to C/3 "
            "and with decreasing voltage is selected"
        ),
    }

    return (
        curves,
        summary,
        metadata,
        audit_df,
    )
