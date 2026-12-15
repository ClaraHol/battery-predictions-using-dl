"""
LG-MJ1 VITO RPT/lifetime extraction, strategy v2.

Purpose
-------
Re-run the LG-MJ1 lifetime reconstruction with a less brittle detector for the
standard 1C discharge used by the EVERLASTING SOH definition.

The source report defines SOH from the 1C CC discharge measured at each
check-up, specifically the SECOND standard cycle of the check-up, with the
second standard cycle of the first check-up as the initial capacity.

Strategy v2
-----------
1. Keep the existing filename parsing and reset-safe elapsed-time/EFC
   reconstruction from extract_curve_lg_mj1.py.
2. Detect candidate full 1C discharges using a BROAD physical window rather
   than requiring current to be -3.5 +/- 0.40 A.
3. Use several independent checks:
      - discharge direction
      - median current / nominal capacity
      - full voltage excursion
      - duration
      - integrated discharge capacity
      - recorded discharge-capacity counter
4. Group nearby 1C candidates into check-ups using a much wider temporal
   window than the previous 12 h rule.
5. Select the SECOND candidate in each check-up whenever two or more candidates
   are present. A single candidate is retained but explicitly flagged as
   "single_candidate" rather than silently treating it as the documented
   second cycle.
6. Emit a detailed candidate/check-up audit so the detection can be inspected
   before using the resulting lifetime.

This is intentionally an audit/reconstruction strategy. It does not claim
that the v2 thresholds are the original VITO parser.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from extract_curve_lg_mj1 import (
    Q_NOM_AH,
    TARGET_EFC,
    LIFETIME_SOH_THRESHOLD,
    NUMERIC_USECOLS,
    parse_protocol,
    _reconstruct_elapsed_time,
    _positive_counter_increment,
    _run_slices,
    _trapz,
    _round_to_half,
    _round_to_5,
)

# ---------------------------------------------------------------------------
# Detection parameters. These are deliberately editable.
# ---------------------------------------------------------------------------

# A nominal MJ1 1C discharge is 3.5 A. We deliberately use a broad window.
ONE_C_MIN = 0.70
ONE_C_MAX = 1.30
CURRENT_RUN_THRESHOLD_A = 2.20

# A full standard discharge should traverse most/all of the 2.5--4.2 V window.
MIN_START_VOLTAGE_V = 3.95
MAX_END_VOLTAGE_V = 2.70

# Broad duration/capacity limits for a nominal 1C full discharge.
MIN_DURATION_H = 0.45
MAX_DURATION_H = 1.60
MIN_CAPACITY_AH = 2.20
MAX_CAPACITY_AH = 4.20

# Recorded discharge-capacity counter and current integration should broadly agree.
# This is deliberately a loose screening threshold because counter resets can occur.
COUNTER_MIN_AH = 2.00
COUNTER_MAX_AH = 4.30
COUNTER_REL_TOL = 0.20

# Candidate segments separated by less than this are considered part of one
# check-up. Check-ups are far more widely separated than this in normal ageing.
MAX_CHECKUP_GAP_H = 36.0
MAX_CHECKUP_EFC_GAP = 6.0

# A small gap can occur inside an otherwise continuous acquisition segment.
MAX_SEGMENT_GAP_S = 300.0

CHUNK_SIZE = 250_000


def _candidate_score(
    c_rate: float,
    duration_h: float,
    capacity_ah: float,
    start_v: float,
    end_v: float,
    counter_capacity_ah: float,
) -> float:
    """Lower is better; used only to rank/debug candidates."""
    terms = [
        abs(c_rate - 1.0) / 0.30,
        abs(duration_h - 1.0) / 0.60,
        abs(capacity_ah - Q_NOM_AH) / 1.50,
        max(0.0, 3.95 - start_v) / 0.25,
        max(0.0, end_v - 2.70) / 0.25,
    ]
    if np.isfinite(counter_capacity_ah):
        terms.append(abs(counter_capacity_ah - capacity_ah) / 1.50)
    return float(np.mean(terms))


def _finalize_candidate(segment: pd.DataFrame) -> dict[str, Any] | None:
    if segment is None or len(segment) < 10:
        return None

    t = segment["time"].to_numpy(dtype=float)
    v = segment["voltage"].to_numpy(dtype=float)
    current = segment["current"].to_numpy(dtype=float)
    q_dis = segment["q_dis"].to_numpy(dtype=float)

    if not (
        np.isfinite(t).all()
        and np.isfinite(v).all()
        and np.isfinite(current).all()
    ):
        return None
    if np.any(np.diff(t) <= 0):
        return None

    # Discharge magnitude.
    discharge = -current
    median_current = float(np.median(discharge))
    c_rate = median_current / Q_NOM_AH

    duration_h = float((t[-1] - t[0]) / 3600.0)
    capacity_ah = float(_trapz(discharge, t) / 3600.0)

    q_counter = np.nan
    finite_q = q_dis[np.isfinite(q_dis)]
    if finite_q.size:
        q_counter = float(np.nanmax(finite_q) - np.nanmin(finite_q))

    # Broad candidate test. The point is to avoid losing real check-up cycles
    # because the current is not exactly 3.5 A.
    if not ONE_C_MIN <= c_rate <= ONE_C_MAX:
        return None
    if not MIN_DURATION_H <= duration_h <= MAX_DURATION_H:
        return None
    if float(v[0]) < MIN_START_VOLTAGE_V:
        return None
    if float(v[-1]) > MAX_END_VOLTAGE_V:
        return None
    if not MIN_CAPACITY_AH <= capacity_ah <= MAX_CAPACITY_AH:
        return None

    if np.isfinite(q_counter):
        if not COUNTER_MIN_AH <= q_counter <= COUNTER_MAX_AH:
            return None
        rel_error = abs(q_counter - capacity_ah) / max(capacity_ah, 1e-9)
        if rel_error > COUNTER_REL_TOL:
            return None
    else:
        rel_error = np.nan

    curve = pd.DataFrame(
        {
            "time_s": t - t[0],
            "voltage_V": v,
            "current_A": discharge,
        }
    )

    return {
        "start_time_s": float(t[0]),
        "end_time_s": float(t[-1]),
        "start_raw_efc": float(segment["raw_efc"].iloc[0]),
        "end_raw_efc": float(segment["raw_efc"].iloc[-1]),
        "start_row": int(segment["row_number"].iloc[0]),
        "end_row": int(segment["row_number"].iloc[-1]),
        "duration_h": duration_h,
        "capacity_Ah": capacity_ah,
        "counter_capacity_Ah": q_counter,
        "counter_relative_error": float(rel_error),
        "median_current_A": median_current,
        "c_rate": c_rate,
        "voltage_start_V": float(v[0]),
        "voltage_end_V": float(v[-1]),
        "candidate_score": _candidate_score(
            c_rate,
            duration_h,
            capacity_ah,
            float(v[0]),
            float(v[-1]),
            q_counter,
        ),
        "curve": curve,
    }


def _scan_candidates(file_path: Path):
    """Stream one raw VITO file and return all broad 1C candidates."""
    candidates: list[dict[str, Any]] = []
    prev_q_ch = None
    prev_q_dis = None
    throughput_ah = 0.0
    row_offset = 0

    previous_raw_time_s = None
    previous_timestamp = None
    previous_elapsed_time_s = None
    previous_positive_dt_s = None

    # Candidate carry allows a candidate to cross a CSV chunk boundary.
    candidate_carry = None

    header = pd.read_csv(file_path, nrows=0).columns.tolist()
    missing = [c for c in NUMERIC_USECOLS if c not in header]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    timestamp_column = next(
        (c for c in header if c not in NUMERIC_USECOLS and c != "Step"),
        None,
    )
    read_columns = (
        [timestamp_column] if timestamp_column is not None else []
    ) + NUMERIC_USECOLS

    time_diagnostics = {
        "n_time_resets": 0,
        "n_timestamp_time_repairs": 0,
        "n_fallback_time_repairs": 0,
        "max_raw_time_backward_jump_s": 0.0,
    }

    for chunk in pd.read_csv(
        file_path,
        usecols=read_columns,
        chunksize=CHUNK_SIZE,
    ):
        for col in NUMERIC_USECOLS:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

        if chunk[NUMERIC_USECOLS].isna().any().any():
            bad = chunk[NUMERIC_USECOLS].columns[
                chunk[NUMERIC_USECOLS].isna().any()
            ].tolist()
            raise ValueError(f"NaN/non-numeric values in {bad}")

        raw_t = chunk["Total_Time_Seconds"].to_numpy(float)
        voltage = chunk["Voltage_V"].to_numpy(float)
        current = chunk["Current_A"].to_numpy(float)
        q_ch = chunk["Charge_Capacity_Ah"].to_numpy(float)
        q_dis = chunk["Discharge_Capacity_Ah"].to_numpy(float)

        timestamps = (
            chunk[timestamp_column]
            if timestamp_column is not None
            else pd.Series(pd.NaT, index=chunk.index)
        )

        t, state = _reconstruct_elapsed_time(
            raw_t,
            timestamps,
            previous_raw_time_s=previous_raw_time_s,
            previous_timestamp=previous_timestamp,
            previous_elapsed_time_s=previous_elapsed_time_s,
            previous_positive_dt_s=previous_positive_dt_s,
        )

        previous_raw_time_s = state["previous_raw_time_s"]
        previous_timestamp = state["previous_timestamp"]
        previous_elapsed_time_s = state["previous_elapsed_time_s"]
        previous_positive_dt_s = state["previous_positive_dt_s"]

        for key in time_diagnostics:
            if key == "max_raw_time_backward_jump_s":
                time_diagnostics[key] = max(
                    time_diagnostics[key],
                    state[key],
                )
            else:
                time_diagnostics[key] += state[key]

        dq_ch, prev_q_ch = _positive_counter_increment(q_ch, prev_q_ch)
        dq_dis, prev_q_dis = _positive_counter_increment(q_dis, prev_q_dis)
        throughput = dq_ch + dq_dis
        raw_efc = (
            throughput_ah + np.cumsum(throughput)
        ) / (2.0 * Q_NOM_AH)
        throughput_ah += float(throughput.sum())

        # Broad 1C discharge mask. We deliberately do not use exact -3.5 A.
        mask = current < -CURRENT_RUN_THRESHOLD_A
        slices = _run_slices(mask)

        work = pd.DataFrame(
            {
                "time": t,
                "voltage": voltage,
                "current": current,
                "q_dis": q_dis,
                "raw_efc": raw_efc,
                "row_number": np.arange(
                    row_offset,
                    row_offset + len(chunk),
                    dtype=np.int64,
                ),
            }
        )

        if candidate_carry is not None:
            if slices and slices[0][0] == 0:
                s, e = slices.pop(0)
                head = work.iloc[s:e].copy()
                gap = float(
                    head["time"].iloc[0]
                    - candidate_carry["time"].iloc[-1]
                )
                if 0 < gap <= MAX_SEGMENT_GAP_S:
                    candidate_carry = pd.concat(
                        [candidate_carry, head],
                        ignore_index=True,
                    )
                else:
                    candidate = _finalize_candidate(candidate_carry)
                    if candidate is not None:
                        candidates.append(candidate)
                    candidate_carry = head
                if e < len(work):
                    candidate = _finalize_candidate(candidate_carry)
                    if candidate is not None:
                        candidates.append(candidate)
                    candidate_carry = None
            else:
                candidate = _finalize_candidate(candidate_carry)
                if candidate is not None:
                    candidates.append(candidate)
                candidate_carry = None

        for s, e in slices:
            run = work.iloc[s:e].copy()
            if e == len(work):
                candidate_carry = run
            else:
                candidate = _finalize_candidate(run)
                if candidate is not None:
                    candidates.append(candidate)

        row_offset += len(chunk)

    if candidate_carry is not None:
        candidate = _finalize_candidate(candidate_carry)
        if candidate is not None:
            candidates.append(candidate)

    return candidates, {
        **time_diagnostics,
        "n_rows": int(row_offset),
        "total_throughput_Ah": float(throughput_ah),
        "reconstructed_duration_s": float(previous_elapsed_time_s or 0.0),
    }


def _group_candidates(candidates: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not candidates:
        return []

    candidates = sorted(candidates, key=lambda x: x["start_time_s"])
    groups = []
    current = [candidates[0]]

    for candidate in candidates[1:]:
        previous = current[-1]
        time_gap_h = (
            candidate["start_time_s"] - previous["start_time_s"]
        ) / 3600.0
        efc_gap = (
            candidate["start_raw_efc"]
            - previous["start_raw_efc"]
        )

        if (
            0 <= time_gap_h <= MAX_CHECKUP_GAP_H
            and 0 <= efc_gap <= MAX_CHECKUP_EFC_GAP
        ):
            current.append(candidate)
        else:
            groups.append(current)
            current = [candidate]

    groups.append(current)
    return groups


def _make_checkup_summary(groups):
    rows = []
    for checkup_index, group in enumerate(groups):
        # The documented capacity measurement is the SECOND standard cycle.
        # Keep both the first and second candidate capacities so alternative
        # reference-capacity definitions can be audited later.
        selected_position = 1 if len(group) >= 2 else 0
        selected = group[selected_position]
        first_candidate = group[0]
        second_candidate = group[1] if len(group) >= 2 else None

        rows.append(
            {
                "rpt_index": checkup_index,
                "n_1c_candidates": len(group),
                "selected_candidate_position": selected_position + 1,
                "selection_status": (
                    "second_candidate"
                    if len(group) >= 2
                    else "single_candidate"
                ),
                "checkup_start_raw_efc": float(
                    group[0]["start_raw_efc"]
                ),
                "first_candidate_raw_efc": float(
                    first_candidate["start_raw_efc"]
                ),
                "second_candidate_raw_efc": (
                    float(second_candidate["start_raw_efc"])
                    if second_candidate is not None
                    else np.nan
                ),
                "selected_raw_efc": float(
                    selected["start_raw_efc"]
                ),
                "first_candidate_capacity_Ah": float(
                    first_candidate["capacity_Ah"]
                ),
                "second_candidate_capacity_Ah": (
                    float(second_candidate["capacity_Ah"])
                    if second_candidate is not None
                    else np.nan
                ),
                "capacity_Ah": float(selected["capacity_Ah"]),
                "counter_capacity_Ah": float(
                    selected["counter_capacity_Ah"]
                ),
                "median_current_A": float(
                    selected["median_current_A"]
                ),
                "c_rate": float(selected["c_rate"]),
                "duration_h": float(selected["duration_h"]),
                "voltage_start_V": float(
                    selected["voltage_start_V"]
                ),
                "voltage_end_V": float(
                    selected["voltage_end_V"]
                ),
                "candidate_score": float(
                    selected["candidate_score"]
                ),
                "selected_start_row": int(selected["start_row"]),
                "selected_end_row": int(selected["end_row"]),
                "curve": selected["curve"],
            }
        )
    return rows


def _interpolate_crossing(summary: pd.DataFrame, threshold: float, soh_col: str,
                          efc_col: str) -> tuple[float, bool, float]:
    """Return threshold crossing, censor flag, and last observed SOH."""
    soh = summary[soh_col].to_numpy(dtype=float)
    efc = summary[efc_col].to_numpy(dtype=float)
    crossing = np.flatnonzero(soh <= threshold)

    if len(crossing) == 0:
        return float(efc[-1]), True, float(soh[-1])

    hi = int(crossing[0])
    if hi == 0:
        return float(efc[0]), False, float(soh[-1])

    lo = hi - 1
    s0, s1 = float(soh[lo]), float(soh[hi])
    e0, e1 = float(efc[lo]), float(efc[hi])

    if np.isclose(s1, s0):
        life = e1
    else:
        w = (threshold - s0) / (s1 - s0)
        life = e0 + w * (e1 - e0)

    return float(life), False, float(soh[-1])


def _lifetime_for_capacity_reference(
    summary: pd.DataFrame,
    *,
    baseline_capacity_Ah: float,
    threshold: float,
    efc_col: str,
    prefix: str,
) -> dict[str, Any]:
    if not np.isfinite(baseline_capacity_Ah) or baseline_capacity_Ah <= 0:
        return {
            f"{prefix}_lifetime_efc": np.nan,
            f"{prefix}_censored": True,
            f"{prefix}_last_soh": np.nan,
            f"{prefix}_baseline_capacity_Ah": baseline_capacity_Ah,
        }

    soh_col = f"{prefix}_soh"
    summary[soh_col] = summary["capacity_Ah"] / baseline_capacity_Ah

    life, censored, last_soh = _interpolate_crossing(
        summary, threshold, soh_col, efc_col
    )

    return {
        f"{prefix}_lifetime_efc": float(life),
        f"{prefix}_censored": bool(censored),
        f"{prefix}_last_soh": float(last_soh),
        f"{prefix}_baseline_capacity_Ah": float(baseline_capacity_Ah),
    }


def _add_soh_and_lifetime(summary: pd.DataFrame, protocol: dict[str, Any]) -> dict[str, Any]:
    if summary.empty:
        raise ValueError("No check-ups detected")

    # Keep both EFC origins. The capacity-counter EFC starts at the beginning
    # of the raw file; the current implementation instead resets EFC=0 at the
    # beginning of the first detected check-up.
    first_checkup_origin = float(summary.iloc[0]["checkup_start_raw_efc"])
    summary["rpt_efc_file_origin"] = summary["selected_raw_efc"]
    summary["rpt_efc_first_checkup_origin"] = (
        summary["selected_raw_efc"] - first_checkup_origin
    )
    summary.loc[
        summary["rpt_efc_first_checkup_origin"].abs() < 1e-10,
        "rpt_efc_first_checkup_origin",
    ] = 0.0

    # Preserve the existing name for downstream code: this remains the
    # first-check-up-origin EFC.
    summary["rpt_efc"] = summary["rpt_efc_first_checkup_origin"]

    # The documented VITO reference is the second standard discharge in the
    # first check-up. The first-candidate and early-maximum variants are
    # diagnostics only.
    second_first = float(summary.iloc[0]["second_candidate_capacity_Ah"])
    if not np.isfinite(second_first):
        second_first = float(summary.iloc[0]["capacity_Ah"])

    first_first = float(summary.iloc[0]["first_candidate_capacity_Ah"])
    nominal = float(Q_NOM_AH)

    results = {}
    results.update(
        _lifetime_for_capacity_reference(
            summary,
            baseline_capacity_Ah=second_first,
            threshold=LIFETIME_SOH_THRESHOLD,
            efc_col="rpt_efc",
            prefix="second_cycle_first_checkup",
        )
    )
    results.update(
        _lifetime_for_capacity_reference(
            summary,
            baseline_capacity_Ah=first_first,
            threshold=LIFETIME_SOH_THRESHOLD,
            efc_col="rpt_efc",
            prefix="first_cycle_first_checkup",
        )
    )

    for n in (2, 3, 4):
        baseline = float(summary["capacity_Ah"].iloc[:n].max())
        results.update(
            _lifetime_for_capacity_reference(
                summary,
                baseline_capacity_Ah=baseline,
                threshold=LIFETIME_SOH_THRESHOLD,
                efc_col="rpt_efc",
                prefix=f"max_first_{n}_checkups",
            )
        )

    results.update(
        _lifetime_for_capacity_reference(
            summary,
            baseline_capacity_Ah=nominal,
            threshold=LIFETIME_SOH_THRESHOLD,
            efc_col="rpt_efc",
            prefix="nominal_3p5Ah",
        )
    )

    # Alternative EFC origins using the documented baseline capacity.
    summary["soh_documented"] = summary["capacity_Ah"] / second_first

    for efc_name, efc_col in (
        ("first_checkup_origin", "rpt_efc_first_checkup_origin"),
        ("file_origin", "rpt_efc_file_origin"),
    ):
        life, censored, last_soh = _interpolate_crossing(
            summary,
            LIFETIME_SOH_THRESHOLD,
            "soh_documented",
            efc_col,
        )
        results[f"documented_lifetime_{efc_name}_EFC"] = float(life)
        results[f"documented_lifetime_{efc_name}_censored"] = bool(censored)
        results[f"documented_last_soh"] = float(last_soh)

    # Convert EFC to ageing-cycle equivalents for the filename-defined DOD.
    # For a 10--90% cycle, one ageing cycle corresponds to 0.8 EFC under the
    # bidirectional-throughput definition.
    soc_lo = protocol.get("soc_lower_pct", np.nan)
    soc_hi = protocol.get("soc_upper_pct", np.nan)
    dod_fraction = (
        (float(soc_hi) - float(soc_lo)) / 100.0
        if np.isfinite(soc_lo) and np.isfinite(soc_hi) and soc_hi > soc_lo
        else np.nan
    )
    if np.isfinite(dod_fraction) and dod_fraction > 0:
        results["dod_fraction"] = float(dod_fraction)
        results["documented_lifetime_ageing_cycle_equivalent"] = (
            float(results["documented_lifetime_first_checkup_origin_EFC"])
            / dod_fraction
        )
        results["documented_lifetime_file_origin_ageing_cycle_equivalent"] = (
            float(results["documented_lifetime_file_origin_EFC"])
            / dod_fraction
        )
    else:
        results["dod_fraction"] = np.nan
        results["documented_lifetime_ageing_cycle_equivalent"] = np.nan
        results["documented_lifetime_file_origin_ageing_cycle_equivalent"] = np.nan

    # The existing downstream lifetime fields continue to refer to the
    # documented second-cycle baseline and first-checkup-origin EFC.
    results["cycle_life_efc"] = results[
        "second_cycle_first_checkup_lifetime_efc"
    ]
    results["cycle_life_censored"] = results[
        "second_cycle_first_checkup_censored"
    ]
    results["last_observed_soh"] = results[
        "second_cycle_first_checkup_last_soh"
    ]
    results["initial_capacity_Ah"] = results[
        "second_cycle_first_checkup_baseline_capacity_Ah"
    ]

    return results


def extract_curve_lg_mj1_rptv2(
    file_path: str | Path,
    *,
    target_efc: float = TARGET_EFC,
):
    """
    Extract lifetime/RPT information using the v2 detector.

    Returns
    -------
    curves
        efc0, efc50_lower and efc50_upper selected second-standard-cycle curves.
    metadata
        Lifetime, condition and detection diagnostics.
    rpt_summary
        Detailed check-up summary.
    candidates
        Every accepted 1C candidate before check-up grouping.
    """
    path = Path(file_path)
    protocol = parse_protocol(path)

    candidates, diagnostics = _scan_candidates(path)
    groups = _group_candidates(candidates)

    if not groups:
        raise ValueError("No candidate 1C standard discharges detected")

    summary_rows = _make_checkup_summary(groups)
    summary = pd.DataFrame(
        [{k: v for k, v in row.items() if k != "curve"} for row in summary_rows]
    )

    lifetime = _add_soh_and_lifetime(summary, protocol)

    efcs = summary["rpt_efc"].to_numpy(float)
    below = np.flatnonzero(efcs < target_efc)
    above = np.flatnonzero(efcs > target_efc)
    if len(below) == 0 or len(above) == 0:
        raise ValueError(
            f"EFC{target_efc:g} is not bracketed. "
            f"Detected EFCs={np.round(efcs, 3).tolist()}"
        )

    lo_idx = int(below[-1])
    hi_idx = int(above[0])
    lo_efc = float(summary.iloc[lo_idx]["rpt_efc"])
    hi_efc = float(summary.iloc[hi_idx]["rpt_efc"])
    w_hi = (target_efc - lo_efc) / (hi_efc - lo_efc)

    selected_positions = {
        "efc0": 0,
        "efc50_lower": lo_idx,
        "efc50_upper": hi_idx,
    }

    frames = []
    for curve_type, pos in selected_positions.items():
        curve = summary_rows[pos]["curve"].copy()
        curve["curve_type"] = curve_type
        curve["rpt_efc"] = float(summary.iloc[pos]["rpt_efc"])
        curve["rpt_index"] = int(summary.iloc[pos]["rpt_index"])
        frames.append(curve)

    condition = {
        "temperature_C": protocol["temperature_C"],
        "temperature_C_raw": protocol["temperature_C_raw"],
        "charge_c_rate_filename": protocol["charge_c_rate_filename"],
        "discharge_c_rate_filename": protocol["discharge_c_rate_filename"],
        "test_type": protocol["test_type"],
        "soc_lower_pct": protocol["soc_lower_pct"],
        "soc_upper_pct": protocol["soc_upper_pct"],
        "cell_number": protocol["cell_number"],
        "condition": protocol["condition"],
    }

    metadata = {
        "cell_number": protocol["cell_number"],
        "source_file": path.name,
        "source_dataset": "EVERLASTING_VITO_25_45C",
        "direction": "discharge",
        "rpt_definition": (
            "broad 1C full-discharge candidates; second candidate in each "
            "check-up when >=2 candidates are detected"
        ),
        "n_1c_candidates": len(candidates),
        "n_rpts": len(summary),
        "n_rpts_single_candidate": int(
            (summary["selection_status"] == "single_candidate").sum()
        ),
        "efc50_lower": lo_efc,
        "efc50_upper": hi_efc,
        "weight_lower": float(1.0 - w_hi),
        "weight_upper": float(w_hi),
        "first_checkup_start_raw_efc": float(summary.iloc[0]["checkup_start_raw_efc"]),
        "first_checkup_first_candidate_capacity_Ah": float(
            summary.iloc[0]["first_candidate_capacity_Ah"]
        ),
        "first_checkup_second_candidate_capacity_Ah": float(
            summary.iloc[0]["second_candidate_capacity_Ah"]
        )
        if np.isfinite(summary.iloc[0]["second_candidate_capacity_Ah"])
        else np.nan,
        "efc_definition": (
            "bidirectional Ah throughput/(2*3.5 Ah), zeroed at first "
            "detected check-up start"
        ),
        **condition,
        **lifetime,
        **diagnostics,
    }

    return (
        pd.concat(frames, ignore_index=True),
        metadata,
        summary,
        pd.DataFrame(
            [
                {k: v for k, v in candidate.items() if k != "curve"}
                for candidate in candidates
            ]
        ),
    )


if __name__ == "__main__":
    # Editable single-cell test. Set this to a raw VITO CSV before running.
    TEST_FILE = None

    if TEST_FILE is None:
        raise SystemExit(
            "Set TEST_FILE at the bottom of extract_curve_lg_mj1_rptv2.py "
            "to a raw VITO CSV for a single-cell detector test."
        )

    curves, metadata, summary, candidates = extract_curve_lg_mj1_rptv2(TEST_FILE)

    print("\n=== Candidate 1C discharges ===")
    print(candidates.to_string(index=False))

    print("\n=== Check-up summary ===")
    print(summary.to_string(index=False))

    print("\n=== Lifetime ===")
    for key in (
        "cycle_life_efc",
        "cycle_life_censored",
        "initial_capacity_Ah",
        "n_1c_candidates",
        "n_rpts",
        "n_rpts_single_candidate",
    ):
        print(f"{key}: {metadata.get(key)}")
