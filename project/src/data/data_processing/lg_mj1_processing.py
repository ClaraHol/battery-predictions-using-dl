"""LG-MJ1 RPT detection and lifetime extraction for the shared cell pipeline.

The input must be the exact DataFrame that the caller subsequently slices.
Never reorder rows, remove rows from the input or replace its time column:
the shared extractor uses inclusive positional indices and the original time.
Negative current is discharge by default.

EFC is discharge-only Ah throughput / nominal Ah, as in the original module.
The stricter RPT detector is independent of the throughput calculation.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

RESET_THRESH_AH = 0.1
MAX_DT_S = 300.0

# The shared process_cell currently passes pick="max". This compatibility
# switch adopts the partner's second-standard-cycle rule without editing
# that shared code. Set False to restore the previous maximum-capacity rule.
LEGACY_MAX_SELECTS_SECOND = True


def add_efc(df, q_nom, reset_threshold=RESET_THRESH_AH):
    """Original counter-based helper, retained for compatibility."""
    if not np.isfinite(q_nom) or q_nom <= 0:
        raise ValueError("q_nom must be positive")
    out = df.copy()
    if out.empty:
        out["EFC"] = pd.Series(dtype=float, index=out.index)
        return out
    q = out["discharge_capacity_Ah"].ffill().fillna(0).to_numpy(float)
    prev = np.r_[q[0], q[:-1]]
    offset = np.cumsum(np.where(q - prev < -reset_threshold, prev, 0.0))
    out["EFC"] = (q + offset) / q_nom
    return out


def discharge_runs(
    df, discharge_sign=-1, i_thresh_A=0.05, max_dt_s=MAX_DT_S,
    v_floor=1.0, *, throughput_i_thresh_A=None,
):
    """Return contiguous discharge runs; boundaries index the input via iloc.

    efc_start/end in this low-level function are cumulative discharged Ah,
    not normalized EFC. This is the original public convention.
    throughput_i_thresh_A may be lower than i_thresh_A so that screening
    out low-current RPT candidates does not erase their ageing throughput.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    if discharge_sign not in (-1, 1):
        raise ValueError("discharge_sign must be -1 or +1")
    if max_dt_s <= 0 or i_thresh_A < 0:
        raise ValueError("Invalid run thresholds")

    t = df["time_s"].to_numpy(float)
    I = df["current_A"].to_numpy(float) * discharge_sign
    V = df["voltage_V"].to_numpy(float)
    rows = np.arange(len(df))

    valid = np.isfinite(t) & np.isfinite(I) & np.isfinite(V) & (V > v_floor)
    active = valid & (I > i_thresh_A)
    threshold = i_thresh_A if throughput_i_thresh_A is None else throughput_i_thresh_A
    if not 0 <= threshold <= i_thresh_A:
        raise ValueError("Throughput threshold must be between zero and run threshold")
    all_dis = valid & (I > threshold)

    # Work in the supplied row order. A candidate cannot cross a gap,
    # non-increasing timestamp, invalid sample or current-state transition.
    dt = np.diff(t, prepend=t[0])
    time_ok = np.isfinite(dt) & (dt > 0) & (dt <= max_dt_s)
    prev_active = np.r_[False, active[:-1]]
    prev_all_dis = np.r_[False, all_dis[:-1]]
    starts = active & (~prev_active | ~time_ok)

    # Trapezoidal integration. No integration across invalid intervals.
    mean_I = 0.5 * (I + np.r_[I[0], I[:-1]])
    run_dq = np.where(time_ok & active & prev_active, mean_I * dt / 3600, 0.0)
    total_dq = np.where(time_ok & all_dis & prev_all_dis, mean_I * dt / 3600, 0.0)
    cumulative_Ah = np.cumsum(total_dq)

    # Do not group checkups across a backwards/unknown clock jump.
    # This avoids inventing elapsed times not present in the caller's df.
    clock_epoch = np.cumsum((dt < 0) | ~np.isfinite(dt))

    if "discharge_capacity_Ah" in df:
        counter = df["discharge_capacity_Ah"].to_numpy(float)
        counter = np.where(np.isfinite(counter), counter, np.nan)
    else:
        counter = np.full(len(df), np.nan)

    run_id = np.cumsum(starts)
    tmp = pd.DataFrame({
        "run": run_id[active], "row": rows[active],
        "t": t[active], "V": V[active], "I": I[active],
        "dQ": run_dq[active], "cum_Ah": cumulative_Ah[active],
        "clock_epoch": clock_epoch[active], "counter": counter[active],
    })

    runs = tmp.groupby("run", sort=True).agg(
        Q_Ah=("dQ", "sum"),
        v_start=("V", "first"),
        v_end=("V", "last"),
        mean_I_A=("I", "mean"),
        median_I_A=("I", "median"),
        t_start=("t", "first"),
        t_end=("t", "last"),
        discharge_start_idx=("row", "first"),
        discharge_end_idx=("row", "last"),
        efc_start=("cum_Ah", "first"),
        efc_end=("cum_Ah", "last"),
        clock_epoch=("clock_epoch", "first"),
        counter_min=("counter", "min"),
        counter_max=("counter", "max"),
        n_counter=("counter", "count"),
        n_rows=("row", "size"),
    ).reset_index(drop=True)
    runs["duration_s"] = runs["t_end"] - runs["t_start"]
    runs["counter_capacity_Ah"] = (
        runs["counter_max"] - runs["counter_min"]
    ).where(runs["n_counter"] >= 2)
    runs.attrs["total_discharge_Ah"] = float(cumulative_Ah[-1])
    runs.attrs["n_time_resets"] = int(np.sum(dt < 0))
    runs.attrs["n_large_time_gaps"] = int(np.sum(dt > max_dt_s))
    runs.attrs["n_duplicate_times"] = int(np.sum(dt[1:] == 0))
    return runs


def lgmj1_cycle_life(
    runs, nominal_Ah,
    v_end_max=2.70, min_frac=2.20 / 3.5, cluster_efc_gap=6.0,
    eol=0.90, confirm=1, pick="second", *,
    v_start_min=3.95,
    min_c_rate=0.70, max_c_rate=1.30,
    min_duration_h=0.45, max_duration_h=1.60,
    min_capacity_Ah=2.20, max_capacity_Ah=4.20,
    max_checkup_gap_h=36.0,
    check_counter=True, counter_min_Ah=2.00, counter_max_Ah=4.30,
    counter_rel_tol=0.20, min_rows=10,
):
    """Detect full standard discharges; runs.efc_start/end must be normalized."""
    if not np.isfinite(nominal_Ah) or nominal_Ah <= 0:
        raise ValueError("nominal_Ah must be positive")
    if not 0 < eol <= 1 or not isinstance(confirm, (int, np.integer)) or confirm < 1:
        raise ValueError("Invalid eol or confirm")
    if pick not in ("first", "second", "max", "median"):
        raise ValueError(f"Invalid pick: {pick}")

    # The partner uses median current and broad physical limits.
    current = runs["median_I_A"] if "median_I_A" in runs else runs["mean_I_A"]
    c_rate = current / nominal_Ah
    duration_h = runs["duration_s"] / 3600
    mask = (
        (runs["v_start"] >= v_start_min)
        & (runs["v_end"] <= v_end_max)
        & (runs["Q_Ah"] >= max(min_capacity_Ah, min_frac * nominal_Ah))
        & (runs["Q_Ah"] <= max_capacity_Ah)
        & c_rate.between(min_c_rate, max_c_rate)
        & duration_h.between(min_duration_h, max_duration_h)
    )
    if "n_rows" in runs:
        mask &= runs["n_rows"] >= min_rows

    if check_counter and "counter_capacity_Ah" in runs:
        q = runs["counter_capacity_Ah"]
        rel_error = (q - runs["Q_Ah"]).abs() / runs["Q_Ah"].clip(lower=1e-9)
        mask &= q.isna() | (
            q.between(counter_min_Ah, counter_max_Ah)
            & (rel_error <= counter_rel_tol)
        )

    rpt = runs.loc[mask].sort_values("discharge_start_idx", kind="stable").copy()
    if rpt.empty:
        raise ValueError(
            "No valid standard 1C RPT discharges found. Check time units, "
            "current sign, voltage/current thresholds, and capacity counter."
        )

    # Group only nearby candidates in both throughput and physical time.
    efc_gap = rpt["efc_start"].diff()
    time_gap_h = rpt["t_start"].diff() / 3600
    new = (
        ~efc_gap.between(0, cluster_efc_gap)
        | ~time_gap_h.between(0, max_checkup_gap_h)
    )
    if "clock_epoch" in rpt:
        new |= rpt["clock_epoch"].ne(rpt["clock_epoch"].shift())
    rpt["rpt_id"] = new.cumsum() - 1

    records = []
    for rpt_id, group in rpt.groupby("rpt_id", sort=True):
        if pick == "second":
            pos = 1 if len(group) >= 2 else 0
            status = "second_candidate" if len(group) >= 2 else "single_candidate"
        elif pick == "first":
            pos, status = 0, "first_candidate"
        elif pick == "max":
            pos, status = int(np.argmax(group["Q_Ah"].to_numpy())), "max_capacity"
        else:
            median = group["Q_Ah"].median()
            pos = int(np.argmin(np.abs(group["Q_Ah"].to_numpy() - median)))
            status = "nearest_median"

        selected = group.iloc[pos]
        records.append({
            "rpt_id": int(rpt_id),
            "capacity_Ah": float(selected["Q_Ah"]),
            # Preserve the original file-origin checkup-start EFC convention.
            "efc": float(group["efc_start"].iloc[0]),
            "selected_efc": float(selected["efc_start"]),
            "discharge_start_idx": int(selected["discharge_start_idx"]),
            "discharge_end_idx": int(selected["discharge_end_idx"]),
            "n_runs": len(group),
            "selected_candidate_position": pos + 1,
            "selection_status": status,
            "duration_h": float(selected["duration_s"] / 3600),
            "median_current_A": float(selected.get("median_I_A", selected["mean_I_A"])),
            "voltage_start_V": float(selected["v_start"]),
            "voltage_end_V": float(selected["v_end"]),
            "counter_capacity_Ah": float(selected.get("counter_capacity_Ah", np.nan)),
        })

    caps = pd.DataFrame(records).sort_values("efc", kind="stable").reset_index(drop=True)
    ref = float(caps["capacity_Ah"].iloc[0])
    thr = eol * ref
    caps["soh"] = caps["capacity_Ah"] / ref

    ok = (caps["capacity_Ah"] <= thr).rolling(confirm).sum().eq(confirm)
    censored = not bool(ok.any())

    if censored:
        # Use the entire observed discharge history, not just 1C candidates.
        life = float(runs.attrs.get("total_efc", runs["efc_end"].iloc[-1]))
    else:
        i = int(np.flatnonzero(ok.to_numpy())[0]) - confirm + 1
        if i == 0:
            life = float(caps["efc"].iloc[0])
        else:
            c0, c1 = caps.iloc[i - 1], caps.iloc[i]
            life = float(
                c0.efc + (c0.capacity_Ah - thr)
                / (c0.capacity_Ah - c1.capacity_Ah)
                * (c1.efc - c0.efc)
            )

    return dict(
        cycle_life=life, censored=censored,
        n_full_cycles=len(caps), reference_Ah=ref, caps=caps,
        candidates=rpt.reset_index(drop=True),
        n_single_candidate_rpts=int((caps["n_runs"] == 1).sum()),
        pick=pick,
    )


def lgmj1_cycle_life_from_df(
    df, nominal_Ah, *,
    pick="second", discharge_sign=-1,
    rpt_current_thresh_A=2.20, throughput_i_thresh_A=0.05,
    max_dt_s=MAX_DT_S, **kw,
):
    """Drop-in entry point for the shared process_cell function."""
    if not np.isfinite(nominal_Ah) or nominal_Ah <= 0:
        raise ValueError("nominal_Ah must be positive")

    requested_pick = pick
    if pick == "max" and LEGACY_MAX_SELECTS_SECOND:
        warnings.warn(
            "LG-MJ1: legacy pick='max' selects the second standard cycle "
            "under LEGACY_MAX_SELECTS_SECOND=True. Set that module constant "
            "to False to restore maximum-capacity selection.",
            UserWarning, stacklevel=2,
        )
        pick = "second"

    runs = discharge_runs(
        df, discharge_sign=discharge_sign,
        i_thresh_A=rpt_current_thresh_A,
        throughput_i_thresh_A=throughput_i_thresh_A,
        max_dt_s=max_dt_s,
    )

    total_efc = runs.attrs["total_discharge_Ah"] / nominal_Ah
    runs[["efc_start", "efc_end"]] /= nominal_Ah
    runs.attrs["total_efc"] = total_efc

    result = lgmj1_cycle_life(runs, nominal_Ah, pick=pick, **kw)
    result["requested_pick"] = requested_pick
    result["total_efc"] = total_efc
    result["time_diagnostics"] = {
        key: runs.attrs[key]
        for key in ("n_time_resets", "n_large_time_gaps", "n_duplicate_times")
    }
    return result
