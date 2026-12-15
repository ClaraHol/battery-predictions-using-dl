import numpy as np
import pandas as pd


def _pouch_actual_rpt_number(
    df: pd.DataFrame,
    rpt_metadata: pd.DataFrame | None = None,
    max_rpt_time_distance: str | pd.Timedelta = "3d",
) -> pd.Series:
    """
    Return the actual pouch-cell RPT number for parquet rows.

    If XLSX RPT timestamps are available, they are authoritative. Only rows
    whose raw parquet ``rpt`` field is non-null are considered RPT rows, and
    each such row is assigned to the nearest metadata RPT timestamp *only if*
    it lies within ``max_rpt_time_distance``. This prevents isolated bad RPT
    labels during ordinary ageing from contaminating a distant RPT curve.

    If timestamp metadata is unavailable, fall back to an ``RPT<n>`` token in
    ``source`` and finally to the stored raw ``rpt`` value.
    """
    stored = pd.to_numeric(df["rpt"], errors="coerce")
    rpt_mask = stored.notna()
    actual = pd.Series(np.nan, index=df.index, dtype=float)

    if not rpt_mask.any():
        return actual

    has_timestamp_reference = (
        rpt_metadata is not None
        and "time_stamp" in rpt_metadata.columns
        and "time_stamp" in df.columns
    )

    if has_timestamp_reference:
        ref = rpt_metadata[["time_stamp"]].copy()
        ref["time_stamp"] = pd.to_datetime(ref["time_stamp"], errors="coerce")
        ref = ref.dropna(subset=["time_stamp"]).sort_values("time_stamp")

        if not ref.empty:
            ref_rpts = ref.index.to_numpy(dtype=int)
            ref_ns = ref["time_stamp"].astype("int64").to_numpy(dtype=np.int64)

            row_ts = pd.to_datetime(df.loc[rpt_mask, "time_stamp"], errors="coerce")
            valid_ts = row_ts.notna()

            if valid_ts.any():
                row_ns = row_ts.loc[valid_ts].astype("int64").to_numpy(dtype=np.int64)
                pos = np.searchsorted(ref_ns, row_ns, side="left")
                left = np.clip(pos - 1, 0, len(ref_ns) - 1)
                right = np.clip(pos, 0, len(ref_ns) - 1)

                left_dist = np.abs(row_ns - ref_ns[left])
                right_dist = np.abs(ref_ns[right] - row_ns)
                choose_right = right_dist < left_dist
                nearest = np.where(choose_right, right, left)
                nearest_dist = np.where(choose_right, right_dist, left_dist)

                max_dist_ns = int(pd.Timedelta(max_rpt_time_distance).value)
                close_enough = nearest_dist <= max_dist_ns

                mapped_index = row_ts.loc[valid_ts].index.to_numpy()[close_enough]
                actual.loc[mapped_index] = ref_rpts[nearest[close_enough]]

            return actual

    # Fallback only when authoritative timestamp metadata is unavailable.
    actual.loc[rpt_mask] = stored.loc[rpt_mask]
    if "source" in df.columns:
        source_rpt = pd.to_numeric(
            df.loc[rpt_mask, "source"]
            .astype("string")
            .str.extract(r"(?i)RPT\s*[_\-\s]*(\d+)", expand=False),
            errors="coerce",
        )
        actual.loc[rpt_mask] = source_rpt.where(
            source_rpt.notna(), stored.loc[rpt_mask]
        )

    return actual

def parse_pouch_cells_rpt_metadata(xlsx_path: str) -> pd.DataFrame:
    """
    Parse a ``<cell>_dchg_cap_rpt.xlsx`` file.

    Returns a DataFrame indexed by integer RPT number with:
        discharge_cap : mean discharge capacity for that RPT
        time_stamp    : earliest RPT timestamp, when available

    Keeping the timestamp is important for the pouch cells because the raw
    parquet ``rpt``/``source`` labels are not reliable for every cell.
    """
    df = pd.read_excel(xlsx_path)

    rpt_col = next(
        (c for c in ("rpt_number", "RPT Number", "rpt") if c in df.columns),
        None,
    )
    if rpt_col is None:
        raise KeyError(
            f"No RPT-number column found in {xlsx_path}. "
            f"Actual columns: {list(df.columns)}"
        )

    if rpt_col != "rpt_number":
        df = df.rename(columns={rpt_col: "rpt_number"})

    # Handles both numeric RPT values and strings such as 'RPT3'.
    raw_rpt = df["rpt_number"]
    rpt_number = pd.to_numeric(raw_rpt, errors="coerce")
    needs_extract = rpt_number.isna() & raw_rpt.notna()
    if needs_extract.any():
        extracted = (
            raw_rpt.loc[needs_extract]
            .astype("string")
            .str.extract(r"(?i)RPT\s*[_\-\s]*(\d+)", expand=False)
        )
        rpt_number.loc[needs_extract] = pd.to_numeric(extracted, errors="coerce")

    invalid_rpt = raw_rpt.notna() & rpt_number.isna()
    if invalid_rpt.any():
        bad_values = raw_rpt.loc[invalid_rpt].astype(str).unique().tolist()
        raise ValueError(
            f"Could not parse RPT number(s) in {xlsx_path}: {bad_values[:10]}"
        )

    df["rpt_number"] = rpt_number
    df = df[df["rpt_number"].notna()].copy()
    df["rpt_number"] = df["rpt_number"].astype(int)

    if "is_outlier" in df.columns:
        outlier = df["is_outlier"]
        if pd.api.types.is_bool_dtype(outlier):
            outlier_mask = outlier.fillna(False)
        else:
            outlier_mask = (
                outlier.astype("string")
                .str.strip()
                .str.lower()
                .isin({"true", "1", "yes", "y"})
            )
        df = df.loc[~outlier_mask].copy()

    if "discharge_ah" in df.columns and "discharge_cap" not in df.columns:
        df = df.rename(columns={"discharge_ah": "discharge_cap"})
    elif "discharge_cap" not in df.columns:
        raise KeyError(
            f"Neither 'discharge_cap' nor 'discharge_ah' found in {xlsx_path}. "
            f"Actual columns: {list(df.columns)}"
        )

    df["discharge_cap"] = pd.to_numeric(df["discharge_cap"], errors="coerce")
    df = df.dropna(subset=["discharge_cap"])

    # Normalize common timestamp spellings but do not require a timestamp for
    # older metadata schemas.
    timestamp_col = next(
        (
            c
            for c in ("time_stamp", "timestamp", "rpt_time_stamp", "rpt_timestamp")
            if c in df.columns
        ),
        None,
    )

    if timestamp_col is not None:
        if timestamp_col != "time_stamp":
            df = df.rename(columns={timestamp_col: "time_stamp"})
        df["time_stamp"] = pd.to_datetime(df["time_stamp"], errors="coerce")

        result = (
            df.groupby("rpt_number", sort=True)
            .agg(
                discharge_cap=("discharge_cap", "mean"),
                time_stamp=("time_stamp", "min"),
            )
        )
    else:
        result = df.groupby("rpt_number", sort=True)["discharge_cap"].mean().to_frame()

    result.index = result.index.astype(int)
    return result.sort_index()

def parse_pouch_cells_rpt_curves(
    parquet_path: str,
    rpt_numbers,
    rpt_metadata: pd.DataFrame | None = None,
    batch_size: int = 1_000_000,
    max_rpt_time_distance: str | pd.Timedelta = "3d",
) -> dict[int, pd.DataFrame]:
    """
    Stream the pouch-cell parquet once and extract several corrected RPT curves.

    `rpt_numbers` are the ACTUAL RPT numbers used by the metadata XLSX, not
    necessarily the values stored in the parquet's raw `rpt` column.

    Returns:
        {rpt_number: standardized raw multi-stage RPT DataFrame}
    """
    import pyarrow.parquet as pq

    requested = sorted({int(r) for r in rpt_numbers})
    if not requested:
        return {}

    pf = pq.ParquetFile(parquet_path)
    available = set(pf.schema.names)

    columns = [
        "time_stamp",
        "current (A)",
        "voltage (V)",
        "step_no",
        "temp",
        "rpt",
        "soc",
    ]
    if "source" in available:
        columns.append("source")

    missing_columns = [c for c in columns if c not in available]
    if missing_columns:
        raise KeyError(
            f"Missing required parquet column(s) {missing_columns} in {parquet_path}"
        )

    chunks = {rpt: [] for rpt in requested}

    for batch in pf.iter_batches(columns=columns, batch_size=batch_size):
        df = batch.to_pandas()
        actual_rpt = _pouch_actual_rpt_number(
            df,
            rpt_metadata=rpt_metadata,
            max_rpt_time_distance=max_rpt_time_distance,
        )

        for rpt_number in requested:
            mask = actual_rpt.eq(rpt_number)
            if mask.any():
                chunks[rpt_number].append(
                    df.loc[
                        mask,
                        [
                            "time_stamp",
                            "current (A)",
                            "voltage (V)",
                            "step_no",
                            "temp",
                            "soc",
                        ],
                    ].copy()
                )

    curves = {}
    for rpt_number in requested:
        if not chunks[rpt_number]:
            raise ValueError(
                f"No rows found for corrected RPT{rpt_number} in {parquet_path}"
            )

        raw = (
            pd.concat(chunks[rpt_number], ignore_index=True)
            .sort_values("time_stamp", kind="stable")
            .reset_index(drop=True)
        )

        # This is already elapsed time from the first row. Do NOT cumsum it.
        time_s = (raw["time_stamp"] - raw["time_stamp"].iloc[0]).dt.total_seconds()

        curves[rpt_number] = pd.DataFrame(
            {
                "time_s": time_s.to_numpy(),
                "voltage_V": raw["voltage (V)"].to_numpy(),
                "current_A": raw["current (A)"].to_numpy(),
                "temp_C": raw["temp"].to_numpy(),
                "soc": raw["soc"].to_numpy(),
                "step_no": raw["step_no"].to_numpy(),
                "cycle_number": rpt_number,
            }
        )

    return curves


def parse_pouch_cells_rpt_curve(
    parquet_path: str,
    rpt_number: int,
    rpt_metadata: pd.DataFrame | None = None,
    batch_size: int = 1_000_000,
    max_rpt_time_distance: str | pd.Timedelta = "3d",
) -> pd.DataFrame:
    """
    Backward-compatible single-RPT wrapper around parse_pouch_cells_rpt_curves().
    """
    return parse_pouch_cells_rpt_curves(
        parquet_path=parquet_path,
        rpt_numbers=[rpt_number],
        rpt_metadata=rpt_metadata,
        batch_size=batch_size,
        max_rpt_time_distance=max_rpt_time_distance,
    )[int(rpt_number)]


def extract_primary_charging_curve(
    rpt_curve_df: pd.DataFrame,
    min_soc_range: float = 0.9,
) -> pd.DataFrame:
    """
    Isolate the primary full charging segment from a pouch-cell RPT.

    Charging is identified primarily from SOC direction, not from the sign of
    current. This matters because current-sign conventions are not guaranteed
    to be identical across all pouch-cell source files.

    The curve is first sorted chronologically, then split into CONTIGUOUS step
    segments. This avoids accidentally merging two unrelated segments that
    happen to reuse the same ``step_no``.

    A candidate segment must:
      * span at least ``min_soc_range`` of the normalized 0..1 SOC range, and
      * end at a substantially higher SOC than it starts.

    The chronologically first qualifying segment is returned.
    """
    if rpt_curve_df.empty:
        raise ValueError("RPT curve is empty")

    required = {"time_s", "current_A", "soc", "step_no"}
    missing = required.difference(rpt_curve_df.columns)
    if missing:
        raise KeyError(
            f"RPT curve is missing required column(s): {sorted(missing)}"
        )

    df = rpt_curve_df.sort_values("time_s", kind="stable").reset_index(drop=True).copy()

    # step_no can restart/repeat across separate source-file phases.  Grouping
    # globally by step_no would merge those unrelated pieces, so create a new
    # segment whenever the step number changes.
    df["_segment_id"] = df["step_no"].ne(df["step_no"].shift()).cumsum()

    candidates = []
    diagnostics = []

    for segment_id, g in df.groupby("_segment_id", sort=False):
        soc = pd.to_numeric(g["soc"], errors="coerce")
        valid_soc = soc.dropna()
        if len(valid_soc) < 2:
            continue

        # Accept SOC stored either as 0..1 or 0..100.
        soc_scale = 100.0 if float(valid_soc.abs().max()) > 1.5 else 1.0
        soc_norm = soc / soc_scale
        valid_norm = soc_norm.dropna()

        soc_min = float(valid_norm.min())
        soc_max = float(valid_norm.max())
        soc_range = soc_max - soc_min
        soc_delta = float(valid_norm.iloc[-1] - valid_norm.iloc[0])

        current = pd.to_numeric(g["current_A"], errors="coerce").dropna()
        median_current = float(current.median()) if not current.empty else np.nan

        step_values = g["step_no"].dropna()
        step = step_values.iloc[0] if not step_values.empty else np.nan

        diagnostics.append(
            {
                "segment": int(segment_id),
                "step": step,
                "soc_range": soc_range,
                "soc_delta": soc_delta,
                "median_current_A": median_current,
                "rows": len(g),
            }
        )

        # Full charge should traverse most of the SOC range in the increasing
        # direction. Requiring a positive net SOC change prevents a full
        # DISCHARGE segment from being mistaken for charge when current sign is
        # reversed.
        if soc_range >= min_soc_range and soc_delta > 0.5 * min_soc_range:
            candidates.append((float(g["time_s"].iloc[0]), g))

    if not candidates:
        details = "; ".join(
            f"seg{d['segment']}/step{d['step']}: "
            f"SOC range={d['soc_range']:.3f}, "
            f"delta={d['soc_delta']:.3f}, "
            f"median I={d['median_current_A']:.3g} A, "
            f"n={d['rows']}"
            for d in diagnostics
        )
        raise ValueError(
            f"No charging segment found spanning >= {min_soc_range:.0%} of SOC "
            f"with increasing SOC. Available contiguous segments: {details}"
        )

    candidates.sort(key=lambda x: x[0])
    primary = candidates[0][1].drop(columns="_segment_id")
    return primary.sort_values("time_s", kind="stable").reset_index(drop=True)


def compute_efc_per_rpt(
    parquet_path: str,
    nominal_capacity_Ah: float,
    rpt_metadata: pd.DataFrame | None = None,
    batch_size: int = 1_000_000,
    max_rpt_time_distance: str | pd.Timedelta = "3d",
) -> pd.Series:
    """
    Compute pouch-cell EFC from the lifetime discharge-throughput counter using
    an RPT-level extremum.

    Why use an RPT-level extremum?
    ------------------------------
    Some Farasis cells (notably PA_16) reset/restart
    ``total_dischg_thrgh_ah_rounded`` near the beginning of an RPT. Sampling
    the counter at the first/nearest RPT row therefore makes a ~950-EFC cell
    look only a few EFC old.

    The lifetime counter state is still present within the RPT rows. Therefore
    this function:

      1. maps explicit parquet RPT rows to authoritative XLSX RPT timestamps;
      2. records BOTH the minimum and maximum counter value within each RPT;
      3. infers whether discharge progresses toward negative or positive values;
      4. uses the corresponding RPT extremum:
            negative counter -> minimum raw value
            positive counter -> maximum raw value
      5. unwraps counter resets across the chronological RPT sequence;
      6. measures EFC relative to RPT0.

    This intentionally does NOT integrate current and does NOT sample a single
    row at the start of the RPT.
    """
    import pyarrow.parquet as pq

    if nominal_capacity_Ah <= 0:
        raise ValueError("nominal_capacity_Ah must be > 0")

    if rpt_metadata is None or "time_stamp" not in rpt_metadata.columns:
        raise ValueError(
            "Pouch-cell EFC computation requires rpt_metadata with a "
            "'time_stamp' column."
        )

    pf = pq.ParquetFile(parquet_path)
    available = set(pf.schema.names)

    counter_col = "total_dischg_thrgh_ah_rounded"
    columns = ["time_stamp", "rpt", counter_col]
    if "source" in available:
        columns.append("source")

    missing = [c for c in columns if c not in available]
    if missing:
        raise KeyError(
            f"Missing required parquet column(s) {missing} in {parquet_path}"
        )

    # RPT -> diagnostics / extrema across all accepted rows.
    stats = {}

    for batch in pf.iter_batches(columns=columns, batch_size=batch_size):
        df = batch.to_pandas()
        if df.empty:
            continue

        raw = pd.to_numeric(df[counter_col], errors="coerce")
        ts = pd.to_datetime(df["time_stamp"], errors="coerce")

        actual_rpt = _pouch_actual_rpt_number(
            df,
            rpt_metadata=rpt_metadata,
            max_rpt_time_distance=max_rpt_time_distance,
        )

        valid = actual_rpt.notna() & raw.notna() & ts.notna()
        if not valid.any():
            continue

        tmp = pd.DataFrame(
            {
                "actual_rpt": actual_rpt.loc[valid].astype(int),
                "time_stamp": ts.loc[valid],
                "raw_counter": raw.loc[valid].astype(float),
            }
        )

        for rpt_number, g in tmp.groupby("actual_rpt", sort=False):
            rpt_number = int(rpt_number)

            batch_min = float(g["raw_counter"].min())
            batch_max = float(g["raw_counter"].max())
            batch_first_ts = pd.Timestamp(g["time_stamp"].min())
            batch_last_ts = pd.Timestamp(g["time_stamp"].max())
            n_rows = int(len(g))

            if rpt_number not in stats:
                stats[rpt_number] = {
                    "min_raw": batch_min,
                    "max_raw": batch_max,
                    "first_ts": batch_first_ts,
                    "last_ts": batch_last_ts,
                    "rows": n_rows,
                }
            else:
                s = stats[rpt_number]
                s["min_raw"] = min(float(s["min_raw"]), batch_min)
                s["max_raw"] = max(float(s["max_raw"]), batch_max)
                s["first_ts"] = min(pd.Timestamp(s["first_ts"]), batch_first_ts)
                s["last_ts"] = max(pd.Timestamp(s["last_ts"]), batch_last_ts)
                s["rows"] += n_rows

    if not stats:
        raise ValueError(
            f"No valid timestamp-mapped RPT counter rows found in {parquet_path}"
        )

    expected_rpts = pd.Index(rpt_metadata.index).astype(int).sort_values()
    missing_rpts = expected_rpts.difference(pd.Index(stats.keys()))
    if len(missing_rpts):
        raise ValueError(
            "Could not map explicit parquet RPT rows to XLSX metadata for "
            f"RPT(s) {missing_rpts.tolist()} within {max_rpt_time_distance}."
        )

    mins = pd.Series(
        {rpt: float(s["min_raw"]) for rpt, s in stats.items()},
        dtype=float,
    ).sort_index()
    maxs = pd.Series(
        {rpt: float(s["max_raw"]) for rpt, s in stats.items()},
        dtype=float,
    ).sort_index()

    mins.index = mins.index.astype(int)
    maxs.index = maxs.index.astype(int)

    if 0 not in mins.index:
        raise ValueError("RPT0 is missing from corrected RPT mapping")

    # Candidate directed counters. Both should be non-negative-ish when their
    # sign convention is the correct one.
    negative_candidate = -mins
    positive_candidate = maxs

    def _progress_score(series: pd.Series):
        diffs = series.diff().dropna().to_numpy(dtype=float)
        if len(diffs) == 0:
            return (-1, -1, -np.inf)

        positive_steps = int(np.count_nonzero(diffs > 0))
        negative_steps = int(np.count_nonzero(diffs < 0))
        dynamic_range = float(series.max() - series.min())

        # Prefer the direction with more forward than backward RPT steps;
        # use dynamic range only as a tie breaker.
        return (
            positive_steps - negative_steps,
            positive_steps,
            dynamic_range,
        )

    neg_score = _progress_score(negative_candidate)
    pos_score = _progress_score(positive_candidate)

    if neg_score > pos_score:
        counter_direction = "negative"
        directed = negative_candidate.copy()
    elif pos_score > neg_score:
        counter_direction = "positive"
        directed = positive_candidate.copy()
    else:
        # Deterministic final fallback based on which extremum has the larger
        # absolute magnitude across the RPT sequence.
        if float(np.nanmedian(np.abs(mins))) >= float(np.nanmedian(np.abs(maxs))):
            counter_direction = "negative"
            directed = negative_candidate.copy()
        else:
            counter_direction = "positive"
            directed = positive_candidate.copy()

    # ------------------------------------------------------------------
    # Unwrap resets across RPTs.
    # ------------------------------------------------------------------
    unwrapped = pd.Series(index=directed.index, dtype=float)

    previous_raw = float(directed.iloc[0])
    previous_unwrapped = float(directed.iloc[0])
    unwrapped.iloc[0] = previous_unwrapped

    reset_rpts = []

    for i in range(1, len(directed)):
        rpt = int(directed.index[i])
        current_raw = float(directed.iloc[i])
        delta = current_raw - previous_raw

        if delta >= -1e-9:
            current_unwrapped = previous_unwrapped + max(delta, 0.0)
        else:
            # Counter restarted toward zero. Treat the current directed value
            # as throughput accumulated since the reset.
            reset_rpts.append(rpt)
            current_unwrapped = previous_unwrapped + max(current_raw, 0.0)

        unwrapped.iloc[i] = current_unwrapped
        previous_raw = current_raw
        previous_unwrapped = current_unwrapped

    baseline = float(unwrapped.loc[0])
    efc = (unwrapped - baseline) / float(nominal_capacity_Ah)
    efc.name = "efc"
    efc[np.isclose(efc, 0.0, atol=1e-12)] = 0.0

    bad = efc.diff() < -1e-9
    if bad.any():
        raise ValueError(
            "RPT-extremum pouch EFC is not monotonic. Problematic RPTs: "
            f"{efc.index[bad].tolist()}"
        )

    efc.attrs["counter_direction"] = counter_direction
    efc.attrs["reset_rpts"] = reset_rpts
    efc.attrs["rpt_counter_stats"] = {
        int(rpt): {
            "metadata_timestamp": str(
                rpt_metadata.loc[int(rpt), "time_stamp"]
            ),
            "first_rpt_row_timestamp": str(stats[int(rpt)]["first_ts"]),
            "last_rpt_row_timestamp": str(stats[int(rpt)]["last_ts"]),
            "min_raw": float(mins.loc[int(rpt)]),
            "max_raw": float(maxs.loc[int(rpt)]),
            "selected_directed_counter": float(directed.loc[int(rpt)]),
            "unwrapped_counter": float(unwrapped.loc[int(rpt)]),
            "efc": float(efc.loc[int(rpt)]),
            "rows": int(stats[int(rpt)]["rows"]),
        }
        for rpt in directed.index
    }

    return efc


def compute_pouch_cells_cycle_life(
    rpt_metadata: pd.DataFrame,
    efc_per_rpt: pd.Series | None = None,
    eol_fraction: float = 0.90,
) -> dict:
    """
    Compute pouch-cell cycle life from RPT discharge-capacity measurements.

    Pouch-cell life is defined as the first RPT at which discharge capacity is
    <= eol_fraction of the initial valid RPT capacity. If EFC values are
    supplied, the EFC crossing is linearly interpolated between the two RPTs
    surrounding the threshold.
    """
    cap = pd.to_numeric(rpt_metadata["discharge_cap"], errors="coerce").dropna()
    cap = cap.sort_index()
    cap.index = cap.index.astype(int)

    if cap.empty:
        raise ValueError("No valid pouch-cell RPT discharge capacities found")

    reference_Ah = float(cap.iloc[0])
    threshold_Ah = float(eol_fraction * reference_Ah)
    below = np.flatnonzero(cap.to_numpy(dtype=float) <= threshold_Ah)

    efc = None
    if efc_per_rpt is not None:
        efc = pd.to_numeric(efc_per_rpt, errors="coerce").dropna().copy()
        efc.index = efc.index.astype(int)

        missing = cap.index.difference(efc.index)
        if len(missing):
            raise ValueError(
                "EFC mapping is missing pouch-cell metadata RPT(s): "
                f"{missing.tolist()}"
            )

    if len(below) == 0:
        last_rpt = int(cap.index[-1])
        return {
            "cycle_life_rpt": last_rpt,
            "cycle_life_efc": None if efc is None else float(efc.loc[last_rpt]),
            "censored": True,
            "reference_Ah": reference_Ah,
            "threshold_Ah": threshold_Ah,
        }

    i = int(below[0])
    rpt_at_eol = int(cap.index[i])
    cycle_life_efc = None

    if efc is not None:
        if i == 0:
            cycle_life_efc = float(efc.loc[rpt_at_eol])
        else:
            rpt0 = int(cap.index[i - 1])
            rpt1 = int(cap.index[i])
            c0 = float(cap.iloc[i - 1])
            c1 = float(cap.iloc[i])
            e0 = float(efc.loc[rpt0])
            e1 = float(efc.loc[rpt1])

            if np.isclose(c0, c1):
                cycle_life_efc = e1
            else:
                frac = (c0 - threshold_Ah) / (c0 - c1)
                frac = float(np.clip(frac, 0.0, 1.0))
                cycle_life_efc = e0 + frac * (e1 - e0)

    return {
        "cycle_life_rpt": rpt_at_eol,
        "cycle_life_efc": cycle_life_efc,
        "censored": False,
        "reference_Ah": reference_Ah,
        "threshold_Ah": threshold_Ah,
    }


def find_bracketing_rpts(efc_per_rpt: pd.Series, target_efc: float):
    """
    Return (rpt_before, rpt_after, weight) for interpolation at target_efc.

    EFC is expected to be monotonic with RPT number. Ties are handled
    explicitly: for the lower bracket use the latest RPT at the maximum EFC
    below the target; for the upper bracket use the earliest RPT at the minimum
    EFC above the target. This avoids ``idxmax()`` selecting an old RPT when
    several RPTs happen to share the same EFC value.
    """
    efc = pd.to_numeric(efc_per_rpt, errors="coerce").dropna().sort_index()
    if efc.empty:
        raise ValueError("efc_per_rpt is empty")

    efc.index = efc.index.astype(int)

    diffs = efc.diff().dropna()
    if (diffs < -1e-9).any():
        raise ValueError("efc_per_rpt must be monotonic increasing by RPT")

    before = efc[efc <= float(target_efc)]
    after = efc[efc >= float(target_efc)]

    if before.empty:
        rpt = int(efc.index[0])
        return rpt, rpt, 0.0

    if after.empty:
        rpt = int(efc.index[-1])
        return rpt, rpt, 0.0

    before_value = float(before.max())
    after_value = float(after.min())

    before_matches = before[np.isclose(before.to_numpy(float), before_value)]
    after_matches = after[np.isclose(after.to_numpy(float), after_value)]

    rpt_before = int(before_matches.index[-1])
    rpt_after = int(after_matches.index[0])

    if np.isclose(before_value, target_efc):
        return rpt_before, rpt_before, 0.0

    if rpt_before == rpt_after or np.isclose(before_value, after_value):
        return rpt_before, rpt_after, 0.0

    weight = (float(target_efc) - before_value) / (after_value - before_value)
    return rpt_before, rpt_after, float(weight)

def build_pouch_cells_cell_record(
    cell_id: str,
    rpt_metadata: pd.DataFrame,
    parquet_path: str | None = None,
    nominal_capacity_Ah: float | None = None,
    target_efc: float = 50,
):
    """
    Build one pouch-cell metadata record.

    The huge parquet is scanned only once here for EFC computation. Pouch-cell
    cycle life is computed directly from the RPT-capacity metadata, without
    calling the general public-dataset compute_cycle_life_efc() function.
    """
    cap_series = pd.to_numeric(
        rpt_metadata["discharge_cap"], errors="coerce"
    ).dropna().sort_index()

    if cap_series.empty:
        raise ValueError(f"No discharge-capacity metadata available for {cell_id}")

    nominal_cap = (
        float(nominal_capacity_Ah)
        if nominal_capacity_Ah is not None
        else float(cap_series.iloc[0])
    )

    efc_per_rpt = None
    if parquet_path is not None:
        efc_per_rpt = compute_efc_per_rpt(
            parquet_path=parquet_path,
            nominal_capacity_Ah=nominal_cap,
            rpt_metadata=rpt_metadata,
        )

    life = compute_pouch_cells_cycle_life(
        rpt_metadata=rpt_metadata,
        efc_per_rpt=efc_per_rpt,
        eol_fraction=0.90,
    )

    # Compact diagnostics are useful because pouch cells do not all use the
    # same sign convention for the cumulative discharge-throughput counter.
    if efc_per_rpt is not None:
        direction = efc_per_rpt.attrs.get("counter_direction", "unknown")
        eol_rpt = int(life["cycle_life_rpt"])
        prev_rpt = eol_rpt - 1
        prev_efc = (
            float(efc_per_rpt.loc[prev_rpt])
            if prev_rpt in efc_per_rpt.index
            else None
        )
        eol_efc = (
            float(efc_per_rpt.loc[eol_rpt])
            if eol_rpt in efc_per_rpt.index
            else None
        )
        prev_stats = efc_per_rpt.attrs.get(
            "rpt_counter_stats", {}
        ).get(prev_rpt, {})
        eol_stats = efc_per_rpt.attrs.get(
            "rpt_counter_stats", {}
        ).get(eol_rpt, {})

        print(
            f"  EFC source=RPT counter extremum; "
            f"direction={direction}; "
            f"RPT{prev_rpt}={prev_efc}, RPT{eol_rpt}={eol_efc}"
        )
        print(
            f"    RPT{prev_rpt} raw[min,max]="
            f"({prev_stats.get('min_raw')}, {prev_stats.get('max_raw')}), "
            f"RPT{eol_rpt} raw[min,max]="
            f"({eol_stats.get('min_raw')}, {eol_stats.get('max_raw')})"
        )

    record = {
        "cell_id": cell_id,
        "nominal_capacity_Ah": nominal_cap,
        "cycle_life_rpt_units": int(life["cycle_life_rpt"]),
        "cycle_life_efc_units": life["cycle_life_efc"],
        "cycle_life_censored": bool(life["censored"]),
        "efc50_rpt_before": None,
        "efc50_rpt_after": None,
        "efc50_interp_weight": None,
    }

    if efc_per_rpt is not None:
        rpt_before, rpt_after, weight = find_bracketing_rpts(
            efc_per_rpt=efc_per_rpt,
            target_efc=target_efc,
        )
        record["efc50_rpt_before"] = int(rpt_before)
        record["efc50_rpt_after"] = int(rpt_after)
        record["efc50_interp_weight"] = float(weight)

    return record
