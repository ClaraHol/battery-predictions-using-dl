"""Audit LG-MJ1 lifetime reconstruction against the original .npy labels.

Run this file from the LG-MJ1 data directory, next to:
    extract_curve_lg_mj1.py
    process_lg_mj1.py

The script deliberately separates three things:
1. the original .npy operating-condition/lifetime rows;
2. the raw VITO cell files and the current lifetime reconstruction;
3. the lifetime metadata from the other extraction framework, when available.

It does NOT use lifetime to establish a cell match.  A cell is considered an
"exact condition match" only when its rounded (temperature, charge C-rate,
discharge C-rate) signature uniquely identifies one .npy row and one raw cell.
Ambiguous condition groups are reported separately for later manual matching.

The script also evaluates several SOH/EFC definitions on each matched cell so
that the RPT detector, capacity baseline, and EFC convention can be changed
without rewriting the analysis.
"""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd

from extract_curve_lg_mj1 import extract_curve_lg_mj1, parse_protocol


# =============================================================================
# EDITABLE SETTINGS
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent

# Raw VITO CSV directory. If the CSV files are in this same directory, leave as
# None. Otherwise set an explicit Path.
RAW_DATA_DIR = Path("/work3/claho/battery_datasets/lg_mj1")

# Original paper feature file. The script searches these locations in order if
# this is None.
NPY_PATH = Path("/work3/claho/battery_datasets/pouch_cells/raw_feature_data/data_mj1_efc0.npy")

# Metadata from the other extraction framework. Used only as an independent
# lifetime comparison; it is never used to create a cell-to-.npy match.
ALT_METADATA_PATH = None

# Only cells with a unique condition match are analysed automatically.
# Set to False to also print the ambiguous condition groups.
RUN_AMBIGUOUS_GROUP_REPORT = True

# Capacity / EFC definitions to test.
NOMINAL_CAPACITY_AH = 3.5
SOH_THRESHOLDS = (0.95, 0.90, 0.85, 0.80, 0.75)

# For the alternative baseline tests, use the first N detected RPT capacities
# and the maximum capacity among the first N RPTs.
EARLY_BASELINE_N = (1, 2, 3, 4)

# =============================================================================
# FILE DISCOVERY
# =============================================================================

def find_file(name: str, explicit: Path | None) -> Path:
    if explicit is not None:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    candidates = [
        SCRIPT_DIR / name,
        SCRIPT_DIR.parent / name,
        Path.cwd() / name,
        Path.cwd().parent / name,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find {name}. Set the corresponding *_PATH constant at the top."
    )


def find_raw_dir() -> Path:
    if RAW_DATA_DIR is not None:
        p = Path(RAW_DATA_DIR).expanduser()
        if not p.is_dir():
            raise FileNotFoundError(p)
        return p

    # Prefer the directory containing this script if it contains VITO files.
    if list(SCRIPT_DIR.glob("*.csv")):
        return SCRIPT_DIR

    # Also support a conventional raw/ subdirectory.
    for p in (SCRIPT_DIR / "raw", SCRIPT_DIR / "data", SCRIPT_DIR.parent / "lg_mj1"):
        if p.is_dir() and list(p.glob("*.csv")):
            return p

    raise FileNotFoundError(
        "Could not find LG-MJ1 CSV files. Set RAW_DATA_DIR at the top of the script."
    )


# =============================================================================
# ORIGINAL .NPY OPERATING-CONDITION REPRESENTATION
# =============================================================================

def npy_condition_table(npy: np.ndarray) -> pd.DataFrame:
    """Reproduce the public-data condition calculation from data_preparation.py.

    Columns:
      56: temperature
      58,60,62,64: charge C-rate by SOC interval
      66,68,70,72: discharge C-rate by SOC interval
      74: lifetime label
    """
    charge_cols = [58, 60, 62, 64]
    discharge_cols = [66, 68, 70, 72]

    charge = np.where(npy[:, charge_cols] != 0, npy[:, charge_cols], np.nan)
    discharge = np.where(npy[:, discharge_cols] != 0, npy[:, discharge_cols], np.nan)

    charge_mean = np.nanmean(charge, axis=1)
    discharge_mean = np.nanmean(discharge, axis=1)

    # Match the original rounding convention: nearest 0.5 C and nearest 5 C.
    temp = 5.0 * np.round((npy[:, 56] + 1e-9) / 5.0)
    charge_c = 0.5 * np.round((charge_mean + 1e-9) / 0.5)
    discharge_c = 0.5 * np.round((discharge_mean + 1e-9) / 0.5)
    charge_c[charge_c == 0] = 0.5
    discharge_c[discharge_c == 0] = 0.5

    return pd.DataFrame(
        {
            "npy_row": np.arange(len(npy), dtype=int),
            "temperature_C": temp,
            "charge_C": charge_c,
            "discharge_C": discharge_c,
            "charge_C_raw": charge_mean,
            "discharge_C_raw": discharge_mean,
            "npy_lifetime_EFC": npy[:, 74],
        }
    )


def condition_key(row: pd.Series | dict) -> tuple[float, float, float]:
    return (
        float(row["temperature_C"]),
        float(row["charge_C"]),
        float(row["discharge_C"]),
    )


# =============================================================================
# RAW-CELL CONDITION REPRESENTATION
# =============================================================================

def raw_cell_table(raw_dir: Path, alt_metadata: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    for path in sorted(raw_dir.glob("*.csv")):
        try:
            protocol = parse_protocol(path)
        except Exception:
            continue

        cell = int(protocol["cell_number"])
        row = {
            "cell": cell,
            "source_file": path.name,
            "test_type": protocol["test_type"],
            "temperature_C": float(protocol["temperature_C"]),
            "condition_charge_C": np.nan,
            "condition_discharge_C": np.nan,
            "condition_source": "filename",
        }

        if protocol["test_type"] == "cyclic":
            row["condition_charge_C"] = float(protocol["charge_c_rate_filename"])
            row["condition_discharge_C"] = float(protocol["discharge_c_rate_filename"])
        elif alt_metadata is not None:
            # For driving cells the metadata file contains the data-derived
            # rates used by the other extraction framework. These are useful
            # for candidate matching, but are not assumed to be identical to
            # the original paper's SOC-binned calculation.
            match = alt_metadata[alt_metadata["cell_id"].str.contains(
                rf"Cell{cell:02d}_", regex=True, na=False
            )]
            if len(match) == 1:
                m = match.iloc[0]
                row["condition_charge_C"] = float(m["charge_c_rate"])
                row["condition_discharge_C"] = float(m["discharge_c_rate"])
                row["condition_source"] = "other_extraction_metadata"

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# LIFETIME DEFINITIONS
# =============================================================================

def interpolate_crossing(efc0: float, soh0: float, efc1: float, soh1: float, threshold: float):
    if soh0 > threshold >= soh1:
        if np.isclose(soh0, soh1):
            return float(efc1)
        w = (threshold - soh0) / (soh1 - soh0)
        return float(efc0 + w * (efc1 - efc0))
    return np.nan


def lifetime_from_summary(
    summary: pd.DataFrame,
    *,
    baseline_capacity: float,
    efc_mode: str = "bidirectional",
    threshold: float = 0.90,
) -> tuple[float, bool]:
    """Calculate EFC at SOH threshold from an RPT summary.

    The current extractor's RPT EFC is already based on bidirectional
    throughput. For alternative diagnostics we can instead use the discharge
    capacity convention as a proxy for age. The point is to expose the
    sensitivity, not to claim any alternative is the paper's definition.
    """
    q = summary["capacity_Ah"].to_numpy(float)
    soh = q / float(baseline_capacity)

    if efc_mode == "bidirectional":
        efc = summary["rpt_efc"].to_numpy(float)
    elif efc_mode == "discharge_only":
        # Approximate an EFC axis from the detected RPT discharge capacities.
        # This is deliberately labelled as a diagnostic, not a reconstruction
        # of an undocumented paper convention.
        efc = np.zeros(len(summary), dtype=float)
        if len(efc) > 1:
            increments = q[:-1] / NOMINAL_CAPACITY_AH
            efc[1:] = np.cumsum(increments)
    else:
        raise ValueError(efc_mode)

    hit = np.flatnonzero(soh <= threshold)
    if len(hit) == 0:
        return float(efc[-1]), True

    j = int(hit[0])
    if j == 0:
        return float(efc[0]), False

    life = interpolate_crossing(
        float(efc[j - 1]), float(soh[j - 1]),
        float(efc[j]), float(soh[j]),
        threshold,
    )
    return float(life), False


def evaluate_cell(summary: pd.DataFrame) -> dict:
    first_q = float(summary.iloc[0]["capacity_Ah"])
    result = {
        "n_rpts": int(len(summary)),
        "first_capacity_Ah": first_q,
        "max_first_4_capacity_Ah": float(summary.head(4)["capacity_Ah"].max()),
    }

    for n in EARLY_BASELINE_N:
        if len(summary) >= n:
            baseline = float(summary.head(n)["capacity_Ah"].max())
            result[f"baseline_max_first_{n}_Ah"] = baseline
            for threshold in SOH_THRESHOLDS:
                life, censored = lifetime_from_summary(
                    summary,
                    baseline_capacity=baseline,
                    efc_mode="bidirectional",
                    threshold=threshold,
                )
                tag = str(int(round(threshold * 100)))
                result[f"life_{tag}_baseline_maxfirst{n}_EFC"] = life
                result[f"censored_{tag}_baseline_maxfirst{n}"] = censored

    # The current implementation exactly as written: first RPT capacity as
    # baseline, bidirectional EFC, linear interpolation through the threshold.
    for threshold in SOH_THRESHOLDS:
        life, censored = lifetime_from_summary(
            summary,
            baseline_capacity=first_q,
            efc_mode="bidirectional",
            threshold=threshold,
        )
        tag = str(int(round(threshold * 100)))
        result[f"life_{tag}_firstbaseline_EFC"] = life
        result[f"censored_{tag}_firstbaseline"] = censored

    # Nominal-capacity diagnostic only.
    for threshold in SOH_THRESHOLDS:
        life, censored = lifetime_from_summary(
            summary,
            baseline_capacity=NOMINAL_CAPACITY_AH,
            efc_mode="bidirectional",
            threshold=threshold,
        )
        tag = str(int(round(threshold * 100)))
        result[f"life_{tag}_nominalbaseline_EFC"] = life
        result[f"censored_{tag}_nominalbaseline"] = censored

    return result


# =============================================================================
# MATCHING
# =============================================================================

def build_matches(npy_cond: pd.DataFrame, raw_cond: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    npy_groups = {
        key: g.copy()
        for key, g in npy_cond.groupby(
            ["temperature_C", "charge_C", "discharge_C"], dropna=False
        )
    }
    raw_groups = {
        key: g.copy()
        for key, g in raw_cond.groupby(
            ["temperature_C", "condition_charge_C", "condition_discharge_C"], dropna=False
        )
    }

    clean_rows = []
    ambiguous_rows = []

    all_keys = sorted(set(npy_groups) | set(raw_groups))
    for key in all_keys:
        ng = npy_groups.get(key, pd.DataFrame())
        rg = raw_groups.get(key, pd.DataFrame())
        n_npy = len(ng)
        n_raw = len(rg)

        status = (
            "clean_unique" if n_npy == 1 and n_raw == 1
            else "ambiguous" if n_npy > 0 and n_raw > 0
            else "unmatched_npy" if n_npy > 0
            else "extra_raw"
        )

        for _, nr in ng.iterrows():
            if status == "clean_unique":
                rr = rg.iloc[0]
                clean_rows.append(
                    {
                        "npy_row": int(nr["npy_row"]),
                        "cell": int(rr["cell"]),
                        "source_file": rr["source_file"],
                        "test_type": rr["test_type"],
                        "temperature_C": float(key[0]),
                        "charge_C": float(key[1]),
                        "discharge_C": float(key[2]),
                        "npy_lifetime_EFC": float(nr["npy_lifetime_EFC"]),
                        "match_status": status,
                    }
                )
            elif status == "ambiguous":
                for _, rr in rg.iterrows():
                    ambiguous_rows.append(
                        {
                            "npy_row": int(nr["npy_row"]),
                            "candidate_cell": int(rr["cell"]),
                            "candidate_file": rr["source_file"],
                            "temperature_C": float(key[0]),
                            "charge_C": float(key[1]),
                            "discharge_C": float(key[2]),
                            "npy_lifetime_EFC": float(nr["npy_lifetime_EFC"]),
                            "n_npy_in_condition": n_npy,
                            "n_raw_in_condition": n_raw,
                            "match_status": status,
                        }
                    )

    return pd.DataFrame(clean_rows), pd.DataFrame(ambiguous_rows)


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def main():
    raw_dir = find_raw_dir()
    npy_path = find_file("data_mj1_efc0.npy", NPY_PATH)

    try:
        alt_path = find_file("lgmj1_public_cell_metadata_all.csv", ALT_METADATA_PATH)
        alt_metadata = pd.read_csv(alt_path)
    except FileNotFoundError:
        alt_path = None
        alt_metadata = None

    print("LG-MJ1 lifetime audit")
    print("Raw data:", raw_dir)
    print("Original feature file:", npy_path)
    print("Other metadata:", alt_path if alt_path else "not found")

    npy = np.load(npy_path)
    npy_cond = npy_condition_table(npy)
    raw_cond = raw_cell_table(raw_dir, alt_metadata)

    clean_matches, ambiguous = build_matches(npy_cond, raw_cond)

    print("\n=== Condition matching ===")
    print(f"Original .npy rows: {len(npy_cond)}")
    print(f"Raw LG-MJ1 files:   {len(raw_cond)}")
    print(f"Clean unique matches: {len(clean_matches)}")
    print(f"Ambiguous candidate pairs: {len(ambiguous)}")

    if not clean_matches.empty:
        print("\nClean matches:")
        print(clean_matches.to_string(index=False))

    if RUN_AMBIGUOUS_GROUP_REPORT and not ambiguous.empty:
        print("\nAmbiguous condition groups:")
        # Compact group-level report rather than printing every Cartesian pair.
        for key, group in ambiguous.groupby(["temperature_C", "charge_C", "discharge_C"]):
            print(
                f"  T={key[0]:g} Cchg={key[1]:g} Cdis={key[2]:g}: "
                f".npy rows={sorted(group.npy_row.unique().tolist())}, "
                f"candidate cells={sorted(group.candidate_cell.unique().tolist())}"
            )

    if clean_matches.empty:
        raise RuntimeError(
            "No uniquely identifiable cells. Check the condition representation "
            "or add explicit matches after inspecting the ambiguous groups."
        )

    # -------------------------------------------------------------------------
    # Run the current raw-data extractor only for cleanly matched cells.
    # -------------------------------------------------------------------------
    analysis_rows = []
    for _, match in clean_matches.iterrows():
        path = raw_dir / str(match["source_file"])
        print(f"\nProcessing clean match: cell {int(match.cell)} / npy row {int(match.npy_row)}")
        try:
            _, metadata, summary = extract_curve_lg_mj1(path)
            evaluated = evaluate_cell(summary)

            row = {
                **match.to_dict(),
                **evaluated,
                "current_extractor_life_90_EFC": float(metadata["cycle_life_efc"]),
                "current_extractor_life_90_censored": bool(metadata["cycle_life_censored"]),
                "current_extractor_life_90_difference_EFC": (
                    float(metadata["cycle_life_efc"]) - float(match["npy_lifetime_EFC"])
                ),
            }

            if alt_metadata is not None:
                alt = alt_metadata[
                    alt_metadata["cell_id"].str.contains(
                        rf"Cell{int(match.cell):02d}_", regex=True, na=False
                    )
                ]
                if len(alt) == 1:
                    row["other_extraction_life_EFC"] = float(alt.iloc[0]["cycle_life"])
                    row["other_extraction_life_difference_EFC"] = (
                        float(alt.iloc[0]["cycle_life"]) - float(match["npy_lifetime_EFC"])
                    )
                else:
                    row["other_extraction_life_EFC"] = np.nan
                    row["other_extraction_life_difference_EFC"] = np.nan

            analysis_rows.append(row)

        except Exception as exc:
            warnings.warn(f"Cell {int(match.cell)} failed: {exc}")

    results = pd.DataFrame(analysis_rows)

    # -------------------------------------------------------------------------
    # Save outputs next to the script.
    # -------------------------------------------------------------------------
    out_dir = SCRIPT_DIR / "lifetime_audit_matched"
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_matches.to_csv(out_dir / "clean_condition_matches.csv", index=False)
    ambiguous.to_csv(out_dir / "ambiguous_condition_candidates.csv", index=False)
    results.to_csv(out_dir / "matched_lifetime_analysis.csv", index=False)
    npy_cond.to_csv(out_dir / "npy_condition_table.csv", index=False)
    raw_cond.to_csv(out_dir / "raw_condition_table.csv", index=False)

    print("\n=== Matched lifetime results ===")
    display_cols = [
        "npy_row", "cell", "temperature_C", "charge_C", "discharge_C",
        "npy_lifetime_EFC", "current_extractor_life_90_EFC",
        "current_extractor_life_90_difference_EFC",
    ]
    extra = [c for c in ["other_extraction_life_EFC", "other_extraction_life_difference_EFC"] if c in results]
    print(results[display_cols + extra].to_string(index=False))

    print("\n=== Summary ===")
    if len(results):
        diff = results["current_extractor_life_90_difference_EFC"].to_numpy(float)
        print(f"Matched cells analysed: {len(results)}")
        print(f"Mean signed difference: {np.mean(diff):.2f} EFC")
        print(f"Median signed difference: {np.median(diff):.2f} EFC")
        print(f"Mean absolute difference: {np.mean(np.abs(diff)):.2f} EFC")
        print(f"Median absolute difference: {np.median(np.abs(diff)):.2f} EFC")

    print(f"\nOutputs written to: {out_dir}")


if __name__ == "__main__":
    main()
