"""
Processes the Farasis pouch-cell TEST SET (Discovery Learning's own cells).

For each cell, expects:
    <cell_id>_single_parquet_with_soc_and_corrections.parquet
    <cell_id>_dchg_cap_rpt.xlsx

The pouch-cell parquet's stored `rpt` and `source` labels are not trusted as
the canonical RPT number. When available, the RPT timestamps in the metadata
XLSX are used to map parquet RPT rows to the correct RPT number.

Outputs
-------
1. pouch_cells_cell_metadata.csv

2. pouch_cells_early_curves.csv
   Columns:
       time_s, early_curve, cell_id

   `early_curve` is the RPT0 primary charging voltage curve. Time is shifted
   independently for each cell so the first sample is t=0.

3. pouch_cells_efc50_curves.csv
   Columns:
       lower_curve_time, upper_curve_time,
       lower_curve, upper_curve,
       weight, cell_id

   The lower/upper curves are the primary charging voltage curves from the two
   RPTs bracketing EFC50. Each curve's time is shifted independently so its
   first sample is t=0. If EFC50 lies exactly on one RPT, the same curve is used
   for both lower and upper and weight=0.

All output cell IDs are normalized by removing leading zeros, e.g. 001 -> 1.
"""

import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from pouch_parsers import (
    build_pouch_cells_cell_record,
    extract_primary_charging_curve,
    parse_pouch_cells_rpt_curves,
    parse_pouch_cells_rpt_metadata,
)


DATA_ROOT = Path("/work3/claho/battery_datasets")
OUTPUT_DIR = Path("/work3/claho/battery_datasets/processed/pouch_cells")
TARGET_EFC = 50

def get_pouch_cell_group(source_path) -> str:
    """
    Determine the pouch-cell group from the containing folder name.

    Folder names may contain an irrelevant suffix, e.g.:
        PA-...
        PB-...
        PC-...
        PD-...

    Returns one of: "PA", "PBC", "PD".
    """
    path = Path(source_path)

    # Inspect parent folders only; the filename itself is not used to
    # determine the group.
    for parent in path.parents:
        folder = parent.name.upper()

        if folder.startswith("PA"):
            return "PA"
        if folder.startswith("PB") or folder.startswith("PC"):
            return "PBC"
        if folder.startswith("PD"):
            return "PD"

    raise ValueError(
        f"Could not determine pouch-cell group from path: {source_path}. "
        "Expected a parent folder starting with PA, PB, PC, or PD."
    )

def normalize_pouch_cell_id(cell_id, source_path=None) -> str:
    """
    Convert the filename cell number to the final pouch-cell ID.

    The filename already contains the desired global cell number.

    Naming:
        PA folders     -> PA_0 ... PA_19
        PB/PC folders  -> PBC_20 ... PBC_105
        PD folders     -> PD_106 ...

    Examples:
        000 in PA-* -> PA_0
        019 in PA-* -> PA_19
        020 in PB-* or PC-* -> PBC_20
        105 in PB-* or PC-* -> PBC_105
        106 in PD-* -> PD_106

    `source_path` is used only to determine which folder group the cell
    belongs to.
    """
    value = str(cell_id).strip()

    # Allow already-normalized IDs to pass through unchanged. This is useful
    # because the formatting helpers receive the normalized ID from main().
    if re.fullmatch(r"(?:PA|PBC|PD)_\d+", value):
        return value

    if not value.isdigit():
        raise ValueError(
            f"Expected a numeric pouch-cell filename ID, got {cell_id!r}"
        )

    if source_path is None:
        raise ValueError(
            f"source_path is required to normalize numeric pouch-cell ID {cell_id!r}"
        )

    cell_number = int(value)

    if cell_number < 0:
        raise ValueError(
            f"Invalid pouch-cell filename number {cell_id!r}; expected a non-negative number."
        )

    group = get_pouch_cell_group(source_path)

    if group == "PA":
        if not 0 <= cell_number <= 19:
            raise ValueError(
                f"PA cell {cell_id!r} has number {cell_number}, "
                "but PA cells are expected to be PA_0 ... PA_19."
            )
        return f"PA_{cell_number}"

    if group == "PBC":
        if not 20 <= cell_number <= 112:
            raise ValueError(
                f"PB/PC cell {cell_id!r} has number {cell_number}, "
                "but PB/PC cells are expected to be PBC_20 ... PBC_105."
            )
        return f"PBC_{cell_number}"

    # group == "PD"
    if cell_number < 113:
        raise ValueError(
            f"PD cell {cell_id!r} has number {cell_number}, "
            "but PD cells are expected to start at PD_106."
        )

    return f"PD_{cell_number}"

def format_early_curve(curve: pd.DataFrame, cell_id: str) -> pd.DataFrame:
    """
    Convert an extracted RPT0 charging curve to:
        time_s, early_curve, cell_id

    The first time sample is shifted to zero.
    """
    if curve.empty:
        raise ValueError(f"Empty early charging curve for cell {cell_id}")

    required = {"time_s", "voltage_V"}
    missing = required - set(curve.columns)
    if missing:
        raise KeyError(
            f"Early curve for cell {cell_id} is missing columns/work3/claho/battery_datasets/pouch_cells {sorted(missing)}"
        )

    out = curve[["time_s", "voltage_V"]].copy().reset_index(drop=True)
    out["time_s"] = pd.to_numeric(out["time_s"], errors="coerce")

    if out["time_s"].isna().all():
        raise ValueError(f"Early curve for cell {cell_id} has no valid time values")

    # extract_primary_charging_curve() returns rows in chronological order.
    first_time = out["time_s"].dropna().iloc[0]
    out["time_s"] = out["time_s"] - first_time

    out = out.rename(columns={"voltage_V": "early_curve"})
    out["cell_id"] = normalize_pouch_cell_id(cell_id)

    return out[["time_s", "early_curve", "cell_id"]]


def format_efc50_curves(
    lower_curve: pd.DataFrame,
    upper_curve: pd.DataFrame,
    weight: float,
    cell_id: str,
) -> pd.DataFrame:
    """
    Combine the two charging curves bracketing EFC50 into:

        lower_curve_time, upper_curve_time,
        lower_curve, upper_curve,
        weight, cell_id

    Lower and upper time axes are shifted independently so each starts at 0.
    Curves are aligned by sample order. If they have unequal lengths, the
    shorter side is padded with NaN rather than truncating the longer curve.
    """
    required = {"time_s", "voltage_V"}

    for name, curve in (("lower", lower_curve), ("upper", upper_curve)):
        if curve.empty:
            raise ValueError(f"Empty {name} EFC50 curve for cell {cell_id}")
        missing = required - set(curve.columns)
        if missing:
            raise KeyError(
                f"{name.capitalize()} EFC50 curve for cell {cell_id} "
                f"is missing columns {sorted(missing)}"
            )

    lower = lower_curve[["time_s", "voltage_V"]].copy().reset_index(drop=True)
    upper = upper_curve[["time_s", "voltage_V"]].copy().reset_index(drop=True)

    lower["time_s"] = pd.to_numeric(lower["time_s"], errors="coerce")
    upper["time_s"] = pd.to_numeric(upper["time_s"], errors="coerce")

    if lower["time_s"].isna().all():
        raise ValueError(f"Lower EFC50 curve for cell {cell_id} has no valid time values")
    if upper["time_s"].isna().all():
        raise ValueError(f"Upper EFC50 curve for cell {cell_id} has no valid time values")

    lower_first = lower["time_s"].dropna().iloc[0]
    upper_first = upper["time_s"].dropna().iloc[0]

    lower["lower_curve_time"] = lower["time_s"] - lower_first
    lower["lower_curve"] = lower["voltage_V"]
    lower["_sample_idx"] = np.arange(len(lower))

    upper["upper_curve_time"] = upper["time_s"] - upper_first
    upper["upper_curve"] = upper["voltage_V"]
    upper["_sample_idx"] = np.arange(len(upper))

    # Outer merge preserves the full length of both curves.
    out = lower[["_sample_idx", "lower_curve_time", "lower_curve"]].merge(
        upper[["_sample_idx", "upper_curve_time", "upper_curve"]],
        on="_sample_idx",
        how="outer",
        validate="one_to_one",
        sort=True,
    )

    out["weight"] = float(weight)
    out["cell_id"] = normalize_pouch_cell_id(cell_id)

    return out[["lower_curve_time", "upper_curve_time", "lower_curve", "upper_curve", "weight", "cell_id"]]


def find_cell_pairs(raw_dir: Path):
    """Match parquet + XLSX files by leading cell_id."""
    pairs = {}

    for f in raw_dir.glob("**/*_dchg_cap_rpt.xlsx"):
        cell_id = f.name.split("_dchg_cap_rpt.xlsx")[0]
        pairs.setdefault(cell_id, {})["metadata"] = f

    for f in raw_dir.glob("**/*_single_parquet_with_soc_and_corrections.parquet"):
        cell_id = f.name.split("_single_parquet_with_soc_and_corrections.parquet")[0]
        pairs.setdefault(cell_id, {})["parquet"] = f

    complete = {
        cid: files
        for cid, files in pairs.items()
        if "metadata" in files and "parquet" in files
    }
    incomplete = {cid: files for cid, files in pairs.items() if cid not in complete}
    return complete, incomplete


def main(raw_dir: str):
    raw_dir = Path(raw_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    complete, incomplete = find_cell_pairs(raw_dir)
    if incomplete:
        print(
            f"Skipping {len(incomplete)} cell(s) missing one of the two required files: "
            f"{sorted(incomplete.keys())}"
        )

    print(f"Processing {len(complete)} cell(s) with both files present.\n")

    metadata_rows = []
    early_frames = []
    efc50_frames = []
    errors = []

    for cell_id, files in sorted(complete.items()):
        print(f"[{cell_id}]")

        try:
            output_cell_id = normalize_pouch_cell_id(cell_id, files["metadata"])
            rpt_meta = parse_pouch_cells_rpt_metadata(files["metadata"])

            # Scan the parquet to compute timestamp-anchored RPT -> EFC values.
            record = build_pouch_cells_cell_record(
                cell_id=cell_id,
                rpt_metadata=rpt_meta,
                parquet_path=str(files["parquet"]),
                target_efc=TARGET_EFC,
            )

            # Keep cell IDs consistent across metadata and curve outputs.
            record["cell_id"] = output_cell_id

            print(
                f"  nominal_capacity_Ah={record['nominal_capacity_Ah']:.2f}, "
                f"cycle_life_rpt_units={record['cycle_life_rpt_units']}, "
                f"cycle_life_efc_units={record['cycle_life_efc_units']:.1f}, "
                f"censored={record['cycle_life_censored']}"
            )
            print(
                f"  EFC{TARGET_EFC} brackets: RPT{record['efc50_rpt_before']} <-> "
                f"RPT{record['efc50_rpt_after']} "
                f"(weight={record['efc50_interp_weight']:.3f})"
            )

            rpt_before = int(record["efc50_rpt_before"])
            rpt_after = int(record["efc50_rpt_after"])
            weight = float(record["efc50_interp_weight"])

            # Scan the huge parquet only once more to collect all needed RPT curves.
            requested_rpts = {0, rpt_before, rpt_after}
            curves = parse_pouch_cells_rpt_curves(
                parquet_path=str(files["parquet"]),
                rpt_numbers=requested_rpts,
                rpt_metadata=rpt_meta,
            )

            # ----------------------------
            # Early/RPT0 charging curve
            # ----------------------------
            rpt0_curve = extract_primary_charging_curve(curves[0])
            early_formatted = format_early_curve(
                curve=rpt0_curve,
                cell_id=output_cell_id,
            )

            # ----------------------------
            # EFC50 bracketing curves
            # ----------------------------
            lower_curve = extract_primary_charging_curve(curves[rpt_before])
            print(
                f"  EFC{TARGET_EFC} lower step number: "
                f"{lower_curve['step_no'].iloc[0]}"
            )

            if rpt_after == rpt_before:
                # Exact hit: use the same physical curve on both sides.
                upper_curve = lower_curve.copy()
            else:
                upper_curve = extract_primary_charging_curve(curves[rpt_after])
                print(
                    f"  EFC{TARGET_EFC} upper step number: "
                    f"{upper_curve['step_no'].iloc[0]}"
                )

            efc50_formatted = format_efc50_curves(
                lower_curve=lower_curve,
                upper_curve=upper_curve,
                weight=weight,
                cell_id=output_cell_id,
            )

            print(
                f"  RPT0 curve: {len(rpt0_curve)} rows, "
                f"EFC{TARGET_EFC} lower: {len(lower_curve)} rows, "
                f"EFC{TARGET_EFC} upper: {len(upper_curve)} rows"
            )

            # Commit only after all required processing for this cell succeeds.
            metadata_rows.append(record)
            early_frames.append(early_formatted)
            efc50_frames.append(efc50_formatted)

        except Exception as e:
            errors.append((normalize_pouch_cell_id(cell_id), str(e), traceback.format_exc()))
            print(f"  ERROR: {e}")
            continue

    # ----------------------------
    # Save metadata
    # ----------------------------
    metadata_df = pd.DataFrame(metadata_rows)
    metadata_path = OUTPUT_DIR / "pouch_cells_metadata.csv"
    metadata_df.to_csv(metadata_path, index=False)
    print(
        f"\nMetadata (includes EFC{TARGET_EFC} bracketing RPTs + weight per cell) "
        f"-> {metadata_path}"
    )

    # ----------------------------
    # Save already-formatted RPT0/early curves
    # ----------------------------
    if early_frames:
        early_path = OUTPUT_DIR / "pouch_cells_early_curves.csv"
        early_df = pd.concat(early_frames, ignore_index=True)
        early_df.to_csv(early_path, index=False)
        print(
            f"Early curves -> {early_path} "
            f"(columns: time_s, early_curve, cell_id)"
        )

    # ----------------------------
    # Save already-formatted EFC50 curves
    # ----------------------------
    if efc50_frames:
        efc50_path = OUTPUT_DIR / "pouch_cells_efc50_curves.csv"
        efc50_df = pd.concat(efc50_frames, ignore_index=True)
        efc50_df.to_csv(efc50_path, index=False)
        print(
            f"EFC{TARGET_EFC} curves -> {efc50_path} "
            f"(columns: lower_curve_time, upper_curve_time, lower_curve, "
            f"upper_curve, weight, cell_id)"
        )

    if errors:
        error_path = OUTPUT_DIR / "pouch_cells_parse_errors.csv"
        pd.DataFrame(
            errors, columns=["cell_id", "error", "traceback"]
        ).to_csv(error_path, index=False)
        print(f"\n{len(errors)} pouch cell(s) failed - see {error_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)

    main(sys.argv[1])
