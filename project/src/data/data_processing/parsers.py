"""
Per-format parsers. Each function takes a path (and any format-specific
extra info, e.g. a filename to decode) and returns a pandas DataFrame in
the STANDARD_COLUMNS schema defined in config_and_cleaning.py, ready to
hand to build_cell_record().

STATUS PER PARSER (check before trusting output):
    parse_cmu_vtc6      READY   - cycleNumber column is native, no inference needed
    parse_vtc5a_mat      READY   - CycCount is native; T1 is measured temperature
    parse_lgmj1          READY   - cycle boundaries derived from Discharge_Capacity_Ah
                                    resets (verified against real sample data).
                                    ** Temperature is NOT in the raw file - must be
                                    passed in explicitly (see NEEDS INPUT below). **
    parse_samsung_25r    READY   - cycle number column is native; C-rate/temp decoded
                                    from filename per the CYX-Y_Z-#N convention
    parse_snl_xlsx       *** NOT VERIFIED ***
                                    We have not yet seen a correct Sandia SNL cycling
                                    file (the first download turned out to be a nail-
                                    penetration abuse-test file, not cycling data).
                                    This function is written against the commonly
                                    documented Battery Archive schema but WILL likely
                                    need column-name fixes once you get the real file.
                                    It raises a clear error rather than silently
                                    parsing garbage if expected columns are missing.

NEEDS INPUT (can't be inferred from the files alone):
    - LG-MJ1 temperature: the 4TU dataset was cycled at 25C and 45C, but the raw
      csv has no temperature column. You'll need to pass temp_C_nameplate based
      on the filename or folder the file came from (once you can see real
      filenames - we haven't yet).
"""

import re
import numpy as np
import pandas as pd
from pathlib import Path

STANDARD_COLUMNS = [
    "time_s", "voltage_V", "current_A", "temp_C",
    "cycle_number", "charge_capacity_Ah", "discharge_capacity_Ah",
]


# ---------------------------------------------------------------------------
# Sony-VTC6 (CMU / KiltHub)
# ---------------------------------------------------------------------------


def parse_cmu_vtc6(csv_path: str) -> pd.DataFrame:
    raw = pd.read_csv(csv_path).sort_values("time_s").reset_index(drop=True)
    

    out = pd.DataFrame({
        "time_s": raw["time_s"],
        "voltage_V": raw["Ecell_V"],
        "current_A": raw["I_mA"] / 1000.0,
        "temp_C": raw["Temperature__C"],

        # Keep these for CMU-specific diagnostics
        "cycle_number": raw["cycleNumber"].astype(int),
        "Ns": raw["Ns"].astype(int),

        "charge_capacity_Ah": raw["QCharge_mA_h"] / 1000.0,
        "discharge_capacity_Ah": raw["QDischarge_mA_h"] / 1000.0,
    })


    return out


# ---------------------------------------------------------------------------
# Sony-VTC5A (TUM / mediaTUM) - Processed csv files
# ---------------------------------------------------------------------------
def parse_vtc5a(csv_path: str) -> pd.DataFrame:

    raw = pd.read_csv(csv_path).sort_values("Time").reset_index(drop=True)


    # The high-resolution arrays (Time, U, I, Ah, T1, CycCount, ...) are all
    # the same length; the low-res setpoint arrays (DateTime, AhChSet, ...)
    # are a different, shorter length and are NOT used here.

    out = pd.DataFrame({
        "time_s": np.asarray(raw["Time"], dtype=float),
        "voltage_V": np.asarray(raw["U"], dtype=float),
        "current_A": np.asarray(raw["I"], dtype=float),
        "temp_C": np.asarray(raw["T1"], dtype=float),
        "cycle_number": np.asarray(raw["CycCount"], dtype=int),
    })

    # Ah is a signed cumulative counter in this dataset (not separate
    # charge/discharge columns) - split by sign of current to reconstruct
    # per-cycle charge/discharge capacity the same way as the other sources.
    ah = np.asarray(raw["Ah"], dtype=float)
    is_charge = out["current_A"] > 0
    out["charge_capacity_Ah"] = np.where(is_charge, ah, np.nan)
    out["discharge_capacity_Ah"] = np.where(~is_charge, -ah, np.nan)
    # forward-fill within each cycle so both columns are always defined
    out["charge_capacity_Ah"] = out.groupby("cycle_number")["charge_capacity_Ah"].ffill().fillna(0.0)
    out["discharge_capacity_Ah"] = out.groupby("cycle_number")["discharge_capacity_Ah"].ffill().fillna(0.0)

    return out[STANDARD_COLUMNS]


# ---------------------------------------------------------------------------
# LG-MJ1 (4TU / VITO) - no native cycle number, no temperature column
# ---------------------------------------------------------------------------

RESET_THRESH_AH = 0.1

def parse_lgmj1_filename(csv_path: str):
    temp_C = int(re.search(r'T(\d+)', csv_path.name).group(1))
    if "driving" in csv_path.name.lower():
        chrg_c = None
        dchrg_c = None
    else:
        chrg_c = float(re.search(r"Ch(\d+(?:\.\d+)?)C", csv_path.name).group(1))
        dchrg_c = float(re.search(r"Dch(\d+(?:\.\d+)?)C", csv_path.name).group(1))
    return temp_C, chrg_c, dchrg_c
    

def parse_lgmj1(csv_path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    temp_C, _, _ = parse_lgmj1_filename(csv_path)
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    dcap = df["Discharge_Capacity_Ah"].ffill().fillna(0)
    cycle_number = (dcap.diff() < -RESET_THRESH_AH).cumsum()

    out = pd.DataFrame({
        "time_s": pd.to_numeric(df["Total_Time_Seconds"], errors="coerce"),
        "voltage_V": df["Voltage_V"],
        "current_A": df["Current_A"],
        "temp_C": float(temp_C),
        "cycle_number": cycle_number.astype(int),
        "charge_capacity_Ah": df["Charge_Capacity_Ah"],
        "discharge_capacity_Ah": dcap,
    })
    return out[STANDARD_COLUMNS]


# ---------------------------------------------------------------------------
# Samsung-25R (Zhu et al. / Zenodo) - condition encoded in filename
# ---------------------------------------------------------------------------
FILENAME_RE = re.compile(r"CY(?P<temp>-?\d+)-(?P<charge>[\d_]+)_(?P<discharge>[\d_]+)-#(?P<tag>\d+)")


def parse_samsung25r_filename(filename: str):
    """
    Decodes 'CYX-Y_Z-#N' -> temperature X, charge rate Y, discharge rate Z, cell tag N.
    Y/Z use underscore as decimal point (e.g. '0_5' -> 0.5C) based on the
    convention as described; VERIFY this against a couple of real filenames
    before trusting it at scale, since we haven't independently confirmed
    the decimal convention.
    """
    m = FILENAME_RE.search(filename)
    if not m:
        raise ValueError(f"Filename '{filename}' doesn't match expected CYX-Y_Z-#N pattern")
    temp_C = float(m.group("temp"))
    charge_c = float(m.group("charge").replace("_", "."))
    if charge_c == 5:
        charge_c = 0.5
    discharge_c = float(m.group("discharge").replace("_", "."))
    return temp_C, charge_c, discharge_c


def parse_samsung25r(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    out = pd.DataFrame({
        "time_s": df["time/s"],
        "voltage_V": df["Ecell/V"],
        "current_A": df["<I>/mA"] / 1000.0,
        "temp_C": np.nan,  # not logged per-row; comes from filename instead
        "cycle_number": df["cycle number"].astype(int),
        "charge_capacity_Ah": df["Q charge/mA.h"] / 1000.0,
        "discharge_capacity_Ah": df["Q discharge/mA.h"] / 1000.0,
    })
    return out[STANDARD_COLUMNS]
# ---------------------------------------------------------------------------
# SNL - LFP and NMC batteries
# ---------------------------------------------------------------------------

SNL_CELL_ID_RE = re.compile(
    r"SNL_18650_(?P<chem>LFP|NMC)_(?P<temp>-?\d+)C_"
    r"(?P<dod_low>\d+)-(?P<dod_high>\d+)_"
    r"(?P<charge>[\d.]+)/(?P<discharge>[\d.]+)C_(?P<tag>[a-z]+)"
)

SNL_CHEM_TO_SOURCE = {"LFP": "snl_lfp", "NMC": "snl_nmc"}

 
 
def parse_snl_cell_id(cell_id: str):
    """
    Decodes 'SNL_18650_LFP_25C_20-80_0.5/0.5C_a' into its components.
    Returns (source_dataset, temp_C, dod_low_pct, dod_high_pct, charge_c, discharge_c, tag).
    """
    m = SNL_CELL_ID_RE.search(cell_id)
    if not m:
        raise ValueError(f"cell_id '{cell_id}' doesn't match expected SNL naming pattern")
    return (
        SNL_CHEM_TO_SOURCE[m.group("chem")],
        float(m.group("temp")),
        int(m.group("dod_low")),
        int(m.group("dod_high")),
        float(m.group("charge")),
        float(m.group("discharge")),
        m.group("tag"),
    )
 
 
def parse_snl_voltage_timeseries(csv_path: str) -> dict:
    """
    Parses the real SNL voltage-only export (columns: cell_id, cycle,
    cycle_time, v, row_m, label, row) covering many cells in one file.
 
    CONFIRMED: every cell/cycle in this file is a pure CHARGING curve -
    monotonically rising voltage (0% decreasing steps checked across
    multiple cells/cycles), spanning from near the cell chemistry's low
    voltage bound up to its high one. There's no current column to prove
    this independently, but the voltage trace itself is unambiguous. This
    is NOT a mixed charge+discharge+rest cycle.
 
    Unlike the other parsers, this does NOT return a single standard-schema
    DataFrame, because this file has no current or capacity data at all -
    current_A/charge_capacity_Ah/discharge_capacity_Ah are meaningless here
    and filling them with NaN would silently break compute_c_rate() and
    compute_cycle_life() if run through process_cell() as-is.
 
    Returns a dict: {cell_id: {"voltage_curves": {cycle_number: DataFrame},
                                "temp_C": ..., "charge_c_rate": ...,
                                "discharge_c_rate": ..., "dod_low_pct": ...,
                                "dod_high_pct": ..., "source_dataset": ...}}
 
    charge_c_rate / discharge_c_rate / temp_C come directly from the
    cell_id naming convention (confirmed against Sandia's SNL study
    documentation), NOT computed from data - there's no current column to
    compute them from in this file.
 
    cycle_life is NOT included - this file has no capacity data, so cycle
    life can't be determined from it alone. A separate capacity/cycle-life
    summary file for these same cells is needed to complete the metadata.
    """
    df = pd.read_csv(csv_path)
    out = {}
    for cell_id, group in df.groupby("cell_id"):
        source_dataset, temp_C, dod_low, dod_high, charge_c, discharge_c, tag = parse_snl_cell_id(cell_id)
        curves = {}
        for cycle_number, cycle_group in group.groupby("cycle"):
            curves[int(cycle_number)] = pd.DataFrame({
                "time_s": cycle_group["cycle_time"].values,
                "voltage_V": cycle_group["v"].values,
                "cycle_number": int(cycle_number),
                "cell_id": cell_id,
            })
            
        out[cell_id] = {
            "voltage_curves": curves,
            "temp_C": temp_C,
            "charge_c_rate": charge_c,
            "discharge_c_rate": discharge_c,
            "dod_low_pct": dod_low,
            "dod_high_pct": dod_high,
            "source_dataset": source_dataset,
        }
    return out

def pivot_long_to_wide(df: pd.DataFrame, series_col: str, group_cols: list) -> pd.DataFrame:
    """Pivot a long-format (series, value) table to wide, one column per series prefix."""
    df = df.copy()
    # series values look like "ah_c: <cell_id>" -> take the part before ':' as the new column name
    df["_stat"] = df[series_col].str.split(":", n=1).str[0].str.strip()
    wide = df.pivot_table(
        index=group_cols,
        columns="_stat",
        values="value",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    return wide

def parse_snl_cycle_summary(csv_path: str) -> dict:
    """
    Parses the companion capacity-summary export (columns: cell_id,
    cycle_index, test_time, ah_c, ah_d, e_c, e_d) - one row per cycle 
    per cell, spanning each cell's full life. This is what feeds 
    config_and_cleaning.compute_snl_cycle_life();
    it does NOT include voltage curves (use parse_snl_voltage_timeseries
    for those).

    Returns {cell_id: DataFrame[cycle_number, discharge_capacity_Ah]} - only the columns
    actually needed for cycle-life computation are kept.
    """
    df = pd.read_csv(csv_path)
    df = pivot_long_to_wide(df, series_col="series", group_cols=["cell_id", "cycle_index", "test_time"])
    out = {}
    for cell_id, group in df.groupby("cell_id"):
        out[cell_id] = group[["cycle_index", "ah_d", "ah_c"]].sort_values("cycle_index").reset_index(drop=True)
        out[cell_id].rename(columns={"cycle_index": "cycle_number", "ah_d":"discharge_capacity_Ah"}, inplace=True)
    
    return out



# ---------------------------------------------------------------------------
# Sandia SNL (A123-M1A, LG-HG2) - *** SUPERSEDED - see parse_snl_voltage_timeseries
# above, which is written against a real confirmed file. This function below
# was written from documentation before any real SNL file was available and
# assumed a per-cell csv/xlsx with current+capacity columns, which the real
# export does NOT have. Kept here in case a different SNL export (e.g. a
# full cycling log with current/capacity) turns up later and matches this
# shape - otherwise, prefer parse_snl_voltage_timeseries. ***
# ---------------------------------------------------------------------------
def parse_snl_xlsx(xlsx_path: str) -> pd.DataFrame:
    """
    Battery Archive's published per-cell timeseries export commonly uses
    columns like: 'Cycle_Index', 'Test_Time (s)', 'Voltage (V)',
    'Current (A)', 'Cell_Temperature (C)', 'Charge_Capacity (Ah)',
    'Discharge_Capacity (Ah)' - but we have NOT confirmed this against your
    actual downloaded file (the one we inspected earlier was a mechanical
    abuse test, not cycling data). This function will raise a clear
    KeyError listing available columns if the guessed names are wrong -
    when that happens, send me the real column list and I'll fix this
    function rather than you having to guess at it.
    """
    df = pd.read_excel(xlsx_path)
    df.columns = [c.strip() for c in df.columns]

    expected = {
        "Cycle_Index": "cycle_number",
        "Test_Time (s)": "time_s",
        "Voltage (V)": "voltage_V",
        "Current (A)": "current_A",
        "Cell_Temperature (C)": "temp_C",
        "Charge_Capacity (Ah)": "charge_capacity_Ah",
        "Discharge_Capacity (Ah)": "discharge_capacity_Ah",
    }
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise KeyError(
            f"parse_snl_xlsx: expected columns {missing} not found in {xlsx_path}.\n"
            f"Actual columns present: {list(df.columns)}\n"
            f"This parser was written from documentation, not a verified real file - "
            f"please share these actual column names so this can be fixed."
        )

    out = df.rename(columns=expected)[list(expected.values())]
    out["cycle_number"] = out["cycle_number"].astype(int)
    return out[STANDARD_COLUMNS]
