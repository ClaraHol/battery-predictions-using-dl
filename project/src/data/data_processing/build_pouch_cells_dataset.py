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
   Columns:
       cell_id, source_dataset, operational_cluster,
       cycle_life, model_group_id, paper_group_id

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

Output cell IDs use the containing folder family plus the zero-based
global filename number:
    PA* folders     -> PA_0 ... PA_19
    PB*/PC* folders -> PBC_20 ... PBC_105
    PD* folders     -> PD_106 ...
"""

import sys
import traceback
import re
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from pouch_parsers import (
    build_pouch_cells_cell_record,
    extract_primary_charging_curve,
    parse_pouch_cells_rpt_curves,
    parse_pouch_cells_rpt_metadata,
)

# Use exactly the same operational-condition rounding as the public-cell
# pipeline so pouch-test model_group_id values are compatible with training.
from config_and_cleaning import (
    TEMP_ROUND_TO,
    CRATE_ROUND_TO,
    round_to_grid,
)


DATA_ROOT = Path("/work3/claho/battery_datasets")
OUTPUT_DIR = Path("/work3/claho/battery_datasets/processed/pouch_cells")
TARGET_EFC = 50



# ---------------------------------------------------------------------------
# Farasis paper oracle / operational-condition metadata
# ---------------------------------------------------------------------------

# Paper group index -> (average temperature [C],
#                       average charge C-rate,
#                       average discharge C-rate)
GROUP_AVERAGES = {
    1: (25.0, 1.07, 0.99),
    2: (25.0, 0.31, 0.33),
    3: (45.0, 1.10, 0.99),
    4: (25.0, 0.31, 0.33),
    5: (25.0, 1.07, 0.99),
    6: (45.0, 0.33, 0.33),
    7: (25.0, 1.07, 0.99),
    8: (45.0, 1.10, 0.99),
    9: (25.0, 0.31, 0.33),
    10: (45.0, 0.33, 0.33),
    11: (35.0, 0.88, 1.00),
    12: (45.0, 0.92, 1.00),
    13: (25.0, 0.50, 1.00),
    14: (30.0, 1.02, 1.00),
    15: (45.0, 1.17, 1.00),
    16: (32.5, 0.39, 0.56),
    17: (32.5, 0.39, 0.56),
    18: (45.0, 0.94, 1.00),
    19: (45.0, 0.95, 1.00),
    20: (30.0, 0.32, 0.33),
    21: (45.0, 0.91, 1.00),
    22: (45.0, 0.92, 1.00),
    23: (50.0, 0.95, 1.00),
    24: (45.0, 0.94, 1.00),
    25: (50.0, 0.93, 1.00),
    26: (45.0, 0.96, 1.00),
    27: (32.5, 0.50, 0.56),
    28: (45.0, 0.94, 1.00),
    29: (45.0, 0.95, 1.00),
    30: (25.0, 0.36, 0.37),
    31: (50.0, 0.93, 1.00),
    32: (45.0, 0.96, 1.00),
    33: (25.0, 1.42, 0.34),
    34: (25.0, 0.31, 0.34),
    35: (45.0, 0.34, 0.34),
    36: (20.0, 1.19, 1.01),
    37: (25.0, 1.03, 1.01),
}

assert len(GROUP_AVERAGES) == 37

# These cells use proprietary industrial driving-cycle protocols. They are
# still assigned the paper group's average condition, but a message is printed
# because a single C-rate is only an approximation for them.
DRIVING_CYCLE_CELL_IDS = {"029", "030", "031", "111", "112", "041", "042"}


def _numeric_cell_index(value) -> int:
    """
    Convert number_relationship.xlsx / filename cell indices such as
    20, 20.0, '020', or '20' to the same integer key.
    """
    if pd.isna(value):
        raise ValueError("Missing cell index")

    s = str(value).strip()

    # Excel often reads integer-looking values as floats.
    try:
        f = float(s)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric cell index {value!r}") from exc

    if not f.is_integer():
        raise ValueError(f"Cell index must be an integer, got {value!r}")

    return int(f)


def _find_author_cycle_life_column(df: pd.DataFrame) -> str:
    """
    Find the author-provided cycle-life label column in number_relationship.xlsx.

    The published dataset documentation states that number_relationship.xlsx
    contains the cycle-life labels. Column spelling may vary slightly between
    dataset versions, so match normalized names rather than assuming one exact
    spelling.
    """
    def normalize(name):
        return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")

    normalized = {col: normalize(col) for col in df.columns}

    preferred = {
        "cycle_life",
        "cyclelife",
        "cycle_life_efc",
        "efc_cycle_life",
        "cycle_life_label",
        "cycle_life_labels",
        "life_efc",
        "efc_life",
    }

    exact = [col for col, n in normalized.items() if n in preferred]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(
            "Multiple possible cycle-life label columns found in "
            f"number_relationship.xlsx: {exact}"
        )

    contains_cycle_life = [
        col for col, n in normalized.items()
        if "cycle" in n and "life" in n
    ]
    if len(contains_cycle_life) == 1:
        return contains_cycle_life[0]
    if len(contains_cycle_life) > 1:
        raise ValueError(
            "Multiple columns containing 'cycle' and 'life' found in "
            f"number_relationship.xlsx: {contains_cycle_life}"
        )

    # Final fallback for dataset versions that simply call the label "EFC".
    efc_candidates = [
        col for col, n in normalized.items()
        if "efc" in n and "group" not in n and "rpt" not in n
    ]
    if len(efc_candidates) == 1:
        return efc_candidates[0]

    raise KeyError(
        "Could not identify the author-provided cycle-life label column in "
        "number_relationship.xlsx. "
        f"Actual columns: {list(df.columns)}"
    )


def build_test_set_oracle_features(number_relationship_path: str) -> pd.DataFrame:
    """
    Build one row per Farasis test cell from number_relationship.xlsx.

    In addition to cell -> paper-group mapping, this reads the AUTHOR-PROVIDED
    cycle-life label from the workbook. That label is used for the final
    metadata `cycle_life` field instead of reconstructing cycle life from the
    parquet throughput counter.

    Returns columns:
        raw_cell_number
        paper_group_id
        author_cycle_life
        temp_C
        charge_c_rate
        discharge_c_rate
        is_driving_cycle_cell
    """
    df = pd.read_excel(number_relationship_path, sheet_name="Sheet1")

    cycle_life_col = _find_author_cycle_life_column(df)
    print(
        f"Using author-provided cycle-life column "
        f"{cycle_life_col!r} from number_relationship.xlsx."
    )

    df = df.rename(
        columns={
            "cell index": "cell_index",
            "cell_index": "cell_index",
            "group index": "group_index",
            "group_index": "group_index",
            cycle_life_col: "author_cycle_life",
        }
    )

    required = {"cell_index", "group_index", "author_cycle_life"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(
            f"{number_relationship_path} is missing columns {sorted(missing)}. "
            f"Actual columns: {list(df.columns)}"
        )

    df = df[["cell_index", "group_index", "author_cycle_life"]].dropna(
        subset=["cell_index", "group_index"]
    ).copy()

    df["raw_cell_number"] = df["cell_index"].map(_numeric_cell_index)
    df["paper_group_id"] = pd.to_numeric(
        df["group_index"], errors="raise"
    ).astype(int)

    df["author_cycle_life"] = pd.to_numeric(
        df["author_cycle_life"], errors="coerce"
    )

    missing_life = df.loc[
        df["author_cycle_life"].isna(), "raw_cell_number"
    ].tolist()
    if missing_life:
        raise ValueError(
            "Missing/non-numeric author cycle-life labels for cell indices: "
            f"{missing_life}"
        )

    missing_groups = (
        set(df["paper_group_id"].unique()) - set(GROUP_AVERAGES)
    )
    if missing_groups:
        raise ValueError(
            f"number_relationship.xlsx references unknown paper groups "
            f"{sorted(missing_groups)}"
        )

    if df["raw_cell_number"].duplicated().any():
        dupes = sorted(
            df.loc[
                df["raw_cell_number"].duplicated(keep=False),
                "raw_cell_number",
            ].unique()
        )
        raise ValueError(
            f"number_relationship.xlsx contains duplicate cell indices: {dupes}"
        )

    records = []
    for row in df.itertuples(index=False):
        group = int(row.paper_group_id)
        temp_C, charge_c, discharge_c = GROUP_AVERAGES[group]

        raw_id_3 = f"{int(row.raw_cell_number):03d}"

        records.append(
            {
                "raw_cell_number": int(row.raw_cell_number),
                "paper_group_id": group,
                "author_cycle_life": float(row.author_cycle_life),
                "temp_C": float(temp_C),
                "charge_c_rate": float(charge_c),
                "discharge_c_rate": float(discharge_c),
                "is_driving_cycle_cell": raw_id_3 in DRIVING_CYCLE_CELL_IDS,
            }
        )

    result = pd.DataFrame(records).set_index("raw_cell_number").sort_index()

    n_driving = int(result["is_driving_cycle_cell"].sum())
    print(
        f"Loaded paper mapping + author cycle-life labels for {len(result)} cells "
        f"({n_driving} driving-cycle cells)."
    )

    return result


def make_operational_cluster(
    temp_C: float,
    charge_c_rate: float,
    discharge_c_rate: float,
) -> tuple:
    """
    Round the paper group averages onto the SAME grid used by the public
    training-data pipeline.
    """
    # Round once more to a fixed decimal precision so equivalent cluster
    # values compare equal even if one CSV contains a representation such as
    # 0.30000000000000004 while another contains 0.3.
    return tuple(
        round(float(x), 10)
        for x in (
            round_to_grid(temp_C, TEMP_ROUND_TO),
            round_to_grid(charge_c_rate, CRATE_ROUND_TO),
            round_to_grid(discharge_c_rate, CRATE_ROUND_TO),
        )
    )


def operational_cluster_to_string(cluster: tuple) -> str:
    """Stable CSV representation, e.g. '(25.0, 1.0, 1.0)'."""
    return str(tuple(float(x) for x in cluster))


def _parse_operational_cluster(value) -> tuple:
    """Normalize a cluster stored in a public metadata CSV to a float tuple."""
    if isinstance(value, tuple):
        parsed = value
    elif isinstance(value, list):
        parsed = tuple(value)
    else:
        try:
            parsed = ast.literal_eval(str(value))
        except (ValueError, SyntaxError) as exc:
            raise ValueError(
                f"Could not parse operational_cluster value {value!r}"
            ) from exc

    if not isinstance(parsed, (tuple, list)) or len(parsed) != 3:
        raise ValueError(
            f"Expected operational_cluster to contain 3 values, got {value!r}"
        )

    return tuple(round(float(x), 10) for x in parsed)


def load_model_group_mapping(public_groups_path: str) -> dict:
    """
    Load or derive the public/training operational_cluster -> model_group_id
    mapping.

    Preferred case:
        If `model_group_id` already exists in the public metadata, use it.

    Current pipeline case:
        `public_cell_metadata_all_groups.csv` contains `operational_cluster`
        but no `model_group_id`. In that case, reproduce a deterministic model
        group numbering by:

            1. parsing every unique operational_cluster,
            2. sorting the cluster tuples lexicographically, and
            3. assigning IDs 0, 1, 2, ...

    This means the pouch test set uses one shared model-group ID for every
    public operational cluster rather than inventing IDs independently for
    pouch cells.
    """
    df = pd.read_csv(public_groups_path)

    if "operational_cluster" not in df.columns:
        raise KeyError(
            f"{public_groups_path} is missing 'operational_cluster'. "
            f"Actual columns: {list(df.columns)}"
        )

    parsed_clusters = df["operational_cluster"].dropna().map(
        _parse_operational_cluster
    )

    unique_clusters = sorted(set(parsed_clusters))

    if not unique_clusters:
        raise ValueError(
            f"No operational clusters found in {public_groups_path}"
        )

    # --------------------------------------------------------------
    # If the public file already has explicit model-group IDs, honor
    # them instead of re-deriving anything.
    # --------------------------------------------------------------
    if "model_group_id" in df.columns:
        mapping = {}

        tmp = df[["operational_cluster", "model_group_id"]].dropna().copy()
        tmp["_cluster"] = tmp["operational_cluster"].map(
            _parse_operational_cluster
        )

        for row in tmp.itertuples(index=False):
            cluster = row._cluster
            model_group_id = int(row.model_group_id)

            previous = mapping.get(cluster)
            if previous is not None and previous != model_group_id:
                raise ValueError(
                    f"Operational cluster {cluster} maps to multiple "
                    f"model_group_id values in {public_groups_path}: "
                    f"{previous} and {model_group_id}"
                )

            mapping[cluster] = model_group_id

        print(
            f"Loaded {len(mapping)} explicit public "
            "operational-cluster/model-group mappings."
        )
        return mapping

    # --------------------------------------------------------------
    # No model_group_id column: derive stable IDs from sorted unique
    # public operational clusters.
    # --------------------------------------------------------------
    mapping = {
        cluster: model_group_id
        for model_group_id, cluster in enumerate(unique_clusters)
    }

    print(
        f"Derived {len(mapping)} model-group IDs from the unique public "
        "operational clusters."
    )

    # Print the mapping so it is auditable and easy to compare with the
    # model-training code.
    for cluster, model_group_id in mapping.items():
        print(f"  model_group_id={model_group_id}: {cluster}")

    return mapping


def find_number_relationship_path(raw_dir: Path) -> Path:
    """
    Find number_relationship.xlsx without changing the existing one-argument
    command-line interface.
    """
    candidates = list(raw_dir.rglob("number_relationship.xlsx"))

    if not candidates:
        # Common alternative: stored somewhere under DATA_ROOT rather than
        # inside the raw pouch directory passed on the command line.
        candidates = list(DATA_ROOT.rglob("number_relationship.xlsx"))

    # Remove duplicate resolved paths.
    unique = []
    seen = set()
    for path in candidates:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)

    if len(unique) == 1:
        return unique[0]

    if not unique:
        raise FileNotFoundError(
            "Could not find number_relationship.xlsx under the pouch raw "
            f"directory ({raw_dir}) or DATA_ROOT ({DATA_ROOT})."
        )

    raise ValueError(
        "Found multiple number_relationship.xlsx files; cannot choose safely: "
        + ", ".join(str(p) for p in unique)
    )


def build_final_pouch_metadata_row(
    output_cell_id: str,
    raw_cell_id,
    pouch_record: dict,
    oracle_features: pd.DataFrame,
    model_group_mapping: dict,
) -> dict:
    """
    Convert the detailed pouch parsing record into the metadata schema used
    by the model:

        cell_id, source_dataset, operational_cluster,
        cycle_life, model_group_id, paper_group_id
    """
    raw_number = _numeric_cell_index(raw_cell_id)

    if raw_number not in oracle_features.index:
        raise KeyError(
            f"Cell {raw_cell_id!r} (numeric index {raw_number}) is missing "
            "from number_relationship.xlsx"
        )

    oracle = oracle_features.loc[raw_number]

    cluster = make_operational_cluster(
        temp_C=float(oracle["temp_C"]),
        charge_c_rate=float(oracle["charge_c_rate"]),
        discharge_c_rate=float(oracle["discharge_c_rate"]),
    )

    # Pouch-test operational clusters do NOT have to exist in the public
    # training set. Reuse a public model_group_id only when there is an exact
    # match; otherwise leave it blank so it can be overwritten later.
    model_group_id = model_group_mapping.get(cluster, pd.NA)

    if pd.isna(model_group_id):
        print(
            f"  NOTE: {output_cell_id} / paper group "
            f"{int(oracle['paper_group_id'])} has operational cluster {cluster}, "
            "which is not present in the public training clusters. "
            "Leaving model_group_id blank."
        )

    if bool(oracle["is_driving_cycle_cell"]):
        print(
            f"  NOTE: {output_cell_id} is a driving-cycle protocol cell; "
            "paper-group average C-rates are approximate."
        )

    return {
        "cell_id": output_cell_id,
        "source_dataset": "pouch_test",
        "operational_cluster": operational_cluster_to_string(cluster),
        # Use the author-provided Farasis label from number_relationship.xlsx.
        # The parquet-derived value is retained only for RPT/EFC50 processing.
        "cycle_life": float(oracle["author_cycle_life"]),
        "model_group_id": (
            pd.NA if pd.isna(model_group_id) else int(model_group_id)
        ),
        "paper_group_id": float(oracle["paper_group_id"]),
    }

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
            f"Early curve for cell {cell_id} is missing columns {sorted(missing)}"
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

    return out[
        [
            "lower_curve_time",
            "upper_curve_time",
            "lower_curve",
            "upper_curve",
            "weight",
            "cell_id",
        ]
    ]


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

    # Paper group membership / group-average operating conditions.
    number_relationship_path = find_number_relationship_path(raw_dir)
    print(f"Using paper cell/group mapping: {number_relationship_path}")
    oracle_features = build_test_set_oracle_features(
        str(number_relationship_path)
    )

    # Reuse the model-group IDs learned/assigned by the public training-data
    # pipeline. Do not independently renumber operational clusters here.
    public_groups_path = (
        DATA_ROOT / "processed" / "public_cell_metadata_all_groups.csv"
    )

    if public_groups_path.exists():
        model_group_mapping = load_model_group_mapping(
            str(public_groups_path)
        )
    else:
        model_group_mapping = {}
        print(
            f"Public model-group mapping not found at {public_groups_path}; "
            "model_group_id will be left blank for pouch cells."
        )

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

            raw_number = _numeric_cell_index(cell_id)
            author_cycle_life = float(
                oracle_features.loc[raw_number, "author_cycle_life"]
            )
            reconstructed_cycle_life = record.get("cycle_life_efc_units")

            print(
                f"  author_cycle_life_efc={author_cycle_life:.6f}"
            )
            if (
                reconstructed_cycle_life is not None
                and np.isfinite(float(reconstructed_cycle_life))
            ):
                print(
                    f"  reconstructed_cycle_life_efc="
                    f"{float(reconstructed_cycle_life):.6f} "
                    "(diagnostic only; not used in final metadata)"
                )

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

            # Convert the detailed pouch record + paper oracle mapping into
            # the SAME metadata schema expected by the model.
            final_metadata_row = build_final_pouch_metadata_row(
                output_cell_id=output_cell_id,
                raw_cell_id=cell_id,
                pouch_record=record,
                oracle_features=oracle_features,
                model_group_mapping=model_group_mapping,
            )

            # Commit only after all required processing for this cell succeeds.
            metadata_rows.append(final_metadata_row)
            early_frames.append(early_formatted)
            efc50_frames.append(efc50_formatted)

        except Exception as e:
            try:
                error_cell_id = normalize_pouch_cell_id(cell_id, files["metadata"])
            except Exception:
                error_cell_id = str(cell_id)

            errors.append((error_cell_id, str(e), traceback.format_exc()))
            print(f"  ERROR: {e}")
            continue

    # ----------------------------
    # Save metadata
    # ----------------------------
    metadata_columns = [
        "cell_id",
        "source_dataset",
        "operational_cluster",
        "cycle_life",
        "model_group_id",
        "paper_group_id",
    ]
    metadata_df = pd.DataFrame(
        metadata_rows,
        columns=metadata_columns,
    )

    if "model_group_id" in metadata_df.columns:
        metadata_df["model_group_id"] = (
            pd.to_numeric(metadata_df["model_group_id"], errors="coerce")
            .astype("Int64")
        )

    metadata_path = OUTPUT_DIR / "pouch_cells_metadata.csv"
    metadata_df.to_csv(metadata_path, index=False)
    print(
        f"\nModel-ready pouch metadata -> {metadata_path} "
        f"(columns: {', '.join(metadata_columns)})"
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
