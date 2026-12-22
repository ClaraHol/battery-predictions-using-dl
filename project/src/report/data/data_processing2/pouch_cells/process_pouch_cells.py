"""
Batch-process Farasis pouch-cell types into the common processed-data structure.

Raw input may contain additional protocol subdirectories, e.g.::

    RAW_ROOT/rpt_data/PB-b2/1_MP/030_dchg_cap_rpt.xlsx
    RAW_ROOT/rpt_data/PB-b2/2_CCCV/032_dchg_cap_rpt.xlsx

and the corresponding test-data parquet files may be nested in the same way.
File discovery is therefore recursive and cells are paired by their leading
numeric cell ID, not by directory depth.

Input:
    RAW_ROOT/rpt_data/<cell_type>/**/*.xlsx
    RAW_ROOT/test_data/<cell_type>/**/*.parquet

Output:
    PROCESSED_ROOT/<cell_type>/
        <cell_type>_all_curves.parquet
        <cell_type>_all_metadata.parquet
        <cell_type>_rpt_summary.parquet
        <cell_type>_processing_log.csv
        <cell_type>_extraction_audit.csv

Additional metadata:
    The processor derives ``cell_type``, ``base_chemistry`` and
    ``production_batch`` directly from the raw cell-type directory name.  It
    deliberately does not depend on the paper's 123-cell/group lookup table.

Environment variables:
    POUCH_CELL_TYPE   Process one pouch type only (otherwise all eight).
    POUCH_RAW_ROOT    Override the raw pouch root.
    POUCH_PROCESSED_ROOT
                      Override the processed-data output root.
"""

from __future__ import annotations

from pathlib import Path
import gc
import os
import re

import pandas as pd

from extract_pouch_rpt import (
    Q_NOM_BY_TYPE,
    extract_cell,
)


DEFAULT_RAW_ROOTS = [
    Path("/work3/claho/battery_datasets/pouch_cells"),
    Path("/work3/s214728/battery-predictions/pouch_cells"),
]


def choose_raw_root() -> Path:
    override = os.environ.get("POUCH_RAW_ROOT", "").strip()
    if override:
        root = Path(override)
        if not (root / "rpt_data").is_dir():
            raise FileNotFoundError(
                f"POUCH_RAW_ROOT={root} has no rpt_data directory"
            )
        if not (root / "test_data").is_dir():
            raise FileNotFoundError(
                f"POUCH_RAW_ROOT={root} has no test_data directory"
            )
        return root

    for root in DEFAULT_RAW_ROOTS:
        if (root / "rpt_data").is_dir() and (root / "test_data").is_dir():
            return root

    searched = "\n  ".join(str(p) for p in DEFAULT_RAW_ROOTS)
    raise FileNotFoundError(
        "Could not locate pouch raw data. Searched:\n  " + searched +
        "\nSet POUCH_RAW_ROOT explicitly if the dataset is elsewhere."
    )


RAW_ROOT = choose_raw_root()
RPT_ROOT = RAW_ROOT / "rpt_data"
TEST_ROOT = RAW_ROOT / "test_data"

PROCESSED_ROOT = Path(
    os.environ.get(
        "POUCH_PROCESSED_ROOT",
        "/work3/s214728/battery-predictions/processed_data/pouch_cells",
    )
)

ALL_CELL_TYPES = [
    "PA-b1",
    "PA-b2",
    "PA-b3",
    "PB-b1",
    "PB-b2",
    "PC-b1",
    "PC-b2",
    "PD",
]

# Metadata intrinsic to the raw pouch directory structure.  Keep this
# independent of the paper's cell/group lookup table so partially available
# datasets can be processed without assuming that all 123 published cells are
# present.
BASE_CHEMISTRY_BY_TYPE = {
    "PA-b1": "PA",
    "PA-b2": "PA",
    "PA-b3": "PA",
    "PB-b1": "PBC",
    "PB-b2": "PBC",
    "PC-b1": "PBC",
    "PC-b2": "PBC",
    "PD": "PD",
}


def production_batch_from_cell_type(cell_type: str) -> str | None:
    """Return b1/b2/b3 for batch-labelled pouch types, otherwise None."""
    match = re.search(r"-b(\d+)$", cell_type)
    return f"b{match.group(1)}" if match else None


def intrinsic_cell_metadata(cell_type: str) -> dict[str, str | None]:
    """Metadata that can be derived without any external cell mapping."""
    return {
        "cell_type": cell_type,
        "base_chemistry": BASE_CHEMISTRY_BY_TYPE[cell_type],
        "production_batch": production_batch_from_cell_type(cell_type),
    }

POUCH_CELL_TYPE = os.environ.get("POUCH_CELL_TYPE", "").strip()
CELL_TYPES = [POUCH_CELL_TYPE] if POUCH_CELL_TYPE else ALL_CELL_TYPES

if any(cell_type not in ALL_CELL_TYPES for cell_type in CELL_TYPES):
    raise ValueError(
        f"Invalid POUCH_CELL_TYPE={POUCH_CELL_TYPE!r}. "
        f"Expected one of {ALL_CELL_TYPES}."
    )


_CELL_ID_RE = re.compile(r"^(\d+)")


def cell_numeric_id(path: Path) -> int:
    """Return the leading numeric cell ID from a raw filename."""
    match = _CELL_ID_RE.match(path.stem)
    if match is None:
        raise ValueError(
            f"Cannot determine cell ID from filename: {path}"
        )
    return int(match.group(1))


def index_unique_by_id(paths: list[Path], label: str, base: Path) -> dict[int, Path]:
    """Index files by cell ID and reject ambiguous duplicate IDs."""
    by_id: dict[int, Path] = {}
    duplicates: dict[int, list[Path]] = {}

    for path in paths:
        cell_id = cell_numeric_id(path)
        if cell_id in by_id:
            duplicates.setdefault(cell_id, [by_id[cell_id]]).append(path)
        else:
            by_id[cell_id] = path

    if duplicates:
        lines = []
        for cell_id, dup_paths in sorted(duplicates.items()):
            rel = [str(p.relative_to(base)) for p in dup_paths]
            lines.append(f"  {cell_id:03d}: {rel}")
        raise ValueError(
            f"Duplicate {label} cell IDs found under {base}:\n" +
            "\n".join(lines)
        )

    return by_id


def find_cell_files(cell_type: str):
    """
    Recursively discover and pair XLSX/parquet files for one pouch group.

    Pairing is by the leading numeric ID in each filename. Directory names
    (e.g. 1_MP, 2_CCCV) are treated only as storage organization and do not
    alter the cell identity.
    """
    rpt_base = RPT_ROOT / cell_type
    test_base = TEST_ROOT / cell_type

    if not rpt_base.is_dir():
        raise FileNotFoundError(f"{cell_type}: missing RPT directory {rpt_base}")
    if not test_base.is_dir():
        raise FileNotFoundError(f"{cell_type}: missing test directory {test_base}")

    xlsx_files = sorted(p for p in rpt_base.rglob("*.xlsx") if p.is_file())
    parquet_files = sorted(p for p in test_base.rglob("*.parquet") if p.is_file())

    if not xlsx_files:
        raise FileNotFoundError(
            f"{cell_type}: no XLSX files recursively under {rpt_base}"
        )
    if not parquet_files:
        raise FileNotFoundError(
            f"{cell_type}: no parquet files recursively under {test_base}"
        )

    xlsx_by_id = index_unique_by_id(xlsx_files, "XLSX", rpt_base)
    parquet_by_id = index_unique_by_id(parquet_files, "parquet", test_base)

    xlsx_ids = set(xlsx_by_id)
    parquet_ids = set(parquet_by_id)
    only_xlsx = sorted(xlsx_ids - parquet_ids)
    only_parquet = sorted(parquet_ids - xlsx_ids)

    if only_xlsx or only_parquet:
        details = []
        if only_xlsx:
            details.append(
                "XLSX-only IDs=" + ",".join(f"{x:03d}" for x in only_xlsx)
            )
        if only_parquet:
            details.append(
                "parquet-only IDs=" + ",".join(f"{x:03d}" for x in only_parquet)
            )
        raise ValueError(
            f"{cell_type}: XLSX/parquet cell IDs do not match after recursive "
            f"discovery ({'; '.join(details)})"
        )

    pairs = [
        (cell_id, xlsx_by_id[cell_id], parquet_by_id[cell_id])
        for cell_id in sorted(xlsx_ids)
    ]

    print(
        f"  Discovery: {len(xlsx_files)} XLSX, {len(parquet_files)} parquet, "
        f"{len(pairs)} matched cells"
    )
    protocol_dirs = sorted(
        {
            str(p.parent.relative_to(rpt_base))
            for p in xlsx_files
            if p.parent != rpt_base
        }
    )
    if protocol_dirs:
        print("  Nested RPT directories: " + ", ".join(protocol_dirs))

    return pairs


def relative_or_absolute(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def main():
    print(f"Raw pouch root:       {RAW_ROOT}")
    print(f"Processed pouch root: {PROCESSED_ROOT}")

    for cell_type in CELL_TYPES:
        print("=" * 80)
        print(f"Processing {cell_type}")
        print("=" * 80)

        out_dir = PROCESSED_ROOT / cell_type
        out_dir.mkdir(parents=True, exist_ok=True)

        curves_all = []
        metadata_all = []
        rpt_all = []
        audit_all = []
        log = []

        files = find_cell_files(cell_type)
        q_nom = Q_NOM_BY_TYPE[cell_type]
        type_metadata = intrinsic_cell_metadata(cell_type)

        for numeric_id, xlsx_path, parquet_path in files:
            cell_id = f"{cell_type}_{numeric_id:03d}"
            xlsx_rel = relative_or_absolute(xlsx_path, RPT_ROOT / cell_type)
            parquet_rel = relative_or_absolute(parquet_path, TEST_ROOT / cell_type)

            print(f"  {cell_id}: {xlsx_rel} + {parquet_rel}")

            try:
                curves, rpt_summary, metadata, audit = extract_cell(
                    parquet_path=parquet_path,
                    xlsx_path=xlsx_path,
                    cell_id=cell_id,
                    chemistry=cell_type,
                    q_nom_ah=q_nom,
                )

                # Attach only metadata that is intrinsic to the raw dataset.
                # Group IDs are intentionally NOT assigned here; they can be
                # reconstructed later from cell type/batch plus ageing
                # conditions without depending on the paper's lookup table.
                curves = curves.copy()
                for key, value in type_metadata.items():
                    curves[key] = value
                curves_all.append(curves)

                rpt_summary = rpt_summary.copy()
                rpt_summary.insert(0, "cell_id", cell_id)
                rpt_summary.insert(1, "chemistry", cell_type)
                for key, value in type_metadata.items():
                    rpt_summary[key] = value
                rpt_all.append(rpt_summary)

                metadata = dict(metadata)
                metadata.update(type_metadata)
                metadata_all.append(metadata)

                audit = audit.copy()
                audit.insert(0, "cell_id", cell_id)
                audit.insert(1, "chemistry", cell_type)
                for key, value in type_metadata.items():
                    audit[key] = value
                audit_all.append(audit)

                log.append(
                    {
                        "cell_id": cell_id,
                        **type_metadata,
                        "xlsx_file": xlsx_rel,
                        "parquet_file": parquet_rel,
                        "status": "OK",
                        "reason": "",
                        "n_rpts_extracted": metadata["n_rpts_extracted"],
                        "efc50_lower": metadata["efc50_lower"],
                        "efc50_upper": metadata["efc50_upper"],
                        "cycle_life_efc": metadata["cycle_life_efc"],
                        "cycle_life_censored": metadata["cycle_life_censored"],
                    }
                )

                print(
                    f"    OK: EFC50 bracket "
                    f"{metadata['efc50_lower']:.2f}..{metadata['efc50_upper']:.2f}, "
                    f"lifetime={metadata['cycle_life_efc']:.1f}"
                    f"{'+' if metadata['cycle_life_censored'] else ''} EFC"
                )

            except Exception as exc:
                print(f"    SKIP: {type(exc).__name__}: {exc}")
                log.append(
                    {
                        "cell_id": cell_id,
                        **type_metadata,
                        "xlsx_file": xlsx_rel,
                        "parquet_file": parquet_rel,
                        "status": "SKIPPED",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "n_rpts_extracted": 0,
                        "efc50_lower": None,
                        "efc50_upper": None,
                        "cycle_life_efc": None,
                        "cycle_life_censored": None,
                    }
                )

            # Persist progress even if a later cell is externally killed, and
            # explicitly collect large transient parquet/pandas objects.
            pd.DataFrame(log).to_csv(
                out_dir / f"{cell_type}_processing_log.csv",
                index=False,
            )
            gc.collect()

        pd.DataFrame(log).to_csv(
            out_dir / f"{cell_type}_processing_log.csv",
            index=False,
        )

        if not curves_all:
            print(f"  No cells successfully processed for {cell_type}")
            continue

        curves = pd.concat(curves_all, ignore_index=True)
        metadata = pd.DataFrame(metadata_all)
        rpts = pd.concat(rpt_all, ignore_index=True)
        audit = pd.concat(audit_all, ignore_index=True)

        curves.to_parquet(
            out_dir / f"{cell_type}_all_curves.parquet",
            index=False,
        )
        metadata.to_parquet(
            out_dir / f"{cell_type}_all_metadata.parquet",
            index=False,
        )
        rpts.to_parquet(
            out_dir / f"{cell_type}_rpt_summary.parquet",
            index=False,
        )
        audit.to_csv(
            out_dir / f"{cell_type}_extraction_audit.csv",
            index=False,
        )

        print(
            f"  Saved {len(metadata)} cells, "
            f"{curves.groupby(['cell_id', 'curve_type']).ngroups} curves"
        )


if __name__ == "__main__":
    main()
