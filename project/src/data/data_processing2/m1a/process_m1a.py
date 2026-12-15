
"""
Batch-process the SNL A123-M1A LFP public cells.

Raw input:
    DATA_DIR/SNL_18650_LFP_*.csv
    DATA_DIR/query26_summary_all_cells.csv

Output:
    OUT_DIR/m1a_all_curves.parquet
    OUT_DIR/m1a_all_metadata.parquet
    OUT_DIR/m1a_cycle_audit.parquet
    OUT_DIR/m1a_processing_log.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from extract_m1a import extract_cell, parse_protocol


DATA_DIR = Path("/work3/claho/battery_datasets/sandia_snl")
OUT_DIR = Path(
    "/work3/s214728/battery-predictions/processed_data/m1a"
)
QUERY26_FILE = DATA_DIR / "query26_summary_all_cells.csv"

SELECTED_FILES = None
# Example:
# SELECTED_FILES = [
#     "SNL_18650_LFP_15C_0-100_0.5_2C_a.csv"
# ]


def main():
    root = DATA_DIR.expanduser()
    out = OUT_DIR.expanduser()

    if not root.is_dir():
        raise FileNotFoundError(
            f"M1A raw-data directory not found: {root}"
        )

    if not QUERY26_FILE.exists():
        raise FileNotFoundError(
            f"query26 summary not found: {QUERY26_FILE}"
        )

    all_files = sorted(
        root.glob("SNL_18650_LFP_*.csv")
    )

    if SELECTED_FILES is not None:
        wanted = set(SELECTED_FILES)
        all_files = [
            path
            for path in all_files
            if path.name in wanted
        ]
        missing = wanted - {
            path.name for path in all_files
        }
        if missing:
            raise FileNotFoundError(
                f"Requested M1A files not found: {sorted(missing)}"
            )

    if not all_files:
        raise RuntimeError(
            f"No SNL_18650_LFP_*.csv files found in {root}"
        )

    # The M1A observation protocol used here is the full 0-100% SOC window.
    # Other SOC windows (20-80, 40-60, etc.) are different protocols and are
    # discarded rather than mixed into the EFC0/EFC50 representation.
    files = []
    discarded_protocol_files = []
    for path in all_files:
        protocol = parse_protocol(path)
        if (
            np.isclose(protocol["soc_lower_pct"], 0.0)
            and np.isclose(protocol["soc_upper_pct"], 100.0)
        ):
            files.append(path)
        else:
            discarded_protocol_files.append(path)

    if not files:
        raise RuntimeError(
            "No M1A files with the required 0-100 SOC window were found. "
            f"Scanned {len(all_files)} files."
        )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_curves = []
    all_metadata = []
    all_audits = []
    records = []

    for path in files:
        print(
            f"Processing {path.name}"
        )

        try:
            curves, metadata, audit = extract_cell(
                path,
                QUERY26_FILE,
            )

            all_curves.append(curves)

            all_metadata.append(
                pd.DataFrame([metadata])
            )

            audit = audit.copy()
            audit["cell_id"] = metadata["cell_id"]
            audit["source_file"] = path.name
            all_audits.append(audit)

            records.append(
                {
                    "cell_id": metadata["cell_id"],
                    "source_file": path.name,
                    "status": "OK",
                    "reason": "",
                    "efc0_cycle": metadata["efc0_cycle_index"],
                    "efc50_lower_cycle": metadata[
                        "efc50_lower_cycle_index"
                    ],
                    "efc50_upper_cycle": metadata[
                        "efc50_upper_cycle_index"
                    ],
                    "efc50_lower": metadata["efc50_lower"],
                    "efc50_upper": metadata["efc50_upper"],
                    "cycle_life_efc": metadata[
                        "cycle_life_efc"
                    ],
                    "cycle_life_censored": metadata[
                        "cycle_life_censored"
                    ],
                }
            )

            print(
                f"  OK: EFC50 bracket "
                f"{metadata['efc50_lower']:.3f}.."
                f"{metadata['efc50_upper']:.3f}, "
                f"cycles "
                f"{metadata['efc50_lower_cycle_index']}.."
                f"{metadata['efc50_upper_cycle_index']}, "
                f"lifetime="
                f"{metadata['cycle_life_efc']:.1f}"
                f"{'+' if metadata['cycle_life_censored'] else ''}"
                " EFC"
            )

        except Exception as error:
            print(
                f"  SKIP: {type(error).__name__}: {error}"
            )
            records.append(
                {
                    "cell_id": "",
                    "source_file": path.name,
                    "status": "SKIPPED",
                    "reason": (
                        f"{type(error).__name__}: {error}"
                    ),
                    "efc0_cycle": None,
                    "efc50_lower_cycle": None,
                    "efc50_upper_cycle": None,
                    "efc50_lower": None,
                    "efc50_upper": None,
                    "cycle_life_efc": None,
                    "cycle_life_censored": None,
                }
            )

    pd.DataFrame(records).to_csv(
        out / "m1a_processing_log.csv",
        index=False,
    )

    if not all_curves:
        raise RuntimeError(
            "No M1A cells were processed successfully."
        )

    pd.concat(
        all_curves,
        ignore_index=True,
    ).to_parquet(
        out / "m1a_all_curves.parquet",
        index=False,
    )

    pd.concat(
        all_metadata,
        ignore_index=True,
    ).to_parquet(
        out / "m1a_all_metadata.parquet",
        index=False,
    )

    pd.concat(
        all_audits,
        ignore_index=True,
    ).to_parquet(
        out / "m1a_cycle_audit.parquet",
        index=False,
    )

    print("\n========== SUMMARY ==========")
    print(
        f"Input CSV files (0-100 SOC): "
        f"{len(files)}"
    )
    print(
        f"Discarded non-0-100 files: "
        f"{len(discarded_protocol_files)}"
    )
    print(
        f"Processed cells: "
        f"{len(all_metadata)}"
    )
    print(
        "Skipped cells:   "
        f"{sum(r['status'] == 'SKIPPED' for r in records)}"
    )
    print(
        "Extracted curves:"
        f" {pd.concat(all_curves).groupby(['cell_id','curve_type']).ngroups}"
    )
    print(
        f"Output: {out}"
    )


if __name__ == "__main__":
    main()
