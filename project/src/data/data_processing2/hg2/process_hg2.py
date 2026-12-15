"""
Batch-process the SNL 18650 NMC dataset used for HG2.

Raw input directory:
    /work3/claho/SNL_NMC

Expected pairs:
    *_cycle_data.csv
    *_timeseries.csv

Only 0-100% SOC protocols are retained.

Output:
    /work3/s214728/battery-predictions/processed_data/hg2/
        hg2_all_curves.parquet
        hg2_all_metadata.parquet
        hg2_cycle_audit.parquet
        hg2_processing_log.csv
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from extract_hg2 import (
    cell_key_from_path,
    extract_cell,
    parse_protocol,
)


DATA_DIR = Path("/work3/claho/SNL NMC")

OUT_DIR = Path(
    os.environ.get(
        "HG2_OUTPUT_ROOT",
        "/work3/s214728/battery-predictions/processed_data/hg2",
    )
)


def discover_pairs(root: Path):
    cycle_files = sorted(
        root.glob("SNL_18650_NMC_*_cycle_data.csv")
    )
    timeseries_files = sorted(
        root.glob("SNL_18650_NMC_*_timeseries.csv")
    )

    cycles = {
        cell_key_from_path(p): p
        for p in cycle_files
    }
    timeseries = {
        cell_key_from_path(p): p
        for p in timeseries_files
    }

    only_cycle = sorted(set(cycles) - set(timeseries))
    only_ts = sorted(set(timeseries) - set(cycles))
    if only_cycle or only_ts:
        raise RuntimeError(
            "Unpaired HG2 files. "
            f"cycle-only={only_cycle}; timeseries-only={only_ts}"
        )

    return [
        (key, cycles[key], timeseries[key])
        for key in sorted(cycles)
    ]


def main():
    root = DATA_DIR.expanduser()
    out = OUT_DIR.expanduser()

    if not root.is_dir():
        raise FileNotFoundError(
            f"HG2 raw-data directory not found: {root}"
        )

    all_pairs = discover_pairs(root)
    if not all_pairs:
        raise RuntimeError(
            f"No HG2/NMC file pairs found in {root}"
        )

    selected = []
    discarded = []

    for key, cycle_path, ts_path in all_pairs:
        protocol = parse_protocol(cycle_path)
        if (
            np.isclose(protocol["soc_lower_pct"], 0.0)
            and np.isclose(protocol["soc_upper_pct"], 100.0)
            and np.isclose(protocol["charge_c_rate"], 0.5)
        ):
            selected.append((key, cycle_path, ts_path))
        else:
            discarded.append((key, cycle_path, ts_path))

    if not selected:
        raise RuntimeError(
            "No 0-100 SOC, 0.5C-charge HG2/NMC protocols found"
        )

    out.mkdir(parents=True, exist_ok=True)

    all_curves = []
    all_metadata = []
    all_audits = []
    records = []

    print("=" * 80)
    print("Processing SNL NMC / HG2")
    print("=" * 80)
    print(f"Raw root: {root}")
    print(f"Discovered pairs: {len(all_pairs)}")
    print(f"0-100 SOC, 0.5C-charge pairs: {len(selected)}")
    print(f"Discarded other SOC windows: {len(discarded)}")
    print()

    for key, cycle_path, ts_path in selected:
        print(f"  {key}")

        try:
            curves, metadata, audit = extract_cell(
                cycle_path,
                ts_path,
            )

            all_curves.append(curves)
            all_metadata.append(
                pd.DataFrame([metadata])
            )

            audit = audit.copy()
            audit["cell_id"] = metadata["cell_id"]
            audit["source_cycle_data"] = cycle_path.name
            audit["source_timeseries"] = ts_path.name
            all_audits.append(audit)

            records.append(
                {
                    "cell_id": metadata["cell_id"],
                    "source_cycle_data": cycle_path.name,
                    "source_timeseries": ts_path.name,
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
                    "cycle_life_efc": metadata["cycle_life_efc"],
                    "cycle_life_censored": metadata[
                        "cycle_life_censored"
                    ],
                }
            )

            print(
                f"    OK: EFC50 "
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
                f"    SKIP: {type(error).__name__}: {error}"
            )
            records.append(
                {
                    "cell_id": key,
                    "source_cycle_data": cycle_path.name,
                    "source_timeseries": ts_path.name,
                    "status": "SKIPPED",
                    "reason": f"{type(error).__name__}: {error}",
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
        out / "hg2_processing_log.csv",
        index=False,
    )

    if not all_curves:
        raise RuntimeError(
            "No HG2 cells were processed successfully."
        )

    curves = pd.concat(
        all_curves,
        ignore_index=True,
    )
    metadata = pd.concat(
        all_metadata,
        ignore_index=True,
    )
    audits = pd.concat(
        all_audits,
        ignore_index=True,
    )

    curves.to_parquet(
        out / "hg2_all_curves.parquet",
        index=False,
    )
    metadata.to_parquet(
        out / "hg2_all_metadata.parquet",
        index=False,
    )
    audits.to_parquet(
        out / "hg2_cycle_audit.parquet",
        index=False,
    )

    print("\n========== SUMMARY ==========")
    print(f"Input file pairs: {len(all_pairs)}")
    print(f"0-100 SOC, 0.5C-charge pairs: {len(selected)}")
    print(f"Discarded protocols: {len(discarded)}")
    print(f"Processed cells: {metadata['cell_id'].nunique()}")
    print(
        "Skipped cells: "
        f"{sum(r['status'] == 'SKIPPED' for r in records)}"
    )
    print(
        "Extracted curves: "
        f"{curves.groupby(['cell_id', 'curve_type']).ngroups}"
    )
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
