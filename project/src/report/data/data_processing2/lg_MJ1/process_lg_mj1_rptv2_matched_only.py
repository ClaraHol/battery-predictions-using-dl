"""
Batch LG-MJ1 lifetime/RPT extraction using extract_curve_lg_mj1_rptv2.py.

Run from the lg_MJ1 directory or project root after adjusting DATA_DIR and
OUT_DIR if necessary.
"""

from pathlib import Path

import pandas as pd
import numpy as np

from extract_curve_lg_mj1 import parse_protocol
from extract_curve_lg_mj1_rptv2 import extract_curve_lg_mj1_rptv2


DATA_DIR = Path("/work3/claho/battery_datasets/lg_mj1")
OUT_DIR = Path("./lifetime_audit_rptv2")
# Only the two unambiguous condition matches to the original .npy are
# processed in this lifetime audit.
SELECTED_FILES = [
    "Cycl_T45_SOC10-90_Dch0.5C_Ch0.5C_Vito_Cell63_AllData.csv",
    "Cycl_T45_SOC10-90_Dch1.5C_Ch1.0C_Vito_Cell66_AllData.csv",
]

NPY_FEATURE_PATH = Path(
    "/work3/claho/battery_datasets/pouch_cells/raw_feature_data/data_mj1_efc0.npy"
)

# Exact condition matches established by the condition audit.
# These are deliberately hard-coded for this controlled audit.
NPY_ROW_BY_CELL = {
    63: 11,
    66: 5,
}


def main():
    root = DATA_DIR.expanduser()
    out = OUT_DIR.expanduser()

    if not root.is_dir():
        raise FileNotFoundError(f"Raw LG-MJ1 directory not found: {root}")

    files = sorted(root.glob("*.csv"))
    if SELECTED_FILES is not None:
        wanted = set(SELECTED_FILES)
        files = [p for p in files if p.name in wanted]
        missing = wanted - {p.name for p in files}
        if missing:
            raise FileNotFoundError(f"Missing requested files: {sorted(missing)}")

    records = []
    all_metadata = []
    all_rpts = []
    all_candidates = []
    all_curves = []

    npy = np.load(NPY_FEATURE_PATH)
    if npy.ndim != 2 or npy.shape[1] < 75:
        raise ValueError(
            f"Unexpected MJ1 .npy shape {npy.shape}; expected at least 75 columns."
        )

    for path in files:
        try:
            protocol = parse_protocol(path)
            cell_id = f"vito_mj1_cell{protocol['cell_number']:02d}"

            print(f"\nProcessing {path.name}")

            curves, metadata, summary, candidates = extract_curve_lg_mj1_rptv2(path)

            curves["cell_id"] = cell_id
            curves["chemistry"] = "MJ1"

            metadata = dict(metadata)
            metadata.update(
                {
                    "cell_id": cell_id,
                    "chemistry": "MJ1",
                }
            )

            cell_number = int(protocol["cell_number"])
            if cell_number in NPY_ROW_BY_CELL:
                npy_row = NPY_ROW_BY_CELL[cell_number]
                npy_life = float(npy[npy_row, 74])
                metadata["npy_row"] = npy_row
                metadata["npy_lifetime_label"] = npy_life
                metadata["npy_minus_current_EFC"] = (
                    npy_life - metadata["cycle_life_efc"]
                )
                metadata["npy_minus_10_90_cycle_equivalent"] = (
                    npy_life
                    - metadata["documented_lifetime_ageing_cycle_equivalent"]
                )

            summary = summary.copy()
            summary["cell_id"] = cell_id
            summary["chemistry"] = "MJ1"
            summary["source_file"] = path.name

            candidates = candidates.copy()
            candidates["cell_id"] = cell_id
            candidates["chemistry"] = "MJ1"
            candidates["source_file"] = path.name

            all_curves.append(curves)
            all_metadata.append(metadata)
            all_rpts.append(summary)
            all_candidates.append(candidates)

            life = (
                f">={metadata['cycle_life_efc']:.2f} EFC (censored)"
                if metadata["cycle_life_censored"]
                else f"{metadata['cycle_life_efc']:.2f} EFC"
            )

            print(
                f"  candidates={metadata['n_1c_candidates']}, "
                f"checkups={metadata['n_rpts']}, "
                f"single-candidate checkups={metadata['n_rpts_single_candidate']}, "
                f"life={life}, "
                f"initial Q={metadata['initial_capacity_Ah']:.3f} Ah"
            )
            print(
                "  lifetime variants: "
                f"first-cycle baseline={metadata['first_cycle_first_checkup_lifetime_efc']:.2f} EFC, "
                f"max-first-2={metadata['max_first_2_checkups_lifetime_efc']:.2f} EFC, "
                f"max-first-3={metadata['max_first_3_checkups_lifetime_efc']:.2f} EFC, "
                f"max-first-4={metadata['max_first_4_checkups_lifetime_efc']:.2f} EFC, "
                f"nominal-3.5Ah={metadata['nominal_3p5Ah_lifetime_efc']:.2f} EFC"
            )
            print(
                "  unit/origin diagnostics: "
                f"file-origin={metadata['documented_lifetime_file_origin_EFC']:.2f} EFC, "
                f"10-90 cycle-equivalent={metadata['documented_lifetime_ageing_cycle_equivalent']:.2f}"
            )
            if "npy_lifetime_label" in metadata:
                print(
                    "  original .npy comparison: "
                    f"row={metadata['npy_row']}, "
                    f"label={metadata['npy_lifetime_label']:.2f}, "
                    f"label-current-EFC={metadata['npy_minus_current_EFC']:.2f}, "
                    f"label-cycle-equivalent="
                    f"{metadata['npy_minus_10_90_cycle_equivalent']:.2f}"
                )

            records.append(
                {
                    "cell_id": cell_id,
                    "source_file": path.name,
                    "status": "OK",
                    "n_1c_candidates": metadata["n_1c_candidates"],
                    "n_rpts": metadata["n_rpts"],
                    "n_rpts_single_candidate": metadata[
                        "n_rpts_single_candidate"
                    ],
                    "cycle_life_efc": metadata["cycle_life_efc"],
                    "cycle_life_censored": metadata["cycle_life_censored"],
                    "initial_capacity_Ah": metadata["initial_capacity_Ah"],
                }
            )

        except Exception as exc:
            try:
                protocol = parse_protocol(path)
                cell_id = f"vito_mj1_cell{protocol['cell_number']:02d}"
            except Exception:
                cell_id = path.stem

            print(f"  SKIP: {exc}")

            records.append(
                {
                    "cell_id": cell_id,
                    "source_file": path.name,
                    "status": "SKIPPED",
                    "reason": str(exc),
                    "n_1c_candidates": 0,
                    "n_rpts": 0,
                    "n_rpts_single_candidate": 0,
                    "cycle_life_efc": None,
                    "cycle_life_censored": None,
                    "initial_capacity_Ah": None,
                }
            )

    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(records).to_csv(
        out / "processing_log.csv", index=False
    )

    if all_metadata:
        metadata_df = pd.DataFrame(all_metadata)
        metadata_df.to_parquet(out / "metadata.parquet", index=False)
        metadata_df.to_csv(out / "metadata.csv", index=False)

        variant_cols = [
            "cell_id",
            "npy_row",
            "npy_lifetime_label",
            "cycle_life_efc",
            "documented_lifetime_first_checkup_origin_EFC",
            "documented_lifetime_file_origin_EFC",
            "documented_lifetime_ageing_cycle_equivalent",
            "first_cycle_first_checkup_lifetime_efc",
            "max_first_2_checkups_lifetime_efc",
            "max_first_3_checkups_lifetime_efc",
            "max_first_4_checkups_lifetime_efc",
            "nominal_3p5Ah_lifetime_efc",
            "npy_minus_current_EFC",
            "npy_minus_10_90_cycle_equivalent",
        ]
        present = [c for c in variant_cols if c in metadata_df.columns]
        metadata_df[present].to_csv(
            out / "lifetime_variants.csv", index=False
        )

    if all_rpts:
        pd.concat(all_rpts, ignore_index=True).to_parquet(
            out / "rpt_summary.parquet", index=False
        )
        pd.concat(all_rpts, ignore_index=True).to_csv(
            out / "rpt_summary.csv", index=False
        )

    if all_candidates:
        pd.concat(all_candidates, ignore_index=True).to_parquet(
            out / "rpt_candidates.parquet", index=False
        )
        pd.concat(all_candidates, ignore_index=True).to_csv(
            out / "rpt_candidates.csv", index=False
        )

    if all_curves:
        pd.concat(all_curves, ignore_index=True).to_parquet(
            out / "selected_curves.parquet", index=False
        )

    print("\n========== RPT V2 SUMMARY ==========")
    print("Audit scope: cells 63 and 66 only")
    print(f"Input raw files:       {len(files)}")
    print(f"Processed:             {sum(r['status'] == 'OK' for r in records)}")
    print(f"Skipped:               {sum(r['status'] == 'SKIPPED' for r in records)}")
    if all_metadata:
        meta = pd.DataFrame(all_metadata)
        print(f"Median candidates:     {meta['n_1c_candidates'].median():.1f}")
        print(f"Median checkups:       {meta['n_rpts'].median():.1f}")
        print(
            "Censored lifetimes:    "
            f"{int(meta['cycle_life_censored'].sum())}/{len(meta)}"
        )
    print(f"Output:                {out.resolve()}")


if __name__ == "__main__":
    main()
