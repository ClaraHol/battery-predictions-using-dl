"""
Check end times of the processed VTC6 RPT curves.

Run this script from:
    project/src/data/data_processing2/

It reads the already processed VTC6 curves and reports the final time
(end time / duration) for every cell and curve type.

The VTC6 simulation/inference setup uses Q_rated=3 Ah and |I|=0.6 A,
so the expected 1-DOD characteristic time is:

    t_typ = 3600 * 3 / 0.6 = 18000 s

The script does not modify any data.
"""

from pathlib import Path

import pandas as pd


# Processed VTC6 data location used by the extraction pipeline.
DATA_DIR = Path("/work3/s214728/battery-predictions/processed_data/vtc6")
CURVES_FILE = DATA_DIR / "vtc6_all_curves.parquet"

Q_RATED_AH = 3.0
CURRENT_A = 0.6
T_TYP_S = 3600.0 * Q_RATED_AH / abs(CURRENT_A)


def main():
    if not CURVES_FILE.exists():
        raise FileNotFoundError(
            f"Processed VTC6 curves not found:\n{CURVES_FILE}"
        )

    curves = pd.read_parquet(CURVES_FILE)

    required = {"cell_id", "curve_type", "time_s"}
    missing = required - set(curves.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    print("VTC6 processed-curve end-time audit")
    print(f"Curves file:       {CURVES_FILE}")
    print(f"Cells:             {curves['cell_id'].nunique()}")
    print(f"Expected t_typ:    {T_TYP_S:.1f} s ({T_TYP_S / 3600:.2f} h)")
    print()

    rows = []

    for (cell_id, curve_type), frame in curves.groupby(
        ["cell_id", "curve_type"], sort=True
    ):
        time_s = pd.to_numeric(frame["time_s"], errors="coerce").dropna()

        if time_s.empty:
            end_time_s = float("nan")
            duration_h = float("nan")
            ratio = float("nan")
        else:
            end_time_s = float(time_s.max())
            duration_h = end_time_s / 3600.0
            ratio = end_time_s / T_TYP_S

        rows.append(
            {
                "cell_id": cell_id,
                "curve_type": curve_type,
                "n_points": len(frame),
                "end_time_s": end_time_s,
                "end_time_h": duration_h,
                "end_time_over_t_typ": ratio,
            }
        )

    result = pd.DataFrame(rows)

    print("=== End time by cell and curve ===")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print()
    print("=== Summary by curve type ===")
    summary = (
        result.groupby("curve_type")["end_time_s"]
        .agg(["count", "min", "median", "max", "mean"])
        .reset_index()
    )
    summary["median_over_t_typ"] = summary["median"] / T_TYP_S
    summary["max_over_t_typ"] = summary["max"] / T_TYP_S
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print()
    print("=== Cells with end time > 1.2 * t_typ ===")
    long_curves = result[result["end_time_s"] > 1.2 * T_TYP_S]
    if long_curves.empty:
        print("None")
    else:
        print(
            long_curves.to_string(
                index=False,
                float_format=lambda x: f"{x:.3f}",
            )
        )


if __name__ == "__main__":
    main()
