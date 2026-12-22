
"""
Verify the extracted SNL M1A curves and metadata.
"""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(
    "/work3/s214728/battery-predictions/processed_data/m1a"
)

EXPECTED_CURVE_TYPES = {
    "efc0",
    "efc50_lower",
    "efc50_upper",
}

Q_NOM_AH = 1.1
TARGET_EFC = 50.0

QUERY26_FILE = "/work3/claho/battery_datasets/sandia_snl/query26_summary_all_cells.csv"

def main():
    with open(QUERY26_FILE, "r", encoding="utf-8") as query_file:
        print(query_file.readline().rstrip("\n"))
    
    print("test")
    curves = pd.read_parquet(
        DATA_DIR / "m1a_all_curves.parquet"
    )
    metadata = pd.read_parquet(
        DATA_DIR / "m1a_all_metadata.parquet"
    )

    problems = []

    if metadata["cell_id"].duplicated().any():
        problems.append(
            "Duplicate cell IDs in metadata"
        )

    if set(curves["cell_id"]) != set(
        metadata["cell_id"]
    ):
        problems.append(
            "Cell IDs differ between curves and metadata"
        )

    for cell_id, group in curves.groupby(
        "cell_id"
    ):
        observed = set(
            group["curve_type"].unique()
        )

        if observed != EXPECTED_CURVE_TYPES:
            problems.append(
                f"{cell_id}: curve types={sorted(observed)}"
            )
            continue

        meta = metadata.loc[
            metadata["cell_id"].eq(cell_id)
        ].iloc[0]

        if meta["direction"] != "charge":
            problems.append(
                f"{cell_id}: direction is not charge"
            )

        if not np.isclose(
            meta["q_nom_Ah"],
            Q_NOM_AH,
        ):
            problems.append(
                f"{cell_id}: unexpected q_nom"
            )

        if not (
            meta["efc50_lower"]
            < TARGET_EFC
            <= meta["efc50_upper"]
        ):
            problems.append(
                f"{cell_id}: EFC50 not bracketed"
            )

        if not np.isclose(
            meta["weight_lower"]
            + meta["weight_upper"],
            1.0,
        ):
            problems.append(
                f"{cell_id}: EFC weights do not sum to 1"
            )

        for curve_type, frame in group.groupby(
            "curve_type"
        ):
            frame = frame.sort_values(
                "time_s"
            )

            if len(frame) < 20:
                problems.append(
                    f"{cell_id}/{curve_type}: too few points"
                )

            if not np.isfinite(
                frame["time_s"]
            ).all():
                problems.append(
                    f"{cell_id}/{curve_type}: nonfinite time"
                )

            if not np.isfinite(
                frame["voltage_V"]
            ).all():
                problems.append(
                    f"{cell_id}/{curve_type}: nonfinite voltage"
                )

            if np.any(
                np.diff(
                    frame["time_s"]
                ) <= 0
            ):
                problems.append(
                    f"{cell_id}/{curve_type}: non-increasing time"
                )

            if not np.isclose(
                frame["time_s"].iloc[0],
                0.0,
            ):
                problems.append(
                    f"{cell_id}/{curve_type}: time does not start at zero"
                )

            if not np.allclose(
                frame["current_A"],
                Q_NOM_AH * 0.5,
            ):
                problems.append(
                    f"{cell_id}/{curve_type}: unexpected charge current"
                )

            if frame["voltage_V"].iloc[-1] <= frame["voltage_V"].iloc[0]:
                problems.append(
                    f"{cell_id}/{curve_type}: voltage does not increase"
                )

            print(
                f"{cell_id:45s} "
                f"{curve_type:15s} "
                f"N={len(frame):4d} "
                f"T={frame['time_s'].iloc[-1]/3600:.3f} h "
                f"V={frame['voltage_V'].iloc[0]:.3f}"
                f"->{frame['voltage_V'].iloc[-1]:.3f}"
            )

    print("\n========== SUMMARY ==========")
    print(
        f"Cells: {metadata['cell_id'].nunique()}"
    )
    print(
        f"Curves: "
        f"{curves.groupby(['cell_id','curve_type']).ngroups}"
    )
    print(
        f"Problems: {len(problems)}"
    )

    if problems:
        for problem in problems:
            print("  ", problem)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
