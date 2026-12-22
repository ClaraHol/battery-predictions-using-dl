"""
Verify processed HG2 data using the revised definitions:
- EFC from direct raw-timeseries current integration.
- SOH from same-protocol normal ageing discharge capacity.
"""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(
    "/work3/s214728/battery-predictions/processed_data/hg2"
)

EXPECTED_CURVE_TYPES = {
    "efc0",
    "efc50_lower",
    "efc50_upper",
}

Q_NOM_AH = 3.0
TARGET_EFC = 50.0


def main():
    curves = pd.read_parquet(
        DATA_DIR / "hg2_all_curves.parquet"
    )
    metadata = pd.read_parquet(
        DATA_DIR / "hg2_all_metadata.parquet"
    )
    audit = pd.read_parquet(
        DATA_DIR / "hg2_cycle_audit.parquet"
    )

    problems = []

    if metadata["cell_id"].duplicated().any():
        problems.append("Duplicate cell IDs in metadata")

    if set(curves["cell_id"]) != set(metadata["cell_id"]):
        problems.append(
            "Cell IDs differ between curves and metadata"
        )

    for _, meta in metadata.iterrows():
        cell_id = meta["cell_id"]
        group = curves.loc[curves["cell_id"].eq(cell_id)]
        cell_audit = audit.loc[
            audit["cell_id"].eq(cell_id)
        ].sort_values("cycle_index")

        observed = set(group["curve_type"].unique())
        if observed != EXPECTED_CURVE_TYPES:
            problems.append(
                f"{cell_id}: curve types={sorted(observed)}"
            )
            continue

        if meta["direction"] != "charge":
            problems.append(
                f"{cell_id}: direction is not charge"
            )

        if not np.isclose(meta["q_nom_Ah"], Q_NOM_AH):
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
            meta["weight_lower"] + meta["weight_upper"],
            1.0,
        ):
            problems.append(
                f"{cell_id}: EFC weights do not sum to 1"
            )

        if "absolute raw timeseries current" not in str(
            meta.get("efc_definition", "")
        ):
            problems.append(
                f"{cell_id}: metadata does not record revised EFC definition"
            )

        if cell_audit.empty:
            problems.append(
                f"{cell_id}: missing cycle audit"
            )
            continue

        efc = cell_audit["efc_end"].to_numpy(dtype=float)
        if np.any(~np.isfinite(efc)):
            problems.append(
                f"{cell_id}: nonfinite audit EFC"
            )
        elif np.any(np.diff(efc) < 0):
            problems.append(
                f"{cell_id}: audit EFC is not monotonic"
            )

        baseline_cycle = int(
            meta["soh_baseline_cycle_index"]
        )
        baseline = cell_audit.loc[
            cell_audit["cycle_index"].eq(baseline_cycle)
        ]

        if len(baseline) != 1:
            problems.append(
                f"{cell_id}: SOH baseline cycle not uniquely present"
            )
        else:
            baseline = baseline.iloc[0]
            if not bool(baseline["is_normal_ageing_cycle"]):
                problems.append(
                    f"{cell_id}: SOH baseline is not a normal ageing cycle"
                )
            if not np.isclose(
                baseline["soh"],
                1.0,
                atol=1e-8,
            ):
                problems.append(
                    f"{cell_id}: baseline SOH is not 1"
                )

        normal = cell_audit.loc[
            cell_audit["is_normal_ageing_cycle"]
        ]
        expected_discharge_A = -float(
            meta["soh_discharge_current_A"]
        )
        tolerance = max(
            0.05,
            0.05 * abs(expected_discharge_A),
        )

        if normal.empty:
            problems.append(
                f"{cell_id}: no normal ageing cycles"
            )
        elif np.any(
            np.abs(
                normal["min_current_A"].to_numpy(dtype=float)
                - expected_discharge_A
            )
            > tolerance
        ):
            problems.append(
                f"{cell_id}: normal ageing cycles contain mismatched "
                "discharge currents"
            )

        expected_charge_A = (
            Q_NOM_AH * float(meta["charge_c_rate"])
        )

        for curve_type, frame in group.groupby("curve_type"):
            frame = frame.sort_values("time_s")

            if len(frame) < 20:
                problems.append(
                    f"{cell_id}/{curve_type}: too few points"
                )

            if np.any(np.diff(frame["time_s"]) <= 0):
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
                expected_charge_A,
            ):
                problems.append(
                    f"{cell_id}/{curve_type}: unexpected charge current"
                )

            if (
                frame["voltage_V"].iloc[-1]
                <= frame["voltage_V"].iloc[0]
            ):
                problems.append(
                    f"{cell_id}/{curve_type}: voltage does not increase"
                )

        print(
            f"{cell_id}: "
            f"EFC50={meta['efc50_lower']:.3f}.."
            f"{meta['efc50_upper']:.3f}, "
            f"SOH baseline cycle={baseline_cycle}, "
            f"lifetime={meta['cycle_life_efc']:.2f}"
            f"{'+' if meta['cycle_life_censored'] else ''} EFC"
        )

    print("\n========== SUMMARY ==========")
    print(f"Cells: {metadata['cell_id'].nunique()}")
    print(
        "Curves: "
        f"{curves.groupby(['cell_id','curve_type']).ngroups}"
    )
    print(f"Problems: {len(problems)}")

    if problems:
        for problem in problems:
            print("  ", problem)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
