"""
Verify processed Farasis pouch-cell RPT extraction.

This is intentionally conservative: it checks structure, EFC50 bracketing,
curve integrity, capacity agreement, and lifetime reconstruction. It does not
silently repair questionable cells.
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROCESSED_ROOT = Path(
    "/work3/s214728/battery-predictions/processed_data/pouch_cells"
)

CELL_TYPES = [
    "PA-b1",
    "PA-b2",
    "PA-b3",
    "PB-b1",
    "PB-b2",
    "PC-b1",
    "PC-b2",
    "PD",
]

EXPECTED_CURVE_TYPES = {
    "efc0",
    "efc50_lower",
    "efc50_upper",
}


def recompute_lifetime(summary, threshold=0.90):
    summary = summary.sort_values("rpt_efc")
    soh = summary["soh"].to_numpy(dtype=float)
    efc = summary["rpt_efc"].to_numpy(dtype=float)

    crossing = np.flatnonzero(soh <= threshold)

    if len(crossing) == 0:
        return float(efc[-1]), True

    upper = int(crossing[0])

    if upper == 0:
        return float(efc[0]), False

    s0, s1 = soh[upper - 1], soh[upper]
    e0, e1 = efc[upper - 1], efc[upper]

    if np.isclose(s0, s1):
        return float(e1), False

    weight = (threshold - s0) / (s1 - s0)
    return float(e0 + weight * (e1 - e0)), False


def verify_cell(cell_type, cell_dir):
    curves = pd.read_parquet(
        cell_dir / f"{cell_type}_all_curves.parquet"
    )
    metadata = pd.read_parquet(
        cell_dir / f"{cell_type}_all_metadata.parquet"
    )
    rpts = pd.read_parquet(
        cell_dir / f"{cell_type}_rpt_summary.parquet"
    )

    problems = []
    warnings = []

    if metadata["cell_id"].duplicated().any():
        problems.append("Duplicate cell IDs in metadata")

    if set(curves["cell_id"]) != set(metadata["cell_id"]):
        problems.append("Cell IDs differ between curves and metadata")

    if set(rpts["cell_id"]) != set(metadata["cell_id"]):
        problems.append("Cell IDs differ between RPT summary and metadata")

    if (metadata["chemistry"] != cell_type).any():
        problems.append("Incorrect chemistry label")

    for row in metadata.itertuples(index=False):
        cell_id = row.cell_id
        cell_rpts = rpts.loc[
            rpts["cell_id"].eq(cell_id)
        ].sort_values("rpt_efc")

        if cell_rpts.empty:
            problems.append(
                f"{cell_id}: no RPT summary rows"
            )
            continue

        if not np.isclose(
            cell_rpts.iloc[0]["rpt_efc"],
            0.0,
            atol=1e-8,
        ):
            problems.append(
                f"{cell_id}: EFC0 is not zero"
            )

        if not (
            cell_rpts["rpt_efc"].lt(50.0).any()
            and cell_rpts["rpt_efc"].gt(50.0).any()
        ):
            problems.append(
                f"{cell_id}: EFC50 not bracketed"
            )
        else:
            lower = cell_rpts.loc[
                cell_rpts["rpt_efc"] < 50
            ].iloc[-1]
            upper = cell_rpts.loc[
                cell_rpts["rpt_efc"] > 50
            ].iloc[0]

            expected_upper = (
                50.0 - lower["rpt_efc"]
            ) / (
                upper["rpt_efc"]
                - lower["rpt_efc"]
            )

            if not np.isclose(
                row.weight_upper,
                expected_upper,
                atol=1e-8,
            ):
                problems.append(
                    f"{cell_id}: EFC50 weight mismatch"
                )

            if not np.isclose(
                row.weight_lower + row.weight_upper,
                1.0,
                atol=1e-8,
            ):
                problems.append(
                    f"{cell_id}: weights do not sum to one"
                )

        if (cell_rpts["soh"] <= 0).any():
            problems.append(
                f"{cell_id}: invalid SOH"
            )

        initial_capacity = float(
            cell_rpts.iloc[0]["capacity_Ah"]
        )
        expected_soh = (
            cell_rpts["capacity_Ah"].to_numpy()
            / initial_capacity
        )

        if not np.allclose(
            cell_rpts["soh"].to_numpy(),
            expected_soh,
            rtol=1e-8,
            atol=1e-10,
        ):
            problems.append(
                f"{cell_id}: SOH mismatch"
            )

        life, censored = recompute_lifetime(
            cell_rpts
        )

        if bool(row.cycle_life_censored) != censored:
            problems.append(
                f"{cell_id}: lifetime censoring mismatch"
            )

        if not np.isclose(
            row.cycle_life_efc,
            life,
            rtol=1e-8,
            atol=1e-5,
        ):
            problems.append(
                f"{cell_id}: stored lifetime differs "
                f"from recomputed lifetime"
            )

        if censored:
            warnings.append(
                f"{cell_id}: 90% SOH not reached; "
                f"lifetime is a lower bound"
            )

        cell_curves = curves.loc[
            curves["cell_id"].eq(cell_id)
        ]

        observed = set(
            cell_curves["curve_type"].unique()
        )

        if observed != EXPECTED_CURVE_TYPES:
            problems.append(
                f"{cell_id}: expected 3 curve types, "
                f"got {sorted(observed)}"
            )
            continue

        for curve_type, curve in cell_curves.groupby(
            "curve_type",
            sort=False,
        ):
            curve = curve.sort_values("time_s")

            t = curve["time_s"].to_numpy(
                dtype=float
            )
            v = curve["voltage_V"].to_numpy(
                dtype=float
            )
            i = curve["current_A"].to_numpy(
                dtype=float
            )

            if len(t) < 20:
                problems.append(
                    f"{cell_id} {curve_type}: too few samples"
                )

            if not (
                np.isfinite(t).all()
                and np.isfinite(v).all()
                and np.isfinite(i).all()
            ):
                problems.append(
                    f"{cell_id} {curve_type}: non-finite values"
                )

            if abs(t[0]) > 1e-8:
                problems.append(
                    f"{cell_id} {curve_type}: time does not start at zero"
                )

            if np.any(np.diff(t) <= 0):
                problems.append(
                    f"{cell_id} {curve_type}: non-increasing time"
                )

            if (i < 0).any():
                problems.append(
                    f"{cell_id} {curve_type}: negative processed current"
                )

            capacity = np.trapezoid(i, t) / 3600.0

            rpt_idx = int(curve["rpt_number"].iloc[0])
            rpt_row = cell_rpts.loc[
                cell_rpts["rpt_index"].eq(rpt_idx)
            ]

            if len(rpt_row) == 1:
                expected = float(
                    rpt_row.iloc[0]["capacity_Ah"]
                )
                rel_error = abs(
                    capacity - expected
                ) / max(expected, 1e-12)

                if rel_error > 0.05:
                    warnings.append(
                        f"{cell_id} {curve_type}: "
                        f"curve capacity {capacity:.3f} Ah differs "
                        f"from XLSX capacity {expected:.3f} Ah "
                        f"by {100*rel_error:.1f}%"
                    )

    return problems, warnings


def main():
    all_problems = []
    all_warnings = []

    for cell_type in CELL_TYPES:
        cell_dir = PROCESSED_ROOT / cell_type

        print("=" * 70)
        print(cell_type)

        if not cell_dir.exists():
            all_problems.append(
                f"{cell_type}: processed directory missing"
            )
            continue

        try:
            problems, warnings = verify_cell(
                cell_type,
                cell_dir,
            )
        except Exception as exc:
            all_problems.append(
                f"{cell_type}: verifier failed: "
                f"{type(exc).__name__}: {exc}"
            )
            continue

        print(
            f"  problems={len(problems)}, "
            f"warnings={len(warnings)}"
        )

        for item in problems:
            print(f"  PROBLEM: {item}")
        for item in warnings:
            print(f"  WARNING: {item}")

        all_problems.extend(
            f"{cell_type}: {p}" for p in problems
        )
        all_warnings.extend(
            f"{cell_type}: {w}" for w in warnings
        )

    print("\n========== SUMMARY ==========")
    print(f"Problems: {len(all_problems)}")
    print(f"Warnings: {len(all_warnings)}")

    if all_problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
