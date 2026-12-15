#!/usr/bin/env python3
"""
Expanded visual diagnostics for extracted experimental curves in M1A, PA, PD.

This is an expanded version of plot_problematic_chemistry_random_cells.py.

For each chemistry it samples 9 cells and saves:

1. <CHEM>_random_9_cells_overview.png
   Voltage vs elapsed time with all EFC curve types overlaid.

2. <CHEM>_random_9_cells_current.png
   Current vs elapsed time for the same curves, where current is available.
   This is intended to expose CC->CV tails, rest segments, or other non-CC data.

3. <CHEM>_random_9_cells_terminal_zoom.png
   Voltage zoom over the final 30% of each curve. This makes terminal/CV tails
   much easier to see than in the full-curve overview.

4. <CHEM>_random_9_cells_separate_curves.png
   One row per cell and one column per curve type (efc0, efc50_lower,
   efc50_upper). This prevents overlapping curves from hiding one another.

It also writes:

5. sampled_cells_manifest.csv
   Exact sampled cells and source files.

6. sampled_curve_diagnostics.csv
   Per-cell/per-curve diagnostics including:
      - duration
      - point count
      - start/end voltage
      - current statistics
      - terminal flat-voltage tail fraction
      - current-decay/rest tail fraction

7. sampled_efc50_overlap.csv
   Direct efc50_lower vs efc50_upper comparison for each sampled cell:
      - whether both curves exist
      - duration difference
      - RMS voltage difference after normalized-time interpolation
      - max absolute voltage difference
      - near-identical flag

The script DOES NOT trim or alter the extracted curves. It only diagnoses them.

Default processed-data root:
    /work3/s214728/battery-predictions/processed_data

Default output:
    project/models/simulation_experiments/capacity_stratified/analysis/
        visual_curve_inspection_expanded/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CHEMISTRIES = ["M1A", "PA", "PD"]

EXPERIMENTAL_DIRS_RELATIVE = {
    "M1A": ["m1a"],
    "PA": [
        "pouch_cells/PA-b1",
        "pouch_cells/PA-b2",
        "pouch_cells/PA-b3",
    ],
    "PD": ["pouch_cells/PD"],
}

TIME_COLUMN_CANDIDATES = [
    "time_s",
    "Time_s",
    "time",
    "Time [s]",
    "Test_Time (s)",
]

VOLTAGE_COLUMN_CANDIDATES = [
    "voltage_V",
    "Voltage_V",
    "voltage",
    "Voltage (V)",
    "Terminal voltage [V]",
]

CURRENT_COLUMN_CANDIDATES = [
    "current_A",
    "Current_A",
    "current",
    "Current (A)",
    "Current [A]",
]

CURVE_TYPE_ORDER = [
    "efc0",
    "efc50_lower",
    "efc50_upper",
]


def find_project_root() -> Path:
    here = Path(__file__).resolve()

    for parent in [here.parent, *here.parents]:
        if (parent / "src" / "simulation" / "parameters").is_dir():
            return parent

    raise RuntimeError(
        "Could not locate project root containing src/simulation/parameters"
    )


PROJECT_ROOT = find_project_root()

DEFAULT_PROCESSED_ROOT = Path(
    "/work3/s214728/battery-predictions/processed_data"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "simulation_experiments"
    / "capacity_stratified"
    / "analysis"
    / "visual_curve_inspection_expanded"
)


def parse_chemistries(text: str) -> list[str]:
    if text.lower() == "all":
        return CHEMISTRIES.copy()

    values = [x.strip() for x in text.split(",") if x.strip()]
    unknown = sorted(set(values) - set(CHEMISTRIES))

    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown chemistries: {unknown}"
        )

    return values


def first_existing_column(columns, candidates, required=True):
    for candidate in candidates:
        if candidate in columns:
            return candidate

    if required:
        raise KeyError(
            f"Could not find any of {candidates}; "
            f"available columns are {list(columns)}"
        )

    return None


def discover_files(
    chemistry: str,
    processed_root: Path,
) -> list[Path]:
    files = []

    for rel in EXPERIMENTAL_DIRS_RELATIVE[chemistry]:
        root = processed_root / rel

        if not root.is_dir():
            raise FileNotFoundError(
                f"{chemistry}: processed-data directory not found: {root}"
            )

        files.extend(
            sorted(root.rglob("*_all_curves.parquet"))
        )

    unique = []
    seen = set()

    for path in files:
        key = str(path.resolve())

        if key not in seen:
            seen.add(key)
            unique.append(path)

    if not unique:
        raise FileNotFoundError(
            f"{chemistry}: no *_all_curves.parquet files found"
        )

    return unique


def read_curve_files(
    chemistry: str,
    processed_root: Path,
) -> pd.DataFrame:
    frames = []

    for path in discover_files(chemistry, processed_root):
        df = pd.read_parquet(path)

        time_col = first_existing_column(
            df.columns,
            TIME_COLUMN_CANDIDATES,
        )
        voltage_col = first_existing_column(
            df.columns,
            VOLTAGE_COLUMN_CANDIDATES,
        )
        current_col = first_existing_column(
            df.columns,
            CURRENT_COLUMN_CANDIDATES,
            required=False,
        )

        if "cell_id" not in df.columns:
            raise KeyError(
                f"{chemistry}: no cell_id column in {path}"
            )

        out = pd.DataFrame(
            {
                "chemistry": chemistry,
                "cell_id": df["cell_id"].astype(str),
                "time_s": pd.to_numeric(
                    df[time_col],
                    errors="coerce",
                ),
                "voltage_V": pd.to_numeric(
                    df[voltage_col],
                    errors="coerce",
                ),
                "source_file": str(path),
            }
        )

        if "curve_type" in df.columns:
            out["curve_type"] = df["curve_type"].astype(str)
        else:
            out["curve_type"] = "unknown"

        if current_col is not None:
            out["current_A"] = pd.to_numeric(
                df[current_col],
                errors="coerce",
            )
        else:
            out["current_A"] = np.nan

        frames.append(out)

    combined = pd.concat(frames, ignore_index=True)

    combined = combined.loc[
        np.isfinite(combined["time_s"])
        & np.isfinite(combined["voltage_V"])
    ].copy()

    if combined.empty:
        raise RuntimeError(
            f"{chemistry}: no finite time/voltage observations found"
        )

    return combined


def curve_type_key(value: str):
    value = str(value)

    if value in CURVE_TYPE_ORDER:
        return (CURVE_TYPE_ORDER.index(value), value)

    return (len(CURVE_TYPE_ORDER), value)


def prepare_curve(curve: pd.DataFrame) -> pd.DataFrame:
    curve = curve.sort_values("time_s").copy()

    t0 = float(curve["time_s"].iloc[0])
    curve["elapsed_s"] = curve["time_s"] - t0
    curve["elapsed_h"] = curve["elapsed_s"] / 3600.0

    return curve


def source_label(cell_df: pd.DataFrame) -> str:
    sources = sorted(
        set(
            Path(x).parent.name
            for x in cell_df["source_file"].unique()
        )
    )

    return ",".join(sources)


def choose_cells(
    chemistry: str,
    df: pd.DataFrame,
    n_cells: int,
    rng: np.random.Generator,
    reuse_manifest: pd.DataFrame | None,
) -> list[str]:
    cells = np.asarray(
        sorted(df["cell_id"].unique()),
        dtype=object,
    )

    if reuse_manifest is not None:
        rows = reuse_manifest.loc[
            reuse_manifest["chemistry"].eq(chemistry)
        ]

        selected = rows.sort_values("panel")["cell_id"].astype(str).tolist()

        if len(selected) != n_cells:
            raise ValueError(
                f"{chemistry}: reuse manifest contains {len(selected)} cells; "
                f"expected {n_cells}"
            )

        missing = sorted(set(selected) - set(cells))

        if missing:
            raise ValueError(
                f"{chemistry}: cells from reuse manifest not present: {missing}"
            )

        return selected

    if len(cells) < n_cells:
        raise RuntimeError(
            f"{chemistry}: only {len(cells)} cells available; "
            f"{n_cells} requested"
        )

    return rng.choice(
        cells,
        size=n_cells,
        replace=False,
    ).tolist()


def plot_overview(
    chemistry: str,
    df: pd.DataFrame,
    selected_cells: list[str],
    output_path: Path,
):
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(15, 11),
        sharey=True,
    )
    axes = axes.ravel()

    curve_types = sorted(
        df["curve_type"].unique(),
        key=curve_type_key,
    )

    for ax, cell_id in zip(axes, selected_cells):
        cell = df.loc[df["cell_id"].eq(cell_id)]

        for curve_type in curve_types:
            subset = cell.loc[
                cell["curve_type"].eq(curve_type)
            ]

            for _, curve in subset.groupby(
                "source_file",
                sort=False,
            ):
                curve = prepare_curve(curve)

                ax.plot(
                    curve["elapsed_h"],
                    curve["voltage_V"],
                    linewidth=1.6,
                    label=curve_type,
                )

        ax.set_title(
            f"{cell_id}\n{source_label(cell)}",
            fontsize=10,
        )
        ax.set_xlabel("Elapsed time (h)")
        ax.set_ylabel("Voltage (V)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(
        (
            f"{chemistry}: overview of 9 sampled extracted cells\n"
            "All available EFC curves overlaid"
        ),
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_current(
    chemistry: str,
    df: pd.DataFrame,
    selected_cells: list[str],
    output_path: Path,
):
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(15, 11),
        sharey=False,
    )
    axes = axes.ravel()

    curve_types = sorted(
        df["curve_type"].unique(),
        key=curve_type_key,
    )

    for ax, cell_id in zip(axes, selected_cells):
        cell = df.loc[df["cell_id"].eq(cell_id)]
        plotted = 0

        for curve_type in curve_types:
            subset = cell.loc[
                cell["curve_type"].eq(curve_type)
            ]

            for _, curve in subset.groupby(
                "source_file",
                sort=False,
            ):
                curve = prepare_curve(curve)

                finite = np.isfinite(
                    curve["current_A"].to_numpy(dtype=float)
                )

                if not finite.any():
                    continue

                ax.plot(
                    curve.loc[finite, "elapsed_h"],
                    curve.loc[finite, "current_A"],
                    linewidth=1.5,
                    label=curve_type,
                )
                plotted += 1

        ax.set_title(
            f"{cell_id}\n{source_label(cell)}",
            fontsize=10,
        )
        ax.set_xlabel("Elapsed time (h)")
        ax.set_ylabel("Current (A)")
        ax.grid(True, alpha=0.25)

        if plotted:
            ax.legend(fontsize=8, loc="best")
        else:
            ax.text(
                0.5,
                0.5,
                "No current column",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

    fig.suptitle(
        (
            f"{chemistry}: current diagnostics for the same 9 cells\n"
            "CC→CV decay, rest segments, or extraction tails should be visible"
        ),
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_terminal_zoom(
    chemistry: str,
    df: pd.DataFrame,
    selected_cells: list[str],
    output_path: Path,
    terminal_fraction: float,
):
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(15, 11),
        sharey=True,
    )
    axes = axes.ravel()

    curve_types = sorted(
        df["curve_type"].unique(),
        key=curve_type_key,
    )

    for ax, cell_id in zip(axes, selected_cells):
        cell = df.loc[df["cell_id"].eq(cell_id)]

        for curve_type in curve_types:
            subset = cell.loc[
                cell["curve_type"].eq(curve_type)
            ]

            for _, curve in subset.groupby(
                "source_file",
                sort=False,
            ):
                curve = prepare_curve(curve)
                duration = float(curve["elapsed_s"].iloc[-1])

                start = (1.0 - terminal_fraction) * duration
                tail = curve.loc[
                    curve["elapsed_s"] >= start
                ]

                ax.plot(
                    tail["elapsed_h"],
                    tail["voltage_V"],
                    linewidth=1.7,
                    label=curve_type,
                )

        ax.set_title(
            f"{cell_id}\n{source_label(cell)}",
            fontsize=10,
        )
        ax.set_xlabel("Elapsed time (h)")
        ax.set_ylabel("Voltage (V)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(
        (
            f"{chemistry}: terminal {terminal_fraction:.0%} of extracted curves\n"
            "Zoom for CV/flat tails and cutoff artifacts"
        ),
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_separate_curves(
    chemistry: str,
    df: pd.DataFrame,
    selected_cells: list[str],
    output_path: Path,
):
    """
    9 rows x 3 columns. Each cell/curve type gets its own axis, so an
    efc50_lower curve cannot be hidden underneath efc50_upper.
    """
    fig, axes = plt.subplots(
        len(selected_cells),
        3,
        figsize=(14, 2.6 * len(selected_cells)),
        sharex=False,
        sharey=True,
    )

    for row_index, cell_id in enumerate(selected_cells):
        cell = df.loc[df["cell_id"].eq(cell_id)]

        for col_index, curve_type in enumerate(CURVE_TYPE_ORDER):
            ax = axes[row_index, col_index]

            subset = cell.loc[
                cell["curve_type"].eq(curve_type)
            ]

            if subset.empty:
                ax.text(
                    0.5,
                    0.5,
                    "MISSING",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=12,
                )
            else:
                for _, curve in subset.groupby(
                    "source_file",
                    sort=False,
                ):
                    curve = prepare_curve(curve)

                    ax.plot(
                        curve["elapsed_h"],
                        curve["voltage_V"],
                        linewidth=1.6,
                    )

            if row_index == 0:
                ax.set_title(curve_type)

            if col_index == 0:
                ax.set_ylabel(
                    f"{cell_id}\nVoltage (V)",
                    fontsize=9,
                )

            if row_index == len(selected_cells) - 1:
                ax.set_xlabel("Elapsed time (h)")

            ax.grid(True, alpha=0.25)

    fig.suptitle(
        (
            f"{chemistry}: each extracted curve shown separately\n"
            "Useful for distinguishing missing curves from exact/near-exact overlap"
        ),
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def terminal_flat_tail_metrics(
    curve: pd.DataFrame,
    voltage_tolerance_v: float,
) -> dict:
    curve = prepare_curve(curve)

    t = curve["elapsed_s"].to_numpy(dtype=float)
    v = curve["voltage_V"].to_numpy(dtype=float)

    duration = float(t[-1])

    if len(t) < 2 or duration <= 0:
        return {
            "flat_tail_duration_s": np.nan,
            "flat_tail_fraction": np.nan,
        }

    v_end = float(v[-1])
    inside = np.abs(v - v_end) <= voltage_tolerance_v

    start_idx = len(v) - 1

    while start_idx > 0 and inside[start_idx - 1]:
        start_idx -= 1

    flat_duration = float(
        t[-1] - t[start_idx]
    )

    return {
        "flat_tail_duration_s": flat_duration,
        "flat_tail_fraction": flat_duration / duration,
    }


def current_tail_metrics(
    curve: pd.DataFrame,
    current_ratio_threshold: float,
) -> dict:
    curve = prepare_curve(curve)

    t = curve["elapsed_s"].to_numpy(dtype=float)
    i = curve["current_A"].to_numpy(dtype=float)

    finite = np.isfinite(i)

    if finite.sum() < 5:
        return {
            "reference_abs_current_A": np.nan,
            "current_tail_start_s": np.nan,
            "current_tail_duration_s": np.nan,
            "current_tail_fraction": np.nan,
        }

    t_f = t[finite]
    i_f = i[finite]

    duration = float(t_f[-1])

    if duration <= 0:
        return {
            "reference_abs_current_A": np.nan,
            "current_tail_start_s": np.nan,
            "current_tail_duration_s": np.nan,
            "current_tail_fraction": np.nan,
        }

    frac = t_f / duration

    reference_mask = (
        (frac >= 0.10)
        & (frac <= 0.55)
    )

    if reference_mask.sum() < 3:
        reference_mask = frac <= 0.50

    reference_abs_current = float(
        np.median(
            np.abs(i_f[reference_mask])
        )
    )

    if (
        not np.isfinite(reference_abs_current)
        or reference_abs_current <= 1e-12
    ):
        return {
            "reference_abs_current_A": reference_abs_current,
            "current_tail_start_s": np.nan,
            "current_tail_duration_s": np.nan,
            "current_tail_fraction": np.nan,
        }

    below = (
        np.abs(i_f)
        < current_ratio_threshold
        * reference_abs_current
    )

    # Search only after half the curve to avoid startup transients.
    candidate_indices = np.flatnonzero(
        below
        & (frac >= 0.50)
    )

    start_idx = None

    for idx in candidate_indices:
        # Require that at least 80% of all remaining finite samples are below
        # the threshold. This is robust to a few noisy points.
        if np.mean(below[idx:]) >= 0.80:
            start_idx = int(idx)
            break

    if start_idx is None:
        return {
            "reference_abs_current_A": reference_abs_current,
            "current_tail_start_s": np.nan,
            "current_tail_duration_s": 0.0,
            "current_tail_fraction": 0.0,
        }

    tail_duration = float(
        t_f[-1] - t_f[start_idx]
    )

    return {
        "reference_abs_current_A": reference_abs_current,
        "current_tail_start_s": float(t_f[start_idx]),
        "current_tail_duration_s": tail_duration,
        "current_tail_fraction": tail_duration / duration,
    }


def curve_diagnostics(
    chemistry: str,
    df: pd.DataFrame,
    selected_cells: list[str],
    voltage_tolerance_v: float,
    current_ratio_threshold: float,
) -> pd.DataFrame:
    rows = []

    for panel, cell_id in enumerate(selected_cells, start=1):
        cell = df.loc[df["cell_id"].eq(cell_id)]

        for curve_type in sorted(
            cell["curve_type"].unique(),
            key=curve_type_key,
        ):
            subset = cell.loc[
                cell["curve_type"].eq(curve_type)
            ]

            for source_file, curve in subset.groupby(
                "source_file",
                sort=False,
            ):
                curve = prepare_curve(curve)

                duration_s = float(
                    curve["elapsed_s"].iloc[-1]
                )

                current = curve["current_A"].to_numpy(dtype=float)
                finite_current = current[np.isfinite(current)]

                flat = terminal_flat_tail_metrics(
                    curve,
                    voltage_tolerance_v,
                )
                current_tail = current_tail_metrics(
                    curve,
                    current_ratio_threshold,
                )

                rows.append(
                    {
                        "chemistry": chemistry,
                        "panel": panel,
                        "cell_id": cell_id,
                        "curve_type": curve_type,
                        "source_file": source_file,
                        "n_points": int(len(curve)),
                        "duration_s": duration_s,
                        "duration_h": duration_s / 3600.0,
                        "start_voltage_V": float(
                            curve["voltage_V"].iloc[0]
                        ),
                        "end_voltage_V": float(
                            curve["voltage_V"].iloc[-1]
                        ),
                        "voltage_span_V": float(
                            curve["voltage_V"].max()
                            - curve["voltage_V"].min()
                        ),
                        "current_available": bool(
                            len(finite_current)
                        ),
                        "median_current_A": (
                            float(np.median(finite_current))
                            if len(finite_current)
                            else np.nan
                        ),
                        "median_abs_current_A": (
                            float(np.median(np.abs(finite_current)))
                            if len(finite_current)
                            else np.nan
                        ),
                        **flat,
                        **current_tail,
                    }
                )

    return pd.DataFrame(rows)


def interpolate_normalized_curve(
    curve: pd.DataFrame,
    grid: np.ndarray,
) -> np.ndarray:
    curve = prepare_curve(curve)

    t = curve["elapsed_s"].to_numpy(dtype=float)
    v = curve["voltage_V"].to_numpy(dtype=float)

    duration = float(t[-1])

    if len(t) < 2 or duration <= 0:
        return np.full_like(
            grid,
            np.nan,
            dtype=float,
        )

    x = t / duration

    # Collapse duplicate normalized timestamps.
    unique_x, index = np.unique(
        x,
        return_index=True,
    )
    unique_v = v[index]

    if len(unique_x) < 2:
        return np.full_like(
            grid,
            np.nan,
            dtype=float,
        )

    return np.interp(
        grid,
        unique_x,
        unique_v,
    )


def efc50_overlap_diagnostics(
    chemistry: str,
    df: pd.DataFrame,
    selected_cells: list[str],
    near_identical_rms_v: float,
) -> pd.DataFrame:
    rows = []
    grid = np.linspace(0.0, 1.0, 500)

    for panel, cell_id in enumerate(selected_cells, start=1):
        cell = df.loc[df["cell_id"].eq(cell_id)]

        lower = cell.loc[
            cell["curve_type"].eq("efc50_lower")
        ]
        upper = cell.loc[
            cell["curve_type"].eq("efc50_upper")
        ]

        has_lower = not lower.empty
        has_upper = not upper.empty

        row = {
            "chemistry": chemistry,
            "panel": panel,
            "cell_id": cell_id,
            "has_efc50_lower": has_lower,
            "has_efc50_upper": has_upper,
            "near_identical_rms_threshold_V": near_identical_rms_v,
        }

        if not (has_lower and has_upper):
            row.update(
                {
                    "lower_duration_s": np.nan,
                    "upper_duration_s": np.nan,
                    "duration_difference_s_upper_minus_lower": np.nan,
                    "rms_voltage_difference_V": np.nan,
                    "max_abs_voltage_difference_V": np.nan,
                    "near_identical": False,
                }
            )
            rows.append(row)
            continue

        # If duplicates exist, compare the first source deterministically.
        lower_source = sorted(
            lower["source_file"].unique()
        )[0]
        upper_source = sorted(
            upper["source_file"].unique()
        )[0]

        lower_curve = prepare_curve(
            lower.loc[
                lower["source_file"].eq(lower_source)
            ]
        )
        upper_curve = prepare_curve(
            upper.loc[
                upper["source_file"].eq(upper_source)
            ]
        )

        lower_v = interpolate_normalized_curve(
            lower_curve,
            grid,
        )
        upper_v = interpolate_normalized_curve(
            upper_curve,
            grid,
        )

        diff = upper_v - lower_v

        rms = float(
            np.sqrt(
                np.nanmean(diff**2)
            )
        )
        max_abs = float(
            np.nanmax(np.abs(diff))
        )

        lower_duration = float(
            lower_curve["elapsed_s"].iloc[-1]
        )
        upper_duration = float(
            upper_curve["elapsed_s"].iloc[-1]
        )

        row.update(
            {
                "lower_duration_s": lower_duration,
                "upper_duration_s": upper_duration,
                "duration_difference_s_upper_minus_lower": (
                    upper_duration - lower_duration
                ),
                "rms_voltage_difference_V": rms,
                "max_abs_voltage_difference_V": max_abs,
                "near_identical": bool(
                    rms <= near_identical_rms_v
                ),
            }
        )

        rows.append(row)

    return pd.DataFrame(rows)


def build_manifest(
    chemistry: str,
    df: pd.DataFrame,
    selected_cells: list[str],
    seed: int,
) -> pd.DataFrame:
    rows = []

    for panel, cell_id in enumerate(selected_cells, start=1):
        cell = df.loc[df["cell_id"].eq(cell_id)]

        curve_types = sorted(
            cell["curve_type"].unique(),
            key=curve_type_key,
        )

        rows.append(
            {
                "chemistry": chemistry,
                "panel": panel,
                "cell_id": cell_id,
                "curve_types": "; ".join(curve_types),
                "n_curve_types": int(len(curve_types)),
                "n_rows": int(len(cell)),
                "source_files": "; ".join(
                    sorted(cell["source_file"].unique())
                ),
                "random_seed": seed,
            }
        )

    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Expanded visual diagnostics for sampled M1A/PA/PD extracted curves."
        )
    )

    parser.add_argument(
        "--chemistries",
        type=parse_chemistries,
        default=CHEMISTRIES.copy(),
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=DEFAULT_PROCESSED_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261029,
    )
    parser.add_argument(
        "--n-cells",
        type=int,
        default=9,
    )
    parser.add_argument(
        "--reuse-manifest",
        type=Path,
        default=None,
        help=(
            "Optional sampled_cells_manifest.csv from the previous script. "
            "If supplied, exactly those cells are replotted."
        ),
    )
    parser.add_argument(
        "--terminal-fraction",
        type=float,
        default=0.30,
        help="Fraction of each curve shown in terminal zoom (default 0.30).",
    )
    parser.add_argument(
        "--flat-voltage-tolerance-v",
        type=float,
        default=0.005,
        help=(
            "Voltage tolerance around final voltage used for contiguous "
            "terminal flat-tail detection (default 5 mV)."
        ),
    )
    parser.add_argument(
        "--current-tail-ratio",
        type=float,
        default=0.95,
        help=(
            "Tail flag threshold relative to inferred early/mid CC current. "
            "Default 0.95."
        ),
    )
    parser.add_argument(
        "--near-identical-rms-v",
        type=float,
        default=0.002,
        help=(
            "efc50 lower/upper normalized-time RMS voltage threshold used to "
            "flag visually overlapping curves (default 2 mV)."
        ),
    )

    args = parser.parse_args()

    if args.n_cells != 9:
        parser.error(
            "The current plotting layout is fixed at 9 cells."
        )

    if not 0 < args.terminal_fraction <= 1:
        parser.error(
            "--terminal-fraction must be in (0,1]."
        )

    if args.flat_voltage_tolerance_v <= 0:
        parser.error(
            "--flat-voltage-tolerance-v must be > 0."
        )

    if not 0 < args.current_tail_ratio <= 1:
        parser.error(
            "--current-tail-ratio must be in (0,1]."
        )

    return args


def main():
    args = parse_args()

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_root = args.processed_root.expanduser()

    reuse_manifest = None

    if args.reuse_manifest is not None:
        reuse_manifest = pd.read_csv(
            args.reuse_manifest.expanduser()
        )

        required = {
            "chemistry",
            "panel",
            "cell_id",
        }

        missing = required.difference(
            reuse_manifest.columns
        )

        if missing:
            raise ValueError(
                f"Reuse manifest missing columns: {sorted(missing)}"
            )

        reuse_manifest["cell_id"] = (
            reuse_manifest["cell_id"].astype(str)
        )

    rng = np.random.default_rng(
        args.seed
    )

    manifests = []
    diagnostics = []
    overlaps = []

    print("=" * 82)
    print("Expanded extracted-curve visual diagnostics")
    print("=" * 82)

    for chemistry in args.chemistries:
        print(
            f"[{chemistry}] loading...",
            flush=True,
        )

        df = read_curve_files(
            chemistry,
            processed_root,
        )

        selected = choose_cells(
            chemistry,
            df,
            args.n_cells,
            rng,
            reuse_manifest,
        )

        print(
            f"  sampled: {', '.join(selected)}",
            flush=True,
        )

        plot_overview(
            chemistry,
            df,
            selected,
            output_dir
            / f"{chemistry}_random_9_cells_overview.png",
        )

        plot_current(
            chemistry,
            df,
            selected,
            output_dir
            / f"{chemistry}_random_9_cells_current.png",
        )

        plot_terminal_zoom(
            chemistry,
            df,
            selected,
            output_dir
            / f"{chemistry}_random_9_cells_terminal_zoom.png",
            args.terminal_fraction,
        )

        plot_separate_curves(
            chemistry,
            df,
            selected,
            output_dir
            / f"{chemistry}_random_9_cells_separate_curves.png",
        )

        manifests.append(
            build_manifest(
                chemistry,
                df,
                selected,
                args.seed,
            )
        )

        diagnostics.append(
            curve_diagnostics(
                chemistry,
                df,
                selected,
                args.flat_voltage_tolerance_v,
                args.current_tail_ratio,
            )
        )

        overlaps.append(
            efc50_overlap_diagnostics(
                chemistry,
                df,
                selected,
                args.near_identical_rms_v,
            )
        )

    manifest = pd.concat(
        manifests,
        ignore_index=True,
    )
    diagnostic_df = pd.concat(
        diagnostics,
        ignore_index=True,
    )
    overlap_df = pd.concat(
        overlaps,
        ignore_index=True,
    )

    manifest.to_csv(
        output_dir
        / "sampled_cells_manifest.csv",
        index=False,
    )
    diagnostic_df.to_csv(
        output_dir
        / "sampled_curve_diagnostics.csv",
        index=False,
    )
    overlap_df.to_csv(
        output_dir
        / "sampled_efc50_overlap.csv",
        index=False,
    )

    print()
    print("Potential extraction diagnostics:")
    print(
        diagnostic_df[
            [
                "chemistry",
                "cell_id",
                "curve_type",
                "duration_h",
                "flat_tail_fraction",
                "current_tail_fraction",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("EFC50 lower/upper overlap:")
    print(
        overlap_df[
            [
                "chemistry",
                "cell_id",
                "has_efc50_lower",
                "has_efc50_upper",
                "rms_voltage_difference_V",
                "max_abs_voltage_difference_V",
                "near_identical",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
