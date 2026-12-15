#!/usr/bin/env python3
"""
All-chemistry observation-support / OOD test for the revised simulation sets.

Primary question
----------------
Do the experimental RPT voltage curves now lie inside the distribution of
simulations in the SAME 100-dimensional observation representation used by
the NSF training code?

The primary representation exactly follows generate_simulations.py:

    this_t = linspace(0, t_end, 100)
    v_norm = (V - V_cut_lb) / (V_cut_ub - V_cut_lb)
    t_norm = t / t_typ
    y_obs  = sqrt(t_norm**2 + v_norm**2)

For simulated curves, the default also adds N(0, 0.005 V) voltage noise before
normalization, matching the simulation/training code. Experimental curves are
not given additional artificial noise.

A secondary diagnostic representation is also evaluated:

    voltage_shape100 = v_norm sampled at 100 equally spaced fractional times

This removes absolute duration and asks whether voltage SHAPE itself is OOD.

OOD metric
----------
For every chemistry, simulation family and representation:

1. Split successful simulations into a reference set (80%) and held-out
   simulation controls (20%).
2. Standardize each of the 100 dimensions using the reference simulations.
3. Build a nearest-neighbor tree on the reference set.
4. Measure mean distance to the k nearest neighbors (default k=5).
5. Calibrate an experimental curve's distance against the held-out simulation
   control distances.

The reported OOD percentile is therefore empirical:
    ~0.50 -> typical simulated point
    >0.95 -> upper 5% tail
    >0.99 -> strong OOD
    >0.995 -> extreme OOD

The split/calibration is repeated several times (default 5); per-experiment
results use the median across splits.

Revised simulation set used by default
--------------------------------------
25R:
    capacity_stratified_25R_simulated_dsp_tail_n14p0.pt

MJ1:
    capacity_stratified_MJ1_simulated_initial_voltage.pt
    (falls back to untagged capacity-stratified MJ1 only if the tagged file
     does not exist, with an explicit warning)

All other chemistries:
    capacity_stratified_<CHEM>_simulated.pt

This gives the altered-D_s_p 25R population plus the full capacity-constrained
simulation set. The current best initial-voltage-filtered MJ1 run is preferred.

For comparison, the original baseline full-curve simulation datasets are also
analyzed by default when present:
    models/Full_simulations/dataset_<CHEM>_full_curves.pt

Outputs
-------
models/simulation_experiments/capacity_stratified/analysis/
    observation_ood_revised/
        observation_ood_revised.xlsx
        observation_ood_summary.csv
        observation_ood_curve_type_summary.csv
        observation_ood_per_curve.csv
        observation_ood_simulation_controls.csv
        observation_ood_baseline_vs_revised.csv
        observation_ood_manifest.csv

No NSF/MLP is trained or loaded by this script.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree


CHEMISTRIES = [
    "25R",
    "HG2",
    "M1A",
    "MJ1",
    "PA",
    "PBC",
    "PD",
    "VTC5A",
    "VTC6",
]

CHEMISTRY_CONFIG = {
    "25R": {
        "Q_rated_Ah": 2.5,
        "current_A": -1.25,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.2,
    },
    "HG2": {
        "Q_rated_Ah": 3.0,
        "current_A": -1.5,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.2,
    },
    "M1A": {
        "Q_rated_Ah": 1.1,
        "current_A": -0.55,
        "V_cut_lb": 2.0,
        "V_cut_ub": 2.6,
    },
    "MJ1": {
        "Q_rated_Ah": 3.5,
        "current_A": 3.5,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.2,
    },
    "PA": {
        "Q_rated_Ah": 74.273,
        "current_A": 24.33,
        "V_cut_lb": 2.75,
        "V_cut_ub": 4.2,
    },
    "PBC": {
        "Q_rated_Ah": 76.0,
        "current_A": 25.43,
        "V_cut_lb": 2.75,
        "V_cut_ub": 4.2,
    },
    "PD": {
        "Q_rated_Ah": 83.456,
        "current_A": 28.0,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.15,
    },
    "VTC5A": {
        "Q_rated_Ah": 2.5,
        "current_A": 2.5,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.25,
    },
    "VTC6": {
        "Q_rated_Ah": 3.0,
        "current_A": 0.6,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.25,
    },
}

EXPERIMENTAL_DIRS_RELATIVE = {
    "25R": ["samsung_25r"],
    "HG2": ["hg2"],
    "M1A": ["m1a"],
    "MJ1": ["lg_mj1", "samsung_mj1"],
    "PA": [
        "pouch_cells/PA-b1",
        "pouch_cells/PA-b2",
        "pouch_cells/PA-b3",
    ],
    "PBC": [
        "pouch_cells/PB-b1",
        "pouch_cells/PB-b2",
        "pouch_cells/PC-b1",
        "pouch_cells/PC-b2",
    ],
    "PD": ["pouch_cells/PD"],
    "VTC5A": ["vtc5a"],
    "VTC6": ["vtc6"],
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

N_OBS = 100


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "src" / "simulation" / "parameters").is_dir():
            return parent
    raise RuntimeError(
        "Could not locate project root containing src/simulation/parameters"
    )


PROJECT_ROOT = find_project_root()

DEFAULT_NEW_SIM_DIR = (
    PROJECT_ROOT
    / "models"
    / "simulation_experiments"
    / "capacity_stratified"
    / "simulations"
)

DEFAULT_BASELINE_SIM_DIR = (
    PROJECT_ROOT
    / "models"
    / "Full_simulations"
)

DEFAULT_EXPERIMENTAL_ROOT = Path(
    "/work3/s214728/battery-predictions/processed_data"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "simulation_experiments"
    / "capacity_stratified"
    / "analysis"
    / "observation_ood_revised"
)


def load_torch(path: Path):
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def to_numpy(x, dtype=None):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    else:
        x = np.asarray(x)

    if dtype is not None:
        x = x.astype(dtype)

    return x


def t_typ_s(chemistry: str) -> float:
    c = CHEMISTRY_CONFIG[chemistry]
    return abs(
        3600.0
        * float(c["Q_rated_Ah"])
        / float(c["current_A"])
    )


def first_existing_column(
    columns,
    candidates,
    kind: str,
    source: Path,
) -> str:
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(
        f"Could not find a {kind} column in {source}. "
        f"Tried {candidates}; available columns are {list(columns)}"
    )


def resolve_revised_simulation(
    chemistry: str,
    simulation_dir: Path,
) -> tuple[Path, str]:
    if chemistry == "25R":
        path = (
            simulation_dir
            / "capacity_stratified_25R_simulated_dsp_tail_n14p0.pt"
        )
        if not path.is_file():
            raise FileNotFoundError(
                "The requested altered-D_s_p 25R dataset is missing: "
                f"{path}"
            )
        return path, "capacity_stratified_dsp_tail_n14p0"

    if chemistry == "MJ1":
        preferred = (
            simulation_dir
            / "capacity_stratified_MJ1_simulated_initial_voltage.pt"
        )
        if preferred.is_file():
            return preferred, "capacity_stratified_initial_voltage"

        fallback = (
            simulation_dir
            / "capacity_stratified_MJ1_simulated.pt"
        )
        if fallback.is_file():
            print(
                "WARNING: MJ1 initial-voltage-tagged run was not found; "
                "using the untagged capacity-stratified run:",
                fallback,
                flush=True,
            )
            return fallback, "capacity_stratified"

        raise FileNotFoundError(
            f"No revised MJ1 simulation file found in {simulation_dir}"
        )

    path = (
        simulation_dir
        / f"capacity_stratified_{chemistry}_simulated.pt"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Revised capacity-stratified simulation missing: {path}"
        )
    return path, "capacity_stratified"


def resolve_baseline_simulation(
    chemistry: str,
    simulation_dir: Path,
) -> Path | None:
    candidates = [
        simulation_dir / f"dataset_{chemistry}_full_curves.pt",
        simulation_dir / f"dataset_{chemistry}.pt",
    ]

    for path in candidates:
        if path.is_file():
            return path

    return None


def load_simulation_curves(
    chemistry: str,
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return:
        curves: (N, points, 2)
        successful/usable mask from the saved dataset
        original simulation indices
    """
    payload = load_torch(path)

    if isinstance(payload, dict):
        if "curves" not in payload:
            raise ValueError(
                f"{path}: dictionary payload has no 'curves'"
            )

        curves = to_numpy(
            payload["curves"],
            dtype=float,
        )

        if "success" in payload:
            success = to_numpy(
                payload["success"],
                dtype=bool,
            )
        else:
            success = np.ones(
                len(curves),
                dtype=bool,
            )

    elif (
        isinstance(payload, (tuple, list))
        and len(payload) == 2
    ):
        _, curves = payload
        curves = to_numpy(
            curves,
            dtype=float,
        )
        success = np.ones(
            len(curves),
            dtype=bool,
        )

    else:
        raise ValueError(
            f"{path}: unsupported simulation payload type {type(payload)}"
        )

    if (
        curves.ndim != 3
        or curves.shape[2] != 2
    ):
        raise ValueError(
            f"{path}: expected curves shape (N, points, 2), "
            f"got {curves.shape}"
        )

    if len(success) != len(curves):
        raise ValueError(
            f"{path}: success length does not match curve count"
        )

    # Legacy files encode failed curves as NaNs. New files have an explicit
    # success flag. Require a minimally usable finite trajectory in both cases.
    finite_points = np.sum(
        np.isfinite(curves[:, :, 0])
        & np.isfinite(curves[:, :, 1]),
        axis=1,
    )

    usable = success & (finite_points >= 2)
    indices = np.arange(
        len(curves),
        dtype=int,
    )

    return curves[usable], usable, indices[usable]


def clean_curve(
    time,
    voltage,
) -> tuple[np.ndarray, np.ndarray] | None:
    t = np.asarray(
        time,
        dtype=float,
    )
    v = np.asarray(
        voltage,
        dtype=float,
    )

    finite = (
        np.isfinite(t)
        & np.isfinite(v)
    )
    t = t[finite]
    v = v[finite]

    if len(t) < 2:
        return None

    order = np.argsort(
        t,
        kind="stable",
    )
    t = t[order]
    v = v[order]

    # Collapse duplicate timestamps by averaging voltage.
    unique_t, inv = np.unique(
        t,
        return_inverse=True,
    )

    if len(unique_t) < 2:
        return None

    if len(unique_t) != len(t):
        sums = np.zeros(
            len(unique_t),
            dtype=float,
        )
        counts = np.zeros(
            len(unique_t),
            dtype=float,
        )
        np.add.at(
            sums,
            inv,
            v,
        )
        np.add.at(
            counts,
            inv,
            1.0,
        )
        t = unique_t
        v = sums / counts

    # Observation construction assumes time starts at zero.
    t = t - t[0]

    if (
        not np.isfinite(t[-1])
        or t[-1] <= 0
    ):
        return None

    return t, v


def curve_embeddings(
    chemistry: str,
    time,
    voltage,
    *,
    voltage_noise_sd_v: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    cleaned = clean_curve(
        time,
        voltage,
    )

    if cleaned is None:
        return None

    t, v = cleaned

    sample_t = np.linspace(
        0.0,
        float(t[-1]),
        N_OBS,
    )

    sample_v = np.interp(
        sample_t,
        t,
        v,
    )

    if voltage_noise_sd_v > 0:
        if rng is None:
            raise ValueError(
                "rng is required when voltage noise is requested"
            )
        sample_v = (
            sample_v
            + rng.normal(
                0.0,
                voltage_noise_sd_v,
                size=N_OBS,
            )
        )

    config = CHEMISTRY_CONFIG[
        chemistry
    ]

    v_norm = (
        sample_v
        - float(config["V_cut_lb"])
    ) / (
        float(config["V_cut_ub"])
        - float(config["V_cut_lb"])
    )

    t_norm = (
        sample_t
        / t_typ_s(chemistry)
    )

    # Exact 100-D simulator / NSF observation.
    nsf100 = np.sqrt(
        t_norm**2
        + v_norm**2
    )

    # Secondary duration-free voltage-shape diagnostic.
    voltage_shape100 = v_norm.copy()

    if not (
        np.isfinite(nsf100).all()
        and np.isfinite(
            voltage_shape100
        ).all()
    ):
        return None

    return nsf100, voltage_shape100


def embed_simulation_curves(
    chemistry: str,
    curves: np.ndarray,
    simulation_indices: np.ndarray,
    noise_sd_v: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(
        seed
    )

    nsf_rows = []
    shape_rows = []
    kept_indices = []

    for curve, sim_index in zip(
        curves,
        simulation_indices,
    ):
        emb = curve_embeddings(
            chemistry,
            curve[:, 0],
            curve[:, 1],
            voltage_noise_sd_v=noise_sd_v,
            rng=rng,
        )

        if emb is None:
            continue

        nsf, shape = emb
        nsf_rows.append(nsf)
        shape_rows.append(shape)
        kept_indices.append(
            int(sim_index)
        )

    if not nsf_rows:
        raise RuntimeError(
            f"{chemistry}: no simulation curves could be embedded"
        )

    return {
        "nsf100": np.asarray(
            nsf_rows,
            dtype=float,
        ),
        "voltage_shape100": np.asarray(
            shape_rows,
            dtype=float,
        ),
    }, np.asarray(
        kept_indices,
        dtype=int,
    )


def discover_experimental_files(
    chemistry: str,
    experimental_root: Path,
) -> list[Path]:
    files = []

    for rel in EXPERIMENTAL_DIRS_RELATIVE[
        chemistry
    ]:
        root = (
            experimental_root
            / rel
        )

        if not root.is_dir():
            raise FileNotFoundError(
                f"{chemistry}: configured experimental directory "
                f"does not exist: {root}"
            )

        files.extend(
            sorted(
                root.rglob(
                    "*_all_curves.parquet"
                )
            )
        )

    # Deduplicate without changing ordering.
    unique = []
    seen = set()

    for path in files:
        key = str(
            path.resolve()
        )
        if key not in seen:
            seen.add(key)
            unique.append(path)

    if not unique:
        raise FileNotFoundError(
            f"{chemistry}: no *_all_curves.parquet files found"
        )

    return unique


def load_experimental_embeddings(
    chemistry: str,
    experimental_root: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[Path]]:
    files = discover_experimental_files(
        chemistry,
        experimental_root,
    )

    meta_rows = []
    nsf_rows = []
    shape_rows = []

    for path in files:
        df = pd.read_parquet(path)

        time_col = first_existing_column(
            df.columns,
            TIME_COLUMN_CANDIDATES,
            "time",
            path,
        )
        voltage_col = first_existing_column(
            df.columns,
            VOLTAGE_COLUMN_CANDIDATES,
            "voltage",
            path,
        )

        if "cell_id" not in df.columns:
            raise ValueError(
                f"{chemistry}: no cell_id column in {path}"
            )

        group_cols = [
            "cell_id",
        ]

        if "curve_type" in df.columns:
            group_cols.append(
                "curve_type"
            )

        for keys, group in df.groupby(
            group_cols,
            sort=False,
        ):
            if not isinstance(
                keys,
                tuple,
            ):
                keys = (keys,)

            cell_id = keys[0]
            curve_type = (
                keys[1]
                if len(keys) > 1
                else "all"
            )

            emb = curve_embeddings(
                chemistry,
                pd.to_numeric(
                    group[time_col],
                    errors="coerce",
                ).to_numpy(
                    dtype=float
                ),
                pd.to_numeric(
                    group[voltage_col],
                    errors="coerce",
                ).to_numpy(
                    dtype=float
                ),
                voltage_noise_sd_v=0.0,
                rng=None,
            )

            if emb is None:
                continue

            nsf, shape = emb
            cleaned = clean_curve(
                pd.to_numeric(
                    group[time_col],
                    errors="coerce",
                ).to_numpy(
                    dtype=float
                ),
                pd.to_numeric(
                    group[voltage_col],
                    errors="coerce",
                ).to_numpy(
                    dtype=float
                ),
            )

            assert cleaned is not None
            t_clean, v_clean = cleaned

            try:
                relative_source = str(
                    path.relative_to(
                        experimental_root
                    )
                )
            except ValueError:
                relative_source = str(
                    path
                )

            curve_id = (
                f"{chemistry}::"
                f"{relative_source}::"
                f"{cell_id}::"
                f"{curve_type}"
            )

            meta_rows.append(
                {
                    "chemistry": chemistry,
                    "curve_id": curve_id,
                    "cell_id": str(
                        cell_id
                    ),
                    "curve_type": str(
                        curve_type
                    ),
                    "source_file": str(
                        path
                    ),
                    "n_raw_points": int(
                        len(group)
                    ),
                    "t_end_s": float(
                        t_clean[-1]
                    ),
                    "t_end_over_t_typ": float(
                        t_clean[-1]
                        / t_typ_s(
                            chemistry
                        )
                    ),
                    "start_voltage_V": float(
                        v_clean[0]
                    ),
                    "end_voltage_V": float(
                        v_clean[-1]
                    ),
                }
            )
            nsf_rows.append(nsf)
            shape_rows.append(
                shape
            )

    if not meta_rows:
        raise RuntimeError(
            f"{chemistry}: no experimental curves could be embedded"
        )

    metadata = pd.DataFrame(
        meta_rows
    )

    if metadata[
        "curve_id"
    ].duplicated().any():
        dupes = metadata.loc[
            metadata[
                "curve_id"
            ].duplicated(
                keep=False
            ),
            "curve_id",
        ].tolist()

        raise ValueError(
            f"{chemistry}: non-unique experimental curve IDs: "
            f"{dupes[:10]}"
        )

    embeddings = {
        "nsf100": np.asarray(
            nsf_rows,
            dtype=float,
        ),
        "voltage_shape100": np.asarray(
            shape_rows,
            dtype=float,
        ),
    }

    return metadata, embeddings, files


def empirical_percentile(
    controls: np.ndarray,
    value: float,
) -> float:
    x = np.asarray(
        controls,
        dtype=float,
    )
    x = x[
        np.isfinite(x)
    ]

    if (
        len(x) == 0
        or not np.isfinite(
            value
        )
    ):
        return np.nan

    n_less = int(
        np.count_nonzero(
            x < value
        )
    )
    n_equal = int(
        np.count_nonzero(
            x == value
        )
    )

    return float(
        (
            n_less
            + 0.5 * n_equal
            + 0.5
        )
        / (
            len(x)
            + 1.0
        )
    )


def query_knn_mean(
    tree: cKDTree,
    points: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    distances, indices = tree.query(
        points,
        k=k,
        workers=-1,
    )

    if k == 1:
        distances = distances[
            :, None
        ]
        indices = indices[
            :, None
        ]

    mean_distance = np.mean(
        distances,
        axis=1,
    )

    return mean_distance, indices


def calibrated_ood(
    sim_embeddings: np.ndarray,
    experimental_embeddings: np.ndarray,
    *,
    chemistry: str,
    family: str,
    representation: str,
    n_splits: int,
    control_fraction: float,
    k: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_sim = len(
        sim_embeddings
    )

    min_needed = max(
        2 * k + 10,
        50,
    )

    if n_sim < min_needed:
        raise ValueError(
            f"{chemistry}/{family}/{representation}: only {n_sim} "
            f"simulation embeddings; need at least {min_needed}"
        )

    n_control = int(
        round(
            n_sim
            * control_fraction
        )
    )
    n_control = max(
        n_control,
        k + 5,
    )
    n_control = min(
        n_control,
        n_sim - (k + 5),
    )

    per_split_exp = []
    control_rows = []

    base_rng = np.random.default_rng(
        seed
    )

    split_seeds = base_rng.integers(
        0,
        2**32 - 1,
        size=n_splits,
        dtype=np.uint64,
    )

    for split_index, split_seed in enumerate(
        split_seeds
    ):
        rng = np.random.default_rng(
            int(split_seed)
        )

        perm = rng.permutation(
            n_sim
        )

        control_idx = perm[
            :n_control
        ]
        reference_idx = perm[
            n_control:
        ]

        reference = sim_embeddings[
            reference_idx
        ]
        controls = sim_embeddings[
            control_idx
        ]

        mean = np.mean(
            reference,
            axis=0,
        )
        std = np.std(
            reference,
            axis=0,
            ddof=1,
        )

        # z_score_x="structured" in SBI standardizes the observation.
        # Protect essentially constant dimensions from division by zero.
        std = np.where(
            std > 1e-10,
            std,
            1.0,
        )

        reference_z = (
            reference - mean
        ) / std
        controls_z = (
            controls - mean
        ) / std
        experimental_z = (
            experimental_embeddings
            - mean
        ) / std

        tree = cKDTree(
            reference_z
        )

        control_distance, _ = (
            query_knn_mean(
                tree,
                controls_z,
                k,
            )
        )

        experimental_distance, exp_nn = (
            query_knn_mean(
                tree,
                experimental_z,
                k,
            )
        )

        control_p95 = float(
            np.quantile(
                control_distance,
                0.95,
            )
        )
        control_p99 = float(
            np.quantile(
                control_distance,
                0.99,
            )
        )
        control_p995 = float(
            np.quantile(
                control_distance,
                0.995,
            )
        )

        for local_index, (
            sim_index,
            distance,
        ) in enumerate(
            zip(
                control_idx,
                control_distance,
            )
        ):
            control_rows.append(
                {
                    "chemistry": chemistry,
                    "simulation_family": family,
                    "representation": representation,
                    "split": split_index,
                    "simulation_embedding_index": int(
                        sim_index
                    ),
                    "knn_mean_distance": float(
                        distance
                    ),
                    "control_p95": control_p95,
                    "control_p99": control_p99,
                    "control_p995": control_p995,
                }
            )

        for exp_index, distance in enumerate(
            experimental_distance
        ):
            percentile = empirical_percentile(
                control_distance,
                float(distance),
            )

            nearest_reference_local = int(
                exp_nn[
                    exp_index,
                    0,
                ]
            )
            nearest_embedding_index = int(
                reference_idx[
                    nearest_reference_local
                ]
            )

            per_split_exp.append(
                {
                    "experimental_index": exp_index,
                    "split": split_index,
                    "knn_mean_distance": float(
                        distance
                    ),
                    "ood_percentile": percentile,
                    "distance_over_control_p95": (
                        float(distance)
                        / control_p95
                        if control_p95 > 0
                        else np.nan
                    ),
                    "distance_over_control_p99": (
                        float(distance)
                        / control_p99
                        if control_p99 > 0
                        else np.nan
                    ),
                    "nearest_simulation_embedding_index": (
                        nearest_embedding_index
                    ),
                }
            )

    split_df = pd.DataFrame(
        per_split_exp
    )

    rows = []

    for exp_index, group in split_df.groupby(
        "experimental_index",
        sort=True,
    ):
        percentile = float(
            np.median(
                group[
                    "ood_percentile"
                ]
            )
        )

        rows.append(
            {
                "experimental_index": int(
                    exp_index
                ),
                "chemistry": chemistry,
                "simulation_family": family,
                "representation": representation,
                "n_simulation_embeddings": int(
                    n_sim
                ),
                "n_splits": int(
                    n_splits
                ),
                "k_neighbors": int(
                    k
                ),
                "median_knn_mean_distance": float(
                    np.median(
                        group[
                            "knn_mean_distance"
                        ]
                    )
                ),
                "median_ood_percentile": percentile,
                "min_ood_percentile_across_splits": float(
                    np.min(
                        group[
                            "ood_percentile"
                        ]
                    )
                ),
                "max_ood_percentile_across_splits": float(
                    np.max(
                        group[
                            "ood_percentile"
                        ]
                    )
                ),
                "median_distance_over_control_p95": float(
                    np.median(
                        group[
                            "distance_over_control_p95"
                        ]
                    )
                ),
                "median_distance_over_control_p99": float(
                    np.median(
                        group[
                            "distance_over_control_p99"
                        ]
                    )
                ),
                "ood_gt_0.95": bool(
                    percentile > 0.95
                ),
                "ood_gt_0.99": bool(
                    percentile > 0.99
                ),
                "ood_gt_0.995": bool(
                    percentile > 0.995
                ),
            }
        )

    return (
        pd.DataFrame(rows),
        pd.DataFrame(
            control_rows
        ),
    )


def classify_percentile(
    percentile: float,
) -> str:
    if not np.isfinite(
        percentile
    ):
        return "unavailable"
    if percentile > 0.995:
        return "extreme_ood"
    if percentile > 0.99:
        return "strong_ood"
    if percentile > 0.95:
        return "upper_tail"
    return "in_distribution"


def summarize_per_curve(
    per_curve: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    group_cols = [
        "chemistry",
        "simulation_family",
        "representation",
    ]

    for keys, group in per_curve.groupby(
        group_cols,
        sort=False,
    ):
        chemistry, family, representation = keys
        p = group[
            "median_ood_percentile"
        ].to_numpy(
            dtype=float
        )

        rows.append(
            {
                "chemistry": chemistry,
                "simulation_family": family,
                "representation": representation,
                "n_experimental_curves": int(
                    len(group)
                ),
                "n_simulation_embeddings": int(
                    group[
                        "n_simulation_embeddings"
                    ].iloc[0]
                ),
                "median_ood_percentile": float(
                    np.median(p)
                ),
                "p25_ood_percentile": float(
                    np.quantile(
                        p,
                        0.25,
                    )
                ),
                "p75_ood_percentile": float(
                    np.quantile(
                        p,
                        0.75,
                    )
                ),
                "max_ood_percentile": float(
                    np.max(p)
                ),
                "fraction_gt_0.95": float(
                    np.mean(
                        p > 0.95
                    )
                ),
                "fraction_gt_0.99": float(
                    np.mean(
                        p > 0.99
                    )
                ),
                "fraction_gt_0.995": float(
                    np.mean(
                        p > 0.995
                    )
                ),
                "median_distance_over_control_p99": float(
                    np.median(
                        group[
                            "median_distance_over_control_p99"
                        ].to_numpy(
                            dtype=float
                        )
                    )
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def summarize_curve_type(
    per_curve: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    group_cols = [
        "chemistry",
        "simulation_family",
        "representation",
        "curve_type",
    ]

    for keys, group in per_curve.groupby(
        group_cols,
        sort=False,
    ):
        (
            chemistry,
            family,
            representation,
            curve_type,
        ) = keys

        p = group[
            "median_ood_percentile"
        ].to_numpy(
            dtype=float
        )

        rows.append(
            {
                "chemistry": chemistry,
                "simulation_family": family,
                "representation": representation,
                "curve_type": curve_type,
                "n_experimental_curves": int(
                    len(group)
                ),
                "median_ood_percentile": float(
                    np.median(p)
                ),
                "max_ood_percentile": float(
                    np.max(p)
                ),
                "fraction_gt_0.95": float(
                    np.mean(
                        p > 0.95
                    )
                ),
                "fraction_gt_0.99": float(
                    np.mean(
                        p > 0.99
                    )
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def make_baseline_comparison(
    per_curve: pd.DataFrame,
) -> pd.DataFrame:
    baseline = per_curve.loc[
        per_curve[
            "simulation_family"
        ].eq("baseline_original")
    ].copy()

    revised = per_curve.loc[
        per_curve[
            "simulation_family"
        ].eq("revised")
    ].copy()

    if (
        baseline.empty
        or revised.empty
    ):
        return pd.DataFrame()

    key = [
        "chemistry",
        "curve_id",
        "representation",
    ]

    keep = (
        key
        + [
            "cell_id",
            "curve_type",
            "t_end_over_t_typ",
            "median_ood_percentile",
            "median_distance_over_control_p99",
        ]
    )

    base = baseline[
        keep
    ].rename(
        columns={
            "median_ood_percentile":
                "ood_percentile_baseline",
            "median_distance_over_control_p99":
                "distance_over_p99_baseline",
        }
    )

    revised_keep = (
        key
        + [
            "median_ood_percentile",
            "median_distance_over_control_p99",
        ]
    )

    new = revised[
        revised_keep
    ].rename(
        columns={
            "median_ood_percentile":
                "ood_percentile_revised",
            "median_distance_over_control_p99":
                "distance_over_p99_revised",
        }
    )

    merged = base.merge(
        new,
        on=key,
        how="inner",
        validate="one_to_one",
    )

    merged[
        "ood_percentile_change_revised_minus_baseline"
    ] = (
        merged[
            "ood_percentile_revised"
        ]
        - merged[
            "ood_percentile_baseline"
        ]
    )

    merged[
        "distance_over_p99_change_revised_minus_baseline"
    ] = (
        merged[
            "distance_over_p99_revised"
        ]
        - merged[
            "distance_over_p99_baseline"
        ]
    )

    merged[
        "classification_baseline"
    ] = [
        classify_percentile(x)
        for x in merged[
            "ood_percentile_baseline"
        ]
    ]

    merged[
        "classification_revised"
    ] = [
        classify_percentile(x)
        for x in merged[
            "ood_percentile_revised"
        ]
    ]

    merged[
        "moved_below_0.99"
    ] = (
        (
            merged[
                "ood_percentile_baseline"
            ]
            > 0.99
        )
        & (
            merged[
                "ood_percentile_revised"
            ]
            <= 0.99
        )
    )

    merged[
        "moved_below_0.95"
    ] = (
        (
            merged[
                "ood_percentile_baseline"
            ]
            > 0.95
        )
        & (
            merged[
                "ood_percentile_revised"
            ]
            <= 0.95
        )
    )

    return merged


def parse_chemistries(
    text: str,
) -> list[str]:
    if text.lower() == "all":
        return CHEMISTRIES.copy()

    values = [
        x.strip()
        for x in text.split(",")
        if x.strip()
    ]

    unknown = sorted(
        set(values)
        - set(CHEMISTRIES)
    )

    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown chemistries: {unknown}"
        )

    return values


def parse_override(
    text: str,
) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(
            "Override must be CHEMISTRY=PATH"
        )

    chemistry, path = text.split(
        "=",
        1,
    )
    chemistry = chemistry.strip()
    path = path.strip()

    if chemistry not in CHEMISTRIES:
        raise argparse.ArgumentTypeError(
            f"Unknown chemistry {chemistry!r}"
        )

    return chemistry, Path(path)


def write_workbook(
    path: Path,
    sheets: dict[str, pd.DataFrame],
):
    try:
        from openpyxl.styles import (
            Alignment,
            Font,
            PatternFill,
        )
    except ImportError:
        print(
            "openpyxl is not installed; skipping XLSX output",
            flush=True,
        )
        return

    with pd.ExcelWriter(
        path,
        engine="openpyxl",
    ) as writer:
        for name, frame in sheets.items():
            frame.to_excel(
                writer,
                sheet_name=name[:31],
                index=False,
            )

        workbook = writer.book
        header_fill = PatternFill(
            "solid",
            fgColor="1F4E78",
        )
        header_font = Font(
            color="FFFFFF",
            bold=True,
        )

        for worksheet in workbook.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = (
                worksheet.dimensions
            )

            for cell in worksheet[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(
                    horizontal="center",
                    vertical="center",
                )

            for cells in worksheet.columns:
                letter = (
                    cells[0].column_letter
                )
                max_len = 0

                for cell in cells[:300]:
                    if cell.value is not None:
                        max_len = max(
                            max_len,
                            len(
                                str(
                                    cell.value
                                )
                            ),
                        )

                worksheet.column_dimensions[
                    letter
                ].width = min(
                    max(
                        max_len + 2,
                        10,
                    ),
                    45,
                )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Test experimental curves for OOD against revised full-curve "
            "simulations in the exact 100-D NSF observation representation."
        )
    )

    parser.add_argument(
        "--chemistries",
        type=parse_chemistries,
        default=CHEMISTRIES.copy(),
    )
    parser.add_argument(
        "--simulation-dir",
        type=Path,
        default=DEFAULT_NEW_SIM_DIR,
    )
    parser.add_argument(
        "--baseline-simulation-dir",
        type=Path,
        default=DEFAULT_BASELINE_SIM_DIR,
    )
    parser.add_argument(
        "--experimental-root",
        type=Path,
        default=DEFAULT_EXPERIMENTAL_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--revised-simulation",
        type=parse_override,
        action="append",
        default=[],
        metavar="CHEMISTRY=PATH",
        help=(
            "Override a revised simulation file. May be repeated."
        ),
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help=(
            "Skip comparison against original baseline full-curve datasets."
        ),
    )
    parser.add_argument(
        "--simulation-noise-sd-v",
        type=float,
        default=0.005,
        help=(
            "Gaussian voltage noise added to simulated curves before the "
            "100-D embedding. Default 0.005 V matches generate_simulations.py."
        ),
    )
    parser.add_argument(
        "--splits",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--control-fraction",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261029,
    )

    args = parser.parse_args()

    if args.simulation_noise_sd_v < 0:
        parser.error(
            "--simulation-noise-sd-v must be >= 0"
        )

    if args.splits < 1:
        parser.error(
            "--splits must be >= 1"
        )

    if not (
        0.05
        <= args.control_fraction
        <= 0.5
    ):
        parser.error(
            "--control-fraction must be between 0.05 and 0.5"
        )

    if args.k_neighbors < 1:
        parser.error(
            "--k-neighbors must be >= 1"
        )

    return args


def main():
    args = parse_args()

    revised_overrides = {
        chemistry: path.expanduser()
        for chemistry, path in args.revised_simulation
    }

    simulation_dir = (
        args.simulation_dir.expanduser()
    )
    baseline_dir = (
        args.baseline_simulation_dir.expanduser()
    )
    experimental_root = (
        args.experimental_root.expanduser()
    )
    output_dir = (
        args.output_dir.expanduser()
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_per_curve = []
    all_controls = []
    manifest_rows = []

    print("=" * 88)
    print("All-chemistry revised-prior observation OOD experiment")
    print("=" * 88)
    print(
        "Primary representation: exact 100-D NSF observation "
        "sqrt(t_norm^2 + v_norm^2)"
    )
    print(
        f"Simulation voltage noise: {args.simulation_noise_sd_v:.4g} V"
    )
    print(
        f"Calibration: {args.splits} splits, "
        f"{args.control_fraction:.0%} held-out controls, "
        f"k={args.k_neighbors}"
    )
    print()

    for chemistry_index, chemistry in enumerate(
        args.chemistries
    ):
        print(
            f"[{chemistry}]",
            flush=True,
        )

        experimental_meta, experimental_emb, experimental_files = (
            load_experimental_embeddings(
                chemistry,
                experimental_root,
            )
        )

        print(
            f"  experimental curves: {len(experimental_meta)}",
            flush=True,
        )

        if chemistry in revised_overrides:
            revised_path = revised_overrides[
                chemistry
            ]
            revised_variant = (
                "user_override"
            )
        else:
            (
                revised_path,
                revised_variant,
            ) = resolve_revised_simulation(
                chemistry,
                simulation_dir,
            )

        families = [
            (
                "revised",
                revised_variant,
                revised_path,
            )
        ]

        if not args.no_baseline:
            baseline_path = (
                resolve_baseline_simulation(
                    chemistry,
                    baseline_dir,
                )
            )

            if baseline_path is not None:
                families.insert(
                    0,
                    (
                        "baseline_original",
                        "baseline_original",
                        baseline_path,
                    ),
                )
            else:
                print(
                    "  baseline full-curve file not found; "
                    "baseline comparison skipped",
                    flush=True,
                )

        for family_index, (
            family,
            variant,
            path,
        ) in enumerate(
            families
        ):
            print(
                f"  {family}: {path.name}",
                flush=True,
            )

            curves, usable_mask, simulation_indices = (
                load_simulation_curves(
                    chemistry,
                    path,
                )
            )

            sim_seed = (
                args.seed
                + chemistry_index
                * 10000
                + family_index
                * 1000
            )

            sim_embeddings, kept_indices = (
                embed_simulation_curves(
                    chemistry,
                    curves,
                    simulation_indices,
                    args.simulation_noise_sd_v,
                    sim_seed,
                )
            )

            print(
                f"    embedded simulations: {len(kept_indices)}",
                flush=True,
            )

            manifest_rows.append(
                {
                    "chemistry": chemistry,
                    "simulation_family": family,
                    "simulation_variant": variant,
                    "simulation_file": str(
                        path
                    ),
                    "n_saved_simulations": int(
                        len(
                            usable_mask
                        )
                    ),
                    "n_saved_success_usable": int(
                        usable_mask.sum()
                    ),
                    "n_embedded_simulations": int(
                        len(
                            kept_indices
                        )
                    ),
                    "n_experimental_curves": int(
                        len(
                            experimental_meta
                        )
                    ),
                    "experimental_files": "; ".join(
                        str(p)
                        for p in experimental_files
                    ),
                    "simulation_noise_sd_v": float(
                        args.simulation_noise_sd_v
                    ),
                    "splits": int(
                        args.splits
                    ),
                    "control_fraction": float(
                        args.control_fraction
                    ),
                    "k_neighbors": int(
                        args.k_neighbors
                    ),
                }
            )

            for representation in [
                "nsf100",
                "voltage_shape100",
            ]:
                result, controls = calibrated_ood(
                    sim_embeddings[
                        representation
                    ],
                    experimental_emb[
                        representation
                    ],
                    chemistry=chemistry,
                    family=family,
                    representation=representation,
                    n_splits=args.splits,
                    control_fraction=args.control_fraction,
                    k=args.k_neighbors,
                    seed=(
                        args.seed
                        + chemistry_index
                        * 100
                        + family_index
                        * 10
                        + (
                            0
                            if representation
                            == "nsf100"
                            else 1
                        )
                    ),
                )

                # result already contains chemistry from calibrated_ood().
                # Do not merge a second chemistry column, otherwise pandas
                # renames them chemistry_x / chemistry_y and downstream
                # groupby("chemistry") fails.
                experimental_meta_for_merge = (
                    experimental_meta.reset_index(drop=True)
                    .reset_index(names="experimental_index")
                    .drop(columns=["chemistry"], errors="ignore")
                )

                result = result.merge(
                    experimental_meta_for_merge,
                    on="experimental_index",
                    how="left",
                    validate="one_to_one",
                )

                result[
                    "ood_classification"
                ] = [
                    classify_percentile(
                        x
                    )
                    for x in result[
                        "median_ood_percentile"
                    ]
                ]

                all_per_curve.append(
                    result
                )
                all_controls.append(
                    controls
                )

                median_p = float(
                    np.median(
                        result[
                            "median_ood_percentile"
                        ]
                    )
                )

                frac99 = float(
                    np.mean(
                        result[
                            "median_ood_percentile"
                        ]
                        > 0.99
                    )
                )

                print(
                    f"    {representation}: "
                    f"median OOD percentile={median_p:.4f}; "
                    f">0.99={frac99:.1%}",
                    flush=True,
                )

    per_curve = pd.concat(
        all_per_curve,
        ignore_index=True,
    )
    controls = pd.concat(
        all_controls,
        ignore_index=True,
    )
    manifest = pd.DataFrame(
        manifest_rows
    )

    summary = summarize_per_curve(
        per_curve
    )
    curve_type_summary = (
        summarize_curve_type(
            per_curve
        )
    )
    comparison = (
        make_baseline_comparison(
            per_curve
        )
    )

    # A compact revised-only table puts the main decision criterion first.
    revised_primary = summary.loc[
        summary[
            "simulation_family"
        ].eq("revised")
        & summary[
            "representation"
        ].eq("nsf100")
    ].copy()

    revised_primary = (
        revised_primary.sort_values(
            "median_ood_percentile",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    print()
    print("=" * 88)
    print("REVISED simulation support in the NSF 100-D representation")
    print("=" * 88)
    print(
        revised_primary[
            [
                "chemistry",
                "n_experimental_curves",
                "n_simulation_embeddings",
                "median_ood_percentile",
                "max_ood_percentile",
                "fraction_gt_0.95",
                "fraction_gt_0.99",
                "fraction_gt_0.995",
            ]
        ].to_string(
            index=False
        )
    )

    sheets = {
        "revised_nsf100": revised_primary,
        "summary": summary,
        "curve_type_summary": curve_type_summary,
        "per_curve": per_curve,
        "simulation_controls": controls,
        "baseline_vs_revised": comparison,
        "manifest": manifest,
    }

    workbook_path = (
        output_dir
        / "observation_ood_revised.xlsx"
    )
    write_workbook(
        workbook_path,
        sheets,
    )

    summary.to_csv(
        output_dir
        / "observation_ood_summary.csv",
        index=False,
    )
    curve_type_summary.to_csv(
        output_dir
        / "observation_ood_curve_type_summary.csv",
        index=False,
    )
    per_curve.to_csv(
        output_dir
        / "observation_ood_per_curve.csv",
        index=False,
    )
    controls.to_csv(
        output_dir
        / "observation_ood_simulation_controls.csv",
        index=False,
    )
    comparison.to_csv(
        output_dir
        / "observation_ood_baseline_vs_revised.csv",
        index=False,
    )
    manifest.to_csv(
        output_dir
        / "observation_ood_manifest.csv",
        index=False,
    )

    print()
    print(
        f"Saved analysis to: {output_dir}"
    )
    print(
        f"Workbook: {workbook_path}"
    )


if __name__ == "__main__":
    main()
