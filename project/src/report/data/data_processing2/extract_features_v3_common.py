#!/usr/bin/env python3
"""Shared utilities for v3 experimental feature extraction.

v3 differences from v2:
- Uses the production inverse models trained on the 50k screened simulations.
- Uses the embedding configuration saved with each production model, so
  inference preprocessing exactly matches training (including M1A 2.0--3.6 V).
- Discovers all currently processed datasets, including every pouch subfolder.
- Feature inference is independent of lifetime availability/censoring.
- Pouch source chemistries (PA-b1, PB-b2, ...) are mapped to the corresponding
  production model chemistry while the original source chemistry is retained.
"""

from __future__ import annotations

import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "src" / "simulation" / "parameters").is_dir():
            return parent
    raise RuntimeError("Could not locate project root containing src/simulation/parameters")


PROJECT_ROOT = find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_DATA_DIR = Path("/work3/s214728/battery-predictions/processed_data")

EFC50_TARGET = 50.0
EXPECTED_CURVE_TYPES = ("efc0", "efc50_lower", "efc50_upper")
EXPECTED_LOG10_PARAMETERS = {"D_s_n", "D_s_p", "k_n", "k_p", "R_f"}

# These values are only used for direction and derived stoichiometry features.
# Observation normalization comes from the production model checkpoint/index.
CHEMISTRY_CONFIG = {
    "25R": {"Q_rated_Ah": 2.5, "direction": "charge"},
    "HG2": {"Q_rated_Ah": 3.0, "direction": "charge"},
    "M1A": {"Q_rated_Ah": 1.1, "direction": "charge"},
    "MJ1": {"Q_rated_Ah": 3.5, "direction": "discharge"},
    "PA": {"Q_rated_Ah": 74.273, "direction": "discharge"},
    "PBC": {"Q_rated_Ah": 76.0, "direction": "discharge"},
    "PD": {"Q_rated_Ah": 83.456, "direction": "discharge"},
    "VTC5A": {"Q_rated_Ah": 2.5, "direction": "discharge"},
    "VTC6": {"Q_rated_Ah": 3.0, "direction": "discharge"},
}

TOP_LEVEL_SOURCES = {
    "hg2": "HG2",
    "lg_mj1": "MJ1",
    "m1a": "M1A",
    "samsung_25r": "25R",
    "samsung_mj1": "MJ1",
    "vtc5a": "VTC5A",
    "vtc6": "VTC6",
}

CURVE_REQUIRED_COLUMNS = {
    "cell_id",
    "chemistry",
    "curve_type",
    "time_s",
    "voltage_V",
    "current_A",
    "rpt_efc",
}

METADATA_REQUIRED_COLUMNS = {
    "cell_id",
    "chemistry",
    "efc0",
    "efc50_lower",
    "efc50_upper",
    "weight_lower",
    "weight_upper",
    "direction",
}


@dataclass(frozen=True)
class DataSource:
    name: str
    model_chemistry: str
    source_chemistry: str
    curves: Path
    metadata: Path


def pouch_model_chemistry(folder_name: str) -> str | None:
    if folder_name.startswith("PA-"):
        return "PA"
    if folder_name.startswith("PB-") or folder_name.startswith("PC-"):
        return "PBC"
    if folder_name == "PD" or folder_name.startswith("PD-"):
        return "PD"
    return None


def _single_file(folder: Path, suffix: str) -> Path:
    matches = sorted(folder.glob(f"*{suffix}"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one *{suffix} in {folder}; found {[p.name for p in matches]}"
        )
    return matches[0]


def discover_data_sources(root: Path = PROCESSED_DATA_DIR) -> dict[str, DataSource]:
    """Discover all processed source datasets currently used by the project."""
    sources: dict[str, DataSource] = {}

    for folder_name, model_chemistry in TOP_LEVEL_SOURCES.items():
        folder = root / folder_name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing processed dataset directory: {folder}")
        sources[folder_name] = DataSource(
            name=folder_name,
            model_chemistry=model_chemistry,
            source_chemistry=model_chemistry,
            curves=_single_file(folder, "_all_curves.parquet"),
            metadata=_single_file(folder, "_all_metadata.parquet"),
        )

    pouch_root = root / "pouch_cells"
    if not pouch_root.is_dir():
        raise FileNotFoundError(f"Missing pouch processed-data directory: {pouch_root}")

    recognized = 0
    for folder in sorted(p for p in pouch_root.iterdir() if p.is_dir()):
        model_chemistry = pouch_model_chemistry(folder.name)
        if model_chemistry is None:
            print(f"WARNING: ignoring unrecognized pouch folder: {folder}")
            continue
        sources[folder.name] = DataSource(
            name=folder.name,
            model_chemistry=model_chemistry,
            source_chemistry=folder.name,
            curves=_single_file(folder, "_all_curves.parquet"),
            metadata=_single_file(folder, "_all_metadata.parquet"),
        )
        recognized += 1

    if recognized == 0:
        raise FileNotFoundError(f"No recognized pouch datasets found below {pouch_root}")

    return sources


def require_columns(df: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def load_and_validate_source(source: DataSource) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load a processed source and validate the inference contract.

    Lifetime fields are deliberately not required. Cells without complete RPT
    coverage are returned in ``incomplete_ids`` and skipped by inference rather
    than causing the whole source to fail.
    """
    curves = pd.read_parquet(source.curves)
    metadata = pd.read_parquet(source.metadata)

    require_columns(curves, CURVE_REQUIRED_COLUMNS, f"{source.name} curves")
    require_columns(metadata, METADATA_REQUIRED_COLUMNS, f"{source.name} metadata")

    if curves.empty or metadata.empty:
        raise ValueError(f"{source.name}: empty curves or metadata")
    if metadata["cell_id"].duplicated().any():
        dup = metadata.loc[metadata["cell_id"].duplicated(keep=False), "cell_id"].astype(str).unique()
        raise ValueError(f"{source.name}: duplicate metadata cell_id values: {dup[:10].tolist()}")

    curve_source_chems = set(curves["chemistry"].dropna().astype(str).unique())
    meta_source_chems = set(metadata["chemistry"].dropna().astype(str).unique())
    expected = {source.source_chemistry}
    if curve_source_chems != expected:
        raise ValueError(
            f"{source.name}: curve chemistry values {sorted(curve_source_chems)}; expected {sorted(expected)}"
        )
    if meta_source_chems != expected:
        raise ValueError(
            f"{source.name}: metadata chemistry values {sorted(meta_source_chems)}; expected {sorted(expected)}"
        )

    expected_direction = CHEMISTRY_CONFIG[source.model_chemistry]["direction"]
    directions = set(metadata["direction"].dropna().astype(str).str.lower().unique())
    if directions != {expected_direction}:
        raise ValueError(
            f"{source.name}: expected direction {expected_direction!r}, found {sorted(directions)}"
        )

    # Validate finite curve inputs only where present; per-cell curve completeness
    # is handled below.
    if not np.isfinite(curves[["time_s", "voltage_V"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{source.name}: non-finite time/voltage values in processed curves")

    counts = (
        curves.groupby(["cell_id", "curve_type"], sort=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=EXPECTED_CURVE_TYPES, fill_value=0)
    )
    metadata_ids = metadata["cell_id"].astype(str)
    count_ids = counts.index.astype(str)
    counts = counts.copy()
    counts.index = count_ids
    complete = set(counts.index[(counts > 0).all(axis=1)])
    incomplete_ids = sorted(set(metadata_ids) - complete)

    # Validate EFC interpolation metadata for cells that can actually be inferred.
    m = metadata.loc[metadata["cell_id"].astype(str).isin(complete)].copy()
    if not m.empty:
        numeric = m[["efc0", "efc50_lower", "efc50_upper", "weight_lower", "weight_upper"]].apply(
            pd.to_numeric, errors="coerce"
        )
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"{source.name}: NaN/Inf in EFC interpolation metadata")
        if not np.allclose(numeric["efc0"].to_numpy(), 0.0, atol=1e-8):
            raise ValueError(f"{source.name}: efc0 metadata must be zero")
        lo = numeric["efc50_lower"].to_numpy()
        hi = numeric["efc50_upper"].to_numpy()
        wl = numeric["weight_lower"].to_numpy()
        wu = numeric["weight_upper"].to_numpy()
        if np.any(hi <= lo) or np.any(lo > EFC50_TARGET) or np.any(hi < EFC50_TARGET):
            raise ValueError(f"{source.name}: invalid EFC50 bracketing metadata")
        if np.any((wl < 0) | (wl > 1)) or np.any((wu < 0) | (wu > 1)):
            raise ValueError(f"{source.name}: EFC50 interpolation weights outside [0,1]")
        if not np.allclose(wl + wu, 1.0, atol=1e-8):
            raise ValueError(f"{source.name}: EFC50 interpolation weights do not sum to 1")
        expected_wu = (EFC50_TARGET - lo) / (hi - lo)
        if not np.allclose(wu, expected_wu, atol=1e-7, rtol=1e-7):
            raise ValueError(f"{source.name}: weight_upper disagrees with EFC50 bracket formula")

    print(
        f"Validated {source.name}: model={source.model_chemistry}, "
        f"cells={len(metadata)}, complete_RPT_cells={len(complete)}, "
        f"incomplete_RPT_cells={len(incomplete_ids)}, curve_points={len(curves):,}"
    )
    return curves, metadata, incomplete_ids


def validate_embedding_config(chemistry: str, embedding: dict) -> dict:
    required = {"V_cut_lb", "V_cut_ub", "t_typ_s"}
    missing = required - set(embedding)
    if missing:
        raise ValueError(f"{chemistry}: production model embedding metadata missing {sorted(missing)}")

    config = dict(embedding)
    for key in required:
        config[key] = float(config[key])
    if not (config["V_cut_ub"] > config["V_cut_lb"] and config["t_typ_s"] > 0):
        raise ValueError(f"{chemistry}: invalid saved embedding config: {config}")
    if chemistry == "M1A" and not math.isclose(config["V_cut_ub"], 3.6, abs_tol=1e-12):
        raise ValueError(
            f"M1A production model does not record corrected 3.6 V normalization; "
            f"found V_cut_ub={config['V_cut_ub']}"
        )
    return config


def make_observation(voltage: np.ndarray, time: np.ndarray, embedding: dict) -> np.ndarray:
    """Create the exact deterministic 100-D observation used at inference time."""
    voltage = np.asarray(voltage, dtype=float)
    time = np.asarray(time, dtype=float)
    mask = np.isfinite(voltage) & np.isfinite(time)
    voltage = voltage[mask]
    time = time[mask]

    order = np.argsort(time)
    voltage = voltage[order]
    time = time[order]
    time, unique_idx = np.unique(time, return_index=True)
    voltage = voltage[unique_idx]
    if len(time) < 2 or time[-1] <= time[0]:
        raise ValueError("curve has insufficient valid unique time points")

    time = time - time[0]
    t_interp = np.linspace(0.0, time[-1], 100)
    v_interp = np.interp(t_interp, time, voltage)
    v_low = float(embedding["V_cut_lb"])
    v_high = float(embedding["V_cut_ub"])
    t_typ = float(embedding["t_typ_s"])

    x = np.sqrt((t_interp / t_typ) ** 2 + ((v_interp - v_low) / (v_high - v_low)) ** 2)
    if x.shape != (100,) or not np.isfinite(x).all():
        raise ValueError("observation preprocessing produced invalid 100-D embedding")
    return x.astype(np.float32)


def parameter_module(chemistry: str):
    return importlib.import_module(f"src.simulation.parameters.parameter_{chemistry}")


def validate_parameter_layout(chemistry: str, names: list[str], flags: list[int | bool]) -> None:
    if len(names) != 11 or len(flags) != 11:
        raise ValueError(f"{chemistry}: expected 11 parameters")
    log_names = {name.split(" [", 1)[0] for name, flag in zip(names, flags) if bool(flag)}
    if log_names != EXPECTED_LOG10_PARAMETERS:
        raise ValueError(
            f"{chemistry}: log parameter flags {sorted(log_names)} != expected {sorted(EXPECTED_LOG10_PARAMETERS)}"
        )


def safe_metadata_value(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def base_result_row(
    metadata_row: pd.Series,
    source: DataSource,
    curve_type: str,
) -> dict:
    """Copy all source metadata, then add explicit v3 provenance/model fields."""
    row = {str(k): safe_metadata_value(v) for k, v in metadata_row.to_dict().items()}
    row["source_chemistry"] = str(metadata_row.get("chemistry", source.source_chemistry))
    row["chemistry"] = source.model_chemistry
    row["source_family"] = source.name
    row["curve_type"] = curve_type
    row["inference_version"] = "v3_production_50k"
    return row


def theta_to_result_columns(
    row: dict,
    names: list[str],
    flags: list[int | bool],
    prior_min: np.ndarray,
    prior_max: np.ndarray,
    theta: np.ndarray,
) -> dict:
    theta = np.asarray(theta, dtype=float)
    prior_min = np.asarray(prior_min, dtype=float)
    prior_max = np.asarray(prior_max, dtype=float)
    normalized = (theta - prior_min) / (prior_max - prior_min)

    for j, (name, flag) in enumerate(zip(names, flags)):
        theta_value = float(theta[j])
        physical = float(10.0 ** theta_value if bool(flag) else theta_value)
        row[f"{name}_normalized"] = float(normalized[j])
        row[f"{name}_physical"] = physical
        row[f"{name}_feature"] = theta_value
    return row


def add_derived_features(results: pd.DataFrame) -> pd.DataFrame:
    """Add the five canonical stoichiometry/offset features from the v2 logic."""
    if results.empty:
        return results

    required = {
        "chemistry",
        "theta_n_init_physical",
        "theta_p_init_physical",
        "eps_s_n_physical",
        "eps_s_p_physical",
    }
    missing = sorted(required - set(results.columns))
    if missing:
        raise ValueError(f"Cannot calculate derived features; missing columns: {missing}")

    results = results.copy()
    for column in (
        "theta_h_n_physical",
        "theta_l_n_physical",
        "theta_h_p_physical",
        "theta_l_p_physical",
        "theta_off_physical",
    ):
        results[column] = np.nan

    F_DEFAULT = 96485.0
    for chemistry in results["chemistry"].dropna().astype(str).unique():
        if chemistry not in CHEMISTRY_CONFIG:
            raise ValueError(f"Unsupported model chemistry in result: {chemistry}")
        mask = results["chemistry"].astype(str) == chemistry
        direction = CHEMISTRY_CONFIG[chemistry]["direction"]
        q_nom_ah = float(CHEMISTRY_CONFIG[chemistry]["Q_rated_Ah"])
        module = parameter_module(chemistry)

        def get_parameter(name: str, *aliases: str) -> float:
            for candidate in (name, *aliases):
                if hasattr(module, candidate):
                    return float(getattr(module, candidate))
            raise AttributeError(f"{chemistry}: parameter module lacks {name!r}/{aliases!r}")

        area = get_parameter("area", "electrode_area")
        L_n = get_parameter("L_n", "L_negative")
        L_p = get_parameter("L_p", "L_positive")
        Cs_max_n = get_parameter("Cs_max_n", "c_s_max_n")
        Cs_max_p = get_parameter("Cs_max_p", "c_s_max_p")
        F = get_parameter("F") if hasattr(module, "F") else F_DEFAULT
        Q_As = q_nom_ah * 3600.0

        en = results.loc[mask, "eps_s_n_physical"].to_numpy(dtype=float)
        ep = results.loc[mask, "eps_s_p_physical"].to_numpy(dtype=float)
        theta_n = results.loc[mask, "theta_n_init_physical"].to_numpy(dtype=float)
        theta_p = results.loc[mask, "theta_p_init_physical"].to_numpy(dtype=float)
        invalid_conditions = []
        if np.any(~np.isfinite(en)):
            invalid_conditions.append("eps_s_n_physical contains non-finite values")
        if np.any(~np.isfinite(ep)):
            invalid_conditions.append("eps_s_p_physical contains non-finite values")
        if np.any(np.isclose(en, 0.0)):
            invalid_conditions.append("eps_s_n_physical contains values too close to zero")
        if np.any(np.isclose(ep, 0.0)):
            invalid_conditions.append("eps_s_p_physical contains values too close to zero")
        if invalid_conditions:
            raise ValueError(
                f"{chemistry}: invalid inferred active-material fractions: "
                + "; ".join(invalid_conditions)
            )

        delta_n = Q_As / (L_n * area * Cs_max_n * en * F)
        delta_p = Q_As / (L_p * area * Cs_max_p * ep * F)

        if direction == "charge":
            theta_l_n = theta_n
            theta_l_p = theta_p
            theta_h_n = theta_l_n + delta_n
            theta_h_p = theta_l_p - delta_p
        elif direction == "discharge":
            theta_h_n = theta_n
            theta_h_p = theta_p
            theta_l_n = theta_h_n - delta_n
            theta_l_p = theta_h_p + delta_p
        else:
            raise ValueError(f"Unsupported direction {direction!r} for {chemistry}")

        theta_off = theta_l_p + theta_l_n * (L_n * Cs_max_n * en / (L_p * Cs_max_p * ep))
        results.loc[mask, "theta_h_n_physical"] = theta_h_n
        results.loc[mask, "theta_l_n_physical"] = theta_l_n
        results.loc[mask, "theta_h_p_physical"] = theta_h_p
        results.loc[mask, "theta_l_p_physical"] = theta_l_p
        results.loc[mask, "theta_off_physical"] = theta_off

    for name in ("theta_h_n", "theta_l_n", "theta_h_p", "theta_l_p", "theta_off"):
        results[f"{name}_feature"] = results[f"{name}_physical"]
    return results


def grouped_curves(curves: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    return {
        (str(cell_id), str(curve_type)): group
        for (cell_id, curve_type), group in curves.groupby(["cell_id", "curve_type"], sort=False)
    }


def iter_complete_metadata(metadata: pd.DataFrame, grouped: dict) -> Iterable[tuple[str, pd.Series]]:
    for _, row in metadata.iterrows():
        cell_id = str(row["cell_id"])
        if all((cell_id, curve_type) in grouped for curve_type in EXPECTED_CURVE_TYPES):
            yield cell_id, row


def print_result_summary(results: pd.DataFrame, failures: pd.DataFrame | None = None) -> None:
    if results.empty:
        print("No inferred rows")
        return
    print("\nProcessed cells by source/model chemistry/stage:")
    print(
        results.groupby(["source_family", "chemistry", "curve_type"], sort=False)["cell_id"]
        .nunique()
        .to_string()
    )
    if failures is not None and not failures.empty:
        print(f"\nInference/skipped-cell records: {len(failures)}")
        print(failures.groupby(["source_family", "status"]).size().to_string())
    else:
        print("\nInference/skipped-cell records: 0")
