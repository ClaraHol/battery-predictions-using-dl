#!/usr/bin/env python3
"""Extract a near-lossless 101-D voltage+duration representation per experimental curve.

This is an inference-stage analogue of extract_features_rawv1.py, but it does
NOT apply the paper's information-destroying radial voltage/time embedding

    sqrt((t/t_typ)^2 + ((V-Vmin)/(Vmax-Vmin))^2).

Instead, each selected experimental curve is represented by:

    [v_norm(s_1), ..., v_norm(s_100), duration_s / t_typ]       # 101 D

where s_i are 100 uniformly spaced RELATIVE times on [0, 1].  Because the
relative-time locations are fixed and the normalized final duration is retained,
the normalized time coordinate at every sample can be reconstructed as
s_i * duration_norm.  Thus the representation preserves the voltage trajectory
and total duration after the same 100-point interpolation used by the project.

For every complete cell:
  - encode EFC0, EFC50-lower and EFC50-upper;
  - linearly interpolate the 101-D EFC50 state with the existing EFC weights;
  - save two rows per cell (efc0, efc50), matching the v3 inference CSV layout.

No lifetime filtering is performed here.  The downstream comparison benchmark
intersects this file with MLP, NSF, PCA and paper-embedded raw representations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extract_features_v3_common import (
    PROJECT_ROOT,
    DataSource,
    base_result_row,
    discover_data_sources,
    grouped_curves,
    iter_complete_metadata,
    load_and_validate_source,
    validate_embedding_config,
)

MLP_MODEL_ROOT = PROJECT_ROOT / "models" / "MLP_models" / "production"
NSF_MODEL_ROOT = PROJECT_ROOT / "models" / "SBI_models" / "production"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "inference_results" / "voltage_duration_v1"
N_VOLTAGE = 100
RELATIVE_TIME = np.linspace(0.0, 1.0, N_VOLTAGE)


def torch_load_compat(path: Path, *, weights_only: bool):
    try:
        return torch.load(path, map_location="cpu", weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _embedding_from_mlp(chemistry: str) -> dict | None:
    path = MLP_MODEL_ROOT / chemistry / f"mlp_{chemistry}_production.pt"
    if not path.is_file():
        return None
    checkpoint = torch_load_compat(path, weights_only=True)
    if "embedding_config" not in checkpoint:
        raise KeyError(f"{chemistry}: MLP checkpoint has no embedding_config: {path}")
    return validate_embedding_config(chemistry, checkpoint["embedding_config"])


def _embedding_from_nsf(chemistry: str) -> dict | None:
    path = NSF_MODEL_ROOT / chemistry / f"training_data_index_{chemistry}_production.pt"
    if not path.is_file():
        return None
    index = torch_load_compat(path, weights_only=False)
    if "embedding_config" not in index:
        raise KeyError(f"{chemistry}: NSF training index has no embedding_config: {path}")
    return validate_embedding_config(chemistry, index["embedding_config"])


def _configs_match(a: dict, b: dict) -> bool:
    keys = sorted(set(a) | set(b))
    for key in keys:
        if key not in a or key not in b:
            return False
        va, vb = a[key], b[key]
        if isinstance(va, (int, float, np.number)) and isinstance(vb, (int, float, np.number)):
            if not np.isclose(float(va), float(vb), rtol=1e-10, atol=1e-12):
                return False
        elif va != vb:
            return False
    return True


def load_embedding(chemistry: str) -> dict:
    mlp = _embedding_from_mlp(chemistry)
    nsf = _embedding_from_nsf(chemistry)
    if mlp is None and nsf is None:
        raise FileNotFoundError(
            f"{chemistry}: no production MLP/NSF metadata found for normalization"
        )
    if mlp is not None and nsf is not None and not _configs_match(mlp, nsf):
        raise ValueError(
            f"{chemistry}: production MLP and NSF embedding configs differ; "
            "refusing to choose one silently"
        )
    embedding = mlp if mlp is not None else nsf
    source = "MLP checkpoint" if mlp is not None else "NSF training index"
    print(
        f"Loaded {chemistry} normalization from {source}: "
        f"V=[{embedding['V_cut_lb']}, {embedding['V_cut_ub']}] V, "
        f"t_typ={embedding['t_typ_s']:.3f} s"
    )
    return embedding


def encode_curve(curve: pd.DataFrame, embedding: dict) -> tuple[np.ndarray, float]:
    """Return 100 normalized voltages at uniform relative time + normalized duration."""
    time = pd.to_numeric(curve["time_s"], errors="coerce").to_numpy(float)
    voltage = pd.to_numeric(curve["voltage_V"], errors="coerce").to_numpy(float)
    finite = np.isfinite(time) & np.isfinite(voltage)
    time, voltage = time[finite], voltage[finite]
    if len(time) < 2:
        raise ValueError("Curve has fewer than two finite time/voltage samples")

    order = np.argsort(time, kind="stable")
    time, voltage = time[order], voltage[order]

    # Collapse duplicate timestamps by averaging voltage.  This makes the
    # interpolation deterministic and avoids arbitrary duplicate selection.
    tmp = pd.DataFrame({"time": time, "voltage": voltage})
    tmp = tmp.groupby("time", sort=True, as_index=False)["voltage"].mean()
    time = tmp["time"].to_numpy(float)
    voltage = tmp["voltage"].to_numpy(float)
    if len(time) < 2:
        raise ValueError("Curve has fewer than two unique timestamps")

    time = time - time[0]
    duration_s = float(time[-1])
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError(f"Invalid curve duration {duration_s}")

    relative = time / duration_s
    v_interp = np.interp(RELATIVE_TIME, relative, voltage)

    v_lb = float(embedding["V_cut_lb"])
    v_ub = float(embedding["V_cut_ub"])
    t_typ = float(embedding["t_typ_s"])
    if not (np.isfinite(v_lb) and np.isfinite(v_ub) and v_ub > v_lb):
        raise ValueError(f"Invalid voltage normalization bounds [{v_lb}, {v_ub}]")
    if not np.isfinite(t_typ) or t_typ <= 0:
        raise ValueError(f"Invalid t_typ {t_typ}")

    v_norm = (v_interp - v_lb) / (v_ub - v_lb)
    duration_norm = duration_s / t_typ
    state = np.concatenate([v_norm, [duration_norm]])
    if state.shape != (N_VOLTAGE + 1,) or not np.isfinite(state).all():
        raise ValueError(f"Invalid 101-D voltage+duration state: {state.shape}")
    return state, duration_s


def add_state_columns(row: dict, state: np.ndarray, duration_s: float) -> None:
    state = np.asarray(state, float)
    if state.shape != (N_VOLTAGE + 1,) or not np.isfinite(state).all():
        raise ValueError(f"Invalid state vector {state.shape}")
    for i, value in enumerate(state[:N_VOLTAGE], start=1):
        row[f"voltage{i:03d}_feature"] = float(value)
    row["duration_norm_feature"] = float(state[-1])
    row["curve_duration_s"] = float(duration_s)


def process_source(source: DataSource, embedding: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, metadata, incomplete_ids = load_and_validate_source(source)
    grouped = grouped_curves(curves)
    rows: list[dict] = []
    failures: list[dict] = [
        {
            "source_family": source.name,
            "chemistry": source.model_chemistry,
            "cell_id": cell_id,
            "status": "incomplete_rpt_curves",
            "reason": "missing one or more of efc0/efc50_lower/efc50_upper",
        }
        for cell_id in incomplete_ids
    ]

    for cell_id, meta in iter_complete_metadata(metadata, grouped):
        try:
            state0, duration0 = encode_curve(grouped[(cell_id, "efc0")], embedding)
            state_lo, duration_lo = encode_curve(grouped[(cell_id, "efc50_lower")], embedding)
            state_hi, duration_hi = encode_curve(grouped[(cell_id, "efc50_upper")], embedding)

            wl = float(meta["weight_lower"])
            wu = float(meta["weight_upper"])
            if not np.isfinite([wl, wu]).all():
                raise ValueError(f"Non-finite EFC50 interpolation weights: {wl}, {wu}")
            if not np.isclose(wl + wu, 1.0, rtol=1e-6, atol=1e-6):
                raise ValueError(f"EFC50 interpolation weights do not sum to one: {wl} + {wu}")

            state50 = wl * state_lo + wu * state_hi
            duration50 = wl * duration_lo + wu * duration_hi

            for curve_type, state, duration_s in (
                ("efc0", state0, duration0),
                ("efc50", state50, duration50),
            ):
                row = base_result_row(meta, source, curve_type)
                row["inference_version"] = "voltage_duration_v1"
                row["model_type"] = "VOLTAGE_DURATION_101"
                row["model_file"] = "none"
                row["observation_dimension"] = N_VOLTAGE + 1
                row["relative_time_grid"] = "linspace_0_1_100"
                add_state_columns(row, state, duration_s)
                rows.append(row)
        except Exception as exc:
            failures.append(
                {
                    "source_family": source.name,
                    "chemistry": source.model_chemistry,
                    "cell_id": cell_id,
                    "status": "encoding_failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"Skipping {source.name} / {cell_id}: {type(exc).__name__}: {exc}")

    return pd.DataFrame(rows), pd.DataFrame(failures)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        action="append",
        help="Process only this source. May be repeated. Default: all discovered sources.",
    )
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--list-sources", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sources = discover_data_sources()
    if args.list_sources:
        for name, src in sources.items():
            print(f"{name:12s} -> {src.model_chemistry:5s}  {src.curves.name}")
        return

    selected_names = args.source if args.source else list(sources)
    unknown = [name for name in selected_names if name not in sources]
    if unknown:
        raise ValueError(f"Unknown sources {unknown}; available={list(sources)}")

    needed_chems = sorted({sources[name].model_chemistry for name in selected_names})
    embeddings = {chem: load_embedding(chem) for chem in needed_chems}

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: list[pd.DataFrame] = []
    all_failures: list[pd.DataFrame] = []

    for name in selected_names:
        source = sources[name]
        print(f"\n{'=' * 80}\nSource {name} -> voltage+duration representation\n{'=' * 80}")
        result, failures = process_source(source, embeddings[source.model_chemistry])
        if not result.empty:
            source_out = output_dir / f"experimental_inference_voltage_duration101_{name}.csv"
            result.to_csv(source_out, index=False)
            print(f"Saved {len(result)} rows -> {source_out}")
            all_results.append(result)
        if not failures.empty:
            all_failures.append(failures)

    if not all_results:
        raise RuntimeError("No cells produced voltage+duration observations")

    combined = pd.concat(all_results, ignore_index=True, sort=False)
    combined_path = output_dir / "experimental_inference_voltage_duration101_all.csv"
    combined.to_csv(combined_path, index=False)

    failure_df = (
        pd.concat(all_failures, ignore_index=True)
        if all_failures
        else pd.DataFrame(columns=["source_family", "chemistry", "cell_id", "status", "reason"])
    )
    failure_path = output_dir / "experimental_inference_voltage_duration101_failures.csv"
    failure_df.to_csv(failure_path, index=False)

    print(f"\nCombined voltage+duration output: {combined_path}")
    print(f"Failure/skip audit:                {failure_path}")
    print(f"Saved {len(combined)} rows for {combined['cell_id'].astype(str).nunique()} unique cells")
    if len(failure_df):
        print("Failure/skip counts:")
        print(failure_df["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
