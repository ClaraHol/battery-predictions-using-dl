#!/usr/bin/env python3
"""Extract the exact 100-D v3 encoded observations for experimental curves.

This is an inference-stage analogue of extract_features_mlpv3.py / nsfv3.py,
but performs no learned inference.  Each processed experimental curve is mapped
only through the exact chemistry-specific 100-D observation transform used by
the production inferencers.

For every complete cell:
  - encode EFC0, EFC50-lower, EFC50-upper;
  - interpolate the encoded EFC50 state with the existing EFC weights;
  - save two rows per cell (efc0, efc50) with obs001_feature ... obs100_feature.

No lifetime filtering is performed here.  Downstream analyses decide which
labels are usable.  The output layout intentionally follows the v3 inference
CSV convention so the same metadata and cell IDs can be used downstream.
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
    make_observation,
    validate_embedding_config,
)

MLP_MODEL_ROOT = PROJECT_ROOT / "models" / "MLP_models" / "production"
NSF_MODEL_ROOT = PROJECT_ROOT / "models" / "SBI_models" / "production"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "inference_results" / "raw_v1"
N_OBS = 100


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
            f"{chemistry}: no production MLP/NSF metadata found for v3 embedding"
        )
    if mlp is not None and nsf is not None and not _configs_match(mlp, nsf):
        raise ValueError(
            f"{chemistry}: production MLP and NSF embedding configs differ; "
            "refusing to choose one silently"
        )
    embedding = mlp if mlp is not None else nsf
    source = "MLP checkpoint" if mlp is not None else "NSF training index"
    print(
        f"Loaded {chemistry} embedding from {source}: "
        f"V=[{embedding['V_cut_lb']}, {embedding['V_cut_ub']}] V, "
        f"t_typ={embedding['t_typ_s']:.3f} s"
    )
    return embedding


def encode_curve(curve: pd.DataFrame, embedding: dict) -> np.ndarray:
    obs = make_observation(
        curve["voltage_V"].to_numpy(),
        curve["time_s"].to_numpy(),
        embedding,
    )
    obs = np.asarray(obs, dtype=float)
    if obs.shape != (N_OBS,):
        raise ValueError(f"Expected {N_OBS}-D observation, got {obs.shape}")
    if not np.isfinite(obs).all():
        raise ValueError("Encoded observation contains non-finite values")
    return obs


def add_observation_columns(row: dict, obs: np.ndarray) -> None:
    obs = np.asarray(obs, dtype=float)
    if obs.shape != (N_OBS,) or not np.isfinite(obs).all():
        raise ValueError(f"Invalid observation vector: shape={obs.shape}")
    for i, value in enumerate(obs, start=1):
        row[f"obs{i:03d}_feature"] = float(value)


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
            obs0 = encode_curve(grouped[(cell_id, "efc0")], embedding)
            obs_lo = encode_curve(grouped[(cell_id, "efc50_lower")], embedding)
            obs_hi = encode_curve(grouped[(cell_id, "efc50_upper")], embedding)

            wl = float(meta["weight_lower"])
            wu = float(meta["weight_upper"])
            if not np.isfinite([wl, wu]).all():
                raise ValueError(f"Non-finite interpolation weights: {wl}, {wu}")
            if not np.isclose(wl + wu, 1.0, rtol=1e-6, atol=1e-6):
                raise ValueError(f"Interpolation weights do not sum to one: {wl} + {wu}")

            obs50 = wl * obs_lo + wu * obs_hi

            for curve_type, obs in (("efc0", obs0), ("efc50", obs50)):
                row = base_result_row(meta, source, curve_type)
                row["inference_version"] = "raw_v1_encoded100"
                row["model_type"] = "RAW100"
                row["model_file"] = "none"
                row["observation_dimension"] = N_OBS
                add_observation_columns(row, obs)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        help="Process only this source. May be repeated. Default: all discovered sources.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--list-sources", action="store_true")
    return parser.parse_args()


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
        print(f"\n{'=' * 80}\nSource {name} -> raw encoded observation\n{'=' * 80}")
        result, failures = process_source(source, embeddings[source.model_chemistry])
        if not result.empty:
            source_out = output_dir / f"experimental_inference_raw100_{name}.csv"
            result.to_csv(source_out, index=False)
            print(f"Saved {len(result)} rows -> {source_out}")
            all_results.append(result)
        if not failures.empty:
            all_failures.append(failures)

    if not all_results:
        raise RuntimeError("No cells produced raw 100-D encoded observations")

    combined = pd.concat(all_results, ignore_index=True, sort=False)
    combined_path = output_dir / "experimental_inference_raw100_all.csv"
    combined.to_csv(combined_path, index=False)

    failure_df = (
        pd.concat(all_failures, ignore_index=True)
        if all_failures
        else pd.DataFrame(columns=["source_family", "chemistry", "cell_id", "status", "reason"])
    )
    failure_path = output_dir / "experimental_inference_raw100_failures.csv"
    failure_df.to_csv(failure_path, index=False)

    print(f"\nCombined raw observation output: {combined_path}")
    print(f"Failure/skip audit:              {failure_path}")
    n_cells = combined["cell_id"].astype(str).nunique()
    print(f"Saved {len(combined)} rows for {n_cells} unique cells")
    if len(failure_df):
        print("Failure/skip counts:")
        print(failure_df["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
