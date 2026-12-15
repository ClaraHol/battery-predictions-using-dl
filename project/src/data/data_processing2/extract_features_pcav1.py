#!/usr/bin/env python3
"""Extract experimental features using a global PCA of the 100-D v3 encoding.

This is a drop-in *inference-stage* analogue of extract_features_mlpv3.py and
extract_features_nsfv3.py.  It uses exactly the same processed experimental
curves and the same chemistry-specific 100-D observation transform, but
replaces the learned inverse model with one global unsupervised PCA.

Workflow
--------
1. Discover the same processed data sources as the v3 MLP/NSF extractors.
2. Convert EFC0, EFC50-lower and EFC50-upper curves to the exact 100-D
   observation representation used during production inference.
3. Construct each cell's encoded EFC50 state by the existing lower/upper EFC
   interpolation weights.
4. Fit one global 14-component PCA to the balanced set of observable states
   [EFC0, interpolated EFC50] from all selected cells.  No lifetime labels are
   used by PCA.
5. Save two rows per cell (efc0 and efc50), matching the v3 inference CSV
   structure.  The 14 PCA state coordinates are stored as:
       pc01_feature, ..., pc14_feature

The downstream Oracle can therefore construct the intended 28-D representation
as:
    [PC(EFC0), abs(PC(EFC50) - PC(EFC0))]

The PCA basis is deliberately GLOBAL across the selected experimental cells.
This matches the project's transductive setting: experimental observations are
available at prediction time, while lifetime labels remain hidden.

PCA fitting uses EFC0 and interpolated EFC50 once per cell rather than all three
raw bracketing observations.  This avoids giving the EFC50 region twice the
weight of EFC0 solely because it is represented by lower/upper bracketing RPTs.
Because PCA is affine and the EFC interpolation weights sum to one, projecting
an interpolated encoded state is equivalent to interpolating projected scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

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


N_COMPONENTS = 14
MLP_MODEL_ROOT = PROJECT_ROOT / "models" / "MLP_models" / "production"
NSF_MODEL_ROOT = PROJECT_ROOT / "models" / "SBI_models" / "production"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "inference_results" / "pca_v1"
PCA_MODEL_FILENAME = "encoded_observation_pca14.npz"
PCA_METADATA_FILENAME = "encoded_observation_pca14_metadata.json"
PCA_VARIANCE_FILENAME = "encoded_observation_pca14_explained_variance.csv"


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


def _embedding_configs_match(a: dict, b: dict) -> bool:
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
    """Load the exact v3 observation embedding without loading an inverse model."""
    mlp = _embedding_from_mlp(chemistry)
    nsf = _embedding_from_nsf(chemistry)

    if mlp is None and nsf is None:
        raise FileNotFoundError(
            f"{chemistry}: could not find production MLP or NSF metadata from which "
            "to recover the exact v3 embedding config"
        )
    if mlp is not None and nsf is not None and not _embedding_configs_match(mlp, nsf):
        raise ValueError(
            f"{chemistry}: MLP and NSF production embedding configs differ; "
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
    if obs.shape != (100,):
        raise ValueError(f"Expected 100-D encoded observation, got {obs.shape}")
    if not np.isfinite(obs).all():
        raise ValueError("Encoded observation contains non-finite values")
    return obs


def build_source_records(
    source: DataSource,
    embedding: dict,
) -> tuple[list[dict], pd.DataFrame]:
    """Encode complete cells from one source and retain only compact state data."""
    curves, metadata, incomplete_ids = load_and_validate_source(source)
    grouped = grouped_curves(curves)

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

    records: list[dict] = []
    for cell_id, meta in iter_complete_metadata(metadata, grouped):
        try:
            obs0 = encode_curve(grouped[(cell_id, "efc0")], embedding)
            obs_lo = encode_curve(grouped[(cell_id, "efc50_lower")], embedding)
            obs_hi = encode_curve(grouped[(cell_id, "efc50_upper")], embedding)

            wl = float(meta["weight_lower"])
            wu = float(meta["weight_upper"])
            if not np.isfinite([wl, wu]).all():
                raise ValueError(f"Non-finite EFC50 interpolation weights: {wl}, {wu}")
            if not np.isclose(wl + wu, 1.0, rtol=1e-6, atol=1e-6):
                raise ValueError(f"EFC50 interpolation weights do not sum to one: {wl} + {wu}")

            # Linear interpolation on the encoded observation.  Once PCA is fitted,
            # this is exactly equivalent to interpolating the PCA scores.
            obs50 = wl * obs_lo + wu * obs_hi

            records.append(
                {
                    "cell_id": cell_id,
                    "meta": meta.copy(),
                    "obs0": obs0,
                    "obs50": obs50,
                    "obs_lo": obs_lo,
                    "obs_hi": obs_hi,
                    "weight_lower": wl,
                    "weight_upper": wu,
                }
            )
        except Exception as exc:
            failures.append(
                {
                    "source_family": source.name,
                    "chemistry": source.model_chemistry,
                    "cell_id": cell_id,
                    "status": "embedding_failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"Skipping {source.name} / {cell_id}: {type(exc).__name__}: {exc}")

    return records, pd.DataFrame(failures)


def fit_global_pca(records_by_source: dict[str, list[dict]]) -> tuple[PCA, np.ndarray]:
    states: list[np.ndarray] = []
    for records in records_by_source.values():
        for rec in records:
            states.append(rec["obs0"])
            states.append(rec["obs50"])

    if len(states) < N_COMPONENTS:
        raise RuntimeError(
            f"Only {len(states)} encoded states available; cannot fit PCA({N_COMPONENTS})"
        )

    x = np.asarray(states, dtype=float)
    if x.ndim != 2 or x.shape[1] != 100:
        raise ValueError(f"Unexpected PCA training matrix shape: {x.shape}")

    pca = PCA(n_components=N_COMPONENTS, svd_solver="full")
    pca.fit(x)
    return pca, x


def add_pca_columns(row: dict, scores: np.ndarray) -> None:
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (N_COMPONENTS,) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid PCA score vector shape/values: {scores.shape}")
    for i, value in enumerate(scores, start=1):
        row[f"pc{i:02d}_feature"] = float(value)


def format_source_results(
    source: DataSource,
    records: list[dict],
    pca: PCA,
) -> pd.DataFrame:
    rows: list[dict] = []
    for rec in records:
        meta = rec["meta"]
        pc0 = pca.transform(rec["obs0"][None, :])[0]

        # Keep the implementation explicitly parallel to MLP/NSF inference:
        # infer/project the lower and upper observations, then interpolate the
        # inferred state to EFC50.  For PCA this equals transform(obs50).
        pc_lo = pca.transform(rec["obs_lo"][None, :])[0]
        pc_hi = pca.transform(rec["obs_hi"][None, :])[0]
        pc50 = rec["weight_lower"] * pc_lo + rec["weight_upper"] * pc_hi

        direct_pc50 = pca.transform(rec["obs50"][None, :])[0]
        if not np.allclose(pc50, direct_pc50, rtol=1e-9, atol=1e-10):
            raise RuntimeError(
                f"{source.name}/{rec['cell_id']}: PCA interpolation consistency check failed"
            )

        for curve_type, scores in (("efc0", pc0), ("efc50", pc50)):
            row = base_result_row(meta, source, curve_type)
            row["inference_version"] = "pca_v1_global14"
            row["model_type"] = "PCA14"
            row["model_file"] = PCA_MODEL_FILENAME
            row["pca_n_components"] = N_COMPONENTS
            add_pca_columns(row, scores)
            rows.append(row)

    return pd.DataFrame(rows)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save_pca_artifacts(
    output_dir: Path,
    pca: PCA,
    fit_matrix: np.ndarray,
    selected_names: list[str],
    records_by_source: dict[str, list[dict]],
    embeddings: dict[str, dict],
) -> None:
    np.savez(
        output_dir / PCA_MODEL_FILENAME,
        components=pca.components_,
        mean=pca.mean_,
        explained_variance=pca.explained_variance_,
        explained_variance_ratio=pca.explained_variance_ratio_,
        singular_values=pca.singular_values_,
        n_components=np.asarray([N_COMPONENTS], dtype=int),
        n_features_in=np.asarray([pca.n_features_in_], dtype=int),
    )

    variance = pd.DataFrame(
        {
            "component": np.arange(1, N_COMPONENTS + 1),
            "explained_variance": pca.explained_variance_,
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance_ratio": np.cumsum(
                pca.explained_variance_ratio_
            ),
            "singular_value": pca.singular_values_,
        }
    )
    variance.to_csv(output_dir / PCA_VARIANCE_FILENAME, index=False)

    metadata = {
        "method": "global PCA on exact v3 100-D encoded experimental observations",
        "n_components": N_COMPONENTS,
        "pca_fit_states": "one EFC0 and one interpolated EFC50 encoded state per complete cell",
        "pca_centering": "sklearn PCA mean-centering only; no per-dimension StandardScaler",
        "transductive": True,
        "lifetime_labels_used_for_pca": False,
        "selected_sources": selected_names,
        "n_cells_total": int(sum(len(v) for v in records_by_source.values())),
        "n_fit_states": int(fit_matrix.shape[0]),
        "n_encoded_dimensions": int(fit_matrix.shape[1]),
        "explained_variance_ratio_sum_14": float(pca.explained_variance_ratio_.sum()),
        "cells_by_source": {name: int(len(records_by_source[name])) for name in selected_names},
        "embedding_configs_by_chemistry": _json_safe(embeddings),
        "output_feature_columns": [f"pc{i:02d}_feature" for i in range(1, N_COMPONENTS + 1)],
        "downstream_recommended_representation": "14 PC(EFC0) + abs[14 PC(EFC50) - 14 PC(EFC0)]",
    }
    with (output_dir / PCA_METADATA_FILENAME).open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")


def print_summary(combined: pd.DataFrame, failure_df: pd.DataFrame, pca: PCA) -> None:
    n_cells = combined["cell_id"].nunique() if not combined.empty else 0
    print("\n" + "=" * 80)
    print("Global encoded-observation PCA inference summary")
    print("=" * 80)
    print(f"Rows:              {len(combined)}")
    print(f"Unique cells:      {n_cells}")
    print(f"PCA components:    {N_COMPONENTS}")
    print(f"Variance retained: {100.0 * pca.explained_variance_ratio_.sum():.2f}%")
    print(f"Failures/skips:    {len(failure_df)}")
    if not combined.empty and "source_family" in combined.columns:
        counts = (
            combined.loc[combined["curve_type"].eq("efc0")]
            .groupby(["source_family", "chemistry"], dropna=False)
            .size()
        )
        print("\nCells by source:")
        print(counts.to_string())
    if not failure_df.empty:
        print("\nFailure/skip statuses:")
        print(failure_df["status"].value_counts(dropna=False).to_string())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        action="append",
        help=(
            "Process only this source. May be repeated. Default: all discovered sources. "
            "The global PCA basis is fitted only to the selected sources."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--list-sources", action="store_true")
    return parser.parse_args()


def main():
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

    records_by_source: dict[str, list[dict]] = {}
    all_failures: list[pd.DataFrame] = []

    # Pass 1: encode every complete cell.  PCA is global, so all selected
    # sources must be observed before the basis is fitted.
    for name in selected_names:
        source = sources[name]
        print(
            f"\n{'=' * 80}\n"
            f"Encoding source {name} -> chemistry {source.model_chemistry}\n"
            f"{'=' * 80}"
        )
        records, failures = build_source_records(
            source,
            embeddings[source.model_chemistry],
        )
        records_by_source[name] = records
        print(f"Encoded {len(records)} complete cells from {name}")
        if not failures.empty:
            all_failures.append(failures)

    if not any(records_by_source.values()):
        raise RuntimeError("No cells produced valid encoded observations")

    pca, fit_matrix = fit_global_pca(records_by_source)
    print(
        f"\nFitted GLOBAL PCA({N_COMPONENTS}) on {len(fit_matrix)} states "
        f"from {sum(len(v) for v in records_by_source.values())} cells; "
        f"retained {100.0 * pca.explained_variance_ratio_.sum():.2f}% variance"
    )

    save_pca_artifacts(
        output_dir,
        pca,
        fit_matrix,
        selected_names,
        records_by_source,
        embeddings,
    )

    # Pass 2: format/save exactly two state rows per cell, analogous to MLP/NSF.
    all_results: list[pd.DataFrame] = []
    for name in selected_names:
        source = sources[name]
        result = format_source_results(source, records_by_source[name], pca)
        if not result.empty:
            source_out = output_dir / f"experimental_inference_pca14_{name}.csv"
            result.to_csv(source_out, index=False)
            print(f"Saved {len(result)} rows -> {source_out}")
            all_results.append(result)

    if not all_results:
        raise RuntimeError("No cells produced PCA inference rows")

    combined = pd.concat(all_results, ignore_index=True, sort=False)
    combined_path = output_dir / "experimental_inference_pca14_all.csv"
    combined.to_csv(combined_path, index=False)

    failure_df = (
        pd.concat(all_failures, ignore_index=True)
        if all_failures
        else pd.DataFrame(
            columns=["source_family", "chemistry", "cell_id", "status", "reason"]
        )
    )
    failure_path = output_dir / "experimental_inference_pca14_failures.csv"
    failure_df.to_csv(failure_path, index=False)

    print(f"\nCombined PCA output: {combined_path}")
    print(f"Failure/skip audit:  {failure_path}")
    print(f"PCA model:           {output_dir / PCA_MODEL_FILENAME}")
    print(f"PCA variance:        {output_dir / PCA_VARIANCE_FILENAME}")
    print_summary(combined, failure_df, pca)


if __name__ == "__main__":
    main()
