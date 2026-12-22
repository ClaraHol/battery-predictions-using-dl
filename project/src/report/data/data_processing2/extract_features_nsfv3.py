#!/usr/bin/env python3
"""Extract v3 experimental features with the production 50k NSF models.

This is the production-model successor to extract_features_nsfv2.py. It keeps
v2's direct-flow posterior diagnostic (no MCMC and no rejection/truncation),
but processes all discovered datasets and all cells with the required RPTs,
independent of lifetime labels/censoring.

Active prior bounds and the exact observation embedding are loaded from each
production NSF's saved training-data index. This includes the corrected M1A
2.0--3.6 V normalization and chemistry-specific active prior overrides.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extract_features_v3_common import (
    PROJECT_ROOT,
    DataSource,
    add_derived_features,
    base_result_row,
    discover_data_sources,
    grouped_curves,
    iter_complete_metadata,
    load_and_validate_source,
    make_observation,
    parameter_module,
    print_result_summary,
    theta_to_result_columns,
    validate_embedding_config,
    validate_parameter_layout,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ROOT = PROJECT_ROOT / "models" / "SBI_models" / "production"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "inference_results" / "nsf_v3_direct"
DEFAULT_N_POSTERIOR_SAMPLES = 50_000


def torch_load_compat(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_model(chemistry: str) -> dict:
    folder = MODEL_ROOT / chemistry
    pkl_path = folder / f"inference_{chemistry}_production.pkl"
    index_path = folder / f"training_data_index_{chemistry}_production.pt"
    if not pkl_path.is_file():
        raise FileNotFoundError(f"Missing production NSF for {chemistry}: {pkl_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing production NSF training-data index for {chemistry}: {index_path}")

    module = parameter_module(chemistry)
    module_names = list(module.params_log.keys())
    flags = list(module.params_log_flag.values())

    index = torch_load_compat(index_path)
    names = list(index.get("parameter_names", module_names))
    if names != module_names:
        raise ValueError(f"{chemistry}: production NSF parameter ordering mismatch")
    validate_parameter_layout(chemistry, names, flags)

    prior_min = torch.as_tensor(index["active_prior_low"], dtype=torch.float32)
    prior_max = torch.as_tensor(index["active_prior_high"], dtype=torch.float32)
    if prior_min.shape != (11,) or prior_max.shape != (11,) or not torch.all(prior_max > prior_min):
        raise ValueError(f"{chemistry}: invalid active prior bounds in NSF index metadata")
    embedding = validate_embedding_config(chemistry, index["embedding_config"])

    with pkl_path.open("rb") as handle:
        inference = pickle.load(handle)

    estimator = getattr(inference, "posterior_estimator", None)
    source_attr = "posterior_estimator"
    if estimator is None:
        estimator = getattr(inference, "_posterior_estimator", None)
        source_attr = "_posterior_estimator"
    if estimator is None:
        estimator = getattr(inference, "_neural_net", None)
        source_attr = "_neural_net"
    if estimator is None or not hasattr(estimator, "sample"):
        raise TypeError(
            f"{chemistry}: could not locate a directly sampleable NSF estimator in {pkl_path}"
        )
    if hasattr(estimator, "to"):
        estimator = estimator.to(DEVICE)
    if hasattr(estimator, "eval"):
        estimator.eval()

    print(
        f"Loaded production NSF {chemistry}: {pkl_path.name}.{source_attr}; "
        f"V=[{embedding['V_cut_lb']}, {embedding['V_cut_ub']}] V, "
        f"t_typ={embedding['t_typ_s']:.3f} s"
    )
    return {
        "estimator": estimator,
        "names": names,
        "flags": flags,
        "prior_min_t": prior_min,
        "prior_max_t": prior_max,
        "prior_min": prior_min.numpy(),
        "prior_max": prior_max.numpy(),
        "embedding": embedding,
    }


def posterior_means_batched(
    model: dict,
    observations: torch.Tensor,
    n_samples: int,
    observation_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Directly sample the learned flow and return posterior means + support leakage."""
    estimator = model["estimator"]
    low = model["prior_min_t"].to(DEVICE)
    high = model["prior_max_t"].to(DEVICE)
    means: list[torch.Tensor] = []
    outside_fractions: list[float] = []

    for start in range(0, len(observations), observation_batch_size):
        end = min(start + observation_batch_size, len(observations))
        for i in range(start, end):
            condition = observations[i].to(DEVICE).unsqueeze(0)
            with torch.no_grad():
                samples = estimator.sample((n_samples,), condition=condition)
            if samples.ndim == 3 and samples.shape[1] == 1:
                samples = samples[:, 0, :]
            if samples.ndim != 2 or samples.shape != (n_samples, 11):
                raise RuntimeError(f"Unexpected NSF sample shape {tuple(samples.shape)}")
            samples = samples.float()
            outside = ((samples < low) | (samples > high)).any(dim=1)
            outside_fractions.append(float(outside.float().mean().item()))
            means.append(samples.mean(dim=0).detach().cpu())
        print(f"\rNSF direct posterior means: {end:5d}/{len(observations)}", end="", flush=True)
    print()
    return torch.stack(means).numpy(), np.asarray(outside_fractions, dtype=float)


def process_source(
    source: DataSource,
    model: dict,
    n_posterior_samples: int,
    observation_batch_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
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

    keys: list[tuple[str, str, pd.Series]] = []
    observations: list[np.ndarray] = []
    for cell_id, meta in iter_complete_metadata(metadata, grouped):
        try:
            local = []
            for curve_type in ("efc0", "efc50_lower", "efc50_upper"):
                curve = grouped[(cell_id, curve_type)]
                local.append(
                    make_observation(
                        curve["voltage_V"].to_numpy(),
                        curve["time_s"].to_numpy(),
                        model["embedding"],
                    )
                )
            for curve_type, obs in zip(("efc0", "efc50_lower", "efc50_upper"), local):
                keys.append((cell_id, curve_type, meta))
                observations.append(obs)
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

    if not observations:
        return pd.DataFrame(), pd.DataFrame(failures)

    observations_t = torch.tensor(np.asarray(observations), dtype=torch.float32)
    try:
        theta_means, outside = posterior_means_batched(
            model,
            observations_t,
            n_samples=n_posterior_samples,
            observation_batch_size=observation_batch_size,
        )
    except Exception:
        # A source-wide posterior failure should be loud: silently dropping all
        # cells would make the combined output look valid when it is not.
        raise

    by_cell: dict[tuple[str, str], tuple[np.ndarray, float, pd.Series]] = {}
    for (cell_id, curve_type, meta), theta, leak in zip(keys, theta_means, outside):
        by_cell[(cell_id, curve_type)] = (theta, float(leak), meta)

    rows: list[dict] = []
    for cell_id, meta in iter_complete_metadata(metadata, grouped):
        if (cell_id, "efc0") not in by_cell:
            continue
        try:
            theta0, leak0, _ = by_cell[(cell_id, "efc0")]
            theta_lo, leak_lo, _ = by_cell[(cell_id, "efc50_lower")]
            theta_hi, leak_hi, _ = by_cell[(cell_id, "efc50_upper")]
            wl = float(meta["weight_lower"])
            wu = float(meta["weight_upper"])
            theta50 = wl * theta_lo + wu * theta_hi
            leak50 = wl * leak_lo + wu * leak_hi

            for curve_type, theta, leak in (("efc0", theta0, leak0), ("efc50", theta50, leak50)):
                row = base_result_row(meta, source, curve_type)
                row["model_type"] = "NSF_direct"
                row["model_file"] = f"inference_{source.model_chemistry}_production.pkl"
                row["n_posterior_samples"] = int(n_posterior_samples)
                row["direct_nsf_prior_outside_fraction"] = float(leak)
                theta_to_result_columns(
                    row,
                    model["names"],
                    model["flags"],
                    model["prior_min"],
                    model["prior_max"],
                    theta,
                )
                rows.append(row)
        except Exception as exc:
            failures.append(
                {
                    "source_family": source.name,
                    "chemistry": source.model_chemistry,
                    "cell_id": cell_id,
                    "status": "formatting_failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"Skipping formatted result {source.name} / {cell_id}: {type(exc).__name__}: {exc}")

    result = pd.DataFrame(rows)
    if not result.empty:
        result = add_derived_features(result)
    return result, pd.DataFrame(failures)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        action="append",
        help="Process only this source. May be repeated. Default: all discovered sources.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-posterior-samples", type=int, default=DEFAULT_N_POSTERIOR_SAMPLES)
    parser.add_argument("--observation-batch-size", type=int, default=2)
    parser.add_argument("--list-sources", action="store_true")
    args = parser.parse_args()
    if args.n_posterior_samples < 1:
        parser.error("--n-posterior-samples must be positive")
    if args.observation_batch_size < 1:
        parser.error("--observation-batch-size must be positive")
    return args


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
    models = {chem: load_model(chem) for chem in needed_chems}

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    all_failures = []

    for name in selected_names:
        source = sources[name]
        print(f"\n{'=' * 80}\nSource {name} -> production model {source.model_chemistry}\n{'=' * 80}")
        result, failures = process_source(
            source,
            models[source.model_chemistry],
            n_posterior_samples=args.n_posterior_samples,
            observation_batch_size=args.observation_batch_size,
        )
        if not result.empty:
            source_out = output_dir / f"experimental_inference_nsf3_{name}.csv"
            result.to_csv(source_out, index=False)
            print(f"Saved {len(result)} rows -> {source_out}")
            all_results.append(result)
        if not failures.empty:
            all_failures.append(failures)

    if not all_results:
        raise RuntimeError("No cells produced v3 NSF features")

    combined = pd.concat(all_results, ignore_index=True, sort=False)
    combined_path = output_dir / "experimental_inference_nsf3_all.csv"
    combined.to_csv(combined_path, index=False)

    failure_df = pd.concat(all_failures, ignore_index=True) if all_failures else pd.DataFrame(
        columns=["source_family", "chemistry", "cell_id", "status", "reason"]
    )
    failure_path = output_dir / "experimental_inference_nsf3_failures.csv"
    failure_df.to_csv(failure_path, index=False)

    print(f"\nCombined v3 NSF output: {combined_path}")
    print(f"Failure/skip audit:      {failure_path}")
    print_result_summary(combined, failure_df)


if __name__ == "__main__":
    main()
