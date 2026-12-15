#!/usr/bin/env python3
"""Extract v3 experimental features with the production 50k MLP models.

By default this script processes every discovered processed dataset and every
cell with EFC0 + EFC50 bracketing RPT curves. It does NOT filter on lifetime,
censoring, SOH-threshold availability, or downstream target availability.

The 100-D observation transform is taken directly from each saved production
MLP checkpoint, ensuring inference matches training exactly (including the
corrected M1A 2.0--3.6 V normalization).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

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
MODEL_ROOT = PROJECT_ROOT / "models" / "MLP_models" / "production"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "inference_results" / "mlp_v3"


class ResidualBlock(nn.Module):
    def __init__(self, hidden_features, dropout_probability, use_batch_norm):
        super().__init__()
        self.use_batch_norm = use_batch_norm
        if use_batch_norm:
            self.bn0 = nn.BatchNorm1d(hidden_features, eps=1e-3)
            self.bn1 = nn.BatchNorm1d(hidden_features, eps=1e-3)
        self.linear0 = nn.Linear(hidden_features, hidden_features)
        self.linear1 = nn.Linear(hidden_features, hidden_features)
        self.dropout = nn.Dropout(p=dropout_probability)
        self.activation = nn.ReLU()

    def forward(self, inputs):
        temps = inputs
        if self.use_batch_norm:
            temps = self.bn0(temps)
        temps = self.activation(temps)
        temps = self.linear0(temps)
        if self.use_batch_norm:
            temps = self.bn1(temps)
        temps = self.activation(temps)
        temps = self.dropout(temps)
        temps = self.linear1(temps)
        return inputs + temps


class ResidualNetRegressor(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        hidden_features,
        num_blocks,
        dropout_probability,
        use_batch_norm,
    ):
        super().__init__()
        self.initial_layer = nn.Linear(in_features, hidden_features)
        self.blocks = nn.ModuleList(
            [
                ResidualBlock(hidden_features, dropout_probability, use_batch_norm)
                for _ in range(num_blocks)
            ]
        )
        self.final_layer = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        h = self.initial_layer(x)
        for block in self.blocks:
            h = block(h)
        return self.final_layer(h)


def torch_load_compat(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_model(chemistry: str) -> dict:
    path = MODEL_ROOT / chemistry / f"mlp_{chemistry}_production.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing production MLP for {chemistry}: {path}")

    checkpoint = torch_load_compat(path)
    module = parameter_module(chemistry)
    module_names = list(module.params_log.keys())
    flags = list(module.params_log_flag.values())
    names = list(checkpoint.get("parameter_names", module_names))
    if names != module_names:
        raise ValueError(f"{chemistry}: production checkpoint parameter ordering mismatch")
    validate_parameter_layout(chemistry, names, flags)

    low = torch.as_tensor(checkpoint["prior_min"], dtype=torch.float32)
    high = torch.as_tensor(checkpoint["prior_max"], dtype=torch.float32)
    if low.shape != (11,) or high.shape != (11,) or not torch.all(high > low):
        raise ValueError(f"{chemistry}: invalid active prior bounds in production MLP")

    embedding = validate_embedding_config(chemistry, checkpoint["embedding_config"])
    cfg = checkpoint.get("model_config", {})
    net = ResidualNetRegressor(
        in_features=int(cfg.get("in_features", 100)),
        out_features=int(cfg.get("out_features", 11)),
        hidden_features=int(cfg.get("hidden_features", 256)),
        num_blocks=int(cfg.get("num_blocks", 9)),
        dropout_probability=float(cfg.get("dropout_probability", 0.2)),
        use_batch_norm=bool(cfg.get("use_batch_norm", True)),
    ).to(DEVICE)
    state = checkpoint.get("model_state_dict", checkpoint)
    net.load_state_dict(state, strict=True)
    net.eval()

    print(
        f"Loaded production MLP {chemistry}: {path.name}; "
        f"V=[{embedding['V_cut_lb']}, {embedding['V_cut_ub']}] V, "
        f"t_typ={embedding['t_typ_s']:.3f} s"
    )
    return {
        "net": net,
        "names": names,
        "flags": flags,
        "prior_min": low.numpy(),
        "prior_max": high.numpy(),
        "embedding": embedding,
    }


def predict_normalized(model: dict, curve: pd.DataFrame) -> np.ndarray:
    x_np = make_observation(
        curve["voltage_V"].to_numpy(),
        curve["time_s"].to_numpy(),
        model["embedding"],
    )
    x = torch.from_numpy(x_np).to(DEVICE).unsqueeze(0)
    with torch.no_grad():
        pred = model["net"](x).squeeze(0).detach().cpu().numpy()
    if pred.shape != (11,) or not np.isfinite(pred).all():
        raise ValueError("MLP output contains invalid values")
    return pred


def normalized_to_theta(model: dict, normalized: np.ndarray) -> np.ndarray:
    low = model["prior_min"]
    return np.asarray(normalized, dtype=float) * (model["prior_max"] - low) + low


def process_source(source: DataSource, model: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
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
            n0 = predict_normalized(model, grouped[(cell_id, "efc0")])
            nlo = predict_normalized(model, grouped[(cell_id, "efc50_lower")])
            nhi = predict_normalized(model, grouped[(cell_id, "efc50_upper")])
            n50 = float(meta["weight_lower"]) * nlo + float(meta["weight_upper"]) * nhi

            for curve_type, normalized in (("efc0", n0), ("efc50", n50)):
                theta = normalized_to_theta(model, normalized)
                row = base_result_row(meta, source, curve_type)
                row["model_type"] = "MLP"
                row["model_file"] = f"mlp_{source.model_chemistry}_production.pt"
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
                    "status": "inference_failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"Skipping {source.name} / {cell_id}: {type(exc).__name__}: {exc}")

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
    models = {chem: load_model(chem) for chem in needed_chems}

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    all_failures = []

    for name in selected_names:
        source = sources[name]
        print(f"\n{'=' * 80}\nSource {name} -> production model {source.model_chemistry}\n{'=' * 80}")
        result, failures = process_source(source, models[source.model_chemistry])
        if not result.empty:
            source_out = output_dir / f"experimental_inference_mlp3_{name}.csv"
            result.to_csv(source_out, index=False)
            print(f"Saved {len(result)} rows -> {source_out}")
            all_results.append(result)
        if not failures.empty:
            all_failures.append(failures)

    if not all_results:
        raise RuntimeError("No cells produced v3 MLP features")

    combined = pd.concat(all_results, ignore_index=True, sort=False)
    combined_path = output_dir / "experimental_inference_mlp3_all.csv"
    combined.to_csv(combined_path, index=False)

    failure_df = pd.concat(all_failures, ignore_index=True) if all_failures else pd.DataFrame(
        columns=["source_family", "chemistry", "cell_id", "status", "reason"]
    )
    failure_path = output_dir / "experimental_inference_mlp3_failures.csv"
    failure_df.to_csv(failure_path, index=False)

    print(f"\nCombined v3 MLP output: {combined_path}")
    print(f"Failure/skip audit:      {failure_path}")
    print_result_summary(combined, failure_df)


if __name__ == "__main__":
    main()
