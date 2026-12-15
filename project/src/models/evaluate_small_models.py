#!/usr/bin/env python3
"""Cheap synthetic validation for the 3k production-style battery inverse models.

Recommended location:
    project/src/models/evaluate_small_models.py

This evaluator intentionally focuses on inexpensive tests that can be run as soon
as the 3k smoke-test models finish:

MLP
---
* Reconstruct the exact train/validation split used by train_production_MLPs.py.
* Evaluate parameter recovery separately on training and held-out validation data.
* Report per-parameter MAE/RMSE/R2 in active-prior-normalized units.
* Report train-to-validation generalization gaps and save comparison plots.

NSF / NPE
---------
* Load the trained inference object and build the posterior.
* Use the validation indices stored by SBI when available; training rows are the
  complementary simulation rows.
* Draw posterior samples for equally sized subsets of training and validation data.
* Report posterior-median parameter error, credible-interval coverage, interval
  width, and train-to-validation generalization gaps.
* Save posterior-median and train-vs-validation comparison plots.

The full simulation .pt file is read only. Observation embeddings are rebuilt in
memory using the exact embedding configuration saved with each trained model,
including the corrected M1A upper normalization voltage of 3.6 V.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.production_training_data import (  # noqa: E402
    CHEMISTRY_CONFIG,
    load_production_training_data,
    save_json,
)


class ResidualBlock(nn.Module):
    def __init__(self, hidden_features, dropout_probability, use_batch_norm):
        super().__init__()
        self.use_batch_norm = bool(use_batch_norm)
        if self.use_batch_norm:
            self.bn0 = nn.BatchNorm1d(hidden_features, eps=1e-3)
            self.bn1 = nn.BatchNorm1d(hidden_features, eps=1e-3)
        self.linear0 = nn.Linear(hidden_features, hidden_features)
        self.linear1 = nn.Linear(hidden_features, hidden_features)
        self.dropout = nn.Dropout(p=dropout_probability)
        self.activation = nn.ReLU()

    def forward(self, inputs):
        hidden = inputs
        if self.use_batch_norm:
            hidden = self.bn0(hidden)
        hidden = self.activation(hidden)
        hidden = self.linear0(hidden)
        if self.use_batch_norm:
            hidden = self.bn1(hidden)
        hidden = self.activation(hidden)
        hidden = self.dropout(hidden)
        hidden = self.linear1(hidden)
        return inputs + hidden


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
                ResidualBlock(
                    hidden_features,
                    dropout_probability,
                    use_batch_norm,
                )
                for _ in range(num_blocks)
            ]
        )
        self.final_layer = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        hidden = self.initial_layer(x)
        for block in self.blocks:
            hidden = block(hidden)
        return self.final_layer(hidden)


def load_json(path: Path) -> dict:
    with path.open("r") as handle:
        return json.load(handle)


def torch_load_compat(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the small 3k MLP/NSF models. By default all nine "
            "chemistries are evaluated and a combined report is generated."
        )
    )
    parser.add_argument(
        "--chemistry",
        nargs="+",
        choices=CHEMISTRY_CONFIG.keys(),
        default=None,
        help=(
            "Chemistry/chemistries to evaluate. Omit to evaluate all nine. "
            "Example: --chemistry M1A VTC6"
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help=(
            "Explicit simulation dataset. Only valid when evaluating exactly one "
            "chemistry. Otherwise datasets are auto-discovered."
        ),
    )
    parser.add_argument(
        "--simulation-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "models"
            / "simulation_experiments"
            / "capacity_stratified"
            / "simulations"
        ),
        help="Directory containing the 3k full-curve simulation files.",
    )
    parser.add_argument(
        "--mlp-root",
        type=Path,
        default=PROJECT_ROOT / "models" / "MLP_models" / "test_3000",
    )
    parser.add_argument(
        "--nsf-root",
        type=Path,
        default=PROJECT_ROOT / "models" / "SBI_models" / "test_3000",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "reports" / "small_model_validation",
    )
    parser.add_argument("--skip-mlp", action="store_true")
    parser.add_argument("--skip-nsf", action="store_true")
    parser.add_argument(
        "--posterior-samples",
        type=int,
        default=500,
        help="Posterior samples per NSF validation observation (default: 500).",
    )
    parser.add_argument(
        "--max-nsf-observations",
        type=int,
        default=100,
        help="Maximum NSF validation observations per chemistry (default: 100).",
    )
    parser.add_argument(
        "--nsf-eval-seed",
        type=int,
        default=20261030,
        help="Seed used only to subsample NSF validation observations.",
    )
    args = parser.parse_args()

    if args.chemistry is None:
        args.chemistry = list(CHEMISTRY_CONFIG.keys())
    else:
        # Preserve requested order while removing duplicates.
        args.chemistry = list(dict.fromkeys(args.chemistry))

    if args.dataset is not None:
        if len(args.chemistry) != 1:
            parser.error("--dataset can only be used with exactly one --chemistry")
        if not args.dataset.is_file():
            parser.error(f"Dataset not found: {args.dataset}")

    if args.skip_mlp and args.skip_nsf:
        parser.error("Cannot skip both MLP and NSF evaluation.")
    if args.posterior_samples < 20:
        parser.error("--posterior-samples must be >= 20")
    if args.max_nsf_observations < 1:
        parser.error("--max-nsf-observations must be positive")
    return args


def dataset_candidates(simulation_dir: Path, chemistry: str) -> list[Path]:
    """Return preferred 3k full-curve files in the same order as the trainers."""
    simulation_dir = simulation_dir.expanduser()
    if chemistry == "25R":
        names = [
            "capacity_stratified_25R_simulated_dsp_tail_n14p0.pt",
            "capacity_stratified_25R_n3000_simulated_dsp_tail_n14p0.pt",
        ]
    elif chemistry == "MJ1":
        names = [
            "capacity_stratified_MJ1_simulated_initial_voltage.pt",
            "capacity_stratified_MJ1_n3000_simulated_initial_voltage.pt",
            "capacity_stratified_MJ1_simulated.pt",
            "capacity_stratified_MJ1_n3000_simulated.pt",
        ]
    else:
        names = [
            f"capacity_stratified_{chemistry}_simulated.pt",
            f"capacity_stratified_{chemistry}_n3000_simulated.pt",
        ]
    return [simulation_dir / name for name in names]


def discover_dataset(simulation_dir: Path, chemistry: str) -> Path:
    candidates = dataset_candidates(simulation_dir, chemistry)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Could not find the 3k full-curve dataset for {chemistry}. Checked:\n{checked}"
    )

def embedding_settings_from_manifest(manifest: dict) -> tuple[int, float, int]:
    emb = manifest.get("embedding", {})
    n_points = int(emb.get("n_points", 100))
    noise_sd_v = float(emb.get("voltage_noise_sd_V", 0.005))
    seed = int(emb.get("voltage_noise_seed", 20261030))
    return n_points, noise_sd_v, seed


def load_data_matching_manifest(chemistry: str, dataset: Path, manifest: dict):
    n_points, noise_sd_v, embedding_seed = embedding_settings_from_manifest(manifest)
    data = load_production_training_data(
        project_root=PROJECT_ROOT,
        chemistry=chemistry,
        dataset_path=dataset,
        n_points=n_points,
        noise_sd_v=noise_sd_v,
        embedding_seed=embedding_seed,
    )

    expected_hash = manifest.get("source_dataset_sha256")
    actual_hash = data["manifest"].get("source_dataset_sha256")
    if expected_hash and actual_hash and expected_hash != actual_hash:
        raise ValueError(
            "Model manifest and requested simulation dataset have different SHA256 hashes. "
            "Use the exact dataset that trained the model."
        )
    return data


def normalized_metrics(true_theta, pred_theta, low, high, parameter_names):
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    scale = high - low
    true = np.asarray(true_theta, dtype=float)
    pred = np.asarray(pred_theta, dtype=float)
    true_n = (true - low) / scale
    pred_n = (pred - low) / scale
    err = pred_n - true_n

    rows = []
    for j, name in enumerate(parameter_names):
        yt = true_n[:, j]
        yp = pred_n[:, j]
        residual = yp - yt
        ss_res = float(np.sum(residual**2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        corr = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yt) > 0 and np.std(yp) > 0 else np.nan
        rows.append(
            {
                "parameter": name,
                "mae_normalized": float(np.mean(np.abs(residual))),
                "median_abs_error_normalized": float(np.median(np.abs(residual))),
                "rmse_normalized": float(np.sqrt(np.mean(residual**2))),
                "r2_normalized": r2,
                "pearson_r_normalized": corr,
            }
        )
    return pd.DataFrame(rows), true_n, pred_n


def plot_predicted_vs_true(true_n, pred_n, parameter_names, title, path: Path):
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    axes = axes.reshape(-1)
    for j, name in enumerate(parameter_names):
        ax = axes[j]
        ax.scatter(true_n[:, j], pred_n[:, j], s=13, alpha=0.6)
        lo = min(float(true_n[:, j].min()), float(pred_n[:, j].min()), 0.0)
        hi = max(float(true_n[:, j].max()), float(pred_n[:, j].max()), 1.0)
        ax.plot([lo, hi], [lo, hi], "--", linewidth=1)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("True (active-prior normalized)")
        ax.set_ylabel("Predicted")
        ax.grid(alpha=0.2)
    for ax in axes[len(parameter_names):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_parameter_error_bars(metrics: pd.DataFrame, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(metrics))
    ax.bar(x, metrics["mae_normalized"].to_numpy(dtype=float))
    ax.set_xticks(x)
    ax.set_xticklabels(metrics["parameter"], rotation=50, ha="right")
    ax.set_ylabel("MAE / active prior range")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_train_validation_mae(metrics: pd.DataFrame, title: str, path: Path):
    train = metrics[metrics["split"] == "train"].set_index("parameter")
    val = metrics[metrics["split"] == "validation"].set_index("parameter")
    names = [name for name in metrics["parameter"].drop_duplicates() if name in train.index and name in val.index]
    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - width / 2, [train.loc[n, "mae_normalized"] for n in names], width, label="Train")
    ax.bar(x + width / 2, [val.loc[n, "mae_normalized"] for n in names], width, label="Validation")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=50, ha="right")
    ax.set_ylabel("MAE / active prior range")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_generalization_gap_table(metrics: pd.DataFrame) -> pd.DataFrame:
    train = metrics[metrics["split"] == "train"].set_index("parameter")
    val = metrics[metrics["split"] == "validation"].set_index("parameter")
    names = [name for name in metrics["parameter"].drop_duplicates() if name in train.index and name in val.index]
    rows = []
    for name in names:
        tr_mae = float(train.loc[name, "mae_normalized"])
        va_mae = float(val.loc[name, "mae_normalized"])
        tr_r2 = float(train.loc[name, "r2_normalized"])
        va_r2 = float(val.loc[name, "r2_normalized"])
        row = {
            "parameter": name,
            "train_mae_normalized": tr_mae,
            "validation_mae_normalized": va_mae,
            "mae_generalization_gap": va_mae - tr_mae,
            "validation_to_train_mae_ratio": va_mae / tr_mae if tr_mae > 0 else np.nan,
            "train_r2_normalized": tr_r2,
            "validation_r2_normalized": va_r2,
            "r2_generalization_gap": tr_r2 - va_r2,
        }
        for level in ("50", "80", "90", "95"):
            ccol = f"coverage_{level}"
            wcol = f"mean_width_{level}_normalized"
            if ccol in metrics.columns:
                tr_cov = float(train.loc[name, ccol])
                va_cov = float(val.loc[name, ccol])
                row[f"train_coverage_{level}"] = tr_cov
                row[f"validation_coverage_{level}"] = va_cov
                row[f"coverage_gap_{level}"] = va_cov - tr_cov
            if wcol in metrics.columns:
                tr_w = float(train.loc[name, wcol])
                va_w = float(val.loc[name, wcol])
                row[f"train_width_{level}_normalized"] = tr_w
                row[f"validation_width_{level}_normalized"] = va_w
                row[f"width_gap_{level}_normalized"] = va_w - tr_w
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_mlp(args, output_dir: Path):
    model_dir = args.mlp_root.expanduser() / args.chemistry
    model_path = model_dir / f"mlp_{args.chemistry}_production.pt"
    manifest_path = model_dir / f"training_manifest_{args.chemistry}_production.json"
    if not model_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"MLP model/manifest missing for {args.chemistry}: {model_path}, {manifest_path}"
        )

    saved = torch_load_compat(model_path)
    manifest = load_json(manifest_path)
    data = load_data_matching_manifest(args.chemistry, args.dataset, manifest)

    x = data["x"].float()
    theta = data["theta"].float()
    source_indices = data["source_indices"].long()
    saved_source = torch.as_tensor(saved.get("source_indices"), dtype=torch.long)
    if len(saved_source) != len(source_indices) or not torch.equal(saved_source, source_indices):
        raise ValueError("Regenerated training rows do not match the MLP model's saved source indices.")

    seed = int(manifest.get("training_seed", 0))
    val_fraction = float(manifest.get("validation_fraction", 0.1))
    n = len(theta)
    n_val = max(1, int(n * val_fraction))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    cfg = saved["model_config"]
    model = ResidualNetRegressor(
        in_features=int(cfg["in_features"]),
        out_features=int(cfg["out_features"]),
        hidden_features=int(cfg["hidden_features"]),
        num_blocks=int(cfg["num_blocks"]),
        dropout_probability=float(cfg["dropout_probability"]),
        use_batch_norm=bool(cfg["use_batch_norm"]),
    )
    model.load_state_dict(saved["model_state_dict"])
    model.eval()

    low = torch.as_tensor(saved["prior_min"], dtype=torch.float32)
    high = torch.as_tensor(saved["prior_max"], dtype=torch.float32)
    parameter_names = list(saved["parameter_names"])

    split_results = []
    split_arrays = {}
    with torch.no_grad():
        for split_name, idx in (("train", train_idx), ("validation", val_idx)):
            pred_norm = model(x[idx]).cpu()
            pred_theta = pred_norm * (high - low) + low
            true_theta = theta[idx]
            metrics, true_n, pred_n = normalized_metrics(
                true_theta.numpy(),
                pred_theta.numpy(),
                low.numpy(),
                high.numpy(),
                parameter_names,
            )
            metrics.insert(0, "chemistry", args.chemistry)
            metrics.insert(1, "model", "MLP")
            metrics.insert(2, "split", split_name)
            metrics["n_split"] = int(len(idx))
            split_results.append(metrics)
            split_arrays[split_name] = (true_n, pred_n)

    all_metrics = pd.concat(split_results, ignore_index=True)
    all_metrics.to_csv(output_dir / "mlp_parameter_metrics.csv", index=False)

    gap = build_generalization_gap_table(all_metrics)
    gap.insert(0, "chemistry", args.chemistry)
    gap.insert(1, "model", "MLP")
    gap.to_csv(output_dir / "mlp_generalization_gap.csv", index=False)

    for split_name in ("train", "validation"):
        true_n, pred_n = split_arrays[split_name]
        plot_predicted_vs_true(
            true_n,
            pred_n,
            parameter_names,
            f"MLP {split_name} synthetic recovery: {args.chemistry}",
            output_dir / f"mlp_{split_name}_predicted_vs_true.png",
        )

    plot_train_validation_mae(
        all_metrics,
        f"MLP train vs validation normalized MAE: {args.chemistry}",
        output_dir / "mlp_train_vs_validation_mae.png",
    )

    train_metrics = all_metrics[all_metrics["split"] == "train"]
    val_metrics = all_metrics[all_metrics["split"] == "validation"]
    summary = {
        "chemistry": args.chemistry,
        "model": "MLP",
        "split": "exact train/validation split reconstructed from training seed",
        "n_training": int(len(train_idx)),
        "n_validation": int(len(val_idx)),
        "mean_train_mae_normalized": float(train_metrics["mae_normalized"].mean()),
        "mean_validation_mae_normalized": float(val_metrics["mae_normalized"].mean()),
        "mean_mae_generalization_gap": float(val_metrics["mae_normalized"].mean() - train_metrics["mae_normalized"].mean()),
        "mean_train_r2_normalized": float(train_metrics["r2_normalized"].mean()),
        "mean_validation_r2_normalized": float(val_metrics["r2_normalized"].mean()),
        "mean_r2_generalization_gap": float(train_metrics["r2_normalized"].mean() - val_metrics["r2_normalized"].mean()),
    }
    save_json(summary, output_dir / "mlp_summary.json")
    return summary

def extract_sbi_validation_indices(inference, n_rows: int):
    """Return SBI's stored validation indices when available.

    SBI versions differ slightly in attribute naming. We deliberately do not
    guess a random held-out split if the object does not expose its actual one.
    """
    candidates = (
        "_val_indices",
        "_validation_indices",
        "val_indices",
        "validation_indices",
    )
    for name in candidates:
        if not hasattr(inference, name):
            continue
        value = getattr(inference, name)
        if value is None:
            continue
        idx = torch.as_tensor(value, dtype=torch.long).reshape(-1).cpu()
        if len(idx) and torch.all((idx >= 0) & (idx < n_rows)):
            return idx, name
    return None, None


def posterior_samples_for_x(posterior, x_row: torch.Tensor, n_samples: int):
    x_cpu = x_row.detach().cpu()
    errors = []
    for candidate_x in (x_cpu, x_cpu.unsqueeze(0)):
        try:
            samples = posterior.sample((n_samples,), x=candidate_x, show_progress_bars=False)
            samples = torch.as_tensor(samples).detach().cpu()
            while samples.ndim > 2 and samples.shape[1] == 1:
                samples = samples.squeeze(1)
            if samples.ndim == 2:
                return samples
        except TypeError:
            try:
                samples = posterior.sample((n_samples,), x=candidate_x)
                samples = torch.as_tensor(samples).detach().cpu()
                while samples.ndim > 2 and samples.shape[1] == 1:
                    samples = samples.squeeze(1)
                if samples.ndim == 2:
                    return samples
            except Exception as exc:
                errors.append(exc)
        except Exception as exc:
            errors.append(exc)
    raise RuntimeError(f"Could not sample NSF posterior for observation: {errors[-1] if errors else 'unknown error'}")


def choose_eval_subset(indices: torch.Tensor, max_n: int, seed: int) -> torch.Tensor:
    indices = torch.as_tensor(indices, dtype=torch.long).reshape(-1).cpu()
    if len(indices) <= max_n:
        return torch.sort(indices).values
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(indices.numpy(), size=max_n, replace=False))
    return torch.as_tensor(chosen, dtype=torch.long)


def evaluate_nsf_index_set(
    *,
    posterior,
    x,
    theta,
    eval_idx,
    low,
    high,
    names,
    posterior_samples,
    chemistry,
    split_name,
):
    scale = high - low
    quantile_pairs = {
        "50": (0.25, 0.75),
        "80": (0.10, 0.90),
        "90": (0.05, 0.95),
        "95": (0.025, 0.975),
    }
    true_rows = []
    median_rows = []
    coverage_counts = {level: np.zeros(len(names), dtype=int) for level in quantile_pairs}
    interval_width_sums = {level: np.zeros(len(names), dtype=float) for level in quantile_pairs}

    for count, idx in enumerate(eval_idx.tolist(), start=1):
        print(
            f"NSF posterior {split_name} {count}/{len(eval_idx)} "
            f"(training-row index {idx})",
            flush=True,
        )
        samples = posterior_samples_for_x(posterior, x[idx], posterior_samples)
        if samples.shape[1] != len(names):
            raise ValueError(
                f"Posterior sample dimension {samples.shape[1]} does not match {len(names)} parameters"
            )
        truth = theta[idx]
        median = torch.quantile(samples, 0.5, dim=0)
        true_rows.append(truth.numpy())
        median_rows.append(median.numpy())

        for level, (qlo, qhi) in quantile_pairs.items():
            lo_q = torch.quantile(samples, qlo, dim=0)
            hi_q = torch.quantile(samples, qhi, dim=0)
            inside = (truth >= lo_q) & (truth <= hi_q)
            coverage_counts[level] += inside.numpy().astype(int)
            interval_width_sums[level] += ((hi_q - lo_q) / scale).numpy()

    true_arr = np.asarray(true_rows, dtype=float)
    median_arr = np.asarray(median_rows, dtype=float)
    metrics, true_n, median_n = normalized_metrics(
        true_arr,
        median_arr,
        low.numpy(),
        high.numpy(),
        names,
    )
    metrics.insert(0, "chemistry", chemistry)
    metrics.insert(1, "model", "NSF_posterior_median")
    metrics.insert(2, "split", split_name)
    metrics["n_split"] = int(len(eval_idx))
    for level in quantile_pairs:
        metrics[f"coverage_{level}"] = coverage_counts[level] / len(eval_idx)
        metrics[f"mean_width_{level}_normalized"] = interval_width_sums[level] / len(eval_idx)
    return metrics, true_n, median_n


def evaluate_nsf(args, output_dir: Path):
    model_dir = args.nsf_root.expanduser() / args.chemistry
    model_path = model_dir / f"inference_{args.chemistry}_production.pkl"
    manifest_path = model_dir / f"training_manifest_{args.chemistry}_production.json"
    index_path = model_dir / f"training_data_index_{args.chemistry}_production.pt"
    if not model_path.is_file() or not manifest_path.is_file() or not index_path.is_file():
        raise FileNotFoundError(
            f"NSF model/manifest/index missing for {args.chemistry}: "
            f"{model_path}, {manifest_path}, {index_path}"
        )

    manifest = load_json(manifest_path)
    index_info = torch_load_compat(index_path)
    data = load_data_matching_manifest(args.chemistry, args.dataset, manifest)

    x = data["x"].float()
    theta = data["theta"].float()
    source_indices = data["source_indices"].long()
    saved_source = torch.as_tensor(index_info["source_indices"], dtype=torch.long)
    if len(saved_source) != len(source_indices) or not torch.equal(saved_source, source_indices):
        raise ValueError("Regenerated training rows do not match the NSF model's saved source indices.")

    with model_path.open("rb") as handle:
        inference = pickle.load(handle)

    val_idx, val_attr = extract_sbi_validation_indices(inference, len(theta))
    if val_idx is None:
        raise RuntimeError(
            "The pickled SBI inference object does not expose its actual validation indices. "
            "This evaluator refuses to invent a train/validation split. "
            "For future runs, save the SBI validation indices explicitly after training."
        )

    all_idx = torch.arange(len(theta), dtype=torch.long)
    val_mask = torch.zeros(len(theta), dtype=torch.bool)
    val_mask[val_idx] = True
    train_idx = all_idx[~val_mask]
    if len(train_idx) == 0:
        raise RuntimeError("No NSF training indices remain after removing validation indices.")

    # Use matched train/validation sample counts for a fair and bounded-cost comparison.
    n_eval = min(args.max_nsf_observations, len(val_idx), len(train_idx))
    eval_val_idx = choose_eval_subset(val_idx, n_eval, args.nsf_eval_seed)
    eval_train_idx = choose_eval_subset(train_idx, n_eval, args.nsf_eval_seed + 1)

    try:
        posterior = inference.build_posterior()
    except TypeError:
        posterior = inference.build_posterior(inference._neural_net)

    low = torch.as_tensor(index_info["active_prior_low"], dtype=torch.float32)
    high = torch.as_tensor(index_info["active_prior_high"], dtype=torch.float32)
    names = list(index_info["parameter_names"])

    split_results = []
    split_arrays = {}
    for split_offset, (split_name, idx) in enumerate((("train", eval_train_idx), ("validation", eval_val_idx))):
        torch.manual_seed(args.nsf_eval_seed + 10 + split_offset)
        metrics, true_n, median_n = evaluate_nsf_index_set(
            posterior=posterior,
            x=x,
            theta=theta,
            eval_idx=idx,
            low=low,
            high=high,
            names=names,
            posterior_samples=args.posterior_samples,
            chemistry=args.chemistry,
            split_name=split_name,
        )
        split_results.append(metrics)
        split_arrays[split_name] = (true_n, median_n)

    all_metrics = pd.concat(split_results, ignore_index=True)
    all_metrics.to_csv(output_dir / "nsf_parameter_metrics.csv", index=False)

    gap = build_generalization_gap_table(all_metrics)
    gap.insert(0, "chemistry", args.chemistry)
    gap.insert(1, "model", "NSF_posterior_median")
    gap.to_csv(output_dir / "nsf_generalization_gap.csv", index=False)

    for split_name in ("train", "validation"):
        true_n, median_n = split_arrays[split_name]
        plot_predicted_vs_true(
            true_n,
            median_n,
            names,
            f"NSF posterior-median {split_name} recovery: {args.chemistry}",
            output_dir / f"nsf_{split_name}_posterior_median_vs_true.png",
        )

    plot_train_validation_mae(
        all_metrics,
        f"NSF train vs validation posterior-median MAE: {args.chemistry}",
        output_dir / "nsf_train_vs_validation_mae.png",
    )

    # Compare mean empirical coverage across parameters on train vs validation.
    fig, ax = plt.subplots(figsize=(8, 5))
    levels = ("50", "80", "90", "95")
    x_pos = np.arange(len(levels))
    width = 0.36
    train_metrics = all_metrics[all_metrics["split"] == "train"]
    val_metrics = all_metrics[all_metrics["split"] == "validation"]
    train_cov = [float(train_metrics[f"coverage_{lvl}"].mean()) for lvl in levels]
    val_cov = [float(val_metrics[f"coverage_{lvl}"].mean()) for lvl in levels]
    ax.bar(x_pos - width / 2, train_cov, width, label="Train")
    ax.bar(x_pos + width / 2, val_cov, width, label="Validation")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{lvl}% CI" for lvl in levels])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean empirical coverage across parameters")
    ax.set_title(f"NSF train vs validation coverage: {args.chemistry}")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "nsf_train_vs_validation_coverage.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "chemistry": args.chemistry,
        "model": "NSF",
        "validation_index_attribute": val_attr,
        "n_available_training": int(len(train_idx)),
        "n_available_validation": int(len(val_idx)),
        "n_evaluated_training": int(len(eval_train_idx)),
        "n_evaluated_validation": int(len(eval_val_idx)),
        "posterior_samples_per_observation": int(args.posterior_samples),
        "mean_train_mae_normalized": float(train_metrics["mae_normalized"].mean()),
        "mean_validation_mae_normalized": float(val_metrics["mae_normalized"].mean()),
        "mean_mae_generalization_gap": float(val_metrics["mae_normalized"].mean() - train_metrics["mae_normalized"].mean()),
        "mean_train_r2_normalized": float(train_metrics["r2_normalized"].mean()),
        "mean_validation_r2_normalized": float(val_metrics["r2_normalized"].mean()),
        "mean_r2_generalization_gap": float(train_metrics["r2_normalized"].mean() - val_metrics["r2_normalized"].mean()),
    }
    for level in ("50", "80", "90", "95"):
        summary[f"mean_train_coverage_{level}"] = float(train_metrics[f"coverage_{level}"].mean())
        summary[f"mean_validation_coverage_{level}"] = float(val_metrics[f"coverage_{level}"].mean())
        summary[f"mean_coverage_gap_{level}"] = float(
            val_metrics[f"coverage_{level}"].mean() - train_metrics[f"coverage_{level}"].mean()
        )
        summary[f"mean_train_width_{level}_normalized"] = float(train_metrics[f"mean_width_{level}_normalized"].mean())
        summary[f"mean_validation_width_{level}_normalized"] = float(val_metrics[f"mean_width_{level}_normalized"].mean())
    save_json(summary, output_dir / "nsf_summary.json")
    return summary



def collect_parameter_metrics(output_root: Path, chemistries: list[str]) -> pd.DataFrame:
    frames = []
    for chemistry in chemistries:
        chem_dir = output_root / chemistry
        for filename in ("mlp_parameter_metrics.csv", "nsf_parameter_metrics.csv"):
            path = chem_dir / filename
            if path.is_file():
                frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def write_combined_markdown_report(
    output_root: Path,
    chemistries: list[str],
    run_rows: list[dict],
    summaries: list[dict],
    parameter_metrics: pd.DataFrame,
):
    report_path = output_root / "small_model_validation_report.md"
    lines = [
        "# Small-model validation report",
        "",
        "This report compares recovery on synthetic simulations used for training with recovery on the held-out validation split.",
        "Parameter errors are expressed as fractions of the active parameter-prior range.",
        "A large validation-minus-training MAE gap suggests overfitting/generalization loss; similarly poor train and validation performance suggests underfitting, optimization limits, or weak parameter identifiability.",
        "",
        "## Run status",
        "",
        "| Chemistry | Dataset | MLP | NSF |",
        "|---|---|---:|---:|",
    ]
    for row in run_rows:
        dataset_name = Path(row.get("dataset", "")).name if row.get("dataset") else "—"
        mlp_status = str(row.get("MLP", "not run")).splitlines()[0]
        nsf_status = str(row.get("NSF", "not run")).splitlines()[0]
        lines.append(f"| {row['chemistry']} | `{dataset_name}` | {mlp_status} | {nsf_status} |")

    summary_df = pd.DataFrame(summaries)
    if not summary_df.empty:
        lines += ["", "## Train vs validation model-level summary", ""]
        for chemistry in chemistries:
            subset = summary_df[summary_df["chemistry"] == chemistry]
            if subset.empty:
                continue
            lines += [f"### {chemistry}", ""]
            for _, row in subset.iterrows():
                if row["model"] == "MLP":
                    lines.append(
                        "- MLP: mean normalized MAE train/validation = "
                        f"**{row['mean_train_mae_normalized']:.4f} / {row['mean_validation_mae_normalized']:.4f}**, "
                        f"gap = **{row['mean_mae_generalization_gap']:+.4f}**; "
                        f"mean R² train/validation = **{row['mean_train_r2_normalized']:.3f} / {row['mean_validation_r2_normalized']:.3f}**."
                    )
                elif row["model"] == "NSF":
                    lines.append(
                        "- NSF: mean posterior-median normalized MAE train/validation = "
                        f"**{row['mean_train_mae_normalized']:.4f} / {row['mean_validation_mae_normalized']:.4f}**, "
                        f"gap = **{row['mean_mae_generalization_gap']:+.4f}**; "
                        f"90% coverage train/validation = **{row['mean_train_coverage_90']:.3f} / {row['mean_validation_coverage_90']:.3f}**."
                    )
            lines.append("")

    if not parameter_metrics.empty:
        lines += ["## Cross-chemistry parameter summary", ""]
        grouped = (
            parameter_metrics.groupby(["model", "split", "parameter"], as_index=False)
            .agg(
                mean_mae_normalized=("mae_normalized", "mean"),
                median_mae_normalized=("mae_normalized", "median"),
            )
        )
        lines += [
            "| Model | Split | Parameter | Mean normalized MAE | Median normalized MAE |",
            "|---|---|---|---:|---:|",
        ]
        for _, row in grouped.iterrows():
            lines.append(
                f"| {row['model']} | {row['split']} | {row['parameter']} | "
                f"{row['mean_mae_normalized']:.4f} | {row['median_mae_normalized']:.4f} |"
            )
        lines.append("")

    lines += [
        "## Files",
        "",
        "- `combined_model_summary.csv`: one row per successfully evaluated chemistry/model with train-vs-validation gaps.",
        "- `combined_parameter_metrics.csv`: all per-parameter metrics for both train and validation splits.",
        "- `<CHEM>/mlp_generalization_gap.csv`: per-parameter MLP train/validation gaps.",
        "- `<CHEM>/nsf_generalization_gap.csv`: per-parameter NSF train/validation gaps, including coverage/width changes.",
        "- `<CHEM>/`: detailed train/validation plots and tables.",
        "",
    ]
    report_path.write_text("\n".join(lines))
    return report_path

def main():
    args = parse_args()
    output_root = args.output_root.expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    run_rows = []

    for chemistry in args.chemistry:
        print("\n" + "#" * 78)
        print(f"# Chemistry: {chemistry}")
        print("#" * 78)

        run_row = {
            "chemistry": chemistry,
            "dataset": "",
            "MLP": "skipped" if args.skip_mlp else "pending",
            "NSF": "skipped" if args.skip_nsf else "pending",
        }

        try:
            dataset = args.dataset if args.dataset is not None else discover_dataset(
                args.simulation_dir, chemistry
            )
            run_row["dataset"] = str(dataset)
            print(f"Dataset: {dataset}")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"DATASET ERROR: {message}", file=sys.stderr)
            if not args.skip_mlp:
                run_row["MLP"] = f"failed: {message}"
            if not args.skip_nsf:
                run_row["NSF"] = f"failed: {message}"
            run_rows.append(run_row)
            continue

        # Existing evaluation functions expect a single chemistry/dataset on args.
        local_args = argparse.Namespace(**vars(args))
        local_args.chemistry = chemistry
        local_args.dataset = dataset
        output_dir = output_root / chemistry
        output_dir.mkdir(parents=True, exist_ok=True)

        chem_summaries = []
        if not args.skip_mlp:
            print("=" * 78)
            print(f"Evaluating MLP: {chemistry}")
            print("=" * 78)
            try:
                summary = evaluate_mlp(local_args, output_dir)
                chem_summaries.append(summary)
                all_summaries.append(summary)
                run_row["MLP"] = "ok"
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                run_row["MLP"] = f"failed: {message}"
                print(f"MLP ERROR [{chemistry}]: {message}", file=sys.stderr)

        if not args.skip_nsf:
            print("=" * 78)
            print(f"Evaluating NSF: {chemistry}")
            print("=" * 78)
            try:
                summary = evaluate_nsf(local_args, output_dir)
                chem_summaries.append(summary)
                all_summaries.append(summary)
                run_row["NSF"] = "ok"
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                run_row["NSF"] = f"failed: {message}"
                print(f"NSF ERROR [{chemistry}]: {message}", file=sys.stderr)

        pd.DataFrame(chem_summaries).to_csv(output_dir / "model_summary.csv", index=False)
        run_rows.append(run_row)

    # Combined machine-readable outputs.
    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(output_root / "combined_model_summary.csv", index=False)

    status_df = pd.DataFrame(run_rows)
    status_df.to_csv(output_root / "evaluation_status.csv", index=False)

    parameter_metrics = collect_parameter_metrics(output_root, args.chemistry)
    parameter_metrics.to_csv(output_root / "combined_parameter_metrics.csv", index=False)

    report_path = write_combined_markdown_report(
        output_root,
        args.chemistry,
        run_rows,
        all_summaries,
        parameter_metrics,
    )

    print("\n" + "=" * 78)
    print("Combined evaluation complete")
    print("=" * 78)
    print(f"Report:             {report_path}")
    print(f"Model summary:      {output_root / 'combined_model_summary.csv'}")
    print(f"Parameter metrics:  {output_root / 'combined_parameter_metrics.csv'}")
    print(f"Evaluation status:  {output_root / 'evaluation_status.csv'}")

    n_failed = sum(
        1
        for row in run_rows
        for model in ("MLP", "NSF")
        if isinstance(row.get(model), str) and row[model].startswith("failed:")
    )
    if n_failed:
        print(f"WARNING: {n_failed} model evaluations failed; see evaluation_status.csv")


if __name__ == "__main__":
    main()
