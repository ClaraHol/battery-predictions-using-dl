#!/usr/bin/env python3
"""Train production residual MLP regressors from full voltage-time simulations.

Recommended location:
    project/src/models/train_production_MLPs.py

The trainer uses the same in-memory 100-D embedding as the production NSF
trainer. Saved full simulation curves are never modified.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.production_training_data import (  # noqa: E402
    CHEMISTRY_CONFIG,
    DEFAULT_NOISE_SD_V,
    N_EMBED_POINTS,
    load_production_training_data,
    save_json,
)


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
        hidden_features=256,
        num_blocks=9,
        dropout_probability=0.2,
        use_batch_norm=True,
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chemistry", required=True, choices=CHEMISTRY_CONFIG.keys())
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--simulation-tag", default="production_70_30_v1")
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--clip-max-norm", type=float, default=21.0)
    parser.add_argument("--embedding-seed", type=int, default=20261030)
    parser.add_argument("--noise-sd-v", type=float, default=DEFAULT_NOISE_SD_V)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-features", type=int, default=256)
    parser.add_argument("--res-blocks", type=int, default=9)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "models" / "MLP_models" / "production",
    )
    args = parser.parse_args()

    if args.max_epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        parser.error("epochs, patience, and batch size must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if not (0.0 < args.validation_fraction < 1.0):
        parser.error("--validation-fraction must lie in (0,1)")
    if args.noise_sd_v < 0:
        parser.error("--noise-sd-v must be nonnegative")
    if args.hidden_features <= 0 or args.res_blocks <= 0:
        parser.error("hidden features and residual blocks must be positive")
    if not (0.0 <= args.dropout < 1.0):
        parser.error("--dropout must lie in [0,1)")
    return args


def evaluate_mse(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for xb, thetab in loader:
            xb = xb.to(device, non_blocking=True)
            thetab = thetab.to(device, non_blocking=True)
            pred = model(xb)
            loss = loss_fn(pred, thetab)
            total_loss += float(loss.item()) * xb.shape[0]
            total_n += xb.shape[0]
    return total_loss / max(total_n, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Python executable:", sys.executable)
    print("Python version:", sys.version)
    print("Device:", device)
    print("Chemistry:", args.chemistry)

    data = load_production_training_data(
        project_root=PROJECT_ROOT,
        chemistry=args.chemistry,
        dataset_path=args.dataset,
        simulation_tag=args.simulation_tag,
        n_points=N_EMBED_POINTS,
        noise_sd_v=args.noise_sd_v,
        embedding_seed=args.embedding_seed,
    )

    theta = data["theta"].float()
    x = data["x"].float()
    prior_min = data["active_prior_low"].float()
    prior_max = data["active_prior_high"].float()
    prior_range = prior_max - prior_min
    parameter_names = data["parameter_names"]

    if torch.any(prior_range <= 0):
        raise ValueError("Every active prior bound must satisfy high > low.")

    # Use the ACTIVE sampling support, not the original chemistry module bounds.
    # This correctly scales 25R D_s_p over [-14,-10] in the production run.
    theta_normalized = (theta - prior_min) / prior_range

    print(f"Production training pairs: theta={tuple(theta.shape)}, x={tuple(x.shape)}")
    print(
        "Observation normalization: "
        f"V=[{data['manifest']['embedding']['V_cut_lb']}, "
        f"{data['manifest']['embedding']['V_cut_ub']}] V, "
        f"t_typ={data['manifest']['embedding']['t_typ_s']:.3f} s"
    )
    if args.chemistry == "M1A":
        assert data["manifest"]["embedding"]["V_cut_ub"] == 3.6
        print("M1A normalization correction active: V_cut_ub=3.6 V")

    n = len(theta_normalized)
    n_val = max(1, int(n * args.validation_fraction))
    generator = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=generator)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_dataset = torch.utils.data.TensorDataset(
        x[train_idx], theta_normalized[train_idx]
    )
    val_dataset = torch.utils.data.TensorDataset(
        x[val_idx], theta_normalized[val_idx]
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=(device == "cuda"),
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=max(args.batch_size, 2048),
        shuffle=False,
        pin_memory=(device == "cuda"),
    )

    model = ResidualNetRegressor(
        in_features=x.shape[1],
        out_features=theta.shape[1],
        hidden_features=args.hidden_features,
        num_blocks=args.res_blocks,
        dropout_probability=args.dropout,
        use_batch_norm=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"MLP regressor parameter count: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.8,
        patience=3,
        min_lr=1e-8,
    )

    output_dir = args.output_root.expanduser() / args.chemistry
    output_dir.mkdir(parents=True, exist_ok=True)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_state = None
    epochs_since_improvement = 0

    print("Starting MLP training")
    start = time.time()

    for epoch in range(args.max_epochs):
        model.train()
        total_loss = 0.0
        total_n = 0

        for xb, thetab in train_loader:
            xb = xb.to(device, non_blocking=True)
            thetab = thetab.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, thetab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_max_norm)
            optimizer.step()

            total_loss += float(loss.item()) * xb.shape[0]
            total_n += xb.shape[0]

        train_loss = total_loss / max(total_n, 1)
        val_loss = evaluate_mse(model, val_loader, loss_fn, device)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch + 1:4d} | Train {train_loss:.6f} | "
            f"Val {val_loss:.6f} | LR {current_lr:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        if epochs_since_improvement >= args.patience:
            print(
                f"Early stopping at epoch {epoch + 1}: no validation improvement "
                f"for {args.patience} epochs."
            )
            break

    elapsed = time.time() - start
    if best_state is not None:
        model.load_state_dict(best_state)

    model_path = output_dir / f"mlp_{args.chemistry}_production.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "prior_min": prior_min,
            "prior_max": prior_max,
            "parameter_names": parameter_names,
            "model_config": {
                "in_features": int(x.shape[1]),
                "out_features": int(theta.shape[1]),
                "hidden_features": int(args.hidden_features),
                "num_blocks": int(args.res_blocks),
                "dropout_probability": float(args.dropout),
                "use_batch_norm": True,
            },
            "embedding_config": data["manifest"]["embedding"],
            "source_indices": data["source_indices"],
        },
        model_path,
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train_losses, label="training_loss")
    ax.plot(val_losses, label="validation_loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss (active-prior-normalized parameters)")
    ax.set_title(f"Production MLP training: {args.chemistry}")
    ax.legend()
    fig.savefig(
        output_dir / f"mlp_training_summary_{args.chemistry}_production.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    manifest = {
        **data["manifest"],
        "trainer": "production_residual_MLP",
        "training_seed": int(args.seed),
        "max_epochs": int(args.max_epochs),
        "epochs_completed": int(len(train_losses)),
        "early_stopping_patience": int(args.patience),
        "batch_size": int(args.batch_size),
        "learning_rate_initial": float(args.learning_rate),
        "validation_fraction": float(args.validation_fraction),
        "clip_max_norm": float(args.clip_max_norm),
        "hidden_features": int(args.hidden_features),
        "residual_blocks": int(args.res_blocks),
        "dropout": float(args.dropout),
        "parameter_count": int(n_params),
        "best_validation_loss": float(best_val_loss),
        "training_time_s": float(elapsed),
        "target_normalization": "(theta-active_prior_low)/(active_prior_high-active_prior_low)",
        "device": str(device),
    }
    save_json(manifest, output_dir / f"training_manifest_{args.chemistry}_production.json")

    print(f"Training time: {elapsed:.1f} s")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Saved model: {model_path}")
    print(f"Saved production manifest to {output_dir}")


if __name__ == "__main__":
    main()
