#!/usr/bin/env python3
"""Train production NSF/NPE models from saved full voltage-time simulations.

Recommended location:
    project/src/models/train_production_NSFs.py

Unlike the legacy trainer, this script does not load a precomputed embedding.
It loads the final production full-curve simulation file and constructs the
100-D observation representation in memory using production_training_data.py.
The stored full curves are never modified.
"""

from __future__ import annotations

import argparse
import importlib
import pickle
import sys
import time
from pathlib import Path

import torch

from sbi import utils as sbi_utils
from sbi.analysis import plot_summary
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils.user_input_checks import process_prior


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chemistry", required=True, choices=CHEMISTRY_CONFIG.keys())
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--simulation-tag", default="production_70_30_v1")
    parser.add_argument("--max-epochs", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--clip-max-norm", type=float, default=21.0)
    parser.add_argument("--embedding-seed", type=int, default=20261030)
    parser.add_argument("--noise-sd-v", type=float, default=DEFAULT_NOISE_SD_V)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "models" / "SBI_models" / "production",
    )
    args = parser.parse_args()

    if args.max_epochs <= 0:
        parser.error("--max-epochs must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if not (0.0 < args.validation_fraction < 1.0):
        parser.error("--validation-fraction must lie in (0,1)")
    if args.noise_sd_v < 0:
        parser.error("--noise-sd-v must be nonnegative")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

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

    theta = data["theta"]
    x = data["x"]
    parameter_names = data["parameter_names"]
    prior_low = data["active_prior_low"]
    prior_high = data["active_prior_high"]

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

    # The active BoxUniform records parameter support (including 25R D_s_p >= -14).
    # The actual production theta distribution is the screened 0/70/30 mixture
    # stored in the simulation file. NPE is therefore trained directly on that
    # empirical production joint distribution.
    prior = sbi_utils.BoxUniform(low=prior_low, high=prior_high)
    prior, _, _ = process_prior(prior)

    density_estimator = posterior_nn(model="nsf", z_score_x="structured")
    inference = NPE(
        show_progress_bars=True,
        prior=prior,
        density_estimator=density_estimator,
        device=device,
    )
    inference = inference.append_simulations(
        theta,
        x,
        data_device=device,
    )

    output_dir = args.output_root.expanduser() / args.chemistry
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        **data["manifest"],
        "trainer": "production_NSF_NPE",
        "training_seed": int(args.seed),
        "max_epochs": int(args.max_epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "validation_fraction": float(args.validation_fraction),
        "clip_max_norm": float(args.clip_max_norm),
        "device": str(device),
        "parameter_support_note": (
            "BoxUniform uses active recorded parameter bounds; training samples "
            "follow the screened stratified production distribution."
        ),
    }

    print("Starting NSF/NPE training")
    start = time.time()
    inference.train(
        show_train_summary=True,
        max_num_epochs=args.max_epochs,
        learning_rate=args.learning_rate,
        training_batch_size=args.batch_size,
        validation_fraction=args.validation_fraction,
        clip_max_norm=args.clip_max_norm,
    )
    elapsed = time.time() - start
    manifest["training_time_s"] = float(elapsed)

    model_path = output_dir / f"inference_{args.chemistry}_production.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(inference, handle)

    # Save the indices used from the full simulation payload so any posterior
    # validation can map a training row back to its exact physical curve.
    torch.save(
        {
            "source_indices": data["source_indices"],
            "parameter_names": parameter_names,
            "active_prior_low": prior_low,
            "active_prior_high": prior_high,
            "embedding_config": data["manifest"]["embedding"],
        },
        output_dir / f"training_data_index_{args.chemistry}_production.pt",
    )

    fig, _ = plot_summary(
        inference,
        tags=["training_loss", "validation_loss"],
        figsize=(10, 4),
    )
    fig.savefig(
        output_dir / f"training_summary_{args.chemistry}_production.png",
        dpi=150,
        bbox_inches="tight",
    )

    save_json(manifest, output_dir / f"training_manifest_{args.chemistry}_production.json")

    print(f"Training time: {elapsed:.1f} s")
    print(f"Saved inference: {model_path}")
    print(f"Saved production manifest to {output_dir}")


if __name__ == "__main__":
    main()
