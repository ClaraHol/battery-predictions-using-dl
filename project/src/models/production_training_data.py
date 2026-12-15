#!/usr/bin/env python3
"""Shared data loading and observation embedding for production battery models.

Recommended location:
    project/src/models/production_training_data.py

The production simulation files contain full, noiseless [time_s, voltage_V]
curves. This module converts successful curves to the same 100-D observation
representation used by the original SBI pipeline, without modifying the saved
simulation file:

    t_norm = t / t_typ
    v_norm = (V + epsilon_V - V_cut_lb) / (V_cut_ub - V_cut_lb)
    x_i = sqrt(t_norm_i**2 + v_norm_i**2)

where epsilon_V ~ Normal(0, 5 mV) by default.

Important correction:
    M1A uses V_cut_ub = 3.6 V here. The historical 2.6 V value was an
    observation-normalization typo, not the simulator voltage cutoff.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


N_EMBED_POINTS = 100
DEFAULT_NOISE_SD_V = 0.005

CHEMISTRY_CONFIG = {
    "25R": {
        "params_module": "src.simulation.parameters.parameter_25R",
        "Q_rated_Ah": 2.5,
        "current_A": -1.25,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.2,
    },
    "HG2": {
        "params_module": "src.simulation.parameters.parameter_HG2",
        "Q_rated_Ah": 3.0,
        "current_A": -1.5,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.2,
    },
    "M1A": {
        "params_module": "src.simulation.parameters.parameter_M1A",
        "Q_rated_Ah": 1.1,
        "current_A": -0.55,
        "V_cut_lb": 2.0,
        "V_cut_ub": 3.6,  # corrected observation normalization
    },
    "MJ1": {
        "params_module": "src.simulation.parameters.parameter_MJ1",
        "Q_rated_Ah": 3.5,
        "current_A": 3.5,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.2,
    },
    "PA": {
        "params_module": "src.simulation.parameters.parameter_PA",
        "Q_rated_Ah": 74.273,
        "current_A": 24.33,
        "V_cut_lb": 2.75,
        "V_cut_ub": 4.2,
    },
    "PBC": {
        "params_module": "src.simulation.parameters.parameter_PBC",
        "Q_rated_Ah": 76.0,
        "current_A": 25.43,
        "V_cut_lb": 2.75,
        "V_cut_ub": 4.2,
    },
    "PD": {
        "params_module": "src.simulation.parameters.parameter_PD",
        "Q_rated_Ah": 83.456,
        "current_A": 28.0,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.15,
    },
    "VTC5A": {
        "params_module": "src.simulation.parameters.parameter_VTC5A",
        "Q_rated_Ah": 2.5,
        "current_A": 2.5,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.25,
    },
    "VTC6": {
        "params_module": "src.simulation.parameters.parameter_VTC6",
        "Q_rated_Ah": 3.0,
        "current_A": 0.6,
        "V_cut_lb": 2.5,
        "V_cut_ub": 4.25,
    },
}


def torch_load_compat(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def resolve_production_dataset(
    project_root: Path,
    chemistry: str,
    dataset_path: Path | None = None,
    simulation_tag: str = "production_70_30_v1",
) -> Path:
    """Resolve the final production full-curve simulation file."""
    if dataset_path is not None:
        path = dataset_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    simulation_dir = (
        project_root
        / "models"
        / "simulation_experiments"
        / "capacity_stratified"
        / "simulations"
    )

    exact = (
        simulation_dir
        / f"capacity_stratified_{chemistry}_n50000_simulated_{simulation_tag}.pt"
    )
    if exact.is_file():
        return exact

    # Permit a different n only when there is exactly one unambiguous final file.
    matches = sorted(
        simulation_dir.glob(
            f"capacity_stratified_{chemistry}_n*_simulated_{simulation_tag}.pt"
        )
    )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            f"No production full-curve dataset found for {chemistry} in "
            f"{simulation_dir}. Expected {exact.name}, or pass --dataset explicitly."
        )
    raise RuntimeError(
        f"Multiple production datasets match {chemistry}: "
        + ", ".join(str(p) for p in matches)
        + ". Pass --dataset explicitly."
    )


def _active_parameter_bounds(payload: dict, parameter_names: list[str]):
    """Return active sampling bounds recorded by the production sampler."""
    metadata = payload.get("metadata", {})
    sampling = metadata.get("sampling_metadata", metadata)

    low = sampling.get("prior_low")
    high = sampling.get("prior_high")

    if low is None or high is None:
        raise ValueError(
            "Production simulation metadata does not contain active prior_low/prior_high. "
            "These bounds are required so 25R's narrowed D_s_p range is preserved."
        )

    low = torch.as_tensor(low, dtype=torch.float32)
    high = torch.as_tensor(high, dtype=torch.float32)

    if low.shape != (len(parameter_names),) or high.shape != (len(parameter_names),):
        raise ValueError(
            f"Active prior bounds have shapes {tuple(low.shape)}, {tuple(high.shape)}; "
            f"expected ({len(parameter_names)},)."
        )
    if torch.any(high <= low):
        raise ValueError("Invalid active prior bounds in production metadata.")

    return low, high


def _embed_one_curve(
    curve: np.ndarray,
    *,
    t_typ_s: float,
    v_cut_lb: float,
    v_cut_ub: float,
    n_points: int,
    noise_sd_v: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Convert one NaN-padded full curve into the original 100-D representation."""
    curve = np.asarray(curve, dtype=float)
    if curve.ndim != 2 or curve.shape[1] != 2:
        raise ValueError(f"Expected curve shape (N,2), got {curve.shape}")

    time = curve[:, 0]
    voltage = curve[:, 1]
    finite = np.isfinite(time) & np.isfinite(voltage)
    time = time[finite]
    voltage = voltage[finite]

    if len(time) < 2:
        raise ValueError("Curve contains fewer than two finite time-voltage points.")

    # Preserve original ordering but remove duplicate/non-increasing timestamps.
    keep = np.r_[True, np.diff(time) > 0]
    time = time[keep]
    voltage = voltage[keep]
    if len(time) < 2:
        raise ValueError("Curve contains fewer than two unique timestamps.")

    # Re-zero defensively. Production simulator normally begins at t=0.
    time = time - time[0]
    if not np.isfinite(time[-1]) or time[-1] <= 0:
        raise ValueError("Curve has non-positive final time.")

    sample_t = np.linspace(0.0, float(time[-1]), n_points, dtype=float)
    sample_v = np.interp(sample_t, time, voltage)

    # Match the historical training procedure: add 5 mV Gaussian noise to
    # voltage BEFORE voltage normalization. This is performed on a new array;
    # the stored full-curve simulation file is never modified.
    if noise_sd_v > 0:
        sample_v = sample_v + rng.normal(0.0, noise_sd_v, size=n_points)

    t_norm = sample_t / float(t_typ_s)
    v_norm = (sample_v - float(v_cut_lb)) / float(v_cut_ub - v_cut_lb)
    embedding = np.sqrt(t_norm * t_norm + v_norm * v_norm)

    if not np.isfinite(embedding).all():
        raise ValueError("Non-finite value generated in observation embedding.")

    return embedding.astype(np.float32, copy=False)


def load_production_training_data(
    *,
    project_root: Path,
    chemistry: str,
    dataset_path: Path | None = None,
    simulation_tag: str = "production_70_30_v1",
    n_points: int = N_EMBED_POINTS,
    noise_sd_v: float = DEFAULT_NOISE_SD_V,
    embedding_seed: int = 20261030,
):
    """Load full production curves and create an in-memory training embedding.

    Returns a dict containing successful theta/x pairs, active parameter bounds,
    source indices and a serializable manifest. The source .pt file is read only.
    """
    if chemistry not in CHEMISTRY_CONFIG:
        raise KeyError(f"Unknown chemistry {chemistry!r}")
    if n_points < 2:
        raise ValueError("n_points must be >= 2")
    if noise_sd_v < 0:
        raise ValueError("noise_sd_v must be nonnegative")

    config = CHEMISTRY_CONFIG[chemistry]
    path = resolve_production_dataset(
        project_root,
        chemistry,
        dataset_path=dataset_path,
        simulation_tag=simulation_tag,
    )
    payload = torch_load_compat(path)

    required = {"parameter_names", "theta", "curves", "success"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"Production simulation file is missing keys: {sorted(missing)}")

    parameter_names = list(payload["parameter_names"])
    theta_all = torch.as_tensor(payload["theta"], dtype=torch.float32).cpu()
    curves_all = torch.as_tensor(payload["curves"], dtype=torch.float32).cpu()
    success = torch.as_tensor(payload["success"], dtype=torch.bool).cpu()

    if theta_all.ndim != 2 or theta_all.shape[1] != len(parameter_names):
        raise ValueError(
            f"theta shape {tuple(theta_all.shape)} does not match "
            f"{len(parameter_names)} parameter names."
        )
    if curves_all.ndim != 3 or curves_all.shape[0] != len(theta_all) or curves_all.shape[2] != 2:
        raise ValueError(
            f"Expected curves shape (N,T,2) matching theta; got {tuple(curves_all.shape)}."
        )
    if len(success) != len(theta_all):
        raise ValueError("success length does not match theta length.")

    active_prior_low, active_prior_high = _active_parameter_bounds(payload, parameter_names)

    valid_theta = torch.isfinite(theta_all).all(dim=1)
    candidate_mask = success & valid_theta
    candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).reshape(-1).numpy()

    q_rated = float(config["Q_rated_Ah"])
    current = float(config["current_A"])
    t_typ_s = abs(3600.0 * q_rated / current)
    v_cut_lb = float(config["V_cut_lb"])
    v_cut_ub = float(config["V_cut_ub"])

    rng = np.random.default_rng(embedding_seed)
    x_rows = []
    kept_indices = []
    embedding_failures = []

    curves_np = curves_all.numpy()
    for idx in candidate_indices:
        try:
            x_rows.append(
                _embed_one_curve(
                    curves_np[int(idx)],
                    t_typ_s=t_typ_s,
                    v_cut_lb=v_cut_lb,
                    v_cut_ub=v_cut_ub,
                    n_points=n_points,
                    noise_sd_v=noise_sd_v,
                    rng=rng,
                )
            )
            kept_indices.append(int(idx))
        except Exception as exc:
            embedding_failures.append(
                {"simulation_index": int(idx), "reason": f"{type(exc).__name__}: {exc}"}
            )

    if not x_rows:
        raise RuntimeError(f"No valid production curves could be embedded for {chemistry}.")

    x = torch.from_numpy(np.stack(x_rows, axis=0)).float()
    kept_indices_tensor = torch.as_tensor(kept_indices, dtype=torch.long)
    theta = theta_all[kept_indices_tensor].float()

    if not torch.isfinite(x).all() or not torch.isfinite(theta).all():
        raise RuntimeError("Non-finite values remain after production embedding/filtering.")

    manifest = {
        "chemistry": chemistry,
        "source_dataset": str(path),
        "source_dataset_sha256": sha256_file(path),
        "simulation_tag": simulation_tag,
        "n_saved_simulations": int(len(theta_all)),
        "n_simulator_success": int(success.sum()),
        "n_candidate_after_theta_finite_check": int(len(candidate_indices)),
        "n_embedding_failures": int(len(embedding_failures)),
        "n_training_pairs": int(len(theta)),
        "parameter_names": parameter_names,
        "active_prior_low": active_prior_low.tolist(),
        "active_prior_high": active_prior_high.tolist(),
        "embedding": {
            "name": "nsf100_radial_time_voltage",
            "n_points": int(n_points),
            "time_sampling": "uniform from 0 to each curve's final valid time",
            "interpolation": "linear",
            "t_typ_s": float(t_typ_s),
            "Q_rated_Ah": q_rated,
            "current_A": current,
            "V_cut_lb": v_cut_lb,
            "V_cut_ub": v_cut_ub,
            "voltage_noise_sd_V": float(noise_sd_v),
            "voltage_noise_seed": int(embedding_seed),
            "formula": "sqrt((t/t_typ)^2 + ((V+noise-V_cut_lb)/(V_cut_ub-V_cut_lb))^2)",
            "m1a_normalization_fix": bool(chemistry == "M1A"),
        },
        "source_data_modified": False,
        "embedding_failures": embedding_failures,
    }

    return {
        "theta": theta,
        "x": x,
        "source_indices": kept_indices_tensor,
        "parameter_names": parameter_names,
        "active_prior_low": active_prior_low,
        "active_prior_high": active_prior_high,
        "manifest": manifest,
        "source_payload_metadata": payload.get("metadata", {}),
    }


def save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2)
