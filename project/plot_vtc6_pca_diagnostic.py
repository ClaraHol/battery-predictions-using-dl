#!/usr/bin/env python3
"""
VTC6 PCA diagnostic for the observation OOD result.

This script answers two questions:

1. Where do the VTC6 experimental curves sit relative to the original and
   revised simulation clouds when the exact 100-D NSF observation input is
   projected into PCA space?

2. Is the strong kNN OOD result mainly a high-dimensional effect?
   The script recalibrates held-out-simulation kNN distances in:
       - the full standardized 100-D NSF representation,
       - PCA-2 space,
       - PCA-3 space,
   and reports experimental distance / held-out-control p99 for each.

The NSF observation representation is the same hand-defined preprocessing used
by the project OOD analysis:

    v_norm = (V - V_cut_lb) / (V_cut_ub - V_cut_lb)
    t_norm = t / t_typ
    y_i    = sqrt(t_norm_i**2 + v_norm_i**2)

Simulation voltage noise of 5 mV is added before embedding, matching the
training/OOD pipeline. Experimental curves are not noised.

Expected project files
----------------------
Original simulations:
    models/Full_simulations/dataset_VTC6_full_curves.pt

Revised simulations:
    models/simulation_experiments/capacity_stratified/simulations/
        capacity_stratified_VTC6_simulated.pt

Experimental curves:
    /work3/s214728/battery-predictions/processed_data/vtc6/
        vtc6_all_curves.parquet

Example
-------
python3 plot_vtc6_pca_diagnostic.py

Optional explicit paths:
python3 plot_vtc6_pca_diagnostic.py \
    --project-root /path/to/project \
    --experimental-file /path/to/vtc6_all_curves.parquet \
    --output-dir ./vtc6_pca_diagnostic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


N_OBS = 100
SIMULATION_NOISE_SD_V = 0.005
N_SPLITS = 5
CONTROL_FRACTION = 0.20
K_NEIGHBORS = 5

Q_RATED_AH = 3.0
CURRENT_A = 0.6
V_CUT_LB = 2.5
V_CUT_UB = 4.25
T_TYP_S = abs(3600.0 * Q_RATED_AH / CURRENT_A)

TIME_COLUMN_CANDIDATES = [
    "time_s",
    "Time_s",
    "time",
    "Time [s]",
    "Test_Time (s)",
]

VOLTAGE_COLUMN_CANDIDATES = [
    "voltage_V",
    "Voltage_V",
    "voltage",
    "Voltage (V)",
    "Terminal voltage [V]",
]


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    candidates = [here.parent, *here.parents, Path.cwd().resolve(), *Path.cwd().resolve().parents]
    for parent in candidates:
        if (parent / "models" / "Full_simulations").is_dir():
            return parent
    raise RuntimeError(
        "Could not locate the project root. Pass --project-root explicitly."
    )


def load_torch(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def to_numpy(value, dtype=None):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    else:
        value = np.asarray(value)
    if dtype is not None:
        value = value.astype(dtype)
    return value


def first_existing_column(columns, candidates, kind: str, source: Path) -> str:
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(
        f"Could not find {kind} column in {source}; tried {candidates}; "
        f"available={list(columns)}"
    )


def clean_curve(time, voltage):
    t = np.asarray(time, dtype=float)
    v = np.asarray(voltage, dtype=float)

    finite = np.isfinite(t) & np.isfinite(v)
    t = t[finite]
    v = v[finite]
    if len(t) < 2:
        return None

    order = np.argsort(t, kind="stable")
    t = t[order]
    v = v[order]

    unique_t, inv = np.unique(t, return_inverse=True)
    if len(unique_t) < 2:
        return None

    if len(unique_t) != len(t):
        sums = np.zeros(len(unique_t), dtype=float)
        counts = np.zeros(len(unique_t), dtype=float)
        np.add.at(sums, inv, v)
        np.add.at(counts, inv, 1.0)
        t = unique_t
        v = sums / counts

    t = t - t[0]
    if not np.isfinite(t[-1]) or t[-1] <= 0:
        return None

    return t, v


def nsf100_embedding(time, voltage, *, noise_sd_v=0.0, rng=None):
    cleaned = clean_curve(time, voltage)
    if cleaned is None:
        return None

    t, v = cleaned
    sample_t = np.linspace(0.0, float(t[-1]), N_OBS)
    sample_v = np.interp(sample_t, t, v)

    if noise_sd_v > 0:
        if rng is None:
            raise ValueError("rng is required when voltage noise is requested")
        sample_v = sample_v + rng.normal(0.0, noise_sd_v, size=N_OBS)

    v_norm = (sample_v - V_CUT_LB) / (V_CUT_UB - V_CUT_LB)
    t_norm = sample_t / T_TYP_S
    embedding = np.sqrt(t_norm**2 + v_norm**2)

    if not np.isfinite(embedding).all():
        return None
    return embedding


def load_simulation_embeddings(path: Path, *, seed: int) -> np.ndarray:
    payload = load_torch(path)

    if isinstance(payload, dict):
        if "curves" not in payload:
            raise ValueError(f"No 'curves' entry in {path}")
        curves = to_numpy(payload["curves"], dtype=float)
        success = to_numpy(
            payload.get("success", np.ones(len(curves), dtype=bool)),
            dtype=bool,
        )
    elif isinstance(payload, (tuple, list)) and len(payload) == 2:
        _, curves = payload
        curves = to_numpy(curves, dtype=float)
        success = np.ones(len(curves), dtype=bool)
    else:
        raise ValueError(f"Unsupported simulation payload in {path}: {type(payload)}")

    if curves.ndim != 3 or curves.shape[2] != 2:
        raise ValueError(f"Expected curves with shape (N, points, 2); got {curves.shape}")

    finite_points = np.sum(
        np.isfinite(curves[:, :, 0]) & np.isfinite(curves[:, :, 1]), axis=1
    )
    usable = success & (finite_points >= 2)
    curves = curves[usable]

    rng = np.random.default_rng(seed)
    rows = []
    for curve in curves:
        emb = nsf100_embedding(
            curve[:, 0],
            curve[:, 1],
            noise_sd_v=SIMULATION_NOISE_SD_V,
            rng=rng,
        )
        if emb is not None:
            rows.append(emb)

    if not rows:
        raise RuntimeError(f"No usable simulation curves in {path}")

    return np.asarray(rows, dtype=float)


def load_experimental_embeddings(path: Path):
    df = pd.read_parquet(path)

    time_col = first_existing_column(df.columns, TIME_COLUMN_CANDIDATES, "time", path)
    voltage_col = first_existing_column(
        df.columns, VOLTAGE_COLUMN_CANDIDATES, "voltage", path
    )

    if "cell_id" not in df.columns:
        raise ValueError(f"No cell_id column in {path}")

    group_cols = ["cell_id"]
    if "curve_type" in df.columns:
        group_cols.append("curve_type")

    embeddings = []
    meta = []

    for keys, group in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        cell_id = str(keys[0])
        curve_type = str(keys[1]) if len(keys) > 1 else "all"

        emb = nsf100_embedding(
            pd.to_numeric(group[time_col], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(group[voltage_col], errors="coerce").to_numpy(dtype=float),
        )
        if emb is None:
            continue

        embeddings.append(emb)
        meta.append({"cell_id": cell_id, "curve_type": curve_type})

    if not embeddings:
        raise RuntimeError(f"No usable experimental curves in {path}")

    return np.asarray(embeddings, dtype=float), pd.DataFrame(meta)


def highest_density_thresholds(z: np.ndarray, masses=(0.95, 0.99)):
    flat = np.asarray(z, dtype=float).ravel()
    order = np.argsort(flat)[::-1]
    sorted_z = flat[order]
    cumulative = np.cumsum(sorted_z)
    cumulative /= cumulative[-1]

    result = {}
    for mass in masses:
        idx = int(np.searchsorted(cumulative, mass, side="left"))
        idx = min(idx, len(sorted_z) - 1)
        result[mass] = float(sorted_z[idx])
    return result


def add_kde_mass_contours(ax, points: np.ndarray):
    points = np.asarray(points, dtype=float)
    if len(points) < 20:
        return

    if len(points) > 3000:
        idx = np.linspace(0, len(points) - 1, 3000).astype(int)
        fit_points = points[idx]
    else:
        fit_points = points

    try:
        kde = gaussian_kde(fit_points.T)
    except np.linalg.LinAlgError:
        return

    x_lo, x_hi = np.percentile(points[:, 0], [0.2, 99.8])
    y_lo, y_hi = np.percentile(points[:, 1], [0.2, 99.8])
    x_pad = 0.12 * max(x_hi - x_lo, 1e-6)
    y_pad = 0.12 * max(y_hi - y_lo, 1e-6)

    xx, yy = np.meshgrid(
        np.linspace(x_lo - x_pad, x_hi + x_pad, 180),
        np.linspace(y_lo - y_pad, y_hi + y_pad, 180),
    )
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    threshold = highest_density_thresholds(zz, masses=(0.95, 0.99))

    ax.contour(
        xx,
        yy,
        zz,
        levels=[threshold[0.99], threshold[0.95]],
        colors=["0.45", "0.15"],
        linestyles=[":", "-"],
        linewidths=[1.5, 1.8],
        zorder=3,
    )


def fit_common_pca(old_embeddings, new_embeddings, *, seed: int):
    rng = np.random.default_rng(seed)
    n_fit = min(len(old_embeddings), len(new_embeddings), 3000)

    old_fit = old_embeddings[rng.choice(len(old_embeddings), n_fit, replace=False)]
    new_fit = new_embeddings[rng.choice(len(new_embeddings), n_fit, replace=False)]
    fit_matrix = np.vstack([old_fit, new_fit])

    scaler = StandardScaler().fit(fit_matrix)
    pca = PCA(n_components=3, random_state=seed).fit(scaler.transform(fit_matrix))
    return scaler, pca


def scatter_experiments(ax, exp_xy, meta, x_idx, y_idx):
    marker_by_type = {
        "efc0": "x",
        "efc50_lower": "o",
        "efc50_upper": "^",
    }

    for curve_type in meta["curve_type"].unique():
        mask = meta["curve_type"].eq(curve_type).to_numpy()
        marker = marker_by_type.get(curve_type, "x")

        if marker == "x":
            ax.scatter(
                exp_xy[mask, x_idx],
                exp_xy[mask, y_idx],
                marker=marker,
                s=55,
                c="tab:red",
                linewidths=1.7,
                label=curve_type,
                zorder=5,
            )
        else:
            ax.scatter(
                exp_xy[mask, x_idx],
                exp_xy[mask, y_idx],
                marker=marker,
                s=45,
                facecolors="none",
                edgecolors="tab:red",
                linewidths=1.4,
                label=curve_type,
                zorder=5,
            )


def plot_common_pca(old_embeddings, new_embeddings, exp_embeddings, exp_meta, output_path, *, seed):
    scaler, pca = fit_common_pca(old_embeddings, new_embeddings, seed=seed)

    old_xyz = pca.transform(scaler.transform(old_embeddings))
    new_xyz = pca.transform(scaler.transform(new_embeddings))
    exp_xyz = pca.transform(scaler.transform(exp_embeddings))

    rng = np.random.default_rng(seed + 100)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.0))

    panel_specs = [
        (axes[0, 0], old_xyz, 0, 1, "Original simulations: PC1 vs PC2"),
        (axes[0, 1], new_xyz, 0, 1, "Revised simulations: PC1 vs PC2"),
        (axes[1, 0], old_xyz, 0, 2, "Original simulations: PC1 vs PC3"),
        (axes[1, 1], new_xyz, 0, 2, "Revised simulations: PC1 vs PC3"),
    ]

    # Pairwise shared limits for direct comparison.
    limits = {}
    for x_idx, y_idx in [(0, 1), (0, 2)]:
        all_points = np.vstack([old_xyz[:, [x_idx, y_idx]], new_xyz[:, [x_idx, y_idx]], exp_xyz[:, [x_idx, y_idx]]])
        x_lo, x_hi = np.percentile(all_points[:, 0], [0.1, 99.9])
        y_lo, y_hi = np.percentile(all_points[:, 1], [0.1, 99.9])
        x_pad = 0.08 * max(x_hi - x_lo, 1e-6)
        y_pad = 0.08 * max(y_hi - y_lo, 1e-6)
        limits[(x_idx, y_idx)] = (x_lo - x_pad, x_hi + x_pad, y_lo - y_pad, y_hi + y_pad)

    for ax, sim_xyz, x_idx, y_idx, title in panel_specs:
        draw = sim_xyz
        if len(draw) > 5000:
            draw = draw[rng.choice(len(draw), 5000, replace=False)]

        ax.scatter(
            draw[:, x_idx],
            draw[:, y_idx],
            s=8,
            alpha=0.10,
            c="0.25",
            linewidths=0,
            rasterized=True,
            label="Simulations",
            zorder=1,
        )
        add_kde_mass_contours(ax, sim_xyz[:, [x_idx, y_idx]])
        scatter_experiments(ax, exp_xyz, exp_meta, x_idx, y_idx)

        x0, x1, y0, y1 = limits[(x_idx, y_idx)]
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xlabel(f"PC{x_idx + 1} ({100*pca.explained_variance_ratio_[x_idx]:.1f}% variance)")
        ax.set_ylabel(f"PC{y_idx + 1} ({100*pca.explained_variance_ratio_[y_idx]:.1f}% variance)")
        ax.set_title(title)
        ax.grid(alpha=0.18)

    contour_legend = [
        Line2D([0], [0], color="0.15", lw=1.8, ls="-", label="95% simulation density region"),
        Line2D([0], [0], color="0.45", lw=1.5, ls=":", label="99% simulation density region"),
    ]
    handles, labels = axes[0, 1].get_legend_handles_labels()
    dedup = {}
    for handle, label in zip(handles, labels):
        dedup.setdefault(label, handle)

    fig.legend(
        list(dedup.values()) + contour_legend,
        list(dedup.keys()) + [h.get_label() for h in contour_legend],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=5,
        frameon=True,
        fontsize=9,
    )

    cumulative_3 = float(np.sum(pca.explained_variance_ratio_[:3]))
    fig.suptitle(
        "VTC6 experimental observations in a common PCA projection of the exact NSF input space\n"
        f"First 3 PCs explain {100*cumulative_3:.1f}% of standardized simulation variance",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    return scaler, pca


def mean_knn_distance(reference, query, k=K_NEIGHBORS):
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(reference)
    distances, _ = nn.kneighbors(query)
    return distances.mean(axis=1)


def calibrate_distance_space(sim_embeddings, exp_embeddings, *, dimension: str, seed: int):
    """Repeated held-out-control calibration for one simulation family."""
    rng = np.random.default_rng(seed)
    n = len(sim_embeddings)
    n_control = max(K_NEIGHBORS + 1, int(round(CONTROL_FRACTION * n)))

    per_curve_ratios = []
    control_ratios_all = []

    for split in range(N_SPLITS):
        perm = rng.permutation(n)
        control_idx = perm[:n_control]
        reference_idx = perm[n_control:]

        reference_raw = sim_embeddings[reference_idx]
        control_raw = sim_embeddings[control_idx]

        scaler = StandardScaler().fit(reference_raw)
        reference_std = scaler.transform(reference_raw)
        control_std = scaler.transform(control_raw)
        exp_std = scaler.transform(exp_embeddings)

        if dimension == "full100":
            reference_space = reference_std
            control_space = control_std
            exp_space = exp_std
        elif dimension in {"pca2", "pca3"}:
            n_components = int(dimension[-1])
            pca = PCA(n_components=n_components, random_state=seed + split)
            reference_space = pca.fit_transform(reference_std)
            control_space = pca.transform(control_std)
            exp_space = pca.transform(exp_std)
        else:
            raise ValueError(dimension)

        control_d = mean_knn_distance(reference_space, control_space)
        exp_d = mean_knn_distance(reference_space, exp_space)
        p99 = float(np.quantile(control_d, 0.99))

        if p99 <= 0 or not np.isfinite(p99):
            raise RuntimeError(f"Invalid p99 in {dimension}, split {split}: {p99}")

        control_ratios_all.append(control_d / p99)
        per_curve_ratios.append(exp_d / p99)

    per_curve_ratios = np.vstack(per_curve_ratios)
    median_per_curve = np.median(per_curve_ratios, axis=0)
    controls = np.concatenate(control_ratios_all)

    return {
        "median_per_curve": median_per_curve,
        "controls": controls,
        "median_experimental_ratio": float(np.median(median_per_curve)),
        "fraction_experimental_gt1": float(np.mean(median_per_curve > 1.0)),
        "experimental_p25": float(np.quantile(median_per_curve, 0.25)),
        "experimental_p75": float(np.quantile(median_per_curve, 0.75)),
    }


def plot_dimensionality_comparison(results_by_family, output_path: Path):
    dimensions = ["full100", "pca3", "pca2"]
    labels = {
        "full100": "Full 100-D",
        "pca3": "PCA 3-D",
        "pca2": "PCA 2-D",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)

    for ax, family, title in [
        (axes[0], "original", "Original VTC6 simulations"),
        (axes[1], "revised", "Revised VTC6 simulations"),
    ]:
        family_results = results_by_family[family]
        for dim in dimensions:
            values = family_results[dim]["median_per_curve"]
            ax.hist(
                values,
                bins=np.linspace(0, max(1.6, float(np.max(values)) * 1.08), 28),
                density=True,
                histtype="step",
                linewidth=2.0,
                label=labels[dim],
            )

        ax.axvline(1.0, color="k", linestyle="--", linewidth=1.4)
        ax.set_title(title)
        ax.set_xlabel("Experimental kNN distance / held-out-control p99")
        ax.grid(axis="y", alpha=0.18)
        ax.legend()

    axes[0].set_ylabel("Density")
    fig.suptitle(
        "Does VTC6 separation persist after PCA dimensionality reduction?\n"
        "Values > 1 are beyond the held-out simulation-control p99 distance scale",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def build_summary(results_by_family):
    rows = []
    for family, by_dim in results_by_family.items():
        for dimension, result in by_dim.items():
            rows.append(
                {
                    "simulation_family": family,
                    "space": dimension,
                    "median_experimental_distance_over_control_p99": result[
                        "median_experimental_ratio"
                    ],
                    "experimental_p25": result["experimental_p25"],
                    "experimental_p75": result["experimental_p75"],
                    "fraction_experimental_beyond_control_p99": result[
                        "fraction_experimental_gt1"
                    ],
                }
            )
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--baseline-file", type=Path, default=None)
    parser.add_argument("--revised-file", type=Path, default=None)
    parser.add_argument(
        "--experimental-file",
        type=Path,
        default=Path(
            "/work3/s214728/battery-predictions/processed_data/vtc6/"
            "vtc6_all_curves.parquet"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("vtc6_pca_diagnostic"),
    )
    parser.add_argument("--seed", type=int, default=20261030)
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = args.project_root.resolve() if args.project_root else find_project_root()

    baseline_file = args.baseline_file or (
        project_root / "models" / "Full_simulations" / "dataset_VTC6_full_curves.pt"
    )
    revised_file = args.revised_file or (
        project_root
        / "models"
        / "simulation_experiments"
        / "capacity_stratified"
        / "simulations"
        / "capacity_stratified_VTC6_simulated.pt"
    )
    experimental_file = args.experimental_file

    for path in [baseline_file, revised_file, experimental_file]:
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Embedding original VTC6 simulations...")
    old_embeddings = load_simulation_embeddings(baseline_file, seed=args.seed + 1)
    print(f"  usable embeddings: {len(old_embeddings)}")

    print("Embedding revised VTC6 simulations...")
    new_embeddings = load_simulation_embeddings(revised_file, seed=args.seed + 2)
    print(f"  usable embeddings: {len(new_embeddings)}")

    print("Embedding VTC6 experimental curves...")
    exp_embeddings, exp_meta = load_experimental_embeddings(experimental_file)
    print(f"  experimental embeddings: {len(exp_embeddings)}")

    pca_figure = output_dir / "VTC6_PCA_original_vs_revised.png"
    _, common_pca = plot_common_pca(
        old_embeddings,
        new_embeddings,
        exp_embeddings,
        exp_meta,
        pca_figure,
        seed=args.seed,
    )
    print("Saved", pca_figure)

    results = {"original": {}, "revised": {}}
    for family, sim_embeddings, seed_offset in [
        ("original", old_embeddings, 1000),
        ("revised", new_embeddings, 2000),
    ]:
        for dimension in ["full100", "pca3", "pca2"]:
            print(f"Calibrating {family} {dimension} kNN distances...")
            results[family][dimension] = calibrate_distance_space(
                sim_embeddings,
                exp_embeddings,
                dimension=dimension,
                seed=args.seed + seed_offset,
            )

    dimensionality_figure = output_dir / "VTC6_knn_full_vs_pca.png"
    plot_dimensionality_comparison(results, dimensionality_figure)
    print("Saved", dimensionality_figure)

    summary = build_summary(results)
    summary_path = output_dir / "VTC6_knn_dimensionality_summary.csv"
    summary.to_csv(summary_path, index=False)

    manifest = pd.DataFrame(
        [
            {
                "baseline_file": str(baseline_file),
                "revised_file": str(revised_file),
                "experimental_file": str(experimental_file),
                "n_original_simulations": len(old_embeddings),
                "n_revised_simulations": len(new_embeddings),
                "n_experimental_curves": len(exp_embeddings),
                "pc1_variance_fraction": common_pca.explained_variance_ratio_[0],
                "pc2_variance_fraction": common_pca.explained_variance_ratio_[1],
                "pc3_variance_fraction": common_pca.explained_variance_ratio_[2],
                "first3_variance_fraction": np.sum(common_pca.explained_variance_ratio_[:3]),
                "simulation_noise_sd_V": SIMULATION_NOISE_SD_V,
                "n_splits": N_SPLITS,
                "control_fraction": CONTROL_FRACTION,
                "k_neighbors": K_NEIGHBORS,
            }
        ]
    )
    manifest.to_csv(output_dir / "VTC6_PCA_manifest.csv", index=False)

    print("\nSummary:")
    print(summary.to_string(index=False))
    print("\nDone. Outputs written to", output_dir)


if __name__ == "__main__":
    main()
