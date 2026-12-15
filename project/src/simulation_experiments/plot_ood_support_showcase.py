#!/usr/bin/env python3
"""
Presentation-oriented OOD/support figures.

Purpose
-------
This script makes two figures that are intended to show the observation-support
problem more directly than a bar chart of OOD percentiles.

1. 25R PCA support plot
   - Loads the ORIGINAL full-curve simulations and the REVISED 25R simulations.
   - Builds the exact 100-D NSF observation representation used by the OOD
     analysis:

         v_norm = (V - V_low) / (V_high - V_low)
         t_norm = t / t_typ
         y       = sqrt(t_norm**2 + v_norm**2)

   - Fits ONE StandardScaler + PCA basis on an equal-sized mixture of old and
     revised simulations only. Experimental observations are never used to fit
     the projection.
   - Shows old and revised simulation clouds in the same PCA coordinates, with
     the same experimental curves overlaid.
   - Adds approximate 95% and 99% highest-density contours of the simulated PCA
     cloud so it is visually obvious whether the observations lie inside or at
     the edge of support.

2. All-other-chemistry kNN-distance histograms
   - Reads the per-curve and held-out simulation-control outputs from the
     revised OOD analysis.
   - Uses the same kNN distance as that analysis, normalized by each split's
     simulation-control p99 distance.
   - A normalized distance of 1 therefore corresponds to the simulation-control
     99th-percentile scale.
   - For each chemistry, overlays:
       * held-out simulation controls (reference distribution),
       * experiments evaluated against the original simulation set,
       * experiments evaluated against the revised simulation set.

The histogram figure deliberately uses the already-calibrated OOD output rather
than inventing another dimensionality reduction for every chemistry.

Expected project outputs
------------------------
Revised simulations:
    models/simulation_experiments/capacity_stratified/simulations/
        capacity_stratified_25R_simulated_dsp_tail_n14p0.pt

Original simulations:
    models/Full_simulations/dataset_25R_full_curves.pt

OOD analysis directory:
    models/simulation_experiments/capacity_stratified/analysis/
        observation_ood_revised/
            observation_ood_per_curve.csv
            observation_ood_simulation_controls.csv

If those CSVs are unavailable, --ood-workbook can point to
observation_ood_revised.xlsx and the relevant sheets will be read from it.

Example
-------
python plot_ood_support_showcase.py

or

python plot_ood_support_showcase.py \
    --ood-workbook /path/to/observation_ood_revised.xlsx \
    --output-dir ./figures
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
from sklearn.preprocessing import StandardScaler


N_OBS = 100
SIMULATION_NOISE_SD_V = 0.005

CHEMISTRIES = [
    "25R",
    "HG2",
    "M1A",
    "MJ1",
    "PA",
    "PBC",
    "PD",
    "VTC5A",
    "VTC6",
]

HIST_CHEMISTRIES = [c for c in CHEMISTRIES if c != "25R"]

CHEMISTRY_CONFIG = {
    "25R": {"Q_rated_Ah": 2.5, "current_A": -1.25, "V_cut_lb": 2.5, "V_cut_ub": 4.2},
    "HG2": {"Q_rated_Ah": 3.0, "current_A": -1.5, "V_cut_lb": 2.5, "V_cut_ub": 4.2},
    # NOTE: M1A is intentionally not used for raw embedding in this script.
    # Keep the project OOD output as the source for its histogram until the
    # global project config is updated from 2.6 V to 3.6 V everywhere.
    "M1A": {"Q_rated_Ah": 1.1, "current_A": -0.55, "V_cut_lb": 2.0, "V_cut_ub": 3.6},
    "MJ1": {"Q_rated_Ah": 3.5, "current_A": 3.5, "V_cut_lb": 2.5, "V_cut_ub": 4.2},
    "PA": {"Q_rated_Ah": 74.273, "current_A": 24.33, "V_cut_lb": 2.75, "V_cut_ub": 4.2},
    "PBC": {"Q_rated_Ah": 76.0, "current_A": 25.43, "V_cut_lb": 2.75, "V_cut_ub": 4.2},
    "PD": {"Q_rated_Ah": 83.456, "current_A": 28.0, "V_cut_lb": 2.5, "V_cut_ub": 4.15},
    "VTC5A": {"Q_rated_Ah": 2.5, "current_A": 2.5, "V_cut_lb": 2.5, "V_cut_ub": 4.25},
    "VTC6": {"Q_rated_Ah": 3.0, "current_A": 0.6, "V_cut_lb": 2.5, "V_cut_ub": 4.25},
}

EXPERIMENTAL_DIRS_RELATIVE = {
    "25R": ["samsung_25r"],
}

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
    for parent in [here.parent, *here.parents]:
        if (parent / "src" / "simulation" / "parameters").is_dir():
            return parent

    # Useful when this script is copied into project/src/analysis or project/.
    cwd = Path.cwd().resolve()
    for parent in [cwd, *cwd.parents]:
        if (parent / "src" / "simulation" / "parameters").is_dir():
            return parent

    raise RuntimeError(
        "Could not locate project root containing src/simulation/parameters. "
        "Pass --project-root explicitly."
    )


def load_torch(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def to_numpy(x, dtype=None):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    else:
        x = np.asarray(x)
    if dtype is not None:
        x = x.astype(dtype)
    return x


def t_typ_s(chemistry: str) -> float:
    c = CHEMISTRY_CONFIG[chemistry]
    return abs(3600.0 * float(c["Q_rated_Ah"]) / float(c["current_A"]))


def first_existing_column(columns, candidates, kind: str, source: Path) -> str:
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(
        f"Could not find {kind} column in {source}; "
        f"tried {candidates}, found {list(columns)}"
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


def nsf100_embedding(
    chemistry: str,
    time,
    voltage,
    *,
    noise_sd_v: float = 0.0,
    rng: np.random.Generator | None = None,
):
    cleaned = clean_curve(time, voltage)
    if cleaned is None:
        return None

    t, v = cleaned
    sample_t = np.linspace(0.0, float(t[-1]), N_OBS)
    sample_v = np.interp(sample_t, t, v)

    if noise_sd_v > 0:
        if rng is None:
            raise ValueError("rng required when voltage noise is requested")
        sample_v = sample_v + rng.normal(0.0, noise_sd_v, size=N_OBS)

    c = CHEMISTRY_CONFIG[chemistry]
    v_norm = (sample_v - c["V_cut_lb"]) / (c["V_cut_ub"] - c["V_cut_lb"])
    t_norm = sample_t / t_typ_s(chemistry)
    emb = np.sqrt(t_norm**2 + v_norm**2)

    return emb if np.isfinite(emb).all() else None


def load_simulation_embeddings(
    path: Path,
    chemistry: str,
    *,
    seed: int,
    noise_sd_v: float = SIMULATION_NOISE_SD_V,
):
    payload = load_torch(path)

    if isinstance(payload, dict):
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
        raise ValueError(f"Expected (N, points, 2) curves in {path}; got {curves.shape}")

    finite_points = np.sum(
        np.isfinite(curves[:, :, 0]) & np.isfinite(curves[:, :, 1]), axis=1
    )
    usable = success & (finite_points >= 2)
    curves = curves[usable]

    rng = np.random.default_rng(seed)
    rows = []
    for curve in curves:
        emb = nsf100_embedding(
            chemistry,
            curve[:, 0],
            curve[:, 1],
            noise_sd_v=noise_sd_v,
            rng=rng,
        )
        if emb is not None:
            rows.append(emb)

    if not rows:
        raise RuntimeError(f"No usable simulation curves in {path}")

    return np.asarray(rows, dtype=float)


def discover_25r_experimental_file(experimental_root: Path) -> Path:
    candidates = []
    for rel in EXPERIMENTAL_DIRS_RELATIVE["25R"]:
        root = experimental_root / rel
        candidates.extend(sorted(root.rglob("*_all_curves.parquet")))

    if not candidates:
        raise FileNotFoundError(
            f"No 25R *_all_curves.parquet found under {experimental_root}"
        )

    # Normally exactly one file exists. If several do, concatenate them later
    # would be possible, but failing here avoids accidentally mixing products.
    if len(candidates) > 1:
        print("WARNING: multiple 25R curve files found; using", candidates[0])

    return candidates[0]


def load_experimental_25r_embeddings(experimental_root: Path):
    path = discover_25r_experimental_file(experimental_root)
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

    rows = []
    meta = []
    for keys, group in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        cell_id = str(keys[0])
        curve_type = str(keys[1]) if len(keys) > 1 else "all"

        emb = nsf100_embedding(
            "25R",
            pd.to_numeric(group[time_col], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(group[voltage_col], errors="coerce").to_numpy(dtype=float),
        )
        if emb is None:
            continue

        rows.append(emb)
        meta.append({"cell_id": cell_id, "curve_type": curve_type})

    if not rows:
        raise RuntimeError("No 25R experimental curves could be embedded")

    return np.asarray(rows, dtype=float), pd.DataFrame(meta), path


def highest_density_thresholds(z: np.ndarray, masses=(0.95, 0.99)):
    """Return density thresholds enclosing approximately the requested masses."""
    flat = np.asarray(z, dtype=float).ravel()
    order = np.argsort(flat)[::-1]
    sorted_z = flat[order]
    cumulative = np.cumsum(sorted_z)
    cumulative /= cumulative[-1]

    thresholds = {}
    for mass in masses:
        idx = int(np.searchsorted(cumulative, mass, side="left"))
        idx = min(idx, len(sorted_z) - 1)
        thresholds[mass] = float(sorted_z[idx])
    return thresholds


def add_kde_mass_contours(ax, points: np.ndarray):
    """Draw approximate 95% and 99% highest-density contours in PCA space."""
    points = np.asarray(points, dtype=float)
    if len(points) > 3000:
        # Deterministic thinning keeps KDE quick and visually stable.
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
    thr = highest_density_thresholds(zz, masses=(0.95, 0.99))

    # Lower density threshold encloses more mass, so levels must be sorted.
    levels = [thr[0.99], thr[0.95]]
    ax.contour(
        xx,
        yy,
        zz,
        levels=levels,
        colors=["0.35", "0.15"],
        linestyles=[":", "-"],
        linewidths=[1.6, 1.8],
        zorder=3,
    )


def plot_25r_pca(
    baseline_embeddings: np.ndarray,
    revised_embeddings: np.ndarray,
    experimental_embeddings: np.ndarray,
    experimental_meta: pd.DataFrame,
    output_path: Path,
    *,
    seed: int,
):
    rng = np.random.default_rng(seed)

    # Equal numbers from old/new ensure the common PCA basis is not dominated
    # simply because one simulation set contains more curves.
    n_fit = min(len(baseline_embeddings), len(revised_embeddings), 3000)
    old_fit = baseline_embeddings[
        rng.choice(len(baseline_embeddings), n_fit, replace=False)
    ]
    new_fit = revised_embeddings[
        rng.choice(len(revised_embeddings), n_fit, replace=False)
    ]
    fit_matrix = np.vstack([old_fit, new_fit])

    scaler = StandardScaler().fit(fit_matrix)
    pca = PCA(n_components=2, random_state=seed).fit(scaler.transform(fit_matrix))

    old_xy = pca.transform(scaler.transform(baseline_embeddings))
    new_xy = pca.transform(scaler.transform(revised_embeddings))
    exp_xy = pca.transform(scaler.transform(experimental_embeddings))

    # Same limits make the two panels directly comparable.
    all_xy = np.vstack([old_xy, new_xy, exp_xy])
    x_lo, x_hi = np.percentile(all_xy[:, 0], [0.1, 99.9])
    y_lo, y_hi = np.percentile(all_xy[:, 1], [0.1, 99.9])
    x_pad = 0.08 * (x_hi - x_lo)
    y_pad = 0.08 * (y_hi - y_lo)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharex=True, sharey=True)

    marker_by_type = {
        "efc0": "x",
        "efc50_lower": "o",
        "efc50_upper": "^",
    }

    for ax, sim_xy, title in [
        (axes[0], old_xy, "Original simulation set"),
        (axes[1], new_xy, "Revised 25R simulation set"),
    ]:
        # Scatter is deliberately light; density contours show the support edge.
        draw = sim_xy
        if len(draw) > 5000:
            draw = draw[rng.choice(len(draw), 5000, replace=False)]

        ax.scatter(
            draw[:, 0],
            draw[:, 1],
            s=8,
            alpha=0.10,
            c="0.25",
            linewidths=0,
            rasterized=True,
            label="Simulations",
            zorder=1,
        )
        add_kde_mass_contours(ax, sim_xy)

        for curve_type in experimental_meta["curve_type"].unique():
            mask = experimental_meta["curve_type"].eq(curve_type).to_numpy()
            marker = marker_by_type.get(curve_type, "x")
            if marker == "x":
                ax.scatter(
                    exp_xy[mask, 0],
                    exp_xy[mask, 1],
                    marker=marker,
                    s=58,
                    c="tab:red",
                    linewidths=1.8,
                    label=curve_type,
                    zorder=5,
                )
            else:
                ax.scatter(
                    exp_xy[mask, 0],
                    exp_xy[mask, 1],
                    marker=marker,
                    s=48,
                    facecolors="none",
                    edgecolors="tab:red",
                    linewidths=1.5,
                    label=curve_type,
                    zorder=5,
                )

        ax.set_title(title)
        ax.set_xlim(x_lo - x_pad, x_hi + x_pad)
        ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
        ax.grid(alpha=0.18)

    axes[0].set_ylabel(
        f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% variance)"
    )
    for ax in axes:
        ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% variance)")

    contour_legend = [
        Line2D([0], [0], color="0.15", lw=1.8, ls="-", label="95% simulation density region"),
        Line2D([0], [0], color="0.35", lw=1.6, ls=":", label="99% simulation density region"),
    ]
    handles, labels = axes[1].get_legend_handles_labels()
    # Deduplicate repeated experimental curve-type labels.
    dedup = {}
    for h, label in zip(handles, labels):
        dedup.setdefault(label, h)
    axes[1].legend(
        list(dedup.values()) + contour_legend,
        list(dedup.keys()) + [h.get_label() for h in contour_legend],
        loc="best",
        fontsize=9,
        frameon=True,
    )

    fig.suptitle(
        "25R experimental observations in a common PCA projection of the NSF input space\n"
        "Experiments move from the edge/outside of original support into the revised simulation cloud",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    return {
        "pc1_variance_fraction": float(pca.explained_variance_ratio_[0]),
        "pc2_variance_fraction": float(pca.explained_variance_ratio_[1]),
        "n_baseline_simulations": int(len(baseline_embeddings)),
        "n_revised_simulations": int(len(revised_embeddings)),
        "n_experimental_curves": int(len(experimental_embeddings)),
    }


def read_ood_outputs(ood_dir: Path | None, workbook: Path | None):
    if ood_dir is not None:
        per_path = ood_dir / "observation_ood_per_curve.csv"
        controls_path = ood_dir / "observation_ood_simulation_controls.csv"
        if per_path.is_file() and controls_path.is_file():
            return pd.read_csv(per_path), pd.read_csv(controls_path)

    if workbook is not None and workbook.is_file():
        print("Reading OOD sheets from workbook (CSV outputs are faster if available):", workbook)
        per_curve = pd.read_excel(workbook, sheet_name="per_curve")
        controls = pd.read_excel(workbook, sheet_name="simulation_controls")
        return per_curve, controls

    raise FileNotFoundError(
        "Could not find observation_ood_per_curve.csv + "
        "observation_ood_simulation_controls.csv, and no usable --ood-workbook was supplied."
    )


def plot_knn_histograms(
    per_curve: pd.DataFrame,
    controls: pd.DataFrame,
    output_path: Path,
    *,
    representation: str = "nsf100",
):
    per = per_curve.loc[per_curve["representation"].eq(representation)].copy()
    ctrl = controls.loc[controls["representation"].eq(representation)].copy()

    ctrl["distance_over_p99"] = (
        pd.to_numeric(ctrl["knn_mean_distance"], errors="coerce")
        / pd.to_numeric(ctrl["control_p99"], errors="coerce")
    )

    fig, axes = plt.subplots(2, 4, figsize=(15, 8.0), sharex=False, sharey=False)
    axes = axes.ravel()

    summary_rows = []

    for ax, chemistry in zip(axes, HIST_CHEMISTRIES):
        chem_per = per.loc[per["chemistry"].eq(chemistry)]
        chem_ctrl = ctrl.loc[ctrl["chemistry"].eq(chemistry)]

        # Combine baseline + revised held-out controls after normalizing each by
        # its own p99. This is the reference distribution in a common scale.
        control_ratio = pd.to_numeric(
            chem_ctrl["distance_over_p99"], errors="coerce"
        ).dropna().to_numpy(dtype=float)

        old_exp = pd.to_numeric(
            chem_per.loc[
                chem_per["simulation_family"].eq("baseline_original"),
                "median_distance_over_control_p99",
            ],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)

        new_exp = pd.to_numeric(
            chem_per.loc[
                chem_per["simulation_family"].eq("revised"),
                "median_distance_over_control_p99",
            ],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)

        finite_all = np.concatenate(
            [x for x in [control_ratio, old_exp, new_exp] if len(x)]
        )
        # Keep the main mass readable while still including the experimental
        # tail. Do not truncate points; the range is based on their maximum.
        x_max = max(1.35, float(np.nanmax(finite_all)) * 1.06)
        bins = np.linspace(0.0, x_max, 34)

        if len(control_ratio):
            ax.hist(
                control_ratio,
                bins=bins,
                density=True,
                histtype="stepfilled",
                alpha=0.20,
                color="0.45",
                label="Held-out simulation controls",
            )
        if len(old_exp):
            ax.hist(
                old_exp,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2.0,
                color="tab:red",
                label="Experiments vs original",
            )
        if len(new_exp):
            ax.hist(
                new_exp,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2.0,
                color="tab:blue",
                label="Experiments vs revised",
            )

        ax.axvline(1.0, color="k", linestyle="--", linewidth=1.4)
        ax.set_title(chemistry, fontsize=12, fontweight="bold")
        ax.set_xlabel("kNN distance / simulation-control p99")
        ax.set_ylabel("Density")
        ax.grid(axis="y", alpha=0.18)

        summary_rows.append(
            {
                "chemistry": chemistry,
                "n_experimental_original": int(len(old_exp)),
                "n_experimental_revised": int(len(new_exp)),
                "median_distance_over_p99_original": float(np.median(old_exp)) if len(old_exp) else np.nan,
                "median_distance_over_p99_revised": float(np.median(new_exp)) if len(new_exp) else np.nan,
                "fraction_exp_beyond_p99_original": float(np.mean(old_exp > 1.0)) if len(old_exp) else np.nan,
                "fraction_exp_beyond_p99_revised": float(np.mean(new_exp > 1.0)) if len(new_exp) else np.nan,
            }
        )

    # One shared legend, using the first populated axis.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=3,
        frameon=True,
    )
    fig.suptitle(
        "Experimental OOD distance relative to held-out simulation controls\n"
        "Dashed line = simulation-control p99; values > 1 are beyond the p99 distance scale",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    return pd.DataFrame(summary_rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument(
        "--experimental-root",
        type=Path,
        default=Path("/work3/s214728/battery-predictions/processed_data"),
    )
    parser.add_argument("--ood-dir", type=Path, default=None)
    parser.add_argument("--ood-workbook", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("ood_support_showcase"))
    parser.add_argument("--seed", type=int, default=20261029)
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = args.project_root.resolve() if args.project_root else find_project_root()

    revised_sim_dir = (
        project_root
        / "models"
        / "simulation_experiments"
        / "capacity_stratified"
        / "simulations"
    )
    baseline_sim_dir = project_root / "models" / "Full_simulations"

    default_ood_dir = (
        project_root
        / "models"
        / "simulation_experiments"
        / "capacity_stratified"
        / "analysis"
        / "observation_ood_revised"
    )
    ood_dir = args.ood_dir if args.ood_dir is not None else default_ood_dir

    baseline_25r = baseline_sim_dir / "dataset_25R_full_curves.pt"
    revised_25r = revised_sim_dir / "capacity_stratified_25R_simulated_dsp_tail_n14p0.pt"

    for path in [baseline_25r, revised_25r]:
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and embedding 25R original simulations...")
    old_emb = load_simulation_embeddings(
        baseline_25r,
        "25R",
        seed=args.seed + 1,
    )
    print("Loading and embedding 25R revised simulations...")
    new_emb = load_simulation_embeddings(
        revised_25r,
        "25R",
        seed=args.seed + 2,
    )
    print("Loading 25R experimental curves...")
    exp_emb, exp_meta, exp_path = load_experimental_25r_embeddings(args.experimental_root)

    pca_path = output_dir / "25R_PCA_original_vs_revised.png"
    pca_summary = plot_25r_pca(
        old_emb,
        new_emb,
        exp_emb,
        exp_meta,
        pca_path,
        seed=args.seed,
    )
    print("Saved", pca_path)

    print("Loading OOD per-curve/control outputs for histogram figure...")
    per_curve, controls = read_ood_outputs(ood_dir, args.ood_workbook)

    hist_path = output_dir / "other_chemistries_knn_distance_histograms.png"
    hist_summary = plot_knn_histograms(per_curve, controls, hist_path)
    print("Saved", hist_path)

    summary_path = output_dir / "ood_support_showcase_summary.csv"
    hist_summary.to_csv(summary_path, index=False)

    manifest = pd.DataFrame(
        [
            {
                "figure": "25R_PCA_original_vs_revised",
                "baseline_simulation_file": str(baseline_25r),
                "revised_simulation_file": str(revised_25r),
                "experimental_file": str(exp_path),
                **pca_summary,
            }
        ]
    )
    manifest.to_csv(output_dir / "25R_PCA_manifest.csv", index=False)

    print("Saved", summary_path)
    print("Done.")


if __name__ == "__main__":
    main()
