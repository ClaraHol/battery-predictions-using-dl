#!/usr/bin/env python3
"""
SVD analysis of paired EFC0/EFC50 battery inference results.

Constructs the same 28-D physics representation used in the project's
regression experiments:
    [14 EFC50 features, 14 abs(EFC50 - EFC0) features]

Each of the 28 columns is standardized across cells before SVD.
The script can analyze one or more inference CSVs (e.g. MLP3 and NSF3).

Example
-------
python analyze_inference_svd.py \
    --input experimental_inference_mlp3_all.csv \
    --input experimental_inference_nsf3_all.csv \
    --output-dir svd_analysis
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# Exact 14-D per-curve representation used to build the project's 28-D
# [EFC50, abs-change] physics feature vector. theta_n_init/theta_p_init are
# deliberately excluded; the five derived stoichiometry features are used.
FEATURE_COLS = [
    "D_s_n [m2/s]_feature",
    "D_s_p [m2/s]_feature",
    "k_n [(A/m2)(mol/m3)^(-1.5)]_feature",
    "k_p [(A/m2)(mol/m3)^(-1.5)]_feature",
    "D_e_feature",
    "sigma_e [S/m]_feature",
    "R_f [ohm*m^2]_feature",
    "eps_s_n_feature",
    "eps_s_p_feature",
    "theta_h_n_feature",
    "theta_l_n_feature",
    "theta_h_p_feature",
    "theta_l_p_feature",
    "theta_off_feature",
]

SHORT_NAMES = {
    "D_s_n [m2/s]_feature": "D_s_n",
    "D_s_p [m2/s]_feature": "D_s_p",
    "k_n [(A/m2)(mol/m3)^(-1.5)]_feature": "k_n",
    "k_p [(A/m2)(mol/m3)^(-1.5)]_feature": "k_p",
    "D_e_feature": "D_e",
    "sigma_e [S/m]_feature": "sigma_e",
    "R_f [ohm*m^2]_feature": "R_f",
    "eps_s_n_feature": "eps_s_n",
    "eps_s_p_feature": "eps_s_p",
    "theta_h_n_feature": "theta_h_n",
    "theta_l_n_feature": "theta_l_n",
    "theta_h_p_feature": "theta_h_p",
    "theta_l_p_feature": "theta_l_p",
    "theta_off_feature": "theta_off",
}

META_COLS = [
    "cell_id",
    "chemistry",
    "temperature_C",
    "charge_c_rate",
    "discharge_c_rate",
    "cycle_life_efc",
    "cycle_life_censored",
    "lifetime_status",
    "source_family",
    "source_chemistry",
    "model_type",
    "inference_version",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        action="append",
        required=True,
        dest="inputs",
        help="Inference CSV. Supply --input multiple times to analyze multiple models.",
    )
    p.add_argument(
        "--output-dir",
        default="svd_analysis",
        help="Root output directory (default: svd_analysis).",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="PNG resolution (default: 180).",
    )
    p.add_argument(
        "--max-loading-components",
        type=int,
        default=5,
        help="Number of leading components for loading plots (default: 5).",
    )
    return p.parse_args()


def safe_slug(text: str) -> str:
    out = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(text))
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_") or "dataset"


def infer_label(df: pd.DataFrame, path: Path) -> str:
    if "model_type" in df.columns:
        vals = df["model_type"].dropna().astype(str).unique()
        if len(vals) == 1:
            return vals[0]
    return path.stem


def validate_input(df: pd.DataFrame, path: Path) -> None:
    required = {"cell_id", "curve_type", *FEATURE_COLS}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{path}: missing required columns: {missing}")

    curve_values = set(df["curve_type"].dropna().astype(str))
    needed_curves = {"efc0", "efc50"}
    if not needed_curves.issubset(curve_values):
        raise ValueError(
            f"{path}: curve_type must contain efc0 and efc50; found {sorted(curve_values)}"
        )

    dup = df.duplicated(["cell_id", "curve_type"], keep=False)
    if dup.any():
        bad = df.loc[dup, ["cell_id", "curve_type"]].head(10)
        raise ValueError(
            f"{path}: duplicate cell_id/curve_type rows found; first examples:\n{bad}"
        )


def build_cell_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Return cell metadata, raw 28-D matrix, and readable feature names."""
    efc0 = df[df["curve_type"] == "efc0"].set_index("cell_id")
    efc50 = df[df["curve_type"] == "efc50"].set_index("cell_id")

    common = efc0.index.intersection(efc50.index)
    if len(common) == 0:
        raise ValueError("No cells have both efc0 and efc50 inference rows.")

    missing0 = len(efc50.index.difference(efc0.index))
    missing50 = len(efc0.index.difference(efc50.index))
    if missing0 or missing50:
        print(
            f"WARNING: dropping incomplete pairs: missing EFC0={missing0}, "
            f"missing EFC50={missing50}"
        )

    # Preserve EFC50 row order to make outputs easy to trace back to source CSV.
    common_ordered = [x for x in efc50.index if x in common]
    efc0 = efc0.loc[common_ordered]
    efc50 = efc50.loc[common_ordered]

    x0 = efc0[FEATURE_COLS].to_numpy(dtype=float)
    x50 = efc50[FEATURE_COLS].to_numpy(dtype=float)
    x = np.column_stack([x50, np.abs(x50 - x0)])

    if not np.isfinite(x).all():
        rows, cols = np.where(~np.isfinite(x))
        raise ValueError(
            f"Non-finite values in 28-D matrix; first bad position row={rows[0]}, col={cols[0]}"
        )

    names = [f"EFC50:{SHORT_NAMES[c]}" for c in FEATURE_COLS]
    names += [f"|Delta|:{SHORT_NAMES[c]}" for c in FEATURE_COLS]

    meta_cols = [c for c in META_COLS if c in efc50.columns and c != "cell_id"]
    meta = efc50[meta_cols].copy().reset_index()

    # Also retain EFC0 metadata where useful for consistency checks.
    for c in ["chemistry", "temperature_C", "charge_c_rate", "discharge_c_rate", "cycle_life_efc"]:
        if c in efc0.columns and c in efc50.columns:
            a = efc0[c].to_numpy()
            b = efc50[c].to_numpy()
            same = np.array([
                (pd.isna(xa) and pd.isna(xb)) or xa == xb for xa, xb in zip(a, b)
            ])
            if not same.all():
                print(f"WARNING: metadata column {c!r} differs between EFC0/EFC50 for {(~same).sum()} cells; using EFC50 values.")

    if "chemistry" in meta.columns:
        meta["chemistry_loco"] = meta["chemistry"].replace(
            {"PA": "POUCH", "PBC": "POUCH", "PD": "POUCH"}
        )

    return meta, x, names


def perform_svd(x: np.ndarray):
    scaler = StandardScaler(with_mean=True, with_std=True)
    z = scaler.fit_transform(x)

    # Explicit SVD so the numerical operation is transparent.
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    scores = u * s
    loadings = vt.T

    variance = (s ** 2) / (z.shape[0] - 1)
    explained = variance / variance.sum()
    cumulative = np.cumsum(explained)
    return scaler, z, scores, loadings, s, explained, cumulative


def pct(x: float) -> str:
    return f"{100*x:.1f}%"


def axis_label(pc_idx: int, explained: np.ndarray) -> str:
    return f"PC{pc_idx + 1} ({pct(explained[pc_idx])})"


def save_scree(explained: np.ndarray, out: Path, dpi: int) -> None:
    k = np.arange(1, len(explained) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k, explained * 100, marker="o")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("SVD explained variance")
    ax.set_xticks(k)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def save_cumulative(cumulative: np.ndarray, out: Path, dpi: int) -> None:
    k = np.arange(1, len(cumulative) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k, cumulative * 100, marker="o")
    ax.axhline(80, linestyle="--", linewidth=1)
    ax.axhline(90, linestyle="--", linewidth=1)
    ax.axhline(95, linestyle="--", linewidth=1)
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_title("Cumulative SVD explained variance")
    ax.set_xticks(k)
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def save_categorical_scatter(
    scores: np.ndarray,
    labels: pd.Series,
    explained: np.ndarray,
    pcx: int,
    pcy: int,
    title: str,
    out: Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    labels = labels.astype("string").fillna("Missing")
    for label in sorted(labels.unique()):
        mask = labels.to_numpy() == label
        ax.scatter(scores[mask, pcx], scores[mask, pcy], s=35, alpha=0.75, label=str(label))
    ax.set_xlabel(axis_label(pcx, explained))
    ax.set_ylabel(axis_label(pcy, explained))
    ax.set_title(title)
    ax.legend(title=labels.name, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_continuous_scatter(
    scores: np.ndarray,
    values: pd.Series,
    explained: np.ndarray,
    pcx: int,
    pcy: int,
    title: str,
    colorbar_label: str,
    out: Path,
    dpi: int,
    log_values: bool = False,
    valid_mask: np.ndarray | None = None,
) -> None:
    vals = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(vals)
    if valid_mask is not None:
        mask &= valid_mask
    if log_values:
        mask &= vals > 0
        plot_vals = np.full_like(vals, np.nan)
        plot_vals[mask] = np.log10(vals[mask])
    else:
        plot_vals = vals

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(scores[mask, pcx], scores[mask, pcy], c=plot_vals[mask], s=35, alpha=0.8)
    if (~mask).any():
        ax.scatter(scores[~mask, pcx], scores[~mask, pcy], s=20, alpha=0.25, marker="x", label="Not used")
        ax.legend(frameon=False)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(colorbar_label)
    ax.set_xlabel(axis_label(pcx, explained))
    ax.set_ylabel(axis_label(pcy, explained))
    ax.set_title(title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def save_loading_plot(
    loadings: np.ndarray,
    feature_names: list[str],
    component: int,
    explained: np.ndarray,
    out: Path,
    dpi: int,
) -> None:
    vals = loadings[:, component]
    order = np.argsort(vals)
    names = np.asarray(feature_names)[order]
    vals = vals[order]

    fig, ax = plt.subplots(figsize=(9, 9))
    y = np.arange(len(vals))
    ax.barh(y, vals)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.axvline(0, linewidth=0.8)
    ax.set_xlabel("Loading")
    ax.set_title(f"PC{component + 1} loadings ({pct(explained[component])} variance)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def corr_pair(a: pd.Series, b: pd.Series, method: str) -> float:
    tmp = pd.concat([a, b], axis=1).dropna()
    if len(tmp) < 3 or tmp.iloc[:, 0].nunique() < 2 or tmp.iloc[:, 1].nunique() < 2:
        return np.nan
    return float(tmp.iloc[:, 0].corr(tmp.iloc[:, 1], method=method))


def component_correlations(meta: pd.DataFrame, score_df: pd.DataFrame) -> pd.DataFrame:
    variables = [c for c in ["temperature_C", "charge_c_rate", "discharge_c_rate"] if c in meta.columns]
    rows = []

    # Lifetime correlations use uncensored cells only because censored values are lower bounds.
    uncensored = pd.Series(True, index=meta.index)
    if "cycle_life_censored" in meta.columns:
        uncensored = ~meta["cycle_life_censored"].fillna(False).astype(bool)

    lifetime_log = None
    if "cycle_life_efc" in meta.columns:
        life = pd.to_numeric(meta["cycle_life_efc"], errors="coerce")
        lifetime_log = np.log10(life.where((life > 0) & uncensored))

    for pc in score_df.columns:
        s = score_df[pc]
        for var in variables:
            v = pd.to_numeric(meta[var], errors="coerce")
            rows.append({
                "component": pc,
                "variable": var,
                "pearson": corr_pair(s, v, "pearson"),
                "spearman": corr_pair(s, v, "spearman"),
                "n": int(pd.concat([s, v], axis=1).dropna().shape[0]),
            })
        if lifetime_log is not None:
            rows.append({
                "component": pc,
                "variable": "log10_cycle_life_uncensored",
                "pearson": corr_pair(s, lifetime_log, "pearson"),
                "spearman": corr_pair(s, lifetime_log, "spearman"),
                "n": int(pd.concat([s, lifetime_log], axis=1).dropna().shape[0]),
            })
    return pd.DataFrame(rows)


def chemistry_silhouette(scores: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label_col in ["chemistry", "chemistry_loco"]:
        if label_col not in meta.columns:
            continue
        labels = meta[label_col].astype("string")
        valid = labels.notna().to_numpy()
        y = labels[valid].to_numpy()
        if len(np.unique(y)) < 2:
            continue
        for k in [2, 3, 5, 10, min(28, scores.shape[1])]:
            k = min(k, scores.shape[1])
            if any(r["n_components"] == k and r["label"] == label_col for r in rows):
                continue
            try:
                val = silhouette_score(scores[valid, :k], y)
            except ValueError:
                val = np.nan
            rows.append({
                "label": label_col,
                "n_components": k,
                "silhouette_score": val,
                "n_cells": int(valid.sum()),
                "n_groups": int(len(np.unique(y))),
            })
    return pd.DataFrame(rows)


def analyze_one(path: Path, root: Path, dpi: int, max_loading_components: int) -> dict:
    df = pd.read_csv(path)
    validate_input(df, path)
    label = infer_label(df, path)
    slug = safe_slug(label)
    out = root / slug
    plots = out / "plots"
    out.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)

    meta, x, feature_names = build_cell_matrix(df)
    scaler, z, scores, loadings, singular_values, explained, cumulative = perform_svd(x)

    n_pc = scores.shape[1]
    pc_cols = [f"PC{i}" for i in range(1, n_pc + 1)]
    score_df = pd.DataFrame(scores, columns=pc_cols)
    scores_out = pd.concat([meta.reset_index(drop=True), score_df], axis=1)
    scores_out.to_csv(out / "svd_scores_by_cell.csv", index=False)

    load_df = pd.DataFrame(loadings, index=feature_names, columns=pc_cols)
    load_df.index.name = "feature"
    load_df.reset_index().to_csv(out / "svd_loadings.csv", index=False)

    variance_df = pd.DataFrame({
        "component": pc_cols,
        "singular_value": singular_values,
        "explained_variance_ratio": explained,
        "cumulative_explained_variance_ratio": cumulative,
    })
    variance_df.to_csv(out / "svd_explained_variance.csv", index=False)

    scaling_df = pd.DataFrame({
        "feature": feature_names,
        "mean_before_standardization": scaler.mean_,
        "std_before_standardization": scaler.scale_,
    })
    scaling_df.to_csv(out / "feature_standardization.csv", index=False)

    corr_df = component_correlations(meta, score_df)
    corr_df.to_csv(out / "pc_metadata_correlations.csv", index=False)

    sil_df = chemistry_silhouette(scores, meta)
    sil_df.to_csv(out / "chemistry_silhouette_scores.csv", index=False)

    # Variance plots.
    save_scree(explained, plots / "explained_variance_scree.png", dpi)
    save_cumulative(cumulative, plots / "cumulative_explained_variance.png", dpi)

    # Chemistry views. Produce PC1/2 and PC1/3 when PC3 exists.
    for col, pretty in [("chemistry", "Chemistry"), ("chemistry_loco", "Chemistry (PA/PBC/PD combined as POUCH)")]:
        if col in meta.columns:
            save_categorical_scatter(
                scores, meta[col].rename(pretty), explained, 0, 1,
                f"PC1 vs PC2 by {pretty.lower()}",
                plots / f"pc1_pc2_by_{col}.png", dpi,
            )
            if n_pc >= 3:
                save_categorical_scatter(
                    scores, meta[col].rename(pretty), explained, 0, 2,
                    f"PC1 vs PC3 by {pretty.lower()}",
                    plots / f"pc1_pc3_by_{col}.png", dpi,
                )

    # Continuous operating-condition views.
    continuous = [
        ("charge_c_rate", "Charge C-rate", "Charge C-rate"),
        ("discharge_c_rate", "Discharge C-rate", "Discharge C-rate"),
        ("temperature_C", "Temperature", "Temperature (deg C)"),
    ]
    for col, title, cbar in continuous:
        if col in meta.columns:
            save_continuous_scatter(
                scores, meta[col], explained, 0, 1,
                f"PC1 vs PC2 by {title.lower()}", cbar,
                plots / f"pc1_pc2_by_{col}.png", dpi,
            )

    # Lifetime view: use only uncensored cells for the color scale; censored points
    # are shown as faint x markers because their cycle_life_efc is a lower bound.
    if "cycle_life_efc" in meta.columns:
        valid = np.ones(len(meta), dtype=bool)
        if "cycle_life_censored" in meta.columns:
            valid &= ~meta["cycle_life_censored"].fillna(False).astype(bool).to_numpy()
        save_continuous_scatter(
            scores, meta["cycle_life_efc"], explained, 0, 1,
            "PC1 vs PC2 by lifetime (uncensored cells)", "log10 cycle life (EFC)",
            plots / "pc1_pc2_by_log_lifetime_uncensored.png", dpi,
            log_values=True, valid_mask=valid,
        )

    if "cycle_life_censored" in meta.columns:
        save_categorical_scatter(
            scores,
            meta["cycle_life_censored"].map({False: "Observed", True: "Censored"}).rename("Lifetime status"),
            explained, 0, 1,
            "PC1 vs PC2 by lifetime censoring",
            plots / "pc1_pc2_by_lifetime_censoring.png", dpi,
        )

    # Leading component loading plots.
    for j in range(min(max_loading_components, n_pc)):
        save_loading_plot(
            loadings, feature_names, j, explained,
            plots / f"loadings_pc{j + 1}.png", dpi,
        )

    def components_for_threshold(threshold: float) -> int:
        idx = np.where(cumulative >= threshold)[0]
        return int(idx[0] + 1) if len(idx) else int(n_pc)

    summary = {
        "input_file": str(path.resolve()),
        "label": label,
        "n_source_rows": int(len(df)),
        "n_paired_cells": int(len(meta)),
        "n_features": int(x.shape[1]),
        "representation": "14 EFC50 features + 14 abs(EFC50-EFC0) features",
        "standardization": "per-feature z-score across all paired cells within this inference model",
        "explained_variance_pc1": float(explained[0]),
        "explained_variance_pc2": float(explained[1]),
        "explained_variance_pc3": float(explained[2]) if n_pc >= 3 else None,
        "cumulative_variance_first_2": float(cumulative[min(1, n_pc - 1)]),
        "cumulative_variance_first_3": float(cumulative[min(2, n_pc - 1)]),
        "components_for_80pct": components_for_threshold(0.80),
        "components_for_90pct": components_for_threshold(0.90),
        "components_for_95pct": components_for_threshold(0.95),
        "chemistry_counts": meta["chemistry"].value_counts().to_dict() if "chemistry" in meta.columns else {},
        "outputs": {
            "scores": "svd_scores_by_cell.csv",
            "loadings": "svd_loadings.csv",
            "variance": "svd_explained_variance.csv",
            "correlations": "pc_metadata_correlations.csv",
            "chemistry_silhouette": "chemistry_silhouette_scores.csv",
            "plots_dir": "plots",
        },
    }
    with open(out / "svd_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[{label}] {len(meta)} cells; "
        f"PC1={100*explained[0]:.1f}%, PC1-2={100*cumulative[1]:.1f}%, "
        f"90% variance in {summary['components_for_90pct']} PCs -> {out}"
    )
    return summary


def save_model_comparison(summaries: list[dict], root: Path) -> None:
    rows = []
    for s in summaries:
        rows.append({
            "model": s["label"],
            "n_cells": s["n_paired_cells"],
            "pc1_explained_pct": 100 * s["explained_variance_pc1"],
            "pc1_pc2_cumulative_pct": 100 * s["cumulative_variance_first_2"],
            "pc1_pc3_cumulative_pct": 100 * s["cumulative_variance_first_3"],
            "components_for_80pct": s["components_for_80pct"],
            "components_for_90pct": s["components_for_90pct"],
            "components_for_95pct": s["components_for_95pct"],
        })
    pd.DataFrame(rows).to_csv(root / "svd_model_comparison.csv", index=False)


def main() -> None:
    args = parse_args()
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for input_path in args.inputs:
        summaries.append(
            analyze_one(Path(input_path), root, args.dpi, args.max_loading_components)
        )
    save_model_comparison(summaries, root)
    print(f"Combined model comparison -> {root / 'svd_model_comparison.csv'}")


if __name__ == "__main__":
    main()
