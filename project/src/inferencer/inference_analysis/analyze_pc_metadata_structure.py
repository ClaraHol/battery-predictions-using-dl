#!/usr/bin/env python3
"""Quantify chemistry and operating-condition structure in 28-D inference features.

Representation:
  [14 EFC50 features, abs(14 EFC50 - EFC0 features)]
Each of 28 dimensions is standardized globally before SVD.

Outputs quantify how much PC-space variance is associated with chemistry and
operating conditions, plus residualized plots to separate the two effects.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

FEATURES = [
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

DEFAULT_NSF_OUTLIERS = [
    "SNL_18650_NMC_25C_0-100_0.5-0.5C_a",
    "PC-b2_080",
]

CHEM_ORDER = ["25R", "HG2", "M1A", "MJ1", "PA", "PBC", "PD", "VTC5A", "VTC6"]


def multivariate_r2(y: np.ndarray, design: np.ndarray) -> float:
    model = LinearRegression().fit(design, y)
    pred = model.predict(design)
    sse = np.square(y - pred).sum()
    sst = np.square(y - y.mean(axis=0, keepdims=True)).sum()
    return float(1.0 - sse / sst)


def eta2_categorical(y: np.ndarray, labels: pd.Series) -> float:
    # Multivariate eta-squared: between-group SS / total SS.
    mu = y.mean(axis=0, keepdims=True)
    total = np.square(y - mu).sum()
    between = 0.0
    labs = labels.astype(str).to_numpy()
    for lab in np.unique(labs):
        yy = y[labs == lab]
        between += len(yy) * np.square(yy.mean(axis=0, keepdims=True) - mu).sum()
    return float(between / total)


def build_representation(path: Path, excluded: set[str]):
    raw = pd.read_csv(path)
    required = {"cell_id", "curve_type", "chemistry", "temperature_C", "charge_c_rate", "discharge_c_rate", *FEATURES}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path}: missing columns: {sorted(missing)}")

    efc0 = raw[raw["curve_type"].eq("efc0")].set_index("cell_id")
    efc50 = raw[raw["curve_type"].eq("efc50")].set_index("cell_id")
    ids = [cid for cid in efc50.index if cid in efc0.index and cid not in excluded]
    efc0 = efc0.loc[ids]
    efc50 = efc50.loc[ids]

    x0 = efc0[FEATURES].to_numpy(float)
    x50 = efc50[FEATURES].to_numpy(float)
    x = np.column_stack([x50, np.abs(x50 - x0)])
    z = StandardScaler().fit_transform(x)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    scores = u * s
    variance = (s ** 2) / (z.shape[0] - 1)
    explained = variance / variance.sum()

    meta_cols = ["chemistry", "temperature_C", "charge_c_rate", "discharge_c_rate"]
    for optional in ["cycle_life_efc", "cycle_life_censored", "lifetime_status", "source_family", "source_chemistry"]:
        if optional in efc50.columns:
            meta_cols.append(optional)
    meta = efc50[meta_cols].copy()
    meta.insert(0, "cell_id", ids)
    meta["chemistry_loco"] = meta["chemistry"].replace({"PA": "POUCH", "PBC": "POUCH", "PD": "POUCH"})
    return z, scores, explained, meta


def design_matrices(meta: pd.DataFrame):
    chem = pd.get_dummies(meta["chemistry_loco"], drop_first=True, dtype=float).to_numpy()
    cond_raw = meta[["temperature_C", "charge_c_rate", "discharge_c_rate"]].to_numpy(float)
    cond = StandardScaler().fit_transform(cond_raw)
    cond_poly = PolynomialFeatures(2, include_bias=False).fit_transform(cond)

    # Chemistry-specific linear condition slopes. This permits the effect of
    # temperature/rates to differ by chemistry rather than forcing one global slope.
    chem_full = pd.get_dummies(meta["chemistry_loco"], drop_first=False, dtype=float)
    interactions = [chem_full[[c]].to_numpy() * cond for c in chem_full.columns]
    chem_specific = np.column_stack([chem, cond, *interactions])

    return {
        "chemistry": chem,
        "conditions_linear": cond,
        "conditions_quadratic": cond_poly,
        "chemistry_plus_conditions": np.column_stack([chem, cond]),
        "chemistry_plus_conditions_quadratic": np.column_stack([chem, cond_poly]),
        "chemistry_specific_condition_slopes": chem_specific,
    }


def residualize(y: np.ndarray, design: np.ndarray) -> np.ndarray:
    m = LinearRegression().fit(design, y)
    return y - m.predict(design)


def save_scatter_chemistry(df: pd.DataFrame, x: str, y: str, path: Path, title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for chem in CHEM_ORDER:
        sub = df[df["chemistry"].astype(str).eq(chem)]
        if len(sub):
            ax.scatter(sub[x], sub[y], s=48, alpha=0.75, label=chem)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(title="Chemistry", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_scatter_continuous(df: pd.DataFrame, x: str, y: str, color: str, path: Path, title: str, xlabel: str, ylabel: str, cbar_label: str):
    fig, ax = plt.subplots(figsize=(10, 7.5))
    sc = ax.scatter(df[x], df[y], c=df[color], s=48, alpha=0.78)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(cbar_label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def analyze_one(path: Path, outdir: Path, label: str, excluded: set[str]):
    outdir.mkdir(parents=True, exist_ok=True)
    plots = outdir / "plots"
    plots.mkdir(exist_ok=True)

    z, scores, explained, meta = build_representation(path, excluded)
    designs = design_matrices(meta)

    # Save recomputed scores so all downstream analyses use the same SVD.
    score_df = meta.copy()
    for i in range(scores.shape[1]):
        score_df[f"PC{i+1}"] = scores[:, i]
    score_df.to_csv(outdir / "pc_scores_recomputed.csv", index=False)

    pd.DataFrame({
        "PC": np.arange(1, len(explained) + 1),
        "explained_variance_ratio": explained,
        "cumulative_explained_variance": np.cumsum(explained),
    }).to_csv(outdir / "explained_variance.csv", index=False)

    # Variance partitioning at several dimensionalities.
    rows = []
    ks = [k for k in [2, 5, 10, 28] if k <= scores.shape[1]]
    for k in ks:
        y = scores[:, :k]
        r_chem = multivariate_r2(y, designs["chemistry"])
        r_cond_lin = multivariate_r2(y, designs["conditions_linear"])
        r_cond_poly = multivariate_r2(y, designs["conditions_quadratic"])
        r_add_lin = multivariate_r2(y, designs["chemistry_plus_conditions"])
        r_add_poly = multivariate_r2(y, designs["chemistry_plus_conditions_quadratic"])
        r_inter = multivariate_r2(y, designs["chemistry_specific_condition_slopes"])
        rows.append({
            "n_pcs": k,
            "chemistry_r2": r_chem,
            "conditions_linear_r2": r_cond_lin,
            "conditions_quadratic_r2": r_cond_poly,
            "chemistry_plus_conditions_linear_r2": r_add_lin,
            "chemistry_plus_conditions_quadratic_r2": r_add_poly,
            "unique_chemistry_over_quadratic_conditions": r_add_poly - r_cond_poly,
            "unique_conditions_over_chemistry_quadratic": r_add_poly - r_chem,
            "shared_chemistry_condition_fraction": r_chem + r_cond_poly - r_add_poly,
            "chemistry_specific_condition_model_r2": r_inter,
            "condition_increment_with_chemistry_specific_slopes": r_inter - r_chem,
            "chemistry_eta2": eta2_categorical(y, meta["chemistry_loco"]),
            "chemistry_silhouette_loco": silhouette_score(y, meta["chemistry_loco"]),
            "chemistry_silhouette_9class": silhouette_score(y, meta["chemistry"]),
        })
    vp = pd.DataFrame(rows)
    vp.to_csv(outdir / "variance_partitioning.csv", index=False)

    # Per-PC effects: chemistry and operating conditions.
    per_pc = []
    for i in range(scores.shape[1]):
        y = scores[:, [i]]
        rchem = multivariate_r2(y, designs["chemistry"])
        rcond = multivariate_r2(y, designs["conditions_quadratic"])
        rjoint = multivariate_r2(y, designs["chemistry_plus_conditions_quadratic"])
        per_pc.append({
            "PC": i + 1,
            "explained_variance_ratio": explained[i],
            "chemistry_r2": rchem,
            "conditions_quadratic_r2": rcond,
            "unique_chemistry": rjoint - rcond,
            "unique_conditions": rjoint - rchem,
            "joint_r2": rjoint,
            "temperature_pearson_r": np.corrcoef(scores[:, i], meta["temperature_C"])[0, 1],
            "charge_rate_pearson_r": np.corrcoef(scores[:, i], meta["charge_c_rate"])[0, 1],
            "discharge_rate_pearson_r": np.corrcoef(scores[:, i], meta["discharge_c_rate"])[0, 1],
        })
    pd.DataFrame(per_pc).to_csv(outdir / "per_pc_metadata_effects.csv", index=False)

    # Cross-validated chemistry separability and condition predictability from PCs.
    pred_rows = []
    for k in ks:
        x = scores[:, :k]
        cv_chem = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
        chem_bacc = cross_val_score(clf, x, meta["chemistry_loco"], cv=cv_chem, scoring="balanced_accuracy").mean()
        row = {"n_pcs": k, "chemistry_balanced_accuracy_cv": chem_bacc}
        cv_reg = KFold(n_splits=5, shuffle=True, random_state=0)
        for target in ["temperature_C", "charge_c_rate", "discharge_c_rate"]:
            reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            row[f"{target}_r2_cv"] = cross_val_score(reg, x, meta[target].to_numpy(float), cv=cv_reg, scoring="r2").mean()
        pred_rows.append(row)
    pd.DataFrame(pred_rows).to_csv(outdir / "pc_metadata_predictability.csv", index=False)

    # Residualized PC-space diagnostics.
    # Remove quadratic condition effects from full standardized 28-D representation,
    # then re-SVD and color by chemistry.
    z_no_cond = residualize(z, designs["conditions_quadratic"])
    u, s, vt = np.linalg.svd(z_no_cond, full_matrices=False)
    pc = u * s
    res = meta.copy()
    res["RPC1"] = pc[:, 0]
    res["RPC2"] = pc[:, 1]
    save_scatter_chemistry(
        res, "RPC1", "RPC2", plots / "chemistry_after_condition_residualization.png",
        f"{label}: chemistry after removing quadratic condition effects",
        "Residual PC1", "Residual PC2")

    # Remove chemistry means from the standardized representation, then re-SVD and
    # color by each operating condition. This isolates within-chemistry condition structure.
    z_no_chem = residualize(z, designs["chemistry"])
    u, s, vt = np.linalg.svd(z_no_chem, full_matrices=False)
    pc = u * s
    cres = meta.copy()
    cres["RPC1"] = pc[:, 0]
    cres["RPC2"] = pc[:, 1]
    for col, lab in [
        ("charge_c_rate", "Charge C-rate"),
        ("discharge_c_rate", "Discharge C-rate"),
        ("temperature_C", "Temperature (C)"),
    ]:
        save_scatter_continuous(
            cres, "RPC1", "RPC2", col,
            plots / f"{col}_after_chemistry_residualization.png",
            f"{label}: {lab} after removing chemistry means",
            "Residual PC1", "Residual PC2", lab)

    # Plain primary plots for direct reference.
    plain = meta.copy(); plain["PC1"] = scores[:, 0]; plain["PC2"] = scores[:, 1]
    save_scatter_chemistry(
        plain, "PC1", "PC2", plots / "pc1_pc2_by_chemistry.png",
        f"{label}: PC1 vs PC2 by chemistry",
        f"PC1 ({100*explained[0]:.1f}%)", f"PC2 ({100*explained[1]:.1f}%)")
    for col, lab in [("charge_c_rate", "Charge C-rate"), ("discharge_c_rate", "Discharge C-rate"), ("temperature_C", "Temperature (C)")]:
        save_scatter_continuous(
            plain, "PC1", "PC2", col, plots / f"pc1_pc2_by_{col}.png",
            f"{label}: PC1 vs PC2 by {lab}",
            f"PC1 ({100*explained[0]:.1f}%)", f"PC2 ({100*explained[1]:.1f}%)", lab)

    summary = {
        "label": label,
        "n_cells": int(len(meta)),
        "excluded_cells": sorted(excluded),
        "pc1_explained": float(explained[0]),
        "pc2_explained": float(explained[1]),
        "pc1_pc2_cumulative": float(explained[:2].sum()),
        "full_space": vp.loc[vp["n_pcs"].eq(max(ks))].iloc[0].to_dict(),
    }
    with open(outdir / "metadata_structure_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp", type=Path, required=True)
    ap.add_argument("--nsf", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("pc_metadata_structure"))
    ap.add_argument("--keep-nsf-outliers", action="store_true", help="Do not remove the two previously identified NSF outliers.")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    summaries.append(analyze_one(args.mlp, args.output_dir / "mlp", "MLP3", set()))
    nsf_excluded = set() if args.keep_nsf_outliers else set(DEFAULT_NSF_OUTLIERS)
    summaries.append(analyze_one(args.nsf, args.output_dir / "nsf", "NSF3", nsf_excluded))

    rows = []
    for s in summaries:
        f = s["full_space"]
        rows.append({
            "model": s["label"],
            "n_cells": s["n_cells"],
            "chemistry_r2_full": f["chemistry_r2"],
            "condition_quadratic_r2_full": f["conditions_quadratic_r2"],
            "unique_chemistry_full": f["unique_chemistry_over_quadratic_conditions"],
            "unique_conditions_full": f["unique_conditions_over_chemistry_quadratic"],
            "shared_fraction_full": f["shared_chemistry_condition_fraction"],
            "condition_increment_chemistry_specific_slopes_full": f["condition_increment_with_chemistry_specific_slopes"],
        })
    pd.DataFrame(rows).to_csv(args.output_dir / "model_comparison.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
