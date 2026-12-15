#!/usr/bin/env python3
"""Analyze the relationship between inferred-parameter PCs and battery lifetime.

The script uses the same 28-D representation as the preceding SVD analyses:
    [14 EFC50 features, abs(14 EFC50 - EFC0 features)]
Each feature is standardized globally before SVD.  NSF3 removes the two
previously identified extreme cells by default so that its PC basis matches the
outlier-clean metadata-structure analysis.

Lifetime analysis is restricted to uncensored cells by default.  The primary
lifetime target is log10(cycle_life_efc), with MAPE also reported after mapping
predictions back to EFC.

Four complementary questions are evaluated:
  1. Global PC-lifetime relationship.
  2. Within-chemistry PC-lifetime relationship.
  3. Lifetime signal beyond a chemistry baseline.
  4. Lifetime signal beyond chemistry + operating-condition baselines.

Descriptive residual correlations use full-data baselines.  All cross-validated
scores are leakage-safe: chemistry/condition baselines are fit using the
training fold only, then applied to the validation fold before the PC residual
model is evaluated.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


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

CHEM_ORDER_LOCO = ["25R", "HG2", "M1A", "MJ1", "POUCH", "VTC5A", "VTC6"]
CONDITION_COLS = ["temperature_C", "charge_c_rate", "discharge_c_rate"]


def safe_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xx, yy = np.asarray(x)[mask], np.asarray(y)[mask]
    if len(xx) < 3 or np.std(xx) == 0 or np.std(yy) == 0:
        return np.nan, np.nan
    return float(pearsonr(xx, yy).statistic), float(spearmanr(xx, yy).statistic)


def mape_fraction(y_true_efc: np.ndarray, y_pred_efc: np.ndarray) -> float:
    y_true_efc = np.asarray(y_true_efc, float)
    y_pred_efc = np.asarray(y_pred_efc, float)
    mask = np.isfinite(y_true_efc) & np.isfinite(y_pred_efc) & (y_true_efc > 0)
    if not np.any(mask):
        return np.nan
    return float(np.mean(np.abs(y_pred_efc[mask] - y_true_efc[mask]) / y_true_efc[mask]))


def build_representation(path: Path, excluded: set[str]):
    raw = pd.read_csv(path)
    required = {
        "cell_id", "curve_type", "chemistry", "temperature_C",
        "charge_c_rate", "discharge_c_rate", "cycle_life_efc",
        "cycle_life_censored", *FEATURES,
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path}: missing columns: {sorted(missing)}")

    efc0 = raw[raw["curve_type"].eq("efc0")].drop_duplicates("cell_id").set_index("cell_id")
    efc50 = raw[raw["curve_type"].eq("efc50")].drop_duplicates("cell_id").set_index("cell_id")
    ids = [cid for cid in efc50.index if cid in efc0.index and cid not in excluded]
    if not ids:
        raise ValueError(f"{path}: no paired EFC0/EFC50 cells after exclusions")

    efc0 = efc0.loc[ids]
    efc50 = efc50.loc[ids]

    x0 = efc0[FEATURES].to_numpy(float)
    x50 = efc50[FEATURES].to_numpy(float)
    x = np.column_stack([x50, np.abs(x50 - x0)])
    if not np.isfinite(x).all():
        bad = np.where(~np.isfinite(x).all(axis=1))[0]
        bad_ids = [ids[i] for i in bad[:20]]
        raise ValueError(f"{path}: non-finite 28-D features for cells including {bad_ids}")

    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    scores = u * s
    variance = (s ** 2) / (len(z) - 1)
    explained = variance / variance.sum()

    meta_cols = [
        "chemistry", "temperature_C", "charge_c_rate", "discharge_c_rate",
        "cycle_life_efc", "cycle_life_censored",
    ]
    for optional in ["lifetime_status", "source_family", "source_chemistry", "condition"]:
        if optional in efc50.columns:
            meta_cols.append(optional)
    meta = efc50[meta_cols].copy()
    meta.insert(0, "cell_id", ids)
    meta["chemistry_loco"] = meta["chemistry"].replace({"PA": "POUCH", "PBC": "POUCH", "PD": "POUCH"})
    meta["cycle_life_efc"] = pd.to_numeric(meta["cycle_life_efc"], errors="coerce")
    meta["cycle_life_censored"] = meta["cycle_life_censored"].fillna(False).astype(bool)

    return z, scores, explained, meta, scaler, vt


def observed_lifetime_mask(meta: pd.DataFrame, include_censored: bool) -> np.ndarray:
    life = meta["cycle_life_efc"].to_numpy(float)
    good = np.isfinite(life) & (life > 0)
    if not include_censored:
        good &= ~meta["cycle_life_censored"].to_numpy(bool)
    return good


def fit_chemistry_mean_baseline(y_train: np.ndarray, chem_train: np.ndarray, chem_val: np.ndarray):
    train_df = pd.DataFrame({"chem": chem_train.astype(str), "y": y_train})
    means = train_df.groupby("chem")["y"].mean().to_dict()
    global_mean = float(np.mean(y_train))
    pred_train = np.array([means.get(str(c), global_mean) for c in chem_train], float)
    pred_val = np.array([means.get(str(c), global_mean) for c in chem_val], float)
    return pred_train, pred_val


def _make_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # sklearn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def fit_chemistry_condition_baseline(
    y_train: np.ndarray,
    chem_train: np.ndarray,
    cond_train: np.ndarray,
    chem_val: np.ndarray,
    cond_val: np.ndarray,
    alpha: float = 1.0,
):
    ohe = _make_ohe()
    chem_tr = ohe.fit_transform(chem_train.astype(str).reshape(-1, 1))
    chem_va = ohe.transform(chem_val.astype(str).reshape(-1, 1))

    cond_scaler = StandardScaler()
    c_tr = cond_scaler.fit_transform(cond_train)
    c_va = cond_scaler.transform(cond_val)
    poly = PolynomialFeatures(2, include_bias=False)
    cp_tr = poly.fit_transform(c_tr)
    cp_va = poly.transform(c_va)

    design_tr = np.column_stack([chem_tr, cp_tr])
    design_va = np.column_stack([chem_va, cp_va])
    model = Ridge(alpha=alpha)
    model.fit(design_tr, y_train)
    return model.predict(design_tr), model.predict(design_va)


def full_data_baselines(meta: pd.DataFrame, y_log: np.ndarray):
    chem = meta["chemistry_loco"].astype(str).to_numpy()
    cond = meta[CONDITION_COLS].to_numpy(float)

    chem_train_pred, _ = fit_chemistry_mean_baseline(y_log, chem, chem)
    cc_train_pred, _ = fit_chemistry_condition_baseline(y_log, chem, cond, chem, cond)
    return chem_train_pred, cc_train_pred


def make_stratified_splits(chem: np.ndarray, random_state: int = 0):
    labels, counts = np.unique(chem.astype(str), return_counts=True)
    n_splits = int(min(5, counts.min()))
    if n_splits < 2:
        raise ValueError(f"Need at least 2 observed-lifetime cells per chemistry; counts={dict(zip(labels, counts))}")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(cv.split(np.zeros(len(chem)), chem)), n_splits


def fit_pc_ridge(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, alpha: float = 1.0):
    scaler = StandardScaler()
    xt = scaler.fit_transform(x_train)
    xv = scaler.transform(x_val)
    model = Ridge(alpha=alpha)
    model.fit(xt, y_train)
    return model.predict(xt), model.predict(xv)


def evaluate_oof_predictions(y_log: np.ndarray, pred_log: np.ndarray) -> dict:
    y_efc = np.power(10.0, y_log)
    pred_efc = np.power(10.0, pred_log)
    return {
        "log_r2": float(r2_score(y_log, pred_log)),
        "log_mae": float(mean_absolute_error(y_log, pred_log)),
        "cell_mape": mape_fraction(y_efc, pred_efc),
        "pearson_log": safe_corr(y_log, pred_log)[0],
        "spearman_log": safe_corr(y_log, pred_log)[1],
    }


def global_cv(scores: np.ndarray, y_log: np.ndarray, chem: np.ndarray, ks: list[int], ridge_alpha: float):
    splits, n_splits = make_stratified_splits(chem)
    rows, predictions = [], []
    for k in ks:
        pred = np.full(len(y_log), np.nan)
        base = np.full(len(y_log), np.nan)
        for tr, va in splits:
            _, p = fit_pc_ridge(scores[tr, :k], y_log[tr], scores[va, :k], ridge_alpha)
            pred[va] = p
            base[va] = np.mean(y_log[tr])
        m = evaluate_oof_predictions(y_log, pred)
        b = evaluate_oof_predictions(y_log, base)
        rows.append({
            "analysis": "global",
            "n_pcs": k,
            "n_splits": n_splits,
            **m,
            "baseline_log_r2": b["log_r2"],
            "baseline_cell_mape": b["cell_mape"],
            "incremental_log_r2_over_baseline": m["log_r2"] - b["log_r2"],
        })
        predictions.append(("global", k, pred, base, np.full(len(y_log), np.nan)))
    return rows, predictions


def residual_cv(
    scores: np.ndarray,
    y_log: np.ndarray,
    chem: np.ndarray,
    cond: np.ndarray,
    ks: list[int],
    ridge_alpha: float,
    baseline_kind: str,
):
    splits, n_splits = make_stratified_splits(chem)
    rows, predictions = [], []
    for k in ks:
        pred_full = np.full(len(y_log), np.nan)
        pred_base = np.full(len(y_log), np.nan)
        pred_resid = np.full(len(y_log), np.nan)
        true_resid = np.full(len(y_log), np.nan)

        for tr, va in splits:
            if baseline_kind == "chemistry":
                btr, bva = fit_chemistry_mean_baseline(y_log[tr], chem[tr], chem[va])
            elif baseline_kind == "chemistry_conditions":
                btr, bva = fit_chemistry_condition_baseline(
                    y_log[tr], chem[tr], cond[tr], chem[va], cond[va], alpha=ridge_alpha
                )
            else:
                raise ValueError(baseline_kind)

            rtr = y_log[tr] - btr
            _, rva_pred = fit_pc_ridge(scores[tr, :k], rtr, scores[va, :k], ridge_alpha)
            pred_base[va] = bva
            pred_resid[va] = rva_pred
            true_resid[va] = y_log[va] - bva
            pred_full[va] = bva + rva_pred

        full_metrics = evaluate_oof_predictions(y_log, pred_full)
        base_metrics = evaluate_oof_predictions(y_log, pred_base)
        residual_r2 = float(r2_score(true_resid, pred_resid))
        residual_mae = float(mean_absolute_error(true_resid, pred_resid))
        rows.append({
            "analysis": baseline_kind + "_residual",
            "n_pcs": k,
            "n_splits": n_splits,
            **full_metrics,
            "baseline_log_r2": base_metrics["log_r2"],
            "baseline_cell_mape": base_metrics["cell_mape"],
            "incremental_log_r2_over_baseline": full_metrics["log_r2"] - base_metrics["log_r2"],
            "residual_r2": residual_r2,
            "residual_mae": residual_mae,
        })
        predictions.append((baseline_kind + "_residual", k, pred_full, pred_base, pred_resid))
    return rows, predictions


def within_chemistry_cv(scores: np.ndarray, y_log: np.ndarray, chem: np.ndarray, ks: list[int], ridge_alpha: float):
    rows, predictions, per_chem_rows = [], [], []
    unique_chems = [c for c in CHEM_ORDER_LOCO if c in set(chem)]

    for k in ks:
        pred = np.full(len(y_log), np.nan)
        base = np.full(len(y_log), np.nan)
        for c in unique_chems:
            idx = np.where(chem == c)[0]
            n = len(idx)
            if n < 4:
                continue
            n_splits = min(5, n)
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=0)
            for tr_local, va_local in cv.split(idx):
                tr, va = idx[tr_local], idx[va_local]
                _, p = fit_pc_ridge(scores[tr, :k], y_log[tr], scores[va, :k], ridge_alpha)
                pred[va] = p
                base[va] = np.mean(y_log[tr])

            valid_c = np.isfinite(pred[idx])
            if valid_c.sum() >= 3:
                mc = evaluate_oof_predictions(y_log[idx][valid_c], pred[idx][valid_c])
                bc = evaluate_oof_predictions(y_log[idx][valid_c], base[idx][valid_c])
                per_chem_rows.append({
                    "chemistry_loco": c,
                    "n_pcs": k,
                    "n_cells": int(valid_c.sum()),
                    **mc,
                    "baseline_log_r2": bc["log_r2"],
                    "baseline_cell_mape": bc["cell_mape"],
                })

        valid = np.isfinite(pred)
        m = evaluate_oof_predictions(y_log[valid], pred[valid])
        b = evaluate_oof_predictions(y_log[valid], base[valid])

        # Chemistry-normalized R2: compare residuals around each chemistry's
        # OOF baseline rather than allowing between-chemistry scale to dominate.
        true_resid = y_log[valid] - base[valid]
        pred_resid = pred[valid] - base[valid]
        residual_r2 = float(r2_score(true_resid, pred_resid))

        rows.append({
            "analysis": "within_chemistry",
            "n_pcs": k,
            "n_splits": "per_chemistry_5fold",
            **m,
            "baseline_log_r2": b["log_r2"],
            "baseline_cell_mape": b["cell_mape"],
            "incremental_log_r2_over_baseline": m["log_r2"] - b["log_r2"],
            "residual_r2": residual_r2,
        })
        predictions.append(("within_chemistry", k, pred, base, pred - base))

    return rows, predictions, per_chem_rows


def descriptive_correlations(scores: np.ndarray, meta: pd.DataFrame, y_log: np.ndarray, explained: np.ndarray):
    chem = meta["chemistry_loco"].astype(str).to_numpy()
    chem_base, cc_base = full_data_baselines(meta, y_log)
    y_chem_resid = y_log - chem_base
    y_cc_resid = y_log - cc_base

    rows = []
    within_rows = []
    for i in range(scores.shape[1]):
        pc = scores[:, i]
        gp, gs = safe_corr(pc, y_log)
        cp, cs = safe_corr(pc, y_chem_resid)
        xp, xs = safe_corr(pc, y_cc_resid)

        within_p, within_s, within_abs_p, within_abs_s, weights = [], [], [], [], []
        for c in CHEM_ORDER_LOCO:
            idx = np.where(chem == c)[0]
            if len(idx) < 3:
                continue
            p, s = safe_corr(pc[idx], y_log[idx])
            within_rows.append({
                "chemistry_loco": c,
                "PC": i + 1,
                "n_cells": len(idx),
                "pearson_log_lifetime": p,
                "spearman_log_lifetime": s,
            })
            if np.isfinite(p) and np.isfinite(s):
                within_p.append(p); within_s.append(s)
                within_abs_p.append(abs(p)); within_abs_s.append(abs(s)); weights.append(len(idx))

        w = np.asarray(weights, float)
        rows.append({
            "PC": i + 1,
            "explained_variance_ratio": explained[i],
            "global_pearson_log_lifetime": gp,
            "global_spearman_log_lifetime": gs,
            "chemistry_residual_pearson": cp,
            "chemistry_residual_spearman": cs,
            "chemistry_condition_residual_pearson": xp,
            "chemistry_condition_residual_spearman": xs,
            "within_chemistry_weighted_pearson": float(np.average(within_p, weights=w)) if len(w) else np.nan,
            "within_chemistry_weighted_spearman": float(np.average(within_s, weights=w)) if len(w) else np.nan,
            "within_chemistry_weighted_abs_pearson": float(np.average(within_abs_p, weights=w)) if len(w) else np.nan,
            "within_chemistry_weighted_abs_spearman": float(np.average(within_abs_s, weights=w)) if len(w) else np.nan,
        })

    return pd.DataFrame(rows), pd.DataFrame(within_rows), chem_base, cc_base


def save_pc12_color_plot(df: pd.DataFrame, color: str, path: Path, title: str, cbar_label: str):
    fig, ax = plt.subplots(figsize=(10, 7.5))
    sc = ax.scatter(df["PC1"], df["PC2"], c=df[color], s=50, alpha=0.8)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(cbar_label)
    ax.set_title(title)
    ax.set_xlabel(df.attrs.get("pc1_label", "PC1"))
    ax.set_ylabel(df.attrs.get("pc2_label", "PC2"))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_profiles(corr: pd.DataFrame, path: Path, max_pc: int = 10):
    d = corr[corr["PC"] <= max_pc]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.axhline(0, linewidth=1)
    ax.plot(d["PC"], d["global_spearman_log_lifetime"], marker="o", label="Global")
    ax.plot(d["PC"], d["chemistry_residual_spearman"], marker="o", label="Chemistry-residualized lifetime")
    ax.plot(d["PC"], d["chemistry_condition_residual_spearman"], marker="o", label="Chemistry + condition residualized")
    ax.plot(d["PC"], d["within_chemistry_weighted_spearman"], marker="o", label="Within-chemistry weighted")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Spearman correlation with log lifetime")
    ax.set_title("PC-lifetime correlation after removing chemistry/condition structure")
    ax.set_xticks(d["PC"])
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_within_heatmap(within: pd.DataFrame, path: Path, max_pc: int = 10):
    p = within[within["PC"] <= max_pc].pivot(index="chemistry_loco", columns="PC", values="spearman_log_lifetime")
    p = p.reindex([c for c in CHEM_ORDER_LOCO if c in p.index])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    im = ax.imshow(p.to_numpy(float), aspect="auto", vmin=-1, vmax=1)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Spearman r")
    ax.set_yticks(np.arange(len(p.index)), labels=p.index)
    ax.set_xticks(np.arange(len(p.columns)), labels=[f"PC{c}" for c in p.columns])
    ax.set_title("Within-chemistry PC vs log-lifetime correlations")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cv_metric(cv_df: pd.DataFrame, metric: str, ylabel: str, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    for analysis, sub in cv_df.groupby("analysis", sort=False):
        ax.plot(sub["n_pcs"], sub[metric], marker="o", label=analysis.replace("_", " "))
    ax.set_xlabel("Number of PCs")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def analyze_one(path: Path, outdir: Path, label: str, excluded: set[str], include_censored: bool, ridge_alpha: float):
    outdir.mkdir(parents=True, exist_ok=True)
    plots = outdir / "plots"
    plots.mkdir(exist_ok=True)

    z, scores_all, explained, meta_all, feature_scaler, vt = build_representation(path, excluded)
    mask = observed_lifetime_mask(meta_all, include_censored)
    meta = meta_all.loc[mask].reset_index(drop=True)
    scores = scores_all[mask]
    y_efc = meta["cycle_life_efc"].to_numpy(float)
    y_log = np.log10(y_efc)
    chem = meta["chemistry_loco"].astype(str).to_numpy()
    cond = meta[CONDITION_COLS].to_numpy(float)

    # Save scores and lifetime metadata for transparent downstream use.
    score_df = meta.copy()
    score_df["log10_cycle_life_efc"] = y_log
    for i in range(scores.shape[1]):
        score_df[f"PC{i+1}"] = scores[:, i]
    score_df.to_csv(outdir / "pc_lifetime_scores.csv", index=False)

    corr_df, within_df, chem_base_full, cc_base_full = descriptive_correlations(scores, meta, y_log, explained)
    corr_df.to_csv(outdir / "pc_lifetime_correlations.csv", index=False)
    within_df.to_csv(outdir / "within_chemistry_pc_correlations.csv", index=False)

    score_df["chemistry_mean_log_lifetime"] = chem_base_full
    score_df["chemistry_residual_log_lifetime"] = y_log - chem_base_full
    score_df["chemistry_condition_baseline_log_lifetime"] = cc_base_full
    score_df["chemistry_condition_residual_log_lifetime"] = y_log - cc_base_full
    score_df.to_csv(outdir / "pc_lifetime_scores_with_residuals.csv", index=False)

    ks = [k for k in [1, 2, 5, 10, 28] if k <= scores.shape[1]]
    cv_rows = []
    pred_chunks = []

    r, p = global_cv(scores, y_log, chem, ks, ridge_alpha)
    cv_rows.extend(r); pred_chunks.extend(p)
    r, p, per_chem = within_chemistry_cv(scores, y_log, chem, ks, ridge_alpha)
    cv_rows.extend(r); pred_chunks.extend(p)
    r, p = residual_cv(scores, y_log, chem, cond, ks, ridge_alpha, "chemistry")
    cv_rows.extend(r); pred_chunks.extend(p)
    r, p = residual_cv(scores, y_log, chem, cond, ks, ridge_alpha, "chemistry_conditions")
    cv_rows.extend(r); pred_chunks.extend(p)

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(outdir / "pc_lifetime_cv_summary.csv", index=False)
    pd.DataFrame(per_chem).to_csv(outdir / "within_chemistry_cv_by_population.csv", index=False)

    # Save all OOF predictions, one row per cell/model/k.
    pred_rows = []
    base_meta = meta[["cell_id", "chemistry", "chemistry_loco", "cycle_life_efc"]].copy()
    for analysis, k, pred_log, base_log, pred_resid in pred_chunks:
        for i in range(len(meta)):
            pred_rows.append({
                "analysis": analysis,
                "n_pcs": k,
                "cell_id": meta.loc[i, "cell_id"],
                "chemistry": meta.loc[i, "chemistry"],
                "chemistry_loco": meta.loc[i, "chemistry_loco"],
                "cycle_life_efc": y_efc[i],
                "true_log10_lifetime": y_log[i],
                "prediction_log10_lifetime": pred_log[i] if np.isfinite(pred_log[i]) else np.nan,
                "prediction_efc": 10 ** pred_log[i] if np.isfinite(pred_log[i]) else np.nan,
                "baseline_log10_lifetime": base_log[i] if np.isfinite(base_log[i]) else np.nan,
                "baseline_efc": 10 ** base_log[i] if np.isfinite(base_log[i]) else np.nan,
                "predicted_residual_log10_lifetime": pred_resid[i] if np.isfinite(pred_resid[i]) else np.nan,
            })
    pd.DataFrame(pred_rows).to_csv(outdir / "pc_lifetime_oof_predictions.csv", index=False)

    # Core plots.
    p12 = score_df.copy()
    p12.attrs["pc1_label"] = f"PC1 ({100*explained[0]:.1f}%)"
    p12.attrs["pc2_label"] = f"PC2 ({100*explained[1]:.1f}%)"
    save_pc12_color_plot(p12, "log10_cycle_life_efc", plots / "pc1_pc2_by_log_lifetime.png",
                         f"{label}: PC1 vs PC2 by log lifetime", "log10 lifetime (EFC)")
    save_pc12_color_plot(p12, "chemistry_residual_log_lifetime", plots / "pc1_pc2_by_chemistry_residual_lifetime.png",
                         f"{label}: lifetime residual after chemistry baseline", "log-lifetime residual")
    save_pc12_color_plot(p12, "chemistry_condition_residual_log_lifetime", plots / "pc1_pc2_by_chemistry_condition_residual_lifetime.png",
                         f"{label}: lifetime residual after chemistry + condition baseline", "log-lifetime residual")

    plot_correlation_profiles(corr_df, plots / "pc_lifetime_correlation_profiles.png", max_pc=min(10, scores.shape[1]))
    plot_within_heatmap(within_df, plots / "within_chemistry_pc_lifetime_spearman_heatmap.png", max_pc=min(10, scores.shape[1]))
    plot_cv_metric(cv_df, "log_r2", "OOF log-lifetime R2", plots / "cv_log_r2_vs_n_pcs.png",
                   f"{label}: cross-validated lifetime prediction vs number of PCs")
    plot_cv_metric(cv_df, "cell_mape", "OOF cell MAPE", plots / "cv_mape_vs_n_pcs.png",
                   f"{label}: cross-validated cell MAPE vs number of PCs")

    # Incremental signal: global/within use full log R2; residual analyses use residual R2.
    inc_rows = []
    for _, row in cv_df.iterrows():
        if row["analysis"] in {"chemistry_residual", "chemistry_conditions_residual"}:
            value = row.get("residual_r2", np.nan)
        elif row["analysis"] == "within_chemistry":
            value = row.get("residual_r2", np.nan)
        else:
            value = row["log_r2"]
        inc_rows.append({"analysis": row["analysis"], "n_pcs": row["n_pcs"], "pc_signal_r2": value})
    inc_df = pd.DataFrame(inc_rows)
    plot_cv_metric(inc_df, "pc_signal_r2", "PC signal R2", plots / "cv_pc_signal_r2_vs_n_pcs.png",
                   f"{label}: lifetime signal attributable to PCs")

    # Summary values for concise comparison.
    top_global = corr_df.iloc[np.nanargmax(np.abs(corr_df["global_spearman_log_lifetime"].to_numpy(float)))]
    top_chem_resid = corr_df.iloc[np.nanargmax(np.abs(corr_df["chemistry_residual_spearman"].to_numpy(float)))]
    top_cc_resid = corr_df.iloc[np.nanargmax(np.abs(corr_df["chemistry_condition_residual_spearman"].to_numpy(float)))]
    best_cv = cv_df.loc[cv_df.groupby("analysis")["log_r2"].idxmax()].copy()

    summary = {
        "model": label,
        "input": str(path),
        "n_paired_cells_after_outlier_exclusion": int(len(meta_all)),
        "n_lifetime_cells_used": int(len(meta)),
        "n_censored_excluded": int((~mask).sum()) if not include_censored else 0,
        "include_censored": bool(include_censored),
        "excluded_cells": sorted(excluded),
        "ridge_alpha": float(ridge_alpha),
        "pc1_explained_variance": float(explained[0]),
        "pc2_explained_variance": float(explained[1]),
        "top_global_spearman_pc": int(top_global["PC"]),
        "top_global_spearman": float(top_global["global_spearman_log_lifetime"]),
        "top_chemistry_residual_spearman_pc": int(top_chem_resid["PC"]),
        "top_chemistry_residual_spearman": float(top_chem_resid["chemistry_residual_spearman"]),
        "top_chemistry_condition_residual_spearman_pc": int(top_cc_resid["PC"]),
        "top_chemistry_condition_residual_spearman": float(top_cc_resid["chemistry_condition_residual_spearman"]),
        "best_cv_by_analysis": best_cv.to_dict(orient="records"),
    }
    with open(outdir / "lifetime_pc_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else x)

    return summary, cv_df, corr_df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mlp", type=Path, required=True, help="MLP3 experimental inference CSV")
    ap.add_argument("--nsf", type=Path, required=True, help="NSF3 experimental inference CSV")
    ap.add_argument("--output-dir", type=Path, default=Path("pc_lifetime_analysis"))
    ap.add_argument("--keep-nsf-outliers", action="store_true",
                    help="Keep the two previously identified extreme NSF cells and recompute SVD with them included.")
    ap.add_argument("--include-censored", action="store_true",
                    help="Treat censored cycle_life_efc values as exact. Not recommended; default excludes censored cells.")
    ap.add_argument("--ridge-alpha", type=float, default=1.0,
                    help="Ridge regularization for PC and chemistry+condition models (default: 1.0).")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    s, cv_mlp, corr_mlp = analyze_one(
        args.mlp, args.output_dir / "mlp", "MLP3", set(), args.include_censored, args.ridge_alpha
    )
    summaries.append(s)

    nsf_excluded = set() if args.keep_nsf_outliers else set(DEFAULT_NSF_OUTLIERS)
    s, cv_nsf, corr_nsf = analyze_one(
        args.nsf, args.output_dir / "nsf", "NSF3", nsf_excluded, args.include_censored, args.ridge_alpha
    )
    summaries.append(s)

    # Cross-model comparison at each analysis/k.
    comp = pd.concat([
        cv_mlp.assign(model="MLP3"),
        cv_nsf.assign(model="NSF3"),
    ], ignore_index=True)
    comp.to_csv(args.output_dir / "model_comparison_cv.csv", index=False)

    corr_comp = pd.concat([
        corr_mlp.assign(model="MLP3"),
        corr_nsf.assign(model="NSF3"),
    ], ignore_index=True)
    corr_comp.to_csv(args.output_dir / "model_comparison_correlations.csv", index=False)

    with open(args.output_dir / "analysis_summary.json", "w") as f:
        json.dump(summaries, f, indent=2)

    print("\nLifetime-PC analysis complete")
    print(f"Output: {args.output_dir}")
    for s in summaries:
        print(
            f"{s['model']}: n={s['n_lifetime_cells_used']}, "
            f"top global Spearman PC{s['top_global_spearman_pc']}={s['top_global_spearman']:.3f}, "
            f"top chemistry-residual PC{s['top_chemistry_residual_spearman_pc']}={s['top_chemistry_residual_spearman']:.3f}, "
            f"top chemistry+condition residual PC{s['top_chemistry_condition_residual_spearman_pc']}={s['top_chemistry_condition_residual_spearman']:.3f}"
        )


if __name__ == "__main__":
    main()
