#!/usr/bin/env python3
"""
Operating-condition matching audit between released per-chemistry paper arrays and our MLP3/NSF3 inference.

No lifetime or inferred-feature value is used to decide cell identity.
Matching key is only:
    chemistry + paper-style rounded (temperature, charge C-rate, discharge C-rate)

The script explicitly distinguishes:
  * unique_1to1       : 1 paper cell, 1 our cell
  * ambiguous_equal   : same condition and same multiplicity >1
  * ambiguous_unequal : same condition, different multiplicity
  * paper_only / our_only

Paper chemistry identity is preserved from the released data_* file names; it is never inferred from the released Case 1 grouped list.

For shared conditions it compares feature distributions and lifetime distributions without
requiring row-level pairing. For ambiguous equal-size conditions, it additionally performs
random within-condition pairings to quantify how uncertain any cell-level comparison is.

Inputs
------
--mlp       experimental_inference_mlp3_all.csv
--nsf       experimental_inference_nsf3_all.csv
--paper-dir directory containing released data_*_efc0.npy/data_*_efc50.npy

Outputs
-------
condition_match_audit.csv
condition_level_comparison.csv
unique_1to1_comparison.csv
ambiguous_equal_permutation_draws.csv
ambiguous_equal_permutation_summary.csv
operating_condition_match_summary.json
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import pearsonr, spearmanr, wasserstein_distance

PUBLIC_CHEMISTRIES = ["25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6"]
PAPER_STEMS = {
    "25R": "25r",
    "HG2": "hg2",
    "M1A": "m1a",
    "MJ1": "mj1",
    "VTC5A": "vtc5a",
    "VTC6": "vtc6",
}

OUR_14_FEATURES = [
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
SHORT_FEATURES = [
    "D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
    "eps_s_n", "eps_s_p", "theta_h_n", "theta_l_n", "theta_h_p",
    "theta_l_p", "theta_off",
]


def finite_corr(x, y, method="spearman"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if len(x) < 3 or np.std(x) <= 0 or np.std(y) <= 0:
        return None
    if method == "pearson":
        v = pearsonr(x, y).statistic
    else:
        v = spearmanr(x, y).statistic
    return None if not np.isfinite(v) else float(v)


def paper_round_conditions(temp, charge, discharge):
    temp = np.asarray(temp, dtype=float)
    charge = np.asarray(charge, dtype=float)
    discharge = np.asarray(discharge, dtype=float)

    T = 5.0 * np.round((temp + 1e-9) / 5.0)
    T[np.isclose(T, -5.0)] = 5.0
    T[np.isclose(T, 13.75)] = 15.0
    T[np.isclose(T, 32.5)] = 35.0

    C = 0.5 * np.round((charge + 1e-9) / 0.5)
    D = 0.5 * np.round((discharge + 1e-9) / 0.5)
    C[np.isclose(C, 0.0)] = 0.5
    D[np.isclose(D, 0.0)] = 0.5
    return T, C, D


def paper_conditions_from_array(a0):
    # Released preprocessing uses temperature col 56, charge means cols
    # 58/60/62/64, discharge means cols 66/68/70/72, ignoring zeros.
    temp = a0[:, 56].astype(float)
    charge_block = a0[:, [58, 60, 62, 64]].astype(float)
    discharge_block = a0[:, [66, 68, 70, 72]].astype(float)

    charge_block = np.where(charge_block != 0, charge_block, np.nan)
    discharge_block = np.where(discharge_block != 0, discharge_block, np.nan)
    with np.errstate(all="ignore"):
        charge = np.nanmean(charge_block, axis=1)
        discharge = np.nanmean(discharge_block, axis=1)
    return paper_round_conditions(temp, charge, discharge)


def identify_group_chemistry(group, raw_arrays):
    """Identify source chemistry from an unchanged released first-14 feature row."""
    probe = np.asarray(group[0, :14], dtype=float)
    matches = []
    for chem, arr in raw_arrays.items():
        X = np.asarray(arr[:, :14], dtype=float)
        # These values are copied directly by the released preprocessing, so
        # exact/near-exact matching is appropriate and avoids using lifetime.
        hit = np.all(np.isclose(X, probe.reshape(1, -1), rtol=1e-12, atol=1e-14, equal_nan=True), axis=1)
        if np.any(hit):
            matches.append(chem)
    if len(matches) != 1:
        raise RuntimeError(
            f"Could not uniquely identify paper group chemistry from released features; matches={matches}"
        )
    return matches[0]


def load_paper_rows(paper_dir, lifetime_min=70.0):
    """
    Load paper rows directly from the released per-chemistry arrays.

    IMPORTANT:
    We intentionally do NOT infer chemistry from generate_data_list_group_mape().
    That released function combines M1A/HG2 before clustering and its returned
    grouped list does not preserve a reliable source-chemistry identity.

    For this matching experiment the chemistry identity is fundamental, so we
    preserve it from the released file name itself and reconstruct only the
    operating-condition key using the paper's published/released rounding rule.

    Matching still uses only:
        chemistry + rounded T + rounded charge C + rounded discharge C

    Lifetime and inferred features are never used to choose a match.
    """
    rows = []

    for chem in PUBLIC_CHEMISTRIES:
        stem = PAPER_STEMS[chem]
        p0 = paper_dir / f"data_{stem}_efc0.npy"
        p50 = paper_dir / f"data_{stem}_efc50.npy"

        if not p0.exists() or not p50.exists():
            raise FileNotFoundError(
                f"Missing paper arrays for {chem}: {p0}, {p50}"
            )

        a0 = np.asarray(np.load(p0), dtype=float)
        a50 = np.asarray(np.load(p50), dtype=float)

        if a0.shape[0] != a50.shape[0]:
            raise RuntimeError(
                f"EFC0/EFC50 row-count mismatch for {chem}: "
                f"{a0.shape[0]} vs {a50.shape[0]}"
            )
        if a0.shape[1] < 75 or a50.shape[1] < 14:
            raise RuntimeError(
                f"Unexpected released array shape for {chem}: "
                f"EFC0={a0.shape}, EFC50={a50.shape}"
            )

        lifetime = a0[:, 74].astype(float)

        # Reconstruct the paper-style operating-condition coordinates directly
        # from the released raw-feature columns while preserving chemistry.
        T, C, D = paper_conditions_from_array(a0)

        x0 = a0[:, :14].astype(float)
        x50 = a50[:, :14].astype(float)
        x28 = np.c_[x50, np.abs(x50 - x0)]

        keep = (
            np.isfinite(lifetime)
            & (lifetime >= lifetime_min)
            & np.isfinite(T)
            & np.isfinite(C)
            & np.isfinite(D)
            & np.isfinite(x28).all(axis=1)
        )

        kept_idx = np.where(keep)[0]
        for raw_idx in kept_idx:
            row = {
                "chemistry": chem,
                "paper_raw_row": int(raw_idx),
                "T": float(T[raw_idx]),
                "C": float(C[raw_idx]),
                "D": float(D[raw_idx]),
                "lifetime": float(lifetime[raw_idx]),
            }
            for j in range(28):
                row[f"x{j}"] = float(x28[raw_idx, j])
            rows.append(row)

    paper = pd.DataFrame(rows)
    if len(paper) == 0:
        return paper

    # Stable group identifiers used only for reporting.
    paper = paper.sort_values(
        ["chemistry", "T", "C", "D", "paper_raw_row"]
    ).reset_index(drop=True)
    paper["paper_group_index"] = (
        paper.groupby(["chemistry", "T", "C", "D"], sort=True).ngroup()
    )
    paper["paper_row_within_group"] = (
        paper.groupby(["chemistry", "T", "C", "D"], sort=True).cumcount()
    )

    return paper

def load_our_rows(csv_path, lifetime_min=70.0):
    df = pd.read_csv(csv_path)
    required = {
        "cell_id", "chemistry", "curve_type", "temperature_C",
        "charge_c_rate", "discharge_c_rate", "cycle_life_efc",
        "cycle_life_censored",
    } | set(OUR_14_FEATURES)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{csv_path} missing columns: {missing}")

    d0 = df[df["curve_type"].astype(str).str.lower() == "efc0"].copy()
    d50 = df[df["curve_type"].astype(str).str.lower() == "efc50"].copy()
    d0 = d0.drop_duplicates("cell_id", keep="first").set_index("cell_id", drop=False)
    d50 = d50.drop_duplicates("cell_id", keep="first").set_index("cell_id", drop=False)
    common = d0.index.intersection(d50.index)
    d0 = d0.loc[common].copy()
    d50 = d50.loc[common].copy()

    same_chem = d0["chemistry"].astype(str).to_numpy() == d50["chemistry"].astype(str).to_numpy()
    d0 = d0.iloc[np.where(same_chem)[0]].copy()
    d50 = d50.iloc[np.where(same_chem)[0]].copy()

    x0 = d0[OUR_14_FEATURES].to_numpy(float)
    x50 = d50[OUR_14_FEATURES].to_numpy(float)
    x28 = np.c_[x50, np.abs(x50 - x0)]

    T, C, D = paper_round_conditions(
        d0["temperature_C"].to_numpy(float),
        d0["charge_c_rate"].to_numpy(float),
        d0["discharge_c_rate"].to_numpy(float),
    )

    out = pd.DataFrame({
        "cell_id": d0["cell_id"].astype(str).to_numpy(),
        "chemistry": d0["chemistry"].astype(str).to_numpy(),
        "T": T,
        "C": C,
        "D": D,
        "lifetime": d0["cycle_life_efc"].to_numpy(float),
        "censored": d0["cycle_life_censored"].fillna(True).astype(bool).to_numpy(),
    })
    for j in range(28):
        out[f"x{j}"] = x28[:, j]

    finite_x = np.isfinite(out[[f"x{i}" for i in range(28)]].to_numpy(float)).all(axis=1)
    keep = (
        out["chemistry"].isin(PUBLIC_CHEMISTRIES).to_numpy()
        & np.isfinite(out["lifetime"].to_numpy(float))
        & (out["lifetime"].to_numpy(float) >= lifetime_min)
        & (~out["censored"].to_numpy(bool))
        & finite_x
        & np.isfinite(out[["T", "C", "D"]].to_numpy(float)).all(axis=1)
    )
    return out.loc[keep].reset_index(drop=True)


def key_columns():
    return ["chemistry", "T", "C", "D"]


def group_counts(df, count_name):
    return (
        df.groupby(key_columns(), dropna=False)
        .size()
        .rename(count_name)
        .reset_index()
    )


def classify_match(pn, on):
    pn = int(pn) if pd.notna(pn) else 0
    on = int(on) if pd.notna(on) else 0
    if pn > 0 and on == 0:
        return "paper_only"
    if on > 0 and pn == 0:
        return "our_only"
    if pn == 1 and on == 1:
        return "unique_1to1"
    if pn == on and pn > 1:
        return "ambiguous_equal"
    if pn > 0 and on > 0:
        return "ambiguous_unequal"
    return "empty"


def build_match_audit(paper, ours, model_name):
    pc = group_counts(paper, "paper_n")
    oc = group_counts(ours, "our_n")
    m = pc.merge(oc, on=key_columns(), how="outer")
    m["paper_n"] = m["paper_n"].fillna(0).astype(int)
    m["our_n"] = m["our_n"].fillna(0).astype(int)
    m["match_type"] = [classify_match(a, b) for a, b in zip(m.paper_n, m.our_n)]
    m["max_pairable_cells"] = np.minimum(m["paper_n"], m["our_n"])
    m["model"] = model_name
    return m[["model"] + key_columns() + ["paper_n", "our_n", "max_pairable_cells", "match_type"]]


def paper_global_feature_stats(paper):
    X = paper[[f"x{i}" for i in range(28)]].to_numpy(float)
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd <= 1e-12)] = 1.0
    return mu, sd


def condition_level_comparison(paper, ours, audit, model_name, paper_mu, paper_sd):
    rows = []
    shared = audit[audit["match_type"].isin(["unique_1to1", "ambiguous_equal", "ambiguous_unequal"])]
    feat_cols = [f"x{i}" for i in range(28)]

    for _, r in shared.iterrows():
        mask_p = np.ones(len(paper), dtype=bool)
        mask_o = np.ones(len(ours), dtype=bool)
        for col in key_columns():
            mask_p &= paper[col].to_numpy() == r[col]
            mask_o &= ours[col].to_numpy() == r[col]
        pg = paper.loc[mask_p]
        og = ours.loc[mask_o]

        px = pg[feat_cols].to_numpy(float)
        ox = og[feat_cols].to_numpy(float)
        pcent = np.nanmean(px, axis=0)
        ocent = np.nanmean(ox, axis=0)
        centroid_z = (ocent - pcent) / paper_sd

        w1z = []
        for j in range(28):
            pcol = px[:, j]
            ocol = ox[:, j]
            pcol = pcol[np.isfinite(pcol)]
            ocol = ocol[np.isfinite(ocol)]
            if len(pcol) and len(ocol):
                w1z.append(wasserstein_distance(pcol, ocol) / paper_sd[j])
        w1z = np.asarray(w1z, dtype=float)

        pl = pg["lifetime"].to_numpy(float)
        ol = og["lifetime"].to_numpy(float)
        pmean = float(np.mean(pl))
        omean = float(np.mean(ol))

        rows.append({
            "model": model_name,
            **{c: r[c] for c in key_columns()},
            "match_type": r["match_type"],
            "paper_n": int(len(pg)),
            "our_n": int(len(og)),
            "paper_mean_lifetime": pmean,
            "our_mean_lifetime": omean,
            "mean_lifetime_difference": float(omean - pmean),
            "mean_lifetime_relative_difference": None if pmean == 0 else float((omean - pmean) / pmean),
            "paper_lifetime_std": float(np.std(pl, ddof=1)) if len(pl) > 1 else np.nan,
            "our_lifetime_std": float(np.std(ol, ddof=1)) if len(ol) > 1 else np.nan,
            "centroid_standardized_l2_28d": float(np.linalg.norm(centroid_z)),
            "median_abs_centroid_z_28d": float(np.median(np.abs(centroid_z))),
            "median_normalized_w1_28d": float(np.median(w1z)) if len(w1z) else np.nan,
            "mean_normalized_w1_28d": float(np.mean(w1z)) if len(w1z) else np.nan,
        })
    return pd.DataFrame(rows)


def unique_1to1_comparison(paper, ours, audit, model_name, paper_mu, paper_sd):
    rows = []
    unique = audit[audit["match_type"] == "unique_1to1"]
    feat_cols = [f"x{i}" for i in range(28)]

    for _, r in unique.iterrows():
        pm = np.ones(len(paper), dtype=bool)
        om = np.ones(len(ours), dtype=bool)
        for col in key_columns():
            pm &= paper[col].to_numpy() == r[col]
            om &= ours[col].to_numpy() == r[col]
        pg = paper.loc[pm].iloc[0]
        og = ours.loc[om].iloc[0]
        px = pg[feat_cols].to_numpy(float)
        ox = og[feat_cols].to_numpy(float)
        dz = (ox - px) / paper_sd
        pl = float(pg["lifetime"])
        ol = float(og["lifetime"])

        rows.append({
            "model": model_name,
            **{c: r[c] for c in key_columns()},
            "paper_group_index": int(pg["paper_group_index"]),
            "paper_row_within_group": int(pg["paper_row_within_group"]),
            "our_cell_id": str(og["cell_id"]),
            "paper_lifetime": pl,
            "our_lifetime": ol,
            "lifetime_abs_difference": abs(ol - pl),
            "lifetime_ape_vs_paper": None if pl == 0 else abs(ol - pl) / abs(pl),
            "feature_standardized_l2_28d": float(np.linalg.norm(dz)),
            "median_abs_feature_z_difference_28d": float(np.median(np.abs(dz))),
        })
    return pd.DataFrame(rows)


def permutation_pairing(paper, ours, audit, model_name, paper_sd, n_permutations, seed):
    equal = audit[audit["match_type"] == "ambiguous_equal"].copy()
    if len(equal) == 0:
        return pd.DataFrame(), pd.DataFrame()

    feat_cols = [f"x{i}" for i in range(28)]
    groups = []
    for _, r in equal.iterrows():
        pm = np.ones(len(paper), dtype=bool)
        om = np.ones(len(ours), dtype=bool)
        for col in key_columns():
            pm &= paper[col].to_numpy() == r[col]
            om &= ours[col].to_numpy() == r[col]
        pg = paper.loc[pm].reset_index(drop=True)
        og = ours.loc[om].reset_index(drop=True)
        if len(pg) != len(og) or len(pg) <= 1:
            continue
        groups.append((r, pg, og))

    rng = np.random.default_rng(seed)
    draw_rows = []

    for b in range(n_permutations):
        all_p_life = []
        all_o_life = []
        cell_l2 = []
        cell_median_abs_z = []

        for r, pg, og in groups:
            n = len(pg)
            perm = rng.permutation(n)
            px = pg[feat_cols].to_numpy(float)
            ox = og.iloc[perm][feat_cols].to_numpy(float)
            dz = (ox - px) / paper_sd.reshape(1, -1)
            cell_l2.extend(np.linalg.norm(dz, axis=1).tolist())
            cell_median_abs_z.extend(np.median(np.abs(dz), axis=1).tolist())
            all_p_life.extend(pg["lifetime"].to_numpy(float).tolist())
            all_o_life.extend(og.iloc[perm]["lifetime"].to_numpy(float).tolist())

        p_life = np.asarray(all_p_life, dtype=float)
        o_life = np.asarray(all_o_life, dtype=float)
        ape = np.abs(o_life - p_life) / np.abs(p_life)

        draw_rows.append({
            "model": model_name,
            "permutation": int(b),
            "n_equal_groups": int(len(groups)),
            "n_paired_cells": int(len(p_life)),
            "lifetime_pairing_mape": float(np.mean(ape)) if len(ape) else np.nan,
            "lifetime_pairing_mae": float(np.mean(np.abs(o_life - p_life))) if len(p_life) else np.nan,
            "lifetime_pairing_spearman": finite_corr(p_life, o_life, "spearman"),
            "lifetime_pairing_pearson": finite_corr(p_life, o_life, "pearson"),
            "median_cell_feature_standardized_l2_28d": float(np.median(cell_l2)) if cell_l2 else np.nan,
            "median_cell_median_abs_feature_z_28d": float(np.median(cell_median_abs_z)) if cell_median_abs_z else np.nan,
        })

    draws = pd.DataFrame(draw_rows)
    summary_rows = []
    for metric in [
        "lifetime_pairing_mape",
        "lifetime_pairing_mae",
        "lifetime_pairing_spearman",
        "lifetime_pairing_pearson",
        "median_cell_feature_standardized_l2_28d",
        "median_cell_median_abs_feature_z_28d",
    ]:
        vals = draws[metric].dropna().to_numpy(float)
        if len(vals) == 0:
            continue
        summary_rows.append({
            "model": model_name,
            "metric": metric,
            "n_permutations": int(len(vals)),
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "p05": float(np.quantile(vals, 0.05)),
            "p95": float(np.quantile(vals, 0.95)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        })
    return draws, pd.DataFrame(summary_rows)


def audit_summary(audit):
    out = {
        "n_condition_keys_total": int(len(audit)),
        "paper_cells_total_in_audit": int(audit["paper_n"].sum()),
        "our_cells_total_in_audit": int(audit["our_n"].sum()),
        "max_pairable_cells_across_shared_conditions": int(
            audit.loc[audit["paper_n"].gt(0) & audit["our_n"].gt(0), "max_pairable_cells"].sum()
        ),
        "match_type_counts": {},
    }
    for mt, g in audit.groupby("match_type"):
        out["match_type_counts"][mt] = {
            "conditions": int(len(g)),
            "paper_cells": int(g["paper_n"].sum()),
            "our_cells": int(g["our_n"].sum()),
            "max_pairable_cells": int(g["max_pairable_cells"].sum()),
        }
    return out


def environment_info():
    return {
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp", required=True)
    ap.add_argument("--nsf", required=True)
    ap.add_argument("--paper-dir", required=True)
    ap.add_argument("--out-dir", default="operating_condition_match")
    ap.add_argument("--lifetime-min", type=float, default=70.0)
    ap.add_argument("--n-permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_dir = Path(args.paper_dir).expanduser().resolve()

    paper = load_paper_rows(paper_dir, lifetime_min=args.lifetime_min)
    models = {
        "MLP3": load_our_rows(args.mlp, lifetime_min=args.lifetime_min),
        "NSF3": load_our_rows(args.nsf, lifetime_min=args.lifetime_min),
    }

    paper_mu, paper_sd = paper_global_feature_stats(paper)

    audit_frames = []
    condition_frames = []
    unique_frames = []
    draw_frames = []
    perm_summary_frames = []
    summary = {
        "environment": environment_info(),
        "settings": {
            "lifetime_min": args.lifetime_min,
            "n_permutations": args.n_permutations,
            "seed": args.seed,
            "matching_key": ["chemistry", "rounded_temperature", "rounded_charge_c", "rounded_discharge_c"],
            "matching_uses_lifetime": False,
            "matching_uses_inferred_features": False,
        },
        "paper": {
            "n_cells_after_lifetime_filter": int(len(paper)),
            "n_conditions_after_lifetime_filter": int(paper.groupby(key_columns()).ngroups),
            "cells_by_chemistry": {k: int(v) for k, v in paper.groupby("chemistry").size().items()},
        },
        "models": {},
        "interpretation": {
            "unique_1to1": "Only these conditions support an unambiguous row-level comparison from released identifiers alone.",
            "ambiguous_equal": "Same condition and multiplicity, but identity is unknown; permutation ranges quantify pairing uncertainty.",
            "ambiguous_unequal": "Condition-level comparison only; no one-to-one cell claim is made.",
            "paper_only_or_our_only": "No shared operating-condition comparison is possible.",
        },
    }

    for model_i, (model_name, ours) in enumerate(models.items()):
        audit = build_match_audit(paper, ours, model_name)
        condition = condition_level_comparison(paper, ours, audit, model_name, paper_mu, paper_sd)
        unique = unique_1to1_comparison(paper, ours, audit, model_name, paper_mu, paper_sd)
        draws, perm_summary = permutation_pairing(
            paper, ours, audit, model_name, paper_sd,
            n_permutations=args.n_permutations,
            seed=args.seed + model_i,
        )

        audit_frames.append(audit)
        condition_frames.append(condition)
        if len(unique):
            unique_frames.append(unique)
        if len(draws):
            draw_frames.append(draws)
        if len(perm_summary):
            perm_summary_frames.append(perm_summary)

        shared = audit[audit["paper_n"].gt(0) & audit["our_n"].gt(0)]
        summary["models"][model_name] = {
            "n_our_cells_after_filters": int(len(ours)),
            "n_our_conditions_after_filters": int(ours.groupby(key_columns()).ngroups),
            "our_cells_by_chemistry": {k: int(v) for k, v in ours.groupby("chemistry").size().items()},
            "match_audit": audit_summary(audit),
            "shared_conditions": int(len(shared)),
            "shared_paper_cells": int(shared["paper_n"].sum()),
            "shared_our_cells": int(shared["our_n"].sum()),
            "unique_1to1_conditions": int((audit["match_type"] == "unique_1to1").sum()),
            "ambiguous_equal_conditions": int((audit["match_type"] == "ambiguous_equal").sum()),
            "ambiguous_unequal_conditions": int((audit["match_type"] == "ambiguous_unequal").sum()),
            "condition_level_median_abs_lifetime_relative_difference": (
                None if len(condition) == 0 else float(np.nanmedian(np.abs(condition["mean_lifetime_relative_difference"].to_numpy(float))))
            ),
            "condition_level_median_feature_centroid_abs_z": (
                None if len(condition) == 0 else float(np.nanmedian(condition["median_abs_centroid_z_28d"].to_numpy(float)))
            ),
            "condition_level_median_normalized_w1": (
                None if len(condition) == 0 else float(np.nanmedian(condition["median_normalized_w1_28d"].to_numpy(float)))
            ),
        }

    pd.concat(audit_frames, ignore_index=True).to_csv(out_dir / "condition_match_audit.csv", index=False)
    pd.concat(condition_frames, ignore_index=True).to_csv(out_dir / "condition_level_comparison.csv", index=False)
    (pd.concat(unique_frames, ignore_index=True) if unique_frames else pd.DataFrame()).to_csv(
        out_dir / "unique_1to1_comparison.csv", index=False
    )
    (pd.concat(draw_frames, ignore_index=True) if draw_frames else pd.DataFrame()).to_csv(
        out_dir / "ambiguous_equal_permutation_draws.csv", index=False
    )
    (pd.concat(perm_summary_frames, ignore_index=True) if perm_summary_frames else pd.DataFrame()).to_csv(
        out_dir / "ambiguous_equal_permutation_summary.csv", index=False
    )
    (out_dir / "operating_condition_match_summary.json").write_text(json.dumps(summary, indent=2))

    print("=== Paper after lifetime filter ===")
    print("cells:", len(paper), "conditions:", paper.groupby(key_columns()).ngroups)
    print()

    for model_name, ms in summary["models"].items():
        a = ms["match_audit"]["match_type_counts"]
        print(f"=== {model_name} ===")
        print("our cells / conditions:", ms["n_our_cells_after_filters"], ms["n_our_conditions_after_filters"])
        print("shared conditions:", ms["shared_conditions"])
        print("unique 1:1 conditions:", ms["unique_1to1_conditions"])
        print("ambiguous equal conditions:", ms["ambiguous_equal_conditions"])
        print("ambiguous unequal conditions:", ms["ambiguous_unequal_conditions"])
        print("max pairable cells across shared conditions:", ms["match_audit"]["max_pairable_cells_across_shared_conditions"])
        print("median |condition mean lifetime relative difference|:", ms["condition_level_median_abs_lifetime_relative_difference"])
        print("median condition feature centroid |z|:", ms["condition_level_median_feature_centroid_abs_z"])
        print("median condition normalized W1:", ms["condition_level_median_normalized_w1"])
        print("match types:", {k: v["conditions"] for k, v in a.items()})
        print()

    print("Saved to:", out_dir)


if __name__ == "__main__":
    main()
