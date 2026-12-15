#!/usr/bin/env python3
"""
Compare our latest MLP/NSF Interpreter outputs with the released paper features.

This script deliberately avoids pretending that the experimental cells map
one-to-one: the current inference CSVs and the released paper arrays have
substantially different counts for several chemistries. Instead it runs two
comparability tests that remain meaningful without brittle cell matching.

TEST A: INTERPRETER FEATURE-SPACE PARITY
    Compare the released paper's 14 physical features with our 14 corresponding
    features, separately for each chemistry and EFC0/EFC50.

    Outputs include:
      - standardized mean difference
      - standard-deviation ratio
      - Wasserstein-1 distance normalized by the paper std
      - chemistry-centroid rank correlation for each feature
      - EFC0->EFC50 mean-shift agreement

TEST B: PAPER-STYLE DOWNSTREAM TRAINING FIT ON OUR FEATURES
    Build the paper's 28D representation:
        [14 EFC50 features,
         abs(14 EFC50 features - 14 EFC0 features)]

    Then reproduce the paper's base-predictor / meta-predictor structure on
    OUR public experimental cells and OUR lifetime labels:
      - transductive z-score using all available public+pouch features
      - source-specific operating-condition clusters
      - lifetime >= 70 filter
      - uncensored labels only by default
      - retain clusters with >=7 cells (paper rule)
      - SelectKBest(mutual_info_regression), then zero all but n_cells-1
        highest-MI features, exactly following the released implementation
      - ElasticNet(alpha=0.8, l1_ratio=0.8)
      - RBF SVR meta-model with C=1.4, epsilon=0.2

    Because our current public-label coverage may leave fewer than two clusters
    with >=7 observed cells, the script ALSO runs a clearly labelled relaxed
    >=4-cell diagnostic. The relaxed result is NOT paper-comparable; it only
    tells us whether the architecture behaves sensibly on our representation.

The script also writes a cell-count / lifetime-nearest-neighbour audit to show
why exact released-cell matching is not assumed.

Example:
    python3 compare_inference_to_paper.py \
        --mlp experimental_inference_mlp3_all.csv \
        --nsf experimental_inference_nsf3_all.csv \
        --paper-dir data/raw_feature

Defaults auto-detect the uploaded files in /mnt/data and common reproduction
folders.
"""

import argparse
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr, pearsonr, wasserstein_distance
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


PUBLIC_CHEMISTRIES = ["25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6"]
POUCH_CHEMISTRIES = ["PA", "PBC", "PD"]

# Exact order corresponding to the released arrays' first 14 SBI means.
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

SHORT_FEATURE_NAMES = [
    "D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
    "eps_s_n", "eps_s_p", "theta_h_n", "theta_l_n",
    "theta_h_p", "theta_l_p", "theta_off",
]

# Exact reproduction-environment reference values already established for the
# released paper code/data. These are not recomputed here.
PAPER_REFERENCE = {
    "direct_base_train_cell_mape": 0.6215883616987854,
    "direct_base_train_cell_spearman": 0.8929590302146473,
    "full_oracle_train_cell_mape": 1.3769047365743943,
    "full_oracle_train_cell_spearman": 0.7063991538419776,
    "full_oracle_train_condition_mape": 0.157043535188849,
    "retained_train_clusters": 8,
    "retained_train_cells": 87,
    "pouch_cell_mape": 0.09128645286871812,
    "pouch_group_mape": 0.06351251018336462,
}

ALPHA_F_SBI = 0.8
L1_RATIO = 0.8
C_F_OPE = 1.4
EPSILON_F_OPE = 0.2


def finite_corr(x, y, method="spearman"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    if method == "pearson":
        v = pearsonr(x, y).statistic
    else:
        v = spearmanr(x, y).statistic
    return None if np.isnan(v) else float(v)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true != 0)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if len(y_true) == 0:
        return {"n": 0, "mape": None, "mdape": None, "mae": None,
                "rmse": None, "spearman": None, "pearson": None}
    ape = np.abs(y_true - y_pred) / np.abs(y_true)
    return {
        "n": int(len(y_true)),
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "spearman": finite_corr(y_true, y_pred, "spearman"),
        "pearson": finite_corr(y_true, y_pred, "pearson"),
    }


def find_existing(explicit, candidates, description):
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"{description} not found: {p}")
        return p
    for candidate in candidates:
        p = Path(candidate).expanduser()
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(
        f"Could not auto-detect {description}. Tried:\n  "
        + "\n  ".join(str(x) for x in candidates)
    )


def find_paper_dir(explicit):
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Paper data directory not found: {p}")
        return p

    candidates = [
        Path("data/raw_feature"),
        Path("project/src/reproduction/data/raw_feature"),
        Path("src/reproduction/data/raw_feature"),
        Path("/mnt/data"),
    ]
    required = "data_hg2_efc0.npy"
    for p in candidates:
        if (p / required).exists():
            return p.resolve()
    raise FileNotFoundError(
        "Could not auto-detect paper raw-feature directory. "
        "Pass --paper-dir explicitly."
    )


def load_our_csv(path):
    df = pd.read_csv(path)
    required = {
        "cell_id", "chemistry", "curve_type", "temperature_C",
        "charge_c_rate", "discharge_c_rate", "cycle_life_efc",
        "cycle_life_censored",
    } | set(OUR_14_FEATURES)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df


def load_paper_arrays(paper_dir):
    out = {}
    for chem in PUBLIC_CHEMISTRIES:
        stem = chem.lower()
        p0 = paper_dir / f"data_{stem}_efc0.npy"
        p50 = paper_dir / f"data_{stem}_efc50.npy"
        if not p0.exists() or not p50.exists():
            raise FileNotFoundError(f"Missing paper arrays for {chem}: {p0}, {p50}")
        a0 = np.load(p0)
        a50 = np.load(p50)
        if a0.shape[0] != a50.shape[0]:
            raise ValueError(f"EFC0/EFC50 row mismatch for {chem}: {a0.shape}, {a50.shape}")
        if a0.shape[1] < 75 or a50.shape[1] < 14:
            raise ValueError(f"Unexpected released array shape for {chem}: {a0.shape}, {a50.shape}")
        out[chem] = {"efc0": a0, "efc50": a50}
    return out


def feature_distribution_comparison(model_name, our_df, paper_arrays):
    rows = []
    centroid_rows = []

    for chem in PUBLIC_CHEMISTRIES:
        for age in ["efc0", "efc50"]:
            paper = paper_arrays[chem][age][:, :14].astype(float)
            ours = our_df[
                (our_df["chemistry"] == chem) & (our_df["curve_type"] == age)
            ][OUR_14_FEATURES].to_numpy(dtype=float)

            for j, fname in enumerate(SHORT_FEATURE_NAMES):
                p = paper[:, j]
                o = ours[:, j]
                p = p[np.isfinite(p)]
                o = o[np.isfinite(o)]
                if len(p) == 0 or len(o) == 0:
                    continue

                p_mean = float(np.mean(p))
                p_std = float(np.std(p, ddof=1)) if len(p) > 1 else float("nan")
                o_mean = float(np.mean(o))
                o_std = float(np.std(o, ddof=1)) if len(o) > 1 else float("nan")
                denom = p_std if np.isfinite(p_std) and p_std > 1e-12 else 1.0

                rows.append({
                    "model": model_name,
                    "chemistry": chem,
                    "age": age,
                    "feature_index": j,
                    "feature": fname,
                    "paper_n": int(len(p)),
                    "our_n": int(len(o)),
                    "paper_mean": p_mean,
                    "our_mean": o_mean,
                    "paper_std": p_std,
                    "our_std": o_std,
                    "standardized_mean_difference": float((o_mean - p_mean) / denom),
                    "std_ratio_our_over_paper": (
                        None if not np.isfinite(p_std) or p_std <= 1e-12
                        else float(o_std / p_std)
                    ),
                    "wasserstein1": float(wasserstein_distance(p, o)),
                    "wasserstein1_over_paper_std": float(wasserstein_distance(p, o) / denom),
                    "paper_median": float(np.median(p)),
                    "our_median": float(np.median(o)),
                })

                centroid_rows.append({
                    "model": model_name,
                    "chemistry": chem,
                    "age": age,
                    "feature": fname,
                    "paper_mean": p_mean,
                    "our_mean": o_mean,
                })

    detail = pd.DataFrame(rows)
    centroids = pd.DataFrame(centroid_rows)

    corr_rows = []
    for (age, feat), g in centroids.groupby(["age", "feature"]):
        corr_rows.append({
            "model": model_name,
            "age": age,
            "feature": feat,
            "n_chemistries": int(len(g)),
            "centroid_spearman": finite_corr(g["paper_mean"], g["our_mean"], "spearman"),
            "centroid_pearson": finite_corr(g["paper_mean"], g["our_mean"], "pearson"),
        })
    centroid_corr = pd.DataFrame(corr_rows)

    shift_rows = []
    for chem in PUBLIC_CHEMISTRIES:
        paper0 = paper_arrays[chem]["efc0"][:, :14].astype(float)
        paper50 = paper_arrays[chem]["efc50"][:, :14].astype(float)
        our0 = our_df[(our_df.chemistry == chem) & (our_df.curve_type == "efc0")]
        our50 = our_df[(our_df.chemistry == chem) & (our_df.curve_type == "efc50")]
        if len(our0) == 0 or len(our50) == 0:
            continue
        o0 = our0[OUR_14_FEATURES].to_numpy(float)
        o50 = our50[OUR_14_FEATURES].to_numpy(float)
        for j, feat in enumerate(SHORT_FEATURE_NAMES):
            pshift = float(np.nanmean(paper50[:, j]) - np.nanmean(paper0[:, j]))
            oshift = float(np.nanmean(o50[:, j]) - np.nanmean(o0[:, j]))
            pooled = np.r_[paper0[:, j], paper50[:, j]]
            pstd = float(np.nanstd(pooled, ddof=1))
            denom = pstd if np.isfinite(pstd) and pstd > 1e-12 else 1.0
            shift_rows.append({
                "model": model_name,
                "chemistry": chem,
                "feature": feat,
                "paper_mean_shift_efc50_minus_efc0": pshift,
                "our_mean_shift_efc50_minus_efc0": oshift,
                "shift_error_over_paper_pooled_std": float((oshift - pshift) / denom),
                "shift_sign_agreement": bool(
                    (pshift == 0 and oshift == 0) or (pshift * oshift > 0)
                ),
            })
    shifts = pd.DataFrame(shift_rows)

    abs_z = np.abs(detail["standardized_mean_difference"].to_numpy(float))
    norm_w = detail["wasserstein1_over_paper_std"].to_numpy(float)
    centroid_s = centroid_corr["centroid_spearman"].dropna().to_numpy(float)
    shift_err = np.abs(shifts["shift_error_over_paper_pooled_std"].to_numpy(float))

    summary = {
        "n_distribution_comparisons": int(len(detail)),
        "median_abs_standardized_mean_difference": float(np.median(abs_z)),
        "mean_abs_standardized_mean_difference": float(np.mean(abs_z)),
        "median_normalized_wasserstein1": float(np.median(norm_w)),
        "mean_normalized_wasserstein1": float(np.mean(norm_w)),
        "median_feature_centroid_spearman_across_chemistries": (
            None if len(centroid_s) == 0 else float(np.median(centroid_s))
        ),
        "mean_feature_centroid_spearman_across_chemistries": (
            None if len(centroid_s) == 0 else float(np.mean(centroid_s))
        ),
        "ageing_shift_sign_agreement_fraction": float(shifts["shift_sign_agreement"].mean()),
        "median_abs_ageing_shift_error_over_paper_std": float(np.median(shift_err)),
    }

    return detail, centroid_corr, shifts, summary


def build_our_28d(df):
    d0 = df[df["curve_type"] == "efc0"].copy().set_index("cell_id", drop=False)
    d50 = df[df["curve_type"] == "efc50"].copy().set_index("cell_id", drop=False)
    common = d0.index.intersection(d50.index)
    d0 = d0.loc[common].copy()
    d50 = d50.loc[common].copy()

    # Keep only pairs that agree on chemistry.
    same_chem = d0["chemistry"].astype(str).to_numpy() == d50["chemistry"].astype(str).to_numpy()
    d0 = d0.iloc[np.where(same_chem)[0]].copy()
    d50 = d50.iloc[np.where(same_chem)[0]].copy()

    x0 = d0[OUR_14_FEATURES].to_numpy(float)
    x50 = d50[OUR_14_FEATURES].to_numpy(float)
    x28 = np.c_[x50, np.abs(x50 - x0)]

    meta_cols = [
        "cell_id", "chemistry", "temperature_C", "charge_c_rate",
        "discharge_c_rate", "cycle_life_efc", "cycle_life_censored",
    ]
    out = d0[meta_cols].reset_index(drop=True).copy()

    for j in range(28):
        out[f"x{j}"] = x28[:, j]

    # Paper-like coordinate rounding.
    t = 5.0 * np.round((out["temperature_C"].to_numpy(float) + 1e-9) / 5.0)
    t[np.isclose(t, -5)] = 5
    t[np.isclose(t, 13.75)] = 15
    t[np.isclose(t, 32.5)] = 35
    out["T"] = t
    out["C"] = np.round(out["charge_c_rate"].to_numpy(float) * 2.0) / 2.0
    out["D"] = np.round(out["discharge_c_rate"].to_numpy(float) * 2.0) / 2.0

    return out


def transductive_standardize_our_28d(all_cells):
    feats = [f"x{i}" for i in range(28)]
    x = all_cells[feats].to_numpy(float)
    finite_rows = np.isfinite(x).all(axis=1)
    work = all_cells.loc[finite_rows].copy()
    x = work[feats].to_numpy(float)

    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0, ddof=1)
    std[~np.isfinite(std) | (std <= 1e-12)] = 1.0
    work.loc[:, feats] = (x - mean) / std
    return work


def select_zero_features_native(X, y):
    k_value = 10 if X.shape[1] > 10 else 5 if X.shape[1] > 6 else 3 if X.shape[1] > 3 else 1
    selector = SelectKBest(score_func=mutual_info_regression, k=k_value)
    selector.fit(X, y)
    order = np.argsort(-selector.scores_)
    zeroed = order[X.shape[0] - 1:]
    return zeroed


def oracle_style_fit(model_name, all_28d, min_group_size, label):
    feats = [f"x{i}" for i in range(28)]
    work = transductive_standardize_our_28d(all_28d)
    public = work[work["chemistry"].isin(PUBLIC_CHEMISTRIES)].copy()

    # Paper deletes public training cells with life <70. We additionally drop
    # censored labels because our latest CSV explicitly marks them as lower
    # bounds rather than observed cycle life.
    censored = public["cycle_life_censored"].fillna(True).astype(bool)
    public = public[
        np.isfinite(public["cycle_life_efc"].to_numpy(float))
        & (public["cycle_life_efc"].to_numpy(float) >= 70.0)
        & (~censored.to_numpy())
    ].copy()

    groups = []
    for key, g in public.groupby(["chemistry", "T", "C", "D"], sort=True):
        if len(g) >= min_group_size:
            groups.append((key, g.copy()))

    group_rows = []
    parameters = []
    direct_true = []
    direct_pred = []

    for key, g in groups:
        X = g[feats].to_numpy(float)
        y = g["cycle_life_efc"].to_numpy(float)
        zeroed = select_zero_features_native(X, y)
        Xz = X.copy()
        Xz[:, zeroed] = 0.0

        base = linear_model.ElasticNet(
            alpha=ALPHA_F_SBI,
            l1_ratio=L1_RATIO,
            random_state=0,
        )
        base.fit(Xz, y)
        pred = np.abs(base.predict(Xz))
        parameter = np.insert(base.coef_, 0, base.intercept_)
        parameters.append(parameter)
        direct_true.extend(y.tolist())
        direct_pred.extend(pred.tolist())

        dm = metrics(y, pred)
        group_rows.append({
            "model": model_name,
            "rule": label,
            "chemistry": key[0],
            "temperature": float(key[1]),
            "charge_c": float(key[2]),
            "discharge_c": float(key[3]),
            "n_cells": int(len(g)),
            "n_zeroed_features": int(len(zeroed)),
            "direct_base_mape": dm["mape"],
            "direct_base_spearman": dm["spearman"],
            "true_mean_lifetime": float(np.mean(y)),
            "pred_mean_lifetime": float(np.mean(pred)),
        })

    direct_metrics = metrics(direct_true, direct_pred)

    result = {
        "rule": label,
        "min_group_size": int(min_group_size),
        "n_eligible_observed_public_cells_before_group_filter": int(len(public)),
        "n_retained_groups": int(len(groups)),
        "n_retained_cells": int(sum(len(g) for _, g in groups)),
        "direct_base_resubstitution": direct_metrics,
        "full_meta_resubstitution": None,
        "note": None,
    }

    if len(groups) < 2:
        result["note"] = (
            "Fewer than two retained groups: the SVR meta-predictor cannot be "
            "meaningfully fitted. This is a coverage limitation, not a model score."
        )
        return result, pd.DataFrame(group_rows)

    coords = np.asarray([[k[1], k[2], k[3]] for k, _ in groups], dtype=float)
    parameters = np.asarray(parameters, dtype=float)

    sx = StandardScaler()
    sy = StandardScaler()
    Xmeta = sx.fit_transform(coords)
    ymeta = sy.fit_transform(parameters)

    meta = MultiOutputRegressor(
        SVR(kernel="rbf", C=C_F_OPE, epsilon=EPSILON_F_OPE)
    )
    meta.fit(Xmeta, ymeta)
    meta_params = sy.inverse_transform(meta.predict(Xmeta))

    full_true = []
    full_pred = []
    for (key, g), p in zip(groups, meta_params):
        X = g[feats].to_numpy(float)
        y = g["cycle_life_efc"].to_numpy(float)
        pred = np.abs(p[0] + X @ p[1:])
        full_true.extend(y.tolist())
        full_pred.extend(pred.tolist())

    result["full_meta_resubstitution"] = metrics(full_true, full_pred)
    return result, pd.DataFrame(group_rows)


def matching_audit(model_name, our_df, paper_arrays):
    rows = []
    ours0 = our_df[our_df["curve_type"] == "efc0"].copy()
    for chem in PUBLIC_CHEMISTRIES:
        paper_life = paper_arrays[chem]["efc0"][:, 74].astype(float)
        our_life = ours0[ours0["chemistry"] == chem]["cycle_life_efc"].to_numpy(float)
        our_life = our_life[np.isfinite(our_life)]
        if len(our_life) == 0:
            nearest = np.array([], dtype=float)
        else:
            nearest = np.asarray([
                np.min(np.abs(paper_life - x)) for x in our_life
            ])
        rows.append({
            "model": model_name,
            "chemistry": chem,
            "paper_n_cells": int(len(paper_life)),
            "our_n_cells": int(len(our_life)),
            "nearest_paper_lifetime_absdiff_median": (
                None if len(nearest) == 0 else float(np.median(nearest))
            ),
            "our_cells_with_nearest_paper_lifetime_within_1": int(np.sum(nearest <= 1.0)),
            "our_cells_with_nearest_paper_lifetime_within_5": int(np.sum(nearest <= 5.0)),
            "our_cells_with_nearest_paper_lifetime_within_20": int(np.sum(nearest <= 20.0)),
        })
    return pd.DataFrame(rows)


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlp", default=None, help="Path to experimental_inference_mlp3_all.csv")
    parser.add_argument("--nsf", default=None, help="Path to experimental_inference_nsf3_all.csv")
    parser.add_argument("--paper-dir", default=None, help="Directory containing released data_*_efc0/50.npy arrays")
    parser.add_argument("--out-dir", default=".", help="Output directory")
    parser.add_argument("--relaxed-min-group-size", type=int, default=4)
    args = parser.parse_args()

    mlp_path = find_existing(
        args.mlp,
        ["experimental_inference_mlp3_all.csv", "/mnt/data/experimental_inference_mlp3_all.csv"],
        "MLP inference CSV",
    )
    nsf_path = find_existing(
        args.nsf,
        ["experimental_inference_nsf3_all.csv", "/mnt/data/experimental_inference_nsf3_all.csv"],
        "NSF inference CSV",
    )
    paper_dir = find_paper_dir(args.paper_dir)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("MLP inference:", mlp_path)
    print("NSF inference:", nsf_path)
    print("Paper data dir:", paper_dir)
    print("Output dir:", out_dir)
    print()

    paper = load_paper_arrays(paper_dir)
    models = {
        "MLP3": load_our_csv(mlp_path),
        "NSF3": load_our_csv(nsf_path),
    }

    dist_frames = []
    centroid_frames = []
    shift_frames = []
    matching_frames = []
    oracle_group_frames = []
    summary = {
        "environment": environment_info(),
        "paths": {
            "mlp": str(mlp_path),
            "nsf": str(nsf_path),
            "paper_dir": str(paper_dir),
        },
        "paper_reference": PAPER_REFERENCE,
        "models": {},
        "important_limitations": [
            "The current inference CSVs do not map one-to-one to the released paper arrays; exact cell-level feature substitution is therefore not assumed.",
            "The paper-style downstream test uses our own reconstructed lifetime labels. It tests functional compatibility of the representation with the Oracle architecture, not equality of the experimental target dataset.",
            "Censored lifetimes are excluded from the paper-style downstream fit because they are lower bounds, not observed cycle-life labels.",
            "The relaxed >=4-cell diagnostic is not directly comparable to the paper's >=7-cell rule.",
        ],
    }

    for model_name, df in models.items():
        print(f"=== {model_name} ===")
        print("rows:", len(df), "unique cells:", df["cell_id"].nunique())

        detail, centroids, shifts, feature_summary = feature_distribution_comparison(
            model_name, df, paper
        )
        dist_frames.append(detail)
        centroid_frames.append(centroids)
        shift_frames.append(shifts)
        matching_frames.append(matching_audit(model_name, df, paper))

        all28 = build_our_28d(df)
        exact_result, exact_groups = oracle_style_fit(
            model_name, all28, 7, "paper_rule_ge7"
        )
        relaxed_result, relaxed_groups = oracle_style_fit(
            model_name, all28, args.relaxed_min_group_size,
            f"relaxed_ge{args.relaxed_min_group_size}"
        )
        oracle_group_frames.extend([exact_groups, relaxed_groups])

        summary["models"][model_name] = {
            "n_csv_rows": int(len(df)),
            "n_unique_cells": int(df["cell_id"].nunique()),
            "public_cell_counts_by_chemistry": {
                c: int(df[(df.chemistry == c) & (df.curve_type == "efc0")]["cell_id"].nunique())
                for c in PUBLIC_CHEMISTRIES
            },
            "feature_space_parity": feature_summary,
            "paper_style_downstream": exact_result,
            "relaxed_downstream_diagnostic": relaxed_result,
        }

        print("feature-space median |mean delta| / paper std:",
              f"{feature_summary['median_abs_standardized_mean_difference']:.3f}")
        print("feature-space median normalized W1:",
              f"{feature_summary['median_normalized_wasserstein1']:.3f}")
        print("ageing shift sign agreement:",
              f"{100*feature_summary['ageing_shift_sign_agreement_fraction']:.1f}%")
        print("paper-rule retained groups/cells:",
              exact_result["n_retained_groups"], exact_result["n_retained_cells"])
        print("paper-rule direct base MAPE:",
              exact_result["direct_base_resubstitution"]["mape"])
        print("paper-rule full meta MAPE:",
              None if exact_result["full_meta_resubstitution"] is None
              else exact_result["full_meta_resubstitution"]["mape"])
        print("relaxed retained groups/cells:",
              relaxed_result["n_retained_groups"], relaxed_result["n_retained_cells"])
        print()

    dist_df = pd.concat(dist_frames, ignore_index=True)
    centroid_df = pd.concat(centroid_frames, ignore_index=True)
    shift_df = pd.concat(shift_frames, ignore_index=True)
    matching_df = pd.concat(matching_frames, ignore_index=True)
    oracle_groups_df = pd.concat(
        [x for x in oracle_group_frames if len(x) > 0], ignore_index=True
    ) if any(len(x) > 0 for x in oracle_group_frames) else pd.DataFrame()

    dist_df.to_csv(out_dir / "interpreter_feature_distribution_comparison.csv", index=False)
    centroid_df.to_csv(out_dir / "interpreter_feature_centroid_correlations.csv", index=False)
    shift_df.to_csv(out_dir / "interpreter_ageing_shift_comparison.csv", index=False)
    matching_df.to_csv(out_dir / "interpreter_cell_matching_audit.csv", index=False)
    oracle_groups_df.to_csv(out_dir / "interpreter_oracle_style_groups.csv", index=False)

    with open(out_dir / "interpreter_comparability_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=== Paper reference ===")
    print("Direct base train cell MAPE:", PAPER_REFERENCE["direct_base_train_cell_mape"])
    print("Full Oracle train cell MAPE:", PAPER_REFERENCE["full_oracle_train_cell_mape"])
    print("Retained train groups/cells:",
          PAPER_REFERENCE["retained_train_clusters"], PAPER_REFERENCE["retained_train_cells"])
    print()
    print("Saved:")
    for name in [
        "interpreter_comparability_summary.json",
        "interpreter_feature_distribution_comparison.csv",
        "interpreter_feature_centroid_correlations.csv",
        "interpreter_ageing_shift_comparison.csv",
        "interpreter_cell_matching_audit.csv",
        "interpreter_oracle_style_groups.csv",
    ]:
        print(" ", out_dir / name)


if __name__ == "__main__":
    main()
