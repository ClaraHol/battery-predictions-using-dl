#!/usr/bin/env python3
"""
Compare two outputs from audit_cv_feature_zeroing.py.

Example:

    python3 compare_cv_feature_zeroing.py \
        --a newer_env_features.csv \
        --b repro_env_features.csv \
        --label-a newer \
        --label-b reproduction

Outputs:
    cv_feature_zeroing_comparison_clusters.csv
    cv_feature_zeroing_comparison_features.csv
    cv_feature_zeroing_comparison_summary.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


KEY = [
    "fold",
    "temperature",
    "charge_c",
    "discharge_c",
    "n_cells",
    "feature_idx",
]


def semicolon_set(s):
    if pd.isna(s) or str(s).strip() == "":
        return set()
    return {int(x) for x in str(s).split(";") if x != ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument(
        "--prefix",
        default="cv_feature_zeroing_comparison",
    )
    args = ap.parse_args()

    a = pd.read_csv(args.a)
    b = pd.read_csv(args.b)

    merged = a.merge(
        b,
        on=KEY,
        suffixes=("_a", "_b"),
        how="inner",
        validate="one_to_one",
    )

    if merged.empty:
        raise RuntimeError("No common fold/cluster/feature rows found.")

    merged["mi_delta_b_minus_a"] = (
        merged["mi_score_b"] - merged["mi_score_a"]
    )
    merged["abs_mi_delta"] = merged["mi_delta_b_minus_a"].abs()
    merged["rank_delta_b_minus_a"] = merged["rank_b"] - merged["rank_a"]
    merged["zeroing_changed"] = merged["zeroed_a"] != merged["zeroed_b"]

    feature_out = Path(f"{args.prefix}_features.csv")
    merged.to_csv(feature_out, index=False)

    cluster_key = [
        "fold",
        "temperature",
        "charge_c",
        "discharge_c",
        "n_cells",
    ]

    cluster_rows = []
    for key_vals, g in merged.groupby(cluster_key, sort=True):
        fold, temp, charge, discharge, n_cells = key_vals

        za = set(g.loc[g["zeroed_a"] == 1, "feature_idx"].astype(int))
        zb = set(g.loc[g["zeroed_b"] == 1, "feature_idx"].astype(int))
        ka = set(g.loc[g["zeroed_a"] == 0, "feature_idx"].astype(int))
        kb = set(g.loc[g["zeroed_b"] == 0, "feature_idx"].astype(int))

        kept_union = ka | kb
        kept_jaccard = (
            len(ka & kb) / len(kept_union) if kept_union else 1.0
        )

        rho = spearmanr(g["mi_score_a"], g["mi_score_b"]).statistic
        if np.isnan(rho):
            rho = 1.0 if np.allclose(g["mi_score_a"], g["mi_score_b"]) else np.nan

        cluster_rows.append(
            {
                "fold": int(fold),
                "temperature": float(temp),
                "charge_c": float(charge),
                "discharge_c": float(discharge),
                "n_cells": int(n_cells),
                "mi_score_spearman": float(rho),
                "mean_abs_mi_delta": float(g["abs_mi_delta"].mean()),
                "max_abs_mi_delta": float(g["abs_mi_delta"].max()),
                "n_zeroing_changes": int(g["zeroing_changed"].sum()),
                "zeroed_set_identical": bool(za == zb),
                "kept_set_jaccard": float(kept_jaccard),
                "zeroed_only_a": ";".join(map(str, sorted(za - zb))),
                "zeroed_only_b": ";".join(map(str, sorted(zb - za))),
                "kept_only_a": ";".join(map(str, sorted(ka - kb))),
                "kept_only_b": ";".join(map(str, sorted(kb - ka))),
            }
        )

    clusters = pd.DataFrame(cluster_rows)
    cluster_out = Path(f"{args.prefix}_clusters.csv")
    clusters.to_csv(cluster_out, index=False)

    per_feature = (
        merged.groupby("feature_idx")
        .agg(
            n=("feature_idx", "size"),
            zeroing_change_rate=("zeroing_changed", "mean"),
            mean_abs_mi_delta=("abs_mi_delta", "mean"),
            mean_rank_delta=("rank_delta_b_minus_a", "mean"),
            mean_abs_rank_delta=("rank_delta_b_minus_a", lambda x: np.mean(np.abs(x))),
        )
        .reset_index()
        .sort_values(
            ["zeroing_change_rate", "mean_abs_rank_delta"],
            ascending=[False, False],
        )
    )
    per_feature_out = Path(f"{args.prefix}_per_feature.csv")
    per_feature.to_csv(per_feature_out, index=False)

    summary = {
        "label_a": args.label_a,
        "label_b": args.label_b,
        "n_common_cluster_instances": int(len(clusters)),
        "n_common_feature_decisions": int(len(merged)),
        "cluster_zeroed_set_identical_fraction": float(
            clusters["zeroed_set_identical"].mean()
        ),
        "cluster_zeroed_set_changed_fraction": float(
            1.0 - clusters["zeroed_set_identical"].mean()
        ),
        "feature_zeroing_decision_change_fraction": float(
            merged["zeroing_changed"].mean()
        ),
        "mean_kept_set_jaccard": float(clusters["kept_set_jaccard"].mean()),
        "median_kept_set_jaccard": float(clusters["kept_set_jaccard"].median()),
        "mean_cluster_mi_score_spearman": float(
            clusters["mi_score_spearman"].mean()
        ),
        "median_cluster_mi_score_spearman": float(
            clusters["mi_score_spearman"].median()
        ),
        "mean_abs_mi_score_delta": float(merged["abs_mi_delta"].mean()),
        "max_abs_mi_score_delta": float(merged["abs_mi_delta"].max()),
        "top_features_by_zeroing_change_rate": per_feature.head(10).to_dict(
            orient="records"
        ),
    }

    summary_out = Path(f"{args.prefix}_summary.json")
    summary_out.write_text(json.dumps(summary, indent=2))

    print("=== CV feature-zeroing comparison ===")
    print(f"{args.label_a} vs {args.label_b}")
    print(f"Common cluster instances: {len(clusters)}")
    print(
        "Clusters with different zeroed-feature set: "
        f"{100*summary['cluster_zeroed_set_changed_fraction']:.2f}%"
    )
    print(
        "Individual feature zeroing decisions changed: "
        f"{100*summary['feature_zeroing_decision_change_fraction']:.2f}%"
    )
    print(
        "Mean kept-feature-set Jaccard: "
        f"{summary['mean_kept_set_jaccard']:.4f}"
    )
    print(
        "Median MI-score Spearman per cluster: "
        f"{summary['median_cluster_mi_score_spearman']:.4f}"
    )
    print()
    print("Saved:")
    print(f"  {cluster_out}")
    print(f"  {feature_out}")
    print(f"  {per_feature_out}")
    print(f"  {summary_out}")


if __name__ == "__main__":
    main()
