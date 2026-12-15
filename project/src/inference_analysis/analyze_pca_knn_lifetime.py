#!/usr/bin/env python3
"""Nearest-neighbour ambiguity analysis in the PCA early-voltage space.

Scientific question
-------------------
Do cells that are very close in the early-voltage PCA representation also have
very similar observed lifetimes?

The script consumes ``experimental_inference_pca14_all.csv`` produced by
``extract_features_pcav1.py``.  Each cell is represented without further
information loss as

    X = [PC(EFC0), PC(EFC50)]   # 28 dimensions

and Euclidean nearest neighbours are examined in that space.  A PCA-whitened
metric is also reported as a robustness check when the saved PCA model is
available.

The analysis is intentionally not just a kNN prediction benchmark.  It saves
neighbour-level distances and lifetime gaps, proximity-bin summaries,
chemistry-specific summaries, and permutation nulls.  This makes it possible
to test the stronger claim that sufficiently similar early voltage
observations imply similar degradation lifetime.

Neighbour scopes
----------------
``global``
    Any other cell.
``within_chemistry``
    Candidate neighbours must have the same chemistry.
``cross_chemistry``
    Candidate neighbours must have a different chemistry.
``same_chemistry_condition``
    Same chemistry and exactly the same reported temperature, charge C-rate,
    and discharge C-rate (after harmless numeric rounding).
``cross_chemistry_same_condition``
    Different chemistry but the same reported operating conditions.

Censored lifetimes are excluded because a lower bound is not an exact lifetime
for a pairwise ambiguity test.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_squared_error, r2_score


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_PCA = PROJECT_ROOT / "models/inference_results/pca_v1/experimental_inference_pca14_all.csv"
DEFAULT_PCA_MODEL = PROJECT_ROOT / "models/inference_results/pca_v1/encoded_observation_pca14.npz"
DEFAULT_OUTPUT = SCRIPT_DIR / "pca_knn_lifetime"

PCA_FEATURES = [f"pc{i:02d}_feature" for i in range(1, 15)]
CONDITION_FEATURES = ["temperature_C", "charge_c_rate", "discharge_c_rate"]

SCOPES = [
    "global",
    "within_chemistry",
    "cross_chemistry",
    "same_chemistry_condition",
    "cross_chemistry_same_condition",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pca", type=Path, default=DEFAULT_PCA)
    p.add_argument("--pca-model", type=Path, default=DEFAULT_PCA_MODEL)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--max-neighbors", type=int, default=10)
    p.add_argument("--k-values", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--permutations", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--distance-metrics",
        nargs="+",
        choices=["euclidean", "whitened"],
        default=["euclidean", "whitened"],
        help="Raw PCA Euclidean distance is primary; whitened PCA is a robustness check.",
    )
    return p.parse_args()


def bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    text = s.astype(str).str.strip().str.lower()
    return text.isin({"1", "true", "t", "yes", "y"})


def condition_key(df: pd.DataFrame) -> pd.Series:
    # Exact reported conditions modulo floating-point serialization noise.
    vals = []
    for c in CONDITION_FEATURES:
        x = pd.to_numeric(df[c], errors="coerce").round(8)
        vals.append(x.map(lambda v: "nan" if not np.isfinite(v) else f"{v:.8g}"))
    return vals[0] + "|" + vals[1] + "|" + vals[2]


def load_data(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PCA inference file not found: {path}")

    d = pd.read_csv(path)
    required = {
        "cell_id",
        "chemistry",
        "curve_type",
        "cycle_life_efc",
        "cycle_life_censored",
        *PCA_FEATURES,
        *CONDITION_FEATURES,
    }
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    d = d.copy()
    d["cell_id"] = d["cell_id"].astype(str)
    d["curve_type"] = d["curve_type"].astype(str).str.strip().str.lower()

    if d.duplicated(["cell_id", "curve_type"]).any():
        dup = d.loc[d.duplicated(["cell_id", "curve_type"], keep=False), ["cell_id", "curve_type"]]
        raise ValueError(
            "Duplicate cell_id/curve_type rows make the PCA state ambiguous. "
            f"Examples:\n{dup.head(10).to_string(index=False)}"
        )

    e0 = d[d["curve_type"].eq("efc0")].set_index("cell_id")
    e50 = d[d["curve_type"].eq("efc50")].set_index("cell_id")
    ids = e0.index.intersection(e50.index, sort=False)
    if len(ids) == 0:
        raise RuntimeError("No cells have both EFC0 and EFC50 PCA rows")

    e0 = e0.loc[ids]
    e50 = e50.loc[ids]

    pc0 = e0[PCA_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    pc50 = e50[PCA_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    X = np.column_stack([pc0, pc50])

    life = pd.to_numeric(e50["cycle_life_efc"], errors="coerce").to_numpy(float)
    censored = bool_series(e50["cycle_life_censored"]).to_numpy(bool)
    conditions = e50[CONDITION_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    meta_cols = ["chemistry", "cycle_life_efc", "cycle_life_censored", *CONDITION_FEATURES]
    for c in ["source_family", "source_chemistry", "direction", "soc_lower_pct", "soc_upper_pct"]:
        if c in e50.columns:
            meta_cols.append(c)
    meta = e50[meta_cols].copy()
    meta.insert(0, "cell_id", meta.index.astype(str))
    meta.reset_index(drop=True, inplace=True)
    meta["chemistry"] = meta["chemistry"].astype(str).str.strip().str.upper()
    meta["cycle_life_efc"] = pd.to_numeric(meta["cycle_life_efc"], errors="coerce")
    meta["cycle_life_censored"] = bool_series(meta["cycle_life_censored"])
    for c in CONDITION_FEATURES:
        meta[c] = pd.to_numeric(meta[c], errors="coerce")
    meta["condition_key"] = condition_key(meta)

    finite = (
        np.isfinite(X).all(axis=1)
        & np.isfinite(life)
        & (life > 0)
        & (~censored)
        & np.isfinite(conditions).all(axis=1)
    )
    meta = meta.loc[finite].reset_index(drop=True)
    X = X[finite]
    life = life[finite]
    conditions = conditions[finite]

    if len(meta) < 10:
        raise RuntimeError(f"Only {len(meta)} usable uncensored cells remain")

    return meta, X, life, conditions


def whiten_pca_states(X: np.ndarray, model_path: Path) -> tuple[np.ndarray, dict]:
    model_path = model_path.expanduser().resolve()
    provenance: dict[str, object] = {"requested_model": str(model_path)}

    if model_path.is_file():
        with np.load(model_path) as z:
            if "explained_variance" not in z:
                raise ValueError(f"{model_path} has no explained_variance array")
            ev = np.asarray(z["explained_variance"], dtype=float).reshape(-1)
        if len(ev) < 14 or not np.all(np.isfinite(ev[:14])) or np.any(ev[:14] <= 0):
            raise ValueError(f"Invalid explained_variance in {model_path}")
        scale14 = np.sqrt(ev[:14])
        provenance.update({"method": "saved_pca_explained_variance", "model_found": True})
    else:
        # Robust fallback if only the inference CSV was retained.  Pool EFC0 and
        # EFC50 scores so each PC is scaled by its observed score SD.
        pooled = np.vstack([X[:, :14], X[:, 14:]])
        scale14 = np.std(pooled, axis=0, ddof=1)
        scale14 = np.where(np.isfinite(scale14) & (scale14 > 0), scale14, 1.0)
        provenance.update({"method": "empirical_pooled_score_sd_fallback", "model_found": False})

    scale28 = np.concatenate([scale14, scale14])
    return X / scale28[None, :], provenance


def pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    # Stable dense Euclidean distances; n is only a few hundred cells.
    sq = np.sum(X * X, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.maximum(d2, 0.0, out=d2)
    D = np.sqrt(d2)
    np.fill_diagonal(D, np.inf)
    return D


def candidate_mask(meta: pd.DataFrame, i: int, scope: str) -> np.ndarray:
    chem = meta["chemistry"].to_numpy(str)
    cond = meta["condition_key"].to_numpy(str)
    m = np.ones(len(meta), dtype=bool)
    m[i] = False

    if scope == "global":
        return m
    if scope == "within_chemistry":
        return m & (chem == chem[i])
    if scope == "cross_chemistry":
        return m & (chem != chem[i])
    if scope == "same_chemistry_condition":
        return m & (chem == chem[i]) & (cond == cond[i])
    if scope == "cross_chemistry_same_condition":
        return m & (chem != chem[i]) & (cond == cond[i])
    raise KeyError(scope)


def symmetric_relative_difference(a: float, b: float) -> float:
    # Scale-free and bounded in [0, 2].
    return abs(a - b) / ((a + b) / 2.0)


def make_pair_rows(
    meta: pd.DataFrame,
    life: np.ndarray,
    conditions: np.ndarray,
    D: np.ndarray,
    metric: str,
    scope: str,
    max_neighbors: int,
) -> list[dict]:
    rows: list[dict] = []
    ids = meta["cell_id"].to_numpy(str)
    chem = meta["chemistry"].to_numpy(str)
    condkey = meta["condition_key"].to_numpy(str)

    for i in range(len(meta)):
        mask = candidate_mask(meta, i, scope)
        cand = np.flatnonzero(mask)
        if cand.size == 0:
            continue
        order = cand[np.argsort(D[i, cand], kind="stable")]
        order = order[: min(max_neighbors, len(order))]
        for rank, j in enumerate(order, start=1):
            li, lj = float(life[i]), float(life[j])
            lo, hi = sorted((li, lj))
            rows.append(
                {
                    "distance_metric": metric,
                    "scope": scope,
                    "cell_id": ids[i],
                    "neighbor_id": ids[j],
                    "neighbor_rank": rank,
                    "pca_distance": float(D[i, j]),
                    "chemistry": chem[i],
                    "neighbor_chemistry": chem[j],
                    "same_chemistry": bool(chem[i] == chem[j]),
                    "condition_key": condkey[i],
                    "neighbor_condition_key": condkey[j],
                    "same_condition": bool(condkey[i] == condkey[j]),
                    "cycle_life_efc": li,
                    "neighbor_life_efc": lj,
                    "life_ratio": hi / lo,
                    "abs_log10_life_ratio": abs(math.log10(li) - math.log10(lj)),
                    "abs_life_difference_efc": abs(li - lj),
                    "symmetric_relative_life_difference": symmetric_relative_difference(li, lj),
                    "temperature_C": float(conditions[i, 0]),
                    "neighbor_temperature_C": float(conditions[j, 0]),
                    "abs_temperature_difference_C": abs(float(conditions[i, 0] - conditions[j, 0])),
                    "charge_c_rate": float(conditions[i, 1]),
                    "neighbor_charge_c_rate": float(conditions[j, 1]),
                    "abs_charge_c_rate_difference": abs(float(conditions[i, 1] - conditions[j, 1])),
                    "discharge_c_rate": float(conditions[i, 2]),
                    "neighbor_discharge_c_rate": float(conditions[j, 2]),
                    "abs_discharge_c_rate_difference": abs(float(conditions[i, 2] - conditions[j, 2])),
                    "query_index": i,
                    "neighbor_index": int(j),
                }
            )
    return rows


def unique_pairs(directional: pd.DataFrame) -> pd.DataFrame:
    if directional.empty:
        return directional.copy()
    d = directional.copy()
    a = d["cell_id"].astype(str)
    b = d["neighbor_id"].astype(str)
    d["pair_id"] = np.where(a <= b, a + "||" + b, b + "||" + a)
    # Distance and lifetime discrepancy are symmetric.  Keep the appearance with
    # the best neighbour rank when a pair is selected in both directions.
    d = d.sort_values(["distance_metric", "scope", "pair_id", "neighbor_rank", "pca_distance"])
    return d.drop_duplicates(["distance_metric", "scope", "pair_id"], keep="first").reset_index(drop=True)


def summarize_pair_group(g: pd.DataFrame) -> dict:
    if g.empty:
        return {"n_pairs": 0}
    rel = g["symmetric_relative_life_difference"].to_numpy(float)
    ratio = g["life_ratio"].to_numpy(float)
    return {
        "n_pairs": int(len(g)),
        "distance_min": float(g["pca_distance"].min()),
        "distance_median": float(g["pca_distance"].median()),
        "distance_p90": float(g["pca_distance"].quantile(0.9)),
        "median_life_ratio": float(np.median(ratio)),
        "p90_life_ratio": float(np.quantile(ratio, 0.9)),
        "median_symmetric_relative_life_difference": float(np.median(rel)),
        "p90_symmetric_relative_life_difference": float(np.quantile(rel, 0.9)),
        "fraction_within_10pct": float(np.mean(rel <= 0.10)),
        "fraction_within_20pct": float(np.mean(rel <= 0.20)),
        "fraction_within_30pct": float(np.mean(rel <= 0.30)),
        "fraction_ratio_ge_1p5": float(np.mean(ratio >= 1.5)),
        "fraction_ratio_ge_2": float(np.mean(ratio >= 2.0)),
    }


def proximity_summaries(pairs: pd.DataFrame) -> pd.DataFrame:
    # Use each cell's single nearest neighbour.  Thresholds refer to the closest
    # fraction of rank-1 pairs by PCA distance.
    rank1 = pairs[pairs["neighbor_rank"].eq(1)].copy()
    rows: list[dict] = []
    for (metric, scope), g in rank1.groupby(["distance_metric", "scope"], sort=False):
        g = g.sort_values("pca_distance").reset_index(drop=True)
        n = len(g)
        for frac in [0.05, 0.10, 0.25, 0.50, 1.00]:
            take = max(1, int(math.ceil(frac * n)))
            q = g.iloc[:take]
            row = {
                "distance_metric": metric,
                "scope": scope,
                "closest_fraction": frac,
                "distance_threshold": float(q["pca_distance"].max()),
            }
            row.update(summarize_pair_group(q))
            rows.append(row)
    return pd.DataFrame(rows)


def distance_bins(pairs: pd.DataFrame) -> pd.DataFrame:
    # Rank-1 directional pairs, equal-count distance bins.  Directional rows are
    # appropriate here because the question is "what does my nearest neighbour
    # tell me about my lifetime?" and each query cell should count once.
    rank1 = pairs[pairs["neighbor_rank"].eq(1)].copy()
    rows: list[dict] = []
    for (metric, scope), g in rank1.groupby(["distance_metric", "scope"], sort=False):
        if len(g) < 5:
            continue
        try:
            bins = pd.qcut(g["pca_distance"], q=min(5, len(g)), duplicates="drop")
        except ValueError:
            continue
        for interval, q in g.groupby(bins, observed=True):
            row = {
                "distance_metric": metric,
                "scope": scope,
                "distance_bin": str(interval),
            }
            row.update(summarize_pair_group(q))
            rows.append(row)
    return pd.DataFrame(rows)


def correlations(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    unique = unique_pairs(pairs)
    for (metric, scope), g in unique.groupby(["distance_metric", "scope"], sort=False):
        if len(g) < 3:
            continue
        r, p = stats.spearmanr(g["pca_distance"], g["abs_log10_life_ratio"], nan_policy="omit")
        rows.append(
            {
                "distance_metric": metric,
                "scope": scope,
                "n_unique_local_pairs": len(g),
                "spearman_distance_vs_abs_log10_life_gap": float(r),
                "spearman_pvalue": float(p),
            }
        )
    return pd.DataFrame(rows)


def chemistry_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    rank1 = pairs[pairs["neighbor_rank"].eq(1)].copy()
    rows = []
    # Chemistry-specific interpretation is most meaningful for within-chemistry
    # and same-condition scopes; still save all scopes for completeness.
    for (metric, scope, chem), g in rank1.groupby(["distance_metric", "scope", "chemistry"], sort=False):
        row = {"distance_metric": metric, "scope": scope, "chemistry": chem}
        row.update(summarize_pair_group(g))
        rows.append(row)
    return pd.DataFrame(rows)


def knn_predictions(
    meta: pd.DataFrame,
    life: np.ndarray,
    pair_rows: pd.DataFrame,
    k_values: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_rows: list[dict] = []
    ids = meta["cell_id"].astype(str).to_numpy()
    id_to_life = dict(zip(ids, life))

    for (metric, scope, cell_id), g in pair_rows.groupby(
        ["distance_metric", "scope", "cell_id"], sort=False
    ):
        g = g.sort_values("neighbor_rank")
        true = float(id_to_life[cell_id])
        chem = str(g.iloc[0]["chemistry"])
        for k in k_values:
            q = g[g["neighbor_rank"] <= k]
            if len(q) < k:
                continue
            # Mean in log-lifetime space = geometric mean; lifetime error is
            # naturally multiplicative and this avoids long-life domination.
            pred = float(10 ** np.mean(np.log10(q["neighbor_life_efc"].to_numpy(float))))
            pred_rows.append(
                {
                    "distance_metric": metric,
                    "scope": scope,
                    "k": int(k),
                    "cell_id": cell_id,
                    "chemistry": chem,
                    "cycle_life_efc": true,
                    "prediction_efc": pred,
                    "absolute_percentage_error": abs(pred - true) / true,
                }
            )

    pred = pd.DataFrame(pred_rows)
    summary_rows = []
    if not pred.empty:
        for (metric, scope, k), g in pred.groupby(["distance_metric", "scope", "k"], sort=False):
            y = g["cycle_life_efc"].to_numpy(float)
            yp = g["prediction_efc"].to_numpy(float)
            ly, lyp = np.log10(y), np.log10(yp)
            spear = stats.spearmanr(y, yp, nan_policy="omit").statistic if len(g) >= 3 else np.nan
            summary_rows.append(
                {
                    "distance_metric": metric,
                    "scope": scope,
                    "k": int(k),
                    "n_predictions": len(g),
                    "mape": float(np.mean(np.abs(yp - y) / y)),
                    "median_ape": float(np.median(np.abs(yp - y) / y)),
                    "log10_rmse": float(np.sqrt(mean_squared_error(ly, lyp))),
                    "log10_r2": float(r2_score(ly, lyp)) if len(g) >= 2 else np.nan,
                    "spearman": float(spear),
                }
            )
    return pred, pd.DataFrame(summary_rows)


def permutation_null(
    meta: pd.DataFrame,
    life: np.ndarray,
    pairs: pd.DataFrame,
    n_perm: int,
    seed: int,
) -> pd.DataFrame:
    rank1 = pairs[pairs["neighbor_rank"].eq(1)].copy()
    if rank1.empty or n_perm <= 0:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    loglife = np.log10(life)
    rows = []

    for (metric, scope), g in rank1.groupby(["distance_metric", "scope"], sort=False):
        qi = g["query_index"].to_numpy(int)
        nj = g["neighbor_index"].to_numpy(int)
        observed_gap = np.abs(loglife[qi] - loglife[nj])
        observed_median = float(np.median(observed_gap))
        observed_within20 = float(np.mean(g["symmetric_relative_life_difference"].to_numpy(float) <= 0.20))

        # Preserve known coarse structure in the null.  For PCA-only/global
        # analyses, shuffle lifetime within chemistry, so significance cannot
        # be obtained merely because PCA separates chemistry.  For the
        # same-condition analyses, also preserve the operating-condition group.
        condition_preserving_scope = scope in {"same_chemistry_condition", "cross_chemistry_same_condition"}
        if condition_preserving_scope:
            group_key = meta["chemistry"].astype(str) + "||" + meta["condition_key"].astype(str)
        else:
            group_key = meta["chemistry"].astype(str)
        groups = [idx.to_numpy(int) for _, idx in pd.Series(np.arange(len(meta))).groupby(group_key).groups.items()]

        null_medians = np.empty(n_perm, dtype=float)
        null_within20 = np.empty(n_perm, dtype=float)
        for b in range(n_perm):
            perm = loglife.copy()
            for idx in groups:
                if len(idx) > 1:
                    perm[idx] = rng.permutation(perm[idx])
            gap = np.abs(perm[qi] - perm[nj])
            null_medians[b] = np.median(gap)
            # Convert log gap to symmetric relative difference.  For ratio r,
            # symmetric relative difference = 2(r-1)/(r+1).
            ratio = 10 ** gap
            rel = 2.0 * (ratio - 1.0) / (ratio + 1.0)
            null_within20[b] = np.mean(rel <= 0.20)

        rows.append(
            {
                "distance_metric": metric,
                "scope": scope,
                "n_rank1_pairs": len(g),
                "n_permutations": n_perm,
                "observed_median_abs_log10_life_gap": observed_median,
                "null_median_abs_log10_life_gap_mean": float(np.mean(null_medians)),
                "null_median_abs_log10_life_gap_p05": float(np.quantile(null_medians, 0.05)),
                "null_median_abs_log10_life_gap_p95": float(np.quantile(null_medians, 0.95)),
                "pvalue_gap_smaller_than_null": float((1 + np.sum(null_medians <= observed_median)) / (n_perm + 1)),
                "observed_fraction_within_20pct": observed_within20,
                "null_fraction_within_20pct_mean": float(np.mean(null_within20)),
                "null_fraction_within_20pct_p05": float(np.quantile(null_within20, 0.05)),
                "null_fraction_within_20pct_p95": float(np.quantile(null_within20, 0.95)),
                "pvalue_within20_greater_than_null": float((1 + np.sum(null_within20 >= observed_within20)) / (n_perm + 1)),
                "permutation_structure_preserved": "chemistry+condition" if condition_preserving_scope else "chemistry",
            }
        )
    return pd.DataFrame(rows)


def ambiguity_cases(pairs: pd.DataFrame) -> pd.DataFrame:
    # De-duplicate symmetric pairs and flag cells that are locally close yet
    # have substantially different lifetimes.  The 25% criterion is relative
    # to the local-neighbour distance distribution within each scope/metric.
    u = unique_pairs(pairs)
    rows = []
    for (metric, scope), g in u.groupby(["distance_metric", "scope"], sort=False):
        if g.empty:
            continue
        threshold = float(g["pca_distance"].quantile(0.25))
        q = g[(g["pca_distance"] <= threshold) & (g["life_ratio"] >= 1.5)].copy()
        if q.empty:
            continue
        q["local_distance_q25_threshold"] = threshold
        q["ambiguity_level"] = np.where(q["life_ratio"] >= 2.0, "ratio>=2", "ratio>=1.5")
        rows.append(q)
    if not rows:
        return pd.DataFrame(columns=list(u.columns) + ["local_distance_q25_threshold", "ambiguity_level"])
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["scope", "distance_metric", "pca_distance", "life_ratio"], ascending=[True, True, True, False])


def make_simple_plots(out: Path, pairs: pd.DataFrame) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    q = pairs[
        (pairs["distance_metric"] == "euclidean")
        & (pairs["scope"] == "within_chemistry")
        & (pairs["neighbor_rank"] == 1)
    ].copy()
    if not q.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        for chem, g in q.groupby("chemistry"):
            ax.scatter(g["pca_distance"], g["life_ratio"], s=18, alpha=0.7, label=str(chem))
        ax.axhline(1.2, linewidth=1, linestyle="--")
        ax.axhline(1.5, linewidth=1, linestyle="--")
        ax.set_xlabel("Nearest-neighbour distance in 28-D PCA state space")
        ax.set_ylabel("Lifetime ratio (larger / smaller)")
        ax.set_yscale("log")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(out / "within_chemistry_distance_vs_lifetime_ratio.png", dpi=220)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(q["cycle_life_efc"], q["neighbor_life_efc"], s=18, alpha=0.7)
        lo = min(q["cycle_life_efc"].min(), q["neighbor_life_efc"].min())
        hi = max(q["cycle_life_efc"].max(), q["neighbor_life_efc"].max())
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        ax.set_xlabel("Cell lifetime [EFC]")
        ax.set_ylabel("Nearest-neighbour lifetime [EFC]")
        fig.tight_layout()
        fig.savefig(out / "within_chemistry_nearest_neighbor_lifetime.png", dpi=220)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    meta, X, life, conditions = load_data(args.pca)
    meta.to_csv(out / "analysis_cells.csv", index=False)

    metric_spaces: dict[str, np.ndarray] = {}
    if "euclidean" in args.distance_metrics:
        metric_spaces["euclidean"] = X

    whitening_info = None
    if "whitened" in args.distance_metrics:
        Xw, whitening_info = whiten_pca_states(X, args.pca_model)
        metric_spaces["whitened"] = Xw

    all_rows: list[dict] = []
    for metric, Xm in metric_spaces.items():
        D = pairwise_euclidean(Xm)
        for scope in SCOPES:
            print(f"Building neighbours: metric={metric:9s} scope={scope}", flush=True)
            all_rows.extend(
                make_pair_rows(
                    meta=meta,
                    life=life,
                    conditions=conditions,
                    D=D,
                    metric=metric,
                    scope=scope,
                    max_neighbors=args.max_neighbors,
                )
            )

    pairs = pd.DataFrame(all_rows)
    if pairs.empty:
        raise RuntimeError("No nearest-neighbour pairs were produced")
    pairs.to_csv(out / "neighbor_pairs.csv", index=False)

    u = unique_pairs(pairs)
    u.to_csv(out / "unique_local_pairs.csv", index=False)

    prox = proximity_summaries(pairs)
    prox.to_csv(out / "proximity_summary.csv", index=False)

    bins = distance_bins(pairs)
    bins.to_csv(out / "distance_bin_summary.csv", index=False)

    corr = correlations(pairs)
    corr.to_csv(out / "distance_lifetime_correlations.csv", index=False)

    chem = chemistry_summary(pairs)
    chem.to_csv(out / "chemistry_nearest_neighbor_summary.csv", index=False)

    pred, pred_summary = knn_predictions(meta, life, pairs, sorted(set(args.k_values)))
    pred.to_csv(out / "knn_predictions.csv", index=False)
    pred_summary.to_csv(out / "knn_prediction_summary.csv", index=False)

    perm = permutation_null(meta, life, pairs, args.permutations, args.seed)
    perm.to_csv(out / "permutation_summary.csv", index=False)

    amb = ambiguity_cases(pairs)
    amb.to_csv(out / "local_ambiguity_cases.csv", index=False)

    make_simple_plots(out, pairs)

    counts = (
        meta.groupby(["chemistry", "condition_key"], dropna=False)
        .size()
        .rename("n_cells")
        .reset_index()
        .sort_values(["chemistry", "n_cells"], ascending=[True, False])
    )
    counts.to_csv(out / "chemistry_condition_group_counts.csv", index=False)

    summary = {
        "purpose": "test whether local proximity in early-voltage PCA space implies similar lifetime",
        "pca_file": str(args.pca.expanduser().resolve()),
        "pca_model": str(args.pca_model.expanduser().resolve()),
        "n_uncensored_cells": int(len(meta)),
        "n_chemistries": int(meta["chemistry"].nunique()),
        "cells_by_chemistry": {str(k): int(v) for k, v in meta.groupby("chemistry").size().items()},
        "representation": "[PC1..PC14 at EFC0, PC1..PC14 at EFC50]",
        "representation_dimension": int(X.shape[1]),
        "distance_metrics": list(metric_spaces),
        "whitening": whitening_info,
        "scopes": SCOPES,
        "max_neighbors": int(args.max_neighbors),
        "k_values": sorted(set(int(k) for k in args.k_values)),
        "permutations": int(args.permutations),
        "lifetime_target": "cycle_life_efc",
        "censored_lifetimes_excluded": True,
        "same_condition_definition": "same reported temperature_C, charge_c_rate, discharge_c_rate after 8-decimal numeric rounding",
        "primary_interpretation": (
            "Inspect proximity_summary.csv and local_ambiguity_cases.csv. If the closest PCA neighbours "
            "still have large lifetime ratios, early voltage observations do not cleanly determine lifetime."
        ),
    }
    with (out / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")

    print("\nUsable cells by chemistry:")
    print(meta.groupby("chemistry").size().to_string())
    print("\nRank-1 proximity summary (raw Euclidean PCA distance):")
    show = prox[
        (prox["distance_metric"] == "euclidean")
        & (prox["closest_fraction"].isin([0.10, 0.25, 1.00]))
    ]
    cols = [
        "scope",
        "closest_fraction",
        "n_pairs",
        "distance_threshold",
        "median_life_ratio",
        "p90_life_ratio",
        "fraction_within_20pct",
        "fraction_ratio_ge_1p5",
    ]
    if not show.empty:
        print(show[cols].to_string(index=False))
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
