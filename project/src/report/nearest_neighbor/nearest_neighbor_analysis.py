"""Test whether neighbours in inferred feature space have similar measured lifetimes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import rankdata

from neighbor_data import BENCHMARK, CONDITIONS, FILES, LIFE, OUTPUT, REPRESENTATIONS, load_data
from neighbor_svr import relevance, weights

KEY = ["representation", "features", "scope", "distance"]
SCOPES = ["within_chemistry", "same_protocol", "loco"]


def ranks_and_gaps(distance, life, ref, max_rank):
    """Average over all possible orders within each exact distance tie."""
    order = np.argsort(distance, kind="stable")
    dist, values = distance[order], ref[order]
    gaps = np.column_stack((np.abs(np.log10(values) - np.log10(life)), abs(values - life)))
    starts, counts = np.unique(dist, return_index=True, return_counts=True)[1:]
    mean_gap = np.add.reduceat(gaps, starts, axis=0) / counts[:, None]
    ranked = np.repeat(mean_gap, counts, axis=0)[:max_rank]
    lo = np.repeat(starts + 1, counts)
    hi = np.repeat(starts + counts, counts)
    return order, lo, hi, gaps, ranked


def correlation(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def measure(key, cell, chemistry, life, ids, ref, distance, max_rank):
    order, lo, hi, gaps, ranked = ranks_and_gaps(distance, life, ref, max_rank)
    d = distance[order]
    baseline = gaps.mean(axis=0)
    info = dict(zip(KEY, key), cell_id=cell, chemistry=chemistry)
    row = dict(**info, candidates=len(d), n_tied_first=hi[0], nearest_distance=d[0],
               nn_log=ranked[0, 0], nn_efc=ranked[0, 1],
               random_log=baseline[0], random_efc=baseline[1])
    for j, unit in enumerate(("log", "efc")):
        row["pearson_" + unit] = correlation(d, gaps[:, j])
        row["spearman_" + unit] = correlation(rankdata(d), rankdata(gaps[:, j]))
    pairs = pd.DataFrame(dict(**info, neighbor_id=ids[order], feature_distance=d,
                              rank_min=lo, rank_max=hi, gap_log=gaps[:, 0], gap_efc=gaps[:, 1]))
    curve = pd.DataFrame(dict(**info, rank=np.arange(1, len(ranked)+1),
                              gap_log=ranked[:, 0], gap_efc=ranked[:, 1],
                              random_log=baseline[0], random_efc=baseline[1]))
    return row, pairs, curve


def fold(name, mode, frame, meta, train, test, loco, args):
    x, y = frame.to_numpy(float), meta[LIFE].to_numpy(float)
    chem, ids = meta.chemistry.to_numpy(), meta.index.to_numpy()
    protocol = meta[CONDITIONS].to_numpy(float)
    group = chem[train] if loco else None
    imp, params = relevance(x[train], y[train], group, args.repeats, args.seed)
    w = weights(imp)
    fold_name = chem[test[0]] if loco else ids[test[0]]
    weight_table = pd.DataFrame(dict(representation=name, features=mode,
                                 split="loco" if loco else "within_chemistry",
                                 held_out=fold_name, n_train=len(train), column=frame.columns,
                                 importance_pp=imp, weight=w, **params))
    # Already scaled once across all eligible cells by the prediction benchmark.
    rows, pairs, curves = [], [], []
    for i in test:
        for scope in (["loco"] if loco else SCOPES[:2]):
            idx = train
            if scope == "same_protocol":
                idx = train[(protocol[train] == protocol[i]).all(axis=1)]
            if not len(idx):
                continue
            squared = (x[idx] - x[i]) ** 2
            for metric, coeff in [("uniform", np.full(x.shape[1], 1/x.shape[1])), ("svr", w)]:
                if not np.isfinite(coeff).all():
                    continue
                distance = np.sqrt(squared @ coeff)
                row, table, rank = measure((name, mode, scope, metric), ids[i], chem[i],
                                         y[i], ids[idx], y[idx], distance, args.max_rank)
                rows.append(row)
                pairs.append(table)
                curves.append(rank)
    return rows, pd.concat(pairs), pd.concat(curves), weight_table


def splits(meta):
    chem = meta.chemistry.to_numpy()
    for c in np.unique(chem):
        members = np.flatnonzero(chem == c)
        yield np.flatnonzero(chem != c), members, True
        if len(members) > 1:
            for i in members:
                yield members[members != i], np.array([i]), False


def spaces(meta, features):
    cond = meta[CONDITIONS]
    yield "conditions", "conditions", cond
    for name, x in features.items():
        yield name, "features", x
        yield name, "combined", pd.concat([x, cond], axis=1)


def summarize(df, by):
    s = df.groupby(by).agg(
        n_queries=("cell_id", "size"), n_correlations=("spearman_log", "count"),
        mean_spearman_log=("spearman_log", "mean"), mean_pearson_log=("pearson_log", "mean"),
        mean_spearman_efc=("spearman_efc", "mean"), mean_pearson_efc=("pearson_efc", "mean"),
        mean_nn_log=("nn_log", "mean"), median_nn_log=("nn_log", "median"),
        mean_random_log=("random_log", "mean"), nn_mae_efc=("nn_efc", "mean"),
        median_nn_efc=("nn_efc", "median"), random_mae_efc=("random_efc", "mean"),
        tied_first_share=("n_tied_first", lambda x: (x > 1).mean()))
    s["nn_to_random_log"] = s.mean_nn_log / s.mean_random_log.replace(0, np.nan)
    return s.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, default=BENCHMARK, help="Prepared benchmark.npz with its .json")
    source.add_argument("--input-dir", type=Path, help="Alternative input directory with all five CSVs")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--metadata", type=Path, help="Legacy metadata_combined.csv, prefiltered to observed lifetimes if censor flags absent")
    parser.add_argument("--voltage-pca", type=Path, help="Override voltage embedding CSV in --input-dir mode")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-rank", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_rank, args.repeats, args.workers) < 1:
        parser.error("Ranks, permutation repeats and workers must be positive")
    if (args.metadata or args.voltage_pca) and not args.input_dir:
        parser.error("--metadata and --voltage-pca overrides require --input-dir")
    meta, features, files = load_data(args)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    saved = meta.rename(columns={k: k+"_z" for k in CONDITIONS})
    saved.to_csv(out / "cells.csv")
    pd.concat({k: features[k] for k in FILES}, names=["representation", "cell_id"]).to_csv(out / "features.csv")
    (out / "settings.json").write_text(json.dumps({**vars(args), "files": files, "scaling": "all eligible cells, ddof=0"},
                                                 indent=2, default=str))
    tasks = (delayed(fold)(name, mode, frame, meta, t, v, loco, args)
             for name, mode, frame in spaces(meta, features) for t, v, loco in splits(meta))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        output = Parallel(n_jobs=args.workers, verbose=5)(tasks)
    rows, pairs, curves, tables = zip(*output)
    query = pd.DataFrame([r for batch in rows for r in batch])
    query.to_csv(out / "queries.csv", index=False)
    pd.concat(tables).to_csv(out / "svr_weights.csv", index=False)
    pd.concat(pairs).to_csv(out / "pairs.csv.gz", index=False, compression={"method":"gzip", "compresslevel":1})
    all_curves = pd.concat(curves)
    # Compare both distances and all five representations on identical queries.
    # Conditions alone are shared across representations.
    five = query[query.representation.isin(REPRESENTATIONS)]
    common_keys = ["features", "scope", "cell_id"]
    matched = five[five.groupby(common_keys).cell_id.transform("size") == 2 * len(REPRESENTATIONS)]
    summarize(matched, KEY).to_csv(out / "matched_summary.csv", index=False)
    subset = all_curves.merge(matched[KEY + ["cell_id"]], on=KEY + ["cell_id"], validate="many_to_one")
    subset.groupby(KEY + ["rank"]).agg(
        n=("cell_id", "size"), gap_log=("gap_log", "mean"), random_log=("random_log", "mean"),
        gap_efc=("gap_efc", "mean"), random_efc=("random_efc", "mean")
    ).reset_index().to_csv(out / "matched_rank_curves.csv", index=False)
    by_rank = all_curves.groupby(KEY + ["rank"]).agg(
        n=("cell_id", "size"), gap_log=("gap_log", "mean"), random_log=("random_log", "mean"),
        gap_efc=("gap_efc", "mean"), random_efc=("random_efc", "mean")).reset_index()
    by_rank.to_csv(out / "rank_curves.csv", index=False)
    summarize(query, KEY).to_csv(out / "summary.csv", index=False)
    summarize(query, KEY + ["chemistry"]).to_csv(out / "by_chemistry.csv", index=False)
    # Pooled descriptive PCA only. These weights never enter the neighbour rankings.
    pooled = []
    for name in FILES:
        x = features[name]
        imp, _ = relevance(x.to_numpy(), meta[LIFE].to_numpy(), None, args.repeats, args.seed, pooled=True)
        pooled.append(pd.DataFrame(dict(representation=name, column=x.columns,
                                        importance_pp=imp, weight=weights(imp))))
    pd.concat(pooled).to_csv(out / "pca_weights.csv", index=False)
    print(f"Saved results for {len(meta)} cells to {out}")


if __name__ == "__main__":
    main()
