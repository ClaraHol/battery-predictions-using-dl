"""Outer Case 1 preparation. Collapse the repeated temperature and source
blocks in case1_data_preparation.py while preserving their two different orders.
"""
import numpy as np
import pandas as pd

# In the released final fit, cells at a fixed temperature are ordered by source.
OUTER_ORDER = ("VTC5A", "VTC6", "SNL", "MJ1", "25R", "POUCH")
# Random five-fold tuning shuffles this different initial concatenation.
INNER_ORDER = ("25R", "SNL", "MJ1", "VTC5A", "VTC6", "POUCH")
TEMPS = (5, 15, 20, 25, 30, 35, 40, 45, 50)
OVERLAP = {30: 35, 40: 45}


def prepare_features(raw, pop, *, paper):
    x = raw.copy()
    x[:, 56] = 5 * np.round((x[:, 56] + 1e-9) / 5)
    tum = np.flatnonzero(pop == "VTC5A")
    for first, target in [(58, 58), (66, 72)]:
        if paper:
            # Released TUM arrays have four SOC bands. Zeros mark unused bands.
            bands = x[tum, first:first+8:2]
            valid = np.any(np.isfinite(bands) & (bands != 0), axis=1)
            rate = np.full(len(tum), np.nan)
            if valid.any():
                used = bands[valid]
                rate[valid] = np.nanmean(np.where(used != 0, used, np.nan), axis=1)
        else:
            # CSV rates are already scalars. A reported 0 C must reach the
            # rounding step, not be discarded as an unused SOC band.
            rate = x[tum, target]
        rounded = .5 * np.round((rate + 1e-9) / .5)
        x[tum, target] = np.where(rounded == 0, .5, rounded)
    return x


def clusters(x, ids, source, training):
    # Temperature adjustments occur after the inner CV input has been defined.
    temp = x[:, 56].copy()
    for before, after in [(-5, 5), (13.75, 15), (32.5, 35)]:
        temp[temp == before] = after
    for t in TEMPS:
        bins = [t, OVERLAP[t]] if training and t in OVERLAP else [t]
        rows = ids[np.isin(temp[ids], bins)]
        rates = x[rows][:, [58, 72]]
        if training and source != "VTC5A":
            bad = (np.abs(rates) < .001).any(axis=1) | (np.abs(rates[:, 1]) > 10)
            rows, rates = rows[~bad], rates[~bad]
        rounded = np.round(rates * 2) / 2
        for pair in np.unique(rounded, axis=0):
            members = rows[(rounded == pair).all(axis=1)]
            if len(members):
                yield (t, *pair), source, members


def prepare_fold(cells, holdout):
    meta = cells.meta
    pop = meta.population.to_numpy()
    idx = np.arange(len(pop))
    train, test = idx[pop != holdout], idx[pop == holdout]
    if not len(test) or not len(train):
        raise ValueError(f"Empty split for {holdout}")
    # Select the outer training populations BEFORE combining M1A and HG2.
    source = np.where(np.isin(pop, ["M1A", "HG2"]), "SNL", pop)
    by_source = {s: train[source[train] == s] for s in OUTER_ORDER}
    # The paper stacks SNL source A (M1A) before source B (HG2).
    by_source["SNL"] = np.concatenate([train[pop[train] == s] for s in ("M1A", "HG2")])
    inner = np.concatenate([by_source[s] for s in INNER_ORDER])
    if not np.array_equal(np.sort(inner), train):
        raise ValueError("Unexpected source or missing training cells")
    y = np.full(len(pop), np.nan)
    y[train] = meta.lifetime.to_numpy()[train]
    inner_labels = np.column_stack((y[inner], np.ones(len(inner))))
    # oracle_data.paper_cells records the original array row. The CSV
    # adapter has no source_row and supplies exactly one rate per direction.
    paper = "source_row" in meta.columns
    stages = []
    for stage, raw in zip(("EFC0", "EFC50"), cells.stages):
        x = prepare_features(raw, pop, paper=paper)
        bad = ~np.isfinite(x[:, [56, 58, 72]]).all(axis=1) | ~np.isfinite(x[:, :14]).all(axis=1)
        if bad.any():
            rows = np.flatnonzero(bad)
            details = [(meta.iloc[i].cell_id, x[i, [56, 58, 72]].tolist(),
                        np.flatnonzero(~np.isfinite(x[i, :14])).tolist()) for i in rows[:10]]
            raise ValueError(f"{stage}: {len(rows)} invalid cells "
                             f"(ID, temperature/charge/discharge, bad feature indices): {details}")
        if stages and not np.allclose(cond, x[:, [56, 58, 72]], rtol=1e-8, atol=1e-8):
            raise ValueError("Operating conditions differ between stages")
        cond = x[:, [56, 58, 72]]
        if not stages:
            # One set of membership indices for both stages, even for equal scores.
            fit = [g for s in OUTER_ORDER for g in clusters(x, by_source[s], s, True)]
            fit.sort(key=lambda g: g[0][0])
            predict = list(clusters(x, test, holdout, False))
            covered = np.concatenate([r for _, _, r in predict]) if predict else np.array([], int)
            if not len(covered) or len(np.unique(covered)) != len(covered):
                raise ValueError(f"Empty or repeated test rows for {holdout}")
            if not any(len(r) >= 7 for _, _, r in fit):
                raise ValueError("No training cluster contains seven cells")
        # Column 28 contains the label in the training matrix. For test cells
        # it stays NaN. Only model predictions are joined to actual lifetimes.
        stages.append((
            [np.array(c) for c, _, _ in fit],
            [np.column_stack((x[r, :28], y[r], np.ones(len(r)))) for _, _, r in fit],
            [np.array(c) for c, _, _ in predict],
            [np.column_stack((x[r, :28], y[r], np.zeros(len(r)), r, np.ones(len(r))))
             for _, _, r in predict],
            x[inner].copy(), inner_labels.copy(),
        ))
    groups = pd.DataFrame([
        dict(source=s, temperature=t, charge=c, discharge=d, rows=len(r), retained=len(r) >= 7)
        for (t, c, d), s, r in fit])
    counts = np.zeros(len(pop), dtype=int)
    for _, _, rows in fit:
        if len(rows) >= 7:
            counts[rows] += 1
    audit = meta[["cell_id", "chemistry", "population"]].copy()
    audit["role"] = np.where(pop == holdout, "test", "train")
    audit.loc[np.setdiff1d(test, covered), "role"] = "outside_test_grid"
    audit["retained_training_memberships"] = counts
    if not paper:
        tum = pop == "VTC5A"
        for col, label in [(58, "charge"), (72, "discharge")]:
            original = cells.stages[0][:, col]
            zero = tum & (original == 0)
            audit[f"vtc5a_{label}_zero_to_0p5"] = zero
            if zero.any():
                ids = ", ".join(meta.loc[zero, "cell_id"].astype(str))
                print(f"VTC5A CSV {label} rate 0 C assigned to the 0.5 C bin: {ids}", flush=True)
    return stages, covered, groups, audit
