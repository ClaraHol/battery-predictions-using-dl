"""Prepare the published physical features for the existing regression searches."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path("project/src/reproduction/data/raw_feature")
OUTPUT = Path("project/models/report/paper_prediction/benchmark.npz")
POPULATIONS = ("25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6", "POUCH")
CONDITIONS = ["temperature", "charge_c_rate", "discharge_c_rate"]


def load_population(root, chemistry):
    pouch = chemistry == "POUCH"
    names = ([f"test_data_efc{stage}_37groups.npy" for stage in (0, 50)] if pouch
             else [f"data_{chemistry.lower()}_efc{stage}.npy" for stage in (0, 50)])
    a, b = [np.load(root / name, allow_pickle=False).astype(float) for name in names]
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != (77 if pouch else 75)
            or b.shape[1] != 74 or len(a) != len(b)):
        raise ValueError(f"{chemistry}: unexpected paired shapes {a.shape}, {b.shape}")
    # Public arrays contain no independent ID at EFC50. Check row alignment
    # using the unchanged operating-condition block, as far as possible.
    if not np.allclose(a[:, 56:74], b[:, 56:74], rtol=1e-8, atol=1e-8, equal_nan=True):
        raise ValueError(f"{chemistry}: EFC0/EFC50 operating conditions disagree")

    y, f0, f50 = a[:, 74], a[:, :14], b[:, :14]
    conditions = a[:, [56, 58, 72]].copy()
    nonzero_bands = []
    # Apply the published VTC5A SOC-band averaging rule to every population.
    # A zero in a single SOC band does not imply a zero aging C-rate.
    for j, cols in enumerate(([58, 60, 62, 64], [66, 68, 70, 72]), start=1):
        values = a[:, cols]
        counts = (np.isfinite(values) & (values != 0)).sum(axis=1)
        nonzero_bands.append(counts)
        conditions[:, j] = np.divide(values.sum(axis=1), counts,
                                     out=np.full(len(a), np.nan), where=counts > 0)
    has_rates = (nonzero_bands[0] > 0) & (nonzero_bands[1] > 0)

    if pouch:
        identifiers = a[:, 75:77]
        if not np.isfinite(identifiers).all() or not np.equal(identifiers, np.floor(identifiers)).all():
            raise ValueError("POUCH: invalid published group/cell IDs")
        group, cell = identifiers.astype(int).T
        if len(np.unique(cell)) != len(cell):
            raise ValueError("POUCH: duplicate cell IDs")
    else:
        group, cell = np.full(len(a), -1), np.arange(1, len(a) + 1)

    delta = f50 - f0
    features = {
        "paper_signed": np.column_stack((f0, delta)),
        "oracle_absolute": np.column_stack((f50, np.abs(delta))),
        "conditions": conditions,
    }
    eligible = np.isfinite(y) & (y > 70)
    finite = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in features.values()])
    # A zero selected aging C-rate is not a usable operating condition.
    valid_rates = (np.abs(conditions[:, 1:]) > 0).all(axis=1)
    keep = eligible & has_rates & finite & valid_rates
    status = np.select(
        [~eligible, ~has_rates, ~finite, ~valid_rates],
        ["invalid_or_le70_lifetime", "no_nonzero_soc_band", "nonfinite_features", "zero_aging_rate"],
        default="included")
    meta = pd.DataFrame({
        "cell_id": [f"{chemistry}_{i:04d}" for i in cell],
        "chemistry": chemistry, "source_row": np.arange(len(a)),
        "paper_group": group, "y": y, "status": status,
        "nonzero_charge_bands": nonzero_bands[0],
        "nonzero_discharge_bands": nonzero_bands[1],
    })
    for name, values in zip(CONDITIONS, conditions.T):
        meta[name] = values
    return meta, features, keep


def standardize(x):
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (x - mean) / std, mean.tolist(), std.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--populations", nargs="+", choices=POPULATIONS,
                        default=list(POPULATIONS), help="Default: all seven populations")
    args = parser.parse_args()
    if len(set(args.populations)) != len(args.populations):
        parser.error("Duplicate populations")
    parts = [load_population(args.input_dir, c) for c in args.populations]
    meta = pd.concat([m for m, _, _ in parts], ignore_index=True)
    keep = np.concatenate([k for _, _, k in parts])
    counts = meta.groupby(["chemistry", "status"]).size().unstack(fill_value=0)
    print(counts.to_string())
    eligible_counts = meta.loc[keep].groupby("chemistry").size()
    if any(eligible_counts.get(c, 0) < 4 for c in args.populations):
        # Save exclusion details even if a population is too small to proceed.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        meta.to_csv(args.output.with_name(args.output.stem + "_cells.csv"), index=False)
        insufficient = {c: int(eligible_counts.get(c, 0)) for c in args.populations
                        if eligible_counts.get(c, 0) < 4}
        raise ValueError(f"At least four eligible cells per population required; insufficient: {insufficient}. See benchmark_cells.csv.")
    if len(args.populations) < 3:
        print("Warning: this subset cannot run nested LOCO")
    if eligible_counts.min() < 6:
        print("Warning: some global outer training sets have fewer than five members of a population")

    m = meta.loc[keep]
    data = {"cell_id": m.cell_id.to_numpy(dtype=str),
            "chemistry": m.chemistry.to_numpy(dtype=str),
            "y": m.y.to_numpy(float)}
    names = {name: [f"{stage}:p{i:02d}" for stage in stages for i in range(1, 15)]
             for name, stages in {
                 "paper_signed": ("efc0", "signed_delta"),
                 "oracle_absolute": ("efc50", "absolute_delta"),
             }.items()}
    names["conditions"] = CONDITIONS
    manifest = {
        "n_cells": int(keep.sum()), "populations": args.populations,
        "scaling": "all eligible cells, ddof=0",
        "row_alignment": "source row order; EFC0/EFC50 condition blocks checked",
        "eligibility": "finite lifetime >70, finite features, nonzero selected C-rates; no separate censor flag available",
        "conditions": "raw continuous; temperature from column 56; charge and discharge rates averaged over nonzero SOC bands for every population",
        "feature_sets": {},
    }
    for name, cols in names.items():
        x = np.concatenate([f[name][k] for _, f, k in parts], axis=0)
        data[name], mean, scale = standardize(x)
        manifest["feature_sets"][name] = dict(columns=cols, mean=mean, scale=scale)

    for name in ("paper_signed", "oracle_absolute"):
        combined = name + "_conditions"
        data[combined] = np.column_stack((data[name], data["conditions"]))
        manifest["feature_sets"][combined] = {
            key: manifest["feature_sets"][name][key] + manifest["feature_sets"]["conditions"][key]
            for key in ("columns", "mean", "scale")
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    meta.to_csv(args.output.with_name(args.output.stem + "_cells.csv"), index=False)
    print(f"Saved {len(m)} cells and {len(names)+2} feature sets to {args.output}")


if __name__ == "__main__":
    main()
