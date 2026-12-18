"""Build the common, transductively standardized lifetime prediction dataset."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path("project/models/inference_results")
OUTPUT = Path("project/models/report/prediction/benchmark.npz")
FILES = {
    "mlp_original": "mlp_original/experimental_inference_mlp_original_all.csv",
    "mlp_v3": "mlp_v3/experimental_inference_mlp3_all.csv",
    "nsf_original": "nsf_original/experimental_inference_nsf_original_all.csv",
    "nsf_v3": "nsf_v3_direct/experimental_inference_nsf3_all.csv",
    "raw100": "raw_v1/experimental_inference_raw100_all.csv",
    "pca14": "pca_v1/experimental_inference_pca14_all.csv",
    "voltage_duration": "voltage_duration_v1/experimental_inference_voltage_duration101_all.csv",
}
PHYSICAL = [
    "D_s_n [m2/s]", "D_s_p [m2/s]", "k_n [(A/m2)(mol/m3)^(-1.5)]",
    "k_p [(A/m2)(mol/m3)^(-1.5)]", "D_e", "sigma_e [S/m]", "R_f [ohm*m^2]",
    "eps_s_n", "eps_s_p", "theta_h_n", "theta_l_n", "theta_h_p", "theta_l_p",
    "theta_off",
]
CONDITIONS = ["temperature_C", "charge_c_rate", "discharge_c_rate"]
META = ["chemistry", "cycle_life_efc", "cycle_life_censored", *CONDITIONS]


def feature_columns(name):
    if name.startswith(("mlp", "nsf")):
        bases = PHYSICAL
    elif name == "raw100":
        bases = [f"obs{i:03d}" for i in range(1, 101)]
    elif name == "pca14":
        bases = [f"pc{i:02d}" for i in range(1, 15)]
    else:
        bases = [f"voltage{i:03d}" for i in range(1, 101)] + ["duration_norm"]
    return [f"{c}_feature" for c in bases]


def load_pair(path, columns):
    df = pd.read_csv(path, usecols=["cell_id", "curve_type", *META, *columns],
                     dtype={"cell_id": str, "chemistry": str})
    if set(df.curve_type) != {"efc0", "efc50"}:
        raise ValueError(f"{path}: unexpected curve_type")
    df["cycle_life_censored"] = df.cycle_life_censored.astype(str).str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if df.cycle_life_censored.isna().any():
        raise ValueError(f"{path}: invalid censor labels")
    a, b = [df[df.curve_type == stage].set_index("cell_id", verify_integrity=True)
            .sort_index() for stage in ("efc0", "efc50")]
    check_metadata(a[META], b[META], path)
    # *_feature physical columns already use log10 where appropriate.
    f0, f50 = a[columns].to_numpy(float), b[columns].to_numpy(float)
    names = [f"efc0:{c}" for c in columns] + [f"delta:{c}" for c in columns]
    return a[META], np.column_stack((f0, f50 - f0)), names


def check_metadata(a, b, path):
    try:
        pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-8, atol=1e-8)
    except AssertionError as exc:
        raise ValueError(f"{path}: cell IDs or metadata disagree: {exc}") from exc


def standardize(x):
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (x - mean) / std, mean.tolist(), std.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    features, names, meta = {}, {}, None
    for name, relative in FILES.items():
        path = args.input_dir / relative
        m, x, cols = load_pair(path, feature_columns(name))
        if meta is None:
            meta = m
        else:
            check_metadata(meta, m, path)
        features[name], names[name] = x, cols

    features["conditions"] = meta[CONDITIONS].to_numpy(float)
    names["conditions"] = CONDITIONS
    y = meta.cycle_life_efc.to_numpy(float)
    eligible = (~meta.cycle_life_censored.to_numpy(bool)) & np.isfinite(y) & (y > 70)
    finite = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in features.values()])
    keep = eligible & finite
    if not keep.any():
        raise ValueError("No eligible cells")
    print(f"Paired cells: {len(meta)}; eligible before finite check: {eligible.sum()}; "
          f"excluded for nonfinite features: {(eligible & ~finite).sum()}; kept: {keep.sum()}")
    meta = meta.loc[keep]
    data = {"cell_id": meta.index.to_numpy(dtype=str),
            "chemistry": meta.chemistry.to_numpy(dtype=str), "y": y[keep]}
    manifest = {"n_cells": int(keep.sum()), "scaling": "all eligible cells, ddof=0",
                "representation": "EFC0 + signed EFC50-EFC0",
                "feature_sets": {}, "inputs": FILES}
    for name, x in features.items():
        data[name], mean, std = standardize(x[keep])
        manifest["feature_sets"][name] = {
            "columns": names[name], "mean": mean, "scale": std}
    for name in FILES:
        combined = name + "_conditions"
        data[combined] = np.column_stack((data[name], data["conditions"]))
        manifest["feature_sets"][combined] = {
            "columns": names[name] + CONDITIONS,
            "mean": manifest["feature_sets"][name]["mean"] + manifest["feature_sets"]["conditions"]["mean"],
            "scale": manifest["feature_sets"][name]["scale"] + manifest["feature_sets"]["conditions"]["scale"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(meta.chemistry.value_counts().sort_index().to_string())
    print("Saved", args.output, "with", len(manifest["feature_sets"]), "feature sets")


if __name__ == "__main__":
    main()
