"""Experimental EFC0/EFC50 inputs for the lifetime neighbourhood study."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path("/zhome/e3/5/167986/Desktop/battery-predictions-using-dl/project")
INPUT = PROJECT / "models/inference_results"
OUTPUT = PROJECT / "models/report/nearest_neighbors"
FILES = {
    "mlp_original": "mlp_original/experimental_inference_mlp_original_all.csv",
    "mlp_v3": "mlp_v3/experimental_inference_mlp3_all.csv",
    "nsf_original": "nsf_original/experimental_inference_nsf_original_all.csv",
    "nsf_v3": "nsf_v3/experimental_inference_nsf3_all.csv",
}
PCA_PATH = "pca_v1/experimental_inference_pca14_all.csv"
REPRESENTATIONS = (*FILES, "pca14")
BENCHMARK = PROJECT / "models/report/prediction/benchmark.npz"
LABELS = dict(mlp_original="MLP · Original", mlp_v3="MLP · Refined",
              nsf_original="NSF · Original", nsf_v3="NSF · Refined",
              pca14="Voltage PCA", conditions="Conditions only")
PHYSICAL = [
    "D_s_n [m2/s]", "D_s_p [m2/s]", "k_n [(A/m2)(mol/m3)^(-1.5)]",
    "k_p [(A/m2)(mol/m3)^(-1.5)]", "D_e", "sigma_e [S/m]", "R_f [ohm*m^2]",
    "eps_s_n", "eps_s_p", "theta_h_n", "theta_l_n", "theta_h_p", "theta_l_p", "theta_off",
]
CONDITIONS = ["temperature_C", "charge_c_rate", "discharge_c_rate"]
LIFE, CENSOR = "cycle_life_efc", "cycle_life_censored"
META = ["chemistry", LIFE, CENSOR, *CONDITIONS]


def check(left, right, source):
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, atol=1e-8, rtol=1e-8)
    except AssertionError as exc:
        raise ValueError(f"{source} has inconsistent cell metadata: {exc}") from exc


def external_metadata(path):
    """Optional legacy metadata. The combined file contains no censor flag."""
    d = pd.read_csv(path, dtype={"cell_id": str}).set_index("cell_id")
    if not d.index.is_unique:
        raise ValueError(f"Duplicate metadata in {path}")
    values = [ast.literal_eval(s) for s in d.operational_cluster]
    d[CONDITIONS] = np.asarray(values, float)
    d[LIFE] = d.cycle_life
    return d[[LIFE, *CONDITIONS]]


def pair(path, columns, extra=None):
    df = pd.read_csv(path, dtype={"cell_id": str, "chemistry": str})
    if df[["cell_id", "chemistry", "curve_type"]].isna().any().any():
        raise ValueError(f"Missing identifier in {path}")
    if df.duplicated(["cell_id", "curve_type"]).any():
        raise ValueError(f"Duplicate cell and stage in {path}")
    if set(df.curve_type) != {"efc0", "efc50"}:
        raise ValueError(f"{path} requires efc0 and interpolated efc50 rows")
    if extra is not None:
        for col in extra:
            value = df.cell_id.map(extra[col])
            if col in df:
                both = value.notna() & df[col].notna()
                if not np.allclose(df.loc[both, col], value[both], rtol=1e-8):
                    raise ValueError(f"{col} differs from external metadata in {path}")
            else:
                df[col] = value
        if CENSOR not in df:
            df[CENSOR] = False  # explicit --metadata requires prefiltered lifetimes
    if missing := set(META + columns) - set(df):
        raise ValueError(f"{path} missing {sorted(missing)}. See --metadata for legacy files.")
    flags = df[CENSOR].astype(str).str.strip().str.lower()
    df[CENSOR] = flags.map({"true": True, "false": False, "1": True, "0": False,
                            "1.0": True, "0.0": False})
    if df[CENSOR].isna().any():
        raise ValueError(f"Invalid censor flag in {path}")
    a, b = [df[df.curve_type == s].set_index("cell_id") for s in ("efc0", "efc50")]
    idx = a.index.intersection(b.index).sort_values()
    check(a.loc[idx, META], b.loc[idx, META], path)
    x0, x50 = [v.loc[idx, columns].to_numpy(float) for v in (a, b)]
    names = [f"{s}:{c.removesuffix('_feature')}" for s in ("efc0", "delta") for c in columns]
    x = pd.DataFrame(np.column_stack((x0, x50 - x0)), index=idx, columns=names)
    print(f"{path.name}: {len(idx)} complete pairs of {df.cell_id.nunique()} cells")
    return a.loc[idx, META], x


def load_csv(args):
    paths = {name: args.input_dir / path for name, path in FILES.items()}
    paths["pca14"] = args.voltage_pca or args.input_dir / PCA_PATH
    extra = external_metadata(args.metadata) if args.metadata else None
    data = {}
    for name, path in paths.items():
        bases = PHYSICAL if name != "pca14" else [f"pc{i:02}" for i in range(1, 15)]
        data[name] = pair(path, [f"{c}_feature" for c in bases], extra)
    meta = data["mlp_original"][0]
    idx = meta.index
    for m, _ in data.values():
        idx = idx.intersection(m.index)
    meta = meta.loc[idx]
    for name, (m, _) in data.items():
        check(meta, m.loc[idx], name)
    features = {name: x.loc[idx] for name, (_, x) in data.items()}
    finite = np.isfinite(meta[CONDITIONS + [LIFE]].to_numpy(float)).all(axis=1)
    for x in features.values():
        finite &= np.isfinite(x.to_numpy()).all(axis=1)
    keep = finite & ~meta[CENSOR] & (meta[LIFE] > 70)
    print(f"Common pairs {len(idx)}, eligible {keep.sum()} (finite, uncensored, >70 EFC)")
    meta = meta.loc[keep]
    if len(meta) < 4 or meta.chemistry.nunique() < 2:
        raise ValueError("Too few common cells or chemistries for the analysis")
    print(meta.chemistry.value_counts().sort_index().to_string(), flush=True)
    for key, frame in features.items():
        values = frame.loc[keep].to_numpy(float)
        features[key] = pd.DataFrame(standardize(values), index=meta.index, columns=frame.columns)
    meta[CONDITIONS] = standardize(meta[CONDITIONS].to_numpy(float))
    return meta, features, paths


def standardize(values):
    scale = values.std(axis=0)
    return (values - values.mean(axis=0)) / np.where(scale == 0, 1, scale)


def load_data(args):
    """Use exactly the benchmark cohort and scaling unless CSV mode is requested."""
    if args.input_dir:
        return load_csv(args)
    path = args.data
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run prepare_prediction_data.py or use --input-dir {INPUT}")
    info = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as data:
        ids = pd.Index(data["cell_id"].astype(str), name="cell_id")
        if not ids.is_unique or len(ids) != info["n_cells"]:
            raise ValueError("Check cell IDs and the matching benchmark.json")
        meta = pd.DataFrame(data["conditions"], columns=CONDITIONS, index=ids)
        meta["chemistry"], meta[LIFE] = data["chemistry"].astype(str), data["y"]
        if (not np.isfinite(meta[CONDITIONS + [LIFE]]).all().all() or
                (meta[LIFE] <= 70).any() or meta.chemistry.nunique() < 2):
            raise ValueError("Invalid benchmark metadata")
        features = {}
        for key in REPRESENTATIONS:
            columns = info["feature_sets"][key]["columns"]
            values = data[key]
            if values.shape != (len(ids), 28) or not np.isfinite(values).all():
                raise ValueError(f"{key} must have 28 finite features per cell")
            features[key] = pd.DataFrame(values, index=ids, columns=columns)
    files = {key: info["inputs"][key] for key in REPRESENTATIONS}
    print(f"Using {len(ids)} cells from {path}. NSF v3 source: {files['nsf_v3']}", flush=True)
    return meta, features, files
