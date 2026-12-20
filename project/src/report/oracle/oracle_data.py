"""Read the released arrays or paired inference CSVs in Case 1 column order."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
PAPER = PROJECT / "src/reproduction/data/raw_feature"
INFERENCE = PROJECT / "models/inference_results"
BENCHMARK = PROJECT / "models/report/prediction/benchmark.npz"
OUTPUT = PROJECT / "models/report/oracle_loco"
POPS = ("25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6", "POUCH")
FILES = {
    "mlp_original": "mlp_original/experimental_inference_mlp_original_all.csv",
    "mlp_v3": "mlp_v3/experimental_inference_mlp3_all.csv",
    "nsf_original": "nsf_original/experimental_inference_nsf_original_all.csv",
    "nsf_v3": "nsf_v3_direct/experimental_inference_nsf3_all.csv",
    "pca14": "pca_v1/experimental_inference_pca14_all.csv",
}
LABELS = dict(paper="Paper", mlp_original="RNR Original", mlp_v3="RNR Refined",
              nsf_original="NSF Original", nsf_v3="NSF Refined", pca14="PCA embedding")
PHYSICAL = [
    "D_s_n [m2/s]", "D_s_p [m2/s]", "k_n [(A/m2)(mol/m3)^(-1.5)]",
    "k_p [(A/m2)(mol/m3)^(-1.5)]", "D_e", "sigma_e [S/m]", "R_f [ohm*m^2]",
    "eps_s_n", "eps_s_p", "theta_h_n", "theta_l_n", "theta_h_p", "theta_l_p",
    "theta_off",
]
RATES = ["temperature_C", "charge_c_rate", "discharge_c_rate"]
LIFE, CENSOR = "cycle_life_efc", "cycle_life_censored"
META = ["chemistry", LIFE, CENSOR, *RATES]


@dataclass
class Cells:
    meta: pd.DataFrame
    stages: tuple  # two aligned matrices in the release's 74-column layout


def paper_cells(root):
    metadata, stages = [], [[], []]
    for pop in POPS:
        pouch = pop == "POUCH"
        template = "test_data_efc{}_37groups.npy" if pouch else f"data_{pop.lower()}_efc{{}}.npy"
        a, b = [np.load(root / template.format(k), allow_pickle=False) for k in (0, 50)]
        if a.shape != (len(a), 77 if pouch else 75) or b.shape != (len(a), 74):
            raise ValueError(f"{pop}: unexpected EFC0/EFC50 shapes {a.shape}, {b.shape}")
        if not np.allclose(a[:, 56:74], b[:, 56:74], equal_nan=True, atol=1e-8, rtol=1e-8):
            raise ValueError(f"{pop}: EFC0 and EFC50 conditions are not aligned")
        # Public cells follow the paper's >=70 rule. Preserve all released pouch rows.
        keep = np.ones(len(a), dtype=bool) if pouch else a[:, 74] >= 70
        rows = np.flatnonzero(keep)
        ids = a[keep, 76].astype(int) if pouch else rows
        metadata.append(pd.DataFrame(dict(
            cell_id=[f"{pop}_{i:04d}" for i in ids], chemistry=pop, population=pop,
            source_row=rows, lifetime=a[keep, 74], paper_group=a[keep, 75] if pouch else np.nan)))
        stages[0].append(a[keep, :74])
        stages[1].append(b[keep])
    return Cells(pd.concat(metadata, ignore_index=True), tuple(np.vstack(s) for s in stages))


def read_pair(path, name):
    bases = [f"pc{i:02}" for i in range(1, 15)] if name == "pca14" else PHYSICAL
    cols = [b + "_feature" for b in bases]
    df = pd.read_csv(path, usecols=["cell_id", "curve_type", *META, *cols],
                     dtype={"cell_id": str, "chemistry": str})
    if df.duplicated(["cell_id", "curve_type"]).any() or df.cell_id.isna().any():
        raise ValueError(f"{path}: missing or duplicate cell IDs within stage")
    df[CENSOR] = df[CENSOR].astype(str).str.lower().map({
        "true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False})
    if df[CENSOR].isna().any():
        raise ValueError(f"{path}: invalid censor flag")
    first, last = [df[df.curve_type == s].set_index("cell_id").sort_index()
                   for s in ("efc0", "efc50")]
    pd.testing.assert_frame_equal(first[META], last[META], check_dtype=False, rtol=1e-8)
    return first[META], (first[cols], last[cols])


def inferred_cells(root, name, benchmark=None):
    """Align the five feature sets by ID before choosing one representation."""
    sources = {key: read_pair(root / path, key) for key, path in FILES.items()}
    meta = sources[name][0]
    ids = meta.index
    for table, _ in sources.values():
        ids = ids.intersection(table.index)
    meta = meta.loc[ids]
    valid = np.isfinite(meta[[LIFE, *RATES]].to_numpy(float)).all(axis=1)
    for table, stages in sources.values():
        pd.testing.assert_frame_equal(meta, table.loc[ids], check_dtype=False, rtol=1e-8)
        for stage in stages:
            valid &= np.isfinite(stage.loc[ids].to_numpy(float)).all(axis=1)
    meta = meta.loc[valid & ~meta[CENSOR] & (meta[LIFE] > 70)]
    # Only use the existing benchmark for its cohort. Always read original scores.
    if benchmark is not None:
        with np.load(benchmark, allow_pickle=False) as data:
            ids = pd.Index(data["cell_id"].astype(str))
            if not ids.is_unique or not ids.isin(meta.index).all():
                raise ValueError("Benchmark cells missing from eligible inference rows")
            meta = meta.loc[ids]
            if not np.array_equal(data["chemistry"].astype(str), meta.chemistry.to_numpy()):
                raise ValueError("Benchmark populations disagree with inference files")
            np.testing.assert_allclose(data["y"], meta[LIFE], rtol=1e-8)
    arrays = []
    for frame in sources[name][1]:
        # Only the first 14 columns and operating conditions are consumed.
        # Each CSV supplies one charge and discharge rate, not SOC-band statistics.
        x = np.zeros((len(meta), 74))
        x[:, :14] = frame.loc[meta.index].to_numpy(float)
        x[:, [56, 58, 72]] = meta[RATES].to_numpy(float)
        arrays.append(x)
    info = pd.DataFrame(dict(cell_id=meta.index, chemistry=meta.chemistry.to_numpy(),
                             population=meta.chemistry.replace(dict.fromkeys(["PA", "PBC", "PD"], "POUCH")).to_numpy(),
                             lifetime=meta[LIFE].to_numpy(), paper_group=np.nan))
    return Cells(info, tuple(arrays))
