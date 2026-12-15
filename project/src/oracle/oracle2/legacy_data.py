from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import OracleConfig


PUBLIC_FILES = {
    "25R": ("data_25r_efc0.npy", "data_25r_efc50.npy"),
    "M1A": ("data_m1a_efc0.npy", "data_m1a_efc50.npy"),
    "HG2": ("data_hg2_efc0.npy", "data_hg2_efc50.npy"),
    "MJ1": ("data_mj1_efc0.npy", "data_mj1_efc50.npy"),
    "VTC5A": ("data_vtc5a_efc0.npy", "data_vtc5a_efc50.npy"),
    "VTC6": ("data_vtc6_efc0.npy", "data_vtc6_efc50.npy"),
}

CANONICAL = [
    "D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
    "eps_s_n", "eps_s_p", "theta_h_n", "theta_l_n", "theta_h_p",
    "theta_l_p", "theta_off",
]


def _round_temp(x: np.ndarray) -> np.ndarray:
    out = 5.0 * np.round((x.astype(float) + 1e-9) / 5.0)
    out[np.isclose(out, -5.0)] = 5.0
    return out


def _round_rate(x: np.ndarray) -> np.ndarray:
    return 0.5 * np.round((x.astype(float) + 1e-9) / 0.5)


def _nonzero_row_mean(a: np.ndarray) -> np.ndarray:
    a = a.astype(float)
    x = np.where(a != 0, a, np.nan)
    return np.nanmean(x, axis=1)


def _make_rows(
    a0: np.ndarray,
    a50: np.ndarray,
    chemistry: str,
    split: str,
    config: OracleConfig,
    *,
    group_from_array: bool = False,
) -> pd.DataFrame:
    if len(a0) != len(a50):
        raise ValueError(f"{chemistry}: EFC0/EFC50 row count mismatch")
    if a0.shape[1] < 75 or a50.shape[1] < 74:
        raise ValueError(f"{chemistry}: unexpected released array shape")

    out = pd.DataFrame({"cell_id": [f"{chemistry}_{i+1:03d}" for i in range(len(a0))]})
    for j, name in enumerate(CANONICAL):
        out[f"f50_{name}"] = a50[:, j]
        out[f"delta_abs_{name}"] = np.abs(a50[:, j] - a0[:, j])

    out["cycle_life_efc"] = a0[:, 74]
    out["chemistry"] = chemistry
    out["source_chemistry"] = chemistry
    out["split"] = split
    out["condition_temperature_C"] = _round_temp(a0[:, 56])

    if chemistry == "VTC5A" and split == "train":
        cc = _round_rate(_nonzero_row_mean(a0[:, [58, 60, 62, 64]]))
        cd = _round_rate(_nonzero_row_mean(a0[:, [66, 68, 70, 72]]))
        cc[np.isclose(cc, 0)] = 0.5
        cd[np.isclose(cd, 0)] = 0.5
    else:
        cc = _round_rate(a0[:, 58])
        cd = _round_rate(a0[:, 72])
    out["condition_charge_c_rate"] = cc
    out["condition_discharge_c_rate"] = cd

    if group_from_array:
        out["evaluation_group"] = a0[:, 75].astype(int).astype(str)
        out["paper_cell_index"] = a0[:, 76].astype(int)
    else:
        out["evaluation_group"] = chemistry + "|" + out["condition_temperature_C"].astype(str) + "|" + out["condition_charge_c_rate"].astype(str) + "|" + out["condition_discharge_c_rate"].astype(str)

    valid = np.isfinite(out["cycle_life_efc"].to_numpy(dtype=float))
    if split == "train":
        valid &= out["cycle_life_efc"].to_numpy(dtype=float) >= config.life_min_efc
    return out.loc[valid].reset_index(drop=True)


def load_released_case1(root: str | Path, config: OracleConfig) -> pd.DataFrame:
    root = Path(root)
    frames = []
    for chemistry, (f0, f50) in PUBLIC_FILES.items():
        frames.append(
            _make_rows(
                np.load(root / f0), np.load(root / f50), chemistry, "train", config
            )
        )
    frames.append(
        _make_rows(
            np.load(root / "test_data_efc0_37groups.npy"),
            np.load(root / "test_data_efc50_37groups.npy"),
            "POUCH",
            "test",
            config,
            group_from_array=True,
        )
    )
    result = pd.concat(frames, ignore_index=True)
    result.attrs["target_column"] = "cycle_life_efc"
    return result
