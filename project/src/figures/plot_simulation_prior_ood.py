#!/usr/bin/env python3
"""Compare original, refined, and experimental voltage-curve distributions.

Designed for the battery-predictions repository and intended to live at
    project/src/report/plot_simulation_prior_ood.py

Run this script from the repository root:
    battery-predictions-using-dl/

For each chemistry this script:
  1. loads the original full-curve simulation set;
  2. loads the final capacity-stratified production simulation set;
  3. loads the processed experimental RPT curves;
  4. re-encodes all three with ONE common observation transform taken from the
     current production MLP checkpoint;
  5. fits ONE common, unwhitened PCA geometry to equally weighted samples from
     the original and refined simulation sets;
  6. directly compares each experimental observation's nearest-simulation
     distance before and after refinement using equal-size simulation reference
     sets and repeated subsampling;
  7. reports the comparison separately for EFC0, EFC50-lower, and EFC50-upper;
  8. retains 2-D PCA/KDE and self-normalized high-dimensional NN diagnostics as
     secondary CSV diagnostics;
  9. converts experimental curve lengths to percentile ranks within the original
     and refined simulation-duration distributions;
 10. writes chemistry-level summaries plus only the report-facing figures that
     directly support the before/after comparison.

The primary before/after quantity is

    distance ratio = d_refined(experiment) / d_original(experiment)

computed in the same PCA coordinate system with the same number of reference
simulations on both sides.  Ratios below one mean that the refined simulation
set is closer to the experimental observation; ratios above one mean it is
farther away.

No lifetime labels or inferred parameters are used.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.stats import gaussian_kde

CHEMISTRIES = ["25R", "HG2", "M1A", "MJ1", "PA", "PBC", "PD", "VTC5A", "VTC6"]
CURVE_TYPES_DEFAULT = ("efc0", "efc50_lower", "efc50_upper")


@dataclass
class CurveSet:
    time_s: np.ndarray      # shape [n, points], NaN padded allowed
    voltage_v: np.ndarray   # shape [n, points], NaN padded allowed
    labels: list[str] | None = None

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.voltage_v = np.asarray(self.voltage_v, dtype=float)
        if self.time_s.shape != self.voltage_v.shape or self.time_s.ndim != 2:
            raise ValueError(
                f"CurveSet expects matching 2-D time/voltage arrays, got "
                f"{self.time_s.shape} and {self.voltage_v.shape}"
            )


# -----------------------------------------------------------------------------
# Paths / loading
# -----------------------------------------------------------------------------


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def as_numpy(x: Any) -> np.ndarray | None:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    return None


def _named_children(obj: Any, prefix: str = "root") -> Iterable[tuple[str, Any]]:
    """Recursively expose likely array-bearing children with stable names."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            name = f"{prefix}.{k}"
            yield name, v
            if isinstance(v, (dict, list, tuple)):
                yield from _named_children(v, name)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            name = f"{prefix}[{i}]"
            yield name, v
            if isinstance(v, (dict, list, tuple)):
                yield from _named_children(v, name)


def _array_candidates(obj: Any) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []
    arr = as_numpy(obj)
    if arr is not None:
        out.append(("root", arr))
    for name, value in _named_children(obj):
        arr = as_numpy(value)
        if arr is not None:
            out.append((name, arr))
    return out


def _finite_median(a: np.ndarray) -> float:
    x = a[np.isfinite(a)]
    return float(np.median(x)) if x.size else float("nan")


def _time_score(a: np.ndarray) -> float:
    if a.ndim != 2 or a.shape[1] < 20:
        return -1e9
    rows = a[: min(100, a.shape[0])]
    scores = []
    for r in rows:
        r = r[np.isfinite(r)]
        if r.size < 10:
            continue
        d = np.diff(r)
        scores.append(np.mean(d >= -1e-10))
    monotonic = float(np.mean(scores)) if scores else 0.0
    med = _finite_median(a)
    mx = np.nanmax(a) if np.isfinite(a).any() else 0.0
    # Time should be mostly monotone and usually span seconds, not 2-5 V.
    return 5.0 * monotonic + (1.0 if mx > 10 else 0.0) + (0.5 if med >= 0 else 0.0)


def _voltage_score(a: np.ndarray) -> float:
    if a.ndim != 2 or a.shape[1] < 20:
        return -1e9
    x = a[np.isfinite(a)]
    if x.size == 0:
        return -1e9
    med = float(np.median(x))
    q01, q99 = np.quantile(x, [0.01, 0.99])
    score = 0.0
    if 1.0 <= med <= 5.5:
        score += 4.0
    if -0.5 <= q01 and q99 <= 7.0:
        score += 2.0
    if q99 - q01 > 0.05:
        score += 0.5
    return score


def _extract_from_3d(name: str, arr: np.ndarray) -> list[tuple[str, CurveSet]]:
    out: list[tuple[str, CurveSet]] = []
    if arr.ndim != 3:
        return out
    # Common layouts: [N,T,2] or [N,2,T]
    if arr.shape[-1] == 2 and arr.shape[1] >= 20:
        a, b = arr[..., 0], arr[..., 1]
        if _time_score(a) > _time_score(b):
            out.append((name, CurveSet(a, b)))
        else:
            out.append((name, CurveSet(b, a)))
    if arr.shape[1] == 2 and arr.shape[-1] >= 20:
        a, b = arr[:, 0, :], arr[:, 1, :]
        if _time_score(a) > _time_score(b):
            out.append((name, CurveSet(a, b)))
        else:
            out.append((name, CurveSet(b, a)))
    return out


def _extract_list_of_curves(obj: Any) -> CurveSet | None:
    """Handle a list of dicts/tuples containing variable-length curves."""
    if not isinstance(obj, (list, tuple)) or len(obj) < 2:
        return None
    times: list[np.ndarray] = []
    volts: list[np.ndarray] = []
    for item in obj:
        t = v = None
        if isinstance(item, dict):
            for k, val in item.items():
                kl = str(k).lower()
                arr = as_numpy(val)
                if arr is None:
                    continue
                arr = np.asarray(arr).squeeze()
                if arr.ndim != 1:
                    continue
                if "time" in kl or kl in {"t", "times"}:
                    t = arr
                if "volt" in kl or kl in {"v", "voltage"}:
                    v = arr
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            a = as_numpy(item[0])
            b = as_numpy(item[1])
            if a is not None and b is not None:
                a = np.asarray(a).squeeze()
                b = np.asarray(b).squeeze()
                if a.ndim == b.ndim == 1:
                    if np.nanmax(a) > 10:
                        t, v = a, b
                    elif np.nanmax(b) > 10:
                        t, v = b, a
        if t is None or v is None or len(t) != len(v):
            return None
        times.append(np.asarray(t, dtype=float))
        volts.append(np.asarray(v, dtype=float))
    max_len = max(len(x) for x in times)
    T = np.full((len(times), max_len), np.nan)
    V = np.full_like(T, np.nan)
    for i, (t, v) in enumerate(zip(times, volts)):
        T[i, : len(t)] = t
        V[i, : len(v)] = v
    return CurveSet(T, V)


def load_curve_pt(path: Path) -> CurveSet:
    """Load a full-curve .pt file while tolerating several historical schemas."""
    obj = torch_load(path)

    # 1. Direct list-of-curves schema.
    c = _extract_list_of_curves(obj)
    if c is not None:
        return c

    # 2. Explicit dict keys are preferred.
    if isinstance(obj, dict):
        keymap = {str(k).lower(): k for k in obj}
        time_keys = [k for k in keymap if "time" in k]
        volt_keys = [k for k in keymap if "volt" in k]
        for tk in time_keys:
            for vk in volt_keys:
                ta = as_numpy(obj[keymap[tk]])
                va = as_numpy(obj[keymap[vk]])
                if ta is not None and va is not None:
                    ta, va = np.asarray(ta), np.asarray(va)
                    if ta.shape == va.shape and ta.ndim == 2 and ta.shape[1] >= 20:
                        return CurveSet(ta, va)

    # 3. Search 3-D packed arrays.
    for name, arr in _array_candidates(obj):
        packed = _extract_from_3d(name, np.asarray(arr))
        if packed:
            return packed[0][1]

    # 4. Pair 2-D arrays with matching shape, selecting the most plausible
    #    time and voltage arrays. Excludes parameter matrices via >=20 points.
    arrays = [
        (name, np.asarray(arr))
        for name, arr in _array_candidates(obj)
        if np.asarray(arr).ndim == 2 and np.asarray(arr).shape[1] >= 20
    ]
    best: tuple[float, CurveSet] | None = None
    for i, (name_a, a) in enumerate(arrays):
        for name_b, b in arrays[i + 1 :]:
            if a.shape != b.shape:
                continue
            score_ab = _time_score(a) + _voltage_score(b)
            score_ba = _time_score(b) + _voltage_score(a)
            if score_ab >= score_ba:
                score, cset = score_ab, CurveSet(a, b)
            else:
                score, cset = score_ba, CurveSet(b, a)
            if best is None or score > best[0]:
                best = (score, cset)
    if best is not None and best[0] > 4.0:
        return best[1]

    desc = []
    for name, arr in _array_candidates(obj):
        desc.append(f"{name}: shape={arr.shape}, dtype={arr.dtype}")
    raise ValueError(
        f"Could not identify full time/voltage curves in {path}.\n"
        + "\n".join(desc[:50])
    )


def load_embedding_config(models_root: Path, chemistry: str) -> dict[str, float]:
    path = models_root / "MLP_models" / "production" / chemistry / f"mlp_{chemistry}_production.pt"
    if path.is_file():
        ckpt = torch_load(path)
        cfg = ckpt.get("embedding_config") if isinstance(ckpt, dict) else None
        if isinstance(cfg, dict):
            # tolerate historical naming variants
            def first(*names: str) -> float:
                for n in names:
                    if n in cfg:
                        return float(cfg[n])
                raise KeyError(f"Missing {names} from embedding_config in {path}")
            return {
                "t_typ_s": first("t_typ_s", "t_typ"),
                "V_cut_lb": first("V_cut_lb", "v_cut_lb", "V_min"),
                "V_cut_ub": first("V_cut_ub", "v_cut_ub", "V_max"),
            }

    # Fallbacks are only for running old repositories without production models.
    fallback = {
        "25R": (2.5, -1.25, 2.5, 4.2),
        "HG2": (3.0, -1.5, 2.5, 4.2),
        "M1A": (1.1, -0.55, 2.0, 3.6),
        "MJ1": (3.5, 3.5, 2.5, 4.2),
        "PA": (74.273, 24.33, 2.75, 4.2),
        "PBC": (76.0, 25.43, 2.75, 4.2),
        "PD": (83.456, 28.0, 2.5, 4.15),
        "VTC5A": (2.5, 2.5, 2.5, 4.25),
        "VTC6": (3.0, 0.6, 2.5, 4.25),
    }
    q, current, vlo, vhi = fallback[chemistry]
    return {
        "t_typ_s": abs(3600.0 * q / current),
        "V_cut_lb": vlo,
        "V_cut_ub": vhi,
    }


# -----------------------------------------------------------------------------
# Experimental curves
# -----------------------------------------------------------------------------


POUCH_GROUP_DIRS: dict[str, tuple[str, ...]] = {
    # The paper/reproduction treats the three PA batches as one chemistry family.
    "PA": ("PA-b1", "PA-b2", "PA-b3"),
    # PB and PC share the PBC simulation/inference chemistry model.
    "PBC": ("PB-b1", "PB-b2", "PC-b1", "PC-b2"),
    "PD": ("PD",),
}


def pouch_group_from_path(path: Path) -> str | None:
    """Return the PA/PBC/PD family implied by a pouch batch directory."""
    parts = {part.lower(): part for part in path.parts}
    for chemistry, folder_names in POUCH_GROUP_DIRS.items():
        for folder in folder_names:
            if folder.lower() in parts:
                return chemistry
    return None


def pouch_batch_from_path(path: Path) -> str | None:
    """Return the concrete pouch-cell batch folder, e.g. ``PA-b2``."""
    lower_parts = {part.lower(): part for part in path.parts}
    for folder_names in POUCH_GROUP_DIRS.values():
        for folder in folder_names:
            if folder.lower() in lower_parts:
                return lower_parts[folder.lower()]
    return None


def chemistry_from_path(path: Path) -> str | None:
    # Pouch cells need explicit batch -> chemistry-family handling.  Do this
    # before the generic string aliases so PA does not accidentally match
    # unrelated path text and PB/PC are correctly grouped as PBC.
    pouch_chem = pouch_group_from_path(path)
    if pouch_chem is not None:
        return pouch_chem

    s = str(path).lower()
    aliases = {
        "25R": ["25r", "tongji", "samsung_25r"],
        "HG2": ["hg2", "snl_nmc"],
        "M1A": ["m1a", "snl_lfp"],
        "MJ1": ["mj1", "elt", "lg_mj1", "samsung_mj1"],
        "VTC5A": ["vtc5a"],
        "VTC6": ["vtc6", "cmu"],
    }
    for chem in ["VTC5A", "VTC6", "25R", "HG2", "M1A", "MJ1"]:
        if any(a in s for a in aliases[chem]):
            return chem
    return None


def discover_experimental_curve_files(
    processed_root: Path,
    chemistry: str | None = None,
) -> list[Path]:
    """Discover curve files, with explicit pouch-family aggregation.

    Cylindrical datasets live in one directory per dataset/chemistry.  Pouch
    cells instead live below ``processed_data/pouch_cells/<batch>/`` and PA,
    PBC, and PD aggregate several batch folders into the corresponding
    simulation/inference chemistry family.
    """
    if chemistry in POUCH_GROUP_DIRS:
        pouch_root = processed_root / "pouch_cells"
        files: list[Path] = []
        for batch in POUCH_GROUP_DIRS[chemistry]:
            batch_dir = pouch_root / batch
            if not batch_dir.is_dir():
                print(
                    f"WARNING: expected pouch batch directory missing: {batch_dir}",
                    file=sys.stderr,
                )
                continue
            files.extend(sorted(batch_dir.glob("*_all_curves.parquet")))
        return files

    files = sorted(processed_root.rglob("*_all_curves.parquet"))
    if chemistry is None:
        return files
    return [p for p in files if chemistry_from_path(p) == chemistry]


def load_experimental_curves(
    processed_root: Path,
    chemistry: str,
    curve_types: tuple[str, ...],
) -> tuple[CurveSet, pd.DataFrame]:
    files = discover_experimental_curve_files(processed_root, chemistry)
    rows: list[dict[str, Any]] = []
    times: list[np.ndarray] = []
    volts: list[np.ndarray] = []

    for path in files:
        try:
            df = pd.read_parquet(path)
        except Exception as exc:
            print(f"WARNING: could not read {path}: {exc}", file=sys.stderr)
            continue
        required = {"cell_id", "curve_type", "time_s", "voltage_V"}
        if not required.issubset(df.columns):
            continue

        if "chemistry" in df.columns:
            vals = df["chemistry"].astype(str).str.upper()
            mask = vals.eq(chemistry.upper())
            # Some source files use a broader chemistry field. Fall back to path.
            if not mask.any() and chemistry_from_path(path) != chemistry:
                continue
            if mask.any():
                df = df.loc[mask]
        elif chemistry_from_path(path) != chemistry:
            continue

        df = df[df["curve_type"].astype(str).isin(curve_types)]
        if df.empty:
            continue

        for (cell_id, ctype), g in df.groupby(["cell_id", "curve_type"], sort=False):
            g = g.sort_values("time_s")
            t = g["time_s"].to_numpy(dtype=float)
            v = g["voltage_V"].to_numpy(dtype=float)
            good = np.isfinite(t) & np.isfinite(v)
            t, v = t[good], v[good]
            if t.size < 20:
                continue
            # Use elapsed time even if a source retains an absolute offset.
            t = t - t[0]
            times.append(t)
            volts.append(v)
            rows.append({
                "chemistry": chemistry,
                "pouch_batch": pouch_batch_from_path(path),
                "cell_id": str(cell_id),
                "curve_type": str(ctype),
                "source_file": str(path),
            })

    if not times:
        discovered = "\n".join(str(p) for p in files)
        raise FileNotFoundError(
            f"No experimental curves found for {chemistry} under {processed_root}.\n"
            f"Discovered curve files:\n{discovered}"
        )

    # Deduplicate identical cell/curve/source duplicates by metadata key, while
    # preserving genuinely distinct source datasets for the same chemistry.
    meta = pd.DataFrame(rows)
    keep = ~meta.duplicated(["cell_id", "curve_type", "source_file"], keep="first")
    times = [t for t, k in zip(times, keep) if k]
    volts = [v for v, k in zip(volts, keep) if k]
    meta = meta.loc[keep].reset_index(drop=True)

    max_len = max(len(t) for t in times)
    T = np.full((len(times), max_len), np.nan)
    V = np.full((len(times), max_len), np.nan)
    for i, (t, v) in enumerate(zip(times, volts)):
        T[i, : len(t)] = t
        V[i, : len(v)] = v
    return CurveSet(T, V, labels=meta["cell_id"].tolist()), meta


# -----------------------------------------------------------------------------
# Common observation encoding
# -----------------------------------------------------------------------------


def encode_single_curve(t: np.ndarray, v: np.ndarray, cfg: dict[str, float], n_points: int = 100) -> np.ndarray | None:
    good = np.isfinite(t) & np.isfinite(v)
    t = np.asarray(t[good], dtype=float)
    v = np.asarray(v[good], dtype=float)
    if t.size < 10:
        return None
    order = np.argsort(t)
    t, v = t[order], v[order]
    # Remove duplicate time stamps for np.interp.
    t_unique, idx = np.unique(t, return_index=True)
    v = v[idx]
    t = t_unique
    if t.size < 10 or t[-1] <= t[0]:
        return None
    t = t - t[0]
    ti = np.linspace(0.0, t[-1], n_points)
    vi = np.interp(ti, t, v)
    tn = ti / cfg["t_typ_s"]
    vn = (vi - cfg["V_cut_lb"]) / (cfg["V_cut_ub"] - cfg["V_cut_lb"])
    return np.sqrt(tn * tn + vn * vn)


def encode_curve_set(curves: CurveSet, cfg: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    obs: list[np.ndarray] = []
    keep: list[int] = []
    for i in range(curves.time_s.shape[0]):
        x = encode_single_curve(curves.time_s[i], curves.voltage_v[i], cfg)
        if x is not None and np.isfinite(x).all():
            obs.append(x)
            keep.append(i)
    if not obs:
        raise ValueError("No valid curves remained after observation encoding")
    return np.vstack(obs), np.asarray(keep, dtype=int)


# -----------------------------------------------------------------------------
# OOD metric
# -----------------------------------------------------------------------------


def subsample_rows(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) <= n:
        return x
    return x[rng.choice(len(x), size=n, replace=False)]


def fit_latent(sim_obs: np.ndarray, n_components: int, rng: np.random.Generator, fit_max: int) -> tuple[StandardScaler, PCA]:
    fit = subsample_rows(sim_obs, fit_max, rng)
    scaler = StandardScaler().fit(fit)
    z = scaler.transform(fit)
    ncomp = min(n_components, z.shape[1], max(1, z.shape[0] - 1))
    # Whitening makes distance comparable across retained PCA axes.
    pca = PCA(n_components=ncomp, whiten=True, random_state=0).fit(z)
    return scaler, pca


def latent_transform(x: np.ndarray, scaler: StandardScaler, pca: PCA) -> np.ndarray:
    return pca.transform(scaler.transform(x))


def ood_against_simulation(
    sim_obs: np.ndarray,
    exp_obs: np.ndarray,
    *,
    pca_components: int,
    fit_max: int,
    control_n: int,
    nn_reference_n: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, float]]:
    scaler, pca = fit_latent(sim_obs, pca_components, rng, fit_max)

    # Use a large but bounded simulation reference for nearest-neighbour search.
    ref_obs = subsample_rows(sim_obs, nn_reference_n, rng)
    ref_z = latent_transform(ref_obs, scaler, pca)
    exp_z = latent_transform(exp_obs, scaler, pca)

    nn = NearestNeighbors(n_neighbors=2, algorithm="auto", n_jobs=-1).fit(ref_z)

    # Experimental -> simulation nearest distance.
    exp_dist, _ = nn.kneighbors(exp_z, n_neighbors=1)
    exp_dist = exp_dist[:, 0]

    # Simulation leave-one-out control spacing. Because control points are drawn
    # from ref_z itself, the first neighbour is the point itself and the second
    # is the nearest other simulation.
    if len(ref_z) <= control_n:
        control_idx = np.arange(len(ref_z))
    else:
        control_idx = rng.choice(len(ref_z), size=control_n, replace=False)
    control_dist, _ = nn.kneighbors(ref_z[control_idx], n_neighbors=2)
    control_dist = control_dist[:, 1]
    control_dist = control_dist[np.isfinite(control_dist) & (control_dist > 0)]
    if control_dist.size == 0:
        raise ValueError("Simulation control NN distances are degenerate")

    med_control = float(np.median(control_dist))
    q95 = float(np.quantile(control_dist, 0.95))
    q99 = float(np.quantile(control_dist, 0.99))
    sorted_control = np.sort(control_dist)
    percentile = np.searchsorted(sorted_control, exp_dist, side="right") / len(sorted_control) * 100.0
    ratio = exp_dist / med_control

    scores = pd.DataFrame({
        "nearest_sim_distance": exp_dist,
        "ood_ratio_to_median_sim_spacing": ratio,
        "sim_control_percentile": percentile,
        "above_sim_95pct": exp_dist > q95,
        "above_sim_99pct": exp_dist > q99,
    })
    summary = {
        "n_sim": int(len(sim_obs)),
        "n_sim_nn_reference": int(len(ref_z)),
        "n_control": int(len(control_dist)),
        "n_exp": int(len(exp_obs)),
        "pca_components": int(pca.n_components_),
        "median_sim_control_distance": med_control,
        "sim_control_q95": q95,
        "sim_control_q99": q99,
        "median_exp_nearest_distance": float(np.median(exp_dist)),
        "median_ood_ratio": float(np.median(ratio)),
        "median_control_percentile": float(np.median(percentile)),
        "fraction_exp_above_95pct": float(np.mean(exp_dist > q95)),
        "fraction_exp_above_99pct": float(np.mean(exp_dist > q99)),
    }
    return scores, summary


# -----------------------------------------------------------------------------
# Primary matched old-vs-refined distance comparison
# -----------------------------------------------------------------------------


def fit_common_distance_latent(
    old_obs: np.ndarray,
    new_obs: np.ndarray,
    *,
    n_components: int,
    fit_max: int,
    rng: np.random.Generator,
) -> tuple[StandardScaler, PCA, int]:
    """Fit one shared, unwhitened PCA geometry to old and refined simulations.

    The two simulation generations contribute the same number of observations to
    the fit so that the coordinate system is not dominated by the larger set.
    """
    n_each = min(len(old_obs), len(new_obs), max(1, fit_max // 2))
    old_fit = subsample_rows(old_obs, n_each, rng)
    new_fit = subsample_rows(new_obs, n_each, rng)
    fit = np.vstack([old_fit, new_fit])

    scaler = StandardScaler().fit(fit)
    z = scaler.transform(fit)
    ncomp = min(n_components, z.shape[1], max(1, z.shape[0] - 1))
    pca = PCA(n_components=ncomp, whiten=False, random_state=0).fit(z)
    return scaler, pca, n_each


def matched_old_refined_distances(
    old_obs: np.ndarray,
    new_obs: np.ndarray,
    exp_obs: np.ndarray,
    exp_meta: pd.DataFrame,
    *,
    pca_components: int,
    fit_max: int,
    reference_n: int,
    repeats: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare absolute experimental NN distances before and after refinement.

    Both simulation generations are projected through exactly the same scaler and
    unwhitened PCA transform.  Each repeat uses the same number of simulation
    reference points for the original and refined sets.  Per-observation distances
    are aggregated with a median across repeats.
    """
    scaler, pca, n_fit_each = fit_common_distance_latent(
        old_obs, new_obs, n_components=pca_components, fit_max=fit_max, rng=rng
    )

    z_old = latent_transform(old_obs, scaler, pca)
    z_new = latent_transform(new_obs, scaler, pca)
    z_exp = latent_transform(exp_obs, scaler, pca)

    n_ref = min(len(z_old), len(z_new), reference_n)
    if n_ref < 2:
        raise ValueError("Need at least two simulation observations per generation")
    repeats = max(1, int(repeats))

    d_old = np.empty((repeats, len(z_exp)), dtype=float)
    d_new = np.empty((repeats, len(z_exp)), dtype=float)

    for r in range(repeats):
        old_idx = rng.choice(len(z_old), size=n_ref, replace=False)
        new_idx = rng.choice(len(z_new), size=n_ref, replace=False)

        old_nn = NearestNeighbors(n_neighbors=1, algorithm="auto", n_jobs=-1).fit(z_old[old_idx])
        new_nn = NearestNeighbors(n_neighbors=1, algorithm="auto", n_jobs=-1).fit(z_new[new_idx])
        d_old[r] = old_nn.kneighbors(z_exp, n_neighbors=1, return_distance=True)[0][:, 0]
        d_new[r] = new_nn.kneighbors(z_exp, n_neighbors=1, return_distance=True)[0][:, 0]

    old_med = np.median(d_old, axis=0)
    new_med = np.median(d_new, axis=0)
    ratio = np.divide(new_med, old_med, out=np.full_like(new_med, np.nan), where=old_med > 0)
    ratio_repeats = np.divide(
        d_new, d_old, out=np.full_like(d_new, np.nan), where=d_old > 0
    )

    scores = exp_meta[["chemistry", "cell_id", "curve_type", "source_file"]].copy()
    if "pouch_batch" in exp_meta.columns:
        scores["pouch_batch"] = exp_meta["pouch_batch"].to_numpy()
    scores["original_nn_distance"] = old_med
    scores["original_nn_distance_q10"] = np.quantile(d_old, 0.10, axis=0)
    scores["original_nn_distance_q90"] = np.quantile(d_old, 0.90, axis=0)
    scores["refined_nn_distance"] = new_med
    scores["refined_nn_distance_q10"] = np.quantile(d_new, 0.10, axis=0)
    scores["refined_nn_distance_q90"] = np.quantile(d_new, 0.90, axis=0)
    scores["refined_to_original_distance_ratio"] = ratio
    scores["distance_ratio_q10"] = np.nanquantile(ratio_repeats, 0.10, axis=0)
    scores["distance_ratio_q90"] = np.nanquantile(ratio_repeats, 0.90, axis=0)
    scores["log10_distance_ratio"] = np.log10(ratio)
    scores["refined_is_closer"] = ratio < 1.0
    scores["n_reference_each"] = n_ref
    scores["n_repeats"] = repeats
    scores["pca_components"] = int(pca.n_components_)
    scores["pc_variance_retained"] = float(np.sum(pca.explained_variance_ratio_))

    summary_rows: list[dict[str, Any]] = []
    stage_values = list(dict.fromkeys(exp_meta["curve_type"].astype(str).tolist()))
    for stage in stage_values + ["all"]:
        mask = np.ones(len(scores), dtype=bool) if stage == "all" else (scores["curve_type"].astype(str).to_numpy() == stage)
        sub = scores.loc[mask]
        valid = np.isfinite(sub["refined_to_original_distance_ratio"].to_numpy())
        sub = sub.loc[valid]
        if sub.empty:
            continue
        summary_rows.append({
            "chemistry": str(exp_meta["chemistry"].iloc[0]),
            "curve_type": stage,
            "n_exp": int(len(sub)),
            "n_original_valid": int(len(old_obs)),
            "n_refined_valid": int(len(new_obs)),
            "n_reference_each": int(n_ref),
            "n_repeats": int(repeats),
            "pca_components": int(pca.n_components_),
            "pc_variance_retained": float(np.sum(pca.explained_variance_ratio_)),
            "n_fit_each": int(n_fit_each),
            "median_original_distance": float(np.median(sub["original_nn_distance"])),
            "median_refined_distance": float(np.median(sub["refined_nn_distance"])),
            "median_refined_to_original_ratio": float(np.median(sub["refined_to_original_distance_ratio"])),
            "median_log10_distance_ratio": float(np.median(sub["log10_distance_ratio"])),
            "fraction_refined_closer": float(np.mean(sub["refined_is_closer"])),
            "median_relative_distance_change": float(np.median(
                (sub["refined_nn_distance"] - sub["original_nn_distance"])
                / sub["original_nn_distance"]
            )),
        })

    return scores, pd.DataFrame(summary_rows)



# -----------------------------------------------------------------------------
# Absolute refined-support calibration and curve-duration diagnostics
# -----------------------------------------------------------------------------


def calibrated_simulation_support(
    old_obs: np.ndarray,
    new_obs: np.ndarray,
    exp_obs: np.ndarray,
    exp_meta: pd.DataFrame,
    *,
    pca_components: int,
    fit_max: int,
    reference_n: int,
    control_n: int,
    repeats: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibrate experimental support against held-out simulated observations.

    This is the primary *absolute goodness* diagnostic.  A single shared,
    unwhitened PCA geometry is fitted to equally weighted original and refined
    simulations.  For each simulation generation and each repeat, the
    simulations are split into a nearest-neighbour reference set and a disjoint
    held-out control set.  Experimental and held-out simulated observations are
    both compared to exactly the same reference set.

    If the experiments were distributed like the simulations, their distance
    percentiles relative to the held-out simulation controls would be roughly
    uniform.  Consequently, about 5% should lie above the simulated 95th
    percentile and about 1% above the 99th percentile.  This makes the reported
    coverage interpretable without reference to the original simulation set.
    """
    scaler, pca, n_fit_each = fit_common_distance_latent(
        old_obs,
        new_obs,
        n_components=pca_components,
        fit_max=fit_max,
        rng=rng,
    )
    z_old = latent_transform(old_obs, scaler, pca)
    z_new = latent_transform(new_obs, scaler, pca)
    z_exp = latent_transform(exp_obs, scaler, pca)

    n_min = min(len(z_old), len(z_new))
    if n_min < 4:
        raise ValueError("Need at least four simulations in each generation")

    # Keep reference and held-out control sets disjoint.  Use the same sizes for
    # original and refined simulations so density/sample-size effects are matched.
    n_ref = min(int(reference_n), max(2, n_min // 2))
    n_ctrl = min(int(control_n), n_min - n_ref)
    if n_ctrl < 1:
        n_ref = max(2, n_min - 1)
        n_ctrl = n_min - n_ref
    if n_ctrl < 1:
        raise ValueError("Could not construct a disjoint simulation control set")

    repeats = max(1, int(repeats))
    percentile_store: dict[str, np.ndarray] = {
        "original": np.full((repeats, len(z_exp)), np.nan),
        "refined": np.full((repeats, len(z_exp)), np.nan),
    }
    distance_store: dict[str, np.ndarray] = {
        "original": np.full((repeats, len(z_exp)), np.nan),
        "refined": np.full((repeats, len(z_exp)), np.nan),
    }
    control_q95: dict[str, list[float]] = {"original": [], "refined": []}
    control_q99: dict[str, list[float]] = {"original": [], "refined": []}

    for version, z_sim in (("original", z_old), ("refined", z_new)):
        for r in range(repeats):
            perm = rng.permutation(len(z_sim))
            ref_idx = perm[:n_ref]
            ctrl_idx = perm[n_ref:n_ref + n_ctrl]
            ref_z = z_sim[ref_idx]
            ctrl_z = z_sim[ctrl_idx]

            nn = NearestNeighbors(n_neighbors=1, algorithm="auto", n_jobs=-1).fit(ref_z)
            ctrl_dist = nn.kneighbors(ctrl_z, return_distance=True)[0][:, 0]
            exp_dist = nn.kneighbors(z_exp, return_distance=True)[0][:, 0]

            ctrl_dist = ctrl_dist[np.isfinite(ctrl_dist)]
            if ctrl_dist.size == 0:
                raise ValueError(f"Degenerate held-out control distances for {version}")
            sorted_ctrl = np.sort(ctrl_dist)
            percentiles = (
                np.searchsorted(sorted_ctrl, exp_dist, side="right")
                / len(sorted_ctrl)
                * 100.0
            )
            percentile_store[version][r] = percentiles
            distance_store[version][r] = exp_dist
            control_q95[version].append(float(np.quantile(ctrl_dist, 0.95)))
            control_q99[version].append(float(np.quantile(ctrl_dist, 0.99)))

    base_cols = ["chemistry", "cell_id", "curve_type", "source_file"]
    scores = exp_meta[base_cols].copy()
    if "pouch_batch" in exp_meta.columns:
        scores["pouch_batch"] = exp_meta["pouch_batch"].to_numpy()

    for version in ("original", "refined"):
        pcts = percentile_store[version]
        dists = distance_store[version]
        scores[f"{version}_calibrated_percentile"] = np.median(pcts, axis=0)
        scores[f"{version}_calibrated_percentile_q10"] = np.quantile(pcts, 0.10, axis=0)
        scores[f"{version}_calibrated_percentile_q90"] = np.quantile(pcts, 0.90, axis=0)
        scores[f"{version}_calibrated_nn_distance"] = np.median(dists, axis=0)
        scores[f"{version}_above_95pct"] = scores[f"{version}_calibrated_percentile"] > 95.0
        scores[f"{version}_above_99pct"] = scores[f"{version}_calibrated_percentile"] > 99.0

    scores["refined_within_95pct"] = ~scores["refined_above_95pct"]
    scores["refined_within_99pct"] = ~scores["refined_above_99pct"]
    scores["n_calibration_reference"] = n_ref
    scores["n_calibration_control"] = n_ctrl
    scores["n_calibration_repeats"] = repeats
    scores["calibration_pca_components"] = int(pca.n_components_)
    scores["calibration_pc_variance_retained"] = float(np.sum(pca.explained_variance_ratio_))

    summary_rows: list[dict[str, Any]] = []
    stages = list(dict.fromkeys(exp_meta["curve_type"].astype(str).tolist())) + ["all"]
    chemistry = str(exp_meta["chemistry"].iloc[0])
    for version in ("original", "refined"):
        for stage in stages:
            mask = np.ones(len(scores), dtype=bool) if stage == "all" else (
                scores["curve_type"].astype(str).to_numpy() == stage
            )
            sub = scores.loc[mask]
            if sub.empty:
                continue
            pct = sub[f"{version}_calibrated_percentile"].to_numpy(dtype=float)
            dist = sub[f"{version}_calibrated_nn_distance"].to_numpy(dtype=float)
            summary_rows.append({
                "chemistry": chemistry,
                "simulation_version": version,
                "curve_type": stage,
                "n_exp": int(len(sub)),
                "n_sim": int(len(old_obs) if version == "original" else len(new_obs)),
                "n_reference": int(n_ref),
                "n_control": int(n_ctrl),
                "n_repeats": int(repeats),
                "pca_components": int(pca.n_components_),
                "pc_variance_retained": float(np.sum(pca.explained_variance_ratio_)),
                "n_fit_each": int(n_fit_each),
                "median_calibrated_percentile": float(np.nanmedian(pct)),
                "mean_calibrated_percentile": float(np.nanmean(pct)),
                "median_exp_nn_distance": float(np.nanmedian(dist)),
                "fraction_exp_above_95pct": float(np.mean(pct > 95.0)),
                "fraction_exp_above_99pct": float(np.mean(pct > 99.0)),
                "fraction_exp_within_95pct": float(np.mean(pct <= 95.0)),
                "fraction_exp_within_99pct": float(np.mean(pct <= 99.0)),
                "median_control_q95": float(np.median(control_q95[version])),
                "median_control_q99": float(np.median(control_q99[version])),
            })

    return scores, pd.DataFrame(summary_rows)


def normalized_curve_durations(
    curves: CurveSet,
    indices: np.ndarray,
    cfg: dict[str, float],
) -> np.ndarray:
    """Return t_end/t_typ for selected full curves."""
    out: list[float] = []
    for idx in np.asarray(indices, dtype=int):
        t = np.asarray(curves.time_s[idx], dtype=float)
        v = np.asarray(curves.voltage_v[idx], dtype=float)
        good = np.isfinite(t) & np.isfinite(v)
        t = t[good]
        if t.size < 2:
            out.append(np.nan)
            continue
        duration = float(np.nanmax(t) - np.nanmin(t))
        out.append(duration / float(cfg["t_typ_s"]))
    return np.asarray(out, dtype=float)


def duration_support_analysis(
    chemistry: str,
    old_duration: np.ndarray,
    new_duration: np.ndarray,
    exp_duration: np.ndarray,
    exp_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize how experimental RPT lengths compare with both simulations."""
    old = old_duration[np.isfinite(old_duration)]
    new = new_duration[np.isfinite(new_duration)]
    exp = np.asarray(exp_duration, dtype=float)
    if old.size == 0 or new.size == 0:
        raise ValueError(f"No valid simulation durations for {chemistry}")

    old_sorted = np.sort(old)
    new_sorted = np.sort(new)
    scores = exp_meta[["chemistry", "cell_id", "curve_type", "source_file"]].copy()
    if "pouch_batch" in exp_meta.columns:
        scores["pouch_batch"] = exp_meta["pouch_batch"].to_numpy()
    scores["normalized_duration"] = exp
    scores["original_duration_percentile"] = (
        np.searchsorted(old_sorted, exp, side="right") / len(old_sorted) * 100.0
    )
    scores["refined_duration_percentile"] = (
        np.searchsorted(new_sorted, exp, side="right") / len(new_sorted) * 100.0
    )

    rows: list[dict[str, Any]] = []
    # Simulation distributions are chemistry-level and do not have an RPT stage.
    for version, arr in (("original", old), ("refined", new)):
        q = np.quantile(arr, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
        rows.append({
            "chemistry": chemistry,
            "source": version,
            "curve_type": "simulation",
            "n": int(len(arr)),
            "q01": float(q[0]),
            "q05": float(q[1]),
            "q25": float(q[2]),
            "median": float(q[3]),
            "q75": float(q[4]),
            "q95": float(q[5]),
            "q99": float(q[6]),
            "mean": float(np.mean(arr)),
        })

    for stage in list(dict.fromkeys(exp_meta["curve_type"].astype(str).tolist())):
        mask = exp_meta["curve_type"].astype(str).to_numpy() == stage
        arr = exp[mask]
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        q = np.quantile(arr, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
        stage_scores = scores.loc[mask]
        rows.append({
            "chemistry": chemistry,
            "source": "experimental",
            "curve_type": stage,
            "n": int(len(arr)),
            "q01": float(q[0]),
            "q05": float(q[1]),
            "q25": float(q[2]),
            "median": float(q[3]),
            "q75": float(q[4]),
            "q95": float(q[5]),
            "q99": float(q[6]),
            "mean": float(np.mean(arr)),
            "fraction_within_original_5_95": float(np.mean(
                (stage_scores["original_duration_percentile"] >= 5.0)
                & (stage_scores["original_duration_percentile"] <= 95.0)
            )),
            "fraction_within_refined_5_95": float(np.mean(
                (stage_scores["refined_duration_percentile"] >= 5.0)
                & (stage_scores["refined_duration_percentile"] <= 95.0)
            )),
            "median_original_duration_percentile": float(np.median(
                stage_scores["original_duration_percentile"]
            )),
            "median_refined_duration_percentile": float(np.median(
                stage_scores["refined_duration_percentile"]
            )),
        })

    return scores, pd.DataFrame(rows)


def build_duration_percentile_summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Create a report-ready table of experimental duration support.

    Each experimental RPT duration is converted to its percentile rank within
    the original and refined simulation-duration distributions.  The summary
    therefore answers whether the experimental durations are represented by
    the simulated support, without requiring them to lie near the simulation
    median.
    """
    rows: list[dict[str, Any]] = []
    for (chemistry, curve_type), group in scores.groupby(
        ["chemistry", "curve_type"], sort=False
    ):
        row: dict[str, Any] = {
            "chemistry": chemistry,
            "curve_type": curve_type,
            "n_experimental": int(len(group)),
            "experimental_duration_q05": float(group["normalized_duration"].quantile(0.05)),
            "experimental_duration_q50": float(group["normalized_duration"].quantile(0.50)),
            "experimental_duration_q95": float(group["normalized_duration"].quantile(0.95)),
        }
        for version in ("original", "refined"):
            col = f"{version}_duration_percentile"
            pct = group[col].to_numpy(dtype=float)
            pct = pct[np.isfinite(pct)]
            if pct.size == 0:
                for name in (
                    "min", "q10", "q25", "median", "q75", "q90", "max",
                    "fraction_within_05_95", "fraction_within_01_99",
                    "fraction_below_05", "fraction_above_95",
                ):
                    row[f"{version}_{name}"] = np.nan
                continue
            q = np.quantile(pct, [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0])
            row[f"{version}_min"] = float(q[0])
            row[f"{version}_q10"] = float(q[1])
            row[f"{version}_q25"] = float(q[2])
            row[f"{version}_median"] = float(q[3])
            row[f"{version}_q75"] = float(q[4])
            row[f"{version}_q90"] = float(q[5])
            row[f"{version}_max"] = float(q[6])
            row[f"{version}_fraction_within_05_95"] = float(np.mean((pct >= 5.0) & (pct <= 95.0)))
            row[f"{version}_fraction_within_01_99"] = float(np.mean((pct >= 1.0) & (pct <= 99.0)))
            row[f"{version}_fraction_below_05"] = float(np.mean(pct < 5.0))
            row[f"{version}_fraction_above_95"] = float(np.mean(pct > 95.0))
        rows.append(row)
    return pd.DataFrame(rows)


def plot_matched_distance_ratio(summary: pd.DataFrame, output_dir: Path) -> None:
    """Primary report figure: refined/original distance ratio by RPT stage."""
    stage_order = ["efc0", "efc50_lower", "efc50_upper"]
    stage_labels = {
        "efc0": "EFC0",
        "efc50_lower": "EFC50 lower",
        "efc50_upper": "EFC50 upper",
    }
    order = [c for c in CHEMISTRIES if c in set(summary["chemistry"])]
    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    x = np.arange(len(order), dtype=float)
    width = 0.24

    for j, stage in enumerate(stage_order):
        vals = []
        for chem in order:
            r = summary[(summary.chemistry == chem) & (summary.curve_type == stage)]
            vals.append(float(r.iloc[0]["median_refined_to_original_ratio"]) if len(r) else np.nan)
        ax.bar(x + (j - 1) * width, vals, width=width, label=stage_labels[stage])

    ax.axhline(1.0, color="0.2", linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Median refined / original experimental NN distance")
    ax.set_title("Effect of capacity refinement on experimental-to-simulation distance")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    positive = summary.loc[
        summary["curve_type"].isin(stage_order), "median_refined_to_original_ratio"
    ].to_numpy(dtype=float)
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if len(positive) and (positive.max() / positive.min() > 5):
        ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(output_dir / "matched_distance_ratio_by_stage.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "matched_distance_ratio_by_stage.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fraction_refined_closer(summary: pd.DataFrame, output_dir: Path) -> None:
    """Fraction of experimental observations that move closer after refinement."""
    stage_order = ["efc0", "efc50_lower", "efc50_upper"]
    stage_labels = {
        "efc0": "EFC0",
        "efc50_lower": "EFC50 lower",
        "efc50_upper": "EFC50 upper",
    }
    order = [c for c in CHEMISTRIES if c in set(summary["chemistry"])]
    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    x = np.arange(len(order), dtype=float)
    width = 0.24
    for j, stage in enumerate(stage_order):
        vals = []
        for chem in order:
            r = summary[(summary.chemistry == chem) & (summary.curve_type == stage)]
            vals.append(100.0 * float(r.iloc[0]["fraction_refined_closer"]) if len(r) else np.nan)
        ax.bar(x + (j - 1) * width, vals, width=width, label=stage_labels[stage])

    ax.axhline(50.0, color="0.2", linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Experimental observations closer to refined simulations (%)")
    ax.set_title("Fraction of experimental RPTs moved closer by capacity refinement")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "fraction_refined_closer_by_stage.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "fraction_refined_closer_by_stage.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_chemistry_matched_distances(
    chemistry: str, summary: pd.DataFrame, output_dir: Path
) -> None:
    """Show old and refined absolute distances for one chemistry by stage."""
    stage_order = ["efc0", "efc50_lower", "efc50_upper"]
    labels = ["EFC0", "EFC50 lower", "EFC50 upper"]
    sub = summary[summary["curve_type"].isin(stage_order)].copy()
    if sub.empty:
        return
    sub = sub.set_index("curve_type")
    old_vals = [float(sub.loc[s, "median_original_distance"]) if s in sub.index else np.nan for s in stage_order]
    new_vals = [float(sub.loc[s, "median_refined_distance"]) if s in sub.index else np.nan for s in stage_order]

    x = np.arange(len(stage_order))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.bar(x - width / 2, old_vals, width=width, label="Original")
    ax.bar(x + width / 2, new_vals, width=width, label="Refined")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Median experimental NN distance in common PCA space")
    ax.set_title(f"{chemistry}: matched experimental-to-simulation distance")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "matched_distance_by_stage.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "matched_distance_by_stage.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_common_pca(
    chemistry_payloads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    output_dir: Path,
    rng: np.random.Generator,
    max_sim_plot: int,
) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 12.0))
    for ax, chem in zip(axes.flat, CHEMISTRIES):
        old, new, exp = chemistry_payloads[chem]
        oldp = subsample_rows(old, max_sim_plot, rng)
        newp = subsample_rows(new, max_sim_plot, rng)
        fit = np.vstack([oldp, newp])
        scaler = StandardScaler().fit(fit)
        fit_z = scaler.transform(fit)
        pca = PCA(n_components=2, random_state=0).fit(fit_z)
        z_old = pca.transform(scaler.transform(oldp))
        z_new = pca.transform(scaler.transform(newp))
        z_exp = pca.transform(scaler.transform(exp))
        ax.scatter(z_old[:, 0], z_old[:, 1], s=7, alpha=0.15, label="Original")
        ax.scatter(z_new[:, 0], z_new[:, 1], s=7, alpha=0.15, label="Refined")
        ax.scatter(z_exp[:, 0], z_exp[:, 1], s=30, marker="x", linewidths=1.2, label="Experiment")
        ax.set_title(chem)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.15)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Original vs capacity-refined simulation support and experimental RPT observations", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_dir / "observation_pca_old_refined_experiment.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "observation_pca_old_refined_experiment.pdf", bbox_inches="tight")
    plt.close(fig)




def _density_mass_levels(z: np.ndarray, xlim: tuple[float, float], ylim: tuple[float, float], gridsize: int = 160):
    """Return KDE, plotting grid, and density thresholds enclosing 95% and 99% mass."""
    if len(z) < 10:
        raise ValueError("Need at least 10 points for density contours")
    kde = gaussian_kde(z.T)
    gx = np.linspace(xlim[0], xlim[1], gridsize)
    gy = np.linspace(ylim[0], ylim[1], gridsize)
    xx, yy = np.meshgrid(gx, gy)
    dens = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

    flat = dens.ravel()
    order = np.argsort(flat)[::-1]
    cumulative = np.cumsum(flat[order])
    cumulative /= cumulative[-1]

    def threshold(mass: float) -> float:
        idx = np.searchsorted(cumulative, mass, side="left")
        idx = min(idx, len(order) - 1)
        return float(flat[order[idx]])

    return kde, xx, yy, dens, threshold(0.95), threshold(0.99)

def plot_chemistry_pca(
    chemistry: str,
    old_obs: np.ndarray,
    new_obs: np.ndarray,
    exp_obs: np.ndarray,
    exp_meta: pd.DataFrame,
    output_dir: Path,
    rng: np.random.Generator,
    max_sim_plot: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a two-panel PCA comparison for one chemistry.

    PCA/scaling are fitted jointly to original and refined simulation observations,
    so both panels use exactly the same coordinate system. Experimental observations
    are projected into that fixed basis and shown by RPT stage.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    old_fit = subsample_rows(old_obs, max_sim_plot, rng)
    new_fit = subsample_rows(new_obs, max_sim_plot, rng)
    fit = np.vstack([old_fit, new_fit])
    scaler = StandardScaler().fit(fit)
    pca = PCA(n_components=2, random_state=0).fit(scaler.transform(fit))

    # Use independently sampled plotting subsets, but one common PCA basis.
    old_plot = subsample_rows(old_obs, max_sim_plot, rng)
    new_plot = subsample_rows(new_obs, max_sim_plot, rng)
    z_old = pca.transform(scaler.transform(old_plot))
    z_new = pca.transform(scaler.transform(new_plot))
    z_exp = pca.transform(scaler.transform(exp_obs))

    all_z = np.vstack([z_old, z_new, z_exp])
    xpad = max(0.5, 0.06 * (np.nanmax(all_z[:, 0]) - np.nanmin(all_z[:, 0])))
    ypad = max(0.5, 0.08 * (np.nanmax(all_z[:, 1]) - np.nanmin(all_z[:, 1])))
    xlim = (float(np.nanmin(all_z[:, 0]) - xpad), float(np.nanmax(all_z[:, 0]) + xpad))
    ylim = (float(np.nanmin(all_z[:, 1]) - ypad), float(np.nanmax(all_z[:, 1]) + ypad))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), sharex=True, sharey=True)
    panels = [
        (axes[0], z_old, "Original simulation set"),
        (axes[1], z_new, f"Revised {chemistry} simulation set"),
    ]

    marker_map = {
        "efc0": ("x", "EFC0"),
        "efc50_lower": ("o", "EFC50 lower"),
        "efc50_upper": ("^", "EFC50 upper"),
    }

    pca_score_frames: list[pd.DataFrame] = []
    pca_summary_rows: list[dict[str, Any]] = []

    for version, (ax, z_sim, title) in zip(["original", "refined"], panels):
        ax.scatter(
            z_sim[:, 0], z_sim[:, 1],
            s=8, alpha=0.10, c="0.35", edgecolors="none", label="Simulations",
            rasterized=True,
        )

        try:
            kde, xx, yy, dens, level95, level99 = _density_mass_levels(z_sim, xlim, ylim)
            levels = sorted([level99, level95])
            styles = [":", "-"] if level99 <= level95 else ["-", ":"]
            ax.contour(xx, yy, dens, levels=levels, colors="0.15", linewidths=1.5, linestyles=styles)

            # Headline OOD classification: exactly the same 2-D PCA projection
            # and KDE density thresholds as the contours shown in this figure.
            exp_density = kde(z_exp.T)
            outside95 = exp_density < level95
            outside99 = exp_density < level99
            score = pd.DataFrame({
                "chemistry": chemistry,
                "simulation_version": version,
                "observation_index": np.arange(len(z_exp)),
                "pc1": z_exp[:, 0],
                "pc2": z_exp[:, 1],
                "simulation_kde_density": exp_density,
                "density_threshold_95": level95,
                "density_threshold_99": level99,
                "outside_95pct_region": outside95,
                "outside_99pct_region": outside99,
            })
            score["cell_id"] = exp_meta["cell_id"].to_numpy()
            score["curve_type"] = exp_meta["curve_type"].to_numpy()
            score["source_file"] = exp_meta["source_file"].to_numpy()
            pca_score_frames.append(score)
            pca_summary_rows.append({
                "chemistry": chemistry,
                "simulation_version": version,
                "n_sim_density": int(len(z_sim)),
                "n_exp": int(len(z_exp)),
                "pc1_explained_variance": float(pca.explained_variance_ratio_[0]),
                "pc2_explained_variance": float(pca.explained_variance_ratio_[1]),
                "pc12_explained_variance": float(pca.explained_variance_ratio_[:2].sum()),
                "fraction_exp_outside_95pct": float(np.mean(outside95)),
                "fraction_exp_outside_99pct": float(np.mean(outside99)),
                "density_threshold_95": float(level95),
                "density_threshold_99": float(level99),
            })
        except Exception as exc:
            print(f"WARNING: could not draw/classify {chemistry} density contours for {title}: {exc}")

        for ctype, (marker, label) in marker_map.items():
            mask = exp_meta["curve_type"].astype(str).to_numpy() == ctype
            if not np.any(mask):
                continue
            if marker == "x":
                ax.scatter(z_exp[mask, 0], z_exp[mask, 1], s=58, marker=marker, c="#d62728", linewidths=1.8, label=label, zorder=5)
            else:
                ax.scatter(z_exp[mask, 0], z_exp[mask, 1], s=48, marker=marker, facecolors="none", edgecolors="#d62728", linewidths=1.5, label=label, zorder=5)

        ax.set_title(title)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.18)
        ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% variance)")

    axes[0].set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% variance)")

    # Build one clean shared legend, including contour semantics.
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=6, markerfacecolor="0.55", markeredgecolor="none", alpha=0.35, label="Simulations"),
        Line2D([0], [0], marker="x", linestyle="None", color="#d62728", markersize=8, markeredgewidth=1.8, label="EFC0"),
        Line2D([0], [0], marker="o", linestyle="None", color="#d62728", markerfacecolor="none", markersize=7, label="EFC50 lower"),
        Line2D([0], [0], marker="^", linestyle="None", color="#d62728", markerfacecolor="none", markersize=7, label="EFC50 upper"),
        Line2D([0], [0], color="0.15", linestyle="-", linewidth=1.5, label="95% simulation density region"),
        Line2D([0], [0], color="0.15", linestyle=":", linewidth=1.5, label="99% simulation density region"),
    ]
    axes[1].legend(handles=legend_handles, loc="best", frameon=True)

    fig.suptitle(f"{chemistry}: original and capacity-refined simulation support", y=1.01)
    fig.tight_layout()
    fig.savefig(output_dir / "pca_original_vs_refined.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "pca_original_vs_refined.pdf", bbox_inches="tight")
    plt.close(fig)

    # Save the PCA coordinates used for the experimental observations so figures
    # can be audited without rerunning the projection.
    coords = exp_meta[["chemistry", "cell_id", "curve_type", "source_file"]].copy()
    coords["pc1"] = z_exp[:, 0]
    coords["pc2"] = z_exp[:, 1]
    coords.to_csv(output_dir / "experimental_pca_coordinates.csv", index=False)

    pca_scores = pd.concat(pca_score_frames, ignore_index=True) if pca_score_frames else pd.DataFrame()
    pca_summary = pd.DataFrame(pca_summary_rows)
    return pca_scores, pca_summary

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Compare original simulations, capacity-refined simulations, and "
            "experimental RPT observations. Run from the repository root."
        )
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Optional output directory. Relative paths are resolved from the "
            "repository root. Default: project/models/report/simulation_prior_ood"
        ),
    )
    p.add_argument("--chemistry", action="append", choices=CHEMISTRIES)
    p.add_argument("--curve-type", action="append", dest="curve_types")
    p.add_argument("--pca-components", type=int, default=12,
                   help="PCA dimensions used by the secondary self-normalized NN diagnostic.")
    p.add_argument("--comparison-pca-components", type=int, default=12,
                   help="Shared unwhitened PCA dimensions used for the primary matched old-vs-refined distance test.")
    p.add_argument("--fit-max", type=int, default=12000,
                   help="Maximum total observations used to fit each PCA geometry.")
    p.add_argument("--comparison-reference-n", type=int, default=10000,
                   help="Equal number of original/refined simulations used as NN references in each matched comparison repeat.")
    p.add_argument("--comparison-repeats", type=int, default=5,
                   help="Repeated equal-size NN subsampling runs for the primary matched distance comparison.")
    p.add_argument("--nn-reference-n", type=int, default=20000)
    p.add_argument("--control-n", type=int, default=5000)
    p.add_argument("--max-sim-plot", type=int, default=3000)
    p.add_argument("--calibration-reference-n", type=int, default=10000,
                   help="Reference simulations per generation for the absolute support calibration test.")
    p.add_argument("--calibration-control-n", type=int, default=5000,
                   help="Disjoint held-out simulations per generation used to calibrate absolute support percentiles.")
    p.add_argument("--calibration-repeats", type=int, default=5,
                   help="Repeated reference/control splits for the absolute support calibration test.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def resolve_project_paths(output_arg: Path | None) -> tuple[Path, Path, Path, Path]:
    """Resolve paths using the project's fixed execution convention.

    The script must be called from the repository root:
        battery-predictions-using-dl/

    Repository data live under:
        project/models/

    Validated experimental RPT data live under:
        /work3/$USER/battery-predictions/processed_data/
    """
    repo_root = Path.cwd().resolve()
    project_root = repo_root / "project"
    models_root = project_root / "models"

    if not project_root.is_dir():
        raise RuntimeError(
            "This script must be run from the battery-predictions-using-dl "
            f"repository root. Current directory: {repo_root}"
        )
    if not models_root.is_dir():
        raise FileNotFoundError(
            f"Expected project models directory does not exist: {models_root}"
        )

    user = os.environ.get("USER")
    if not user:
        raise RuntimeError(
            "Environment variable USER is not set; cannot construct the DTU "
            "processed-data path."
        )
    processed_root = (
        Path("/work3") / user / "battery-predictions" / "processed_data"
    ).resolve()
    if not processed_root.is_dir():
        raise FileNotFoundError(
            "Expected processed experimental data directory does not exist: "
            f"{processed_root}"
        )

    if output_arg is None:
        output_dir = models_root / "report" / "simulation_prior_ood"
    else:
        output_dir = output_arg if output_arg.is_absolute() else repo_root / output_arg
        output_dir = output_dir.resolve()

    return repo_root, models_root.resolve(), processed_root, output_dir




def remove_legacy_report_plots(output_dir: Path, chemistries: Iterable[str]) -> None:
    """Remove plot files produced by older revisions of this report script.

    The analysis CSVs are retained, but plots that mixed incompatible OOD
    definitions or summarized duration only by the median are deliberately
    removed so a rerun leaves an unambiguous report-output directory.
    """
    root_names = [
        "refined_absolute_ood_by_stage.png",
        "refined_absolute_ood_by_stage.pdf",
        "ood_fraction_99_old_vs_refined.png",
        "ood_fraction_99_old_vs_refined.pdf",
        "nn_ood_ratio_old_vs_refined.png",
        "nn_ood_ratio_old_vs_refined.pdf",
        "nn_ood_fraction_99_old_vs_refined.png",
        "nn_ood_fraction_99_old_vs_refined.pdf",
        "duration_median_by_chemistry.png",
        "duration_median_by_chemistry.pdf",
    ]
    per_chem_names = [
        "calibrated_support_by_stage.png",
        "calibrated_support_by_stage.pdf",
        "duration_distribution.png",
        "duration_distribution.pdf",
    ]
    for name in root_names:
        path = output_dir / name
        if path.exists():
            path.unlink()
    for chemistry in chemistries:
        chemistry_dir = output_dir / chemistry
        for name in per_chem_names:
            path = chemistry_dir / name
            if path.exists():
                path.unlink()

def main() -> None:
    args = parse_args()
    repo_root, models_root, processed_root, output_dir = resolve_project_paths(
        args.output_dir
    )

    print(f"Repository root: {repo_root}")
    print(f"Models root:     {models_root}")
    print(f"Processed root:  {processed_root}")
    print(f"Output dir:      {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    chems = args.chemistry or CHEMISTRIES
    remove_legacy_report_plots(output_dir, chems)
    curve_types = tuple(args.curve_types or CURVE_TYPES_DEFAULT)
    rng = np.random.default_rng(args.seed)

    matched_summary_frames: list[pd.DataFrame] = []
    matched_score_frames: list[pd.DataFrame] = []
    nn_summary_rows: list[dict[str, Any]] = []
    nn_score_frames: list[pd.DataFrame] = []
    pca_summary_frames: list[pd.DataFrame] = []
    pca_score_frames: list[pd.DataFrame] = []
    calibrated_summary_frames: list[pd.DataFrame] = []
    calibrated_score_frames: list[pd.DataFrame] = []
    duration_summary_frames: list[pd.DataFrame] = []
    duration_score_frames: list[pd.DataFrame] = []
    exp_meta_frames: list[pd.DataFrame] = []
    payloads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for chem in chems:
        print(f"\n===== {chem} =====")
        old_path = models_root / "Full_simulations" / f"dataset_{chem}_full_curves.pt"
        new_path = (
            models_root
            / "simulation_experiments"
            / "capacity_stratified"
            / "simulations"
            / f"capacity_stratified_{chem}_n50000_simulated_production_70_30_v1.pt"
        )
        if not old_path.is_file():
            raise FileNotFoundError(f"Missing original simulation file: {old_path}")
        if not new_path.is_file():
            raise FileNotFoundError(f"Missing refined simulation file: {new_path}")

        cfg = load_embedding_config(models_root, chem)
        print(f"Embedding: t_typ={cfg['t_typ_s']:.3f}s, V=[{cfg['V_cut_lb']}, {cfg['V_cut_ub']}]V")

        old_curves = load_curve_pt(old_path)
        new_curves = load_curve_pt(new_path)
        exp_curves, exp_meta = load_experimental_curves(processed_root, chem, curve_types)
        print(f"Loaded curves: original={len(old_curves.time_s)}, refined={len(new_curves.time_s)}, experimental={len(exp_curves.time_s)}")

        old_obs, old_keep = encode_curve_set(old_curves, cfg)
        new_obs, new_keep = encode_curve_set(new_curves, cfg)
        exp_obs, exp_keep = encode_curve_set(exp_curves, cfg)
        exp_meta = exp_meta.iloc[exp_keep].reset_index(drop=True)
        exp_meta["observation_index"] = np.arange(len(exp_meta))
        exp_meta_frames.append(exp_meta)
        print(f"Encoded observations: original={len(old_obs)}, refined={len(new_obs)}, experimental={len(exp_obs)}")

        old_duration = normalized_curve_durations(old_curves, old_keep, cfg)
        new_duration = normalized_curve_durations(new_curves, new_keep, cfg)
        exp_duration = normalized_curve_durations(exp_curves, exp_keep, cfg)

        payloads[chem] = (old_obs, new_obs, exp_obs)

        chemistry_output_dir = output_dir / chem
        chemistry_output_dir.mkdir(parents=True, exist_ok=True)

        calibrated_scores_chem, calibrated_summary_chem = calibrated_simulation_support(
            old_obs,
            new_obs,
            exp_obs,
            exp_meta,
            pca_components=args.comparison_pca_components,
            fit_max=args.fit_max,
            reference_n=args.calibration_reference_n,
            control_n=args.calibration_control_n,
            repeats=args.calibration_repeats,
            rng=rng,
        )
        calibrated_score_frames.append(calibrated_scores_chem)
        calibrated_summary_frames.append(calibrated_summary_chem)
        calibrated_scores_chem.to_csv(
            chemistry_output_dir / "calibrated_support_scores.csv", index=False
        )
        calibrated_summary_chem.to_csv(
            chemistry_output_dir / "calibrated_support_summary.csv", index=False
        )

        duration_scores_chem, duration_summary_chem = duration_support_analysis(
            chem, old_duration, new_duration, exp_duration, exp_meta
        )
        duration_score_frames.append(duration_scores_chem)
        duration_summary_frames.append(duration_summary_chem)
        duration_scores_chem.to_csv(
            chemistry_output_dir / "duration_percentiles.csv", index=False
        )
        duration_summary_chem.to_csv(
            chemistry_output_dir / "duration_distribution_summary.csv", index=False
        )

        refined_all = calibrated_summary_chem[
            (calibrated_summary_chem["simulation_version"] == "refined")
            & (calibrated_summary_chem["curve_type"] == "all")
        ]
        if len(refined_all):
            rr = refined_all.iloc[0]
            print(
                f"absolute refined support: median percentile={rr['median_calibrated_percentile']:.1f}, "
                f">95%={100*rr['fraction_exp_above_95pct']:.1f}%, "
                f">99%={100*rr['fraction_exp_above_99pct']:.1f}%"
            )
        duration_pct_chem = build_duration_percentile_summary(duration_scores_chem)
        duration_pct_chem.to_csv(
            chemistry_output_dir / "duration_percentile_summary.csv", index=False
        )
        for _, dr in duration_pct_chem.iterrows():
            print(
                f"duration {dr['curve_type']:11s}: refined central-90% coverage="
                f"{100*dr['refined_fraction_within_05_95']:.1f}%, "
                f"experimental percentile median={dr['refined_median']:.1f}"
            )

        pca_scores_chem, pca_summary_chem = plot_chemistry_pca(
            chem, old_obs, new_obs, exp_obs, exp_meta, chemistry_output_dir,
            rng, args.max_sim_plot,
        )
        pca_score_frames.append(pca_scores_chem)
        pca_summary_frames.append(pca_summary_chem)
        pca_scores_chem.to_csv(chemistry_output_dir / "experimental_ood_scores.csv", index=False)
        pca_summary_chem.to_csv(chemistry_output_dir / "ood_summary.csv", index=False)

        # Primary before/after test: same PCA geometry, same reference-set size,
        # paired experimental observations, and repeated equal-size subsampling.
        matched_scores_chem, matched_summary_chem = matched_old_refined_distances(
            old_obs,
            new_obs,
            exp_obs,
            exp_meta,
            pca_components=args.comparison_pca_components,
            fit_max=args.fit_max,
            reference_n=args.comparison_reference_n,
            repeats=args.comparison_repeats,
            rng=rng,
        )
        matched_score_frames.append(matched_scores_chem)
        matched_summary_frames.append(matched_summary_chem)
        matched_scores_chem.to_csv(
            chemistry_output_dir / "matched_distance_scores.csv", index=False
        )
        matched_summary_chem.to_csv(
            chemistry_output_dir / "matched_distance_summary.csv", index=False
        )
        plot_chemistry_matched_distances(
            chem, matched_summary_chem, chemistry_output_dir
        )

        for _, row in matched_summary_chem[matched_summary_chem["curve_type"] != "all"].iterrows():
            print(
                f"matched {row['curve_type']:11s}: "
                f"new/old={row['median_refined_to_original_ratio']:.3f}, "
                f"closer={100*row['fraction_refined_closer']:.1f}% "
                f"(n={int(row['n_exp'])})"
            )

        chemistry_nn_summary_rows: list[dict[str, Any]] = []
        chemistry_nn_score_frames: list[pd.DataFrame] = []

        for version, sim_obs in [("original", old_obs), ("refined", new_obs)]:
            scores, summ = ood_against_simulation(
                sim_obs,
                exp_obs,
                pca_components=args.pca_components,
                fit_max=args.fit_max,
                control_n=args.control_n,
                nn_reference_n=args.nn_reference_n,
                rng=rng,
            )
            scores.insert(0, "simulation_version", version)
            scores.insert(0, "chemistry", chem)
            scores["cell_id"] = exp_meta["cell_id"].to_numpy()
            scores["curve_type"] = exp_meta["curve_type"].to_numpy()
            scores["source_file"] = exp_meta["source_file"].to_numpy()
            nn_score_frames.append(scores)
            chemistry_nn_score_frames.append(scores.copy())
            row = {"chemistry": chem, "simulation_version": version, **summ}
            nn_summary_rows.append(row)
            chemistry_nn_summary_rows.append(row)
            print(
                f"{version:8s}: median OOD ratio={summ['median_ood_ratio']:.2f}, "
                f">95%={100*summ['fraction_exp_above_95pct']:.1f}%, "
                f">99%={100*summ['fraction_exp_above_99pct']:.1f}%"
            )

        pd.DataFrame(chemistry_nn_summary_rows).to_csv(
            chemistry_output_dir / "nn_ood_summary.csv", index=False
        )
        pd.concat(chemistry_nn_score_frames, ignore_index=True).to_csv(
            chemistry_output_dir / "nn_experimental_ood_scores.csv", index=False
        )
        exp_meta.to_csv(
            chemistry_output_dir / "experimental_curve_inventory.csv", index=False
        )

    # Absolute goodness of fit for the revised simulation set.  This test uses
    # held-out simulated observations as pseudo-experiments, so 5% above the
    # 95th percentile and 1% above the 99th percentile are the in-distribution
    # reference rates.
    calibrated_summary = pd.concat(calibrated_summary_frames, ignore_index=True)
    calibrated_scores = pd.concat(calibrated_score_frames, ignore_index=True)
    calibrated_summary.to_csv(output_dir / "calibrated_support_summary.csv", index=False)
    calibrated_scores.to_csv(output_dir / "calibrated_support_scores.csv", index=False)

    # Full-curve duration support.  For constant-current RPT simulations,
    # t_end/t_typ is directly tied to the delivered capacity fraction, making
    # this a transparent diagnostic of the major prior-refinement change.
    duration_summary = pd.concat(duration_summary_frames, ignore_index=True)
    duration_scores = pd.concat(duration_score_frames, ignore_index=True)
    duration_summary.to_csv(output_dir / "duration_distribution_summary.csv", index=False)
    duration_scores.to_csv(output_dir / "duration_percentiles.csv", index=False)
    duration_percentile_summary = build_duration_percentile_summary(duration_scores)
    duration_percentile_summary.to_csv(
        output_dir / "duration_percentile_summary.csv", index=False
    )

    # Primary report comparison: direct old-vs-refined experimental distances
    # in one shared PCA geometry with matched simulation reference-set sizes.
    matched_summary = pd.concat(matched_summary_frames, ignore_index=True)
    matched_scores = pd.concat(matched_score_frames, ignore_index=True)
    matched_summary.to_csv(output_dir / "matched_distance_summary.csv", index=False)
    matched_scores.to_csv(output_dir / "matched_distance_scores.csv", index=False)
    plot_matched_distance_ratio(matched_summary, output_dir)
    plot_fraction_refined_closer(matched_summary, output_dir)

    # 2-D PCA/KDE support diagnostic corresponding to the plotted contours.
    pca_summary = pd.concat(pca_summary_frames, ignore_index=True)
    pca_scores = pd.concat(pca_score_frames, ignore_index=True)
    pca_summary.to_csv(output_dir / "ood_summary.csv", index=False)
    pca_scores.to_csv(output_dir / "experimental_ood_scores.csv", index=False)

    # Secondary high-dimensional nearest-neighbour diagnostic.
    nn_summary = pd.DataFrame(nn_summary_rows)
    nn_scores = pd.concat(nn_score_frames, ignore_index=True)
    nn_summary.to_csv(output_dir / "nn_ood_summary.csv", index=False)
    nn_scores.to_csv(output_dir / "nn_experimental_ood_scores.csv", index=False)

    exp_meta_all = pd.concat(exp_meta_frames, ignore_index=True)
    exp_meta_all.to_csv(output_dir / "experimental_curve_inventory.csv", index=False)

    wide = pca_summary.pivot(index="chemistry", columns="simulation_version")
    improvements = pd.DataFrame(index=wide.index)
    improvements["frac_outside99_original"] = wide["fraction_exp_outside_99pct"]["original"]
    improvements["frac_outside99_refined"] = wide["fraction_exp_outside_99pct"]["refined"]
    improvements["frac_outside99_reduction"] = (
        improvements["frac_outside99_original"] - improvements["frac_outside99_refined"]
    )
    improvements["frac_outside95_original"] = wide["fraction_exp_outside_95pct"]["original"]
    improvements["frac_outside95_refined"] = wide["fraction_exp_outside_95pct"]["refined"]
    improvements["frac_outside95_reduction"] = (
        improvements["frac_outside95_original"] - improvements["frac_outside95_refined"]
    )
    improvements.reset_index().to_csv(output_dir / "ood_improvement_by_chemistry.csv", index=False)

    if set(chems) == set(CHEMISTRIES):
        plot_common_pca(payloads, output_dir, rng, args.max_sim_plot)

    print(f"\nSaved report outputs to: {output_dir}")


if __name__ == "__main__":
    main()
