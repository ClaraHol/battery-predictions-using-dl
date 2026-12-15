from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import OracleConfig


# Canonical 14 physical features used by the released downstream predictor.
FEATURE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("D_s_n", ("D_s_n [m2/s]_feature", "D_s_n_feature")),
    ("D_s_p", ("D_s_p [m2/s]_feature", "D_s_p_feature")),
    ("k_n", ("k_n [(A/m2)(mol/m3)^(-1.5)]_feature", "k_n_feature")),
    ("k_p", ("k_p [(A/m2)(mol/m3)^(-1.5)]_feature", "k_p_feature")),
    ("D_e", ("D_e_feature",)),
    ("sigma_e", ("sigma_e [S/m]_feature", "sigma_e_feature")),
    ("R_f", ("R_f [ohm*m^2]_feature", "R_f_feature")),
    ("eps_s_n", ("eps_s_n_feature",)),
    ("eps_s_p", ("eps_s_p_feature",)),
    ("theta_h_n", ("theta_h_n_feature",)),
    ("theta_l_n", ("theta_l_n_feature",)),
    ("theta_h_p", ("theta_h_p_feature",)),
    ("theta_l_p", ("theta_l_p_feature",)),
    ("theta_off", ("theta_off_feature",)),
)

POUCH_MODEL_CHEMISTRIES = {"PA", "PBC", "PD"}


@dataclass
class ConditionCluster:
    coordinate: np.ndarray
    rows: pd.DataFrame


def _pick_feature_columns(columns: Iterable[str]) -> list[str]:
    available = set(columns)
    picked: list[str] = []
    missing: list[str] = []
    for canonical, aliases in FEATURE_ALIASES:
        match = next((name for name in aliases if name in available), None)
        if match is None:
            missing.append(canonical)
        else:
            picked.append(match)
    if missing:
        raise ValueError(f"Missing canonical Oracle features: {missing}")
    return picked


def _first_available(columns: Iterable[str], candidates: Sequence[str]) -> str | None:
    available = set(columns)
    return next((c for c in candidates if c in available), None)


def _round_temperature(values: pd.Series, step: float) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    # +1e-9 matches the released handling of exact half-step temperatures.
    rounded = step * np.round((numeric + 1e-9) / step)
    rounded = pd.Series(rounded, index=values.index, dtype=float)
    rounded.loc[np.isclose(rounded, -5.0)] = 5.0
    return rounded


def _round_rate(values: pd.Series, step: float) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return pd.Series(step * np.round((numeric + 1e-9) / step), index=values.index)


def _derive_evaluation_group(
    df: pd.DataFrame,
    source_col: str,
) -> pd.Series:
    """Create evaluation groups from cell design/batch + rounded conditions.

    This deliberately does not reference the paper's fixed 123-cell lookup.
    Missing cells therefore simply reduce group membership rather than
    invalidating the mapping.
    """
    return (
        df[source_col].astype(str)
        + "|T=" + df["condition_temperature_C"].map(lambda x: f"{x:g}")
        + "|Cc=" + df["condition_charge_c_rate"].map(lambda x: f"{x:g}")
        + "|Cd=" + df["condition_discharge_c_rate"].map(lambda x: f"{x:g}")
    )


def prepare_oracle_table(
    inference_csv: str | Path,
    config: OracleConfig,
    *,
    temperature_col: str = "temperature_C",
    charge_rate_col: str = "charge_c_rate",
    discharge_rate_col: str = "discharge_c_rate",
    target_col: str = "cycle_life_efc",
    censored_col: str = "cycle_life_censored",
    explicit_group_col: str | None = None,
) -> pd.DataFrame:
    """Convert two-stage inference output into one row per cell.

    Released-code feature layout is preserved:
        first 14 = EFC50 physical features
        next 14  = abs(EFC50 - EFC0)
    """
    config.validate()
    df = pd.read_csv(inference_csv)

    required = {"cell_id", "curve_type", temperature_col, charge_rate_col, discharge_rate_col, target_col}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Inference file is missing required columns: {missing}")

    feature_cols = _pick_feature_columns(df.columns)
    df = df.copy()
    df["curve_type"] = df["curve_type"].astype(str).str.lower()

    duplicates = df.duplicated(["cell_id", "curve_type"], keep=False)
    if duplicates.any():
        bad = df.loc[duplicates, ["cell_id", "curve_type"]].head(20)
        raise ValueError(f"Duplicate cell/stage rows found:\n{bad.to_string(index=False)}")

    by_stage = {stage: part.set_index("cell_id") for stage, part in df.groupby("curve_type", sort=False)}
    if "efc0" not in by_stage or "efc50" not in by_stage:
        raise ValueError("Expected both curve_type='efc0' and curve_type='efc50'")

    common = by_stage["efc0"].index.intersection(by_stage["efc50"].index)
    if len(common) == 0:
        raise ValueError("No cells have paired EFC0/EFC50 inference rows")

    f0 = by_stage["efc0"].loc[common, feature_cols].apply(pd.to_numeric, errors="coerce")
    f50 = by_stage["efc50"].loc[common, feature_cols].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(f0.to_numpy(dtype=float)).all() or not np.isfinite(f50.to_numpy(dtype=float)).all():
        raise ValueError("NaN/Inf in canonical physical feature columns")

    meta = by_stage["efc0"].loc[common].copy()
    out = pd.DataFrame(index=common)
    out.index.name = "cell_id"

    canonical_names = [name for name, _ in FEATURE_ALIASES]
    for j, name in enumerate(canonical_names):
        out[f"f50_{name}"] = f50.iloc[:, j].to_numpy(dtype=float)
        out[f"delta_abs_{name}"] = np.abs(
            f50.iloc[:, j].to_numpy(dtype=float) - f0.iloc[:, j].to_numpy(dtype=float)
        )

    # Interleave layout into released-code order: all f50, then all deltas.
    ordered_features = [f"f50_{n}" for n in canonical_names] + [f"delta_abs_{n}" for n in canonical_names]

    # Attach metadata in one concat to avoid fragmenting the DataFrame.
    meta_attach = meta.reset_index(drop=True).copy()
    meta_attach.index = out.index
    duplicate_meta = [c for c in meta_attach.columns if c in out.columns]
    if duplicate_meta:
        meta_attach = meta_attach.drop(columns=duplicate_meta)
    out = pd.concat([out, meta_attach], axis=1)

    out[target_col] = pd.to_numeric(meta[target_col], errors="coerce").to_numpy()
    out["condition_temperature_C"] = _round_temperature(meta[temperature_col], config.condition_temperature_step_c).to_numpy()
    out["condition_charge_c_rate"] = _round_rate(meta[charge_rate_col], config.condition_rate_step).to_numpy()
    out["condition_discharge_c_rate"] = _round_rate(meta[discharge_rate_col], config.condition_rate_step).to_numpy()

    if "chemistry" not in out.columns:
        raise ValueError("Inference file must contain chemistry")
    out["split"] = np.where(out["chemistry"].astype(str).isin(POUCH_MODEL_CHEMISTRIES), "test", "train")

    # Prefer the most specific intrinsic pouch identity available.
    identity_col = _first_available(out.columns, ("cell_type", "source_chemistry", "chemistry"))
    if explicit_group_col is not None:
        if explicit_group_col not in out.columns:
            raise ValueError(f"explicit_group_col={explicit_group_col!r} not present")
        out["evaluation_group"] = out[explicit_group_col].astype(str)
    else:
        out["evaluation_group"] = _derive_evaluation_group(out, identity_col)

    # Apply label/censor validity once. Operating-condition exclusions are
    # applied in cluster construction, matching the released organization.
    valid = np.isfinite(pd.to_numeric(out[target_col], errors="coerce").to_numpy(dtype=float))
    valid &= pd.to_numeric(out[target_col], errors="coerce").to_numpy(dtype=float) >= config.life_min_efc
    if config.drop_censored and censored_col in out.columns:
        cens = out[censored_col]
        if cens.dtype == bool:
            cens_bool = cens.to_numpy()
        else:
            cens_bool = cens.astype(str).str.lower().isin({"true", "1", "yes"}).to_numpy()
        valid &= ~cens_bool
    out = out.loc[valid].copy()

    condition_cols = ["condition_temperature_C", "condition_charge_c_rate", "condition_discharge_c_rate"]
    if not np.isfinite(out[condition_cols].to_numpy(dtype=float)).all():
        bad = out.loc[~np.isfinite(out[condition_cols]).all(axis=1), condition_cols].head(20)
        raise ValueError(f"Non-finite operating conditions:\n{bad}")

    # Preserve a stable feature list for downstream code.
    out.attrs["feature_columns"] = ordered_features
    out.attrs["target_column"] = target_col
    return out.reset_index()


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("f50_")]
    deltas = [c for c in df.columns if c.startswith("delta_abs_")]
    if len(cols) != 14 or len(deltas) != 14:
        raise ValueError(f"Expected 14 f50 + 14 delta features, found {len(cols)} + {len(deltas)}")
    canonical = [name for name, _ in FEATURE_ALIASES]
    return [f"f50_{n}" for n in canonical] + [f"delta_abs_{n}" for n in canonical]


def _temperature_mask(values: np.ndarray, target: float, training: bool, overlap: bool) -> np.ndarray:
    if training and overlap and np.isclose(target, 30.0):
        return np.isin(values, [30.0, 35.0])
    if training and overlap and np.isclose(target, 40.0):
        return np.isin(values, [40.0, 45.0])
    return np.isclose(values, target)


def _oracle_public_family(df: pd.DataFrame) -> pd.Series:
    if "source_family" in df.columns:
        raw = df["source_family"].astype(str)
        # v3 source_family values may already be specific enough; fall back to
        # chemistry mapping for anything unrecognized.
        upper = raw.str.upper()
    else:
        upper = pd.Series("", index=df.index)
    chemistry = df["chemistry"].astype(str).str.upper()
    mapped = pd.Series(index=df.index, dtype=object)
    mapped.loc[chemistry.eq("25R")] = "TONGJI"
    mapped.loc[chemistry.isin(["M1A", "HG2"])] = "SNL"
    mapped.loc[chemistry.eq("MJ1")] = "ELT"
    mapped.loc[chemistry.eq("VTC5A")] = "TUM"
    mapped.loc[chemistry.eq("VTC6")] = "CMU"
    return mapped.fillna(upper)


def build_condition_clusters(
    df: pd.DataFrame,
    config: OracleConfig,
    *,
    mode: str,
) -> list[ConditionCluster]:
    """Cluster cells by rounded (temperature, charge C, discharge C).

    Modes reproduce the released case-1 source structure:

    ``train_cv``
        Public cells are pooled before clustering, with 30/35 and 40/45
        training-temperature overlap and zero/>10C filtering.
    ``validation``
        Public validation cells are pooled, use exact temperature bins, and
        remove zero-rate cells (the released validation code does not apply the
        >10C discharge filter to validation rows).
    ``train_final``
        Final public training clusters are constructed separately for the five
        released source families: TONGJI, SNL, ELT, TUM and CMU. TUM/VTC5A
        retains the released source-code quirk where rate exclusions are not
        applied in the final case-1 preparation.
    ``test``
        Final pouch cells use exact temperature bins and no rate-based deletion.
    """
    if mode not in {"train_cv", "validation", "train_final", "test"}:
        raise ValueError("mode must be train_cv, validation, train_final, or test")

    feats = feature_columns(df)
    target = df.attrs.get("target_column", "cycle_life_efc")
    clusters: list[ConditionCluster] = []
    training = mode in {"train_cv", "train_final"}
    temperature_grid = np.array([5, 15, 20, 25, 30, 35, 40, 45, 50], dtype=float)

    if mode == "train_final":
        work = df.copy()
        work["_oracle_family"] = _oracle_public_family(work)
        family_parts = [
            (family, work.loc[work["_oracle_family"].eq(family)].copy())
            for family in ("TONGJI", "SNL", "ELT", "TUM", "CMU")
        ]
        family_parts = [(family, part) for family, part in family_parts if not part.empty]
    else:
        family_parts = [("POOLED", df.copy())]

    for family, family_df in family_parts:
        temp = family_df["condition_temperature_C"].to_numpy(dtype=float)
        for t in temperature_grid:
            mask_t = _temperature_mask(temp, t, training=training, overlap=config.training_temperature_overlap)
            part = family_df.loc[mask_t].copy()
            if part.empty:
                continue

            cc = part["condition_charge_c_rate"].to_numpy(dtype=float)
            cd = part["condition_discharge_c_rate"].to_numpy(dtype=float)
            if mode == "train_cv":
                keep = (np.abs(cc) >= 1e-3) & (np.abs(cd) >= 1e-3) & (np.abs(cd) <= config.max_discharge_c_rate)
                part = part.loc[keep].copy()
            elif mode == "validation":
                keep = (np.abs(cc) >= 1e-3) & (np.abs(cd) >= 1e-3)
                part = part.loc[keep].copy()
            elif mode == "train_final" and family != "TUM":
                keep = (np.abs(cc) >= 1e-3) & (np.abs(cd) >= 1e-3) & (np.abs(cd) <= config.max_discharge_c_rate)
                part = part.loc[keep].copy()
            # TUM final training and final pouch test retain all rounded rates.

            if part.empty:
                continue

            for (charge, discharge), group in part.groupby(
                ["condition_charge_c_rate", "condition_discharge_c_rate"], sort=True
            ):
                keep_cols = ["cell_id", *feats, target, "evaluation_group"]
                for extra in ("chemistry", "source_chemistry", "source_family", "cell_type", "production_batch"):
                    if extra in group.columns and extra not in keep_cols:
                        keep_cols.append(extra)
                rows = group[keep_cols].copy()
                rows["condition_temperature_C"] = float(t)
                rows["condition_charge_c_rate"] = float(charge)
                rows["condition_discharge_c_rate"] = float(discharge)
                rows["oracle_source_family"] = family
                clusters.append(
                    ConditionCluster(
                        coordinate=np.array([float(t), float(charge), float(discharge)], dtype=float),
                        rows=rows,
                    )
                )

    # The released code sorts only by temperature, preserving insertion order
    # among same-temperature source-family clusters. Sorting by full coordinate
    # is mathematically equivalent for SVR fitting, but temperature-only better
    # mirrors the source.
    clusters.sort(key=lambda c: c.coordinate[0])
    return clusters


def copy_clusters(clusters: Sequence[ConditionCluster]) -> list[ConditionCluster]:
    return [ConditionCluster(c.coordinate.copy(), c.rows.copy(deep=True)) for c in clusters]
