#!/usr/bin/env python3
"""
Analyze completed capacity-stratified DFN simulations.

Recommended location:

    project/src/simulation_experiments/
        sample_capacity_stratified_parameters.py
        simulate_capacity_stratified_parameters.py
        analyze_capacity_stratified_simulations.py

The script reads the completed simulation .pt files produced by
simulate_capacity_stratified_parameters.py and combines all selected
chemistries into one analysis workbook.

Primary questions
-----------------
1. Does numerical simulation success depend on analytical capacity stratum?
2. Are "above observed capacity" cells more likely to fail numerically?
3. For successful simulations, how does terminal duration depend on stratum?
4. Does sufficient theoretical inventory actually translate into delivered
   capacity, or are some cells still voltage/polarization limited?
5. Which parameters differ most between successful and failed simulations?
6. Which parameters correlate most strongly with terminal duration?

Important distinction
---------------------
A simulation that terminates early at a voltage event is a SUCCESSFUL
simulation. Numerical/model exceptions are failures.

Therefore:
    success/failure -> numerical robustness
    t_end/t_typ      -> physical/voltage-limited duration

Outputs
-------
Default:
    project/models/simulation_experiments/capacity_stratified/analysis/
        capacity_stratified_simulation_analysis.xlsx
        chemistry_summary.csv
        stratum_summary.csv
        failure_reasons.csv
        delivered_band_transition.csv
        parameter_duration_correlations.csv
        parameter_success_shifts.csv
        per_draw_summary.csv

The workbook contains the same tables as separate sheets.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch


CHEMISTRIES = [
    "25R",
    "HG2",
    "M1A",
    "MJ1",
    "PA",
    "PBC",
    "PD",
    "VTC5A",
    "VTC6",
]

STRATUM_CODE_TO_NAME = {
    0: "below",
    1: "within",
    2: "above",
}

STRATUM_ORDER = ["below", "within", "above"]


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "src" / "simulation" / "parameters").is_dir():
            return parent
    raise RuntimeError(
        "Could not locate project root containing src/simulation/parameters"
    )


PROJECT_ROOT = find_project_root()

DEFAULT_INPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "simulation_experiments"
    / "capacity_stratified"
    / "simulations"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "simulation_experiments"
    / "capacity_stratified"
    / "analysis"
)


def load_torch(path: Path):
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def to_numpy(value, dtype=None):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    else:
        value = np.asarray(value)

    if dtype is not None:
        value = value.astype(dtype)
    return value


def parse_chemistries(text: str) -> list[str]:
    if text.lower() == "all":
        return CHEMISTRIES.copy()

    result = [
        item.strip()
        for item in text.split(",")
        if item.strip()
    ]

    unknown = sorted(set(result) - set(CHEMISTRIES))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown chemistries: {unknown}"
        )

    if not result:
        raise argparse.ArgumentTypeError(
            "No chemistries selected"
        )

    return result


def resolve_simulation_file(
    input_dir: Path,
    chemistry: str,
    tag: str,
) -> Path:
    if tag:
        candidate = (
            input_dir
            / f"capacity_stratified_{chemistry}_simulated_{tag}.pt"
        )
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        return candidate

    exact = (
        input_dir
        / f"capacity_stratified_{chemistry}_simulated.pt"
    )
    if exact.is_file():
        return exact

    candidates = sorted(
        input_dir.glob(
            f"capacity_stratified_{chemistry}_simulated*.pt"
        )
    )

    if not candidates:
        raise FileNotFoundError(
            f"No completed simulation file found for {chemistry} "
            f"in {input_dir}"
        )

    if len(candidates) > 1:
        listing = "\n  ".join(str(p) for p in candidates)
        raise RuntimeError(
            f"Multiple simulation files found for {chemistry}. "
            f"Use --tag to select one:\n  {listing}"
        )

    return candidates[0]


def validate_payload(payload, chemistry: str, path: Path):
    required = {
        "parameter_names",
        "theta",
        "stratum",
        "Q_n_Ah",
        "Q_p_Ah",
        "Q_inventory_Ah",
        "limiting_electrode",
        "success",
        "failure_reason",
        "end_time_s",
        "end_time_over_t_typ",
        "metadata",
    }

    missing = required.difference(payload)
    if missing:
        raise ValueError(
            f"{path}: missing keys {sorted(missing)}"
        )

    theta = to_numpy(payload["theta"])
    if theta.ndim != 2 or theta.shape[1] != 11:
        raise ValueError(
            f"{path}: expected theta shape (N,11), "
            f"found {theta.shape}"
        )

    n = len(theta)
    for key in (
        "stratum",
        "Q_n_Ah",
        "Q_p_Ah",
        "Q_inventory_Ah",
        "limiting_electrode",
        "success",
        "failure_reason",
        "end_time_s",
        "end_time_over_t_typ",
    ):
        if len(payload[key]) != n:
            raise ValueError(
                f"{path}: {key} has length {len(payload[key])}; "
                f"expected {n}"
            )

    meta_chem = payload["metadata"].get("chemistry")
    if meta_chem is not None and str(meta_chem) != chemistry:
        raise ValueError(
            f"{path}: metadata chemistry={meta_chem!r}, "
            f"expected {chemistry!r}"
        )


def normalize_failure_reason(reason: str) -> str:
    """
    Compact the exact simulator error into a stable grouping label.

    The exact original failure string is retained separately in per-draw data.
    """
    text = str(reason or "").strip()
    if not text:
        return ""

    lower = text.lower()

    if "idaklu" in lower or "solver" in lower:
        return "solver"
    if "converg" in lower:
        return "convergence"
    if "maximum number" in lower:
        return "max_iterations"
    if "initial condition" in lower:
        return "initial_condition"
    if "non-finite" in lower or "nonfinite" in lower:
        return "nonfinite"
    if "nan" in lower:
        return "nan"
    if "valueerror" in lower:
        return "ValueError"
    if "runtimeerror" in lower:
        return "RuntimeError"
    if "keyerror" in lower:
        return "KeyError"
    if "typeerror" in lower:
        return "TypeError"

    if ":" in text:
        return text.split(":", 1)[0].strip()[:80]

    return text.splitlines()[0][:80]


def classify_capacity_band(
    capacity: np.ndarray,
    low: float,
    high: float,
) -> np.ndarray:
    result = np.full(
        len(capacity),
        "within",
        dtype=object,
    )
    finite = np.isfinite(capacity)
    result[~finite] = "unavailable"
    result[finite & (capacity < low)] = "below"
    result[finite & (capacity > high)] = "above"
    return result


def safe_quantile(values, q):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    return float(np.quantile(values, q))


def safe_median(values):
    return safe_quantile(values, 0.5)


def load_one_chemistry(
    chemistry: str,
    path: Path,
    very_short_threshold: float,
) -> tuple[pd.DataFrame, dict]:
    payload = load_torch(path)
    validate_payload(payload, chemistry, path)

    parameter_names = list(payload["parameter_names"])
    theta = to_numpy(
        payload["theta"],
        dtype=float,
    )

    stratum_code = to_numpy(
        payload["stratum"],
        dtype=int,
    )
    stratum = np.asarray(
        [
            STRATUM_CODE_TO_NAME.get(
                int(code),
                f"unknown_{int(code)}",
            )
            for code in stratum_code
        ],
        dtype=object,
    )

    q_n = to_numpy(
        payload["Q_n_Ah"],
        dtype=float,
    )
    q_p = to_numpy(
        payload["Q_p_Ah"],
        dtype=float,
    )
    q_inv = to_numpy(
        payload["Q_inventory_Ah"],
        dtype=float,
    )
    limiting = to_numpy(
        payload["limiting_electrode"],
        dtype=int,
    )

    success = to_numpy(
        payload["success"],
        dtype=bool,
    )
    failure_reason = np.asarray(
        payload["failure_reason"],
        dtype=object,
    )
    end_time_s = to_numpy(
        payload["end_time_s"],
        dtype=float,
    )
    end_ratio = to_numpy(
        payload["end_time_over_t_typ"],
        dtype=float,
    )

    metadata = payload.get("metadata", {})
    sampling = metadata.get(
        "sampling_metadata",
        {},
    )

    current_A = float(
        metadata.get(
            "current_A",
            np.nan,
        )
    )

    delivered_Ah = np.full(
        len(theta),
        np.nan,
        dtype=float,
    )
    valid_delivery = (
        success
        & np.isfinite(end_time_s)
        & np.isfinite(current_A)
    )
    delivered_Ah[valid_delivery] = (
        abs(current_A)
        * end_time_s[valid_delivery]
        / 3600.0
    )

    utilization = np.full(
        len(theta),
        np.nan,
        dtype=float,
    )
    utilization_mask = (
        valid_delivery
        & np.isfinite(q_inv)
        & (q_inv > 0)
    )
    utilization[utilization_mask] = (
        delivered_Ah[utilization_mask]
        / q_inv[utilization_mask]
    )

    capacity_low = sampling.get(
        "capacity_low_Ah",
        np.nan,
    )
    capacity_high = sampling.get(
        "capacity_high_Ah",
        np.nan,
    )

    try:
        capacity_low = float(capacity_low)
        capacity_high = float(capacity_high)
    except (TypeError, ValueError):
        capacity_low = np.nan
        capacity_high = np.nan

    if (
        np.isfinite(capacity_low)
        and np.isfinite(capacity_high)
        and capacity_high > capacity_low
    ):
        delivered_band = classify_capacity_band(
            delivered_Ah,
            capacity_low,
            capacity_high,
        )
    else:
        delivered_band = np.full(
            len(theta),
            "unavailable",
            dtype=object,
        )

    frame = pd.DataFrame(
        {
            "chemistry": chemistry,
            "simulation_index": np.arange(
                len(theta),
                dtype=int,
            ),
            "stratum": stratum,
            "Q_n_Ah": q_n,
            "Q_p_Ah": q_p,
            "Q_inventory_Ah": q_inv,
            "limiting_electrode": np.where(
                limiting == 0,
                "negative",
                "positive",
            ),
            "success": success,
            "failure_reason": failure_reason,
            "failure_group": [
                normalize_failure_reason(x)
                for x in failure_reason
            ],
            "end_time_s": end_time_s,
            "end_time_over_t_typ": end_ratio,
            "delivered_capacity_Ah": delivered_Ah,
            "delivered_over_inventory": utilization,
            "delivered_capacity_band": delivered_band,
            "very_short_success": (
                success
                & np.isfinite(end_ratio)
                & (end_ratio < very_short_threshold)
            ),
        }
    )

    for j, name in enumerate(parameter_names):
        frame[f"theta::{name}"] = theta[:, j]

    context = {
        "path": str(path),
        "parameter_names": parameter_names,
        "metadata": metadata,
        "sampling_metadata": sampling,
        "capacity_low_Ah": capacity_low,
        "capacity_high_Ah": capacity_high,
        "prior_low": sampling.get(
            "prior_low",
            None,
        ),
        "prior_high": sampling.get(
            "prior_high",
            None,
        ),
    }

    return frame, context


def chemistry_summary(
    df: pd.DataFrame,
    contexts: dict,
    very_short_threshold: float,
) -> pd.DataFrame:
    rows = []

    for chemistry, group in df.groupby(
        "chemistry",
        sort=False,
    ):
        ctx = contexts[chemistry]
        success = group["success"].to_numpy(dtype=bool)
        ok = group.loc[group["success"]].copy()

        sampling = ctx["sampling_metadata"]
        prior_mass = sampling.get(
            "estimated_original_prior_stratum_mass",
            {},
        )

        row = {
            "chemistry": chemistry,
            "n_attempted": int(len(group)),
            "n_success": int(success.sum()),
            "n_failed": int((~success).sum()),
            "success_fraction": float(success.mean()),
            "very_short_threshold_ttyp": very_short_threshold,
            "very_short_fraction_of_success": (
                float(ok["very_short_success"].mean())
                if len(ok)
                else np.nan
            ),
            "duration_p05_ttyp": safe_quantile(
                ok["end_time_over_t_typ"],
                0.05,
            ),
            "duration_p25_ttyp": safe_quantile(
                ok["end_time_over_t_typ"],
                0.25,
            ),
            "duration_median_ttyp": safe_median(
                ok["end_time_over_t_typ"]
            ),
            "duration_p75_ttyp": safe_quantile(
                ok["end_time_over_t_typ"],
                0.75,
            ),
            "duration_p95_ttyp": safe_quantile(
                ok["end_time_over_t_typ"],
                0.95,
            ),
            "fraction_success_duration_ge_0.90": (
                float(
                    np.mean(
                        ok["end_time_over_t_typ"]
                        >= 0.90
                    )
                )
                if len(ok)
                else np.nan
            ),
            "fraction_success_duration_ge_0.99": (
                float(
                    np.mean(
                        ok["end_time_over_t_typ"]
                        >= 0.99
                    )
                )
                if len(ok)
                else np.nan
            ),
            "fraction_success_duration_ge_1.00": (
                float(
                    np.mean(
                        ok["end_time_over_t_typ"]
                        >= 1.00
                    )
                )
                if len(ok)
                else np.nan
            ),
            "Q_inventory_median_Ah": safe_median(
                group["Q_inventory_Ah"]
            ),
            "delivered_capacity_median_Ah": safe_median(
                ok["delivered_capacity_Ah"]
            ),
            "delivered_over_inventory_median": safe_median(
                ok["delivered_over_inventory"]
            ),
            "observed_capacity_low_Ah": ctx[
                "capacity_low_Ah"
            ],
            "observed_capacity_high_Ah": ctx[
                "capacity_high_Ah"
            ],
            "original_prior_mass_below": prior_mass.get(
                "below",
                np.nan,
            ),
            "original_prior_mass_within": prior_mass.get(
                "within",
                np.nan,
            ),
            "original_prior_mass_above": prior_mass.get(
                "above",
                np.nan,
            ),
            "source_file": ctx["path"],
        }

        # Make the numerical-risk comparison immediately visible.
        by_stratum = {}
        for stratum in STRATUM_ORDER:
            sg = group.loc[group["stratum"].eq(stratum)]
            by_stratum[stratum] = (
                float(sg["success"].mean())
                if len(sg)
                else np.nan
            )
            row[
                f"success_fraction_{stratum}"
            ] = by_stratum[stratum]

        row[
            "success_above_minus_within"
        ] = (
            by_stratum["above"]
            - by_stratum["within"]
            if (
                np.isfinite(by_stratum["above"])
                and np.isfinite(by_stratum["within"])
            )
            else np.nan
        )

        rows.append(row)

    return pd.DataFrame(rows)


def stratum_summary(
    df: pd.DataFrame,
    very_short_threshold: float,
) -> pd.DataFrame:
    rows = []

    grouped = df.groupby(
        ["chemistry", "stratum"],
        sort=False,
    )

    for (chemistry, stratum), group in grouped:
        success = group["success"].to_numpy(dtype=bool)
        ok = group.loc[group["success"]]

        rows.append(
            {
                "chemistry": chemistry,
                "stratum": stratum,
                "n_attempted": int(len(group)),
                "n_success": int(success.sum()),
                "n_failed": int((~success).sum()),
                "success_fraction": float(success.mean()),
                "Q_inventory_p05_Ah": safe_quantile(
                    group["Q_inventory_Ah"],
                    0.05,
                ),
                "Q_inventory_median_Ah": safe_median(
                    group["Q_inventory_Ah"]
                ),
                "Q_inventory_p95_Ah": safe_quantile(
                    group["Q_inventory_Ah"],
                    0.95,
                ),
                "duration_p05_ttyp": safe_quantile(
                    ok["end_time_over_t_typ"],
                    0.05,
                ),
                "duration_median_ttyp": safe_median(
                    ok["end_time_over_t_typ"]
                ),
                "duration_p95_ttyp": safe_quantile(
                    ok["end_time_over_t_typ"],
                    0.95,
                ),
                "fraction_success_duration_ge_0.50": (
                    float(
                        np.mean(
                            ok["end_time_over_t_typ"]
                            >= 0.50
                        )
                    )
                    if len(ok)
                    else np.nan
                ),
                "fraction_success_duration_ge_0.80": (
                    float(
                        np.mean(
                            ok["end_time_over_t_typ"]
                            >= 0.80
                        )
                    )
                    if len(ok)
                    else np.nan
                ),
                "fraction_success_duration_ge_0.90": (
                    float(
                        np.mean(
                            ok["end_time_over_t_typ"]
                            >= 0.90
                        )
                    )
                    if len(ok)
                    else np.nan
                ),
                "fraction_success_duration_ge_0.99": (
                    float(
                        np.mean(
                            ok["end_time_over_t_typ"]
                            >= 0.99
                        )
                    )
                    if len(ok)
                    else np.nan
                ),
                "fraction_success_duration_ge_1.00": (
                    float(
                        np.mean(
                            ok["end_time_over_t_typ"]
                            >= 1.00
                        )
                    )
                    if len(ok)
                    else np.nan
                ),
                "very_short_fraction_of_success": (
                    float(
                        np.mean(
                            ok["end_time_over_t_typ"]
                            < very_short_threshold
                        )
                    )
                    if len(ok)
                    else np.nan
                ),
                "delivered_capacity_p05_Ah": safe_quantile(
                    ok["delivered_capacity_Ah"],
                    0.05,
                ),
                "delivered_capacity_median_Ah": safe_median(
                    ok["delivered_capacity_Ah"]
                ),
                "delivered_capacity_p95_Ah": safe_quantile(
                    ok["delivered_capacity_Ah"],
                    0.95,
                ),
                "delivered_over_inventory_median": safe_median(
                    ok["delivered_over_inventory"]
                ),
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result["stratum"] = pd.Categorical(
            result["stratum"],
            categories=STRATUM_ORDER,
            ordered=True,
        )
        result = result.sort_values(
            ["chemistry", "stratum"]
        ).reset_index(drop=True)
        result["stratum"] = result["stratum"].astype(str)
    return result


def failure_reason_summary(df: pd.DataFrame) -> pd.DataFrame:
    failed = df.loc[~df["success"]].copy()

    if failed.empty:
        return pd.DataFrame(
            columns=[
                "chemistry",
                "stratum",
                "failure_group",
                "failure_reason",
                "count",
                "fraction_of_stratum_failures",
            ]
        )

    rows = []

    grouped = failed.groupby(
        ["chemistry", "stratum"],
        sort=False,
    )

    for (chemistry, stratum), group in grouped:
        total = len(group)
        counts = (
            group.groupby(
                ["failure_group", "failure_reason"],
                dropna=False,
            )
            .size()
            .reset_index(name="count")
            .sort_values(
                "count",
                ascending=False,
            )
        )

        for _, row in counts.iterrows():
            rows.append(
                {
                    "chemistry": chemistry,
                    "stratum": stratum,
                    "failure_group": row[
                        "failure_group"
                    ],
                    "failure_reason": row[
                        "failure_reason"
                    ],
                    "count": int(row["count"]),
                    "fraction_of_stratum_failures": (
                        float(row["count"]) / total
                    ),
                }
            )

    return pd.DataFrame(rows)


def delivered_band_transition(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare analytical inventory stratum to actually delivered capacity band.

    This is especially useful for identifying high-inventory cells that still
    terminate early because of polarization/transport limitations.
    """
    successful = df.loc[df["success"]].copy()

    rows = []

    grouped = successful.groupby(
        ["chemistry", "stratum"],
        sort=False,
    )

    for (chemistry, stratum), group in grouped:
        total = len(group)

        for delivered_band in (
            "below",
            "within",
            "above",
            "unavailable",
        ):
            n = int(
                group[
                    "delivered_capacity_band"
                ].eq(delivered_band).sum()
            )
            rows.append(
                {
                    "chemistry": chemistry,
                    "inventory_stratum": stratum,
                    "delivered_capacity_band": delivered_band,
                    "count": n,
                    "fraction_of_successful_stratum": (
                        n / total
                        if total
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def limiting_electrode_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    grouped = df.groupby(
        [
            "chemistry",
            "stratum",
            "limiting_electrode",
        ],
        sort=False,
    )

    counts = (
        grouped.size()
        .reset_index(name="count")
    )

    for (chemistry, stratum), group in counts.groupby(
        ["chemistry", "stratum"],
        sort=False,
    ):
        total = int(group["count"].sum())

        for _, row in group.iterrows():
            rows.append(
                {
                    "chemistry": chemistry,
                    "stratum": stratum,
                    "limiting_electrode": row[
                        "limiting_electrode"
                    ],
                    "count": int(row["count"]),
                    "fraction": (
                        int(row["count"]) / total
                        if total
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def parameter_duration_correlations(
    df: pd.DataFrame,
    contexts: dict,
) -> pd.DataFrame:
    rows = []

    for chemistry, group in df.groupby(
        "chemistry",
        sort=False,
    ):
        parameter_names = contexts[
            chemistry
        ]["parameter_names"]

        for stratum in ["all", *STRATUM_ORDER]:
            if stratum == "all":
                subset = group.loc[
                    group["success"]
                    & np.isfinite(
                        group["end_time_over_t_typ"]
                    )
                ].copy()
            else:
                subset = group.loc[
                    group["success"]
                    & group["stratum"].eq(stratum)
                    & np.isfinite(
                        group["end_time_over_t_typ"]
                    )
                ].copy()

            for name in parameter_names:
                col = f"theta::{name}"

                if len(subset) < 3:
                    rho = np.nan
                else:
                    x = subset[col]
                    y = subset[
                        "end_time_over_t_typ"
                    ]

                    if (
                        x.nunique(dropna=True) < 2
                        or y.nunique(dropna=True) < 2
                    ):
                        rho = np.nan
                    else:
                        rho = float(
                            x.corr(
                                y,
                                method="spearman",
                            )
                        )

                rows.append(
                    {
                        "chemistry": chemistry,
                        "stratum": stratum,
                        "parameter": name,
                        "n_success": int(len(subset)),
                        "spearman_rho_duration": rho,
                        "abs_spearman_rho": (
                            abs(rho)
                            if np.isfinite(rho)
                            else np.nan
                        ),
                    }
                )

    result = pd.DataFrame(rows)
    return result.sort_values(
        [
            "chemistry",
            "stratum",
            "abs_spearman_rho",
        ],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def parameter_success_shifts(
    df: pd.DataFrame,
    contexts: dict,
) -> pd.DataFrame:
    """
    Compare median parameter values between numerically successful and failed
    simulations. Values are normalized by the original prior width when the
    sampler metadata contains those bounds.
    """
    rows = []

    for chemistry, group in df.groupby(
        "chemistry",
        sort=False,
    ):
        ctx = contexts[chemistry]
        parameter_names = ctx[
            "parameter_names"
        ]

        prior_low = ctx.get(
            "prior_low",
            None,
        )
        prior_high = ctx.get(
            "prior_high",
            None,
        )

        if prior_low is not None:
            prior_low = np.asarray(
                prior_low,
                dtype=float,
            )
        if prior_high is not None:
            prior_high = np.asarray(
                prior_high,
                dtype=float,
            )

        for stratum in ["all", *STRATUM_ORDER]:
            if stratum == "all":
                subset = group
            else:
                subset = group.loc[
                    group["stratum"].eq(stratum)
                ]

            successful = subset.loc[
                subset["success"]
            ]
            failed = subset.loc[
                ~subset["success"]
            ]

            for j, name in enumerate(parameter_names):
                col = f"theta::{name}"

                med_success = safe_median(
                    successful[col]
                )
                med_failed = safe_median(
                    failed[col]
                )

                delta = (
                    med_success - med_failed
                    if (
                        np.isfinite(med_success)
                        and np.isfinite(med_failed)
                    )
                    else np.nan
                )

                normalized_delta = np.nan
                if (
                    np.isfinite(delta)
                    and prior_low is not None
                    and prior_high is not None
                    and j < len(prior_low)
                    and j < len(prior_high)
                ):
                    width = (
                        prior_high[j]
                        - prior_low[j]
                    )
                    if np.isfinite(width) and width > 0:
                        normalized_delta = (
                            delta / width
                        )

                rows.append(
                    {
                        "chemistry": chemistry,
                        "stratum": stratum,
                        "parameter": name,
                        "n_success": int(
                            len(successful)
                        ),
                        "n_failed": int(
                            len(failed)
                        ),
                        "median_success": med_success,
                        "median_failed": med_failed,
                        "success_minus_failure_median": delta,
                        "normalized_shift_prior_width": normalized_delta,
                        "abs_normalized_shift": (
                            abs(normalized_delta)
                            if np.isfinite(
                                normalized_delta
                            )
                            else np.nan
                        ),
                    }
                )

    result = pd.DataFrame(rows)
    return result.sort_values(
        [
            "chemistry",
            "stratum",
            "abs_normalized_shift",
        ],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def write_excel(
    output_path: Path,
    tables: dict[str, pd.DataFrame],
):
    """
    Write a readable workbook. If openpyxl is not installed, raise a clear
    error after the CSV outputs have already been written.
    """
    try:
        from openpyxl.styles import (
            Alignment,
            Font,
            PatternFill,
        )
    except ImportError as error:
        raise RuntimeError(
            "openpyxl is required for the combined XLSX workbook. "
            "The CSV outputs have still been written."
        ) from error

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl",
    ) as writer:
        for sheet_name, table in tables.items():
            table.to_excel(
                writer,
                sheet_name=sheet_name[:31],
                index=False,
            )

        workbook = writer.book

        header_fill = PatternFill(
            "solid",
            fgColor="1F4E78",
        )
        header_font = Font(
            color="FFFFFF",
            bold=True,
        )

        for worksheet in workbook.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = (
                worksheet.dimensions
            )

            for cell in worksheet[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(
                    horizontal="center",
                    vertical="center",
                )

            # Conservative width sizing.
            for column_cells in worksheet.columns:
                letter = column_cells[0].column_letter
                max_len = 0

                for cell in column_cells[:200]:
                    value = cell.value
                    if value is not None:
                        max_len = max(
                            max_len,
                            len(str(value)),
                        )

                worksheet.column_dimensions[
                    letter
                ].width = min(
                    max(max_len + 2, 10),
                    45,
                )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze completed capacity-stratified battery simulations."
        )
    )

    parser.add_argument(
        "--chemistries",
        type=parse_chemistries,
        default=CHEMISTRIES.copy(),
        help=(
            "Comma-separated chemistry list or 'all'. "
            "Default: all."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help=(
            "Optional simulation tag if files are named "
            "capacity_stratified_<CHEM>_simulated_<tag>.pt"
        ),
    )
    parser.add_argument(
        "--very-short-threshold",
        type=float,
        default=0.10,
        help=(
            "Successful simulations below this t_end/t_typ are flagged "
            "as very short (default: 0.10)."
        ),
    )
    parser.add_argument(
        "--no-per-draw-csv",
        action="store_true",
        help=(
            "Do not write the large combined per-draw CSV. "
            "The per_draw workbook sheet is still written."
        ),
    )

    args = parser.parse_args()

    if args.very_short_threshold < 0:
        parser.error(
            "--very-short-threshold must be >= 0"
        )

    if args.tag and not all(
        c.isalnum() or c in "-_"
        for c in args.tag
    ):
        parser.error(
            "--tag may contain only letters, numbers, '-' and '_'"
        )

    return args


def main():
    args = parse_args()

    input_dir = args.input_dir.expanduser()
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_draws = []
    contexts = {}
    source_rows = []

    print("=" * 80)
    print("Capacity-stratified simulation analysis")
    print("=" * 80)

    for chemistry in args.chemistries:
        path = resolve_simulation_file(
            input_dir,
            chemistry,
            args.tag,
        )

        print(
            f"[{chemistry}] {path.name}",
            flush=True,
        )

        frame, context = load_one_chemistry(
            chemistry,
            path,
            args.very_short_threshold,
        )

        all_draws.append(frame)
        contexts[chemistry] = context

        source_rows.append(
            {
                "chemistry": chemistry,
                "simulation_file": str(path),
                "n_draws": int(len(frame)),
                "capacity_low_Ah": context[
                    "capacity_low_Ah"
                ],
                "capacity_high_Ah": context[
                    "capacity_high_Ah"
                ],
            }
        )

        success_fraction = float(
            frame["success"].mean()
        )
        above = frame.loc[
            frame["stratum"].eq("above")
        ]
        above_success = (
            float(above["success"].mean())
            if len(above)
            else np.nan
        )

        print(
            f"  success={success_fraction:.2%}; "
            f"above-stratum success="
            f"{above_success:.2%}"
            if np.isfinite(above_success)
            else f"  success={success_fraction:.2%}",
            flush=True,
        )

    draws = pd.concat(
        all_draws,
        ignore_index=True,
    )

    chem_summary = chemistry_summary(
        draws,
        contexts,
        args.very_short_threshold,
    )
    strata = stratum_summary(
        draws,
        args.very_short_threshold,
    )
    failures = failure_reason_summary(draws)
    transitions = delivered_band_transition(draws)
    limiting = limiting_electrode_summary(draws)
    duration_corr = parameter_duration_correlations(
        draws,
        contexts,
    )
    success_shift = parameter_success_shifts(
        draws,
        contexts,
    )
    sources = pd.DataFrame(source_rows)

    tables = {
        "chemistry_summary": chem_summary,
        "stratum_summary": strata,
        "failure_reasons": failures,
        "capacity_transition": transitions,
        "limiting_electrode": limiting,
        "parameter_duration": duration_corr,
        "parameter_success": success_shift,
        "per_draw": draws,
        "source_files": sources,
    }

    suffix = f"_{args.tag}" if args.tag else ""
    workbook_path = (
        output_dir
        / f"capacity_stratified_simulation_analysis{suffix}.xlsx"
    )

    csv_tables = {
        "chemistry_summary": chem_summary,
        "stratum_summary": strata,
        "failure_reasons": failures,
        "delivered_band_transition": transitions,
        "limiting_electrode": limiting,
        "parameter_duration_correlations": duration_corr,
        "parameter_success_shifts": success_shift,
        "source_files": sources,
    }

    for name, table in csv_tables.items():
        table.to_csv(
            output_dir / f"{name}{suffix}.csv",
            index=False,
        )

    if not args.no_per_draw_csv:
        draws.to_csv(
            output_dir
            / f"per_draw_summary{suffix}.csv",
            index=False,
        )

    write_excel(
        workbook_path,
        tables,
    )

    metadata = {
        "chemistries": args.chemistries,
        "very_short_threshold_ttyp": (
            args.very_short_threshold
        ),
        "input_dir": str(input_dir),
        "output_workbook": str(workbook_path),
        "definitions": {
            "numerical_success": (
                "Simulator returned a usable PyBaMM solution. "
                "Early voltage-event termination still counts as success."
            ),
            "duration": (
                "Terminal solution time divided by chemistry-specific t_typ."
            ),
            "delivered_capacity_Ah": (
                "abs(constant current) * terminal time / 3600."
            ),
            "delivered_over_inventory": (
                "Delivered capacity divided by analytical "
                "Q_inventory=min(Q_n,Q_p)."
            ),
        },
    }

    metadata_path = (
        output_dir
        / f"capacity_stratified_simulation_analysis{suffix}.json"
    )
    with metadata_path.open("w") as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
        )

    print()
    print("=" * 80)
    print("Analysis complete")
    print("=" * 80)
    print(
        chem_summary[
            [
                "chemistry",
                "n_attempted",
                "success_fraction",
                "success_fraction_below",
                "success_fraction_within",
                "success_fraction_above",
                "duration_median_ttyp",
                "fraction_success_duration_ge_1.00",
            ]
        ].to_string(index=False)
    )
    print()
    print(f"Workbook: {workbook_path}")
    print(f"CSV/JSON outputs: {output_dir}")


if __name__ == "__main__":
    main()
