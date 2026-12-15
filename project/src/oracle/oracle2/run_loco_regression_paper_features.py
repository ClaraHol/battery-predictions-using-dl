"""Leave-one-chemistry-out regression using the ORIGINAL PAPER feature arrays.

This is the paper-feature analogue of the project's simple LOCO regression test.
It deliberately does NOT reproduce the paper's Oracle. Instead, it asks whether
its released physical features support a chemistry-independent lifetime mapping
under the same simple regression idea used for the MLP/NSF diagnostic.

Expected paper array layout (from the released preprocessing code):
    columns 0:14   = 14 physical/SBI features
    column 56      = temperature mean [degC]
    58,60,62,64    = charge-operation mean C-rates
    66,68,70,72    = discharge-operation mean C-rates
    EFC0 column 74 = lifetime label [EFC]

The EFC50 arrays contain 74 feature columns and no lifetime label.
Rows in EFC0/EFC50 arrays are assumed to be aligned, as in the released code.

Outputs include both ordinary LOCO metrics and a DIAGNOSTIC-ONLY held-out
chemistry intercept correction. The latter uses held-out labels and is NOT a
valid zero-shot predictor; it is only for decomposing chemistry-level scale
error from within-chemistry predictive information.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


# =============================================================================
# EDITABLE CONSTANTS
# =============================================================================

DATA_DIR = Path("/work3/claho/battery_datasets/pouch_cells/raw_feature_data")
OUT_DIR = Path(
    "/work3/s214728/battery-predictions/models/oracle2/"
    "loco_regression_paper_features"
)

# The released paper preprocessing removes public cells with lifetime < 70 EFC.
# Set to 0.0 to benchmark every row in the released arrays instead.
MIN_LIFETIME_EFC = 70.0

# Mirrors the simple regression setup used in the current LOCO branch.
L1_RATIOS = [0.05, 0.25, 0.50, 0.75, 0.95]
ALPHAS = np.logspace(-3, 0.7, 25)  # 0.001 ... ~5.01
CV_FOLDS = 5
MAX_ITER = 100_000
N_JOBS = 1  # lightweight job; avoids oversubscribing shared HPC nodes

# Used only for the condition-containing feature sets. Physics-only results are
# completely unaffected by this switch. True mirrors the paper preprocessing.
PAPER_STYLE_CONDITION_ROUNDING = True

CHEMISTRY_FILES = {
    "25R": ("data_25r_efc0.npy", "data_25r_efc50.npy"),
    "HG2": ("data_hg2_efc0.npy", "data_hg2_efc50.npy"),
    "M1A": ("data_m1a_efc0.npy", "data_m1a_efc50.npy"),
    "MJ1": ("data_mj1_efc0.npy", "data_mj1_efc50.npy"),
    "VTC5A": ("data_vtc5a_efc0.npy", "data_vtc5a_efc50.npy"),
    "VTC6": ("data_vtc6_efc0.npy", "data_vtc6_efc50.npy"),
}

FEATURE_SETS = [
    "constant_baseline",
    "efc50",
    "abs_change",
    "physics_full",
    "condition_only",
    "physics_full_plus_condition",
]


# =============================================================================
# DATA LOADING
# =============================================================================

def _nonzero_row_mean(x: np.ndarray, fallback: float = 0.5) -> np.ndarray:
    """Mean of non-zero entries in each row, with a safe fallback."""
    masked = np.where(np.abs(x) > 1e-12, x, np.nan)
    with np.errstate(all="ignore"):
        out = np.nanmean(masked, axis=1)
    out = np.where(np.isfinite(out), out, fallback)
    return out


def extract_conditions(efc0: np.ndarray) -> np.ndarray:
    """Return [temperature, charge_C, discharge_C] from paper raw features."""
    temperature = efc0[:, 56].astype(float).copy()
    charge_c = _nonzero_row_mean(efc0[:, [58, 60, 62, 64]])
    discharge_c = _nonzero_row_mean(efc0[:, [66, 68, 70, 72]])

    if PAPER_STYLE_CONDITION_ROUNDING:
        temperature = 5.0 * np.round((temperature + 1e-9) / 5.0)
        charge_c = 0.5 * np.round((charge_c + 1e-9) / 0.5)
        discharge_c = 0.5 * np.round((discharge_c + 1e-9) / 0.5)
        charge_c[charge_c == 0] = 0.5
        discharge_c[discharge_c == 0] = 0.5

    return np.column_stack([temperature, charge_c, discharge_c])


def load_paper_dataset() -> pd.DataFrame:
    rows = []

    for chemistry, (f0_name, f50_name) in CHEMISTRY_FILES.items():
        f0_path = DATA_DIR / f0_name
        f50_path = DATA_DIR / f50_name
        if not f0_path.exists():
            raise FileNotFoundError(f"Missing {f0_path}")
        if not f50_path.exists():
            raise FileNotFoundError(f"Missing {f50_path}")

        efc0 = np.load(f0_path)
        efc50 = np.load(f50_path)

        if efc0.ndim != 2 or efc50.ndim != 2:
            raise ValueError(f"{chemistry}: expected 2-D arrays")
        if efc0.shape[0] != efc50.shape[0]:
            raise ValueError(
                f"{chemistry}: row mismatch: EFC0={efc0.shape}, EFC50={efc50.shape}"
            )
        if efc0.shape[1] < 75:
            raise ValueError(f"{chemistry}: EFC0 needs >=75 columns, got {efc0.shape}")
        if efc50.shape[1] < 74:
            raise ValueError(f"{chemistry}: EFC50 needs >=74 columns, got {efc50.shape}")

        physics0 = efc0[:, :14].astype(float)
        physics50 = efc50[:, :14].astype(float)
        abs_change = np.abs(physics50 - physics0)
        conditions = extract_conditions(efc0)
        lifetime = efc0[:, 74].astype(float)

        finite = (
            np.isfinite(physics0).all(axis=1)
            & np.isfinite(physics50).all(axis=1)
            & np.isfinite(conditions).all(axis=1)
            & np.isfinite(lifetime)
            & (lifetime > 0)
        )
        if MIN_LIFETIME_EFC > 0:
            finite &= lifetime >= MIN_LIFETIME_EFC

        for i in np.flatnonzero(finite):
            rows.append(
                {
                    "cell_id": f"PAPER_{chemistry}_{i:03d}",
                    "paper_row_index": int(i),
                    "chemistry": chemistry,
                    "cycle_life_efc": float(lifetime[i]),
                    "efc50": physics50[i],
                    "abs_change": abs_change[i],
                    "physics_full": np.concatenate([physics50[i], abs_change[i]]),
                    "condition_only": conditions[i],
                    "physics_full_plus_condition": np.concatenate(
                        [physics50[i], abs_change[i], conditions[i]]
                    ),
                }
            )

    if not rows:
        raise RuntimeError("No usable rows were loaded")

    return pd.DataFrame(rows)


# =============================================================================
# METRICS
# =============================================================================

def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.allclose(y_true, y_true[0]) or np.allclose(y_pred, y_pred[0]):
        return np.nan
    return float(spearmanr(y_true, y_pred).statistic)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs(y_pred - y_true) / y_true

    log_true = np.log(y_true)
    log_pred = np.log(np.clip(y_pred, 1e-12, None))

    return {
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "mae_efc": float(mean_absolute_error(y_true, y_pred)),
        "rmse_efc": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2_raw": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan,
        "r2_log": float(r2_score(log_true, log_pred)) if len(y_true) >= 2 else np.nan,
        "spearman": safe_spearman(y_true, y_pred),
    }


def add_prefix(d: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}{k}": v for k, v in d.items()}


# =============================================================================
# LOCO REGRESSION
# =============================================================================

def stack_feature(df: pd.DataFrame, feature_set: str) -> np.ndarray:
    return np.vstack(df[feature_set].to_numpy())


def fit_predict_feature(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_set: str,
) -> tuple[np.ndarray, dict[str, float]]:
    y_train = train_df["cycle_life_efc"].to_numpy(float)

    if feature_set == "constant_baseline":
        pred = np.full(len(test_df), np.exp(np.mean(np.log(y_train))))
        return pred, {"alpha": np.nan, "l1_ratio": np.nan}

    X_train = stack_feature(train_df, feature_set)
    X_test = stack_feature(test_df, feature_set)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Integer cv reproduces sklearn's ordinary deterministic KFold behavior.
    cv = min(CV_FOLDS, len(train_df))
    model = ElasticNetCV(
        l1_ratio=L1_RATIOS,
        alphas=ALPHAS,
        cv=cv,
        max_iter=MAX_ITER,
        n_jobs=N_JOBS,
    )
    model.fit(X_train_s, np.log(y_train))

    pred_log = model.predict(X_test_s)
    pred = np.exp(pred_log)
    hyper = {
        "alpha": float(model.alpha_),
        "l1_ratio": float(model.l1_ratio_),
        "n_iter": float(np.max(np.atleast_1d(model.n_iter_))),
    }
    return pred, hyper


def run_loco(df: pd.DataFrame):
    summary_rows = []
    cell_rows = []
    hyper_rows = []
    scale_rows = []

    chemistries = list(CHEMISTRY_FILES)

    for held_out in chemistries:
        train_df = df[df["chemistry"] != held_out].reset_index(drop=True)
        test_df = df[df["chemistry"] == held_out].reset_index(drop=True)
        if test_df.empty:
            raise RuntimeError(f"No test rows for {held_out}")

        y_true = test_df["cycle_life_efc"].to_numpy(float)

        print(
            f"\n=== Hold out {held_out}: train={len(train_df)}, test={len(test_df)} ===",
            flush=True,
        )

        for feature_set in FEATURE_SETS:
            y_pred, hyper = fit_predict_feature(train_df, test_df, feature_set)
            metrics = regression_metrics(y_true, y_pred)

            summary_rows.append(
                {
                    "inference_source": "PAPER",
                    "held_out_chemistry": held_out,
                    "feature_set": feature_set,
                    "n_train": len(train_df),
                    "n_test": len(test_df),
                    **metrics,
                }
            )
            hyper_rows.append(
                {
                    "inference_source": "PAPER",
                    "held_out_chemistry": held_out,
                    "feature_set": feature_set,
                    **hyper,
                }
            )

            pred_log = np.log(np.clip(y_pred, 1e-12, None))
            true_log = np.log(y_true)
            log_residual = true_log - pred_log

            # Diagnostic only: best single held-out chemistry log intercept.
            optimal_log_offset = float(np.mean(log_residual))
            scale = float(np.exp(optimal_log_offset))
            corrected_pred = y_pred * scale
            corrected_metrics = regression_metrics(y_true, corrected_pred)

            log_mse = float(np.mean(log_residual**2))
            frac_scale = (
                float(optimal_log_offset**2 / log_mse) if log_mse > 0 else np.nan
            )
            centered_rmse_log = float(
                np.sqrt(np.mean((log_residual - optimal_log_offset) ** 2))
            )

            chemistry_constant = np.full(
                len(y_true), np.exp(np.mean(np.log(y_true))), dtype=float
            )
            constant_metrics = regression_metrics(y_true, chemistry_constant)

            scale_rows.append(
                {
                    "inference_source": "PAPER",
                    "held_out_chemistry": held_out,
                    "feature_set": feature_set,
                    "n_test": len(test_df),
                    "true_geometric_mean_efc": float(np.exp(np.mean(true_log))),
                    "predicted_geometric_mean_efc": float(np.exp(np.mean(pred_log))),
                    "optimal_log_offset": optimal_log_offset,
                    "optimal_multiplicative_scale": scale,
                    "raw_log_residual_mean": float(np.mean(log_residual)),
                    "raw_log_residual_sd": float(np.std(log_residual, ddof=1))
                    if len(log_residual) > 1
                    else 0.0,
                    "fraction_log_mse_from_scale_offset": frac_scale,
                    "centered_rmse_log": centered_rmse_log,
                    **add_prefix(metrics, "raw_"),
                    **add_prefix(corrected_metrics, "scale_corrected_"),
                    "chemistry_constant_mape": constant_metrics["mape"],
                    "chemistry_constant_mdape": constant_metrics["mdape"],
                    "chemistry_constant_rmse_efc": constant_metrics["rmse_efc"],
                }
            )

            for j, row in test_df.iterrows():
                cell_rows.append(
                    {
                        "inference_source": "PAPER",
                        "held_out_chemistry": held_out,
                        "feature_set": feature_set,
                        "cell_id": row["cell_id"],
                        "paper_row_index": int(row["paper_row_index"]),
                        "chemistry": row["chemistry"],
                        "cycle_life_efc": float(row["cycle_life_efc"]),
                        "true_efc": float(y_true[j]),
                        "predicted_efc": float(y_pred[j]),
                        "predicted_log_efc": float(pred_log[j]),
                        "absolute_error_efc": float(abs(y_pred[j] - y_true[j])),
                        "absolute_percentage_error": float(
                            abs(y_pred[j] - y_true[j]) / y_true[j]
                        ),
                        "optimal_log_offset": optimal_log_offset,
                        "optimal_multiplicative_scale": scale,
                        "scale_corrected_predicted_efc": float(corrected_pred[j]),
                        "raw_log_error": float(log_residual[j]),
                        "scale_corrected_log_error": float(
                            true_log[j] - np.log(corrected_pred[j])
                        ),
                        "scale_corrected_absolute_percentage_error": float(
                            abs(corrected_pred[j] - y_true[j]) / y_true[j]
                        ),
                    }
                )

            print(
                f"  {feature_set:28s} "
                f"raw MAPE={metrics['mape']:.3f}  "
                f"corr MAPE={corrected_metrics['mape']:.3f}  "
                f"rho={metrics['spearman']:.3f}",
                flush=True,
            )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(cell_rows),
        pd.DataFrame(hyper_rows),
        pd.DataFrame(scale_rows),
    )


def make_macro_summary(summary: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["mape", "mdape", "mae_efc", "rmse_efc", "r2_raw", "r2_log", "spearman"]
    rows = []
    for feature_set, g in summary.groupby("feature_set", sort=False):
        row = {
            "inference_source": "PAPER",
            "feature_set": feature_set,
            "n_folds": len(g),
        }
        for c in metric_cols:
            vals = g[c].to_numpy(float)
            row[f"macro_{c}"] = (
                float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def make_scale_macro(scale: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature_set, g in scale.groupby("feature_set", sort=False):
        rows.append(
            {
                "inference_source": "PAPER",
                "feature_set": feature_set,
                "n_folds": len(g),
                "macro_raw_mape": float(np.nanmean(g["raw_mape"])),
                "macro_scale_corrected_mape": float(
                    np.nanmean(g["scale_corrected_mape"])
                ),
                "macro_chemistry_constant_mape": float(
                    np.nanmean(g["chemistry_constant_mape"])
                ),
                "macro_spearman": (
                    float(np.nanmean(g["raw_spearman"]))
                    if np.isfinite(g["raw_spearman"].to_numpy(float)).any()
                    else np.nan
                ),
                "median_fraction_log_mse_from_scale_offset": float(
                    np.nanmedian(g["fraction_log_mse_from_scale_offset"])
                ),
                "median_scale_factor": float(
                    np.nanmedian(g["optimal_multiplicative_scale"])
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_paper_dataset()
    counts = df.groupby("chemistry").size().to_dict()
    print("Loaded paper-feature rows:", counts)
    print("Total rows:", len(df))

    summary, cells, hyper, scale = run_loco(df)
    macro = make_macro_summary(summary)
    scale_macro = make_scale_macro(scale)

    summary.to_csv(OUT_DIR / "loco_regression_summary.csv", index=False)
    macro.to_csv(OUT_DIR / "loco_regression_macro_summary.csv", index=False)
    cells.to_csv(OUT_DIR / "loco_regression_cell_predictions.csv", index=False)
    hyper.to_csv(OUT_DIR / "loco_regression_hyperparameters.csv", index=False)
    scale.to_csv(OUT_DIR / "scale_decomposition.csv", index=False)
    scale_macro.to_csv(OUT_DIR / "scale_decomposition_macro.csv", index=False)

    physics_full = scale_macro[scale_macro["feature_set"] == "physics_full"].iloc[0]
    run_summary = {
        "data_dir": str(DATA_DIR),
        "output_dir": str(OUT_DIR),
        "inference_source": "PAPER",
        "chemistries": list(CHEMISTRY_FILES),
        "n_cells": int(len(df)),
        "n_cells_by_chemistry": {k: int(v) for k, v in counts.items()},
        "min_lifetime_efc": MIN_LIFETIME_EFC,
        "feature_sets": FEATURE_SETS,
        "scale_correction_is_diagnostic_only": True,
        "physics_full": {
            "macro_raw_mape": float(physics_full["macro_raw_mape"]),
            "macro_scale_corrected_mape": float(
                physics_full["macro_scale_corrected_mape"]
            ),
            "macro_chemistry_constant_mape": float(
                physics_full["macro_chemistry_constant_mape"]
            ),
            "macro_spearman": float(physics_full["macro_spearman"]),
            "median_fraction_log_mse_from_scale_offset": float(
                physics_full["median_fraction_log_mse_from_scale_offset"]
            ),
            "median_scale_factor": float(physics_full["median_scale_factor"]),
        },
    }
    with open(OUT_DIR / "loco_regression_run_summary.json", "w") as f:
        json.dump(run_summary, f, indent=2)

    print("\n=== Macro scale decomposition ===")
    print(scale_macro.to_string(index=False))
    print(f"\nSaved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
