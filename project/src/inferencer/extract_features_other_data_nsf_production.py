"""Extract EFC0/EFC50 features from the legacy public-CSV pipeline using production NSFs.

This keeps the original CSV input pipeline but updates inference to the 50k
production NSF models. It matches the current v3 NSF convention:
- loads inference_<CHEM>_production.pkl;
- loads active prior bounds and observation normalization from
  training_data_index_<CHEM>_production.pt;
- uses the corrected M1A 3.6 V upper normalization cutoff;
- samples the learned NSF flow directly (no MCMC and no prior rejection);
- records the fraction of raw NSF samples outside the active training support;
- interpolates EFC50 posterior means in theta coordinates;
- retains normalized, physical, and paper-style *_feature columns.
"""

from __future__ import annotations

import importlib
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_processing2.extract_features_v3_common import add_derived_features


DATA_DIR = Path("/work3/claho/battery_datasets/processed")
MODEL_ROOT = PROJECT_ROOT / "src" / "inferencer" / "SBI_models" / "production"
OUTPUT = (
    PROJECT_ROOT
    / "src"
    / "models"
    / "inference_results"
    / "experimental_inference_other_nsf_production.csv"
)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SAMPLES = 5000

EARLY_DATA_FILE = DATA_DIR / "all_efc0_curves.csv"
LATE_DATA_FILE = DATA_DIR / "all_efc50_curves.csv"

SOURCE_TO_CHEMISTRY = {
    "tongji_": "25R",
    "tum_": "VTC5A",
    "cmu_": "VTC6",
    "snl_lfp": "M1A",
    "snl_nmc": "HG2",
    "elt_": "MJ1",
    "pa_": "PA",
    "pbc_": "PBC",
    "pd_": "PD"
}

INFERENCE_DIRECTION = {
    "25R": "charge",
    "HG2": "charge",
    "M1A": "charge",
    "MJ1": "discharge",
    "VTC5A": "discharge",
    "VTC6": "discharge",
    "PA": "discharge",
    "PBC": "discharge",
    "PD": "discharge"
}

EXPECTED_LOG10_PARAMETERS = {"D_s_n", "D_s_p", "k_n", "k_p", "R_f"}


def torch_load_compat(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, RuntimeError):
        return torch.load(path, map_location="cpu")


def get_chemistry(cell_id):
    cell_id = str(cell_id).lower()
    for prefix, chemistry in SOURCE_TO_CHEMISTRY.items():
        if cell_id.startswith(prefix):
            return chemistry
    return None


def validate_parameter_layout(chemistry, names, flags):
    if len(names) != 11 or len(flags) != 11:
        raise ValueError(f"{chemistry}: expected 11 inferred parameters")
    log_names = {
        name.split(" [", 1)[0]
        for name, flag in zip(names, flags)
        if bool(flag)
    }
    if log_names != EXPECTED_LOG10_PARAMETERS:
        raise ValueError(
            f"{chemistry}: unexpected log-parameter set {sorted(log_names)}; "
            f"expected {sorted(EXPECTED_LOG10_PARAMETERS)}"
        )


def validate_embedding_config(chemistry, embedding):
    required = {"V_cut_lb", "V_cut_ub", "t_typ_s"}
    missing = required - set(embedding)
    if missing:
        raise ValueError(
            f"{chemistry}: production NSF embedding metadata missing {sorted(missing)}"
        )
    cfg = dict(embedding)
    cfg["V_cut_lb"] = float(cfg["V_cut_lb"])
    cfg["V_cut_ub"] = float(cfg["V_cut_ub"])
    cfg["t_typ_s"] = float(cfg["t_typ_s"])
    cfg["n_points"] = int(cfg.get("n_points", 100))
    if cfg["n_points"] != 100:
        raise ValueError(f"{chemistry}: expected 100-D embedding, found {cfg['n_points']}")
    if cfg["V_cut_ub"] <= cfg["V_cut_lb"] or cfg["t_typ_s"] <= 0:
        raise ValueError(f"{chemistry}: invalid embedding metadata {cfg}")
    if chemistry == "M1A" and not math.isclose(cfg["V_cut_ub"], 3.6, abs_tol=1e-12):
        raise ValueError(
            f"M1A production model does not contain corrected 3.6 V normalization; "
            f"found {cfg['V_cut_ub']} V"
        )
    return cfg


def load_all_nsf():
    models = {}
    required_chemistries = sorted(set(SOURCE_TO_CHEMISTRY.values()))

    for chemistry in required_chemistries:
        folder = MODEL_ROOT / chemistry
        pkl_path = folder / f"inference_{chemistry}_production.pkl"
        index_path = folder / f"training_data_index_{chemistry}_production.pt"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"Missing production NSF for {chemistry}: {pkl_path}")
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Missing production NSF training-data index for {chemistry}: {index_path}"
            )

        module = importlib.import_module(f"src.simulation.parameters.parameter_{chemistry}")
        module_names = list(module.params_log.keys())
        flags = list(module.params_log_flag.values())

        index = torch_load_compat(index_path)
        names = list(index.get("parameter_names", module_names))
        if names != module_names:
            raise ValueError(f"{chemistry}: production NSF parameter ordering mismatch")
        validate_parameter_layout(chemistry, names, flags)

        prior_min = torch.as_tensor(index["active_prior_low"], dtype=torch.float32)
        prior_max = torch.as_tensor(index["active_prior_high"], dtype=torch.float32)
        if prior_min.shape != (11,) or prior_max.shape != (11,) or not torch.all(prior_max > prior_min):
            raise ValueError(f"{chemistry}: invalid active prior bounds in NSF metadata")
        embedding = validate_embedding_config(chemistry, index["embedding_config"])

        with pkl_path.open("rb") as handle:
            inference = pickle.load(handle)

        estimator = getattr(inference, "posterior_estimator", None)
        source_attr = "posterior_estimator"
        if estimator is None:
            estimator = getattr(inference, "_posterior_estimator", None)
            source_attr = "_posterior_estimator"
        if estimator is None:
            estimator = getattr(inference, "_neural_net", None)
            source_attr = "_neural_net"
        if estimator is None or not hasattr(estimator, "sample"):
            raise TypeError(
                f"{chemistry}: could not locate a directly sampleable NSF estimator in {pkl_path}"
            )
        if hasattr(estimator, "to"):
            estimator = estimator.to(DEVICE)
        if hasattr(estimator, "eval"):
            estimator.eval()

        models[chemistry] = {
            "estimator": estimator,
            "param_names": names,
            "log_flags": flags,
            "prior_min_t": prior_min,
            "prior_max_t": prior_max,
            "prior_min": prior_min.numpy(),
            "prior_max": prior_max.numpy(),
            "embedding": embedding,
            "direction": INFERENCE_DIRECTION[chemistry],
            "model_file": str(pkl_path),
            "estimator_source": source_attr,
        }
        print(
            f"Loaded production NSF {chemistry}: {pkl_path.name}.{source_attr}; "
            f"V=[{embedding['V_cut_lb']}, {embedding['V_cut_ub']}] V, "
            f"t_typ={embedding['t_typ_s']:.3f} s"
        )

    return models


def load_experimental_data():
    if not EARLY_DATA_FILE.is_file():
        raise FileNotFoundError(f"Missing EFC0 data file: {EARLY_DATA_FILE}")
    if not LATE_DATA_FILE.is_file():
        raise FileNotFoundError(f"Missing EFC50 data file: {LATE_DATA_FILE}")
    early = pd.read_csv(EARLY_DATA_FILE)
    late = pd.read_csv(LATE_DATA_FILE)
    return early, late


def make_observation(voltage, time, embedding):
    voltage = np.asarray(voltage, dtype=float)
    time = np.asarray(time, dtype=float)
    valid = np.isfinite(voltage) & np.isfinite(time)
    voltage = voltage[valid]
    time = time[valid]

    order = np.argsort(time)
    time = time[order]
    voltage = voltage[order]
    time, unique_idx = np.unique(time, return_index=True)
    voltage = voltage[unique_idx]

    if len(time) < 2 or time[-1] <= time[0]:
        raise ValueError("curve has insufficient valid unique time points")

    time = time - time[0]
    t_interp = np.linspace(0.0, time[-1], 100)
    v_interp = np.interp(t_interp, time, voltage)

    v_min = embedding["V_cut_lb"]
    v_max = embedding["V_cut_ub"]
    t_typ = embedding["t_typ_s"]
    x = np.sqrt(
        (t_interp / t_typ) ** 2
        + ((v_interp - v_min) / (v_max - v_min)) ** 2
    )
    if x.shape != (100,) or not np.isfinite(x).all():
        raise ValueError("observation preprocessing produced invalid 100-D embedding")
    return x.astype(np.float32)


def nsf_inference(model, voltage, time, n_samples=N_SAMPLES):
    x_np = make_observation(voltage, time, model["embedding"])
    condition = torch.from_numpy(x_np).to(DEVICE).unsqueeze(0)

    with torch.no_grad():
        samples = model["estimator"].sample((n_samples,), condition=condition)
    if samples.ndim == 3 and samples.shape[1] == 1:
        samples = samples[:, 0, :]
    if samples.ndim != 2 or samples.shape != (n_samples, 11):
        raise RuntimeError(f"Unexpected direct NSF sample shape {tuple(samples.shape)}")
    samples = samples.float()
    if not torch.isfinite(samples).all():
        raise RuntimeError("NSF produced NaN/Inf samples")

    low = model["prior_min_t"].to(DEVICE)
    high = model["prior_max_t"].to(DEVICE)
    outside = ((samples < low) | (samples > high)).any(dim=1)
    outside_fraction = float(outside.float().mean().item())
    theta_mean = samples.mean(dim=0).detach().cpu().numpy()
    return theta_mean, outside_fraction


def theta_to_row(cell_id, chemistry, curve_type, model, theta, outside_fraction):
    theta = np.asarray(theta, dtype=float)
    low = model["prior_min"]
    high = model["prior_max"]
    normalized = (theta - low) / (high - low)
    physical = np.asarray(
        [10.0 ** theta[j] if flag else theta[j] for j, flag in enumerate(model["log_flags"])],
        dtype=float,
    )

    row = {
        "cell_id": cell_id,
        "chemistry": chemistry,
        "curve_type": curve_type,
        "direction": model["direction"],
        "model_type": "NSF_direct_production_50k",
        "model_file": Path(model["model_file"]).name,
        "inference_version": "other_data_production",
        "n_posterior_samples": int(N_SAMPLES),
        "direct_nsf_prior_outside_fraction": float(outside_fraction),
        "embedding_v_min": model["embedding"]["V_cut_lb"],
        "embedding_v_max": model["embedding"]["V_cut_ub"],
        "embedding_t_typ_s": model["embedding"]["t_typ_s"],
    }
    for name, norm, phys, theta_value in zip(
        model["param_names"], normalized, physical, theta
    ):
        row[f"{name}_normalized"] = float(norm)
        row[f"{name}_physical"] = float(phys)
        row[f"{name}_feature"] = float(theta_value)
    return row


def run_inference_efc0(df, models):
    rows = []
    failures = []
    for cell_id, cell_data in df.groupby("cell_id", sort=False):
        chemistry = get_chemistry(cell_id)
        if chemistry not in models:
            failures.append((cell_id, "no matching production NSF"))
            print(f"Skipping EFC0 {cell_id}: no matching production NSF")
            continue
        try:
            theta, leakage = nsf_inference(
                models[chemistry],
                cell_data["early_curve"].to_numpy(),
                cell_data["time_s"].to_numpy(),
            )
            rows.append(
                theta_to_row(cell_id, chemistry, "efc0", models[chemistry], theta, leakage)
            )
        except Exception as exc:
            failures.append((cell_id, f"{type(exc).__name__}: {exc}"))
            print(f"Skipping EFC0 {cell_id}: {type(exc).__name__}: {exc}")
    return pd.DataFrame(rows), failures


def run_inference_efc50(df, models):
    rows = []
    failures = []
    for cell_id, cell_data in df.groupby("cell_id", sort=False):
        chemistry = get_chemistry(cell_id)
        if chemistry not in models:
            failures.append((cell_id, "no matching production NSF"))
            print(f"Skipping EFC50 {cell_id}: no matching production NSF")
            continue
        try:
            weights = cell_data["weight"].dropna().unique()
            if len(weights) != 1:
                raise ValueError("expected one consistent interpolation weight")
            weight = float(weights[0])
            if not 0.0 <= weight <= 1.0:
                raise ValueError("weight must be between 0 and 1")

            theta_lo, leak_lo = nsf_inference(
                models[chemistry],
                cell_data["lower_curve"].to_numpy(),
                cell_data["lower_curve_time"].to_numpy(),
            )
            theta_hi, leak_hi = nsf_inference(
                models[chemistry],
                cell_data["upper_curve"].to_numpy(),
                cell_data["upper_curve_time"].to_numpy(),
            )
            theta = (1.0 - weight) * theta_lo + weight * theta_hi
            leakage = (1.0 - weight) * leak_lo + weight * leak_hi
            rows.append(
                theta_to_row(cell_id, chemistry, "efc50", models[chemistry], theta, leakage)
            )
        except Exception as exc:
            failures.append((cell_id, f"{type(exc).__name__}: {exc}"))
            print(f"Skipping EFC50 {cell_id}: {type(exc).__name__}: {exc}")
    return pd.DataFrame(rows), failures


def print_summary(results, failures):
    print("\nProcessed cells by chemistry and stage:")
    if not results.empty:
        print(results.groupby(["chemistry", "curve_type"])["cell_id"].nunique())
        print("\nMean direct NSF prior-outside fraction by chemistry/stage:")
        print(
            results.groupby(["chemistry", "curve_type"])["direct_nsf_prior_outside_fraction"]
            .mean()
            .to_string(float_format=lambda x: f"{x:.2%}")
        )

    if failures:
        print(f"\nInference failures: {len(failures)}")
        for stage, cell_id, reason in failures:
            print(f"  {stage} / {cell_id}: {reason}")
    else:
        print("\nInference failures: 0")


def main():
    torch.manual_seed(1)
    np.random.seed(1)
    print(f"Device: {DEVICE}")
    print(f"Direct NSF samples per curve: {N_SAMPLES}")
    models = load_all_nsf()
    early_df, late_df = load_experimental_data()

    print("\nRunning EFC0 production-NSF inference")
    early, early_failures = run_inference_efc0(early_df, models)
    print("\nRunning EFC50 production-NSF inference")
    late, late_failures = run_inference_efc50(late_df, models)

    if early.empty and late.empty:
        raise RuntimeError("No cells produced NSF features")

    results = pd.concat([early, late], ignore_index=True)
    results = add_derived_features(results)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False)
    print(f"\nSaved {len(results)} rows to {OUTPUT}")

    failures = [
        ("efc0", cell_id, reason) for cell_id, reason in early_failures
    ] + [
        ("efc50", cell_id, reason) for cell_id, reason in late_failures
    ]
    print_summary(results, failures)


if __name__ == "__main__":
    main()
