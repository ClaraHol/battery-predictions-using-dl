"""Extract EFC0/EFC50 features from the legacy public-CSV pipeline using production MLPs.

This keeps the original input data pipeline:
    /work3/claho/battery_datasets/processed/all_efc0_curves.csv
    /work3/claho/battery_datasets/processed/all_efc50_curves.csv

but updates inference to the 50k production models. In particular:
- loads models/MLP_models/production/<CHEM>/mlp_<CHEM>_production.pt;
- uses the embedding configuration saved in each checkpoint, including the
  corrected M1A upper normalization voltage of 3.6 V;
- uses the active prior bounds saved with the production model (important for
  the narrowed 25R D_s_p support);
- leaves the experimental CSV data unchanged;
- retains normalized, physical, and paper-style *_feature columns;
- adds the shared v3 derived features before writing output;
- interpolates EFC50 in normalized/theta coordinates as before.
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_processing2.extract_features_v3_common import add_derived_features


DATA_DIR = Path("/work3/claho/battery_datasets/processed")
MODEL_ROOT = PROJECT_ROOT / "models" / "MLP_models" / "production"
OUTPUT = (
    PROJECT_ROOT
    / "src" 
    / "inferencer" 
    / "inference_results"
    / "experimental_inference_other_mlp_production.csv"
)
DEVICE = torch.device("cpu")

EARLY_DATA_FILE = DATA_DIR / "all_efc0_curves.csv"
LATE_DATA_FILE = DATA_DIR / "all_efc50_curves.csv"

SOURCE_TO_CHEMISTRY = {
    "snl_lfp_": "M1A",
    "snl_nmc_": "HG2",
    "tongji_": "25R",
    "tum_": "VTC5A",
    "cmu_": "VTC6",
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


class ResidualBlock(nn.Module):
    def __init__(self, hidden_features, dropout_probability, use_batch_norm):
        super().__init__()
        self.use_batch_norm = use_batch_norm
        if use_batch_norm:
            self.bn0 = nn.BatchNorm1d(hidden_features, eps=1e-3)
            self.bn1 = nn.BatchNorm1d(hidden_features, eps=1e-3)
        self.linear0 = nn.Linear(hidden_features, hidden_features)
        self.linear1 = nn.Linear(hidden_features, hidden_features)
        self.dropout = nn.Dropout(p=dropout_probability)
        self.activation = nn.ReLU()

    def forward(self, inputs):
        temps = inputs
        if self.use_batch_norm:
            temps = self.bn0(temps)
        temps = self.activation(temps)
        temps = self.linear0(temps)
        if self.use_batch_norm:
            temps = self.bn1(temps)
        temps = self.activation(temps)
        temps = self.dropout(temps)
        temps = self.linear1(temps)
        return inputs + temps


class ResidualNetRegressor(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        hidden_features,
        num_blocks,
        dropout_probability,
        use_batch_norm,
    ):
        super().__init__()
        self.initial_layer = nn.Linear(in_features, hidden_features)
        self.blocks = nn.ModuleList(
            [
                ResidualBlock(
                    hidden_features,
                    dropout_probability,
                    use_batch_norm,
                )
                for _ in range(num_blocks)
            ]
        )
        self.final_layer = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        h = self.initial_layer(x)
        for block in self.blocks:
            h = block(h)
        return self.final_layer(h)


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
            f"{chemistry}: production checkpoint embedding metadata missing "
            f"{sorted(missing)}"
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


def load_mlps():
    models = {}
    required_chemistries = sorted(set(SOURCE_TO_CHEMISTRY.values()))

    for chemistry in required_chemistries:
        path = MODEL_ROOT / chemistry / f"mlp_{chemistry}_production.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing production MLP for {chemistry}: {path}")

        module = importlib.import_module(f"src.simulation.parameters.parameter_{chemistry}")
        module_names = list(module.params_log.keys())
        flags = list(module.params_log_flag.values())
        checkpoint = torch_load_compat(path)

        names = list(checkpoint.get("parameter_names", module_names))
        if names != module_names:
            raise ValueError(f"{chemistry}: production checkpoint parameter ordering mismatch")
        validate_parameter_layout(chemistry, names, flags)

        low = torch.as_tensor(checkpoint["prior_min"], dtype=torch.float32)
        high = torch.as_tensor(checkpoint["prior_max"], dtype=torch.float32)
        if low.shape != (11,) or high.shape != (11,) or not torch.all(high > low):
            raise ValueError(f"{chemistry}: invalid active prior bounds in production checkpoint")

        embedding = validate_embedding_config(chemistry, checkpoint["embedding_config"])
        cfg = checkpoint.get("model_config", {})
        net = ResidualNetRegressor(
            in_features=int(cfg.get("in_features", 100)),
            out_features=int(cfg.get("out_features", 11)),
            hidden_features=int(cfg.get("hidden_features", 256)),
            num_blocks=int(cfg.get("num_blocks", 9)),
            dropout_probability=float(cfg.get("dropout_probability", 0.2)),
            use_batch_norm=bool(cfg.get("use_batch_norm", True)),
        ).to(DEVICE)
        net.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
        net.eval()

        models[chemistry] = {
            "net": net,
            "param_names": names,
            "log_flags": flags,
            "prior_min": low,
            "prior_max": high,
            "prior_range": high - low,
            "embedding": embedding,
            "direction": INFERENCE_DIRECTION[chemistry],
            "model_file": str(path),
        }
        print(
            f"Loaded production MLP {chemistry}: {path.name}; "
            f"V=[{embedding['V_cut_lb']}, {embedding['V_cut_ub']}] V, "
            f"t_typ={embedding['t_typ_s']:.3f} s"
        )

    return models


def require_columns(df, required, label):
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def load_experimental_data():
    if not EARLY_DATA_FILE.is_file():
        raise FileNotFoundError(f"Missing EFC0 data file: {EARLY_DATA_FILE}")
    if not LATE_DATA_FILE.is_file():
        raise FileNotFoundError(f"Missing EFC50 data file: {LATE_DATA_FILE}")

    early = pd.read_csv(EARLY_DATA_FILE)
    late = pd.read_csv(LATE_DATA_FILE)
    require_columns(early, ["cell_id", "early_curve", "time_s"], "EFC0 data")
    require_columns(
        late,
        [
            "cell_id",
            "lower_curve",
            "lower_curve_time",
            "upper_curve",
            "upper_curve_time",
            "weight",
        ],
        "EFC50 data",
    )
    print(
        f"Loaded legacy public CSV data: EFC0={len(early):,} rows, "
        f"EFC50={len(late):,} rows"
    )
    return early, late


def make_observation(voltage, time, embedding):
    voltage = np.asarray(voltage, dtype=float)
    time = np.asarray(time, dtype=float)
    mask = np.isfinite(voltage) & np.isfinite(time)
    voltage = voltage[mask]
    time = time[mask]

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
    observation = np.sqrt(
        (t_interp / t_typ) ** 2
        + ((v_interp - v_min) / (v_max - v_min)) ** 2
    )
    if observation.shape != (100,) or not np.isfinite(observation).all():
        raise ValueError("observation preprocessing produced invalid 100-D embedding")
    return observation.astype(np.float32)


def predict_normalized(model, voltage, time):
    observation = make_observation(voltage, time, model["embedding"])
    x = torch.from_numpy(observation).to(DEVICE).unsqueeze(0)
    with torch.no_grad():
        normalized = model["net"](x).squeeze(0).detach().cpu()
    if normalized.shape != (11,) or not torch.isfinite(normalized).all():
        raise ValueError("MLP output contains invalid values")
    return normalized.numpy()


def normalized_to_parameter_scales(model, normalized):
    normalized_t = torch.as_tensor(normalized, dtype=torch.float32)
    theta = normalized_t * model["prior_range"] + model["prior_min"]
    physical = torch.stack(
        [
            10.0 ** theta[j] if flag else theta[j]
            for j, flag in enumerate(model["log_flags"])
        ]
    )
    return theta.numpy(), physical.numpy()


def result_row(cell_id, chemistry, curve_type, model, normalized):
    theta, physical = normalized_to_parameter_scales(model, normalized)
    row = {
        "cell_id": cell_id,
        "chemistry": chemistry,
        "curve_type": curve_type,
        "direction": model["direction"],
        "model_type": "MLP_production_50k",
        "model_file": Path(model["model_file"]).name,
        "inference_version": "other_data_production",
        "embedding_v_min": model["embedding"]["V_cut_lb"],
        "embedding_v_max": model["embedding"]["V_cut_ub"],
        "embedding_t_typ_s": model["embedding"]["t_typ_s"],
    }
    for name, norm, theta_value, physical_value in zip(
        model["param_names"], normalized, theta, physical
    ):
        row[f"{name}_normalized"] = float(norm)
        row[f"{name}_physical"] = float(physical_value)
        row[f"{name}_feature"] = float(theta_value)
    return row


def run_inference_efc0(df, models):
    rows = []
    failures = []
    for cell_id, cell_data in df.groupby("cell_id", sort=False):
        chemistry = get_chemistry(cell_id)
        if chemistry not in models:
            failures.append((cell_id, "no matching production MLP"))
            print(f"Skipping EFC0 {cell_id}: no matching production MLP")
            continue
        try:
            normalized = predict_normalized(
                models[chemistry],
                cell_data["early_curve"].to_numpy(),
                cell_data["time_s"].to_numpy(),
            )
            rows.append(result_row(cell_id, chemistry, "efc0", models[chemistry], normalized))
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
            failures.append((cell_id, "no matching production MLP"))
            print(f"Skipping EFC50 {cell_id}: no matching production MLP")
            continue
        try:
            weights = cell_data["weight"].dropna().unique()
            if len(weights) != 1:
                raise ValueError("expected one consistent interpolation weight")
            weight = float(weights[0])
            if not 0.0 <= weight <= 1.0:
                raise ValueError("weight must be between 0 and 1")

            lower = predict_normalized(
                models[chemistry],
                cell_data["lower_curve"].to_numpy(),
                cell_data["lower_curve_time"].to_numpy(),
            )
            upper = predict_normalized(
                models[chemistry],
                cell_data["upper_curve"].to_numpy(),
                cell_data["upper_curve_time"].to_numpy(),
            )
            normalized = (1.0 - weight) * lower + weight * upper
            rows.append(result_row(cell_id, chemistry, "efc50", models[chemistry], normalized))
        except Exception as exc:
            failures.append((cell_id, f"{type(exc).__name__}: {exc}"))
            print(f"Skipping EFC50 {cell_id}: {type(exc).__name__}: {exc}")
    return pd.DataFrame(rows), failures


def print_summary(results, failures):
    print("\nProcessed cells by chemistry and stage:")
    if not results.empty:
        print(results.groupby(["chemistry", "curve_type"])["cell_id"].nunique())

        normalized_columns = [c for c in results.columns if c.endswith("_normalized")]
        outside = (results[normalized_columns] < 0.0) | (results[normalized_columns] > 1.0)
        any_outside = outside.any(axis=1)
        print("\nFraction of rows with at least one normalized prediction outside [0,1]:")
        tmp = pd.DataFrame({"chemistry": results["chemistry"], "outside": any_outside})
        print(tmp.groupby("chemistry")["outside"].mean().to_string(float_format=lambda x: f"{x:.2%}"))

    if failures:
        print(f"\nInference failures: {len(failures)}")
        for stage, cell_id, reason in failures:
            print(f"  {stage} / {cell_id}: {reason}")
    else:
        print("\nInference failures: 0")


def main():
    models = load_mlps()
    early_df, late_df = load_experimental_data()

    print("\nRunning EFC0 production-MLP inference")
    early, early_failures = run_inference_efc0(early_df, models)
    print("\nRunning EFC50 production-MLP inference")
    late, late_failures = run_inference_efc50(late_df, models)

    if early.empty and late.empty:
        raise RuntimeError("No cells produced MLP features")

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
