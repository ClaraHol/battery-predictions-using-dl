#!/usr/bin/env python3
"""Compare original-prior analytical inventory to experimental RPT capacity.

Place in project/src/report/ and run from the repository root. No DFN solves,
old simulation tensors, lifetime labels, or inferred physical parameters are used.
Reads measured capacities from calculate_experimental_capacity.py. Uses the
production sampler for analytical inventory. Original means BEFORE capacity/OCV
screening and prior overrides. All capacities are in Ah; no rated capacities used.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


CHEMISTRIES = ("25R", "HG2", "M1A", "MJ1", "PA", "PBC", "PD", "VTC5A", "VTC6")
STAGES = ("efc0", "efc50_lower", "efc50_upper")
STAGE_LABELS = ("EFC0", "EFC50 lower", "EFC50 upper")
STAGE_COLORS = ("#B45309", "#0F766E", "#7C3AED")
DEFAULT_EXPERIMENTAL_CAPACITIES = Path("project/models/report/experimental_capacity/experimental_capacities.csv")
DEFAULT_OUTPUT = Path("project/models/report/initial_capacity_mismatch")
DEFAULT_METADATA = Path("project/models/simulation_experiments/capacity_stratified/simulations")

Q_RATED = {
    "25R": 2.5,
    "HG2": 3.0,
    "M1A": 1.1,
    "MJ1": 3.5,
    "PA": 74.273,
    "PBC": 76.0,
    "PD": 83.456,
    "VTC5A": 2.5,
    "VTC6": 3.0,
}

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chemistry", action="append", choices=CHEMISTRIES,
                        help="Repeat to select a subset; default: all nine.")
    parser.add_argument("--n", type=int, default=500_000,
                        help="Independent original-prior draws per chemistry.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--experimental-capacities", type=Path, default=DEFAULT_EXPERIMENTAL_CAPACITIES,
                        help="Measured capacities CSV from calculate_experimental_capacity.py.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA,
                        help="Production simulation JSON sidecars, used to recover recorded pre-override bounds if available.")
    parser.add_argument("--prior-source", choices=("auto", "module"), default="auto",
                        help="auto: prefer recorded original_prior bounds; module: use current params_log explicitly.")
    parser.add_argument("--bins", type=int, default=70)
    parser.add_argument("--save-draws", action="store_true",
                        help="Save per-draw parameters and analytical capacities as compressed NPZ files for later diagnostics.")
    args = parser.parse_args()
    if args.n < 2 or args.bins < 2 or args.seed < 0:
        parser.error("Require n >= 2, bins >= 2, and seed >= 0.")
    return args


def original_bounds(chem, names, module_low, module_high, metadata_dir, source):
    """Use recorded original bounds, never the active/refined prior."""
    sidecar = metadata_dir / f"capacity_stratified_{chem}_n50000_simulated_production_70_30_v1.json"
    if source == "auto" and sidecar.is_file():
        with sidecar.open() as handle:
            metadata = json.load(handle)
        sampling = metadata.get("sampling_metadata", {})
        required = {"prior_parameter_names", "original_prior_low", "original_prior_high"}
        if not required.issubset(sampling):
            raise ValueError(f"{sidecar}: missing recorded original prior fields. "
                             "Inspect the sidecar or explicitly use --prior-source module.")
        if list(sampling["prior_parameter_names"]) != list(names):
            raise ValueError(f"{sidecar}: recorded parameter ordering differs from the module.")
        low = np.asarray(sampling["original_prior_low"], dtype=float)
        high = np.asarray(sampling["original_prior_high"], dtype=float)
        if low.shape != module_low.shape or high.shape != module_high.shape:
            raise ValueError(f"{sidecar}: original bounds have unexpected shape.")
        if not (np.allclose(low, module_low, rtol=0, atol=1e-10)
                and np.allclose(high, module_high, rtol=0, atol=1e-10)):
            print(f"WARNING: {chem}: current params_log differs from recorded original bounds; using recorded bounds.", flush=True)
        provenance = str(sidecar.resolve()) + ":sampling_metadata.original_prior_low/high"
    else:
        low, high = module_low.copy(), module_high.copy()
        provenance = "current chemistry parameter module:params_log (unmodified)"
        if source == "auto":
            print(f"NOTE: {chem}: no production JSON sidecar; verify that current params_log matches the historical original prior.", flush=True)
    if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
        raise ValueError(f"{chem}: invalid original prior bounds.")
    return low, high, provenance


def quantiles(values, prefix):
    qs = np.quantile(values, [0, .01, .05, .25, .50, .75, .95, .99, 1])
    return {f"{prefix}_{name}_Ah": float(v) for name, v in zip(
        ("min", "q01", "q05", "q25", "median", "q75", "q95", "q99", "max"), qs)}


def compare(chem, qinv, observed, prior_source):
    """One row for pooled curves plus one row per available RPT stage."""
    rows = []
    prior_stats = quantiles(qinv, "prior")
    for stage in ("all", *STAGES):
        sub = observed if stage == "all" else observed.loc[observed.curve_type.eq(stage)]
        if sub.empty:
            continue
        exp = sub.capacity_Ah.to_numpy(float)
        low, high = float(exp.min()), float(exp.max())
        below = int(np.count_nonzero(qinv < low))
        above = int(np.count_nonzero(qinv > high))
        within = len(qinv) - below - above
        rows.append({
            "chemistry": chem, "curve_type": stage,
            "n_prior": len(qinv), "n_experimental": len(exp),
            "prior_source": prior_source,
            **prior_stats, **quantiles(exp, "experimental"),
            "n_prior_below_experimental_min": below,
            "n_prior_within_experimental_range": within,
            "n_prior_above_experimental_max": above,
            "fraction_prior_below_experimental_min": below / len(qinv),
            "fraction_prior_within_experimental_range": within / len(qinv),
            "fraction_prior_above_experimental_max": above / len(qinv),
            "fraction_prior_nonpositive": float(np.mean(qinv <= 0)),
            "median_prior_percentile_of_experiment": float(sub.original_inventory_percentile.median()),
        })
    return rows


def plot_distributions(payloads, output_dir, bins):
    """Prior density, empirical range, and stage-specific experimental rug."""
    ncols = min(3, len(payloads))
    nrows = math.ceil(len(payloads) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6*ncols, 3.45*nrows), squeeze=False)
    for ax, (chem, (qinv, observed)) in zip(axes.flat, payloads.items()):
        q = qinv
        q_rated = Q_RATED[chem]

        q = qinv / q_rated
        exp = observed.capacity_Ah.to_numpy(float) / q_rated
        ax.axvspan(exp.min(), exp.max(), color="#E9A23B", alpha=.22, zorder=0)
        ax.hist(q, bins=bins, density=True, histtype="stepfilled", color="#708399", alpha=.62, linewidth=0)
        ax.hist(q, bins=bins, density=True, histtype="step", color="#34485E", linewidth=1.1)
        ax.axvline(exp.min(), color="#A65E09", linestyle="--", linewidth=1)
        # Rug in axes coordinates: marks do not imply an experimental PDF.
        for k, (stage, color) in enumerate(zip(STAGES, STAGE_COLORS)):
            vals = observed.loc[observed.curve_type.eq(stage), "capacity_Ah"].to_numpy(float) / q_rated
            ax.plot(vals, np.full(len(vals), .035 + k*.044), "|", color=color,
                    alpha=.8, markersize=6, markeredgewidth=.9,
                    transform=ax.get_xaxis_transform(), zorder=4)
        ax.set_title(f"{chem}  |  {100*np.mean(q < exp.min()):.1f}% below observed minimum", fontsize=10)
        ax.set_xlabel(r"Normalized capacity $Q/Q_{\mathrm{rated}}$")
        ax.set_ylabel("Probability density")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
    for ax in list(axes.flat)[len(payloads):]:
        ax.set_visible(False)
    handles = [Patch(facecolor="#708399", alpha=.62, label="Original-prior analytical inventory"),
               Patch(facecolor="#E9A23B", alpha=.22, label="Observed capacity range"),
               *[Line2D([0], [0], color=c, marker="|", linestyle="None", markersize=8, label=l)
                 for c, l in zip(STAGE_COLORS, STAGE_LABELS)]]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .90 if nrows == 1 else .94))
    for extension in ("pdf", "png"):
        fig.savefig(output_dir / f"original_prior_capacity_distributions.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    repo_root = Path.cwd().resolve()
    project_root = repo_root / "project"
    if not (project_root / "src" / "simulation" / "parameters").is_dir():
        raise RuntimeError(f"Run from the repository root, not {repo_root}")
    sys.path.insert(0, str(project_root))
    from src.simulation_experiments import sample_capacity_stratified_parameters_prior_override as sampling

    if not args.experimental_capacities.is_file():
        raise FileNotFoundError(f"{args.experimental_capacities}: run calculate_experimental_capacity.py first.")
    experimental = pd.read_csv(args.experimental_capacities, dtype={"cell_id": str})
    required = {"chemistry", "cell_id", "curve_type", "capacity_Ah", "source_file", "direction"}
    if not required.issubset(experimental.columns):
        raise ValueError(f"Experimental CSV missing columns: {sorted(required - set(experimental.columns))}")
    experimental = experimental.loc[experimental.curve_type.isin(STAGES)].copy()
    experimental["capacity_Ah"] = pd.to_numeric(experimental.capacity_Ah, errors="raise")
    if not (np.isfinite(experimental.capacity_Ah).all() and (experimental.capacity_Ah > 0).all()):
        raise ValueError("Experimental CSV contains non-finite or non-positive capacities.")
    if experimental.duplicated(["chemistry", "source_file", "cell_id", "curve_type"]).any():
        raise ValueError("Experimental CSV contains duplicate curve identifiers.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = [c for c in CHEMISTRIES if not args.chemistry or c in args.chemistry]
    all_observed, summary_rows, payloads, manifest = [], [], {}, {}

    for chem in selected:
        config = sampling.CHEMISTRY_CONFIG[chem]
        module = importlib.import_module(config["params_module"])
        names, module_low, module_high, indices = sampling.prior_arrays(module)
        low, high, provenance = original_bounds(chem, names, module_low, module_high,
                                               args.metadata_dir, args.prior_source)
        # Independent stable stream per chemistry, including on subset runs.
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, CHEMISTRIES.index(chem)]))
        theta = rng.uniform(low, high, size=(args.n, len(names))).astype(np.float32)
        qn, qp, qinv, limiting = sampling.inventory_capacity(theta, module, config["direction"], indices)
        qinv = np.asarray(qinv, dtype=float)
        if not np.isfinite(qinv).all():
            raise ValueError(f"{chem}: nonfinite inventory from original-prior draws")
        observed = experimental.loc[experimental.chemistry.eq(chem)].copy()
        if observed.empty:
            raise ValueError(f"{chem}: no experimental capacities in {args.experimental_capacities}")
        if not observed.direction.eq(config["direction"]).all():
            raise ValueError(f"{chem}: experimental capacity direction differs from simulation configuration.")
        source_files = sorted(observed.source_file.unique().tolist())
        observed["original_inventory_percentile"] = 100.0 * np.searchsorted(
            np.sort(qinv), observed.capacity_Ah.to_numpy(float), side="right") / len(qinv)
        missing = set(STAGES) - set(observed.curve_type)
        if missing:
            print(f"WARNING: {chem}: no valid observations for {sorted(missing)}", flush=True)
        summary_rows.extend(compare(chem, qinv, observed, provenance))
        all_observed.append(observed)
        payloads[chem] = (qinv, observed)
        manifest[chem] = {
            "params_module": config["params_module"], "module_file": str(Path(module.__file__).resolve()),
            "prior_source": provenance, "parameter_names": list(names),
            "prior_low": low.tolist(), "prior_high": high.tolist(),
            "direction": config["direction"],
            "inventory_constants": {name: float(getattr(module, name, 96485.0) if name == "F" else getattr(module, name))
                for name in ("F", "area", "L_n", "L_p", "Cs_max_n", "Cs_max_p", "theta_n_min", "theta_n_max", "theta_p_min", "theta_p_max")},
            "experimental_files": source_files,
            "n_experimental": int(len(observed)), "n_prior": int(args.n),
        }
        if args.save_draws:
            np.savez_compressed(output / f"original_prior_draws_{chem}.npz", theta=theta,
                                parameter_names=np.asarray(names, dtype=str), Q_n_Ah=qn, Q_p_Ah=qp,
                                Q_inventory_Ah=qinv, limiting_electrode=limiting)
        lo, hi = observed.capacity_Ah.min(), observed.capacity_Ah.max()
        print(f"{chem:5s} n_exp={len(observed):4d} | experimental={lo:.5g}--{hi:.5g} Ah | "
              f"prior median={np.median(qinv):.5g} Ah | below={100*np.mean(qinv < lo):.2f}% | "
              f"within={100*np.mean((qinv >= lo) & (qinv <= hi)):.2f}% | above={100*np.mean(qinv > hi):.2f}%", flush=True)
        del theta, qn, qp, limiting

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "capacity_distribution_summary.csv", index=False)
    pooled = summary.loc[summary.curve_type.eq("all")].copy()
    pooled.to_csv(output / "capacity_mismatch_by_chemistry.csv", index=False)
    pd.concat(all_observed, ignore_index=True).to_csv(output / "experimental_capacity_percentiles.csv", index=False)
    with (output / "capacity_analysis_metadata.json").open("w") as handle:
        json.dump({"seed": args.seed, "n_per_chemistry": args.n, "curve_types": list(STAGES),
                   "prior_filtering": "none; no capacity, OCV, solver, or prior-override filtering",
                   "experimental_capacity": "measured capacities from calculate_experimental_capacity.py",
                   "experimental_capacity_csv": str(args.experimental_capacities.resolve()),
                   "comparison_band": "min to max of current experimental observations (inclusive)",
                   "chemistries": manifest}, handle, indent=2)
    plot_distributions(payloads, output, args.bins)
    print(f"Saved capacity report outputs to {output}", flush=True)


if __name__ == "__main__":
    main()
