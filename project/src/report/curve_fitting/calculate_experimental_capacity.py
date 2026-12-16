#!/usr/bin/env python3
"""Calculate measured RPT capacities in Ah from the processed experimental curves.

Place in project/src/report/ and run from the repository root. Reuses the
production sampler's curve discovery and trapezoidal current integration.
No nominal/rated capacities, inferred parameters, or simulation data are used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

CHEMISTRIES = ("25R", "HG2", "M1A", "MJ1", "PA", "PBC", "PD", "VTC5A", "VTC6")
STAGES = ("efc0", "efc50_lower", "efc50_upper")
DEFAULT_PROCESSED_ROOT = Path("/work3/s214728/battery-predictions/processed_data")
DEFAULT_OUTPUT = Path("project/models/report/experimental_capacity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chemistry", action="append", choices=CHEMISTRIES)
    args = parser.parse_args()

    project_root = Path.cwd() / "project"
    if not (project_root / "src" / "simulation" / "parameters").is_dir():
        raise RuntimeError("Run this script from the repository root.")
    sys.path.insert(0, str(project_root.resolve()))
    from src.simulation_experiments import sample_capacity_stratified_parameters_prior_override as sampling

    if not args.processed_root.is_dir():
        raise FileNotFoundError(args.processed_root)

    selected = [c for c in CHEMISTRIES if not args.chemistry or c in args.chemistry]
    all_curves, summaries, sources = [], [], {}
    for chem in selected:
        curves, files = sampling.load_observed_capacities(chem, args.processed_root, STAGES)
        curves = curves.copy()
        curves.insert(0, "chemistry", chem)
        curves["direction"] = sampling.CHEMISTRY_CONFIG[chem]["direction"]
        all_curves.append(curves)
        sources[chem] = files
        for stage in ("all", *STAGES):
            sub = curves if stage == "all" else curves.loc[curves.curve_type.eq(stage)]
            if sub.empty:
                print(f"WARNING: {chem}: no valid capacities for {stage}", flush=True)
                continue
            q = sub.capacity_Ah
            summaries.append({
                "chemistry": chem,
                "direction": sampling.CHEMISTRY_CONFIG[chem]["direction"],
                "curve_type": stage,
                "n_curves": len(sub),
                "n_cells": sub[["source_file", "cell_id"]].drop_duplicates().shape[0],
                "min_Ah": float(q.min()),
                "q05_Ah": float(q.quantile(.05)),
                "q25_Ah": float(q.quantile(.25)),
                "median_Ah": float(q.median()),
                "q75_Ah": float(q.quantile(.75)),
                "q95_Ah": float(q.quantile(.95)),
                "max_Ah": float(q.max()),
                "mean_Ah": float(q.mean()),
            })
        q = curves.capacity_Ah
        print(f"{chem:5s} | {len(curves):4d} curves | min={q.min():.5g}, "
              f"median={q.median():.5g}, max={q.max():.5g} Ah", flush=True)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(all_curves, ignore_index=True).to_csv(output / "experimental_capacities.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "experimental_capacity_summary.csv", index=False)
    with (output / "experimental_capacity_metadata.json").open("w") as handle:
        json.dump({
            "processed_root": str(args.processed_root.resolve()),
            "chemistries": selected,
            "curve_types": list(STAGES),
            "capacity_definition": "trapezoid(abs(current_A), time_s) / 3600",
            "validity": "production sampler retains finite positive capacities only; invalid curves omitted",
            "stage_pooling": "all combines the available EFC0, EFC50-lower and EFC50-upper curves; not independent cell observations",
            "sources": sources,
        }, handle, indent=2)
    print(f"Saved experimental capacities to {output}", flush=True)


if __name__ == "__main__":
    main()
