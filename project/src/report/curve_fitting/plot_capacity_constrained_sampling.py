#!/usr/bin/env python3
"""Isolate the capacity constraint and 0/70/30 stratification.

Place next to plot_initial_capacity_mismatch.py in project/src/report/.
Run from the repository root. Read previously calculated experimental capacities.
Use the unchanged original 11-D prior, no OCV screen, no parameter override,
and no DFN solves. All capacity summaries are in Ah; figures use Q/Q_rated.
Produces the report-facing histogram comparing capacity restriction and
0/70/30 stratification (option 2), using exact analytical capacity draws.
The original-prior statistics and all-strategy histogram bin CSV are retained.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plot_initial_capacity_mismatch import (
    CHEMISTRIES, STAGES, DEFAULT_EXPERIMENTAL_CAPACITIES,
    DEFAULT_METADATA, original_bounds, quantiles,
)

Q_RATED = dict(zip(CHEMISTRIES, (2.5, 3.0, 1.1, 3.5, 74.273, 76.0, 83.456, 2.5, 3.0)))
DEFAULT_OUTPUT = Path("project/models/report/capacity_constrained_sampling")
LABELS = {"original": "Original prior", "capacity_floor": "Capacity restriction",
          "capacity_stratified": "Capacity stratification (0/70/30)"}
COLORS = {"original": "#526579", "capacity_floor": "#0F766E",
          "capacity_stratified": "#355BC4"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chemistry", action="append", choices=CHEMISTRIES)
    p.add_argument("--n-original", type=int, default=500_000)
    p.add_argument("--n", type=int, default=50_000, help="Draws in each refined variant; multiple of 10.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experimental-capacities", type=Path, default=DEFAULT_EXPERIMENTAL_CAPACITIES)
    p.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA)
    p.add_argument("--prior-source", choices=("auto", "module"), default="auto")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--bins", type=int, default=55, help="Target number of bins across the full original/refined range, with at least 8 within and 10 above the observed band.")
    p.add_argument("--save-draws", action="store_true", help="Save exact parameter draws for possible later DFN ablations (NPZ).")
    a = p.parse_args()
    if a.n < 10 or a.n % 10 or a.n_original < 2 or a.seed < 0 or a.bins < 10:
        p.error("Require n >= 10 divisible by 10, n-original >= 2, seed >= 0 and bins >= 10.")
    return a


def capacity_proposal_box(low, high, module, direction, indices, threshold):
    """Shrink the proposal rectangle without excluding ANY feasible draw.

    Each electrode has Q = K * eps * delta, with eps and delta independently
    uniform on their original intervals (delta is affine in initial stoichiometry).
    Q >= threshold requires eps >= threshold/(K*delta_max) and
    delta >= threshold/(K*eps_max). Sampling uniformly on this necessary
    rectangle and then rejecting by the exact inventory rule gives the same
    conditional distribution as rejection from the original prior. No new prior
    assumptions. This is especially helpful for the rare 25R upper tail.
    """
    lo, hi = low.copy(), high.copy()
    F = float(getattr(module, "F", 96485.0))
    for electrode in ("n", "p"):
        e, s = indices[f"eps_s_{electrode}"], indices[f"theta_{electrode}_init"]
        K = F * float(module.area) * float(getattr(module, f"L_{electrode}")) * float(getattr(module, f"Cs_max_{electrode}")) / 3600.0
        increasing = (direction == "charge" and electrode == "p") or (direction == "discharge" and electrode == "n")
        if increasing:
            limit = float(getattr(module, f"theta_{electrode}_min"))
            delta_max = high[s] - limit
        else:
            limit = float(getattr(module, f"theta_{electrode}_max"))
            delta_max = limit - low[s]
        if K <= 0 or low[e] < 0 or high[e] <= 0 or delta_max <= 0:
            raise ValueError(f"Invalid electrode capacity constants/bounds: {electrode}")
        max_capacity = K * high[e] * delta_max
        if threshold >= max_capacity:
            raise ValueError(f"{electrode} electrode maximum {max_capacity:.8g} Ah cannot exceed requested threshold {threshold:.8g} Ah under the original prior.")
        # Outward rounding makes the numerical proposal rectangle conservative.
        eps_min = np.nextafter(threshold / (K * delta_max), -np.inf)
        delta_min = np.nextafter(threshold / (K * high[e]), -np.inf)
        lo[e] = max(lo[e], eps_min)
        if increasing:
            lo[s] = max(lo[s], np.nextafter(limit + delta_min, -np.inf))
        else:
            hi[s] = min(hi[s], np.nextafter(limit - delta_min, np.inf))
    if np.any(hi <= lo):
        raise ValueError("Capacity threshold leaves an empty prior rectangle")
    return lo, hi


def draw_conditioned(sampling, module, direction, indices, low, high, rng, n, lower, upper=None, strict_lower=False):
    """IID draws from the original prior restricted to the specified stratum."""
    lo, hi = capacity_proposal_box(low, high, module, direction, indices, lower)
    parts, count, proposals = [], 0, 0
    max_proposals = 20_000_000  # within the accelerated proposal box
    while count < n and proposals < max_proposals:
        batch = min(max(4096, 4 * (n - count)), 250_000, max_proposals - proposals)
        theta = rng.uniform(lo, hi, size=(batch, len(lo)))
        q = sampling.inventory_capacity(theta, module, direction, indices)[2]
        keep = (q > lower) if strict_lower else (q >= lower)
        if upper is not None:
            keep &= q <= upper
        keep &= np.isfinite(q)
        accepted = theta[keep][:n-count]
        parts.append(accepted)
        count += len(accepted)
        proposals += batch
    if count != n:
        raise RuntimeError(f"Only {count}/{n} draws obtained for capacity interval ({lower}, {upper}) after {proposals} accelerated proposals. Check feasibility of the stratum; no fallback changes the requested prior.")
    return np.concatenate(parts), proposals


def histogram_edges(distributions, qlow, qhigh, q_rated, bins):
    """Use common bin edges, with observed bounds exactly on bin boundaries.

    Give narrow experimental intervals enough bins to resolve their shape.
    Normalize by bin width, not by bin count, since widths can vary by region.
    """
    arrays = [np.asarray(q, dtype=float) / q_rated for q in distributions.values()]
    lo, hi = qlow/q_rated, qhigh/q_rated
    lower = min(lo, *(float(a.min()) for a in arrays))
    upper = max(hi, *(float(a.max()) for a in arrays))
    target_width = (upper-lower)/bins
    edges = [lower]
    for left, right, minimum in ((lower, lo, 1), (lo, hi, 8), (hi, upper, 10)):
        if right > left:
            n = max(minimum, int(np.ceil((right-left)/target_width)))
            edges.extend(np.linspace(left, right, n+1)[1:])
    return np.asarray(edges)


def plot_histograms(payloads, output, bins=55):
    """Plot exact per-draw densities; no quantile reconstruction or smoothing."""
    histograms = {}
    rows = []
    for chem, (distributions, qlow, qhigh) in payloads.items():
        ref = Q_RATED[chem]
        edges = histogram_edges(distributions, qlow, qhigh, ref, bins)
        density = {}
        for name, q in distributions.items():
            counts, _ = np.histogram(np.asarray(q)/ref, bins=edges)
            if counts.sum() != len(q):
                raise AssertionError(f"{chem}/{name}: histogram dropped draws")
            mass = counts / len(q)
            density[name] = mass / np.diff(edges)
            if not np.isclose(np.sum(density[name]*np.diff(edges)), 1.0):
                raise AssertionError("Histogram density does not integrate to one")
            rows.extend(dict(chemistry=chem, sampling_strategy=name,
                             bin_left_normalized=float(left), bin_right_normalized=float(right),
                             bin_left_Ah=float(left*ref), bin_right_Ah=float(right*ref),
                             count=int(count), n_draws=len(q), probability_mass=float(m),
                             probability_density=float(d))
                        for left,right,count,m,d in zip(edges[:-1], edges[1:], counts, mass, density[name]))
        histograms[chem] = (edges, density, qlow/ref, qhigh/ref)
    pd.DataFrame(rows).to_csv(output/"capacity_sampling_histogram_bins.csv", index=False)

    # Report figure: compare the two capacity-refined sampling distributions.
    # The original prior is already shown in the initial mismatch figure.
    names = ("capacity_floor", "capacity_stratified")
    ncols = min(3, len(payloads))
    nrows = math.ceil(len(payloads) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6*ncols, 3.45*nrows),
                             squeeze=False)
    for ax, (chem, (edges, density, lo, hi)) in zip(axes.flat, histograms.items()):
        # Crop the empty region below the experimental minimum, but retain
        # the full right tail of both refined distributions. The density is
        # calculated from all draws, never renormalized over the visible range.
        occupied = np.flatnonzero((density[names[0]] > 0) | (density[names[1]] > 0))
        right = max(hi, float(edges[occupied[-1] + 1]))
        pad = .025 * (right - lo)
        ax.axvspan(lo, hi, color="#E9A23B", alpha=.22, zorder=0)
        ax.axvline(lo, color="#A65E09", linestyle="--", lw=.9, zorder=1)
        ax.axvline(hi, color="#A65E09", linestyle=":", lw=.9, zorder=1)
        # Light blue fill with a solid outline, and an unfilled dashed green
        # outline on top, matching the selected refined-only preview.
        ax.stairs(density["capacity_stratified"], edges, fill=True,
                  color=COLORS["capacity_stratified"], alpha=.13,
                  linewidth=0, zorder=2)
        ax.stairs(density["capacity_stratified"], edges,
                  color=COLORS["capacity_stratified"], linewidth=1.6, zorder=3)
        ax.stairs(density["capacity_floor"], edges,
                  color=COLORS["capacity_floor"], linewidth=1.6,
                  linestyle="--", zorder=4)
        ax.set_xlim(lo-pad, right+pad)
        ax.set_ylim(bottom=0)
        ax.set_title(chem)
        ax.set_xlabel(r"Normalized capacity $Q/Q_{\mathrm{rated}}$")
        ax.set_ylabel("Probability density")
        ax.grid(axis="y", alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
    for ax in list(axes.flat)[len(payloads):]:
        ax.set_visible(False)
    handles = [Line2D([0], [0], color=COLORS[k], lw=1.8,
                      linestyle="--" if k == "capacity_floor" else "-",
                      label=LABELS[k]) for k in names]
    handles.append(Patch(facecolor="#E9A23B", alpha=.22,
                         label="Observed capacity range"))
    fig.legend(handles=handles, loc="upper center", ncol=1 if ncols == 1 else 3,
               frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .77 if nrows == 1 and ncols == 1 else
                           .88 if nrows == 1 else .94))
    for ext in ("pdf", "png"):
        fig.savefig(output / f"capacity_sampling_histograms_refined.{ext}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


def summarize(chem, name, q, observed):
    rows = []
    for stage in ("all", *STAGES):
        sub = observed if stage=="all" else observed[observed.curve_type.eq(stage)]
        if sub.empty:
            continue
        exp = sub.capacity_Ah.to_numpy(float)
        below = np.count_nonzero(q < exp.min())
        above = np.count_nonzero(q > exp.max())
        within = len(q)-below-above
        survival = 1 - np.searchsorted(np.sort(q), exp, side="left")/len(q)
        rows.append(dict(chemistry=chem, sampling_strategy=name, curve_type=stage,
                         n_draws=len(q), n_experimental=len(exp), **quantiles(q,"inventory"),
                         experimental_min_Ah=float(exp.min()), experimental_max_Ah=float(exp.max()),
                         n_below=int(below), n_within=int(within), n_above=int(above),
                         fraction_below=below/len(q), fraction_within=within/len(q), fraction_above=above/len(q),
                         median_fraction_draws_sufficient_for_experimental_curve=float(np.median(survival)),
                         min_fraction_draws_sufficient_for_experimental_curve=float(np.min(survival))))
    return rows


def main():
    args = parse_args()
    project = Path.cwd()/"project"
    if not (project/"src/simulation/parameters").is_dir():
        raise RuntimeError("Run from the repository root.")
    sys.path.insert(0, str(project.resolve()))
    from src.simulation_experiments import sample_capacity_stratified_parameters_prior_override as sampling

    exp = pd.read_csv(args.experimental_capacities, dtype={"cell_id": str})
    required = {"chemistry", "cell_id", "curve_type", "capacity_Ah", "source_file", "direction"}
    if not required.issubset(exp.columns):
        raise ValueError(f"Missing experimental CSV columns: {sorted(required-set(exp.columns))}")
    exp = exp[exp.curve_type.isin(STAGES)].copy()
    exp["capacity_Ah"] = pd.to_numeric(exp.capacity_Ah, errors="raise")
    if not (np.isfinite(exp.capacity_Ah).all() and (exp.capacity_Ah > 0).all()):
        raise ValueError("Experimental capacities must be finite and positive.")
    if exp.duplicated(["chemistry","source_file","cell_id","curve_type"]).any():
        raise ValueError("Duplicate experimental curve identifiers")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    payloads, summaries, per_curve, manifest = {}, [], [], {}
    for chem in CHEMISTRIES:
        if args.chemistry and chem not in args.chemistry:
            continue
        cfg = sampling.CHEMISTRY_CONFIG[chem]
        module = importlib.import_module(cfg["params_module"])
        names, mlow, mhigh, indices = sampling.prior_arrays(module)
        low, high, source = original_bounds(chem, names, mlow, mhigh, args.metadata_dir, args.prior_source)
        obs = exp[exp.chemistry.eq(chem)].copy()
        if obs.empty or not obs.direction.eq(cfg["direction"]).all():
            raise ValueError(f"{chem}: missing experimental observations or inconsistent direction")
        qlow, qhigh = float(obs.capacity_Ah.min()), float(obs.capacity_Ah.max())
        if qlow >= qhigh:
            raise ValueError(f"{chem}: 70/30 stratification requires a nonzero experimental capacity interval")
        print(f"\n{chem}: observed range {qlow:.6g}--{qhigh:.6g} Ah", flush=True)
        # Exactly the baseline RNG stream and float32 draw convention of the initial script.
        base_rng = np.random.default_rng(np.random.SeedSequence([args.seed, CHEMISTRIES.index(chem)]))
        theta_old = base_rng.uniform(low, high, size=(args.n_original, len(names))).astype(np.float32)
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, CHEMISTRIES.index(chem), 1]))
        qargs = (sampling,module,cfg["direction"],indices,low,high,rng)
        theta_floor, p_floor = draw_conditioned(*qargs, args.n, qlow)
        theta_in, p_in = draw_conditioned(*qargs, 7*args.n//10, qlow, qhigh)
        theta_above, p_above = draw_conditioned(*qargs, 3*args.n//10, qhigh, strict_lower=True)
        theta_strat = np.vstack([theta_in,theta_above])
        theta_strat = theta_strat[rng.permutation(len(theta_strat))]
        distributions = {}
        for name, theta in (("original",theta_old),("capacity_floor",theta_floor),("capacity_stratified",theta_strat)):
            qn, qp, q, limiting = sampling.inventory_capacity(theta,module,cfg["direction"],indices)
            q = np.asarray(q,dtype=float)
            if not np.isfinite(q).all():
                raise ValueError(f"{chem}: nonfinite inventory")
            strata = np.where(q<qlow,0,np.where(q>qhigh,2,1)).astype(np.int8)
            counts = np.bincount(strata,minlength=3)
            if name != "original" and counts[0] != 0:
                raise AssertionError(f"{chem}: capacity restriction violated")
            if name == "capacity_stratified" and list(counts) != [0,7*args.n//10,3*args.n//10]:
                raise AssertionError(f"{chem}: requested quotas not met")
            distributions[name] = q
            summaries.extend(summarize(chem,name,q,obs))
            print(f"  {name:22s} below/within/above: " + "/".join(f"{100*c/len(q):.2f}%" for c in counts),flush=True)
            s = obs[["chemistry","cell_id","source_file","curve_type","capacity_Ah"]].copy()
            s["sampling_strategy"] = name
            s["fraction_draws_with_sufficient_inventory"] = 1 - np.searchsorted(np.sort(q),s.capacity_Ah.to_numpy(float),side="left")/len(q)
            per_curve.append(s)
            if args.save_draws:
                np.savez_compressed(out/f"{chem}_{name}_draws.npz", theta=theta,
                    parameter_names=np.asarray(names,dtype=str), Q_n_Ah=qn,Q_p_Ah=qp,Q_inventory_Ah=q,
                    limiting_electrode=limiting,stratum=strata, capacity_low_Ah=qlow,capacity_high_Ah=qhigh)
        payloads[chem] = (distributions,qlow,qhigh)
        recorded_band = None
        sidecar = args.metadata_dir/f"capacity_stratified_{chem}_n50000_simulated_production_70_30_v1.json"
        if sidecar.is_file():
            meta = json.loads(sidecar.read_text()).get("sampling_metadata",{})
            if "capacity_low_Ah" in meta and "capacity_high_Ah" in meta:
                recorded_band = [float(meta["capacity_low_Ah"]),float(meta["capacity_high_Ah"])]
                if not np.allclose(recorded_band,[qlow,qhigh],rtol=1e-6,atol=1e-8):
                    print(f"WARNING: {chem}: recorded production band {recorded_band} differs from current empirical range; this experiment uses current range.",flush=True)
        manifest[chem] = dict(prior_source=source,parameter_names=list(names),prior_low=low.tolist(),prior_high=high.tolist(),
            direction=cfg["direction"],Q_rated_Ah=Q_RATED[chem],capacity_low_Ah=qlow,capacity_high_Ah=qhigh,
            recorded_production_band_Ah=recorded_band,experimental_files=sorted(obs.source_file.unique().tolist()),
            accelerated_proposals=dict(capacity_floor=p_floor,within=p_in,above=p_above))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out/"capacity_sampling_by_stage.csv",index=False)
    summary[summary.curve_type.eq("all")].to_csv(out/"capacity_sampling_summary.csv",index=False)
    pd.concat(per_curve,ignore_index=True).to_csv(out/"experimental_inventory_coverage.csv",index=False)
    (out/"capacity_sampling_metadata.json").write_text(json.dumps(dict(seed=args.seed,n_original=args.n_original,n_refined=args.n,
        experimental_capacity_csv=str(args.experimental_capacities.resolve()),band="current measured min/max across all stages",
        capacity_stratified_fractions=[0,.7,.3],ocv_screen=False,prior_overrides=False,dfn_simulations=False,
        proposal_method="uniform original prior restricted to a necessary rectangular proposal region, then exact capacity rejection; no support loss",
        refined_theta_dtype="float64",histogram_target_bins=args.bins,chemistries=manifest),indent=2))
    plot_histograms(payloads, out, args.bins)
    print(f"\nSaved {out}",flush=True)


if __name__ == "__main__":
    main()
