#!/usr/bin/env python3
"""Isolate the equilibrium initial-OCV screen after 0/70/30 capacity sampling.

Place in project/src/report/ next to plot_capacity_constrained_sampling.py.
Run from repository root after that script has run with --save-draws.
Reuse the exact saved capacity-stratified draws and recorded original prior.
Refill rejected draws independently within their original capacity stratum.
No chemistry-specific parameter-bound overrides, no DFN solves, no changes to
production data. The M1A voltage window follows the production screen (3.6 V).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_capacity_constrained_sampling import CHEMISTRIES, DEFAULT_OUTPUT, draw_conditioned

OUTPUT = Path('project/models/report/initial_ocv_screening')
STRATA = {1: 'within', 2: 'above'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chemistry', action='append', choices=CHEMISTRIES)
    p.add_argument('--input-dir', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--output-dir', type=Path, default=OUTPUT)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--bins', type=int, default=65)
    p.add_argument('--max-refill-candidates', type=int, default=2_000_000,
                   help='Maximum capacity-conditioned candidates tested per stratum during refill.')
    p.add_argument('--save-draws', action='store_true')
    p.add_argument('--scalar-ocv', action='store_true', help='Use the unmodified production scalar evaluator rather than validated vectorization.')
    a = p.parse_args()
    if a.seed < 0 or a.bins < 10 or a.max_refill_candidates < 1:
        p.error('Require seed >= 0, bins >= 10, max-refill-candidates >= 1.')
    return a


def evaluated_array(value, n):
    if hasattr(value, 'evaluate'):
        value = value.evaluate()
    a = np.asarray(value, dtype=float)
    if a.size != n:
        raise ValueError(f'Expected {n} OCP values; received shape {a.shape}')
    return a.reshape(-1)


def make_ocv_evaluator(sampling, module, indices, theta, force_scalar=False):
    """Use vectorized chemistry OCPs if verified against the exact scalar screen."""
    def scalar(t):
        return sampling.initial_ocv_values(t, module, indices)

    def vector(t, convert):
        n = len(t)
        neg = convert(np.asarray(t[:, indices['theta_n_init']], dtype=float))
        pos = convert(np.asarray(t[:, indices['theta_p_init']], dtype=float))
        return evaluated_array(module.cathode_ocp(pos), n) - evaluated_array(module.anode_ocp(neg), n)

    if not force_scalar:
        # The parameter modules may use NumPy or PyBaMM symbolic functions.
        probes = theta[np.linspace(0, len(theta)-1, min(64, len(theta)), dtype=int)]
        expected = scalar(probes)
        candidates = [('numpy', lambda x: x)]
        try:
            import pybamm
            candidates.append(('pybamm.Vector', pybamm.Vector))
        except (ImportError, AttributeError):
            pass
        for name, convert in candidates:
            try:
                actual = vector(probes, convert)
                if np.allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True):
                    def run(t, convert=convert):
                        # Bounded batches avoid very large symbolic arrays.
                        return np.concatenate([vector(t[i:i+10000], convert)
                                               for i in range(0, len(t), 10000)]) if len(t) else np.empty(0)
                    return run, name
            except Exception:
                continue
    return scalar, 'production scalar evaluator'


def screen(sampling, ocv, vlo, vhi):
    return sampling.voltage_valid_mask(ocv, vlo, vhi, 0.0)


def refill(sampling, module, cfg, indices, low, high, qlo, qhi, code,
           theta, voltage, evaluate, vlo, vhi, rng, limit):
    """Preserve valid independent draws; refill exactly the rejected quota."""
    valid = screen(sampling, voltage, vlo, vhi)
    parts = [theta[valid]]
    vparts = [voltage[valid]]
    target, count, tested = len(theta), int(valid.sum()), 0
    successes = count
    while count < target and tested < limit:
        # Estimate pass probability from the capacity-conditioned pool only.
        rate = max((successes + 1)/(target + tested + 2), 1e-4)
        batch = min(max(128, math.ceil(1.15*(target-count)/rate)), 50_000, limit-tested)
        lower, upper = (qlo, qhi) if code == 1 else (qhi, None)
        candidates, _ = draw_conditioned(sampling, module, cfg['direction'], indices,
                                         low, high, rng, batch, lower, upper,
                                         strict_lower=(code == 2))
        v = evaluate(candidates)
        good = screen(sampling, v, vlo, vhi)
        successes += int(good.sum())
        tested += len(candidates)
        t_take = candidates[good][:target-count]
        v_take = v[good][:target-count]
        parts.append(t_take)
        vparts.append(v_take)
        count += len(t_take)
        print(f'    {STRATA[code]} refill: {count}/{target} accepted; {tested} additional candidates evaluated', flush=True)
    if count != target:
        raise RuntimeError(f'{module.__name__}/{STRATA[code]}: only {count}/{target} pass after {tested} refill candidates. No quota relaxation or fallback applied.')
    return np.concatenate(parts), np.concatenate(vparts), tested


def stats(chem, stratum, v, mask, vlo, vhi):
    v = np.asarray(v)
    finite = np.isfinite(v)
    n = len(v)
    low = int(np.sum(finite & (v <= vlo)))
    high = int(np.sum(finite & (v >= vhi)))
    invalid = int((~finite).sum())
    passed = int(mask.sum())
    assert low + high + invalid + passed == n
    return dict(chemistry=chem, stratum=stratum, n_before=n, n_pass=passed,
                n_rejected=n-passed, n_at_or_below_lower=low, n_at_or_above_upper=high,
                n_nonfinite=invalid, fraction_pass=passed/n, fraction_rejected=1-passed/n,
                fraction_at_or_below_lower=low/n, fraction_at_or_above_upper=high/n,
                fraction_nonfinite=invalid/n, voltage_lower_V=vlo, voltage_upper_V=vhi)


def distribution_stats(chem, name, q, v, stratum):
    rows = []
    for code, label in [(None, 'all'), *STRATA.items()]:
        mask = np.ones(len(q), dtype=bool) if code is None else stratum == code
        row = dict(chemistry=chem, sampling_strategy=name, stratum=label, n_draws=int(mask.sum()))
        for data, unit, field in [(q[mask], 'Ah', 'inventory'), (v[mask], 'V', 'ocv')]:
            data = data[np.isfinite(data)]
            for k, p in [('min',0),('q05',.05),('q25',.25),('median',.5),('q75',.75),('q95',.95),('max',1)]:
                row[f'{field}_{k}_{unit}'] = float(np.quantile(data,p)) if len(data) else np.nan
        rows.append(row)
    return rows


def plot_ocv(payloads, output, bins):
    cols = min(3, len(payloads)); rows = math.ceil(len(payloads)/cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6*cols,3.45*rows), squeeze=False)
    hist_rows = []
    for ax, (chem, (before, after, vlo, vhi, rejected)) in zip(axes.flat, payloads.items()):
        finite = before[np.isfinite(before)]
        lo = min(vlo, float(finite.min()) if len(finite) else vlo, float(after.min()))
        hi = max(vhi, float(finite.max()) if len(finite) else vhi, float(after.max()))
        width = (hi-lo)/bins
        edges = [lo]
        for a,b,minimum in [(lo,vlo,5),(vlo,vhi,20),(vhi,hi,5)]:
            if b > a:
                edges.extend(np.linspace(a,b,max(minimum,math.ceil((b-a)/width))+1)[1:])
        edges = np.asarray(edges)
        ax.axvspan(vlo,vhi,color='#E9A23B',alpha=.18,zorder=0)
        for cutoff in (vlo,vhi):
            ax.axvline(cutoff,color='#A65E09',linestyle=':',lw=1)
        for name, values, color in [('capacity_stratified',before,'#526579'),('capacity_and_ocv',after,'#355BC4')]:
            valid = values[np.isfinite(values)]
            counts = np.histogram(valid,bins=edges)[0]
            # Keep all finite values and normalize over finite OCV draws only.
            # Nonfinite OCVs are counted separately in the screening CSV.
            assert counts.sum() == len(valid)
            density = counts/len(valid)/np.diff(edges) if len(valid) else np.zeros(len(counts))
            if name == 'capacity_and_ocv':
                ax.stairs(density,edges,fill=True,color=color,alpha=.16,lw=0,zorder=2)
            ax.stairs(density,edges,color=color,lw=1.6,linestyle='--' if name == 'capacity_stratified' else '-',zorder=3 if name == 'capacity_and_ocv' else 4)
            hist_rows.extend(dict(chemistry=chem,sampling_strategy=name,bin_left_V=a,bin_right_V=b,count=int(c),n_finite=len(valid),probability_density=d) for a,b,c,d in zip(edges[:-1],edges[1:],counts,density))
        ax.set_title(f'{chem}  |  {100*rejected:.1f}% rejected')
        ax.set_xlabel('Initial equilibrium OCV (V)'); ax.set_ylabel('Probability density')
        ax.set_ylim(bottom=0); ax.grid(axis='y',alpha=.18)
        ax.spines[['right','top']].set_visible(False)
    for ax in list(axes.flat)[len(payloads):]: ax.set_visible(False)
    handles = [Line2D([0],[0],color='#526579',linestyle='--',lw=1.6,label='Capacity stratification only'),
               Line2D([0],[0],color='#355BC4',lw=1.6,label='Capacity + OCV screening'),
               Patch(facecolor='#E9A23B',alpha=.18,label='Allowed voltage window')]
    fig.legend(handles=handles,loc='upper center',ncol=1 if cols == 1 else 3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.75 if cols == 1 else .88 if rows == 1 else .94))
    for ext in ('png','pdf'):
        fig.savefig(output/f'initial_ocv_distributions.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(hist_rows).to_csv(output/'initial_ocv_histogram_bins.csv',index=False)


def main():
    args = parse_args()
    project = Path.cwd()/'project'
    if not (project/'src/simulation/parameters').is_dir():
        raise RuntimeError('Run from the repository root.')
    sys.path.insert(0,str(project.resolve()))
    from src.simulation_experiments import sample_capacity_stratified_parameters_prior_override as sampling
    meta_path = args.input_dir/'capacity_sampling_metadata.json'
    meta = json.loads(meta_path.read_text())
    if meta.get('ocv_screen') is not False or meta.get('prior_overrides') is not False:
        raise ValueError('Input must be the unscreened capacity-only experiment, without prior overrides.')
    out = args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    summaries, dist_rows, audit, payloads = [], [], {}, {}
    for chem in CHEMISTRIES:
        if args.chemistry and chem not in args.chemistry: continue
        cfg = sampling.CHEMISTRY_CONFIG[chem]
        module = importlib.import_module(cfg['params_module'])
        names, _, _, indices = sampling.prior_arrays(module)
        source = args.input_dir/f'{chem}_capacity_stratified_draws.npz'
        if not source.is_file():
            raise FileNotFoundError(f'{source}: rerun plot_capacity_constrained_sampling.py --save-draws')
        record = meta['chemistries'][chem]
        low, high = np.asarray(record['prior_low'],dtype=float),np.asarray(record['prior_high'],dtype=float)
        if list(record['parameter_names']) != list(names) or record['direction'] != cfg['direction']:
            raise ValueError(f'{chem}: saved parameter ordering/direction differs from current module.')
        with np.load(source,allow_pickle=False) as data:
            theta = np.asarray(data['theta'],dtype=float)
            qlo, qhi = float(data['capacity_low_Ah']), float(data['capacity_high_Ah'])
            stratum = np.asarray(data['stratum'],dtype=np.int8)
            q_saved = np.asarray(data['Q_inventory_Ah'],dtype=float)
            if data['parameter_names'].tolist() != list(names): raise ValueError(f'{chem}: invalid saved parameter ordering')
        if theta.ndim != 2 or theta.shape[1] != 11 or not np.isfinite(theta).all() or np.any(theta < low) or np.any(theta > high):
            raise ValueError(f'{chem}: invalid theta or outside recorded original prior')
        n = len(theta)
        if n < 10 or n % 10 or len(stratum) != n or not np.array_equal(np.bincount(stratum,minlength=3),[0,7*n//10,3*n//10]):
            raise ValueError(f'{chem}: saved capacity-stratified quotas are not 0/70/30.')
        if not np.allclose([qlo,qhi],[record['capacity_low_Ah'],record['capacity_high_Ah']],rtol=0,atol=1e-10):
            raise ValueError(f'{chem}: saved capacity boundaries differ from metadata.')
        q = sampling.inventory_capacity(theta,module,cfg['direction'],indices)[2]
        actual = np.where(q<qlo,0,np.where(q>qhi,2,1))
        if not np.allclose(q,q_saved,rtol=1e-6,atol=1e-8) or not np.array_equal(actual,stratum):
            raise ValueError(f'{chem}: inventory mismatch; check current physical constants against saved draws.')
        vlo,vhi = sampling.chemistry_voltage_window(module,cfg)
        evaluate, method = make_ocv_evaluator(sampling,module,indices,theta,args.scalar_ocv)
        print(f'\n{chem}: OCV window ({vlo:g}, {vhi:g}) V; evaluator={method}',flush=True)
        v = evaluate(theta); keep = screen(sampling,v,vlo,vhi)
        rng = np.random.default_rng(np.random.SeedSequence([args.seed,CHEMISTRIES.index(chem),2]))
        whole = stats(chem,'all',v,keep,vlo,vhi)
        summaries.append(whole)
        parts, voltages, codes, refill_counts = [], [], [], {}
        print(f'  {whole["n_rejected"]}/{n} rejected ({100*whole["fraction_rejected"]:.2f}%)',flush=True)
        for code,label in STRATA.items():
            mask = stratum == code
            row = stats(chem,label,v[mask],keep[mask],vlo,vhi)
            t_new,v_new,tested = refill(sampling,module,cfg,indices,low,high,qlo,qhi,code,theta[mask],v[mask],evaluate,vlo,vhi,rng,args.max_refill_candidates)
            row['n_additional_candidates_evaluated'] = tested
            summaries.append(row)
            parts.append(t_new); voltages.append(v_new); codes.append(np.full(len(t_new),code,dtype=np.int8))
            refill_counts[label] = tested
        whole['n_additional_candidates_evaluated'] = sum(refill_counts.values())
        order = rng.permutation(n)
        final_theta = np.concatenate(parts)[order]; final_v = np.concatenate(voltages)[order]; final_stratum = np.concatenate(codes)[order]
        qn,qp,final_q,limiting = sampling.inventory_capacity(final_theta,module,cfg['direction'],indices)
        assert screen(sampling,final_v,vlo,vhi).all()
        assert np.array_equal(np.where(final_q<qlo,0,np.where(final_q>qhi,2,1)),final_stratum)
        assert np.array_equal(np.bincount(final_stratum,minlength=3),[0,7*n//10,3*n//10])
        dist_rows.extend(distribution_stats(chem,'capacity_stratified',q,v,stratum))
        dist_rows.extend(distribution_stats(chem,'capacity_and_ocv',final_q,final_v,final_stratum))
        payloads[chem] = (v,final_v,vlo,vhi,whole['fraction_rejected'])
        # Save the per-draw voltage audit even without --save-draws.
        pd.DataFrame(dict(draw_index=np.arange(n),stratum=stratum,inventory_Ah=q,initial_ocv_V=v,ocv_pass=keep)).to_csv(out/f'{chem}_ocv_before_screen.csv',index=False)
        if args.save_draws:
            np.savez_compressed(out/f'{chem}_capacity_and_ocv_draws.npz',theta=final_theta,parameter_names=np.asarray(names,dtype=str),Q_n_Ah=qn,Q_p_Ah=qp,Q_inventory_Ah=final_q,initial_ocv_V=final_v,limiting_electrode=limiting,stratum=final_stratum,capacity_low_Ah=qlo,capacity_high_Ah=qhi)
        audit[chem] = dict(input_file=str(source.resolve()),prior_low=low.tolist(),prior_high=high.tolist(),parameter_names=list(names),direction=cfg['direction'],capacity_low_Ah=qlo,capacity_high_Ah=qhi,voltage_lower_V=vlo,voltage_upper_V=vhi,ocv_evaluator=method,refill_candidates=refill_counts,n_final=n)
    if not payloads: raise ValueError('No chemistries selected.')
    pd.DataFrame(summaries).to_csv(out/'ocv_screening_summary.csv',index=False)
    pd.DataFrame(dist_rows).to_csv(out/'ocv_capacity_distribution_summary.csv',index=False)
    (out/'ocv_screening_metadata.json').write_text(json.dumps(dict(seed=args.seed,source_metadata=str(meta_path.resolve()),capacity_fractions=[0,.7,.3],ocv_screen=True,ocv_margin_V=0.0,prior_overrides=False,dfn_simulations=False,notes='Strict equilibrium OCV limits; M1A uses corrected 3.6 V upper limit. Rejected draws independently refilled within the same capacity stratum. Histogram density conditional on finite OCV; nonfinite cases reported separately.',chemistries=audit),indent=2))
    plot_ocv(payloads,out,args.bins)
    print(f'\nSaved {out}',flush=True)


if __name__ == '__main__':
    main()
