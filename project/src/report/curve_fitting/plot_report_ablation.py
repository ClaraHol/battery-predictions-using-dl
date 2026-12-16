#!/usr/bin/env python3
"""Plot the report DFN ablation and write numerical summaries. No DFN solves."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from simulate_report_ablation import CONFIG, STRATEGIES, OUTPUT_DIR

LABELS = dict(zip(STRATEGIES, ['Original prior', 'Capacity restriction',
                             'Capacity stratification', 'Stratification + OCV']))
COLORS = dict(zip(STRATEGIES, ['#8794a3', '#0F766E', '#355BC4', '#a855a0']))
STAGES = ['efc0', 'efc50_lower', 'efc50_upper']
BAND_COLOR = '#d9b477'
BLUE = '#355BC4'
GREY = '#8794a3'
BOUND_COLOR = '#b08b51'


def experimental(chemistry, root, sampling):
    """Use measured elapsed times, with the same curve selection as capacity sampling."""
    rated, current = CONFIG[chemistry]
    files = sampling.discover_curve_files(root, sampling.CHEMISTRY_CONFIG[chemistry]['experimental_dirs'])
    rows = []
    for path in files:
        df = pd.read_parquet(path, columns=['cell_id', 'curve_type', 'time_s', 'current_A'])
        for (cell, stage), g in df[df.curve_type.isin(STAGES)].groupby(['cell_id', 'curve_type']):
            q = sampling.curve_capacity_Ah(g)
            t = pd.to_numeric(g.time_s, errors='coerce').to_numpy(float)
            i = pd.to_numeric(g.current_A, errors='coerce').to_numpy(float)
            t = t[np.isfinite(t) & np.isfinite(i)]
            if np.isfinite(q) and q > 0 and len(t) > 1:
                rows.append(dict(chemistry=chemistry, source_file=str(path), cell_id=str(cell),
                                 curve_type=stage, capacity_Ah=q,
                                 duration_ttyp=(t.max()-t.min())/abs(3600*rated/current)))
    if not rows:
        raise ValueError(f'{chemistry}: no valid experimental curves under {root}')
    return pd.DataFrame(rows)


def panel_grid(chemistries):
    cols = min(3, len(chemistries)); rows = (len(chemistries)+cols-1)//cols
    fig, axes = plt.subplots(rows, cols, figsize=(max(7,4*cols), 3.35*rows+.8), squeeze=False)
    for ax in axes.flat[len(chemistries):]:
        ax.set_visible(False)
    return fig, axes.flat


def save(fig, output, name):
    fig.savefig(output/f'{name}.pdf', bbox_inches='tight', dpi=200)
    fig.savefig(output/f'{name}.png', bbox_inches='tight', dpi=200)
    plt.close(fig)


def finish_grid(fig, handles, output, name):
    fig.legend(handles=handles, loc='upper center', ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .94 if len(fig.axes) > 3 else .85))
    save(fig, output, name)


def runtime_plot(cases, experiments, bins_by_chem, strategies, output, name):
    """Two distributions per panel, with common bins across comparisons."""
    chemistries = [c for c in experiments if all((c, s) in cases for s in strategies)]
    if not chemistries:
        return
    fig, axes = panel_grid(chemistries)
    baseline, refined = strategies
    for chem, ax in zip(chemistries, axes):
        e = experiments[chem].duration_ttyp
        bins = bins_by_chem[chem]
        ax.axvspan(e.min(), e.max(), color=BAND_COLOR, alpha=.25, lw=0)
        for strategy in (refined, baseline):
            r = cases[chem, strategy].duration_ttyp.dropna().to_numpy()
            if len(r):
                is_refined = strategy == refined
                ax.hist(r, bins=bins, density=True,
                        histtype='stepfilled' if is_refined else 'step',
                        color=BLUE if is_refined else GREY,
                        alpha=.48 if is_refined else 1,
                        linestyle='-' if is_refined else '--',
                        lw=1.5, zorder=2 if is_refined else 3)
        ax.set(xlim=(0, bins[-1]), title=chem, xlabel=r'$t_{\rm end}/t_{\rm typ}$',
               ylabel='Probability density')
    handles = [Line2D([], [], color=GREY, ls='--', lw=1.5, label=LABELS[baseline]),
               Patch(facecolor=BLUE, alpha=.48, label=LABELS[refined]),
               Patch(color=BAND_COLOR, alpha=.25, label='Experimental runtime range')]
    finish_grid(fig, handles, output, name)


def inventory_plot(cases, experiments, limits_by_chem, strategy, output, name):
    """One sampling strategy per figure; colour indicates delivered capacity."""
    chemistries = [c for c in experiments if (c, strategy) in cases]
    if not chemistries:
        return
    fig, axes = panel_grid(chemistries)
    for chem, ax in zip(chemistries, axes):
        rated = CONFIG[chem][0]
        q = experiments[chem].capacity_Ah / rated
        qlo, qhi = q.min(), q.max()
        d = cases[chem, strategy]
        cut = d[d.status.eq('voltage_event')]
        x, y = cut.Q_inventory_Ah / rated, cut.Q_delivered_Ah / rated
        inside = y.between(qlo, qhi, inclusive='both')
        lo, hi = limits_by_chem[chem]
        ax.axhspan(qlo, qhi, color=BAND_COLOR, alpha=.25, lw=0)
        for bound in (qlo, qhi):
            ax.axvline(bound, color=BOUND_COLOR, ls=':', lw=1.1)
        ax.plot([lo, hi], [lo, hi], '--', lw=1, color='.45', zorder=1)
        ax.scatter(x[~inside], y[~inside], s=7, alpha=.32, color=GREY,
                   linewidths=0, rasterized=True, zorder=2)
        ax.scatter(x[inside], y[inside], s=9, alpha=.75, color=BLUE,
                   linewidths=0, rasterized=True, zorder=3)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), title=chem,
               xlabel=r'$Q_{\rm inventory}/Q_{\rm rated}$',
               ylabel=r'$Q_{\rm delivered}/Q_{\rm rated}$')
        ax.set_aspect('equal', adjustable='box')
    handles = [Line2D([], [], marker='o', ls='', color=BLUE, markersize=4,
                      label='Delivered within experimental range'),
               Line2D([], [], marker='o', ls='', color=GREY, markersize=4,
                      label='Delivered outside experimental range'),
               Patch(color=BAND_COLOR, alpha=.25, label='Experimental capacity range'),
               Line2D([], [], color=BOUND_COLOR, ls=':', label='Inventory stratum boundaries'),
               Line2D([], [], color='.45', ls='--', label='1:1 line')]
    fig.suptitle(LABELS[strategy] + ' (voltage-cutoff terminations)', y=.995, fontsize=12)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .969),
               ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .89 if len(chemistries)>3 else .76))
    save(fig, output, name)


def capacity_stratum_summary(chem, strategy, d, qlo, qhi):
    """Match measured capacity range, retaining all attempts in denominators."""
    cut = d.status.eq('voltage_event')
    match = cut & d.Q_delivered_Ah.between(qlo, qhi, inclusive='both')
    rows = []
    for code, label in enumerate(('below', 'within', 'above')):
        group = d.stratum.eq(code)
        n, n_cut, n_match = int(group.sum()), int((group & cut).sum()), int((group & match).sum())
        rows.append(dict(chemistry=chem, strategy=strategy, inventory_stratum=label,
                         capacity_low_Ah=qlo, capacity_high_Ah=qhi,
                         n_attempted=n, n_voltage_event=n_cut, n_delivered_within=n_match,
                         fraction_delivered_within_attempted=n_match/n if n else np.nan,
                         fraction_delivered_within_voltage_events=n_match/n_cut if n_cut else np.nan,
                         fraction_of_all_matching_voltage_events=n_match/int(match.sum()) if match.any() else np.nan))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, default=OUTPUT_DIR)
    p.add_argument('--processed-root', type=Path, default=Path('/work3/s214728/battery-predictions/processed_data'))
    p.add_argument('--chemistry', action='append', choices=CONFIG)
    a = p.parse_args()
    sys.path.insert(0, str(Path('project').resolve()))
    from src.simulation_experiments import sample_capacity_stratified_parameters_prior_override as sampling
    cases = {(c,s): pd.read_csv(a.input_dir/f'{c}_{s}.csv')
             for c in (a.chemistry or CONFIG) for s in STRATEGIES
             if (a.input_dir/f'{c}_{s}.csv').is_file()}
    if not cases:
        raise FileNotFoundError(f'No simulation CSVs found in {a.input_dir}')
    chemistries = [c for c in CONFIG if any(k[0] == c for k in cases)]
    output = a.input_dir/'figures'; output.mkdir(parents=True, exist_ok=True)
    appendix = output/'appendix'; appendix.mkdir(exist_ok=True)
    experiments, bins_by_chem, limits_by_chem = {}, {}, {}
    summaries, percentiles, strata = [], [], []
    for chem in chemistries:
        exp = experiments[chem] = experimental(chem, a.processed_root, sampling)
        rated = CONFIG[chem][0]
        e = exp.duration_ttyp.to_numpy(); rlo, rhi = e.min(), e.max()
        qlo, qhi = exp.capacity_Ah.min()/rated, exp.capacity_Ah.max()/rated
        groups = [(s,cases[chem,s]) for s in STRATEGIES if (chem,s) in cases]
        for s,d in groups:
            if not np.allclose(d.capacity_low_Ah, qlo*rated) or not np.allclose(d.capacity_high_Ah, qhi*rated):
                raise ValueError(f'{chem}/{s}: experimental capacity limits changed since sampling')
        maximum = max([rhi]+[d.duration_ttyp.max() for _,d in groups if d.duration_ttyp.notna().any()])
        bins_by_chem[chem] = np.linspace(0, maximum*1.001, 56)
        limits = [0., qhi]
        for s,d in groups:
            valid = d[d.duration_s.notna()]
            cut = valid[valid.status.eq('voltage_event')]
            r = valid.duration_ttyp.to_numpy()
            if len(cut):
                x, y = cut.Q_inventory_Ah/rated, cut.Q_delivered_Ah/rated
                limits.extend([x.min(), y.min(), x.max(), y.max()])
            strata.extend(capacity_stratum_summary(chem, s, d, qlo*rated, qhi*rated))
            inside = np.sum((r >= rlo) & (r <= rhi))
            summaries.append(dict(chemistry=chem, strategy=s, n_attempted=len(d), n_success=len(valid),
                n_voltage_event=len(cut), n_horizon=int(d.status.eq('horizon').sum()),
                n_other_termination=int(d.status.eq('other_termination').sum()), n_failed=int(d.status.eq('failed').sum()),
                success_fraction=len(valid)/len(d), runtime_in_experimental_range_fraction_attempted=inside/len(d),
                runtime_in_experimental_range_fraction_success=inside/len(r) if len(r) else np.nan,
                duration_q05=np.quantile(r,.05) if len(r) else np.nan,
                duration_q50=np.quantile(r,.50) if len(r) else np.nan,
                duration_q95=np.quantile(r,.95) if len(r) else np.nan,
                median_inventory_utilization_at_voltage_cutoff=cut.inventory_utilization.median(),
                n_delivered_above_inventory_at_voltage_cutoff=int((cut.Q_delivered_Ah > cut.Q_inventory_Ah+1e-8).sum())))
            percentiles.append(exp.assign(strategy=s, n_success=len(r),
                runtime_percentile=100*np.searchsorted(np.sort(r),e,side='right')/len(r) if len(r) else np.nan))
        limits_by_chem[chem] = (min(limits), max(limits)*1.03)

    runtime_plot(cases, experiments, bins_by_chem, ('original', 'capacity_and_ocv'),
                 output, 'runtime_distributions')
    inventory_plot(cases, experiments, limits_by_chem, 'capacity_and_ocv',
                   output, 'inventory_vs_delivered_capacity')

    # Appendix: separate comparisons rather than overlaying all strategies.
    for baseline, refined in [('original', 'capacity_floor'),
                              ('original', 'capacity_stratified'),
                              ('capacity_floor', 'capacity_stratified'),
                              ('capacity_stratified', 'capacity_and_ocv')]:
        runtime_plot(cases, experiments, bins_by_chem, (baseline, refined), appendix,
                     f'runtime_{baseline}_vs_{refined}')
    for strategy in ('original', 'capacity_floor', 'capacity_stratified'):
        inventory_plot(cases, experiments, limits_by_chem, strategy, appendix,
                       f'inventory_vs_delivered_{strategy}')

    pd.DataFrame(strata).to_csv(output/'capacity_stratum_summary.csv', index=False)
    pd.DataFrame(summaries).to_csv(output/'simulation_summary.csv', index=False)
    pd.concat(percentiles,ignore_index=True).to_csv(output/'experimental_runtime_percentiles.csv',index=False)

    if ('25R','capacity_and_ocv') in cases:
        d = cases['25R','capacity_and_ocv']; cut = d[d.status.eq('voltage_event')]
        e = experiments['25R'].duration_ttyp
        fig, ax = plt.subplots(figsize=(7,4.2))
        ax.axhspan(e.min(),e.max(),color=BAND_COLOR,alpha=.25,label='Experimental runtime range')
        ax.scatter(cut.log10_D_s_p,cut.duration_ttyp,s=10,alpha=.4,color=COLORS['capacity_and_ocv'],label='Voltage-cutoff termination',rasterized=True)
        ax.axvline(-14,ls='--',color='.35',label='Proposed lower bound')
        ax.set(xlabel=r'$\log_{10}(D_{s,p}/(\mathrm{m^2\,s^{-1}}))$',ylabel=r'$t_{\rm end}/t_{\rm typ}$',title='25R: stratification + OCV, before diffusivity restriction')
        ax.legend(frameon=False,fontsize=9); fig.tight_layout(); save(fig,output,'25R_diffusivity_vs_runtime')
        d = d.assign(diffusivity_bin=pd.cut(d.log10_D_s_p,np.arange(-16,-9.5,.5),include_lowest=True), voltage_event=d.status.eq('voltage_event'))
        d.groupby('diffusivity_bin',observed=False).agg(n_attempted=('success','size'), n_success=('success','sum'), n_voltage_event=('voltage_event','sum'), median_runtime=('duration_ttyp','median')).to_csv(output/'25R_diffusivity_summary.csv')
    print(f'Saved plots and summaries to {output}')


if __name__ == '__main__':
    main()
