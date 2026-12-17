#!/usr/bin/env python3
"""Compare 25R before and after the diffusivity restriction. No DFN solves."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT = Path('project/models/report/simulation_ablation')
BEFORE, AFTER = 'capacity_and_ocv', 'capacity_ocv_diffusivity'
BLUE, GREY, BAND = '#355BC4', '#8794a3', '#d9b477'


def save(fig, output, name):
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(output/f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, default=OUTPUT)
    a = p.parse_args()
    output = a.input_dir/'figures'
    before, after = [pd.read_csv(a.input_dir/f'25R_{s}.csv') for s in (BEFORE, AFTER)]
    # Reuse the measured experimental durations from the original report analysis.
    exp = pd.read_csv(output/'experimental_runtime_percentiles.csv')
    exp = exp[(exp.chemistry == '25R') & (exp.strategy == BEFORE)]
    if exp.empty:
        raise ValueError('Run the original plot_report_ablation.py first to obtain experimental durations')
    rlo, rhi = exp.duration_ttyp.min(), exp.duration_ttyp.max()
    qlo, qhi = exp.capacity_Ah.min(), exp.capacity_Ah.max()
    for d in (before, after):
        if not (np.allclose(d.capacity_low_Ah, qlo) and np.allclose(d.capacity_high_Ah, qhi)):
            raise ValueError('Experimental capacity limits differ from saved simulation limits')
    if not after.log10_D_s_p.between(-14, -10).all():
        raise ValueError('Restricted diffusivity prior violated')

    r0, r1 = [d.duration_ttyp.dropna().to_numpy() for d in (before, after)]
    if not len(r0) or not len(r1):
        raise ValueError('Both strategies need successful simulations')
    bins = np.linspace(0, max(rhi, r0.max(), r1.max())*1.001, 56)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axvspan(rlo, rhi, color=BAND, alpha=.25, lw=0, label='Experimental runtime range')
    ax.hist(r1, bins=bins, density=True, histtype='stepfilled', color=BLUE, alpha=.48,
            label='With diffusivity restriction')
    ax.hist(r0, bins=bins, density=True, histtype='step', color=GREY, linestyle='--', lw=1.5,
            label='Without diffusivity restriction')
    ax.set(title='25R', xlabel=r'$t_{\rm end}/t_{\rm typ}$', ylabel='Probability density', xlim=(0,bins[-1]))
    ax.legend(frameon=False, fontsize=9)
    save(fig, output, '25R_runtime_before_vs_after_diffusivity')

    rated = 2.5
    cut = after[after.status.eq('voltage_event')]
    x, y = cut.Q_inventory_Ah/rated, cut.Q_delivered_Ah/rated
    inside = cut.Q_delivered_Ah.between(qlo, qhi)
    limit = max([qhi/rated]+x.tolist()+y.tolist())*1.03
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.axhspan(qlo/rated,qhi/rated,color=BAND,alpha=.25,lw=0,label='Experimental capacity range')
    for bound in (qlo/rated,qhi/rated):
        ax.axvline(bound, color='#b08b51', ls=':', lw=1.1)
    ax.plot([0,limit],[0,limit],'--',color='.45',lw=1,label='1:1 line')
    ax.scatter(x[~inside], y[~inside], s=7, alpha=.32, color=GREY, linewidths=0,
               rasterized=True, label='Delivered outside experimental range')
    ax.scatter(x[inside], y[inside], s=9, alpha=.75, color=BLUE, linewidths=0,
               rasterized=True, label='Delivered within experimental range')
    ax.set(title='25R: with diffusivity restriction', xlabel=r'$Q_{\rm inventory}/Q_{\rm rated}$',
           ylabel=r'$Q_{\rm delivered}/Q_{\rm rated}$', xlim=(0,limit), ylim=(0,limit), aspect='equal')
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5,-.15))
    save(fig, output, '25R_inventory_after_diffusivity')

    rows = []
    for strategy,d,r in ((BEFORE,before,r0),(AFTER,after,r1)):
        cut = d[d.status.eq('voltage_event')]
        matched = np.count_nonzero((r>=rlo)&(r<=rhi))
        rows.append(dict(strategy=strategy, n_attempted=len(d), n_success=len(r),
                         n_voltage_event=len(cut), n_runtime_within=matched,
                         success_fraction=len(r)/len(d),
                         runtime_in_experimental_range_fraction_success=matched/len(r),
                         runtime_in_experimental_range_fraction_attempted=matched/len(d),
                         median_inventory_utilization_at_voltage_cutoff=cut.inventory_utilization.median()))
    summary = pd.DataFrame(rows)
    summary.to_csv(output/'25R_diffusivity_comparison.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
