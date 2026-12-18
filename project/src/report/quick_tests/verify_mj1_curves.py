#!/usr/bin/env python3
"""Inspect raw MJ1 experimental curves without changing or excluding data."""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SPECS = {'EFC0': ('early_curve', 'time_s'),
         'EFC50 lower': ('lower_curve', 'lower_curve_time'),
         'EFC50 upper': ('upper_curve', 'upper_curve_time')}
COLORS = {'EFC0': 'tab:blue', 'EFC50 lower': 'tab:orange', 'EFC50 upper': 'tab:green'}


def load(path, columns):
    return pd.read_csv(path, usecols=columns, dtype={'cell_id': str})


def short(cell):
    match = re.search(r'Cell(\d+)', cell)
    return 'Cell ' + match[1] if match else cell


def inspect(cell, kind, frame, weight, current):
    vcol, tcol = SPECS[kind]
    v = pd.to_numeric(frame[vcol], errors='coerce').to_numpy(float)
    t = pd.to_numeric(frame[tcol], errors='coerce').to_numpy(float)
    valid = np.isfinite(v) & np.isfinite(t)
    x, y = t[valid], v[valid]
    dt = np.diff(x)
    duration = x[-1] - x[0] if len(x) >= 2 else np.nan
    flags = []
    if len(x) < 2: flags.append('missing_or_too_short')
    if not valid.all(): flags.append('nonfinite_rows')
    if np.any(dt < 0): flags.append('time_reversal')
    if np.any(dt == 0): flags.append('duplicate_time')
    if len(x) >= 2:
        if y[-1] >= y[0]: flags.append('not_net_discharge')
        if y[0] < 4.0: flags.append('low_initial_voltage')
        if y[-1] > 2.7: flags.append('high_final_voltage')
        if y.min() < 2.4 or y.max() > 4.3: flags.append('outside_reference_voltage')
        if duration < 1800 or duration > 4500: flags.append('unusual_duration')
    if kind != 'EFC0' and not np.isfinite(weight): flags.append('invalid_weight')
    row = dict(cell_id=cell, curve_type=kind, rows=len(t), finite_pairs=len(x),
               nonfinite_pairs=int((~valid).sum()), duration_s=duration,
               initial_time_s=x[0] if len(x) else np.nan,
               final_time_s=x[-1] if len(x) else np.nan,
               initial_voltage_V=y[0] if len(y) else np.nan,
               final_voltage_V=y[-1] if len(y) else np.nan,
               min_voltage_V=y.min() if len(y) else np.nan,
               max_voltage_V=y.max() if len(y) else np.nan,
               time_reversals=int((dt < 0).sum()), duplicate_times=int((dt == 0).sum()),
               max_time_gap_s=dt.max() if len(dt) else np.nan,
               estimated_capacity_Ah=current*duration/3600 if duration > 0 and not np.any(dt < 0) else np.nan,
               assumed_current_A=current, weight=weight, flags=';'.join(flags) or 'none')
    # Preserve row order and gaps; only shift the time origin for visual comparison.
    return row, (t - x[0] if len(x) else t, v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('/work3/claho/battery_datasets/processed'))
    p.add_argument('--output-dir', type=Path, default=Path('outputs/mj1_curve_quality'))
    p.add_argument('--current', type=float, default=3.5, help='Assumed discharge current magnitude in A, for capacity estimates only')
    a = p.parse_args()
    if not np.isfinite(a.current) or a.current <= 0: p.error('--current must be positive and finite')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    meta = load(a.data_dir/'metadata_combined.csv', ['cell_id','source_dataset','cycle_life'])
    meta = meta[meta.source_dataset.eq('elt')].copy()
    if meta.empty or meta.cell_id.isna().any() or meta.cell_id.duplicated().any():
        raise ValueError('Missing or duplicate MJ1 metadata identifiers')
    early = load(a.data_dir/'all_efc0_curves.csv', ['cell_id','early_curve','time_s'])
    late = load(a.data_dir/'all_efc50_curves.csv', ['cell_id','lower_curve','lower_curve_time','upper_curve','upper_curve_time','weight'])
    cells = sorted(meta.cell_id, key=lambda c: int(re.search(r'Cell(\d+)',c)[1]) if re.search(r'Cell(\d+)',c) else 0)
    expected = set(cells)
    inventory = []
    for name, df in [('EFC0',early),('EFC50',late)]:
        ids = set(df.loc[df.cell_id.str.startswith('elt_',na=False),'cell_id'])
        for cell in sorted(expected | ids):
            inventory.append(dict(cell_id=cell, stage=name, in_metadata=cell in expected, in_curves=cell in ids))
        print(f'{name}: {len(ids)} MJ1 IDs; missing={sorted(expected-ids)}; extra={sorted(ids-expected)}')
    pd.DataFrame(inventory).to_csv(a.output_dir/'MJ1_inventory.csv',index=False)
    early = early[early.cell_id.isin(expected)]
    late = late[late.cell_id.isin(expected)]
    rows, curves = [], {}
    for cell in cells:
        e, l = early[early.cell_id.eq(cell)], late[late.cell_id.eq(cell)]
        w = pd.to_numeric(l.weight,errors='coerce').to_numpy(float)
        finite = w[np.isfinite(w)]
        weight = float(finite[0]) if len(finite) and np.allclose(finite,finite[0],rtol=0,atol=1e-10) and 0 <= finite[0] <= 1 and not np.isinf(w).any() else np.nan
        for kind in SPECS:
            row, curve = inspect(cell,kind,e if kind=='EFC0' else l,weight if kind!='EFC0' else np.nan,a.current)
            row['cycle_life'] = meta.loc[meta.cell_id.eq(cell),'cycle_life'].iloc[0]
            row['missing_weight_rows'] = int(np.isnan(w).sum()) if kind!='EFC0' else 0
            rows.append(row); curves[cell,kind] = curve
    quality = pd.DataFrame(rows)
    quality.to_csv(a.output_dir/'MJ1_curve_quality.csv',index=False)
    for filename, kinds in [('MJ1_efc0_curves.png',['EFC0']),('MJ1_efc50_curves.png',['EFC50 lower','EFC50 upper'])]:
        fig, axes = plt.subplots(1,len(kinds),figsize=(8*len(kinds),5),squeeze=False,sharey=True)
        for ax, kind in zip(axes[0],kinds):
            for cell in cells:
                ax.plot(*curves[cell,kind],label=short(cell),lw=1.2)
            ax.set(title=kind,xlabel='Elapsed time (s)',ylabel='Voltage (V)'); ax.grid(alpha=.2)
            ax.legend(fontsize=8,ncol=2)
        fig.tight_layout(); fig.savefig(a.output_dir/filename,dpi=200); plt.close(fig)
    fig, axes = plt.subplots(int(np.ceil(len(cells)/4)),4,figsize=(16,3.4*int(np.ceil(len(cells)/4))),squeeze=False,sharex=True,sharey=True)
    for ax, cell in zip(axes.flat,cells):
        for kind in SPECS: ax.plot(*curves[cell,kind],label=kind,color=COLORS[kind],lw=1.2)
        ax.set_title(short(cell)); ax.grid(alpha=.2); ax.set_xlabel('Elapsed time (s)'); ax.set_ylabel('Voltage (V)')
    for ax in list(axes.flat)[len(cells):]: ax.set_visible(False)
    axes.flat[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(a.output_dir/'MJ1_individual_curves.png',dpi=200); plt.close(fig)
    print(f'Metadata cells: {len(cells)} (expected 14); curve slots: {len(quality)}; usable pairs >=2: {(quality.finite_pairs>=2).sum()}')
    print(quality[['cell_id','curve_type','duration_s','initial_voltage_V','final_voltage_V','flags']].to_string(index=False))
    print(f'Outputs: {a.output_dir}')

if __name__ == '__main__':
    main()
