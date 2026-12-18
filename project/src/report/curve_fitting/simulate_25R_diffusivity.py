#!/usr/bin/env python3
"""25R-only diffusivity-prior ablation. Run from the repository root.
Reuses the original report driver's solve_one and physical helpers.
"""
import argparse
import importlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from simulate_report_ablation import solve_one, physical
import numpy as np
import pandas as pd

SOURCE = Path('project/models/report/initial_ocv_screening/25R_capacity_and_ocv_draws.npz')
OUTPUT = Path('project/models/report/simulation_ablation')
STRATEGY = 'capacity_ocv_diffusivity'


def select_draws(source, n, seed, sampling):
    with np.load(source, allow_pickle=False) as data:
        names = data['parameter_names'].tolist()
        ds = sampling.find_param_index(names, 'D_s_p')
        theta, strata = data['theta'], data['stratum']
        eligible = (theta[:, ds] >= -14.) & (theta[:, ds] <= -10.)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0, 4]))
        ix = []
        for code, count in ((1, 7*n//10), (2, 3*n//10)):
            candidates = np.flatnonzero(eligible & (strata == code))
            if len(candidates) < count:
                raise ValueError(f'Insufficient eligible draws in stratum {code}: {len(candidates)} < {count}')
            ix.extend(rng.choice(candidates, count, replace=False))
        ix = np.asarray(ix, dtype=int)
        rng.shuffle(ix)
        return (ix, theta[ix], strata[ix], data['Q_inventory_Ah'][ix], names, ds,
                float(data['capacity_low_Ah']), float(data['capacity_high_Ah']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=2000)
    p.add_argument('--workers', type=int, default=int(os.environ.get('LSB_DJOB_NUMPROC') or 4))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--output-dir', type=Path, default=OUTPUT)
    a = p.parse_args()
    if a.n < 10 or a.n % 10 or a.workers < 1:
        p.error('n must be a positive multiple of 10 and workers must be positive')
    sys.path.insert(0, str(Path('project').resolve()))
    from src.simulation_experiments import sample_capacity_stratified_parameters_prior_override as sampling
    from src.simulation.battery_simulator import simulator  # check before starting workers

    cfg = sampling.CHEMISTRY_CONFIG['25R']
    module = importlib.import_module(cfg['params_module'])
    ix, theta, strata, q, names, ds, qlo, qhi = select_draws(a.source, a.n, a.seed, sampling)
    if names != list(module.params_log) or [n.split()[0] for n in names] != [n.split()[0] for n in module.params_log_flag]:
        raise ValueError('Parameter ordering mismatch')
    _, _, _, indices = sampling.prior_arrays(module)
    q_check = sampling.inventory_capacity(theta, module, cfg['direction'], indices)[2]
    if not np.allclose(q, q_check, rtol=1e-6, atol=1e-8):
        raise ValueError('Saved inventory differs from current module')
    if not np.array_equal(strata, np.where(q < qlo, 0, np.where(q > qhi, 2, 1))):
        raise ValueError('Invalid capacity strata')
    vlo, vhi = sampling.chemistry_voltage_window(module, cfg)
    params = module.params_setting(physical(theta[0], module))
    if not np.allclose([params['Lower voltage cut-off [V]'], params['Upper voltage cut-off [V]']], [vlo, vhi]):
        raise ValueError('Simulation voltage limits differ from OCV screen')
    ocv = sampling.initial_ocv_values(theta, module, indices)
    ocv_pass = sampling.voltage_valid_mask(ocv, vlo, vhi, 0.)
    if not ocv_pass.all():
        raise ValueError('OCV screen violated')

    rated, current = 2.5, -1.25
    ttyp = abs(3600*rated/current)
    horizon = 3*abs(int(3700*rated/current))
    print(f'25R: {a.n} diffusivity-restricted simulations on {a.workers} workers', flush=True)
    tasks = [(row, cfg['params_module'], current, horizon) for row in theta]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results, curves = zip(*pool.map(solve_one, tasks))

    df = pd.DataFrame(results, columns=['duration_s', 'status', 'termination', 'failure_reason'])
    df['chemistry'], df['strategy'] = '25R', STRATEGY
    df['source_draw_index'], df['stratum'] = ix, strata
    df['seed'], df['source_file'] = a.seed, str(a.source)
    df['Q_rated_Ah'], df['current_A'], df['t_typ_s'], df['t_horizon_s'] = rated, current, ttyp, horizon
    df['capacity_low_Ah'], df['capacity_high_Ah'], df['Q_inventory_Ah'] = qlo, qhi, q
    df['initial_ocv_V'], df['ocv_pass'], df['log10_D_s_p'] = ocv, ocv_pass, theta[:, ds]
    df['success'] = df.status != 'failed'
    df['duration_ttyp'] = df.duration_s / ttyp
    df['Q_delivered_Ah'] = abs(current)*df.duration_s/3600
    df['inventory_utilization'] = df.Q_delivered_Ah / df.Q_inventory_Ah.where(df.Q_inventory_Ah > 0)
    df = pd.concat([df, pd.DataFrame(theta, columns=names)], axis=1)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    stem = a.output_dir / f'25R_{STRATEGY}'
    df.to_csv(stem.with_suffix('.csv'), index=False)
    offsets = np.r_[0, np.cumsum([len(curve) for curve in curves], dtype=np.int64)]
    np.savez_compressed(stem.with_name(stem.name + '_curves.npz'),
                        curves=np.concatenate(curves, axis=0), offsets=offsets, source_draw_index=ix)
    print(f'Success: {df.success.mean():.1%}; saved {stem}.csv and curves NPZ', flush=True)


if __name__ == '__main__':
    main()
