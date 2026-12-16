#!/usr/bin/env python3
"""Small DFN prior ablation for the report. Run from the repository root.
Each chemistry/strategy writes one CSV of attempted solves and one compressed
NPZ of full voltage-time curves; no checkpoints. Curve i is stored in
curves[offsets[i]:offsets[i+1]], aligned with CSV row i (zero-based).
"""
import argparse
import gc
import importlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
import pandas as pd

CONFIG = {
    '25R': (2.5, -1.25), 'HG2': (3.0, -1.5), 'M1A': (1.1, -.55),
    'MJ1': (3.5, 3.5), 'PA': (74.273, 24.33), 'PBC': (76., 25.43),
    'PD': (83.456, 28.), 'VTC5A': (2.5, 2.5), 'VTC6': (3., .6),
}
STRATEGIES = ('original', 'capacity_floor', 'capacity_stratified', 'capacity_and_ocv')
CAPACITY_DIR = Path('project/models/report/capacity_constrained_sampling')
OCV_DIR = Path('project/models/report/initial_ocv_screening')
OUTPUT_DIR = Path('project/models/report/simulation_ablation')


def physical(row, module):
    return [10.**float(v) if int(flag) else float(v)
            for v, flag in zip(row, module.params_log_flag.values())]


def solve_one(task):
    row, module_name, current, horizon = task
    from src.simulation.battery_simulator import simulator
    module = importlib.import_module(module_name)
    try:
        solution = simulator(module.params_setting(physical(row, module)), current, horizon)
        if isinstance(solution, str):
            raise RuntimeError(solution)
        t = np.asarray(solution['Time [s]'].entries).ravel()
        v = np.asarray(solution['Terminal voltage [V]'].entries).ravel()
        if (len(t) < 2 or t.shape != v.shape or not np.isfinite(t).all()
                or not np.isfinite(v).all() or np.any(np.diff(t) < 0)
                or abs(t[0]) > 1e-5 or t[-1] <= t[0] or t[-1] > horizon + 1e-3):
            raise ValueError('Invalid voltage-time solution')
        termination = str(getattr(solution, 'termination', 'unknown'))
        if 'event' in termination.lower() and 'voltage' in termination.lower():
            status = 'voltage_event'
        elif np.isclose(t[-1], horizon, rtol=1e-7, atol=1e-3):
            status = 'horizon'
        else:
            status = 'other_termination'
        return (float(t[-1] - t[0]), status, termination, ''), np.column_stack((t, v))
    except Exception as exc:
        return (np.nan, 'failed', '', f'{type(exc).__name__}: {exc}'), np.empty((0, 2))
    finally:
        gc.collect()


def select_draws(source, strategy, n, rng):
    with np.load(source, allow_pickle=False) as data:
        strata = data['stratum']
        if strategy in ('capacity_stratified', 'capacity_and_ocv'):
            ix = np.concatenate([rng.choice(np.flatnonzero(strata == code), k, replace=False)
                                 for code, k in ((1, 7*n//10), (2, 3*n//10))])
            rng.shuffle(ix)
        else:
            ix = rng.choice(len(strata), n, replace=False)
        return (ix, data['theta'][ix], strata[ix], data['Q_inventory_Ah'][ix],
                data['parameter_names'].tolist(), float(data['capacity_low_Ah']),
                float(data['capacity_high_Ah']))


def run_case(args, chemistry, strategy, sampling, pool):
    cfg = sampling.CHEMISTRY_CONFIG[chemistry]
    module = importlib.import_module(cfg['params_module'])
    rated, current = CONFIG[chemistry]
    ttyp = abs(3600*rated/current)
    horizon = 3*abs(int(3700*rated/current))
    directory = args.ocv_dir if strategy == 'capacity_and_ocv' else args.capacity_dir
    source = directory / f'{chemistry}_{strategy}_draws.npz'
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, list(CONFIG).index(chemistry), STRATEGIES.index(strategy)]))
    ix, theta, strata, q, names, qlo, qhi = select_draws(source, strategy, args.n, rng)
    if names != list(module.params_log) or [n.split()[0] for n in names] != [n.split()[0] for n in module.params_log_flag]:
        raise ValueError(f'{source}: parameter ordering mismatch')
    _, _, _, indices = sampling.prior_arrays(module)
    q_check = sampling.inventory_capacity(theta, module, cfg['direction'], indices)[2]
    if not np.allclose(q, q_check, rtol=1e-6, atol=1e-8):
        raise ValueError(f'{source}: saved inventory differs from current module')
    if not np.array_equal(strata, np.where(q < qlo, 0, np.where(q > qhi, 2, 1))):
        raise ValueError(f'{source}: invalid capacity strata')
    if strategy != 'original' and np.any(strata == 0):
        raise ValueError(f'{source}: capacity floor violated')
    ds = sampling.find_param_index(names, 'D_s_p')
    if chemistry == '25R' and not np.any(theta[:, ds] < -14):
        raise ValueError(f'{source}: expected pre-override 25R draws including log10(D_s_p) < -14')
    vlo, vhi = sampling.chemistry_voltage_window(module, cfg)
    params = module.params_setting(physical(theta[0], module))
    if not np.allclose([params['Lower voltage cut-off [V]'], params['Upper voltage cut-off [V]']], [vlo, vhi]):
        raise ValueError(f'{chemistry}: simulator voltage limits differ from OCV screen ({vlo}, {vhi} V)')
    ocv = sampling.initial_ocv_values(theta, module, indices)
    ocv_pass = sampling.voltage_valid_mask(ocv, vlo, vhi, 0.)
    if strategy == 'capacity_and_ocv' and not ocv_pass.all():
        raise ValueError(f'{source}: OCV screen violated')

    print(f'{chemistry:5s} {strategy:22s}: {args.n} simulations', flush=True)
    tasks = [(row, cfg['params_module'], current, horizon) for row in theta]
    results, curves = zip(*pool.map(solve_one, tasks))
    df = pd.DataFrame(results, columns=['duration_s', 'status', 'termination', 'failure_reason'])
    df['chemistry'], df['strategy'] = chemistry, strategy
    df['source_draw_index'], df['stratum'] = ix, strata
    df['seed'], df['source_file'] = args.seed, str(source)
    df['Q_rated_Ah'], df['current_A'], df['t_typ_s'], df['t_horizon_s'] = rated, current, ttyp, horizon
    df['capacity_low_Ah'], df['capacity_high_Ah'], df['Q_inventory_Ah'] = qlo, qhi, q
    df['initial_ocv_V'], df['ocv_pass'], df['log10_D_s_p'] = ocv, ocv_pass, theta[:, ds]
    df['success'] = df.status != 'failed'
    df['duration_ttyp'] = df.duration_s / ttyp
    df['Q_delivered_Ah'] = abs(current)*df.duration_s/3600
    df['inventory_utilization'] = df.Q_delivered_Ah / df.Q_inventory_Ah.where(df.Q_inventory_Ah > 0)
    df = pd.concat([df, pd.DataFrame(theta, columns=names)], axis=1)
    stem = args.output_dir / f'{chemistry}_{strategy}'
    df.to_csv(stem.with_suffix('.csv'), index=False)
    # Store every returned time-voltage pair without padding or resampling.
    # Failed solves have empty slices; the offsets retain CSV row alignment.
    offsets = np.r_[0, np.cumsum([len(curve) for curve in curves], dtype=np.int64)]
    np.savez_compressed(stem.with_name(stem.name + '_curves.npz'),
                        curves=np.concatenate(curves, axis=0), offsets=offsets,
                        source_draw_index=ix)
    print(f'  Success: {df.success.mean():.1%}; voltage events: {(df.status == "voltage_event").mean():.1%}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chemistry', action='append', choices=CONFIG)
    p.add_argument('--strategy', action='append', choices=STRATEGIES)
    p.add_argument('--n', type=int, default=2000, help='Attempts per chemistry/strategy')
    p.add_argument('--workers', type=int, default=int(os.environ.get('LSB_DJOB_NUMPROC') or os.environ.get('SLURM_CPUS_PER_TASK') or 4))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--capacity-dir', type=Path, default=CAPACITY_DIR)
    p.add_argument('--ocv-dir', type=Path, default=OCV_DIR)
    p.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    a = p.parse_args()
    if a.n < 10 or a.n % 10 or a.workers < 1:
        p.error('n must be a positive multiple of 10; workers must be positive')
    sys.path.insert(0, str(Path('project').resolve()))
    from src.simulation_experiments import sample_capacity_stratified_parameters_prior_override as sampling
    from src.simulation.battery_simulator import simulator  # check dependency before starting workers
    a.output_dir.mkdir(parents=True, exist_ok=True)
    chemistries, strategies = a.chemistry or list(CONFIG), a.strategy or STRATEGIES
    for chemistry in chemistries:
        for strategy in strategies:
            directory = a.ocv_dir if strategy == 'capacity_and_ocv' else a.capacity_dir
            path = directory / f'{chemistry}_{strategy}_draws.npz'
            if not path.is_file():
                raise FileNotFoundError(f'{path}: rerun the capacity/OCV script with --save-draws')
    print(f'{len(chemistries)*len(strategies)*a.n:,} planned attempts on {a.workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for chemistry in chemistries:
            for strategy in strategies:
                run_case(a, chemistry, strategy, sampling, pool)


if __name__ == '__main__':
    main()
