#!/usr/bin/env python3
"""Evaluate saved MLP/NSF models on independent simulated validation data.

Parameter coordinates: the five log-uniform targets stay in log10 space.
Default: evaluate original MLP/NSF on historical validation embeddings and
production MLP/NSF on independent refined validation curves.
Use --generation original or production to evaluate only one generation.
An explicit --validation-file with --generation both runs a common full-curve test.
Only load trusted local model/dataset files (PyTorch/pickle deserialization).
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

CHEMISTRIES = ('25R', 'HG2', 'M1A', 'MJ1', 'PA', 'PBC', 'PD', 'VTC5A', 'VTC6')
ORIGINAL_VALIDATION_DIR = Path(
    '/zhome/e3/5/167986/Desktop/battery-predictions-using-dl/project/models/Validation_simulations'
)
# Historical observation bounds from generate_simulations.py, NOT new priors.
OLD_EMBEDDING = dict(zip(CHEMISTRIES, [
    (2.5, 4.2, 2.5, 1.25), (2.5, 4.2, 3, 1.5), (2, 2.6, 1.1, .55),
    (2.5, 4.2, 3.5, 3.5), (2.75, 4.2, 74.273, 24.33),
    (2.75, 4.2, 76, 25.43), (2.5, 4.15, 83.456, 28),
    (2.5, 4.25, 2.5, 2.5), (2.5, 4.25, 3, .6),
]))


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def model_paths(root, chem, generation):
    production = generation == 'production'
    sub = Path('production') / chem if production else Path(chem)
    suffix = '_production' if production else ''
    return (root / 'MLP_models' / sub / f'mlp_{chem}{suffix}.pt',
            root / 'SBI_models' / sub / f'inference_{chem}{suffix}.pkl',
            root / 'SBI_models' / sub / f'training_data_index_{chem}{suffix}.pt')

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



def get_models(root, chem, generation, device):
    mlp_path, nsf_path, index_path = model_paths(root, chem, generation)
    checkpoint = load(mlp_path)
    names = list(checkpoint['parameter_names'])
    low = torch.as_tensor(checkpoint['prior_min']).float()
    high = torch.as_tensor(checkpoint['prior_max']).float()
    if low.shape != (11,) or high.shape != (11,) or not torch.all(high > low):
        raise ValueError('Invalid MLP prior bounds')
    cfg = checkpoint.get('model_config', {})
    net = ResidualNetRegressor(
        int(cfg.get('in_features', 100)), int(cfg.get('out_features', 11)),
        int(cfg.get('hidden_features', 256)), int(cfg.get('num_blocks', 9)),
        float(cfg.get('dropout_probability', .2)), bool(cfg.get('use_batch_norm', True)),
    ).to(device)
    net.load_state_dict(checkpoint['model_state_dict'], strict=True)
    net.eval()
    if generation == 'production':
        index = load(index_path)
        if list(index['parameter_names']) != names:
            raise ValueError('NSF/MLP parameter ordering differs')
        if not (torch.allclose(low, torch.as_tensor(index['active_prior_low']).float()) and
                torch.allclose(high, torch.as_tensor(index['active_prior_high']).float())):
            raise ValueError('NSF/MLP active prior bounds differ')
        embedding = checkpoint['embedding_config']
        for k in ('V_cut_lb', 'V_cut_ub', 't_typ_s'):
            if not np.isclose(float(embedding[k]), float(index['embedding_config'][k])):
                raise ValueError(f'NSF/MLP embedding differs: {k}')
        if int(embedding.get('n_points', 100)) != 100 or int(index['embedding_config'].get('n_points', 100)) != 100:
            raise ValueError('Expected 100-D embedding')
    else:
        vmin, vmax, q, i = OLD_EMBEDDING[chem]
        embedding = dict(V_cut_lb=vmin, V_cut_ub=vmax, t_typ_s=3600*q/i)
    with nsf_path.open('rb') as f:
        inference = pickle.load(f)
    estimator = None
    for attr in ('posterior_estimator', '_posterior_estimator', '_neural_net'):
        candidate = getattr(inference, attr, None)
        if candidate is not None and hasattr(candidate, 'sample'):
            estimator = candidate
            break
    if estimator is None:
        raise TypeError(f'No directly sampleable NSF estimator in {nsf_path}')
    estimator = estimator.to(device).eval()
    print(f'{generation}: {mlp_path}\n  {nsf_path}\n  embedding={embedding}', flush=True)
    return net, estimator, names, low, high, embedding


def read_validation(path, chem, names):
    payload = load(path)
    if isinstance(payload, (tuple, list)) and len(payload) == 2:
        theta, obs = payload
        curves = False
        success = torch.ones(len(theta), dtype=torch.bool)
    elif isinstance(payload, dict) and 'theta' in payload:
        theta = payload['theta']
        if 'parameter_names' in payload and list(payload['parameter_names']) != names:
            raise ValueError('Validation parameter order differs from model')
        meta_chem = payload.get('metadata', {}).get('chemistry', payload.get('chemistry'))
        if meta_chem is not None and meta_chem != chem:
            raise ValueError('Validation chemistry differs from requested chemistry')
        curves = 'curves' in payload
        obs = payload['curves' if curves else 'x']
        success = torch.as_tensor(payload.get('success', torch.ones(len(theta))), dtype=torch.bool)
    else:
        raise ValueError('Expected (theta, x) or a simulation payload with theta and curves/x; not saved predictions')
    theta, obs = torch.as_tensor(theta).float(), torch.as_tensor(obs).float()
    if theta.shape != (len(obs), 11) or success.shape != (len(obs),):
        raise ValueError('Invalid validation tensor shapes')
    if curves:
        if obs.ndim != 3 or obs.shape[-1] != 2:
            raise ValueError('Expected [N, points, 2] time/voltage curves')
        valid = success & torch.isfinite(theta).all(1)
    else:
        if obs.shape != (len(theta), 100):
            raise ValueError('Expected [N,100] observations')
        valid = success & torch.isfinite(theta).all(1) & torch.isfinite(obs).all(1)
    ids = torch.where(valid)[0]
    return theta[ids], obs[ids], ids, curves, len(theta)


def interpolate_curves(curves):
    times, volts, keep = [], [], []
    for i, curve in enumerate(curves.numpy()):
        t, v = curve[np.isfinite(curve).all(axis=1)].T
        t, indices = np.unique(t, return_index=True)
        v = v[indices]
        if len(t) < 2 or t[-1] <= t[0]:
            continue
        t = t - t[0]
        grid = np.linspace(0, t[-1], 100)
        times.append(grid)
        volts.append(np.interp(grid, t, v))
        keep.append(i)
    if not keep:
        raise ValueError('No valid full curves')
    return np.stack(times), np.stack(volts), torch.tensor(keep)


def embed(t, v, cfg):
    lo, hi, typ = (float(cfg[k]) for k in ('V_cut_lb', 'V_cut_ub', 't_typ_s'))
    if hi <= lo or typ <= 0:
        raise ValueError('Invalid embedding normalization')
    return torch.from_numpy(np.sqrt((t/typ)**2 + ((v-lo)/(hi-lo))**2).astype(np.float32))


@torch.inference_mode()
def predict(net, estimator, x, low, high, device, samples, batch):
    mlp, nsf, leakage = [], [], []
    low, high = low.to(device), high.to(device)
    for start in range(0, len(x), batch):
        xb = x[start:start+batch].to(device)
        z = net(xb)
        mlp.append((z * (high-low) + low).cpu())
        draws = estimator.sample((samples,), condition=xb)
        # SBI conditional estimators return [samples, conditions, parameters].
        if len(xb) == 1 and draws.shape == (samples, 11):
            draws = draws.unsqueeze(1)
        if draws.shape != (samples, len(xb), 11):
            raise RuntimeError(f'Unexpected NSF sample shape: {tuple(draws.shape)}; try --batch-size 1')
        nsf.append(draws.mean(0).cpu())
        leakage.append(((draws < low) | (draws > high)).any(-1).float().mean(0).cpu())
        if start == 0 or (start // batch + 1) % 100 == 0:
            print(f'  {min(start+batch,len(x))}/{len(x)}', flush=True)
    mlp, nsf, leakage = map(torch.cat, (mlp, nsf, leakage))
    if not (torch.isfinite(mlp).all() and torch.isfinite(nsf).all()):
        raise ValueError('Nonfinite predictions; no silent model-specific row exclusions')
    return mlp, nsf, leakage


def metrics(true, pred, low, high, names, chem, generation, model):
    y, p = true.double().numpy(), pred.double().numpy()
    width = (high-low).double().numpy()
    err = p-y
    residual = np.sum(err**2, axis=0)
    total = np.sum((y-y.mean(0))**2, axis=0)
    rows = []
    for i, name in enumerate(names):
        r2 = 1-residual[i]/total[i] if total[i] > 0 else np.nan
        corr = np.corrcoef(y[:,i], p[:,i])[0,1] if np.std(y[:,i]) > 0 and np.std(p[:,i]) > 0 else np.nan
        rows.append(dict(chemistry=chem, generation=generation, model=model,
                         parameter=name, n=len(y), rmse=np.sqrt(np.mean(err[:,i]**2)),
                         normalized_rmse=np.sqrt(np.mean(err[:,i]**2))/width[i],
                         normalized_mae=np.mean(np.abs(err[:,i]))/width[i],
                         normalized_bias=np.mean(err[:,i])/width[i], r2=r2, pearson_r=corr))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chemistry', required=True, choices=CHEMISTRIES)
    parser.add_argument('--generation', choices=['original','production','both'], default='both',
                        help='Default: both generations on their matching validation data')
    parser.add_argument('--validation-file', type=Path, help='Override the matching validation path; with both, explicitly evaluate on one common full-curve dataset')
    parser.add_argument('--models-root', type=Path, default=Path('project/models'))
    parser.add_argument('--output-dir', type=Path, default=Path('project/models/report/validation_inference'))
    parser.add_argument('--n-samples', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--voltage-noise', type=float, default=0., help='Optional shared voltage noise SD in V for full curves only')
    parser.add_argument('--previous-results', type=Path, help='Optional historical prediction .pt for row-by-row check')
    args = parser.parse_args()
    if min(args.n_samples, args.batch_size) < 1 or args.voltage_noise < 0:
        parser.error('Invalid sample count, batch size or noise')
    chem, root = args.chemistry, args.models_root
    generations = ['original', 'production'] if args.generation == 'both' else [args.generation]
    default_paths = {
        'original': ORIGINAL_VALIDATION_DIR / f'dataset_{chem}.pt',
        'production': root / 'simulation_experiments/capacity_stratified/validation/simulations' / f'capacity_stratified_{chem}_n10000_simulated_validation_70_30_v1.pt',
    }
    paths = {g: args.validation_file or default_paths[g] for g in generations}
    # Check both inputs before starting expensive posterior sampling.
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f'Validation dataset not found: {path}')
    ref = load(model_paths(root, chem, 'original')[0])
    names = list(ref['parameter_names'])
    low, high = (torch.as_tensor(ref[k]).float() for k in ('prior_min','prior_max'))
    # Load original training vectors once, for both independence checks.
    old_training = root / 'Full_simulations' / f'dataset_{chem}.pt'
    training_vectors = None
    if old_training.is_file():
        train = load(old_training)[0]
        training_vectors = set(map(tuple, torch.as_tensor(train).float().numpy()))
        del train
    else:
        print('Original training dataset unavailable; independence not checked.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for generation in generations:
        torch.manual_seed(args.seed)
        path = paths[generation]
        true, obs, ids, curves, attempted = read_validation(path, chem, names)
        if not curves and (generation == 'production' or
                           (args.generation == 'both' and args.validation_file is not None)):
            parser.error('Production or common-dataset comparisons require full curves, not historical embeddings')
        if curves:
            t, v, keep = interpolate_curves(obs)
            true, ids = true[keep], ids[keep]
            if args.voltage_noise:
                v += np.random.default_rng(args.seed).normal(0, args.voltage_noise, v.shape)
        elif args.voltage_noise:
            parser.error('Cannot add voltage noise to already embedded observations')
        if len(true) == 0:
            raise ValueError('No valid validation rows')
        if training_vectors is not None:
            overlap = training_vectors & set(map(tuple, true.numpy()))
            if overlap:
                raise ValueError(f'{len(overlap)} validation vectors duplicate original training vectors')
        validation_strategy = generation if args.validation_file is None else (
            'common' if args.generation == 'both' else 'custom')
        print(f'{chem} / {generation}: {len(true)}/{attempted} usable validation rows from {path}', flush=True)
        net, estimator, model_names, active_low, active_high, cfg = get_models(root, chem, generation, args.device)
        if names != model_names:
            raise ValueError('Parameter ordering differs from historical model')
        x = embed(t, v, cfg) if curves else obs
        mlp, nsf, leakage = predict(net, estimator, x, active_low, active_high, args.device, args.n_samples, args.batch_size)
        payload = dict(chemistry=chem, parameter_names=names, theta_true=true,
                       prior_min=low, prior_max=high, active_prior_min=active_low, active_prior_max=active_high,
                       validation_file=str(path), validation_indices=ids, generation=generation,
                       validation_strategy=validation_strategy,
                       n_attempted=attempted, n_samples=args.n_samples, seed=args.seed,
                       voltage_noise=args.voltage_noise, embedding_config=cfg,
                       nsf_prior_outside_fraction=leakage)
        for model, p in [('mlp',mlp),('nsf',nsf)]:
            error = p-true
            mse = (error/(high-low)).square().mean(0)
            payload.update({f'{model}_predictions':p, f'{model}_errors':error,
                            f'{model}_feature_mse':mse, f'{model}_overall_mse':mse.mean(),
                            f'{model}_normalized_errors':error/(high-low)})
            model_rows = metrics(true,p,low,high,names,chem,generation,model)
            for row in model_rows:
                row.update(validation_strategy=validation_strategy, validation_file=str(path))
            rows.extend(model_rows)
        payload['error_convention'] = 'predicted minus true; feature/overall MSE normalized by original prior widths'
        tag = 'full_curves' if curves else 'historical_embedding'
        out = args.output_dir / f'validation_{chem}_{generation}_{tag}.pt'
        torch.save(payload,out)
        print(f'Saved {out}', flush=True)
        if args.previous_results and generation == 'original':
            previous = load(args.previous_results)
            if list(previous['parameter_names']) != names or previous['theta_true'].shape != true.shape or not torch.allclose(previous['theta_true'].float(),true,atol=1e-6,rtol=0):
                print('Historical ground truth differs in values/order; cannot compare row-by-row.')
            else:
                print('Historical ground truth matches in the same order.')
                for model in ('mlp','nsf'):
                    old = previous[f'{model}_predictions'].float()
                    new = payload[f'{model}_predictions']
                    if old.shape != new.shape:
                        raise ValueError('Previous prediction shape mismatch')
                    print(f'{model}: mean absolute prediction difference / original prior width = {((new-old).abs()/(high-low)).mean():.6g}')
        del net, estimator
    table = pd.DataFrame(rows)
    if args.generation == 'both':
        tag = 'matched' if args.validation_file is None else 'common_full_curves'
    out = args.output_dir / f'metrics_{chem}_{args.generation}_{tag}.csv'
    table.to_csv(out,index=False)
    print(table[['generation','model','parameter','normalized_rmse','r2']].to_string(index=False))
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
