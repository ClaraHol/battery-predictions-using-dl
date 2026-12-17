#!/usr/bin/env python3
"""Plot matched simulated parameter-recovery results (no model inference).

Run from the repository root, or supply --input-dir and --output-dir.
Each input CSV must contain both model generations and both architectures.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

CHEMISTRIES = ['25R', 'HG2', 'M1A', 'MJ1', 'PA', 'PBC', 'PD', 'VTC5A', 'VTC6']
PARAMETERS = {
    'D_s_n': r'$D_{s,n}$', 'D_s_p': r'$D_{s,p}$',
    'k_n': r'$k_n$', 'k_p': r'$k_p$', 'D_e': r'$D_e$',
    'sigma_e': r'$\sigma_e$', 'R_f': r'$R_f$',
    'eps_s_n': r'$\epsilon_{s,n}$', 'eps_s_p': r'$\epsilon_{s,p}$',
    'theta_n_init': r'$\theta_{n,\mathrm{init}}$',
    'theta_p_init': r'$\theta_{p,\mathrm{init}}$',
}
MODELS = ['mlp', 'nsf']
GENERATIONS = ['original', 'production']
GENERATION_LABELS = {'original': 'Original sampling', 'production': 'Refined sampling'}
DEFAULT_INPUT = Path('project/models/report/validation_inference/full_matched_5000')
COLORS = {'mlp': '#355BC4', 'nsf': '#0F766E'}


def load_results(folder):
    frames = []
    for chem in CHEMISTRIES:
        path = folder / f'metrics_{chem}_both_matched.csv'
        frame = pd.read_csv(path)
        if not frame['chemistry'].eq(chem).all():
            raise ValueError(f'Unexpected chemistry in {path}')
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data['parameter'] = data['parameter'].str.split(' [', n=1, regex=False).str[0]
    keys = ['chemistry', 'generation', 'model', 'parameter']
    expected = pd.MultiIndex.from_product(
        [CHEMISTRIES, GENERATIONS, MODELS, PARAMETERS], names=keys)
    actual = pd.MultiIndex.from_frame(data[keys])
    if actual.has_duplicates or len(actual) != len(expected) or not expected.difference(actual).empty:
        raise ValueError('Expected exactly one result per chemistry/generation/model/parameter (396 rows).')
    if not data['validation_strategy'].eq(data['generation']).all():
        raise ValueError('Expected matching validation distributions for both generations.')
    if not np.isfinite(data[['r2', 'normalized_rmse']].to_numpy()).all():
        raise ValueError('Non-finite recovery metrics; inspect input CSVs.')
    if (data.r2 > 1 + 1e-8).any() or (data.normalized_rmse < 0).any():
        raise ValueError('Invalid R2 or NRMSE values.')
    if (data.groupby(['chemistry', 'generation'])['n'].nunique() != 1).any():
        raise ValueError('Inconsistent validation sample counts within a chemistry/generation.')
    data['nrmse_percent'] = 100 * data['normalized_rmse']
    return data


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(folder / f'{name}.{ext}', dpi=250, bbox_inches='tight')
    plt.close(fig)


def heatmaps(data, generation, metric, output):
    """Stack MLP and NSF panels, sharing a fixed scale across generations."""
    is_r2 = metric == 'r2'
    low = min(0., data[metric].min()) if is_r2 else 0.
    high = 1. if is_r2 else max(5., 5 * np.ceil(data[metric].max() / 5))
    cmap = plt.get_cmap('Blues' if is_r2 else 'Oranges')
    norm = Normalize(low, high)
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.0), sharex=True,
                             layout='constrained')
    fig.suptitle(f'{GENERATION_LABELS[generation]} strategy',
                 fontsize=13)
    for ax, model in zip(axes, MODELS):
        matrix = (data.loc[(data.generation == generation) & (data.model == model)]
                  .pivot(index='chemistry', columns='parameter', values=metric)
                  .reindex(index=CHEMISTRIES, columns=PARAMETERS).to_numpy())
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect='auto')
        ax.set_title(model.upper(), loc='left', fontweight='bold', fontsize=12)
        ax.set_yticks(range(len(CHEMISTRIES)), CHEMISTRIES)
        ax.set_xticks(range(len(PARAMETERS)), list(PARAMETERS.values()))
        ax.tick_params(length=0)
        for i, j in np.ndindex(matrix.shape):
            value = matrix[i, j]
            rgb = cmap(norm(value))[:3]
            luminance = np.dot(rgb, [.299, .587, .114])
            ax.text(j, i, f'{value:.2f}' if is_r2 else f'{value:.1f}',
                    ha='center', va='center', fontsize=9,
                    color='white' if luminance < .53 else '#172033')
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(len(PARAMETERS) + 1) - .5, minor=True)
        ax.set_yticks(np.arange(len(CHEMISTRIES) + 1) - .5, minor=True)
        ax.grid(which='minor', color='white', linewidth=.7)
        ax.tick_params(which='minor', bottom=False, left=False)
    axes[-1].tick_params(axis='x', labelsize=10)
    fig.colorbar(image, ax=axes, pad=.025, shrink=.92,
                 label=r'$R^2$' if is_r2 else 'Normalized RMSE (% of original prior width)')
    save(fig, output, f'{generation}_{metric}_heatmaps')


def mean_recovery(summary, output):
    """Equal-weight chemistry means, ordered by production MLP recovery."""
    means = (summary[summary.generation == 'production']
             .pivot(index='parameter', columns='model', values='mean_r2')
             .sort_values('mlp'))
    y = np.arange(len(means))
    fig, ax = plt.subplots(figsize=(7.1, 4.9), layout='constrained')
    for model, offset in [('mlp', -.15), ('nsf', .15)]:
        ax.barh(y + offset, means[model], height=.27, color=COLORS[model],
                label=model.upper())
    ax.set_yticks(y, [PARAMETERS[p] for p in means.index])
    ax.set_xlabel(r'Mean $R^2$ across chemistries')
    ax.set_xlim(min(0., means.min().min()), 1.)
    ax.axvline(0, color='.35', linewidth=.7)
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.legend(loc='lower right', frameon=False)
    save(fig, output, 'production_mean_r2_by_parameter')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    output = args.output_dir or args.input_dir / 'figures'
    data = load_results(args.input_dir)
    summary = (data.groupby(['generation', 'model', 'parameter'], sort=False)
               .agg(mean_r2=('r2', 'mean'), mean_nrmse=('normalized_rmse', 'mean'),
                    n_chemistries=('chemistry', 'nunique')).reset_index())
    for generation in GENERATIONS:
        heatmaps(data, generation, 'r2', output)
        heatmaps(data, generation, 'nrmse_percent', output / 'appendix')
    mean_recovery(summary, output)
    summary.to_csv(output / 'parameter_recovery_macro_summary.csv', index=False)
    print(f'Plotted {len(data)} metric rows from {len(CHEMISTRIES)} chemistries -> {output}')


if __name__ == '__main__':
    main()
