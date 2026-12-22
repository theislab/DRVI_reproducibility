# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:light
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: python_apptainer
#     language: python
#     name: python_apptainer
# ---

# # Statistics of DRVI factors across the benchmark datasets
#
# For the main DRVI model of each of the six benchmark datasets: the maximum gene score of every non-vanished factor and the maximum absolute
# latent value of every factor.

# # Imports

# +
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

import drvi
from drvi_notebooks.utils.data import get_data_info
from drvi_notebooks.utils.run_info import get_run_info_for_dataset
# -

import warnings
warnings.filterwarnings('ignore')

import mplscience
mplscience.set_style()

# # Config

# +
proj_dir = Path(os.getcwd()).parent.parent
output_dir = proj_dir / 'plots' / 'stats_across_datasets'
output_dir.mkdir(parents=True, exist_ok=True)

datasets = {
    'immune_hvg': 'Immune',
    'pancreas_scvelo': 'Developmental pancreas',
    'hlca': 'HLCA',
    'pbmc_covid_hvg': 'PBMC COVID',
    'zebrafish_hvg': 'Daniocell',
    'norman_hvg': 'CRISPR screen',
}
# K fixed a priori: 32 (Immune, pancreas), 64 (HLCA, PBMC COVID), 256 (CRISPR screen, Daniocell; benchmark default, seed 1).
# Pancreas: benchmark model with the two-layer encoder (128, 128), seed 1. The other main models come from run_info.
run_overrides = {
    'pancreas_scvelo': Path('~/workspace/train_logs/DRVI_runs__DRVI_5.0/pancreas_scvelo/runs/drvi_20261102-153410-383516').expanduser(),
    'norman_hvg': Path('~/workspace/train_logs/DRVI_runs__DRVI_5.0/norman_hvg/runs/drvi_20261010-072546-237205').expanduser(),
    'zebrafish_hvg': Path('~/workspace/train_logs/DRVI_runs__DRVI_5.0/zebrafish_hvg/runs/drvi_20261009-222834-531611').expanduser(),
}
vanished_threshold = 1.0   # a factor is vanished if max |z| over all cells < 1
# -

# # Factor statistics
#
# For every factor: the maximum gene score over its two directions (`calculate_interpretability_scores`, "OOD") and the maximum absolute latent
# value over all cells. Factor titles are the paper's (`latent_v2_5.h5ad` when it exists).

# +
def factor_stats(dataset):
    adata = sc.read(get_data_info(dataset, '4.3')['data_path'])
    run_path = run_overrides.get(dataset, None) or Path(get_run_info_for_dataset(dataset).run_dirs['DRVI'])
    embed = sc.read(run_path / 'latent.h5ad')
    try:
        model = drvi.model.DRVI.load(run_path / 'model.pt', adata, prefix='v_0_1_0_')
    except Exception:
        model = drvi.model.DRVI.load(run_path / 'model.pt', adata)
    model.set_latent_dimension_stats(embed, vanished_threshold=vanished_threshold)
    model.calculate_interpretability_scores(embed, 'OOD')
    titles = embed.var['title'].values
    titles_file = run_path / 'latent_v2_5.h5ad'
    if titles_file.exists():
        titled = sc.read_h5ad(titles_file, backed='r')
        assert (titled.var_names == embed.var_names).all()
        titles = titled.var['title'].values
    return pd.DataFrame({
        'dataset': datasets[dataset],
        'factor': titles,
        'vanished': embed.var['vanished'].values,
        'max gene score': np.maximum(embed.varm['OOD_combined_positive'].max(axis=1), embed.varm['OOD_combined_negative'].max(axis=1)),
        'max |z|': np.maximum(embed.var['max'].abs(), embed.var['min'].abs()).values,
    })


stats_df = pd.concat([factor_stats(dataset) for dataset in datasets], ignore_index=True)
# -

# # Maximum gene score per factor
#
# For every non-vanished factor, the maximum gene score over its two directions.

fac_df = stats_df[~stats_df['vanished']].drop(columns='vanished').reset_index(drop=True)
fac_df.round(4).to_csv(output_dir / 'max_gene_score_per_factor.csv', index=False)
summary = fac_df.groupby('dataset', sort=False).agg(**{'non-vanished factors': ('factor', 'size'),
                                                       'below 0.5': ('max gene score', lambda v: int((v < 0.5).sum())),
                                                       'below 0.1': ('max gene score', lambda v: int((v < 0.1).sum())),
                                                       'median max gene score': ('max gene score', 'median')})
summary.loc['all'] = [len(fac_df), int((fac_df['max gene score'] < 0.5).sum()), int((fac_df['max gene score'] < 0.1).sum()), fac_df['max gene score'].median()]
summary.round(2).to_csv(output_dir / 'max_gene_score_per_factor_summary.csv')
summary.round(2)

# Violin plot of the maximum gene score per factor (log scale), saved as `max_gene_score_per_factor.pdf`.
# The dashed line marks 0.5 (a reference level, not used in any ranking) and the dotted line the 0.1 display cut-off of the interpretability figures.

floor = 1e-3   # scores below the floor (one Daniocell factor) are drawn at the floor
plot_datasets = list(datasets.values())
fig, ax = plt.subplots(figsize=(9.5, 4))
rng = np.random.RandomState(0)
for k, dataset in enumerate(plot_datasets):
    sub = fac_df[fac_df['dataset'] == dataset]
    values = np.log10(np.maximum(sub['max gene score'].values, floor))
    parts = ax.violinplot([values], positions=[k], widths=0.8, showextrema=False)
    for body in parts['bodies']:
        body.set_facecolor('#c6dbef'); body.set_edgecolor('none'); body.set_alpha(0.7)
    ax.scatter(k + rng.uniform(-0.18, 0.18, len(values)), values, s=10, color='#08519c', alpha=0.85, zorder=3)
    n_low, n = int(summary.loc[dataset, 'below 0.5']), int(summary.loc[dataset, 'non-vanished factors'])
    ax.text(k, values.max() + 0.25, f'{n_low}/{n}\n({100 * n_low / n:.0f}%) < 0.5', ha='center', va='bottom', fontsize=8)
for level, style, label in [(0.5, dict(color='#d62728', ls='--'), '0.5'), (0.1, dict(color='0.5', ls=':'), 'display cut-off 0.1')]:
    ax.axhline(np.log10(level), lw=1, **style)
    ax.text(len(plot_datasets) - 0.5, np.log10(level), f' {label}', color=style['color'], fontsize=8, va='center', ha='left')
log_min, log_max = np.log10(max(fac_df['max gene score'].min(), floor)), np.log10(fac_df['max gene score'].max())
yticks = np.arange(np.floor(log_min), np.ceil(log_max) + 1)
ax.set_yticks(yticks)
ax.set_yticklabels([(f'<= {10.0 ** t:g}' if t <= np.log10(floor) else f'{10.0 ** t:g}') for t in yticks], fontsize=9)
ax.set_ylim(log_min - 0.3, log_max + 1.0)
ax.set_xticks(range(len(plot_datasets)))
ax.set_xticklabels(plot_datasets, rotation=20, ha='right', fontsize=9)
ax.set_ylabel('maximum gene score of the factor', fontsize=9)
ax.set_title('Maximum gene score per non-vanished factor', fontsize=10)
fig.tight_layout()
fig.savefig(output_dir / 'max_gene_score_per_factor.pdf', bbox_inches='tight')
plt.show()

# # Maximum absolute latent value per factor (vanished factors)
#
# For every latent dimension of the main models, the maximum over all cells of the absolute posterior mean. A factor is vanished if this value is
# below 1. Saved as `max_abs_latent_per_factor.pdf`. Immune DR 25 (Fig. 2d) is marked.

z_df = stats_df[['dataset', 'factor', 'max |z|', 'vanished']]
z_df.round(4).to_csv(output_dir / 'max_abs_latent_per_factor.csv', index=False)
z_summary = z_df.groupby('dataset', sort=False).agg(**{'K': ('factor', 'size'), 'non-vanished': ('vanished', lambda v: int((~v).sum())),
                                                       'vanished': ('vanished', 'sum'),
                                                       'largest vanished max |z|': ('max |z|', lambda v: v[v < vanished_threshold].max() if (v < vanished_threshold).any() else np.nan),
                                                       'smallest non-vanished max |z|': ('max |z|', lambda v: v[v >= vanished_threshold].min())})
z_summary.round(3)

short_names = {'Developmental pancreas': 'Pancreas', 'CRISPR screen': 'CRISPR'}
fig, ax = plt.subplots(figsize=(9.5, 4.2))
rng = np.random.RandomState(0)
for k, dataset in enumerate(plot_datasets):
    sub = z_df[z_df['dataset'] == dataset]
    x = k + rng.uniform(-0.2, 0.2, len(sub))
    colors = np.where(sub['vanished'], '#e6550d', '#3182bd')
    ax.scatter(x, sub['max |z|'], s=10, c=colors, alpha=0.85, zorder=3)
    if dataset == 'Immune':
        dr25 = np.where(sub['factor'].values == 'DR 25')[0][0]
        ax.scatter(x[dr25], sub['max |z|'].values[dr25], s=110, facecolors='none', edgecolors='black', lw=1.5, zorder=4)
        ax.annotate(f"DR 25: {sub['max |z|'].values[dr25]:.1f}", xy=(x[dr25], sub['max |z|'].values[dr25]), xytext=(x[dr25] + 0.35, sub['max |z|'].values[dr25] * 3),
                    fontsize=9, arrowprops=dict(arrowstyle='-', lw=0.8))
ax.axhline(vanished_threshold, color='black', ls='--', lw=1.2)
ax.text(-0.45, vanished_threshold * 1.15, 'threshold 1', fontsize=9)
ax.set_yscale('log')
ax.set_xticks(range(len(plot_datasets)))
ax.set_xticklabels([f"{short_names.get(d, d)}\n(K={int(z_summary.loc[d, 'K'])})\n{int(z_summary.loc[d, 'non-vanished'])} / {int(z_summary.loc[d, 'vanished'])}"
                    for d in plot_datasets], fontsize=9)
ax.set_ylabel('max |z| over cells (per factor)')
fig.tight_layout()
fig.savefig(output_dir / 'max_abs_latent_per_factor.pdf', bbox_inches='tight')
plt.show()
