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

# # Latent-size (K) ablation: saturation of the number of employed latent factors (Supplementary Fig. 6)
#
# DRVI trained with different numbers of latent dimensions K, three seeds per (dataset, K).
# A factor is vanished if its maximum absolute value over all cells is below 1. All metrics (LMS-SMI, scIB) are computed on
# the non-vanished factors only, by `evaluation/k_ablation_metrics.py` (run list and one csv per run in `results/k_ablation_nonvanished`).

# # Imports

# +
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.gridspec import GridSpec

from drvi_notebooks.utils.data import get_data_info
# -

import warnings
warnings.filterwarnings('ignore')

import mplscience
mplscience.set_style()

# # Config

proj_dir = Path(os.getcwd()).parent.parent
output_dir = proj_dir / 'plots' / 'dim_effect'
output_dir.mkdir(parents=True, exist_ok=True)

# dataset colors of the first submission
DATASET_COLORS = {
    'immune_hvg': '#1f77b4', 'pancreas_scvelo': '#ff7f0e', 'norman_hvg': '#d62728',
    'hlca': '#9467bd', 'pbmc_covid_hvg': '#8c564b', 'zebrafish_hvg': '#e377c2',
}
LEGEND_ORDER = ['immune_hvg', 'pancreas_scvelo', 'norman_hvg', 'hlca', 'pbmc_covid_hvg', 'zebrafish_hvg']
ALL_DATA_KS = [32, 64, 128, 256, 512]
EXAMPLE_KS = [32, 64, 128]   # panel a: Immune, seed 1
# benchmarked methods shown as reference lines in panel d (v3_1 scIB of the benchmark, mean over seeds)
REFERENCE_METHODS = ['DRVI', 'DRVI-AP', 'scVI', 'PCA', 'ICA', 'MOFA', 'LIGER', 'scETM']

# # Runs and metrics

results_dir = proj_dir / 'results' / 'k_ablation_nonvanished'
runs_df = pd.concat([pd.read_csv(results_dir / ds / 'runs.csv') for ds in LEGEND_ORDER], ignore_index=True)
metric_files = [results_dir / r.dataset / f'{r.run_name}.csv' for r in runs_df.itertuples()]
metrics_df = pd.concat([pd.read_csv(f) for f in metric_files if f.exists()], ignore_index=True)
runs_df = runs_df.merge(metrics_df.drop(columns=['output_dir', 'n_latent']), on=['dataset', 'run_name'], how='left')
pooled = runs_df[runs_df['pooled']]
VANISH_THRESHOLD = 1.0
# result files written before the dataset was renamed call it PBMC COVID
DATASETS = {ds: dict(name=g['Dataset'].iloc[0].replace('PBMC COVID', 'PBMC'), bench_k=int(g['bench_k'].iloc[0]), ks=sorted(g['n_latent'].unique()))
            for ds, g in pooled.groupby('dataset')}
SCIB_DATASETS = pooled.loc[pooled['scib_total'].notna(), 'dataset'].unique().tolist()
runs_df.to_csv(output_dir / 'k_ablation_runs_nonvanished.csv', index=False)
pooled.groupby(['Dataset', 'n_latent'])['seed'].apply(lambda s: ','.join(map(str, sorted(s)))).unstack('n_latent').fillna('')

# Pooled runs without metrics (should be empty)
pooled[pooled['LMS-SMI'].isna() | (pooled['dataset'].isin(SCIB_DATASETS) & pooled['scib_total'].isna())][['Dataset', 'n_latent', 'seed', 'run_name']]

metrics = ['n_non_vanished', 'LMS-SMI', 'scib_total']
summary_df = pooled.groupby(['dataset', 'Dataset', 'n_latent'])[metrics].agg(['mean', 'std', 'count'])
summary_df.columns = [f'{m} ({s})' for m, s in summary_df.columns]
summary_df = summary_df.reset_index()
summary_df.to_csv(output_dir / 'k_ablation_summary_nonvanished.csv', index=False)
summary_df.round(3)

# scIB of the benchmarked methods on the Immune dataset (benchmark, K = 32; evaluation/metric_result_plotting.py)
bench_df = pd.read_csv(proj_dir / 'plots' / 'evaluationv2' / 'hvg' / 'all_metrics_raw.csv')
reference_scib = bench_df[(bench_df['Dataset'] == 'Immune') & bench_df['Model'].isin(REFERENCE_METHODS)].groupby('Model')['scib_total'].mean()
reference_scib.sort_values()

# # Plots

# +
LABELS = {'n_non_vanished': 'Number of\nnon-vanished factors', 'LMS-SMI': 'LMS-SMI', 'scib_total': 'Total scIB score'}


def plot_vs_k(ax, ds, metric, ks, data=None):
    data = pooled if data is None else data
    color = DATASET_COLORS[ds]
    df = data[(data['dataset'] == ds) & data['n_latent'].isin(ks)].dropna(subset=[metric])
    stats = df.groupby('n_latent')[metric].agg(['mean', 'std'])
    ax.errorbar(stats.index, stats['mean'], yerr=stats['std'].fillna(0), color=color, linestyle='--', linewidth=1,
                marker='o', markersize=3.5, capsize=2, zorder=3)


def format_k_axis(ax, ks):
    ax.set_xscale('log', base=2)
    ticks = [k for k in ks if (k & (k - 1)) == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(k) for k in ticks], rotation=90)
    ax.minorticks_off()
    for k in ks:
        ax.axvline(k, linestyle=':', color='grey', linewidth=0.5, zorder=-10)
    ax.set_xlabel('Number of latent dimensions')
    ax.grid(False)


def panel_label(ax, letter, x=-0.3, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


# +
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 8, 'xtick.labelsize': 6, 'ytick.labelsize': 6})
fig = plt.figure(figsize=(7.2, 8.4))
gs = GridSpec(4, 3, figure=fig, height_ratios=[1, 1, 1.15, 1.15], hspace=0.75, wspace=0.45)

# a: max |z| and s.d. of each factor of Immune models (seed 1), factors ranked by max |z|
immune_runs = pooled[(pooled['dataset'] == 'immune_hvg') & (pooled['seed'] == 1)].set_index('n_latent')
for j, k in enumerate(EXAMPLE_KS):
    x = np.asarray(ad.read_h5ad(Path(immune_runs.loc[k, 'output_dir']) / 'latent.h5ad').X)
    max_abs = np.abs(x).max(axis=0)
    order = np.argsort(max_abs)[::-1]
    ranks = np.arange(1, k + 1)
    ax_max, ax_std = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
    ax_max.plot(ranks, max_abs[order], '-o', markersize=1.5, linewidth=0.8, color=DATASET_COLORS['immune_hvg'])
    ax_max.axhline(VANISH_THRESHOLD, color='black', linestyle='--', linewidth=0.7)
    ax_max.set_ylim(0, 10)
    ax_max.set_title(f'Latent size = {k}')
    ax_std.plot(ranks, x.std(axis=0)[order], '-o', markersize=1.5, linewidth=0.8, color=DATASET_COLORS['immune_hvg'])
    ax_std.set_yscale('log')
    ax_std.set_ylim(1e-4, 2)
    for ax_, ylabel in [(ax_max, 'Max absolute value'), (ax_std, 'Std')]:
        ax_.set_ylabel(ylabel)
        ax_.set_xlabel('Rank based on max value')
        ax_.grid(axis='y', linewidth=0.4)
        ax_.grid(axis='x', visible=False)
    if j == 0:
        panel_label(ax_max, 'a', x=-0.35, y=1.12)
    if j == len(EXAMPLE_KS) - 1:
        ax_max.text(k, VANISH_THRESHOLD, 'threshold 1', ha='right', va='bottom', fontsize=6)

# b-d: Immune, all K
immune_ks = DATASETS['immune_hvg']['ks']
for j, (metric, letter) in enumerate(zip(metrics, 'bcd')):
    ax = fig.add_subplot(gs[2, j])
    plot_vs_k(ax, 'immune_hvg', metric, immune_ks)
    format_k_axis(ax, immune_ks)
    ax.set_ylabel(LABELS[metric])
    panel_label(ax, letter)
    if metric == 'scib_total':
        # benchmarked methods (red), labels spread so that they do not overlap
        ymin = min(reference_scib.min(), pooled.query("dataset == 'immune_hvg'")['scib_total'].min()) - 0.01
        ymax = max(reference_scib.max(), pooled.query("dataset == 'immune_hvg'")['scib_total'].max()) + 0.01
        ax.set_ylim(ymin, ymax)
        prev = -np.inf
        for method, value in reference_scib.sort_values().items():
            ax.axhline(value, color='red', linestyle='--', linewidth=0.6, zorder=-5)
            y = max(value, prev + 0.065 * (ymax - ymin))
            ax.text(1.02, (y - ymin) / (ymax - ymin), method, color='red', fontsize=5.5, va='center', ha='left', transform=ax.transAxes)
            prev = y

# e-g: all datasets, K = 32-512
for j, (metric, letter) in enumerate(zip(metrics, 'efg')):
    ax = fig.add_subplot(gs[3, j])
    for ds in LEGEND_ORDER:
        if metric == 'scib_total' and ds not in SCIB_DATASETS:
            continue
        plot_vs_k(ax, ds, metric, ALL_DATA_KS)
        # ring: K used for the dataset in the benchmark
        bench_k = DATASETS[ds]['bench_k']
        bench_mean = pooled[(pooled['dataset'] == ds) & (pooled['n_latent'] == bench_k)][metric].mean()
        ax.scatter([bench_k], [bench_mean], s=70, facecolors='none', edgecolors=DATASET_COLORS[ds], linewidths=1.2, zorder=5)
    format_k_axis(ax, ALL_DATA_KS)
    ax.set_ylabel(LABELS[metric])
    panel_label(ax, letter)

handles = [mlines.Line2D([], [], color=DATASET_COLORS[ds], marker='o', markersize=4, linestyle='--', label=DATASETS[ds]['name'])
           for ds in LEGEND_ORDER]
handles.append(mlines.Line2D([], [], color='.3', marker='o', markersize=7, markerfacecolor='none', linestyle='', label='K of the benchmark'))
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.045), ncol=7, frameon=False, fontsize=6.5)
fig.savefig(output_dir / 'supp_vanish_all_lineplots.pdf', bbox_inches='tight')
plt.show()
# -

# # Supplementary Fig. 7: Immune with all genes (a-c) and Daniocell (d,e) up to K = 2048
#
# Same style as Supplementary Fig. 6. Immune with all genes is trained with the architecture of Daniocell (256, 256). Saved as
# `supp_vanish_continue_big.pdf`.

runs_all = pd.read_csv(results_dir / 'immune_all' / 'runs.csv')
metric_files = [results_dir / 'immune_all' / f'{r.run_name}.csv' for r in runs_all.itertuples()]
runs_all = runs_all.merge(pd.concat([pd.read_csv(f) for f in metric_files if f.exists()], ignore_index=True).drop(columns=['output_dir', 'n_latent']),
                          on=['dataset', 'run_name'], how='left')
pooled_all = runs_all[runs_all['pooled']]
DATASET_COLORS['immune_all'] = DATASET_COLORS['immune_hvg']
pooled_all.groupby('n_latent')[metrics].agg(['mean', 'std', 'count']).round(3)

fig = plt.figure(figsize=(7.2, 3.9))
gs = GridSpec(2, 3, figure=fig, hspace=0.95, wspace=0.5)
panels = [(0, 0, 'immune_all', 'n_non_vanished', 'a'), (0, 1, 'immune_all', 'LMS-SMI', 'b'), (0, 2, 'immune_all', 'scib_total', 'c'),
          (1, 0, 'zebrafish_hvg', 'n_non_vanished', 'd'), (1, 1, 'zebrafish_hvg', 'LMS-SMI', 'e')]
for row, col, ds, metric, letter in panels:
    ax = fig.add_subplot(gs[row, col])
    data = pooled_all if ds == 'immune_all' else pooled
    ks = sorted(data.loc[data['dataset'] == ds, 'n_latent'].unique())
    plot_vs_k(ax, ds, metric, ks, data=data)
    if ds == 'zebrafish_hvg':
        bench_k = DATASETS[ds]['bench_k']
        bench_mean = pooled[(pooled['dataset'] == ds) & (pooled['n_latent'] == bench_k)][metric].mean()
        ax.scatter([bench_k], [bench_mean], s=70, facecolors='none', edgecolors=DATASET_COLORS[ds], linewidths=1.2, zorder=5)
    format_k_axis(ax, ks)
    ax.set_ylabel(LABELS[metric])
    if metric != 'scib_total':
        ax.set_ylim(bottom=0)
    panel_label(ax, letter)
handles = [mlines.Line2D([], [], color=DATASET_COLORS['immune_all'], marker='o', markersize=4, linestyle='--', label='Immune, all genes'),
           mlines.Line2D([], [], color=DATASET_COLORS['zebrafish_hvg'], marker='o', markersize=4, linestyle='--', label='Daniocell'),
           mlines.Line2D([], [], color='.3', marker='o', markersize=7, markerfacecolor='none', linestyle='', label='K of the benchmark')]
fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.83, 0.27), frameon=False, fontsize=6.5)
fig.savefig(output_dir / 'supp_vanish_continue_big.pdf', bbox_inches='tight')
plt.show()

# # Supplementary table
#
# One row per dataset and K (all K of the ablation; three seeds each): non-vanished factors and the fraction of the K factors they use,
# LMS-SMI and MSAS-SMI (non-vanished factors only; relative LMS-SMI = mean / best mean over K of the dataset), total scIB (datasets with a batch),
# and the K of the benchmark. Saved as `supp_table_k_ablation.csv`.

# +
n_proxies = {}
for ds in DATASETS:
    ct_key = get_data_info(ds, '4.3')['cell_type_key']
    obs = ad.read_h5ad(Path(pooled.query("dataset == @ds")['output_dir'].iloc[0]) / 'latent.h5ad', backed='r').obs
    if ct_key not in obs.columns:
        obs = ad.read_h5ad(Path(get_data_info(ds, '4.3')['data_path']).expanduser(), backed='r').obs
    n_proxies[ds] = int(obs[ct_key].nunique())

table_metrics = ['n_non_vanished', 'LMS-SMI', 'MSAS-SMI', 'scib_total']
table = pooled.groupby(['dataset', 'n_latent'])[table_metrics].agg(['mean', 'std'])
table.columns = [f'{m} ({s})' for m, s in table.columns]
table = table.reset_index()
# the table uses the dataset names of the supplementary dataset tables
TABLE_NAMES = {'Developmental pancreas': 'Developmental Pancreas', 'Human lung cell atlas': 'HLCA-core'}
table['Dataset'] = table['dataset'].map({k: v['name'] for k, v in DATASETS.items()}).replace(TABLE_NAMES)
table['Proxies'] = table['dataset'].map(n_proxies)
table['Factors used'] = table['n_non_vanished (mean)'] / table['n_latent']
table['LMS-SMI vs best K'] = table['LMS-SMI (mean)'] / table.groupby('dataset')['LMS-SMI (mean)'].transform('max')
table['Benchmark K'] = table['n_latent'] == table['dataset'].map({k: v['bench_k'] for k, v in DATASETS.items()})
table['dataset'] = pd.Categorical(table['dataset'], LEGEND_ORDER, ordered=True)
supp_table = table.sort_values(['dataset', 'n_latent'])[[
    'Dataset', 'Proxies', 'n_latent', 'Benchmark K',
    'n_non_vanished (mean)', 'n_non_vanished (std)', 'Factors used',
    'LMS-SMI (mean)', 'LMS-SMI (std)', 'LMS-SMI vs best K', 'MSAS-SMI (mean)', 'MSAS-SMI (std)', 'scib_total (mean)', 'scib_total (std)',
]].rename(columns={'n_latent': 'K', 'n_non_vanished (mean)': 'Non-vanished factors (mean)', 'n_non_vanished (std)': 'Non-vanished factors (s.d.)',
                   'LMS-SMI (std)': 'LMS-SMI (s.d.)', 'MSAS-SMI (std)': 'MSAS-SMI (s.d.)',
                   'scib_total (mean)': 'Total scIB (mean)', 'scib_total (std)': 'Total scIB (s.d.)'})
supp_table.round(3).to_csv(output_dir / 'supp_table_k_ablation.csv', index=False)
supp_table.round(3)
# -

# # Numbers for the text

summary_df.pivot(index='n_latent', columns='Dataset', values='LMS-SMI (mean)').round(3)

summary_df.pivot(index='n_latent', columns='Dataset', values='n_non_vanished (mean)').round(1)

summary_df.pivot(index='n_latent', columns='Dataset', values='scib_total (mean)').dropna(axis=1, how='all').round(3)
