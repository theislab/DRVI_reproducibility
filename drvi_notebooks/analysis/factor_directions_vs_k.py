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

# # Do factors use both directions less often as K grows?
#
# For every run of the latent-size (K) ablation (pooled runs of `evaluation/k_ablation_metrics.py`: all seeds of the DRVI_5.0 default
# configuration, K 32 to 512), the non-vanished factors (max |z| >= 1) are classified as in `factor_directions.py` (shared code `utils/factor_directions.py`:
# a direction is *used* if its extreme latent value is >= 1 in absolute value and *interpretable* if at least one gene has a gene score above 0.01).
# Per run, we report the fraction of factors with both directions interpretable (two gene programs on one axis), among the factors with at least one interpretable direction.
#
# Run on a GPU node: classifying all runs takes a few hours. Each run is cached as one csv in `plots/factor_directions_vs_k/fdk_cache_t0.01/`,
# so a rerun only classifies new runs.

# # Imports

import os
from collections import OrderedDict
from pathlib import Path

import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

from drvi_notebooks.utils.data import get_data_info
from drvi_notebooks.utils.factor_directions import classify_run

import warnings
warnings.filterwarnings('ignore')

import mplscience
mplscience.set_style()

# # Config

proj_dir = Path(os.getcwd()).parent.parent
dim_dir = proj_dir / 'plots' / 'factor_directions_vs_k'
output_dir = dim_dir
cache_dir = dim_dir / 'fdk_cache_t0.01'   # gene-score threshold 0.01 (the earlier 0.1 version: fdk_cache)

datasets = OrderedDict([
    ('immune_hvg', ('Immune', 32)),
    ('pancreas_scvelo', ('Developmental pancreas', 32)),
    ('hlca', ('HLCA', 64)),
    ('pbmc_covid_hvg', ('PBMC COVID', 64)),
    ('zebrafish_hvg', ('Daniocell', 256)),
    ('norman_hvg', ('CRISPR screen', 256)),
])

data_keys = {'hlca': 'hlca_sample'}  # the HLCA ablation uses sample as batch

# # Classify the factors of every run

# run list of evaluation/k_ablation_metrics.py: pooled runs with K 32 to 512
ablation_runs = pd.concat([pd.read_csv(proj_dir / 'results' / 'k_ablation_nonvanished' / ds / 'runs.csv') for ds in datasets])
ablation_runs = ablation_runs[ablation_runs['pooled'] & ablation_runs['n_latent'].between(32, 512)]
cache_dir.mkdir(parents=True, exist_ok=True)
tables = []
for ds, ds_runs in ablation_runs.groupby('dataset', sort=False):
    adata = None
    for _, r in ds_runs.iterrows():
        f = cache_dir / f'{ds}_K{r.n_latent}_s{r.seed}_{r.run_name}.csv'
        if not f.exists():
            if adata is None:
                adata = sc.read(get_data_info(data_keys.get(ds, ds), '4.3')['data_path'])
            df = classify_run(r.output_dir, adata)
            df.insert(0, 'run_name', r.run_name); df.insert(0, 'seed', r.seed); df.insert(0, 'n_latent', r.n_latent); df.insert(0, 'dataset', ds)
            df.to_csv(f, index=False)
        tables.append(pd.read_csv(f))
factors = pd.concat(tables, ignore_index=True)

# # Fraction of factors with two interpretable directions per run
# a direction is interpretable if it is used and at least one gene has a gene score above 0.01 (maximum gene score above 0.01)
for d in ['pos', 'neg']:
    factors[f'interp_{d}'] = factors[f'used_{d}'] & (factors[f'max_score_{d}'] > 0.01)
factors = factors[factors['interp_pos'] | factors['interp_neg']].copy()  # factors with at least one interpretable direction
factors['both_interp'] = factors['interp_pos'] & factors['interp_neg']
runs = (factors.groupby(['dataset', 'n_latent', 'seed', 'run_name'])
        .agg(n_factors=('factor', 'size'), both_interp=('both_interp', 'mean'), n_both_interp=('both_interp', 'sum')).reset_index())
runs['Dataset'] = runs['dataset'].map({k: v[0] for k, v in datasets.items()})
runs.round(4).to_csv(output_dir / 'factor_directions_vs_k_runs_t0.01.csv', index=False)
summary = runs.groupby(['dataset', 'Dataset', 'n_latent']).agg(
    seeds=('seed', 'nunique'), n_factors=('n_factors', 'mean'),
    both_interp=('both_interp', 'mean'), both_interp_sd=('both_interp', 'std')).reset_index()
summary.round(3).to_csv(output_dir / 'factor_directions_vs_k_summary_t0.01.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
summary.round(3)

# # Figure
# Panel b: fraction of factors with two interpretable directions against K (32 to 512) for all latent-size
# ablation runs, one line per dataset (mean over seeds), dots = seeds, large open marker = K of the main model.
# Panel a: main DRVI model of each dataset (per-factor table of `factor_directions.py`), factors classified by the number
# of interpretable directions (at least one gene with a gene score above 0.01).

# +
colors = dict(zip(datasets, ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']))
wrap = {'Developmental pancreas': 'Dev.\npancreas', 'PBMC COVID': 'PBMC\nCOVID', 'CRISPR screen': 'CRISPR\nscreen', 'Daniocell': 'Danio-\ncell'}
main = pd.read_csv(proj_dir / 'plots' / 'factor_directions' / 'factor_directions_per_factor.csv')
main['n_int'] = main['interp_pos'].astype(int) + main['interp_neg'].astype(int)
main = main[main['n_int'] > 0]
k_shown = [32, 64, 128, 256, 512]

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[0.95, 1], wspace=0.45))
ax = axs[1]
for ds, (name, paper_k) in datasets.items():
    r = runs[(runs['dataset'] == ds) & runs['n_latent'].isin(k_shown)]
    mean = 100 * r.groupby('n_latent')['both_interp'].mean()
    ax.scatter(r['n_latent'], 100 * r['both_interp'], s=9, color=colors[ds], alpha=0.45, linewidths=0)
    ax.plot(mean.index, mean.values, color=colors[ds], lw=1.4, label=name)
    ax.scatter([paper_k], [mean[paper_k]], s=48, facecolors='white', edgecolors=colors[ds], linewidths=1.5, zorder=3)
ax.plot([], [], ls='', marker='o', ms=6.5, mfc='white', mec='0.3', mew=1.5, label='main model')
ax.set_xscale('log', base=2)
ax.set_xticks(k_shown); ax.set_xticklabels(k_shown, fontsize=8); ax.minorticks_off()
ax.set_xlim(32 / 1.25, 512 * 1.25)
ax.set_ylim(-2, 102); ax.tick_params(axis='y', labelsize=8); ax.grid(False)
ax.set_xlabel('latent size (K)', fontsize=8.5)
ax.set_ylabel('% of factors with\ntwo interpretable directions', fontsize=8.5)
ax.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.02, 0.88), frameon=False, handlelength=1.5, labelspacing=0.35, borderaxespad=0.2)

ax = axs[0]
for i, (ds, (name, paper_k)) in enumerate(datasets.items()):
    n_int = main.loc[main['dataset'] == name, 'n_int']
    bottom = 0
    for k, col, label in [(1, '#2a78d6', 'one direction interpretable'), (2, '#7b3fa0', 'both directions interpretable')]:
        count = (n_int == k).sum(); h = count / len(n_int)
        ax.bar(i, h, bottom=bottom, color=col, width=0.66, label=label if i == 0 else None)
        if h > 0.05:
            ax.text(i, bottom + h / 2, count, ha='center', va='center', color='white', fontsize=7.5)
        bottom += h
ax.set_xticks(range(len(datasets)))
ax.set_xticklabels([f"{wrap.get(name, name)}\nK={k}" for name, k in datasets.values()], fontsize=6.3)
ax.tick_params(axis='x', length=0); ax.tick_params(axis='y', labelsize=8)
ax.set_ylabel('fraction of factors', fontsize=8.5)
ax.set_ylim(0, 1); ax.grid(False)
ax.legend(fontsize=6.8, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, handlelength=1.0,
          handletextpad=0.4, columnspacing=0.8)
for ax, letter in zip(axs, 'ab'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.text(-0.2, 1.07, letter, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom')
fig.savefig(output_dir / 'factor_directions_vs_k.pdf', bbox_inches='tight')
fig.savefig(output_dir / 'factor_directions_vs_k.png', bbox_inches='tight', dpi=200)
plt.show()
