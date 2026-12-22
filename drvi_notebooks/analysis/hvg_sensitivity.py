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

# # Sensitivity of DRVI to the number of highly variable genes (HVGs)
#
# DRVI, and scVI as a baseline, are trained on the Immune and HLCA datasets with 500, 1000, 2000, 4000, and 8000 HVGs
# (3 seeds each, same architecture as in the benchmark). Data: `data/hvg_sensitivity/hvg_sensitivity_data_preparation.py`.
# Runs: `general/runs.sh` (W&B project `DRVI_runs_hvg_sens_DRVI_5.0`).
# Disentanglement metrics are computed during training, scIB metrics with `evaluation/integration_runvis.py`.

# # Imports

# %load_ext autoreload
# %autoreload 2

# +
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
import wandb

from drvi_notebooks.utils.data import data_registry, HVG_SENSITIVITY_N_HVGS
# -

import warnings
warnings.filterwarnings('ignore')

# +
# Simple hack
import IPython.display
from matplotlib_inline.backend_inline import set_matplotlib_formats
IPython.display.set_matplotlib_formats = set_matplotlib_formats

sc.set_figure_params(vector_friendly=True, dpi_save=300)
# -

import mplscience
mplscience.set_style()

# # Config

cwd = os.getcwd()

proj_dir = Path(cwd).parent.parent
proj_dir

output_dir = proj_dir / 'plots' / 'hvg_sensitivity'
output_dir.mkdir(parents=True, exist_ok=True)
output_dir

# +
WANDB_ENTITY = 'moinfar_proj'
HVG_PROJECT = 'DRVI_runs_hvg_sens_DRVI_5.0'

# Benchmark architecture per dataset (general/runs.sh)
datasets = {
    'immune_hvg': dict(name='Immune', n_latent=32, encoder_dims='128,128', max_epochs=400),
    'hlca_sample': dict(name='Human lung cell atlas', n_latent=64, encoder_dims='256,256', max_epochs=400),
}
N_HVGS = HVG_SENSITIVITY_N_HVGS

metrics = {
    'LMS-SMI': 'LMS-SMI',
    'MSAS-SMI': 'MSAS-SMI',
    'MSGS-SMI': 'MSGS-SMI',
    'LMS-SPN': 'LMS-SPN',
    'n_non_vanished': 'Non-vanished\ndims',
    'scib_bio_conservation': 'scIB bio\nconservation',
    'scib_batch_correction': 'scIB batch\ncorrection',
    'scib_total': 'scIB total',
}
# -

# # Collect runs

# +
api = wandb.Api()
api.flush()


def run_to_row(run):
    params = run.config['params']
    row = {
        'data_key': params['data_keys'],
        'seed': params['model_seed'],
        'run_name': run.name,
        'output_dir': str(run.config['output_dir']),
    }
    for k, v in run.summary.items():
        if k in metrics or str(k).startswith('scib_'):
            if isinstance(v, (int, float)):
                row[k] = v
    latent_path = Path(row['output_dir']) / 'latent.h5ad'
    if latent_path.exists():
        # same rule for all models: a factor is vanished if its maximum absolute value across cells is below 1
        z = ad.read_h5ad(latent_path).X
        row['n_non_vanished'] = int((np.abs(np.asarray(z)).max(axis=0) >= 1).sum())
    return row


model_filters = {
    'DRVI': {'config.params.model': 'drvi', 'config.params.split_aggregation': 'logsumexp'},
    'scVI': {'config.params.model': 'scvi'},
}
rows = []
for model_name, model_filter in model_filters.items():
    base_filters = {'state': 'finished', 'tags': {'$nin': ['ignore']}, **model_filter}
    for run in api.runs(f"{WANDB_ENTITY}/{HVG_PROJECT}", filters=base_filters):
        row = run_to_row(run)
        ds = data_registry.get(row['data_key'])
        if ds.base_data_key not in datasets:
            continue
        row['dataset'] = ds.base_data_key
        row['n_hvg'] = ds.n_hvg
        row['source'] = 'HVG sensitivity'
        row['model'] = model_name
        rows.append(row)
results_df = pd.DataFrame(rows)
results_df['Dataset'] = results_df['dataset'].map({k: v['name'] for k, v in datasets.items()})
results_df.groupby(['Dataset', 'model', 'source', 'n_hvg']).size()
# -

results_df.drop(columns=['output_dir']).sort_values(['dataset', 'model', 'source', 'n_hvg', 'seed']).to_csv(output_dir / 'hvg_sensitivity_metrics.csv', index=False)

summary_df = (
    results_df.groupby(['Dataset', 'model', 'source', 'n_hvg'])[[m for m in metrics if m in results_df.columns]]
    .agg(['mean', 'std']).round(3)
)
summary_df.columns = [f'{metric} ({stat})' for metric, stat in summary_df.columns]
summary_df.to_csv(output_dir / 'hvg_sensitivity_metrics_summary.csv')
summary_df


# # Plots

# +
# Colours of the benchmark plots (evaluation/metric_result_plotting.py, method_color_palette)
MODEL_COLORS = {'DRVI': '#1f78b4', 'scVI': '#e31a1c'}


def plot_metric_vs_n_hvg(results_df, metric, ax, dataset):
    plotted = False
    for model, color in MODEL_COLORS.items():
        sel = (results_df['dataset'] == dataset) & (results_df['model'] == model)
        df = results_df[sel & (results_df['source'] == 'HVG sensitivity')].dropna(subset=[metric])
        if df.empty:
            continue
        plotted = True
        mean_df = df.groupby('n_hvg')[metric].mean()
        ax.plot(mean_df.index, mean_df.values, linestyle='--', color=color, zorder=1)
        ax.scatter(df['n_hvg'], df[metric], s=20, color=color, zorder=2, label=f'{model} (3 seeds)')
    if not plotted:
        ax.text(0.5, 0.5, 'not available', ha='center', va='center', transform=ax.transAxes, color='.5')
        ax.set_xticks([])
        ax.set_yticks([])
        return
    ax.set_xscale('log')
    ax.set_xticks(N_HVGS)
    ax.set_xticklabels([f'{v / 1000:g}k' if v >= 1000 else str(v) for v in N_HVGS])
    ax.minorticks_off()
    for val in N_HVGS:
        ax.axvline(x=val, linestyle=':', color='grey', zorder=-10, linewidth=0.8)
    ax.grid(False)


plot_metrics = [m for m in metrics if m in results_df.columns and results_df[m].notna().any()]
main_metrics = [m for m in ['n_non_vanished', 'LMS-SMI', 'scib_bio_conservation', 'scib_batch_correction', 'scib_total'] if m in plot_metrics]
# one panel letter per group of columns: the three scIB scores share a letter
letter_group = {m: ('scib' if m.startswith('scib_') else m) for m in main_metrics}
main_dataset_order = ['immune_hvg', 'hlca_sample']


def plot_main_grid(metric_list, out_name):
    """Rows: Immune and HLCA against the number of HVGs (DRVI and scVI). Columns: metrics; the scIB scores share one panel letter."""
    fig, axes = plt.subplots(len(main_dataset_order), len(metric_list), figsize=(2.6 * len(metric_list), 2.5 * len(main_dataset_order)), squeeze=False)
    groups = list(dict.fromkeys(letter_group[m] for m in metric_list))
    for i, dataset in enumerate(main_dataset_order):
        for j, metric in enumerate(metric_list):
            ax = axes[i, j]
            plot_metric_vs_n_hvg(results_df, metric, ax, dataset)
            if i == 0:
                ax.set_title(metrics[metric].replace('\n', ' '), fontsize=11, pad=8)
            if j == 0:
                ax.set_ylabel({'immune_hvg': 'Immune', 'hlca_sample': 'HLCA'}[dataset], fontsize=11)
            if i == len(main_dataset_order) - 1:
                ax.set_xlabel('Number of HVGs')
            if j == 0 or letter_group[metric_list[j - 1]] != letter_group[metric]:
                ax.text(-0.36, 1.04, 'abcdefghijklmnopqrstuvwxyz'[i * len(groups) + groups.index(letter_group[metric])], transform=ax.transAxes, fontsize=13, fontweight='bold', va='bottom', ha='left')
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 1.0), bbox_transform=fig.transFigure, ncol=4, frameon=False)
    fig.savefig(output_dir / out_name, bbox_inches='tight')
    plt.show()


plot_main_grid(main_metrics, 'hvg_sensitivity_main.pdf')
