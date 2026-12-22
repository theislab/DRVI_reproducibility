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

# # DRVI with a non-negative latent space
#
# DRVI is trained with an activation applied to the latent sample before the decoder (`latent_activation`: ReLU or softplus), so that every
# factor has a single direction and two programs can never sit on the two sides of one axis.
# Architecture, number of epochs, number of latent dimensions and seeds are the same as in the benchmark DRVI runs
# (W&B project `DRVI_runs_poslatent_DRVI_5.0`; benchmark runs from `DRVI_runs__DRVI_5.0`).
# The notebook checks that the embeddings are non-negative, collects the disentanglement metrics and the number of non-vanished factors,
# and compares the two models per dataset (points = seeds, bar = mean over seeds). Datasets whose runs have not finished are shown as pending.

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
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy
from PIL import Image
from plottable import ColumnDefinition, Table
from plottable.cmap import normed_cmap
from plottable.plots import bar
import wandb

from drvi_notebooks.utils.metrics import load_similarity_matrix, smi_cutoff_metrics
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

output_dir = proj_dir / 'plots' / 'positive_latent'
output_dir.mkdir(parents=True, exist_ok=True)
output_dir

# +
WANDB_ENTITY = 'moinfar_proj'
POSLATENT_PROJECT = 'DRVI_runs_poslatent_DRVI_5.0'
BENCHMARK_PROJECT = 'DRVI_runs__DRVI_5.0'

# Benchmark architecture per dataset (general/runs.sh)
datasets = {
    'immune_hvg': dict(name='Immune', n_latent=32, encoder_dims='128,128', max_epochs=400),
    'pancreas_scvelo': dict(name='Developmental pancreas', n_latent=32, encoder_dims='128,128', max_epochs=1000),   # two-layer encoder
    'hlca_sample': dict(name='Human lung cell atlas', n_latent=64, encoder_dims='256,256', max_epochs=400),
    # PBMC COVID: K=64; CRISPR screen and Daniocell: K=256 (hvg_256 setting of the benchmark; benchmark default epochs)
    'pbmc_covid_hvg': dict(name='PBMC COVID', n_latent=64, encoder_dims='256,256', max_epochs=None),
    'norman_hvg': dict(name='CRISPR screen', n_latent=256, encoder_dims='512,512,512', max_epochs=None),
    'zebrafish_hvg': dict(name='Daniocell', n_latent=256, encoder_dims='256,256', max_epochs=None),
}

_sel = __import__('os').environ.get('POSLAT_DATASETS')  # comma-separated data keys to restrict the comparison (default: all)
if _sel:
    datasets = {k: v for k, v in datasets.items() if k in _sel.split(',')}

# variant = latent activation of the run (ReLU, softplus); 'identity' = standard DRVI
variants = {
    'identity': 'DRVI',
    'relu': 'DRVI, non-negative latent (ReLU)',
    'softplus': 'DRVI, non-negative latent (softplus)',
}
VANISH_THRESHOLD = 1.0   # a factor is vanished if max over cells of |z| < 1

metrics = {
    'LMS-SMI': 'LMS-SMI',
    'MSAS-SMI': 'MSAS-SMI',
    'LMS-SMI-t0.5': 'LMS-SMI-0.5',   # LMS after setting SMI values below 0.5 to zero
    'MSGS-SMI': 'MSGS-SMI',
    'LMS-SPN': 'LMS-SPN',
    'n_non_vanished': 'Non-vanished\nfactors',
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
        'latent_activation': params.get('latent_activation', 'identity'),
        'mean_activation': params.get('mean_activation', 'identity'),
        'seed': params['model_seed'],
        'run_name': run.name,
        'created_at': run.created_at,
        'output_dir': str(run.config['output_dir']),
    }
    for k, v in run.summary.items():
        if k in metrics or str(k).startswith('scib_'):
            if isinstance(v, (int, float)):
                row[k] = v
    latent_path = Path(row['output_dir']).expanduser() / 'latent.h5ad'
    if latent_path.exists():
        latent = ad.read_h5ad(latent_path)
        X = latent.X.toarray() if hasattr(latent.X, 'toarray') else np.asarray(latent.X)
        row['n_non_vanished'] = int((np.abs(X).max(axis=0) >= VANISH_THRESHOLD).sum())
        row['latent_min'] = float(X.min())
        row['latent_max'] = float(X.max())
        row['frac_negative'] = float((X < 0).mean())
        row['frac_zero'] = float((X == 0).mean())
    smi = load_similarity_matrix(str(Path(row['output_dir']).expanduser()))
    if smi is not None:
        row['LMS-SMI-t0.5'] = smi_cutoff_metrics(smi, taus=(0.5,))['LMS-SMI-t0.5']
    return row


def common_filters(data_key, info):
    return {
        'state': 'finished', 'tags': {'$nin': ['ignore']},
        'config.params.model': 'drvi', 'config.params.split_aggregation': 'logsumexp',
        'config.params.data_keys': data_key, 'config.params.n_latent': info['n_latent'],
        'config.params.n_split_latent': info['n_latent'],
        'config.params.encoder_dims': info['encoder_dims'],
        **({'config.params.max_epochs': info['max_epochs']} if info['max_epochs'] else {}),
    }


rows = []
for data_key, info in datasets.items():
    for project in [BENCHMARK_PROJECT, POSLATENT_PROJECT]:
        allowed = ['identity'] if project == BENCHMARK_PROJECT else ['relu', 'softplus']
        for run in api.runs(f"{WANDB_ENTITY}/{project}", filters=common_filters(data_key, info)):
            params = run.config['params']
            # skip runs with a mean activation (CELU variant of the project), which are not compared here
            if params.get('mean_activation', 'identity') != 'identity' or params.get('latent_activation', 'identity') not in allowed:
                continue
            row = run_to_row(run)
            row['variant'] = row['latent_activation']
            row['project'] = project
            rows.append(row)
results_df = pd.DataFrame(rows)
results_df['Dataset'] = results_df['data_key'].map({k: v['name'] for k, v in datasets.items()})
results_df['Model'] = results_df['variant'].map(variants)
results_df.groupby(['Dataset', 'Model']).size()
# -

# One run per (dataset, variant, seed): keep the most recent run if a configuration was trained more than once.
n_before = len(results_df)
results_df = (results_df.sort_values('created_at')
              .drop_duplicates(['data_key', 'variant', 'seed'], keep='last')
              .reset_index(drop=True))
print(f'{n_before} runs collected, {len(results_df)} kept (one per dataset, variant and seed)')
results_df.groupby(['Dataset', 'Model'])['seed'].apply(lambda s: sorted(s))

# # Check that the non-negative models give non-negative embeddings

check_cols = ['Dataset', 'Model', 'seed', 'latent_min', 'latent_max', 'frac_negative', 'frac_zero', 'n_non_vanished']
check_df = results_df.sort_values(['data_key', 'variant', 'seed'])[check_cols]
check_df

pos = results_df[results_df['variant'].isin(['relu', 'softplus'])]
assert pos['latent_min'].notna().all(), 'latent.h5ad missing for a non-negative run'
assert (pos['latent_min'] >= 0).all() and (pos['frac_negative'] == 0).all(), 'a non-negative run has negative latent values'
print(f"All {len(pos)} non-negative-latent runs have min(latent) >= 0 "
      f"(min over runs: {pos['latent_min'].min():.4f}; fraction of exact zeros: "
      f"{pos['frac_zero'].min():.3f}-{pos['frac_zero'].max():.3f}). "
      f"Standard DRVI: min(latent) {results_df.loc[results_df['variant'] == 'identity', 'latent_min'].min():.2f}.")

# # Tables

results_df.drop(columns=['output_dir']).sort_values(['data_key', 'variant', 'seed']).to_csv(output_dir / 'positive_latent_metrics.csv', index=False)

# # Plots

# +
# All DRVI variants in the DRVI blue of the benchmark bar plots, told apart by hatching
DRVI_COLOR = '#1f78b4'
VARIANT_HATCH = {'identity': '', 'relu': '//////', 'softplus': '\\\\\\\\\\\\'}
VARIANT_LABEL = {'identity': 'DRVI', 'relu': 'DRVI, non-negative (ReLU)', 'softplus': 'DRVI, non-negative (softplus)'}
SHORT_NAMES = {'Developmental pancreas': 'Developmental\npancreas', 'Human lung cell atlas': 'Human lung\ncell atlas', 'Average': 'Average'}
plt.rcParams['hatch.linewidth'] = 0.6

# Baselines of the main benchmark (Fig. 6; CVAE not shown) in the Fig. 6 order and colors. The main benchmark (setting hvg) uses the same K per dataset
# as the DRVI runs above (Immune and Developmental pancreas 32, HLCA and PBMC 64, CRISPR screen and Daniocell 256).
BASELINE_CSV = proj_dir / 'plots' / 'evaluationv2' / 'hvg' / 'all_metrics_raw.csv'
BASELINE_COLORS = {'DRVI-AP': '#a6cee3', 'scETM': '#845B53', 'LIGER': '#791e94', 'MOFA': '#d685bd', 'ICA': '#519e8a', 'PCA': '#b2df8a',
                   'scVI': '#e31a1c', 'scVI-ICA': '#fb9a99', 'scVI-PCA': '#ff7f00', 'B-TCVAE': '#bb4430', 'MICHIGAN': '#f3dfa2'}
BENCHMARK_NAMES = {'PBMC': 'PBMC COVID'}
MODEL_ORDER = list(VARIANT_HATCH) + list(BASELINE_COLORS)

bench_df = pd.read_csv(BASELINE_CSV)
bench_df['Dataset'] = bench_df['Dataset'].str.replace('\n', ' ').str.strip().replace(BENCHMARK_NAMES)
bench_df['data_key'] = bench_df['Dataset'].map({v['name']: k for k, v in datasets.items()})
bench_df = bench_df.rename(columns={'Model': 'variant', 'Seed': 'seed'})
bench_metrics = [m for m in metrics if m in bench_df.columns]
# the benchmark DRVI runs are the 'identity' runs collected above
_drvi = bench_df[bench_df['variant'] == 'DRVI'].merge(results_df[results_df['variant'] == 'identity'], on=['data_key', 'seed'], suffixes=('', '_wandb'))
assert len(_drvi) == len(datasets) * 3, 'benchmark csv DRVI runs != DRVI runs'
for m in ['LMS-SMI', 'LMS-SMI-t0.5', 'scib_batch_correction', 'scib_bio_conservation', 'scib_total']:
    assert np.allclose(_drvi[m], _drvi[f'{m}_wandb'], equal_nan=True), f'{m}: benchmark csv DRVI != DRVI runs'
print('scIB of the DRVI runs equals the benchmark csv; max abs difference:',
      max((_drvi[m] - _drvi[f'{m}_wandb']).abs().max() for m in ['scib_batch_correction', 'scib_bio_conservation', 'scib_total']))
bench_df = bench_df[bench_df['variant'].isin(BASELINE_COLORS) & bench_df['data_key'].notna()][['data_key', 'Dataset', 'variant', 'seed'] + bench_metrics]
bench_df.groupby(['variant', 'Dataset'])['seed'].apply(lambda s: sorted(s)).unstack(1)

# +
# six-dataset average per seed (index 1-3 of model_seed), for variants with runs on all datasets
avg_rows = []
for act in VARIANT_HATCH:
    d = results_df[results_df['variant'] == act]
    for seed, g in d.groupby('seed'):
        if g['data_key'].nunique() == len(datasets):
            avg_rows.append({'data_key': 'average', 'Dataset': 'Average', 'variant': act, 'seed': seed,
                             **{m: g[m].mean() for m in metrics if m in g.columns and g[m].notna().all()}})
# baselines: average as in Fig. 6 (per seed over the datasets the method has; a missing seed is filled with the method's dataset mean)
bench_avg_rows = []
for model, d in bench_df.groupby('variant'):
    ds_means = d.groupby('data_key')[bench_metrics].mean()
    for seed in sorted(d['seed'].unique()):
        per_ds = d[d['seed'] == seed].set_index('data_key')[bench_metrics].reindex(ds_means.index).fillna(ds_means)
        bench_avg_rows.append({'data_key': 'average', 'Dataset': 'Average', 'variant': model, 'seed': seed, **per_ds.mean().to_dict()})
plot_df = pd.concat([results_df, pd.DataFrame(avg_rows)], ignore_index=True)
plot_df_baselines = pd.concat([plot_df, bench_df, pd.DataFrame(bench_avg_rows)], ignore_index=True)
panel_order = list(datasets) + ['average']


def bar_style(model):
    if model in VARIANT_HATCH:   # white hatch lines on the DRVI blue
        return dict(facecolor=DRVI_COLOR, hatch=VARIANT_HATCH[model], edgecolor='white', linewidth=0)
    return dict(facecolor=BASELINE_COLORS[model], edgecolor='none')


def plot_metric_bars(ax, df, data_key, metric, s=None):
    df = df[(df['data_key'] == data_key)].dropna(subset=[metric])
    models = [m for m in MODEL_ORDER if (df['variant'] == m).any()]
    rng = np.random.default_rng(0)
    for i, model in enumerate(models):
        vals = df.loc[df['variant'] == model, metric].values
        ax.bar(i, vals.mean(), width=0.8, zorder=1, **bar_style(model))
        ax.scatter(i + rng.uniform(-0.15, 0.15, size=len(vals)), vals, s=s or (5 if len(models) > 4 else 9),
                   color='white', edgecolor='black', linewidth=0.5, zorder=3)
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.grid(False)


def add_legend(fig, df, fontsize=7, max_cols=20, row_h=0.22):
    """Legend below the panels: DRVI variants (hatches), then the baselines (if shown). Returns the figure fraction it takes."""
    present = set(df['variant'])
    groups = [g for g in ([m for m in VARIANT_HATCH if m in present], [m for m in BASELINE_COLORS if m in present]) if g]
    n_rows = [int(np.ceil(len(g) / max_cols)) for g in groups]
    row_h = row_h / fig.get_figheight()   # inches -> figure fraction
    y = row_h * sum(n_rows)
    for g, n in zip(groups, n_rows):
        fig.legend([plt.Rectangle((0, 0), 1, 1, **bar_style(m)) for m in g], [VARIANT_LABEL.get(m, m) for m in g],
                   loc='upper center', ncol=int(np.ceil(len(g) / n)), bbox_to_anchor=(0.5, y), frameon=False,
                   fontsize=fontsize, handlelength=2.0, handleheight=1.2, columnspacing=1.2)
        y -= row_h * n
    return row_h * sum(n_rows)


def save(fig, out_name, dpi):
    fig.savefig(output_dir / out_name, bbox_inches='tight')
    fig.savefig(output_dir / out_name.replace('.pdf', '.png'), bbox_inches='tight', dpi=dpi)
    plt.show()


def plot_grid(metric_list, out_name, df=plot_df, panel_w=1.0, panel_h=1.7, dpi=300):
    """Metrics as rows, datasets (and the average) as columns; bar = mean over seeds, points = seeds."""
    cols = [k for k in panel_order if k in set(df['data_key'])]
    fig, axes = plt.subplots(len(metric_list), len(cols), figsize=(panel_w * len(cols) + 0.5, panel_h * len(metric_list)), squeeze=False)
    for i, metric in enumerate(metric_list):
        for j, data_key in enumerate(cols):
            ax = axes[i, j]
            if metric not in df.columns or df.loc[df['data_key'] == data_key, metric].notna().sum() == 0:
                ax.axis('off')
                continue
            plot_metric_bars(ax, df, data_key, metric)
            if i == 0:
                name = 'Average' if data_key == 'average' else datasets[data_key]['name']
                ax.set_title(SHORT_NAMES.get(name, name), fontsize=7)
            if j == 0:
                ax.set_ylabel(metrics[metric].replace('\n', ' '), fontsize=7)
            ax.tick_params(axis='y', labelsize=6)
    fig.tight_layout(rect=(0, add_legend(fig, df), 1, 1))
    save(fig, out_name, dpi)


def plot_average(metric_list, out_name, df, panel_w=2.0, panel_h=2.3, fontsize=11, dpi=200):
    """Six-dataset average (Fig. 6 rule) with the metrics side by side; bar = mean over seeds, points = seeds."""
    fig, axes = plt.subplots(1, len(metric_list), figsize=(panel_w * len(metric_list), panel_h + 1.2))
    for ax, metric in zip(axes, metric_list):
        plot_metric_bars(ax, df, 'average', metric, s=10)
        ax.set_title(metrics[metric], fontsize=fontsize)
        ax.tick_params(axis='y', labelsize=fontsize - 1)
    axes[0].set_ylabel('Average over datasets', fontsize=fontsize)
    fig.tight_layout(rect=(0, add_legend(fig, df, fontsize=fontsize - 1.5, max_cols=4, row_h=0.27), 1, 1))
    save(fig, out_name, dpi)


# -

# With all baselines of the main benchmark (Fig. 6 colors), at the same K per dataset: per dataset, and the six-dataset average

main_metrics = ['LMS-SMI', 'MSAS-SMI', 'LMS-SMI-t0.5']
plot_grid(main_metrics, 'positive_latent_per_dataset_with_baselines.pdf',
          df=plot_df_baselines[plot_df_baselines['data_key'] != 'average'], panel_w=1.45, dpi=200)

plot_average(main_metrics, 'positive_latent_average_with_baselines.pdf', df=plot_df_baselines)

# scIB of the DRVI models (multi-batch datasets only) in the table style of Fig. 6d (`plot_scib_summary_table` in
# evaluation/metric_result_plotting.py): circles = mean over seeds per dataset (colors scaled per column), bars = average over the
# datasets (per seed, then mean over seeds). Same look, but compact (fonts, column widths, abbreviated metric names) so that the
# table stays legible below the averages figure at letter width.

# +
SCIB_METRICS = {'scib_batch_correction': 'Batch corr.', 'scib_bio_conservation': 'Bio cons.', 'scib_total': 'Total'}


def plot_scib_table(df, out_name, fontsize=10, w_method=1.25, w_data=0.5, w_avg=0.78, row_h=0.62, dpi=200):
    d = df.dropna(subset=list(SCIB_METRICS))
    d = pd.concat([d, d.groupby(['variant', 'seed'])[list(SCIB_METRICS)].mean().reset_index().assign(Dataset='Average')])
    t = d.groupby(['Dataset', 'variant'])[list(SCIB_METRICS)].mean()
    dsets = sorted(set(t.index.get_level_values('Dataset')) - {'Average'}, key=str.lower) + ['Average']   # Fig. 6d order
    t = pd.DataFrame({f"{SHORT_NAMES.get(ds, ds)}#{name}": t.loc[ds, m] for ds in dsets for m, name in SCIB_METRICS.items()})
    t = t.reindex([v for v in VARIANT_LABEL if v in t.index])
    t.index = pd.Index([VARIANT_LABEL[v].replace(', ', ',\n').replace(' (', '\n(') for v in t.index], name='method')
    s = fontsize / 14   # Fig. 6d uses 14 pt (circles) and 16 pt (average bars)
    col_defs = [ColumnDefinition(name='method', title='Method', textprops={'ha': 'left', 'weight': 'bold'}, width=w_method)]
    for col in t.columns:
        ds, name = col.split('#')
        if ds != 'Average':
            col_defs.append(ColumnDefinition(
                name=col, title=name.replace(' ', '\n'), group=ds, width=w_data, formatter='{:.2f}',
                textprops={'ha': 'center', 'bbox': {'boxstyle': 'circle', 'pad': 0.35}},
                cmap=normed_cmap(t[col], cmap=matplotlib.cm.PRGn, num_stds=2.5)))
        else:
            tp = {'fontsize': 16 * s, **({'weight': 'bold'} if name == 'Total' else {})}
            col_defs.append(ColumnDefinition(
                name=col, title=name.replace(' ', '\n'), group=ds, width=w_avg, formatter='{:.2f}', textprops={'ha': 'center', **tp},
                plot_fn=bar, plot_kw={'cmap': matplotlib.cm.YlGnBu, 'plot_bg_bar': False, 'annotate': True, 'height': 0.9,
                                      'formatter': '{:.2f}', 'textprops': tp},
                border='left' if name == 'Batch corr.' else None))
    fig = plt.figure(figsize=(w_method + w_data * (len(t.columns) - 3) + 3 * w_avg, row_h * (len(t) + 2.2)))
    ax = fig.add_axes([0, 0, 1, 1])
    table = Table(t, column_definitions=col_defs, row_dividers=True, footer_divider=True, ax=ax, textprops={'fontsize': fontsize},
                  row_divider_kw={'linewidth': 1, 'linestyle': (0, (1, 5))}, col_label_divider_kw={'linewidth': 1, 'linestyle': '-'},
                  column_border_kw={'linewidth': 1, 'linestyle': '-'})
    # two-line column labels as in Fig. 6d: second line smaller
    for cell in table.col_label_row.cells:
        if isinstance(cell.content, str) and cell.content.count('\n') == 1:
            line1, line2 = cell.content.split('\n')
            x, y = cell.text.get_position()
            fs = cell.textprops.get('fontsize', fontsize)
            cell.text.set_visible(False)
            ax.text(x, y, line1, transform=offset_copy(ax.transData, fig, y=0.52 * fs, units='points'), **cell.textprops)
            ax.text(x, y, line2, transform=offset_copy(ax.transData, fig, y=-0.66 * fs, units='points'),
                    **{**cell.textprops, 'fontsize': 0.75 * fs, 'weight': 'normal'})
    save(fig, out_name, dpi)
    return t


def stack_panels(png_files, out_name, letter_size=14, pad=40, dpi=200):
    """Stack PNGs vertically (all scaled to the width of the first) with bold panel letters a, b, ... at the top left."""
    ims = []
    for f in png_files:
        im = Image.open(f).convert('RGBA')
        bg = Image.new('RGBA', im.size, 'white')
        bg.alpha_composite(im)
        ims.append(bg.convert('RGB'))
    width = ims[0].width
    ims = [im if im.width == width else im.resize((width, round(im.height * width / im.width)), Image.LANCZOS) for im in ims]
    canvas = Image.new('RGB', (width, sum(im.height + pad for im in ims)), 'white')
    tops = np.cumsum([0] + [im.height + pad for im in ims])
    for im, top in zip(ims, tops):
        canvas.paste(im, (0, int(top) + pad))
    fig = plt.figure(figsize=(canvas.width / dpi, canvas.height / dpi))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.asarray(canvas))
    ax.axis('off')
    for letter, top in zip('abcdefgh', tops):
        ax.text(4, top + 4, letter, fontsize=letter_size, fontweight='bold', ha='left', va='top')
    fig.savefig(output_dir / out_name, dpi=dpi)
    plt.show()


scib_table = plot_scib_table(results_df, 'positive_latent_scib_table.pdf')
scib_table.round(3).to_csv(output_dir / 'positive_latent_scib_table.csv')
stack_panels([output_dir / 'positive_latent_average_with_baselines.png', output_dir / 'positive_latent_scib_table.png'],
             'positive_latent_average_with_scib.png')
scib_table.round(3)
# -

# Average over the six datasets (per seed) per variant and baseline

avg_df = plot_df_baselines[plot_df_baselines['data_key'] == 'average']
avg_summary = (avg_df.groupby('variant')[main_metrics]
               .agg(['mean', 'std', 'count']).reindex(MODEL_ORDER).round(3))
avg_summary.to_csv(output_dir / 'positive_latent_average_summary.csv')
avg_summary
