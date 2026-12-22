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

# # Highest attainable SMI for noisy and binned targets (Supplementary Note 11, Supplementary Fig. 16)
#
# SMI(z, t) = I(z; t) / H(t), with the latent dimension z and the target t discretized into equal-width bins (as `calc_normalized_mi` of
# Fig. 5: 10 bins for z, 10 bins for a continuous program score).
#
# 1. **Noise bound (model).** A program score is the program t plus noise e that no factor can predict. Then I(z; t + e) <= I(t; t + e),
#    so even a factor equal to t reaches at most SMI = I(t; t + e) / H(t + e). We compute this bound for t uniform on [0, 1], Gaussian e and
#    2 to 10 equal-width target bins.
# 2. **Count splitting (data) and the factors of Fig. 5.** The counts of each cell are split into two halves by binomial thinning (p = 0.5),
#    the program is scored on each half, and the score of one half (10 bins) is evaluated against the score of the other half (2 to 10 bins).
#    The factor of each method shown in Fig. 5 is evaluated against the program score cut into 2 to 10 bins (10 bins: the values of Fig. 5).

# # Imports

# +
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.stats import norm
from sklearn.metrics import mutual_info_score

import mplscience
import wandb

from drvi_notebooks.utils.data import get_data_info
from drvi_notebooks.utils.misc import get_runs_by_model_tags
from drvi_notebooks.utils.run_info import get_run_info_for_dataset
# -

mplscience.set_style()

# # Config

proj_dir = Path(os.getcwd()).parent.parent
output_dir = proj_dir / 'plots' / 'simulate_max_smi_wrt_noise_and_n_bins'
output_dir.mkdir(parents=True, exist_ok=True)

n_bins_z = 10
target_bins = list(range(2, 11))
fig5_methods = ['DRVI', 'scETM', 'LIGER', 'MOFA', 'ICA', 'PCA']
n_count_splits = 3

# Continuous programs of Fig. 5 with the genes used to score them (as in hlca_baseline_failures.py and norman_pert_baseline_failures.py);
# the score is scaled by its maximum (hemoglobin: min-max)
fig5_programs = {
    'Metal-ion response, HLCA': dict(dataset='hlca', genes=['MT1A', 'MT1B', 'MT1E', 'MT1F', 'MT1G', 'MT1H', 'MT1M', 'MT1X', 'MT2A', 'MT3', 'MT4'], min_max=False),
    'CXCR3 binding, HLCA': dict(dataset='hlca', genes=['CXCL9', 'CXCL10', 'CXCL11'], min_max=False),
    'Hemoglobin, CRISPR screen, K = 256': dict(dataset='norman', genes=['HBA1', 'HBA2', 'HBB', 'HBD', 'HBG1', 'HBG2', 'HBE1', 'HBZ', 'HBQ1', 'HBM'], min_max=True),
}


# # SMI as in Fig. 5

def smi(z, t, n_bins_t):
    """SMI = I(z; t) / H(t), z cut into 10 and t into n_bins_t equal-width bins (pandas cut, as calc_normalized_mi of Fig. 5)."""
    z_b = pd.cut(z, bins=n_bins_z, labels=False)
    t_b = pd.cut(t, bins=n_bins_t, labels=False)
    return mutual_info_score(z_b, t_b) / mutual_info_score(t_b, t_b)


# # 1. Noise bound for a noisy target
#
# t uniform on [0, 1], observed as t + e with e ~ N(0, s^2), target bins equal width on [0, 1] (outer bins open).
# Bound = I(t; bin(t + e)) / H(bin(t + e)) = 1 - H(bin(t + e) | t) / H(bin(t + e)).

# +
def entropy(p, axis=-1):
    p = np.clip(p, 1e-300, 1)
    return -(p * np.log(p)).sum(axis=axis)


def noise_bound(noise_sd, k, n_grid=4000):
    t = (np.arange(n_grid) + 0.5) / n_grid
    edges = np.linspace(0, 1, k + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    p_bin_given_t = norm.cdf((edges[None, 1:] - t[:, None]) / noise_sd) - norm.cdf((edges[None, :-1] - t[:, None]) / noise_sd)
    h_cond = entropy(p_bin_given_t).mean()
    h = entropy(p_bin_given_t.mean(axis=0))
    return 1 - h_cond / h


noise_sds = [0.05, 0.1, 0.2, 0.3, 0.4]
bound_df = pd.DataFrame([dict(noise_sd=s, target_bins=k, bound=noise_bound(s, k)) for s in noise_sds for k in target_bins])
bound_df.round(3).to_csv(output_dir / 'noise_bound_model.csv', index=False)
bound_df.pivot(index='target_bins', columns='noise_sd', values='bound').round(2)
# -

# # 2. Count splitting and the factors of Fig. 5 against 2 to 10 target bins
#
# Runs as in Fig. 5: HLCA models by their W&B tags (as in `hlca_baseline_failures.py`), CRISPR screen K = 256 benchmark models
# (run_info `norman_hvg_k256`). The factor of each method is the one with the highest SMI against the program score in 10 bins (DRVI: among the
# non-vanished factors). Count splitting: every count is assigned to one of two halves with probability 0.5; each half is normalized
# (normalize_total, log1p) and scored like the full data; SMI of one half (10 bins) against the other (2 to 10 bins), averaged over both
# directions and `n_count_splits` random splits.

# +
def load_dataset(name):
    if name == 'hlca':
        adata = sc.read(get_data_info('hlca', '4.3')['data_path'])
        return adata, dict(zip(adata.var['feature_name'].astype(str), adata.var_names))
    adata = sc.read(get_data_info('norman_hvg', '4.3')['data_path'])
    return adata, dict(zip(adata.var_names, adata.var_names))


def fig5_run_paths(dataset):
    if dataset == 'hlca':
        projects = ["DRVI_runs_hlca_core_hvg_drvi_4.3", "DRVI_runs__DRVI_5.0", "DRVI_runs__DRVI_baselines_2.0"]
        found = get_runs_by_model_tags(wandb.Api(), projects, {m: f'HLCA_comparison_analysis__{m}' for m in fig5_methods})
        return {m: Path(found[m][0].config.get('output_dir', Path(f'~/workspace/train_logs/models/{found[m][0].name}').expanduser())) for m in fig5_methods}
    return {m: Path(d) for m, d in get_run_info_for_dataset('norman_hvg_k256').run_dirs.items() if m in fig5_methods}


def half_score(half_counts, var_names, genes, min_max):
    half = sc.AnnData(X=half_counts.copy(), var=pd.DataFrame(index=var_names))   # normalize_total and log1p work in place
    sc.pp.normalize_total(half)
    sc.pp.log1p(half)
    sc.tl.score_genes(half, genes, score_name='_score')
    s = half.obs['_score'].values - (half.obs['_score'].values.min() if min_max else 0)
    return s / s.max()


# cached per program in fig5_cache/<program>.csv: delete a file to recompute that program
cache_dir = output_dir / 'fig5_cache'
cache_dir.mkdir(exist_ok=True)
cache_file = lambda program: cache_dir / (program.replace(', ', '_').replace(' ', '_').replace('=', '') + '.csv')
for dataset in ['hlca', 'norman']:
    todo = [p for p, info in fig5_programs.items() if info['dataset'] == dataset and not cache_file(p).exists()]
    if not todo:
        continue
    adata, name_to_var = load_dataset(dataset)
    counts = sparse.csr_matrix(adata.layers['counts'])
    halves = []
    for split in range(n_count_splits):
        half_a = counts.copy()
        half_a.data = np.random.default_rng(split).binomial(half_a.data.astype(np.int64), 0.5).astype(np.float32)
        halves.append((half_a, counts - half_a))
    embeds = {}
    for m, run_path in fig5_run_paths(dataset).items():
        embeds[m] = sc.read(run_path / 'latent.h5ad')
        if 'title' not in embeds[m].var.columns:   # as in the baseline-failure notebooks
            embeds[m].var['title'] = [f'Dim {i + 1}' for i in range(embeds[m].n_vars)]
    for program in todo:
        info = fig5_programs[program]
        fig5_rows = []
        genes = [name_to_var[g] for g in info['genes'] if g in name_to_var]
        sc.tl.score_genes(adata, genes, score_name='_score')
        program_score = adata.obs['_score'] - (adata.obs['_score'].min() if info['min_max'] else 0)
        program_score = program_score / program_score.max()
        for split, (half_a, half_b) in enumerate(halves):
            s_a, s_b = [half_score(h, adata.var_names, genes, info['min_max']) for h in (half_a, half_b)]
            for k in target_bins:
                fig5_rows.append(dict(program=program, method='Count splitting', factor=f'split {split}', target_bins=k,
                                      smi=0.5 * (smi(s_a, s_b, k) + smi(s_b, s_a, k))))
        for m, embed in embeds.items():
            t = program_score.loc[embed.obs_names]
            X = embed.X.toarray() if hasattr(embed.X, 'toarray') else np.asarray(embed.X)
            candidates = np.where(np.abs(X).max(axis=0) >= 1)[0] if m == 'DRVI' else np.arange(X.shape[1])   # DRVI: no vanished factors
            j = int(candidates[np.argmax([smi(X[:, c], t.values, 10) for c in candidates])])
            best, z = embed.var['title'].iloc[j], X[:, j]
            for k in target_bins:
                fig5_rows.append(dict(program=program, method=m, factor=best, target_bins=k, smi=smi(z, t.values, k)))
        pd.DataFrame(fig5_rows).groupby(['program', 'method', 'target_bins'], sort=False).agg(factor=('factor', 'first'), smi=('smi', 'mean')).reset_index().to_csv(cache_file(program), index=False)
    del adata, counts, halves, embeds

fig5_df = pd.concat([pd.read_csv(cache_file(p)) for p in fig5_programs], ignore_index=True)
fig5_df.round(4).to_csv(output_dir / 'fig5_factors_smi_vs_target_bins.csv', index=False)
# 10 bins: the values of Fig. 5
fig5_df.query('target_bins == 10').pivot(index='method', columns='program', values='smi').loc[fig5_methods].round(2)
# -

fig5_df.query('target_bins == 2').pivot(index='method', columns='program', values='smi').loc[fig5_methods].round(2)

# # Figure

# +
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6})
fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.2), gridspec_kw=dict(wspace=0.45, hspace=0.75))
oracle_name = 'Count splitting'
method_colors = dict(zip(fig5_methods, ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']))
programs = list(fig5_programs)
title = lambda program: program.replace(', K = 256', '').replace(', ', '\n')

# panels a-c: count-splitting reference (SMI between the program scores of the two halves of the counts)
for ax, program in zip(axes[0, :3], programs):
    d = fig5_df[(fig5_df['program'] == program) & (fig5_df['method'] == oracle_name)]
    ax.plot(d['target_bins'], d['smi'], '-o', color='black', markersize=3, linewidth=1.2, label=oracle_name)
    for x in (2, 10):   # values at 2 and 10 bins
        y = d.set_index('target_bins').loc[x, 'smi']
        ax.annotate(f'{y:.2f}', (x, y), textcoords='offset points', xytext=(4, 5) if x == 2 else (0, -12), ha='left' if x == 2 else 'center', fontsize=6.5)
    ax.set_title(title(program))
    ax.set_ylabel('SMI between the scores\nof the two halves')

# panel d: the model
ax = axes[0, 3]
noise_handles = []
for s, color in zip(noise_sds, ['#c6dbef', '#6baed6', '#3182bd', '#08519c', '#08306b']):
    d = bound_df[bound_df['noise_sd'] == s]
    noise_handles += ax.plot(d['target_bins'], d['bound'], '-o', color=color, markersize=3, linewidth=1, label=f'{s:g}')
ax.set_title('Model: program $t$ measured as $t + ϵ$')
ax.set_ylabel('Highest attainable SMI\n$I(t;\\,t + ϵ)\\,/\\,H(t + ϵ)$')

# panels e-g: the factors of Fig. 5
method_handles = []
for ax, program in zip(axes[1, :3], programs):
    method_handles = []
    for m in fig5_methods:
        d = fig5_df[(fig5_df['program'] == program) & (fig5_df['method'] == m)]
        method_handles += ax.plot(d['target_bins'], d['smi'], '-o', color=method_colors[m], markersize=2.5 if m != 'DRVI' else 3.5,
                                  linewidth=0.8 if m != 'DRVI' else 1.6, label=m, zorder=3 if m == 'DRVI' else 2)
    ax.set_title(title(program))
    ax.set_ylabel('SMI of the Fig. 5 factor')

# bottom right: legends
ax = axes[1, 3]
ax.axis('off')
leg = ax.legend(handles=noise_handles, frameon=False, loc='upper left', title='Noise s.d.', alignment='left', bbox_to_anchor=(0.05, 1.12))
ax.add_artist(leg)
ax.legend(handles=method_handles, frameon=False, loc='upper left', title='Method', alignment='left', bbox_to_anchor=(0.05, 0.38))

for ax, letter in zip([*axes[0], *axes[1, :3]], 'abcdefg'):
    ax.set_xlabel('Number of target bins')
    ax.set_xticks(target_bins)
    ax.set_ylim(0, 1)
    ax.grid(axis='x', visible=False)
    ax.text(-0.3, 1.1, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
fig.savefig(output_dir / 'simulate_max_smi_wrt_noise_and_n_bins.pdf', bbox_inches='tight')
fig.savefig(output_dir / 'simulate_max_smi_wrt_noise_and_n_bins.png', bbox_inches='tight', dpi=250)
plt.show()
