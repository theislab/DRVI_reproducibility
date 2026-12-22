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

# # Rare HLCA cell types: DRVI factor directions versus Leiden clustering (Supplementary Fig. 2)
#
# Methods, "Rare cell types in the HLCA". Annotations (finest HLCA level) are used only to select and evaluate the most relevant unit:
# - Leiden: at each resolution, the cluster with the highest Jaccard index with the annotated cell type.
# - DRVI: among the 64 interpretable factor directions (extreme latent value of at least 1 in absolute value and at least one gene with
#   a gene score above 0.01), the direction whose cells beyond half of its extreme latent value (half-max threshold) have the highest
#   Jaccard index. The label-tuned threshold of this direction is found by a grid search from 1.0 to its extreme value in steps of 0.1.
# - Rare cell types: fewer than 1% of the cells, after merging types that differ only by sampling location, proliferating states excluded.
#
# Inputs from `hlca_analysis.py`: `latent_v2_5.h5ad` (DRVI latent, manuscript numbering, OOD gene scores) and
# `embed_with_multiple_res_leidens.h5ad` (Leiden clusterings of the scVI and DRVI embeddings at resolutions 0.01 to 10).

# # Imports

# +
import os
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D

from drvi_notebooks.utils.run_info import get_run_info_for_dataset
# -

import warnings
warnings.filterwarnings('ignore')

# # Config

cwd = os.getcwd()
proj_dir = Path(cwd).parent.parent
output_dir = proj_dir / 'plots' / 'hlca_rare_cell_types_vs_leiden'
output_dir.mkdir(parents=True, exist_ok=True)
output_dir

run_dirs = get_run_info_for_dataset('hlca').run_dirs
drvi_dir, scvi_dir = Path(run_dirs['DRVI']), Path(run_dirs['scVI'])

CELL_TYPE_KEY = 'ann_finest_level'
FOUR = ['Migratory DCs', 'AT0', 'pre-TB secretory', 'Hillock-like']   # rare cell types highlighted by the HLCA study
PAPER_RES = [0.01, 0.2, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
HIGH_RES = 8.0          # scVI Leiden resolution with 161 clusters (Supp. Fig. 2c,d)
BUDGET_RES = 2.5        # scVI Leiden resolution with 64 clusters, the number of interpretable DRVI directions (Supp. Fig. 2b)
MERGE = {'Club (nasal)': 'Club', 'Club (non-nasal)': 'Club',
         'Goblet (nasal)': 'Goblet', 'Goblet (bronchial)': 'Goblet', 'Goblet (subsegmental)': 'Goblet',
         'Multiciliated (nasal)': 'Multiciliated', 'Multiciliated (non-nasal)': 'Multiciliated',
         'SMG serous (nasal)': 'SMG serous', 'SMG serous (bronchial)': 'SMG serous'}

# # Data

embed = ad.read_h5ad(drvi_dir / 'latent_v2_5.h5ad')
X = np.asarray(embed.X, dtype=np.float32)
labels = embed.obs[CELL_TYPE_KEY].astype(str).replace(MERGE).values
names = embed.obs_names
embed

# # Interpretable DRVI factor directions and half-max sets

rows, masks = [], []
for col, title in enumerate(embed.var['title']):
    for sign, direction in [(+1, 'positive'), (-1, 'negative')]:
        v = sign * X[:, col]
        if v.max() < 1.0 or embed.varm[f'OOD_combined_{direction}'][col].max() <= 0.01:
            continue
        rows.append(dict(direction=f"{title}{'+' if sign > 0 else '-'}", col=col, sign=sign, extreme=float(v.max())))
        masks.append(v > 0.5 * v.max())
D = pd.DataFrame(rows)
M = np.stack(masks, 1)
print(len(D), 'interpretable directions on', D.col.nunique(), 'factors;',
      (D.groupby('col').size() == 2).sum(), 'factors with two directions')

# # Rare cell types

ct_codes, ct_names = pd.factorize(labels)
n_ct = np.bincount(ct_codes)
rare = [i for i in np.where(n_ct < 0.01 * len(labels))[0] if 'proliferating' not in ct_names[i].lower()]
rare_types = [ct_names[i] for i in rare]
print(len(rare_types), 'rare cell types:', sorted(rare_types))


# # Jaccard index of the most relevant unit

# +
def best_jaccard(codes):
    """Best-cluster Jaccard index for each rare type, for one clustering (integer codes)."""
    k = codes.max() + 1
    inter = np.bincount(ct_codes * k + codes, minlength=len(ct_names) * k).reshape(len(ct_names), k)
    J = inter / (n_ct[:, None] + np.bincount(codes, minlength=k)[None, :] - inter)
    return pd.Series(J[rare].max(1), index=rare_types)


def jaccard(mask, y):
    i = (mask & y).sum()
    return i / (mask.sum() + y.sum() - i)


# DRVI: half-max set of every interpretable direction, best direction per type, then the label-tuned threshold of that direction
inter = np.stack([np.bincount(ct_codes[M[:, j]], minlength=len(ct_names)) for j in range(M.shape[1])], 1)
JD = inter / (n_ct[:, None] + M.sum(0)[None, :] - inter)
drvi = []
for i, ct in zip(rare, rare_types):
    d = D.iloc[int(np.argmax(JD[i]))]
    v, y = d.sign * X[:, d.col], labels == ct
    grid = np.round(np.arange(1.0, v.max() + 1e-9, 0.1), 10)
    tuned = [jaccard(v > t, y) for t in grid]
    drvi.append(dict(cell_type=ct, n_cells=n_ct[i], direction=d.direction, half_max=JD[i].max(),
                     tuned_threshold=grid[int(np.argmax(tuned))], tuned=max(tuned)))
drvi = pd.DataFrame(drvi).set_index('cell_type')
# -

# Leiden: clusterings of hlca_analysis.py (resolutions 0.01 to 10), and the scVI clustering with 64 clusters
leiden = []
for emb_name, run_dir in [('scVI', scvi_dir), ('DRVI', drvi_dir)]:
    obs = ad.read_h5ad(run_dir / 'embed_with_multiple_res_leidens.h5ad', backed='r').obs.reindex(names)
    for r in PAPER_RES:
        codes = pd.factorize(obs[f'leiden_{r}'])[0]
        leiden.append(best_jaccard(codes).rename('jaccard').to_frame().assign(embedding=emb_name, resolution=r, n_clusters=codes.max() + 1))
leiden = pd.concat(leiden).rename_axis('cell_type').reset_index()

# +
# scVI Leiden at the budget of the interpretable DRVI directions (igraph backend, on the stored scVI kNN graph)
scvi = ad.read_h5ad(scvi_dir / 'embed_with_multiple_res_leidens.h5ad')
g = ad.AnnData(obs=pd.DataFrame(index=scvi.obs_names))
g.obsp['connectivities'] = scvi.obsp['connectivities'].tocsr()
g.uns['neighbors'] = {'connectivities_key': 'connectivities', 'distances_key': 'distances', 'params': dict(scvi.uns['neighbors']['params'])}
del scvi
sc.tl.leiden(g, resolution=BUDGET_RES, key_added='leiden', random_state=0, flavor='igraph', n_iterations=2, directed=False)
budget_codes = pd.factorize(g.obs['leiden'].reindex(names))[0]
K_BUDGET = budget_codes.max() + 1

hi = leiden[(leiden.embedding == 'scVI') & (leiden.resolution == HIGH_RES)].set_index('cell_type')
K_HIGH = int(hi.n_clusters.iloc[0])
res = drvi.assign(leiden_budget=best_jaccard(budget_codes), leiden_high=hi.jaccard)
res.round(3).to_csv(output_dir / 'rare_cell_types_jaccard.csv')
print(f'Leiden on scVI: {K_BUDGET} clusters (resolution {BUDGET_RES}), {K_HIGH} clusters (resolution {HIGH_RES})')
res.round(3).sort_values('n_cells')
# -

# # Summary (Jaccard index of at least 0.5 = isolated; better = more than 0.05 higher)

# +
def better(drvi_j, leiden_j):
    return f'DRVI better {(drvi_j > leiden_j + 0.05).sum()}, Leiden better {(leiden_j > drvi_j + 0.05).sum()}'


print(f'isolated (J >= 0.5) of {len(res)}: DRVI half-max {(res.half_max >= 0.5).sum()}, DRVI tuned {(res.tuned >= 0.5).sum()}, '
      f'Leiden scVI {K_BUDGET} clusters {(res.leiden_budget >= 0.5).sum()}, Leiden scVI {K_HIGH} clusters {(res.leiden_high >= 0.5).sum()}')
print('b, half-max vs', K_BUDGET, 'clusters:', better(res.half_max, res.leiden_budget))
print('c, half-max vs', K_HIGH, 'clusters:', better(res.half_max, res.leiden_high))
print('d, tuned vs', K_HIGH, 'clusters:', better(res.tuned, res.leiden_high))
res.loc[FOUR, ['direction', 'half_max', 'tuned_threshold', 'tuned']].round(3)
# -

# # Figure (Supplementary Fig. 2)

# +
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'font.family': 'DejaVu Sans', 'axes.linewidth': 0.8})
COL = {'drvi': '#eb6834', 'scvi': '#2a78d6', 'dlat': '#1baf7a', 'grey': '#8c8c8c', 'ink': '#222222'}
n_dirs = len(D)

fig = plt.figure(figsize=(10.4, 6.8))
top = fig.add_gridspec(1, 4, left=0.085, right=0.99, top=0.92, bottom=0.67, wspace=0.12)
bot = fig.add_gridspec(1, 4, left=0.06, right=0.99, top=0.47, bottom=0.11, wspace=0.55, width_ratios=[1, 1, 1, 1.05])


def panel_label(ax, s, dx=-0.30, dy=1.10):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom')


# a: the four rare cell types highlighted by the HLCA study
for k, ct in enumerate(FOUR):
    ax = fig.add_subplot(top[0, k])
    for emb_name, c, lw in [('scVI', COL['scvi'], 1.5), ('DRVI', COL['dlat'], 1.3)]:
        d = leiden[(leiden.embedding == emb_name) & (leiden.cell_type == ct)].sort_values('n_clusters')
        ax.plot(d.n_clusters, d.jaccard, '-', color=c, lw=lw, zorder=3)
    ax.axvline(n_dirs, color=COL['grey'], ls='--', lw=0.8, zorder=1)
    ax.plot(n_dirs, res.loc[ct, 'half_max'], 'o', ms=6, color=COL['drvi'], zorder=6)
    ax.plot(n_dirs, res.loc[ct, 'tuned'], marker='*', ms=8.5, mfc='none', mec=COL['ink'], mew=0.8, ls='', zorder=7)
    ax.set_xscale('log'); ax.set_xlim(3.5, 260); ax.set_ylim(0, 1)
    ax.set_xticks([5, 10, 20, 50, 100, 200]); ax.set_xticklabels(['5', '10', '20', '50', '100', '200']); ax.minorticks_off()
    ax.set_title(f"{ct}\n{res.loc[ct, 'direction']}", fontsize=7.5)
    if k == 0:
        ax.set_ylabel('best-unit Jaccard index')
        panel_label(ax, 'a', dy=1.12)
    else:
        ax.set_yticklabels([])
fig.text(0.53, 0.615, 'number of units (Leiden clusters, log scale; DRVI directions at the dashed line)', ha='center', fontsize=7.5)


# b-d: all rare cell types
def scatter_panel(ax, x, y, xlabel, ylabel, title, letter, labels_pos):
    ax.plot([0, 1], [0, 1], color=COL['grey'], lw=0.7, ls=':')
    ax.scatter(x, y, s=18, color=COL['ink'], edgecolor='white', lw=0.4, zorder=3)
    for ct, (tx, ty, ha) in labels_pos.items():
        ax.annotate(ct, (x[ct], y[ct]), xytext=(tx, ty), fontsize=6.3 if letter == 'b' else 5.8, color=COL['ink'], ha=ha, va='center',
                    arrowprops=dict(arrowstyle='-', lw=0.5, color=COL['grey'], shrinkA=1, shrinkB=2.5))
    ax.set_xlim(-0.03, 1.02); ax.set_ylim(-0.03, 1.02); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=7.2, linespacing=1.25)
    panel_label(ax, letter, dy=1.30, dx=-0.25)


pos_b = {'Migratory DCs': (0.03, 0.93, 'left'), 'AT0': (0.05, 0.36, 'left'), 'pre-TB secretory': (0.72, 0.30, 'center'),
         'Hillock-like': (0.33, 0.24, 'left')}
pos_cd = {'Migratory DCs': (0.55, 0.62, 'left'), 'AT0': (0.45, 0.12, 'left'), 'pre-TB secretory': (0.50, 0.30, 'left'),
          'Hillock-like': (0.02, 0.62, 'left')}
ylab_half = f'Jaccard index, DRVI ({n_dirs} directions, half max)'
scatter_panel(fig.add_subplot(bot[0, 0]), res.leiden_budget, res.half_max, f'Jaccard index, Leiden on scVI ({K_BUDGET} clusters)', ylab_half,
              f'Similar budget\nDRVI: {n_dirs} directions + half max,\nLeiden on scVI: {K_BUDGET} clusters', 'b', pos_b)
scatter_panel(fig.add_subplot(bot[0, 1]), res.leiden_high, res.half_max, f'Jaccard index, Leiden on scVI ({K_HIGH} clusters)', ylab_half,
              f'scVI high-res\nDRVI: {n_dirs} directions + half max,\nLeiden on scVI: {K_HIGH} clusters', 'c', pos_cd)
scatter_panel(fig.add_subplot(bot[0, 2]), res.leiden_high, res.tuned, f'Jaccard index, Leiden on scVI ({K_HIGH} clusters)',
              f'Jaccard index, DRVI ({n_dirs} directions, tuned)',
              f'Tuned DRVI threshold and\nhigh-res scVI clustering\nDRVI: {n_dirs} directions + tuned threshold,\nLeiden on scVI: {K_HIGH} clusters', 'd', pos_cd)

axl = fig.add_subplot(bot[0, 3]); axl.axis('off')
axl.legend(handles=[Line2D([], [], color=COL['scvi'], lw=1.5, label='Leiden on scVI, best cluster'),
                    Line2D([], [], color=COL['dlat'], lw=1.3, label='Leiden on DRVI latent, best cluster'),
                    Line2D([], [], marker='o', color=COL['drvi'], ls='', ms=5.5, label='DRVI best direction, half-max threshold'),
                    Line2D([], [], marker='*', mfc='none', mec=COL['ink'], ls='', ms=8, label='DRVI best direction, label-tuned threshold'),
                    Line2D([], [], color=COL['grey'], ls='--', lw=0.8, label=f'number of DRVI directions ({n_dirs})')],
           loc='center left', frameon=False, fontsize=7, labelspacing=1.1, handlelength=2.0, borderaxespad=0)
for ext in ['pdf', 'png']:
    fig.savefig(output_dir / f'supp_hlca_drvi_clust_jaccard_2.{ext}', dpi=200, bbox_inches='tight')
plt.show()
