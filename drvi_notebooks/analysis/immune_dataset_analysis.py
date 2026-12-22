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

# # Imports

# %load_ext autoreload
# %autoreload 2

# +
import os
import shutil

import scanpy as sc

from matplotlib.pyplot import rcParams
import matplotlib.pyplot as plt
import seaborn as sns
# -

import warnings
# warnings.filterwarnings(action='once')
warnings.filterwarnings('ignore')

# +
import os
import shutil
import pickle

import scanpy as sc
import pandas as pd
import numpy as np
from pathlib import Path

from scipy.optimize import linear_sum_assignment
from scib_metrics.benchmark import Benchmarker

import drvi
from drvi.utils.metrics import DiscreteDisentanglementBenchmark
from drvi_notebooks.utils.data import data_registry, get_data_info
from drvi_notebooks.utils.misc import get_runs_by_model_tags
from drvi_notebooks.utils.method_info import pretify_method_name
from drvi_notebooks.utils.plotting import plot_per_latent_scatter, plot_latent_dims_in_umap, symmetric_vlim

import wandb
# +
# Simple hack
import IPython.display
from matplotlib_inline.backend_inline import set_matplotlib_formats
IPython.display.set_matplotlib_formats = set_matplotlib_formats
    
sc.set_figure_params(vector_friendly=True, dpi_save=300)
# -

import mplscience
mplscience.available_styles()
mplscience.set_style()


# # Config

cwd = os.getcwd()

logs_dir = Path(os.path.expanduser('~/workspace/train_logs'))
logs_dir

proj_dir = Path(cwd).parent.parent
proj_dir

output_dir = proj_dir / 'plots' / 'immune_analysis'
output_dir.mkdir(parents=True, exist_ok=True)
output_dir

# +
run_name = 'immune_hvg'
run_version = '4.3'
run_path = os.path.expanduser('~/workspace/train_logs/models')

data_info = get_data_info(run_name, run_version)
wandb_address = data_info['wandb_address']
col_mapping = data_info['col_mapping']
plot_columns = data_info['plot_columns']
pp_function = data_info['pp_function']
data_path = data_info['data_path']
cell_type_key = data_info['cell_type_key']
control_treatment_key = data_info['control_treatment_key']
condition_key = data_info['condition_key']
split_key = data_info['split_key']
# -
cat_10_pallete = sc.plotting.palettes.vega_10_scanpy
cat_10_pallete_without_grey = [c for c in cat_10_pallete if c != '#7f7f7f']
cat_20_pallete = sc.plotting.palettes.vega_20_scanpy
wong_pallete = [
    "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000",
]
cat_100_pallete = sc.plotting.palettes.godsnot_102

# ## Utils

original_params = plt.rcParams.copy()
def set_font_in_rc_params():
    fs = 16
    plt.rcParams.update({
        'font.size': fs,            # General font size
        'axes.titlesize': fs,       # Title font size
        'axes.labelsize': fs,       # Axis label font size
        'legend.fontsize': fs,      # Legend font size
        'xtick.labelsize': fs,      # X-axis tick label font size
        'ytick.labelsize': fs       # Y-axis tick label font size
    })

# ## Data


adata = sc.read(data_path)
adata

adata_full = sc.read(Path('~/data/misc/Immune_ALL_human.h5ad').expanduser())
adata_full

# ## Runs to load

# All these runs are created by the scripts in `general` and `baseline` directories. You need to run them first.

api = wandb.Api()

# +
api.flush()
RUNS_TO_LOAD = get_runs_by_model_tags(
    api, 
    ["DRVI_runs_adata_hvg_drvi_4.3", "DRVI_runs__DRVI_5.0", "DRVI_runs__DRVI_baselines_2.0"],
    {
        'DRVI': 'Immune_general_analysis_32__DRVI',
        'PCA': 'Immune_general_analysis_32__PCA',
        'ICA': 'Immune_general_analysis_32__ICA',
        'LIGER': 'Immune_general_analysis_32__LIGER',
        'MOFA': 'Immune_general_analysis_32__MOFA',
        'scETM': 'Immune_general_analysis_32__scETM',
        'BTCVAE': 'Immune_general_analysis_32__BTCVAE',
        'MICHIGAN': 'Immune_general_analysis_32__MICHIGAN',
        'DRVI-AP': 'Immune_general_analysis_32__DRVI_AP',
        'scVI': 'Immune_general_analysis_32__scVI',
        'scVI-PCA': 'Immune_general_analysis_32__scVI_PCA',
        'scVI-ICA': 'Immune_general_analysis_32__scVI_ICA',
    },
)


RUNS_TO_LOAD
# -

RUNS_TO_LOAD = {k:v[0] for k,v in RUNS_TO_LOAD.items() if len(v) > 0}
RUNS_TO_LOAD

embeds = {}
run_paths = {}
random_order = None
for method_name, run in RUNS_TO_LOAD.items():
    run_path = Path(run.config.get('output_dir', Path(f'~/workspace/train_logs/models/{run.name}').expanduser()))
    run_paths[method_name] = run_path
    print(method_name)
    embed = sc.read(run_path / 'latent.h5ad')
    if random_order is None:
        random_order = embed.obs.sample(frac=1.).index
    embed = embed[random_order].copy()
    embeds[method_name] = embed





embed_drvi = embeds['DRVI']
model_drvi = drvi.model.DRVI.load(run_paths['DRVI'] / 'model.pt', adata, prefix='v_0_1_0_')
adata.obsm['X_umap_drvi'] = embed_drvi[adata.obs.index].obsm['X_umap']

# +
embed_new_filename = run_paths['DRVI'] / 'latent_v2_5.h5ad'

if not embed_new_filename.exists():
    embed_drvi.var['title_prev'] = embed_drvi.var['title']
    model_drvi.set_latent_dimension_stats(embed_drvi, vanished_threshold=1.0)
    
    print(np.all(embed_drvi.var['title'] == embed_drvi.var['title_prev']))  # Good. no change of DR orders
    
    model_drvi.calculate_interpretability_scores(embed_drvi, "OOD")
    model_drvi.calculate_interpretability_scores(embed_drvi, "IND")
    
    embed_drvi.write_h5ad(embed_new_filename)
else:
    embeds['DRVI'] = embed_drvi = sc.read_h5ad(embed_new_filename)
embed_drvi
# -





# # Heatmaps for all models

# +
version = DiscreteDisentanglementBenchmark.version

for method_name, embed in embeds.items():
    print(method_name)
    bench_filename = run_paths[method_name] / f'disentanglement_metrics_{version}.pkl'
    if not bench_filename.exists():
        bench = DiscreteDisentanglementBenchmark(embed.X, discrete_target=embed.obs[cell_type_key])
        bench.evaluate()
        print(bench.get_results())
        bench.save(bench_filename)
# -

embed_subset = drvi.utils.pl.make_balanced_subsample(embeds['DRVI'], cell_type_key, min_count=20)
unique_plot_cts = [
    'CD4+ T cells',
    'CD8+ T cells',
    'NK cells',
    'NKT cells',
    'CD10+ B cells',
    'CD20+ B cells',
    'CD14+ Monocytes',
    'CD16+ Monocytes',
    'Plasma cells',
    'Erythrocytes',
    'Erythroid progenitors',
    'Megakaryocyte progenitors',
    'Monocyte progenitors',
    'Monocyte-derived dendritic cells',
    'Plasmacytoid dendritic cells',
    'HSPCs',
]

for method_name, embed in embeds.items():
    print(method_name)

    bench_filename = run_paths[method_name] / f'disentanglement_metrics_{version}.pkl'
    bench = DiscreteDisentanglementBenchmark.load(bench_filename, embed.X, discrete_target=embed.obs[cell_type_key], one_hot_target=None)
    sim_matrix = bench.get_results_details()['SMI'][unique_plot_cts].copy()
    
    k = cell_type_key
    unique_values = list(sorted(list(embed.obs[k].astype(str).unique())))
    method_embed_subset = embed[embed_subset.obs.index].copy()
    method_embed_subset.obs[cell_type_key] = pd.Categorical(method_embed_subset.obs[cell_type_key], unique_plot_cts)
    embed_subset = embed_subset[np.argsort(method_embed_subset.obs[cell_type_key].cat.codes)]
    method_embed_subset.uns[k + "_colors"] = 'black'
    vars = method_embed_subset.var
    vars['van'] = ~ (np.abs(method_embed_subset.X).max(axis=0, keepdims=True) > np.abs(method_embed_subset.X).max() / 5).flatten()
    vars['van'] = np.logical_and(vars['van'], (sim_matrix.max(axis=1) < 0.1).values)
    sim_matrix = (sim_matrix + 0.1) * (~(vars['van'].values[:, np.newaxis]))
    vars['plot_order'] = np.hstack([sim_matrix, sim_matrix * 0.01 + 0.3]).argmax(axis=1).tolist()
    if 'title' not in vars.columns:
        vars['title'] = np.char.add('Dim ', (1 + np.arange(method_embed_subset.n_vars)).astype(str))
        vars['order'] = np.arange(method_embed_subset.n_vars)
    vars['not_interesting'] = np.logical_or(vars['van'], vars['plot_order']==sim_matrix.shape[1])
    vars = pd.concat([vars.query('~not_interesting').sort_values('plot_order'), vars.query('not_interesting').sort_values('order')])
    vmin, vmax = symmetric_vlim(method_embed_subset.X)  # single linear color scale, symmetric around zero
    fig = sc.pl.heatmap(
        method_embed_subset,
        vars['title'],
        k,
        gene_symbols = 'title',
        layer=None,
        # var_group_positions=[(0,30), (31, 51), (52, 63)],
        # var_group_labels=['Cell-type indicator', 'Biological Process', 'Vanished'],
        # var_group_rotation=0,
        figsize=(10, 5),
        show_gene_labels=True,
        dendrogram=False,
        vmin=vmin, vmax=vmax,
        cmap=drvi.utils.pl.cmap.saturated_red_blue_cmap, show=False,
        # swap_axes=True,
    )
    fig['groupby_ax'].set_ylabel('Cell type')
    # fig['groupby_ax'].set_xlabel('')
    fig['groupby_ax'].get_images()[0].remove()
    pos = fig['groupby_ax'].get_position()
    pos.x0 += 0.015
    fig['groupby_ax'].set_position(pos)
    # fig['heatmap_ax'].yaxis.tick_right()
    # cbar = fig['heatmap_ax'].figure.get_axes()[-1]
    # pos = cbar.get_position()
    # # cbar.set_position([1., 0.77, 0.01, 0.13])
    # cbar.set_position([.95, 0.001, 0.01, 0.14])

    ax = fig['heatmap_ax']
    ax.set_ylabel('')
    ax.text(-0.31, 0.97, pretify_method_name(method_name), size=12, ha='left', weight='bold', color='black', rotation=0, transform=ax.transAxes)

    plt.savefig(output_dir / f"ct_vs_dim_heatmap_rotated_{method_name}.pdf", bbox_inches='tight')
    plt.show()



# # UMAPs of all models

# +
size = 3
methods_to_plot = ["DRVI", "DRVI-AP", "scVI", "scETM", "MOFA", "LIGER", "MICHIGAN", "PCA", "ICA", "BTCVAE", "scVI-PCA", "scVI-ICA",]

# n_col = len(embeds)
n_col = len(methods_to_plot)
for _, col in enumerate(plot_columns):
    fig,axs=plt.subplots(1, n_col,
                     figsize=(n_col * size, 1 * size),
                     sharey='row', squeeze=False)
    j = 0
    # for i, (method_name, embed) in enumerate(embeds.items()):
    for i, method_name in enumerate(methods_to_plot):
        embed = embeds[method_name]
    
        pos = (-0.1, 0.5)
        
        ax = axs[j, i]
        unique_values = list(sorted(list(embed.obs[col].astype(str).unique())))
        # if len(unique_values) <= 8:
        #     palette = dict(zip(unique_values, wong_pallete))
        if len(unique_values) <= 10:
            palette = dict(zip(unique_values, cat_10_pallete))
        elif len(unique_values) <= 20:
            palette = dict(zip(unique_values, cat_20_pallete))
        elif len(unique_values) <= 102:
            palette = dict(zip(unique_values, cat_100_pallete))
        else:
            palette = None
        sc.pl.umap(embed, color=col, 
                   palette=palette, 
                   ax=ax, show=False, frameon=False, title='' if j != 0 else pretify_method_name(method_name), 
                   legend_loc='none' if i != n_col - 1 else 'right margin',
                   colorbar_loc=None if i != n_col - 1 else 'right')
        if len(unique_values) > 30:
            if i == n_col - 1:
                ax.legend(ncol=len(unique_values)//15+1, bbox_to_anchor=(1.1, 1.05))
        if i == 0:
            ax.annotate(col_mapping[col], zorder=100, fontsize=12,
                        xy=pos, xytext=pos, textcoords='axes fraction', rotation='vertical', va='center', ha='center')

    plt.subplots_adjust(left=0.1,
                        bottom=0.05,
                        right=0.95,
                        top=0.95,
                        wspace=0.1,
                        hspace=0.1)
    
    plt.savefig(output_dir / f'umaps_for_all_runs_{col}.pdf', bbox_inches='tight')

# -



# ## DRVI



# +
col = cell_type_key
unique_values = list(sorted(list(embed.obs[col].astype(str).unique())))
palette = dict(zip(unique_values, cat_20_pallete))
fig = sc.pl.umap(embed_drvi, color=col, 
                 palette = palette, 
                 show=False, frameon=False, title='', 
                 legend_loc='right margin',
                 colorbar_loc=None,
                 return_fig=True)


plt.legend(ncol=1, bbox_to_anchor=(1.1, -.15))
fig.savefig(output_dir / f'drvi_umap.pdf', bbox_inches='tight', dpi=300)
# +
col = condition_key
unique_values = list(sorted(list(embed.obs[col].astype(str).unique())))
palette = dict(zip(unique_values, cat_20_pallete))
fig = sc.pl.umap(embed_drvi, color=col, 
                 palette = palette, 
                 show=False, frameon=False, title='', 
                 legend_loc='right margin',
                 colorbar_loc=None,
                 return_fig=True)


plt.legend(ncol=1, bbox_to_anchor=(1.1, -.15))
fig.savefig(output_dir / f'drvi_umap_batch.pdf', bbox_inches='tight', dpi=300)
# -





# # Analysis pipeline

model = model_drvi
embed = embed_drvi




fig = plot_latent_dims_in_umap(embed, directional=False, show=False)
fig.savefig(output_dir / f'drvi_red_blue_umaps.pdf', bbox_inches='tight', dpi=300)

fig = model.plot_interpretability_scores(embed, adata, score_threshold=0.1, show=False, ncols=6,)
fig.savefig(output_dir / f'interpretability_all.pdf', bbox_inches='tight', dpi=300)

int_df = model.get_interpretability_scores(embed, adata)

dim_subset = int_df.max(axis=0) >= 0.1
dim_subset = dim_subset[dim_subset].index.tolist()
fig = plot_latent_dims_in_umap(embed, directional=True, ncols=5, show=False, wspace=0.1, hspace=0.25, color_bar_rescale_ratio=0.95,
                                             dim_subset=dim_subset)
fig.savefig(output_dir / f'interpretable_dims_latents_on_umap.pdf', bbox_inches='tight', dpi=300)
plt.show()




# ## Visualize Example dimensions

fig = plot_latent_dims_in_umap(embed, directional=True, ncols=3, show=False, wspace=0.1, hspace=0.25, color_bar_rescale_ratio=0.95,
                                             dim_subset=['DR 16-', 'DR 18-', 'DR 25+', 'DR 23+', 'DR 15-'])
fig.savefig(output_dir / f'drvi_interesting_latents_on_umap.pdf', bbox_inches='tight', dpi=300)
plt.show()

fig = model.plot_interpretability_scores(embed, adata, score_threshold=0.1, ncols=6, show=False,
                                         dim_subset=['DR 16-', 'DR 18-', 'DR 25+', 'DR 23+', 'DR 15-'])
fig.savefig(output_dir / f'drvi_interesting_latents_interpretability.pdf', bbox_inches='tight', dpi=300)
plt.show()



# Rest of the relevant genes for DR 26+ relevant to dissociation stress response
fig = model.plot_interpretability_scores(embed, adata, score_threshold=0.1, ncols=6, show=False,
                                         dim_subset=['DR 25+'], n_top_genes=20,)



# ## Pair plot for lineage example


# +
def save_fn(fig, dim_i, dim_j, original_col):
    dir_name = output_dir
    dir_name.mkdir(parents=True, exist_ok=True)
    fig.savefig(dir_name / f'fig1_joint_plot_{original_col}_{dim_i}_{dim_j}.pdf', bbox_inches='tight', dpi=300)

def pp_fn(g):
    g.ax_marg_x.set_xlim(-2, 6)
    g.ax_marg_y.set_ylim(-6, 2)
    g.ax_marg_x.remove()
    g.ax_marg_y.remove()
    g.ax_joint.get_legend().remove()
    text = g.ax_joint.xaxis.get_label().get_text()
    if text == 'Dim 12':
        text = 'DR 23'
    g.ax_joint.text(0.82, 0.03, text, size=15, ha='left', color='black', rotation=0, transform=g.ax_joint.transAxes)
    text =  g.ax_joint.yaxis.get_label().get_text()
    if text == 'Dim 5':
        text = 'DR 15'
    g.ax_joint.text(0.03, 0.85, text, size=15, ha='left', color='black', rotation=90, transform=g.ax_joint.transAxes)
    plt.xlabel('', axes=g.ax_joint)
    plt.ylabel('', axes=g.ax_joint)

set_font_in_rc_params()
plot_per_latent_scatter(embed, [cell_type_key], col_mapping, xy_limit=5.5, dimensions=[[11, 4]], s=10, alpha=1, plot_height=5.,
                        save_fn=save_fn, pp_fn=pp_fn, zero_lines=True)
plt.rcParams.update(original_params)
# -






# ## Annotation improvement

model = model_drvi
embed = embed_drvi

# +
adata_aligned = adata_full[embed.obs.index].copy()
adata_aligned.X = adata_aligned.layers['counts'].copy()
sc.pp.normalize_total(adata_aligned, target_sum=1e4)
sc.pp.log1p(adata_aligned)
adata_aligned.layers['log1p'] = adata_aligned.X.copy()
adata_aligned.X = adata_aligned.layers['counts'].copy()

adata_aligned.obsm['X_umap_drvi'] = embed[adata_aligned.obs.index].obsm['X_umap']

adata_aligned


# +
from matplotlib.colors import LinearSegmentedColormap

cmap_data = {
    "red": ((0.0, 0.0, 136 / 255), (0.5, 235 / 256, 235 / 256), (0.65, 0.0, 0.0), (1.0, 0.0, 0.0)),
    "green": ((0.0, 0.0, 136 / 255), (0.5, 235 / 256, 235 / 256), (0.65, 200 / 255, 200 / 255), (1.0, 63 / 255, 0.0)),
    "blue": ((0.0, 0.0, 136 / 255), (0.5, 235 / 256, 235 / 256), (0.65, 255 / 255, 255 / 255), (1.0, 80 / 255, 0.0)),
}

more_gray_saturated_sky_cmap = LinearSegmentedColormap("SaturatedSky", cmap_data)
# -


dim_subset = ['DR 30-']

fig = plot_latent_dims_in_umap(embed, directional=True, ncols=3, show=False, wspace=0.1, hspace=0.25, color_bar_rescale_ratio=0.95,
                                             dim_subset=dim_subset, cmap=more_gray_saturated_sky_cmap, size=10)
fig.savefig(output_dir / f'drvi_additional_interesting_latents_on_umap_fib.pdf', bbox_inches='tight', dpi=300)
plt.show()

fig = model.plot_interpretability_scores(embed, adata, score_threshold=0.1, ncols=6, show=False,
                                         dim_subset=['DR 30-'])
fig.savefig(output_dir / f'drvi_additional_interesting_latents_interpretability_fib.pdf', bbox_inches='tight', dpi=300)
plt.show()

cutoff = np.abs(embed[:, embed.var['title'] == dim_subset[0][:-1]].X).max() / 2
adata_aligned.obs['Subset status'] = np.where(embed[adata_aligned.obs.index, embed.var[embed.var['title'] == dim_subset[0][:-1]].index].X.flatten()
                                      < -cutoff, 'Fibroblasts', 'other')
adata_aligned.obs['Subset status']

sc.pl.embedding(adata_aligned, basis='X_umap_drvi', color=['Subset status'], groups=['Fibroblasts'], 
                title='', frameon=False, show=False, na_in_legend=False)
plt.savefig(output_dir / f'drvi_additional_interesting_latents_umap_annot_fib.pdf', bbox_inches='tight', dpi=300)
plt.show()

adata_aligned[adata_aligned.obs['Subset status'] == 'Fibroblasts'].obs[cell_type_key].value_counts()

adata_aligned.obs['new_cell_type'] = np.where(
    adata_aligned.obs['Subset status'] == 'Fibroblasts',
    # adata_aligned.obs[cell_type_key].astype(str) + ' -> Fibroblasts',
    'Fibroblasts',
    adata_aligned.obs[cell_type_key],
)

ct_order = [
    'Fibroblasts',
    'HSPCs',
    'Erythroid progenitors',
    'Megakaryocyte progenitors',
    'Monocyte-derived dendritic cells',
]

marker_genes_for_mast = {
    'Fibroblasts': ['COL1A1'],
    'HSPC': ['CD34'],
    'Megakaryocyte prog.': ['GATA2'],
    'Erythroid prog.': ['GATA1'],
    'DCs': ['CD1C'],
}
sc.pl.dotplot(adata_aligned, marker_genes_for_mast, groupby='new_cell_type', standard_scale='var', layer='log1p',
              categories_order=ct_order + [c for c in adata_aligned.obs['new_cell_type'].unique() if c not in ct_order], show=False)
plt.savefig(output_dir / f'drvi_additional_interesting_latents_dotplot_fib.pdf', bbox_inches='tight', dpi=300)
plt.show()

# ### Validation of the fibroblast-like population with all genes (Supplementary Fig. 1l,m)
#
# Fibroblast markers such as DCN, LUM and PDGFRA are not part of the 12,303 genes of the Immune dataset. We use the original count matrices
# of the bone marrow samples (Oetjen et al., 2018) that contain the DR 30- cells, prepared by `data/immune/oetjen_full_genes.py`.

oetjen_path = Path('~/data/misc/oetjen_2018/oetjen_APU_all_genes.h5ad').expanduser()
dim_title = 'DR 30'
population_name = 'DR 30- population'
# known fibroblast markers and the pan-immune marker
fibroblast_panel = ['DCN', 'LUM', 'PDGFRA', 'COL1A1', 'COL1A2', 'COL3A1', 'PDGFRB']
immune_markers = ['PTPRC']

# Same label-free threshold as in the Immune dataset analysis: half of the maximum absolute value of the dimension
dim_values = pd.Series(embed[:, embed.var['title'] == dim_title].X.flatten(), index=embed.obs_names)
cutoff = np.abs(dim_values).max() / 2
population_cells = dim_values.index[dim_values < -cutoff]
print(f"Cutoff: {cutoff:.3f}, cells: {len(population_cells)}")
pd.crosstab(embed.obs.loc[population_cells, 'batch'], embed.obs.loc[population_cells, 'final_annotation'])

# #### Bone marrow samples with all genes

# +
adata_bm = sc.read_h5ad(oetjen_path)
assert population_cells.isin(adata_bm.obs_names).all()

adata_bm.X = adata_bm.layers['counts'].copy()
sc.pp.normalize_total(adata_bm, target_sum=1e4)
sc.pp.log1p(adata_bm)
adata_bm.layers['log1p'] = adata_bm.X.copy()
adata_bm.X = adata_bm.layers['counts'].copy()

adata_bm.obs['group'] = adata_bm.obs['final_annotation'].astype(str)
adata_bm.obs.loc[population_cells, 'group'] = population_name
group_sizes = adata_bm.obs['group'].value_counts()
group_order_bm = [population_name] + [g for g in group_sizes.index if g != population_name]
adata_bm.obs['group'] = pd.Categorical(adata_bm.obs['group'], group_order_bm)
adata_bm.obs[f'{dim_title} value'] = dim_values.loc[adata_bm.obs_names].values
group_sizes
# -


# #### Marker counts in the individual cells of the population

counts_df = pd.DataFrame(
    adata_bm[population_cells, fibroblast_panel + immune_markers].layers['counts'].toarray().astype(int),
    index=population_cells, columns=fibroblast_panel + immune_markers,
)
counts_df.insert(0, 'original annotation', adata_bm.obs.loc[population_cells, 'final_annotation'].values)
counts_df.insert(1, f'{dim_title} value', dim_values.loc[population_cells].round(2).values)
counts_df.to_csv(output_dir / 'fib_validation_population_counts.csv')
print('cells with the gene detected (of 12):', (counts_df[fibroblast_panel + immune_markers] > 0).sum().to_dict())
print('PTPRC UMIs in the cells where it is detected:', counts_df.loc[counts_df['PTPRC'] > 0, 'PTPRC'].tolist())
counts_df

# #### Figure (Supplementary Fig. 1l,m)
#
# k (top): fraction of cells with the gene detected (dot size, with the percentage for the fibroblast-like cells) and mean log-normalized expression scaled per gene (color) per cell type.
# l (bottom): log-normalized expression in individual cells (all 12 fibroblast-like cells and 12 randomly chosen cells of every other cell type),
# each gene divided by the 99th percentile of its nonzero values in all bone marrow cells (clipped at 1).
# Each other cell type has one broad marker, chosen among genes detected in at most 3 of the 12 fibroblast-like cells, and cell types and markers are in the same order (diagonal).

# +
fib_label = 'Fibroblast-like (DR 30−)'
# cell type -> its broad marker(s) (detected in at most 3 of the 12 fibroblast-like cells), in the order of the figure
celltype_marker = {
    'HSPCs': 'CD34', 'Megakaryocyte progenitors': 'ITGA2B', 'Erythroid progenitors': 'GATA1', 'Erythrocytes': 'GYPA',
    'Monocyte progenitors': 'AZU1', 'CD14+ Monocytes': 'CD14', 'CD16+ Monocytes': 'SIGLEC10',
    'Monocyte-derived dendritic cells': 'FCER1A', 'Plasmacytoid dendritic cells': 'LILRA4',
    'CD10+ B cells': 'VPREB1', 'CD20+ B cells': 'MS4A1', 'Plasma cells': 'TNFRSF17',
    'CD4+ T cells': 'IL7R', 'CD8+ T cells': 'CD8B', 'NKT cells': 'KLRB1', 'NK cells': 'KLRF1',
}
assert set(celltype_marker) == set(g for g in group_order_bm if g != population_name)
row_order = [fib_label] + list(celltype_marker)
col_groups = {'Fibroblast panel': [g for g in fibroblast_panel if g in adata_bm.var_names],
              'Other cell types': [g for v in celltype_marker.values() for g in ([v] if isinstance(v, str) else v)],
              'Pan-immune': ['PTPRC']}
fig_genes = [g for v in col_groups.values() for g in v]

cell_type = adata_bm.obs['group'].astype(str).replace({population_name: fib_label})
expr = pd.DataFrame(adata_bm[:, fig_genes].layers['log1p'].toarray(), index=adata_bm.obs_names, columns=fig_genes)
frac = (expr > 0).groupby(cell_type.values).mean().loc[row_order]
mean = expr.groupby(cell_type.values).mean().loc[row_order]
mean_scaled = (mean - mean.min()) / (mean.max() - mean.min())
print('detected in the 12 fibroblast-like cells:', (expr[cell_type == fib_label] > 0).sum().to_dict())

rng = np.random.default_rng(0)
heat_cells = []
for ct in row_order:
    idx = cell_type.index[cell_type == ct].to_numpy()
    heat_cells.append(idx if len(idx) <= 12 else rng.choice(idx, 12, replace=False))
heat = np.vstack([expr.loc[idx].to_numpy() for idx in heat_cells])
heat_scale = expr.where(expr > 0).quantile(0.99).to_numpy()  # per gene, 99th percentile of the nonzero values
heat = np.clip(heat / heat_scale, 0, 1)

n_rows, n_cols = len(row_order), len(fig_genes)
# k (top): per cell type, l (bottom): individual cells; both share the gene columns, legends on the right
fig = plt.figure(figsize=(0.3 * n_cols + 4.6, 0.3 * n_rows * 2.4 + 2.4))
gs = fig.add_gridspec(2, 2, height_ratios=[n_rows, 1.4 * n_rows], width_ratios=[0.3 * n_cols, 1.6], wspace=0.06, hspace=0.32)
ax_dot, ax_heat = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
gs_leg1 = gs[0, 1].subgridspec(4, 1, height_ratios=[1.2, 0.18, 1, 1.2])
ax_size, ax_cb1 = fig.add_subplot(gs_leg1[0]), fig.add_subplot(gs_leg1[1])
ax_cb2 = fig.add_subplot(gs[1, 1].subgridspec(3, 1, height_ratios=[1, 0.12, 2])[1])

xx, yy = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
dot_size = 120
sc_dot = ax_dot.scatter(xx.ravel(), yy.ravel(), s=frac.to_numpy().ravel() * dot_size, c=mean_scaled.to_numpy().ravel(),
                        cmap='Reds', vmin=0, vmax=1, edgecolors='0.3', linewidths=0.3)
ax_dot.set_yticks(range(n_rows), row_order, fontsize=8)
ax_dot.set_ylim(n_rows - 0.5, -0.5)
# detection percentage above the dots of the fibroblast-like row (row of interest)
for j in range(n_cols):
    ax_dot.annotate(f'{100 * frac.iloc[0, j]:.0f}', (j, 0), xytext=(5.5, 2.5), textcoords='offset points', ha='left', va='bottom', fontsize=5, color='0.25')
row_h = 12
im = ax_heat.imshow(heat, aspect='auto', cmap='viridis', vmin=0, vmax=1, interpolation='nearest', extent=(-0.5, n_cols - 0.5, n_rows * row_h, 0))
for r in range(1, n_rows):
    ax_heat.axhline(r * row_h, color='white', linewidth=0.6)
ax_heat.set_yticks((np.arange(n_rows) + 0.5) * row_h, row_order, fontsize=8)
ax_heat.tick_params(axis='y', length=0)
for ax in (ax_dot, ax_heat):
    ax.set_xticks(range(n_cols), fig_genes, rotation=90, fontsize=8)
    ax.set_xlim(-0.5, n_cols - 0.5)
    start = 0
    for name, genes in col_groups.items():
        if start > 0:
            ax.axvline(start - 0.5, color='0.5' if ax is ax_dot else 'white', linewidth=0.6 if ax is ax_dot else 1.2)
        if ax is ax_dot:
            ax.annotate('', xy=(start - 0.35, 1.02), xytext=(start + len(genes) - 0.65, 1.02),
                        xycoords=ax.get_xaxis_transform(), arrowprops=dict(arrowstyle='-', color='0.3', linewidth=0.8))
            ax.text(start + (len(genes) - 1) / 2, 1.04, name, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8)
        start += len(genes)
    ax.grid(False)
for ax, letter in ((ax_dot, 'l'), (ax_heat, 'm')):
    ax.text(-0.42, 1.08, letter, transform=ax.transAxes, fontsize=14, fontweight='bold', ha='left', va='bottom')

# legends: dot size and mean expression next to k, single-cell scale next to l
ax_size.axis('off')
for frac_value in (0.25, 0.5, 1.0):
    ax_size.scatter([], [], s=frac_value * dot_size, c='0.6', edgecolors='0.3', linewidths=0.3, label=f'{int(frac_value * 100)}%')
ax_size.legend(title='Detected in', loc='center left', ncol=1, frameon=False, fontsize=8, title_fontsize=8, scatterpoints=1,
               labelspacing=0.9, handletextpad=0.5)
cb1 = fig.colorbar(sc_dot, cax=ax_cb1, orientation='horizontal')
cb1.set_label('Mean expression\n(scaled per gene)', fontsize=8)
cb2 = fig.colorbar(im, cax=ax_cb2, orientation='horizontal')
cb2.set_label('Log-normalized expression\n(scaled per gene)', fontsize=8)
for cb in (cb1, cb2):
    cb.ax.tick_params(labelsize=7)
    cb.ax.grid(False)
fig.savefig(output_dir / 'fib_validation_markers_combined.pdf', bbox_inches='tight', dpi=300)
plt.show()







dim_subset = ['DR 19+', 'DR 29+', 'DR 16-']

fig = plot_latent_dims_in_umap(embed, directional=True, ncols=3, show=False, wspace=0.1, hspace=0.25, color_bar_rescale_ratio=0.95,
                                             dim_subset=dim_subset, cmap=more_gray_saturated_sky_cmap)
fig.savefig(output_dir / f'drvi_additional_interesting_latents_on_umap_DCs.pdf', bbox_inches='tight', dpi=300)
plt.show()

fig = model.plot_interpretability_scores(embed, adata, score_threshold=0.1, ncols=6, show=False,
                                         dim_subset=dim_subset)
fig.savefig(output_dir / f'drvi_additional_interesting_latents_interpretability_DCs.pdf', bbox_inches='tight', dpi=300)
plt.show()

adata_aligned.obs['Subset status'] = np.where(
    adata_aligned.obs[cell_type_key].isin(['Monocyte-derived dendritic cells']),
    np.where(
        embed[adata_aligned.obs.index, embed.var[embed.var['title'] == dim_subset[1][:-1]].index].X.flatten() > 3, 'DC1', 
        np.where(
            embed[adata_aligned.obs.index, embed.var[embed.var['title'] == dim_subset[2][:-1]].index].X.flatten() < -3, 'pDC',
            'DC2'
        )
    ),
    'other'
)
adata_aligned.obs['Subset status']

sc.pl.embedding(adata_aligned, basis='X_umap_drvi', color=['Subset status'], groups=['DC1', 'DC2', 'pDC'], 
                title='', frameon=False, show=False, na_in_legend=False)
plt.savefig(output_dir / f'drvi_additional_interesting_latents_umap_annot_DCs.pdf', bbox_inches='tight', dpi=300)
plt.show()

adata_aligned.obs['new_cell_type'] = np.where(
    adata_aligned.obs['Subset status'].isin(['DC1', 'DC2', 'pDC']),
    adata_aligned.obs[cell_type_key].astype(str) + ' -> ' + adata_aligned.obs['Subset status'].astype(str),
    adata_aligned.obs[cell_type_key],
)

adata_aligned.obs['new_cell_type'].value_counts()

ct_order = [
    'Monocyte-derived dendritic cells' + ' -> ' + 'DC1',
    'Monocyte-derived dendritic cells' + ' -> ' + 'DC2',
    'Monocyte-derived dendritic cells' + ' -> ' + 'pDC',
    'Plasmacytoid dendritic cells',
]

marker_genes_for_mast = {
    'DC1': ['BATF3', 'CADM1', 'CLEC9A'],
    'DC2': ['CLEC10A', 'FCER1A', 'CD1C'],
    'pDC': ['IL3RA', 'LILRA4', 'PLD4'],
}
sc.pl.dotplot(adata_aligned, marker_genes_for_mast, groupby='new_cell_type', standard_scale='var', layer='log1p',
              categories_order=ct_order + [c for c in adata_aligned.obs['new_cell_type'].unique() if c not in ct_order], show=False)
plt.savefig(output_dir / f'drvi_additional_interesting_latents_dotplot_DCs.pdf', bbox_inches='tight', dpi=300)
plt.show()

# ### Supporting data for the DC subtype labels (Supplementary Fig. 1g,n,o)
#
# Checks of the DC1 / DC2 / pDC-like labels above with information that DRVI did not use:
# established markers of each subtype and one marker for each other cell type, and an external annotation with CellTypist
# (model Immune_All_Low, without majority voting).

# +
import celltypist

dc_output_dir = proj_dir / 'plots' / 'immune_dc_subtypes'
dc_output_dir.mkdir(parents=True, exist_ok=True)
dc_cluster = 'Monocyte-derived dendritic cells'
# log-normalized expression of all genes of the Immune data
adata_dc = adata_aligned.copy()
adata_dc.X = adata_dc.layers['log1p'].copy()
# -

# #### DRVI-based labels
#
# Same rule as in the Immune notebook, applied to the cells annotated as monocyte-derived DCs.

# +
def factor_values(title):
    return np.asarray(embed[adata_dc.obs.index].X[:, list(embed.var['title']).index(title)]).flatten()


adata_dc.obs['DR 29'] = factor_values('DR 29')
adata_dc.obs['DR 16'] = factor_values('DR 16')
is_dc = (adata_dc.obs[cell_type_key] == dc_cluster).values

adata_dc.obs['DRVI label'] = np.where(~is_dc, 'other', np.where(adata_dc.obs['DR 29'] > 3, 'DC1', np.where(adata_dc.obs['DR 16'] < -3, 'pDC', 'DC2')))
counts = adata_dc.obs.loc[is_dc, 'DRVI label'].value_counts().rename('cells').to_frame()
counts['fraction'] = (counts['cells'] / counts['cells'].sum()).round(3)
counts.to_csv(dc_output_dir / 'dc_subtype_counts_drvi.csv')
print('cells annotated as', dc_cluster, ':', int(is_dc.sum()), '| DR 29 > 3:', int((adata_dc.obs.loc[is_dc, 'DR 29'] > 3).sum()), '| DR 16 < -3:', int((adata_dc.obs.loc[is_dc, 'DR 16'] < -3).sum()))
counts
# -

# cells annotated as plasmacytoid DCs in the original annotation: how many pass the DR 16 rule?
is_pdc_orig = (adata_dc.obs[cell_type_key] == 'Plasmacytoid dendritic cells').values
pd.Series({'original pDC cells': int(is_pdc_orig.sum()), 'of which DR 16 < -3': int((adata_dc.obs.loc[is_pdc_orig, 'DR 16'] < -3).sum()),
           'monocyte-derived DC cells with DR 16 < -3 (relabelled pDC)': int((adata_dc.obs.loc[is_dc, 'DRVI label'] == 'pDC').sum())})

# #### Annotation with CellTypist (without majority voting)
#
# CellTypist (model `Immune_All_Low`, 98 immune cell states) labels every cell of the Immune data from its own expression profile,
# without neighbourhood smoothing (`majority_voting=False`), so each label is independent of DRVI and of the original annotation.
# The log-normalised matrix computed above (10,000 counts per cell, log1p) is the input the model expects.

# +
import celltypist

ct_model_path = Path('~/.celltypist/data/models/Immune_All_Low.pkl').expanduser()
ct_model = celltypist.models.Model.load(str(ct_model_path))
ct_pred = celltypist.annotate(adata_dc, model=ct_model, majority_voting=False)
adata_dc.obs['CellTypist label'] = ct_pred.predicted_labels['predicted_labels'].astype(str).values
adata_dc.obs['CellTypist confidence'] = ct_pred.probability_matrix.max(axis=1).values
adata_dc.obs[['CellTypist label', 'CellTypist confidence']].to_csv(dc_output_dir / 'celltypist_labels_all_cells.csv')
# -

# #### Figure: established DC subtype markers and one marker for each other cell type
#
# Rows: the DRVI labels of the 478 cells annotated as monocyte-derived DCs (DC1, DC2, pDC-like), and every other annotated cell type of the Immune data.
# Columns: established markers of DC1, DC2, pDCs and monocytes (Villani et al., 2017; Collin and Bigley, 2018), and one broad marker for each other
# cell type, in the same order as the rows (diagonal).
# m (top): fraction of cells with the gene detected (dot size) and mean log-normalized expression scaled per gene (color).
# n (bottom): log-normalized expression in individual cells (all cells of groups with at most 20 cells, otherwise 20 randomly chosen cells),
# each gene divided by the 99th percentile of its nonzero values in all shown groups (clipped at 1).

# +
def first_available(candidates):
    hits = [g for g in candidates if g in adata_dc.var_names]
    return hits[0] if hits else None


est_markers = {
    'DC1': ['CLEC9A', 'XCR1', 'CADM1', 'IDO1'],
    'DC2': ['CD1C', 'FCER1A', 'CLEC10A'],
    'pDC': ['LILRA4', 'CLEC4C', 'IL3RA'],
    'CD14 Mo': ['CD14', 'VCAN'],
    'CD16 Mo': ['FCGR3A', 'MS4A7'],
}
print('missing in the Immune data:', [g for v in est_markers.values() for g in v if g not in adata_dc.var_names])
est_markers = {k: [g for g in v if g in adata_dc.var_names] for k, v in est_markers.items()}
# one broad marker for each other annotated cell type (first candidate present in the Immune data)
other_marker_candidates = {
    'HSPCs': ['CD34', 'PROM1'], 'Megakaryocyte progenitors': ['ITGA2B', 'PF4', 'GP9'], 'Erythroid progenitors': ['GATA1', 'KLF1'],
    'Erythrocytes': ['GYPA', 'ALAS2', 'CA1', 'HBD', 'SLC4A1', 'AHSP', 'HBM', 'SNCA'], 'Monocyte progenitors': ['AZU1', 'MPO', 'ELANE'],
    'CD10+ B cells': ['VPREB1', 'DNTT', 'MME'], 'CD20+ B cells': ['MS4A1', 'CD79A'], 'Plasma cells': ['TNFRSF17', 'MZB1', 'JCHAIN'],
    'CD4+ T cells': ['IL7R', 'CD4'], 'CD8+ T cells': ['CD8B', 'CD8A'], 'NKT cells': ['KLRB1'], 'NK cells': ['KLRF1', 'NCAM1'],
}
other_marker = {k: first_available(v) for k, v in other_marker_candidates.items()}
print('other cell type -> marker:', other_marker)
est_markers['Other cell types'] = [g for g in other_marker.values() if g is not None]
est_genes = [g for v in est_markers.values() for g in v]

ct = adata_dc.obs[cell_type_key].astype(str).values
row_masks = {
    'DC1 (DRVI)': (adata_dc.obs['DRVI label'] == 'DC1').values,
    'DC2 (DRVI)': (adata_dc.obs['DRVI label'] == 'DC2').values,
    'pDC-like (DRVI)': (adata_dc.obs['DRVI label'] == 'pDC').values,
    'Plasmacytoid dendritic cells': ct == 'Plasmacytoid dendritic cells',
    'CD14+ Monocytes': ct == 'CD14+ Monocytes',
    'CD16+ Monocytes': ct == 'CD16+ Monocytes',
}
row_masks.update({name: ct == name for name in other_marker_candidates})
assert set(np.unique(ct)) == set(list(row_masks)[3:]) | {dc_cluster}, set(np.unique(ct)) ^ (set(list(row_masks)[3:]) | {dc_cluster})
row_labels = [f'{name} ({int(m.sum())})' for name, m in row_masks.items()]
Xe = adata_dc[:, est_genes].X
Xe = Xe.toarray() if hasattr(Xe, 'toarray') else np.asarray(Xe)
frac_e = np.array([(Xe[m] > 0).mean(axis=0) for m in row_masks.values()])
mean_e = np.array([Xe[m].mean(axis=0) for m in row_masks.values()])
mean_e_scaled = (mean_e - mean_e.min(axis=0)) / (mean_e.max(axis=0) - mean_e.min(axis=0) + 1e-9)
det_table = pd.DataFrame(frac_e * 100, index=row_labels, columns=est_genes).round(1)
det_table.to_csv(dc_output_dir / 'dc_established_markers_detection_percent.csv')
print(det_table.to_string())

rng = np.random.default_rng(0)
n_heat = 20
heat_idx = []
for m in row_masks.values():
    idx = np.flatnonzero(m)
    heat_idx.append(idx if len(idx) <= n_heat else np.sort(rng.choice(idx, n_heat, replace=False)))
all_rows = np.flatnonzero(np.any(np.array(list(row_masks.values())), axis=0))
scale = np.array([np.quantile(v[v > 0], 0.99) if (v > 0).any() else 1. for v in Xe[all_rows].T])
heat_e = np.clip(np.vstack([Xe[idx] for idx in heat_idx]) / scale, 0, 1)
heat_sizes = [len(idx) for idx in heat_idx]

n_rows, n_cols = len(row_labels), len(est_genes)
fig = plt.figure(figsize=(0.3 * n_cols + 4.8, 0.3 * n_rows * 2.4 + 2.4))
gs = fig.add_gridspec(2, 2, height_ratios=[n_rows, 1.4 * n_rows], width_ratios=[0.3 * n_cols, 1.6], wspace=0.06, hspace=0.3)
ax_dot, ax_heat = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
gs_leg1 = gs[0, 1].subgridspec(4, 1, height_ratios=[1.2, 0.18, 1, 1.2])
ax_size, ax_cb1 = fig.add_subplot(gs_leg1[0]), fig.add_subplot(gs_leg1[1])
ax_cb2 = fig.add_subplot(gs[1, 1].subgridspec(3, 1, height_ratios=[1, 0.12, 2])[1])

xx, yy = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
dot_size = 120
sc_dot = ax_dot.scatter(xx.ravel(), yy.ravel(), s=frac_e.ravel() * dot_size, c=mean_e_scaled.ravel(), cmap='Reds', vmin=0, vmax=1,
                        edgecolors='0.3', linewidths=0.3)
ax_dot.set_yticks(range(n_rows), row_labels, fontsize=8)
ax_dot.set_ylim(n_rows - 0.5, -0.5)
ax_dot.axhline(2.5, color='0.5', linewidth=0.6)  # DRVI groups | annotated cell types
# detection percentage above the dots of the DRVI groups (rows of interest)
for i in range(3):
    for j in range(n_cols):
        ax_dot.annotate(f'{100 * frac_e[i, j]:.0f}', (j, i), xytext=(5.5, 2.5), textcoords='offset points', ha='left', va='bottom', fontsize=5, color='0.25')
bounds = np.cumsum([0] + heat_sizes)
im = ax_heat.imshow(heat_e, aspect='auto', cmap='viridis', vmin=0, vmax=1, interpolation='nearest', extent=(-0.5, n_cols - 0.5, bounds[-1], 0))
for b in bounds[1:-1]:
    ax_heat.axhline(b, color='white', linewidth=0.8)
ax_heat.set_yticks((bounds[:-1] + bounds[1:]) / 2, row_labels, fontsize=8)
ax_heat.tick_params(axis='y', length=0)
for ax in (ax_dot, ax_heat):
    ax.set_xticks(range(n_cols), est_genes, rotation=90, fontsize=8)
    ax.set_xlim(-0.5, n_cols - 0.5)
    start = 0
    for name, genes in est_markers.items():
        if start > 0:
            ax.axvline(start - 0.5, color='0.5' if ax is ax_dot else 'white', linewidth=0.6 if ax is ax_dot else 1.2)
        if ax is ax_dot:
            ax.annotate('', xy=(start - 0.35, 1.02), xytext=(start + len(genes) - 0.65, 1.02),
                        xycoords=ax.get_xaxis_transform(), arrowprops=dict(arrowstyle='-', color='0.3', linewidth=0.8))
            ax.text(start + (len(genes) - 1) / 2, 1.035, name, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8)
        start += len(genes)
    ax.grid(False)
for ax, letter in ((ax_dot, 'n'), (ax_heat, 'o')):
    ax.text(-0.42, 1.06, letter, transform=ax.transAxes, fontsize=14, fontweight='bold', ha='left', va='bottom')
ax_size.axis('off')
for frac_value in (0.25, 0.5, 1.0):
    ax_size.scatter([], [], s=frac_value * dot_size, c='0.6', edgecolors='0.3', linewidths=0.3, label=f'{int(frac_value * 100)}%')
ax_size.legend(title='Detected in', loc='center left', frameon=False, fontsize=8, title_fontsize=8, scatterpoints=1, labelspacing=0.9, handletextpad=0.5)
cb1 = fig.colorbar(sc_dot, cax=ax_cb1, orientation='horizontal')
cb1.set_label('Mean expression\n(scaled per gene)', fontsize=8)
cb2 = fig.colorbar(im, cax=ax_cb2, orientation='horizontal')
cb2.set_label('Log-normalized expression\n(scaled per gene)', fontsize=8)
for cb in (cb1, cb2):
    cb.ax.tick_params(labelsize=7)
    cb.ax.grid(False)
fig.savefig(dc_output_dir / 'dc_established_markers_combined.pdf', bbox_inches='tight', dpi=300)
plt.show()
# -

# #### CellTypist vs DRVI labels

conf_rows = {
    'DC1 (DRVI)': (adata_dc.obs['DRVI label'] == 'DC1').values,
    'DC2 (DRVI)': (adata_dc.obs['DRVI label'] == 'DC2').values,
    'pDC-like (DRVI)': (adata_dc.obs['DRVI label'] == 'pDC').values,
    'Annotated pDCs': (adata_dc.obs[cell_type_key] == 'Plasmacytoid dendritic cells').values,
}

# #### CellTypist without majority voting, uncertain predictions separated
#
# A prediction is uncertain when the CellTypist probability of the predicted label is below 0.3. These cells are counted in a separate column.
# Confident labels other than DC1, DC2 and pDC are pooled as other.

p_thres = 0.3
ct_label_unc = adata_dc.obs['CellTypist label'].astype(str).where(adata_dc.obs['CellTypist confidence'] >= p_thres, 'uncertain')
tab_unc = pd.DataFrame({name: ct_label_unc[m].value_counts() for name, m in conf_rows.items()}).T.fillna(0).astype(int)
tab_unc['other'] = tab_unc[[c for c in tab_unc.columns if c not in ('DC1', 'DC2', 'pDC', 'uncertain')]].sum(axis=1)
tab_unc = tab_unc.reindex(columns=['DC1', 'DC2', 'pDC', 'other', 'uncertain'], fill_value=0)
tab_unc.index = [f'{name} ({int(m.sum())})' for name, m in conf_rows.items()]
tab_unc = tab_unc.iloc[:3]  # DRVI labels only (no annotated-pDC reference row)
tab_unc.to_csv(dc_output_dir / 'dc_drvi_vs_celltypist_without_majority_voting_uncertain.csv')
dc_rows = ['DC1', 'DC2', 'pDC']
agree_unc = sum(int(tab_unc.iloc[i][lab]) if lab in tab_unc.columns else 0 for i, lab in enumerate(dc_rows))
n_unc = int(tab_unc.iloc[:3]['uncertain'].sum())
print(f'uncertain (probability < {p_thres}) among the 478 cells: {n_unc} | DRVI label == confident CellTypist label: {agree_unc} of {478 - n_unc} confident cells')
print(tab_unc.to_string())

# #### Figure: DRVI labels vs CellTypist, with the precision of each DRVI label
#
# Confusion table of the uncertain-separated CellTypist labels (above) for the DRVI labels, and the precision of each DRVI label:
# the fraction of its cells with a confident CellTypist label (probability >= 0.3) that CellTypist assigns to the same cell type.

# +
from matplotlib.colors import LinearSegmentedColormap

conf_cols = ['DC1', 'DC2', 'pDC', 'other', 'uncertain']
row_names = ['DC1 (DRVI)', 'DC2 (DRVI)', 'pDC-like (DRVI)']
row_match = ['DC1', 'DC2', 'pDC']
counts = tab_unc[conf_cols].to_numpy()
confident = counts[:, :4].sum(axis=1)
correct = np.array([counts[i, conf_cols.index(c)] for i, c in enumerate(row_match)])
precision = correct / confident
prec_table = pd.DataFrame({'cells': counts.sum(axis=1), 'confident CellTypist label': confident, 'same label': correct,
                           'precision': precision.round(3)}, index=tab_unc.index)
prec_table.to_csv(dc_output_dir / 'dc_drvi_vs_celltypist_precision.csv')
print(pd.concat([tab_unc[conf_cols], prec_table], axis=1).to_string())

row_labels_p = [f'{n} ({int(t)})' for n, t in zip(row_names, counts.sum(axis=1))]
frac_rows = counts / counts.sum(axis=1, keepdims=True)
fig = plt.figure(figsize=(7.0, 2.1))
gs = fig.add_gridspec(1, 4, width_ratios=[len(conf_cols), 3.6, 0.25, 0.18], wspace=0.08)
ax_c, ax_p, ax_cb = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[3])
im = ax_c.imshow(frac_rows, cmap='Blues', vmin=0, vmax=1, aspect='auto')
for i in range(counts.shape[0]):
    for j in range(counts.shape[1]):
        ax_c.text(j, i, str(counts[i, j]), ha='center', va='center', fontsize=8, color='white' if frac_rows[i, j] > 0.6 else 'black')
ax_c.set_xticks(range(len(conf_cols)), conf_cols, fontsize=8)
ax_c.set_yticks(range(len(row_labels_p)), row_labels_p, fontsize=8)
ax_c.xaxis.set_ticks_position('top')
ax_c.set_xlabel('CellTypist label', fontsize=8)
ax_c.xaxis.set_label_position('top')
ax_c.axvline(3.5, color='0.4', linewidth=0.8)
ax_c.tick_params(length=0)
for sp in ax_c.spines.values():
    sp.set_visible(False)
ax_c.grid(False)
ax_p.barh(range(len(precision)), precision, color='#4a7fb5', height=0.6)
for i, (p, c, t) in enumerate(zip(precision, correct, confident)):
    ax_p.text(p + 0.02, i, f'{100 * p:.1f}% ({c}/{t})', va='center', fontsize=7.5)
ax_p.set_ylim(len(precision) - 0.5, -0.5)
ax_p.set_xlim(0, 1.75)
ax_p.set_xticks([0, 0.5, 1], ['0', '0.5', '1'], fontsize=7.5)
ax_p.set_yticks([])
ax_p.set_title('Precision', fontsize=8)
for sp in ('top', 'right'):
    ax_p.spines[sp].set_visible(False)
ax_p.grid(False)
cb = fig.colorbar(im, cax=ax_cb)
cb.set_label('Fraction of the row', fontsize=7.5)
cb.ax.tick_params(labelsize=7)
cb.ax.grid(False)
fig.savefig(dc_output_dir / 'dc_drvi_vs_celltypist_precision.pdf', bbox_inches='tight', dpi=300)
plt.show()
# -

# ## SMI plot and finer concepts by DRVI

version = DiscreteDisentanglementBenchmark.version
bench_filename = run_paths['DRVI'] / f'disentanglement_metrics_{version}.pkl'
bench = DiscreteDisentanglementBenchmark.load(
    bench_filename, embed.X, discrete_target=embed.obs[cell_type_key], one_hot_target=None,
)
smi_df = bench.get_results_details()['SMI']
smi_df.index = embed.var['title']
# smi_df = smi_df.loc[smi_df.max(axis=1).sort_values(ascending=False).index]
smi_df.iloc[:3, :3]



# +
df = smi_df.T
cost_matrix = -df.values
max_size = max(cost_matrix.shape)
padded = np.full((max_size, max_size), fill_value=0.0)
padded[:cost_matrix.shape[0], :cost_matrix.shape[1]] = cost_matrix
# Compute optimal assignment
row_ind, col_ind = linear_sum_assignment(padded)

row_names = list(df.index)
col_names = list(df.columns)
assigned_rows = [row_names[i] for i in row_ind if i < len(row_names)]
assigned_cols = [col_names[j] for j in col_ind if j < len(col_names)]

df = df.loc[assigned_rows, assigned_cols].T

# +
plt.figure(figsize=(df.shape[1] / 1.5, df.shape[0] / 2.6))
ax = sns.heatmap(
    df,
    annot=True,
    fmt=".2f",
    cmap=drvi.utils.plotting.cmap.saturated_just_sky_cmap,
    linewidths=0.,
    cbar=True,
    cbar_kws={
        'label': f'SMI similarity values',
        'pad': 0.01, 'shrink': 0.25,
    },
    vmin=0.,
    vmax=1,
)
ax.grid(False)

plt.title(f"Pairwise similarity SMI for DRVI")
plt.xlabel("Cell Types")
plt.ylabel("Dimensions")
plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.savefig(output_dir / f'smi_pairwise.pdf', bbox_inches='tight', dpi=300)
plt.show()
# -



dim_subset = ['DR 1+', 'DR 3+', 'DR 11-']

fig = plot_latent_dims_in_umap(embed, directional=True, ncols=3, show=False, wspace=0.1, hspace=0.25, color_bar_rescale_ratio=0.95,
                                             dim_subset=dim_subset, cmap=more_gray_saturated_sky_cmap)
fig.savefig(output_dir / f'drvi_additional_interesting_latents_on_umap_t_subtype_1.pdf', bbox_inches='tight', dpi=300)
plt.show()

fig = model.plot_interpretability_scores(embed, adata, score_threshold=0.1, ncols=6, show=False,
                                         dim_subset=dim_subset)
fig.savefig(output_dir / f'drvi_additional_interesting_latents_interpretability_t_subtype_1.pdf', bbox_inches='tight', dpi=300)
plt.show()



dim_subset = ['DR 10+', 'DR 7-', 'DR 6+']

fig = plot_latent_dims_in_umap(embed, directional=True, ncols=3, show=False, wspace=0.1, hspace=0.25, color_bar_rescale_ratio=0.95,
                                             dim_subset=dim_subset, cmap=more_gray_saturated_sky_cmap)
fig.savefig(output_dir / f'drvi_additional_interesting_latents_on_umap_t_subtype_2.pdf', bbox_inches='tight', dpi=300)
plt.show()

fig = model.plot_interpretability_scores(embed, adata, score_threshold=0.1, ncols=6, show=False,
                                         dim_subset=dim_subset)
fig.savefig(output_dir / f'drvi_additional_interesting_latents_interpretability_t_subtype_2.pdf', bbox_inches='tight', dpi=300)
plt.show()




# # Gene scores and data-dependent (IND) scores of DRVI factors
#
# The (main) gene score of a factor direction is the product of max-LFC (magnitude) and min-LFC (specificity), obtained by traversing the factor in the decoder
# (`calculate_interpretability_scores`, stored in `latent_v2_5.h5ad`). The IND score is the data-dependent effect of the factor on the observed cells.
# This part compares a specific program (DR 16-, pDCs) with a broadly expressed one (DR 25+, technical stress), relates the IND score to the gene score, and plots the IND scores of the interpreted factors.

# +
from scipy import sparse
from scipy.stats import spearmanr
import matplotlib

gs_embed = embed_drvi[adata.obs_names].copy()      # latent_v2_5.h5ad of the DRVI run (gene scores (OOD_*) and IND scores in varm)
gs_dims = ['DR 16-', 'DR 25+']
gs_colors = {'DR 16-': '#1f78b4', 'DR 25+': '#e31a1c'}
gs_n_top, gs_n_dot, gs_n_union = 20, 10, 200
gs_score_keys = {'max-LFC': 'OOD_max_possible', 'min-LFC': 'OOD_min_possible', 'gene score': 'OOD_combined', 'IND': 'IND_linear_weighted_mean'}


def gs_dim_info(dim):
    """Index of the latent dimension, sign (+1 / -1) and the 'positive' / 'negative' suffix of the scores."""
    title, sign = dim[:-1].strip(), dim[-1]
    idx = int(np.where(gs_embed.var['title'] == title)[0][0])
    return idx, (1 if sign == '+' else -1), ('positive' if sign == '+' else 'negative')


gs_scores = {}
for dim in gs_dims:
    idx, _, direction = gs_dim_info(dim)
    gs_scores[dim] = pd.DataFrame({name: gs_embed.varm[f'{key}_{direction}'][idx] for name, key in gs_score_keys.items()}, index=adata.var_names)
gs_top = {dim: gs_scores[dim]['gene score'].sort_values(ascending=False).index[:gs_n_top].tolist() for dim in gs_dims}
pd.DataFrame({dim: gs_scores[dim].loc[gs_top[dim][:10], ['max-LFC', 'min-LFC']].median() for dim in gs_dims}).round(3)
# -

# ## Gene scores of a specific and a broadly expressed program (DR 16- vs DR 25+)
#
# Cells are active when the signed factor value is beyond half of its extreme value. The DE log fold change is the natural-log ratio of the mean
# library-size normalised expression (counts per 10,000) of active and all other cells (pseudo-count 0.01).
# Saved as `suppfig32ag_gene_scores_dr16_dr25.pdf` (Supplementary Fig. 32a-g).

# +
gs_counts = adata.layers['counts']
gs_counts = gs_counts.toarray() if sparse.issparse(gs_counts) else np.asarray(gs_counts)
gs_norm = gs_counts / gs_counts.sum(axis=1, keepdims=True) * 1e4

gs_active, gs_de, gs_groups = {}, {}, {}
for dim in gs_dims:
    idx, sign, _ = gs_dim_info(dim)
    z = sign * gs_embed.X[:, idx]
    thr = float(z.max() / 2)
    gs_active[dim] = z > thr
    gs_de[dim] = pd.Series(np.log((gs_norm[gs_active[dim]].mean(0) + 0.01) / (gs_norm[~gs_active[dim]].mean(0) + 0.01)), index=adata.var_names)
    title = dim[:-1].strip()
    gs_groups[dim] = (f'{title} > {thr:.2f}', f'{title} <= {thr:.2f}') if sign > 0 else (f'{title} < -{thr:.2f}', f'{title} >= -{thr:.2f}')
    adata.obs[f'{dim} group'] = pd.Categorical(np.where(gs_active[dim], gs_groups[dim][0], gs_groups[dim][1]), categories=list(gs_groups[dim]))
pd.DataFrame({dim: {'active cells': int(gs_active[dim].sum()), 'median DE LFC, top 20': gs_de[dim][gs_top[dim]].median(),
                    'median DE LFC, other genes': gs_de[dim].drop(gs_top[dim]).median()} for dim in gs_dims}).round(2)

# +
fig = plt.figure(figsize=(16, 12.5))
gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 0.62, 0.9], hspace=0.6, wspace=1.15)
for j, (dim, letter) in enumerate(zip(gs_dims, 'ab')):
    ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
    df = gs_scores[dim]
    pts = ax.scatter(df['max-LFC'], df['min-LFC'], c=df['gene score'], s=8, cmap='viridis')
    for gene in gs_top[dim][:15]:
        ax.text(df.loc[gene, 'max-LFC'], df.loc[gene, 'min-LFC'], gene, fontsize=6.5)
    ax.set_title(f'{dim}: gene scores from the decoder traversal', fontsize=9.5)
    ax.set_xlabel('max-LFC (magnitude)')
    ax.set_ylabel('min-LFC (specificity)')
    ax.text(-0.12, 1.05, letter, transform=ax.transAxes, fontsize=13, fontweight='bold')
    cb = plt.colorbar(pts, ax=ax, pad=0.02)
    cb.set_label('gene score (max-LFC x min-LFC)', fontsize=8)
    cb.ax.tick_params(labelsize=7)

ax = fig.add_subplot(gs[0, 4:6])
positions, labels, rs = [], [], np.random.RandomState(0)
for k, dim in enumerate(gs_dims):
    top, rest = gs_de[dim][gs_top[dim]], gs_de[dim].drop(gs_top[dim])
    pos = [3 * k, 3 * k + 1]
    ax.boxplot([rest.values, top.values], positions=pos, widths=0.7, showfliers=False)
    ax.scatter(rs.normal(pos[1], 0.05, len(top)), top.values, s=12, color=gs_colors[dim], zorder=3)
    positions += pos
    labels += ['other\ngenes', f'top {gs_n_top}']
    ax.text(3 * k + 0.5, -0.2, dim, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8.5)
ax.axhline(0, color='grey', lw=0.8, ls=':')
ax.set_xticks(positions)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel('DE LFC (ln), group vs other cells', fontsize=9)
ax.set_title('DE of the top genes vs other genes', fontsize=9.5)
ax.text(-0.2, 1.05, 'c', transform=ax.transAxes, fontsize=13, fontweight='bold')

for j, (dim, letter) in enumerate(zip(gs_dims, 'de')):
    ax = fig.add_subplot(gs[1, 3 * j:3 * j + 3])
    sc.pl.dotplot(adata, gs_top[dim][:gs_n_dot], groupby=f'{dim} group', layer='lognorm', standard_scale=None,
                  title=f'{dim}: top {gs_n_dot} genes', ax=ax, show=False)
    ax.text(-0.05, 1.15, letter, transform=ax.transAxes, fontsize=13, fontweight='bold')

for j, (dim, letter) in enumerate(zip(gs_dims, 'fg')):
    ax = fig.add_subplot(gs[2, 3 * j:3 * j + 3])
    name_in, name_out = gs_groups[dim]
    genes = gs_top[dim][:gs_n_dot]
    x = adata[:, genes].layers['lognorm']
    small = sc.AnnData(X=np.asarray(x.todense() if sparse.issparse(x) else x), obs=adata.obs[[f'{dim} group']].copy(), var=pd.DataFrame(index=genes))
    sc.tl.rank_genes_groups(small, groupby=f'{dim} group', groups=[name_in], reference='rest', method='wilcoxon', use_raw=False)
    sc.pl.rank_genes_groups_violin(small, groups=[name_in], gene_names=genes, use_raw=False, ax=ax, show=False, size=0.5, strip=False)
    ax.set_title(f'{dim}: expression of the top {gs_n_dot} genes ({name_in} vs rest)', fontsize=9.5)
    ax.set_ylabel('log-normalised expression')
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color='#1f77b4'), plt.Rectangle((0, 0), 1, 1, color='#ff7f0e')],
              labels=[name_in, name_out], frameon=False, fontsize=8, loc='upper right')
    ax.text(-0.05, 1.12, letter, transform=ax.transAxes, fontsize=13, fontweight='bold')
fig.savefig(output_dir / 'suppfig32ag_gene_scores_dr16_dr25.pdf', bbox_inches='tight')
plt.show()
# -

# ## Data-dependent (IND) score versus the mechanistic gene score
#
# Top genes by IND score, and IND score against the gene score for all genes (axes start at 1e-2 / 1e-4 (gene score) and 0.1 / 0.01 (IND); genes below are near zero).
# The Spearman correlation is computed on all genes.
# Saved as `ind_vs_ood.pdf`.

# +
def repel_labels(fig, ax, anns, n_iter=400, pad=2.0):
    """Move annotations apart (in display coordinates) until their boxes no longer overlap; the arrows keep them tied to their points."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    axbox = ax.get_window_extent()
    pos = [np.array(ax.transData.transform(a.xy)) + np.array([6.0, 6.0]) for a in anns]
    for _ in range(n_iter):
        moved = False
        for a, p in zip(anns, pos):
            a.set_position(inv.transform(p))
        boxes = [matplotlib.text.Text.get_window_extent(a, renderer) for a in anns]
        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                bi, bj = boxes[i], boxes[j]
                ox = min(bi.x1, bj.x1) - max(bi.x0, bj.x0) + pad
                oy = min(bi.y1, bj.y1) - max(bi.y0, bj.y0) + pad
                if ox > 0 and oy > 0:
                    sgn = 1.0 if (bi.y0 + bi.y1) >= (bj.y0 + bj.y1) else -1.0
                    pos[i][1] += sgn * oy / 2 + sgn * 0.5
                    pos[j][1] -= sgn * oy / 2 + sgn * 0.5
                    moved = True
        for k, b in enumerate(boxes):
            pos[k][0] = min(max(pos[k][0], axbox.x0 + 2), axbox.x1 - b.width - 2)
            pos[k][1] = min(max(pos[k][1], axbox.y0 + 2), axbox.y1 - b.height - 2)
        if not moved:
            break
    for a, p in zip(anns, pos):
        a.set_position(inv.transform(p))


ood, ind = 'gene score', 'IND'
ind_summary = pd.DataFrame({dim: {
    'IND top-20 min': gs_scores[dim][ind].nlargest(20).min(), 'IND top-20 max': gs_scores[dim][ind].nlargest(20).max(),
    'shared top-10 (gene score, IND)': len(set(gs_scores[dim][ood].nlargest(10).index) & set(gs_scores[dim][ind].nlargest(10).index)),
    'shared top-20 (gene score, IND)': len(set(gs_scores[dim][ood].nlargest(20).index) & set(gs_scores[dim][ind].nlargest(20).index)),
    'Spearman gene score vs IND (all genes)': spearmanr(gs_scores[dim][ood], gs_scores[dim][ind])[0],
} for dim in gs_dims}).round(3)

fig = plt.figure(figsize=(22, 5.6))
gs = fig.add_gridspec(1, 4, wspace=0.42)
for j, (dim, letter) in enumerate(zip(gs_dims, 'ab')):
    ax = fig.add_subplot(gs[0, j])
    df = gs_scores[dim]
    top_ind = df[ind].nlargest(gs_n_top).index
    top_ood = set(df[ood].nlargest(gs_n_top).index)
    ax.barh(range(gs_n_top), df.loc[top_ind, ind].values, color=[gs_colors[dim] if g in top_ood else '0.7' for g in top_ind])
    ax.set_yticks(range(gs_n_top))
    ax.set_yticklabels(top_ind, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('IND score', fontsize=10)
    ax.set_title(f'{dim}: top {gs_n_top} genes by IND score\n(coloured: also in the gene-score top {gs_n_top})', fontsize=9.5)
    ax.text(-0.18, 1.08, letter, transform=ax.transAxes, fontsize=13, fontweight='bold')
axis_min = {'DR 16-': (1e-2, 0.1), 'DR 25+': (1e-4, 0.01)}   # (gene score, IND) lower limits of the axes
for j, (dim, letter) in enumerate(zip(gs_dims, 'cd')):
    ax = fig.add_subplot(gs[0, 2 + j])
    df = gs_scores[dim]
    x, y = df[ood].clip(lower=1e-6), df[ind].clip(lower=1e-6)
    ax.scatter(x, y, s=8, color='0.75', lw=0)
    top = gs_scores[dim][ood].nlargest(gs_n_top).index
    ax.scatter(x[top], y[top], s=16, color=gs_colors[dim], lw=0, label=f'gene-score top {gs_n_top}')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(left=axis_min[dim][0], right=x.max() * 2)
    ax.set_ylim(bottom=axis_min[dim][1], top=y.max() * 2)
    lab = list(dict.fromkeys(list(df[ood].nlargest(5).index) + list(df[ind].nlargest(5).index)))
    anns = [ax.annotate(g, xy=(x[g], y[g]), xytext=(x[g], y[g]), fontsize=8, arrowprops=dict(arrowstyle='-', lw=0.5, color='0.35', shrinkA=0, shrinkB=1)) for g in lab]
    ax.set_xlabel('gene score (max-LFC x min-LFC)')
    ax.set_ylabel('IND score')
    ax.set_title(f"{dim}: all {len(df)} genes\n(Spearman rho = {ind_summary.loc['Spearman gene score vs IND (all genes)', dim]:.2f})", fontsize=9.5)
    ax.text(-0.22, 1.1, letter, transform=ax.transAxes, fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    repel_labels(fig, ax, anns)
fig.savefig(output_dir / 'ind_vs_ood.pdf', bbox_inches='tight')
plt.show()
ind_summary
# -

# ## IND gene scores of all factors
#
# The ten genes with the highest data-dependent (IND) score, shown for the same factor directions as `interpretability_all.pdf`
# (directions with a maximum gene score of at least 0.1). Saved as `suppfig33a_ind_interpretability_all.pdf`.

ood_df = model_drvi.get_interpretability_scores(gs_embed, adata)
ood_dims = ood_df.columns[(ood_df.max(axis=0) >= 0.1).to_numpy()].to_list()
ind_df = model_drvi.get_interpretability_scores(gs_embed, adata, key='IND_linear_weighted_mean')
fig = drvi.utils.pl.plot_interpretability_scores(ind_df, score_threshold=0.1, ncols=6, show=False, color='#1f4e79', dim_subset=ood_dims)
for ax in fig.axes:
    ax.set_xlabel('IND score')
fig.savefig(output_dir / 'suppfig33a_ind_interpretability_all.pdf', bbox_inches='tight', dpi=300)
plt.show()
