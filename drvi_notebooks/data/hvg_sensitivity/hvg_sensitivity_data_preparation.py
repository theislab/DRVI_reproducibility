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

# # HVG sensitivity: data preparation
#
# Prepares the Immune, developmental pancreas, and HLCA datasets with 500, 1000, 2000, 4000, and 8000 highly variable genes (HVGs).
# For each dataset, the HVG selection method used for the benchmark is kept:
# - Immune: batch-aware `hvg_batch` (scIB, cell_ranger flavor, batch = `batch`) as in `data/immune/data_preparation.py`.
# - Pancreas: `scvelo.pp.filter_and_normalize(min_shared_counts=20, n_top_genes=N)` as in `data/developmental/scvelo_any_data_preparation.py`.
# - HLCA: the benchmark uses a fixed list of 2,000 HVGs from the HLCA reference model. For other sizes, we select genes with batch-aware `hvg_batch` (cell_ranger flavor, batch = `dataset`) on the normalized expression.
#
# For immune and pancreas, the 2,000-gene selection is checked to reproduce the benchmark data exactly.

# %load_ext autoreload
# %autoreload 2

# ## Imports

# +
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

import matplotlib, matplotlib.cbook
# scvelo 0.2.5 (used for the original pancreas preprocessing) expects this alias removed in matplotlib 3.9
matplotlib.cbook.mplDeprecation = matplotlib.MatplotlibDeprecationWarning
import scvelo

from drvi.utils.misc import hvg_batch
from drvi_notebooks.data.immune.data_preparation import ImmuneDataCleaner
from drvi_notebooks.utils.data import data_registry, HVG_SENSITIVITY_N_HVGS
# -

import warnings
warnings.filterwarnings('ignore')

# ## Config

N_HVGS = HVG_SENSITIVITY_N_HVGS
N_HVGS


def output_path(base_data_key, n_hvg):
    return Path(data_registry.get(f"{base_data_key}_n{n_hvg}").adata_path).expanduser()


def save_x_pca(data_key):
    # Same as data/pca/add_pca_for_datasets.py
    ds = data_registry.get(data_key)
    adata_path = Path(ds.adata_path).expanduser()
    x_pca_path = adata_path.parent / (adata_path.stem + '_x_pca.npy')
    if x_pca_path.exists():
        print(x_pca_path, "already exists")
        return
    adata = ad.read_h5ad(adata_path)
    if ds.normalized_layer is not None and ds.normalized_layer != "X":
        adata.X = adata.layers[ds.normalized_layer]
    sc.tl.pca(adata)
    np.save(x_pca_path, adata.obsm['X_pca'])


selected_genes = {}

# # Immune

# +
immune_input = os.path.expanduser('~/data/misc/Immune_ALL_human.h5ad')
immune_output_dir = os.path.expanduser('~/data/prepared/immune_all_human')

cleaner = ImmuneDataCleaner(immune_input, immune_output_dir)
adata_immune = cleaner.clean(cleaner.read())
adata_immune
# -

for n_hvg in N_HVGS:
    out_path = output_path('immune_hvg', n_hvg)
    cleaner.n_hvg = n_hvg
    adata_hvg, hvg_genes = cleaner.hvg(adata_immune)
    selected_genes[('immune_hvg', n_hvg)] = list(hvg_genes)
    if out_path.exists():
        print(out_path, "already exists")
        continue
    # Same steps as ImmuneDataCleaner.prepare_data, without the (slow) DE-based gene activities
    cleaner.enrich_layers(adata_hvg)
    cleaner.calculate_cell_embeddings(adata_hvg)
    adata_hvg.write(out_path)
    print(n_hvg, adata_hvg.shape, out_path)

# Check: 2,000 HVGs reproduce the benchmark gene list
benchmark_genes = ad.read_h5ad(Path(data_registry.get('immune_hvg').adata_path).expanduser(), backed='r').var_names.tolist()
assert selected_genes[('immune_hvg', 2000)] == benchmark_genes
print("Immune: 2,000 HVGs identical to the benchmark data")

del adata_immune

# # Developmental pancreas

# +
pancreas_all_path = os.path.expanduser('~/data/developmental/pancreas_scvelo_all.h5ad')
pancreas_benchmark = ad.read_h5ad(Path(data_registry.get('pancreas_scvelo').adata_path).expanduser())

adata_pancreas_all = ad.read_h5ad(pancreas_all_path)
# pancreas_scvelo_all keeps genes with >= 10 counts, a superset of genes passing min_shared_counts=20.
# Start from raw spliced counts as in scvelo.datasets.pancreas() (X == spliced)
adata_pancreas_all.X = adata_pancreas_all.layers['spliced'].copy()
for layer in ['all_norm_log1p', 'spliced_norm_log1p', 'unspliced_norm_log1p']:
    del adata_pancreas_all.layers[layer]
# Cell sizes were computed on the full gene set before filtering; reuse them so normalization is identical
for col in ['initial_size', 'initial_size_spliced', 'initial_size_unspliced']:
    adata_pancreas_all.obs[col] = pancreas_benchmark.obs.loc[adata_pancreas_all.obs.index, col]
adata_pancreas_all
# -

for n_hvg in N_HVGS:
    out_path = output_path('pancreas_scvelo', n_hvg)
    adata = adata_pancreas_all.copy()
    # Same steps as scvelo_any_data_preparation.py
    scvelo.pp.filter_and_normalize(adata, min_shared_counts=20, n_top_genes=n_hvg)
    adata.layers['scvelo_normalized'] = adata.X.copy()
    for new_col, col in [
        ('spliced_norm_log1p', 'spliced_counts'),
        ('unspliced_norm_log1p', 'unspliced_counts'),
        ('all_norm_log1p', 'counts'),
    ]:
        adata.X = adata.layers[col].astype(np.float32).copy()
        sc.pp.normalize_per_cell(adata)
        sc.pp.log1p(adata)
        adata.layers[new_col] = adata.X.copy()
    # Gene-independent annotations (CellRank fate probabilities, latent time, ...) from the benchmark data
    for col in pancreas_benchmark.obs.columns:
        if col not in adata.obs.columns:
            adata.obs[col] = pancreas_benchmark.obs.loc[adata.obs.index, col]
    selected_genes[('pancreas_scvelo', n_hvg)] = adata.var_names.tolist()
    print(n_hvg, adata.shape)
    if out_path.exists():
        print(out_path, "already exists")
        continue
    adata.write(out_path)

# Check: 2,000 HVGs reproduce the benchmark gene list and normalized values
adata_2000 = ad.read_h5ad(output_path('pancreas_scvelo', 2000))
assert adata_2000.var_names.tolist() == pancreas_benchmark.var_names.tolist()
for layer in ['counts', 'scvelo_normalized']:
    assert np.allclose(adata_2000.layers[layer].toarray(), pancreas_benchmark.layers[layer].toarray(), atol=1e-5), layer
print("Pancreas: 2,000 HVGs identical to the benchmark data")

del adata_pancreas_all, adata_2000

# # HLCA

# +
hlca_path = os.path.expanduser("~/data/HLCA/hlca_core_cellxgene.h5ad")
ref_var_names_path = os.path.expanduser("~/data/HLCA/HLCA_reference_model/var_names.csv")

adata_hlca = sc.read_h5ad(hlca_path)
adata_hlca
# -

# HVG selection on the normalized expression (X), batch-aware over the 14 datasets
adata_for_hvg = ad.AnnData(X=adata_hlca.X, obs=adata_hlca.obs[['dataset']].copy(), var=pd.DataFrame(index=adata_hlca.var_names))
for n_hvg in N_HVGS:
    selected_genes[('hlca_sample', n_hvg)] = hvg_batch(adata_for_hvg, batch_key='dataset', target_genes=n_hvg, adataOut=False)
del adata_for_hvg

for n_hvg in N_HVGS:
    out_path = output_path('hlca_sample', n_hvg)
    if out_path.exists():
        print(out_path, "already exists")
        continue
    # Same steps as data/hlca/data_preparation.py
    keep = adata_hlca.var.index.isin(selected_genes[('hlca_sample', n_hvg)])
    adata_hvg = adata_hlca[:, keep].copy()
    adata_hvg.layers['counts'] = adata_hlca.raw.X[:, keep]
    del adata_hvg.raw
    adata_hvg.write(out_path)
    print(n_hvg, adata_hvg.shape, out_path)

# Overlap with the 1,996 reference-model genes used in the benchmark
ref_var_names = set(pd.read_csv(ref_var_names_path, header=None, names=["ensembl_id"])['ensembl_id']) & set(adata_hlca.var_names)
for n_hvg in N_HVGS:
    genes = set(selected_genes[('hlca_sample', n_hvg)])
    print(f"HLCA {n_hvg} HVGs: {len(genes & ref_var_names)} of {len(ref_var_names)} reference genes included")

del adata_hlca

# # Summary of selected genes

rows = []
for (data_key, n_hvg), genes in selected_genes.items():
    smaller = [n for n in N_HVGS if n < n_hvg]
    prev_genes = set(selected_genes[(data_key, max(smaller))]) if smaller else set()
    rows.append(dict(
        data_key=data_key, n_hvg_target=n_hvg, n_genes=len(genes),
        frac_of_previous_size_included=len(prev_genes & set(genes)) / len(prev_genes) if prev_genes else np.nan,
    ))
summary_df = pd.DataFrame(rows)
summary_df

# # PCA for integration metrics

for base_data_key in ['immune_hvg', 'pancreas_scvelo', 'hlca_sample']:
    for n_hvg in N_HVGS:
        save_x_pca(f"{base_data_key}_n{n_hvg}")

# # Final check

for base_data_key in ['immune_hvg', 'pancreas_scvelo', 'hlca_sample']:
    for n_hvg in N_HVGS:
        ds = data_registry.get(f"{base_data_key}_n{n_hvg}")
        adata = ad.read_h5ad(Path(ds.adata_path).expanduser(), backed='r')
        assert ds.counts_layer in adata.layers
        assert ds.cell_type_key in adata.obs
        assert ds.batch_key is None or ds.batch_key in adata.obs
        print(ds.data_key, adata.shape, Path(ds.adata_path).expanduser().stat().st_size // 2**20, "MiB")


