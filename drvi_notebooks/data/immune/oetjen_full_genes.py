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

# # All genes for the Oetjen bone marrow samples of the Immune dataset
#
# The Immune dataset (Luecken et al., 2022) contains 12,303 genes only. To check fibroblast / stromal markers that are not part
# of it (e.g., DCN, LUM, PDGFRA), we download the original count matrices of the Oetjen et al. (2018) bone marrow samples
# A, P, and U (GEO: GSE120221), which contain all cells of the DR 30- population, and match them to the Immune dataset by barcode.

# ## Imports

# +
import os
import urllib.request
from pathlib import Path

import anndata as ad
import pandas as pd
import scanpy as sc

# -

# ## Config

output_dir = Path(os.path.expanduser('~/data/misc/oetjen_2018'))
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / 'oetjen_APU_all_genes.h5ad'

geo_samples = {
    # Immune dataset batch: GEO sample
    'Oetjen_A': ('GSM3396161', 'A'),
    'Oetjen_P': ('GSM3396176', 'P'),
    'Oetjen_U': ('GSM3396184', 'U'),
}
geo_url = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3396nnn/{gsm}/suppl/{gsm}_{kind}_{sample}.{ext}.gz"

# ## Download

for batch, (gsm, sample) in geo_samples.items():
    for kind, ext in [('barcodes', 'tsv'), ('genes', 'tsv'), ('matrix', 'mtx')]:
        url = geo_url.format(gsm=gsm, kind=kind, sample=sample, ext=ext)
        filename = output_dir / url.split('/')[-1]
        if not filename.exists():
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, filename)

# ## Read and match to the Immune dataset

# +
# Original Immune dataset (all 12,303 genes, raw counts in layers['counts'])
adata_immune = sc.read(os.path.expanduser('~/data/misc/Immune_ALL_human.h5ad'))

adatas = []
for batch, (gsm, sample) in geo_samples.items():
    adata = sc.read_mtx(output_dir / f'{gsm}_matrix_{sample}.mtx.gz').T
    barcodes = pd.read_csv(output_dir / f'{gsm}_barcodes_{sample}.tsv.gz', header=None, sep='\t')[0]
    genes = pd.read_csv(output_dir / f'{gsm}_genes_{sample}.tsv.gz', header=None, sep='\t')
    adata.obs_names = barcodes.values + '-' + batch
    adata.var_names = genes[1].values
    adata.var['gene_ids'] = genes[0].values
    adata.var_names_make_unique()
    adata.obs['batch'] = batch
    adatas.append(adata)
adata = ad.concat(adatas, merge='same')
adata.layers['counts'] = adata.X.copy()
print(adata)
# -

# Cells of the Immune dataset (after its QC) and their annotation
adata.obs['in_immune_dataset'] = adata.obs_names.isin(adata_immune.obs_names)
print(adata.obs.groupby('batch')['in_immune_dataset'].agg(['sum', 'size']))
immune_cells = adata_immune.obs_names[adata_immune.obs['batch'].isin(list(geo_samples))]
assert immune_cells.isin(adata.obs_names).all()

adata = adata[adata.obs['in_immune_dataset']].copy()
for col in ['final_annotation', 'tissue', 'study']:
    adata.obs[col] = adata_immune.obs.loc[adata.obs_names, col]

# Sanity check: counts of genes shared with the Immune dataset
shared_genes = adata.var_names.intersection(adata_immune.var_names)
x_geo = adata[:, shared_genes].X.toarray()
x_immune = adata_immune[adata.obs_names, shared_genes].layers['counts']
x_immune = x_immune.toarray() if hasattr(x_immune, 'toarray') else x_immune
print(f"{len(shared_genes)} shared genes; fraction of identical count entries: {(x_geo == x_immune).mean():.6f}; "
      f"total counts GEO / Immune: {x_geo.sum():.0f} / {x_immune.sum():.0f}")

adata.write(output_path)
output_path
