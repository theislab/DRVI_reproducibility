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

# # DR 20+ gene score of endothelial cells along the tumor edge of a Xenium SCLC section
#
# Xenium Prime 5K section of a resected small-cell lung cancer (GEO GSE343063, sample GSM9945417 = section p3). The DRVI latent cannot
# be computed on a 5K panel, so DR 20+ is read out as the score of the 15 top-20 DR 20+ genes that are on the panel, computed in vascular
# endothelial cells (EC) only. Steps:
# - QC (at least 20 transcripts and 10 detected genes, cell area at most 400 um2) and Leiden clustering; clusters were labelled by
#   hand from their markers (labels below).
# - Tumor mask from the density of tumor-cluster cells and signed distance of every cell to the tumor edge (negative inside).
# - Vascular EC: cells of the EC cluster with at least 2 counts of pan-EC genes and fewer than 2 counts of lymphatic EC genes.
# - Score: scanpy `score_genes` (ctrl_size 50, n_bins 25, random_state 0) on the EC only, normalized to their median total counts, log1p.
#
# The HLCA panel uses the sample table written by `hlca_dr20_endothelial.py`, which must be run first.

# # Imports

# +
import gzip
import io
import os
import urllib.request
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import ndimage as ndi
from scipy import sparse, stats
# -

import warnings
warnings.filterwarnings('ignore')

# # Config

cwd = os.getcwd()
proj_dir = Path(cwd).parent.parent
output_dir = proj_dir / 'plots' / 'dr20_xenium_sclc'
output_dir.mkdir(parents=True, exist_ok=True)
hlca_dir = proj_dir / 'plots' / 'hlca_dr20_endothelial'   # outputs of hlca_dr20_endothelial.py
output_dir

# +
# Data: cell-level Xenium outputs of GSM9945417 (no transcripts or images needed), downloaded below if missing:
#   https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9945nnn/GSM9945417/suppl/GSM9945417_p3_cell_feature_matrix.h5
#   https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9945nnn/GSM9945417/suppl/GSM9945417_p3_cells.parquet.gz
XENIUM_DIR = Path('~/data/xenium_GSE343063_sclc').expanduser()
PREFIX = 'GSM9945417_p3'
GEO_URL = 'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9945nnn/GSM9945417/suppl'

# hand labels of the Leiden clusters of this section (resolution 1), with the marker evidence
CLUSTER_LABELS = {
    '0': 'T',               # CD8A, CD3E, GZMA
    '1': 'alveolar_mixed',  # AGER, EMP2, CLDN18 (AT1) + TBX2 (aerocyte) + TCF21, INMT (alveolar fibroblast)
    '2': 'B',               # MS4A1, CD19, CD22
    '3': 'AT2',             # LPCAT1, NKX2-1, ABCA3, LAMP3, HOPX
    '4': 'tumour',          # STMN2, UCHL1, FOXG1, SOX2, ASCL1 (SCLC, low counts)
    '5': 'tumour',          # STMN1, TUBB2B, UCHL1, ASCL1, EPCAM (SCLC)
    '6': 'tumour',          # CXCL9, STMN1, UCHL1, FOXG1 (SCLC, IFN-exposed)
    '7': 'plasma',          # MZB1, XBP1
    '8': 'myeloid',         # CD68, CD14, LIPA
    '9': 'fibroblast',      # POSTN, COL5A1, CTHRC1
    '10': 'myeloid',        # CXCL9, MMP12, CD68
    '11': 'EC',             # PECAM1, PLVAP, EGFL7, CLDN5, ACE
}
EC_GENES = ['PECAM1', 'CDH5', 'CLDN5', 'ERG', 'EGFL7', 'TIE1', 'MMRN2', 'KDR', 'VWF']
LEC_GENES = ['PROX1', 'RELN', 'FLT4', 'CCL21', 'LYVE1', 'TFF3', 'MMRN1']
GRID, SIGMA, MIN_TUMOR_FRAC, CLOSING_R, MIN_AREA = 25.0, 50.0, 0.25, 100.0, 0.05   # tumor mask (um, um, -, um, mm2)
DIST_BINS = [-np.inf, -500, -250, 0, 250, 500, 1000, 2000, np.inf]
DIST_LABELS = ['≤ −500', '−500 to −250', '−250 to 0', '0 to 250', '250 to 500', '500 to 1000', '1000 to 2000', '> 2000']
sc.settings.n_jobs = 8
# -

# # Data

# +
XENIUM_DIR.mkdir(parents=True, exist_ok=True)
for suffix in ['cell_feature_matrix.h5', 'cells.parquet.gz']:
    fn = XENIUM_DIR / f'{PREFIX}_{suffix}'
    if not fn.exists():
        urllib.request.urlretrieve(f'{GEO_URL}/{PREFIX}_{suffix}', fn)

adata = sc.read_10x_h5(XENIUM_DIR / f'{PREFIX}_cell_feature_matrix.h5')   # gene expression features only
adata.var_names_make_unique()
adata.obs_names = adata.obs_names.astype(str)
cells = pd.read_parquet(io.BytesIO(gzip.open(XENIUM_DIR / f'{PREFIX}_cells.parquet.gz').read()))
cells = cells.set_index(cells['cell_id'].astype(str)).reindex(adata.obs_names)
for c in ['x_centroid', 'y_centroid', 'cell_area']:
    adata.obs[c] = cells[c].values
adata
# -

# # Top-20 DR 20+ genes on the panel

TOP20 = pd.read_csv(hlca_dir / 'dr20_top20_genes.csv')['gene'].tolist()
GENES15 = [g for g in TOP20 if g in adata.var_names]
print(len(GENES15), 'of 20 on the panel:', GENES15, '| missing:', [g for g in TOP20 if g not in adata.var_names])

# # QC and clustering

n_counts = np.asarray(adata.X.sum(1)).ravel()
n_genes = np.asarray((adata.X > 0).sum(1)).ravel()
adata = adata[(n_counts >= 20) & (n_genes >= 10) & (adata.obs.cell_area <= 400).values].copy()
adata.layers['counts'] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=None)
sc.pp.log1p(adata)
sc.pp.pca(adata, n_comps=50, svd_solver='arpack', random_state=0)
sc.pp.neighbors(adata, n_neighbors=15, random_state=0)
sc.tl.leiden(adata, resolution=1.0, random_state=0, flavor='igraph', n_iterations=2, directed=False)
adata.obs['label'] = adata.obs['leiden'].astype(str).map(CLUSTER_LABELS)
assert adata.obs['label'].notna().all()
print(adata.n_obs, 'cells after QC')
adata.obs.groupby('leiden', observed=True).label.agg(['first', 'size'])

# # Tumor mask and signed distance to the tumor edge
#
# On a 25-um grid, tumor-cell and all-cell counts are Gaussian-smoothed (sigma 50 um). Tumor mask: local tumor fraction >= 0.25 where the
# smoothed cell density is above 10% of its tissue median; binary closing with a disk of radius 100 um, removal of components < 0.05 mm2
# and filling of enclosed holes < 0.1 mm2. Signed distance (um): negative inside the mask, positive outside.

# +
def disk(r):
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return xx * xx + yy * yy <= r * r


o = adata.obs
ix = ((o.x_centroid - o.x_centroid.min()) // GRID).astype(int).values + 10
iy = ((o.y_centroid - o.y_centroid.min()) // GRID).astype(int).values + 10
shape = (iy.max() + 11, ix.max() + 11)
A, T = np.zeros(shape), np.zeros(shape)
np.add.at(A, (iy, ix), 1)
np.add.at(T, (iy, ix), (o.label == 'tumour').values.astype(float))
As, Ts = ndi.gaussian_filter(A, SIGMA / GRID), ndi.gaussian_filter(T, SIGMA / GRID)
tissue = As >= 0.1 * np.median(As[A > 0])
M = tissue & (np.where(tissue, Ts / np.maximum(As, 1e-9), 0) >= MIN_TUMOR_FRAC)
M = ndi.binary_closing(M, structure=disk(int(round(CLOSING_R / GRID))), iterations=1, border_value=0)
lbl, nlab = ndi.label(M)
sizes = ndi.sum(M, lbl, index=np.arange(1, nlab + 1)) * (GRID / 1000) ** 2
M = np.isin(lbl, 1 + np.where(sizes >= MIN_AREA)[0])
holes = ndi.binary_fill_holes(M) & ~M
hl, nh = ndi.label(holes)
hole_sizes = ndi.sum(holes, hl, index=np.arange(1, nh + 1)) * (GRID / 1000) ** 2
M = M | np.isin(hl, 1 + np.where(hole_sizes < 0.1)[0])
o['d_um'] = np.where(M, -ndi.distance_transform_edt(M) * GRID, ndi.distance_transform_edt(~M) * GRID)[iy, ix]
print(f'tumor mask {M.sum() * (GRID / 1000) ** 2:.2f} mm2 of {tissue.sum() * (GRID / 1000) ** 2:.2f} mm2 tissue')
# -

# # Vascular endothelial cells and DR 20+ gene score

# +
Xc = adata.layers['counts'].tocsr().astype(np.float32)
vi = {g: i for i, g in enumerate(adata.var_names)}
gsum = lambda genes: np.asarray(Xc[:, [vi[g] for g in genes if g in vi]].sum(1)).ravel()  # noqa: E731
sel = (o.label == 'EC').values & (gsum(EC_GENES) >= 2) & (gsum(LEC_GENES) < 2)
print('EC cluster cells', int((o.label == 'EC').sum()), '-> vascular EC', int(sel.sum()))

Xe = Xc[sel].astype(np.float64)
tot = np.asarray(Xe.sum(1)).ravel()
Xn = sparse.diags(np.median(tot) / tot) @ Xe
Xn.data = np.log1p(Xn.data)
ec = ad.AnnData(X=Xn.astype(np.float32).tocsr(), obs=o.loc[sel, ['x_centroid', 'y_centroid', 'd_um']].copy(),
                var=pd.DataFrame(index=adata.var_names.astype(str)))
sc.tl.score_genes(ec, GENES15, ctrl_size=50, n_bins=25, random_state=0, score_name='score')
ec.obs['d_bin'] = pd.cut(ec.obs.d_um, DIST_BINS, labels=DIST_LABELS)
grad = ec.obs.groupby('d_bin', observed=False).score.agg(n_ec='size', mean='mean', se=lambda v: v.std(ddof=1) / np.sqrt(len(v)))
grad.to_csv(output_dir / 'ec_score_by_distance.csv')
grad.round(3)
# -

# # Figure

# +
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
COL = {'healthy': '#2a78d6', 'tumor-adjacent': '#eb6834', 'tumor': '#6b3fa0', 'other disease': '#1baf7a'}
GLAB = {'healthy': 'healthy', 'tumor-adjacent': 'tumor-adjacent', 'tumor': 'tumor', 'other disease': 'other lung disease'}
S15 = pd.read_csv(hlca_dir / 'gene_score15_samples.csv')
g = grad[grad.n_ec >= 30]
fig = plt.figure(figsize=(10.4, 3.3))
gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.0, 1.0], wspace=0.55)

# d: HLCA, sample means of the 15-gene score against DR 20+
axa = fig.add_subplot(gs[0, 0])
for grp, c in COL.items():
    s = S15[S15.group == grp]
    axa.scatter(s.dr20_mean, s.score15_mean, s=5, color=c, edgecolor='none', alpha=0.85, label=GLAB[grp])
axa.set_xlabel('DR 20+ (DRVI latent), sample mean')
axa.set_ylabel('15-gene score, sample mean')
axa.set_title(f'blood-vessel EC of {len(S15)} samples\nSpearman {stats.spearmanr(S15.score15_mean, S15.dr20_mean).statistic:.2f}',
              fontsize=6.8)
axa.legend(frameon=False, fontsize=5.8, loc='upper left', handletextpad=0.2, borderaxespad=0.1)

# e: map of the EC score with the tumor edge (solid) and 1 mm from it (dashed)
axb = fig.add_subplot(gs[0, 1])
cx = ((o.x_centroid - o.x_centroid.min()) // 50.0).astype(int).values
cy = ((o.y_centroid - o.y_centroid.min()) // 50.0).astype(int).values
Ssum, N = np.zeros((cy.max() + 1, cx.max() + 1)), np.zeros((cy.max() + 1, cx.max() + 1))
np.add.at(Ssum, (cy, cx), o.d_um.values)
np.add.at(N, (cy, cx), 1)
Dgrid = np.ma.masked_where(N == 0, Ssum / np.maximum(N, 1))
gx = o.x_centroid.min() + (np.arange(Dgrid.shape[1]) + 0.5) * 50.0
gy = o.y_centroid.min() + (np.arange(Dgrid.shape[0]) + 0.5) * 50.0
axb.scatter(o.x_centroid / 1000, o.y_centroid / 1000, s=0.02, c='#e6e6e6', rasterized=True, lw=0)
v = ec.obs.score.values
lo, hi = np.percentile(v, [2, 98])
order = np.argsort(v)
p = axb.scatter(ec.obs.x_centroid.values[order] / 1000, ec.obs.y_centroid.values[order] / 1000, s=0.8, c=np.clip(v[order], lo, hi),
                cmap='viridis', lw=0, rasterized=True)
axb.contour(gx / 1000, gy / 1000, Dgrid, levels=[0, 1000], colors=['k', '#777777'], linewidths=[0.9, 0.7], linestyles=['solid', 'dashed'])
fig.colorbar(p, ax=axb, fraction=0.05, pad=0.03).set_label('DR 20+ gene score (15 genes)', labelpad=2)
axb.set_aspect('equal'); axb.invert_yaxis()
axb.set_xlabel('x (mm)'); axb.set_ylabel('y (mm)')

# f: EC score by signed distance to the tumor edge
axc = fig.add_subplot(gs[0, 2])
xx = [DIST_LABELS.index(b) for b in g.index]
axc.errorbar(xx, g['mean'], yerr=1.96 * g['se'], color='#0b4f4a', marker='s', ms=3.5, lw=1.4, capsize=1.5)
for x_, n_ in zip(xx, g['n_ec']):
    axc.text(x_, -0.03, f'{int(n_)}', ha='center', fontsize=5.3, color='#666666')
axc.axvline(2.5, color='k', lw=0.7)
axc.text(1.0, 0.235, 'tumor', ha='center', fontsize=6.5)
axc.text(5.0, 0.235, 'non-tumor lung', ha='center', fontsize=6.5)
axc.set_ylim(-0.045, 0.25)
axc.set_xticks(range(len(DIST_LABELS)), DIST_LABELS, rotation=45, ha='right', fontsize=6)
axc.set_xlim(-0.5, max(xx) + 0.5)
axc.set_xlabel('signed distance to tumor edge (µm)')
axc.set_ylabel('DR 20+ gene score in\nendothelial cells (mean ± 95% CI)')

for ax, letter in zip([axa, axb, axc], 'abc'):
    ax.text(-0.25, 1.02, letter, transform=ax.transAxes, fontweight='bold', fontsize=9)
fig.canvas.draw()
pa_, pb_, pc_ = axa.get_position(), axb.get_position(), axc.get_position()
fig.text((pa_.x0 + pa_.x1) / 2, pa_.y1 + 0.12, 'HLCA (single-cell RNA-seq)', ha='center', fontsize=8, fontweight='bold')
fig.text((pb_.x0 + pc_.x1) / 2, pa_.y1 + 0.12, 'Xenium Prime 5K section of a resected small-cell lung cancer', ha='center', fontsize=8,
         fontweight='bold')
for ext in ['pdf', 'png']:
    fig.savefig(output_dir / f'dr20_score_xenium.{ext}', dpi=250, bbox_inches='tight')
plt.show()
