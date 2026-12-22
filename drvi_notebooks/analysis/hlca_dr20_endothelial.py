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

# # DR 20+ in blood-vessel endothelial cells of the full HLCA
#
# DR 20+ of the HLCA DRVI model (latent index 55, positive direction; title "DR 20" in `latent_v2_5.h5ad`) is an endothelial
# activation program. This notebook contains the following HLCA analyses of DR 20+:
# - Share of blood-vessel endothelial cells (BV-EC) with DR 20+ >= 1, per dataset and per sample, for the HLCA
#   core and extension.
# - Cell-level nested OLS (type I) ANOVA of DR 20+ within BV-EC.
# - Program coherence: count-model split-half test of the top-20 DR 20+ genes within each sample.
# - One example sample per condition category.
# - Score of the 15 top-20 genes on the Xenium Prime 5K panel versus DR 20+ (figure in `dr20_xenium_sclc.py`).
#
# DR 20+ of HLCA core cells is the paper latent. HLCA extension cells were not used for training; for them the trained DRVI encoder is
# applied unchanged (frozen reference encoder of scArches query mapping, no training step; the encoder does not use covariates).
#
# Inputs: `~/data/HLCA/hlca_all_cellxgene.h5ad` (full HLCA, core and extension, CELLxGENE), `~/data/HLCA/hlca_all_limited_to_hvg.h5ad`
# and `~/data/HLCA/hlca_core_hvg.h5ad` (both from `drvi_notebooks/data/hlca/data_preparation.py`), and the HLCA DRVI run
# (`latent_v2_5.h5ad` from `hlca_analysis.py`, `traverse_adata.h5ad` with the traversal-based gene scores).

# # Imports

# +
import os
from pathlib import Path

import anndata as ad
import drvi
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from anndata.io import read_elem
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from statsmodels.stats.multitest import multipletests

from drvi_notebooks.utils.run_info import get_run_info_for_dataset
# -

import warnings
warnings.filterwarnings('ignore')

# # Config

cwd = os.getcwd()
proj_dir = Path(cwd).parent.parent
output_dir = proj_dir / 'plots' / 'hlca_dr20_endothelial'
output_dir.mkdir(parents=True, exist_ok=True)
output_dir

# +
drvi_dir = Path(get_run_info_for_dataset('hlca').run_dirs['DRVI'])
HLCA_ALL = Path('~/data/HLCA/hlca_all_cellxgene.h5ad').expanduser()
HLCA_ALL_HVG = Path('~/data/HLCA/hlca_all_limited_to_hvg.h5ad').expanduser()
HLCA_CORE_HVG = Path('~/data/HLCA/hlca_core_hvg.h5ad').expanduser()

DIM = 55          # latent index of DR 20 (positive direction = DR 20+)
THR = 1.0         # active cell: DR 20+ >= 1 (the paper's activity convention)
MIN_EC = 50       # samples with at least 50 BV-EC
# the 15 top-20 DR 20+ genes that are on the Xenium Prime 5K panel (checked in dr20_xenium_sclc.py)
XENIUM15 = ['CX3CL1', 'SERPINE1', 'COL4A1', 'GPR4', 'FSTL3', 'STC2', 'PLAT', 'CCN1', 'ESM1', 'MCAM', 'ADAMTS4', 'COL4A2', 'ICAM1',
            'EMP1', 'LRRC32']
# positive control for the coherence test: interferon-stimulated genes
ISG = ['ISG15', 'IFI6', 'IFIT1', 'IFIT2', 'IFIT3', 'MX1', 'MX2', 'OAS1', 'OAS2', 'OAS3', 'IFI44', 'IFI44L', 'RSAD2', 'XAF1', 'STAT1',
       'IRF7', 'HERC5', 'CMPK2', 'EPSTI1', 'PLSCR1']
# Thienpont_2018 (Lambrechts et al. 2018) samples taken from non-malignant lung > 5 cm from the tumor; all other samples of the study are
# tumor core, middle or edge. Source: ArrayExpress sample sheets E-MTAB-6149 (assay name = HLCA sample) and E-MTAB-6653 (patients 6-8,
# matched through cell barcodes of the Single Cell Expression Atlas cell metadata).
THIENPONT_NORMAL_ADJACENT = {'BT1247', 'BT1293', 'BT1294', 'BT1301', 'BT1378', 'scrBT1428', 'scrBT1429'}
COL = {'healthy': '#2a78d6', 'tumor-adjacent': '#eb6834', 'tumor': '#6b3fa0', 'other disease': '#1baf7a'}
INK, MUTED, GRAY = '#222222', '#666666', '#c4c4c4'
# -

# # Helpers

# +
def read_csr_rows(fn, key, rows):
    """Rows (any order) of a CSR matrix stored under `key` of an h5ad file, read in contiguous runs."""
    order = np.argsort(rows)
    rs = rows[order]
    with h5py.File(fn, 'r') as f:
        g = f[key]
        indptr = g['indptr'][:]
        n_cols = int(g.attrs['shape'][1])
        data, ind, ptr, off = [], [], [np.zeros(1, dtype=np.int64)], 0
        for run in np.split(rs, np.where(np.diff(rs) != 1)[0] + 1):
            a, b = indptr[run[0]], indptr[run[-1] + 1]
            data.append(g['data'][a:b])
            ind.append(g['indices'][a:b])
            ptr.append(indptr[run[0] + 1:run[-1] + 2] - a + off)
            off += b - a
    X = sp.csr_matrix((np.concatenate(data).astype(np.float32), np.concatenate(ind), np.concatenate(ptr)), shape=(len(rs), n_cols))
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return X[inv]


def obs_index(f):
    return pd.Index(np.asarray(read_elem(f['obs'][f['obs'].attrs['_index']])).astype(str))


def counts_adata(fn, rows):
    """HVG counts of the given rows as an AnnData ready for the DRVI model (gene symbols, 'counts' layer, sample as category)."""
    with h5py.File(fn, 'r') as f:
        var = read_elem(f['var'])
        obs = pd.DataFrame({k: np.asarray(read_elem(f['obs'][k])).astype(str)[rows] for k in ['sample', 'dataset']},
                           index=obs_index(f)[rows])
    a = ad.AnnData(X=read_csr_rows(fn, 'layers/counts', rows), obs=obs, var=var)
    a.layers['counts'] = a.X.copy()
    a.obs['sample'] = a.obs['sample'].astype('category')
    a.var_names = a.var['feature_name'].astype(str).values
    return a
# -

# # DR 20+ gene program (top-20 genes)
#
# Genes ranked by the traversal-based combined score of DR 20+ (`calculate_differential_vars` of `drvi.utils.tl`).

with h5py.File(drvi_dir / 'traverse_adata.h5ad', 'r') as f:
    gene_score = read_elem(f['varm']['combined_score_traverse_effect_pos'])[str(DIM)]
    gene_score.index = np.asarray(read_elem(f['var'][f['var'].attrs['_index']])).astype(str)
TOP20 = gene_score.sort_values(ascending=False).index[:20].tolist()
pd.Series(TOP20, name='gene').to_csv(output_dir / 'dr20_top20_genes.csv', index=False)
print(TOP20)

# # Blood-vessel endothelial cells of the full HLCA

# +
OBS_COLS = ['study', 'dataset', 'core_or_extension', 'donor_id', 'sample', 'lung_condition', 'assay', 'suspension_type',
            'ann_level_2', 'ann_finest_level']
with h5py.File(HLCA_ALL, 'r') as f:
    obs = pd.DataFrame({k: np.asarray(read_elem(f['obs'][k])).astype(str) for k in OBS_COLS}, index=obs_index(f))
    raw_var = read_elem(f['raw']['var'])
with h5py.File(HLCA_ALL_HVG, 'r') as f:
    assert (obs_index(f) == obs.index).all()   # same cells in the same order

# BV-EC: HLCA level-2 annotation "Blood vessels" (extension cells: label transferred by the HLCA study)
bv_rows = np.where(obs['ann_level_2'] == 'Blood vessels')[0]
bv = obs.iloc[bv_rows].copy()
bv['row'] = bv_rows
print(len(bv), 'BV-EC;', bv.core_or_extension.value_counts().to_dict())
# -

# # DR 20+: paper latent (core) and trained encoder applied unchanged (extension)

# +
with h5py.File(drvi_dir / 'latent_v2_5.h5ad', 'r') as f:
    assert read_elem(f['var']).iloc[DIM]['title'] == 'DR 20'
    paper = pd.Series(f['X'][:, DIM].astype(np.float32), index=obs_index(f))

# load the trained model with a small reference subset of the core, then map the BV-EC as a query with the encoder frozen
torch.manual_seed(0)
with h5py.File(HLCA_CORE_HVG, 'r') as f:
    n_core = len(obs_index(f))
ref = counts_adata(HLCA_CORE_HVG, np.sort(np.random.default_rng(0).choice(n_core, 500, replace=False)))
model = drvi.model.DRVI.load(str(drvi_dir / 'model.pt'), ref, prefix='v_0_1_0_')
q = counts_adata(HLCA_ALL_HVG, bv_rows)
drvi.model.DRVI.prepare_query_anndata(q, model)          # model genes missing from the query are zero-padded
query_model = drvi.model.DRVI.load_query_data(q, model)
query_model.is_trained_ = True                           # no training step: the latent is the frozen reference encoder output
bv['dr20_proj'] = query_model.get_latent_representation(q)[:, DIM]

core = (bv.core_or_extension == 'core').values
bv['dr20'] = np.where(core, paper.reindex(bv.index).values, bv['dr20_proj'].values)
assert bv['dr20'].notna().all()
print(f'core BV-EC (n = {core.sum()}): Pearson r of paper latent and frozen-encoder projection = '
      f'{np.corrcoef(bv.dr20[core], bv.dr20_proj[core])[0, 1]:.4f}')
# -

# # Condition of each sample

# +
def condition(r):
    if r.study == 'Thienpont_2018':
        return 'tumor-adjacent' if r.name in THIENPONT_NORMAL_ADJACENT else 'tumor'   # r.name: sample
    if r.lung_condition == 'Healthy (tumor adjacent)':
        return 'tumor-adjacent'
    if r.lung_condition == 'Healthy':
        return 'healthy'
    if r.dataset == 'Peer_Massague_2020' and r.lung_condition == 'Lung adenocarcinoma':
        return 'tumor'
    return 'other disease'


assert (bv.groupby('sample').lung_condition.nunique() == 1).all()
smp = bv.groupby('sample')[['study', 'dataset', 'lung_condition']].first()
bv['group'] = bv['sample'].map(smp.apply(condition, axis=1))
bv['active'] = bv.dr20 >= THR
bv['key'] = bv.dataset + '|' + bv.group + '|' + bv['sample']
bv['eligible'] = bv.key.map(bv.key.value_counts()) >= MIN_EC
bv.groupby(['core_or_extension', 'group']).size()
# -

# # Raw counts of all BV-EC (all genes)

X_all = read_csr_rows(HLCA_ALL, 'raw/X', bv_rows)
genes = pd.Index(raw_var['feature_name'].astype(str).values)
X_all

# # Sample-level share of active BV-EC

# +
UNIT = ['core_or_extension', 'dataset', 'group']
S = (bv.groupby(UNIT + ['sample']).agg(n_bvec=('dr20', 'size'), frac_active=('active', 'mean'), dr20_mean=('dr20', 'mean'))
     .reset_index())
S = S[S.n_bvec >= MIN_EC].reset_index(drop=True)
D = bv.groupby(UNIT).agg(n_bvec=('dr20', 'size'), frac_active=('active', 'mean'),
                         assay=('assay', lambda x: '; '.join(sorted(x.unique()))),
                         suspension=('suspension_type', lambda x: '; '.join(sorted(x.unique()))),
                         conditions=('lung_condition', lambda x: '; '.join(sorted(x.unique())))).reset_index()
D = D.merge(S.groupby(UNIT).size().rename('n_samples').reset_index(), on=UNIT)   # dataset x condition units with >= 1 sample
S.to_csv(output_dir / 'samples_frac_active.csv', index=False)
D.to_csv(output_dir / 'datasets_frac_active.csv', index=False)

print(f'{len(S)} samples with >= {MIN_EC} BV-EC ({S.n_bvec.sum():,} cells):', S.core_or_extension.value_counts().to_dict())
print('median share of active BV-EC per sample:', S.groupby('group').frac_active.median().round(3).to_dict())
dc = D[D.core_or_extension == 'core'].sort_values('frac_active', ascending=False).reset_index(drop=True)
print(f"Krasnow_2020 ranks {dc.index[dc.dataset == 'Krasnow_2020'][0] + 1} of {len(dc)} core datasets (share of active BV-EC)")
dc[['dataset', 'n_bvec', 'n_samples', 'frac_active']].round(3)

# +
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'font.family': 'DejaVu Sans'})
BINS = np.arange(-1.6, 6.01, 0.1)
SHORT = {'Systemic sclerosis-associated ILD': 'SSc-ILD', 'Sarcoidosis': 'sarcoidosis', 'Myositis-associated ILD': 'myositis-ILD',
         'End-stage lung fibrosis, unknown etiology': 'end-stage fibrosis', 'Chronic rhinitis': 'chronic rhinitis (nasal)',
         'Lymphangioleiomyomatosis': 'LAM'}
KRASNOW_LABELS = {'distal 1a': 'D1d', 'distal 2': 'D2d', 'medial 2': 'D2m', 'distal 3': 'D3d', 'proximal 3': 'D3p'}  # donor + region


def hist_row(ax, v, col, frac, show_x=False):
    h, e = np.histogram(np.clip(v, BINS[0] + 1e-6, BINS[-1] - 1e-6), bins=BINS)
    ax.bar(0.5 * (e[1:] + e[:-1]), h / h.max(), width=0.1, color=np.where(e[:-1] >= THR - 1e-9, col, GRAY), lw=0, align='center')
    ax.axvline(THR, color=INK, lw=0.6, ls=(0, (2, 1.5)))
    ax.text(0.99, 0.55, f'{100 * frac:.0f}%', transform=ax.transAxes, ha='right', va='center', fontsize=6.5, color=INK,
            fontweight='bold' if col == COL['tumor-adjacent'] else 'normal')
    ax.set_ylim(0, 1.08); ax.set_xlim(BINS[0], BINS[-1]); ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    if show_x:
        ax.set_xticks([-1, 0, 1, 2, 3, 4, 5])
    else:
        ax.set_xticks([]); ax.spines['bottom'].set_color('#aaaaaa')


def dots_row(ax, fr, col, pooled, show_x=False, labels=None):
    rng = np.random.default_rng(len(fr))
    y = rng.uniform(0.2, 0.8, len(fr)) if labels is None else np.full(len(fr), 0.5)
    ax.scatter(fr, y, s=7, c=col, edgecolor=INK, lw=0.3, zorder=3, clip_on=False)
    ax.plot([pooled, pooled], [0.05, 0.95], color=INK, lw=1.0, zorder=2)
    if labels is not None:   # alternate labels above and below the dots (in x order)
        for k, j in enumerate(np.argsort(fr)):
            above = k % 2 == 0
            ax.text(fr[j], y[j] + (0.14 if above else -0.14), labels[j], ha='center', va='bottom' if above else 'top', fontsize=5.0, color=INK)
    ax.set_xlim(-0.02, 1.0); ax.set_ylim(0, 1); ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.axvspan(-0.02, 1.0, color='#f3f3f3', lw=0, zorder=0)
    if show_x:
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '25', '50', '75', '100'])
    else:
        ax.set_xticks([]); ax.spines['bottom'].set_color('#aaaaaa')


def unit_label(r):
    if r.core_or_extension == 'core':
        return r.dataset + r' $\mathbf{(core)}$'
    if r.dataset.startswith('Thienpont'):
        return f'{r.dataset}, ' + ('non-tumor lung' if r.group == 'tumor-adjacent' else 'tumor')
    if r.dataset == 'Peer_Massague_2020':
        return f'{r.dataset}, ' + ('adjacent' if r.group == 'tumor-adjacent' else 'tumor')
    if r.group == 'other disease':
        parts = [SHORT.get(p.strip(), p.strip()) for p in r.conditions.split(';')]
        return f'{r.dataset}, ' + ('/'.join(parts) if len(parts) <= 3 else f'{len(parts)} ILD types')
    if r.dataset in ('Kaminski_2020', 'Sheppard_2020'):
        return f'{r.dataset}, controls'
    return r.dataset


def tech_mark(r):
    return ' *' if 'nucleus' in r.suspension else (' †' if 'Drop-seq' in r.assay or 'Seq-Well' in r.assay else '')


blocks = {0: [('tumor-adjacent', 'core'), ('tumor-adjacent', 'extension'), ('tumor', 'extension'), ('other disease', 'extension')],
          1: [('healthy', 'core'), ('healthy', 'extension')]}
HLAB = {'tumor-adjacent': 'Tumor-adjacent', 'tumor': 'Tumor', 'healthy': 'Healthy', 'other disease': 'Other lung disease'}
fig = plt.figure(figsize=(6.6, 7.2))
outer = fig.add_gridspec(1, 2, wspace=1.0, left=0.215, right=0.975, top=0.955, bottom=0.09)
fig.text(0.01, 0.985, 'a   DR 20+ in blood-vessel EC of the HLCA core and extension datasets (extension: trained DRVI encoder applied unchanged)',
         fontsize=7.5, ha='left', va='top')
for b, groups in blocks.items():
    items = []
    for g, ce in groups:
        items.append(('header', (g, ce)))
        sub = D[(D.group == g) & (D.core_or_extension == ce)].sort_values('frac_active', ascending=False)
        items += [('row', r) for _, r in sub.iterrows()]
    hr = [0.75 if t == 'header' else 1 for t, _ in items]
    if b == 1:
        hr = hr + [1.6] + [1] * 7
    inner = outer[0, b].subgridspec(len(hr), 2, width_ratios=[1.45, 1.0], height_ratios=hr, hspace=0.12, wspace=0.08)
    last_row = max(i for i, (t, _) in enumerate(items) if t == 'row')
    for i, (t, r) in enumerate(items):
        if t == 'header':
            ax = fig.add_subplot(inner[i, :]); ax.axis('off')
            ax.text(-0.62, 0.0, f'{HLAB[r[0]]}, HLCA {r[1]}', transform=ax.transAxes, ha='left', va='bottom', fontsize=6.8,
                    fontweight='bold', color=COL[r[0]])
            continue
        col = COL[r.group]
        in_unit = (bv.dataset == r.dataset) & (bv.group == r.group) & (bv.core_or_extension == r.core_or_extension)
        ax = fig.add_subplot(inner[i, 0])
        hist_row(ax, bv.loc[in_unit, 'dr20'].values, col, r.frac_active, show_x=(i == last_row))
        ax.text(-0.03, 0.55, unit_label(r) + tech_mark(r), transform=ax.transAxes, ha='right', va='center', fontsize=6.0, color=INK)
        ax.text(-0.03, 0.02, f"{int(r.n_samples)} sample{'s' if r.n_samples > 1 else ''}, {int(r.n_bvec):,} cells", transform=ax.transAxes,
                ha='right', va='center', fontsize=5.4, color=MUTED)
        if i == last_row:
            ax.set_xlabel('DR 20+', labelpad=1)
        ax2 = fig.add_subplot(inner[i, 1])
        ss = S[(S.dataset == r.dataset) & (S.group == r.group) & (S.core_or_extension == r.core_or_extension)]
        labs = [KRASNOW_LABELS[s] for s in ss['sample']] if r.dataset == 'Krasnow_2020' else None
        dots_row(ax2, ss.frac_active.values, col, r.frac_active, show_x=(i == last_row), labels=labs)
        if i == last_row:
            ax2.set_xlabel('% active EC', labelpad=1)
    if b == 1:   # b: per-sample share of active EC by condition over the whole HLCA
        axc = fig.add_subplot(inner[len(items) + 1:, :])
        axc.set_title('b   all HLCA samples by condition', loc='left', fontsize=7.5, x=-0.95, pad=6)
        order = [('healthy', 'core'), ('healthy', 'extension'), ('tumor-adjacent', 'core'), ('tumor-adjacent', 'extension'),
                 ('tumor', 'extension'), ('other disease', 'extension')]
        ylab = []
        for k, (g, ce) in enumerate(order):
            ss = S[(S.group == g) & (S.core_or_extension == ce)]
            yy = k + np.random.default_rng(k).uniform(-0.25, 0.25, len(ss))
            axc.scatter(ss.frac_active, yy, s=5, c=COL[g], edgecolor=INK if ce == 'core' else 'none', lw=0.3, alpha=0.85, zorder=3)
            med = ss.frac_active.median()
            axc.plot([med, med], [k - 0.38, k + 0.38], color=INK, lw=1.2, zorder=4)
            nd = ss.dataset.nunique()
            ylab.append(f'{g}, {ce}\n' + (f'(Krasnow_2020, {len(ss)} samples)' if nd == 1 else f'({len(ss)} samples, {nd} datasets)'))
        axc.set_yticks(range(len(order)), ylab, fontsize=6.0)
        axc.set_ylim(len(order) - 0.5, -0.5); axc.set_xlim(-0.02, 1.0)
        axc.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '25', '50', '75', '100'])
        axc.set_xlabel('% active EC per sample (bar: median)')
fig.legend(handles=[Line2D([], [], marker='$*$', ls='', color=INK, ms=5, label='single-nucleus RNA-seq'),
                    Line2D([], [], marker='$†$', ls='', color=INK, ms=5, label='Drop-seq or Seq-Well')],
           loc='upper left', bbox_to_anchor=(0.01, 0.035), ncol=1, frameon=False, fontsize=6, handletextpad=0.4, labelspacing=0.5)
for ext in ['pdf', 'png']:
    fig.savefig(output_dir / f'dr20_bvec_by_dataset.{ext}', dpi=200, bbox_inches='tight')
plt.show()
# -

# # Cells of samples with at least 50 BV-EC: expression and cell quality

elig = np.where(bv.eligible.values)[0]
cells = bv.iloc[elig].reset_index(drop=True)
X = X_all[elig]
lib = np.asarray(X.sum(1)).ravel().astype(float)
cells['log_lib'] = np.log1p(lib)
cells['log_ngenes'] = np.log1p(np.asarray((X > 0).sum(1)).ravel())
cells['mito'] = np.asarray(X[:, np.where(genes.str.startswith('MT-'))[0]].sum(1)).ravel() / np.maximum(lib, 1)
L = X.multiply(1e4 / np.maximum(lib, 1)[:, None]).tocsr()   # normalized to 10,000 counts per cell, log1p
L.data = np.log1p(L.data)
print(len(cells), 'cells of', cells.key.nunique(), 'samples:', cells.groupby('core_or_extension').key.nunique().to_dict())

# # Within-sample ANOVA of DR 20+
#
# Nested OLS models add one group of explanatory factors at a time (type I shares, in the order below). The unique share of a group is
# the variance it explains in the full model beyond all other groups.

# +
def dummies(col):
    return pd.get_dummies(cells[col], drop_first=True, dtype=np.float64).values


qc = cells[['log_lib', 'log_ngenes', 'mito']].values.astype(np.float64)
cells['technology'] = cells.assay + ' | ' + cells.suspension_type
BLOCKS = {'Cell quality (library size, detected genes, mitochondrial fraction)': (qc - qc.mean(0)) / qc.std(0),
          'Technology (assay, cells or nuclei)': dummies('technology'),
          'Dataset (study batch)': dummies('dataset'),
          'Lung condition': dummies('group'),
          'Sample (within dataset and condition)': dummies('key'),
          'Endothelial subtype': dummies('ann_finest_level')}
y = cells.dr20.values.astype(float)
n = len(y)


def rss_of(mats):
    M = np.column_stack([np.ones(n)] + mats)
    _, R = np.linalg.qr(M)
    keep = np.abs(np.diag(R)) > 1e-8 * np.abs(np.diag(R)).max()   # drop collinear columns
    Q, _ = np.linalg.qr(M[:, keep])
    e = y - Q @ (Q.T @ y)
    return float(e @ e), int(keep.sum())


tss = float(((y - y.mean()) ** 2).sum())
rows, mats, prev_rss, prev_rank = [], [], tss, 1
for b in BLOCKS:
    mats.append(BLOCKS[b])
    rss, rank = rss_of(mats)
    df1 = rank - prev_rank
    rows.append(dict(block=b, df=df1, share=(prev_rss - rss) / tss, F=((prev_rss - rss) / df1) / (rss / (n - rank)),
                     p_value=stats.f.sf(((prev_rss - rss) / df1) / (rss / (n - rank)), df1, n - rank)))
    prev_rss, prev_rank = rss, rank
full_rss, full_rank = prev_rss, prev_rank
for r in rows:
    rss, _ = rss_of([BLOCKS[k] for k in BLOCKS if k != r['block']])
    r['unique_share'] = (rss - full_rss) / tss
rows.append(dict(block='Residual (within sample)', df=n - full_rank, share=full_rss / tss))
anova = pd.DataFrame(rows)
anova.to_csv(output_dir / 'dr20_anova.csv', index=False, float_format='%.4g')
anova.assign(share=lambda d: (100 * d.share).round(1), unique_share=lambda d: (100 * d.unique_share).round(1), F=lambda d: d.F.round(0))
# -

# # Program coherence: count-model split-half test
#
# Per sample, the null model gives every gene one expression rate for all BV-EC of the sample: negative binomial counts with mean
# mu = library size x gene rate and theta = 100. Analytic Pearson residuals under this null are uncorrelated between genes, whatever the
# depth or sparsity. Statistic: the 20 top DR 20+ genes are split 50 times at random into two halves of 10; each cell gets the mean
# residual of each half; the Pearson correlation of the two half-scores across the sample's cells is averaged over the splits.
# Null: 1,000 random 20-gene sets drawn from the same 25 mean-expression bins as the program genes (genes detected in at least 1% of
# the cells; one split each); permutation p = (1 + #null >= observed) / (1 + 1,000), BH over samples. Positive control: 20
# interferon-stimulated genes. The program genes were selected on the HLCA core, so the extension samples are the held-out test.
# Doublet check: the same test after removing cells with any count of fibroblast or pericyte/smooth-muscle markers (200 null sets).

# +
N_RAND, N_SPLIT, THETA = 1000, 50, 100.0
CONTAM = ['COL1A1', 'COL1A2', 'DCN', 'LUM', 'RGS5', 'ACTA2', 'TAGLN', 'MYH11']   # fibroblast, pericyte/smooth muscle
rng = np.random.default_rng(0)
gidx = {g: i for i, g in enumerate(genes)}
top = np.array([gidx[g] for g in TOP20 if g in gidx])
isg = np.array([gidx[g] for g in ISG if g in gidx])
mean_expr = np.asarray(L.mean(0)).ravel()
pool = np.where(np.asarray((X > 0).mean(0)).ravel() > 0.01)[0]
pool = pool[~np.isin(pool, np.r_[top, isg])]
edges = np.quantile(mean_expr[pool], np.linspace(0, 1, 26))
pool_bin = np.clip(np.searchsorted(edges, mean_expr[pool], side='right') - 1, 0, 24)
top_bin = np.clip(np.searchsorted(edges, mean_expr[top], side='right') - 1, 0, 24)
by_bin = {b: pool[pool_bin == b] for b in range(25)}
rand_sets = np.array([[rng.choice(by_bin[b]) for b in top_bin] for _ in range(N_RAND)])
need = np.unique(np.r_[top, isg, rand_sets.ravel()])
col_of = {g: k for k, g in enumerate(need)}
Xc = X[:, need].tocsc()


def residuals(cidx):
    """Analytic Pearson residuals (NB, theta = 100) of the needed genes, null fitted within the cells cidx."""
    C = Xc[cidx].toarray().astype(float)
    n_c = lib[cidx][:, None]
    mu = n_c * (C.sum(0, keepdims=True) / n_c.sum())
    lim = np.sqrt(len(cidx))
    return np.clip((C - mu) / np.sqrt(mu + mu ** 2 / THETA + 1e-12), -lim, lim)


def coherence(Rr, gs, perms):
    out = []
    for perm in perms:
        h = len(gs) // 2
        a = Rr[:, [col_of[g] for g in gs[perm[:h]]]].mean(1)
        b = Rr[:, [col_of[g] for g in gs[perm[h:]]]].mean(1)
        out.append(np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan)
    return float(np.nanmean(out))


splits = [rng.permutation(len(top)) for _ in range(N_SPLIT)]
isg_splits = [rng.permutation(len(isg)) for _ in range(N_SPLIT)]
contam_any = np.asarray((X[:, [gidx[g] for g in CONTAM if g in gidx]] > 0).sum(1)).ravel() > 0
recs = []
for key, idx in cells.groupby('key').indices.items():
    sub = cells.iloc[idx]
    Rr = residuals(idx)
    obs_ = coherence(Rr, top, splits)
    nul = np.array([coherence(Rr, s, [rng.permutation(len(s))]) for s in rand_sets])
    nul = nul[np.isfinite(nul)]
    recs.append(dict(sample_key=key, dataset=sub.dataset.iloc[0], sample=sub['sample'].iloc[0], group=sub.group.iloc[0],
                     core_or_extension=sub.core_or_extension.iloc[0], suspension=sub.suspension_type.iloc[0], n_ec=len(idx),
                     frac_active=float(sub.active.mean()), coherence_dr20=obs_, coherence_random_median=float(np.median(nul)),
                     p_perm=float((1 + (nul >= obs_).sum()) / (1 + len(nul))), coherence_isg=coherence(Rr, isg, isg_splits)))
    clean = idx[~contam_any[idx]]
    if len(clean) >= MIN_EC:
        Rc = residuals(clean)
        oc = coherence(Rc, top, splits)
        nc = np.array([coherence(Rc, s, [rng.permutation(len(s))]) for s in rand_sets[:200]])
        nc = nc[np.isfinite(nc)]
        recs[-1].update(coherence_dr20_clean=oc, p_perm_clean=float((1 + (nc >= oc).sum()) / (1 + len(nc))))
COH = pd.DataFrame(recs)
COH['q_perm'] = multipletests(COH.p_perm, method='fdr_bh')[1]
ok = COH.p_perm_clean.notna()
COH.loc[ok, 'q_perm_clean'] = multipletests(COH.loc[ok, 'p_perm_clean'], method='fdr_bh')[1]
COH.to_csv(output_dir / 'program_coherence_per_sample.csv', index=False, float_format='%.6g')
COH.groupby('core_or_extension').agg(n_samples=('sample', 'size'), coherence_dr20=('coherence_dr20', 'median'),
                                     coherence_random=('coherence_random_median', 'median'), coherence_isg=('coherence_isg', 'median'),
                                     n_q_below_005=('q_perm', lambda q: int((q < 0.05).sum())),
                                     coherence_dr20_clean=('coherence_dr20_clean', 'median'),
                                     n_q_clean_below_005=('q_perm_clean', lambda q: int((q < 0.05).sum()))).round(3)
# -

# # Example samples, one per category
#
# Per category, among samples with at least 150 BV-EC (single-cell samples preferred), the sample whose share of active BV-EC is closest
# to the category median. a, DR 20+ of the sample's BV-EC; b, top-10 DR 20+ genes across 20 equal-size bins of BV-EC ranked by DR 20+
# (z-scored mean log expression; title: program coherence); c, change in mean log expression from the lowest bin for the top-20 genes
# and 100 of the expression-matched random gene sets of the coherence test.

CATS = [('healthy', 'core', 'Healthy, HLCA core'), ('healthy', 'extension', 'Healthy, HLCA extension'),
        ('tumor-adjacent', 'core', 'Tumor-adjacent, HLCA core'), ('tumor-adjacent', 'extension', 'Tumor-adjacent, HLCA extension'),
        ('tumor', 'extension', 'Tumor, HLCA extension'), ('other disease', 'extension', 'Other lung disease, HLCA extension')]
ex = []
for g, ce, lab in CATS:
    cat = COH[(COH.group == g) & (COH.core_or_extension == ce)]
    cand = cat[cat.n_ec >= 150]
    cand = cand[cand.suspension == 'cell'] if (cand.suspension == 'cell').any() else cand
    ex.append(cand.iloc[(cand.frac_active - cat.frac_active.median()).abs().argsort().iloc[0]].to_dict() | dict(category=lab))
EX = pd.DataFrame(ex)
EX[['category', 'dataset', 'sample', 'n_ec', 'frac_active', 'coherence_dr20', 'coherence_random_median', 'p_perm']]

NB = 20
GENES10 = TOP20[:10]
fig = plt.figure(figsize=(12.5, 6.2))
gs = fig.add_gridspec(3, 6, height_ratios=[1, 1.5, 1], hspace=0.75, wspace=0.35, left=0.07, right=0.93, top=0.92, bottom=0.12)
axes = np.array([[fig.add_subplot(gs[r, j]) for j in range(6)] for r in range(3)])
for j, e in enumerate(EX.itertuples()):
    idx = np.where(cells.key == e.sample_key)[0]
    v = cells.dr20.values[idx]
    col = COL[e.group]
    ax = axes[0, j]
    h, ed = np.histogram(v, bins=np.linspace(min(-1.5, v.min()), max(4, v.max()), 40))
    ax.bar(0.5 * (ed[1:] + ed[:-1]), h, width=np.diff(ed), color=np.where(ed[:-1] >= THR, col, GRAY), lw=0)
    ax.axvline(THR, color=INK, lw=0.6, ls=(0, (2, 1.5)))
    ax.set_title(f'{e.category}\n{e.dataset}, {e.sample}\n{int(e.n_ec)} EC, {100 * e.frac_active:.0f}% active', fontsize=6.6, color=col)
    ax.set_xlabel('DR 20+', labelpad=1); ax.set_yticks([])
    bidx = np.array_split(np.argsort(v), NB)
    Ls = L[idx]
    Hm = np.array([[Ls[b][:, gidx[g]].mean() for b in bidx] for g in GENES10])
    Hz = (Hm - Hm.mean(1, keepdims=True)) / np.maximum(Hm.std(1, keepdims=True), 1e-9)
    ax = axes[1, j]
    im = ax.imshow(Hz, aspect='auto', cmap='viridis', vmin=-2, vmax=2, interpolation='nearest')
    ax.set_yticks(range(len(GENES10)), GENES10 if j == 0 else [''] * len(GENES10), fontsize=5.8)
    ax.set_xticks([0, NB - 1], ['low', 'high']); ax.set_xlabel('EC ranked by DR 20+ (20 bins)', labelpad=1)
    pstr = 'p < 0.001' if e.p_perm < 0.001 else f'p = {e.p_perm:.2g}'
    ax.set_title(f'program coherence {e.coherence_dr20:.2f}\n(random sets {e.coherence_random_median:.2f}, {pstr})', fontsize=6)
    ax = axes[2, j]
    st = np.array([Ls[b][:, top].mean() for b in bidx])
    sr = np.array([[Ls[b][:, rs].mean() for b in bidx] for rs in rand_sets[:100]])
    sr = sr - sr[:, :1]
    lo, hi = np.percentile(sr, [2.5, 97.5], axis=0)
    ax.fill_between(range(NB), lo, hi, color='#9a9a9a', alpha=0.35, lw=0)
    ax.plot(range(NB), sr.mean(0), color='#777777', lw=1.0)
    ax.plot(range(NB), st - st[0], color=col, lw=1.5)
    ax.axhline(0, color='#bbbbbb', lw=0.5)
    ax.set_xticks([0, NB - 1], ['low', 'high']); ax.set_xlabel('EC ranked by DR 20+ (20 bins)', labelpad=1)
axes[0, 0].set_ylabel('EC')
axes[1, 0].set_ylabel('top-10 DR 20+ genes')
axes[2, 0].set_ylabel('change in mean log\nexpression from lowest bin')
cax = fig.add_axes([0.94, axes[1, 5].get_position().y0, 0.008, axes[1, 5].get_position().height])
fig.colorbar(im, cax=cax).set_label('expression z-score', fontsize=6)
for r, letter in enumerate('abc'):
    fig.text(0.015, axes[r, 0].get_position().y1 + (0.045 if r == 0 else 0.03), letter, fontsize=11, fontweight='bold')
fig.legend(handles=[Line2D([], [], color='#444444', lw=1.5, label='top-20 DR 20+ genes (colored by condition)'),
                    Patch(color='#9a9a9a', alpha=0.5, label='matched random genes, mean and 95% range of 100 sets')],
           loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=6.5)
for ext in ['pdf', 'png']:
    fig.savefig(output_dir / f'within_sample_examples.{ext}', dpi=200, bbox_inches='tight')
plt.show()

# # Score of the 15 Xenium-panel genes versus DR 20+
#
# scanpy `score_genes` (ctrl_size 50, n_bins 25, random_state 0) on all BV-EC of the HLCA, raw counts normalized to 10,000 per cell
# and log1p; it uses expression only (no model). Sample means over the samples with at least 50 BV-EC.

del L, Xc
adata = ad.AnnData(X=X_all.copy(), obs=bv[['core_or_extension', 'dataset', 'group', 'sample', 'dr20', 'eligible']].reset_index(drop=True))
adata.var_names = genes
adata.var_names_make_unique()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.score_genes(adata, XENIUM15, ctrl_size=50, n_bins=25, random_state=0, score_name='score15', use_raw=False)
S15 = (adata.obs[adata.obs.eligible].groupby(UNIT + ['sample'], observed=True)
       .agg(n_bvec=('score15', 'size'), score15_mean=('score15', 'mean'), dr20_mean=('dr20', 'mean')).reset_index())
S15.to_csv(output_dir / 'gene_score15_samples.csv', index=False)
print(f'{len(S15)} samples: Spearman of sample means (15-gene score vs DR 20+) = '
      f'{stats.spearmanr(S15.score15_mean, S15.dr20_mean).statistic:.3f}')
