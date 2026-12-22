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


# # How often do both directions of a DRVI factor carry an interpretable gene program?
#
# For the main DRVI model of each dataset (K = 32 Immune and pancreas, 64 HLCA and PBMC COVID, 256 CRISPR screen and Daniocell), each non-vanished
# factor is classified with the shared rule of `utils/factor_directions.py`: a direction is interpretable if its extreme latent value is at least 1
# in absolute value and at least one gene has a gene score above 0.01. The table is used by `factor_directions_vs_k.py` (panel a).

# # Imports

# +
import os
from pathlib import Path

import pandas as pd
import scanpy as sc

import sys, importlib
import drvi
for _old, _new in [('drvi.module', 'drvi.nn_modules'), ('drvi.module.layer', 'drvi.nn_modules.layer'), ('drvi.module.layer.factory', 'drvi.nn_modules.layer.factory')]:
    sys.modules.setdefault(_old, importlib.import_module(_new))
from drvi_notebooks.utils.data import get_data_info
from drvi_notebooks.utils.run_info import get_run_info_for_dataset
from drvi_notebooks.utils.factor_directions import classify_run
# -

import warnings
warnings.filterwarnings('ignore')

# # Config

cwd = os.getcwd()

proj_dir = Path(cwd).parent.parent
proj_dir

output_dir = proj_dir / 'plots' / 'factor_directions'
output_dir.mkdir(parents=True, exist_ok=True)
output_dir

datasets = {
    'immune_hvg': 'Immune',
    'pancreas_scvelo': 'Developmental pancreas',
    'hlca': 'HLCA',
    'pbmc_covid_hvg': 'PBMC COVID',
    'zebrafish_hvg': 'Daniocell',
    'norman_hvg': 'CRISPR screen',
}
# K fixed a priori: 32 (Immune, pancreas), 64 (HLCA, PBMC COVID), 256 (CRISPR screen, Daniocell; benchmark default, seed 1).
# Pancreas: benchmark model with the two-layer encoder (128, 128), seed 1. The other main models come from run_info.
run_overrides = {
    'pancreas_scvelo': Path('~/workspace/train_logs/DRVI_runs__DRVI_5.0/pancreas_scvelo/runs/drvi_20261102-153410-383516').expanduser(),
    'norman_hvg': Path('~/workspace/train_logs/DRVI_runs__DRVI_5.0/norman_hvg/runs/drvi_20261010-072546-237205').expanduser(),
    'zebrafish_hvg': Path('~/workspace/train_logs/DRVI_runs__DRVI_5.0/zebrafish_hvg/runs/drvi_20261009-222834-531611').expanduser(),
}

# # Classification

rows = []
for dataset, name in datasets.items():
    adata = sc.read(get_data_info(dataset, '4.3')['data_path'])
    run_path = run_overrides.get(dataset, None) or Path(get_run_info_for_dataset(dataset).run_dirs['DRVI'])
    df = classify_run(run_path, adata)
    df.insert(0, 'dataset', name)
    rows.append(df)
factor_df = pd.concat(rows, ignore_index=True)
factor_df.round(4).to_csv(output_dir / 'factor_directions_per_factor.csv', index=False)

# Number of factors with one or two interpretable directions

n_interpretable = factor_df['interp_pos'].astype(int) + factor_df['interp_neg'].astype(int)
counts = pd.crosstab(factor_df['dataset'], n_interpretable[n_interpretable > 0]).reindex(list(datasets.values()))
counts.loc['all'] = counts.sum()
counts['% two'] = (100 * counts[2] / counts.sum(axis=1)).round(1)
counts
