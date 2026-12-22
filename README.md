# DRVI reproducibility

This repository contains the codes required to reproduce the results in DRVI paper. Please refer to [DRVI repo][drvi-repo] for the model, documentation, and help.

[drvi-repo]: https://github.com/theislab/drvi


# Repository structure
All relevant files are available in the `drvi_notebooks` directory. The code is split into the main code, which trains and benchmarks the models and produces the main results, and extra analyses, which produce supplementary results.

## Main code
- `data` contains code for preprocessing and preparing datasets. This includes dataset-specific folders (e.g., `immune`, `hlca`, etc.), `cell_typist/data_preparation.py` for downloading and preprocessing the CellTypist cross-tissue datasets, and `pca/add_pca_for_datasets.py` for pre-computing PCA representations.
- `general` contains the code to run DRVI, DRVI-AP, scVI, and CVAE on different datasets. `drvi_runvis.py` is the main python script, and all configurations are in `runs.sh`. `drvi_runvis_update_runs.py` tags duplicate runs in W&B.
- `baseline` contains the code to run both linear baselines (PCA, ICA, MOFA, LIGER, scETM) and deep baselines (B-TCVAE, Michigan) on different datasets. `baseline_runvis.py` is the main script, and execution configurations are available in `baseline_runs.sh`.
- `evaluation` contains the code for disentanglement and integration benchmarking.
  - `disentanglement_runvis.py` calculates disentanglement metrics (SMI, SPN, BMMI) on runs logged to Weights & Biases (W&B).
  - `integration_runvis.py` and `integration_runvis_for_old_runs.py` evaluate batch correction and bio conservation metrics using `scib-metrics` on W&B runs.
  - `metric_result_plotting.py` aggregates the W&B run summaries, performs statistical significance tests, and generates the benchmarking results, including the per-seed metrics, summaries, and significance tests exported as an Excel file.
  - `runs.sh` contains configurations to run the evaluation pipeline.
- `analysis` contains the dataset-specific downstream analyses of the main figures:
  - `immune_dataset_analysis.py` (immune dataset), `hlca_analysis.py` (HLCA), and `developmental_pancreas_analysis.py` and `developmental_pancreas_fate_prediction.py` (developmental pancreas, including the cell cycle and CellRank analyses).
  - `immune_baseline_failures.py`, `hlca_baseline_failures.py`, and `norman_pert_baseline_failures.py`: comparison of DRVI with the interpretable baselines on selected biological programs.
- `utils` contains utility functions used across the project. Install this package before executing the scripts.

## Extra analyses
These scripts are not needed for the main results. All of them are in `drvi_notebooks/analysis` unless a folder is given.
- Latent size, vanished factors, and robustness:
  - `ablation_study_on_latent_dim_all_data.py` summarizes the latent-size ablation, with the per-dataset scripts `ablation_study_immune.py`, `ablation_study_immune_all_genes.py`, and `ablation_study_zebrafish.py`. `evaluation/k_ablation_metrics.py` computes the benchmark metrics of the ablation runs.
  - `hvg_sensitivity.py` tests the sensitivity of DRVI and scVI to the number of input genes. The data are prepared by `data/hvg_sensitivity/hvg_sensitivity_data_preparation.py`.
  - `factor_directions.py` and `factor_directions_vs_k.py` count the factors with one or two interpretable directions and their dependence on the latent size.
  - `stats_across_datasets.py` computes the gene scores and the maximum absolute latent values of all factors of the main models.
- Metrics and model variants:
  - `lms_matched_unmatched.py` evaluates the thresholded metrics (LMS-SMI-τ, MSAS-SMI-τ, MSGS-SMI-τ) and the matched proxies.
  - `simulate_max_smi_wrt_noise_and_n_bins.py` estimates the highest attainable SMI for noisy and binned targets.
  - `positive_latent_comparison.py` compares DRVI with a non-negative latent space. The latent activation is added to the `drvi` package by the patch `general/drvi_latent_activation.diff`, which applies to `drvi` versions 0.2.7 and 0.2.8 with `git apply`.
  - `analysis_foi_soi_immune_dataset.py` numerically validates sufficient independence on the immune dataset, `plot_kl_effect_on_dr_and_recon.py` and `plot_metrics_over_time.py` analyze the effect of the KL loss and the metrics over training, and `evaluation/runtime.py` evaluates runtime and memory.
- Consistency and transferability across datasets (the four CellHint Blood datasets):
  - `saturation_consistency.py` trains DRVI on each dataset, counts the non-vanished factors, compares factors across datasets by the rank-biased overlap (RBO) of their gene rankings, and transfers the models to the other datasets.
  - `compare_interpretability_consistency.py` performs the RBO consistency analysis and the transfer to other datasets for DRVI and the baselines.
- Additional biological analyses:
  - `hlca_rare_cell_types_vs_leiden.py` compares rare cell types of the HLCA with Leiden clustering.
  - `hlca_dr20_endothelial.py` and `dr20_xenium_sclc.py` analyze the endothelial activation factor DR 20+ across the full HLCA and a Xenium section. The additional bone marrow data of the immune dataset are prepared by `data/immune/oetjen_full_genes.py`.
  - `norman_pert_analysis.py` and `norman_pert_signatures.py` analyze the perturbation programs of the CRISPR screen.



# Requirements
Install dependencies specified in `pyproject.toml` by running `pip install -e .` on the cloned repository.

The analyses are stored as Python `.py` scripts paired with Jupyter notebooks (`.ipynb`) through `jupytext`. To edit or run a script interactively as a notebook, install `jupytext`; it keeps a script and its notebook in sync (the newer file updates the older one):
```commandline
pip install jupytext
jupytext --sync drvi_notebooks/analysis/immune_dataset_analysis.py
```

Otherwise, you can execute the `.py` files directly as standard Python scripts.

Install the reproducibility package:
```commandline
git clone https://github.com/theislab/DRVI_reproducibility.git
cd DRVI_reproducibility
pip install -e .
```

`general/drvi_runvis.py`, `baseline/baseline_runvis.py`, and `data/developmental/zebrafish_2023.py` import `rapids_singlecell` for GPU-accelerated scanpy functions. It is not installed by `pip install -e .`, so these three scripts need a GPU environment with RAPIDS and rapids-singlecell. Follow the official [RAPIDS installation instructions](https://docs.rapids.ai/install) for your CUDA version. The commands below are the ones used originally (RAPIDS 23.12, CUDA 12); newer releases may need different commands.
```commandline
pip install rapids-singlecell  # not part of pyproject.toml

pip install \
    --extra-index-url=https://pypi.nvidia.com \
    "cudf-cu12==23.12.*" "dask-cudf-cu12==23.12.*" "cuml-cu12==23.12.*" \
    "cugraph-cu12==23.12.*" "cuspatial-cu12==23.12.*" "cuproj-cu12==23.12.*" \
    "cuxfilter-cu12==23.12.*" "cucim-cu12==23.12.*" "pylibraft-cu12==23.12.*" \
    "raft-dask-cu12==23.12.*"
```

# Paths and configuration
The scripts were developed on a compute cluster, and several locations are specific to that setup. Adapt them before running the code:
- Prepared datasets are read from `~/data/...`. The file of each dataset is set by `adata_path` in `drvi_notebooks/utils/data.py`.
- Runs are logged to and read from Weights & Biases. The W&B entity `moinfar_proj` is used in the scripts that call the W&B API, so replace it with your own entity and create your own runs with the `runs.sh` scripts.
- The input paths in `general/runs.sh` and `baseline/baseline_runs.sh` are absolute paths on the original machine. Replace them with the location of your prepared data.

# Datasets
The information to obtain the datasets used in the project is as follows. For all datasets, preprocessing code is provided in `drvi_notebooks/data`. 

The main DRVI models use K = 32 latent factors for the Immune and Developmental pancreas datasets, K = 64 for HLCA and PBMC, and K = 256 for Daniocell and the CRISPR screen.

### Simulated datasets
Two simulated single-cell gene expression datasets are used to evaluate representation learning: one with a single active biological process per condition ($D=1$), and one where up to four processes may be activated simultaneously ($D=4$), both available with and without injected Gamma-distributed noise. The simulation and generation code is located in `drvi_notebooks/data/simulated/synthetic data.py`.

### Immune dataset
Download the Immune dataset from figshare: https://figshare.com/ndownloader/files/25717328 (originally published by Luecken et al., 2022). After pre-processing it comprises 32,484 cells from four human studies (three of peripheral blood and one of bone marrow), 9 batches, and 16 cell types. The "Villani" study is excluded due to non-integer values. Preprocessing and batch-aware subsetting to 2,000 highly-variable genes (HVGs) is detailed in `drvi_notebooks/data/immune/data_preparation.py`.

### Bone marrow samples with all genes (Oetjen et al., 2018)
The Immune dataset contains only a subset of the genes. To check markers that are not part of it, the original count matrices of the Oetjen et al. bone marrow samples (GEO: GSE120221; 9,581 cells) are downloaded and matched to the Immune dataset by cell barcode in `drvi_notebooks/data/immune/oetjen_full_genes.py`.

### HLCA dataset
Download the curated core part of the Human Lung Cell Atlas (HLCA) from cellxgene: https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293. The dataset is subset to 1,996 HVGs originally used to construct the HLCA reference model, available on Zenodo: https://doi.org/10.5281/zenodo.7599104. Preprocessing code is in `drvi_notebooks/data/hlca/data_preparation.py`.

The full HLCA (core and extension) is available from the same cellxgene collection. The extension adds 1,697,503 cells of 565 samples from 36 datasets to the core (2,282,447 cells in total). The extension cells are not used for training; they are embedded with the encoder trained on the core, without further training, in `drvi_notebooks/analysis/hlca_dr20_endothelial.py`.

### Small-cell lung cancer Xenium Prime 5K section
A Xenium Prime 5K section of a resected small-cell lung cancer (GEO: GSE343063, sample GSM9945417; Gao et al., 2026) is used to analyze the endothelial activation factor DR 20+ along the tumor edge. The cell-level outputs are downloaded in `drvi_notebooks/analysis/dr20_xenium_sclc.py`.

### CRISPR screen dataset
Download the Norman perturb-seq dataset using the pertpy package:
```python
import pertpy
adata = pertpy.data.norman_2019()
```
The data is limited to the 5,000 HVGs originally provided in the preprocessed data. Preprocessing code is in `drvi_notebooks/data/perturbation/norman_data_preparation.py`.

### PBMC dataset (Stephenson et al., 2021)
This dataset is referred to as PBMC. Download the multi-site PBMC dataset from the COVID-19 Cell Atlas: https://www.covid19cellatlas.org/ or directly from cellxgene: https://cellxgene.cziscience.com/e/d86edd6a-4b5d-437a-ad80-1fd976a5e23a.cxg/. This dataset comprises 647,366 cells across 143 samples from healthy individuals and COVID-19 patients. Preprocessing and batch-aware subsetting to 2,000 HVGs is detailed in `drvi_notebooks/data/pbmc_covid/data_preparation.py`.

### Developmental pancreas dataset
Download the mouse developmental pancreas dataset during endocrinogenesis at E15.5.
The full data can be downloaded using the scvelo package:
```python
import scvelo
adata = scvelo.datasets.pancreas()
```
The data with finer annotations is obtained using the cellrank package:
```python
import cellrank
adata = cellrank.datasets.pancreas(kind="raw")
```
Then follow the annotations mapping and preprocessing detailed in `drvi_notebooks/data/developmental/cellrank_pancreas_data_preparation.py`.

### Daniocell dataset
Download the zebrafish developmental transcriptional atlas from Zenodo: https://zenodo.org/records/8133569.
Cluster annotations (Table S2 of the main paper) are downloaded from https://ars.els-cdn.com/content/image/1-s2.0-S1534580723005774-mmc3.xlsx.
Preprocessing code to remove doublets and filter to 2,000 HVGs is in `drvi_notebooks/data/developmental/zebrafish_2023.py`.

### CellHint / CellTypist (CTH) datasets
Download the cross-tissue datasets (Blood, Bone marrow, Heart, Hippocampus, Intestine, Kidney, Liver, Lung, Lymph node, Pancreas, Skeletal muscle, Spleen) with expert-curated annotations from the CellHint project. The datasets can be downloaded from the organ atlas page of CellTypist: https://www.celltypist.org/organs.
Then use `drvi_notebooks/data/cell_typist/data_preparation.py` to prepare highly variable genes and split blood subsets.

### NeurIPS 2021 ATAC challenge dataset (scATAC-seq)
Download the curated paired bone marrow multiome dataset under GEO accession GSE194122. We use the ATAC modality consisting of 69,247 cells across 13 batches, subset to 14,865 highly variable peaks. Preprocessing code is in `drvi_notebooks/data/atac_modality/neurips_21_multimodal_data_preparation.py`.

### Datasets with different numbers of HVGs
The Immune, Developmental pancreas, and HLCA datasets are also prepared with 500, 1,000, 2,000, 4,000, and 8,000 HVGs in `drvi_notebooks/data/hvg_sensitivity/hvg_sensitivity_data_preparation.py`. They are used to test the sensitivity of DRVI and scVI to the number of input genes in `drvi_notebooks/analysis/hvg_sensitivity.py`.
