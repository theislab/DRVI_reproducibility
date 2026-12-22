# New interface for disentanglement and integration
python disentanglement_runvis.py --wandb_project DRVI_runs__DRVI_5.0 --seed 1 &
python disentanglement_runvis.py --wandb_project DRVI_runs__DRVI_baselines_2.0 --seed 1 &

python integration_runvis.py --wandb_project DRVI_runs__DRVI_5.0 --seed 1 &
python integration_runvis.py --wandb_project DRVI_runs__DRVI_baselines_2.0 --seed 1 &
python integration_runvis.py --wandb_project DRVI_runs_hvg_sens_DRVI_5.0 --seed 1 &
python integration_runvis.py --wandb_project DRVI_runs_poslatent_DRVI_5.0 --seed 1 &

python metric_result_plotting.py

# Disentanglement

## Main study
python disentanglement.py --run-name immune_hvg
python disentanglement.py --run-name pancreas_scvelo
python disentanglement.py --run-name retina_organoid_hvg
python disentanglement.py --run-name hlca
python disentanglement.py --run-name norman_hvg
python disentanglement.py --run-name pbmc_covid_hvg
python disentanglement.py --run-name zebrafish_hvg

## Simulated data
python disentanglement.py --run-name synthetic_data_unique_no_noise
python disentanglement.py --run-name synthetic_data_unique
python disentanglement.py --run-name synthetic_data_overlapping_4_no_noise
python disentanglement.py --run-name synthetic_data_overlapping_4

## Checking the effect of the number of latent dimensions (fig5)
python disentanglement.py --run-name immune_hvg_ablation
python disentanglement.py --run-name immune_all_hbw_ablation
python disentanglement.py --run-name pancreas_scvelo_ablation
python disentanglement.py --run-name retina_organoid_hvg_ablation
python disentanglement.py --run-name hlca_ablation
python disentanglement.py --run-name norman_hvg_ablation
python disentanglement.py --run-name pbmc_covid_hvg_ablation
python disentanglement.py --run-name zebrafish_hvg_ablation


## Checking the effect of the architectural decisions
python disentanglement.py --run-name immune_hvg_drs
python disentanglement.py --run-name pancreas_scvelo_drs
python disentanglement.py --run-name retina_organoid_hvg_drs
python disentanglement.py --run-name hlca_drs
python disentanglement.py --run-name norman_hvg_drs
python disentanglement.py --run-name pbmc_covid_hvg_drs
python disentanglement.py --run-name zebrafish_hvg_drs


# Integration

## Main study
python integration.py --run-name immune_hvg
python integration.py --run-name hlca
python integration.py --run-name pbmc_covid_hvg
python integration.py --run-name retina_organoid_hvg

## Checking the effect the of number of latent dimensions (fig5)
python integration.py --run-name immune_hvg_ablation
python integration.py --run-name immune_all_hbw_ablation
python integration.py --run-name hlca_ablation
python integration.py --run-name pbmc_covid_hvg_ablation
python integration.py --run-name retina_organoid_hvg_ablation

## Checking the effect of the architectural decisions
python integration.py --run-name immune_hvg_drs
python integration.py --run-name hlca_drs
python integration.py --run-name pbmc_covid_hvg_drs
python integration.py --run-name retina_organoid_hvg_drs




# For scATAC-seq dataset (NeuroIPS 21 challenge)
python disentanglement.py --run-name atac_nips21
python integration.py --run-name atac_nips21

