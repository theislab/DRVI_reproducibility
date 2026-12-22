# Metrics of the latent-size (K) ablation runs computed on the non-vanished factors only (max over cells of |z| >= 1).
# Disentanglement: SMI aggregated by LMS / MSAS / MSGS (drvi v3_1 benchmark). Integration: scIB (v3_1 settings of
# integration_runvis.py: 100k cells, sample seed 1) for the datasets with a batch.
#
# Runs (one per dataset, K and seed): the single-seed ablation runs of the first submission (`utils/run_info.py`, `<dataset>_ablation`)
# and the DRVI runs of W&B projects DRVI_runs_ablation_seeds_DRVI_5.0 (`general/runs.sh`) and DRVI_runs__DRVI_5.0 (benchmark).
# Runs with the DRVI_5.0 default configuration are pooled (one per dataset, K and seed; new seeds, then benchmark, then paper sweep).
#
# Output: results/k_ablation_nonvanished/<dataset>/runs.csv (all runs, `pooled` marks the runs used) and one csv of metrics per pooled run
# (<run_name>.csv; existing files are skipped).
#
#   python k_ablation_metrics.py --dataset immune_hvg [--n_latent 64 128] [--no_scib] [--list_only]

import argparse
import traceback
from collections import OrderedDict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml

from drvi.utils.metrics import DiscreteDisentanglementBenchmark
from drvi_notebooks.utils.data import data_registry
from drvi_notebooks.utils.run_info import get_run_info_for_dataset

WANDB_ENTITY = 'moinfar_proj'
PROJECTS = [('DRVI_runs_ablation_seeds_DRVI_5.0', 'new seeds'), ('DRVI_runs__DRVI_5.0', 'benchmark')]
VANISH_THRESHOLD = 1.0
# DRVI_5.0 defaults (general/runs.sh); runs with another value of these are not pooled
DEFAULT_SETTINGS = dict(split_method='split_map', decoder_reuse_weights='everywhere', encoder_dropout=0.1,
                        prior='normal', target_kl=1.0, batch_size=128, sample_frac=1.0)
# data_key: dataset of the data registry used for training (HLCA ablation: batch = sample); bench_k: K of the benchmark
DATASETS = OrderedDict([
    ('immune_hvg', dict(name='Immune', data_key='immune_hvg', encoder_dims='128,128', max_epochs=400, bench_k=32,
                        ks=[2, 4, 6, 8, 10, 12, 14, 16, 32, 64, 128, 256, 512])),
    ('pancreas_scvelo', dict(name='Developmental pancreas', data_key='pancreas_scvelo', encoder_dims='128,128', max_epochs=1000, bench_k=32,
                             ks=[32, 64, 128, 256, 512])),
    ('hlca', dict(name='Human lung cell atlas', data_key='hlca_sample', encoder_dims='256,256', max_epochs=400, bench_k=64,
                  ks=[32, 64, 128, 256, 512])),
    ('pbmc_covid_hvg', dict(name='PBMC COVID', data_key='pbmc_covid_hvg', encoder_dims='256,256', max_epochs=400, bench_k=64,
                            ks=[32, 64, 128, 256, 512])),
    ('zebrafish_hvg', dict(name='Daniocell', data_key='zebrafish_hvg', encoder_dims='256,256', max_epochs=400, bench_k=256,
                           ks=[32, 64, 128, 256, 512, 1024, 2048])),
    ('norman_hvg', dict(name='CRISPR screen', data_key='norman_hvg', encoder_dims='512,512,512', max_epochs=400, bench_k=256,
                        ks=[32, 64, 128, 256, 512])),
    # Supplementary Fig. 5a-c: all genes of the immune dataset, architecture of Daniocell
    ('immune_all', dict(name='Immune (all genes)', data_key='immune_all', encoder_dims='256,256', max_epochs=400, bench_k=None,
                        ks=[32, 64, 128, 256, 512, 1024, 2048])),
])
# integration (scIB) is evaluated on the datasets with a batch, as in the paper
SCIB_DATASETS = ['immune_hvg', 'hlca', 'pbmc_covid_hvg', 'immune_all']

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, required=True, choices=list(DATASETS))
parser.add_argument('--n_latent', type=int, nargs='*', default=None)
parser.add_argument('--no_scib', action='store_true')
parser.add_argument('--list_only', action='store_true')
parser.add_argument('--n_sample', type=int, default=100_000)
parser.add_argument('--sample_seed', type=int, default=1)
args = parser.parse_args()
print(args)

proj_dir = Path(__file__).resolve().parent.parent.parent
ds_key = args.dataset
info = DATASETS[ds_key]
ds = data_registry.get(info['data_key'])
out_dir = proj_dir / 'results' / 'k_ablation_nonvanished' / ds_key


# # Runs

def is_default(params):
    return all(params.get(k) == v for k, v in DEFAULT_SETTINGS.items())


def collect_runs():
    import wandb

    rows = []
    for method_name, run_dir in get_run_info_for_dataset(f'{ds_key}_ablation').run_dirs.items():
        k = int(method_name.split(' ')[0])
        if k not in info['ks']:
            continue
        with open(Path(run_dir) / 'config.yaml') as f:
            params = yaml.safe_load(f)
        # paper-sweep configs store the batch as '<key>@<n>'; it must be the batch key of the DRVI_5.0 dataset
        same_batch = str(params.get('batch') or '').split('@')[0] == (ds.batch_key or '')
        rows.append(dict(n_latent=k, seed=int(params.get('model_seed', 1)), source='paper sweep', run_name=Path(run_dir).name,
                         output_dir=str(run_dir),
                         default_settings=is_default(params) and same_batch and str(params.get('encoder_dims')) == info['encoder_dims']))

    api = wandb.Api(timeout=120)
    filters = {'config.params.model': 'drvi', 'config.params.split_aggregation': 'logsumexp', 'config.params.data_keys': info['data_key'],
               'config.params.encoder_dims': info['encoder_dims'], 'config.params.max_epochs': info['max_epochs']}
    for project, source in PROJECTS:
        for run in api.runs(f"{WANDB_ENTITY}/{project}", filters=filters):
            if 'ignore' in run.tags or 'remove' in run.tags:
                continue
            params = run.config['params']
            k = int(params['n_latent'])
            if k not in info['ks'] or int(params['n_split_latent']) != k or not is_default(params):
                continue
            # any state: the end-of-training evaluation of the largest models can exceed the time limit after the model is written
            run_dir = Path(run.config['output_dir']).expanduser()
            if not ((run_dir / 'latent.h5ad').exists() and (run_dir / 'model.pt').exists()):
                continue
            rows.append(dict(n_latent=k, seed=int(params['model_seed']), source=source, run_name=run.name, output_dir=str(run_dir),
                             default_settings=True))

    runs_df = pd.DataFrame(rows)
    runs_df['source_rank'] = runs_df['source'].map({'new seeds': 0, 'benchmark': 1, 'paper sweep': 2})
    runs_df = runs_df.sort_values(['n_latent', 'seed', 'source_rank']).reset_index(drop=True).drop(columns='source_rank')
    runs_df['pooled'] = runs_df['default_settings'] & ~runs_df.duplicated(['n_latent', 'seed'], keep='first')
    runs_df.insert(0, 'dataset', ds_key)
    runs_df.insert(1, 'Dataset', info['name'])
    runs_df['bench_k'] = info['bench_k']
    return runs_df


runs_df = collect_runs()
out_dir.mkdir(parents=True, exist_ok=True)
runs_df.to_csv(out_dir / 'runs.csv', index=False)
runs_df = runs_df[runs_df['pooled']]
if args.n_latent:
    runs_df = runs_df[runs_df['n_latent'].isin(args.n_latent)]
print(f'{len(runs_df)} pooled runs')
if args.list_only:
    raise SystemExit


# # Metrics

def scib_scores(embed):
    from scib_metrics.benchmark import Benchmarker
    import jax
    jax.config.update("jax_disable_jit", True)

    adata = ds.load(backed='r')
    adata_path = Path(ds.adata_path).expanduser()
    adata.obsm["X_pca"] = np.load(adata_path.parent / (adata_path.stem + '_x_pca.npy'))
    if args.n_sample is not None and args.n_sample < adata.n_obs:
        np.random.seed(args.sample_seed)
        adata = adata[np.random.choice(adata.n_obs, size=args.n_sample, replace=False)]
    embed = embed[adata.obs.index].copy()
    embed.obsm['X_method'] = embed.X
    embed.obsm['X_orig_pca'] = adata.obsm['X_pca'].copy()
    bench = Benchmarker(embed, ds.sample_key, ds.cell_type_key, embedding_obsm_keys=['X_method'],
                        pre_integrated_embedding_obsm_key='X_orig_pca')
    bench.benchmark()
    results_df = bench._results
    aggregated = results_df.groupby('Metric Type').agg('mean')
    batch_score, bio_score = aggregated.loc['Batch correction'].iloc[0], aggregated.loc['Bio conservation'].iloc[0]
    out = {f'scib_{k}': v for k, v in results_df['X_method'].to_dict().items()}
    out.update(scib_batch_correction=batch_score, scib_bio_conservation=bio_score, scib_total=0.4 * batch_score + 0.6 * bio_score)
    return out


adata_obs = ds.load(backed='r').obs
for _, r in runs_df.iterrows():
    out_path = out_dir / f"{r['run_name']}.csv"
    if out_path.exists():
        print(f"{r['run_name']}: exists, skipping")
        continue
    try:
        print(f"\n{r['run_name']} (K={r['n_latent']}, seed={r['seed']}, {r['source']})")
        embed = ad.read_h5ad(Path(r['output_dir']) / 'latent.h5ad')
        x = embed.X.toarray() if hasattr(embed.X, 'toarray') else np.asarray(embed.X)
        non_vanished = np.abs(x).max(axis=0) >= VANISH_THRESHOLD
        embed = embed[:, non_vanished].copy()
        row = dict(dataset=ds_key, run_name=r['run_name'], output_dir=r['output_dir'], n_latent=r['n_latent'],
                   n_non_vanished=int(non_vanished.sum()))

        np.random.seed(0)
        target = adata_obs.loc[embed.obs_names, ds.cell_type_key]
        benchmark = DiscreteDisentanglementBenchmark(np.asarray(embed.X), discrete_target=target.reset_index(drop=True),
                                                     metrics=['SMI'], aggregation_methods=['LMS', 'MSAS', 'MSGS'])
        benchmark.evaluate()
        row.update(benchmark.get_results())

        if ds_key in SCIB_DATASETS and not args.no_scib:
            row.update(scib_scores(embed))

        print(row)
        pd.DataFrame([row]).to_csv(out_path, index=False)
    except Exception:
        traceback.print_exc()
