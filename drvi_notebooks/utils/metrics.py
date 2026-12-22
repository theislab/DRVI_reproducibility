from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from drvi.utils.metrics import DiscreteDisentanglementBenchmark, latent_matching_score, most_similar_averaging_score, most_similar_gap_score


BENCHMARK_FILENAME = "disentanglement_metrics_v3_1.pkl"


@lru_cache(maxsize=None)
def load_similarity_matrix(output_dir, metric="SMI"):
    """Load the (latent dims x proxies) similarity matrix stored by the disentanglement benchmark of a run."""
    path = Path(output_dir) / BENCHMARK_FILENAME
    if not path.exists():
        return None
    return DiscreteDisentanglementBenchmark.load_results_details(path)[metric]


def _threshold(result_matrix, tau):
    result_matrix = np.asarray(result_matrix, dtype=float)
    return np.where(result_matrix >= tau, result_matrix, 0.)


def latent_matching_details(result_df, tau=0.):
    """Per-proxy result of the optimal one-to-one matching used by LMS (with cutoff `tau`).

    Returns a dataframe with one row per proxy, its matched latent dimension and the score of the match.
    Proxies that are not matched (more proxies than dimensions, or score below `tau`) get a score of 0.
    """
    result_matrix = _threshold(result_df.values, tau)
    row_ind, col_ind = min_weight_full_bipartite_matching(csr_matrix(-result_matrix - 1e-10))
    details = pd.DataFrame({'proxy': result_df.columns.astype(str), 'matched_dim': None, 'score': 0.})
    for i, j in zip(row_ind, col_ind):
        if result_matrix[i, j] > 0:
            details.loc[j, 'matched_dim'] = str(result_df.index[i])
            details.loc[j, 'score'] = result_matrix[i, j]
    details['matched'] = details['matched_dim'].notna()
    return details


def smi_cutoff_metrics(result_df, taus=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), metric_name="SMI"):
    """LMS, MSAS, and MSGS with similarities below `tau` set to zero, and the number of proxies matched (LMS) and covered (MSAS).

    Proxies without any latent factor of similarity >= `tau` remain unmatched and contribute zero.
    A proxy is covered when at least one factor has similarity >= `tau` with it; one factor can cover several proxies.
    """
    out = {"n_proxies": result_df.shape[1]}
    for tau in taus:
        thresholded = _threshold(result_df.values, tau)
        covered = thresholded.max(axis=0) > 0
        out[f"LMS-{metric_name}-t{tau}"] = latent_matching_score(thresholded)
        out[f"MSAS-{metric_name}-t{tau}"] = most_similar_averaging_score(thresholded)
        out[f"MSGS-{metric_name}-t{tau}"] = most_similar_gap_score(thresholded)
        out[f"n_matched-{metric_name}-t{tau}"] = int(latent_matching_details(result_df, tau)["matched"].sum())
        out[f"n_covered-{metric_name}-t{tau}"] = int(covered.sum())
        out[f"n_covering_dims-{metric_name}-t{tau}"] = len(set(thresholded.argmax(axis=0)[covered]))
    return out
