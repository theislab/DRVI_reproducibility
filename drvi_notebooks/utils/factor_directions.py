"""Per-factor direction classification of a trained DRVI model (shared by factor_directions.py and factor_directions_vs_k.py).

Non-vanished factors only (max |z| >= 1). A direction is *used* if its extreme latent value is >= 1 in absolute value and
*interpretable* if it is used and at least one gene has an OOD interpretability score above `score_threshold` (0.01).
"""
from pathlib import Path

import pandas as pd
import scanpy as sc


def classify_run(run_dir, adata, vanished_threshold=1.0, score_threshold=0.01):
    import drvi
    run_dir = Path(run_dir)
    embed = sc.read(run_dir / 'latent.h5ad')
    try:
        model = drvi.model.DRVI.load(run_dir / 'model.pt', adata, prefix='v_0_1_0_')
    except Exception:
        model = drvi.model.DRVI.load(run_dir / 'model.pt', adata)
    model.set_latent_dimension_stats(embed, vanished_threshold=vanished_threshold)
    model.calculate_interpretability_scores(embed, 'OOD')
    rows = []
    for i, title in enumerate(embed.var['title']):
        if embed.var['vanished'].iloc[i]:
            continue
        row = {'factor': title}
        for d, direction in [('pos', 'positive'), ('neg', 'negative')]:
            used = not embed.var[f'vanished_{direction}_direction'].iloc[i]
            max_score = float(embed.varm[f'OOD_combined_{direction}'][i].max())
            row.update({f'used_{d}': used, f'max_score_{d}': max_score, f'interp_{d}': used and max_score > score_threshold})
        rows.append(row)
    return pd.DataFrame(rows)
