"""Aggregate frozen validation selections only; no model inference or test access."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mixed200_moderate_horizon_v1/retry_v2'
P = json.loads((CODE / 'protocol.json').read_text())


def sha(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    rows = []
    for horizon in P['horizons']:
        for seed in P['seeds']:
            folder = OUT / f'H{horizon}_s{seed}'
            completed = json.loads((folder / 'fit_completed.json').read_text())
            frozen = json.loads((folder / 'selected_frozen.json').read_text())
            epoch = int(frozen['selected_epoch'])
            if completed['status'] != 'completed' or epoch != completed['selected_epoch'] or \
                    sha(folder / 'best_response.pt') != frozen['selected_checkpoint_sha256'] or \
                    sha(folder / 'fit_completed.json') != frozen['fit_completed_sha256']:
                raise ValueError(f'Frozen selection changed: H{horizon}/seed{seed}')
            summary_path = folder / 'validation' / f'epoch_{epoch:03d}' / 'source_horizon_summary.csv'
            if sha(summary_path) != completed['selected_validation_summary_sha256']:
                raise ValueError(f'Physical summary changed: H{horizon}/seed{seed}')
            summary = pd.read_csv(summary_path)
            for _, item in summary.iterrows():
                rows.append({'horizon_train': horizon, 'seed': seed,
                    'selected_epoch': epoch, 'source': str(item.source),
                    'horizon_eval': int(item.horizon), 'p_ratio_r2': float(item.p_ratio_r2),
                    'p_ratio_mae': float(item.p_ratio_mae),
                    'valid': int(item.valid), 'true_valid': int(item.true_valid),
                    'total': int(item.total)})
    detail = pd.DataFrame(rows).sort_values(['horizon_train', 'source', 'horizon_eval', 'seed'])
    expected = {(h, s, source, t) for h in P['horizons'] for s in P['seeds']
                for source in P['sources'] for t in (100, 150, 200)}
    if set(zip(detail.horizon_train, detail.seed, detail.source, detail.horizon_eval)) != expected:
        raise ValueError('Missing or duplicate selected source/horizon/seed rows')
    aggregate = detail.groupby(['horizon_train', 'source', 'horizon_eval'], as_index=False).agg(
        seed_count=('seed', 'size'), r2_mean=('p_ratio_r2', 'mean'),
        r2_sd=('p_ratio_r2', lambda values: float(np.std(values, ddof=1))),
        mae_mean=('p_ratio_mae', 'mean'), valid_sum=('valid', 'sum'),
        true_valid_sum=('true_valid', 'sum'), total_sum=('total', 'sum'))
    detail_path = OUT / 'selected_validation_by_seed.csv'
    aggregate_path = OUT / 'selected_validation_seed_summary.csv'
    detail.to_csv(detail_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    receipt = {'status': 'completed', 'validation_only': True, 'final_test_used': False,
        'arms': len(P['horizons']) * len(P['seeds']),
        'by_seed_sha256': sha(detail_path), 'seed_summary_sha256': sha(aggregate_path),
        'ae_reconstruction_h200_reference': P['ae_reconstruction_h200_reference']}
    (OUT / 'collection_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
