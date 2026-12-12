"""Collect selected validation reconstruction and autonomous scores; no test access."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from submit import CODE, OUT, sha, dump


def main():
    protocol = json.loads((CODE / 'protocol.json').read_text())
    if sha(CODE / 'manifest.json') != json.loads((OUT / 'job_ledger.json').read_text())['code_manifest_sha256']:
        raise ValueError('Frozen code changed')
    collected = {'status': 'completed', 'study': protocol['study'],
                 'validation_ids': [60,99], 'final_test_used': False, 'seed_results': {},
                 'aggregate': {}}
    for stage, file_prefix in [('ae','ae'), ('prop','prop')]:
        entries = []
        for seed in protocol['seeds']:
            folder = OUT / f's{seed}' / stage
            receipt = json.loads((folder / 'fit_completed.json').read_text())
            if receipt['seed'] != seed or receipt['stage'] != stage or \
                    receipt['protocol_sha256'] != sha(CODE / 'protocol.json') or \
                    receipt['code_manifest_sha256'] != sha(CODE / 'manifest.json') or \
                    sha(folder / receipt['selected_checkpoint']) != receipt['selected_checkpoint_sha256']:
                raise ValueError(f'{stage}/{seed} selected receipt mismatch')
            target = folder / 'validation' / f"epoch_{receipt['best_epoch']:03d}"
            if sha(target / f'{file_prefix}_check.json') != receipt['selected_validation_check_sha256']:
                raise ValueError(f'{stage}/{seed} selected validation check changed')
            check = json.loads((target / f'{file_prefix}_check.json').read_text())
            if sha(target / f'{file_prefix}_per_network.csv') != check['per_network_sha256'] or \
                    sha(target / f'{file_prefix}_source_horizon.csv') != check['source_horizon_sha256']:
                raise ValueError(f'{stage}/{seed} selected score CSV changed')
            bundle = torch.load(folder / receipt['selected_checkpoint'],
                                map_location='cpu', weights_only=False)
            if bundle['seed'] != seed or bundle['epoch'] != receipt['best_epoch'] or \
                    bundle['validation_check_sha256'] != receipt['selected_validation_check_sha256']:
                raise ValueError(f'{stage}/{seed} selected checkpoint linkage changed')
            if stage == 'ae':
                import hashlib
                digest = hashlib.sha256()
                for key, tensor in sorted(bundle['normalizers'].items()):
                    digest.update(key.encode())
                    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
                if digest.hexdigest() != receipt['normalizers_sha256']:
                    raise ValueError(f'AE/{seed} selected normalizers changed')
            elif bundle['selected_ae_sha256'] != receipt['selected_ae_sha256']:
                raise ValueError(f'Prop/{seed} selected AE linkage changed')
            summary = pd.read_csv(target / f'{file_prefix}_source_horizon.csv')
            network_rows = pd.read_csv(target / f'{file_prefix}_per_network.csv')
            expected = {(source, network, horizon) for source in protocol['sources']
                        for network in range(60,100) for horizon in protocol['horizons']}
            if len(network_rows) != 240 or set(zip(network_rows.source,
                    network_rows.trajectory_id, network_rows.horizon)) != expected:
                raise ValueError(f'{stage}/{seed} selected validation IDs changed')
            if not check['eligible'] or len(summary) != 6:
                raise ValueError(f'{stage}/{seed} selected validation ineligible')
            rows = []
            for source in protocol['sources']:
                for horizon in protocol['horizons']:
                    item = summary[(summary.source == source) & (summary.horizon == horizon)]
                    if len(item) != 1:
                        raise ValueError('Missing source/horizon result')
                    r = item.iloc[0]
                    rows.append({'source': source, 'horizon': horizon,
                        'p_ratio_r2': float(r.p_ratio_r2), 'valid': int(r.valid),
                        'true_valid': int(r.true_valid), 'total': int(r.total)})
            entries.append({'seed': seed, 'best_epoch': receipt['best_epoch'],
                            'best_score': receipt['best_score'],
                            'selected_checkpoint_sha256': receipt['selected_checkpoint_sha256'],
                            'rows': rows})
        collected['seed_results'][stage] = entries
        aggregate = []
        for source in protocol['sources']:
            for horizon in protocol['horizons']:
                pair = [next(r for r in e['rows'] if r['source'] == source and r['horizon'] == horizon)
                        for e in entries]
                values = np.array([r['p_ratio_r2'] for r in pair], dtype=float)
                aggregate.append({'source': source, 'horizon': horizon,
                    'seed_mean_p_ratio_r2': float(values.mean()) if np.isfinite(values).all() else None,
                    'seed_sample_sd_p_ratio_r2': float(values.std(ddof=1)) if np.isfinite(values).all() else None,
                    'seed_valid_total': [{'seed': entries[i]['seed'],
                        'valid': pair[i]['valid'], 'true_valid': pair[i]['true_valid'],
                        'total': pair[i]['total']} for i in range(2)]})
        collected['aggregate'][stage] = aggregate
    dump(OUT / 'validation_summary.json', collected)
    print(json.dumps(collected['aggregate'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
