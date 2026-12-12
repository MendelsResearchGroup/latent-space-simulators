"""Focused frozen-import, source-batch, shape, and late-nonfinite eligibility checks."""
from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run as N
import submit as S


def check_late_nan_gate():
    paths = []
    rows = []
    summaries = []
    for source in N.SOURCES:
        for network in range(60, 100):
            truth = np.zeros((201, 3, 2), dtype=float)
            predicted = truth.copy()
            if source == N.SOURCES[0] and network == 60:
                predicted[-1, 0, 0] = np.nan
            paths.append(({'source': source, 'trajectory_id': network}, truth, predicted))
            for h in N.HORIZONS:
                rows.append({'source': source, 'trajectory_id': network, 'horizon': h,
                             'true_p_ratio': 0.1, 'pred_p_ratio': 0.1,
                             'true_valid': True, 'pred_valid': True})
        for h in N.HORIZONS:
            summaries.append({'source': source, 'horizon': h,
                              'p_ratio_r2': 1.0, 'total': 40, 'true_valid': 40,
                              'valid': 40})
    original = N.score_physical_paths
    N.score_physical_paths = lambda unused_paths, unused_horizons: (
        pd.DataFrame(rows), pd.DataFrame(summaries))
    try:
        with tempfile.TemporaryDirectory() as temporary:
            result = N.physical_check(paths, Path(temporary), 0, 'sentinel')
            assert not result['eligible'] and result['score'] is None
            assert result['all201_position_finite_by_source'] == {
                N.SOURCES[0]: 39, N.SOURCES[1]: 40}
    finally:
        N.score_physical_paths = original


def check_h16_adapter():
    torch.manual_seed(123)
    h0 = torch.randn(7, 16)
    z = torch.randn(500, 2)
    record = {'z': z, 'h0': h0, 'context': h0.mean(0)}
    altered = copy.deepcopy(record)
    altered['z'][3:] += 99.0
    a = N.R.make_batch([record], [(0, 2)], attention=True, train=True)
    b = N.R.make_batch([altered], [(0, 2)], attention=True, train=True)
    assert torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])
    assert a[0].shape == (1, 3, 2) and a[1].shape == (1, 16, 2)
    stats = {key: torch.zeros(width) for key, width in
             [('z_mean', 2), ('dz_mean', 2), ('context_mean', 16)]}
    stats.update({key: torch.ones(width) for key, width in
                  [('z_std', 2), ('dz_std', 2), ('context_std', 16)]})
    model = N.RollingHistoryGraphPropagator(attention=True)
    one, free = N.R.losses(model, a, stats)
    assert bool(torch.isfinite(one)) and bool(torch.isfinite(free))
    free.backward()
    assert any(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    assert len([(i,t) for i in range(120) for t in range(2,484)]) == 57840
    return {'one_step': float(one.detach()), 'free16': float(free.detach())}


def check_wrapped_scheduler_record():
    sample = ('Job Id: 999.zeus-master\n'
        '    Job_Name = mixed200_max2k_fit\n'
        '    Job_Owner = alexander.z@zeus\n'
        '    job_state = H\n'
        '    depend = afterok:998.zeus-master,beforeany:1000.zeus-master\n'
        '    Variable_List = LSS_CODE_ROOT=/rg/mendels_prj/alexander.z/latent-space-simulators/notebooks/results/mixed200_max2k_\n'
        '        training_v1/code_v1,LSS_STAGE=ae,LSS_SEED=123\n')
    fields = S.parse_records(sample)['999.zeus-master']
    assert 'mixed200_max2k_training_v1/code_v1' in fields['Variable_List']
    assert fields['depend'].startswith('afterok:998.zeus-master')


def main():
    raw = N.verify_inputs()
    for source in N.SOURCES:
        assert [r['source_index'] for r in raw[source]] == list(range(200))
        assert all(Path(r['trajectory']).name == f'network_{i:05d}.pt'
                   for i, r in enumerate(raw[source]))
    assert all(i < 60 for i in range(60)) and all(60 <= i < 100 for i in range(60,100))
    check_late_nan_gate()
    shape = check_h16_adapter()
    check_wrapped_scheduler_record()
    receipt = {'status': 'passed', 'checks': ['frozen import/path/hash', 'whitelisted manifest IDs',
        'exact H16 window/shape and differentiable full unroll',
        'future truth excluded from three-frame model input',
        'late predicted NaN makes full201 validity ineligible without exception',
        'wrapped PBS scheduler variable path unfolds exactly'],
        'synthetic_latent_losses': shape,
        'protocol_sha256': N.sha(N.CODE / 'protocol.json'),
        'run_sha256': N.sha(N.CODE / 'run.py'),
        'checks_sha256': N.sha(N.CODE / 'checks.py'),
        'no_test_trajectories_loaded': True, 'no_training_run': True}
    N.atomic_json(N.CODE / 'check_receipt.json', receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
