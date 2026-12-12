"""Small concrete-H adapter checks; no raw/cache data or response scoring."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
P = json.loads((Path(__file__).resolve().parent / 'protocol.json').read_text())
OLD = ROOT / 'notebooks/results/mixed200_multistep_training_v1/code_v1'
sys.path.insert(0, str(OLD))
import fit as F

assert Path(F.__file__).resolve() == ROOT / P['frozen_multistep_fit']
assert hashlib.sha256(Path(F.__file__).read_bytes()).hexdigest() == P['frozen_multistep_fit_sha256']
HERE = Path(__file__).resolve().parent
pbs = (HERE / 'fit.pbs').read_text()
fit_text = (HERE / 'fit.py').read_text()
assert "retry_v2/logs" in pbs and "retry_v2/H${LSS_HORIZON}" not in pbs
assert "OUT = ROOT / 'notebooks/results/mixed200_moderate_horizon_v1/retry_v2'" in fit_text
assert "folder.mkdir(parents=True, exist_ok=False)" in fit_text
with TemporaryDirectory(prefix='moderate_lifecycle_') as scratch:
    output = Path(scratch) / 'retry_v2'
    (output / 'logs').mkdir(parents=True)
    log = output / 'logs' / 'H20_s123_job.log'
    log.touch()
    model = output / 'H20_s123'
    assert not model.exists()
    model.mkdir(parents=True, exist_ok=False)
    assert model.is_dir() and log.is_file()
counts = {str(h): len(F.training_examples([None] * 120, h)) for h in P['horizons']}
assert counts == P['training_examples_by_horizon']

torch.manual_seed(123)
z = torch.arange(500, dtype=torch.float32)[:, None] * torch.tensor([[.01, -.02]])
records = [{'z': z.clone(), 'context': torch.zeros(16), 'h0': torch.randn(5, 16)},
           {'z': z.clone() + .1, 'context': torch.ones(16), 'h0': torch.randn(7, 16)}]
stats = {'z_mean': torch.zeros(2), 'z_std': torch.ones(2),
         'dz_mean': torch.zeros(2), 'dz_std': torch.ones(2),
         'context_mean': torch.zeros(16), 'context_std': torch.ones(16)}
model = F.RollingHistoryGraphPropagator(attention=True)
checks = {}
for horizon in (1, 16, 20, 30, 50):
    data = F.make_batch(records, [(0, 2), (1, 499-horizon)], horizon, train=True)
    assert data[0].shape == (2, 3, 2) and data[1].shape == (2, horizon, 2)
    assert torch.equal(data[1][1, -1], records[1]['z'][499])
    window = data[0].clone().requires_grad_()
    with_window = (window, *data[1:])
    predicted = F.unroll(model, with_window, stats, horizon, truncated=False)
    altered_truth = data[1].clone() + 100
    without_future_truth = F.unroll(model, (window, altered_truth, *data[2:]),
                                    stats, horizon, truncated=False)
    assert predicted.shape == (2, horizon, 2)
    assert torch.equal(predicted, without_future_truth)
    first, loss = F.losses(model, data, stats, horizon, truncated=False)
    assert bool(torch.isfinite(first)) and bool(torch.isfinite(loss))
    if horizon == 50:
        derivative = torch.autograd.grad(predicted[:, -1].sum(), window)[0]
        assert bool(torch.isfinite(derivative).all()) and bool(derivative.abs().sum() > 0)
    checks[str(horizon)] = {'batch_window_shape': list(data[0].shape),
                            'target_shape': list(data[1].shape),
                            'last_target_frame': 499,
                            'future_truth_independent_forward': True,
                            'finite_loss': True}
print(json.dumps({'status': 'passed', 'training_examples_by_horizon': counts,
                  'filesystem_lifecycle': 'separate_log_and_model_output_verified',
                  'checks': checks}, indent=2, sort_keys=True))
