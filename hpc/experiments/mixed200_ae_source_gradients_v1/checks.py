"""Focused projected-gradient and ordinary-mean parity checks; no data loading."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from lss.dynamics._compat import training as frozen_training

ROOT = Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
P = json.loads((Path(__file__).resolve().parent / 'protocol.json').read_text())
path = ROOT / P['training_helper']
assert Path(frozen_training.__file__).resolve() == path
assert hashlib.sha256(path.read_bytes()).hexdigest() == P['training_helper_sha256']
pcgrad = frozen_training._pcgrad_combined_gradients


def case(first, second, expected, label):
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    losses = {'node_mixed': (parameter * torch.tensor(first)).sum(),
              'stiffness_mixed': (parameter * torch.tensor(second)).sum()}
    actual = pcgrad(losses, [parameter])[0]
    assert torch.allclose(actual, torch.tensor(expected, dtype=torch.float64), atol=1e-12), (label, actual)
    return actual.tolist()


out = {}
out['opposing'] = case([1., 0.], [-1., 1.], [.25, .75], 'opposing')
out['nonopposing'] = case([1., 0.], [1., 1.], [1., .5], 'nonopposing')
out['zero'] = case([0., 0.], [1., 0.], [.5, 0.], 'zero')
parameter = torch.nn.Parameter(torch.tensor([.2, -.3], dtype=torch.float64))
loss_a = (parameter.square()).sum()
loss_b = ((parameter - 1).square()).sum()
ordinary = torch.autograd.grad((loss_a + loss_b) / 2, [parameter], retain_graph=True)[0]
separate = [(gradient_a + gradient_b) / 2 for gradient_a, gradient_b in zip(
    torch.autograd.grad(loss_a, [parameter], retain_graph=True),
    torch.autograd.grad(loss_b, [parameter]))][0]
assert torch.equal(ordinary, separate)
out['ordinary_mean_parity'] = ordinary.tolist()
print(json.dumps(out, indent=2, sort_keys=True))
