import numpy as np
import torch

from lss.engineering.position_updates import PositionUpdate


def test_fixed_top_half_and_local_normalization():
    g = np.array([[0., 5.], [2., 0.], [0., 2.], [9., 9.]])
    for method, expected in [('unit', .05), ('global', .02)]:
        update = PositionUpdate(g, np.arange(3), 50, method, .05)
        np.testing.assert_array_equal(update.sites, [0, 1])
        np.testing.assert_allclose(update.step(g), [[0, .05], [expected, 0], [0, 0], [0, 0]])
        changed = g.copy()
        changed[2] = [100., 100.]
        np.testing.assert_array_equal(update.step(changed)[2:], 0)
        np.testing.assert_array_equal(update.step(np.zeros_like(g)), 0)


def test_adam_matches_projected_torch_with_held_nodes():
    rng = np.random.default_rng(123)
    g = rng.normal(size=(12, 2))
    cap = .05
    free = np.arange(10)
    update = PositionUpdate(g, free, 100, 'adam', cap)
    position = torch.zeros(g.shape, dtype=torch.double, requires_grad=True)
    optimizer = torch.optim.Adam([position], lr=cap, maximize=True)
    for _ in range(25):
        previous = position.detach().clone()
        position.grad = torch.tensor(g)
        optimizer.step()
        with torch.no_grad():
            step = position - previous
            step[10:] = 0.
            step /= (step.norm(dim=1, keepdim=True) / cap).clamp_min(1)
            np.testing.assert_allclose(update.step(g), step.numpy(), atol=1.e-12)
            step[0] = 0.
            position.copy_(previous + step)
        g = rng.normal(size=g.shape)
