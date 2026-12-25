import torch
from lss.engineering.periodic import wrap_move


def test_periodic_moves():
    cell = torch.tensor([10., 6.], dtype=torch.double)
    lo = torch.tensor([-2., -3.], dtype=torch.double)
    x = torch.tensor([[7.9, 2.9], [-1.9, -2.9], [7., 2.], [0., 0.]], dtype=torch.double)
    dx = torch.tensor([[.2, .2], [-.2, -.2], [1., 1.], [20., -12.]], dtype=torch.double, requires_grad=True)
    wrapped, image = wrap_move(x, dx, lo, cell)
    assert image.tolist() == [[1, 1], [-1, -1], [1, 1], [2, -2]]
    assert torch.all(x + wrapped >= lo) and torch.all(x + wrapped < lo + cell)
    torch.testing.assert_close(x + wrapped + image * cell, x + dx)
    wrapped.sum().backward()
    torch.testing.assert_close(dx.grad, torch.ones_like(x))
    for positions in (x + dx, x + wrapped):
        spring = positions[0] - positions[1]
        torch.testing.assert_close(spring - cell * torch.round(spring / cell), .2*torch.ones_like(cell))
