"""Periodic stress-free harmonic networks, imposed x strain and stress-free y.

These derivatives are a diagnostic for physical interpretation. They are never
inputs to the learned edit procedure or substitutes for physical verification.
"""
import numpy as np
import torch
from scipy.linalg import solve


def equilibrium(atoms, box, pairs, k):
    """Solve nodal force and y-stress balance, then its transverse adjoint."""
    n = len(atoms)
    i, j = pairs.T
    d = atoms[j] - atoms[i]
    d -= box * np.rint(d / box)
    e = d / np.linalg.norm(d, axis=1)[:, None]
    # Fluctuations of atom 0 are pinned to remove two rigid translations.
    b = np.zeros((len(i), 2*n + 1))
    rows = np.arange(len(i))[:, None]
    b[rows, 2*i[:, None]+np.arange(2)] = -e
    b[rows, 2*j[:, None]+np.arange(2)] = e
    b[:, -1] = e[:, 1]*d[:, 1]
    b = b[:, 2:]
    affine = e[:, 0]*d[:, 0]
    weighted = b.T * k
    h = weighted @ b
    rhs = np.zeros((len(h), 2))
    rhs[:, 0] = -(weighted @ affine)
    rhs[-1, 1] = 1.
    q, v = solve(h, rhs, assume_a='pos').T
    return -q[-1], q, v


def sensitivities(atoms, box, pairs, k):
    """Return p, dp/dX with reset rest lengths and dp/d(log stiffness)."""
    p, q, v = equilibrium(atoms, box, pairs, k)
    x = torch.tensor(atoms, dtype=torch.float64, requires_grad=True)
    i, j = pairs.T
    d = x[j] - x[i]
    length = torch.as_tensor(box)
    d = d - length*torch.round(d/length)
    e = d / d.norm(dim=1, keepdim=True)

    def extension(solution, axial):
        u = torch.as_tensor(np.r_[0., 0., solution[:-1]].reshape(-1, 2))
        strain = torch.tensor([axial, solution[-1]], dtype=x.dtype)
        return (e * (u[j]-u[i]+d*strain)).sum(1)

    # p=-q_y. Differentiating force balance cancels dq via H v = e_y.
    cross = torch.as_tensor(k)*extension(v, 0.)*extension(q, 1.)
    gx, = torch.autograd.grad(cross.sum(), x)
    return float(p), gx.numpy(), cross.detach().numpy()
