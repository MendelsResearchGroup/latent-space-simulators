"""Checks for the diagnostic tangent problem, independent of trained models."""
import numpy as np

from lss.engineering.linear_response import equilibrium, sensitivities


def test_triangular_sheet():
    # Four periodic rows of four nodes with nearest-neighbour central springs.
    box = np.array([4., 2*np.sqrt(3.)])
    atoms = np.array([(i + (j % 2)/2, j*np.sqrt(3.)/2) for j in range(4) for i in range(4)])
    pairs = np.column_stack(np.triu_indices(len(atoms), 1))
    d = atoms[pairs[:,1]] - atoms[pairs[:,0]]
    d -= box*np.rint(d/box)
    pairs = pairs[np.isclose(np.linalg.norm(d, axis=1), 1.)]
    k = np.ones(len(pairs))
    p, gx, gk = sensitivities(atoms, box, pairs, k)
    np.testing.assert_allclose(p, 1./3.)
    np.testing.assert_allclose(gx.sum(0), 0., atol=1.e-13)
    np.testing.assert_allclose(gk.sum(), 0., atol=1.e-13)

    rng = np.random.default_rng(91)
    k *= np.exp(.25*rng.normal(size=k.shape))
    atoms += .05*rng.normal(size=atoms.shape)
    p, gx, gk = sensitivities(atoms, box, pairs, k)
    dx = rng.normal(size=atoms.shape)
    dk = rng.normal(size=k.shape)
    def value(t):
        return equilibrium(atoms+t*dx, box, pairs, k*np.exp(t*dk))[0]
    eps = 1.e-6
    np.testing.assert_allclose((value(eps)-value(-eps))/(2*eps),
                               np.vdot(gx,dx)+np.vdot(gk,dk), rtol=1.e-6, atol=1.e-9)
