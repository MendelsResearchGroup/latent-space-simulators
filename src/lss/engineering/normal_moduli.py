"""Stress-free central springs, fixed axes, diagonal strain and periodic fluctuations."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def normal_response(x, box, edges, k, rng, draws):
    """Normal tangent matrix per area for energy sum k (length - rest)^2.

    The columns of b are weighted bond extensions from unit x or y strain.
    Projecting out compatible internal displacements gives the relaxed tensor.
    Fixing a single node removes only translation. More fixed nodes follow
    homogeneous strain, which tests where internal relaxation is necessary.
    """
    n = len(x)
    i, j = edges.T
    v = x[j] - x[i]
    v -= box * np.rint(v / box)
    lengths = np.linalg.norm(v, axis=1)
    if min(lengths) <= 0 or min(k) <= 0 or min(box) <= 0:
        raise ValueError("Nonpositive length, stiffness or cell size")
    w = v * (np.sqrt(2*k / np.prod(box)) / lengths)[:, None]
    b = w * v
    A = coo_matrix((np.column_stack((-w,w)).ravel(),
        (np.repeat(np.arange(len(i)),4), (2*edges[:,:,None] + np.arange(2)).ravel())),
        shape=(len(i),2*n)).tocsc()

    def solve(fixed):
        free = np.ones(n,dtype=bool)
        free[fixed] = False
        g = A[:,np.repeat(free,2)]
        u = splu((g.T @ g).tocsc()).solve(g.T @ b)
        internal = g @ u
        rest = b - internal
        if np.max(abs(g.T @ rest)) > 1e-8:
            raise ValueError('Force imbalance')
        return rest.T @ rest, internal.T @ internal, u

    C, N, u = solve([0])
    B = b.T @ b
    np.testing.assert_allclose(C+N,B,rtol=1e-8,atol=1e-10)
    if np.linalg.eigvalsh(C)[0]<=1e-12:
        raise ValueError('Singular normal stiffness')
    p = C[0,1]/C[1,1]
    # For imposed ex=-1 and zero y stress, ey=p.
    move = np.vstack((np.zeros(2),(u[:,0]-p*u[:,1]).reshape(-1,2)))
    move -= move.mean(axis=0)
    displacement = np.linalg.norm(move,axis=1)/lengths.mean()

    center = np.r_[i,j]
    direction = np.vstack((v,-v))
    theta = np.arctan2(direction[:,1],direction[:,0])
    order = np.lexsort((theta,center))
    starts,degree = np.unique(center[order],return_index=True,return_counts=True)[1:]
    if len(starts)!=n or degree.min()<2:
        raise ValueError('Underconnected site')
    angles = theta[order]
    gaps = np.roll(angles,-1)-angles
    gaps[starts+degree-1] = angles[starts]+2*np.pi-angles[starts+degree-1]
    widest = np.degrees(np.maximum.reduceat(gaps,starts))
    sites = np.argsort(-widest,kind='stable')[:int(np.ceil(.10*n))]
    levels,counts = np.unique(degree[sites],return_counts=True)
    pools = [np.flatnonzero(degree==d) for d in levels]

    def restricted(idx):
        c,_,_ = solve(idx)
        return float(c[0,1]/c[1,1])

    clamped = restricted(sites)
    random = np.array([restricted(np.concatenate([rng.choice(pool,size=count,replace=False)
                       for pool,count in zip(pools,counts)])) for _ in range(draws)])
    return dict(affine=B.tolist(),nonaffine=N.tolist(),relaxed=C.tolist(),
        affine_p=float(B[0,1]/B[1,1]),p_linear=float(p),C12=float(C[0,1]),
        C22=float(C[1,1]),C11=float(C[0,0]),affine12=float(B[0,1]),nonaffine12=float(N[0,1]),
        young_x=float(C[0,0]-p*C[0,1]),bulk_dilation=float(C.sum()/4),
        deviatoric=float((C.trace()-2*C[0,1])/4),
        nonaffine_rms=float(np.sqrt(np.mean(displacement**2))),mean_gap=float(widest.mean()),
        gap90=float(np.quantile(widest,.9)),count_over180=int(sum(widest>180)),
        selected_zero_based=sites.tolist(),p_top_clamped=clamped,p_control=float(random.mean()),
        excess_clamping=float(clamped-random.mean()),controls=random.tolist())
