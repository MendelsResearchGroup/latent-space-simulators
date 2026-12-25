"""Retry rejected moves using only the unaffected nodes in that step."""
import numpy as np

from hpc.experiments.lens_dense_v1 import pipeline as dense
from hpc.experiments.lens_transfer_v1 import design as T
from lss.engineering.length_holds import violating_springs


def advance(info, sites, old, step):
    attempts = []
    for j in range(5):
        factor = 2. ** (-j)
        delta = step * factor
        planar_repairs = 0
        # Every repair removes at least one moving site, so cascades terminate.
        while delta.any():
            move, log, valid = T.propose(info, sites, old, delta, 1)
            reason = log[0][1]
            entry = dict(factor=factor, reason=reason, repair=planar_repairs)
            attempts.append(entry)
            if valid:
                return move, attempts, True
            if reason in ("model_length", "physical_length"):
                edges = violating_springs(info, sites, old + delta, reason,
                                          T.parent.GEOMETRY.helpers.prior.periodic_length)
                entry["springs"] = edges.tolist()
                blocked = np.isin(sites, edges)
            elif "planar" in reason and planar_repairs < 4:
                blocked = dense.blocked(info, sites, old, old + delta)
                planar_repairs += 1
            else:
                break
            stop = blocked & (delta != 0).any(axis=1)
            if not stop.any():
                break
            entry["held"] = sites[stop].tolist()
            delta[stop] = 0.
    return old, attempts, False
