"""Frozen AE40 conditional latent Jacobians for low-T local engineering CV."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from hpc.experiments.paper_jepa_lowt_engineering_v1 import common as C
from hpc.experiments.paper_jepa_lowt_engineering_v1 import run as R
from hpc.experiments.paper_jepa_lowt_v1 import core as J
from graph_utils import directional_side_indices_from_box

ROOT = C.ROOT
OUT = ROOT / 'notebooks/results/lens_local_cv_v1/gradients'
PARENT = C.OUT
FRAMES = C.FRAMES


def trajectories(source):
    rows = J.load_split('forty', 'calibration') + J.load_split('forty', 'evaluation')
    result = {int(s[0].source_sim_id): s for s in rows if s[0].source_dataset.startswith('mini_node' if source == 'node_low' else 'mini_stiff')}
    if set(result) != set(C.CAL) | set(C.IDS):
        raise ValueError(f'Incomplete {source} cache: {sorted(result)}')
    return result


def info_for(source, index, sims):
    sim = sims[index]
    ref = sim[0]
    pairs = ref.edge_index.T.long().numpy()
    ordered = np.sort(pairs, axis=1)
    if len(np.unique(ordered, axis=0)) != len(ordered):
        raise ValueError('Duplicate cached physical edge')
    physical_k = ref.reference_context_edge_attr[:, 3].double().numpy()
    if np.any(physical_k <= 0) or not np.isfinite(physical_k).all():
        raise ValueError('Invalid physical K')
    return {'index': index, 'sim': sim,
            'atoms': ref.reference_context_positions[:, :2].double().numpy(),
            'pairs': ordered, 'k': physical_k}


def path_progress(sim):
    sides = directional_side_indices_from_box(sim[0], quantile=.1)
    rows = [{'step': int(g.time), 'positions': g.x.numpy(),
             'box': np.asarray([g.box.x1, g.box.x2, g.box.y1, g.box.y2])}
            for g in sim[:51]]
    metrics, curve, _, _ = R.MEASURE(rows, sides)
    lx = curve.box_lx.to_numpy(float)
    return float(metrics['p_boundary_fit_10_50']), 1 - lx / lx[0]


def calibration(source, sims):
    if source == 'node_low':
        parent = np.load(PARENT / 'calibration_paths.npz')
        ids = list(map(int, parent['ids']))
        p, progress, z = parent['p'], parent['progress'], parent['z']
        if ids != list(C.CAL):
            raise ValueError('Frozen node calibration IDs changed')
        for j, index in enumerate(ids):
            got_p, got_progress = path_progress(sims[index])
            if abs(got_p - p[j]) > 1e-8 or np.max(abs(got_progress - progress[j])) > 1e-8:
                raise ValueError(f'Frozen node calibration parity {index}')
    else:
        ids = list(C.CAL)
        paths = [path_progress(sims[index]) for index in ids]
        p = np.asarray([row[0] for row in paths])
        progress = np.stack([row[1] for row in paths])
        z = np.stack([np.stack([J.unmasked_latent(C.model_bundle()[0]['ae'],
                                        C.model_bundle()[0]['normalizers'], sims[index], frame).detach().numpy()
                              for frame in range(51)]) for index in ids])
    order = sorted(range(len(ids)), key=lambda j: (float(p[j]), ids[j]))
    return {'ids': ids, 'p': np.asarray(p), 'progress': np.asarray(progress),
            'z': np.asarray(z), 'low_ids': [ids[j] for j in order[:5]],
            'high_ids': [ids[j] for j in order[-5:]]}


def directions(cal, target_progress):
    location = {index: j for j, index in enumerate(cal['ids'])}
    result = []
    for frame in FRAMES:
        def mean(group):
            return np.mean([R.interpolate(cal['progress'][location[index]],
                                          cal['z'][location[index]], target_progress[frame])
                            for index in group], axis=0)
        vector = mean(cal['high_ids']) - mean(cal['low_ids'])
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError(f'Undefined between direction at {frame}')
        result.append(vector / norm)
    return np.stack(result)


def extract(source, index, sims, cal):
    info = info_for(source, index, sims)
    _, progress = path_progress(info['sim'])
    between = directions(cal, progress)
    n, edges = len(info['atoms']), len(info['k'])
    move = torch.zeros((n, 2), dtype=torch.float64, requires_grad=True)
    logk = torch.zeros(edges, dtype=torch.float64, requires_grad=True)
    def latent(frame, x=move, q=logk):
        base = torch.as_tensor(info['k'], dtype=torch.float64)
        return C.conditional_latent(info, x, frame, base * torch.expm1(q))
    z0 = latent(0)
    z0_np = z0.detach().numpy().copy()
    z = []; tangent = []; jx = []; jk = []
    parity = {}
    for frame in (0,) + FRAMES:
        baseline = J.unmasked_latent(C.model_bundle()[0]['ae'],
                                     C.model_bundle()[0]['normalizers'], info['sim'], frame).detach().double().reshape(-1)
        parity[str(frame)] = float((latent(frame).detach() - baseline).abs().max())
    if max(parity.values()) > 1e-5:
        raise ValueError(f'Zero edit parity {source}/{index}: {parity}')
    for frame in FRAMES:
        state = latent(frame)
        before = latent(frame - 1).detach()
        unit = (state.detach() - before)
        unit = unit / unit.norm()
        if not torch.isfinite(unit).all():
            raise ValueError(f'Undefined within tangent {source}/{index}/{frame}')
        gx = []; gk = []
        for component in range(2):
            dx, dk = torch.autograd.grad(state[component], (move, logk), retain_graph=True)
            gx.append(dx.detach().numpy().copy()); gk.append(dk.detach().numpy().copy())
        z.append(state.detach().numpy().copy()); tangent.append(unit.numpy().copy())
        jx.append(np.stack(gx)); jk.append(np.stack(gk))
    jx0 = []; jk0 = []
    for component in range(2):
        dx, dk = torch.autograd.grad(z0[component], (move, logk), retain_graph=True)
        jx0.append(dx.detach().numpy().copy()); jk0.append(dk.detach().numpy().copy())
    arrays = dict(Jx=np.stack(jx), Jk=np.stack(jk), Jx0=np.stack(jx0), Jk0=np.stack(jk0),
                  tangent=np.stack(tangent), between=between, pairs=info['pairs'],
                  k=info['k'], z=np.stack(z), z0=z0_np)
    if source == 'node_low':
        old = json.loads((PARENT / 'rankings' / f'network_{index:05d}.json').read_text())
        within = np.einsum('ft,ftnc->fnc', arrays['tangent'], arrays['Jx']) - np.einsum('ft,tnc->fnc', arrays['tangent'], arrays['Jx0'])
        across = np.einsum('ft,ftnc->fnc', between, arrays['Jx'])
        for name, stack in [('within', within), ('between', across)]:
            # Prior selection excludes fixed boundary nodes. Compare the selected-node gradient vectors.
            chosen = old['selected'][name]
            signed = stack.mean(axis=0)[chosen]
            vectors = signed / np.linalg.norm(signed, axis=1).max()
            error = float(np.max(abs(vectors - np.asarray(old['vectors'][name]))))
            if error > 1e-5:
                raise ValueError(f'Old {name} selection vector parity {index}: {error}')
    return info, arrays, parity, latent


def finite_difference(info, arrays, latent):
    checks = {}
    for family, direction in [('within', arrays['tangent']), ('between', arrays['between'])]:
        jx = np.einsum('ft,ftnc->nc', direction, arrays['Jx']) / len(FRAMES)
        jk = np.einsum('ft,fte->e', direction, arrays['Jk']) / len(FRAMES)
        if family == 'within':
            jx -= np.einsum('ft,tnc->nc', direction, arrays['Jx0']) / len(FRAMES)
            jk -= np.einsum('ft,te->e', direction, arrays['Jk0']) / len(FRAMES)
        for kind, grad in [('node', jx), ('stiffness', jk)]:
            slot = np.unravel_index(np.argmax(abs(grad)), grad.shape) if kind == 'node' else int(np.argmax(abs(grad)))
            eps = 1e-5
            def score(sign):
                x = torch.zeros((len(info['atoms']), 2), dtype=torch.float64)
                q = torch.zeros(len(info['k']), dtype=torch.float64)
                (x if kind == 'node' else q)[slot] = sign * eps
                values = [latent(frame, x, q).dot(torch.as_tensor(direction[j]))
                          for j, frame in enumerate(FRAMES)]
                if family == 'within':
                    baseline = latent(0, x, q)
                    values = [value - baseline.dot(torch.as_tensor(direction[j])) for j, value in enumerate(values)]
                return torch.stack(values).mean().item()
            numeric = (score(1) - score(-1)) / (2 * eps)
            analytic = float(grad[slot])
            tolerance = max(1e-5, .01 * abs(analytic))
            if abs(numeric - analytic) > tolerance:
                raise ValueError(f'Finite difference {family}/{kind}: {numeric}, {analytic}')
            checks[f'{family}_{kind}'] = {'slot': int(slot) if kind == 'stiffness' else [int(v) for v in slot],
                                          'analytic': analytic, 'numeric': numeric, 'epsilon': eps}
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, choices=J.SOURCES)
    parser.add_argument('--start', type=int, default=80)
    parser.add_argument('--stop', type=int, default=120)
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    sims = trajectories(args.source)
    cal = calibration(args.source, sims)
    receipt = {'source': args.source, 'model': 'AE40 seed123 double', 'frames': FRAMES,
               'calibration_ids': cal['ids'], 'low_ids': cal['low_ids'], 'high_ids': cal['high_ids'],
               'checkpoint_sha256': C.model_bundle()[1]['selected_ae_sha256'],
               'core_sha256': C.sha(J.CODE / 'core.py'), 'common_sha256': C.sha(C.CODE / 'common.py'),
               'run_sha256': C.sha(C.CODE / 'run.py'), 'script_sha256': C.sha(Path(__file__)),
               'host': platform.node(), 'environment': __import__('sys').executable}
    for index in range(args.start, args.stop):
        path = OUT / f'{args.source}_{index:05d}.npz'
        if path.exists() and path.with_suffix('.json').exists():
            print('exists', path.name, flush=True)
            continue
        info, arrays, parity, latent = extract(args.source, index, sims, cal)
        checks = finite_difference(info, arrays, latent) if index in (80, 100) else {}
        pending = path.with_suffix('.npz.pending')
        with pending.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        pending.replace(path)
        C.dump(path.with_suffix('.json'), {**receipt, 'index': index, 'npz_sha256': C.sha(path),
                                           'zero_edit_parity': parity, 'finite_difference': checks,
                                           'n': len(info['atoms']), 'edges': len(info['k'])})
        print('done', path.name, flush=True)


if __name__ == '__main__':
    main()
