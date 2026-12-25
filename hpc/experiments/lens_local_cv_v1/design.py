"""Freeze matched LENS edits. No physical response is read in this stage."""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hpc.experiments.paper_jepa_lowt_engineering_v1 import common as C
from hpc.experiments.paper_jepa_lowt_engineering_v1.run import GEOMETRY
from . import physical

CODE = Path(__file__).resolve().parent
OUT = C.ROOT / 'notebooks/results/lens_local_cv_v1'
P = json.loads((CODE / 'protocol.json').read_text())
FREEZE = OUT / 'freeze.json'


def projected(a, edit, objective):
    jac = a['J'+edit]
    if objective == 'within':
        jac = jac - a['J'+edit+'0']
        direction = a['tangent']
    else:
        direction = a['between']
    return np.einsum('ft,ftn...->fn...', direction, jac).reshape(5, jac.shape[2], -1)


def groups(a, eligible, edit, objective, radius, seed):
    stack = projected(a, edit, objective)
    score = np.linalg.norm(stack, axis=2).mean(0)
    top = eligible[np.argsort(-score[eligible], kind='stable')[:int(np.ceil(.05*len(eligible)))]]
    signed = stack.mean(0)[top]
    norm = np.linalg.norm(signed, axis=1)
    if not np.isfinite(norm).all() or norm.min() <= 0:
        raise ValueError('Undefined gradient')
    vector = radius*signed/norm.max()
    sites = {objective: top}
    if objective == 'within':
        sites['random'] = np.random.default_rng(seed).choice(np.setdiff1d(eligible, top), len(top), replace=False)
    return sites, vector


def factor_for(info, sites, vector):
    attempts = []
    for scale in (1., .5, .25):
        issues = []
        for arm, index in sites.items():
            for sign in (-1, 1):
                moves = list(zip(index, sign*scale*vector))
                ok, reason = GEOMETRY.feasible_fixed_sides(info, moves)
                if not ok:
                    issues.append([arm, sign, reason])
        attempts.append([scale, issues])
        if not issues:
            return scale, attempts
    return 0., attempts


def record(info, name, edit, arm, sign, sites, delta, scale, checks):
    label = f'{name}_{edit}_{arm}_{sign:+d}'
    row = dict(label=label, name=name, edit=edit, arm=arm, sign=sign, sites=sites.tolist(),
               delta=delta.tolist(), scale=scale, checks=checks)
    if scale == 0:
        return dict(row, status='geometry_failed')
    folder = OUT / 'physics' / label
    folder.mkdir(parents=True, exist_ok=True)
    dx = np.zeros_like(info['atoms'])
    dk = np.zeros(len(info['bonds']))
    if edit == 'x':
        dx[sites] = delta
    if edit == 'k':
        dk[sites] = delta.ravel()
    physical.export(info, folder, dx, dk)
    return dict(row, status='frozen', graph=C.sha(folder/'network.lmp'), script=C.sha(folder/'in.compression'))


def prepare():
    torch.set_num_threads(1)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    checkpoint = C.sha(C.ROOT/P['checkpoint'])
    files = [CODE/f for f in ('protocol.json', 'design.py', 'physical.py', 'gradients.py')]
    files += [Path(GEOMETRY.__file__), C.CODE/'common.py', C.CODE/'run.py',
              C.ROOT/'src/lss/engineering/planarity.py', C.ROOT/'src/lss/engineering/geometry.py']
    provenance = {str(f.relative_to(C.ROOT)): C.sha(f) for f in files}
    receipt = dict(host=platform.node(), python=sys.executable, pid=os.getpid(), start=time.time(),
                   checkpoint=checkpoint, code=provenance, archived=C.sha(C.OUT/'frozen_designs.json'))
    C.dump(OUT/'preregistered.json', receipt)
    designs, networks = [], {}
    checked = {(source, i):physical.read_network(source,i) for source in P['sources'] for i in C.IDS}
    for si, source in enumerate(P['sources']):
        for i in C.IDS:
            name = f'{source}_{i:05d}'
            path = OUT/'gradients'/f'{name}.npz'
            info = checked[source,i]
            meta = json.loads(path.with_suffix('.json').read_text())
            if C.sha(path) != meta['npz_sha256'] or checkpoint != meta['checkpoint_sha256']:
                raise ValueError(name)
            with np.load(path) as data:
                a = dict(data)
            pairs = np.sort(info['ref'].edge_index.T.numpy(), axis=1)
            k = np.array([info['coeff'][info['bonds'][tuple(p)]][1] for p in pairs])
            if not np.array_equal(a['pairs'], pairs) or not np.allclose(a['k'], k, rtol=0, atol=5.1e-7):
                raise ValueError(f'Edge mismatch {name}')
            free = np.flatnonzero(~np.asarray(info['fixed'], bool))
            sides = {key: sorted(map(int, value)) for key, value in info['sides'].items()}
            networks[name] = dict(verification=physical.verification_info(info), source=source, index=i, gradient=C.sha(path), meta=C.sha(path.with_suffix('.json')),
                seed=info['thermal_seed'], free=free.tolist(), sides=sides, atoms=info['atoms'].tolist(),
                box=info['box'].tolist(), k=k.tolist(), original=C.sha(info['network']))
            if si == 1:
                designs.append(record(info, name, 'baseline', 'baseline', 0, np.array([], int), np.empty((0,2)), 1., []))
            for ei, edit in enumerate(('x', 'k')):
                eligible = free if edit == 'x' else np.arange(len(k))
                radius = .05*np.mean([c[2] for c in info['coeff'].values()]) if edit == 'x' else .1
                for objective in ('within','between'):
                    sites, vector = groups(a, eligible, edit, objective, radius, 617419+si*1000+ei*100+i)
                    if si == ei == 0:
                        archived = json.loads((C.OUT/'rankings'/f'network_{i:05d}.json').read_text())
                        if archived['selected'][objective] != sites[objective].tolist():
                            raise ValueError(f'Archived selection mismatch {name} {objective}')
                        continue
                    scale, attempts = factor_for(info, sites, vector) if edit == 'x' else (1., [])
                    for arm, chosen in sites.items():
                        for sign in (-1, 1):
                            designs.append(record(info,name,edit,arm,sign,chosen,sign*scale*vector,scale,attempts))
            print(name, len(designs), flush=True)
    if len(designs) != 760 or len(set(d['label'] for d in designs)) != 760 or len(networks) != 80:
        raise ValueError('Incomplete matrix')
    if any(C.sha(C.ROOT/f) != h for f,h in provenance.items()):
        raise ValueError('Code changed during freeze')
    C.dump(FREEZE, dict(**receipt, end=time.time(), designs=designs, networks=networks))
    C.dump(OUT/'seal.json', dict(sha256=C.sha(FREEZE), timestamp=time.time()))


if __name__ == '__main__':
    prepare()
