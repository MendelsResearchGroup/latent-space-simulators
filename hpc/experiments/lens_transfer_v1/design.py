"""Freeze one common static transfer experiment. Never consult simulated outcomes here."""
from concurrent.futures import ThreadPoolExecutor
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hpc.experiments.lens_reference_grad_v1.design import C, parent, physical, read
from hpc.experiments.lens_reference_grad_v1 import verify

CODE = Path(__file__).resolve().parent
OUT = C.ROOT/'notebooks/results/lens_transfer_v1'
PAIR = OUT.parent/'lens_pair_v1'
FREEZE = OUT/'freeze.json'


def scaled(g, radius):
    length = np.linalg.norm(g,axis=1).max()
    if not np.isfinite(length) or length<=0:
        raise ValueError('Undefined position gradient')
    return g*(radius/length)


def propose(info, sites, previous, step, levels):
    attempts = []
    for j in range(levels):
        factor = 2.**(-j)
        move = previous + factor*step
        ok, reason = parent.GEOMETRY.feasible_fixed_sides(info,list(zip(sites,move)))
        if ok and previous.any():
            for key,base in [('physical_planar',info['atoms']),
                             ('model_planar',info['ref'].reference_context_positions[:,:2].numpy())]:
                initial, final = base.copy(), base.copy()
                initial[sites] += previous
                final[sites] += move
                if info[key].blocked_nodes(initial,final).any():
                    ok, reason = False, key+'_increment'
                    break
        attempts.append([factor,reason])
        if ok:
            return move, attempts, True
    return previous, attempts, False


def export(info,name,arm,sites,move,attempts,ok,budget):
    label = name+'_'+arm
    scale = float(np.max(np.linalg.norm(move,axis=1))/budget)
    row = dict(name=name,label=label,arm=arm,sites=sites.tolist(),delta=move.tolist(),
               attempts=attempts,scale=scale,reduced=any(len(a)>1 for a in attempts))
    if not ok:
        return dict(row,status='geometry_failed')
    dx = np.zeros_like(info['atoms'])
    dx[sites] = move
    folder = OUT/'physics'/label
    hashes = physical.export(info,folder,dx,np.zeros(len(info['bonds'])))
    lines = (folder/'network.lmp').read_text().splitlines(keepends=True)
    actual,_ = C.original_atoms(lines,len(dx))
    np.testing.assert_allclose(actual,info['atoms']+dx,atol=5.1e-11,rtol=0)
    coeff,bonds = C.parse_lammps_data(lines)
    if bonds!=info['bonds'] or any(coeff[t][1]!=info['coeff'][t][1] for t in coeff):
        raise ValueError('Unexpected connectivity or K change')
    return dict(row,status='frozen',graph=hashes['network_sha256'],script=hashes['script_sha256'])


def regradient(info,sites,move,direction):
    dx = np.zeros_like(info['atoms'])
    dx[sites] = move
    x = torch.tensor(dx,dtype=torch.float64,requires_grad=True)
    z = C.conditional_latent(info,x,0)
    g, = torch.autograd.grad(z.dot(torch.as_tensor(direction,dtype=x.dtype)),x)
    return g.detach().numpy()[sites]


def prepare_one(name,original,prior,directions):
    info = physical.read_network(original['source'],original['index'])
    path = parent.OUT/'gradients'/f'{name}.npz'
    if (original['gradient']!=C.sha(path) or physical.verification_info(info)!=original['verification']
            or original['original']!=info['source_network_sha256']):
        raise ValueError(name)
    with np.load(path) as data:
        jac = data['Jx0']
    free = np.asarray(original['free'])
    count = int(np.ceil(.05*len(free)))
    radius = .05*info['mean_rest']
    designs = []
    for arm,d in directions.items():
        g = np.einsum('d,dni->ni',d,jac)
        sites = free[np.argsort(-np.linalg.norm(g[free],axis=1),kind='stable')[:count]]
        step = scaled(g[sites],radius)
        if arm=='node1':
            if prior['name']!=name or prior['sites']!=sites.tolist() or prior['scale']!=1.:
                raise ValueError(name)
            np.testing.assert_allclose(step,prior['delta'],atol=1.e-12,rtol=0)
            designs.append(dict(prior,label=name+'_node1',arm=arm,status='reuse',reduced=False))
            continue
        move, log, ok = propose(info,sites,np.zeros_like(step),step,3)
        designs.append(export(info,name,arm,sites,move,[log],ok,radius))

    # Reconstruct the first step from the ML-only direction, never from a score.
    sites = np.asarray(prior['sites'])
    direction = directions['node1']
    first = scaled(np.einsum('d,dni->ni',direction,jac)[sites],radius)
    exact = regradient(info,sites,np.zeros_like(first),direction)
    np.testing.assert_allclose(scaled(exact,radius),first,atol=1.e-8,rtol=1.e-6)
    move = first.copy()
    history = [[[1.,'valid']]]
    ok = True
    for t in range(2,7):
        if ok:
            step = scaled(regradient(info,sites,move,direction),radius)
            move, log, ok = propose(info,sites,move,step,5)
            history.append(log)
        if t in (3,6):
            designs.append(export(info,name,'iter'+str(t),sites,move,history.copy(),ok,t*radius))
            dose, log, valid = propose(info,sites,np.zeros_like(first),t*first,5)
            designs.append(export(info,name,'dose'+str(t),sites,dose,[log],valid,t*radius))
    return designs


def prepare():
    torch.set_num_threads(1)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    base = read(parent.FREEZE)
    pairs = read(PAIR/'freeze.json')
    directions = read(OUT/'directions.json')['directions']
    if (C.sha(PAIR/'freeze.json')!=read(PAIR/'seal.json')['sha256']
            or C.sha(parent.FREEZE)!=read(parent.OUT/'seal.json')['sha256']
            or len(directions)!=22 or directions['node1']!=pairs['direction']
            or C.sha(OUT/'directions.json')!='7cef6c71b7ab1f2696215fc60a4022954685ad979dcacb9bfb2d2f27a4151d12'):
        raise ValueError('Invalid parent identity')
    old = {d['name']:d for d in pairs['designs']}
    inputs = dict(base['code'])
    files = [CODE/f for f in ('protocol.json','directions.py','design.py','collect.py','pipeline.py','manuscript.py','writing.md')]
    files += [Path(verify.__file__),parent.FREEZE,OUT/'directions.json',PAIR/'freeze.json',PAIR/'changes.csv',
              PAIR/'summary.json',PAIR/'verification.json',C.ROOT/parent.P['checkpoint']]
    for f in files:
        inputs[str(f.relative_to(C.ROOT))] = C.sha(f)
    if any(C.sha(C.ROOT/f)!=h for f,h in inputs.items()):
        raise ValueError('Source changed')
    receipt = dict(code=inputs,host=platform.node(),python=sys.executable,pid=os.getpid(),
                   checkpoint=base['checkpoint'],start=time.time(),directions=directions)
    C.dump(OUT/'protocol_receipt.json',receipt)
    C.J.load_split('forty','evaluation')
    C.model_bundle()
    targets = base['networks']
    designs = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(prepare_one,n,t,old[n],directions) for n,t in targets.items()]
        for job in jobs:
            rows = job.result()
            designs.extend(rows)
            print('prepared',rows[0]['name'],len(designs),flush=True)
    if len(designs)!=2080 or len({d['label'] for d in designs})!=2080:
        raise ValueError('Incomplete matrix')
    if any(C.sha(C.ROOT/f)!=h for f,h in inputs.items()):
        raise ValueError('Changed inputs during preparation')
    C.dump(FREEZE,dict(**receipt,networks=targets,designs=designs,end=time.time()))
    C.dump(OUT/'seal.json',dict(sha256=C.sha(FREEZE),timestamp=time.time()))
