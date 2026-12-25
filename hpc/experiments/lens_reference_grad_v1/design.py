"""Separate encoder gradients while matching the original displacement budget."""
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from hpc.experiments.lens_local_cv_v1 import design as parent, physical
from hpc.experiments.paper_jepa_lowt_engineering_v1 import common as C

CODE = Path(__file__).resolve().parent
OUT = C.ROOT / 'notebooks/results/lens_reference_grad_v1'
FREEZE = OUT/'freeze.json'
BRANCHES = ('full','detached','reference')
OBJECTIVES = ('within','between')


def read(path):
    return json.loads(path.read_text())


def components(name, original):
    path = OUT/'gradients'/f'{name}.npz'
    meta = read(path.with_suffix('.json'))
    prior = parent.OUT/'gradients'/path.name
    if (C.sha(path)!=meta['npz_sha256'] or meta['parent_npz_sha256']!=original['gradient']
            or C.sha(prior)!=original['gradient'] or meta['forward_max_abs']>1.e-10):
        raise ValueError(name)
    with np.load(path) as f, np.load(prior) as p:
        full, motion = dict(p),dict(f)
    keys = ('Jx','Jx0','Jk','Jk0')
    ref = {**motion, **{k:motion['ref_'+k] for k in keys}}
    for k in keys:
        np.testing.assert_allclose(full[k], motion[k]+ref[k], atol=1.e-9, rtol=1.e-8)
    for k in ('tangent','between','pairs','k','z','z0'):
        np.testing.assert_array_equal(full[k],motion[k])
    return dict(full=full, detached=motion, reference=ref), meta


def plan(branches, free, objective, radius):
    proposals, stats = {}, {}
    for route, arrays in branches.items():
        stack = parent.projected(arrays,'x',objective)
        gradient = stack.mean(0)[free].ravel()
        if route=='full':
            total = gradient
        ratio = np.linalg.norm(gradient)/np.linalg.norm(total)
        stats[route] = dict(norm_ratio=ratio, projection=float(gradient@total/(total@total)))
        if ratio > 1.e-10:
            sites, vectors = parent.groups(arrays,free,'x',objective,radius,0)
            proposals[route] = (sites[objective],vectors)
            stats[route]['overlap'] = len(set(sites[objective]) & set(proposals['full'][0]))/len(sites[objective])
    return proposals, stats


def geometry(info, proposals, cap):
    failures = []
    for factor in (1.,.5,.25):
        if factor > cap:
            continue
        for route,(sites,vec) in proposals.items():
            if route=='full' and factor==cap:
                continue  # Original arm was already certified at this radius.
            for sign in (-1,1):
                ok,reason = parent.GEOMETRY.feasible_fixed_sides(info,list(zip(sites,sign*factor*vec)))
                if not ok:
                    failures.append([factor,route,sign,reason])
        if not failures or failures[-1][0]!=factor:
            return factor, failures
    return 0., failures


def prepare_one(name, original, inherited):
    info = physical.read_network(original['source'],original['index'])
    free = np.flatnonzero(~np.asarray(info['fixed'],bool))
    if (info['source_network_sha256'] != original['original'] or free.tolist()!=original['free']
            or physical.verification_info(info)!=original['verification']):
        raise ValueError(f'Parent input mismatch {name}')
    branches, meta = components(name,original)
    designs, stats = [], {}
    for obj in OBJECTIVES:
        proposals, stats[obj] = plan(branches,free,obj,.05*info['mean_rest'])
        old = inherited[name,obj]
        sites, vectors = proposals['full']
        if old['sites'] != sites.tolist():
            raise ValueError(f'Parent ranking mismatch {name} {obj}')
        cap = old['scale']
        np.testing.assert_allclose(cap*vectors,old['delta'],rtol=1.e-4,atol=1.e-6)
        scale, failures = geometry(info, proposals, cap)
        stats[obj].update(cap=cap,scale=scale,failed_checks=failures)
        for route in BRANCHES:
            for sign in (-1,1):
                label = f'{name}_{obj}_{route}_{sign:+d}'
                row = dict(name=name,label=label,objective=obj,route=route,sign=sign,scale=scale)
                if route not in proposals:
                    row.update(status='zero_gradient')
                elif not scale:
                    row.update(status='geometry_failed')
                else:
                    sites, vectors = proposals[route]
                    delta = sign*scale*vectors
                    row.update(sites=sites.tolist(),delta=delta.tolist())
                    if route=='full' and scale==cap:
                        row.update(status='reuse',delta=(sign*np.asarray(old['delta'])).tolist())
                    else:
                        dx = np.zeros_like(info['atoms'])
                        dx[sites] = delta
                        paths = physical.export(info,OUT/'physics'/label,dx,np.zeros(len(info['bonds'])))
                        row.update(status='frozen',graph=paths['network_sha256'],script=paths['script_sha256'])
                designs.append(row)
    return name, designs, dict(stats=stats,gradient=meta['npz_sha256'], gradient_source=meta['script_sha256'],
                             receipt=C.sha(OUT/'gradients'/f'{name}.json'), verification=original['verification'])


def prepare():
    torch.set_num_threads(1)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    data = read(parent.FREEZE)
    if C.sha(parent.FREEZE)!='522dcb04a2210d67a3bbea780533d1d61f0772fc35dd43e96fc71ce5aa3f4433':
        raise ValueError('Parent freeze changed')
    inputs = {**data['code'],**{str(f.relative_to(C.ROOT)):C.sha(f) for f in
              (CODE/'design.py',CODE/'protocol.json',CODE/'gradients.py',parent.FREEZE,
               parent.OUT/'contrasts.csv',C.OUT/'frozen_designs.json')}}
    if any(C.sha(C.ROOT/f)!=h for f,h in inputs.items()):
        raise ValueError('Parent source mismatch')
    receipt = dict(code=inputs, host=platform.node(),python=sys.executable,pid=os.getpid(),start=time.time(),
                   checkpoint=data['checkpoint'])
    C.dump(OUT/'protocol_receipt.json',receipt)
    inherited = {(r['name'],r['arm']):r for r in data['designs']
                 if r['edit']=='x' and r['arm'] in OBJECTIVES and r['sign']==1}
    for i in C.IDS:
        old = read(C.OUT/'rankings'/f'network_{i:05d}.json')
        for obj in OBJECTIVES:
            factor = old['geometry_factors'][obj]
            inherited[f'node_low_{i:05d}',obj] = dict(scale=factor,sites=old['selected'][obj],
                delta=old['radius']*factor*np.asarray(old['vectors'][obj]))
    C.J.load_split('forty','evaluation')
    networks, designs = {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(prepare_one,n,info,inherited) for n,info in data['networks'].items()]
        for job in jobs:
            name, rows, receipt_net = job.result()
            networks[name] = receipt_net
            designs.extend(rows)
            print(name,len(designs),flush=True)
    if len(designs)!=960 or len({d['label'] for d in designs})!=960:
        raise ValueError('Incomplete design set')
    if any(C.sha(C.ROOT/f)!=h for f,h in inputs.items()):
        raise ValueError('Preparation inputs changed')
    C.dump(FREEZE,dict(**receipt,networks=networks,designs=designs,end=time.time()))
    C.dump(OUT/'seal.json',dict(sha256=C.sha(FREEZE),timestamp=time.time()))


if __name__=='__main__':
    prepare()
