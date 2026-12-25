"""Large, matched single and repeated LENS edits with final-only physics."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch
from hpc.experiments.lens_fraction_v1 import pipeline as F
from hpc.experiments.lens_reference_grad_v1.design import C, parent, physical, read
from hpc.experiments.lens_transfer_v1 import design as T

CODE = Path(__file__).resolve().parent
P = read(CODE/'protocol.json')
OUT = F.OUT.parent/P['job']
FREEZE = OUT/'freeze.json'


def status(stage, **details):
    row = dict(stage=stage,time=time.time(),pid=os.getpid(),**details)
    C.dump(OUT/'status.json',row)
    print(row,flush=True)


def blocked(info, sites, old, candidate):
    mask = np.zeros(len(info['atoms']),dtype=bool)
    for key,base in [('physical_planar',info['atoms']),
                     ('model_planar',info['ref'].reference_context_positions[:,:2].numpy())]:
        final = base.copy()
        final[sites] += candidate
        mask |= info[key].blocked_nodes(base,final)
        if old.any():
            start = base.copy()
            start[sites] += old
            mask |= info[key].blocked_nodes(start,final)
    return mask[sites]


def advance(info,sites,old,step):
    attempts = []
    for j in range(5):
        factor = 2.**(-j)
        delta = step*factor
        for repair in range(5):
            if not delta.any():
                break
            move,log,ok = T.propose(info,sites,old,delta,1)
            reason = log[0][1]
            entry = dict(factor=factor,reason=reason,repair=repair)
            attempts.append(entry)
            if ok:
                return move,attempts,True
            if 'planar' not in reason or repair==4:
                break
            stop = blocked(info,sites,old,old+delta) & (np.linalg.norm(delta,axis=1)>0)
            if not stop.any():
                break
            entry['held'] = sites[stop].tolist()
            delta[stop] = 0.
    return old,attempts,False


def edits(name,net,prior,direction):
    info = physical.read_network(net['source'],net['index'])
    path = parent.OUT/'gradients'/f'{name}.npz'
    free = np.asarray(net['free'])
    if (physical.verification_info(info)!=net['verification'] or info['source_network_sha256']!=net['original']
            or not np.array_equal(free,np.flatnonzero(~info['fixed'])) or C.sha(path)!=net['gradient']):
        raise ValueError(name)
    with np.load(path) as arrays:
        grad = np.einsum('d,dni->ni',direction,arrays['Jx0'])
    ranks = free[np.argsort(-np.linalg.norm(grad[free],axis=1),kind='stable')]
    radius = P['increment']*info['mean_rest']
    rows = []
    for pct in P['percent']:
        sites = ranks[:(len(ranks)*pct+99)//100]
        original = prior[name,f'f{pct}']
        first = T.scaled(grad[sites],radius)
        zero = np.zeros_like(first)
        if original['sites']!=sites.tolist() or original['status']!='frozen' or original['reduced']:
            raise ValueError('Baseline identity mismatch '+name)
        np.testing.assert_allclose(first,original['delta'],atol=1.e-12,rtol=0)
        exact = T.regradient(info,sites,zero,direction)
        np.testing.assert_allclose(T.scaled(exact,radius),first,atol=1.e-8,rtol=1.e-6)
        current = zero
        history = []
        feasible = True
        for n in range(1,max(P['steps'])+1):
            if feasible:
                step = first if n==1 else T.scaled(T.regradient(info,sites,current,direction),radius)
                current,log,feasible = advance(info,sites,current,step)
                history.append(log)
                if n==1 and (not feasible or not np.array_equal(current,first)):
                    raise ValueError('Initial edit mismatch '+name)
            if n not in P['steps']:
                continue
            single,attempts,ok = advance(info,sites,zero,n*first)
            for mode,move,logs,valid in [('single',single,[attempts],ok),('iter',current,history.copy(),feasible)]:
                arm = f'f{pct}_{mode}{n}'
                row = T.export(info,name,arm,sites,move,logs,valid,n*radius)
                row.update(percent=pct,mode=mode,steps=n,eligible=len(free),selected=len(sites),
                           max_displacement_fraction=float(n*P['increment']*row['scale']),
                           local_repairs=sum('held' in a for trial in logs for a in trial),
                           completed_steps=len(logs)-int(not valid))
                if not valid:
                    row['failure'] = f'no feasible step at {len(logs)}'
                if row['scale']>1.+1e-10:
                    raise ValueError(row['label'])
                rows.append(row)
    return rows


def prepare():
    torch.set_num_threads(1)
    if FREEZE.exists() or (OUT/'physics').exists():
        raise FileExistsError(OUT)
    C.J.checked(F.FREEZE,P['parent_freeze_sha256'])
    if read(F.OUT/'seal.json')['sha256']!=P['parent_freeze_sha256']:
        raise ValueError('Parent seal')
    base = read(F.FREEZE)
    direction = np.array(base['direction'])
    targets = base['networks']
    prior = {(d['name'],d['arm']):d for d in base['designs']}
    names = {f'{s}_{i:05d}' for s in ('node_low','stiffness_low') for i in range(80,120)}
    if set(targets)!=names or base['checkpoint']!=C.sha(C.ROOT/parent.P['checkpoint']):
        raise ValueError('Cohort or checkpoint')
    code = dict(base['code'])
    for path in [CODE/'pipeline.py',CODE/'protocol.json',F.FREEZE,F.OUT/'seal.json',F.OUT/'summary.json',
                 F.OUT/'changes.csv',F.OUT/'verification.json',Path(C.J.__file__),Path(C.J.SPATIAL.__file__)]:
        code[str(path.relative_to(C.ROOT))] = C.sha(path)
    for path,h in code.items():
        C.J.checked(C.ROOT/path,h)
    receipt = dict(code=code,host=platform.node(),python=sys.executable,pid=os.getpid(),start=time.time(),
                   torch=torch.__version__,job=P['job'],workers=P['workers'],lammps=C.sha(C.LMP),
                   checkpoint=base['checkpoint'],direction=direction.tolist())
    C.dump(OUT/'protocol_receipt.json',receipt)
    C.model_bundle()
    C.J.load_split('forty','evaluation')
    designs = []
    with patch.object(T,'OUT',OUT),ThreadPoolExecutor(max_workers=P['workers']) as pool:
        jobs = [pool.submit(edits,n,net,prior,direction) for n,net in targets.items()]
        for job in jobs:
            designs.extend(job.result())
            if len(designs)%60==0:
                status('designing',prepared=len(designs))
    expected = {f'{n}_f{p}_{m}{s}' for n in names for p in (50,100) for m in ('single','iter') for s in (3,6,10)}
    if len(designs)!=960 or {r['label'] for r in designs}!=expected:
        raise ValueError('Incomplete matrix')
    C.dump(FREEZE,dict(**receipt,networks=targets,designs=designs,end=time.time()))
    C.dump(OUT/'seal.json',dict(sha256=C.sha(FREEZE),timestamp=time.time()))


def main():
    if not FREEZE.exists():
        status('preparing')
        prepare()
    if not (OUT/'verification.json').exists():
        with patch.multiple(F,OUT=OUT,FREEZE=FREEZE,WORKERS=P['workers'],status=status):
            F.verify()
    status('collecting')
    from . import collect
    collect.main()
    index = C.ROOT/'notebooks/latent_space/experiment_results_index.md'
    entry = (OUT/'index_entry.md').read_text().strip()
    if entry not in index.read_text():
        with index.open('a') as stream:
            stream.write('\n\n'+entry+'\n')
    status('completed',report=str(OUT/'report.md'))


if __name__=='__main__':
    try:
        main()
    except Exception:
        status('failed',error=traceback.format_exc())
        raise
