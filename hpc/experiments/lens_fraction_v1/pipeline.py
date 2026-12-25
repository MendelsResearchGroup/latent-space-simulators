"""Matched one-step edits at increasing fractions of eligible nodes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch
from hpc.experiments.lens_transfer_v1 import design as T
from hpc.experiments.lens_reference_grad_v1.design import C, parent, physical, read

CODE = Path(__file__).resolve().parent
P = read(CODE/'protocol.json')
OUT = C.ROOT/'notebooks/results'/P['job']
PAIR = OUT.parent/P['parent']
FREEZE = OUT/'freeze.json'
WORKERS = P['workers']


def status(stage, **details):
    row = dict(stage=stage, time=time.time(), pid=os.getpid(), **details)
    C.dump(OUT/'status.json',row)
    print(row,flush=True)


def edits(name, net, previous, direction):
    info = physical.read_network(net['source'],net['index'])
    path = parent.OUT/'gradients'/f'{name}.npz'
    free = np.asarray(net['free'])
    if (physical.verification_info(info)!=net['verification']
            or info['source_network_sha256']!=net['original']
            or C.sha(path)!=net['gradient']
            or not np.array_equal(free,np.flatnonzero(~info['fixed']))):
        raise ValueError(f'Input mismatch {name}')
    with np.load(path) as data:
        gradient = np.einsum('d,dni->ni',direction,data['Jx0'])
    scores = np.linalg.norm(gradient[free],axis=1)
    ranked = free[np.argsort(-scores,kind='stable')]
    radius = .05*info['mean_rest']
    if not np.isfinite(scores).all() or scores.max()<=0:
        raise ValueError(f'Invalid gradient {name}')
    vectors = radius*gradient[ranked]/scores.max()
    first = int(np.ceil(.05*len(free)))
    if (previous['status']!='frozen' or previous['scale']!=1.
            or previous['sites']!=ranked[:first].tolist()):
        raise ValueError(f'5% baseline mismatch {name}')
    np.testing.assert_allclose(vectors[:first],previous['delta'],atol=1.e-12,rtol=0)
    rows = []
    for pct in P['new_percent']:
        count = (pct*len(free)+99)//100
        sites,step = ranked[:count],vectors[:count]
        move,attempts,ok = T.propose(info,sites,np.zeros_like(step),step,3)
        row = T.export(info,name,f'f{pct}',sites,move,[attempts],ok,radius)
        row.update(percent=pct,eligible=len(free),selected=count,
                   l2_mean_rest=float(np.linalg.norm(move)/info['mean_rest']),
                   first_order_gain=float(np.sum(gradient[sites]*move)))
        if ok and (row['first_order_gain']<=0 or row['scale']>1.+1.e-10):
            raise ValueError(row['label'])
        rows.append(row)
    return rows


def prepare():
    torch.set_num_threads(1)
    if FREEZE.exists() or (OUT/'physics').exists():
        raise FileExistsError(OUT)
    if C.sha(PAIR/'freeze.json')!=read(PAIR/'seal.json')['sha256'] or C.sha(PAIR/'freeze.json')!=P['parent_freeze_sha256']:
        raise ValueError('Parent seal mismatch')
    base = read(PAIR/'freeze.json')
    direction = np.array(base['direction'])
    difference = np.array(base['difference'])
    np.testing.assert_allclose(direction,difference/np.linalg.norm(difference),rtol=0,atol=1e-13)
    if (base['high'],base['low'])!=(73,70) or C.sha(C.ROOT/parent.P['checkpoint'])!=base['checkpoint']:
        raise ValueError('Model or calibration pair changed')
    targets = base['networks']
    previous = {r['name']:r for r in base['designs']}
    names = {f'{s}_{i:05d}' for s in ('node_low','stiffness_low') for i in range(80,120)}
    if set(targets)!=names or set(previous)!=names:
        raise ValueError('Original cohort changed')
    files = [CODE/'protocol.json',CODE/'pipeline.py',CODE/'collect.py',Path(T.__file__),
             C.ROOT/parent.P['checkpoint'],C.ROOT/'hpc/experiments/mini_temperature200_rc40_early/run_physical.py',
             *[PAIR/f for f in ('freeze.json','seal.json','verification.json','changes.csv','summary.json')]]
    inputs = dict(base['code'])
    for f in files:
        inputs[str(f.relative_to(C.ROOT))] = C.sha(f)
    for f,digest in inputs.items():
        C.J.checked(C.ROOT/f,digest)
    receipt = dict(job=P['job'],code=inputs,checkpoint=base['checkpoint'],host=platform.node(),
                   python=sys.executable,torch=torch.__version__,workers=WORKERS,pid=os.getpid(),
                   direction=direction.tolist(),start=time.time(),lammps=C.sha(C.LMP))
    C.dump(OUT/'protocol_receipt.json',receipt)
    C.J.load_split('forty','evaluation')
    designs = []
    with patch.object(T,'OUT',OUT),ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = [pool.submit(edits,n,t,previous[n],direction) for n,t in targets.items()]
        for job in jobs:
            designs.extend(job.result())
            if len(designs)%40==0:
                status('designing',prepared=len(designs))
    expected = {f'{n}_f{p}' for n in names for p in (10,20,50,100)}
    if len(designs)!=320 or {d['label'] for d in designs}!=expected:
        raise ValueError('Incomplete matrix')
    C.dump(FREEZE,dict(**receipt,networks=targets,designs=designs,end=time.time()))
    C.dump(OUT/'seal.json',dict(sha256=C.sha(FREEZE),timestamp=time.time()))


def verify():
    batch = read(FREEZE)
    digest = C.sha(FREEZE)
    if digest!=read(OUT/'seal.json')['sha256'] or C.sha(C.LMP)!=batch['lammps']:
        raise ValueError('Design seal or simulator changed')
    for f,h in batch['code'].items():
        C.J.checked(C.ROOT/f,h)
    pending = [d for d in batch['designs'] if d['status']=='frozen']
    for d in pending:
        path = OUT/'physics'/d['label']
        C.J.checked(path/'network.lmp',d['graph'])
        C.J.checked(path/'in.compression',d['script'])
    receipt = dict(freeze=digest,host=platform.node(),python=sys.executable,start=time.time(),
                   pid=os.getpid(),workers=WORKERS,lammps=batch['lammps'],
                   counts=dict(Counter(d['status'] for d in batch['designs'])))
    C.dump(OUT/'launch.json',receipt)
    status('verifying',counts=receipt['counts'])

    def run(d):
        label = d['label']
        dest = OUT/'results'/f'{label}.json'
        if dest.exists():
            row = read(dest)
            if row['freeze']!=digest or row['label']!=label:
                raise ValueError(label)
            return row
        info = dict(batch['networks'][d['name']]['verification'],
                    network_sha256=d['graph'],script_sha256=d['script'])
        try:
            result = physical.verify(OUT/'physics'/label,info)
        except (RuntimeError,OSError,ValueError,subprocess.TimeoutExpired) as error:
            result = dict(valid=False,status='failed',error=f'{type(error).__name__}: {error}',
                          network_sha256=d['graph'],script_sha256=d['script'])
        row = dict(**result,freeze=digest,label=label)
        C.dump(dest,row)
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for row in pool.map(run,pending):
            rows.append(row)
            if len(rows)%40==0:
                status('verifying',completed=len(rows),total=len(pending))
    C.dump(OUT/'verification.json',dict(**receipt,end=time.time(),rows=rows,
           valid=sum(r['valid'] for r in rows),total=len(rows)))


def main():
    if not FREEZE.exists():
        status('preparing')
        prepare()
    if not (OUT/'verification.json').exists():
        verify()
    status('collecting')
    from . import collect
    collect.main()
    entry = (OUT/'index_entry.md').read_text().strip()
    index = C.ROOT/'notebooks/latent_space/experiment_results_index.md'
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
