"""Each frozen LENS encoder individually guides and chooses its own final edits."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import platform
import sys
import time

import numpy as np
import torch
from hpc.experiments.lens_high_goal_v1 import run as ref
from hpc.experiments.lens_high_goal_v1.run import C, pilot, wide, read, dump, PositionUpdate
from .report import write_report

OUT = ref.ROOT / 'lens_high_single_v1'
PARENT = ref.OUT / 'manifest.json'
MODELS = {}
ORIGINALS = {}
LIMITS = {}
RULE = """Matched single-model control for lens_high_goal_v1. Each of seeds 123,456,1024,2048
is a separate search from the untouched original using only that AE and its own
response-calibrated 73-to-70 axis. Inherit parent split, geometry, update rules,
normalization, 90-step cosine schedule, K constraints and verification. Only
one scaled projection gain, so the disagreement term vanishes. Reproduce the
number of iterations available on each parent time-limited path. Other paths
get 90 steps with their own geometry termination. Select highest feasible score
over paths/steps, earliest tie in parent order. Seal before LAMMPS. No simulator
feedback or best-seed selection. Development data only."""


def evaluate(info, x, k):
    values, grads = ref.evaluate(info, x, k)
    return values.item(), grads[0]


def path(seed, name, arm, method, rate):
    ref.MODELS[:] = [MODELS[seed]]
    info = ref.NETWORKS[name]
    x = np.zeros_like(info['atoms'])
    initial = info['k']
    k = initial.copy()
    free = np.flatnonzero(~info['fixed'])
    length = float(info['mean_rest'])
    base,grad = ORIGINALS[seed,name]
    scale = np.sqrt(np.sum((grad[:x.size].reshape(-1,2)[free]*length)**2)
                    + np.sum((grad[x.size:]*initial.mean())**2))
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('Undefined scaling')
    adam_x = PositionUpdate(x,free,100,'adam',1.)
    adam_k = PositionUpdate(k[:,None],np.arange(len(k)),100,'adam',1.)
    limit = LIMITS[name,arm,method]
    trace = []
    reason = 'matched_time' if limit < ref.STEPS else 'budget'
    best = {}
    for step in range(1, limit+1):
        scaled = grad/scale
        gx, gk = scaled[:x.size].reshape(x.shape), scaled[x.size:]
        gk -= gk.mean()
        decay = .55+.45*np.cos(np.pi*(step-1)/(ref.STEPS-1))
        geom = {}
        if arm != 'springs':
            if method=='adam':
                move = adam_x.step(gx)
            else:
                move = np.zeros_like(x)
                move[free] = ref.normalized(gx[free],method)
            x,geom = wide.geometry.advance(info,x,move*(rate*length*decay),'standard')
            if not geom['success'] and arm=='positions':
                reason='blocked'
                break
        if arm != 'positions':
            dk = adam_k.step(gk[:,None]) if method=='adam' else ref.normalized(gk[:,None],method)
            k = ref.spring_projection(initial,k,dk[:,0],.008*initial.mean()*decay)
        value,grad = evaluate(info,x,k)
        score = float((value-base)/scale)
        trace.append(dict(score=score,geom=geom))
        if not best or score>best['score']:
            best = dict(score=score,iteration=step,path=method,rate=rate if arm!='springs' else 0.,
                        delta=x.copy(),k=k.copy())
    return dict(method=method,limit=limit,end=reason,trace=trace),best


def endpoint(folder, seed, name, arm, futures):
    info = ref.NETWORKS[name]
    records = [f.result() for f in futures]
    history = [h for h,_ in records]
    candidates = [b for _,b in records if b]
    label = arm+'_'+name
    row = dict(name=name,label=label,method=arm,source=info['source'],index=info['index'],
               seed=seed,percent=100,steps=ref.STEPS,history=history,
               verification=wide.physical.verification_info(info))
    if not candidates:
        return dict(row,status='geometry_failed',failure='No scored iterate',iteration=0,path='none',rate=0.)
    chosen = max(candidates,key=lambda b:b['score'])
    x,k = chosen.pop('delta'),chosen.pop('k')
    if np.any(x[info['fixed']]) or (arm=='springs' and np.any(x)) or (arm=='positions' and not np.array_equal(k,info['k'])):
        raise ValueError('Invalid edit')
    return dict(row,**chosen,delta=x.tolist(),k=k.tolist(),status='frozen',
                **wide.export(folder/'physics'/label,info,x,k))


def prepare():
    C.J.checked(PARENT,'51a9d690764767f94fb985006f192c11f38154d82cb31a0e810c2f57b4ffd2be')
    parent = read(PARENT)
    for rel,digest in parent['code'].items():
        C.J.checked(C.ROOT/rel,digest)
    C.J.checked(C.LMP,parent['lammps'])
    for spec in parent['models']:
        seed = spec['receipt']['seed']
        pair = pilot.model(seed,'edge')
        if pair[1] != spec['receipt'] or pair[1]['masked_training']:
            raise ValueError('Frozen model mismatch')
        MODELS[seed] = (pair,torch.tensor(spec['axis'],dtype=torch.float64))
    if tuple(MODELS)!=ref.SEEDS:
        raise ValueError('Incomplete seed set')
    receipts = []
    for rank,names in enumerate(parent['names'],1):
        source = ref.OUT/f'rank{rank:02d}'
        seal = read(source/'seal.json')['sha256']
        C.J.checked(source/'freeze.json',seal)
        receipts.append(seal)
        block = read(source/'freeze.json')
        if block['manifest']!=C.sha(PARENT):
            raise ValueError('Wrong ensemble manifest')
        for design in block['designs']:
            for h in design['history']:
                key = design['name'],design['method'],h['method']
                if key in LIMITS or key[0] not in names:
                    raise ValueError('Mismatched treatment')
                LIMITS[key] = len(h['trace']) if h['end']=='time' else ref.STEPS
    if len(LIMITS)!=180:
        raise ValueError('Incomplete budget')
    code = {}
    for f in Path(__file__).parent.glob('*.py'):
        code[f.name] = C.sha(f)
        (OUT/f.name).write_bytes(f.read_bytes())
    dump(OUT/'manifest.json',dict(rule=RULE,parent=parent,parent_sha256=C.sha(PARENT),receipts=receipts,
         limits={str(k):v for k,v in LIMITS.items()},code=code,started=time.time(),pid=os.getpid(),
         host=platform.node(),python=sys.executable,torch=torch.__version__,workers=[12,2]))
    print(time.ctime(),'loading frozen originals',flush=True)
    C.J.checked(pilot.MOTION,'c8a43e88a05b87d43fbbb530437f8ac4701ebd567c2eae730c3eee9529259511')
    prior = read(pilot.MOTION)
    for group in parent['names']:
        for name in group:
            src,idx = name.rsplit('_',1)
            info,_ = pilot.original(src,int(idx),prior)
            ref.NETWORKS[name] = info
            for seed in MODELS:
                ref.MODELS[:] = [MODELS[seed]]
                ORIGINALS[seed,name] = evaluate(info,np.zeros_like(info['atoms']),info['k'])
    C.J.load_split.cache_clear()
    return parent['names']


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=False)
    groups = prepare()
    base = pilot.dense.parent_rows()
    cumulative = []
    print(time.ctime(),'loaded 20 original networks',flush=True)
    with ProcessPoolExecutor(12,mp_context=get_context('fork')) as pool, \
         ProcessPoolExecutor(2,mp_context=get_context('fork')) as physics:
        physics.submit(os.getpid).result()
        for seed in ref.SEEDS:
            pending = {}
            for rank,group in enumerate(groups,1):
                pending[rank] = [(n,a,[pool.submit(path,seed,n,a,m,r) for m,r in ref.PATHS])
                                 for a in ('positions','joint','springs') for n in group]
            for rank,batch in pending.items():
                folder = OUT/f's{seed}'/f'rank{rank:02d}'
                designs = [endpoint(folder,seed,n,a,fs) for n,a,fs in batch]
                dump(folder/'freeze.json',dict(manifest=C.sha(OUT/'manifest.json'),designs=designs,
                    sealed_at=time.time(),lammps_sha256=C.sha(C.LMP)))
                digest = C.sha(folder/'freeze.json')
                dump(folder/'seal.json',dict(sha256=digest,time=time.time()))
                print(time.ctime(),seed,rank,'sealed',digest,flush=True)
                rows = ref.reverse.verify(folder,designs,digest,physics,base)
                for r,d in zip(rows,designs):
                    if r['label']!=d['label']:
                        raise ValueError('Verification order mismatch')
                    r.update(path=d['path'],iteration=d['iteration'])
                cumulative.extend(rows)
                write_report(OUT,cumulative)
                dump(OUT/'progress.json',dict(verified=len(cumulative),valid=sum(r['valid'] for r in cumulative),
                     time=time.time(),seed=seed,rank=rank))
                print(time.ctime(),seed,rank,'verified',len(cumulative),'/240',flush=True)
    if len(cumulative)!=240:
        raise ValueError('Incomplete search')
    dump(OUT/'completed.json',dict(time=time.time(),summary=C.sha(OUT/'summary.json'),pairs=C.sha(OUT/'paired.csv')))


if __name__=='__main__':
    main()
