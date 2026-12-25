"""Bounded 2D ensemble design and sealed verification, grouped by original rank."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import os, platform, sys, time
import numpy as np
import torch
from hpc.experiments.lens_adam_reverse_v1 import run as reverse
from hpc.experiments.lens_position_v1.run import C, pilot, wide, read, dump
from lss.engineering.position_updates import PositionUpdate
from .report import write_report

ROOT = C.ROOT/'notebooks/results'
OUT = ROOT/'lens_high_goal_v1'
SEEDS = (123,456,1024,2048)
ARMS = ('positions','springs','joint')
MODELS, NETWORKS = [], {}
PATHS = [('global',.05), ('clipped',.032), ('adam',.02)]
STEPS = 90
END = 1797873818
RULE = """Highest ten original p per low-T family. Original starts only. Mean frame-zero
node 73->70 projection gain across four 2D unmasked edge AEs, each scaled by its
original full free-node and K gradient in units of mean rest length and mean K.
Subtract 0.25 population SD of scaled gains. No p labels at inference. Each path
starts at the original. All free nodes, unchanged boundary, box and connectivity.
Standard geometry with local holds, rest lengths reset, blocked paths terminate
(position) or proceed with K only on that step (joint). K steps cap 0.008 times
original mean, project onto fixed total, K>=0 and +/-0.35 mean from each original.
Global max, 90th-percentile clipped and Adam, constant caps followed by cosine
decay to 10% over 90 steps. One highest scoring feasible iterate per arm and
original, earliest in declared path/step order on exact ties. No simulator feedback.
Fixed resource guard: each rank receives an equal share of remaining time up to
15 min before deadline, with 3 equal path windows per worker. At cutoff use only
already scored iterates. Record unstarted/truncated paths. Seal every batch before
verification. Same 1e-7 K seed 904298+ID boundary OLS10–50, box check and 51
geometry checks as pilot. Response-calibrated training-independent directions;
not autonomous estimates of p. Original train 0-19/40-59, validation 20-39,
calibration 60-79, development 80-119, final test unopened."""


def spring_projection(initial, k, direction, cap):
    # Euclidean projection onto a box intersected with a constant-sum plane.
    lo = np.maximum.reduce([np.zeros_like(k),initial-.35*initial.mean(),k-cap])
    hi = np.minimum(initial+.35*initial.mean(),k+cap)
    trial = k + cap*direction
    a, b = (trial-hi).min(), (trial-lo).max()
    for _ in range(52):
        mid = (a+b)/2
        if np.clip(trial-mid,lo,hi).sum() > initial.sum():
            a = mid
        else:
            b = mid
    new = np.clip(trial-(a+b)/2,lo,hi)
    if not np.isclose(new.sum(),initial.sum(),rtol=1e-11,atol=1e-11) or np.any(new<0):
        raise ValueError('Stiffness constraint violated')
    return new


def evaluate(info,x,k):
    dx = torch.from_numpy(x).requires_grad_()
    stiff = torch.from_numpy(k).requires_grad_()
    scores, grads = [], []
    for pair,axis in MODELS:
        with patch.object(C,'model_bundle',return_value=pair):
            dk = stiff-info['sim'][0].reference_context_edge_attr[:,3].double()
            value = C.conditional_latent(info,dx,0,dk).dot(axis)
            gx,gk = torch.autograd.grad(value,(dx,stiff))
        scores.append(value.item())
        grads.append(np.r_[gx.numpy().flatten(),gk.numpy()])
    if not np.isfinite(scores).all() or not np.isfinite(grads).all():
        raise ValueError('Nonfinite model output')
    return np.asarray(scores), np.stack(grads)


def normalized(g,method):
    norms = np.linalg.norm(g,axis=1,keepdims=True)
    scale = norms.max() if method=='global' else np.quantile(norms,.90)
    return g / np.maximum(norms,max(scale,1.e-20))


def design(folder,name,arm,cutoff):
    info = NETWORKS[name]
    free = np.flatnonzero(~info['fixed'])
    initial = info['k']
    zero = np.zeros_like(info['atoms'])
    length = float(info['mean_rest'])
    base,g0 = evaluate(info,zero,initial)
    scales = np.sqrt(np.sum((g0[:,:zero.size].reshape(4,-1,2)[:,free]*length)**2,axis=(1,2))
                     + np.sum((g0[:,zero.size:]*initial.mean())**2,axis=1))
    assert np.all(scales>0)
    best = -np.inf
    history = []
    start = time.time()
    for j,(method,rate) in enumerate(PATHS):
        stop = start + (cutoff-start)*(j+1)/len(PATHS)
        x,k = zero.copy(),initial.copy()
        values,grads = base,g0
        adam_x = PositionUpdate(zero,free,100,'adam',1.)
        adam_k = PositionUpdate(k[:,None],np.arange(len(k)),100,'adam',1.)
        trace = []
        reason = 'budget'
        for step in range(1,STEPS+1):
            if time.time()>=stop:
                reason='time'
                break
            gains = (values-base)/scales
            weight = (1-.25*(gains-gains.mean())/max(gains.std(),1.e-14))/(len(scales)*scales)
            grad = weight @ grads
            gx = grad[:zero.size].reshape(zero.shape)
            gk = grad[zero.size:]
            gk -= gk.mean()
            decay = .55+.45*np.cos(np.pi*(step-1)/(STEPS-1))
            geom = {}
            if arm!='springs':
                move = np.zeros_like(x)
                if method=='adam':
                    move = adam_x.step(gx)
                else:
                    move[free] = normalized(gx[free],method)
                x,geom = wide.geometry.advance(info,x,move*(rate*length*decay),'standard')
                if not geom['success'] and arm=='positions':
                    reason='blocked'
                    break
            if arm!='positions':
                direction = adam_k.step(gk[:,None]) if method=='adam' else normalized(gk[:,None],method)
                k = spring_projection(initial,k,direction[:,0],.008*initial.mean()*decay)
            values,grads = evaluate(info,x,k)
            gains = (values-base)/scales
            score = float(gains.mean()-.25*gains.std())
            trace.append(dict(score=score,geom=geom))
            if score>best:
                best=score
                chosen=(x.copy(),k.copy(),method,step,rate,gains.tolist())
        history.append(dict(method=method,end=reason,trace=trace))
    label=arm+'_'+name
    row = dict(name=name,label=label,method=arm,source=info['source'],index=info['index'],
               seed=list(SEEDS),percent=100,steps=STEPS,history=history,
               verification=wide.physical.verification_info(info))
    if not np.isfinite(best):
        return dict(row,status='geometry_failed',failure='No scored iterate',iteration=0,path='none',rate=0.)
    x,k,method,t,rate,gains = chosen
    if np.any(x[info['fixed']]) or (arm=='springs' and np.any(x)) or (arm=='positions' and not np.array_equal(k,initial)):
        raise ValueError('Unexpected edit')
    return dict(row,path=method,iteration=t,rate=rate if arm!='springs' else 0.,score=best,
                gains=gains,delta=x.tolist(),k=k.tolist(),status='frozen',
                **wide.export(folder/'physics'/label,info,x,k))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=False)
    cohort=ROOT/'lens_high_p_v1/cohorts.json'
    C.J.checked(cohort,'8b3b0777a5aaab3fc5d46ab8c07d2714e6ac00ab28cc45e9d0e51f4e42eacf7a')
    parent=ROOT/'lens_position_v1/manifest.json'
    C.J.checked(parent,'6bdcc93824c24b2ac8a4e2d75494f38809ea8a3cb77e0cf9044ec03dfb2c4819')
    code=read(parent)['code']
    for rel,h in code.items():
        C.J.checked(C.ROOT/rel,h)
    for f in [Path(__file__),Path(__file__).with_name('report.py'),Path(reverse.__file__)]:
        code[str(f.relative_to(C.ROOT))]=C.sha(f)
        (OUT/(f.parent.name+'_'+f.name)).write_bytes(f.read_bytes())
    models=[]
    for seed in SEEDS:
        pair=pilot.model(seed,'edge')
        f=ROOT/f'lens_edge_v1/edge_s{seed}/diagnostics/summary.json'
        d=read(f)
        assert pair[1]==d['receipt'] and not pair[1]['masked_training']
        axis=d['shared_axis_73_to_70']
        MODELS.append((pair,torch.tensor(axis,dtype=torch.float64)))
        models.append(dict(receipt=pair[1],axis=axis,diagnostics=C.sha(f)))
    names=[[f"{s}_{read(cohort)[s]['top10'][i]:05d}" for s in ('node_low','stiffness_low')] for i in range(10)]
    dump(OUT/'manifest.json',dict(rule=RULE,code=code,models=models,names=names,paths=PATHS,
        arms=ARMS,host=platform.node(),pid=os.getpid(),python=sys.executable,torch=torch.__version__,
        started=time.time(),deadline=END,lammps=C.sha(C.LMP),cohort=C.sha(cohort)))
    print(time.ctime(),'loading originals',flush=True)
    C.J.checked(pilot.MOTION,'c8a43e88a05b87d43fbbb530437f8ac4701ebd567c2eae730c3eee9529259511')
    prev=read(pilot.MOTION)
    base=pilot.dense.parent_rows()
    for group in names:
        for name in group:
            s,i=name.rsplit('_',1)
            NETWORKS[name],_=pilot.original(s,int(i),prev)
    C.J.load_split.cache_clear()
    cumulative={a:[] for a in ARMS}
    with ProcessPoolExecutor(4,mp_context=get_context('fork')) as pool:
        for rank,group in enumerate(names):
            folder=OUT/f'rank{rank+1:02d}'
            start=time.time()
            cutoff=start+(END-900-start)/(10-rank)
            print(time.ctime(),group,'designing',flush=True)
            jobs=[pool.submit(design,folder,n,a,cutoff) for a in ('positions','joint','springs') for n in group]
            designs=[job.result() for job in jobs]
            dump(folder/'freeze.json',dict(manifest=C.sha(OUT/'manifest.json'),designs=designs,
                sealed_at=time.time(),lammps_sha256=C.sha(C.LMP)))
            digest=C.sha(folder/'freeze.json')
            dump(folder/'seal.json',dict(sha256=digest,time=time.time()))
            print(time.ctime(),group,'sealed',digest,flush=True)
            rows=reverse.verify(folder,designs,digest,pool,base)
            for row,d in zip(rows,designs):
                assert row['label']==d['label']
                row.update(path=d['path'],iteration=d['iteration'])
                cumulative[row['method']].append(row)
            for a in ARMS:
                write_report(OUT/a,cumulative[a])
            print(time.ctime(),group,'verified',[(r['label'],r['boundary_edited']) for r in rows],flush=True)
    dump(OUT/'completed.json',dict(ended=time.time(),counts={a:len(v) for a,v in cumulative.items()}))


if __name__=='__main__':
    main()
