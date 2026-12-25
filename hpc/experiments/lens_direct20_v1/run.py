"""Sealed structure-only 20-transition optimization with final-only physical replay."""
from __future__ import annotations
import os,sys,time,json,platform,shutil,subprocess,statistics
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch
from . import objective as O
from .verify import prepare,export,SOURCES,physical as P

OUT=O.ROOT/'notebooks/results/lens_direct20_v1'
CODE=Path(__file__).resolve().parent
WORKERS=6
RULE="""Exploratory, original high-p development cohort, ten networks per source, lens_high_goal_v1 rank order.
Unmasked 2D node+edge AE seed 123, trained 0-19,40-59 per source, matched frozen residual MLP epoch 4
selected by validation boundary p on IDs 20-39. No model fitting or checkpoint selection. Rebuild
reference from original physical file with unmodified K, zero motion, updated minimum image vectors,
lengths, positions and context. Differentiate through initial state, context, 20 autonomous updates, decoder.
Minimize -my/mx of predicted fixed-boundary strains normalized by decoded frame 0, OLS 0..20 with intercept.
Require fitted compressive strain 0.5..1.5 times model original. No measured target data in loss or decisions.
Use simple2k_v1 physical position search on original graph only (no observed configurations).
Fixed sides and stiffness, update moved spring rest lengths. Per-free-node normalized descent .035 mean rest,
net displacement cap .70 mean rest, subgroup geometry holds, clearance min(5% median length, half gap),
length ratio .25..1.75 and minimum separation 10% original minimum. Armijo up to 8 halvings.
Single start. Terminal accepted state after at most 150 cycles, including early termination on block/no descent.
Seal original and final files before verification for each case. One seed per source/index (904298+ID)
at 1e-7 K. No physics feedback, retries, substitutions or outcomes used for selection.
Primary mean boundary reduction on paper OLS 10..50, box check, and matched OLS 0..20. Report paired
predictions, counts >=.30 and <0 edited, prior position-only ensemble comparison, failures as nonwins.
All 51 frames must pass geometry. No claims of held-out reliability."""
def save(path,obj):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)
def read(path):
    return json.loads(path.read_text())
def inputs():
    specs=[]
    for rank in range(1,11):
        for source in SOURCES:
            info,old=prepare(rank,source)
            specs.append(dict(rank=rank,**old,original=info['source_network_sha256'],script=info['source_script_sha256'],
                              seed=info['thermal_seed'],free=int((~info['fixed']).sum())))
    return specs
def plan():
    OUT.mkdir(exist_ok=False)
    src=OUT/'snapshot'
    files=[*CODE.glob('*.py'),Path(P.__file__),O.ROOT/'src/lss/engineering/geometry.py',O.ROOT/'src/lss/engineering/planarity.py',
        O.ROOT/'hpc/experiments/mini_temperature200_rc40_early/run_physical.py',
        *[O.HOT/f for f in ('autoencoder.py','response_model.py','opt_models.py','opt_inputs/edge2_s123_ae.pt',
                           'opt_inputs/manifest.json','response_inputs/edge.pt','response_inputs/manifest.json')],
        *[O.BUNDLE/'high_t_opt'/f for f in ('block_joint_search.py','stiffness_design.py','incremental_geometry.py','fast_planarity.py')]]
    hashes={}
    for path in files:
        key=path.relative_to(O.ROOT.parent)
        dest=src/key
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
        hashes[str(key)]=P.sha(dest)
        assert hashes[str(key)]==P.sha(path)
    model=O.Predictor('edge')
    prop=O.ROOT/'notebooks/results/lens_edge_v1/capacity/edge2_s123/propagator'
    selected=read(prop/'selection.json')
    assert model.entry['epoch']==selected['selected_epoch']==4
    assert model.entry['prop']==P.sha(prop/'selected_propagator.pt')==selected['selected_propagator_sha256']
    assert model.entry['ae']==selected['ae_selected_sha256']
    jobs=inputs()
    save(OUT/'plan.json',dict(rule=RULE,inputs=jobs,hashes=hashes,lammps=P.sha(P.LMP),model_seed=123,
        selected_epoch=4,validation_selection=P.sha(prop/'selection.json'),ae=model.entry['ae'],propagator=model.entry['prop'],
        pid=os.getpid(),host=platform.node(),python=sys.executable,torch=torch.__version__,workers=WORKERS,time=time.time()))
    seal=P.sha(OUT/'plan.json')
    save(OUT/'lock.json',dict(sha256=seal,time=time.time()))
    return jobs,seal
def search(info,folder):
    model=O.Predictor('edge')
    r=O.graph(info)
    zero=torch.zeros_like(torch.from_numpy(r['ref']))
    k=torch.from_numpy(info['k'])
    one=torch.ones_like(k)
    feasible=O.guard(info,r)
    def predict(move):
        return O.response(model,r,move,info['sides'])
    with torch.no_grad():
        p0,a0=map(float,predict(zero))
    if not np.isfinite([p0,a0]).all() or a0<=0:
        raise ValueError('Invalid original predicted compression')
    started=time.time()
    count=0
    def score(move,ratios):
        nonlocal count
        p,axial=predict(move)
        count+=1
        if count==1 or count%50==0:
            save(folder/'activity.json',dict(seconds=time.time()-started,calls=count,time=time.time()))
        if not (.5*a0<=float(axial.detach())<=1.5*a0):
            return p.new_tensor(float('inf'))
        return p
    opt=O.optimizer.search(score,zero,torch.from_numpy(info['fixed']),float(info['mean_rest']),feasible,k,one,one,
                           displacement_cap=.70,max_cycles=150,exclude_fixed_stiffness=True)
    move=opt.pop('move')
    if not torch.equal(opt.pop('ratios'),one) or opt['stiffness_accepted_steps'] or not feasible(move,zero):
        raise ValueError('Invalid terminal design')
    with torch.no_grad():
        p1,a1=map(float,predict(move))
    if abs(p1-opt['final_score'])>1e-10 or not .5*a0<=a1<=1.5*a0:
        raise ValueError('Terminal prediction mismatch')
    save(folder/'trace.json',opt.pop('history'))
    opt.update(predicted_original=p0,predicted_edited=p1,predicted_reduction=p0-p1,
               compression_original=a0,compression_edited=a1,max_move_fraction=float(move.norm(dim=1).max())/info['mean_rest'],
               trace_sha=P.sha(folder/'trace.json'),seconds=time.time()-started)
    save(folder/'search.json',opt)
    return move.numpy(),opt
def measured(data):
    out={}
    for metric in ('boundary','box'):
        spans=np.array([data[f'{metric}_{axis}_span_0_50'] for axis in ('axial','transverse')]).T
        assert spans.shape==(51,2) and data['geometry_frames_checked']==51
        sx,sy=np.polyfit(np.arange(21),spans[:21]/spans[0]-1,1)[0]
        if sx>=0 or not np.isfinite([sx,sy]).all():raise ValueError('Invalid 20-step fit')
        out[metric+'20']=float(-sy/sx)
        out[metric]=float(data['p_'+metric+'_fit_10_50'])
    return out
def work(job,seal):
    start=time.time()
    folder=OUT/f"{job['source']}_{job['index']:05d}"
    folder.mkdir()
    result=dict(job,valid=False,folder=folder.name,started=start)
    stage='initial'
    try:
        assert P.sha(OUT/'plan.json')==seal
        info,old=prepare(job['rank'],job['source'])
        assert all(job[k]==v for k,v in old.items())
        assert job['original']==info['source_network_sha256']
        stage='search'
        move,opt=search(info,folder)
        result.update({k:opt[k] for k in ['predicted_original','predicted_edited','predicted_reduction','accepted_steps',
                        'stop_reason','max_move_fraction','compression_original','compression_edited']})
        stage='export'
        conditions={name:export(info,folder/name,delta) for name,delta in [('original',np.zeros_like(move)),('edited',move)]}
        assert conditions['original']['network_sha256']==job['original']
        save(folder/'freeze.json',dict(protocol=seal,conditions=conditions,optimization=P.sha(folder/'search.json')))
        result['freeze']=P.sha(folder/'freeze.json')
        save(folder/'seal.json',dict(sha256=result['freeze'],time=time.time()))
        print(time.ctime(),folder.name,'sealed',result['freeze'],opt['accepted_steps'],flush=True)
        obs={}
        for name in ('original','edited'):
            stage='verify_'+name
            assert P.sha(folder/'freeze.json')==result['freeze']
            v=P.verify(folder/name,conditions[name])
            save(folder/name/'response.json',v)
            obs[name]=v
        if not all(v['valid'] for v in obs.values()):
            raise ValueError(str({key:v['geometry_first_bad'] for key,v in obs.items()}))
        before,after=map(measured,(obs['original'],obs['edited']))
        for key in ('boundary','box'):
            if abs(before[key]-job[key+'_original'])>1.e-8: raise ValueError('Baseline mismatch: '+key)
        for k in before:
            result[k+'_original']=before[k]
            result[k+'_edited']=after[k]
            result[k+'_reduction']=before[k]-after[k]
        result['valid']=True
    except (ValueError,RuntimeError,AssertionError,FloatingPointError,OSError,subprocess.TimeoutExpired) as e:
        result.update(stage=stage,error=repr(e))
    result['seconds']=time.time()-start
    save(folder/'result.json',result)
    return result
def report(rows):
    save(OUT/'results.json',rows)
    by_source={}
    for src in SOURCES:
        group=[r for r in rows if r['source']==src]
        valid=[r for r in group if r['valid']]
        stats=dict(attempted=len(group),total=10,valid=len(valid),failed=[r['index'] for r in group if not r['valid']])
        if valid:
            for k in ['boundary','box','boundary20','box20','predicted']:
                stats[k]=dict(original=statistics.mean(r[k+'_original'] for r in valid),
                    edited=statistics.mean(r[k+'_edited'] for r in valid),
                    mean_reduction=statistics.mean(r[k+'_reduction'] for r in valid),
                    improved=sum(r[k+'_reduction']>0 for r in valid),ge_030=sum(r[k+'_reduction']>=.30 for r in valid),
                    negative=sum(r[k+'_edited']<0 for r in valid))
            stats['prior_ensemble_positions']=statistics.mean(r['ensemble_position_reduction'] for r in valid)
        by_source[src]=stats
    save(OUT/'progress.json',dict(summary=by_source,attempted=len(rows),planned=20,time=time.time()))
def main():
    os.nice(12)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    jobs,seal=plan()
    print(time.ctime(),'locked',seal,flush=True)
    rows=[]
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as workers:
        tasks=[workers.submit(work,job,seal) for job in jobs]
        for f in as_completed(tasks):
            row=f.result();rows.append(row);report(rows)
            print(time.ctime(),len(rows),row['folder'],row['valid'],row.get('boundary_reduction'),row.get('error'),flush=True)
    assert len(rows)==len(jobs)==20
    save(OUT/'completed.json',dict(sha256=P.sha(OUT/'results.json'),progress=P.sha(OUT/'progress.json'),time=time.time()))
if __name__=='__main__':main()
