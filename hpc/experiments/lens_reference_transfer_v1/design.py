"""Independent low-temperature arms, all using the predeclared invariant position recipe."""
from pathlib import Path
import time
import numpy as np
import torch
from hpc.experiments.lens_invariant_fresh_v1 import engineering as F

I,E,P,save,read=F.I,F.E,F.P,F.save,F.read
OUT=F.ROOT.parent/'lens_reference_transfer_v1'
PARENT='771259130511dec8d3dee816743b05c253d30f964dcab5bfb0b891974af0da3c'

def prefix(info,job,folder):
    """Record two fixed prefix budgets from one run. Never inspect physical scores."""
    model=I.load_opt(job['seed'])
    graph=E.O.graph(info)
    tgt=torch.as_tensor(job['ref']['z'],dtype=torch.float64)
    ref,lower,cell,k=[torch.from_numpy(info[key]) for key in ('atoms','lower','box','k')]
    zero=torch.zeros_like(ref)
    fixed=torch.zeros(len(ref),dtype=torch.bool)
    ones=torch.ones_like(k)
    checker=E.Q.guard_for(info,graph).check
    states={}
    def latent(x,r):
        w,_=E.wrap_move(ref,x,lower,cell)
        return model.latent(graph,w,r.log())
    def score(x,r):
        nonlocal calls
        if torch.is_grad_enabled() and x.requires_grad:
            calls+=1
            if calls==11:
                states[10]=x.detach().clone()
        return (latent(x,r)-tgt).square().sum()
    calls=0
    search=E.O.optimizer.search(score,zero,fixed,info['mean_rest'],checker,k,ones,ones,
             displacement_cap=.7,max_cycles=50,exclude_fixed_stiffness=True)
    move=search.pop('move')
    assert torch.equal(search.pop('ratios'),ones) and calls==search['attempts']
    states[50]=move
    if calls<=10:states[10]=move
    save(folder/'trace.json',search)
    results={}
    with torch.no_grad():
        initial=float(score(zero,ones).sqrt())
        for budget in (10,50):
            x=states[budget]
            assert checker(x,zero) and x.norm(dim=1).max()<=.70*info['mean_rest']+1.e-10
            wrapped,images=E.wrap_move(ref,x,lower,cell)
            z=latent(x,ones)
            torch.testing.assert_close(z,model.latent(graph,x,ones.log()),atol=1.e-10,rtol=1.e-10)
            distance=float((z-tgt).norm())
            cycles=min(calls,budget)
            assert abs(distance**2-search['history'][cycles-1]['q'])<1.e-9
            results[budget]=(wrapped.numpy(),x.numpy(),ones.numpy(),images.numpy(),
                dict(initial_distance=initial,distance=distance,z=z.tolist(),cycles=cycles,
                     changed_springs=0,stop='cycle_cap' if budget<calls else search['stop_reason']))
    return results

def identity(job,budget):
    j=job['original']
    return dict(case=job['case']+'_'+str(budget),source=j['source'],index=j['index'],seed=job['seed'],
       target=job['target'],budget=budget,target_id=job['ref']['index'],target_box=job['ref']['p_box'],
       target_boundary=job['ref']['p_physical'],box_original=j['box_original'],boundary_original=j['boundary_original'],
       valid=False,stage='prepare')

def seal_state(info,folder,row,state,lock,trace):
    wrapped,x,ratios,images,metrics=state
    assert metrics['changed_springs']==0 and (ratios==1).all()
    row.update(**metrics,stage='export')
    folder.mkdir()
    receipt=E.export(info,folder/'edited',wrapped,ratios,x,F.PRIMARY)
    save(folder/'freeze.json',dict(plan=lock,case=row['case'],verification=receipt,
         continuous_move=x.tolist(),images=images.tolist(),ratios=ratios.tolist(),trace=trace,metrics=row))
    row['seal']=P.sha(folder/'freeze.json')
    save(folder/'seal.json',dict(sha256=row['seal'],time=time.time()))

def verify_one(folder,row,lock):
    record=read(folder/'freeze.json')
    assert record['plan']==lock and record['case']==row['case']
    assert P.sha(folder/'freeze.json')==row['seal']==read(folder/'seal.json')['sha256']
    assert record['verification']['thermal_seed']==904298+row['index']
    row['stage']='verify'
    result=P.verify(folder/'edited',record['verification'])
    save(folder/'edited/response.json',result)
    row['response_sha256']=P.sha(folder/'edited/response.json')
    if not result['valid'] or result['geometry_frames_checked']!=51 or result['box_fit_valid_frames']!=41:
        raise ValueError('Invalid trajectory: '+str(result.get('geometry_first_bad')))
    for field in ('box','boundary'):
        val=result['p_'+field+'_fit_10_50']
        if not np.isfinite(val):raise ValueError('Nonfinite p')
        row[field+'_edited']=val
        row[field+'_reduction']=row[field+'_original']-val
    row.update(valid=True,stage='complete')

def work(job,lock):
    folder=OUT/'designs'/job['case']
    folder.mkdir()
    rows=[identity(job,b) for b in job['budgets']]
    try:
        if P.sha(OUT/'plan.json')!=lock:raise ValueError('Plan changed')
        info=F.inputs.prepare(job['original'])
        for row in rows:row['stage']='optimize'
        if job['budgets']==[10,50]:
            states=prefix(info,job,folder)
        else:
            assert job['budgets']==[150]
            states={150:E.optimize(info,dict(arm=F.PRIMARY,target=job['ref']),folder,job['seed'])}
        for row in rows:
            seal_state(info,folder/str(row['budget']),row,states[row['budget']],lock,P.sha(folder/'trace.json'))
    except E.B.ERRORS as exc:
        for row in rows:row.update(error=repr(exc))
    for row in rows:
        if 'seal' in row:
            try:verify_one(folder/str(row['budget']),row,lock)
            except E.B.ERRORS as exc: row.update(error=repr(exc))
    save(folder/'result.json',rows)
    return rows
