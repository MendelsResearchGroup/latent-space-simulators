"""Recover one topology rejected before optimization by an overestimate of periodic extent."""
import sys, time, os, shutil, platform
from pathlib import Path
import numpy as np
import torch
from hpc.experiments.lens_reference_transfer_v1 import design as X, thermal
from hpc.experiments.lens_invariant_fresh_v1 import engineering as F
from hpc.experiments.lens_reference_transfer_v1.replay import replay
from hpc.experiments.lens_reference_transfer_v1 import replay as R
P,E,save,read=F.P,F.E,F.save,F.read
ORIG=F.OUT
EXT=X.OUT
OUT=ORIG.parent.parent/'lens_image_certificate_v1'
EXT_HASH='e02e5826a8278383d244f5b2022d5dc66fb14ef6a6dc2bb7de19de21d786ad86'
WHY='Insufficient periodic images for the allowed position range'

def bound(check,info):
    # Fixed winding means every candidate segment joins the original two
    # imaged endpoints plus their individual moves. Both endpoints change by
    # at most cap on each axis. Their linear sweeps obey that same bound.
    # Even 2*clearance cannot reach copies beyond the nearest nine.
    p=check.planar
    assert np.array_equal(p.reference,info['atoms']) and np.array_equal(p.box,info['box'])
    a,v=p.segments(p.reference)
    cap=.7*float(info['mean_rest'])
    margin=2*max(p.target_clearance,10*p.tolerance)
    width=np.ptp(np.vstack([a,a+v]),axis=0)+2*cap+margin+1e-8
    old=np.ptp(info['atoms'],axis=0)+2*(cap+1.75*float(check.lengths.max()))+p.target_clearance
    assert (old>=2*p.box).any() and (width<2*p.box).all()
    return dict(old_bound=old.tolist(),fixed_winding_bound=width.tolist(),second_image=(2*p.box).tolist(),
                per_node_cap=cap,margin=margin)
def precise(info,graph):
    original,=E.O.guard(info,graph).checkers
    check=E.Q.PeriodicCheck(original.net,original.context)
    bound(check,info)
    return check
def select(j):
    return j['source']=='node_low' and j['index']==211
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(15)
    src=read(ORIG/'plan.json')
    ext=read(EXT/'plan.json')
    assert P.sha(ORIG/'plan.json')==X.PARENT and P.sha(EXT/'plan.json')==EXT_HASH
    for k,v in ext['hashes'].items():assert P.sha(k)==v,k
    errors=[r for r in read(EXT/'results.json') if select(r)]
    assert len(errors)>=4 and all(not r['valid'] and r['stage']=='optimize' and WHY in r['error'] for r in errors)
    primary=[j for j in src['jobs'] if select(j['original'])]
    targets=[j for j in ext['design'] if select(j['original'])]
    hot=[j for j in ext['thermal'] if select(j) and j['arm']!='original']
    assert len(primary)==3 and len(targets)==7 and len(hot)==12
    info=F.inputs.prepare(primary[0]['original'])
    graph=E.O.graph(info)
    try:E.Q.guard_for(info,graph)
    except ValueError as exc:
        if str(exc)!=WHY:raise
    else:raise AssertionError('Original guard did not fail')
    cert=bound(precise(info,graph),info)
    OUT.mkdir(exist_ok=False)
    F.OUT=OUT/'engineering'
    X.OUT=R.OUT=OUT/'transfer'
    for root,old in [(F.OUT,ORIG),(X.OUT,EXT)]:
        root.mkdir()
        for name in ['plan.json','lock.json']:shutil.copyfile(old/name,root/name)
    (X.OUT/'designs').mkdir()
    (X.OUT/'thermal').mkdir()
    assert thermal.E.OUT==F.OUT
    thermal._historical_verifier()
    shutil.copyfile(__file__,OUT/'run.py')
    save(OUT/'certificate.json',dict(certificate=cert,primary=X.PARENT,extended=EXT_HASH,
        policy='Only node_low 211 before-design image certification failure. Same periodic copies, feasibility gates, optimizer, velocity pairing, and terminal rules. Preserve original failures.',
        host=platform.node(),time=time.time(),pid=os.getpid(),python=sys.executable,torch=torch.__version__,
        code=P.sha(__file__),jobs=[j['case'] for j in primary+targets],thermal=[j['uid'] for j in hot]))
    print(time.ctime(),cert,P.sha(OUT/'certificate.json'),flush=True)
    E.Q.guard_for=precise
    rows=[];add=[];replays=[]
    for j in primary:
        r=F.work(j,X.PARENT)
        rows.append(r)
        save(F.OUT/'results.json',rows)
        print(time.ctime(),r['case'],r['valid'],r.get('error'),flush=True)
    for j in targets:
        batch=X.work(j,EXT_HASH)
        add.extend(batch)
        save(X.OUT/'results.json',add)
        print(time.ctime(),[(r['case'],r['valid'],r.get('error')) for r in batch],flush=True)
    for job in hot:
        if (F.OUT/job['case']/'seal.json').exists():
            r=replay(job)
        else:
            r=dict(job,valid=False,p_boundary=None,p_box=None,n_frames=0,reason='No sealed design')
        replays.append(r)
        save(X.OUT/'thermal_results.json',replays)
        print(time.ctime(),r['uid'],r['valid'],r.get('reason'),flush=True)
    assert len(rows)==3 and len(add)==8 and len(replays)==12
    save(OUT/'completed.json',{str(f.relative_to(OUT)):P.sha(f) for f in [F.OUT/'results.json',X.OUT/'results.json',
          X.OUT/'thermal_results.json',OUT/'certificate.json']})
    with (P.ROOT/'notebooks/latent_space/experiment_results_index.md').open('a') as fp:
        print(f"\n[Network 211 certification recovery](../results/lens_image_certificate_v1/completed.json), pre-optimization extent bound only. Node position primary {sum(r['valid'] for r in rows)}/3, auxiliary {sum(r['valid'] for r in add)}/8, paired replays {sum(r['valid'] for r in replays)}/12. Source records preserved.",file=fp)
if __name__=='__main__':main()
