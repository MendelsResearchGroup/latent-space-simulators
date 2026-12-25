"""Minimize distance to a frozen uncompressed reference. Verify all decisions after sealing."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path
import json,os,platform,shutil,sys,subprocess,time,statistics
import torch
import numpy as np
from hpc.experiments.lens_direct20_v1 import objective as O, verify as V
from hpc.experiments.lens_direct20_v1.run import inputs, save, read
from opt_models import OptModel
P=V.physical
CODE=Path(__file__).resolve().parent
ROOT=O.ROOT
DATA=ROOT/'notebooks/results'
OUT=DATA/'lens_target_v1'
CAL=DATA/'lens_target_calibration_v1'
BASE=DATA/'lens_direct20_v1'
WORKERS=12
RULE="""Exploratory position-only inverse design, ordinary 2D node+edge AE40 seed 123 trained on 0-19 and 40-59, validation 20-39 both sources.
Choose four distinct calibration exemplars per family (IDs 60-79), individually nearest measured boundary p to -.3,-.1,+.1,+.3.
Use their actual p and encoded frame-zero z. Each high-p development original from lens_high_goal_v1 in both families
independently targets every same-family exemplar from scratch. Report all 80, including failures. No retuning or selection.
Minimize squared Euclidean distance to that target z in native coordinates, using only updated uncompressed graph,
no propagator, additional regression, or response term. Follow simple2k normalized per-node gradient, .035 mean
rest-length step, .70 net cap, subgroup feasibility and Armijo (8 halvings), 150 cycles or blocked/no descent.
Preserve boundary nodes, K, connectivity, initial cell. Clearance min(5% median length, half gap), length .25..1.75
and 10% original minimum separation. Recompute affected rest lengths. Only terminal accepted iterate. One start,
hash each design before physical replay. 1e-7 K seed 904298+ID, 51 frames, reuse matching previously verified original.
Primary absolute error to actual target p after vs before, boundary OLS10-50; box check. Per target report means,
closer counts, within .05. Separately report latent distance contraction. Within each complete original fit achieved p
against four actual targets. Slope 1 and intercept 0 are ideal. Compare to a target-independent mean per original.
No test-set claims. Unit of replication is original network."""
def protocol():
    OUT.mkdir(exist_ok=False)
    receipt=read(CAL/'completed.json')
    assert receipt['plan']==P.sha(CAL/'plan.json') and receipt['targets']==P.sha(CAL/'targets.json')
    ae=read(CAL/'plan.json')['model']['selected_ae_sha256']
    assert ae==P.sha(O.HOT/'opt_inputs/edge2_s123_ae.pt')
    targets=read(CAL/'targets.json')
    assert len(targets)==8 and all(len({t['index'] for t in targets if t['source']==src})==4 for src in V.SOURCES)
    assert read(BASE/'completed.json')['sha256']==P.sha(BASE/'results.json')
    baseline={(r['source'],r['index']):r for r in read(BASE/'results.json')}
    cases=inputs()
    for c in cases:
        old=baseline[c['source'],c['index']]
        raw=BASE/old['folder']/'original/response.json'
        a=read(raw)
        assert old['valid'] and a['valid'] and a['network_sha256']==c['original'] and a['lammps_sha256']==P.sha(P.LMP)
        assert abs(a['p_boundary_fit_10_50']-c['boundary_original'])<1e-9 and abs(a['p_box_fit_10_50']-c['box_original'])<1e-9
        c.update(baseline_hash=P.sha(raw),verify_script=a['script_sha256'])
    jobs=[dict(c,target=t) for rank in range(1,11) for slot in (0,3,1,2)
          for c in cases if c['rank']==rank for t in targets if t['slot']==slot and t['source']==c['source']]
    assert len(jobs)==80
    files=[*CODE.glob('*.py'),*Path(V.__file__).parent.glob('*.py'),Path(P.__file__),
       ROOT/'src/lss/engineering/geometry.py',ROOT/'src/lss/engineering/planarity.py',
       ROOT/'hpc/experiments/mini_temperature200_rc40_early/run_physical.py', CAL/'plan.json',CAL/'targets.json',CAL/'completed.json',
       *[O.HOT/f for f in ('autoencoder.py','opt_models.py','opt_inputs/manifest.json','opt_inputs/edge2_s123_ae.pt')],
       *[O.BUNDLE/'high_t_opt'/f for f in ('block_joint_search.py','stiffness_design.py','fast_planarity.py','incremental_geometry.py')]]
    hashes={}
    for f in files:
        key=f.relative_to(ROOT.parent)
        dest=OUT/'snapshot'/key
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dest)
        hashes[str(key)]=P.sha(dest)
        assert hashes[str(key)]==P.sha(f)
    save(OUT/'plan.json',dict(rule=RULE,model=ae,seed=123,jobs=jobs,hashes=hashes,host=platform.node(),python=sys.executable,
                              torch=torch.__version__,time=time.time(),pid=os.getpid(),workers=WORKERS,lammps=P.sha(P.LMP)))
    digest=P.sha(OUT/'plan.json')
    save(OUT/'lock.json',dict(sha256=digest,time=time.time()))
    return jobs,digest

def optimize(info,t,folder):
    model=OptModel('edge')
    r=O.graph(info)
    target=torch.tensor(t['z'],dtype=torch.float64)
    zero=torch.zeros_like(torch.from_numpy(r['ref']))
    k=torch.from_numpy(info['k'])
    one=torch.ones_like(k)
    logk=torch.zeros_like(k)
    guard=O.guard(info,r)
    def encode(move):
        return model.latent(r,move,logk)
    started=time.time()
    calls=0
    def objective(move,ratios):
        nonlocal calls
        calls+=1
        if calls==1 or calls%50==0:
            save(folder/'activity.json',dict(seconds=time.time()-started,calls=calls,time=time.time()))
        return (encode(move)-target).square().sum()
    opt=O.optimizer.search(objective,zero,torch.from_numpy(info['fixed']),float(info['mean_rest']),guard,k,one,one,
           displacement_cap=.70,max_cycles=150,exclude_fixed_stiffness=True)
    dx=opt.pop('move')
    assert torch.equal(opt.pop('ratios'),one) and opt['stiffness_accepted_steps']==0 and guard(dx,zero)
    with torch.no_grad():
        z0,z1=encode(zero),encode(dx)
    d0,d1=[float((z-target).norm()) for z in [z0,z1]]
    assert d1<=d0+1e-12 and abs(d1*d1-opt['final_score'])<1e-10
    save(folder/'trace.json',opt.pop('history'))
    opt.update(original_z=z0.tolist(),edited_z=z1.tolist(),distance_before=d0,distance_after=d1,
               max_move_fraction=float(dx.norm(dim=1).max())/float(info['mean_rest']),seconds=time.time()-started,
               trace_sha=P.sha(folder/'trace.json'))
    save(folder/'search.json',opt)
    return dx.numpy(),opt

def work(job,digest):
    start=time.time()
    target=job['target']
    case=f"{job['source']}_{job['index']:05d}_t{target['slot']}"
    folder=OUT/case
    folder.mkdir()
    row=dict(job,valid=False,case=case,started=start)
    stage='input'
    try:
        assert digest==P.sha(OUT/'plan.json')
        info,prior=V.prepare(job['rank'],job['source'])
        assert all(prior[key]==job[key] for key in prior) and info['original_sha256']==job['original']
        stage='search'
        dx,opt=optimize(info,target,folder)
        row.update({k:opt[k] for k in ['original_z','edited_z','distance_before','distance_after','max_move_fraction','accepted_steps','stop_reason']})
        stage='export'
        verification=V.export(info,folder/'edited',dx)
        assert verification['script_sha256']==job['verify_script']
        save(folder/'freeze.json',dict(plan=digest,case=case,target=target,verification=verification,search=P.sha(folder/'search.json')))
        row['seal']=P.sha(folder/'freeze.json')
        save(folder/'seal.json',dict(sha256=row['seal'],time=time.time()))
        print(time.ctime(),'sealed',case,row['seal'],flush=True)
        stage='physics'
        assert P.sha(folder/'freeze.json')==row['seal']
        measured=P.verify(folder/'edited',verification)
        save(folder/'edited/response.json',measured)
        if not measured['valid']:raise ValueError(str(measured['geometry_first_bad']))
        p=target['p']
        final=float(measured['p_boundary_fit_10_50'])
        row.update(boundary_edited=final,box_edited=float(measured['p_box_fit_10_50']),
                   error_before=abs(job['boundary_original']-p),error_after=abs(final-p),valid=True)
    except (ValueError,RuntimeError,OSError,AssertionError,FloatingPointError,subprocess.TimeoutExpired) as e:
        row.update(failed_stage=stage,error=repr(e))
    row['seconds']=time.time()-start
    save(folder/'result.json',row)
    return row

def metrics(part):
    good=[r for r in part if r['valid']]
    stats=dict(attempted=len(part),valid=len(good),failed=[r['case'] for r in part if not r['valid']])
    if good:
        for key in ('boundary_original','boundary_edited','box_original','box_edited','distance_before','distance_after','error_before','error_after'):
            stats[key]=statistics.mean(r[key] for r in good)
        stats.update(closer=sum(r['error_after']<r['error_before'] for r in good),
            within_005=sum(r['error_after']<=.05 for r in good),
            latent_within_001=sum(r['distance_after']<=.01 for r in good))
    return stats

def report(rows):
    save(OUT/'results.json',rows)
    summaries={}
    for source in V.SOURCES:
        family=[r for r in rows if r['source']==source]
        stats=metrics(family)
        groups={}
        for slot in range(4):
            batch=[r for r in family if r['target']['slot']==slot]
            if batch:groups[str(slot)]=dict(metrics(batch),target=batch[0]['target']['p'],total=10)
        stats.update(targets=groups,total=40)
        aligned=[]
        for i in sorted({r['index'] for r in family}):
            matched=sorted([r for r in family if r['index']==i and r['valid']],key=lambda r:r['target']['slot'])
            if len(matched)!=4:continue
            p=np.array([r['target']['p'] for r in matched])
            q=np.array([r['boundary_edited'] for r in matched])
            slope,intercept=np.polyfit(p,q,1)
            aligned.append(dict(index=i,slope=float(slope),intercept=float(intercept),span=float(q[-1]-q[0]),
                target_specific_mae=float(np.abs(q-p).mean()),constant_mean_mae=float(np.abs(q.mean()-p).mean())))
        stats['complete_networks']=len(aligned)
        stats['paired']=aligned
        if aligned:
            stats['paired_means']={k:statistics.mean(a[k] for a in aligned) for k in ('slope','intercept','span','target_specific_mae','constant_mean_mae')}
        summaries[source]=stats
    save(OUT/'progress.json',dict(summary=summaries,attempted=len(rows),total=80,time=time.time()))
    return summaries

def main():
    os.nice(12)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs,digest=protocol()
    print(time.ctime(),'locked',digest,flush=True)
    rows=[]
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as workers:
        tasks=[workers.submit(work,j,digest) for j in jobs]
        for f in as_completed(tasks):
            row=f.result()
            rows.append(row)
            stats=report(rows)
            print(time.ctime(),len(rows),row['case'],row['valid'],row['target']['p'],row.get('boundary_edited'),row.get('error'),flush=True)
    assert len({r['case'] for r in rows})==80
    for r in rows:
        if not r['valid']:continue
        case=OUT/r['case']
        assert P.sha(case/'freeze.json')==r['seal']==read(case/'seal.json')['sha256']
        v=read(case/'edited/response.json')
        assert v['valid'] and v['frames_valid']==v['geometry_frames_checked']==51 and v['boundary_fit_valid_frames']==41
        assert v['network_sha256']==P.sha(case/'edited/network.lmp') and v['trajectory_sha256']==P.sha(case/'edited/trajectory.lammpstrj')
    save(OUT/'completed.json',dict(time=time.time(),results=P.sha(OUT/'results.json'),summary=P.sha(OUT/'progress.json')))
    with (ROOT/'notebooks/latent_space/experiment_results_index.md').open('a') as f:
        print('\nlens_target_v1 completed, [results and target breakdown](../results/lens_target_v1/progress.json).',file=f)
        for src,s in stats.items():
            line=f"{src} {s['valid']}/40 valid"
            if s['valid']:
                line+=f", mean absolute tracking error {s['error_before']:.4f} → {s['error_after']:.4f}, {s['closer']}/40 closer, {s['within_005']}/40 within .05"
            if s['complete_networks']:
                line+=f", mean slope {s['paired_means']['slope']:.3f} ({s['complete_networks']}/10 complete networks)"
            if s['failed']:line+=f", failures {s['failed']}"
            print(line+'.',file=f)
if __name__=='__main__':main()
