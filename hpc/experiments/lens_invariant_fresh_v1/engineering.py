"""Predeclared distance-to-one-reference intervention on all manuscript holdouts."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import os, time, sys, platform, shutil, statistics
import numpy as np
import torch

from hpc.experiments.lens_invariant_v1 import engineering as E, model as I
from . import inputs

P, save, read = E.P,E.save,E.read
ROOT=I.ROOT.parent/'lens_invariant_fresh_v1'
OUT=ROOT/'engineering'
SEEDS=(123,456,1024)
PRIMARY='periodic_positions'
ROTATIONS={'reverse':((-1,0),(0,-1)), 'plus90':((0,-1),(1,0)), 'minus90':((0,1),(-1,0))}
CONTROLS=('periodic_joint','springs',*ROTATIONS)
WORKERS=10
RULE="""Use the 31 node-position and 40 stiffness topologies in the published analysis cohort,
with all 71 original networks and the existing high-response 8/10 subset fixed before this comparison.
Held out of model training and method development, previously used to evaluate other methods.
Three independently trained unmasked invariant AE40s. All networks target node calibration network
70 (selected using its low p) encoded at zero displacement in the corresponding AE. No response,
trajectory, propagator, decoder or simulator in design. Minimize squared Euclidean latent distance.
Original cell and topology. All positions including boundary nodes, K fixed. Reset rest lengths.
Use pilot periodic_positions unchanged. Per-node .035 mean-rest step, .70 cap, 150 cycles,
same geometry guards and backtracking up to eight halvings. One original start and terminal
accepted state only. Controls for high subset across three fits: combined and springs only
(.5 to 2 times original stiffness, fixed total, .08 ratio step), plus position-only reflected,
+90 and -90 degree targets around each original latent at matched initial distance.
Each design sealed before LAMMPS, 1e-7 K 904298+ID, unwrapped positions, all 51 frames checked.
Primary response box strain OLS10-50, sensitivity fixed-side boundary OLS10-50. Within each family
report all outcomes and failed attempts, network-wise mean original minus final p and three-fit
mean/sample SD, lower p, reduction >=.15 and >=.30, fraction negative and positive-to-negative
conversions. Failures count as nonwins. Contrast controls on matched original and fit only.
No selection by measured response of edits. First pair ID200 in each family seed123 then all
remaining position designs then high-p controls. No additional optimization after verification."""

def plan():
    originals=inputs.cohort()
    assert len(originals)==len({j['topology'] for j in originals})==71
    paths=[Path(__file__),Path(inputs.__file__),Path(E.__file__),Path(I.__file__),Path(E.O.__file__),
           Path(E.Q.__file__),Path(E.O.optimizer.__file__),Path(P.__file__),P.LMP,
           inputs.ROOT/'protocol.json',inputs.ROOT/'cohort.json',P.ROOT/'hpc/experiments/lens_fresh_v1/physical_input.py',
           P.ROOT/'hpc/experiments/mini_temperature200_rc40_early/run_physical.py',
           P.ROOT/'src/lss/dynamics/periodic_encoder.py',P.ROOT/'src/lss/engineering/periodic.py',
           P.ROOT/'src/lss/engineering/planarity.py',Path(sys.modules[E.Q.PeriodicCheck.__module__].__file__)]
    targets={}
    for s in SEEDS:
        f=I.ROOT/f's{s}'
        files=[f/name for name in ['selected.json','ae.pt','target.json','paths.pt','evaluated.json']]
        paths.extend(files)
        target=read(f/'target.json')
        assert target['index']==70 and target['source']=='node_low' and target['ae']==P.sha(f/'ae.pt')
        assert read(f/'evaluated.json')['files']['target.json']==P.sha(f/'target.json')
        targets[s]=target
    OUT.mkdir(parents=True,exist_ok=False)
    hashes={}
    for p in paths:
        p=Path(p).resolve()
        hashes[str(p)]=P.sha(p)
        if p.suffix=='.py':
            dst=OUT/'snapshot'/p.relative_to(P.ROOT.parent)
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dst)
    jobs=[]
    for arm in (PRIMARY,*CONTROLS):
        for seed in SEEDS:
            for j in sorted(originals,key=lambda v:(v['index'],v['source'])):
                if arm!=PRIMARY and not j['high']:continue
                case=f"{j['source']}_{j['index']:05d}_s{seed}_{arm}"
                jobs.append(dict(original=j,seed=seed,arm=arm,target=targets[seed],case=case))
    assert len(jobs)==483 and len(set(j['case'] for j in jobs))==483
    save(OUT/'plan.json',dict(rule=RULE,jobs=jobs,hashes=hashes,host=platform.node(),python=sys.executable,
        torch=torch.__version__,workers=WORKERS,pid=os.getpid(),time=time.time()))
    seal=P.sha(OUT/'plan.json')
    save(OUT/'lock.json',dict(sha256=seal,time=time.time()))
    print('Design plan',seal,len(jobs),flush=True)

def verify(row,folder):
    seal=read(folder/'seal.json')['sha256']
    assert row['seal']==seal==P.sha(folder/'freeze.json')
    frozen=read(folder/'freeze.json')
    assert frozen['case']==row['case'] and frozen['plan']==P.sha(OUT/'plan.json')
    receipt=frozen['verification']
    assert receipt['thermal_seed']==904298+row['index']
    result=P.verify(folder/'edited',receipt)
    save(folder/'edited/response.json',result)
    if not result['valid'] or result['geometry_frames_checked']!=51 or result['box_fit_valid_frames']!=41:
        raise ValueError(f"Invalid verification: {result['geometry_first_bad']}")
    for field in ['box','boundary']:
        value=result['p_'+field+'_fit_10_50']
        if not np.isfinite(value):raise ValueError('Nonfinite measured response')
        row[field+'_edited']=value
        row[field+'_reduction']=row[field+'_original']-value
    row.update(valid=True,stage='complete',response_sha256=P.sha(folder/'edited/response.json'))

def work(job,seal):
    j=job['original']
    folder=OUT/job['case']
    folder.mkdir()
    row={k:j[k] for k in ('source','index','box_original','boundary_original','high','network_sha256')}
    row.update(case=job['case'],seed=job['seed'],arm=job['arm'],stage='prepare',valid=False)
    try:
        assert P.sha(OUT/'plan.json')==seal
        info=inputs.prepare(j)
        assert P.sha(info['network'])==j['network_sha256'] and P.sha(info['script'])==j['template_sha256']
        with torch.no_grad():
            r=E.O.graph(info)
            z=I.load_opt(job['seed']).latent(r,torch.zeros_like(torch.from_numpy(info['atoms'])),
                                               torch.zeros_like(torch.from_numpy(info['k']))).numpy()
        target=np.asarray(job['target']['z'])
        effective=target
        arm=job['arm']
        if arm in ROTATIONS:
            effective=z+np.asarray(ROTATIONS[arm])@(target-z)
            arm=PRIMARY
        row.update(z_initial=z.tolist(),reference_z=target.tolist(),objective_z=effective.tolist(),stage='optimize')
        spec=dict(arm=arm,target=dict(z=effective.tolist()))
        wrapped,continuous,ratios,images,metrics=E.optimize(info,spec,folder,job['seed'])
        row.update(metrics)
        assert abs(metrics['initial_distance']-np.linalg.norm(z-target))<1.e-8
        if arm==PRIMARY:assert metrics['changed_springs']==0
        row['stage']='export'
        receipt=E.export(info,folder/'edited',wrapped,ratios,continuous,arm)
        save(folder/'freeze.json',dict(plan=seal,case=job['case'],verification=receipt,
            continuous_move=continuous.tolist(),images=images.tolist(),ratios=ratios.tolist(),
            optimization=P.sha(folder/'optimization.json'),metrics=row))
        digest=P.sha(folder/'freeze.json')
        save(folder/'seal.json',dict(sha256=digest,time=time.time()))
        row.update(seal=digest,stage='verify')
        verify(row,folder)
    except E.B.ERRORS as err:
        row.update(error=repr(err))
    save(folder/'result.json',row)
    return row

def aggregate(rows):
    summary={}
    for src in inputs.SOURCES:
        for arm in (PRIMARY,*CONTROLS):
            for high in ([False,True] if arm==PRIMARY else [True]):
                group=[r for r in rows if r['source']==src and r['arm']==arm and (r['high'] or not high)]
                if not group: continue
                good=[r for r in group if r['valid']]
                pos=[r for r in group if r['box_original']>0]
                by_seed={}
                for seed in SEEDS:
                    cases=[r for r in group if r['seed']==seed]
                    usable=[r for r in cases if r['valid']]
                    by_seed[seed]=dict(total=len(cases),valid=len(usable))
                    if usable:
                        for field in ['box_original','box_edited','box_reduction','boundary_reduction','distance','initial_distance']:
                            by_seed[seed][field]=statistics.mean(r[field] for r in usable)
                means=[g['box_reduction'] for g in by_seed.values() if 'box_reduction' in g]
                summary[f"{src}_{arm}_{'high' if high else 'all'}"]=dict(total=len(group),valid=len(good),
                    failed=[r['case'] for r in group if not r['valid']],seeds=by_seed,
                    mean=statistics.mean(means) if means else None,sd=statistics.stdev(means) if len(means)>1 else None,
                    lower=sum(r['box_reduction']>0 for r in good),negative=sum(r['box_edited']<0 for r in good),
                    reduction_015=sum(r['box_reduction']>=.15 for r in good),reduction_030=sum(r['box_reduction']>=.30 for r in good),
                    positive=len(pos),converted=sum(r['valid'] and r['box_edited']<0 for r in pos))
    return summary

def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    seal=read(OUT/'lock.json')['sha256']
    assert seal==P.sha(OUT/'plan.json')
    frozen=read(OUT/'plan.json')
    for p,h in frozen['hashes'].items():
        if P.sha(Path(p))!=h:raise ValueError('Input changed '+p)
    assert len(frozen['jobs'])==483 and inputs.cohort()==[j['original'] for j in sorted(frozen['jobs'][:71],key=lambda j:(j['original']['source'],j['original']['index']))]
    rows=[]
    save(OUT/'start.json',dict(time=time.time(),plan=seal,pid=os.getpid(),host=platform.node(),python=sys.executable))
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as pool:
        for start,end in [(0,71),(71,213),(213,483)]:
            pending=[pool.submit(work,j,seal) for j in frozen['jobs'][start:end]]
            for fut in as_completed(pending):
                row=fut.result()
                rows.append(row)
                print(time.ctime(),len(rows),row['case'],row.get('box_edited'),row.get('error'),flush=True)
                save(OUT/'results.json',rows)
                save(OUT/'summary.json',aggregate(rows))
    assert len(rows)==483 and len({r['case'] for r in rows})==483
    save(OUT/'completed.json',dict(results=P.sha(OUT/'results.json'),summary=P.sha(OUT/'summary.json'),
         plan=seal,total=len(rows),valid=sum(r['valid'] for r in rows),time=time.time()))

if __name__=='__main__':
    {'plan':plan,'run':run}[sys.argv[1]]()
