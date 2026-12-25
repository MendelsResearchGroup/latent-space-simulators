"""Matched AE1 intervention. Vary spring stiffnesses only, starting from pristine originals."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from statistics import mean
from pathlib import Path
import os, platform, shutil, sys, time
import numpy as np
import torch
from . import design as D
from .analyze_geometry import readnet
from . import analyze_geometry
P,save,read=D.P,D.save,D.read
SRC=D.STUDY/'one'
OUT=D.STUDY/'one_springs'
WORKERS=7
RULE="""Use only the frozen AE1 plans and node reference 70. Unchanged zero-displacement
latent target, 3 encoders (123,456,1024), 71 pristine networks. First ID228 node and
217 stiffness, then remainder of the same high-p subset (8+10), then all other networks.
Spring stiffness-only optimizer as in AE40 springs arm: every node fixed, no change
of connectivity, spring K ratios [0.5,2] fixed total, 0.08 step, backtracking, terminal
accepted state at max 150 iterations; no simulator-in-loop, selection or restarts.
Seal before LAMMPS. Same 1e-7 K, seed 904298+ID, box p OLS10-50, boundary sensitivity.
Report valid/total, original minus modified p and conversions by source and seed.
Verify unchanged coordinates, sum K and dispersion. Count invalid outcomes as nonwins.
Compare paired designs from the high subset with previous position-only endpoints."""
def prepare():
    assert P.sha(D.OUT/'plan.json')=='31856fa5119f805254c9e2b429a3cd81312064c778fcc7c15d134f0f1a8fa115'
    parent=read(D.OUT/'plan.json')
    for f,h in parent['hashes'].items():assert P.sha(Path(f))==h,f
    OUT.mkdir()
    tasks=[]
    plans={}
    for seed in D.SEEDS:
        src=SRC/f'n1_s{seed}'
        dst=OUT/src.name
        dst.mkdir()
        seal=read(src/'lock.json')['sha256']
        assert seal==P.sha(src/'plan.json')
        plan=read(src/'plan.json')
        assert plan['parent']==P.sha(D.OUT/'plan.json') and plan['n']==1
        (dst/f's{seed}').symlink_to((src/f's{seed}').resolve(),target_is_directory=True)
        digest=P.sha(dst/f's{seed}/ae.pt')
        jobs=[]
        for j in plan['jobs']:
            assert j['target']['ae']==digest and j['target']['index']==70 and j['target']['source']=='node_low'
            assert j['arm']=='periodic_positions'
            job=dict(j,arm='springs',case=j['case'].removesuffix('_periodic_positions')+'_springs')
            jobs.append(job)
        save(dst/'plan.json',dict(rule=RULE,parent=seal,jobs=jobs,seed=seed))
        lock=P.sha(dst/'plan.json')
        save(dst/'lock.json',dict(sha256=lock))
        plans[seed]=lock
        tasks.extend((1,dst,j,lock) for j in jobs)
    assert len(tasks)==len({t[2]['case'] for t in tasks})==213
    tasks.sort(key=lambda t:(not t[2]['original']['high'],D.SEEDS.index(t[2]['seed']),
                (t[2]['original']['source'],t[2]['original']['index']) not in [('node_low',228),('stiffness_low',217)],
                t[2]['original']['index']))
    code={}
    for file in [__file__,analyze_geometry.__file__,D.__file__]:
        f=Path(file)
        code[f.name]=P.sha(f)
        shutil.copyfile(f,OUT/f.name)
    save(OUT/'plan.json',dict(job='lens_one_springs_v1',rule=RULE,plans=plans,code=code,workers=WORKERS,
        host=platform.node(),python=sys.executable,torch=torch.__version__,pid=os.getpid(),time=time.time()))
    save(OUT/'lock.json',dict(sha256=P.sha(OUT/'plan.json')))
    print(time.ctime(),'sealed',P.sha(OUT/'plan.json'),len(tasks),flush=True)
    return tasks
def run(task):
    _,folder,j,_=task
    row=D.work(*task)
    if not row['valid']:return row
    case=folder/j['case']
    receipt=read(case/'freeze.json')
    assert P.sha(case/'freeze.json')==row['seal']
    assert not np.any(receipt['continuous_move']) and not np.any(receipt['images'])
    u=Path(j['original']['folder'])/'network.lmp'
    v=case/'edited/network.lmp'
    assert P.sha(v)==receipt['verification']['network_sha256']
    x,b,ij,k,vec=readnet(u)
    y,c,kl,new,vec1=readnet(v)
    assert np.allclose(x,y,rtol=0,atol=1e-9) and np.array_equal(ij,kl) and np.array_equal(b,c)
    order=np.lexsort(np.sort(ij,axis=1).T[::-1])
    assert abs(sum(k)-sum(new))<=1e-8*len(k) and np.allclose((new/k)[order],receipt['ratios'],rtol=0,atol=1e-7)
    assert min(new/k)>=.5-1e-7 and max(new/k)<=2+1e-7
    q=np.loadtxt(case/'edited/compression.dat',skiprows=1)[:,2:4]
    assert q.shape==(51,2)
    a,d=np.arange(-20,21)@(q/q[0]-1)[10:]
    assert abs(-d/a-row['box_edited'])<1.e-7
    row.update(k_mean=float(k.mean()),new_k_mean=float(new.mean()),k_std=float(k.std()),
               new_k_std=float(new.std()),mean_abs_ratio_change=float(np.mean(abs(new/k-1))),
               latent_closure=1-row['distance']/row['initial_distance'])
    if row['high']:
        prev=SRC/f"n1_s{row['seed']}"/j['case'].replace('_springs','_periodic_positions')
        old=read(prev/'result.json')
        assert old['valid'] and old['seal']==P.sha(prev/'freeze.json')
        assert old['network_sha256']==row['network_sha256'] and old['reference_z']==row['reference_z']
        assert old['box_original']==row['box_original']
        row.update(position_reduction=old['box_reduction'],position_seal=old['seal'])
    return row
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    tasks=prepare()
    rows=[]
    logged=set()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as pool:
        for future in as_completed([pool.submit(run,t) for t in tasks]):
            row=future.result()
            rows.append(row)
            print(time.ctime(),len(rows),row['case'],row.get('box_reduction'),row.get('error'),flush=True)
            save(OUT/'results.json',rows)
            summary=D.metrics(rows)
            save(OUT/'summary.json',summary)
            for k,v in summary.items():
                if k in logged or v['finished']!=v['planned']:continue
                logged.add(k)
                msg=f"mean reduction {v['mean']:.4f} ± {v['sd']:.4f}, {sum(f['converted'] for f in v['fits'].values())} conversions" if 'mean' in v else 'see individual failures'
                with D.INDEX.open('a') as fp:print(f"- lens_one_springs_v1 {k} {v['valid']}/{v['planned']}, {msg}.",file=fp)
    assert len({r['case'] for r in rows})==len(rows)==213
    save(OUT/'completed.json',dict(time=time.time(),total=len(rows),valid=sum(r['valid'] for r in rows),
        files={k:P.sha(OUT/k) for k in ('plan.json','results.json','summary.json')}))
if __name__=='__main__':main()
