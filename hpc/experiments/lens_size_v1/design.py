"""Fixed training-size comparison, reusing sealed AE40 endpoints and original structures."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from statistics import mean, stdev
import os, sys, platform, time, shutil, torch, numpy as np
from hpc.experiments.lens_invariant_fresh_v1 import engineering as F
from hpc.experiments.lens_image_certificate_v1 import run as certificate
P,I,save,read=F.P,F.I,F.save,F.read
ROOT=F.ROOT.parent
STUDY=ROOT/'lens_size_v1'
OUT=STUDY/'design'
BASE=F.ROOT/'engineering'
OLD=ROOT/'lens_image_certificate_v1/verified'
INDEX=P.ROOT/'notebooks/latent_space/experiment_results_index.md'
PARENT='771259130511dec8d3dee816743b05c253d30f964dcab5bfb0b891974af0da3c'
SEEDS=(123,456,1024)
SIZES=(1,5,10,20,40)
WORKERS=9
GUARD=F.E.Q.guard_for
RULE="""Dose in low-temperature training trajectories per family, 1/5/10/20/40. Same unmasked
invariant 2D architecture and frozen encoder only. No prop or response in edits. Seeds 123,456,1024.
Nested train IDs 0..N-1 in each family; 500 frames each. AE model selection by reconstruction,
validation IDs 20-39 for N<=20. Existing N40 has validation 40-59 and historical feature scales.
No fresh topology holdout claim; prior methods evaluated on these 71. Fixed node calibration
reference 70 at zero displacement in each model (same physical network, selected by known p).
Position-only arm of parent on all 71, no controls or stiffness edits, same original, 150-step
budget, terminal state, fixed k and swept geometry per parent including tighter image certificate
on node 211, seal before physical check. Reuse N40 verified endpoints. Primary box OLS10-50
p reduction on prespecified high-p 8 node + 10 stiffness subset, also full 31/40 cohort.
Separate metrics by family/seed, paired conversions, valid/total and terminal distance.
No selection from outcomes. Report effect sizes by N; no universal threshold pre-assumed.
Priority N1 paired high then other available high and remaining IDs. Queue N5,10 as frozen."""
def prepare():
    assert P.sha(BASE/'plan.json')==PARENT
    src=read(BASE/'plan.json')
    hashes=src['hashes'].copy()
    for path,h in hashes.items():assert P.sha(Path(path))==h,path
    assert P.sha(OLD/'engineering/results.json')==read(OLD/'engineering_ready.json')['files']['engineering/results.json']
    for f in [__file__,certificate.__file__,BASE/'plan.json',OLD/'engineering/results.json',OLD/'engineering_ready.json',OLD.parent/'certificate.json']:
        f=Path(f).resolve()
        hashes[str(f)]=P.sha(f)
    originals=[j for j in src['jobs'] if j['arm']==F.PRIMARY]
    assert len(originals)==213 and sum(j['original']['high'] for j in originals)==54
    assert all(j['target']['index']==70 and j['target']['source']=='node_low' for j in originals)
    rows=[dict(r,n=40) for r in read(OLD/'engineering/results.json') if r['arm']==F.PRIMARY]
    assert len(rows)==213 and all(r['valid'] for r in rows)
    OUT.mkdir(parents=True,exist_ok=False)
    for path in map(Path,hashes):
        if path.suffix=='.py':
            dst=OUT/'snapshot'/path.relative_to(P.ROOT.parent)
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dst)
    save(OUT/'plan.json',dict(rule=RULE,base_rule=src['rule'],hashes=hashes,job='lens_size_design_v1',
        host=platform.node(),python=sys.executable,torch=torch.__version__,workers=WORKERS,
        pid=os.getpid(),time=time.time(),seeds=SEEDS,sizes=SIZES,planned=1065,reused=213))
    save(OUT/'lock.json',dict(sha256=P.sha(OUT/'plan.json')))
    return originals,rows

def batch(n,seed,originals):
    tag=f'n{n}_s{seed}'
    existing=n in (1,20)
    if existing:
        source=ROOT/'lens_invariant_paper_v1'/f"{'one' if n==1 else 'twenty'}_s{seed}"
        digest=read(source/'frozen.json')['ae']
        cache=torch.load(source/'paths.pt',map_location='cpu',weights_only=False)
        ids=[(str(a),int(b)) for a,b in cache['identity']]
        z=cache['z'][ids.index(('node_low',70)),0].tolist()
        provenance=source/'paths.pt'
    else:
        source=STUDY/'training'/tag
        provenance=source/'ready.json'
        receipt=read(provenance)
        z=receipt['target_z']
        digest=receipt['ae_sha256']
    assert len(z)==2 and np.isfinite(z).all()
    assert P.sha(source/'ae.pt')==read(source/'selected.json')['ae_sha256']==digest
    recipe=read(source/'recipe.json')
    assert recipe['seed']==seed and recipe['params']==I.PARAMS
    for k,expected in [('train',range(n)),('validation',range(20,40))]:
        assert sorted((str(a),int(b)) for a,b in recipe[k])==sorted((a,b) for a in F.inputs.SOURCES for b in expected)
    target=dict(source='node_low',index=70,z=z,ae=digest)
    jobs=[dict(j,target=target) for j in originals if j['seed']==seed]
    assert len(jobs)==71
    folder=OUT/tag
    folder.mkdir()
    (folder/f's{seed}').symlink_to(source,target_is_directory=True)
    save(folder/'plan.json',dict(n=n,seed=seed,parent=P.sha(OUT/'plan.json'),jobs=jobs,
        recipe=P.sha(source/'recipe.json'),reference_source=str(provenance),reference_sha=P.sha(provenance)))
    seal=P.sha(folder/'plan.json')
    save(folder/'lock.json',dict(sha256=seal))
    print(time.ctime(),'sealed',tag,seal,'target',z,flush=True)
    return [(n,folder,j,seal) for j in jobs]

def work(n,folder,job,seal):
    F.OUT=I.ROOT=folder
    F.E.Q.guard_for=certificate.precise if certificate.select(job['original']) else GUARD
    row=F.work(job,seal)
    row['n']=n
    return row

def metrics(rows):
    out={}
    for n in SIZES:
        for source,total,high in [('node_low',31,8),('stiffness_low',40,10)]:
            for group,count in [('high',high),('all',total)]:
                r=[x for x in rows if x['n']==n and x['source']==source and (group=='all' or x['high'])]
                if not r:continue
                entry=dict(planned=3*count,finished=len(r),valid=sum(t['valid'] for t in r),fits={})
                for seed in SEEDS:
                    b=[x for x in r if x['seed']==seed]
                    q=[x for x in b if x['valid']]
                    fit=dict(total=count,present=len(b),valid=len(q),failures=[x['case'] for x in b if not x['valid']])
                    if q:
                        for key in ('box_reduction','box_original','box_edited','boundary_reduction','distance','initial_distance'):
                            fit[key]=mean(t[key] for t in q)
                        fit.update(lower=sum(t['box_reduction']>0 for t in q),positive=sum(t['box_original']>0 for t in q),
                            converted=sum(t['box_original']>0>t['box_edited'] for t in q),
                            negative=sum(t['box_edited']<0 for t in q))
                    entry['fits'][seed]=fit
                if entry['valid']==3*count:
                    v=[f['box_reduction'] for f in entry['fits'].values()]
                    paired=[[t['box_reduction'] for t in r if t['index']==idx] for idx in sorted({x['index'] for x in r})]
                    assert len(paired)==count and all(len(a)==3 for a in paired)
                    entry.update(mean=mean(v),sd=stdev(v),lower_mean=sum(mean(a)>0 for a in paired),
                                 lower_every_fit=sum(min(a)>0 for a in paired))
                out[f'n{n}_{source}_{group}']=entry
    return out

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    originals,rows=prepare()
    pending=[]
    missing=[(n,s) for n in (1,20,5,10) for s in SEEDS]
    running=set()
    completed=set()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as pool:
        while missing or running or pending:
            for n,s in missing.copy():
                if n in (1,20) or (STUDY/f'training/n{n}_s{s}/ready.json').exists():
                    pending.extend(batch(n,s,originals))
                    missing.remove((n,s))
            pending.sort(key=lambda a:(not a[2]['original']['high'],a[0],SEEDS.index(a[2]['seed']),
                        a[2]['original']['index'],a[2]['original']['source']))
            while len(running)<WORKERS and pending:
                running.add(pool.submit(work,*pending.pop(0)))
            if not running:
                time.sleep(30)
                continue
            done,running=wait(running,timeout=30,return_when=FIRST_COMPLETED)
            for fut in done:
                row=fut.result()
                rows.append(row)
                print(time.ctime(),len(rows)-213,row['n'],row['case'],row.get('box_reduction'),row.get('error'),flush=True)
            if done:
                save(OUT/'results.json',rows)
                summary=metrics(rows)
                save(OUT/'summary.json',summary)
                for key,r in summary.items():
                    if r['finished']!=r['planned'] or key in completed:continue
                    completed.add(key)
                    score=f"mean reduction {r['mean']:.4f} ± {r['sd']:.4f}" if 'mean' in r else 'incomplete validity; see failures'
                    with INDEX.open('a') as fp:
                        print(f"- lens_size_design_v1 {key} {r['valid']}/{r['planned']}, {score}.",file=fp)
    assert len({(r['n'],r['case']) for r in rows})==len(rows)==1065
    save(OUT/'completed.json',dict(time=time.time(),total=len(rows),valid=sum(r['valid'] for r in rows),
          hashes={k:P.sha(OUT/k) for k in ('plan.json','summary.json','results.json')}))

if __name__=='__main__':
    main()
