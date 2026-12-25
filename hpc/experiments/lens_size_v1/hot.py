"""Fresh paired 2 K tests for frozen AE1 designs on high-response 2 K networks."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from statistics import mean,stdev
from unittest.mock import patch
import time,platform,os,sys,shutil
import torch
from . import length_springs as L
from hpc.experiments.lens_reference_transfer_v1 import thermal as T
D,W,E=L.D,L.W,L.E
sha,read,save=D.P.sha,D.read,D.save
JOB='lens_one_hot_v1'
OUT=D.STUDY/'one_hot'
SCREEN=D.ROOT/'lens_reference_transfer_v1'
BASES=(8100311,8200337,8300377)
ARMS=('positions','wide','deciles','soft_kl','length_map')
WORKERS=8
RULE="""Exploratory 2 K high-p cohort: select every original in the 71-network held-out cohort
with three valid 2 K screening seeds (5100181/6200213/7300249 +ID) whose mean box p > .25.
No edited outcomes for inclusion. Fresh 2 K seeds 8100311/8200337/8300377+ID shared across
original and every design, including all networks regardless of fresh baseline. Fixed invariant
2D AE trained on one low-T trajectory per family, node ref 70, fits 123/456/1024. Replay
unchanged presealed position-only (primary), wide 0.001–5 K multiplier spring-only, and
all three length-aware spring-only designs of lens_one_length_springs_v1. For node 223
absent in the low-T high subset generate the same three length methods for all fits using
the pristine input and matched ML geometry, seal before physics. No other optimization.
Independent 200-frame LAMMPS runs; same 2 K protocol and planarity/winding criteria as
lens_reference_transfer_v1. Per network/fit, mean paired original minus edited box p OLS
frames 0–199, boundary secondary, require three valid pairs. Report failures with no retries,
lower p and positive to negative conversions, rates relative to all planned. Report common
complete networks across fits separately. First cases node 228 and stiffness 217."""
def key(t):return t['source'],t['index']
def prepare():
    source=SCREEN/'thermal_results.json'
    assert sha(source)=='1a43a0afef26abc811b7e2e79b13b52e876b770bffb87d5d56387f2b2b9d3ab7'
    assert sha(L.OUT/'plan.json')=='9e38f62375659c2b7521392bd80ec8bfa03c55bad2e263f6d3580939c6f54971'
    assert sha(W.OUT/'plan.json')=='6f972740848cf1f903d43d09f2cb4608415cfa36096d13c80f7fe84ed2661d92'
    for f,h in read(L.OUT/'plan.json')['code'].items():assert sha(Path(f))==h
    for f,h in read(D.OUT/'plan.json')['hashes'].items():assert sha(Path(f))==h
    originals=T.inputs.cohort()
    rows=[r for r in read(source) if r['arm']=='original' and r['temp']==2]
    screen=[];chosen=[]
    for j in originals:
        group=[r for r in rows if key(r)==key(j)]
        assert len(group)==3 and sorted(r['thermal_seed']-j['index'] for r in group)==[5100181,6200213,7300249]
        assert all(r['network_sha256']==j['network_sha256'] and sha(SCREEN/'thermal'/r['uid']/'result.json')==r['result_sha256'] for r in group)
        good=all(r['valid'] for r in group)
        eligible=good and mean(r['p_box'] for r in group)>.25
        screen.append(dict(original=j,selected=eligible,screen=group))
        if eligible:chosen.append(j)
    assert len(chosen)==16 and sum(j['source']=='node_low' for j in chosen)==8
    assert [key(j) for j in chosen if not j['high']]==[('node_low',223)]
    chosen.sort(key=lambda j:(key(j) not in [('node_low',228),('stiffness_low',217)],j['index'],j['source']))
    OUT.mkdir()
    save(OUT/'screen.json',screen)
    hashes={}
    for f in (Path(__file__),Path(T.__file__),Path(L.__file__),T.HIGH/'verify.py',T.HIGH/'lammps_io.py',
              T.HIGH/'planarity.py',D.P.LMP,source,L.OUT/'plan.json',W.OUT/'plan.json',OUT/'screen.json'):
        hashes[str(f)]=sha(f)
        if f.suffix=='.py':shutil.copyfile(f,OUT/f.name)
    paths={}
    for seed in D.SEEDS:
        stem=f'n1_s{seed}'
        for method in ARMS:
            base=W.SRC if method=='positions' else W.OUT if method=='wide' else L.OUT/method
            parent=base/stem
            lock=sha(parent/'plan.json')
            assert lock==read(parent/'lock.json')['sha256']
            if method in L.ARMS:assert lock==read(L.OUT/'plan.json')['plans'][method+'/'+stem]
            if method=='wide':assert lock==read(W.OUT/'plan.json')['plans'][str(seed)]
            jobs=read(parent/'plan.json')['jobs']
            for j in chosen:
                if method in L.ARMS and not j['high']:continue
                job,=[r for r in jobs if key(r['original'])==key(j)]
                assert job['original']==j and job['seed']==seed and job['target']['index']==70
                assert job['target']['ae']==sha(parent/f's{seed}/ae.pt')
                folder=parent/job['case']
                paths[method,seed,key(j)]=dict(folder=str(folder),plan=lock,case=job['case'])
    extra=[]
    for seed in D.SEEDS:
        stem=f'n1_s{seed}'
        j,=[q for q in chosen if not q['high']]
        spring=paths['wide',seed,key(j)]
        job,=[r for r in read(W.OUT/stem/'plan.json')['jobs'] if r['case']==spring['case']]
        pos=Path(paths['positions',seed,key(j)]['folder'])
        pos_hash=sha(pos/'freeze.json')
        assert pos_hash==read(pos/'seal.json')['sha256']
        for method in L.ARMS:
            dst=OUT/'extra'/method/stem
            dst.mkdir(parents=True)
            (dst/f's{seed}').symlink_to((W.SRC/stem/f's{seed}').resolve(),target_is_directory=True)
            save(dst/'plan.json',dict(job=job,method=method,pos_hash=pos_hash,rule=RULE,code=hashes))
            seal=sha(dst/'plan.json')
            save(dst/'lock.json',dict(sha256=seal))
            spec=dict(folder=str(dst/job['case']),plan=seal,case=job['case'])
            paths[method,seed,key(j)]=spec
            extra.append(spec)
    tasks=[]
    for method in ('original',*ARMS):
        for seed in ((0,) if method=='original' else D.SEEDS):
            for j in chosen:
                for base in BASES:
                    uid=f"{j['source']}_{j['index']}_{method}_s{seed}_v{base}"
                    spec={} if method=='original' else paths[method,seed,key(j)]
                    tasks.append(dict(uid=uid,method=method,seed=seed,original=j,spec=spec,thermal_seed=base+j['index']))
    assert len(tasks)==len({t['uid'] for t in tasks})==768
    def priority(t):
        i=chosen.index(t['original'])
        phase=0 if t['method'] in ('original','positions') and t['seed'] in (0,123) else 1+ARMS.index(t['method'])
        return phase, t['seed'] if phase else 0, i//2,t['thermal_seed']-t['original']['index'],i,t['seed']
    tasks.sort(key=priority)
    save(OUT/'plan.json',dict(job=JOB,rule=RULE,tasks=tasks,extra=extra,code=hashes,workers=WORKERS,
         host=platform.node(),pid=os.getpid(),python=sys.executable,torch=torch.__version__,time=time.time()))
    seal=sha(OUT/'plan.json')
    save(OUT/'lock.json',dict(sha256=seal))
    print(time.ctime(),'sealed',seal,len(tasks),flush=True)
    return tasks,extra,seal

def create_extra(spec):
    folder=Path(spec['folder'])
    assert sha(folder.parent/'plan.json')==spec['plan']
    plan=read(folder.parent/'plan.json')
    j=plan['job']
    info=T.inputs.prepare(j['original'])
    D.I.ROOT=folder.parent
    folder.mkdir()
    w,m,r,images,metrics=L.optimize(info,j,folder,j['seed'],pos_hash=plan['pos_hash'])
    assert not m.any() and not w.any()
    receipt=E.export(info,folder/'edited',w,r,m,'springs')
    assert L.lengths(info['network'])==L.lengths(folder/'edited/network.lmp')
    save(folder/'freeze.json',dict(plan=spec['plan'],case=j['case'],verification=receipt,
        continuous_move=m.tolist(),images=images.tolist(),ratios=r.tolist(),metrics=metrics,
        optimization=sha(folder/'optimization.json')))
    save(folder/'seal.json',dict(sha256=sha(folder/'freeze.json'),time=time.time()))

def replay(t,seal):
    j=t['original']; arm=t['method']
    row=dict(source=j['source'],index=j['index'],method=arm,seed=t['seed'],thermal_seed=t['thermal_seed'],
             uid=t['uid'],valid=False)
    try:
        assert sha(OUT/'plan.json')==seal
        template=Path(j['folder'])/'template'
        assert sha(template)==j['template_sha256']
        if arm=='original':
            network=template.parent/'network.lmp'
            assert sha(network)==j['network_sha256']
            identity=(j,'original',None,j['network_sha256'])
        else:
            spec=t['spec'];folder=Path(spec['folder'])
            if arm in L.ARMS and j['high']:
                while not (folder/'seal.json').exists():
                    if (folder/'result.json').exists() or (D.ROOT/'remote_jobs'/L.JOB/'completed.json').exists():
                        raise ValueError('Upstream length design did not seal')
                    time.sleep(5)
            network=folder/'edited/network.lmp'
            h=sha(folder/'freeze.json')
            assert h==read(folder/'seal.json')['sha256']
            rec=read(folder/'freeze.json')
            assert rec['plan']==spec['plan']==sha(folder.parent/'plan.json') and rec['case']==spec['case']
            assert rec['verification']['source_network_sha256']==j['network_sha256']
            assert sha(network)==rec['verification']['network_sha256']
            identity=(j,spec['case'],h,sha(network))
        def authenticate(f,g):
            if f!=network or g!=template:raise ValueError('Unexpected thermal input')
            return identity,seal
        out=OUT/'thermal'/t['uid']
        # The prior verifier's default registry covers only AE40. Substitute the
        # authenticated AE1 identity above and keep its physics and checks unchanged.
        with patch.object(T,'_identity',authenticate):
            r=T.run(network,template,out,2.0,t['thermal_seed'])
        if r['valid']:assert r['n_frames']==r['geometry_metrics']['geometry_checked']==200
        row.update({k:r[k] for k in ('p_box','p_boundary','valid','reason','n_frames')})
        row['result_sha256']=sha(out/'result.json')
    except E.B.ERRORS as e:
        row.update(valid=False,reason=repr(e))
    return row

def summarize(rows):
    keyed={(key(r),r['seed'],r['method'],r['thermal_seed']):r for r in rows}
    assert len(rows)==len(keyed)
    out={};pairs=[]
    for r in rows:
        if r['method']=='original' or r['thermal_seed']!=BASES[0]+r['index']:continue
        k=key(r)
        ids=[(k,s,m,v+k[1]) for v in BASES for s,m in ((0,'original'),(r['seed'],r['method']))]
        if not all(i in keyed for i in ids):continue
        group=[keyed[i] for i in ids]
        a=dict(source=r['source'],index=r['index'],seed=r['seed'],method=r['method'],
            failures=[x['uid'] for x in group if not x['valid']])
        if not a['failures']:
            for metric in ['p_box','p_boundary']:
                orig=mean(x[metric] for x in group[::2])
                edit=mean(x[metric] for x in group[1::2])
                a.update({metric+'_original':orig,metric+'_edited':edit,metric+'_reduction':orig-edit})
        pairs.append(a)
    for method in ARMS:
        for src in ('node_low','stiffness_low'):
            sub=[x for x in pairs if x['source']==src and x['method']==method]
            good=[x for x in sub if not x['failures']]
            def stats(items):
                g=dict(valid=len(items),lower=sum(x['p_box_reduction']>0 for x in items),
                       converted=sum(x['p_box_original']>0>x['p_box_edited'] for x in items))
                if items:
                    for k in ['p_box_original','p_box_edited','p_box_reduction','p_boundary_reduction']:
                        g[k]=mean(x[k] for x in items)
                return g
            fits={s:stats([x for x in good if x['seed']==s]) for s in D.SEEDS}
            common=sorted(i for i in {x['index'] for x in good} if sum(x['index']==i for x in good)==3)
            complete=[mean(x['p_box_reduction'] for x in good if x['seed']==s and x['index'] in common)
                      for s in D.SEEDS] if common else []
            g=dict(stats(good),finished=len(sub),planned=24,fits=fits,common_ids=common)
            if complete:g.update(common_mean=mean(complete),common_sd=stdev(complete))
            out[method+'_'+src]=g
    return dict(groups=out,pairs=pairs,total=len(rows),valid=sum(x['valid'] for x in rows),
                failed=[x for x in rows if not x['valid']])

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    T._historical_verifier()
    tasks,extra,seal=prepare()
    rows=[];logged=set()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as pool:
        # All original and position jobs first. Prepare the nine missing spring
        # networks before any of their hot verification tasks can be submitted.
        head=[t for t in tasks if t['method'] in ('original','positions')]
        pending=[pool.submit(replay,t,seal) for t in head]
        additions=[pool.submit(create_extra,s) for s in extra]
        for phase in (0,1):
            if phase:
                for f in additions:
                    try:f.result()
                    except E.B.ERRORS as exc:print('Extra failed',repr(exc),flush=True)
                pending=[pool.submit(replay,t,seal) for t in tasks if t['method'] not in ('original','positions')]
            for f in as_completed(pending):
                r=f.result();rows.append(r)
                print(time.ctime(),len(rows),r['uid'],r.get('p_box'),r.get('reason'),flush=True)
                save(OUT/'results.json',rows)
                summary=summarize(rows)
                save(OUT/'summary.json',summary)
                for label,g in summary['groups'].items():
                    if g['finished']!=24 or label in logged:continue
                    logged.add(label)
                    msg=f"mean Δp (original minus edited) {g['p_box_reduction']:.4f}, {g['converted']} conversions" if g['valid'] else 'no valid triplicates'
                    with D.INDEX.open('a') as fp:
                        print(f"- {JOB} {label} {g['valid']}/24 complete paired triplicates, {msg}.",file=fp)
    assert len(rows)==768
    save(OUT/'completed.json',dict(total=len(rows),valid=summary['valid'],time=time.time(),
        hashes={k:sha(OUT/k) for k in ('plan.json','results.json','summary.json')}))
if __name__=='__main__':main()
