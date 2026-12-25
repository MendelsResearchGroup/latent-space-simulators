"""Matched length-aware spring-only experiments using the frozen AE1 models."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from functools import partial
from statistics import mean
from unittest.mock import patch
import os, sys, platform, time, shutil
import numpy as np
import torch
from . import wide_springs as W

D,E,P,O,save,read=W.D,W.E,W.P,W.O,W.save,W.read
OUT=D.STUDY/'one_length_springs'
JOB='lens_one_length_springs_v1'
ARMS=('length_map','deciles','soft_kl')
WORKERS=5
RULE="""Exploratory paired AE1 study on all previously defined high-p originals (8 node, 10 stiffness)
times frozen AE seeds 123/456/1024. Same target node 70, unchanged original rest lengths, box,
positions and topology. Redistribute stiffness only, fixed sum, 0.001-5x original K. No physical
outcome for design, stopping, ranking, or initialization. Every terminal design sealed before
LAMMPS. Box strain p OLS10-50, 1e-7 K seed 904298+index, boundary sensitivity as in wide control.
length_map: take EVERY matching pre-verification ML-only position design, apply no positions,
translate its predicted lengths to K'/K = c L_original/L_virtual clipped to bounds with c enforcing
total K. No refinement. deciles: latent descent preserving total original K within each of ten
equal-count rest-length bins. soft_kl: squared latent distance plus original squared distance
times mean squared change of K*L divided by squared mean original K*L. Both direct searches
start at original ratios, .08 ratio step cap, max150 steps with same backtracking as wide control.
Report all attempts and failures by family/fit, original minus edited p and paired wide control.
First pair node228 and stiffness217 across all arms, then full first fit and remaining two fits."""
def prepare():
    assert P.sha(W.OUT/'plan.json')=='6f972740848cf1f903d43d09f2cb4608415cfa36096d13c80f7fe84ed2661d92'
    wide=read(W.OUT/'plan.json')
    assert P.sha(D.OUT/'plan.json')=='31856fa5119f805254c9e2b429a3cd81312064c778fcc7c15d134f0f1a8fa115'
    for f,h in read(D.OUT/'plan.json')['hashes'].items():assert P.sha(Path(f))==h,f
    OUT.mkdir()
    tasks=[];plans={};hashes={}
    for file in (__file__,W.__file__,D.__file__,W.analyze_geometry.__file__,E.__file__,O.optimizer.__file__):
        file=Path(file)
        hashes[str(file)]=P.sha(file)
        shutil.copyfile(file,OUT/file.name)
    for seed in D.SEEDS:
        stem=f'n1_s{seed}';src=W.OUT/stem
        digest=P.sha(src/'plan.json')
        assert digest==wide['plans'][str(seed)]
        jobs=[j for j in read(src/'plan.json')['jobs'] if j['original']['high']]
        assert len(jobs)==18
        for j in jobs:
            assert j['target']['ae']==P.sha(src/f's{seed}/ae.pt') and j['seed']==seed
            pos=W.SRC/stem/j['case'].replace('_springs','_periodic_positions')
            h=read(pos/'seal.json')['sha256']
            assert P.sha(pos/'freeze.json')==h
            j['position_sha256']=h
        for arm in ARMS:
            dst=OUT/arm/stem
            dst.mkdir(parents=True)
            (dst/f's{seed}').symlink_to((src/f's{seed}').resolve(),target_is_directory=True)
            save(dst/'plan.json',dict(parent=digest,rule=RULE,arm=arm,jobs=jobs,seed=seed,code=hashes))
            seal=P.sha(dst/'plan.json')
            save(dst/'lock.json',dict(sha256=seal))
            plans[f'{arm}/{stem}']=seal
            tasks.extend((1,dst,j,seal) for j in jobs)
    tasks.sort(key=lambda t:(D.SEEDS.index(t[2]['seed']),
        (t[2]['original']['source'],t[2]['original']['index']) not in [('node_low',228),('stiffness_low',217)],
        t[2]['original']['index'],t[2]['original']['source'],ARMS.index(t[1].parent.name)))
    assert len(tasks)==162
    save(OUT/'plan.json',dict(job=JOB,rule=RULE,plans=plans,code=hashes,workers=WORKERS,
        host=platform.node(),python=sys.executable,torch=torch.__version__,pid=os.getpid(),time=time.time()))
    save(OUT/'lock.json',dict(sha256=P.sha(OUT/'plan.json')))
    print(time.ctime(),'sealed',P.sha(OUT/'plan.json'),len(tasks),flush=True)
    return tasks

def sums(group,v):
    return v.new_zeros(10).scatter_add_(0,group,v)

def grouped(group,ratios,gradient,k,lower,upper,*,exclude_fixed):
    # Project on ten separate box-constrained, weighted sum hyperplanes.
    tangent=gradient-k*(sums(group,k*gradient)/sums(group,k*k))[group]
    if tangent.abs().max()<=1e-15:return ratios
    trial=ratios-.08*tangent/tangent.abs().max()
    low=((trial-upper)/k).min().expand(10)
    high=((trial-lower)/k).max().expand(10)
    for _ in range(64):
        mid=(low+high)/2
        candidate=(trial-k*mid[group]).clamp(lower,upper)
        excess=sums(group,k*(candidate-1))>0
        low,high=torch.where(excess,mid,low),torch.where(excess,high,mid)
    delta=candidate-ratios
    return ratios+delta*(.08/delta.abs().max().clamp_min(.08))

def map_ratios(info,folder,rest,k,pos_hash):
    pos=W.SRC/folder.parent.name/folder.name.replace('_springs','_periodic_positions')/'freeze.json'
    assert P.sha(pos)==pos_hash
    receipt=read(pos)
    assert receipt['metrics']['network_sha256']==info['source_network_sha256']
    x=torch.from_numpy(info['atoms'])+torch.tensor(receipt['continuous_move'],dtype=k.dtype)
    i,j=torch.tensor(info['pairs']).T
    box=torch.from_numpy(info['box'])
    v=x[j]-x[i]
    virtual=(v-box*(v/box).round()).norm(dim=1)
    assert virtual.min()>0
    raw=rest/virtual
    low,high=0.,float(5/raw.min())
    for _ in range(80):
        c=(low+high)/2
        ratios=(c*raw).clamp(.001,5)
        if float(k@(ratios-1))>0:high=c
        else:low=c
    return ratios,dict(position_sha256=pos_hash,virtual_lengths=virtual.tolist(),scale=c)

def optimize(info,job,folder,seed,*,pos_hash):
    arm=folder.parent.parent.name
    assert job['arm']=='springs' and arm in ARMS
    model=W.load_opt(seed)
    graph=O.graph(info)
    zero=torch.zeros_like(torch.from_numpy(info['atoms']))
    k=torch.from_numpy(info['k'])
    rest=k.new_tensor([info['coeff'][info['bonds'][p]][2] for p in info['pairs']])
    kl=k*rest
    group=torch.argsort(torch.argsort(rest,stable=True))*10//len(k)
    target=k.new_tensor(job['target']['z'])
    def encode(r):
        return model.latent(graph,zero,r.log())
    with torch.no_grad():
        d0=(encode(torch.ones_like(k))-target).square().sum()
    def score(move,r):
        loss=(encode(r)-target).square().sum()
        if arm=='soft_kl':
            loss=loss+d0*((kl*(r-1)/kl.mean())**2).mean()
        return loss
    if arm=='length_map':
        ratios,record=map_ratios(info,folder,rest,k,pos_hash)
        record.update(attempts=0,stop_reason='direct_map',history=[])
    else:
        fixed=torch.ones(len(zero),dtype=torch.bool)
        step=partial(grouped,group) if arm=='deciles' else O.optimizer._stiffness_target
        with patch.object(O.optimizer,'_stiffness_target',step):
            record=O.optimizer.search(score,zero,fixed,info['mean_rest'],lambda x,y: not torch.any(x),
                k,torch.full_like(k,.001),torch.full_like(k,5.),max_cycles=150,exclude_fixed_stiffness=True)
        assert not torch.any(record.pop('move'))
        ratios=record.pop('ratios')
        assert abs(record['final_score']-float(score(zero,ratios)))<1e-9
    assert torch.isfinite(ratios).all() and ratios.min()>=.001-1e-12 and ratios.max()<=5+1e-12
    assert abs(float(k@(ratios-1)))<1e-9
    group_error=float(sums(group,k*(ratios-1)).abs().max())
    if arm=='deciles':assert group_error<1e-9
    with torch.no_grad():z=encode(ratios)
    save(folder/'trace.json',record.pop('history'))
    save(folder/'optimization.json',dict(record,arm=arm,trace=P.sha(folder/'trace.json')))
    metrics=dict(initial_distance=float(d0.sqrt()),distance=float((z-target).norm()),z=z.tolist(),
        cycles=record['attempts'],stop=record['stop_reason'],wrapped_nodes=0,max_move_fraction=0.,
        changed_springs=int(((ratios-1).abs()>1e-8).sum()),group_error=group_error,
        kl_change=float((kl*(ratios-1)).square().mean().sqrt()/kl.mean()))
    return zero.numpy(),zero.numpy(),ratios.numpy(),np.zeros_like(info['atoms'],dtype=int),metrics

def lengths(path):
    lines=path.read_text().splitlines()
    a=next(i for i,l in enumerate(lines) if l.startswith('Bond Coeffs'))+2
    return {int(t[0]):float(t[2]) for t in (l.split() for l in lines[a:lines.index('',a)])}

def run(task):
    _,folder,j,_=task
    with patch.object(E,'optimize',partial(optimize,pos_hash=j['position_sha256'])):
        row=W.run(task)
    row['method']=folder.parent.name
    if row['valid']:
        wide=read(W.OUT/folder.name/j['case']/'result.json')
        assert wide['valid'] and wide['network_sha256']==row['network_sha256'] and wide['reference_z']==row['reference_z']
        row['wide_reduction']=wide['box_reduction']
        row['wide_seal']=wide['seal']
        orig=Path(j['original']['folder'])/'network.lmp'
        assert lengths(orig)==lengths(folder/j['case']/'edited/network.lmp')
    return row

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    tasks=prepare()
    rows=[];logged=set()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as pool:
        futures={pool.submit(run,t):t for t in tasks}
        for f in as_completed(futures):
            _,folder,j,_=futures[f]
            arm=folder.parent.name
            try:
                row=f.result()
            except E.B.ERRORS as error:
                row=dict(j['original'],seed=j['seed'],case=j['case'],method=arm,n=1,
                         valid=False,stage='audit',error=repr(error))
            rows.append(row)
            print(time.ctime(),len(rows),arm,row['case'],row.get('box_reduction'),row.get('error'),flush=True)
            save(OUT/'results.json',rows)
            summary={}
            for method in ARMS:
                matches=[r for r in rows if r['method']==method]
                groups={k:v for k,v in D.metrics(matches).items() if k.endswith('_high')}
                for name,g in groups.items():
                    good=[r for r in matches if r['source']==name[3:-5] and r['valid']]
                    if good:
                        g['paired_means']={k:mean(r[k] for r in good) for k in
                            ['box_reduction','wide_reduction','position_reduction','latent_closure','kl_change']}
                    key=(method,name)
                    if key in logged or g['finished']!=g['planned']:continue
                    logged.add(key)
                    msg=(f"mean p reduction {g['mean']:.4f} ± {g['sd']:.4f}, "
                         f"{sum(v['converted'] for v in g['fits'].values())} conversions") if 'mean' in g else 'see failure records'
                    with D.INDEX.open('a') as stream:
                        print(f"- {JOB} {method} {name} {g['valid']}/{g['planned']}, {msg}.",file=stream)
                summary[method]=groups
            save(OUT/'summary.json',summary)
    assert len(set((r['method'],r['case']) for r in rows))==len(rows)==162
    save(OUT/'completed.json',dict(time=time.time(),total=len(rows),valid=sum(r['valid'] for r in rows),
        files={k:P.sha(OUT/k) for k in ('plan.json','results.json','summary.json')}))
if __name__=='__main__':main()
