"""Exhaustive few-label test within the previous ten-network training pools."""
from itertools import combinations
from pathlib import Path
from statistics import mean,median,stdev
import os,sys,time,platform,shutil,torch
from . import fit as F

G,D,P,save,read=F.G,F.D,F.P,F.save,F.read
OUT=D.STUDY/'raw_pool_few'
JOB='lens_raw_pool_few_v1'
SEEDS=F.SEEDS
STEPS=300
RULE="""Low 1e-7 K, direct supervised box p OLS10–50. Same directed raw graph MLP and exact
family-specific splits as lens_raw_pool_low_v1. All ten singletons, all 45 unordered pairs,
and full ten training originals, seed 123/456/1024. No additional validation labels, no
early stopping or checkpoint choice. Standardize edge inputs within the training subset only.
Fit unscaled p for all sizes (no singleton scale); full batch AdamW .015 default decay .01,
300 fixed epochs. Freeze final states before test. Same 16/25 test graphs for every subset.
Primary mean of subset test R² of three-seed mean predictions. Also MAE, median, spread,
constant training mean, correlation and seed metrics. No subset or seed selection. Per-pair
label spread is descriptive only. Serial one CPU thread as GPU occupied."""
def metrics(y,p):
    x=p-p.mean()
    z=y-y.mean()
    out=F.baseline.metrics(y,p)
    if float(x.norm())>0:
        out['pearson']=float(x@z/(x.norm()*z.norm()))
    return out
def fit_one(src,ids,X,y,test,truth):
    fits=[];pred=[];initial=[]
    label=src+'_'+'_'.join(map(str,ids))
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=G.PooledStaticMLP().double()
        net.center.copy_(X.edge_input.mean(0))
        net.scale.copy_(X.edge_input.std(0).clamp_min(1.e-8))
        untrained={k:v.clone() for k,v in net.state_dict().items()}
        optimizer=torch.optim.AdamW(net.parameters(),lr=.015)
        for _ in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            loss=(net(X)-y).square().mean()
            loss.backward()
            optimizer.step()
        net.eval().requires_grad_(False)
        file=OUT/'models'/f'{label}_s{seed}.pt'
        torch.save(dict(state=net.state_dict(),seed=seed,ids=ids),file)
        digest=P.sha(file)
        p=net(test)
        pred.append(p)
        train_pred=net(X)
        net.load_state_dict(untrained)
        initial.append(net(test))
        fits.append(dict(seed=seed,path=str(file),sha256=digest,train_pred=train_pred.tolist(),
                test_pred=p.tolist(),scores=metrics(truth,p)))
    avg=torch.stack(pred).mean(0)
    return dict(source=src,n=len(ids),ids=ids,train_labels=y.tolist(),span=float(y.max()-y.min()),
        fits=fits,ensemble=metrics(truth,avg),predicted=avg.tolist(),initial=metrics(truth,torch.stack(initial).mean(0)),
        constant=metrics(truth,y.mean().expand_as(truth)))
def summary(group):
    a=[q['ensemble']['r2'] for q in group]
    base=[q['constant']['r2'] for q in group]
    by_seed=[mean(q['fits'][i]['scores']['r2'] for q in group) for i in range(len(SEEDS))]
    out=dict(subsets=len(group),valid_per_subset=group[0]['ensemble']['valid'],
        r2=mean(a),median_r2=median(a),min_r2=min(a),max_r2=max(a),
        mae=mean(q['ensemble']['mae'] for q in group),baseline=mean(base),
        positive=sum(x>0 for x in a),above_08=sum(x>.8 for x in a),better_than_constant=sum(x>z for x,z in zip(a,base)),
        mean_pearson=mean(q['ensemble']['pearson'] for q in group),
        seed_means=by_seed,seed_r2=mean(by_seed),seed_sd=stdev(by_seed))
    if len(group)>1:out['subset_sd']=stdev(a)
    return out
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    os.nice(8)
    parent=F.OUT/'plan.json'
    assert P.sha(parent)=='f6f6ec23d09f43589684d310518205dd783e37d87ef3a60d9da0d8e1c7a62abb'
    plan=read(parent)
    for path,h in plan['hashes'].items():assert P.sha(Path(path))==h
    groups=plan['groups']
    OUT.mkdir();(OUT/'models').mkdir()
    files=[Path(__file__),Path(G.__file__),Path(F.__file__),parent]
    for p in files[:-1]:shutil.copyfile(p,OUT/p.name)
    pools={};tests={}
    for src,g in groups.items():
        pools[src]=[F.data([q]) for q in g['train']]
        tests[src]=F.data(g['test'])
    singles=list(combinations(range(10),1));pairs=list(combinations(range(10),2))
    order=[singles[0],pairs[0],tuple(range(10)),*singles[1:],*pairs[1:]]
    save(OUT/'plan.json',dict(job=JOB,rule=RULE,seeds=SEEDS,steps=STEPS,groups=groups,order=order,
        hashes={str(p):P.sha(p) for p in files},pid=os.getpid(),time=time.time(),host=platform.node(),
        python=sys.executable,torch=torch.__version__,device='cpu'))
    save(OUT/'lock.json',dict(sha256=P.sha(OUT/'plan.json')))
    print(time.ctime(),'sealed',P.sha(OUT/'plan.json'),flush=True)
    rows=[];stats={}
    for subset in order:
        for src in F.SOURCES:
            X=G.collate_springs([pools[src][i][0] for i in subset])
            y=torch.cat([pools[src][i][1] for i in subset])
            ids=[groups[src]['train'][i]['index'] for i in subset]
            r=fit_one(src,ids,X,y,*tests[src])
            rows.append(r)
            label=src+'_n'+str(len(ids))
            g=[q for q in rows if q['source']==src and q['n']==len(ids)]
            stats[label]=s=summary(g)
            print(time.ctime(),len(rows),label,len(g),s['r2'],s['mae'],flush=True)
            save(OUT/'results.json',rows);save(OUT/'summary.json',stats)
            if len(g)=={1:10,2:45,10:1}[len(ids)]:
                with D.INDEX.open('a') as fp:
                    print(f"- {JOB} {label} {len(g)} subsets, {s['valid_per_subset']}/{len(tests[src][1])} valid per fit. Mean ensemble R² {s['r2']:.4f}, median {s['median_r2']:.4f}, MAE {s['mae']:.4f}. Seed R² {s['seed_r2']:.4f} ± {s['seed_sd']:.4f}.",file=fp)
    assert len(rows)==112 and len(list((OUT/'models').glob('*.pt')))==336
    save(OUT/'completed.json',dict(time=time.time(),fits=336,hashes={f:P.sha(OUT/f) for f in ['plan.json','results.json','summary.json']}))
if __name__=='__main__':main()
