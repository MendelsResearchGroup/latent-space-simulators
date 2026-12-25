"""Matched 40-cycle AE1 vs pooled MLP comparison on the ten low-T test originals."""
import sys,time,os,platform,shutil
from statistics import mean,stdev
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from unittest.mock import patch
from pathlib import Path
import torch
from . import fit as M,design as B
D,P,read,save=M.D,M.P,M.read,M.save
SRC=M.OUT
ONE=D.STUDY/'one'
OUT=D.STUDY/'raw_pool_matched'
JOB='lens_raw_pool_matched_v1'
RULE="""Exploratory fixed 40-cycle position-only comparison. Same ten low-T test originals
(five per family) as pooled MLP10. MLP2/5 use first 2/5 in original fixed random train order;
same 5 extra validation labels per family as MLP10, same physical box p OLS10-50 labels,
standardization, AdamW .015 decay .01, 300 epochs lowest validation MSE every five earliest
tie, seeds 123/456/1024, mean prediction objective towards -.30. Evaluate all fitted models,
no subset or outcome selection. Compare AE1 at same max 40 cycles. Reuse all sealed endpoints
that stopped by cycle 40. Reproduce missing prefixes from pristine originals, same AE1 target
70, match archived trajectory trace. Report average across fits after independent designs for
AE1. Compare paired net changes, not independent counts across seeds. Same .035 step, .70 cap,
fixed K, swept guards, terminal state only, freeze before LAMMPS, 1e-7 K, 904298+ID,
box p OLS10–50, boundary secondary. No simulation feedback. Same previously used test IDs."""
def train(n,groups):
    out=OUT/f'mlp{n}'
    out.mkdir()
    selection={}
    for src,g in groups.items():
        train=g['train'][:n]
        X,y=M.data(train);V,t=M.data(g['val'])
        a,b=y.mean(),y.std()
        assert b>0
        fits=[];preds=[]
        for seed in M.SEEDS:
            torch.manual_seed(seed)
            net=M.G.PooledStaticMLP().double()
            net.center.copy_(X.edge_input.mean(0))
            net.scale.copy_(X.edge_input.std(0).clamp_min(1.e-8))
            opt=torch.optim.AdamW(net.parameters(),lr=.015)
            best=float('inf')
            for epoch in range(1,301):
                opt.zero_grad(set_to_none=True)
                loss=(net(X)-(y-a)/b).square().mean()
                loss.backward();opt.step()
                if epoch%5:continue
                with torch.no_grad():
                    response=net(V)*b+a
                    mse=float((response-t).square().mean())
                    if mse<best:
                        best=mse;chosen=epoch;pred=response.clone()
                        state={k:p.clone() for k,p in net.state_dict().items()}
            path=out/f'{src}_s{seed}.pt'
            torch.save(dict(state=state,mean=a,scale=b,seed=seed),path)
            fits.append(dict(seed=seed,epoch=chosen,mse=best,path=str(path),sha=P.sha(path),validation=M.baseline.metrics(t,pred)))
            preds.append(pred)
        selection[src]=dict(train=[j['index'] for j in train],fits=fits,ensemble=M.baseline.metrics(t,torch.stack(preds).mean(0)))
    save(out/'selection.json',dict(plan=P.sha(OUT/'plan.json'),selection=selection))
    save(out/'lock.json',dict(sha256=P.sha(out/'selection.json')))
    tests={}
    with patch.object(M,'OUT',out):
        for src,g in groups.items():
            graphs,truth=M.data(g['test'])
            preds=torch.stack([M.predict(f,graphs) for f in M.load(src)])
            tests[src]=dict(ensemble=M.baseline.metrics(truth,preds.mean(0)),fits=[M.baseline.metrics(truth,p) for p in preds],
                values=preds.tolist(),indices=[j['index'] for j in g['test']])
            print(time.ctime(),n,src,'validation',selection[src]['ensemble'],'test',tests[src]['ensemble'],flush=True)
    save(out/'test.json',tests)

def key(r):return r['source'],r['index']
def prepare():
    assert P.sha(SRC/'plan.json')=='f6f6ec23d09f43589684d310518205dd783e37d87ef3a60d9da0d8e1c7a62abb'
    assert P.sha(SRC/'engineering/plan.json')=='23ce2e2a94f52c77d57d4e75cd484ee8463b0514edb587cb07618d49ab82befd'
    for path,field in ((ONE,'files'),(SRC/'engineering','files')):
        for f,h in read(path/'completed.json')[field].items():assert P.sha(path/f)==h
    for path,field in ((SRC,'hashes'),(SRC/'engineering','files'),(D.OUT,'hashes')):
        for f,h in read(path/'plan.json')[field].items():assert P.sha(Path(f))==h
    OUT.mkdir()
    files=[Path(__file__),Path(M.__file__),Path(B.__file__),Path(B.protocol.__file__),SRC/'plan.json',
        SRC/'engineering/plan.json',ONE/'completed.json',SRC/'engineering/completed.json']
    shutil.copyfile(__file__,OUT/'matched.py')
    jobs=read(SRC/'engineering/plan.json')['jobs']
    byid={key(j):j for j in jobs}
    assert len(byid)==10
    done=[];tasks=[]
    for j in jobs:
        for n in (2,5):tasks.append((f'mlp{n}',j))
    for r in read(SRC/'engineering/results.json'):
        if r['arm']!='positions':continue
        assert r['valid'] and key(r) in byid
        folder=SRC/'engineering'/r['case']
        assert P.sha(folder/'freeze.json')==r['seal'] and P.sha(folder/'edited/response.json')==r['response_sha256']
        assert read(folder/'freeze.json')['verification']['source_network_sha256']==byid[key(r)]['network_sha256']
        done.append(dict(r,method='mlp10',reused=True))
    for seed in M.SEEDS:
        stem=f'n1_s{seed}'
        src=ONE/stem
        dest=OUT/'ae1'/stem
        dest.mkdir(parents=True)
        (dest/f's{seed}').symlink_to((src/f's{seed}').resolve(),target_is_directory=True)
        seal=read(src/'lock.json')['sha256']
        assert seal==P.sha(src/'plan.json')
        todo=[]
        for j in read(src/'plan.json')['jobs']:
            orig=j['original']
            if key(orig) not in byid:continue
            assert orig==byid[key(orig)] and j['target']['ae']==P.sha(dest/f's{seed}/ae.pt')
            case=src/j['case']
            r=read(case/'result.json')
            assert r['valid'] and r['network_sha256']==orig['network_sha256'] and r['seal']==P.sha(case/'freeze.json')
            assert r['response_sha256']==P.sha(case/'edited/response.json') and r['changed_springs']==0
            if r['cycles']<=40:
                done.append(dict(r,method='ae1',reused=True))
            else:
                todo.append(dict(j,prior_trace=P.sha(case/'trace.json')))
        save(dest/'plan.json',dict(rule=RULE,parent=seal,jobs=todo,seed=seed))
        lock=P.sha(dest/'plan.json')
        save(dest/'lock.json',dict(sha256=lock))
        tasks.extend(('ae1',(1,dest,j,lock)) for j in todo)
    assert len(done)==25 and len(tasks)==35
    save(OUT/'plan.json',dict(rule=RULE,job=JOB,groups=read(SRC/'plan.json')['groups'],jobs=jobs,workers=10,
         code={str(f):P.sha(f) for f in files},ae1=[arg[3] for method,arg in tasks if method=='ae1'],
         device='cpu',torch=torch.__version__,host=platform.node(),python=sys.executable,pid=os.getpid(),time=time.time()))
    lock=P.sha(OUT/'plan.json')
    save(OUT/'lock.json',dict(sha256=lock))
    print(time.ctime(),'sealed',lock,len(tasks),flush=True)
    return done,tasks

def work(method,arg):
    if method!='ae1':
        M.OUT=OUT/method
        B.OUT=M.OUT/'engineering'
        row=B.work(arg,'positions',P.sha(B.OUT/'plan.json'))
    else:
        _,folder,j,_=arg
        optimizer=D.F.E.O.optimizer
        search=optimizer.search
        def prefix(*args,**kw):
            assert kw['max_cycles']==150
            kw['max_cycles']=40
            trial=search(*args,**kw)
            trace=ONE/folder.name/j['case']/'trace.json'
            assert P.sha(trace)==j['prior_trace']
            if trial['history']!=read(trace)[:40]:raise ValueError('AE1 trajectory mismatch')
            return trial
        with patch.object(optimizer,'search',prefix):
            row=D.work(*arg)
    return dict(row,method=method,reused=False)

def summarize(rows):
    stats={}
    for src in M.SOURCES:
        for method in ['ae1','mlp2','mlp5','mlp10']:
            r=[v for v in rows if v['source']==src and v['method']==method]
            q=[v for v in r if v['valid']]
            g=dict(total=15 if method=='ae1' else 5,finished=len(r),valid=len(q),failures=[v['case'] for v in r if not v['valid']])
            if q:
                g.update({k:mean(v[k] for v in q) for k in ['box_original','box_edited','box_reduction','boundary_reduction']})
                g.update(converted=sum(v['box_edited']<0 for v in q),lower=sum(v['box_reduction']>0 for v in q))
            if method=='ae1' and len(q)==15:
                g['seeds']=[mean(v['box_reduction'] for v in q if v['seed']==s) for s in M.SEEDS]
                g['sd']=stdev(g['seeds'])
            stats[method+'_'+src]=g
    return stats
def main():
    os.nice(10);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    rows,tasks=prepare()
    groups=read(SRC/'plan.json')['groups']
    for n in [2,5]:
        train(n,groups)
        parent=OUT/f'mlp{n}'
        folder=parent/'engineering'
        folder.mkdir()
        save(folder/'plan.json',dict(parent=P.sha(OUT/'plan.json'),selection=P.sha(parent/'selection.json'),n=n,rule=RULE))
        save(folder/'lock.json',dict(sha256=P.sha(folder/'plan.json')))
    logged=set()
    def priority(task):
        method,arg=task
        j=arg if method!='ae1' else arg[2]['original']
        return (j['index'] not in [205,212],method=='ae1',j['index'],method)
    with ProcessPoolExecutor(10,mp_context=get_context('fork')) as pool:
        for f in as_completed([pool.submit(work,*t) for t in sorted(tasks,key=priority)]):
            row=f.result()
            rows.append(row)
            print(time.ctime(),len(rows)-25,row['method'],row['case'],row.get('box_reduction'),row.get('error'),flush=True)
            save(OUT/'results.json',rows)
            stats=summarize(rows)
            save(OUT/'summary.json',stats)
            for label,g in stats.items():
                if g['finished']!=g['total'] or label in logged:continue
                logged.add(label)
                msg=f"mean reduction {g['box_reduction']:.4f}, {g['converted']} converted" if g['valid'] else 'all invalid'
                with D.INDEX.open('a') as stream:print(f"- {JOB} {label} {g['valid']}/{g['total']}, {msg}.",file=stream)
    assert len(rows)==60
    save(OUT/'completed.json',dict(time=time.time(),valid=sum(v['valid'] for v in rows),total=len(rows),
        hashes={name:P.sha(OUT/name) for name in ('plan.json','results.json','summary.json','mlp2/test.json','mlp5/test.json')}))
if __name__=='__main__':main()
