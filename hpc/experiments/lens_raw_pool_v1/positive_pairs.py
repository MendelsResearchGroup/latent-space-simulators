"""High-positive pairs only, no further labels or checkpoint selection."""
import os,platform,shutil,sys,time
from pathlib import Path
from statistics import mean,median,stdev
from types import SimpleNamespace
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
from . import few as X,design as B

M,D,P,read,save=X.F,X.D,X.P,X.read,X.save
OUT=D.STUDY/'raw_pool_positive_pairs'
JOB='lens_raw_pool_positive_pairs_v1'
RULE="""Use every existing two-graph training subset with both original box p > .1 in the
ten-network pool per family. Fixed epoch 300 checkpoints, seeds 123/456/1024 averaged.
No validation labels, selection, refitting or response feedback. Post hoc prediction analysis,
same test 16/25. All six pairs per family, each tested in position-only optimization on
all five previously defined high test originals per family. Same matched protocol: 40 cycles
max, .035 per node, .70 cap, periodic swept guards, unchanged K, minimize relu(mean predicted
p+.30)^2, terminal accepted state only, seal before LAMMPS. Paired box OLS10–50, 1e-7 K,
904298+ID. Report failures and conversions across all pair-by-network designs."""
def models(pair,source):
    assert pair['source']==source
    nets=[]
    for fit in pair['fits']:
        f=Path(fit['path'])
        assert P.sha(f)==fit['sha256']
        ck=torch.load(f,weights_only=True,map_location='cpu')
        assert ck['ids']==pair['ids'] and ck['seed']==fit['seed']
        net=M.G.PooledStaticMLP().double()
        net.load_state_dict(ck['state'])
        nets.append(net.eval().requires_grad_(False))
    return nets

def prepare():
    assert P.sha(X.OUT/'plan.json')=='240f1627f0a9bd456f45c3d7eda78dd56ba62b734be078fc2df74b69e6b59a04'
    assert P.sha(X.OUT/'results.json')=='b744bf9a9c36d29b9ad76f0c06c3239d95966d5f7675c7579de67c4b24bb335a'
    for parent in (X.OUT,D.OUT):
        for f,h in read(parent/'plan.json')['hashes'].items():assert P.sha(Path(f))==h
    assert P.sha(Path(B.protocol.__file__))=='451910cdac8ef975d5403bd97289ab1770ac1a569f07c62733c9236ebe136c17'
    groups=read(X.OUT/'plan.json')['groups']
    pairs=[q for q in read(X.OUT/'results.json') if q['n']==2 and min(q['train_labels'])>.1]
    OUT.mkdir()
    shutil.copyfile(__file__,OUT/'positive_pairs.py')
    files=[Path(__file__),Path(B.protocol.__file__),Path(M.G.__file__),X.OUT/'results.json',X.OUT/'plan.json',D.OUT/'plan.json',P.LMP]
    save(OUT/'plan.json',dict(job=JOB,rule=RULE,groups=groups,pairs=pairs,host=platform.node(),
         python=sys.executable,torch=torch.__version__,pid=os.getpid(),time=time.time(),workers=10,
         files={str(f):P.sha(f) for f in files}))
    digest=P.sha(OUT/'plan.json')
    save(OUT/'lock.json',dict(sha256=digest))
    print(time.ctime(),'sealed',digest,flush=True)
    tasks=[];prediction={}
    for src,g in groups.items():
        graph,y=M.data(g['test'])
        tr={j['index']:j['box_original'] for j in g['train']}
        subset=[q for q in pairs if q['source']==src]
        assert len(subset)==6 and len({tuple(q['ids']) for q in subset})==6
        assert sum(v>.1 for v in tr.values())==4
        for i,q in enumerate(subset):
            assert q['train_labels']==[tr[j] for j in q['ids']]
            preds=torch.stack([m(graph) for m in models(q,src)])
            assert (preds-torch.tensor([f['test_pred'] for f in q['fits']],dtype=torch.double)).abs().max()<1e-10
            p=preds.mean(0)
            q['negative_hits']=int((p[y<0]<0).sum())
            q['negative_total']=int((y<0).sum())
            q['negative_mae']=float((p[y<0]-y[y<0]).abs().mean())
            q['negative_prediction']=float(p[y<0].mean())
            folder=OUT/(src+'_'+'_'.join(map(str,q['ids'])))
            folder.mkdir()
            save(folder/'plan.json',dict(pair=q,rule=RULE,parent=digest))
            seal=P.sha(folder/'plan.json')
            save(folder/'lock.json',dict(sha256=seal))
            for idx,j in enumerate(g['test']):
                if j['high']:tasks.append((i,src,idx,j,folder,seal))
        stats=X.summary(subset)
        stats.update(negative_hits=sum(q['negative_hits'] for q in subset),negative_total=sum(q['negative_total'] for q in subset),
                     negative_mae=mean(q['negative_mae'] for q in subset),pairs=subset)
        prediction[src]=stats
        print(src,stats['r2'],stats['negative_hits'],stats['negative_total'],flush=True)
    save(OUT/'prediction.json',prediction)
    assert len(tasks)==60
    return sorted(tasks,key=lambda t:(t[3]['index'] not in [205,212],t[0],t[1],t[2]))

def work(task):
    i,src,idx,j,folder,seal=task
    q=read(folder/'plan.json')['pair']
    B.protocol.M=SimpleNamespace(features=M.features,A=M.A,load=lambda source:models(q,source),
                                 predict=lambda net,graph:net(graph).squeeze(0))
    B.protocol.OUT=folder
    row=B.protocol.work(j,'positions',seal)
    if row['valid']:
        case=folder/row['case']
        assert row['seal']==P.sha(case/'freeze.json') and row['response_sha256']==P.sha(case/'edited/response.json')
        assert row['min_ratio']==row['max_ratio']==1 and abs(row['pred_initial']-q['predicted'][idx])<1e-7
    return dict(row,training_ids=q['ids'],pair=i)

def stats(sub):
    good=[r for r in sub if r['valid']]
    g=dict(valid=len(good),finished=len(sub),failures=[r for r in sub if not r['valid']])
    if good:
        g.update({k:mean(r[k] for r in good) for k in ['box_reduction','box_original','box_edited','pred_initial','pred_edited']})
        g.update(lower=sum(r['box_reduction']>0 for r in good),converted=sum(r['box_edited']<0 for r in good))
    return g

def main():
    os.nice(12);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    tasks=prepare()
    rows=[];logged=set()
    with ProcessPoolExecutor(10,mp_context=get_context('fork')) as pool:
        pending={pool.submit(work,t):t for t in tasks}
        for f in as_completed(pending):
            i,src,idx,j,folder,seal=pending[f]
            try:r=f.result()
            except B.E.B.ERRORS as e:
                r=dict(j,training_ids=read(folder/'plan.json')['pair']['ids'],pair=i,valid=False,error=repr(e))
            rows.append(r)
            print(time.ctime(),len(rows),src,j['index'],r['training_ids'],r.get('box_reduction'),r.get('error'),flush=True)
            save(OUT/'results.json',rows)
            out={}
            for family in M.SOURCES:
                sub=[r for r in rows if r['source']==family]
                g=stats(sub)
                g['by_pair']=[stats([r for r in sub if r['pair']==p]) for p in range(6)]
                out[family]=g
                if len(sub)==30 and family not in logged:
                    logged.add(family)
                    msg=f"mean reduction {g['box_reduction']:.4f}, {g['lower']} lower, {g['converted']} converted" if g['valid'] else 'all invalid'
                    with D.INDEX.open('a') as fp:print(f"- {JOB} {family} {g['valid']}/30 designs (6 pairs × 5 originals), {msg}.",file=fp)
            save(OUT/'summary.json',out)
    assert len(rows)==len({(r['pair'],r['source'],r['index']) for r in rows})==60
    save(OUT/'completed.json',dict(time=time.time(),valid=sum(r['valid'] for r in rows),total=60,
        hashes={k:P.sha(OUT/k) for k in ('plan.json','results.json','prediction.json','summary.json')}))
if __name__=='__main__':main()
