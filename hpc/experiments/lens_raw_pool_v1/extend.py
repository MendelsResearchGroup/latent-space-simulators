"""Evaluate fixed raw pooled MLPs on unused structures and finish the common test panel."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from statistics import mean,stdev
from unittest.mock import patch
import os,platform,time,sys,shutil,torch
from pathlib import Path
from . import matched as X
M,B,P,D,read,save=X.M,X.B,X.P,X.D,X.read,X.save
sha=P.sha
JOB='lens_raw_pool_extend_v1'
OUT=D.STUDY/'raw_pool_extend'
MODELS={'mlp2':X.OUT/'mlp2','mlp5':X.OUT/'mlp5','mlp10':X.SRC}
WORKERS=10
RULE="""No fitting or selection. Each frozen pooled MLP uses the arithmetic mean prediction of
seeds 123/456/1024. Original 1e-7 K box p OLS10–50. Report per-model unused originals excluding
its training and all five validation labels; common 16/25 test; common remaining 11/20 after
excluding earlier five high-p cases per family. Reuse 30 existing sealed high-p designs and run
all 93 remaining common test edits, unfiltered by p or scores. Same position-only intervention
as lens_raw_pool_matched_v1: original start, minimize relu(predicted p+.30)^2, 40 cycles max,
.035 mean rest step, .70 cap, periodic swept guards, fixed K. Include already-at-target designs.
Terminal designs only, seal before matching low-T simulations seed 904298+ID. All failures count
as nonwins. Report mean original minus edited p for valid runs, conversions only for positive originals."""
def assess(g,source,method):
    n=int(method[3:])
    unseen=g['test']+g['train'][n:]
    with patch.object(M,'OUT',MODELS[method]):
        nets=M.load(source)
    graph,y=M.data(unseen)
    pred=torch.stack([M.predict(f,graph) for f in nets])
    avg=pred.mean(0)
    historical=read(MODELS[method]/'test.json')[source]
    if n==10:
        values=[r['predicted'] for r in historical['records']]
    else:
        values=[mean(v) for v in zip(*historical['values'])]
    assert max(abs(float(avg[i])-v) for i,v in enumerate(values))<1e-9
    scores={}
    for name,ids in {'unused':list(range(len(unseen))),'common':list(range(len(g['test']))),
                     'remaining':[i for i,j in enumerate(g['test']) if not j['high']]}.items():
        fits=[M.baseline.metrics(y[ids],v[ids]) for v in pred]
        scores[name]=dict(M.baseline.metrics(y[ids],avg[ids]),fits=fits,
             seed_mean=mean(q['r2'] for q in fits),seed_sd=stdev(q['r2'] for q in fits))
    return dict(scores=scores,rows=[dict(index=j['index'],actual=float(y[i]),predicted=float(avg[i]),
        fits=pred[:,i].tolist(),common=i<len(g['test']),high=j['high']) for i,j in enumerate(unseen)])
def prepare():
    assert sha(X.OUT/'results.json')=='84a421d655be76018c67c4bdfc580933d28f12418456a3e79dd5aaa6f77ca3fb'
    assert sha(X.OUT/'plan.json')=='911b25b6f6635fad4d3914d58c9578d39ec569d1474e4ed3b59d4b26d1a81e96'
    for parent,key in [(X.OUT,'code'),(X.SRC,'hashes'),(D.OUT,'hashes')]:
        for f,h in read(parent/'plan.json')[key].items():assert sha(Path(f))==h
    groups=read(X.SRC/'plan.json')['groups']
    OUT.mkdir()
    shutil.copyfile(__file__,OUT/'extend.py')
    tasks=[]
    for src,g in groups.items():
        for j in g['test']:
            if not j['high']:
                tasks.extend((method,j) for method in MODELS)
    assert len(tasks)==93
    tasks.sort(key=lambda t:(t[1]['index'],t[1]['source'],t[0]))
    files=[Path(__file__),Path(M.__file__),Path(M.G.__file__),Path(B.__file__),Path(B.protocol.__file__),
        X.OUT/'results.json',X.OUT/'plan.json',D.OUT/'plan.json',P.LMP]
    for method,folder in MODELS.items():
        files.extend([folder/'selection.json',folder/'test.json'])
        assert sha(folder/'selection.json')==read(folder/'lock.json')['sha256']
    save(OUT/'plan.json',dict(job=JOB,rule=RULE,groups=groups,tasks=tasks,code={str(f):sha(f) for f in files},
        host=platform.node(),python=sys.executable,torch=torch.__version__,workers=WORKERS,pid=os.getpid(),time=time.time()))
    seal=sha(OUT/'plan.json')
    save(OUT/'lock.json',dict(sha256=seal))
    print(time.ctime(),'sealed',seal,flush=True)
    scores={}
    for method in MODELS:
        folder=OUT/method
        folder.mkdir()
        save(folder/'plan.json',dict(parent=seal,method=method,rule=RULE,selection=sha(MODELS[method]/'selection.json')))
        save(folder/'lock.json',dict(sha256=sha(folder/'plan.json')))
        scores[method]={src:assess(g,src,method) for src,g in groups.items()}
    save(OUT/'prediction.json',scores)
    old=[dict(r,high=True,reused=True) for r in read(X.OUT/'results.json') if r['method'] in MODELS]
    assert len(old)==30 and all(r['valid'] for r in old)
    return tasks,old,scores
def work(method,j):
    folder=OUT/method
    h=read(folder/'lock.json')['sha256']
    with patch.object(M,'OUT',MODELS[method]),patch.object(B,'OUT',folder):
        row=B.work(j,'positions',h)
    if row['valid']:
        dest=folder/row['case']
        assert row['seal']==sha(dest/'freeze.json') and sha(dest/'edited/response.json')==row['response_sha256']
        assert read(dest/'freeze.json')['verification']['source_network_sha256']==j['network_sha256']
        assert row['min_ratio']==row['max_ratio']==1 and row['steps']<=40
    return dict(row,high=False,method=method,reused=False)
def report(rows,scores):
    summary={}
    text=['# Low-temperature pooled MLP comparison','','## Prediction on original networks','',
          '| Training size | Family | All unused R² (n) | Common test R² (n) | Outside high-p subset R² (n) |',
          '|---|---|---:|---:|---:|']
    table=['','## Measured effects of position edits','','Positive reductions mean a lower Poisson ratio. Changes are averaged over valid outcomes. The final column counts positive-to-negative changes among originally positive networks with a valid outcome.','',
           '| Training size | Family | Set | Valid / planned | Mean reduction | Lower p | Converted |',
           '|---|---|---|---:|---:|---:|---:|']
    for src,total in [('node_low',16),('stiffness_low',25)]:
        for method in MODELS:
            z=scores[method][src]['scores']
            prefix=f"| {method[3:]} | {src.split('_')[0]} | "
            text.append(prefix+' | '.join(f"{z[k]['r2']:.3f} ({z[k]['valid']})" for k in ('unused','common','remaining'))+' |')
            for scope in ['remaining','common']:
                subset=[r for r in rows if r['method']==method and r['source']==src and (scope=='common' or not r['high'])]
                good=[r for r in subset if r['valid']]
                n=total if scope=='common' else total-5
                g=dict(valid=len(good),total=n,finished=len(subset),failures=[r['case'] for r in subset if not r['valid']])
                if good:
                    g.update({k:mean(r[k] for r in good) for k in ['box_original','box_edited','box_reduction','boundary_reduction','pred_initial','pred_edited']})
                    g.update(positive=sum(r['box_original']>0 for r in good),lower=sum(r['box_reduction']>0 for r in good),
                        converted=sum(r['box_original']>0>r['box_edited'] for r in good),unchanged=sum(r['max_move']==0 for r in good))
                    table.append(prefix+f"{scope} | {len(good)}/{n} | {g['box_reduction']:.4f} | {g['lower']} | {g['converted']}/{g['positive']} |")
                summary[f'{method}_{src}_{scope}']=g
    save(OUT/'summary.json',summary)
    tmp=OUT/'status.tmp'
    tmp.write_text('\n'.join(text+['','All unused excludes the training and five validation networks of that fit. Common test and remaining sets are identical for all models.']+table+['',f'{len(rows)}/123 outcomes recorded, including 30 from the original high-p comparison.','']))
    tmp.replace(OUT/'comparison.md')
    return summary
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    tasks,rows,scores=prepare()
    report(rows,scores)
    logged=set()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as pool:
        pending={pool.submit(work,*t):t for t in tasks}
        for f in as_completed(pending):
            method,j=pending[f]
            try:
                r=f.result()
                if r['valid']:
                    q,=[q for q in scores[method][j['source']]['rows'] if q['index']==j['index']]
                    assert abs(q['predicted']-r['pred_initial'])<1.e-7
            except B.E.B.ERRORS as exc:
                r=dict(j,high=False,case=f"{j['source']}_{j['index']}_positions",method=method,valid=False,
                    stage='audit',error=repr(exc),reused=False)
            rows.append(r)
            print(time.ctime(),len(rows)-30,method,r['case'],r.get('box_reduction'),r.get('error'),flush=True)
            save(OUT/'results.json',rows)
            stats=report(rows,scores)
            for label,g in stats.items():
                if g['finished']!=g['total'] or label in logged:continue
                logged.add(label)
                msg=f"mean reduction {g['box_reduction']:.4f}, {g['lower']} lower, {g['converted']}/{g['positive']} converted" if g['valid'] else 'all invalid'
                with D.INDEX.open('a') as fp:print(f"- {JOB} {label} {g['valid']}/{g['total']}, {msg}.",file=fp)
    assert len(rows)==len({(r['case'],r['method']) for r in rows})==123
    save(OUT/'completed.json',dict(time=time.time(),total=len(rows),valid=sum(r['valid'] for r in rows),
        hashes={k:sha(OUT/k) for k in ['plan.json','results.json','summary.json','prediction.json']}))
if __name__=='__main__':main()
