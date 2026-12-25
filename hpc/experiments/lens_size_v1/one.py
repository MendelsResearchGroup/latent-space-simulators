"""Continue only the locked one-trajectory designs after cancellation of the size queue."""
from . import design as D
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import os, sys, platform, time, shutil, torch
P,F,save,read=D.P,D.F,D.save,D.read
OUT=D.STUDY/'one'
def run(task):
    folder,j,seal,mode=task
    if mode=='new':
        return D.work(1,folder,j,seal)
    assert mode=='verify'
    F.OUT=folder
    f=folder/j['case']
    row=read(f/'freeze.json')['metrics']
    row.update(stage='verify',seal=read(f/'seal.json')['sha256'])
    try:
        F.verify(row,f)
    except F.E.B.ERRORS as exc:
        row['error']=repr(exc)
    save(f/'result.json',row)
    return dict(row,n=1)
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    assert P.sha(D.OUT/'plan.json')=='31856fa5119f805254c9e2b429a3cd81312064c778fcc7c15d134f0f1a8fa115'
    for f,h in read(D.OUT/'plan.json')['hashes'].items():assert P.sha(Path(f))==h,f
    OUT.mkdir()
    todo=[];rows=[];sealed=[];plans={}
    for seed in D.SEEDS:
        src=D.OUT/f'n1_s{seed}'
        dst=OUT/src.name
        dst.mkdir()
        seal=read(src/'lock.json')['sha256']
        assert P.sha(src/'plan.json')==seal
        plans[seed]=seal
        for name in ('plan.json','lock.json'):shutil.copyfile(src/name,dst/name)
        (dst/f's{seed}').symlink_to((src/f's{seed}').resolve(),target_is_directory=True)
        for j in read(src/'plan.json')['jobs']:
            case=j['case'];old=src/case;new=dst/case
            assert j['seed']==seed and j['target']['ae']==P.sha(dst/f's{seed}/ae.pt')
            if (old/'result.json').exists():
                r=read(old/'result.json')
                assert r['valid'] and r['seal']==P.sha(old/'freeze.json') and r['response_sha256']==P.sha(old/'edited/response.json')
                new.symlink_to(old,target_is_directory=True)
                rows.append(dict(r,n=1))
            elif (old/'seal.json').exists():
                assert P.sha(old/'freeze.json')==read(old/'seal.json')['sha256']
                (new/'edited').mkdir(parents=True)
                for f in ('freeze.json','seal.json','trace.json','optimization.json','edited/network.lmp','edited/in.compression'):
                    shutil.copyfile(old/f,new/f)
                todo.append((dst,j,seal,'verify'));sealed.append(case)
            else:
                assert not (old/'freeze.json').exists()
                todo.append((dst,j,seal,'new'))
    assert len(rows)==51 and len(todo)==162 and len(sealed)==1
    todo.sort(key=lambda t:(not t[1]['original']['high'],t[1]['original']['index'],t[1]['seed']))
    shutil.copyfile(__file__,OUT/'one.py')
    save(OUT/'resume.json',dict(job='lens_one_only_v1',time=time.time(),plans=plans,host=platform.node(),python=sys.executable,
         code=P.sha(__file__),pid=os.getpid(),reused=[r['case'] for r in rows],verify_only=sealed,
         pending=[j['case'] for _,j,_,m in todo if m=='new'],rule='No edits to locked AE1 choices. Restart two interrupted unsealed optimizations from originals, verify one interrupted sealed endpoint without changing it.'))
    print('AE1 only',len(rows),'reused',len(todo),'remaining',sealed,flush=True)
    save(OUT/'results.json',rows);save(OUT/'summary.json',D.metrics(rows))
    logged=set()
    with ProcessPoolExecutor(D.WORKERS,mp_context=get_context('fork')) as pool:
        for task in as_completed([pool.submit(run,t) for t in todo]):
            r=task.result()
            rows.append(r)
            print(time.ctime(),len(rows),r['case'],r.get('box_reduction'),r.get('error'),flush=True)
            summary=D.metrics(rows)
            save(OUT/'results.json',rows);save(OUT/'summary.json',summary)
            for k,v in summary.items():
                if k in logged or v['finished']!=v['planned']:continue
                logged.add(k)
                score=f"mean reduction {v['mean']:.4f} ± {v['sd']:.4f}, {sum(f['converted'] for f in v['fits'].values())} conversions" if 'mean' in v else 'see failure records'
                with D.INDEX.open('a') as fp:print(f"- lens_one_only_v1 {k} {v['valid']}/{v['planned']}, {score}.",file=fp)
    assert len(rows)==len({r['case'] for r in rows})==213
    save(OUT/'completed.json',dict(time=time.time(),valid=sum(r['valid'] for r in rows),total=213,
        files={k:P.sha(OUT/k) for k in ('resume.json','results.json','summary.json')}))
if __name__=='__main__':main()
