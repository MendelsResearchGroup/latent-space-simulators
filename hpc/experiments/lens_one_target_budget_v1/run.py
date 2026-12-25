"""One fixed target, matched 150/450-cycle position, spring and joint paths."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path
import os,platform,sys,shutil,statistics,time,subprocess
import numpy as np
import torch
from hpc.experiments.lens_target_v1 import run as T
from hpc.experiments.lens_direct20_v1.run import save,read
P,O,V=T.P,T.O,T.V
BASE=T.DATA/'lens_one_target_v1'
OUT=T.DATA/'lens_one_target_budget_v1'
ARMS=('springs','joint','positions')
WORKERS=12
RULE="""Single fixed calibration target node 70, both families of high-p development originals from lens_one_target_v1.
Inherit split, seed123 frozen edge AE and native 2D squared uncompressed latent distance. No decoder or propagator.
All three paths reset to original. Improved per-node .035 mean-length steps, .70 net per-node cap, subgroup geometry holds,
unchanged boundary, K fixed for positions. Stiffness or joint use original K times ratios, projected feasible descent
with max ratio change .08, factor .5–2 per spring, fixed sum K, topology and periodic geometry preserved. Positions frozen
for stiffness arm. 8 backtracking halvings, terminal accepted state at 150 and 450 cycles or earlier fixed algorithmic stop.
Both endpoints predeclared; if identical, use one verification for both. Require 150 position parity and reuse previous
sealed measurements. Save and hash designs for each path before physical replay. No simulation feedback or selection.
Low T 1e-7 K, seed 904298+ID. All 51 frames valid, estimate boundary p using OLS10–50, box check. Report each family,
arm and budget separately: mean Euclidean distance, change vs position-150, original minus final p, fraction lower,
reduction ≥.30, negatives; count failures as nonwins. Report all endpoints. No final test or manuscript change."""
ERRORS=(ValueError,RuntimeError,AssertionError,OSError,FloatingPointError,subprocess.TimeoutExpired)
def lock():
    OUT.mkdir(exist_ok=False)
    parent=read(BASE/'plan.json')
    digest=P.sha(BASE/'plan.json')
    assert digest==read(BASE/'lock.json')['sha256']=='31f659bd6f1a4df6f0771a6df2d7cc47e0c49be2f91f110b15af49140f3c35d2'
    assert P.sha(BASE/'results.json')==read(BASE/'completed.json')['results']
    prior={(a['source'],a['index']):a for a in read(BASE/'results.json')}
    assert len(prior)==20 and all(r['valid'] and r['accepted_steps']==150 for r in prior.values())
    assert P.sha(P.LMP)==parent['lammps']
    files={}
    for key,h in parent['hashes'].items():
        src=O.ROOT.parent/key
        assert P.sha(src)==h,key
        dest=OUT/'snapshot'/key
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dest)
        assert P.sha(dest)==h
        files[key]=h
    shutil.copyfile(__file__,OUT/'run.py')
    jobs=[]
    for j in parent['jobs']:
        r=prior[j['source'],j['index']]
        assert r['target']==j['target'] and r['target']['index']==70 and r['target']['source']=='node_low'
        assert r['seal']==P.sha(BASE/r['case']/'freeze.json')
        for arm in ARMS:
            jobs.append(dict(j,arm=arm,previous=r['case'],previous_seal=r['seal'],d150=r['distance_after'],
                             p150=r['boundary_edited'],box150=r['box_edited'],initial_distance=r['distance_before']))
    # Small paired result first, then fast spring-only paths, then longer geometry searches.
    jobs.sort(key=lambda j:(j['rank']!=1,j['arm']!='springs',j['rank'],ARMS.index(j['arm']),j['source']))
    save(OUT/'plan.json',dict(rule=RULE,inputs=jobs,parent=digest,parent_results=P.sha(BASE/'results.json'),ae=parent['ae'],
        seed=123,code=P.sha(__file__),dependencies=files,lammps=parent['lammps'],host=platform.node(),python=sys.executable,
        torch=torch.__version__,pid=os.getpid(),time=time.time(),workers=WORKERS))
    seal=P.sha(OUT/'plan.json')
    save(OUT/'lock.json',dict(sha256=seal,time=time.time()))
    return jobs,seal

def optimize(folder,info,job):
    model=T.OptModel('edge')
    t=torch.tensor(job['target']['z'],dtype=torch.float64)
    r=O.graph(info)
    zero=torch.zeros_like(torch.from_numpy(info['atoms']))
    k=torch.from_numpy(info['k'])
    one=torch.ones_like(k)
    arm=job['arm']
    fixed=torch.from_numpy(info['fixed']).clone()
    if arm=='springs': fixed.fill_(True)
    lo,hi=(one,one) if arm=='positions' else (.5*one,2*one)
    guard=O.guard(info,r)
    def encode(x,ratios):
        return model.latent(r,x,ratios.log())
    checkpoints={}
    cycles=0
    start=time.time()
    def loss(x,ratios):
        nonlocal cycles
        # Exactly one grad-enabled call at the start of each cycle. All probes are no-grad.
        if torch.is_grad_enabled() and x.requires_grad:
            cycles+=1
            if cycles==151: checkpoints[150]=(x.detach().clone(),ratios.detach().clone())
            if cycles==1 or cycles%25==0:
                save(folder/'activity.json',dict(cycle=cycles,seconds=time.time()-start))
        return (encode(x,ratios)-t).square().sum()
    search=O.optimizer.search(loss,zero,fixed,info['mean_rest'],guard,k,lo,hi,displacement_cap=.7,
                              max_cycles=450,exclude_fixed_stiffness=True)
    assert search['attempts']==cycles==len(search['history'])
    end=(search.pop('move'),search.pop('ratios'))
    checkpoints[450]=end
    if cycles<=150: checkpoints[150]=end
    assert not (arm=='positions' and search['stiffness_accepted_steps'])
    assert not (arm=='springs' and search['accepted_steps'])
    save(folder/'trace.json',search.pop('history'))
    trace=read(folder/'trace.json')
    save(folder/'optimization.json',dict(search,trace=P.sha(folder/'trace.json')))
    with torch.no_grad():
        d0=float((encode(zero,one)-t).norm())
        assert abs(d0-job['initial_distance'])<1.e-10
        for b in (150,450):
            x,q=checkpoints[b]
            assert guard(x,zero) and not x[fixed].any()
            assert bool((q>=lo-1e-12).all() and (q<=hi+1e-12).all()) and abs(float(k@(q-one)))<1e-9
            z=encode(x,q)
            dist=float((z-t).norm())
            assert abs(dist**2-trace[min(b,cycles)-1]['q'])<1e-10
            if arm=='positions' and b==150:
                assert abs(dist-job['d150'])<1e-8,(dist,job['d150'])
            row=dict(budget=b,cycles=min(cycles,b),stop=search['stop_reason'] if cycles<=b else 'cycle_cap',
                     distance=dist,distance_gain_vs_positions150=job['d150']-dist,edited_z=z.tolist(),
                     min_ratio=float(q.min()),max_ratio=float(q.max()),changed_springs=int(((q-1).abs()>1e-8).sum()),
                     max_move_fraction=float(x.norm(dim=1).max())/info['mean_rest'])
            yield row,x.numpy(),q.numpy()

def export(folder,info,x,q):
    pairs=[tuple(map(int,pair)) for pair in info['pairs']]
    receipt=P.export(dict(info,pairs=pairs),folder,x,np.log(q))
    lines=(folder/'network.lmp').read_text().splitlines()
    written=[]
    for i,pair in enumerate(pairs):
        idx=info['bonds'][pair]
        line,k0,rest=info['coeff'][idx]
        handle,k,length=lines[line].split()
        assert int(handle)==idx and abs(float(k)-k0*q[i])<5.1e-11 and float(k)>0
        if x[list(pair)].any():
            v=(info['atoms'][pair[1]]+x[pair[1]])-(info['atoms'][pair[0]]+x[pair[0]])
            v-=np.round(v/info['box'])*info['box']
            rest=np.linalg.norm(v)
        assert abs(float(length)-rest)<3e-10
        written.append(float(k))
    assert abs(sum(written)-sum(info['k']))<len(pairs)*5.1e-11
    return dict(P.verification_info(info),**receipt)

def work(j,seal):
    case=f"{j['source']}_{j['index']:05d}_{j['arm']}"
    folder=OUT/case
    folder.mkdir()
    start=time.time()
    base=dict(j,case=case,valid=False)
    stage='prepare'
    try:
        assert seal==P.sha(OUT/'plan.json')
        info,old=V.prepare(j['rank'],j['source'])
        assert all(j[key]==v for key,v in old.items()) and j['original']==info['original_sha256']
        stage='search'
        endpoints={}
        for rec,x,q in optimize(folder,info,j):
            b=rec['budget']
            check=export(folder/str(b),info,x,q)
            assert check['script_sha256']==j['verify_script']
            endpoints[b]=dict(report=rec,verification=check)
        if j['arm']=='positions':
            original=BASE/j['previous']
            assert P.sha(original/'freeze.json')==j['previous_seal']
            assert P.sha(original/'edited/network.lmp')==endpoints[150]['verification']['network_sha256']
        stage='seal'
        save(folder/'freeze.json',dict(plan=seal,case=case,endpoints=endpoints,optimization=P.sha(folder/'optimization.json')))
        digest=P.sha(folder/'freeze.json')
        save(folder/'seal.json',dict(sha256=digest,time=time.time()))
    except ERRORS as e:
        rows=[dict(base,budget=b,error=repr(e),stage=stage) for b in (150,450)]
        save(folder/'results.json',rows)
        return rows
    rows=[]
    for b in (150,450):
        check=endpoints[b]['verification']
        row=dict(base,**endpoints[b]['report'],seal=digest)
        try:
            assert P.sha(folder/'freeze.json')==digest
            if b==150 and j['arm']=='positions':
                result=read(BASE/j['previous']/'edited/response.json')
                row['reuse']='previous positions 150'
            elif b==450 and check['network_sha256']==endpoints[150]['verification']['network_sha256']:
                result=read(folder/'150/response.json')
                row['reuse']='identical 150 endpoint'
            else:
                result=P.verify(folder/str(b),check)
            assert result['network_sha256']==check['network_sha256'] and result['script_sha256']==check['script_sha256']
            save(folder/str(b)/'response.json',result)
            if not result['valid']:raise ValueError(str(result['geometry_first_bad']))
            assert result['geometry_frames_checked']==result['frames_valid']==51 and result['boundary_fit_valid_frames']==41
            for k in ('boundary','box'):
                final=float(result['p_'+k+'_fit_10_50'])
                row[k+'_edited']=final
                row[k+'_reduction']=j[k+'_original']-final
            row.update(valid=True,extra_reduction_vs_positions150=j['p150']-row['boundary_edited'])
        except ERRORS as e:
            row.update(error=repr(e),stage='physics')
        rows.append(row)
        row['seconds']=time.time()-start
    save(folder/'results.json',rows)
    return rows

def report(rows):
    save(OUT/'results.json',rows)
    summary={}
    for source in V.SOURCES:
        for arm in ARMS:
            for b in (150,450):
                r=[x for x in rows if x['source']==source and x['arm']==arm and x['budget']==b]
                good=[x for x in r if x['valid']]
                stats=dict(valid=len(good),attempted=len(r),planned=10,failed=[x['index'] for x in r if not x['valid']])
                if good:
                    for k in ['distance','distance_gain_vs_positions150','boundary_edited','boundary_reduction','box_reduction',
                              'extra_reduction_vs_positions150','max_move_fraction','changed_springs']:
                        stats[k]=statistics.mean(x[k] for x in good)
                    stats['lower']=sum(x['boundary_reduction']>0 for x in good)
                    stats['negative']=sum(x['boundary_edited']<0 for x in good)
                    stats['ge_030']=sum(x['boundary_reduction']>=.30 for x in good)
                    stats['distance_below_001']=sum(x['distance']<.01 for x in good)
                summary[f'{source}_{arm}_{b}']=stats
    save(OUT/'progress.json',dict(rows=len(rows),planned=120,summary=summary,time=time.time()))
    return summary

def main():
    os.nice(12)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs,seal=lock()
    print(time.ctime(),'plan locked',seal,flush=True)
    rows=[]
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as workers:
        pending=[workers.submit(work,j,seal) for j in jobs]
        for f in as_completed(pending):
            pair=f.result()
            rows+=pair
            stats=report(rows)
            print(time.ctime(),len(rows),pair[0]['case'],[(a.get('distance'),a.get('boundary_reduction'),a.get('error')) for a in pair],flush=True)
    assert len({(r['case'],r['budget']) for r in rows})==120
    save(OUT/'completed.json',dict(time=time.time(),results=P.sha(OUT/'results.json'),summary=P.sha(OUT/'progress.json')))
    with (O.ROOT/'notebooks/latent_space/experiment_results_index.md').open('a') as f:
        print('\nlens_one_target_budget_v1 complete. [All endpoints](../results/lens_one_target_budget_v1/results.json) · [Summary](../results/lens_one_target_budget_v1/progress.json). Values give mean latent distance and boundary p reduction for 150 then 450 cycles.',file=f)
        for source in V.SOURCES:
            parts=[]
            for arm in ARMS:
                metrics=[]
                for b in (150,450):
                    s=stats[f'{source}_{arm}_{b}']
                    text=f"{s['valid']}/10 valid"
                    if s['valid']:text+=f" d={s['distance']:.4f} reduction={s['boundary_reduction']:.4f}"
                    if s['failed']:text+=f" failures {s['failed']}"
                    metrics.append(text)
                parts.append(arm+' '+ ' → '.join(metrics))
            print(source+' '+', '.join(parts)+'.',file=f)
if __name__=='__main__':main()
