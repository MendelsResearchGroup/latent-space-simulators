"""Direct-gradient test of the locked, response-supervised low-temperature baseline."""
from . import fit as M
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import torch,os,time,shutil,sys,platform
D,P,save,read=M.D,M.P,M.save,M.read
F=D.F
E=F.E
O=E.O
OUT=M.OUT/'engineering'
ARMS=('positions','springs','joint')
RULE="""All existing low-T high subset originals in test for each validation-qualified family.
Separate mean of three validation-selected supervised fits per family. Minimize squared
positive part of predicted p + .30. One original start, no simulator feedback or restart.
Positions, springs, joint. 40 cycles max, .035 mean rest node step and .70 net cap, swept
periodic and geometric guards, K ratio step .08, bounds .001–5, sum K fixed. Terminal accepted
state, freeze before final paired LAMMPS with original seed 904298+ID, 1e-7 K box OLS10–50.
No selection on predictions of test examples, edited outcomes or prior interventions."""
def work(j,arm,seal):
    case=f"{j['source']}_{j['index']}_{arm}"
    folder=OUT/case
    folder.mkdir()
    row=dict(case=case,arm=arm,valid=False,stage='input',**{k:j[k] for k in ['source','index','box_original','boundary_original']})
    try:
        assert P.sha(OUT/'plan.json')==seal
        info=F.inputs.prepare(j)
        fits=M.load(j['source'])
        x,k,b,low=[torch.from_numpy(info[t]) for t in ('atoms','k','box','lower')]
        edge=torch.tensor(info['pairs']).T
        zero=torch.zeros_like(x)
        one=torch.ones_like(k)
        check=E.Q.guard_for(info,O.graph(info)).check
        def pred(move,ratios):
            values=M.features(x+move,b,edge,k*ratios)
            return torch.stack([M.predict(f,values) for f in fits]).mean()
        def score(move,ratios):
            return (pred(move,ratios)+.30).relu().square()
        row['pred_initial']=float(pred(zero,one))
        row['stage']='optimize'
        fixed=torch.full((len(x),),arm=='springs',dtype=torch.bool)
        lo,hi=(one,one) if arm=='positions' else (.001*one,5*one)
        search=O.optimizer.search(score,zero,fixed,info['mean_rest'],check,k,lo,hi,
            displacement_cap=.70,max_cycles=40,exclude_fixed_stiffness=True)
        move,r=search.pop('move'),search.pop('ratios')
        wrapped,images=E.wrap_move(x,move,low,b)
        assert check(move,zero) and abs(float(k@(r-one)))<1e-9
        if arm=='positions':assert torch.equal(r,one)
        if arm=='springs':assert torch.equal(move,zero)
        assert abs(float(score(move,r))-search['final_score'])<1e-9
        row.update(pred_edited=float(pred(move,r)),steps=search['attempts'],stop=search['stop_reason'],
            max_move=float(move.norm(dim=1).max()/info['mean_rest']),min_ratio=float(r.min()),max_ratio=float(r.max()))
        save(folder/'optimization.json',search)
        row['stage']='export'
        receipt=E.export(info,folder/'edited',wrapped.numpy(),r.numpy(),move.numpy(),arm)
        x1,b1,ij1,k1,_=M.A.readnet(folder/'edited/network.lmp')
        features=M.features(*map(torch.from_numpy,(x1,b1,ij1.T,k1)))
        assert abs(float(torch.stack([M.predict(f,features) for f in fits]).mean())-row['pred_edited'])<1e-6
        save(folder/'freeze.json',dict(case=case,plan=seal,verification=receipt,continuous_move=move.tolist(),
            images=images.tolist(),ratios=r.tolist(),optimization=P.sha(folder/'optimization.json'),metrics=row))
        row['seal']=P.sha(folder/'freeze.json')
        save(folder/'seal.json',dict(sha256=row['seal'],time=time.time()))
        row['stage']='verify'
        F.OUT=OUT
        F.verify(row,folder)
    except E.B.ERRORS as e:
        row['error']=repr(e)
    save(folder/'result.json',row)
    return row
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    assert P.sha(M.OUT/'selection.json')=='4eb37c1a26c5c1404c1024453c9b29510fd661faf985fa1a16b540679fe5d49f'
    selection=read(M.OUT/'selection.json')
    assert P.sha(M.OUT/'plan.json')==selection['plan']
    for f,h in read(M.OUT/'plan.json')['hashes'].items():assert P.sha(Path(f))==h
    for f,h in read(D.OUT/'plan.json')['hashes'].items():assert P.sha(Path(f))==h
    jobs=[]
    for src,g in read(M.OUT/'plan.json')['groups'].items():
        if selection['selection'][src]['design']:
            jobs.extend(j for j in g['test'] if j['high'])
    jobs.sort(key=lambda j:(j['index'],j['source']))
    OUT.mkdir()
    shutil.copyfile(__file__,OUT/'design.py')
    files=[Path(__file__),Path(M.__file__),M.OUT/'selection.json',D.OUT/'plan.json',Path(E.__file__),Path(F.__file__),Path(O.optimizer.__file__),P.LMP]
    save(OUT/'plan.json',dict(rule=RULE,jobs=jobs,arms=ARMS,files={str(f):P.sha(f) for f in files},pid=os.getpid(),
          host=platform.node(),workers=8,torch=torch.__version__,python=sys.executable,time=time.time()))
    seal=P.sha(OUT/'plan.json')
    print(time.ctime(),'sealed',seal,len(jobs)*3,flush=True)
    save(OUT/'lock.json',dict(sha256=seal))
    rows=[];logged=set()
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        for future in as_completed([pool.submit(work,j,a,seal) for j in jobs for a in ARMS]):
            row=future.result()
            rows.append(row)
            print(time.ctime(),len(rows),row['case'],row.get('pred_edited'),row.get('box_reduction'),row.get('error'),flush=True)
            save(OUT/'results.json',rows)
            summary={}
            for src in M.SOURCES:
                total=sum(j['source']==src for j in jobs)
                for arm in ARMS:
                    name=src+'_'+arm
                    sub=[r for r in rows if r['source']==src and r['arm']==arm]
                    good=[r for r in sub if r['valid']]
                    a=dict(valid=len(good),finished=len(sub),total=total,failures=[r['case'] for r in sub if not r['valid']])
                    if good:
                        a.update({k:mean(r[k] for r in good) for k in ('pred_initial','pred_edited','box_original','box_edited','box_reduction','boundary_reduction')})
                        a.update(lower=sum(r['box_reduction']>0 for r in good),converted=sum(r['box_original']>0>r['box_edited'] for r in good))
                    summary[name]=a
                    if total and len(sub)==total and name not in logged:
                        logged.add(name)
                        msg=f"mean reduction {a['box_reduction']:.4f}, {a['lower']} lower, {a['converted']} converted" if good else 'no valid designs'
                        with D.INDEX.open('a') as f:print(f"- lens_static_mlp_low_design_v1 {name} {len(good)}/{total}, {msg}.",file=f)
            save(OUT/'summary.json',summary)
    assert len(rows)==len(jobs)*len(ARMS)
    save(OUT/'completed.json',dict(time=time.time(),valid=sum(r['valid'] for r in rows),total=len(rows),
        files={k:P.sha(OUT/k) for k in ['results.json','summary.json','plan.json']}))
if __name__=='__main__':main()
