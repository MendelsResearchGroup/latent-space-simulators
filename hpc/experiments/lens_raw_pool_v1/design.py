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
from hpc.experiments.lens_static_mlp_v1 import design as protocol

def work(j,arm,seal):
    # Bind the prior intervention protocol to the pooled model in this worker only.
    protocol.M,protocol.OUT=M,OUT
    return protocol.work(j,arm,seal)

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    assert P.sha(M.OUT/'selection.json')=='ebb6573166317634b2506d67ed86cd24144eb5514b6c3df944332ce8868a2352'
    selection=read(M.OUT/'selection.json')
    assert P.sha(M.OUT/'plan.json')==selection['plan']
    for f,h in read(M.OUT/'plan.json')['hashes'].items():assert P.sha(Path(f))==h
    for f,h in read(D.OUT/'plan.json')['hashes'].items():assert P.sha(Path(f))==h
    assert P.sha(Path(protocol.__file__))=='451910cdac8ef975d5403bd97289ab1770ac1a569f07c62733c9236ebe136c17'
    jobs=[]
    for src,g in read(M.OUT/'plan.json')['groups'].items():
        if selection['selection'][src]['design']:
            jobs.extend(j for j in g['test'] if j['high'])
    jobs.sort(key=lambda j:(j['index'] not in (205,212), j['index'],j['source']))
    OUT.mkdir()
    shutil.copyfile(__file__,OUT/'design.py')
    files=[Path(__file__),Path(protocol.__file__),Path(M.G.__file__),Path(M.__file__),M.OUT/'selection.json',D.OUT/'plan.json',Path(E.__file__),Path(F.__file__),Path(O.optimizer.__file__),P.LMP]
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
                        with D.INDEX.open('a') as f:print(f"- lens_raw_pool_low_design_v1 {name} {len(good)}/{total}, {msg}.",file=f)
            save(OUT/'summary.json',summary)
    assert len(rows)==len(jobs)*len(ARMS)
    save(OUT/'completed.json',dict(time=time.time(),valid=sum(r['valid'] for r in rows),total=len(rows),
        files={k:P.sha(OUT/k) for k in ['results.json','summary.json','plan.json']}))
if __name__=='__main__':main()
