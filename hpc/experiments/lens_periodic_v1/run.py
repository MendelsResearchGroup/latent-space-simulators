"""Matched periodic position edits against one frozen low-p calibration target."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import sys, os, time, platform, shutil
import numpy as np
import torch
from hpc.experiments.lens_one_target_budget_v1 import run as B
from high_t_opt.incremental_geometry import ContextChecker
from lss.engineering.periodic import wrap_move

P,O,V,T,save,read = B.P,B.O,B.V,B.T,B.save,B.read
OUT=T.DATA/'lens_periodic_v1'
RULE="""First three high-p development ranks per family, same pristine box and connectivity, same
frozen edge AE40 seed 123 and calibration target node 70 as lens_one_target_budget_v1.
Positions only, all nodes movable. Minimize squared native 2D distance at zero compression
with wrapped inputs. Audit image sensitivity with continuous endpoint coordinates separately.
Keep continuous paths for topology, .035 mean length node steps, .70 net cap, length ratios
[.25,1.75], swept collision checks including periodic images, K unchanged. Single start,
terminal state up to 150 cycles. Seal each before LAMMPS. Same 1e-7 K seed 904298+ID, 51 frames
with unwrapped output. Primary box p OLS10-50 vs original and frozen position-150 control.
Secondary boundary p using the edited side groups held fixed through verification. Report all
including failures. No response feedback. Exploratory development, no held-out selection."""
class PeriodicCheck(ContextChecker):
    """Use the original periodic edge and path checks, without a side-membership test."""
    def endpoint(self,position):
        if not torch.isfinite(position).all():
            return False
        v=position[self.edges[1]]-position[self.edges[0]]
        lengths=(v-self.box*torch.round(v/self.box)).norm(dim=1)
        if ((lengths<.25*self.lengths)|(lengths>1.75*self.lengths)).any():
            return False
        d=position[self.pairs[1]]-position[self.pairs[0]]
        return bool((d-self.box*torch.round(d/self.box)).norm(dim=1).min()>=self.minimum)

def guard_for(info,r):
    old,=O.guard(info,r).checkers
    check=PeriodicCheck(old.net,old.context)
    # In continuous coordinates, include more copies if a swept segment could reach them.
    span=np.ptp(info['atoms'],axis=0)+2*(.7*info['mean_rest']+1.75*float(check.lengths.max()))
    if np.any(span+check.planar.target_clearance>=2*info['box']):
        raise ValueError('Insufficient periodic images for the allowed position range')
    return check

def write_design(folder,info,dx,guard):
    final=info['atoms']+dx
    lower=info['lower']
    size=info['box']
    if not ((final>=lower)&(final<lower+size)).all():
        raise ValueError('Noncanonical export')
    check=B.export(folder,dict(info,fixed=np.zeros_like(info['fixed'])),dx,np.ones_like(info['k']))
    lines=(folder/'network.lmp').read_text().splitlines()
    actual=np.array([lines[info['atom_locations'][i]].split()[4:6] for i in range(len(dx))],float)
    assert np.max(abs(actual-final))<6e-11 and ((actual>=lower)&(actual<lower+size)).all()
    # Use the canonical edited graph for verification, with continuous coordinates through compression.
    from graph_utils import directional_side_indices_from_box
    guard.probe.x=torch.from_numpy(actual)
    sides=directional_side_indices_from_box(guard.probe,quantile=.1)
    check.update(atoms=actual.tolist(),sides={k:v.tolist() for k,v in sides.items()})
    script=folder/'in.compression'
    text=script.read_text()
    assert text.count('id type x y z vx')==1
    script.write_text(text.replace('id type x y z vx','id type x y z xu yu vx'))
    check['script_sha256']=P.sha(script)
    return check

def design(job,folder):
    info,prior=V.prepare(job['rank'],job['source'])
    assert all(job[k]==v for k,v in prior.items()) and job['original']==info['original_sha256']
    r=O.graph(info)
    checker=guard_for(info,r)
    model=T.OptModel('edge')
    target=torch.tensor(job['target']['z'],dtype=torch.double)
    ref,lo,cell=[torch.from_numpy(info[k]) for k in ('atoms','lower','box')]
    zero=torch.zeros_like(ref)
    ones=torch.ones_like(torch.from_numpy(info['k']))
    fixed=torch.zeros(len(ref),dtype=torch.bool)
    calls=0
    def score(move,ratio):
        nonlocal calls
        wrapped,image=wrap_move(ref,move,lo,cell)
        if torch.is_grad_enabled() and move.requires_grad:
            calls+=1
            if calls==1 or calls%10==0:
                save(folder/'activity.json',dict(cycle=calls,wrapped=int(image.any(1).sum()),time=time.time()))
        return (model.latent(r,wrapped,ratio.log())-target).square().sum()
    result=O.optimizer.search(score,zero,fixed,info['mean_rest'],checker.check,torch.from_numpy(info['k']),
                              ones,ones,displacement_cap=.7,max_cycles=150,exclude_fixed_stiffness=True)
    move=result.pop('move')
    assert torch.equal(result.pop('ratios'),ones) and checker.check(move,zero)
    with torch.no_grad():
        dx,image=wrap_move(ref,move,lo,cell)
        assert torch.allclose(dx+image*cell,move,rtol=0,atol=1e-12)
        assert abs(float(score(zero,ones).sqrt())-job['initial_distance'])<1e-9
        z=model.latent(r,dx,ones.log())
        continuous=model.latent(r,move,ones.log())
        distance=float((z-target).norm())
        assert abs(distance**2-result['final_score'])<1e-9
        assert move.norm(dim=1).max()<=.7*info['mean_rest']+1e-10
    save(folder/'search.json',result)
    receipt=write_design(folder/'edited',info,dx.numpy(),checker)
    changed=move.norm(dim=1).numpy()>1e-8
    metrics=dict(distance=distance,continuous_distance=float((continuous-target).norm()),
        image_sensitivity=float((continuous-z).norm()),cycles=result['attempts'],stop=result['stop_reason'],
        wrapped=int(image.any(1).sum()),former_side_count=int(info['fixed'].sum()),
        former_sides_moved=int((changed&info['fixed']).sum()),moved=int(changed.sum()),nodes=len(move))
    return dict(verification=receipt,metrics=metrics,continuous_move=move.tolist(),images=image.tolist(),
                former_sides=info['sides'],z=z.tolist(),search=P.sha(folder/'search.json'))

def work(job,seal):
    case=f"{job['source']}_{job['index']:05d}_positions"
    folder=OUT/case
    folder.mkdir()
    row=dict(job,case=case,valid=False,stage='design')
    try:
        assert P.sha(OUT/'plan.json')==seal
        record=design(job,folder)
        save(folder/'freeze.json',dict(plan=seal,case=case,**record))
        digest=P.sha(folder/'freeze.json')
        save(folder/'seal.json',dict(time=time.time(),sha256=digest))
        row.update(record['metrics'],stage='verification',seal=digest)
        assert digest==P.sha(folder/'freeze.json')
        result=P.verify(folder/'edited',record['verification'])
        save(folder/'edited/response.json',result)
        assert result['lammps_sha256']==P.sha(P.LMP) and result['geometry_frames_checked']==51
        if not result['valid']:
            raise ValueError(str(result['geometry_first_bad']))
        assert result['frames_valid']==51 and result['box_fit_valid_frames']==41
        for key in ('box','boundary'):
            val=result['p_'+key+'_fit_10_50']
            row[key+'_edited']=val
            row[key+'_reduction']=job[key+'_original']-val
        row.update(valid=True,stage='complete',extra_vs_fixed=job['box150']-row['box_edited'])
    except B.ERRORS as e:
        import traceback
        row.update(error=repr(e),traceback=traceback.format_exc())
    save(folder/'result.json',row)
    return row

def main():
    os.nice(12)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=False)
    parent=B.OUT/'plan.json'
    assert P.sha(parent)==read(B.OUT/'lock.json')['sha256']=='e8b04b843a3e349d9eb1a8fad155a003777be897ac93fe2831a98f86744e3cab'
    old=read(parent)
    assert P.sha(P.LMP)==old['lammps']
    for path,digest in old['dependencies'].items():
        assert P.sha(P.ROOT.parent/path)==digest,path
    extra={}
    for path in [Path(__file__),Path(B.__file__),Path(sys.modules[wrap_move.__module__].__file__),
                 P.ROOT.parent/'lss-dependencies/MetaForge/src/auxetic/thermal.py']:
        extra[str(path)]=P.sha(path)
        shutil.copyfile(path,OUT/(path.parent.name+'_'+path.name))
    jobs=[j for j in old['inputs'] if j['arm']=='positions' and j['rank']<=3]
    assert len(jobs)==6
    save(OUT/'plan.json',dict(parent=P.sha(parent),dependencies=old['dependencies'],script_hashes=extra,
        lammps=old['lammps'],ae=old['ae'],seed=123,host=platform.node(),pid=os.getpid(),time=time.time(),
        python=sys.executable,torch=torch.__version__,rule=RULE,jobs=jobs,workers=4))
    seal=P.sha(OUT/'plan.json')
    save(OUT/'lock.json',dict(sha256=seal,time=time.time()))
    print('locked',seal,flush=True)
    rows=[]
    with ProcessPoolExecutor(4,mp_context=get_context('fork')) as pool:
        tasks=[pool.submit(work,j,seal) for j in jobs]
        for task in as_completed(tasks):
            row=task.result()
            print(time.ctime(),row['case'],row.get('box_edited'),row.get('traceback',''),flush=True)
            rows.append(row)
            save(OUT/'results.json',rows)
    assert len(rows)==6
    save(OUT/'completed.json',dict(results=P.sha(OUT/'results.json'),time=time.time()))
    with (P.ROOT/'notebooks/latent_space/experiment_results_index.md').open('a') as f:
        print('\nlens_periodic_v1 [all results](../results/lens_periodic_v1/results.json). Mean box p original / fixed / periodic on matched valid rows.',file=f)
        for src in V.SOURCES:
            good=[r for r in rows if r['source']==src and r['valid']]
            fail=[r['case'] for r in rows if r['source']==src and not r['valid']]
            means=[round(float(np.mean([r[k] for r in good])),4) for k in ('box_original','box150','box_edited')] if good else []
            print(src,f'{len(good)}/3 valid',means,'failed',fail,file=f)
if __name__=='__main__':
    main()
