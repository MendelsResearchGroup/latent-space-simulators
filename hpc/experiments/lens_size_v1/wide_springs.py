"""Matched AE1 intervention. Vary spring stiffnesses only, starting from pristine originals."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from statistics import mean
from pathlib import Path
import os, platform, shutil, sys, time
import numpy as np
import torch
from . import design as D
from .analyze_geometry import readnet
from . import analyze_geometry
P,save,read=D.P,D.save,D.read
SRC=D.STUDY/'one'
OUT=D.STUDY/'one_wide_springs'
WORKERS=6
RULE="""Use only the frozen AE1 plans and node reference 70. Unchanged zero-displacement
latent target, 3 encoders (123,456,1024), 71 pristine networks. First ID228 node and
217 stiffness, then remainder of the same high-p subset (8+10), then all other networks.
Spring stiffness-only optimizer as in AE40 springs arm: every node fixed, no change
of connectivity, spring K ratios [0.001,5] fixed total, 0.08 step, backtracking, terminal
accepted state at max 150 iterations; no simulator-in-loop, selection or restarts.
Seal before LAMMPS. Same 1e-7 K, seed 904298+ID, box p OLS10-50, boundary sensitivity.
Report valid/total, original minus modified p and conversions by source and seed.
Verify unchanged coordinates, sum K and dispersion. Count invalid outcomes as nonwins.
Compare paired designs from the high subset with previous position-only endpoints."""
# Frozen variant of lens_invariant_v1.engineering.optimize for springs only.
E=D.F.E
load_opt,O,Q,wrap_move=E.load_opt,E.O,E.Q,E.wrap_move

def optimize(info, job, folder, seed):
    model = load_opt(seed)
    r = O.graph(info)
    target = torch.as_tensor(job["target"]["z"], dtype=torch.float64)
    ref, lower, cell = (torch.from_numpy(info[k]) for k in ("atoms", "lower", "box"))
    zero = torch.zeros_like(ref)
    k = torch.from_numpy(info["k"])
    one = torch.ones_like(k)
    assert job["arm"] == "springs"
    fixed = torch.ones(len(ref), dtype=torch.bool)
    lo, hi = .001 * one, 5 * one
    checker = Q.guard_for(info, r).check
    calls = 0
    started = time.time()

    def encode(move, ratios):
        wrapped, _ = wrap_move(ref, move, lower, cell)
        return model.latent(r, wrapped, ratios.log())

    def score(move, ratios):
        nonlocal calls
        if torch.is_grad_enabled() and move.requires_grad:
            calls += 1
            if calls == 1 or calls % 25 == 0:
                save(folder / "activity.json", dict(cycle=calls, seconds=time.time()-started))
        return (encode(move, ratios) - target).square().sum()

    with torch.no_grad():
        initial = float(score(zero, one).sqrt())
    search = O.optimizer.search(score, zero, fixed, info["mean_rest"], checker,
                                k, lo, hi, displacement_cap=.7, max_cycles=150,
                                exclude_fixed_stiffness=True)
    move, ratios = search.pop("move"), search.pop("ratios")
    if search["attempts"] != calls or not checker(move, zero):
        raise ValueError("Optimizer trajectory mismatch")
    with torch.no_grad():
        wrapped, images = wrap_move(ref, move, lower, cell)
        if not torch.allclose(wrapped + images * cell, move, atol=1e-12, rtol=0):
            raise ValueError("Image error")
        if (move[fixed] != 0).any() or move.norm(dim=1).max() > .7*info["mean_rest"]+1e-10:
            raise ValueError("Position budget violation")
        if (ratios < lo-1e-12).any() or (ratios > hi+1e-12).any() or abs(float(k@(ratios-one))) > 1e-9:
            raise ValueError("K budget violation")
        z = encode(move, ratios)
        torch.testing.assert_close(z,model.latent(r,move,ratios.log()),atol=1e-10,rtol=1e-10)
        distance = float((z-target).norm())
        if abs(distance**2-search["final_score"]) > 1e-9:
            raise ValueError("Final model score mismatch")
    save(folder / "trace.json", search.pop("history"))
    save(folder / "optimization.json", dict(search, trace=P.sha(folder / "trace.json")))
    return wrapped.numpy(), move.numpy(), ratios.numpy(), images.numpy(), dict(
        initial_distance=initial, distance=distance, z=z.tolist(),
        cycles=search["attempts"], stop=search["stop_reason"],
        wrapped_nodes=int(images.any(1).sum()),
        max_move_fraction=float(move.norm(dim=1).max())/info["mean_rest"],
        changed_springs=int(((ratios-1).abs()>1e-8).sum()))


def prepare():
    assert P.sha(D.OUT/'plan.json')=='31856fa5119f805254c9e2b429a3cd81312064c778fcc7c15d134f0f1a8fa115'
    parent=read(D.OUT/'plan.json')
    for f,h in parent['hashes'].items():assert P.sha(Path(f))==h,f
    OUT.mkdir()
    tasks=[]
    plans={}
    for seed in D.SEEDS:
        src=SRC/f'n1_s{seed}'
        dst=OUT/src.name
        dst.mkdir()
        seal=read(src/'lock.json')['sha256']
        assert seal==P.sha(src/'plan.json')
        plan=read(src/'plan.json')
        assert plan['parent']==P.sha(D.OUT/'plan.json') and plan['n']==1
        (dst/f's{seed}').symlink_to((src/f's{seed}').resolve(),target_is_directory=True)
        digest=P.sha(dst/f's{seed}/ae.pt')
        jobs=[]
        for j in plan['jobs']:
            assert j['target']['ae']==digest and j['target']['index']==70 and j['target']['source']=='node_low'
            assert j['arm']=='periodic_positions'
            job=dict(j,arm='springs',case=j['case'].removesuffix('_periodic_positions')+'_springs')
            jobs.append(job)
        save(dst/'plan.json',dict(rule=RULE,parent=seal,jobs=jobs,seed=seed))
        lock=P.sha(dst/'plan.json')
        save(dst/'lock.json',dict(sha256=lock))
        plans[seed]=lock
        tasks.extend((1,dst,j,lock) for j in jobs)
    assert len(tasks)==len({t[2]['case'] for t in tasks})==213
    tasks.sort(key=lambda t:(not t[2]['original']['high'],D.SEEDS.index(t[2]['seed']),
                (t[2]['original']['source'],t[2]['original']['index']) not in [('node_low',228),('stiffness_low',217)],
                t[2]['original']['index']))
    code={}
    for file in [__file__,analyze_geometry.__file__,D.__file__]:
        f=Path(file)
        code[f.name]=P.sha(f)
        shutil.copyfile(f,OUT/f.name)
    save(OUT/'plan.json',dict(job='lens_one_wide_springs_v1',rule=RULE,plans=plans,code=code,workers=WORKERS,
        host=platform.node(),python=sys.executable,torch=torch.__version__,pid=os.getpid(),time=time.time()))
    save(OUT/'lock.json',dict(sha256=P.sha(OUT/'plan.json')))
    print(time.ctime(),'sealed',P.sha(OUT/'plan.json'),len(tasks),flush=True)
    return tasks
def run(task):
    _,folder,j,_=task
    row=D.work(*task)
    if not row['valid']:return row
    case=folder/j['case']
    receipt=read(case/'freeze.json')
    assert P.sha(case/'freeze.json')==row['seal']
    assert not np.any(receipt['continuous_move']) and not np.any(receipt['images'])
    u=Path(j['original']['folder'])/'network.lmp'
    v=case/'edited/network.lmp'
    assert P.sha(v)==receipt['verification']['network_sha256']
    x,b,ij,k,vec=readnet(u)
    y,c,kl,new,vec1=readnet(v)
    assert np.allclose(x,y,rtol=0,atol=1e-9) and np.array_equal(ij,kl) and np.array_equal(b,c)
    order=np.lexsort(np.sort(ij,axis=1).T[::-1])
    assert abs(sum(k)-sum(new))<=1e-8*len(k) and np.allclose((new/k)[order],receipt['ratios'],rtol=0,atol=1e-7)
    assert min(new/k)>=.001-1e-7 and max(new/k)<=5+1e-7
    q=np.loadtxt(case/'edited/compression.dat',skiprows=1)[:,2:4]
    assert q.shape==(51,2)
    a,d=np.arange(-20,21)@(q/q[0]-1)[10:]
    assert abs(-d/a-row['box_edited'])<1.e-7
    ratios=np.asarray(receipt["ratios"])
    row.update(min_ratio=float(ratios.min()),max_ratio=float(ratios.max()),
               n_springs=len(k),below_one_percent=int((ratios<.01).sum()),
               at_lower_bound=int((ratios<=.001+1e-10).sum()),at_upper_bound=int((ratios>=5-1e-10).sum()))
    row.update(k_mean=float(k.mean()),new_k_mean=float(new.mean()),k_std=float(k.std()),
               new_k_std=float(new.std()),mean_abs_ratio_change=float(np.mean(abs(new/k-1))),
               latent_closure=1-row['distance']/row['initial_distance'])
    if row['high']:
        prev=SRC/f"n1_s{row['seed']}"/j['case'].replace('_springs','_periodic_positions')
        old=read(prev/'result.json')
        assert old['valid'] and old['seal']==P.sha(prev/'freeze.json')
        assert old['network_sha256']==row['network_sha256'] and old['reference_z']==row['reference_z']
        assert old['box_original']==row['box_original']
        row.update(position_reduction=old['box_reduction'],position_seal=old['seal'])
    return row
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    E.optimize=optimize
    tasks=prepare()
    rows=[]
    logged=set()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('fork')) as pool:
        for future in as_completed([pool.submit(run,t) for t in tasks]):
            row=future.result()
            rows.append(row)
            print(time.ctime(),len(rows),row['case'],row.get('box_reduction'),row.get('error'),flush=True)
            save(OUT/'results.json',rows)
            summary=D.metrics(rows)
            save(OUT/'summary.json',summary)
            for k,v in summary.items():
                if k in logged or v['finished']!=v['planned']:continue
                logged.add(k)
                msg=f"mean reduction {v['mean']:.4f} ± {v['sd']:.4f}, {sum(f['converted'] for f in v['fits'].values())} conversions" if 'mean' in v else 'see individual failures'
                with D.INDEX.open('a') as fp:print(f"- lens_one_wide_springs_v1 {k} {v['valid']}/{v['planned']}, {msg}.",file=fp)
    assert len({r['case'] for r in rows})==len(rows)==213
    save(OUT/'completed.json',dict(time=time.time(),total=len(rows),valid=sum(r['valid'] for r in rows),
        files={k:P.sha(OUT/k) for k in ('plan.json','results.json','summary.json')}))
if __name__=='__main__':main()
