"""Post hoc elasticity of sealed designs, independent of optimization and model fitting."""
import json, os, platform, sys, time, shutil, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, stdev
import numpy as np
import scipy
from hpc.experiments.lens_size_v1 import analyze_geometry as old
sys.path.insert(0, str(Path(__file__).resolve().parents[4]/'lss-dependencies/MetaForge/src'))
from lss.engineering import normal_moduli as nm
from lss.engineering import linear_response as lr

read,sha = old.read,old.h
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/'notebooks/results'
FRESH = BASE/'lens_gap_fresh_v1'
AE = BASE/'lens_size_v1/ablation_v1'
GAP = BASE/'lens_size_v1/pattern_v1'
OUT = BASE/'lens_gap_mechanics_v1/mechanics'
DRAWS = 50
RULE = """No new edits. All 10 earlier high-p originals and all 20 fresh topologies under
both laws, with all verified endpoints. Original, direct gap and its three randomized
controls, plus AE1 trained, angular-blocked and untrained at 123/456/1024 on earlier ten.
Stress-free harmonic linearization, minimum-image physical bonds with k fixed, strain
axes fixed, no shear, free transverse stress. Compare C = B - N, normal coupling C12,
p=C12/C22 and internal displacement per unit axial compression. Check against independent
force-balance solve and measured low-T box p OLS10-50. As diagnostic, restrain top ceil(10%)
widest-gap nodes to affine motion vs 50 random sets without replacement matched for
degree counts. Same RNG per topology across arms and laws (20261227 + 2*ID + indicator
for earlier stiffness family). Primary controls are paired by original. No response-based
filtering. This identifies relaxation under a linear model, not full finite-T dynamics."""


def save(name,data):
    path = OUT/name
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)


def readgraph(path):
    lines = path.read_text().splitlines()
    def table(section,count):
        idx = next(i for i,v in enumerate(lines) if v.startswith(section+' #'))+2
        data = np.array([list(map(float,l.split())) for l in lines[idx:idx+count]])
        assert len(data)==count
        return data[np.argsort(data[:,0])]
    sizes = {l.split()[1]:int(l.split()[0]) for l in lines[:10] if len(l.split())==2}
    n,m = sizes['atoms'],sizes['bonds']
    if sizes['angles']:
        assert np.max(abs(table('Angle Coeffs',sizes['angles'])[:,1]))==0
    x = table('Atoms',n)[:,4:6]
    box = np.array([float(l.split()[1])-float(l.split()[0]) for l in lines if 'xlo xhi' in l or 'ylo yhi' in l])
    bonds = table('Bonds',m)
    ij = bonds[:,2:4].astype(int)-1
    k = table('Bond Coeffs',m)[bonds[:,1].astype(int)-1,1]
    return x,box,ij,k


def plan():
    jobs = []
    paths = [Path(__file__),Path(nm.__file__),Path(lr.__file__),Path(old.__file__),AE/'recipe.json',
             FRESH/'original_records.json',FRESH/'completed.json',FRESH/'summary.json']
    for d in (AE,GAP):
        assert sha(d/'results.json')==read(d/'completed.json')['hashes']['results.json']
        paths += [d/'results.json',d/'completed.json']
    originals = read(AE/'recipe.json')['jobs']+read(FRESH/'original_records.json')['records']
    inputs = {}
    for j in originals:
        s = j.get('family',j['source'])
        item = dict(source=s,index=j['index'],original=j['folder'],network_sha256=j['network_sha256'],
                    baseline_sha256=j['baseline_sha256'],arm='original',seed=0,p=j['box_original'])
        inputs[s,j['index']] = item
        jobs.append(item)
    def add(r,folder):
        assert r['valid']
        s = r.get('family',r['source'])
        base = inputs[s,r['index']]
        assert r['network_sha256']==base['network_sha256'] and abs(r['box_original']-base['p'])<1e-10
        arm = r['arm']
        seed = int(arm[6:]) if arm.startswith('random') else r.get('seed',0)
        jobs.append(dict(base,arm='random' if arm.startswith('random') else arm,seed=seed,p=r['box_edited'],
                         seal=r['seal'],response=r['response_sha256'],folder=str(folder)))
    for r in read(AE/'results.json'):
        add(r,Path(r['archive']) if r['arm']=='trained' else AE/r['case'])
    for r in read(GAP/'results.json'):
        add(r,GAP/r['case'])
    for stage in ('first_pair','remaining'):
        d = FRESH/'designs'/stage
        assert sha(d/'verified_records.json')==read(d/'verification_complete.json')['records']
        paths.extend([d/'verified_records.json',d/'verification_complete.json'])
        for r in read(d/'verified_records.json')['records']:
            add(r,d/r['case'])
    assert len(set((j['source'],j['index'],j['arm'],j['seed']) for j in jobs))==len(jobs)==340
    def priority(j):
        first = j['index'] in (205,212)
        return (0 if first and j['seed'] in (0,123) else 1 if j['index']==300 else 2 if first else 3,
                j['index'],j['source'],j['arm']!='original',j['seed'],j['arm'])
    jobs.sort(key=priority)
    OUT.mkdir(parents=True)
    for path in paths:
        if path.suffix=='.py':
            shutil.copyfile(path,OUT/path.name)
    save('plan.json',dict(rule=RULE,host=platform.node(),python=sys.executable,pid=os.getpid(),
         numpy=np.__version__,scipy=scipy.__version__,time=time.time(),workers=4,draws=DRAWS,
         files={str(p):sha(p) for p in paths},jobs=jobs))
    save('lock.json',dict(sha256=sha(OUT/'plan.json')))
    return jobs


def run(j):
    row = dict(j,valid=False)
    try:
        folder = Path(j['original'])
        path = folder/'network.lmp'
        assert sha(path)==j['network_sha256'] and sha(folder/'baseline.json')==j['baseline_sha256']
        original = readgraph(path)
        if j['arm']!='original':
            d = Path(j['folder'])
            assert sha(d/'freeze.json')==j['seal']==read(d/'seal.json')['sha256']
            path = d/'edited/network.lmp'
            assert sha(path)==read(d/'freeze.json')['verification']['network_sha256']
            response = d/'edited/response.json'
            assert sha(response)==j['response']
        else:
            response = folder/'baseline.json'
        assert abs(j['p']-read(response)['p_box_fit_10_50'])<1e-10
        graph = readgraph(path)
        for oldv,newv in zip(original[1:],graph[1:]):
            np.testing.assert_allclose(oldv,newv,atol=6e-11,rtol=0)
        rng = 20261227+2*j['index']+int(j['source']=='stiffness_low')
        result = nm.normal_response(*graph,np.random.default_rng(rng),DRAWS)
        p_check = lr.equilibrium(*graph)[0]
        assert abs(p_check-result['p_linear'])<1e-8
        row.update(result,valid=True,rng=rng,graph_sha256=sha(path),
                   error_abs=abs(result['p_linear']-j['p']),check_abs=float(abs(p_check-result['p_linear'])))
    except (ValueError,AssertionError,RuntimeError,OSError,KeyError,np.linalg.LinAlgError) as e:
        row.update(error=repr(e),trace=traceback.format_exc())
    return row


def summarize(rows):
    summary = {}
    for s,a in sorted({(r['source'],r['arm']) for r in rows}):
        group = [r for r in rows if (r['source'],r['arm'])==(s,a)]
        valid = [r for r in group if r['valid']]
        v = dict(valid=len(valid),total=len(group),positive_excess=sum(r['excess_clamping']>0 for r in valid),
                 negative=sum(r['p_linear']<0 for r in valid),failures=[r['index'] for r in group if not r['valid']])
        if valid:
            for k in ('p','p_linear','affine_p','C12','C22','affine12','nonaffine12','young_x','bulk_dilation',
                      'deviatoric','nonaffine_rms','mean_gap','p_top_clamped','p_control','excess_clamping','error_abs'):
                v[k]=mean(r[k] for r in valid)
            v['by_seed']={str(seed):dict(p_linear=mean(r['p_linear'] for r in valid if r['seed']==seed),
                valid=sum(r['seed']==seed for r in valid)) for seed in sorted({r['seed'] for r in valid})}
        summary[s+'/'+a]=v
    return summary


def main():
    os.nice(8)
    jobs = plan()
    rows=[]
    print(time.ctime(),'sealed',sha(OUT/'plan.json'),len(jobs),flush=True)
    with ProcessPoolExecutor(4,mp_context=get_context('fork')) as pool:
        for phase in (jobs[:12],jobs[12:]):
            for f in as_completed([pool.submit(run,j) for j in phase]):
                r = f.result()
                rows.append(r)
                if len(rows)<=12 or len(rows)%20==0 or not r['valid']:
                    print(time.ctime(),len(rows),r['source'],r['index'],r['arm'],r.get('p_linear'),r.get('error'),flush=True)
                if len(rows)==12 or len(rows)%40==0 or len(rows)==len(jobs):
                    save('results.json',rows)
                    save('summary.json',summarize(rows))
    save('completed.json',dict(total=len(rows),valid=sum(r['valid'] for r in rows),
         time=time.time(),hashes={k:sha(OUT/k) for k in ('plan.json','results.json','summary.json')}))


if __name__=='__main__':
    main()
