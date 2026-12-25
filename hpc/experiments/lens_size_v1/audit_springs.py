"""Read-only recovery from sensitivity of the relative-ratio check to 10-decimal text."""
from pathlib import Path
import os,sys,platform,time,shutil
import numpy as np
from . import design as D
from .analyze_geometry import readnet
from .length_springs import lengths
read,save,sha=D.read,D.save,D.P.sha
OUT=D.STUDY/'spring_export_audit'
SOURCES=[('one_springs',.5,2.,'441c46314c8568181bf0ddba502aa753754ed6cbaca2c2d0d3bf634c96793c7b'),
         ('one_wide_springs',.001,5.,'6f972740848cf1f903d43d09f2cb4608415cfa36096d13c80f7fe84ed2661d92')]
def check(parent,j,seal,lo,hi):
    folder=parent/j['case']
    row=read(folder/'result.json')
    row.update(n=1,result_sha=sha(folder/'result.json'))
    if not row['valid']:return row
    rec=read(folder/'freeze.json')
    assert row['seal']==sha(folder/'freeze.json')==read(folder/'seal.json')['sha256']
    assert rec['plan']==seal and rec['case']==j['case']==row['case']
    assert not np.any(rec['continuous_move']) and not np.any(rec['images'])
    u=Path(j['original']['folder'])/'network.lmp'
    v=folder/'edited/network.lmp'
    assert sha(u)==row['network_sha256']==j['original']['network_sha256']
    assert sha(v)==rec['verification']['network_sha256']
    assert sha(v.parent/'response.json')==row['response_sha256']
    x,b,ij,k,_=readnet(u)
    y,c,kl,new,_=readnet(v)
    assert np.array_equal(x,y) and np.array_equal(ij,kl) and np.array_equal(b,c) and lengths(u)==lengths(v)
    order=np.lexsort(np.sort(ij,axis=1).T[::-1])
    k,new=k[order],new[order]
    r=np.asarray(rec['ratios'])
    assert (r>=lo-1.e-12).all() and (r<=hi+1.e-12).all() and abs(k@(r-1))<1.e-9
    assert np.all(new>0) and abs(k.sum()-new.sum())<=5.1e-11*len(k)
    # Same absolute precision as the original exporter. Check literal nearest rounding too.
    error=float(np.abs(new-k*r).max())
    assert error<=5.1e-11 and np.array_equal(new,np.array([float(f'{z:.10f}') for z in k*r]))
    q=np.loadtxt(v.parent/'compression.dat',skiprows=1)[:,2:4]
    assert q.shape==(51,2)
    a,d=np.arange(-20,21)@(q/q[0]-1)[10:]
    assert abs(-d/a-row['box_edited'])<1.e-7 and abs(row['box_original']-row['box_edited']-row['box_reduction'])<1e-10
    row.update(max_k_error=error,max_ratio_error=float(abs(new/k-r).max()),min_k=float(k.min()),
               latent_closure=1-row['distance']/row['initial_distance'])
    return row
def main():
    os.nice(12)
    OUT.mkdir()
    files={}
    for f in [__file__,D.__file__,sys.modules[readnet.__module__].__file__,sys.modules[lengths.__module__].__file__]:
        files[str(f)]=sha(Path(f))
        shutil.copyfile(f,OUT/Path(f).name)
    save(OUT/'plan.json',dict(sources=SOURCES,code=files,host=platform.node(),python=sys.executable,
         pid=os.getpid(),time=time.time(),rule=__doc__))
    for name,lo,hi,h in SOURCES:
        src=D.STUDY/name
        job='lens_'+name+'_v1'
        end=D.STUDY.parent/'remote_jobs'/job/'completed.json'
        while not end.exists():time.sleep(10)
        assert sha(src/'plan.json')==h
        rows=[]
        for seed in D.SEEDS:
            root=src/f'n1_s{seed}'
            seal=sha(root/'plan.json')
            assert seal==read(src/'plan.json')['plans'][str(seed)]
            for j in read(root/'plan.json')['jobs']:
                try:row=check(root,j,seal,lo,hi)
                except (AssertionError,ValueError,OSError,KeyError) as e:
                    row=dict(j['original'],seed=seed,n=1,valid=False,case=j['case'],stage='audit',error=repr(e))
                rows.append(row)
        assert len(rows)==len({x['case'] for x in rows})==213
        stats=D.metrics(rows)
        valid=[r for r in rows if r['valid']]
        errors=[r['case'] for r in valid if r['max_ratio_error']>1.e-7]
        save(OUT/(name+'.json'),dict(source_status=read(end),results=rows,summary=stats,ratio_flags=errors))
        msg=f"- {job} post-run audit, {len(valid)}/213 valid, {len(errors)} ratio flags at 1e-7. "
        for key,g in stats.items():
            if key.endswith('_all'):
                msg+=f"{key} {g['valid']}/{g['planned']} "
                if 'mean' in g:msg+=f"mean p reduction {g['mean']:.4f} ± {g['sd']:.4f}. "
        print(msg,errors,flush=True)
        with D.INDEX.open('a') as fp:print(msg.strip(),file=fp)
    save(OUT/'completed.json',{p.name:sha(p) for p in OUT.glob('*.json')})
if __name__=='__main__':main()
