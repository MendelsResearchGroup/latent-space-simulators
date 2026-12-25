"""Post-hoc linear response of a saved design; no new designs or LAMMPS."""
from .analyze_geometry import readnet,root,read,h
import numpy as np
from pathlib import Path
import time,platform,sys,json
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
def analyze(j,seed,draw_count):
    rng=np.random.default_rng(seed)
    edited=root/f"n1_s{j['seed']}"/j['case']/'edited/network.lmp'
    source=Path(j['original']['folder'])/'network.lmp'
    pos,box,ij,k,v=readnet(edited)
    assert h(edited)==read(edited.parent.parent/'freeze.json')['verification']['network_sha256']
    N=len(pos)
    adj=[[] for _ in pos]
    for (i,l),angle in zip(ij,np.arctan2(v[:,1],v[:,0])):
        adj[i].append(angle);adj[l].append(angle+np.pi)
    degree=np.array(list(map(len,adj)))
    angles=[np.sort(np.asarray(a)%(2*np.pi)) for a in adj]
    gaps=np.degrees([np.diff(a,append=a[0]+2*np.pi).max() for a in angles])
    sites=np.where(gaps>180)[0]
    assert len(sites)>0
    L=np.linalg.norm(v,axis=1)
    w=v/L[:,None]*np.sqrt(k)[:,None]
    G=coo_matrix((np.column_stack((-w,w)).ravel(),(np.repeat(np.arange(len(w)),4),(2*ij[:,:,None]+np.arange(2)).ravel())),shape=(len(w),2*N)).tocsc()
    B=w*v
    def response(fixed):
        mask=np.ones(N,dtype=bool)
        mask[fixed]=False
        A=G[:,np.repeat(mask,2)]
        delta=splu((A.T@A).tocsc()).solve(A.T@B)
        R=B-A@delta
        assert np.max(np.abs(A.T@R))<1.e-8
        return float((R[:,0]@R[:,1])/(R[:,1]@R[:,1]))
    levels,counts=np.unique(degree[sites],return_counts=True)
    pools=[np.flatnonzero(degree==d) for d in levels]
    # Random assignments across all vertices of matching degrees, including the observed sites.
    draws=[np.concatenate([rng.choice(pool,size=n,replace=False) for pool,n in zip(pools,counts)]) for _ in range(draw_count)]
    control=np.array([response(f) for f in draws])
    fixed_p=response(sites)
    data=dict(host=platform.node(),python=sys.executable,code=h(Path(__file__)),time=time.time(),network=h(edited),
        protocol='Fixed box axes, no imposed shear, zero transverse stress, stress-free harmonic linearization. Selected nodes follow homogeneous strain, all others equilibrate. Random sets matched on degree histogram, no replacement within draw.',
        nodes=(sites+1).tolist(),degrees=degree[sites].tolist(),gaps=gaps[sites].tolist(),free=response([0]),fixed=fixed_p,
        control_mean=float(control.mean()),q=np.quantile(control,[.025,.5,.975]).tolist(),greater_equal=int((control>=fixed_p).sum()),seed=seed)
    data.update(case=j["case"],source=j["original"]["source"],index=j["original"]["index"],model_seed=j["seed"])
    data['controls']=control.tolist()
    return data

def main():
    results=[]
    for model_seed in (123,456,1024):
        jobs=read(root/f'n1_s{model_seed}/plan.json')['jobs']
        for job in jobs:
            if not job['original']['high']:continue
            i=job['original']['index']
            seed=20261225+10000*model_seed+2*i+int(job['original']['source']=='stiffness_low')
            results.append(analyze(job,seed,100))
    assert len(results)==54
    (root/'local_response_high.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    for source in ('node_low','stiffness_low'):
        q=[t for t in results if t['source']==source]
        print(source,len(q))
        for key in ('free','fixed','control_mean'):
            print(key, np.mean([t[key] for t in q]))
        print('larger',sum(t['fixed']>t['control_mean'] for t in q),'above97.5',sum(t['fixed']>t['q'][2] for t in q))
        print('by topology',sum(np.mean([t['fixed']-t['control_mean'] for t in q if t['index']==idx])>0 for idx in {r['index'] for r in q}))
        print('negative to positive',sum(t['free']<0<t['fixed'] for t in q),'negative',sum(t['free']<0 for t in q))
if __name__=='__main__':main()
