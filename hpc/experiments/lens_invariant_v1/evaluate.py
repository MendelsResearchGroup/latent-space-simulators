"""Physical scores from the invariant encoder, with decoder-only position context."""
from dataclasses import replace
import time,os,platform,sys
from pathlib import Path
import numpy as np
import torch
from .model import A,J,ROOT,load,prepare
from hpc.experiments.lens_edge_v1 import diagnostics as D,capacity as C
from hpc.experiments.lens_roll40_k_v1 import metric as M
_base_prepare=M.prepare

@torch.no_grad()
def decoder_inputs(ae,norm,sims):
    target=_base_prepare(ae,norm,sims)
    networks=[]
    for t,s in zip(target.networks,sims):
        ref=A.reference_positions_for_model(s[0],pos_dim=2,device='cpu')
        networks.append(replace(t,context=ae.decoder_context(t.context,ref)))
    return replace(target,networks=tuple(networks))

@torch.no_grad()
def cache(ae,norm,sims,frames,dim,device='cpu'):
    assert dim==2
    dev={k:v.to(device) for k,v in norm.items()}
    ae.to(device)
    zs,cs,ids=[],[],[]
    for s in sims:
        assert len(s)>=frames
        sim=s[:frames]
        if device=='cuda':
            x,_,v,r,u,e=prepare(sim,dev)
        else:
            r=A.reference_positions_for_model(s[0],pos_dim=2,device='cpu')
            u=(A.compact_reference_edge_features(s[0],pos_dim=2,device='cpu')-dev['ref_edge_mean'])/dev['ref_edge_std']
            e=s[0].edge_index.long()
            x=torch.stack([g.x[:,:2].float() for g in sim])
            dx=(x-x[0])/2
            x=(dx-dx.round()-dev['node_feature_mean'])/dev['node_feature_std']
            edge=torch.stack([g.edge_attr[:,:3].float() for g in sim])
            diff=edge-edge[0]
            v=(torch.cat([diff,diff[:,:,2:3]/edge[0,:,2:3].clamp_min(1.e-6)],-1)-dev['edge_mean'])/dev['edge_std']
        h=ae.encode_reference_graph(r,u,e)
        cs.append(h.mean(0))
        parts=[]
        for t in range(0,frames,32):
            n=min(32,frames-t)
            index=(e[:,None,:]+torch.arange(n,device=device)[None,:,None]*len(h)).flatten(1)
            batch=torch.arange(n,device=device).repeat_interleave(len(h))
            z,_=A.encode(ae,x[t:t+n].flatten(0,1),h.repeat(n,1),v[t:t+n].flatten(0,1),index,batch,n)
            parts.append(z)
        zs.append(torch.cat(parts))
        ids.append((s[0].source_name,int(s[0].source_sim_id)))
    ae.cpu()
    out=dict(z=torch.stack(zs).cpu(),context=torch.stack(cs).cpu(),identity=ids)
    assert out['z'].shape==(len(sims),frames,2) and torch.isfinite(out['z']).all()
    return out

def scores(prepared,sims,z):
    rows=[]
    for i,(s,n) in enumerate(zip(sims,prepared.networks)):
        actual=D.physical_positions(s,n)
        pred=D.decoded_positions(prepared,i,z[i,:200])
        for end in [50,199]:
            true,err=D.boundary_p(actual,n.sides,end)
            assert err is None
            guess,failure=D.boundary_p(pred,n.sides,end)
            rows.append(dict(source=n.source,index=n.index,last=end,true_p=true,predicted_p=guess,
                             failure=failure,valid=failure is None))
    summary={src:{str(end):D.r2([r for r in rows if r['source']==src and r['last']==end])
                   for end in (50,199)} for src in J.SOURCES}
    return dict(summary=summary,rows=rows)

def associations(cal,ct,dev,dt,sims):
    z=dev['z'].numpy()
    c=cal['z'].numpy()
    out={}
    for src in J.SOURCES:
        ci=sorted([i for i,n in enumerate(ct.networks) if n.source==src],key=lambda i:(ct.networks[i].true_p,ct.networks[i].index))
        di=[i for i,n in enumerate(dt.networks) if n.source==src]
        truth=[dt.networks[i].true_p for i in di]
        vals={}
        for t in D.FRAMES:
            axis=D.unit(c[ci[-5:],t].mean(0)-c[ci[:5],t].mean(0))
            vals[str(t)]=dict(axis=axis.tolist(),between=D.pearson(z[di,t]@axis,truth),
                 initial=D.pearson(z[di,0]@axis,truth),motion=D.pearson((z[di,t]-z[di,0])@axis,truth))
        along=[]
        for i in di:
            n=dt.networks[i]
            a,b=D.boundary_strains(D.physical_positions(sims[i],n),n.sides)
            path=z[i,:200]-z[i,0]
            projection=path@D.unit(path[-1])
            along.append(dict(index=n.index,compression=D.pearson(projection,-a),transverse=D.pearson(projection,b)))
        out[src]=dict(low=[ct.networks[i].index for i in ci[:5]],high=[ct.networks[i].index for i in ci[-5:]],
                      projections=vals,within=along)
    return out

def run(seed):
    folder=ROOT/f's{seed}'
    ae,norm,receipt=load(seed)
    calibration=J.load_split('forty','calibration')
    ct=decoder_inputs(ae,norm,calibration)
    cal=cache(ae,norm,calibration,200,2)
    idx=cal['identity'].index(('node_low',70))
    # The calibration receipt was computed on the original float32 arrays.
    # Compare like with like. Retain the physical float64 value for evaluation.
    old=ROOT.parent/'lens_one_target_cal_v1/target.json'
    J.checked(old,'dc41a5c3183b78bdf8ce1a44317c6538d6353f6f938cbf8c9698832340a8b4af')
    prior=A.read(old)
    p,_=M.G.path_progress(calibration[idx])
    n=ct.networks[idx]
    assert (n.source,n.index)==(prior['source'],prior['index']) and abs(p-prior['p'])<1e-8
    J.dump(folder/'calibration_check.json',dict(archived=prior['p'],historical=p,
        physical_double=n.true_p,original_sha256=J.sha(old),index=n.index,source=n.source))
    target=dict(index=70,source='node_low',p=p,z=cal['z'][idx,0].tolist(),slot=0,ae=receipt['ae_sha256'])
    J.dump(folder/'target.json',target)
    print(time.ctime(),seed,'calibration target',target,flush=True)
    sims=J.load_split('forty','evaluation')
    dt=decoder_inputs(ae,norm,sims)
    dev=cache(ae,norm,sims,200,2)
    J.save(folder/'paths.pt',dict(calibration=cal,development=dev))
    summary=scores(dt,sims,dev['z'])
    J.dump(folder/'reconstruction.json',summary)
    print(time.ctime(),seed,summary['summary'],flush=True)
    assoc=associations(cal,ct,dev,dt,sims)
    J.dump(folder/'correlations.json',assoc)
    record=[f"{src} {summary['summary'][src]} r0/r50 {assoc[src]['projections']['0']['between']['r']}/{assoc[src]['projections']['50']['between']['r']}" for src in J.SOURCES]
    with (J.ROOT/'notebooks/latent_space/experiment_results_index.md').open('a') as f:
        print(f"\nlens_invariant_v1 s{seed} [AE reconstruction](../results/lens_invariant_v1/s{seed}/reconstruction.json), [latent correlations](../results/lens_invariant_v1/s{seed}/correlations.json). Development boundary OLS10–50 and 10–199. "+' '.join(record),file=f)
    J.dump(folder/'evaluated.json',dict(pid=os.getpid(),host=platform.node(),python=sys.executable,seed=seed,
        model=receipt,code=J.sha(__file__),time=time.time(),files={k:J.sha(folder/k) for k in
        ['paths.pt','reconstruction.json','correlations.json','target.json']}))
if __name__=='__main__':
    torch.set_num_threads(3)
    run(int(sys.argv[1]))
