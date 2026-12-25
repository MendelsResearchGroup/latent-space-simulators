"""Score frozen predictions at paper boundaries. No response input to LENS."""
import numpy as np
import torch
from graph_utils import directional_side_indices_from_box
from hpc.experiments.lens_thermal_mean_v1.strain_errors import measure,strains
from hpc.experiments.paper_jepa_lowt_v1.one import frozen_evaluator
from hpc.experiments.lens_invariant_v1.model import A

def stats(rows):
    out={}
    for src in sorted({r['source'] for r in rows}):
        group=[r for r in rows if r['source']==src]
        ok=[r for r in group if r['valid']]
        truth=np.array([r['true_p'] for r in ok])
        pred=np.array([r['predicted_p'] for r in ok])
        d=np.sum((truth-truth.mean())**2) if len(ok)>1 else 0
        out[src]=dict(valid=len(ok),total=len(group),r2=float(1-np.sum((truth-pred)**2)/d) if d>0 else None,
                      mae=float(np.abs(pred-truth).mean()) if len(ok) else None)
        if ok and 'mse_x' in ok[0]:
            for k in ('mse_x','mse_y','node_mse','signal_x','signal_y','node_signal'):
                out[src]['root_'+k]=float(np.sqrt(np.mean([r[k] for r in ok])))
    return out

def response(xy,sides,hot):
    if hot:
        return thermal(strains(xy,sides))
    a=xy[[0,-1]]
    dw,db=[np.diff(a[:,sides[b],k].mean(1)-a[:,sides[c],k].mean(1))[0]
           for k,(b,c) in enumerate([('right','left'),('top','bottom')])]
    denom=max(abs(dw),abs(db))
    return float(-dw*db/denom**2) if denom>1e-12 else None

def thermal(curve):
    x,y=np.polyfit(np.arange(200),curve,1)[0]
    return float(-y/x) if abs(x*199)>=.001 else None

class Readout:
    @torch.no_grad()
    def __init__(self,m,norm,sims,hot,targets):
        ev=frozen_evaluator()
        self.m=m
        self.hot=hot
        self.norm=norm
        self.data=[]
        for sim in sims:
            ref=sim[0]
            orig,_=ev.pref(ref)
            key=(str(ref.source_name),int(ref.source_sim_id))
            sides=directional_side_indices_from_box(orig,quantile=.1)
            half=ref.reference_box_half_extent[:2].double().numpy()
            center=ref.reference_box_center[:2].double().numpy()
            x=torch.stack([g.x[:,:2].float() for g in sim[:200]])
            truth=x.double().numpy()*half+center
            truth[0]=orig.x[:,:2].numpy()
            target=targets[key] if targets else strains(truth,sides)
            p=thermal(target) if hot else response(truth,sides,False)
            assert p is not None and np.isfinite(p),key
            if not hot:
                assert abs(ev.pratio(orig,ev.physical(sim[199],ref),sides)-p)<2e-6,key
            r=A.reference_positions_for_model(ref,pos_dim=2,device='cpu').cuda()
            u=(A.compact_reference_edge_features(ref,pos_dim=2,device='cpu').cuda()-norm['ref_edge_mean'])/norm['ref_edge_std']
            h=m.encode_reference_graph(r,u,ref.edge_index.long().cuda())
            dec=m.decoder_context(h,r)
            scale=(x[0].amax(0)-x[0].amin(0)).clamp_min(1.e-6).cuda()
            self.data.append((key,sides,half,center,truth,target,p,x[0].cuda(),scale,dec))
    @torch.no_grad()
    def score(self,z,full):
        rows=[]
        assert z.shape==(len(self.data),200,2)
        use=slice(1,200) if (self.hot or full) else slice(199,200)
        for i,(key,sides,half,center,truth,target,p,x0,scale,dec) in enumerate(self.data):
            row=dict(source=key[0],index=key[1],true_p=p,valid=False,predicted_p=None)
            rows.append(row)
            chunks=[]
            for zz in z[i,use].split(48):
                b=torch.arange(len(zz),device='cuda').repeat_interleave(len(dec))
                y=self.m.decode(zz,dec.repeat(len(zz),1),b)*self.norm['target_std']+self.norm['target_mean']
                chunks.append(x0+y.view(len(zz),len(dec),2)*scale)
            future=torch.cat(chunks).cpu().numpy()*half+center
            xy=np.concatenate((truth[:1],future))
            if not np.isfinite(xy).all():
                row['failure']='nonfinite'
                continue
            pred=response(xy,sides,self.hot)
            if pred is None or not np.isfinite(pred):
                row['failure']='invalid axial fit or endpoint'
                continue
            row.update(predicted_p=pred,valid=True)
            if full:
                row.update(measure(truth,xy,sides,target))
        return dict(rows=rows,summary=stats(rows))
    def assess(self,z):
        if not torch.isfinite(z).all():
            return {s:dict(valid=0,total=len(z)//2,r2=None) for s in {t[0][0] for t in self.data}}
        return self.score(z,False)['summary']
