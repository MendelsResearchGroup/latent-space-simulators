"""20 autonomous updates from editable reference positions, with the frozen 2D edge AE."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
HOT=ROOT.parent/'high-t-opt'
BUNDLE=HOT/'inputs/engineering_6ac8ca9'
sys.path[:0]=[str(HOT),str(BUNDLE),str(ROOT/'src'),str(BUNDLE/'portable/src')]
from response_model import Predictor
from high_t_opt import block_joint_search as optimizer
from high_t_opt.fast_planarity import FastPlanarConstraints
from high_t_opt.incremental_geometry import GeometryChecker
from lss.engineering.geometry import local_length_scales

def graph(info):
    x=info['atoms']
    edges=np.asarray(info['pairs'],dtype=np.int64).T.copy()
    v=x[edges[1]]-x[edges[0]]
    v-=np.round(v/info['box'])*info['box']
    return dict(edges=edges,ref=x,box=info['box'],attr=np.column_stack([v,np.linalg.norm(v,axis=1),info['k']]),k=info['k'])

def guard(info,r):
    x=torch.from_numpy(r['ref'])
    edges=torch.from_numpy(r['edges'])
    ref=NS(x=x,edge_index=edges,reference_context_positions=x,reference_context_edge_attr=torch.from_numpy(r['attr']))
    lo=info['lower'];hi=lo+r['box']
    box=NS(x1=lo[0],x2=hi[0],y1=lo[1],y2=hi[1],x=r['box'][0],y=r['box'][1])
    net=NS(reference=ref,physical=NS(x=x,box=box))
    planar=FastPlanarConstraints(r['ref'],r['edges'],r['box'],.05)
    context={0:info['sides'],4:x,5:local_length_scales(ref),7:planar}
    return GeometryChecker([(net,context)])

def path(model,r,dx):
    cache=[]
    hook=model.ae.ref_node_in.register_forward_hook(lambda module,args,result:cache.append(result))
    try:
        z=model.encoder.latent(r,dx,dx.new_zeros(len(r['k']))).reshape(1,2)
    finally:
        hook.remove()
    h,=cache
    s=model.stats
    c=(h.mean(0,keepdim=True)-s['context_mean'])/s['context_std']
    states=[z]
    for _ in range(20):
        dz=model.net(torch.cat(((z-s['z_mean'])/s['z_std'],c),dim=1))
        z=z+dz*s['dz_std']+s['dz_mean']
        states.append(z)
    return torch.cat(states),h

def response(model,r,dx,sides):
    z,h=path(model,r,dx)
    ae=model.ae
    tok=ae.decoder_token_proj(z).reshape(len(z),ae.latent_tokens,ae.hidden_size)
    keys=ae.decoder_key_proj(tok)
    ref=torch.from_numpy(r['ref'])+dx
    span=ref.amax(0)-ref.amin(0)
    # This decoder is pointwise in the node query. Decode only boundary nodes.
    ids=np.concatenate([sides[k] for k in ('right','left','top','bottom')])
    b=h[ids]
    attention=torch.softmax((ae.decoder_query_proj(b)@keys.transpose(1,2))/ae.hidden_size**.5,dim=-1)
    field=ae.node_decoder(torch.cat((attention@ae.decoder_value_proj(tok),b.expand(len(z),-1,-1)),dim=-1))
    x=ref[ids]+(field*model.sd+model.mu)*span
    right,left,top,bottom=x.split([len(sides[k]) for k in ('right','left','top','bottom')],dim=1)
    widths=torch.stack(((right.mean(1)-left.mean(1))[:,0],(top.mean(1)-bottom.mean(1))[:,1]),dim=1)
    t=torch.arange(21,dtype=x.dtype)-10.
    slope=t@(widths/widths[0]-1)/(t@t)
    return -slope[1]/slope[0],-20*slope[0]

def check():
    # Exact prefix of the prior 199-step predictor including the decoded boundary-gradient.
    from response_model import reference, M
    torch.set_num_threads(1)
    model=Predictor('edge')
    for name in ('node_00087','stiffness_00111'):
        r=reference(name);sides=M['cases'][name]['sides']
        dx=torch.zeros_like(torch.from_numpy(r['ref']),requires_grad=True)
        p,a=response(model,r,dx,sides)
        grad=torch.autograd.grad(p,dx)[0]
        _,x=model.forward(r,dx)
        x=x[:21]
        spans=torch.stack([x[:,sides[hi],i].mean(1)-x[:,sides[lo],i].mean(1)
                           for i,(hi,lo) in enumerate([('right','left'),('top','bottom')])],dim=1)
        t=torch.arange(21,dtype=x.dtype)-10.
        slope=t@(spans/spans[0]-1)/(t@t)
        q=-slope[1]/slope[0]
        torch.testing.assert_close(q,p,atol=1e-9,rtol=1e-9)
        torch.testing.assert_close(torch.autograd.grad(q,dx)[0],grad,atol=1e-9,rtol=1e-8)
        d=grad.clone();d[r['fixed']]=0;d/=d.norm()
        with torch.no_grad():
            v=(response(model,r,1e-5*d,sides)[0]-response(model,r,-1e-5*d,sides)[0])/2e-5
        torch.testing.assert_close(v,(grad*d).sum(),rtol=1e-4,atol=2e-7)
        print(name,'p',p.item(),'compression',a.item(),'derivative',float((grad*d).sum()),'numerical',float(v),flush=True)
if __name__=='__main__':check()
