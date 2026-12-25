"""Ordinary AE40 on CUDA. One disjoint graph batch, no masks, no response labels."""
import copy, json, os, platform, random, sys, time
from pathlib import Path
import torch
from .api import J, OUT, CODE, P, read
from lss.dynamics._compat.training import _source_mixed_rows
from lss.dynamics.edge_displacement import spring_mse
from lss.dynamics.experiment import seed_everything
from lss.dynamics.spatial_jepa_batch import encode
from lss.dynamics.simulation import compact_reference_edge_features,reference_positions_for_model

SOURCE=OUT/'cpu_partial_edge2_s123'
DEVICE='cuda'

def prepare(sim,norm):
    ref=sim[0]
    x=torch.stack([g.x[:,:2].float() for g in sim]).cuda()
    change=(x-x[0])/(x[0].amax(0)-x[0].amin(0)).clamp_min(1e-6)
    edges=torch.stack([g.edge_attr[:,:3].float() for g in sim]).cuda()
    diff=edges-edges[0]
    v=torch.cat((diff,diff[:,:,2:3]/edges[0,:,2:3].clamp_min(1e-6)),dim=-1)
    reference=compact_reference_edge_features(ref,pos_dim=2,device='cpu').cuda()
    xyz=reference_positions_for_model(ref,pos_dim=2,device='cpu').cuda()
    def scale(x,k):
        return (x-norm[k+'_mean'])/norm[k+'_std']
    return (scale(change,'node_feature'),scale(change,'target'),scale(v,'edge'),
            xyz,scale(reference,'ref_edge'),ref.edge_index.long().cuda())

def batch(data,rows):
    a=[]; off=0
    for i,t in rows:
        x,y,v,r,u,e=data[i]
        a.append((x[t],y[t],v[t],r,u,e+off,torch.full((len(r),),len(a),device='cuda',dtype=torch.long)))
        off+=len(r)
    return [torch.cat(group,dim=1 if k==5 else 0) for k,group in enumerate(zip(*a))]

def forward(m,b,n,relative):
    x,y,v,r,u,e,g=b
    h=m.encode_reference_graph(r,u,e)
    z,_=encode(m,x,h,v,e,g,n)
    err=m.decode(z,h,g)-y
    pos=err.new_zeros(n).index_add_(0,g,err.square().mean(-1))
    counts=err.new_zeros(n).index_add_(0,g,torch.ones_like(err[:,0]))
    loss=pos/counts
    if relative:
        loss=(loss+spring_mse(err,e,g,n,torch.ones_like(g,dtype=torch.bool)))*.5
    return loss

@torch.no_grad()
def parity(m,sims,data,norm):
    rows=[(0,0),(2,199),(41,50),(79,499)]
    packed=J.SPATIAL.pack(sims,rows,'cpu')
    def std(k,group):
        return (packed[k].cuda()-norm[group+'_mean'])/norm[group+'_std']
    b=batch(data,rows)
    check=[std('node_feature','node_feature'),std('normalized_delta','target'),
           std('edge_attr','edge'),packed['ref_pos'].cuda(),std('ref_edge_attr','ref_edge'),
           packed['edge_index'].cuda(),packed['batch'].cuda()]
    for a,b0 in zip(b,check):
        torch.testing.assert_close(a,b0,atol=1e-5,rtol=1e-5)
    x,y,v,r,u,e,g=b
    pred,_=m(x,r,v,u,e,g)
    actual=forward(m,b,len(rows),False)
    ref=torch.stack([(pred[g==i]-y[g==i]).square().mean() for i in range(len(rows))])
    torch.testing.assert_close(actual,ref,atol=1e-5,rtol=2e-4)
    print('CUDA input and model parity passed',float((actual-ref).abs().max()),flush=True)

def train(seed,dim,arm,bundle,norm,sims,train_data,val_data):
    folder=OUT/f'warm_{arm}{dim}_s{seed}'
    if (folder/'completed.json').exists():
        return
    folder.mkdir(exist_ok=False)
    recipe=read(SOURCE/'recipe.json')
    recipe['config']['ae_config']['latent_dim']=dim
    recipe['config'].update(model_seed=seed,cache_path=str(folder/'ae.pt'))
    recipe['code'][str(Path(__file__).relative_to(J.ROOT))]=J.sha(__file__)
    recipe.update(seed=seed,dim=dim,arm=arm,device='cuda',gpu=torch.cuda.get_device_name(),
             job_id='lens_edge_v1_gpu_stages',host=platform.node(),pid=os.getpid(),python=sys.executable,
             start=time.time(),threads=torch.get_num_threads(),masked_training=False,
             amendment=read(CODE/'unmasked.json'),source_first_epoch_sha256=J.sha(SOURCE/'first_epoch.pt'))
    J.dump(folder/'recipe.json',recipe)
    seed_everything(seed)
    m=J._autoencoder_class('message_passing_reference16')(pos_dim=2,node_feature_dim=2,
          edge_dim=4,hidden_size=96,latent_dim=dim,latent_tokens=32,reconstruction_dim=2,
          message_passing_steps=2).cuda()
    m.set_edge_normalization(norm['edge_mean'],norm['edge_std'],norm['ref_edge_mean'],norm['ref_edge_std'])
    m.edge_mode='compact_stored'
    m.message_chunk_size=131072
    rows=[(i,t) for i in range(80) for t in range(500)]
    val_rows=[(i,t) for i in range(40) for t in range(500)]
    def step(order,opt,relative):
        m.train()
        total=torch.zeros((),device='cuda')
        for k in range(0,len(order),32):
            part=order[k:k+32]
            loss=forward(m,batch(train_data,part),len(part),relative).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.detach()*len(part)
            if k==0 or k%8000==0:
                print(folder.name,'batch',k,'loss',float(loss.detach()),'GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
        return float(total)/len(order)
    @torch.no_grad()
    def validate():
        m.eval()
        val=torch.cat([forward(m,batch(val_data,part),len(part),False)
                       for k in range(0,len(val_rows),32) for part in [val_rows[k:k+32]]])
        return dict(zip(J.SOURCES,val.double().reshape(2,-1).mean(1).tolist()))
    def adam():
        return torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=1e-5,fused=True)
    initial=seed==123 and dim==2 and arm=='edge'
    if initial:
        m.load_state_dict(bundle['ae_state_dict'])
    parity(m,sims,train_data,norm)
    mixed=_source_mixed_rows(sims,rows,shuffle=True)
    if not initial:
        step(mixed,torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-5,fused=True),False)
    opt=adam()
    history=[]; best=float('inf'); selected=-1
    for epoch in range(61):
        tick=time.monotonic()
        total=None
        if epoch:
            random.shuffle(rows)
            total=step(rows,opt,arm=='edge')
        metrics=validate()
        score=sum(metrics.values())/2
        if initial and epoch==0 and abs(score-read(SOURCE/'uniform.json')[0]['val_loss'])>1e-4:
            raise ValueError('Saved CPU first epoch and CUDA validation disagree')
        if score<best-1e-8:
            best,selected=score,epoch
            state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            J.save(folder/'uniform_best.pt',state)
        history.append(dict(epoch=epoch,training=total,val_loss=score,validation=metrics,
                            selected=selected,elapsed=time.monotonic()-tick))
        J.dump(folder/'uniform.json',history)
        print(folder.name,history[-1],flush=True)
        if epoch-selected>=12: break
    saved=copy.deepcopy(bundle)
    saved['params'].update(latent_dim=dim,model_seed=seed,cache_path=str(folder/'ae.pt'))
    saved.pop('cache_key',None)
    saved.update(ae_state_dict=state,ae_history=history,objective=arm,selected_epoch=selected)
    J.save(folder/'ae.pt',saved)
    J.dump(folder/'completed.json',dict(seed=seed,arm=arm,dim=dim,selected_epoch=selected,
           ae_sha256=J.sha(folder/'ae.pt'),recipe_sha256=J.sha(folder/'recipe.json'),finished=time.time()))

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    print(time.ctime(),torch.cuda.get_device_name(),flush=True)
    bundle=torch.load(SOURCE/'first_epoch.pt',map_location='cpu',weights_only=False)
    norm={k:v.cuda() for k,v in bundle['stats'].items() if isinstance(v,torch.Tensor)}
    print('loading train and validation',flush=True)
    sims=J.load_split('forty','train')
    td=[prepare(sim,norm) for sim in sims]
    vd=[prepare(sim,norm) for sim in J.load_split('forty','validation')]
    for token in sys.argv[1:]:
        s,d,a=token.split(',')
        train(int(s),int(d),a,bundle,norm,sims,td,vd)
