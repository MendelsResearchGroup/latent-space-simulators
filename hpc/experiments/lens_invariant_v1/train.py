"""Train new two-dimensional AEs from random initialization on the PC GPU."""
import os,platform,random,shutil,sys,time
from pathlib import Path
import torch
from .model import J,A,ROOT,CODE,PARAMS,KEYS,build,prepare

SEEDS=[123,456,1024]
RULE="""Fresh unmasked invariant reference AE40, 2D, seeds 123/456/1024 serial. No weight transfer.
Inherit training-only feature scales from edge AE40. Encoder displacement in initial cell units,
decoder targets in original node-span units. Decoder only adds reference positions. No labels.
500 frames per network. One source-mixed node-only AdamW epoch then uniform Adam, batch 32,
1e-4 LR, 1e-5 decay, clip 1. Equal standardized node and relative displacement MSE.
Minimize validation node MSE (equal families), epoch 0..60, >1e-8 improvement, earliest tie,
patience 12. No response selection for AE. Report paired reconstruction and latent associations
on development 80-119 after freeze. Newly trained residual MLP per fit uses response-informed
selection in locked capacity_protocol.json. Engineering on seed 123 after seal only."""
def forward(m,part,data,relative):
    x,y,v,r,u,e,g=A.batch(data,part)
    h=m.encode_reference_graph(r,u,e)
    z,_=A.encode(m,x,h,v,e,g,len(part))
    err=m.decode(z,m.decoder_context(h,r),g)-y
    count=err.new_zeros(len(part)).index_add_(0,g,torch.ones_like(err[:,0]))
    loss=err.new_zeros(len(part)).index_add_(0,g,err.square().mean(-1))/count
    if relative:
        loss=.5*(loss+A.spring_mse(err,e,g,len(part),torch.ones_like(g,dtype=torch.bool)))
    return loss

def train(seed,sims,train_data,val_data,stats):
    folder=ROOT/f's{seed}'
    folder.mkdir()
    J.dump(folder/'recipe.json',dict(seed=seed,params=PARAMS,plan=J.sha(ROOT/'plan.json'),start=time.time()))
    A.seed_everything(seed)
    m=build(stats).cuda()
    rows=[(i,t) for i in range(80) for t in range(500)]
    vr=[(i,t) for i in range(40) for t in range(500)]
    def step(order,opt,relative):
        m.train()
        total=torch.zeros((),device='cuda')
        for k in range(0,len(order),32):
            part=order[k:k+32]
            loss=forward(m,part,train_data,relative).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.detach()*len(part)
            if not k and not relative:
                print(time.ctime(),seed,'first batch',float(loss.detach()),torch.cuda.max_memory_allocated(),flush=True)
        return float(total)/len(order)
    @torch.no_grad()
    def val():
        m.eval()
        losses=torch.cat([forward(m,vr[k:k+32],val_data,False) for k in range(0,len(vr),32)])
        assert torch.isfinite(losses).all()
        return dict(zip(J.SOURCES,losses.double().reshape(2,-1).mean(1).tolist()))
    kw=dict(lr=1.e-4,weight_decay=1.e-5,fused=True)
    first=step(A._source_mixed_rows(sims,rows,shuffle=True),torch.optim.AdamW(m.parameters(),**kw),False)
    opt=torch.optim.Adam(m.parameters(),**kw)
    history=[]
    best=float('inf')
    for epoch in range(61):
        start=time.time()
        if epoch:
            random.shuffle(rows)
            loss=step(rows,opt,True)
        else:
            loss=first
        metrics=val()
        score=sum(metrics.values())/2
        if score<best-1.e-8:
            best,selected=score,epoch
            state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            J.save(folder/'best.pt',state)
        history.append(dict(epoch=epoch,train=loss,validation=metrics,score=score,selected=selected,seconds=time.time()-start))
        J.dump(folder/'history.json',history)
        print(time.ctime(),seed,history[-1],flush=True)
        if epoch-selected>=12:break
    J.save(folder/'ae.pt',dict(params=PARAMS,stats=stats,seed=seed,ae_state_dict=state,selected_epoch=selected))
    J.dump(folder/'selected.json',dict(seed=seed,selected_epoch=selected,ae_sha256=J.sha(folder/'ae.pt'),
        recipe_sha256=J.sha(folder/'recipe.json'),history=J.sha(folder/'history.json'),time=time.time()))
    print(time.ctime(),seed,'frozen',selected,flush=True)

def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    print(time.ctime(),torch.cuda.get_device_name(),flush=True)
    ROOT.mkdir(exist_ok=False)
    source=A.SOURCE/'first_epoch.pt'
    files=[CODE/'model.py',Path(__file__),Path(A.__file__),Path(J.__file__),J.CODE/'protocol.json',
           A.CODE/'capacity_protocol.json',*sorted((J.ROOT/'src/lss/dynamics').rglob('*.py'))]
    for f in files:
        p=ROOT/'snapshot'/f.relative_to(J.ROOT)
        p.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(f,p)
    J.dump(ROOT/'plan.json',dict(rule=RULE,propagator=A.read(A.CODE/'capacity_protocol.json'),seeds=SEEDS,
        host=platform.node(),python=sys.executable,pid=os.getpid(),time=time.time(),torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,stats_source=str(source),stats_hash=J.sha(source),
        splits={name:J._ids('forty',name) for name in ('train','validation','calibration','evaluation')},
        code={str(p.relative_to(J.ROOT)):J.sha(p) for p in files},manifest=J.P['data_manifest_sha256']))
    raw=torch.load(source,map_location='cpu',weights_only=False)['stats']
    stats={k:raw[k].float() for k in KEYS}
    norm={k:v.cuda() for k,v in stats.items()}
    sims=J.load_split('forty','train')
    validation=J.load_split('forty','validation')
    for group,name in [(sims,'train'),(validation,'validation')]:
        assert [(s[0].source_name,int(s[0].source_sim_id)) for s in group]==[(s,i) for s in J.SOURCES for i in J._ids('forty',name)]
    td=[prepare(s,norm) for s in sims]
    vd=[prepare(s,norm) for s in validation]
    print(time.ctime(),'loaded',len(td),len(vd),flush=True)
    for seed in SEEDS:
        train(seed,sims,td,vd,stats)
    J.dump(ROOT/'trained.json',dict(time=time.time(),seeds=SEEDS))
if __name__=='__main__':main()
