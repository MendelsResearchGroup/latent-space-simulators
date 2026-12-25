"""Small standalone supervised static baseline, no change to LENS training."""
import os,random,time,platform,sys,shutil
from pathlib import Path
from statistics import mean,stdev
import torch
from hpc.experiments.lens_size_v1 import design as D,analyze_geometry as A
P,read,save=D.P,D.read,D.save
OUT=D.STUDY/'static_mlp_low'
INPUT=D.STUDY/'one/n1_s123/plan.json'
SEEDS=(123,456,1024)
SOURCES=('node_low','stiffness_low')
RULE="""Separate direct response regressors per family. Low T 1e-7, box p OLS10–50.
Shuffle sorted originals per source Python Random(123), first 10 train, next 5 validation,
all remaining test. All previously studied, no new cohort claim. Static physical minimum-image
length L and stiffness K; compact mean L, SD K; full adds SD L, mean K, mean and SD KL.
One hidden layer 8 tanh units. Standardize X and y from train only. Serial CPU seeds (GPU occupied by other user)
123,456,1024, AdamW .015 default decay .01, full batch 300 epochs, keep minimum validation
MSE every five epochs (earliest tie). Choose feature set per family by mean validation MSE
over all three fits, compact tie. Seal all models before test. Use mean of three selected
fits in design if validation ensemble R2 positive. Test scores never used to select models.
Design all high subset originals in test (existing low-T high flag), positions, springs and joint."""
def features(pos,cell,edges,k):
    i,j=edges
    v=pos[j]-pos[i]
    l=(v-cell*(v/cell).round()).norm(dim=1)
    kl=k*l
    return torch.stack([l.mean(),k.std(unbiased=False),l.std(unbiased=False),k.mean(),kl.mean(),kl.std(unbiased=False)])
def model(n):
    return torch.nn.Sequential(torch.nn.Linear(n,8),torch.nn.Tanh(),torch.nn.Linear(8,1))
def metrics(y,p):
    assert torch.isfinite(p).all()
    return dict(r2=float(1-((p-y)**2).sum()/((y-y.mean())**2).sum()),mae=float((y-p).abs().mean()),
                valid=len(p),total=len(y))
def main():
    torch.set_num_threads(1)
    assert P.sha(INPUT)=='f52d26a03f76d8a63d6c64d2f714bf006fa6107c9afd6a382b6b68e43e097316'
    OUT.mkdir()
    records=[j['original'] for j in read(INPUT)['jobs']]
    assert len(set(j['topology'] for j in records))==len(records)==71
    groups={}
    for src in SOURCES:
        a=sorted([j for j in records if j['source']==src],key=lambda j:j['index'])
        random.Random(123).shuffle(a)
        groups[src]=dict(train=a[:10],val=a[10:15],test=a[15:])
    files=[Path(__file__),Path(A.__file__),INPUT]
    for f in files[:2]:shutil.copyfile(f,OUT/f.name)
    save(OUT/'plan.json',dict(rule=RULE,groups=groups,hashes={str(f):P.sha(f) for f in files},pid=os.getpid(),
         time=time.time(),device='cpu',python=sys.executable,torch=torch.__version__,host=platform.node()))
    print(time.ctime(),'sealed',P.sha(OUT/'plan.json'),flush=True)
    def data(records):
        x=[]
        for j in records:
            p=Path(j['folder'])/'network.lmp'
            assert P.sha(p)==j['network_sha256'] and P.sha(p.parent/'baseline.json')==j['baseline_sha256']
            pos,b,ij,k,_=A.readnet(p)
            x.append(features(*[torch.from_numpy(z) for z in (pos,b,ij.T,k)]))
        return torch.stack(x),torch.tensor([j['box_original'] for j in records],device='cpu',dtype=torch.double)
    selection={}
    for src,group in groups.items():
        X,y=data(group['train']);V,t=data(group['val'])
        options={}
        for n in [2,6]:
            predictions=[];fits=[]
            x0=X[:,:n].mean(0);xs=X[:,:n].std(0).clamp_min(1e-4)
            u=(X[:,:n]-x0)/xs;v=(V[:,:n]-x0)/xs
            a,b=y.mean(),y.std()
            for s in SEEDS:
                torch.manual_seed(s)
                net=model(n).double()
                opt=torch.optim.AdamW(net.parameters(),lr=.015)
                best=float('inf')
                for epoch in range(1,301):
                    opt.zero_grad(set_to_none=True)
                    loss=(net(u).flatten()-(y-a)/b).square().mean()
                    loss.backward();opt.step()
                    if epoch%5:continue
                    with torch.no_grad():
                        response=net(v).flatten()*b+a
                        mse=float((response-t).square().mean())
                        if mse<best:
                            best=mse;chosen=epoch;pred=response.clone()
                            state={k:p.cpu().clone() for k,p in net.state_dict().items()}
                dest=OUT/f'{src}_{n}_{s}.pt'
                torch.save(dict(state=state,x0=x0.cpu(),xs=xs.cpu(),a=a.cpu(),b=b.cpu(),n=n,seed=s),dest)
                predictions.append(pred)
                fits.append(dict(seed=s,epoch=chosen,mse=best,path=str(dest),sha=P.sha(dest),validation=metrics(t,pred)))
                print(src,n,s,chosen,fits[-1]['validation'],flush=True)
            options[n]=dict(fits=fits,loss=mean(f['mse'] for f in fits),ensemble=metrics(t,torch.stack(predictions).mean(0)))
        n=min(options,key=lambda i:options[i]['loss'])
        selection[src]=dict(options=options,selected=n,design=options[n]['ensemble']['r2']>0)
    save(OUT/'selection.json',dict(plan=P.sha(OUT/'plan.json'),selection=selection))
    save(OUT/'lock.json',dict(sha256=P.sha(OUT/'selection.json')))
    results={}
    for src,group in groups.items():
        x,y=data(group['test'])
        fits=load(src)
        pred=torch.stack([predict(f,x.cpu()) for f in fits])
        scores=[metrics(y.cpu(),p) for p in pred]
        avg=pred.mean(0)
        summary=metrics(y.cpu(),avg)
        results[src]=dict(ensemble=summary,fits=scores,r2_mean=mean(o['r2'] for o in scores),r2_sd=stdev(o['r2'] for o in scores),
            records=[dict(index=j['index'],actual=float(y[i]),predicted=float(avg[i]),fits=pred[:,i].tolist()) for i,j in enumerate(group['test'])])
        print(src,selection[src]['selected'],summary,flush=True)
    save(OUT/'test.json',results)
    save(OUT/'completed.json',dict(time=time.time(),test=P.sha(OUT/'test.json'),selection=P.sha(OUT/'selection.json')))
def load(src):
    assert read(OUT/'lock.json')['sha256']==P.sha(OUT/'selection.json')
    sel=read(OUT/'selection.json')['selection'][src]
    out=[]
    for f in sel['options'][str(sel['selected'])]['fits']:
        assert P.sha(Path(f['path']))==f['sha']
        ck=torch.load(f['path'],map_location='cpu',weights_only=True)
        net=model(ck['n']).double()
        net.load_state_dict(ck['state'])
        out.append((ck,net.eval().requires_grad_(False)))
    return out
def predict(f,x):
    ck,net=f
    return net((x[...,:ck['n']]-ck['x0'])/ck['xs']).squeeze(-1)*ck['b']+ck['a']
if __name__=='__main__':main()
