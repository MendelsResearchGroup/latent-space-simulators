"""Separate supervised static graph control, low-temperature 1e-7 K."""
from pathlib import Path
from statistics import mean,stdev
import os,platform,shutil,time,sys
import torch
from hpc.experiments.lens_static_mlp_v1 import fit as baseline
from lss.engineering import pooled_static as G
P,D,A,read,save=baseline.P,baseline.D,baseline.A,baseline.read,baseline.save
OUT=D.STUDY/'raw_pool_low'
SOURCES,SEEDS=baseline.SOURCES,baseline.SEEDS
features=G.spring_graph
RULE="""Previous low-temperature regressor split, Shuffle Random(123) per family train10 val5
test16/25. Fit separately, box p OLS10-50 supervised directly. Both orientations of each edge,
minimum-image position difference and K only. Standardize directed inputs over training only.
3-12 tanh per directed edge, sum incoming at nodes, 12-8 tanh per node, mean over nodes,
linear output. Standardize target on train. Serial CPU float64 (PC GPU busy) seeds 123/456/1024.
Full batch AdamW lr .015 decay .01, 300 epochs. Choose lowest validation MSE every 5 epochs,
earliest tie. Seal before test. Same ensemble and positive validation R² gate as descriptor baseline.
Design all original high-p test members via same positions/spring/joint 40 step protocol."""
def data(records):
    graphs=[]
    for j in records:
        p=Path(j['folder'])/'network.lmp'
        assert P.sha(p)==j['network_sha256'] and P.sha(p.parent/'baseline.json')==j['baseline_sha256']
        x,b,ij,k,_=A.readnet(p)
        graphs.append(features(*map(torch.from_numpy,(x,b,ij.T,k))))
    return G.collate_springs(graphs),torch.tensor([j['box_original'] for j in records],dtype=torch.double)
def load(src):
    assert read(OUT/'lock.json')['sha256']==P.sha(OUT/'selection.json')
    models=[]
    for row in read(OUT/'selection.json')['selection'][src]['fits']:
        assert P.sha(Path(row['path']))==row['sha']
        ck=torch.load(row['path'],weights_only=True,map_location='cpu')
        net=G.PooledStaticMLP().double()
        net.load_state_dict(ck['state'])
        models.append((ck,net.requires_grad_(False).eval()))
    return models
def predict(f,graph):
    ck,net=f
    y=net(graph)*ck['scale']+ck['mean']
    return y.squeeze(0) if len(graph.counts)==1 else y
def main():
    torch.set_num_threads(1)
    parent=baseline.OUT/'plan.json'
    assert P.sha(parent)=='b30c87e136ec69726855f7b1db643450e2a610a34805462870858aac0832059e'
    groups=read(parent)['groups']
    OUT.mkdir()
    files=[Path(__file__),Path(G.__file__),Path(A.__file__),Path(baseline.__file__),parent]
    for f in files[:-1]:shutil.copyfile(f,OUT/('baseline.py' if f==Path(baseline.__file__) else f.name))
    save(OUT/'plan.json',dict(rule=RULE,groups=groups,hashes={str(f):P.sha(f) for f in files},
        host=platform.node(),python=sys.executable,torch=torch.__version__,time=time.time(),pid=os.getpid()))
    print(time.ctime(),'sealed',P.sha(OUT/'plan.json'),flush=True)
    selection={}
    for src,g in groups.items():
        X,y=data(g['train']);V,t=data(g['val'])
        a,b=y.mean(),y.std()
        fits=[];preds=[]
        for seed in SEEDS:
            torch.manual_seed(seed)
            net=G.PooledStaticMLP().double()
            net.center.copy_(X.edge_input.mean(0))
            net.scale.copy_(X.edge_input.std(0).clamp_min(1.e-8))
            opt=torch.optim.AdamW(net.parameters(),lr=.015)
            best=float('inf')
            for epoch in range(1,301):
                opt.zero_grad(set_to_none=True)
                loss=(net(X)-(y-a)/b).square().mean()
                loss.backward();opt.step()
                if epoch%5:continue
                with torch.no_grad():
                    response=net(V)*b+a
                    mse=float((response-t).square().mean())
                    if mse<best:
                        best=mse;chosen=epoch;pred=response.clone()
                        state={k:p.clone() for k,p in net.state_dict().items()}
            path=OUT/f'{src}_s{seed}.pt'
            torch.save(dict(state=state,mean=a,scale=b,seed=seed),path)
            fits.append(dict(seed=seed,epoch=chosen,mse=best,path=str(path),sha=P.sha(path),validation=baseline.metrics(t,pred)))
            preds.append(pred)
            print(time.ctime(),src,seed,chosen,fits[-1]['validation'],flush=True)
        ensemble=baseline.metrics(t,torch.stack(preds).mean(0))
        selection[src]=dict(fits=fits,ensemble=ensemble,design=ensemble['r2']>0)
    save(OUT/'selection.json',dict(plan=P.sha(OUT/'plan.json'),selection=selection))
    save(OUT/'lock.json',dict(sha256=P.sha(OUT/'selection.json')))
    results={}
    for src,g in groups.items():
        X,y=data(g['test'])
        fits=load(src)
        pred=torch.stack([predict(f,X) for f in fits])
        avg=pred.mean(0)
        scores=[baseline.metrics(y,p) for p in pred]
        results[src]=dict(ensemble=baseline.metrics(y,avg),fits=scores,r2_mean=mean(s['r2'] for s in scores),
            r2_sd=stdev(s['r2'] for s in scores),records=[dict(index=j['index'],actual=float(y[i]),
            predicted=float(avg[i]),fits=pred[:,i].tolist()) for i,j in enumerate(g['test'])])
        print(src,results[src]['ensemble'],flush=True)
    save(OUT/'test.json',results)
    save(OUT/'completed.json',dict(time=time.time(),test=P.sha(OUT/'test.json'),selection=P.sha(OUT/'selection.json')))
if __name__=='__main__':main()
