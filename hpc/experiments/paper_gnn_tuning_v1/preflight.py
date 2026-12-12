"""Bounded actual-graph H8 resource and loss-semantics check."""
from __future__ import annotations
import json,resource,time,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from hpc.experiments.paper_gnn_tuning_v1 import run
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN
from lss.dynamics.gnn_tuning import training_loss,rollout_many,advance
OUT=ROOT/'notebooks/results/paper_gnn_tuning_v1'

def main():
    torch.set_num_threads(8)
    train,_,stats,_=run.verify_inputs()
    examples=[(0,2),(1,2)]
    model=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,hidden_dim=64,steps=4)
    exact=run.old.one_step_acceleration_loss(model,train,examples,stats)
    routed=training_loss(model,train,examples,stats,'acceleration',1)
    if not torch.equal(exact,routed):raise ValueError('H1 loss changed')
    records=[train[0],train[1]]
    before=rollout_many(model,records,stats,'acceleration',horizon=11)
    changed=[{**record,'positions':record['positions'].clone()} for record in records]
    for record in changed:record['positions'][3:11]+=0.125
    after=rollout_many(model,changed,stats,'acceleration',horizon=11)
    if any(not torch.equal(a,b) for a,b in zip(before,after,strict=True)):
        raise ValueError('Autonomous prediction used future truth')
    probes=[]
    for width,depth in ((128,4),(64,8)):
        model=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,hidden_dim=width,steps=depth)
        start=time.monotonic();loss=training_loss(model,train,examples,stats,'acceleration',8)
        if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite H8 loss')
        loss.backward()
        norm=float(sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None))
        if not norm>0:raise ValueError('Zero H8 gradient')
        probes.append({'width':width,'depth':depth,'loss':float(loss.detach()),'gradient_l1':norm,
            'microbatch_wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    model=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,hidden_dim=64,steps=4)
    windows=[tuple(train[i]['positions'][t-2:t+1]) for i,t in examples]
    first=advance(model,train,examples,windows,stats,'acceleration')
    for predicted in first:predicted.retain_grad()
    windows=[(p,c,n) for (_,p,c),n in zip(windows,first,strict=True)]
    for step_number in range(2,9):
        following=advance(model,train,examples,windows,stats,'acceleration')
        windows=[(p,c,n) for (_,p,c),n in zip(windows,following,strict=True)]
    late=sum(((windows[j][-1]-train[i]['positions'][t+8])/stats['acc_std']).square().mean()
             for j,(i,t) in enumerate(examples))/len(examples)
    late.backward()
    late_gradient_l1=sum(float(predicted.grad.abs().sum()) for predicted in first)
    if not late_gradient_l1>0:raise ValueError('Late-horizon loss detached from first prediction')
    run.dump(OUT/'preflight.json',{'status':'passed','h1_exact_loss':float(exact.detach()),
        'future_truth_independence':True,'actual_training_graph_ids':[train[i]['trajectory_id'] for i,_ in examples],
        'probes':probes,'late_to_first_prediction_gradient_l1':late_gradient_l1,
        'protocol_sha256':run.sha(run.CODE/'protocol.json')})
    print(json.dumps(probes),flush=True)

if __name__=='__main__':main()
