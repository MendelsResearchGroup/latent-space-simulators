"""Choose GPU microbatch size using timing and gradient equivalence only."""
from __future__ import annotations
import copy,statistics,time
import torch
from hpc.experiments.paper_gnn_5090_repeats_v1 import run
from hpc.experiments.paper_gnn_5090_repeats_v1.loss import stability_loss
from lss.dynamics.latent_influence_gnn import NormalizedAccelerationGNN


def measure(base,records,stats,horizon,noise_factor,draws,micro):
    model=copy.deepcopy(base).cuda()
    examples=[(i,2) for i in range(64)]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started=time.perf_counter()
    total=0.0
    for offset in range(0,64,micro):
        loss=stability_loss(model,records,examples[offset:offset+micro],stats,horizon,
                            noise_factor,draws[offset:offset+micro] if draws else None)
        (loss*(micro/64)).backward()
        total+=float(loss.detach())*micro/64
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    gradient=torch.cat([p.grad.detach().cpu().flatten() for p in model.parameters()])
    return {'seconds':elapsed,'loss':total,'gradient':gradient,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved()}


def main():
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    train,_,stats,_=run.verify_inputs()
    stats={**stats,**run.velocity_statistics(train)}
    records=run.on_device(train[:32]+train[60:92],torch.device('cuda:0'))
    gpu_stats=run.on_device(stats,torch.device('cuda:0'))
    torch.manual_seed(99129)
    rows={};selected={}
    for config_id in run.P['config_order']:
        config=run.P['configs'][config_id]
        base=NormalizedAccelerationGNN(node_dim=8,edge_dim=10,hidden_dim=64,steps=4)
        draws=None
        if config['noise_factor']:
            draws=[(torch.randn_like(record['positions'][0]),torch.randn_like(record['positions'][0]))
                   for record in train[:32]+train[60:92]]
            draws=run.on_device(draws,torch.device('cuda:0'))
        cases=[];reference=None
        for micro in (8,16,32,64):
            torch.cuda.empty_cache()
            try:
                repetitions=[measure(base,records,gpu_stats,config['horizon'],config['noise_factor'],draws,micro)
                             for _ in range(4)]
                result=repetitions[-1]
                seconds=[item['seconds'] for item in repetitions[1:]]
                result['seconds']=statistics.median(seconds)
                result['peak_allocated_bytes']=max(item['peak_allocated_bytes'] for item in repetitions)
                result['peak_reserved_bytes']=max(item['peak_reserved_bytes'] for item in repetitions)
                if reference is None:reference=result
                grad_relative=float(torch.linalg.vector_norm(result['gradient']-reference['gradient'])/
                                    torch.linalg.vector_norm(reference['gradient']).clamp_min(1e-12))
                loss_relative=abs(result['loss']-reference['loss'])/max(abs(reference['loss']),1e-12)
                eligible=grad_relative<=0.002 and loss_relative<=0.0002 and result['peak_reserved_bytes']<24*1024**3
                cases.append({'micro':micro,'seconds':result['seconds'],'timed_seconds':seconds,'loss':result['loss'],
                              'gradient_relative_l2':grad_relative,'loss_relative':loss_relative,
                              'peak_allocated_bytes':result['peak_allocated_bytes'],
                              'peak_reserved_bytes':result['peak_reserved_bytes'],'eligible':eligible})
            except torch.cuda.OutOfMemoryError:
                cases.append({'micro':micro,'error':'CUDA out of memory','eligible':False})
        chosen=min((case for case in cases if case['eligible']),key=lambda case:(case['seconds'],case['micro']))
        selected[config_id]=chosen['micro'];rows[config_id]=cases
    artifact={'status':'passed','selected_microbatch':selected,'cases':rows,
              'criterion':'fastest median of three post-warmup effective-batch-64 backward timings on 32 node and 32 stiffness networks; gradient and loss versus micro8; memory below 24 GiB',
              'device':torch.cuda.get_device_name(0),'protocol_sha256':run.sha(run.CODE/'protocol.json')}
    run.dump(run.OUT/'microbatch_audit.json',artifact)
    print(artifact,flush=True)


if __name__=='__main__':main()
