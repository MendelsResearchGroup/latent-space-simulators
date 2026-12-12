"""One trajectory per family, with no outside learned weights or normalization."""
from __future__ import annotations
import copy,gc,json,math,random,time
import numpy as np
import torch
from . import core as C


def checkpoint(path,ae,norm,epoch,score):
    C.save(path,{'ae_state_dict':{k:v.detach().cpu().clone() for k,v in ae.state_dict().items()},
        'normalizers':{k:v.detach().cpu().clone() for k,v in norm.items()},'epoch':epoch,'validation_score':score,
        'protocol_sha256':C.sha(C.CODE/'protocol.json')})


@torch.no_grad()
def warm_validation(ae,norm,val):
    ae.eval();h0=[C.reference(ae,norm,s) for s in val];sums={s:[0.,0] for s in C.SOURCES}
    for i,sim in enumerate(val):
        source=str(sim[0].source_name)
        for first in range(0,201,32):
            rows=[(i,t) for t in range(first,min(first+32,201))]
            _,_,_,loss=C.encode_decode(ae,norm,val,rows,h0)
            sums[source][0]+=float(loss.sum());sums[source][1]+=len(rows)
    return sum(x/n for x,n in sums.values())/len(sums)


def fit_warm(ae,norm,train,val,seed,folder):
    opt=torch.optim.Adam(ae.parameters(),lr=1e-3,weight_decay=1e-5)
    history=[];best=math.inf;best_epoch=0
    for epoch in range(61):
        total=0.;count=0
        if epoch:
            ae.train()
            orders=[list(range(500)),list(range(500))]
            for i in range(2):random.Random(seed*1000003+epoch*2+i).shuffle(orders[i])
            for start in range(0,500,32):
                rows=[(i,t) for i in range(2) for t in orders[i][start:start+32]]
                opt.zero_grad(set_to_none=True)
                for cursor in range(0,len(rows),8):
                    part=rows[cursor:cursor+8]
                    h0=[C.reference(ae,norm,s) for s in train]
                    _,_,_,loss=C.encode_decode(ae,norm,train,part,h0)
                    (loss.sum()/len(rows)).backward()
                    total+=float(loss.detach().sum());count+=len(part)
                torch.nn.utils.clip_grad_norm_(ae.parameters(),1.,error_if_nonfinite=True);opt.step()
        score=warm_validation(ae,norm,val) if epoch%2==0 else None
        if score is not None:
            if not math.isfinite(score):raise ValueError('Nonfinite pretrain validation')
            if score<best*(1-1e-4):
                best,best_epoch=score,epoch;checkpoint(folder/'warm.pt',ae,norm,epoch,score)
        history.append({'epoch':epoch,'training_mse':total/count if count else None,'validation_mse':score,'selected_epoch':best_epoch})
        C.dump(folder/'warm_history.json',history)
        print('SPARSE',seed,'WARM',epoch,'validation',score,'best',best_epoch,flush=True)
        if epoch%2==0 and epoch-best_epoch>=20:break
    ae.load_state_dict(torch.load(folder/'warm.pt',map_location='cuda',weights_only=False)['ae_state_dict'])
    return history


@torch.no_grad()
def initial_scales(ae,norm,train,h0,edges,ema,predictor,seed):
    zs=[]
    for i in range(2):
        for start in range(0,500,32):
            zs.append(C.S.unmasked_latents_many(ae,norm,train,h0,[(i,t) for t in range(start,min(start+32,500))]))
    z_std=torch.cat(zs).std(0).clamp_min(1e-6)
    rows=[(i,t) for i in range(2) for t in (0,63,127,191,255,319,383,499)]
    recon,latent,_,_=C.S.spatial_losses(ae,ema,predictor,norm,z_std,train,h0,edges,rows,seed,0)
    if not all(math.isfinite(float(x)) and float(x)>0 for x in (recon,latent)):
        raise ValueError('Invalid initial JEPA scales')
    return z_std,{'reconstruction':float(recon),'latent':float(latent),'z_std':z_std.cpu().tolist(),'training_rows':rows}


def fit_jepa(ae,norm,train,val,seed,folder):
    ae.requires_grad_(True)
    for module in (ae.ref_node_in,ae.ref_edge_in):module.requires_grad_(False)
    ema=copy.deepcopy(ae).eval().requires_grad_(False)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    predictor=C.S.RegionPredictor().cuda()
    h0,edges=C.S.prepared(ae,norm,train);vh,ve=C.S.prepared(ae,norm,val)
    z_std,scales=initial_scales(ae,norm,train,h0,edges,ema,predictor,seed)
    C.dump(folder/'initial_scales.json',scales)
    params=[p for p in ae.parameters() if p.requires_grad]+list(predictor.parameters())
    opt=torch.optim.Adam(params,lr=1e-5,weight_decay=1e-5)
    history=[];best=math.inf;best_epoch=0
    for epoch in range(201):
        sums=[0.,0.,0]
        if epoch:
            ae.train();predictor.train()
            orders=[list(range(500)),list(range(500))]
            for i in range(2):random.Random(seed*1000003+epoch*2+i).shuffle(orders[i])
            for start in range(0,500,32):
                rows=[(i,t) for i in range(2) for t in orders[i][start:start+32]]
                opt.zero_grad(set_to_none=True)
                for cursor in range(0,len(rows),8):
                    part=rows[cursor:cursor+8]
                    recon,latent,_,_=C.S.spatial_losses(ae,ema,predictor,norm,z_std,train,h0,edges,part,seed,epoch)
                    loss=recon/scales['reconstruction']+latent/scales['latent']
                    (loss*len(part)/len(rows)).backward()
                    sums[0]+=float(recon.detach())*len(part);sums[1]+=float(latent.detach())*len(part);sums[2]+=len(part)
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();C.S.update_ema(ae,ema)
        report=C.S.ae_validation(ae,norm,val,vh,ve,seed,epoch,folder,C.SOURCES) if epoch%2==0 else None
        if report is not None:
            if not math.isfinite(report['score']):raise ValueError('Nonfinite JEPA validation')
            if report['score']<best*(1-1e-4):
                best,best_epoch=report['score'],epoch;checkpoint(folder/'jepa.pt',ae,norm,epoch,best)
        history.append({'epoch':epoch,'reconstruction':sums[0]/sums[2] if sums[2] else None,
            'regional_latent':sums[1]/sums[2] if sums[2] else None,'validation':report,'selected_epoch':best_epoch})
        C.dump(folder/'jepa_history.json',history)
        C.save(folder/'recovery.pt',{'epoch':epoch,'ae':ae.state_dict(),'ema':ema.state_dict(),'predictor':predictor.state_dict(),
            'optimizer':opt.state_dict(),'best_epoch':best_epoch,'best':best,'torch_rng':torch.get_rng_state(),
            'cuda_rng':torch.cuda.get_rng_state_all(),'protocol_sha256':C.sha(C.CODE/'protocol.json')})
        print('SPARSE',seed,'JEPA',epoch,'validation',report['score'] if report else None,'best',best_epoch,flush=True)
        if epoch%2==0 and epoch-best_epoch>=20:break
    return history


def train():
    torch.set_num_threads(6);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('RTX5090 GPU required')
    train_data=[];val=[];identities={}
    for source in C.SOURCES:
        sim,identity=C.load_case(source,0)
        if float(sim[0].temperature_K)!=.01:raise ValueError('Declared training temperature changed')
        train_data.append(sim);identities[f'{source}/0']=identity
        for ident in range(60,100):
            sim,identity=C.load_case(source,ident);val.append(sim[:201]);identities[f'{source}/{ident}']=identity
    C.dump(C.OUT/'sparse_input_hashes.json',identities)
    norm_cpu=C.fit_normalizers(train_data)
    for seed in C.P['sparse_seeds']:
        folder=C.OUT/f'one_s{seed}';folder.mkdir(exist_ok=False)
        started=time.time();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
        norm={k:v.cuda() for k,v in norm_cpu.items()};ae=C.make_ae(norm,'cuda')
        C.dump(folder/'recipe.json',{'seed':seed,'input_hashes_sha256':C.sha(C.OUT/'sparse_input_hashes.json'),
            'training_networks_per_family':1,'outside_pretraining':False,**C.provenance()})
        checkpoint(folder/'random.pt',ae,norm,0,None)
        warm=fit_warm(ae,norm,train_data,val,seed,folder)
        jepa=fit_jepa(ae,norm,train_data,val,seed,folder)
        C.dump(folder/'completed.json',{'status':'completed','seed':seed,'seconds':time.time()-started,
            'warm_selected_epoch':warm[-1]['selected_epoch'],'jepa_selected_epoch':jepa[-1]['selected_epoch'],
            'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),
            'checkpoints':{s:C.sha(folder/f'{s}.pt') for s in ('random','warm','jepa')},**C.provenance()})
        del ae,norm;gc.collect();torch.cuda.empty_cache()
    C.dump(C.OUT/'sparse_training_completed.json',{'status':'completed','seeds':C.P['sparse_seeds'],**C.provenance()})
    from .evaluate import evaluate
    evaluate('sparse')

if __name__=='__main__':train()
