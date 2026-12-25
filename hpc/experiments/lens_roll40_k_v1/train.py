"""Fit only a matched residual dynamics MLP. Freeze before opening development."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from hpc.experiments.paper_jepa_lowt_rollout_v1 import propagate as R
from hpc.experiments.paper_jepa_lowt_v1 import core as J
from . import metric

CODE = Path(__file__).resolve().parent
P = json.loads((CODE/'protocol.json').read_text())
OUT = J.ROOT/'notebooks/results'/P['job']
PROP = OUT/'propagator'


def cache(ae, norm, split):
    sims = J.load_split('forty',split)
    if split=='train':
        data = R.cache_latents(ae,norm,sims)
    else:
        with patch.object(R,'FRAMES',51):
            data = R.cache_latents(ae,norm,[sim[:51] for sim in sims])
    if data['identity']!=[(s,i) for s in J.SOURCES for i in J._ids('forty',split)]:
        raise ValueError(f'Unexpected split {split}')
    return sims,data


def epoch(model, optimizer, cache, stats):
    model.train()
    z,dz,context = R._normalized_inputs(cache, stats, 'cpu')
    counts = {s:0 for s in J.SOURCES}
    totals = {s:0.0 for s in J.SOURCES}
    for batch in R._shuffled_batches(cache):
        losses = []
        for src,rows in batch.items():
            if rows:
                i,t = torch.tensor(rows).T
                prediction = model(z[i,t], context[i])
                loss = (prediction-dz[i,t]).square().mean(-1).mean()
                losses.append(loss)
                totals[src] += float(loss.detach())*len(rows)
                counts[src] += len(rows)
        optimizer.zero_grad(set_to_none=True)
        torch.stack(losses).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
    if any(n!=40*499 for n in counts.values()):
        raise ValueError(counts)
    return {s:totals[s]/counts[s] for s in J.SOURCES}


def rollout(model, data, stats):
    # Pass the first latent only. Context is a graph encoding of the reference.
    initial = dict(identity=data['identity'],context=data['context'],z=data['z'][:,:1])
    with patch.multiple(R,FRAMES=51,TRANSITIONS=50):
        return R.rollout_latents(model,initial,stats,'cpu')


def fit(ae,norm,status):
    status('encoding training')
    train = cache(ae,norm,'train')[1]
    stats = R.fit_train_stats(train)
    status('encoding validation')
    sims,val = cache(ae,norm,'validation')
    target = metric.prepare(ae,norm,sims)
    torch.set_num_threads(1)
    R._seed_all(P['seed'])
    model = R.DeltaLatentDynamicsMLP(2,64,context_dim=16,graph_context_dim=16,
        context_include_temperature=False,context_pool_mode='mean')
    opt = torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
    best, chosen, history = -float('inf'), -1, []
    for n in range(201):
        row = dict(epoch=n)
        if n:
            row['train'] = epoch(model,opt,train,stats)
        if n%2==0:
            z = rollout(model,val,stats)
            assessment = metric.evaluate(target,z)
            with patch.object(R,'TRANSITIONS',50):
                row['one_step'] = R.validation_one_step_losses(model,val,stats,'cpu')
            row['validation'] = assessment
            if assessment['eligible_for_selection'] and assessment['score']>best+1e-4:
                best,chosen = assessment['score'],n
                J.save(PROP/'best.pt',dict(epoch=n,model_state_dict=model.state_dict(),stats=stats,
                    ae=P['ae'],protocol=J.sha(CODE/'protocol.json'),validation=assessment))
            status('training',epoch=n,validation=assessment['source_r2'],best_epoch=chosen)
        history.append(R._json_finite(row))
        J.dump(PROP/'history.json',history)
        if n%2==0 and chosen>=0 and n-chosen>=20:
            break
    if chosen<0:
        raise ValueError('No fully valid validation epoch')
    state = torch.load(PROP/'best.pt',map_location='cpu',weights_only=False)
    if state['epoch']!=chosen or state['ae']!=P['ae'] or state['protocol']!=J.sha(CODE/'protocol.json'):
        raise ValueError('Check selected state')
    path = PROP/'selected_propagator.pt'
    J.save(path,state)
    model.load_state_dict(state['model_state_dict'])
    model.requires_grad_(False).eval()
    J.dump(PROP/'selection.json',dict(selected_epoch=chosen,selected_score=best,
           response_informed_selection=True,selected_propagator_sha256=J.sha(path),
           ae_selected_sha256=P['ae'],validation=state['validation'],history=J.sha(PROP/'history.json')))
    J.load_split.cache_clear()
    return model,stats


def evaluate(ae,norm,model,stats):
    sims,data = cache(ae,norm,'evaluation')
    prepared = metric.prepare(ae,norm,sims)
    z = rollout(model,data,stats)
    summary = dict(reconstruction=metric.evaluate(prepared,data['z']),rollout=metric.evaluate(prepared,z))
    J.dump(OUT/'physical_scores.json',R._json_finite(summary))
    J.save(OUT/'development.pt',dict(identity=data['identity'],observed=data['z'],predicted=z))
    return {ident:(data['z'][j,0],z[j,50]) for j,ident in enumerate(data['identity'])}
