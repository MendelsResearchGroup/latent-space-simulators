"""Serial, frozen 2D periodic LENS comparisons for the manuscript."""
from pathlib import Path
import os, sys, platform, time, gc, shutil, statistics
import torch
import numpy as np
from hpc.experiments.lens_invariant_v1 import model as I, evaluate as E
from hpc.experiments.paper_jepa_lowt_rollout_v1 import core as C
from hpc.experiments.lens_invariant_paper_v1 import ae, mixed, prop, score

J=I.J
CODE=Path(__file__).resolve().parent
ROOT=J.ROOT/'notebooks/results'/CODE.name
QUEUE=[(regime,seed) for seed in (123,456,1024) for regime in ('one','twenty','mixed')]+[('mixed',786),('mixed',2048)]
RULE="""Fresh unmasked periodic encoder, 2 scalars, same AE architecture for all. Low T per family:
one ID0 or twenty 0-19, validation 20-39, paper evaluation 40-119. Mixed 0.01-2K 0-59,
validation 60-99, existing analysis 100-199. No new final test. Train on all 500 frames of one
trajectory per structure, training-only moments, no warm transfer, no response inputs.
AdamW first epoch node displacement, then Adam up to 60 epochs equal standardized displacement and
relative-motion MSE, batch 32, lr .0001, decay .00001 clip 1. AE equal family validation node
MSE best strict >1e-8 gain earliest tie patience 12. Freeze before training delta MLP 2+16->64->64->2,
standardized one-step increments, all 499 transitions Adam batch32 lr .0001 decay .00001 clip 1.
Response-informed MLP validation at 0 and every 2 to 200, maximize equal family autonomous
physical p R2 through frame 199, exact reference + decoded future only, all finite all valid in
both sources, earliest best >.0001 gain, patience 20 epochs. Fixed initial q=.1 boundaries.
Low folded endpoint from changes of physical mean spans frames 0 and 199 (min max span change
1e-12), mixed OLS 0..199 minimum fitted axial range .001, validation original simulation,
analysis against mean strains of 3 simulations. Both AE reconstruction and autoregression.
No selection or stopping on analysis outcomes. No temperature or family label in model."""
def log(*args):
    print(time.ctime(),*args,flush=True)

def manifest():
    ROOT.mkdir(exist_ok=False)
    files=set([*CODE.glob('*.py'),*I.CODE.glob('*.py'),Path(I.A.__file__),Path(E.D.__file__),
          Path(J.__file__),Path(C.__file__),Path(mixed.V.J.__file__),Path(mixed.E.__file__),
          J.CODE/'protocol.json',C.CODE/'protocol.json',score.frozen_evaluator()._PATH,
          J.ROOT/'hpc/experiments/lens_thermal_mean_v1/strain_errors.py',
          *sorted((J.ROOT/'src/lss/dynamics').rglob('*.py'))])
    for f in files:
        dst=ROOT/'snapshot'/f.relative_to(J.ROOT)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dst)
    sources=[mixed.TRAIN_HASHES,mixed.EVALUATION_HASHES,mixed.MEAN_STRAINS,J.ROOT/J.P['data_manifest']]
    J.dump(ROOT/'plan.json',dict(rule=RULE,queue=QUEUE,host=platform.node(),pid=os.getpid(),python=sys.executable,
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),started=time.time(),
        code={str(f):J.sha(f) for f in files},data={str(f):J.sha(f) for f in sources}))

def load(regime,split):
    if regime=='mixed':
        log('reading mixed',split)
        return mixed.load(split)[0]
    if split=='evaluation':
        split='heldout'
    if regime=='one' and split=='train':
        return J.load_split('one','train')
    return C.load_split('twenty',split)

def training_inputs(sims,validation):
    # Population moments on the training cohort alone, one graph at a time.
    identity={k:torch.tensor(float(k.endswith('std')),device='cuda') for k in I.KEYS}
    td=[I.prepare(s,identity) for s in sims]
    stats={}
    for k,col in [('node_feature',0),('target',1),('edge',2),('ref_edge',4)]:
        sums=[];squares=[];n=0
        for record in td:
            v=record[col].flatten(0,-2).double()
            sums.append(v.sum(0));squares.append(v.square().sum(0));n+=len(v)
        mean=sum(sums)/n
        std=(sum(squares)/n-mean.square()).clamp_min(1e-12).sqrt()
        assert torch.isfinite(std).all()
        stats[k+'_mean']=mean.float()
        stats[k+'_std']=std.float()
        for record in td:
            record[col].sub_(stats[k+'_mean']).div_(stats[k+'_std'])
    vd=[I.prepare(s,stats) for s in validation]
    return td,vd,stats

def cache(m,stats,sims,frames):
    data=E.cache(m,stats,sims,frames,2,device='cuda')
    m.cuda()
    return {k:v.cuda() if torch.is_tensor(v) else v for k,v in data.items()}

def freeze(folder,regime,seed):
    hot=regime=='mixed'
    sims=load(regime,'train')
    validation=load(regime,'validation')
    log('loaded',regime,seed,len(sims),len(validation))
    assert len(validation)==(80 if hot else 40)
    assert len(sims)==dict(one=2,twenty=40,mixed=120)[regime]
    td,vd,norm=training_inputs(sims,validation)
    stats={k:v.cpu() for k,v in norm.items()}
    J.dump(folder/'recipe.json',dict(seed=seed,regime=regime,params=I.PARAMS,plan=J.sha(ROOT/'plan.json'),
        started=time.time(),train=[(str(s[0].source_name),int(s[0].source_sim_id)) for s in sims],
        validation=[(str(s[0].source_name),int(s[0].source_sim_id)) for s in validation]))
    m=ae.fit(folder,seed,sims,td,vd,stats)
    del td,vd
    log('AE frozen',folder.name)
    tr=cache(m,stats,sims,500)
    va=cache(m,stats,validation,500)
    reader=score.Readout(m,norm,validation,hot,{})
    dynamics,scale=prop.fit(folder,seed,tr,va,reader.assess)
    J.dump(folder/'frozen.json',dict(ae=J.sha(folder/'ae.pt'),prop=J.sha(folder/'prop.pt'),
        validated=time.time(),response_informed=True))
    J.save(folder/'validation_paths.pt',dict(identity=va['identity'],observed=va['z'][:,:200].cpu(),
        rollout=prop.rollout(dynamics,scale,va).detach().cpu()))
    return m,stats,dynamics,scale

@torch.no_grad()
def evaluate(folder,regime,m,stats,dynamics,scale):
    hot=regime=='mixed'
    sims=load(regime,'evaluation')
    targets=mixed.targets() if hot else {}
    data=cache(m,stats,sims,200)
    reader=score.Readout(m,{k:v.cuda() for k,v in stats.items()},sims,hot,targets)
    # The autonomous model receives the initial state and static graph context only.
    initial=dict(data,z=data['z'][:,:1])
    roll=prop.rollout(dynamics,scale,initial)
    assert torch.equal(roll[:,0],data['z'][:,0])
    J.save(folder/'paths.pt',dict(z=data['z'].cpu(),rollout=roll.cpu(),identity=data['identity']))
    output={}
    for name,z in [('rollout',roll),('reconstruction',data['z'])]:
        result=reader.score(z,True)
        J.dump(folder/(name+'.json'),result)
        output[name]=result['summary']
    for src in output['rollout']:
        i=[j for j,key in enumerate(data['identity']) if key[0]==src]
        p=np.array([r['true_p'] for r in result['rows'] if r['source']==src])
        zz=data['z'][i,0].cpu().numpy()
        vals=[float(np.corrcoef(col,p)[0,1]) if col.std()>0 else None for col in zz.T]
        output.setdefault('initial',{})[src]=dict(r=vals,valid=len(i),total=len(i))
    J.dump(folder/'summary.json',output)
    log(folder.name,output)
    return output

def report(results):
    J.dump(ROOT/'results.json',results)
    aggregate={}
    for regime in sorted({k.split('_')[0] for k in results}):
        fits=[v for k,v in results.items() if k.startswith(regime+'_')]
        agg={}
        for name in ['reconstruction','rollout']:
            for src in fits[0][name]:
                groups=[f[name][src] for f in fits]
                vals=[g['r2'] for g in groups if g['r2'] is not None]
                agg[name+'_'+src]=dict(fits=len(fits),valid=sum(g['valid'] for g in groups),total=sum(g['total'] for g in groups),
                    mean=statistics.mean(vals) if len(vals)==len(fits) else None,
                    sd=statistics.stdev(vals) if len(vals)==len(fits)>1 else None)
        aggregate[regime]=agg
    J.dump(ROOT/'aggregate.json',aggregate)

def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    manifest()
    results={}
    for regime,seed in QUEUE:
        folder=ROOT/f'{regime}_s{seed}'
        folder.mkdir()
        log('starting',folder.name)
        try:
            models=freeze(folder,regime,seed)
        except RuntimeError as exc:
            if str(exc)!='No eligible validation rollout checkpoint':
                raise
            J.dump(folder/'failed.json',dict(reason=str(exc),seed=seed,regime=regime,time=time.time()))
            log('No eligible validation rollout checkpoint',folder.name)
            continue
        log('models frozen',folder.name)
        results[folder.name]=evaluate(folder,regime,*models)
        report(results)
        lines=[]
        for name in ('reconstruction','rollout'):
            lines.append(name+' '+', '.join(f"{src} {r['r2']} ({r['valid']}/{r['total']})" for src,r in results[folder.name][name].items()))
        with (J.ROOT/'notebooks/latent_space/experiment_results_index.md').open('a') as fp:
            print(f"\nInvariant paper [{folder.name}](../results/{ROOT.name}/{folder.name}/summary.json) physical p R², "+' | '.join(lines),file=fp)
        del models
        gc.collect()
        torch.cuda.empty_cache()
    J.dump(ROOT/'done.json',dict(time=time.time(),completed=list(results),failed=[p.parent.name for p in ROOT.glob('*/failed.json')]))
if __name__=='__main__':
    main()
