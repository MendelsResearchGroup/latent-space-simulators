"""Frozen AE40 -> matched dynamics -> physical evaluation -> one final spring edit."""
from pathlib import Path
from unittest.mock import patch
import os
import platform
import sys
import time
import traceback

import numpy as np
import torch
from hpc.experiments.lens_roll_k_v1 import pipeline as pilot
from .train import CODE,J,OUT,P,PROP,R,fit,evaluate

C,F,motion = pilot.C,pilot.F,pilot.motion
FREEZE = OUT/'freeze.json'
OBS = OUT.parent/'lens_motion_k_v1/s123'
INDEX = pilot.INDEX


def status(stage, **kw):
    row = dict(stage=stage,pid=os.getpid(),time=time.time(),**kw)
    J.dump(OUT/'status.json',row)
    print(row,flush=True)


def log(message):
    with INDEX.open('a') as stream:
        stream.write('\n\n'+message+'\n')


def lock():
    J.checked(J.selected_folder('forty',123)/'selected_ae.pt',P['ae'])
    if any(set(J._ids('forty',a)) & set(J._ids('forty',b))
           for a in ('train','validation','calibration','evaluation')
           for b in ('train','validation','calibration','evaluation') if a!=b):
        raise ValueError('Overlapping split')
    code = {}
    paths = [*CODE.glob('*.py'),CODE/'protocol.json',Path(pilot.__file__),Path(motion.__file__),
             Path(R.__file__),Path(J.__file__),J.CODE/'protocol.json',J.ROOT/J.P['data_manifest'],
             *sorted((J.ROOT/'src/lss/dynamics').rglob('*.py')),
             *sorted((J.ROOT/'src/lss/engineering').rglob('*.py'))]
    for path in paths:
        key = str(path.relative_to(J.ROOT))
        code[key] = J.sha(path)
        target = OUT/'source'/key
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_bytes(path.read_bytes())
        J.checked(target,code[key])
    recipe = dict(job=P['job'],code=code,protocol=P,host=platform.node(),python=sys.executable,
                  pid=os.getpid(),torch=torch.__version__,numpy=np.__version__,start=time.time(),
                  device='cpu',workers=P['workers'],lammps=J.sha(C.LMP))
    J.dump(OUT/'recipe.json',recipe)
    return recipe


def designs(recipe,model,stats,expected):
    status('designing')
    J.checked(pilot.spring.FREEZE,motion.P['parent_freeze_sha256'])
    original = pilot.spring.read(pilot.spring.FREEZE)
    J.checked(OBS/'freeze.json','c8a43e88a05b87d43fbbb530437f8ac4701ebd567c2eae730c3eee9529259511')
    control = pilot.spring.read(OBS/'freeze.json')
    axes = {s:torch.tensor(control['calibration'][s]['axes']['50'],dtype=torch.float64) for s in J.SOURCES}
    selection = pilot.spring.read(PROP/'selection.json')
    J.checked(PROP/'selected_propagator.pt',selection['selected_propagator_sha256'])
    if control['checkpoint']!=P['ae'] or selection['ae_selected_sha256']!=P['ae']:
        raise ValueError('Wrong encoding')
    code = dict(original['code'])
    code.update(recipe['code'])
    for path in [OBS/'freeze.json',PROP/'selected_propagator.pt',PROP/'selection.json',
                 J.selected_folder('forty',123)/'selected_ae.pt',OUT/'physical_scores.json',
                 OUT/'development.pt',pilot.spring.FREEZE]:
        code[str(path.relative_to(J.ROOT))] = J.sha(path)
    for key,h in code.items():
        J.checked(J.ROOT/key,h)
    bundle,_ = C.model_bundle()
    model.double().requires_grad_(False).eval()
    stats = {key:v.double() for key,v in stats.items()}
    networks = original['networks']
    endpoints = []
    for name,net in sorted(networks.items(),key=lambda pair:(pair[1]['source']!='stiffness_low',pair[1]['index'])):
        src,i = net['source'],net['index']
        info = motion.physical.read_network(src,i)
        if motion.physical.verification_info(info)!=net['verification']:
            raise ValueError(name)
        np.testing.assert_array_equal(info['k'],net['k'])
        k = torch.tensor(info['k'],dtype=torch.float64,requires_grad=True)
        z0,z50 = pilot.predicted_motion(bundle['ae'],bundle['normalizers'],model,stats,info['sim'][0],k)
        truth = torch.stack(expected[src,i]).double()
        err = float((torch.stack([z0,z50]).detach()-truth).abs().max())
        if not np.isfinite(err) or err>0.001:
            raise ValueError((name,err))
        score = axes[src].dot(z50-z0)
        gradient, = torch.autograd.grad(score,k)
        proposal = motion.spring_steps.projected_step(k.detach(),-gradient,P['step']*float(k.detach().mean()))
        endpoint = motion.export(OUT,info,name,'rollout',proposal.numpy(),1)
        endpoints.append(dict(endpoint,score=float(score.detach()),parity=err,gradient_max=float(gradient.abs().max())))
    if len(endpoints)!=80 or set(expected)!={(n['source'],n['index']) for n in networks.values()}:
        raise ValueError('Incomplete cohort')
    J.dump(FREEZE,dict(recipe,code=code,checkpoint=P['ae'],propagator=selection,networks=networks,
                       axes={s:a.tolist() for s,a in axes.items()},designs=endpoints,end=time.time()))
    J.dump(OUT/'seal.json',dict(sha256=J.sha(FREEZE),time=time.time()))


def collect():
    originals = pilot.base.parent_rows()
    batch = pilot.spring.read(FREEZE)
    results = pilot.spring.read(OUT/'verification.json')
    digest = J.sha(FREEZE)
    lookup = {r['label']:r for r in results['rows']}
    if results['freeze']!=digest or len(lookup)!=80 or results['total']!=80:
        raise ValueError('Incomplete verification')
    rows,summary = [],[]
    for d in batch['designs']:
        r = lookup[d['label']]
        if r['freeze']!=digest or r['network_sha256']!=d['graph'] or r['script_sha256']!=d['script']:
            raise ValueError(d['label'])
        row = dict(name=d['name'],source=batch['networks'][d['name']]['source'],valid=r['valid'],status=r['status'])
        for metric in ('boundary','box'):
            if r['valid']:
                row[metric] = r[f'p_{metric}_fit_10_50']-originals[d['name'],'f100'][f'{metric}_original']
        rows.append(row)
    lines = ['### AE40 autonomous one-step spring edits, lens_roll40_k_v1']
    for src in J.SOURCES:
        for metric in ('boundary','box'):
            delta = [r[metric] for r in rows if r['source']==src and r['valid']]
            wins = sum(x<0 for x in delta)
            median = float(np.median(delta)) if delta else None
            summary.append(dict(source=src,metric=metric,lower=wins,valid=len(delta),planned=40,median=median))
            if metric=='boundary':
                lines.append(f'- {src} valid {len(delta)}/40, lower {wins}/40, median Δp {median}.')
    J.dump(OUT/'summary.json',dict(summary=summary,changes=rows,freeze=digest,verification=J.sha(OUT/'verification.json')))
    log('\n'.join(lines+['[Boundary and box results](../results/lens_roll40_k_v1/summary.json).']))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(2)
    recipe = lock()
    ae,norm,receipt = J.load_selected('forty',123)
    if receipt['selected_ae_sha256']!=P['ae'] or any(p.requires_grad for p in ae.parameters()):
        raise ValueError('Encoder not frozen')
    model,stats = fit(ae,norm,status)
    torch.set_num_threads(2)
    status('evaluating frozen model')
    expected = evaluate(ae,norm,model,stats)
    scores = pilot.spring.read(OUT/'physical_scores.json')
    selected = pilot.spring.read(PROP/'selection.json')
    lines = [f"**lens_roll40_k_v1** selected epoch {selected['selected_epoch']}. Physical boundary OLS10–50, development, seed 123 only."]
    for mode,s in scores.items():
        for src,r2 in s['source_r2'].items():
            lines.append(f"- {mode} {src} R² {r2}, {s['valid_per_source'][src]}/40 valid.")
    log('\n'.join(lines+['[Physical scores](../results/lens_roll40_k_v1/physical_scores.json).']))
    torch.set_num_threads(1)
    designs(recipe,model,stats,expected)
    with patch.multiple(F,OUT=OUT,FREEZE=FREEZE,WORKERS=P['workers'],status=status):
        F.verify()
    collect()
    status('completed')


if __name__=='__main__':
    try:
        main()
    except Exception:
        status('failed',error=traceback.format_exc())
        log('**lens_roll40_k_v1 failed**. [Error](../results/lens_roll40_k_v1/status.json).')
        raise
