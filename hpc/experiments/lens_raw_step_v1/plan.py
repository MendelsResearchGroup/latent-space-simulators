"""Freeze the normalization comparison before any training."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import platform
import shutil
import subprocess
import sys

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[2]
RESULTS = ROOT / 'notebooks/results'
OUT = RESULTS / 'lens_raw_step_v1' / 'attempt_02'
LOW = [123,456,1024]
MIXED = [123,456,1024,786,2048]
ARMS = ['raw_delta','raw_all']
MARGIN = .01


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as file:
        json.dump(value,file,indent=2,allow_nan=False)
        file.write('\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parent(tag,seed):
    if tag=='n10':
        return RESULTS / f'lens_sample_curve_v1/paired_n10_s{seed}'
    if tag=='mixed':
        return RESULTS / f'lens_invariant_paper_v1/mixed_s{seed}'
    raise ValueError(tag)


def main():
    invariant=RESULTS/'lens_invariant_paper_v1/plan.json'
    cache=RESULTS/'lens_stiff80_v1/cache'
    files=[invariant,RESULTS/'lens_sample_curve_v1/plan.json',cache/'plan.json',cache/'lock.json']
    sources=[CODE/i for i in ('plan.py','run.py','raw_prop.py')]
    original=read(invariant)
    for collection in ['code','data']:
        for p,h in original[collection].items():
            assert sha(Path(p)) == h, p
    queue=[]
    validation={}
    for tag,seeds in (('n10',LOW),('mixed',MIXED)):
        for seed in seeds:
            src=parent(tag,seed)
            for name in ('ae','prop'):
                assert sha(src/(name+'.pt'))==read(src/'frozen.json')[name]
            files += [src/i for i in ('ae.pt','prop.pt','recipe.json','frozen.json','summary.json',
                                       'prop_history.json','rollout.json','reconstruction.json','validation_paths.pt')]
            if tag=='mixed':
                rc=cache/f's{seed}'
                assert sha(rc/'latent.pt')==read(rc/'ready.json')['latent']
                files.extend([rc/'ready.json',rc/'latent.pt'])
            record=read(src/'prop_history.json')
            row=record['evaluations'][record['best_epoch']//2]
            assert row['selected'] and row['eligible']
            validation[f'{tag}_s{seed}']={k:r['rollout_p_r2'] for k,r in row['sources'].items()}
            queue.extend(f'{tag}_s{seed}_{arm}' for arm in ARMS)
    hashes={str(p):sha(p) for p in files+sources}
    protocol = dict(study=OUT.parent.name,arms=ARMS,low_seeds=LOW,mixed_seeds=MIXED,queue=queue,
        parity='Compare frame 0–199 validation latents to the baseline with the CUDA tolerances used by lens_stiff80_v1/data.py (atol 2e-5, rtol 1e-5). Record the maximum discrepancy. Reuse the same trajectories in memory for every fit within a regime.',
        host=platform.node(),python=sys.executable,utc=datetime.now(timezone.utc).isoformat(),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),
        purpose='Remove normalization only in the propagator if validation rollout accuracy is retained for both families and both training regimes. All existing AEs, inference inputs, data splits and frozen results are preserved.',
        comparison='Reuse standardized trained baselines. For raw_delta standardize z and c0 but use raw increments and raw mean square loss. For raw_all also remove input normalization. No change to AE features, latent variables or decoder. Both variants predict a residual from current two-dimensional z and 16-component fixed context. Same initialization, optimizer, minibatches and model widths. No retraining AEs.',
        data='One trajectory per network, shared families, 500 frames. Low N10 train 0–9, validation 20–39, evaluation 40–119. Mixed train 0–59, validation 60–99 original trajectory, evaluation 100–199 with three-run mean strains. Reused analysis cohorts only. No final test.',
        selection='Observe frame zero, roll to frame 199. Validation physical p R2 after decoding positions, as in original paper protocol. Equal mean of both families over all valid validation networks (20/20 or 40/40 per family). Require all, both families, for eligibility. Every 2 epochs from 0 to 200, strict improvement >0.0001, earliest tie, patience 20 epochs. Record one-step and state errors. No eligible checkpoint is a failed fit. Freeze before evaluation. No evaluation use in selection.',
        criterion='Use the simplest candidate (raw_all then raw_delta then standardized) for prospective propagator training only if every fit selected is eligible and mean validation rollout R2 loses no more than the stated absolute margin vs baseline for every family and regime. The margin is a practical tolerance, not statistical equivalence. Summarize sourcewise analysis mean, sample SD, validity and differences independently for both arms. Do not relabel the old manuscript fits.',
        margin=MARGIN,validation_baseline=validation,baseline_rule=original['rule'],hashes=hashes)
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'snapshot').mkdir()
    for p in sources:
        shutil.copyfile(p,OUT/'snapshot'/p.name)
    write(OUT/'plan.json',protocol)
    write(OUT/'lock.json',dict(sha256=sha(OUT/'plan.json')))
    print(OUT,sha(OUT/'plan.json'),len(queue),flush=True)


if __name__=='__main__':
    main()
