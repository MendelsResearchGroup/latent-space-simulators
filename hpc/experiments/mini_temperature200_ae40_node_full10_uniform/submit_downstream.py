"""Queue uniform-control freeze and verification from already completed rankings."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_full10_uniform'
PRIOR=ROOT/'notebooks/results/mini_temperature200_ae40_node_full10'
IDS=tuple(range(81,91))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    ledger=OUT/'job_ledger.json'
    if ledger.exists() or (OUT/'frozen_designs.json').exists():
        raise FileExistsError('Uniform cohort already submitted or frozen')
    previous=json.loads((PRIOR/'job_ledger.json').read_text())
    if set(previous['rank'])!={str(i) for i in IDS}:
        raise ValueError('Incomplete original ranking jobs')
    for name,expected in previous['source_sha256'].items():
        if name.startswith('hpc/experiments/mini_temperature200_ae40_node_full10/') and \
           Path(name).name in {'rank.py','source.py','precision_route.py','precision_packer.py'} and \
           hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Original rank source changed: {name}')
    stage={}
    for index in IDS:
        directory=PRIOR/'stage1'/f'network_{index:05d}'
        selection=directory/'selection.json';gradient=directory/'node_gradients.csv'
        if not selection.is_file() or not gradient.is_file():
            raise FileNotFoundError(f'Missing original ranking {index}')
        stage[str(index)]={'rank_job_id':previous['rank'][str(index)],
            'selection_sha256':hashlib.sha256(selection.read_bytes()).hexdigest(),
            'gradient_csv_sha256':hashlib.sha256(gradient.read_bytes()).hexdigest()}
    snapshot=OUT/'source_snapshot'/'downstream'
    snapshot.mkdir(parents=True,exist_ok=False)
    paths=list(CODE.glob('*.py'))+list(CODE.glob('*.pbs'))+[ROOT/'hpc/submission.py']
    paths.extend((ROOT/'hpc/experiments/mini_temperature200_ae40_node_full10'/name)
                 for name in ('rank.py','precision_route.py','precision_packer.py'))
    for directory in ('mini_temperature200_ae40_node_geometry',
                      'mini_temperature200_ae40_node_geometry_larger',
                      'mini_temperature200_ae40_node_geometry_fixed_boundary_v2',
                      'mini_temperature200_frames500','mini_temperature200_rc40_early'):
        paths.extend((ROOT/'hpc/experiments'/directory).glob('*.py'))
    paths.extend((ROOT/'src/lss/engineering').glob('*.py'))
    hashes={}
    for path in paths:
        relative=path.relative_to(ROOT);target=snapshot/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    state={'cohort':IDS,'source':'node_low','objectives':['intra','inter'],
        'control':'uniform movable except union intra/inter tops; no degree/margin matching',
        'reused_original_results':str(PRIOR),'reused_rankings':stage,
        'prior_ledger_sha256':hashlib.sha256((PRIOR/'job_ledger.json').read_bytes()).hexdigest(),
        'source_sha256':hashes,'physical':{}}
    def save():
        ledger.write_text(json.dumps(state,indent=2)+'\n')
    save()
    prepare=submit_qsub([str(CODE/'prepare.pbs')],host='zeus',timeout=60)
    state['prepare']=prepare;save()
    print('prepare',prepare,flush=True)
    for index in IDS:
        job=submit_qsub(['-W',f'depend=afterok:{prepare}','-v',f'INDEX={index}',
                         str(CODE/'physical.pbs')],host='zeus',timeout=60)
        state['physical'][str(index)]=job;save()
        print('physical',index,job,flush=True)
    dependency='afterany:'+':'.join(state['physical'][str(i)] for i in IDS)
    collector=submit_qsub(['-W',f'depend={dependency}',str(CODE/'collect.pbs')],host='zeus',timeout=60)
    state['collector']=collector;save()
    print('collector',collector,flush=True)

if __name__=='__main__':
    main()
