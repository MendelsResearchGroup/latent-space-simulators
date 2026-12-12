"""Freeze ranking sources and submit the 30 additional node_low originals."""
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
PRIOR=ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10'
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_fixedk40'
FRESH=(80,)+tuple(range(91,120))
BATCHES=tuple(FRESH[n:n+3] for n in range(0,len(FRESH),3))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    ledger=OUT/'job_ledger.json'
    if ledger.exists():
        state=json.loads(ledger.read_text())
        if state['fresh_cohort']!=list(FRESH):
            raise ValueError('Existing ledger belongs to another cohort')
        for relative,expected in state['rank_source_sha256'].items():
            if digest(ROOT/relative)!=expected:
                raise ValueError(f'Frozen ranking source changed: {relative}')
    else:
        snapshot=OUT/'source_snapshot'/'rank'
        snapshot.mkdir(parents=True)
        paths=[CODE/'rank.py',CODE/'rank.pbs',CODE/'submit_rank.py',ROOT/'hpc/submission.py']
        paths.extend(PRIOR.glob('*.py'))
        for directory in ('mini_temperature200_ae40_node_geometry','mini_temperature200_frames500'):
            paths.extend((ROOT/'hpc/experiments'/directory).glob('*.py'))
        paths.extend((ROOT/'src/lss/engineering').glob('*.py'))
        hashes={}
        for path in paths:
            relative=path.relative_to(ROOT)
            target=snapshot/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
            hashes[str(relative)]=digest(path)
        state={'fresh_cohort':list(FRESH),'reused_inspected_cohort':list(range(81,91)),
               'source':'node_low','objectives':['intra','inter'],
               'rank_route':'joint10 independent delta_positions/delta_K; nodes_only uses delta_positions with K fixed',
               'rank_frames':[1,5,10,20,50],
               'rank_source_sha256':hashes,'rank_batches':{}}
    def save():
        ledger.write_text(json.dumps(state,indent=2)+'\n')
    save()
    for batch in BATCHES:
        label=':'.join(map(str,batch))
        if label in state['rank_batches']:
            continue
        job=submit_qsub(['-v',f'BATCH={label}',str(CODE/'rank.pbs')],host='zeus',timeout=60)
        state['rank_batches'][label]=job
        save()
        print('rank',label,job,flush=True)

if __name__=='__main__':
    main()
