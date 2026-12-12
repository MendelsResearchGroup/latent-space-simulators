"""Submit the declared intra-only ten-network ranking cohort."""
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
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_joint10'
IDS=tuple(range(81,91))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    ledger=OUT/'job_ledger.json'
    if ledger.exists():
        state=json.loads(ledger.read_text())
        if state['cohort']!=list(IDS) or state['source']!='node_low':
            raise ValueError('Existing ledger belongs to another cohort')
        for path,expected in state['source_sha256'].items():
            if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected and path!=str((CODE/'submit_rank.py').relative_to(ROOT)):
                raise ValueError(f'Frozen ranking source changed: {path}')
    else:
        snapshot=OUT/'source_snapshot'/'rank'
        snapshot.mkdir(parents=True)
        paths=[CODE/'rank.py',CODE/'source.py',CODE/'independent_route.py',CODE/'precision_packer.py',CODE/'rank.pbs',CODE/'submit_rank.py',ROOT/'hpc/submission.py']
        for directory in ('mini_temperature200_ae40_node_geometry','mini_temperature200_frames500'):
            paths.extend((ROOT/'hpc/experiments'/directory).glob('*.py'))
        paths.extend((ROOT/'src/lss/engineering').glob('*.py'))
        hashes={}
        for path in paths:
            relative=path.relative_to(ROOT);target=snapshot/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
            hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
        state={'cohort':IDS,'source':'node_low','objectives':['intra','inter'],
               'edit_components':['independent_positions','additive_physical_k'],
               'rank_frames':[1,5,10,20,50],
               'source_sha256':hashes,'rank':{}}
    def save():
        ledger.write_text(json.dumps(state,indent=2)+'\n')
    save()
    for index in IDS:
        if str(index) in state['rank']:
            continue
        job=submit_qsub(['-v',f'INDEX={index}',str(CODE/'rank.pbs')],host='zeus',timeout=60)
        state['rank'][str(index)]=job;save()
        print('rank',index,job,flush=True)

if __name__=='__main__':
    main()
