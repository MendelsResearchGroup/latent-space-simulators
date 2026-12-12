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
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_intra_motion10_precisionfix'
IDS=tuple(range(81,91))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    ledger=OUT/'job_ledger.json'
    if ledger.exists():
        raise FileExistsError(ledger)
    snapshot=OUT/'source_snapshot'/'rank'
    snapshot.mkdir(parents=True)
    paths=[CODE/'rank.py',CODE/'precision_route.py',CODE/'precision_packer.py',CODE/'rank.pbs',CODE/'submit_rank.py',ROOT/'hpc/submission.py']
    for directory in ('mini_temperature200_ae40_node_geometry','mini_temperature200_frames500'):
        paths.extend((ROOT/'hpc/experiments'/directory).glob('*.py'))
    paths.extend((ROOT/'src/lss/engineering').glob('*.py'))
    hashes={}
    for path in paths:
        relative=path.relative_to(ROOT);target=snapshot/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    state={'cohort':IDS,'objective':'intra only','rank_frames':[1,5,10,20,50],
           'source_sha256':hashes,'rank':{}}
    def save():
        ledger.write_text(json.dumps(state,indent=2)+'\n')
    save()
    for index in IDS:
        job=submit_qsub(['-v',f'INDEX={index}',str(CODE/'rank.pbs')],host='zeus',timeout=60)
        state['rank'][str(index)]=job;save()
        print('rank',index,job,flush=True)

if __name__=='__main__':
    main()
