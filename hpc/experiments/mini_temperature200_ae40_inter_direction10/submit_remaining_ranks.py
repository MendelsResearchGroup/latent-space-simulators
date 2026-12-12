"""Continue rank submissions after confirmed timed-out INDEX=83 acceptance."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

CODE=Path(__file__).resolve().parent
LEDGER=ROOT/'notebooks/results/mini_temperature200_ae40_inter_direction10/job_ledger.json'

def main():
    state=json.loads(LEDGER.read_text())
    if state['rank']!={'81':'4778826.zeus-master','82':'4778827.zeus-master',
                       '83':'4778828.zeus-master'}:
        raise ValueError('Rank ledger changed; inspect scheduler before continuing')
    for index in range(84,91):
        job=submit_qsub(['-v',f'INDEX={index}',str(CODE/'rank.pbs')],host='zeus',timeout=60)
        state['rank'][str(index)]=job
        LEDGER.write_text(json.dumps(state,indent=2)+'\n')
        print('rank',index,job,flush=True)

if __name__=='__main__':
    main()
