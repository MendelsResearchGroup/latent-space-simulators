"""Collect completed frozen physical designs after an import-only failure."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub
sys.path.insert(0,str(ROOT/'hpc/experiments/mini_temperature200_frames500'))
from prepare_rc_physical import dump,sha

CODE=Path(__file__).resolve().parent
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry/v2'
IDS=(80,95,106,115,119)


def main():
    ledger=OUT/'job_ledger.json'
    state=json.loads(ledger.read_text())
    if 'collect_retry' in state or (OUT/'physical_completion.json').exists():
        raise FileExistsError('Collection retry already started or completed')
    frozen=json.loads((OUT/'frozen_designs.json').read_text())
    if frozen['protocol_sha256']!=sha(OUT/'physical_protocol.json'):
        raise ValueError('Frozen design/protocol mismatch')
    for index in IDS:
        batch=json.loads((OUT/f'run_batch_{index:05d}.json').read_text())
        complete=json.loads((OUT/f'run_complete_{index:05d}.json').read_text())
        if batch['frozen_designs_sha256']!=sha(OUT/'frozen_designs.json') or complete['designs_total']!=45:
            raise ValueError(f'Incomplete frozen physical batch {index}')
    job=submit_qsub([str(CODE/'collect.pbs')],host='zeus')
    state['collect_retry']={'job_id':job,'reason':'4748133 collector import-only failure before writing results; all five physical batches completed; no design rerun',
                            'collector_sha256':sha(CODE/'collect.py'),'pbs_sha256':sha(CODE/'collect.pbs')}
    dump(ledger,state)
    print(job,flush=True)


if __name__=='__main__':
    main()
