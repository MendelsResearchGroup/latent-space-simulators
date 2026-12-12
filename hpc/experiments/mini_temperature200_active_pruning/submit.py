"""Submit the already-frozen active-pruning matrix once through normal zeus."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub
from hpc.experiments.mini_temperature200_frames500.prepare_rc_physical import sha,dump

CODE = Path(__file__).resolve().parent
OUT = ROOT/'notebooks/results/mini_temperature200_active_pruning'


def main():
    frozen = json.loads((OUT/'frozen_designs.json').read_text())
    protocol = json.loads((OUT/'physical_protocol.json').read_text())
    if protocol['status']!='frozen_before_lammps' or frozen['protocol_sha256']!=sha(OUT/'physical_protocol.json'):
        raise ValueError('Designs are not frozen')
    if len(frozen['designs'])!=23 or len(frozen['conditions'])!=24:
        raise ValueError('Unexpected matrix')
    ledger = OUT/'job_ledger.json'
    if ledger.exists() or (OUT/'runs').exists():
        raise FileExistsError('Job already submitted or physics already started')
    job = submit_qsub([str(CODE/'physical.pbs')],host='zeus')
    dump(ledger,{'physical_job_id':job,'frozen_designs_sha256':sha(OUT/'frozen_designs.json'),
        'protocol_sha256':sha(OUT/'physical_protocol.json'),'pbs_sha256':sha(CODE/'physical.pbs'),
        'runner_sha256':sha(CODE/'run_physical.py'),'collector_sha256':sha(CODE/'collect.py')})
    print(job,flush=True)


if __name__=='__main__':
    main()
