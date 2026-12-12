"""Submit the frozen read-only held-out AE gradient audit through normal zeus."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub
from hpc.experiments.mini_temperature200_frames500.prepare_rc_physical import sha,dump

CODE = Path(__file__).resolve().parent
OUT = ROOT/'notebooks/results/mini_temperature200_along_weak_audit'
MODEL = ROOT/'notebooks/results/mini_temperature200_bend_scaling/count40_seed123/ae.pt'
MANIFEST = ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'


def main():
    if (OUT/'job_ledger.json').exists() or (OUT/'protocol.json').exists():
        raise FileExistsError('Audit already submitted or started')
    script, pbs = CODE/'audit.py', CODE/'audit.pbs'
    # The exact code, checkpoint and manifest identities enter the ledger before gradients run.
    identities = {'script_sha256':sha(script),'pbs_sha256':sha(pbs),
        'ae_sha256':sha(MODEL),'manifest_sha256':sha(MANIFEST)}
    job = submit_qsub([str(pbs)],host='zeus')
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/'job_ledger.json',{'job_id':job,**identities})
    print(job,flush=True)


if __name__=='__main__':
    main()
