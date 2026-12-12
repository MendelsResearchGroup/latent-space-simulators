"""Freeze the reviewed study, then submit explicit shared PBS chain links."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT/'hpc/experiments/lowt200_response_ood_v1'
OUT = ROOT/'notebooks/results/lowt200_response_ood_v1'
CODE = OUT/'code_v1'
LEDGER = OUT/'job_ledger.json'
FILES = ('protocol.json','run.py','fit.pbs','collect.pbs','collect.py','submit.py','checks.py','check_receipt.json')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix+'.pending')
    pending.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    pending.replace(path)


def freeze():
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError('Study already frozen or submitted')
    p = json.loads((HERE/'protocol.json').read_text())
    if sha(ROOT/p['split_manifest']) != p['split_manifest_sha256']:
        raise ValueError('Cohort split changed')
    receipt = json.loads((HERE/'check_receipt.json').read_text())
    if receipt['status'] != 'passed' or receipt['run_sha256'] != sha(HERE/'run.py') or \
            receipt['protocol_sha256'] != sha(HERE/'protocol.json') or \
            receipt['checks_sha256'] != sha(HERE/'checks.py'):
        raise ValueError('Focused check receipt changed')
    for name,(relative,digest) in p['helpers'].items():
        if sha(ROOT/relative) != digest:
            raise ValueError(f'Helper changed: {name}')
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE/name,CODE/name)
    shutil.copytree(ROOT/'src', CODE/'src', ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    source_manifest = {str(path.relative_to(CODE)):sha(path)
                       for path in sorted((CODE/'src').rglob('*.py'))}
    write_json(CODE/'source_manifest.json',source_manifest)
    names = {name:sha(CODE/name) for name in FILES}
    names['source_manifest.json'] = sha(CODE/'source_manifest.json')
    write_json(CODE/'manifest.json',names)
    OUT.mkdir(parents=True,exist_ok=True)
    ledger = {'status':'frozen_before_submission','frozen_at':datetime.now(timezone.utc).isoformat(),
              'code_manifest_sha256':sha(CODE/'manifest.json'),
              'split_manifest_sha256':p['split_manifest_sha256'],
              'protocol_sha256':sha(CODE/'protocol.json'),
              'resources':p['resources'],'jobs':{},'attempts':{},
              'final_test_used':False,'ood_scored_before_frozen_checkpoints':False}
    write_json(LEDGER,ledger)
    return ledger


def frozen():
    ledger = json.loads(LEDGER.read_text())
    if sha(CODE/'manifest.json') != ledger['code_manifest_sha256']:
        raise ValueError('Code manifest changed')
    for name,digest in json.loads((CODE/'manifest.json').read_text()).items():
        if sha(CODE/name) != digest:
            raise ValueError(f'Frozen file changed: {name}')
    for name,digest in json.loads((CODE/'source_manifest.json').read_text()).items():
        if sha(CODE/name) != digest:
            raise ValueError(f'Frozen source changed: {name}')
    p = json.loads((CODE/'protocol.json').read_text())
    if sha(ROOT/p['split_manifest']) != p['split_manifest_sha256']:
        raise ValueError('Split changed')
    return ledger,p


def scheduler_record(job_id: str):
    command=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=8',
             'zeus',f'/opt/pbs/bin/qstat -x -t -f -F json {job_id}']
    output=subprocess.run(command,capture_output=True,text=True,check=True,timeout=120).stdout
    jobs=json.loads(output)['Jobs']
    if set(jobs)!={job_id}:
        raise ValueError(f'Scheduler cannot confirm exact job {job_id}')
    return jobs[job_id]


def submit(label: str):
    ledger,p = frozen()
    if label in ledger['jobs'] or label in ledger['attempts']:
        raise ValueError('Ambiguous or duplicate submission attempt')
    if label == 'collect':
        parents = [ledger['jobs'][f'score{seed}']['job_id'] for seed in p['seeds']]
        dependency = 'afterany:'+':'.join(parents)
        cpus,mem,script = 2,4,'collect.pbs'
        variables = f'LSS_CODE_ROOT={CODE}'
        stage = 'collect'; seed = None
    else:
        stage = next((s for s in ('ae','prop','score') if label.startswith(s)),None)
        if stage is None:
            raise ValueError(label)
        seed = int(label[len(stage):])
        if seed not in p['seeds']:
            raise ValueError(label)
        prior = {'ae':None,'prop':'ae','score':'prop'}[stage]
        dependency = f"afterany:{ledger['jobs'][f'{prior}{seed}']['job_id']}" if prior else None
        cpus = p['resources'][stage]['ncpus']
        mem = p['resources'][stage]['mem_gb']
        script = 'fit.pbs'
        variables = f'LSS_CODE_ROOT={CODE},LSS_STAGE={stage},LSS_SEED={seed},LSS_CPUS={cpus}'
    arguments = ['-l',f'select=1:ncpus={cpus}:mem={mem}gb','-v',variables]
    if dependency:
        arguments += ['-W',f'depend={dependency}']
    arguments.append(str(CODE/script))
    ledger['attempts'][label] = {'status':'attempted','arguments':arguments,
        'dependency':dependency,'attempted_at':datetime.now(timezone.utc).isoformat()}
    write_json(LEDGER,ledger)
    try:
        job = submit_qsub(arguments,host='zeus',timeout=120)
    except Exception as error:
        ledger['attempts'][label]['status']='error_requires_scheduler_reconciliation'
        ledger['attempts'][label]['error']=repr(error)
        write_json(LEDGER,ledger)
        raise
    ledger['attempts'][label]['status']='accepted'
    ledger['attempts'][label]['job_id']=job
    write_json(LEDGER,ledger)
    try:
        scheduler=scheduler_record(job)
        resources=scheduler.get('Resource_List',{})
        variables=scheduler.get('Variable_List',{})
        select=str(resources.get('select',''))
        if scheduler.get('Job_Name') != ('lowt200_ood_collect' if label=='collect' else 'lowt200_response_ood') or \
                scheduler.get('queue') != 'mendels_q' or \
                (variables.get('LSS_CODE_ROOT')!=str(CODE) if isinstance(variables,dict)
                 else f'LSS_CODE_ROOT={CODE}' not in variables) or \
                (dependency and dependency not in scheduler.get('depend','')) or \
                f'ncpus={cpus}' not in select or f'mem={mem}gb' not in select:
            raise ValueError(f'Scheduler identity/resources mismatch: {job}')
    except Exception as error:
        ledger['attempts'][label]['status']='accepted_scheduler_verification_failed'
        ledger['attempts'][label]['verification_error']=repr(error)
        write_json(LEDGER,ledger)
        raise
    ledger['jobs'][label]={'job_id':job,'stage':stage,'seed':seed,
                           'dependency':dependency,'ncpus':cpus,'mem_gb':mem,
                           'scheduler_record':scheduler,
                           'submitted_at':datetime.now(timezone.utc).isoformat()}
    ledger['status']='submitted'
    write_json(LEDGER,ledger)
    return ledger['jobs'][label]


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('freeze','submit'))
    parser.add_argument('--label')
    args=parser.parse_args()
    if args.action == 'submit' and args.label is None:
        parser.error('submit requires --label')
    print(json.dumps(freeze() if args.action=='freeze' else submit(args.label),indent=2,sort_keys=True))
