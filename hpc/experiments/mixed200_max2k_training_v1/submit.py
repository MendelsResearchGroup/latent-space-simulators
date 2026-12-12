"""Freeze reviewed lower-temperature pipeline and submit exact serial chain links."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT / 'hpc/experiments/mixed200_max2k_training_v1'
OUT = ROOT / 'notebooks/results/mixed200_max2k_training_v1'
CODE = OUT / 'code_v1'
LEDGER = OUT / 'job_ledger.json'
FILES = ('protocol.json', 'run.py', 'fit.pbs', 'submit.py', 'checks.py', 'collect.py', 'check_receipt.json')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, item: dict):
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + '\n')


def verify_study(p: dict):
    for label, (relative, digest) in p['frozen_helpers'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f'Frozen helper changed: {label}')
    for source, directory in p['source_directories'].items():
        if sha(Path(directory) / 'manifest.json') != p['source_manifest_sha256'][source] or \
                sha(Path(directory) / 'recipe.json') != p['source_recipe_sha256'][source]:
            raise ValueError(f'New raw source changed: {source}')


def freeze():
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError('Study already frozen')
    p = json.loads((HERE / 'protocol.json').read_text())
    verify_study(p)
    receipt = json.loads((HERE / 'check_receipt.json').read_text())
    if receipt['status'] != 'passed' or receipt['protocol_sha256'] != sha(HERE / 'protocol.json') or \
            receipt['run_sha256'] != sha(HERE / 'run.py') or \
            receipt['checks_sha256'] != sha(HERE / 'checks.py'):
        raise ValueError('Focused check receipt changed; rerun checks before freezing')
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / 'manifest.json', {name: sha(CODE / name) for name in FILES})
    ledger = {'status': 'frozen_before_submission',
              'frozen_at': datetime.now(timezone.utc).isoformat(),
              'code_manifest_sha256': sha(CODE / 'manifest.json'),
              'protocol_sha256': sha(CODE / 'protocol.json'),
              'resources': p['resources'], 'jobs': {}, 'attempts': {},
              'final_test_used': False}
    dump(LEDGER, ledger)
    return ledger


def scheduler_output(query: str) -> str:
    command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
               'zeus', f'/opt/pbs/bin/qstat -x -f {query}']
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    return result.stdout


def parse_records(output: str) -> dict[str, dict[str, str]]:
    """Unfold PBS continuation lines without inserting spaces into wrapped paths."""
    records = {}
    for block in re.split(r'(?=^Job Id: )', output, flags=re.MULTILINE):
        if not block.startswith('Job Id: '):
            continue
        lines = block.splitlines()
        job_id = lines[0].split(': ', 1)[1].strip()
        fields = {}
        current = None
        for line in lines[1:]:
            match = re.match(r'^\s+([A-Za-z_][A-Za-z_0-9.]*)\s+=\s(.*)$', line)
            if match:
                current = match.group(1)
                fields[current] = match.group(2).strip()
            elif current and line.strip():
                fields[current] += line.strip()
        records[job_id] = fields
    return records


def scheduler_record(job_id: str) -> dict[str, str]:
    records = parse_records(scheduler_output(job_id))
    if job_id not in records:
        raise ValueError(f'Scheduler could not confirm parent {job_id}')
    return records[job_id]


def verify_parent(job_id: str, *, name: str, code_root: str,
                  variables: dict[str, str], expected_dependency: str | None = None,
                  code_variable: str = 'LSS_CODE_ROOT'):
    record = scheduler_record(job_id)
    if record.get('Job_Name') != name or not record.get('Job_Owner', '').startswith('alexander.z@'):
        raise ValueError(f'Parent name/owner mismatch: {job_id}')
    variable_list = record.get('Variable_List', '')
    wanted = {code_variable: code_root, **variables}
    if any(f'{key}={value}' not in variable_list.split(',') for key, value in wanted.items()):
        raise ValueError(f'Parent frozen code/stage/seed variables mismatch: {job_id}')
    if expected_dependency and expected_dependency not in record.get('depend', ''):
        raise ValueError(f'Parent declared dependency changed: {job_id}')
    all_records = parse_records(scheduler_output('-u alexander.z'))
    active = []
    for child, fields in all_records.items():
        if child == job_id or fields.get('job_state') in ('F', 'C', 'X'):
            continue
        dependency = fields.get('depend', '')
        if any(f'after{kind}:{job_id}' in dependency for kind in ('any','ok','notok')):
            active.append(child)
    if active:
        raise ValueError(f'Parent already has active forward child: {job_id} -> {active}')
    return record


def frozen():
    ledger = json.loads(LEDGER.read_text())
    if sha(CODE / 'manifest.json') != ledger['code_manifest_sha256']:
        raise ValueError('Frozen code manifest changed')
    for name, digest in json.loads((CODE / 'manifest.json').read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f'Frozen code changed: {name}')
    p = json.loads((CODE / 'protocol.json').read_text())
    verify_study(p)
    return ledger, p


def submit(label: str, phase_a_job: str | None, phase_a_code_root: str | None,
           phase_a_name: str | None):
    ledger, p = frozen()
    if label in ledger['jobs'] or label in ledger['attempts']:
        raise ValueError('Existing or ambiguous attempt; reconcile exact stage/seed/code variables first')
    if label not in ('ae123', 'prop123', 'ae456', 'prop456'):
        raise ValueError('Unknown pipeline link')
    stage = 'ae' if label.startswith('ae') else 'prop'
    seed = int(label[-3:])
    if label == 'ae123':
        if not phase_a_job or not phase_a_code_root or not phase_a_name:
            raise ValueError('AE123 requires the exact Phase-A ID, frozen code root, and job name')
        parent = phase_a_job
        verify_parent(parent, name=phase_a_name, code_root=phase_a_code_root,
                      variables={}, expected_dependency='afterany:4820521.zeus-master',
                      code_variable='LSS_TRANSFER_CODE')
        dependency = f'afterok:{parent}'
    elif label == 'ae456':
        parent = '4820524.zeus-master'
        verify_parent(parent, name='mixed200_moderate_horizon',
            code_root=str(ROOT / 'notebooks/results/mixed200_moderate_horizon_v1/code_v1'),
            variables={'LSS_HORIZON': '1', 'LSS_SEED': '456'})
        dependency = f'afterany:{parent}'
    else:
        precursor = 'ae123' if seed == 123 else 'ae456'
        if precursor not in ledger['jobs']:
            raise ValueError(f'Submit {precursor} first')
        parent = ledger['jobs'][precursor]['job_id']
        verify_parent(parent, name='mixed200_max2k_fit', code_root=str(CODE),
                      variables={'LSS_STAGE':'ae', 'LSS_SEED':str(seed), 'LSS_CPUS':'8'},
                      expected_dependency=ledger['jobs'][precursor]['dependency'])
        dependency = f'afterok:{parent}'
    rich = ROOT / 'notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1'
    matched = ROOT / 'notebooks/results/mixed200_reduced_matched_rollout/code_v1'
    base = ROOT / 'notebooks/results/mixed200_ae_denoise/code_v1'
    cpus = p['resources'][stage]['ncpus']
    environment = ','.join((f'LSS_CODE_ROOT={CODE}', f'LSS_RICH_CODE={rich}',
                            f'LSS_MATCHED_CODE={matched}', f'LSS_BASE_CODE={base}',
                            f'LSS_STAGE={stage}', f'LSS_SEED={seed}', f'LSS_CPUS={cpus}'))
    arguments = ['-W', f'depend={dependency}', '-l', f'select=1:ncpus={cpus}:mem=16gb',
                 '-v', environment, str(CODE / 'fit.pbs')]
    ledger['attempts'][label] = {'status': 'attempted', 'parent': parent,
        'dependency': dependency, 'pbs_arguments': arguments, 'host': 'zeus',
        'timeout_seconds': 120, 'attempted_at': datetime.now(timezone.utc).isoformat()}
    dump(LEDGER, ledger)
    try:
        job = submit_qsub(arguments, host='zeus', timeout=120)
    except Exception as error:
        ledger['attempts'][label]['status'] = 'error_requires_reconciliation'
        ledger['attempts'][label]['error'] = repr(error)
        dump(LEDGER, ledger)
        raise
    ledger['attempts'][label]['status'] = 'accepted'
    ledger['attempts'][label]['job_id'] = job
    ledger['jobs'][label] = {'job_id': job, 'dependency': dependency,
        'stage': stage, 'seed': seed, 'ncpus': cpus, 'mem_gb': 16, 'code_root': str(CODE),
        'submitted_at': datetime.now(timezone.utc).isoformat()}
    ledger['status'] = 'submitted' if len(ledger['jobs']) == 4 else 'partially_submitted'
    dump(LEDGER, ledger)
    return ledger['jobs'][label]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('freeze','submit'))
    parser.add_argument('--label')
    parser.add_argument('--phase-a-job')
    parser.add_argument('--phase-a-code-root')
    parser.add_argument('--phase-a-name')
    args = parser.parse_args()
    if args.action == 'submit' and not args.label:
        parser.error('submit requires --label')
    print(json.dumps(freeze() if args.action == 'freeze' else
        submit(args.label, args.phase_a_job, args.phase_a_code_root,
               args.phase_a_name), indent=2, sort_keys=True))
