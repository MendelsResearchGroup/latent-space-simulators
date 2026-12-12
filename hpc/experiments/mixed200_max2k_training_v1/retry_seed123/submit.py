"""Submit only the reviewed seed-123 max-2K AE retry and its dependent prop."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT / 'hpc/experiments/mixed200_max2k_training_v1/retry_seed123'
STUDY = ROOT / 'notebooks/results/mixed200_max2k_training_v1'
CODE = STUDY / 'code_v2'
OUT = STUDY / 'retry_seed123'
LEDGER = OUT / 'job_ledger.json'
OLD = STUDY / 'code_v1'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    pending.replace(path)


def verify_sources_without_receipt() -> tuple[dict, dict]:
    manifest = json.loads((CODE / 'manifest.json').read_text())
    if set(manifest) != {'run.py', 'protocol.json'}:
        raise ValueError('Unexpected frozen code manifest')
    for name, digest in manifest.items():
        if sha(CODE / name) != digest:
            raise ValueError(f'Frozen code mismatch: {name}')
    if sha(CODE / 'protocol.json') != sha(OLD / 'protocol.json'):
        raise ValueError('Retry protocol is not identical to V1')
    old = (OLD / 'run.py').read_text()
    old_out = "OUT = ROOT / 'notebooks/results/mixed200_max2k_training_v1'"
    new_out = "OUT = ROOT / 'notebooks/results/mixed200_max2k_training_v1/retry_seed123'"
    if old.count(old_out) != 1 or (CODE / 'run.py').read_text() != old.replace(old_out, new_out):
        raise ValueError('Retry runner differs beyond its output root')
    protocol = json.loads((CODE / 'protocol.json').read_text())
    for _, (relative, digest) in protocol['frozen_helpers'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f'Frozen helper mismatch: {relative}')
    return manifest, protocol


def verify() -> tuple[dict, dict]:
    manifest, protocol = verify_sources_without_receipt()
    operational = json.loads((HERE / 'operational_manifest.json').read_text())
    if set(operational) != {'fit.pbs', 'submit.py', 'checks.py', 'retry_plan.json', 'check_receipt.json'}:
        raise ValueError('Unexpected operational manifest')
    for name, digest in operational.items():
        if sha(HERE / name) != digest:
            raise ValueError(f'Frozen operational file changed: {name}')
    receipt = json.loads((HERE / 'check_receipt.json').read_text())
    expected = {'status': 'passed', 'run_sha256': sha(CODE / 'run.py'),
                'protocol_sha256': sha(CODE / 'protocol.json'),
                'fit_pbs_sha256': sha(HERE / 'fit.pbs'),
                'submit_sha256': sha(HERE / 'submit.py'),
                'checks_sha256': sha(HERE / 'checks.py'),
                'retry_plan_sha256': sha(HERE / 'retry_plan.json')}
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError('Focused retry receipt is stale')
    return manifest, protocol


def parent_record(job_id: str) -> dict[str, str]:
    command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes',
               '-o', 'ConnectTimeout=8', 'zeus', f'/opt/pbs/bin/qstat -x -f {job_id}']
    output = subprocess.run(command, check=True, capture_output=True, text=True,
                            timeout=120).stdout
    fields: dict[str, str] = {}
    current = None
    if f'Job Id: {job_id}' not in output:
        raise ValueError(f'PBS did not return exact AE parent {job_id}')
    for line in output.splitlines():
        match = re.match(r'^\s+([A-Za-z_][A-Za-z_0-9.]*)\s+=\s(.*)$', line)
        if match:
            current = match.group(1)
            fields[current] = match.group(2).strip()
        elif current and line.strip():
            fields[current] += line.strip()
    return fields


def submit(stage: str) -> dict:
    if stage not in ('ae', 'prop'):
        raise ValueError('Only exact seed-123 AE and prop retry stages are allowed')
    manifest, protocol = verify()
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {
        'status': 'reviewed_retry', 'jobs': {}, 'attempts': {}, 'final_test_used': False,
        'original_failed_ae_job': '4820707.zeus-master',
        'original_never_ran_prop_job': '4820709.zeus-master',
        'original_failure_cause': 'undetermined',
        'original_code_manifest_sha256': sha(OLD / 'manifest.json'),
        'code_manifest_sha256': sha(CODE / 'manifest.json'),
        'operational_manifest_sha256': sha(HERE / 'operational_manifest.json'),
        'check_receipt_sha256': sha(HERE / 'check_receipt.json'),
        'protocol_sha256': sha(CODE / 'protocol.json')}
    if ledger['code_manifest_sha256'] != sha(CODE / 'manifest.json') or \
            ledger['operational_manifest_sha256'] != sha(HERE / 'operational_manifest.json') or \
            ledger['check_receipt_sha256'] != sha(HERE / 'check_receipt.json'):
        raise ValueError('Retry snapshot changed after ledger creation')
    if stage in ledger['jobs'] or stage in ledger['attempts']:
        raise ValueError(f'{stage} already attempted; reconcile exact PBS identity before retry')
    dependency = None
    if stage == 'prop':
        if 'ae' not in ledger['jobs']:
            raise ValueError('Submit retry AE before retry prop')
        parent = ledger['jobs']['ae']['job_id']
        fields = parent_record(parent)
        if fields.get('Job_Name') != 'mixed200_max2k_retry123' or \
                not fields.get('Job_Owner', '').startswith('alexander.z@') or \
                f'LSS_CODE_ROOT={CODE}' not in fields.get('Variable_List', '') or \
                'LSS_STAGE=ae' not in fields.get('Variable_List', '') or \
                'LSS_SEED=123' not in fields.get('Variable_List', ''):
            raise ValueError('Retry AE parent PBS identity differs from ledger')
        dependency = f'afterok:{parent}'
    rich = ROOT / 'notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1'
    matched = ROOT / 'notebooks/results/mixed200_reduced_matched_rollout/code_v1'
    base = ROOT / 'notebooks/results/mixed200_ae_denoise/code_v1'
    cpus = protocol['resources'][stage]['ncpus']
    variables = ','.join((f'LSS_CODE_ROOT={CODE}', f'LSS_RICH_CODE={rich}',
                          f'LSS_MATCHED_CODE={matched}', f'LSS_BASE_CODE={base}',
                          f'LSS_STAGE={stage}', 'LSS_SEED=123', f'LSS_CPUS={cpus}'))
    arguments = ['-l', f'select=1:ncpus={cpus}:mem=16gb', '-v', variables,
                 str(HERE / 'fit.pbs')]
    if dependency:
        arguments = ['-W', f'depend={dependency}', *arguments]
    ledger['attempts'][stage] = {'status': 'attempted', 'pbs_arguments': arguments,
        'dependency': dependency, 'host': 'zeus', 'timeout_seconds': 120,
        'attempted_at': datetime.now(timezone.utc).isoformat()}
    save(LEDGER, ledger)
    try:
        job_id = submit_qsub(arguments, host='zeus', timeout=120)
    except Exception as error:
        ledger['attempts'][stage]['status'] = 'error_requires_reconciliation'
        ledger['attempts'][stage]['error'] = repr(error)
        save(LEDGER, ledger)
        raise
    ledger['attempts'][stage].update({'status': 'accepted', 'job_id': job_id})
    ledger['jobs'][stage] = {'job_id': job_id, 'dependency': dependency,
        'stage': stage, 'seed': 123, 'ncpus': cpus, 'mem_gb': 16,
        'code_root': str(CODE), 'submitted_at': datetime.now(timezone.utc).isoformat()}
    ledger['status'] = 'submitted' if len(ledger['jobs']) == 2 else 'partially_submitted'
    save(LEDGER, ledger)
    return ledger['jobs'][stage]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('ae', 'prop'))
    print(json.dumps(submit(parser.parse_args().stage), indent=2, sort_keys=True))
