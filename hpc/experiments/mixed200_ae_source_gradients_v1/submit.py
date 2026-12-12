"""Freeze four matched jobs, then submit each after primary review."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT / 'hpc/experiments/mixed200_ae_source_gradients_v1'
OUT = ROOT / 'notebooks/results/mixed200_ae_source_gradients_v1'
CODE = OUT / 'code_v1'
LEDGER = OUT / 'job_ledger.json'
FILES = ('protocol.json', 'run.py', 'run.pbs', 'submit.py', 'checks.py', 'check_receipt.json')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + '\n')


def verify(protocol_path: Path):
    p = json.loads(protocol_path.read_text())
    for label in ('initial_checkpoint', 'frozen_evaluator', 'frozen_evaluator_protocol', 'training_helper'):
        if sha(ROOT / p[label]) != p[label + '_sha256']:
            raise ValueError(f'Frozen input changed: {label}')
    reference = json.loads((ROOT / p['frozen_evaluator_protocol']).read_text())
    for label, info in reference['frozen_inputs'].items():
        if sha(ROOT / info['path']) != info['sha256']:
            raise ValueError(f'Frozen evaluator input changed: {label}')
    return p


def prepare():
    p = verify(HERE / 'protocol.json')
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError('Study already prepared')
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    manifest = {name: sha(CODE / name) for name in FILES}
    dump(CODE / 'manifest.json', manifest)
    ledger = {'status': 'prepared', 'prepared_at': datetime.now(timezone.utc).isoformat(),
              'code_manifest_sha256': sha(CODE / 'manifest.json'), 'resources': p['resources'],
              'jobs': {}, 'submission_attempts': {}}
    dump(LEDGER, ledger)
    return ledger


def submit(arm: str, seed: int):
    p = verify(CODE / 'protocol.json')
    ledger = json.loads(LEDGER.read_text())
    if sha(CODE / 'manifest.json') != ledger['code_manifest_sha256']:
        raise ValueError('Code manifest changed')
    for name, digest in json.loads((CODE / 'manifest.json').read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f'Frozen code changed: {name}')
    label = f'{arm}_{seed}'
    if label in ledger['jobs']:
        raise ValueError(f'Already submitted: {label}')
    if label in ledger['submission_attempts']:
        raise RuntimeError(f'Prior submission attempt for {label}; reconcile its exact saved PBS variables and scheduler state before any retry')
    if arm == 'mean':
        dependency = p['dependency_parent_jobs'][label]
    else:
        parent = f'mean_{seed}'
        if parent not in ledger['jobs']:
            raise ValueError(f'Submit {parent} first')
        dependency = ledger['jobs'][parent]['job_id']
    eval_code = (ROOT / p['frozen_evaluator']).parent
    rich_protocol = json.loads((ROOT / p['frozen_evaluator_protocol']).read_text())
    rich_code = (ROOT / rich_protocol['frozen_inputs']['rich_prepare']['path']).parent
    matched_code = (ROOT / rich_protocol['frozen_inputs']['matched_common']['path']).parent
    base_code = (ROOT / 'notebooks/results/mixed200_ae_denoise/code_v1')
    environment = ','.join((f'LSS_CODE_ROOT={CODE}', f'LSS_EVAL_CODE={eval_code}',
                            f'LSS_RICH_CODE={rich_code}', f'LSS_MATCHED_CODE={matched_code}',
                            f'LSS_BASE_CODE={base_code}', f'LSS_ARM={arm}',
                            f'LSS_ORDER_SEED={seed}'))
    arguments = ['-W', f'depend=afterany:{dependency}', '-v', environment,
                 str(CODE / 'run.pbs')]
    ledger['submission_attempts'][label] = {
        'status': 'attempted', 'arm': arm, 'order_seed': seed, 'dependency': dependency,
        'pbs_arguments': arguments, 'host': 'zeus', 'timeout_seconds': 120,
        'attempted_at': datetime.now(timezone.utc).isoformat()}
    dump(LEDGER, ledger)
    try:
        job = submit_qsub(arguments, host='zeus', timeout=120)
    except Exception as error:
        ledger['submission_attempts'][label]['status'] = 'error_requires_reconciliation'
        ledger['submission_attempts'][label]['error'] = repr(error)
        dump(LEDGER, ledger)
        raise
    ledger['submission_attempts'][label]['status'] = 'accepted'
    ledger['submission_attempts'][label]['job_id'] = job
    ledger['jobs'][label] = {'job_id': job, 'afterany': dependency,
                             'submitted_at': datetime.now(timezone.utc).isoformat()}
    ledger['status'] = 'partially_submitted' if len(ledger['jobs']) < 4 else 'submitted'
    dump(LEDGER, ledger)
    return ledger['jobs'][label]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('prepare', 'submit'))
    parser.add_argument('--arm', choices=('mean', 'pcgrad'))
    parser.add_argument('--seed', type=int, choices=(123, 456))
    args = parser.parse_args()
    if args.operation == 'prepare':
        result = prepare()
    else:
        if args.arm is None or args.seed is None:
            parser.error('submit requires --arm and --seed')
        result = submit(args.arm, args.seed)
    print(json.dumps(result, indent=2, sort_keys=True))
