"""Freeze the operational retry; submit one exact capacity-chain link at a time."""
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

HERE = ROOT / 'hpc/experiments/mixed200_moderate_horizon_v1'
STUDY = ROOT / 'notebooks/results/mixed200_moderate_horizon_v1'
OUT = STUDY / 'retry_v2'
CODE = STUDY / 'code_v2'
LEDGER = OUT / 'job_ledger.json'
FILES = ('protocol.json', 'fit.py', 'fit.pbs', 'submit.py', 'checks.py', 'collect.py', 'check_receipt.json')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + '\n')


def verify_inputs(p: dict):
    for label, hash_key in (('frozen_multistep_fit', 'frozen_multistep_fit_sha256'),
                            ('frozen_multistep_protocol', 'frozen_multistep_protocol_sha256')):
        if sha(ROOT / p[label]) != p[hash_key]:
            raise ValueError(f'Frozen input changed: {label}')
    if sha((ROOT / p['frozen_multistep_fit']).parent / 'manifest.json') != p['frozen_multistep_manifest_sha256'] or \
            sha(ROOT / 'notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1/manifest.json') != p['frozen_rich_manifest_sha256'] or \
            sha(ROOT / 'notebooks/results/mixed200_reduced_rich_prop_60_40_100/cache/receipt.json') != p['prepared_cache_receipt_sha256'] or \
            sha(ROOT / 'notebooks/results/mixed200_reduced_ae_expansion/expanded60_terminal/ae_terminal.pt') != p['frozen_ae_sha256']:
        raise ValueError('Frozen rich-prop/cache/AE input changed')
    for metadata in p['warm_checkpoints'].values():
        path = ROOT / metadata['path']
        selected = json.loads((path.parent / 'selected_frozen.json').read_text())
        if sha(path) != metadata['sha256'] or \
                selected['selected_checkpoint_sha256'] != metadata['sha256'] or \
                selected['selected_epoch'] != metadata['selected_epoch']:
            raise ValueError(f'Warm checkpoint changed: {path}')


def freeze():
    p = json.loads((HERE / 'protocol.json').read_text())
    verify_inputs(p)
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError('Study already frozen')
    CODE.mkdir(parents=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / 'manifest.json', {name: sha(CODE / name) for name in FILES})
    ledger = {'status': 'frozen_before_submission',
              'frozen_at': datetime.now(timezone.utc).isoformat(),
              'code_manifest_sha256': sha(CODE / 'manifest.json'),
              'protocol_sha256': sha(CODE / 'protocol.json'),
              'frozen_multistep_manifest_sha256': p['frozen_multistep_manifest_sha256'],
              'prepared_cache_receipt_sha256': p['prepared_cache_receipt_sha256'],
              'warm_checkpoints': p['warm_checkpoints'], 'resources': p['resources'],
              'code_v1_manifest_sha256': sha(STUDY / 'code_v1/manifest.json'),
              'failed_pretraining_job_ids': p['failed_pretraining_job_ids'],
              'unstarted_broken_H50_job_ids_user_held': p['unstarted_broken_H50_job_ids_user_held'],
              'jobs': {}, 'attempts': {}, 'final_test_job': False}
    dump(LEDGER, ledger)
    return ledger


def submit(label: str):
    ledger = json.loads(LEDGER.read_text())
    if sha(CODE / 'manifest.json') != ledger['code_manifest_sha256']:
        raise ValueError('Frozen code manifest changed')
    for name, digest in json.loads((CODE / 'manifest.json').read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f'Frozen code changed: {name}')
    p = json.loads((CODE / 'protocol.json').read_text())
    verify_inputs(p)
    if label in ledger['jobs'] or label in ledger['attempts']:
        raise ValueError(f'Already submitted or ambiguous attempt: {label}; reconcile exact variables before retry')
    matching = [(chain, item, index) for chain, item in p['parent_chains'].items()
                for index, member in enumerate(item['sequence']) if member == label]
    if len(matching) != 1:
        raise ValueError(f'Unknown chain member: {label}')
    chain, item, index = matching[0]
    parent = None
    if index > 0:
        predecessor = item['sequence'][index - 1]
        if predecessor not in ledger['jobs']:
            raise ValueError(f'Submit predecessor first: {predecessor}')
        parent = ledger['jobs'][predecessor]['job_id']
    h_text, seed_text = label.split('_s')
    horizon, seed = int(h_text[1:]), int(seed_text)
    if horizon not in p['horizons'] or seed not in p['seeds']:
        raise ValueError('Chain member outside horizon/seed matrix')
    rich = ROOT / 'notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1'
    matched = ROOT / 'notebooks/results/mixed200_reduced_matched_rollout/code_v1'
    base = ROOT / 'notebooks/results/mixed200_ae_denoise/code_v1'
    multi = (ROOT / p['frozen_multistep_fit']).parent
    environment = ','.join((f'LSS_CODE_ROOT={CODE}', f'LSS_MULTISTEP_CODE={multi}',
                            f'LSS_RICH_CODE={rich}', f'LSS_MATCHED_CODE={matched}',
                            f'LSS_BASE_CODE={base}', f'LSS_HORIZON={horizon}',
                            f'LSS_SEED={seed}'))
    arguments = (['-W', f'depend=afterany:{parent}'] if parent else []) + \
                ['-v', environment, str(CODE / 'fit.pbs')]
    ledger['attempts'][label] = {'status': 'attempted', 'chain': chain,
        'parent': parent, 'pbs_arguments': arguments, 'host': 'zeus',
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
    ledger['jobs'][label] = {'job_id': job, 'afterany': parent, 'chain': chain,
        'submitted_at': datetime.now(timezone.utc).isoformat()}
    ledger['status'] = 'submitted' if len(ledger['jobs']) == 10 else 'partially_submitted'
    dump(LEDGER, ledger)
    return ledger['jobs'][label]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('freeze', 'submit'))
    parser.add_argument('--label')
    args = parser.parse_args()
    if args.action == 'submit' and args.label is None:
        parser.error('submit requires --label H##_s###')
    print(json.dumps(freeze() if args.action == 'freeze' else submit(args.label),
                     indent=2, sort_keys=True))
