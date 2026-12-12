"""Freeze reviewable source and submit the two predeclared matched arms."""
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

HERE = ROOT / 'hpc/experiments/mixed200_reference_edge_context'
OUT = ROOT / 'notebooks/results/mixed200_reference_edge_context'
CODE = OUT / 'code_v1'
LEDGER = OUT / 'job_ledger.json'
FILES = ('protocol.json', 'run.py', 'run.pbs', 'submit.py')
MODULE = ROOT / 'src/lss/dynamics/reference_edge_context.py'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def verify_snapshot(folder: Path, expected: str) -> None:
    if sha(folder / 'manifest.json') != expected:
        raise RuntimeError(f'Snapshot manifest hash mismatch: {folder}')
    for name, digest in json.loads((folder / 'manifest.json').read_text()).items():
        if sha(folder / name) != digest:
            raise RuntimeError(f'Snapshot source hash mismatch: {folder / name}')


def inputs(protocol: dict) -> dict:
    for name in ('baseline_ae', 'data_manifest', 'split'):
        if sha(ROOT / protocol[name]) != protocol[name + '_sha256']:
            raise RuntimeError(f'Input hash mismatch: {name}')
    for name in ('dimension_run', 'count_run', 'prop_run', 'matched_common', 'matched_latent'):
        helpers = protocol['frozen_helpers']
        if sha(ROOT / helpers[name]) != helpers[name + '_sha256']:
            raise RuntimeError(f'Frozen helper hash mismatch: {name}')
    dimension = (ROOT / protocol['frozen_helpers']['dimension_run']).parent
    verify_snapshot(dimension, 'ac599210efc495b577d59405ad5b28106707d6d533cea4d3505097b8017dcf4e')
    source_protocol = json.loads((dimension / 'protocol.json').read_text())
    count_protocol = json.loads(((ROOT / protocol['frozen_helpers']['count_run']).parent / 'protocol.json').read_text())
    verify_snapshot(ROOT / count_protocol['base_frozen_code'], count_protocol['base_manifest_sha256'])
    verify_snapshot((ROOT / protocol['frozen_helpers']['matched_common']).parent,
                    count_protocol['matched_code_manifest_sha256'])
    if (source_protocol['data_manifest_sha256'] != protocol['data_manifest_sha256']
            or source_protocol['split_sha256'] != protocol['split_sha256']):
        raise RuntimeError('Frozen dimension input lineage mismatch')
    split = json.loads((ROOT / protocol['split']).read_text())
    if (split['sources'] != protocol['sources']
            or split['train_ids_by_count']['20'] != protocol['train_ids']
            or split['validation_ids'] != list(range(60, 80))
            or split['development_ids'] != list(range(80, 120))
            or split['reserved_final_ids_start'] != 120):
        raise RuntimeError('Split mismatch')
    manifest = json.loads((ROOT / protocol['data_manifest']).read_text())
    for source in protocol['sources']:
        item = manifest['datasets'][source]
        if sha(Path(item['cache_path'])) != item['cache_sha256']:
            raise RuntimeError(f'Cache hash mismatch: {source}')
    return {'baseline_ae_sha256': protocol['baseline_ae_sha256'],
            'data_manifest_sha256': protocol['data_manifest_sha256'],
            'split_sha256': protocol['split_sha256']}


def freeze() -> dict:
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError('Frozen code or ledger already exists')
    protocol = json.loads((HERE / 'protocol.json').read_text())
    evidence = inputs(protocol)
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    shutil.copy2(MODULE, CODE / 'reference_edge_context.py')
    names = (*FILES, 'reference_edge_context.py')
    dump(CODE / 'manifest.json', {name: sha(CODE / name) for name in names})
    ledger = {'status': 'prepared', 'study': protocol['study'],
              'prepared_at': datetime.now(timezone.utc).isoformat(),
              'code_manifest_sha256': sha(CODE / 'manifest.json'),
              'resources': protocol['resources'], **evidence, 'jobs': {}}
    dump(LEDGER, ledger)
    return ledger


def submit() -> dict:
    ledger = json.loads(LEDGER.read_text())
    if ledger['status'] not in ('prepared', 'partly_submitted'):
        raise RuntimeError('Study is already submitted')
    verify_snapshot(CODE, ledger['code_manifest_sha256'])
    protocol = json.loads((CODE / 'protocol.json').read_text())
    if any(ledger[key] != value for key, value in inputs(protocol).items()):
        raise RuntimeError('Input changed after freeze')
    count_protocol = json.loads(((ROOT / protocol['frozen_helpers']['count_run']).parent / 'protocol.json').read_text())
    base = ROOT / count_protocol['base_frozen_code']
    matched = (ROOT / protocol['frozen_helpers']['matched_common']).parent
    for arm in protocol['arms']:
        if arm in ledger['jobs']:
            continue
        environment = (f'LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},'
                       f'LSS_BASE_CODE={base},LSS_ARM={arm}')
        job = submit_qsub(['-v', environment, str(CODE / 'run.pbs')], host='zeus')
        ledger['jobs'][arm] = job
        ledger['status'] = 'partly_submitted'
        dump(LEDGER, ledger)
    ledger['status'] = 'submitted'
    ledger['submitted_at'] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    return ledger


def compare() -> dict:
    """Check matching initialization and order after both terminal jobs finish."""
    protocol = json.loads((CODE / 'protocol.json').read_text())
    receipts = {}
    for arm in protocol['arms']:
        folder = OUT / arm
        if not (folder / 'completed.json').exists():
            raise RuntimeError(f'Incomplete arm: {arm}')
        receipts[arm] = {
            'ae': json.loads((folder / 'ae_fit_completed.json').read_text()),
            'prop': json.loads((folder / 'prop_fit_completed.json').read_text()),
        }
    left, right = (receipts[arm] for arm in protocol['arms'])
    matches = {}
    for stage in ('ae', 'prop'):
        for key in ('initial_parameter_sha256', 'training_order_sha256', 'optimizer_steps'):
            label = f'{stage}_{key}'
            matches[label] = left[stage][key] == right[stage][key]
    if not all(matches.values()):
        raise RuntimeError(f'Matched pair failed initialization/order check: {matches}')
    result = {'status': 'matched', 'arms': protocol['arms'], 'checks': matches,
              'ae_initial_parameter_sha256': left['ae']['initial_parameter_sha256'],
              'ae_training_order_sha256': left['ae']['training_order_sha256'],
              'prop_initial_parameter_sha256': left['prop']['initial_parameter_sha256'],
              'prop_training_order_sha256': left['prop']['training_order_sha256']}
    dump(OUT / 'pair_comparison_receipt.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('freeze', 'submit', 'compare'))
    args = parser.parse_args()
    action = {'freeze': freeze, 'submit': submit, 'compare': compare}[args.operation]
    print(json.dumps(action(), indent=2, sort_keys=True))
