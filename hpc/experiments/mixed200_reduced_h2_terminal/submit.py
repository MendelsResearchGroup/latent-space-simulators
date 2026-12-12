"""Prepare and submit exact frozen h2/k8 terminal recovery."""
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

HERE = ROOT / 'hpc/experiments/mixed200_reduced_h2_terminal'
OUT = ROOT / 'notebooks/results/mixed200_reduced_h2_terminal'
CODE = OUT / 'code_v1'
LEDGER = OUT / 'job_ledger.json'
FILES = ('protocol.json', 'run.py', 'run.pbs', 'submit.py')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + '\n')


def verify_snapshot(folder: Path, expected: str) -> None:
    if sha(folder / 'manifest.json') != expected:
        raise RuntimeError(f'Frozen manifest mismatch: {folder}')
    for name, digest in json.loads((folder / 'manifest.json').read_text()).items():
        if sha(folder / name) != digest:
            raise RuntimeError(f'Frozen source mismatch: {folder / name}')


def inputs(protocol: dict) -> dict:
    for label in ('original_run', 'original_h2_selected', 'original_cache_manifest',
                  'frozen_ae', 'data_manifest', 'split'):
        if sha(ROOT / protocol[label]) != protocol[label + '_sha256']:
            raise RuntimeError(f'Input hash mismatch: {label}')
    original = ROOT / protocol['original_code']
    base = ROOT / protocol['base_frozen_code']
    matched = ROOT / protocol['matched_frozen_code']
    verify_snapshot(original, protocol['original_code_manifest_sha256'])
    verify_snapshot(base, protocol['base_manifest_sha256'])
    verify_snapshot(matched, protocol['matched_code_manifest_sha256'])
    original_protocol = json.loads((original / 'protocol.json').read_text())
    if original_protocol['arms']['h2_k8'] != {'history': 2, 'loss_horizon': 8}:
        raise RuntimeError('Original arm mismatch')
    if (original_protocol['frozen_ae_sha256'] != protocol['frozen_ae_sha256']
            or original_protocol['base_manifest_sha256'] != protocol['base_manifest_sha256']
            or original_protocol['matched_code_manifest_sha256'] != protocol['matched_code_manifest_sha256']):
        raise RuntimeError('Original frozen dependency mismatch')
    receipt = json.loads((ROOT / protocol['original_cache_manifest']).read_text())
    cache = (ROOT / protocol['original_cache_manifest']).parent
    if (receipt['status'] != 'completed'
            or receipt['protocol_sha256'] != sha(original / 'protocol.json')
            or receipt['code_manifest_sha256'] != protocol['original_code_manifest_sha256']):
        raise RuntimeError('Original cache lineage mismatch')
    for name, digest in receipt['files_sha256'].items():
        if sha(cache / f'{name}.pt') != digest:
            raise RuntimeError(f'Original cache mismatch: {name}')
    split = json.loads((ROOT / protocol['split']).read_text())
    if (split['sources'] != protocol['sources']
            or split['train_ids_by_count']['20'] != protocol['train_ids']
            or split['validation_ids'] != list(range(60, 80))
            or split['development_ids'] != list(range(80, 120))
            or split['reserved_final_ids_start'] != 120):
        raise RuntimeError('Split mismatch')
    manifest = json.loads((ROOT / protocol['data_manifest']).read_text())
    if manifest['status'] != 'complete':
        raise RuntimeError('Data manifest incomplete')
    for source in protocol['sources']:
        item = manifest['datasets'][source]
        if sha(Path(item['cache_path'])) != item['cache_sha256']:
            raise RuntimeError(f'Data cache mismatch: {source}')
    return {'original_code_manifest_sha256': protocol['original_code_manifest_sha256'],
            'original_h2_selected_sha256': protocol['original_h2_selected_sha256'],
            'original_cache_manifest_sha256': protocol['original_cache_manifest_sha256'],
            'frozen_ae_sha256': protocol['frozen_ae_sha256'],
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
    dump(CODE / 'manifest.json', {name: sha(CODE / name) for name in FILES})
    ledger = {'status': 'prepared', 'study': protocol['study'],
              'prepared_at': datetime.now(timezone.utc).isoformat(),
              'code_manifest_sha256': sha(CODE / 'manifest.json'),
              'resources': protocol['resources'], **evidence}
    dump(LEDGER, ledger)
    return ledger


def submit() -> dict:
    ledger = json.loads(LEDGER.read_text())
    if ledger['status'] != 'prepared':
        raise RuntimeError('Recovery already submitted')
    verify_snapshot(CODE, ledger['code_manifest_sha256'])
    protocol = json.loads((CODE / 'protocol.json').read_text())
    if any(ledger[key] != value for key, value in inputs(protocol).items()):
        raise RuntimeError('Input changed after freeze')
    base = ROOT / protocol['base_frozen_code']
    matched = ROOT / protocol['matched_frozen_code']
    environment = f'LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}'
    job = submit_qsub(['-v', environment, str(CODE / 'run.pbs')], host='zeus')
    ledger['job_id'] = job
    ledger['status'] = 'submitted'
    ledger['submitted_at'] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    return ledger


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('freeze', 'submit'))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == 'freeze' else submit(), indent=2, sort_keys=True))
