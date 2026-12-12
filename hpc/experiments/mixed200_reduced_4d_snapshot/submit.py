"""Freeze one provisional-4D evaluation/propagator job after root review."""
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

HERE = ROOT / 'hpc/experiments/mixed200_reduced_4d_snapshot'
OUT = ROOT / 'notebooks/results/mixed200_reduced_4d_snapshot'
CODE = OUT / 'code_v1'
LEDGER = OUT / 'job_ledger.json'
FILES = ('protocol.json', 'run.py', 'run.pbs', 'submit.py')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def verify_snapshot(folder: Path, expected: str) -> None:
    assert sha(folder / 'manifest.json') == expected
    for name, digest in json.loads((folder / 'manifest.json').read_text()).items():
        assert sha(folder / name) == digest


def inputs(p: dict) -> dict:
    assert sha(ROOT / p['snapshot_checkpoint']) == p['snapshot_checkpoint_sha256']
    assert sha(ROOT / p['snapshot_receipt']) == p['snapshot_receipt_sha256']
    receipt = json.loads((ROOT / p['snapshot_receipt']).read_text())
    assert receipt['checkpoint_sha256'] == p['snapshot_checkpoint_sha256']
    assert receipt['selected_epoch'] == p['source_selected_ae_epoch']
    assert receipt['source_job_id'] == p['source_job_id']
    verify_snapshot(ROOT / p['source_frozen_code'], p['source_frozen_code_manifest_sha256'])
    assert sha(ROOT / p['source_frozen_code'] / 'run.py') == p['source_frozen_run_sha256']
    for label in ('count_run', 'prop_run', 'matched_common', 'matched_latent'):
        helpers = p['frozen_helpers']
        assert sha(ROOT / helpers[label]) == helpers[label + '_sha256']
    for label in ('data_manifest', 'split'):
        assert sha(ROOT / p[label]) == p[label + '_sha256']
    split = json.loads((ROOT / p['split']).read_text())
    assert split['sources'] == p['sources']
    assert split['train_ids_by_count']['20'] == p['train_ids']
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    assert split['reserved_final_ids_start'] == 120
    manifest = json.loads((ROOT / p['data_manifest']).read_text())
    for source in p['sources']:
        item = manifest['datasets'][source]
        assert sha(Path(item['cache_path'])) == item['cache_sha256']
    return {'snapshot_checkpoint_sha256': p['snapshot_checkpoint_sha256'],
            'snapshot_receipt_sha256': p['snapshot_receipt_sha256'],
            'source_frozen_code_manifest_sha256': p['source_frozen_code_manifest_sha256'],
            'data_manifest_sha256': p['data_manifest_sha256'],
            'split_sha256': p['split_sha256']}


def freeze() -> dict:
    assert not CODE.exists() and not LEDGER.exists()
    p = json.loads((HERE / 'protocol.json').read_text())
    evidence = inputs(p)
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / 'manifest.json', {name: sha(CODE / name) for name in FILES})
    ledger = {'status': 'prepared', 'study': p['study'],
              'prepared_at': datetime.now(timezone.utc).isoformat(),
              'code_manifest_sha256': sha(CODE / 'manifest.json'),
              'resources': p['resources'], **evidence}
    dump(LEDGER, ledger)
    return ledger


def submit() -> dict:
    ledger = json.loads(LEDGER.read_text())
    assert ledger['status'] == 'prepared'
    verify_snapshot(CODE, ledger['code_manifest_sha256'])
    p = json.loads((CODE / 'protocol.json').read_text())
    assert all(ledger[k] == value for k, value in inputs(p).items())
    source_code = ROOT / p['source_frozen_code']
    original_protocol = json.loads((source_code / 'protocol.json').read_text())
    matched = (ROOT / p['frozen_helpers']['matched_common']).parent
    count_protocol = json.loads(((ROOT / p['frozen_helpers']['count_run']).parent / 'protocol.json').read_text())
    base = ROOT / count_protocol['base_frozen_code']
    assert original_protocol['frozen_helpers']['matched_common'] == p['frozen_helpers']['matched_common']
    environment = (f'LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},'
                   f'LSS_BASE_CODE={base}')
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
