"""Freeze the initial-context pair, then submit only after protocol review."""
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

HERE = ROOT / 'hpc/experiments/mixed200_reduced_initial_context'
OUT = ROOT / 'notebooks/results/mixed200_reduced_initial_context'
CODE = OUT / 'code_v1'
LEDGER = OUT / 'job_ledger.json'
FILES = ('protocol.json', 'run.py', 'checks.py', 'run.pbs', 'submit.py')


def sha(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, item: dict):
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + '\n')


def snapshot(folder: Path, expected: str):
    assert sha(folder / 'manifest.json') == expected
    for name, digest in json.loads((folder / 'manifest.json').read_text()).items():
        assert sha(folder / name) == digest


def inputs(p: dict):
    for label in ('frozen_ae', 'data_manifest', 'split'):
        assert sha(ROOT / p[label]) == p[label + '_sha256'], label
    helper = p['frozen_helpers']
    for label in ('dimension_run', 'count_run', 'prop_run', 'matched_common', 'matched_latent'):
        assert sha(ROOT / helper[label]) == helper[label + '_sha256'], label
    for label in ('dimension', 'count', 'prop'):
        snapshot((ROOT / helper[label + '_run']).parent, helper[label + '_manifest_sha256'])
    snapshot((ROOT / helper['matched_common']).parent, helper['matched_manifest_sha256'])
    snapshot(ROOT / helper['base_code'], helper['base_manifest_sha256'])
    assert sha(ROOT / helper['base_code'] / 'src/lss/dynamics/propagator.py') == helper['base_propagator_sha256']
    cache = ROOT / p['latent_cache']
    assert sha(cache / 'receipt.json') == p['latent_cache_receipt_sha256']
    receipt = json.loads((cache / 'receipt.json').read_text())
    assert receipt['status'] == 'completed' and receipt['ae_sha256'] == p['frozen_ae_sha256']
    assert receipt['train_ids'] == list(range(60)) and receipt['validation_ids'] == list(range(60, 80))
    assert receipt['train_records'] == 120 and receipt['validation_records'] == 40
    assert receipt['frames_per_train_network'] == 500 and receipt['validation_frames_encoded'] == [0, 1]
    assert receipt['files_sha256'] == {'training': p['latent_cache_train_sha256'],
                                       'validation': p['latent_cache_validation_sha256']}
    assert sha(cache / 'training.pt') == p['latent_cache_train_sha256']
    assert sha(cache / 'validation.pt') == p['latent_cache_validation_sha256']
    assert sha(ROOT / p['ae_reconstruction'] / 'source_horizon_summary.csv') == p['ae_reconstruction_summary_sha256']
    split = json.loads((ROOT / p['split']).read_text())
    assert split['sources'] == p['sources']
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    assert split['reserved_final_ids_start'] == 120
    manifest = json.loads((ROOT / p['data_manifest']).read_text())
    assert manifest['status'] == 'complete'
    for source in p['sources']:
        item = manifest['datasets'][source]
        assert sha(Path(item['cache_path'])) == item['cache_sha256']
    return {'frozen_ae_sha256': p['frozen_ae_sha256'],
            'latent_cache_receipt_sha256': p['latent_cache_receipt_sha256'],
            'latent_cache_train_sha256': p['latent_cache_train_sha256'],
            'latent_cache_validation_sha256': p['latent_cache_validation_sha256'],
            'data_manifest_sha256': p['data_manifest_sha256'],
            'split_sha256': p['split_sha256']}


def freeze():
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
              'resources': p['resources'], 'jobs': {}, **evidence}
    dump(LEDGER, ledger)
    return ledger


def submit():
    ledger = json.loads(LEDGER.read_text())
    assert ledger['status'] in ('prepared', 'partially_submitted')
    snapshot(CODE, ledger['code_manifest_sha256'])
    p = json.loads((CODE / 'protocol.json').read_text())
    assert all(ledger[key] == value for key, value in inputs(p).items())
    helper = p['frozen_helpers']
    matched = (ROOT / helper['matched_common']).parent
    base = ROOT / helper['base_code']
    env = f'LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}'
    for arm in ('initial_z0', 'zero_pad'):
        if arm in ledger['jobs']:
            continue
        job = submit_qsub(['-v', env + f',LSS_ARM={arm}', str(CODE / 'run.pbs')], host='zeus')
        ledger['jobs'][arm] = job
        ledger['status'] = 'partially_submitted'
        dump(LEDGER, ledger)
    ledger['status'] = 'submitted'
    ledger['submitted_at'] = datetime.now(timezone.utc).isoformat()
    dump(LEDGER, ledger)
    return ledger


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('freeze', 'submit'))
    options = parser.parse_args()
    print(json.dumps(freeze() if options.operation == 'freeze' else submit(), indent=2, sort_keys=True))
