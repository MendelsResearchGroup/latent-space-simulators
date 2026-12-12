"""Freeze and submit only after the p-selector outcome and root review."""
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

HERE = ROOT / 'hpc/experiments/mixed200_reduced_ae_expansion'
OUT = ROOT / 'notebooks/results/mixed200_reduced_ae_expansion'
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
    for name in ('baseline_ae', 'data_manifest', 'split'):
        assert sha(ROOT / p[name]) == p[name + '_sha256']
    for name in ('dimension_run', 'count_run', 'prop_run', 'matched_common', 'matched_latent'):
        helpers = p['frozen_helpers']
        assert sha(ROOT / helpers[name]) == helpers[name + '_sha256']
    frozen_dimension = (ROOT / p['frozen_helpers']['dimension_run']).parent
    verify_snapshot(frozen_dimension, 'ac599210efc495b577d59405ad5b28106707d6d533cea4d3505097b8017dcf4e')
    source_protocol = json.loads((frozen_dimension / 'protocol.json').read_text())
    count_protocol = json.loads(((ROOT / p['frozen_helpers']['count_run']).parent / 'protocol.json').read_text())
    verify_snapshot(ROOT / count_protocol['base_frozen_code'], count_protocol['base_manifest_sha256'])
    verify_snapshot((ROOT / p['frozen_helpers']['matched_common']).parent,
        count_protocol['matched_code_manifest_sha256'])
    assert source_protocol['data_manifest_sha256'] == p['data_manifest_sha256']
    assert source_protocol['split_sha256'] == p['split_sha256']
    split = json.loads((ROOT / p['split']).read_text())
    assert split['sources'] == p['sources']
    assert split['train_ids_by_count']['20'] == p['prop_train_ids']
    assert set(p['prop_train_ids']).issubset(set(range(60)))
    assert set(range(60)).isdisjoint(split['validation_ids'])
    assert set(range(60)).isdisjoint(split['development_ids'])
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    assert split['reserved_final_ids_start'] == 120
    manifest = json.loads((ROOT / p['data_manifest']).read_text())
    for source in p['sources']:
        item = manifest['datasets'][source]
        assert sha(Path(item['cache_path'])) == item['cache_sha256']
    return {'baseline_ae_sha256': p['baseline_ae_sha256'],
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
    assert all(ledger[key] == value for key, value in inputs(p).items())
    matched = (ROOT / p['frozen_helpers']['matched_common']).parent
    count_protocol = json.loads(((ROOT / p['frozen_helpers']['count_run']).parent / 'protocol.json').read_text())
    base = ROOT / count_protocol['base_frozen_code']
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
