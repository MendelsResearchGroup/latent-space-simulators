"""Verify frozen inputs, freeze this exact runner, then submit two independent arms."""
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

HERE = ROOT/'hpc/experiments/mixed200_reduced_latent_dimension_followup'
OUT = ROOT/'notebooks/results/mixed200_reduced_latent_dimension_followup'
CODE = OUT/'code_v1'
FILES = ('protocol.json', 'run.py', 'run.pbs', 'submit.py')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, item: dict) -> None:
    path.write_text(json.dumps(item, indent=2, sort_keys=True)+'\n')


def verify_tree(folder: Path, expected_manifest_sha: str) -> None:
    assert sha(folder/'manifest.json') == expected_manifest_sha
    for relative, digest in json.loads((folder/'manifest.json').read_text()).items():
        assert sha(folder/relative) == digest, relative


def inputs(protocol: dict) -> dict:
    manifest_path, split_path = ROOT/protocol['data_manifest'], ROOT/protocol['split']
    assert sha(manifest_path) == protocol['data_manifest_sha256']
    assert sha(split_path) == protocol['split_sha256']
    assert sha(ROOT/protocol['matched_d2_baseline']) == protocol['matched_d2_baseline_sha256']
    assert sha(ROOT/protocol['arms']['lr3e5_d2']['ae_checkpoint']) == protocol['arms']['lr3e5_d2']['ae_sha256']
    for label in ('count_run','prop_run','matched_common','matched_latent'):
        helpers = protocol['frozen_helpers']
        assert sha(ROOT/helpers[label]) == helpers[label+'_sha256']
    count_protocol = json.loads(((ROOT/protocol['frozen_helpers']['count_run']).parent/'protocol.json').read_text())
    base = ROOT/count_protocol['base_frozen_code']
    matched = (ROOT/protocol['frozen_helpers']['matched_common']).parent
    verify_tree(base, count_protocol['base_manifest_sha256'])
    verify_tree(matched, count_protocol['matched_code_manifest_sha256'])
    manifest, split = json.loads(manifest_path.read_text()), json.loads(split_path.read_text())
    assert manifest['status'] == 'complete' and split['sources'] == protocol['sources']
    assert split['train_ids_by_count']['20'] == protocol['train_ids']
    assert split['validation_ids'] == list(range(60,80))
    assert split['development_ids'] == list(range(80,120))
    assert split['reserved_final_ids_start'] == 120
    for name in protocol['sources']:
        record = manifest['datasets'][name]
        assert sha(Path(record['cache_path'])) == record['cache_sha256']
    return {'data_manifest_sha256':sha(manifest_path), 'split_sha256':sha(split_path),
            'reused_ae_sha256':sha(ROOT/protocol['arms']['lr3e5_d2']['ae_checkpoint']),
            'base_code_manifest_sha256':sha(base/'manifest.json'),
            'matched_code_manifest_sha256':sha(matched/'manifest.json')}


def verify_snapshot(expected: str) -> None:
    assert sha(CODE/'manifest.json') == expected
    for name, digest in json.loads((CODE/'manifest.json').read_text()).items():
        assert sha(CODE/name) == digest


def freeze() -> dict:
    assert not CODE.exists() and not (OUT/'job_ledger.json').exists()
    protocol = json.loads((HERE/'protocol.json').read_text())
    evidence = inputs(protocol)
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE/name, CODE/name)
    write(CODE/'manifest.json', {name:sha(CODE/name) for name in FILES})
    ledger = {'status':'prepared', 'study':protocol['study'],
              'prepared_at':datetime.now(timezone.utc).isoformat(),
              'code_manifest_sha256':sha(CODE/'manifest.json'),
              'arms':list(protocol['arms']), 'jobs':{},
              'resources':protocol['resources'], **evidence}
    write(OUT/'job_ledger.json', ledger)
    return ledger


def submit() -> dict:
    path = OUT/'job_ledger.json'
    ledger = json.loads(path.read_text())
    assert ledger['status'] in ('prepared','partially_submitted')
    verify_snapshot(ledger['code_manifest_sha256'])
    protocol = json.loads((CODE/'protocol.json').read_text())
    assert all(ledger[k] == value for k,value in inputs(protocol).items())
    helpers = protocol['frozen_helpers']
    matched = (ROOT/helpers['matched_common']).parent
    count_protocol = json.loads(((ROOT/helpers['count_run']).parent/'protocol.json').read_text())
    base = ROOT/count_protocol['base_frozen_code']
    for arm in ledger['arms']:
        if arm in ledger['jobs']:
            continue
        env = (f'LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},'
               f'LSS_BASE_CODE={base},LSS_ARM={arm}')
        job = submit_qsub(['-v',env,str(CODE/'run.pbs')], host='zeus')
        ledger['jobs'][arm] = job
        ledger['status'] = 'partially_submitted'
        ledger['last_submission_at'] = datetime.now(timezone.utc).isoformat()
        write(path, ledger)
    ledger['status'] = 'submitted'
    write(path, ledger)
    return ledger


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('freeze','submit'))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation == 'freeze' else submit(), indent=2, sort_keys=True))
