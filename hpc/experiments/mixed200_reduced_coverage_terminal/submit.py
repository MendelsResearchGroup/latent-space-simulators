"""Verify and freeze both coverage arms; submission is a separate reviewed action."""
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

HERE = ROOT / 'hpc/experiments/mixed200_reduced_coverage_terminal'
OUT = ROOT / 'notebooks/results/mixed200_reduced_coverage_terminal'
CODE = OUT / 'code_v1'
LEDGER = OUT / 'job_ledger.json'
FILES = ('protocol.json', 'run.py', 'run.pbs', 'submit.py')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def snapshot(folder: Path, expected: str):
    assert sha(folder / 'manifest.json') == expected
    for name, digest in json.loads((folder / 'manifest.json').read_text()).items():
        assert sha(folder / name) == digest


def inputs(protocol: dict) -> dict:
    for key in ('baseline_ae', 'expanded_ae', 'historical_baseline_selected',
                'baseline_training_cache', 'data_manifest', 'split'):
        assert sha(ROOT / protocol[key]) == protocol[key + '_sha256'], key
    assert sha(ROOT / protocol['baseline_cache_manifest']) == protocol['baseline_cache_manifest_sha256']
    assert sha(ROOT / protocol['baseline_training_cache_manifest']) == protocol['baseline_training_cache_manifest_sha256']
    receipt = json.loads((ROOT / protocol['baseline_training_cache_manifest']).read_text())
    assert receipt['status'] == 'completed'
    assert receipt['training_sha256'] == protocol['baseline_training_cache_sha256']
    old = json.loads((ROOT / protocol['baseline_cache_manifest']).read_text())
    assert old['status'] == 'completed'
    assert old['frozen_ae_sha256'] == protocol['baseline_ae_sha256']
    for part in ('validation', 'development'):
        assert sha((ROOT / protocol['baseline_cache_manifest']).parent / f'{part}.pt') == old['files_sha256'][part]
    helper = protocol['frozen_helpers']
    for key in ('dimension_run', 'count_run', 'prop_run', 'prop_prepare', 'matched_common', 'matched_latent'):
        assert sha(ROOT / helper[key]) == helper[key + '_sha256'], key
    for key in ('dimension_run', 'count_run', 'prop_run'):
        code = (ROOT / helper[key]).parent
        snapshot(code, helper[key.split('_')[0] + '_manifest_sha256'])
    snapshot((ROOT / helper['matched_common']).parent, helper['matched_manifest_sha256'])
    split = json.loads((ROOT / protocol['split']).read_text())
    assert split['sources'] == protocol['sources']
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    assert split['reserved_final_ids_start'] == 120
    manifest = json.loads((ROOT / protocol['data_manifest']).read_text())
    assert manifest['status'] == 'complete'
    for source in protocol['sources']:
        item = manifest['datasets'][source]
        assert sha(Path(item['cache_path'])) == item['cache_sha256']
    for arm in ('baseline', 'expanded'):
        source = ROOT / protocol['ae_reconstruction_sources'][arm]
        for name in ('source_horizon_summary.csv', 'per_network_prefix.csv', 'per_network_frame.csv'):
            assert (source / name).is_file()
        assert sha(source / 'source_horizon_summary.csv') == protocol['ae_reconstruction_summary_sha256'][arm]
    return {'baseline_ae_sha256': protocol['baseline_ae_sha256'],
            'expanded_ae_sha256': protocol['expanded_ae_sha256'],
            'data_manifest_sha256': protocol['data_manifest_sha256'],
            'split_sha256': protocol['split_sha256'],
            'historical_baseline_selected_sha256': protocol['historical_baseline_selected_sha256'],
            'baseline_training_cache_sha256': protocol['baseline_training_cache_sha256'],
            'baseline_cache_manifest_sha256': protocol['baseline_cache_manifest_sha256']}


def freeze():
    assert not CODE.exists() and not LEDGER.exists()
    protocol = json.loads((HERE / 'protocol.json').read_text())
    evidence = inputs(protocol)
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / 'manifest.json', {name: sha(CODE / name) for name in FILES})
    ledger = {'status': 'prepared', 'study': protocol['study'],
              'prepared_at': datetime.now(timezone.utc).isoformat(),
              'code_manifest_sha256': sha(CODE / 'manifest.json'),
              'resources': protocol['resources'], 'jobs': {}, **evidence}
    dump(LEDGER, ledger)
    return ledger


def submit():
    ledger = json.loads(LEDGER.read_text())
    assert ledger['status'] in ('prepared', 'partially_submitted')
    snapshot(CODE, ledger['code_manifest_sha256'])
    protocol = json.loads((CODE / 'protocol.json').read_text())
    assert all(ledger[key] == value for key, value in inputs(protocol).items())
    helper = protocol['frozen_helpers']
    matched = (ROOT / helper['matched_common']).parent
    count_protocol = json.loads(((ROOT / helper['count_run']).parent / 'protocol.json').read_text())
    base = ROOT / count_protocol['base_frozen_code']
    common_env = f'LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}'
    for arm in ('baseline', 'expanded'):
        if arm in ledger['jobs']:
            continue
        job = submit_qsub(['-v', common_env + f',LSS_ARM={arm}', str(CODE / 'run.pbs')], host='zeus')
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
