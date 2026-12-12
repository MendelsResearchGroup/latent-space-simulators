"""Focused source-parity, original synthetic, and retry-folder checks; no training."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import submit as S


def main() -> dict:
    manifest, protocol = S.verify_sources_without_receipt()
    old = (S.OLD / 'run.py').read_text()
    previous = "OUT = ROOT / 'notebooks/results/mixed200_max2k_training_v1'"
    replacement = "OUT = ROOT / 'notebooks/results/mixed200_max2k_training_v1/retry_seed123'"
    assert old.count(previous) == 1
    assert (S.CODE / 'run.py').read_text() == old.replace(previous, replacement)
    assert S.sha(S.CODE / 'protocol.json') == S.sha(S.OLD / 'protocol.json')
    assert manifest == json.loads((S.CODE / 'manifest.json').read_text())
    assert protocol['seeds'] == [123, 456]  # Shared frozen recipe; launcher pins 123.
    assert not (S.OUT / 's123').exists(), 'New attempt output already contains seed123'
    with tempfile.TemporaryDirectory() as temporary:
        target = Path(temporary) / 'retry_seed123' / 's123' / 'ae'
        target.mkdir(parents=True, exist_ok=True)
        assert target.is_dir()
        assert target.parent.parent.name == 'retry_seed123'
    original_code = str(S.OLD)
    sys.path.insert(0, original_code)
    spec = importlib.util.spec_from_file_location('original_max2k_checks', S.OLD / 'checks.py')
    if spec is None or spec.loader is None:
        raise ImportError(S.OLD / 'checks.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.check_late_nan_gate()
    shape = original.check_h16_adapter()
    receipt = {
        'status': 'passed',
        'checks': ['exact one-literal runner diff', 'identical frozen scientific protocol',
                   'new output folder lifecycle', 'original late-NaN physical eligibility',
                   'original H16 differentiable synthetic'],
        'original_ae123_job': '4820707.zeus-master',
        'original_ae123_exit_status': 265,
        'original_ae123_cause': 'undetermined',
        'original_prop123_job': '4820709.zeus-master',
        'original_prop123_executed': False,
        'original_ae456_job_untouched': '4820710.zeus-master',
        'no_raw_train_validation_or_test_loaded': True,
        'no_training_run': True,
        'original_synthetic_latent_losses': shape,
        'original_run_sha256': S.sha(S.OLD / 'run.py'),
        'original_protocol_sha256': S.sha(S.OLD / 'protocol.json'),
        'run_sha256': S.sha(S.CODE / 'run.py'),
        'protocol_sha256': S.sha(S.CODE / 'protocol.json'),
        'code_manifest_sha256': S.sha(S.CODE / 'manifest.json'),
        'fit_pbs_sha256': S.sha(S.HERE / 'fit.pbs'),
        'submit_sha256': S.sha(S.HERE / 'submit.py'),
        'checks_sha256': S.sha(S.HERE / 'checks.py'),
        'retry_plan_sha256': S.sha(S.HERE / 'retry_plan.json'),
    }
    S.save(S.HERE / 'check_receipt.json', receipt)
    return receipt


if __name__ == '__main__':
    os.environ.setdefault('LSS_PROJECT_ROOT', str(S.ROOT))
    print(json.dumps(main(), indent=2, sort_keys=True))
