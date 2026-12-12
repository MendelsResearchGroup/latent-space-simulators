"""Copy the running 4D AE's current best checkpoint without touching its source."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
SOURCE = ROOT / 'notebooks/results/mixed200_reduced_latent_dimension_followup/baseline_d4'
SOURCE_CODE = ROOT / 'notebooks/results/mixed200_reduced_latent_dimension_followup/code_v1'
OUT = ROOT / 'notebooks/results/mixed200_reduced_4d_snapshot'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    assert not OUT.exists()
    assert SOURCE_CODE.is_dir()
    original_recipe = json.loads((SOURCE / 'recipe.json').read_text())
    assert original_recipe['arm'] == 'baseline_d4'
    assert original_recipe['job_id'] == '4812166.zeus-master'
    assert original_recipe['latent_dim'] == 4
    assert sha(SOURCE_CODE / 'manifest.json') == original_recipe['code_manifest_sha256']
    manifest = json.loads((SOURCE_CODE / 'manifest.json').read_text())
    for name, digest in manifest.items():
        assert sha(SOURCE_CODE / name) == digest
    OUT.mkdir(parents=True, exist_ok=False)
    target = OUT / 'ae.pt'
    for attempt in (1, 2):
        before = sha(SOURCE / 'ae.pt')
        temporary = OUT / f'ae.pt.copy_attempt_{attempt}'
        shutil.copyfile(SOURCE / 'ae.pt', temporary)
        copied = sha(temporary)
        after = sha(SOURCE / 'ae.pt')
        if before == copied == after:
            os.replace(temporary, target)
            break
        temporary.unlink()
    else:
        raise RuntimeError('Live source checkpoint changed during both copy attempts; no snapshot accepted')
    for name in ('recipe.json', 'ae_history.csv'):
        shutil.copyfile(SOURCE / name, OUT / name)
    checkpoint = torch.load(target, map_location='cpu', weights_only=False)
    assert checkpoint['latent_dim'] == 4 and checkpoint['target'] == 'raw'
    assert checkpoint['training_last_frame'] == 499 and checkpoint['seed'] == 123
    for component in checkpoint['source']['dataset_mixture']:
        assert component['split_indices']['train'] == original_recipe['train_ids']
        assert component['split_indices']['val'] == original_recipe['validation_ids']
    receipt = {
        'status': 'snapshotted', 'captured_at': datetime.now(timezone.utc).isoformat(),
        'claim': 'provisional running-job coordinate-best prefix checkpoint, not final 61-pass AE',
        'source_job_id': original_recipe['job_id'],
        'source_checkpoint': str(SOURCE / 'ae.pt'),
        'source_checkpoint_sha256_before_after': before,
        'checkpoint_sha256': sha(target), 'copy_attempts': attempt,
        'selected_epoch': checkpoint['selected_epoch'],
        'selected_validation_loss': checkpoint['selected_validation_loss'],
        'source_recipe_sha256': sha(SOURCE / 'recipe.json'),
        'copied_recipe_sha256': sha(OUT / 'recipe.json'),
        'source_history_sha256_at_copy': sha(SOURCE / 'ae_history.csv'),
        'copied_history_sha256': sha(OUT / 'ae_history.csv'),
        'source_code_manifest_sha256': sha(SOURCE_CODE / 'manifest.json'),
        'source_protocol_sha256': sha(SOURCE_CODE / 'protocol.json'),
        'data_manifest_sha256': original_recipe['data_manifest_sha256'],
        'split_sha256': original_recipe['split_sha256'],
        'train_ids': original_recipe['train_ids'],
        'validation_ids': original_recipe['validation_ids'],
        'development_ids': original_recipe['development_ids'],
        'source_checkpoint_stat_after_copy': {
            'size_bytes': (SOURCE / 'ae.pt').stat().st_size,
            'mtime_ns': (SOURCE / 'ae.pt').stat().st_mtime_ns,
        },
    }
    (OUT / 'snapshot_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
