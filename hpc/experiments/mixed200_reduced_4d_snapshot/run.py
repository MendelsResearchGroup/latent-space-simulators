"""Frozen provisional 4D AE: physical AE score and fresh terminal k8 propagator."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as M
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator
from lss.dynamics.experiment import seed_everything

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mixed200_reduced_4d_snapshot'
PROTOCOL = json.loads((CODE / 'protocol.json').read_text())
STARTS = tuple(range(1, 492))
FRAMES = (50, 100, 200)


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = imported('frozen_dimension_followup_runner', ROOT / PROTOCOL['source_frozen_code'] / 'run.py')


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs() -> dict:
    assert M.sha(ROOT / PROTOCOL['snapshot_checkpoint']) == PROTOCOL['snapshot_checkpoint_sha256']
    assert M.sha(ROOT / PROTOCOL['snapshot_receipt']) == PROTOCOL['snapshot_receipt_sha256']
    receipt = json.loads((ROOT / PROTOCOL['snapshot_receipt']).read_text())
    assert receipt['source_job_id'] == PROTOCOL['source_job_id']
    assert receipt['checkpoint_sha256'] == PROTOCOL['snapshot_checkpoint_sha256']
    assert receipt['selected_epoch'] == PROTOCOL['source_selected_ae_epoch']
    assert receipt['selected_validation_loss'] == PROTOCOL['source_selected_validation_loss']
    assert M.sha(ROOT / PROTOCOL['source_frozen_code'] / 'manifest.json') == PROTOCOL['source_frozen_code_manifest_sha256']
    for name, digest in json.loads((ROOT / PROTOCOL['source_frozen_code'] / 'manifest.json').read_text()).items():
        assert M.sha(ROOT / PROTOCOL['source_frozen_code'] / name) == digest
    assert M.sha(ROOT / PROTOCOL['source_frozen_code'] / 'run.py') == PROTOCOL['source_frozen_run_sha256']
    for label in ('count_run', 'prop_run', 'matched_common', 'matched_latent'):
        helpers = PROTOCOL['frozen_helpers']
        assert M.sha(ROOT / helpers[label]) == helpers[label + '_sha256']
    assert M.sha(ROOT / PROTOCOL['data_manifest']) == PROTOCOL['data_manifest_sha256']
    assert M.sha(ROOT / PROTOCOL['split']) == PROTOCOL['split_sha256']
    manifest, split = D.inputs()
    assert split['sources'] == PROTOCOL['sources']
    assert split['train_ids_by_count']['20'] == PROTOCOL['train_ids']
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    assert split['reserved_final_ids_start'] == 120
    return manifest


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    seed_everything(123)
    manifest = verify_inputs()
    folder = OUT / 'frozen_prefix4d_k8'
    folder.mkdir(parents=True, exist_ok=False)
    ae, norm = D.load_ae(ROOT / PROTOCOL['snapshot_checkpoint'], 4)
    assert all(not parameter.requires_grad for parameter in ae.parameters())
    train_sims, val_sims = D.C.load_partitions(manifest,
        {'sources': PROTOCOL['sources'], 'train_ids': PROTOCOL['train_ids']})
    train, val = M.prepare_records(train_sims), M.prepare_records(val_sims)
    D.C.add_latents(ae, norm, train_sims, train, list(range(500)))
    D.C.add_latents(ae, norm, val_sims, val, [0, 1])
    assert len(train) == len(val) == 40
    assert all(record['z'].shape == (500, 4) for record in train)
    assert all(record['z'].shape == (2, 4) for record in val)
    validation = [{'record': record, 'z': record['z'], 'context': record['context'],
                   'source': record['source']} for record in val]
    stats = D.P.statistics(train)
    assert stats['fit_start_range'] == [1, 491] and stats['fit_networks'] == 40
    seed_everything(123)
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=4))
    initial_state_sha256 = state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in STARTS]
    assert len(rows) == 19640
    history, steps, best, best_epoch = [], 0, float('inf'), None
    order_digest = hashlib.sha256()
    loss_arm = {'history': 1, 'loss_horizon': 8}
    M.dump(folder / 'recipe.json', {
        'job_id': os.environ.get('PBS_JOBID'), 'seed': 123, 'latent_dim': 4,
        'source_ae_job_id': PROTOCOL['source_job_id'],
        'snapshot_checkpoint_sha256': PROTOCOL['snapshot_checkpoint_sha256'],
        'snapshot_receipt_sha256': PROTOCOL['snapshot_receipt_sha256'],
        'code_manifest_sha256': M.sha(CODE / 'manifest.json'),
        'protocol_sha256': M.sha(CODE / 'protocol.json'),
        'data_manifest_sha256': PROTOCOL['data_manifest_sha256'],
        'split_sha256': PROTOCOL['split_sha256'],
        'initial_state_sha256': initial_state_sha256,
        'train_ids': PROTOCOL['train_ids'], 'validation_ids': list(range(60, 80)),
        'development_ids': list(range(80, 120)), 'starts_inclusive': [1, 491],
        'batch_graphs': 32, 'passes': 60, 'updates_per_pass': 614,
        'checkpoint_rule': 'terminal59_primary_physicalbest_diagnostic',
        'response_training_or_selection': False, 'final_test_used': False})
    for epoch in range(60):
        random.shuffle(rows)
        for i, t in rows:
            order_digest.update(i.to_bytes(2, 'little'))
            order_digest.update(t.to_bytes(2, 'little'))
        model.train()
        train_sum = 0.0
        for offset in range(0, len(rows), 32):
            part = rows[offset:offset + 32]
            loss = D.P.training_loss(model, loss_arm, stats, train, part)
            assert bool(torch.isfinite(loss))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            train_sum += float(loss.detach()) * len(part)
        assert steps == (epoch + 1) * 614
        score, by_source = D.P.validate(model, 1, stats, validation, ae, norm)
        assert np.isfinite(score) and all(np.isfinite(v) for v in by_source.values())
        history.append({'epoch': epoch, 'optimizer_steps': steps,
            'train_standardized_free_run_mse': train_sum / len(rows),
            'val_autonomous_physical_position_mse_diagnostic_only': score,
            **{f'val_{source}': value for source, value in by_source.items()}})
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
        print('PROP4', epoch, steps, score, flush=True)
        if not np.isfinite(best) or score < best * (1 - 1e-6):
            best, best_epoch = score, epoch
            torch.save({'model_state_dict': copy.deepcopy(model.state_dict()),
                'stats': stats, 'selected_epoch': epoch, 'validation_mse': score,
                'selection_rule': 'physical_validation_diagnostic_only'}, folder / 'best_diagnostic.pt')
    assert steps == 36840 and len(history) == 60
    torch.save({'model_state_dict': copy.deepcopy(model.state_dict()), 'stats': stats,
        'selected_epoch': 59, 'optimizer_steps': steps,
        'selection_rule': 'predeclared_terminal'}, folder / 'terminal.pt')
    M.dump(folder / 'fit_completed.json', {'status': 'completed', 'job_id': os.environ.get('PBS_JOBID'),
        'snapshot_checkpoint_sha256': PROTOCOL['snapshot_checkpoint_sha256'],
        'terminal_checkpoint_sha256': M.sha(folder / 'terminal.pt'),
        'best_diagnostic_checkpoint_sha256': M.sha(folder / 'best_diagnostic.pt'),
        'best_diagnostic_epoch': best_epoch, 'best_diagnostic_validation_mse': best,
        'terminal_epoch': 59, 'passes': 60, 'optimizer_steps': steps,
        'training_order_sha256': order_digest.hexdigest(),
        'initial_state_sha256': initial_state_sha256,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train, val, train_sims, val_sims, validation
    model.eval().requires_grad_(False)
    terminal_folder = folder / 'terminal'
    terminal_folder.mkdir()
    D.evaluate(terminal_folder, ae, norm, model, stats, manifest, 4)
    selected = torch.load(folder / 'best_diagnostic.pt', map_location='cpu', weights_only=False)
    assert selected['selected_epoch'] == best_epoch
    model.load_state_dict(selected['model_state_dict'])
    diagnostic_folder = folder / 'best_diagnostic'
    diagnostic_folder.mkdir()
    D.evaluate(diagnostic_folder, ae, norm, model, stats, manifest, 4)
    for evaluation_folder in (terminal_folder, diagnostic_folder):
        for mode in ('ae_reconstruction', 'latent'):
            table = pd.read_csv(evaluation_folder / mode / 'development/source_horizon_summary.csv')
            assert len(table) == 6 and set(table['horizon']) == {100, 150, 200}
            assert set(table['source']) == set(PROTOCOL['sources'])
            assert table['total'].eq(40).all()
    M.dump(folder / 'completed.json', {'status': 'completed', 'job_id': os.environ.get('PBS_JOBID'),
        'checkpoint_rule': 'terminal59_primary_physicalbest_diagnostic',
        'snapshot_checkpoint_sha256': PROTOCOL['snapshot_checkpoint_sha256'],
        'terminal_checkpoint_sha256': M.sha(folder / 'terminal.pt'),
        'best_diagnostic_checkpoint_sha256': M.sha(folder / 'best_diagnostic.pt'),
        'ae_reconstruction_terminal_summary_sha256': M.sha(terminal_folder / 'ae_reconstruction/development/source_horizon_summary.csv'),
        'latent_terminal_summary_sha256': M.sha(terminal_folder / 'latent/development/source_horizon_summary.csv'),
        'latent_best_diagnostic_summary_sha256': M.sha(diagnostic_folder / 'latent/development/source_horizon_summary.csv'),
        'development_ids': list(range(80, 120)), 'sources': PROTOCOL['sources'],
        'horizons': [100, 150, 200], 'final_test_used': False,
        'total_wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == '__main__':
    main()
