"""Recover the terminal checkpoint from the exact original h2/k8 recipe."""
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

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mixed200_reduced_h2_terminal'
PROTOCOL = json.loads((CODE / 'protocol.json').read_text())


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import frozen original: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = imported('frozen_original_h2_run', ROOT / PROTOCOL['original_run'])


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs() -> None:
    for label in ('original_run', 'original_h2_selected', 'original_cache_manifest',
                  'frozen_ae', 'data_manifest', 'split'):
        if M.sha(ROOT / PROTOCOL[label]) != PROTOCOL[label + '_sha256']:
            raise RuntimeError(f'Input hash mismatch: {label}')
    cache = ROOT / 'notebooks/results/mixed200_reduced_prop_focus/cache'
    receipt = json.loads((ROOT / PROTOCOL['original_cache_manifest']).read_text())
    for name, digest in receipt['files_sha256'].items():
        if M.sha(cache / f'{name}.pt') != digest:
            raise RuntimeError(f'Frozen cache hash mismatch: {name}')
    split = json.loads((ROOT / PROTOCOL['split']).read_text())
    if (split['sources'] != PROTOCOL['sources']
            or split['train_ids_by_count']['20'] != PROTOCOL['train_ids']
            or split['validation_ids'] != list(range(60, 80))
            or split['development_ids'] != list(range(80, 120))
            or split['reserved_final_ids_start'] != 120):
        raise RuntimeError('Predeclared split mismatch')


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    verify_inputs()
    M.seed_everything(123)
    arm = P.PROTOCOL['arms']['h2_k8']
    if arm != {'history': 2, 'loss_horizon': 8}:
        raise RuntimeError('Frozen original h2/k8 arm mismatch')
    folder = OUT / 'terminal'
    folder.mkdir(parents=True, exist_ok=False)
    train, val, cache_receipt = P.load_cache()
    ae, norm = M.load_ae()
    stats = P.statistics(train)
    model = P.History2DeltaMLP()
    initial_state_hash = state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in P.TRAIN_STARTS]
    if len(rows) != 19640 or tuple(P.TRAIN_STARTS) != tuple(range(1, 492)):
        raise RuntimeError('Original training-start range mismatch')
    M.dump(folder / 'recipe.json', {
        'job_id': os.environ.get('PBS_JOBID'), 'seed': 123, 'arm': 'h2_k8',
        'history': 2, 'loss_horizon': 8,
        'protocol_sha256': M.sha(CODE / 'protocol.json'),
        'code_manifest_sha256': M.sha(CODE / 'manifest.json'),
        'original_code_manifest_sha256': PROTOCOL['original_code_manifest_sha256'],
        'original_run_sha256': PROTOCOL['original_run_sha256'],
        'original_cache_manifest_sha256': PROTOCOL['original_cache_manifest_sha256'],
        'cache_files_sha256': cache_receipt['files_sha256'],
        'frozen_ae_sha256': PROTOCOL['frozen_ae_sha256'],
        'split_sha256': PROTOCOL['split_sha256'],
        'train_ids': PROTOCOL['train_ids'], 'validation_ids': list(range(60, 80)),
        'development_ids': list(range(80, 120)), 'training_starts': [1, 491],
        'train_passes': 60, 'batch_graphs': 32, 'validation_frames': list(P.VAL_FRAMES),
        'terminal_primary': True, 'response_training_or_selection': False,
        'final_test_used': False})
    history_rows = []
    best, best_epoch, steps = float('inf'), None, 0
    selected_state = None
    order_digest = hashlib.sha256()
    for epoch in range(60):
        random.shuffle(rows)
        for i, t in rows:
            order_digest.update(i.to_bytes(2, 'little'))
            order_digest.update(t.to_bytes(2, 'little'))
        model.train()
        total = 0.0
        for offset in range(0, len(rows), 32):
            part = rows[offset:offset + 32]
            loss = P.training_loss(model, arm, stats, train, part)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f'Non-finite training loss at epoch {epoch}, batch {offset // 32}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
        if steps != (epoch + 1) * 614:
            raise RuntimeError('Optimizer step count mismatch')
        score, sources = P.validate(model, 2, stats, val, ae, norm)
        if not np.isfinite(score) or not all(np.isfinite(x) for x in sources.values()):
            raise RuntimeError(f'Non-finite validation at epoch {epoch}')
        history_rows.append({'epoch': epoch, 'optimizer_steps': steps,
            'train_standardized_free_run_mse': total / len(rows),
            'val_autonomous_physical_position_mse': score,
            **{f'val_{name}': value for name, value in sources.items()}})
        pd.DataFrame(history_rows).to_csv(folder / 'history.csv', index=False)
        print('H2_TERMINAL', epoch, steps, score, flush=True)
        if not np.isfinite(best) or score < best * (1 - 1e-6):
            best, best_epoch = score, epoch
            selected_state = copy.deepcopy(model.state_dict())
    terminal_state = copy.deepcopy(model.state_dict())
    torch.save({'model_state_dict': terminal_state, 'stats': stats,
                'selected_epoch': 59, 'optimizer_steps': steps,
                'selection_rule': 'predeclared_terminal'}, folder / 'terminal_model.pt')
    original = torch.load(ROOT / PROTOCOL['original_h2_selected'], map_location='cpu', weights_only=False)
    if best_epoch != original['selected_epoch'] or abs(best - original['validation_mse']) > 1e-10:
        raise RuntimeError('Original coordinate-selected epoch/score was not reproduced')
    if selected_state is None or set(selected_state) != set(original['model_state_dict']):
        raise RuntimeError('Original coordinate-selected state keys differ')
    differing = [key for key in selected_state if not torch.equal(selected_state[key], original['model_state_dict'][key])]
    if differing:
        raise RuntimeError(f'Original coordinate-selected tensors differ: {differing}')
    if set(stats) != set(original['stats']):
        raise RuntimeError('Original train-only normalization keys differ')
    for key, value in stats.items():
        old = original['stats'][key]
        same = torch.equal(value, old) if isinstance(value, torch.Tensor) else value == old
        if not same:
            raise RuntimeError(f'Original train-only normalization differs: {key}')
    original_history = pd.read_csv(ROOT / 'notebooks/results/mixed200_reduced_prop_focus/h2_k8/history.csv')
    reproduced_history = pd.DataFrame(history_rows)
    history_diagnostic = {}
    for column in reproduced_history:
        current = reproduced_history[column].to_numpy(dtype=float)
        historical = original_history[column].to_numpy(dtype=float)
        history_diagnostic[column] = {
            'max_abs_difference': float(np.max(np.abs(current - historical))),
            'allclose_atol_1e_10': bool(np.allclose(current, historical, rtol=0, atol=1e-10)),
        }
    M.dump(folder / 'history_reproduction_diagnostic.json', history_diagnostic)
    M.dump(folder / 'fit_completed.json', {
        'status': 'completed', 'job_id': os.environ.get('PBS_JOBID'),
        'terminal_epoch': 59, 'terminal_passes': 60, 'optimizer_steps': steps,
        'terminal_checkpoint_sha256': M.sha(folder / 'terminal_model.pt'),
        'terminal_state_sha256': state_hash(terminal_state),
        'initial_state_sha256': initial_state_hash,
        'training_order_sha256': order_digest.hexdigest(),
        'original_selected_epoch': best_epoch, 'original_selected_validation_mse': best,
        'original_selected_state_sha256': state_hash(selected_state),
        'original_selected_checkpoint_sha256': PROTOCOL['original_h2_selected_sha256'],
        'selected_tensors_bit_exact': True, 'selected_score_atol': 1e-10,
        'history_diagnostic_sha256': M.sha(folder / 'history_reproduction_diagnostic.json'),
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train, val, optimizer, selected_state, original
    model.eval().requires_grad_(False)
    P.evaluate(folder, model, 2, stats, ae, norm)
    summary = folder / 'latent/development/source_horizon_summary.csv'
    table = pd.read_csv(summary)
    if (len(table) != 12 or set(table['horizon']) != {10, 20, 50, 100, 150, 200}
            or set(table['source']) != set(PROTOCOL['sources'])
            or not table['total'].eq(40).all()):
        raise RuntimeError('Incomplete terminal source/horizon evaluation')
    M.dump(folder / 'completed.json', {
        'status': 'completed', 'job_id': os.environ.get('PBS_JOBID'),
        'terminal_checkpoint_sha256': M.sha(folder / 'terminal_model.pt'),
        'source_horizon_summary_sha256': M.sha(summary),
        'development_ids': list(range(80, 120)), 'primary_horizons': [50, 100, 150, 200],
        'all_saved_horizons': [10, 20, 50, 100, 150, 200],
        'frozen_ae_reconstruction_reused': True, 'final_test_used': False,
        'total_wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == '__main__':
    main()
