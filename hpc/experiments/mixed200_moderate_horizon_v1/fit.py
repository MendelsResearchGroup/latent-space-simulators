"""Seed-matched attention-GRU continuation at one declared training horizon."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
OLD_CODE = ROOT / 'notebooks/results/mixed200_multistep_training_v1/code_v1'
sys.path.insert(0, str(OLD_CODE))
spec = importlib.util.spec_from_file_location('frozen_multistep_fit', OLD_CODE / 'fit.py')
if spec is None or spec.loader is None:
    raise ImportError('Frozen multistep fit module unavailable')
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)  # Frozen make_batch, full unroll/loss, epoch0 parity and scorer.

CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mixed200_moderate_horizon_v1/retry_v2'
P = json.loads((CODE / 'protocol.json').read_text())
SOURCES = tuple(P['sources'])
STARTS = (2, 25, 50, 75, 100, 150, 200, 250, 300, 307)


def sha(path: Path) -> str:
    return F.baseline.M.sha(path)


def verify_inputs():
    if Path(F.__file__).resolve() != ROOT / P['frozen_multistep_fit'] or \
            sha(ROOT / P['frozen_multistep_fit']) != P['frozen_multistep_fit_sha256'] or \
            sha(ROOT / P['frozen_multistep_protocol']) != P['frozen_multistep_protocol_sha256'] or \
            sha(OLD_CODE / 'manifest.json') != P['frozen_multistep_manifest_sha256'] or \
            sha(F.OLD_CODE / 'manifest.json') != P['frozen_rich_manifest_sha256'] or \
            sha(F.baseline.OUT / 'cache/receipt.json') != P['prepared_cache_receipt_sha256'] or \
            sha(ROOT / F.baseline.P['frozen_ae']) != P['frozen_ae_sha256']:
        raise ValueError('Frozen multistep, rich-prop, cache, or AE input changed')
    for seed, metadata in P['warm_checkpoints'].items():
        path = ROOT / metadata['path']
        selected = json.loads((path.parent / 'selected_frozen.json').read_text())
        if sha(path) != metadata['sha256'] or \
                selected['selected_checkpoint_sha256'] != metadata['sha256'] or \
                selected['selected_epoch'] != metadata['selected_epoch']:
            raise ValueError(f'Warm checkpoint changed for seed {seed}')


@torch.no_grad()
def state_diagnostic(model, validation, stats, horizon: int):
    model.eval()
    by_source = {}
    for source in SOURCES:
        examples = [(i, t) for i, record in enumerate(validation)
                    if record['source'] == source for t in STARTS]
        sums = np.zeros(2, dtype=np.float64)
        for offset in range(0, len(examples), 16):
            part = examples[offset:offset + 16]
            one, free = F.losses(model, F.make_batch(validation, part, horizon, train=False),
                                 stats, horizon, truncated=False)
            sums += np.array([float(one), float(free)]) * len(part)
        by_source[source] = {'one_step': float(sums[0] / len(examples)),
                             'free_h': float(sums[1] / len(examples)),
                             'total_windows': len(examples)}
    return {'starts': list(STARTS), 'horizon': horizon, 'by_source': by_source,
            'one_step': float(np.mean([by_source[s]['one_step'] for s in SOURCES])),
            'free_h': float(np.mean([by_source[s]['free_h'] for s in SOURCES]))}


def response_check(epoch, steps, model, val, stats, ae, norm, folder, horizon, seed):
    state = state_diagnostic(model, val, stats, horizon)
    response = F.baseline.response_check(epoch, steps, model, val, stats, ae, norm, folder)
    if epoch == 0:
        F.assert_epoch0_parity(folder, seed, response)
    target = folder / 'validation' / f'epoch_{epoch:03d}'
    summary = pd.read_csv(target / 'source_horizon_summary.csv')
    rows = pd.read_csv(target / 'per_network.csv')
    h200 = summary[summary.horizon.eq(200)].set_index('source')
    counts, scores = {}, {}
    for source in SOURCES:
        relevant = rows[(rows.source == source) & (rows.horizon == 200)]
        entry = h200.loc[source]
        counts[source] = {'total': int(entry.total), 'true_valid': int(entry.true_valid),
            'pred_valid': int(relevant.pred_valid.astype(bool).sum()), 'valid': int(entry.valid)}
        scores[source] = float(entry.p_ratio_r2)
        if response['eligible'] and counts[source] != dict.fromkeys(
                ('total', 'true_valid', 'pred_valid', 'valid'), 40):
            raise ValueError(f'Physical eligibility count mismatch: {source}')
    response['h200_by_source'] = scores
    response['h200_counts'] = counts
    response['state_diagnostic'] = state
    return response


def atomic_save(path: Path, object_):
    pending = path.with_suffix(path.suffix + '.pending')
    torch.save(object_, pending)
    pending.replace(path)


def save_recovery(folder, epoch, model, optimizer, scheduler, examples, history,
                  checks, best_epoch, best_score, selected_file, steps):
    F.baseline.M.dump(folder / 'training_history.json', history)
    F.baseline.M.dump(folder / 'validation_history.json', checks)
    recovery = {'completed_epoch': epoch, 'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'python_random_state': random.getstate(),
        'numpy_random_state': np.random.get_state(),
        'torch_random_state': torch.get_rng_state(),
        'examples': examples, 'history': history, 'checks': checks,
        'best_epoch': best_epoch, 'best_score': best_score,
        'selected_file': selected_file,
        'selected_sha256': sha(folder / selected_file),
        'optimizer_steps': steps,
        'training_history_sha256': sha(folder / 'training_history.json'),
        'validation_history_sha256': sha(folder / 'validation_history.json'),
        'protocol_sha256': sha(CODE / 'protocol.json'),
        'code_manifest_sha256': sha(CODE / 'manifest.json')}
    atomic_save(folder / 'recovery_epoch.pt', recovery)


def main(horizon: int, seed: int):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    if horizon not in P['horizons'] or seed not in P['seeds']:
        raise ValueError('Horizon/seed outside protocol')
    verify_inputs()
    train, val, stats, cache = F.baseline.load_prepared()
    examples = F.training_examples(train, horizon)
    if len(examples) != P['training_examples_by_horizon'][str(horizon)] or \
            examples[0][1] != 2 or examples[-1][1] != 499-horizon:
        raise ValueError('Every-valid-start coverage changed')
    ae, norm = F.baseline.D.load_ae(ROOT / F.baseline.P['frozen_ae'], 2)
    ae.eval().requires_grad_(False)
    warm_meta = P['warm_checkpoints'][str(seed)]
    warm = torch.load(ROOT / warm_meta['path'], map_location='cpu', weights_only=False)
    for key in ('z_mean', 'z_std', 'dz_mean', 'dz_std', 'context_mean', 'context_std'):
        if not torch.equal(stats[key], warm['stats'][key]):
            raise ValueError(f'Warm statistic changed: {key}')
    F.seed_everything(seed)
    model = F.RollingHistoryGraphPropagator(attention=True)
    model.load_state_dict(warm['model_state_dict'], strict=True)
    initial_hash = F.baseline.state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=.5, patience=5, threshold=1e-4,
        threshold_mode='abs', min_lr=1e-6)
    folder = OUT / f'H{horizon}_s{seed}'
    if (folder / 'fit_completed.json').exists():
        raise FileExistsError('Fit already completed')
    recovery_path = folder / 'recovery_epoch.pt'
    if recovery_path.exists():
        saved = torch.load(recovery_path, map_location='cpu', weights_only=False)
        if saved['protocol_sha256'] != sha(CODE / 'protocol.json') or \
                saved['code_manifest_sha256'] != sha(CODE / 'manifest.json') or \
                sha(folder / saved['selected_file']) != saved['selected_sha256']:
            raise ValueError('Recovery code/selected checkpoint changed')
        model.load_state_dict(saved['model_state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        random.setstate(saved['python_random_state'])
        np.random.set_state(saved['numpy_random_state'])
        torch.set_rng_state(saved['torch_random_state'])
        examples = saved['examples']
        history, checks = saved['history'], saved['checks']
        best_epoch, best_score, selected_file = saved['best_epoch'], saved['best_score'], saved['selected_file']
        steps, completed_epoch = saved['optimizer_steps'], saved['completed_epoch']
        if sha(folder / 'training_history.json') != saved['training_history_sha256'] or \
                sha(folder / 'validation_history.json') != saved['validation_history_sha256']:
            raise ValueError('Recovery history changed; preserve artifacts for explicit review')
        next_epoch = completed_epoch + 1
        if (folder / 'validation' / f'epoch_{next_epoch:03d}').exists() or \
                (folder / f'selected_epoch_{next_epoch:03d}.pt').exists():
            raise FileExistsError('Partial next-epoch artifact; preserve for explicit recovery')
    else:
        folder.mkdir(parents=True, exist_ok=False)
        F.baseline.M.dump(folder / 'recipe.json', {
            'horizon': horizon, 'seed': seed, 'job_id': os.environ['PBS_JOBID'],
            'protocol_sha256': sha(CODE / 'protocol.json'),
            'code_manifest_sha256': sha(CODE / 'manifest.json'),
            'frozen_multistep_manifest_sha256': P['frozen_multistep_manifest_sha256'],
            'frozen_rich_manifest_sha256': P['frozen_rich_manifest_sha256'],
            'prepared_cache_sha256': cache['files_sha256'],
            'warm_checkpoint_sha256': warm_meta['sha256'],
            'initial_state_sha256': initial_hash,
            'train_ids': [0, 59], 'validation_ids': [60, 99],
            'observed_frames': [0, 1, 2],
            'training_starts': [2, 499-horizon],
            'training_examples': len(examples), 'batch_graphs': 64,
            'response_informed_validation_only': True, 'final_test_used': False})
        checks, history, steps = [], [], 0
        initial = response_check(0, 0, model, val, stats, ae, norm, folder, horizon, seed)
        if not initial['eligible']:
            raise ValueError('Warm checkpoint failed epoch0 physical eligibility')
        best_epoch, best_score = 0, initial['score']
        selected_file = 'selected_epoch_000.pt'
        F.baseline.save_checkpoint(folder / selected_file, model, stats, 0, 0,
            'validation_h200_equal_source_p_ratio_r2_full40_each', best_score)
        scheduler.step(best_score)
        initial['lr_after_scheduler'] = optimizer.param_groups[0]['lr']
        checks.append(initial)
        history.append({'epoch': 0, 'horizon': horizon, 'optimizer_steps': 0,
            'train_objective': None, 'gradient_norm_mean_preclip': None,
            'gradient_norm_max_preclip': None, 'fraction_clipped': None,
            'lr': optimizer.param_groups[0]['lr'], 'epoch_training_order_sha256': None})
        save_recovery(folder, 0, model, optimizer, scheduler, examples, history, checks,
                      best_epoch, best_score, selected_file, 0)
        completed_epoch = 0
    for epoch in range(completed_epoch + 1, 201):
        if epoch - 1 - best_epoch >= 20:
            break
        random.shuffle(examples)
        digest = hashlib.sha256()
        for i, t in examples:
            digest.update(i.to_bytes(2, 'little') + t.to_bytes(2, 'little'))
        model.train()
        total, gradient_norms = 0.0, []
        for start in range(0, len(examples), 64):
            piece = examples[start:start+64]
            first, raw = F.losses(model, F.make_batch(train, piece, horizon, train=True),
                                  stats, horizon, truncated=False)
            if not bool(torch.isfinite(raw)):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, batch {start//64}')
            optimizer.zero_grad(set_to_none=True)
            raw.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            gradient_norms.append(float(grad_norm))
            optimizer.step()
            steps += 1
            total += float(raw.detach()) * len(piece)
            if steps == 1:
                F.baseline.M.dump(folder / 'first_batch_resource.json', {
                    'batch_graphs': len(piece), 'horizon': horizon,
                    'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    'preclip_gradient_norm': float(grad_norm),
                    'frozen_ae_gradients_none': all(p.grad is None for p in ae.parameters())})
        if epoch % 2 == 0:
            response = response_check(epoch, steps, model, val, stats, ae, norm, folder, horizon, seed)
            if response['eligible'] and response['score'] > best_score + 1e-4:
                best_epoch, best_score = epoch, response['score']
                selected_file = f'selected_epoch_{epoch:03d}.pt'
                F.baseline.save_checkpoint(folder / selected_file, model, stats, epoch, steps,
                    'validation_h200_equal_source_p_ratio_r2_full40_each', best_score)
            scheduler.step(response['score'] if response['eligible'] else -1e12)
            response['lr_after_scheduler'] = optimizer.param_groups[0]['lr']
            checks.append(response)
        history.append({'epoch': epoch, 'horizon': horizon, 'optimizer_steps': steps,
            'train_objective': total / len(examples),
            'gradient_norm_mean_preclip': float(np.mean(gradient_norms)),
            'gradient_norm_max_preclip': float(np.max(gradient_norms)),
            'fraction_clipped': float(np.mean(np.array(gradient_norms) > 1.0)),
            'lr': optimizer.param_groups[0]['lr'],
            'epoch_training_order_sha256': digest.hexdigest()})
        save_recovery(folder, epoch, model, optimizer, scheduler, examples, history, checks,
                      best_epoch, best_score, selected_file, steps)
        print('EPOCH', horizon, seed, epoch, steps, best_epoch, best_score, flush=True)
    completed_epoch = history[-1]['epoch']
    termination = 'validation_patience_20' if completed_epoch - best_epoch >= 20 else 'maximum_200_epochs'
    selected_temp = folder / 'best_response.pt.pending'
    shutil.copyfile(folder / selected_file, selected_temp)
    selected_temp.replace(folder / 'best_response.pt')
    selected_validation = next(item for item in checks if item['epoch'] == best_epoch)
    completed = {'status': 'completed', 'job_id': os.environ['PBS_JOBID'],
        'horizon': horizon, 'seed': seed, 'completed_epoch': completed_epoch,
        'termination_reason': termination, 'optimizer_steps': steps,
        'selected_epoch': best_epoch, 'selected_validation_mean_h200_r2': best_score,
        'selected_validation_h200_by_source': selected_validation['h200_by_source'],
        'selected_validation_h200_counts': selected_validation['h200_counts'],
        'selected_validation_per_network_sha256': selected_validation['per_network_sha256'],
        'selected_validation_summary_sha256': selected_validation['summary_sha256'],
        'best_response_sha256': sha(folder / 'best_response.pt'),
        'recovery_sha256': sha(folder / 'recovery_epoch.pt'),
        'history_sha256': sha(folder / 'training_history.json'),
        'validation_history_sha256': sha(folder / 'validation_history.json'),
        'recipe_sha256': sha(folder / 'recipe.json'),
        'protocol_sha256': sha(CODE / 'protocol.json'),
        'code_manifest_sha256': sha(CODE / 'manifest.json'),
        'prepared_cache_sha256': cache['files_sha256'],
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'wall_seconds': time.monotonic()-started,
        'test_response_used': False}
    F.baseline.M.dump(folder / 'fit_completed.json', completed)
    F.baseline.M.dump(folder / 'selected_frozen.json', {
        'status': 'frozen_before_any_new_test', 'horizon': horizon, 'seed': seed,
        'job_id': os.environ['PBS_JOBID'], 'selected_epoch': best_epoch,
        'selection_validation_h200_mean_r2': best_score,
        'selected_checkpoint_sha256': completed['best_response_sha256'],
        'selected_validation_h200_by_source': selected_validation['h200_by_source'],
        'selected_validation_h200_counts': selected_validation['h200_counts'],
        'fit_completed_sha256': sha(folder / 'fit_completed.json'),
        'test_response_used': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('horizon', type=int, choices=P['horizons'])
    parser.add_argument('seed', type=int, choices=P['seeds'])
    args = parser.parse_args()
    main(args.horizon, args.seed)
