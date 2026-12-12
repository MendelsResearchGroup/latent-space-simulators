"""Matched reference-edge K-aware/K-masked warm-start AE and terminal propagator."""
from __future__ import annotations

import argparse
import copy
import gc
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
PROTOCOL = json.loads((CODE / 'protocol.json').read_text())
OUT = ROOT / 'notebooks/results/mixed200_reference_edge_context'
SOURCES = PROTOCOL['sources']
TRAIN_IDS = PROTOCOL['train_ids']
STARTS = tuple(range(1, 492))
RSS_LIMIT_KIB = 14 * 1024 * 1024


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import frozen file: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = imported('frozen_dimension_runner', ROOT / PROTOCOL['frozen_helpers']['dimension_run'])
C, P = D.C, D.P
R = imported('lss.dynamics.reference_edge_context_snapshot', CODE / 'reference_edge_context.py')


def parameter_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_inputs() -> tuple[dict, dict]:
    for key in ('baseline_ae', 'data_manifest', 'split'):
        if M.sha(ROOT / PROTOCOL[key]) != PROTOCOL[key + '_sha256']:
            raise RuntimeError(f'Input hash mismatch: {key}')
    for key in ('dimension_run', 'count_run', 'prop_run', 'matched_common', 'matched_latent'):
        helper = PROTOCOL['frozen_helpers']
        if M.sha(ROOT / helper[key]) != helper[key + '_sha256']:
            raise RuntimeError(f'Frozen helper hash mismatch: {key}')
    manifest = json.loads((ROOT / PROTOCOL['data_manifest']).read_text())
    split = json.loads((ROOT / PROTOCOL['split']).read_text())
    if manifest['status'] != 'complete' or split['sources'] != SOURCES:
        raise RuntimeError('Dataset/split mismatch')
    if (split['train_ids_by_count']['20'] != TRAIN_IDS
            or split['validation_ids'] != list(range(60, 80))
            or split['development_ids'] != list(range(80, 120))
            or split['reserved_final_ids_start'] != 120):
        raise RuntimeError('Predeclared split mismatch')
    for source in SOURCES:
        item = manifest['datasets'][source]
        if M.sha(Path(item['cache_path'])) != item['cache_sha256']:
            raise RuntimeError(f'Data cache hash mismatch: {source}')
    baseline = torch.load(ROOT / PROTOCOL['baseline_ae'], map_location='cpu', weights_only=False)
    if (baseline['latent_dim'], baseline['target'], baseline['seed'],
            baseline['training_last_frame']) != (2, 'raw', 123, 499):
        raise RuntimeError('Baseline checkpoint recipe mismatch')
    return manifest, baseline


def make_ae(arm: str, baseline: dict):
    if arm not in PROTOCOL['arms']:
        raise ValueError(f'Unknown arm: {arm}')
    norm = baseline['normalizers']
    seed_everything(123)
    model = R.ReferenceEdgeContextAutoEncoder(
        pos_dim=2, node_feature_dim=2, edge_dim=4, reconstruction_dim=2,
        hidden_size=96, latent_dim=2, latent_tokens=32, message_passing_steps=2,
        mask_new_stiffness=(arm == 'k_masked'))
    model.load_baseline_state(baseline['model_state_dict'])
    model.edge_mode = 'compact_stored'
    model.set_edge_normalization(norm['edge_mean'], norm['edge_std'],
                                 norm['ref_edge_mean'], norm['ref_edge_std'])
    return model, norm


def ae_bundle(model, norm, manifest, arm: str, epoch: int, score: float) -> dict:
    return {'model_state_dict': copy.deepcopy(model.state_dict()),
            'normalizers': {key: value.cpu().clone() for key, value in norm.items()},
            'architecture': 'reference_edge_context_compact4_ref16_mp2_latent2',
            'arm': arm, 'new_stiffness_mask': float(model.new_stiffness_mask),
            'reference_module_sha256': M.sha(CODE / 'reference_edge_context.py'),
            'latent_dim': 2, 'target': 'raw', 'seed': 123,
            'selected_epoch': epoch, 'selected_validation_loss': score,
            'training_last_frame': 499,
            'source': C.source_spec(manifest, SOURCES, TRAIN_IDS, list(range(60, 80)))}


def fit_ae(folder: Path, arm: str, manifest: dict, baseline: dict):
    train_sims, val_sims = C.load_partitions(manifest, {'sources': SOURCES, 'train_ids': TRAIN_IDS})
    if len(train_sims) != 40 or len(val_sims) != 40:
        raise RuntimeError('Unexpected train/validation count')
    train_targets = C.BASE.target_cache(train_sims, 'raw', 499)
    val_targets = C.BASE.target_cache(val_sims, 'raw', 499)
    model, norm = make_ae(arm, baseline)
    model.eval()
    base, _ = D.load_ae(ROOT / PROTOCOL['baseline_ae'], 2)
    rows = [(i, t) for i in range(40) for t in range(500)]
    random.shuffle(rows)
    with torch.no_grad():
        base_pred, _, _ = C.BASE.forward_batch(base, norm, train_sims, rows[:32])
        new_pred, _, _ = C.BASE.forward_batch(model, norm, train_sims, rows[:32])
    parity = float((base_pred - new_pred).abs().max())
    if parity > 1e-7:
        raise RuntimeError(f'Warm-start prediction parity failed: {parity}')
    base.requires_grad_(True)
    baseline_started = time.monotonic()
    baseline_loss = C.BASE.objective(base, norm, train_sims, train_targets, rows[:32], target='raw')
    baseline_loss.backward()
    baseline_step_seconds = time.monotonic() - baseline_started
    baseline_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    del base, base_pred, new_pred, baseline_loss
    gc.collect()
    initial_hash = parameter_hash(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=1e-5)
    initial_score, initial_by_source = C.ae_validation(model, norm, val_sims, val_targets, SOURCES)
    best, best_epoch = initial_score, -1
    torch.save(ae_bundle(model, norm, manifest, arm, -1, best), folder / 'ae_best_diagnostic.pt')
    history = [{'epoch': -1, 'optimizer_steps': 0, 'val_raw': initial_score,
                **{f'val_raw_{s}': v for s, v in initial_by_source.items()}}]
    order_digest = hashlib.sha256()
    steps = 0
    started = time.monotonic()
    for epoch in range(30):
        if epoch:
            random.shuffle(rows)
        for i, t in rows:
            order_digest.update(i.to_bytes(2, 'little'))
            order_digest.update(t.to_bytes(2, 'little'))
        model.train()
        total = 0.0
        for offset in range(0, len(rows), 32):
            part = rows[offset:offset + 32]
            step_started = time.monotonic()
            loss = C.BASE.objective(model, norm, train_sims, train_targets, part, target='raw')
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Non-finite AE loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps == 1:
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                M.dump(folder / 'first_batch_resource_receipt.json', {
                    'train_only_batch_size': len(part), 'baseline_prediction_max_abs_difference': parity,
                    'canonical_forward_backward_seconds': baseline_step_seconds,
                    'canonical_peak_rss_kib': baseline_rss,
                    'augmented_forward_backward_step_seconds': time.monotonic() - step_started,
                    'peak_rss_kib': rss, 'limit_kib': RSS_LIMIT_KIB})
                if rss > RSS_LIMIT_KIB:
                    raise RuntimeError(f'AE first-batch peak RSS {rss} KiB exceeds gate')
            total += float(loss.detach()) * len(part)
        if steps != (epoch + 1) * 625:
            raise RuntimeError('AE update count mismatch')
        score, by_source = C.ae_validation(model, norm, val_sims, val_targets, SOURCES)
        if not np.isfinite(score):
            raise RuntimeError('Non-finite AE validation')
        history.append({'epoch': epoch, 'optimizer_steps': steps,
                        'train_raw_loss': total / len(rows), 'val_raw': score,
                        **{f'val_raw_{s}': v for s, v in by_source.items()}})
        pd.DataFrame(history).to_csv(folder / 'ae_history.csv', index=False)
        print('AE_REFERENCE', arm, epoch, steps, score, flush=True)
        if score < best - 1e-8:
            best, best_epoch = score, epoch
            torch.save(ae_bundle(model, norm, manifest, arm, epoch, score), folder / 'ae_best_diagnostic.pt')
    torch.save(ae_bundle(model, norm, manifest, arm, 29, history[-1]['val_raw']), folder / 'ae_terminal.pt')
    M.dump(folder / 'ae_fit_completed.json', {
        'job_id': os.environ.get('PBS_JOBID'), 'arm': arm, 'terminal_passes': 30,
        'optimizer_steps': steps, 'initial_parameter_sha256': initial_hash,
        'training_order_sha256': order_digest.hexdigest(), 'baseline_sha256': PROTOCOL['baseline_ae_sha256'],
        'terminal_checkpoint_sha256': M.sha(folder / 'ae_terminal.pt'),
        'coordinate_best_diagnostic_epoch': best_epoch,
        'coordinate_best_diagnostic_sha256': M.sha(folder / 'ae_best_diagnostic.pt'),
        'fit_wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims, train_targets, val_targets, optimizer, rows
    gc.collect()
    model.eval().requires_grad_(False)
    return model, norm


def fit_prop(folder: Path, ae, norm, manifest: dict):
    train_sims, val_sims = C.load_partitions(manifest, {'sources': SOURCES, 'train_ids': TRAIN_IDS})
    train, val = M.prepare_records(train_sims), M.prepare_records(val_sims)
    C.add_latents(ae, norm, train_sims, train, list(range(500)))
    C.add_latents(ae, norm, val_sims, val, [0, 1])
    if len(train) != 40 or len(val) != 40 or any(r['z'].shape != (500, 2) for r in train):
        raise RuntimeError('Propagator record shape/count mismatch')
    validation = [{'record': r, 'z': r['z'], 'context': r['context'], 'source': r['source']} for r in val]
    stats = P.statistics(train)
    if stats['fit_start_range'] != [1, 491] or stats['fit_networks'] != 40:
        raise RuntimeError('Propagator training statistic mismatch')
    seed_everything(123)
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    initial_hash = parameter_hash(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in STARTS]
    order_digest = hashlib.sha256()
    steps = 0
    history = []
    started = time.monotonic()
    for epoch in range(60):
        random.shuffle(rows)
        for i, t in rows:
            order_digest.update(i.to_bytes(2, 'little'))
            order_digest.update(t.to_bytes(2, 'little'))
        model.train()
        total = 0.0
        for offset in range(0, len(rows), 32):
            part = rows[offset:offset + 32]
            loss = P.training_loss(model, {'history': 1, 'loss_horizon': 8}, stats, train, part)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Non-finite propagator loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
        if steps != (epoch + 1) * 614:
            raise RuntimeError('Propagator update count mismatch')
        score, by_source = P.validate(model, 1, stats, validation, ae, norm)
        if not np.isfinite(score):
            raise RuntimeError('Non-finite propagator validation')
        history.append({'epoch': epoch, 'optimizer_steps': steps,
                        'train_standardized_free_run_mse': total / len(rows),
                        'val_autonomous_position_mse_diagnostic_only': score,
                        **{f'val_{s}': v for s, v in by_source.items()}})
        pd.DataFrame(history).to_csv(folder / 'prop_history.csv', index=False)
        print('PROP_REFERENCE', folder.name, epoch, steps, score, flush=True)
    model.eval().requires_grad_(False)
    torch.save({'model_state_dict': copy.deepcopy(model.state_dict()), 'stats': stats,
                'selected_epoch': 59, 'optimizer_steps': steps,
                'selection_rule': 'predeclared_terminal'}, folder / 'prop_terminal.pt')
    M.dump(folder / 'prop_fit_completed.json', {
        'job_id': os.environ.get('PBS_JOBID'), 'terminal_passes': 60,
        'optimizer_steps': steps, 'initial_parameter_sha256': initial_hash,
        'training_order_sha256': order_digest.hexdigest(),
        'checkpoint_sha256': M.sha(folder / 'prop_terminal.pt'),
        'ae_terminal_checkpoint_sha256': M.sha(folder / 'ae_terminal.pt'),
        'fit_wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims, train, val, validation
    gc.collect()
    return model, stats


def main(arm: str) -> None:
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    seed_everything(123)
    manifest, baseline = validate_inputs()
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=False)
    M.dump(folder / 'recipe.json', {
        'job_id': os.environ.get('PBS_JOBID'), 'arm': arm, 'seed': 123,
        'protocol_sha256': M.sha(CODE / 'protocol.json'),
        'code_manifest_sha256': M.sha(CODE / 'manifest.json'),
        'reference_module_sha256': M.sha(CODE / 'reference_edge_context.py'),
        'baseline_ae_sha256': PROTOCOL['baseline_ae_sha256'],
        'data_manifest_sha256': PROTOCOL['data_manifest_sha256'],
        'split_sha256': PROTOCOL['split_sha256'], 'train_ids': TRAIN_IDS,
        'validation_ids': list(range(60, 80)), 'development_ids': list(range(80, 120)),
        'ae_terminal_passes': 30, 'prop_terminal_passes': 60,
        'response_training_or_selection': False, 'final_test_used': False})
    ae, norm = fit_ae(folder, arm, manifest, baseline)
    del baseline
    gc.collect()
    prop, stats = fit_prop(folder, ae, norm, manifest)
    D.evaluate(folder, ae, norm, prop, stats, manifest, 2)
    for mode in ('ae_reconstruction', 'latent'):
        path = folder / mode / 'development/source_horizon_summary.csv'
        table = pd.read_csv(path)
        if (len(table) != 6 or set(table['horizon']) != {100, 150, 200}
                or set(table['source']) != set(SOURCES) or not table['total'].eq(40).all()):
            raise RuntimeError(f'Incomplete {mode} source/horizon evaluation')
    M.dump(folder / 'completed.json', {
        'job_id': os.environ.get('PBS_JOBID'), 'arm': arm,
        'ae_terminal_sha256': M.sha(folder / 'ae_terminal.pt'),
        'prop_terminal_sha256': M.sha(folder / 'prop_terminal.pt'),
        'ae_summary_sha256': M.sha(folder / 'ae_reconstruction/development/source_horizon_summary.csv'),
        'rollout_summary_sha256': M.sha(folder / 'latent/development/source_horizon_summary.csv'),
        'development_ids': list(range(80, 120)), 'horizons': [100, 150, 200],
        'final_test_used': False, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', required=True, choices=PROTOCOL['arms'])
    main(parser.parse_args().arm)
