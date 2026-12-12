"""Fresh lower-temperature AE/attention fits; one stage and actual seed per job."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import lss.data as repository_data

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mixed200_max2k_training_v1'
P = json.loads((CODE / 'protocol.json').read_text())
SOURCES = tuple(P['sources'])
HORIZONS = tuple(P['horizons'])


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != path.resolve():
        raise ImportError(f'Wrong frozen helper: {path}')
    return module


# These are frozen functions and classes, not old-data cache/selection workflows.
M = imported('max2k_frozen_common', ROOT / P['frozen_helpers']['matched_common'][0])
L = imported('max2k_frozen_latent', ROOT / P['frozen_helpers']['matched_latent'][0])
D = imported('max2k_frozen_dimension', ROOT / P['frozen_helpers']['dimension_run'][0])
R = imported('max2k_frozen_rich_run', ROOT / P['frozen_helpers']['rich_run'][0])
from scoring import score_physical_paths
from history_graph_propagator import RollingHistoryGraphPropagator


def sha(path: Path) -> str:
    return M.sha(path)


def atomic_json(path: Path, obj) -> None:
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    pending.replace(path)


def atomic_torch(path: Path, obj) -> None:
    pending = path.with_suffix(path.suffix + '.pending')
    torch.save(obj, pending)
    pending.replace(path)


def verify_inputs() -> dict:
    for label, (relative, digest) in P['frozen_helpers'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f'Frozen helper changed: {label}')
    if Path(score_physical_paths.__code__.co_filename).resolve() != ROOT / P['frozen_helpers']['rich_scoring'][0]:
        raise ValueError('Wrong physical scorer imported')
    if Path(inspect.getfile(RollingHistoryGraphPropagator)).resolve() != ROOT / P['frozen_helpers']['rich_history_model'][0]:
        raise ValueError('Wrong history-attention model imported')
    manifests = {}
    for source in SOURCES:
        directory = Path(P['source_directories'][source])
        if sha(directory / 'manifest.json') != P['source_manifest_sha256'][source] or \
                sha(directory / 'recipe.json') != P['source_recipe_sha256'][source]:
            raise ValueError(f'New raw source manifest/recipe changed: {source}')
        manifest = json.loads((directory / 'manifest.json').read_text())
        recipe = json.loads((directory / 'recipe.json').read_text())
        if manifest['status'] != 'complete' or manifest['source_trajectory_count'] != 200 or \
                manifest['frames_per_trajectory'] != 1500 or manifest['md_steps_between_frames'] != 200 or \
                recipe['temperatures_K'] != P['temperature_K'] or len(manifest['records']) != 200:
            raise ValueError(f'New source geometry/cadence changed: {source}')
        # Whitelist metadata only: never read manifest response fields.
        rows = [{key: row[key] for key in ('source_index', 'source_chunk', 'trajectory',
                                             'sha256', 'temperature_K', 'thermal_seed')}
                for row in manifest['records']]
        if [int(row['source_index']) for row in rows] != list(range(200)):
            raise ValueError(f'New source IDs changed: {source}')
        manifests[source] = rows
    return manifests


def verify_frozen_code() -> None:
    code_manifest = CODE / 'manifest.json'
    if not code_manifest.exists():
        raise ValueError('Production fit requires a frozen code manifest')
    for filename, digest in json.loads(code_manifest.read_text()).items():
        if sha(CODE / filename) != digest:
            raise ValueError(f'Frozen study code changed: {filename}')


def load_sims(rows_by_source: dict, first: int, last: int):
    if (first, last) not in ((0, 59), (60, 99)):
        raise ValueError('Only declared training/validation ranges may be loaded')
    sims, hashes = [], {source: {} for source in SOURCES}
    for source in SOURCES:
        for network in range(first, last + 1):
            row = rows_by_source[source][network]
            path = Path(row['trajectory'])
            if path.name != f'network_{network:05d}.pt' or \
                    path.parent != Path(P['source_directories'][source]) / 'trajectories':
                raise ValueError(f'Unexpected raw path: {source}/{network}')
            digest = sha(path)
            if digest != row['sha256']:
                raise ValueError(f'Raw trajectory hash mismatch: {source}/{network}')
            frames = torch.load(path, map_location='cpu', weights_only=False)
            if not isinstance(frames, list) or len(frames) != P['source_frames']:
                raise ValueError(f'Raw frame count mismatch: {source}/{network}')
            sim = frames[:500]
            if any(int(g.time) != 200 * t or int(g.source_index) != network or
                   int(g.thermal_seed) != row['thermal_seed'] or
                   float(g.temperature_K) != float(row['temperature_K'])
                   for t, g in enumerate(sim)):
                raise ValueError(f'Raw identity/cadence mismatch: {source}/{network}')
            for graph in sim:
                graph.source_sim_id = network
            repository_data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
            repository_data.normalize_dataset_coordinates(sim, mode='position_normalization', pos_dim=2)
            repository_data.tag_simulation_source(sim, source)
            sims.append(sim)
            hashes[source][str(network)] = digest
            del frames
    return sims, hashes


def physical_check(paths: list, folder: Path, epoch: int, name: str,
                   truth_baseline: Path | None = None) -> dict:
    expected = {(source, network) for source in SOURCES for network in range(60,100)}
    actual = {(record['source'], record['trajectory_id']) for record, _, _ in paths}
    if len(paths) != 80 or actual != expected:
        raise ValueError('Validation physical path identities changed')
    position_finite = {source: 0 for source in SOURCES}
    for record, truth, pred in paths:
        if truth.shape != pred.shape or len(truth) != 201 or not bool(np.isfinite(truth).all()):
            raise ValueError('Nonfinite or malformed ground-truth physical path')
        position_finite[record['source']] += int(bool(np.isfinite(pred).all()))
    rows, summary = score_physical_paths(paths, HORIZONS)
    expected_rows = {(source, network, horizon) for source in SOURCES
                     for network in range(60,100) for horizon in HORIZONS}
    if len(rows) != 240 or set(zip(rows.source, rows.trajectory_id, rows.horizon)) != expected_rows:
        raise ValueError('Validation physical score row identities changed')
    target = folder / 'validation' / f'epoch_{epoch:03d}'
    target.mkdir(parents=True, exist_ok=False)
    rows.to_csv(target / f'{name}_per_network.csv', index=False)
    summary.to_csv(target / f'{name}_source_horizon.csv', index=False)
    if truth_baseline is not None:
        prior = pd.read_csv(truth_baseline)
        keys = ['source', 'trajectory_id', 'horizon']
        merged = rows.merge(prior[keys + ['true_p_ratio', 'true_valid']], on=keys,
                            suffixes=('', '_baseline'), validate='one_to_one')
        if len(merged) != 240 or not np.allclose(merged.true_p_ratio,
                merged.true_p_ratio_baseline, rtol=0, atol=1e-8, equal_nan=True) or \
                not bool((merged.true_valid == merged.true_valid_baseline).all()):
            raise ValueError('New-data ground-truth response changed between AE and prop')
    scores, counts = {}, {}
    for source in SOURCES:
        r = rows[(rows.source == source) & (rows.horizon == 200)]
        s = summary[(summary.source == source) & (summary.horizon == 200)]
        if len(r) != 40 or len(s) != 1:
            raise ValueError(f'Validation identity mismatch: {source}')
        entry = s.iloc[0]
        counts[source] = {'total': int(entry.total), 'true_valid': int(entry.true_valid),
                          'pred_valid': int(r.pred_valid.astype(bool).sum()), 'valid': int(entry.valid)}
        score = float(entry.p_ratio_r2)
        scores[source] = score if math.isfinite(score) else None
    eligible = all(counts[s] == {'total': 40, 'true_valid': 40,
                    'pred_valid': 40, 'valid': 40} and position_finite[s] == 40 and
                    scores[s] is not None for s in SOURCES)
    result = {'epoch': epoch, 'eligible': eligible, 'score': float(np.mean(list(scores.values())))
              if eligible else None, 'h200_by_source': scores, 'h200_counts': counts,
              'all201_position_finite_by_source': position_finite,
              'per_network_sha256': sha(target / f'{name}_per_network.csv'),
              'source_horizon_sha256': sha(target / f'{name}_source_horizon.csv')}
    atomic_json(target / f'{name}_check.json', result)
    return result


def selected_ae_bundle(model, norm, seed: int, epoch: int, score: float, validation_sha: str):
    return {'model_state_dict': copy.deepcopy(model.state_dict()),
            'normalizers': {key: value.detach().cpu().clone() for key, value in norm.items()},
            'latent_dim': 2, 'target': 'raw', 'seed': seed,
            'training_last_frame': 499, 'epoch': epoch,
            'selection': 'validation_equal_source_physical_h200_p_ratio_r2_full40',
            'selection_score': score, 'validation_check_sha256': validation_sha}


def selected_prop_bundle(model, stats, seed: int, epoch: int, steps: int,
                         score: float, validation_sha: str, selected_ae_sha: str):
    return {'model_state_dict': copy.deepcopy(model.state_dict()), 'stats': stats,
            'seed': seed, 'epoch': epoch, 'optimizer_steps': steps,
            'selection': 'validation_equal_source_physical_h200_p_ratio_r2_full40',
            'selection_score': score, 'validation_check_sha256': validation_sha,
            'selected_ae_sha256': selected_ae_sha}


def load_selected_ae(seed: int):
    folder = OUT / f's{seed}' / 'ae'
    receipt = json.loads((folder / 'fit_completed.json').read_text())
    if receipt['seed'] != seed or receipt['protocol_sha256'] != sha(CODE / 'protocol.json') or \
            sha(folder / receipt['selected_checkpoint']) != receipt['selected_checkpoint_sha256']:
        raise ValueError('Selected own-seed AE receipt changed')
    bundle = torch.load(folder / receipt['selected_checkpoint'], map_location='cpu', weights_only=False)
    if bundle['seed'] != seed or bundle['latent_dim'] != 2 or bundle['target'] != 'raw' or \
            bundle['training_last_frame'] != 499:
        raise ValueError('Selected AE identity mismatch')
    norm = bundle['normalizers']
    if norm_hash(norm) != receipt['normalizers_sha256'] or \
            bundle['validation_check_sha256'] != receipt['selected_validation_check_sha256']:
        raise ValueError('Selected own-seed AE normalizer/validation linkage changed')
    model = D.ae_model(2, norm)
    model.load_state_dict(bundle['model_state_dict'], strict=True)
    model.eval().requires_grad_(False)
    return model, norm, receipt


def save_recovery(folder: Path, stage: str, seed: int, epoch: int, model, optimizer,
                  scheduler, rows, history, checks, best_epoch, best_score, selected,
                  normalizer_sha256=None):
    atomic_json(folder / 'training_history.json', history)
    atomic_json(folder / 'validation_history.json', checks)
    state = {'stage': stage, 'seed': seed, 'completed_epoch': epoch,
             'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
             'scheduler_state_dict': scheduler.state_dict(), 'rows': rows,
             'history': history, 'checks': checks, 'best_epoch': best_epoch,
             'best_score': best_score, 'selected_checkpoint': selected,
             'selected_checkpoint_sha256': sha(folder / selected) if selected else None,
             'selected_validation_check_sha256': sha(folder / 'validation' /
                f'epoch_{best_epoch:03d}' / f'{stage}_check.json') if selected else None,
             'normalizer_sha256': normalizer_sha256,
             'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
             'torch_rng': torch.get_rng_state(),
             'training_history_sha256': sha(folder / 'training_history.json'),
             'validation_history_sha256': sha(folder / 'validation_history.json'),
             'protocol_sha256': sha(CODE / 'protocol.json')}
    state['code_manifest_sha256'] = sha(CODE / 'manifest.json')
    atomic_torch(folder / 'recovery.pt', state)


def restore(folder: Path, stage: str, seed: int, model, optimizer, scheduler):
    state = torch.load(folder / 'recovery.pt', map_location='cpu', weights_only=False)
    if (state['stage'], state['seed'], state['protocol_sha256']) != \
            (stage, seed, sha(CODE / 'protocol.json')) or \
            state.get('code_manifest_sha256') != sha(CODE / 'manifest.json') or \
            sha(folder / 'training_history.json') != state['training_history_sha256'] or \
            sha(folder / 'validation_history.json') != state['validation_history_sha256'] or \
            (state['selected_checkpoint'] and sha(folder / state['selected_checkpoint']) !=
             state['selected_checkpoint_sha256']) or \
            (state['selected_checkpoint'] and sha(folder / 'validation' /
             f"epoch_{state['best_epoch']:03d}" / f'{stage}_check.json') !=
             state['selected_validation_check_sha256']):
        raise ValueError('Recovery artifact mismatch; preserve for explicit review')
    next_epoch = state['completed_epoch'] + 1
    if (folder / 'validation' / f'epoch_{next_epoch:03d}').exists() or \
            (folder / f'selected_epoch_{next_epoch:03d}.pt').exists():
        raise FileExistsError('Partial next epoch artifact; preserve for explicit review')
    model.load_state_dict(state['model_state_dict'], strict=True)
    optimizer.load_state_dict(state['optimizer_state_dict'])
    scheduler.load_state_dict(state['scheduler_state_dict'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    return state


@torch.no_grad()
def ae_check(model, norm, val, folder, epoch):
    model.eval()
    paths, coordinate = [], {s: [] for s in SOURCES}
    for sim in val:
        record = M.prepare_record(sim)
        record['positions'] = record['positions'][:201]
        record['h0'] = L.static_reference(model, norm, sim)
        z = L.encode_times(model, norm, sim, list(range(201)))
        pred = L.decode_many(model, norm, record, z)
        truth = record['positions']
        coordinate[record['source']].append(float((pred - truth).square().mean()))
        paths.append((record, M.physical_truth(record), M.physical_xy(record, pred)))
    result = physical_check(paths, folder, epoch, 'ae')
    result['raw_coordinate_mse_by_source'] = {
        s: float(np.mean(v)) if np.isfinite(v).all() else None for s, v in coordinate.items()}
    atomic_json(folder / 'validation' / f'epoch_{epoch:03d}' / 'ae_check.json', result)
    return result


def fit_ae(seed: int, raw: dict):
    started = time.monotonic()
    folder = OUT / f's{seed}' / 'ae'
    if (folder / 'fit_completed.json').exists():
        raise FileExistsError('AE already completed')
    if (folder / 'terminal.pt').exists() or (folder / 'terminal.pt.pending').exists():
        raise FileExistsError('Unreceipted AE terminal artifact; preserve for explicit review')
    train, train_hashes = load_sims(raw, 0, 59)
    val, val_hashes = load_sims(raw, 60, 99)
    if len(train) != 120 or len(val) != 80:
        raise ValueError('Wrong train/validation network count')
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / 'raw_trajectory_hashes.json'
    if receipt_path.exists():
        if json.loads(receipt_path.read_text()) != {'train': train_hashes, 'validation': val_hashes}:
            raise ValueError('Raw trajectory receipt changed')
    else:
        atomic_json(receipt_path, {'train': train_hashes, 'validation': val_hashes})
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    norm = D.C.BASE.raw_normalizers(train, 499)
    original_norm_sha = norm_hash(norm)
    targets = D.C.BASE.target_cache(train, 'raw', 499)
    model = D.ae_model(2, norm)
    optimizer = torch.optim.Adam(model.parameters(), lr=P['ae']['lr'], weight_decay=P['ae']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5,
                patience=P['ae']['scheduler_nonimproving_checks']-1,
                threshold=1e-4, threshold_mode='abs', min_lr=P['ae']['min_lr'])
    recovery = folder / 'recovery.pt'
    if recovery.exists():
        state = restore(folder, 'ae', seed, model, optimizer, scheduler)
        if state['normalizer_sha256'] != original_norm_sha:
            raise ValueError('Recovered AE train-only normalizers changed')
        rows, history, checks = state['rows'], state['history'], state['checks']
        completed, best_epoch, best_score = state['completed_epoch'], state['best_epoch'], state['best_score']
        selected = state['selected_checkpoint']
    else:
        if any(folder.iterdir()) and set(x.name for x in folder.iterdir()) != {'raw_trajectory_hashes.json'}:
            raise FileExistsError('Unrecognized partial AE artifacts')
        rows = {SOURCES[j]: [(i, t) for i in range(j*60, (j+1)*60) for t in range(500)]
                for j in range(2)}
        first = ae_check(model, norm, val, folder, 0)
        checks, history = [first], [{'epoch': 0, 'train_loss': None, 'steps': 0, 'lr': P['ae']['lr']}]
        best_epoch = best_score = selected = None
        if first['eligible']:
            best_epoch, best_score, selected = 0, first['score'], 'selected_epoch_000.pt'
            check_hash = sha(folder / 'validation' / 'epoch_000' / 'ae_check.json')
            atomic_torch(folder / selected, selected_ae_bundle(model, norm, seed, 0, best_score, check_hash))
            scheduler.step(best_score)
        save_recovery(folder, 'ae', seed, 0, model, optimizer, scheduler, rows, history,
                      checks, best_epoch, best_score, selected, original_norm_sha)
        completed = 0
    steps = history[-1]['steps']
    termination = 'maximum_epochs'
    for epoch in range(completed + 1, P['ae']['max_epochs'] + 1):
        if best_epoch is not None and epoch - 1 - best_epoch >= 20:
            termination = 'patience20_completed_epochs'; break
        for source in SOURCES:
            random.shuffle(rows[source])
        order = hashlib.sha256()
        for source in SOURCES:
            for i, t in rows[source]:
                order.update(i.to_bytes(2, 'little') + t.to_bytes(2, 'little'))
        model.train(); total = 0.0
        for offset in range(0, 30000, 16):
            a = rows[SOURCES[0]][offset:offset+16]
            b = rows[SOURCES[1]][offset:offset+16]
            # Source partition is not a feature; each batch is exactly 16/source.
            loss_a = D.C.BASE.objective(model, norm, train, targets, a, target='raw')
            loss_b = D.C.BASE.objective(model, norm, train, targets, b, target='raw')
            loss = (loss_a + loss_b) / 2
            if not bool(torch.isfinite(loss_a)) or not bool(torch.isfinite(loss_b)):
                raise FloatingPointError('Nonfinite AE source loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step(); steps += 1; total += float(loss.detach())
        check = None
        if epoch % 2 == 0:
            check = ae_check(model, norm, val, folder, epoch)
            if check['eligible'] and (best_score is None or check['score'] > best_score + 1e-4):
                best_epoch, best_score, selected = epoch, check['score'], f'selected_epoch_{epoch:03d}.pt'
                check_hash = sha(folder / 'validation' / f'epoch_{epoch:03d}' / 'ae_check.json')
                atomic_torch(folder / selected, selected_ae_bundle(model, norm, seed, epoch, best_score, check_hash))
            if best_epoch is not None:
                scheduler.step(check['score'] if check['eligible'] else -1e12)
            check['lr_after_scheduler'] = optimizer.param_groups[0]['lr']
            checks.append(check)
        history.append({'epoch': epoch, 'train_loss': total / 1875, 'steps': steps,
                        'lr': optimizer.param_groups[0]['lr'], 'order_sha256': order.hexdigest()})
        save_recovery(folder, 'ae', seed, epoch, model, optimizer, scheduler, rows,
                      history, checks, best_epoch, best_score, selected, original_norm_sha)
        print('AE', seed, epoch, best_epoch, best_score, flush=True)
    if selected is None:
        raise ValueError('No eligible AE validation checkpoint; no fallback')
    if norm_hash(norm) != original_norm_sha:
        raise ValueError('Train-only AE normalizers changed during fit')
    last_epoch = history[-1]['epoch']
    atomic_torch(folder / 'terminal.pt', {'model_state_dict': model.state_dict(),
        'normalizers': norm, 'seed': seed, 'epoch': last_epoch, 'latent_dim': 2,
        'target': 'raw', 'training_last_frame': 499, 'response_best_epoch': best_epoch,
        'response_best_score': best_score})
    selected_check = folder / 'validation' / f'epoch_{best_epoch:03d}' / 'ae_check.json'
    complete = {'stage': 'ae', 'seed': seed, 'status': 'completed',
        'job_id': os.environ.get('PBS_JOBID'), 'completed_epoch': last_epoch,
        'termination': termination, 'best_epoch': best_epoch, 'best_score': best_score,
        'selected_checkpoint': selected, 'selected_checkpoint_sha256': sha(folder / selected),
        'selected_validation_check_sha256': sha(selected_check),
        'selected_h200_by_source': checks[[c['epoch'] for c in checks].index(best_epoch)]['h200_by_source'],
        'selected_h200_counts': checks[[c['epoch'] for c in checks].index(best_epoch)]['h200_counts'],
        'terminal_checkpoint_sha256': sha(folder / 'terminal.pt'),
        'normalizers_sha256': norm_hash(norm), 'raw_hash_receipt_sha256': sha(receipt_path),
        'training_history_sha256': sha(folder / 'training_history.json'),
        'validation_history_sha256': sha(folder / 'validation_history.json'),
        'protocol_sha256': sha(CODE / 'protocol.json'), 'wall_seconds': time.monotonic()-started,
        'code_manifest_sha256': sha(CODE / 'manifest.json'),
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'final_test_used': False}
    atomic_json(folder / 'fit_completed.json', complete)


def norm_hash(norm):
    digest = hashlib.sha256()
    for key, tensor in sorted(norm.items()):
        digest.update(key.encode()); digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prepare_prop(seed, raw, ae, norm, ae_receipt):
    folder = OUT / f's{seed}' / 'prop'
    cache = folder / 'cache'
    receipt_path = cache / 'receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['protocol_sha256'] != sha(CODE / 'protocol.json') or \
                receipt['selected_ae_sha256'] != ae_receipt['selected_checkpoint_sha256']:
            raise ValueError('Prop cache source changed')
        for key in ('training', 'validation', 'statistics'):
            if sha(cache / f'{key}.pt') != receipt['cache_sha256'][key]:
                raise ValueError(f'Prop cache changed: {key}')
        return (torch.load(cache / 'training.pt', map_location='cpu', weights_only=False),
                torch.load(cache / 'validation.pt', map_location='cpu', weights_only=False),
                torch.load(cache / 'statistics.pt', map_location='cpu', weights_only=False), receipt)
    if cache.exists():
        raise FileExistsError('Partial prop cache; preserve for explicit review')
    train_sims, train_hashes = load_sims(raw, 0, 59)
    val_sims, val_hashes = load_sims(raw, 60, 99)
    train, val = [], []
    for i, sim in enumerate(train_sims + val_sims):
        record = M.prepare_record(sim)
        h0 = L.static_reference(ae, norm, sim)
        z = L.encode_times(ae, norm, sim, list(range(500))).detach()
        item = {'source': record['source'], 'trajectory_id': record['trajectory_id'],
                'z': z, 'context': h0.mean(0)}
        if i < 120:
            item['h0'] = h0; train.append(item)
        else:
            record['positions'] = record['positions'][:201]
            record['h0'] = h0; item['record'] = record; val.append(item)
    if len(train) != 120 or len(val) != 80 or \
            any(r['z'].shape != (500, 2) for r in train + val):
        raise ValueError('Prop cache shape/count mismatch')
    stats = L.latent_stats(train)
    stats['fit_networks'] = 120
    cache.mkdir(parents=True, exist_ok=False)
    atomic_torch(cache / 'training.pt', train)
    atomic_torch(cache / 'validation.pt', val)
    atomic_torch(cache / 'statistics.pt', stats)
    receipt = {'status': 'completed', 'seed': seed,
        'selected_ae_sha256': ae_receipt['selected_checkpoint_sha256'],
        'raw_hashes': {'train': train_hashes, 'validation': val_hashes},
        'cache_sha256': {key: sha(cache / f'{key}.pt') for key in ('training','validation','statistics')},
        'train_networks': 120, 'validation_networks': 80,
        'train_frames_encoded': [0,499], 'validation_frames_encoded': [0,499],
        'protocol_sha256': sha(CODE / 'protocol.json')}
    receipt['code_manifest_sha256'] = sha(CODE / 'manifest.json')
    atomic_json(receipt_path, receipt)
    return train, val, stats, receipt


@torch.no_grad()
def prop_check(model, val, stats, ae, norm, folder, epoch, truth_baseline):
    model.eval()
    paths = R.rollout_paths(model, val, stats, ae, norm)
    response = physical_check(paths, folder, epoch, 'prop', truth_baseline)
    if all(response['all201_position_finite_by_source'][s] == 40 for s in SOURCES):
        diagnostic = R.validate_latent(model, val, stats)
        response['latent_one_step_mse'] = diagnostic['one_step']
        response['latent_free16_mse'] = diagnostic['k16']
        response['latent_by_source'] = diagnostic['by_source']
    else:
        response['latent_one_step_mse'] = None
        response['latent_free16_mse'] = None
        response['latent_by_source'] = None
    atomic_json(folder / 'validation' / f'epoch_{epoch:03d}' / 'prop_check.json', response)
    return response


def fit_prop(seed: int, raw: dict):
    started = time.monotonic()
    folder = OUT / f's{seed}' / 'prop'
    if (folder / 'fit_completed.json').exists():
        raise FileExistsError('Prop already completed')
    if (folder / 'terminal.pt').exists() or (folder / 'terminal.pt.pending').exists():
        raise FileExistsError('Unreceipted prop terminal artifact; preserve for explicit review')
    ae, norm, ae_receipt = load_selected_ae(seed)
    train, val, stats, cache_receipt = prepare_prop(seed, raw, ae, norm, ae_receipt)
    rows = [(i,t) for i in range(120) for t in range(2,484)]
    if len(rows) != 57840:
        raise ValueError('Prop valid starts changed')
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = RollingHistoryGraphPropagator(attention=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=P['prop']['lr'], weight_decay=P['prop']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5,
                patience=P['prop']['scheduler_nonimproving_checks']-1,
                threshold=1e-4, threshold_mode='abs', min_lr=P['prop']['min_lr'])
    truth_baseline = OUT / f's{seed}' / 'ae' / 'validation' / \
        f"epoch_{ae_receipt['best_epoch']:03d}" / 'ae_per_network.csv'
    recovery = folder / 'recovery.pt'
    if recovery.exists():
        state = restore(folder, 'prop', seed, model, optimizer, scheduler)
        rows, history, checks = state['rows'], state['history'], state['checks']
        completed, best_epoch, best_score = state['completed_epoch'], state['best_epoch'], state['best_score']
        selected = state['selected_checkpoint']
    else:
        if set(x.name for x in folder.iterdir()) != {'cache'}:
            raise FileExistsError('Unrecognized partial prop artifacts')
        first = prop_check(model, val, stats, ae, norm, folder, 0, truth_baseline)
        checks, history = [first], [{'epoch': 0, 'train_loss': None, 'steps': 0, 'lr': P['prop']['lr']}]
        best_epoch = best_score = selected = None
        if first['eligible']:
            best_epoch, best_score, selected = 0, first['score'], 'selected_epoch_000.pt'
            check_hash = sha(folder / 'validation' / 'epoch_000' / 'prop_check.json')
            atomic_torch(folder / selected, selected_prop_bundle(model, stats, seed, 0, 0,
                        best_score, check_hash, ae_receipt['selected_checkpoint_sha256']))
            scheduler.step(best_score)
        save_recovery(folder, 'prop', seed, 0, model, optimizer, scheduler, rows, history,
                      checks, best_epoch, best_score, selected)
        completed = 0
    steps = history[-1]['steps']; termination = 'maximum_epochs'
    for epoch in range(completed+1, P['prop']['max_epochs']+1):
        if best_epoch is not None and epoch-1-best_epoch >= 20:
            termination = 'patience20_completed_epochs'; break
        random.shuffle(rows)
        order = hashlib.sha256()
        for i,t in rows:
            order.update(i.to_bytes(2,'little') + t.to_bytes(2,'little'))
        model.train(); total = 0.0
        for offset in range(0, len(rows), 64):
            part = rows[offset:offset+64]
            _, loss = R.losses(model, R.make_batch(train, part, attention=True, train=True), stats)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite prop latent loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if any(parameter.grad is not None for parameter in ae.parameters()):
                raise ValueError('Frozen AE acquired gradient')
            optimizer.step(); steps += 1; total += float(loss.detach())*len(part)
        if epoch % 2 == 0:
            check = prop_check(model, val, stats, ae, norm, folder, epoch, truth_baseline)
            if check['eligible'] and (best_score is None or check['score'] > best_score + 1e-4):
                best_epoch, best_score, selected = epoch, check['score'], f'selected_epoch_{epoch:03d}.pt'
                check_hash = sha(folder / 'validation' / f'epoch_{epoch:03d}' / 'prop_check.json')
                atomic_torch(folder / selected, selected_prop_bundle(model, stats, seed, epoch,
                            steps, best_score, check_hash, ae_receipt['selected_checkpoint_sha256']))
            if best_epoch is not None:
                scheduler.step(check['score'] if check['eligible'] else -1e12)
            check['lr_after_scheduler'] = optimizer.param_groups[0]['lr']
            checks.append(check)
        history.append({'epoch': epoch, 'train_loss': total/len(rows), 'steps': steps,
                        'lr': optimizer.param_groups[0]['lr'], 'order_sha256': order.hexdigest()})
        save_recovery(folder, 'prop', seed, epoch, model, optimizer, scheduler, rows,
                      history, checks, best_epoch, best_score, selected)
        print('PROP', seed, epoch, best_epoch, best_score, flush=True)
    if selected is None:
        raise ValueError('No eligible prop validation checkpoint; no fallback')
    last_epoch = history[-1]['epoch']
    atomic_torch(folder / 'terminal.pt', {'model_state_dict': model.state_dict(),
        'stats': stats, 'seed': seed, 'epoch': last_epoch, 'optimizer_steps': steps,
        'response_best_epoch': best_epoch, 'response_best_score': best_score})
    best_check = next(c for c in checks if c['epoch'] == best_epoch)
    complete = {'stage': 'prop', 'seed': seed, 'status': 'completed',
        'job_id': os.environ.get('PBS_JOBID'), 'completed_epoch': last_epoch,
        'termination': termination, 'best_epoch': best_epoch, 'best_score': best_score,
        'selected_checkpoint': selected, 'selected_checkpoint_sha256': sha(folder / selected),
        'selected_validation_check_sha256': sha(folder / 'validation' / f'epoch_{best_epoch:03d}' / 'prop_check.json'),
        'selected_h200_by_source': best_check['h200_by_source'],
        'selected_h200_counts': best_check['h200_counts'],
        'terminal_checkpoint_sha256': sha(folder / 'terminal.pt'),
        'selected_ae_sha256': ae_receipt['selected_checkpoint_sha256'],
        'cache_receipt_sha256': sha(folder / 'cache' / 'receipt.json'),
        'cache_sha256': cache_receipt['cache_sha256'],
        'training_history_sha256': sha(folder / 'training_history.json'),
        'validation_history_sha256': sha(folder / 'validation_history.json'),
        'protocol_sha256': sha(CODE / 'protocol.json'), 'wall_seconds': time.monotonic()-started,
        'code_manifest_sha256': sha(CODE / 'manifest.json'),
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'final_test_used': False}
    atomic_json(folder / 'fit_completed.json', complete)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('ae','prop'))
    parser.add_argument('seed', type=int, choices=P['seeds'])
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    verify_frozen_code()
    raw_metadata = verify_inputs()
    if args.stage == 'ae':
        fit_ae(args.seed, raw_metadata)
    else:
        fit_prop(args.seed, raw_metadata)
