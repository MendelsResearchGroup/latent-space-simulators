"""Fresh positive-response low-T AE and two-frame phase-acceleration study."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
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
from torch.nn.utils.rnn import pad_sequence

import lss.data as data
from lss.dynamics.history_ablation import PhaseAccelerationPropagator


ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/lowt200_response_ood_v1'
P = json.loads((CODE / 'protocol.json').read_text())
SOURCES = tuple(P['sources'])
VAL_STARTS = tuple(np.rint(np.linspace(1,483,32)).astype(int).tolist())
SPLIT = json.loads((ROOT / P['split_manifest']).read_text())
COHORTS = {name: {source: SPLIT['splits'][source][name] for source in SOURCES}
           for name in ('train','validation','iid','ood')}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    pending.replace(path)


def write_torch(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    torch.save(value, pending)
    pending.replace(path)


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != path.resolve():
        raise ImportError(f'Wrong helper: {path}')
    return module


def helper_path(relative: str) -> Path:
    return CODE/relative if relative.startswith('src/') and (CODE/'src').exists() else ROOT/relative


for name, (relative, digest) in P['helpers'].items():
    if sha(helper_path(relative)) != digest:
        raise ValueError(f'Frozen helper changed: {name}')
sys.path[:0] = [str(ROOT / P['helpers'][name][0]).rsplit('/', 1)[0]
                for name in ('matched_common', 'matched_latent', 'base_ae')]
M = imported('ood_common', ROOT / P['helpers']['matched_common'][0])
L = imported('ood_latent', ROOT / P['helpers']['matched_latent'][0])
B = imported('ood_base_ae', ROOT / P['helpers']['base_ae'][0])
S = imported('ood_scoring', ROOT / P['helpers']['scoring'][0])
T = imported('ood_cohort_metric', ROOT / P['helpers']['cohort_metric'][0])
from legacy_graph_utils import directional_side_indices_from_box
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_autoencoder


def validate_protocol() -> None:
    if SOURCES != ('node_low', 'stiffness_low') or P['seeds'] != [123, 456]:
        raise ValueError('Source or seed identity changed')
    if sha(ROOT/P['split_manifest']) != P['split_manifest_sha256'] or \
            SPLIT['data_manifest_sha256'] != P['data_manifest_sha256'] or \
            SPLIT['split_seed'] != 20261026 or SPLIT['threshold'] != 0.1 or \
            SPLIT['candidate_ids_per_source'] != list(range(120)) or \
            sha(ROOT/P['cohort_inventory']) != SPLIT['cohort_inventory_sha256'] or \
            sha(ROOT/P['cohort_source']) != SPLIT['cohort_source_sha256']:
        raise ValueError('Frozen cohort provenance changed')
    with (ROOT/P['cohort_inventory']).open(newline='') as stream:
        inventory = {(r['source'],int(r['trajectory_id'])): r for r in csv.DictReader(stream)}
    if len(inventory) != 240:
        raise ValueError('Incomplete cohort inventory')
    for source in SOURCES:
        groups = [SPLIT['splits'][source][k] for k in
                  ('train','validation','iid','ood','threshold_equal','invalid')]
        if len(groups[0]) != 20 or len(groups[1]) != 10 or \
                any(len(g) != len(set(g)) for g in groups):
            raise ValueError(f'Bad cohorts: {source}')
        if sum(map(len,groups)) != 120 or set().union(*map(set,groups)) != set(range(120)):
            raise ValueError(f'Nonpartitioned cohort: {source}')
        if any(not 0 <= i < 120 for group in groups for i in group):
            raise ValueError(f'Reserved ID in cohort: {source}')
        for name, ids in SPLIT['splits'][source].items():
            for i in ids:
                row = inventory[(source,i)]
                p = float(row['p_ratio_h200'])
                valid = row['valid_h200'] == 'True'
                if row['cohort'] != name or (name in ('train','validation','iid') and
                    (not valid or not p > 0.1)) or (name == 'ood' and
                    (not valid or not p < 0.1)):
                    raise ValueError(f'Cohort response mismatch: {source}/{i}')
    if P['physical_estimator']['name'] != 'q0.1_fixed_boundary_frame_time_ols':
        raise ValueError('Unexpected physical estimator')


def input_rows() -> dict:
    manifest_path = ROOT / P['data_manifest']
    if sha(manifest_path) != P['data_manifest_sha256']:
        raise ValueError('Low-T data manifest changed')
    manifest = json.loads(manifest_path.read_text())
    if manifest['status'] != 'complete' or manifest['cached_prefix_frames'] != 500:
        raise ValueError('Incomplete low-T source')
    rows = {}
    with (ROOT/P['cohort_inventory']).open(newline='') as stream:
        inventory = {(r['source'],int(r['trajectory_id'])): r for r in csv.DictReader(stream)}
    for source in SOURCES:
        entry = manifest['datasets'][source]
        if len(entry['records']) != 120 or sha(Path(entry['manifest_path'])) != entry['manifest_sha256'] or \
                sha(Path(entry['recipe_path'])) != entry['recipe_sha256']:
            raise ValueError(f'Low-T source metadata changed: {source}')
        rows[source] = entry['records']
        for i, row in enumerate(rows[source]):
            if row['source_index'] != i or row['temperature_K'] != 1e-7:
                raise ValueError(f'Low-T source identity changed: {source}/{i}')
            if row['trajectory_sha256'] != inventory[(source,i)]['trajectory_sha256']:
                raise ValueError(f'Raw inventory hash mismatch: {source}/{i}')
    return rows


def load_sims(rows: dict, cohort: str, ids_by_source: dict) -> tuple[list, dict]:
    if cohort not in ('train', 'validation', 'iid', 'ood'):
        raise ValueError(cohort)
    simulations, hashes = [], {s: {} for s in SOURCES}
    if set(ids_by_source) != set(SOURCES) or any(
            not set(ids_by_source[s]).issubset(COHORTS[cohort][s]) for s in SOURCES):
        raise ValueError('Requested IDs outside declared cohort')
    with (ROOT/P['cohort_inventory']).open(newline='') as stream:
        inventory = {(r['source'],int(r['trajectory_id'])): r for r in csv.DictReader(stream)}
    for source in SOURCES:
        for network in ids_by_source[source]:
            row = rows[source][network]
            path = Path(row['trajectory_path'])
            if path.name != f'network_{network:05d}.pt' or path.parent != Path(P['source_directories'][source]) / 'trajectories':
                raise ValueError(f'Unexpected raw path: {source}/{network}')
            digest = sha(path)
            if digest != row['trajectory_sha256']:
                raise ValueError(f'Raw trajectory changed: {source}/{network}')
            frames = torch.load(path, map_location='cpu', weights_only=False)
            if not isinstance(frames, list) or len(frames) < 500:
                raise ValueError(f'Raw trajectory too short: {source}/{network}')
            sim = frames[:500]
            if any(int(g.time) != 200*t or int(g.source_index) != network or
                   int(g.thermal_seed) != row['thermal_seed'] or
                   float(g.temperature_K) != 1e-7 for t, g in enumerate(sim)):
                raise ValueError(f'Raw cadence/identity changed: {source}/{network}')
            for graph in sim:
                graph.source_sim_id = network
            data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
            data.normalize_dataset_coordinates(sim, mode='position_normalization', pos_dim=2)
            data.tag_simulation_source(sim, source)
            if cohort in ('train','validation'):
                prepared = M.prepare_record(sim)
                physical = M.physical_truth(prepared)
                sides = directional_side_indices_from_box(prepared['physical_reference'],quantile=.1)
                fit = T.frame_time_ols_p_ratio(physical,sides,frame_index=np.arange(201),
                    min_frames=8,min_axial_total_strain=1e-3)
                expected = float(inventory[(source,network)]['p_ratio_h200'])
                if not fit['valid'] or not fit['p_ratio'] > .1 or \
                        abs(fit['p_ratio']-expected) > 1e-5:
                    raise ValueError(f'Physical inversion/cohort parity changed: {source}/{network}: '
                                     f'{fit["p_ratio"]} vs {expected}')
            simulations.append(sim)
            hashes[source][str(network)] = digest
            del frames
    return simulations, hashes


def ae_model(norm: dict):
    model = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2,
        edge_feature_dim=4, reconstruction_dim=2,
        config=CanonicalDynamicsConfig(latent_dim=2))
    model.edge_mode = 'compact_stored'
    model.set_edge_normalization(norm['edge_mean'], norm['edge_std'],
                                 norm['ref_edge_mean'], norm['ref_edge_std'])
    return model


def norm_hash(norm: dict) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(norm.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def ae_validation(model, norm, sims, targets) -> tuple[float, dict]:
    model.eval()
    by_source = {}
    with torch.no_grad():
        for source in SOURCES:
            examples = [(i, t) for i, sim in enumerate(sims)
                        if sim[0].source_name == source for t in range(500)]
            total = 0.0
            for start in range(0, len(examples), 32):
                part = examples[start:start+32]
                prediction, batch, _ = B.forward_batch(model, norm, sims, part)
                total += float(B.batch_loss(prediction, batch, norm, targets, part)) * len(part)
            by_source[source] = total / len(examples)
    return float(np.mean(list(by_source.values()))), by_source


def fit_ae(seed: int, rows: dict):
    folder = OUT / f's{seed}' / 'ae'
    if folder.exists():
        raise FileExistsError(folder)
    started = time.monotonic()
    train, train_hashes = load_sims(rows, 'train', COHORTS['train'])
    val, val_hashes = load_sims(rows, 'validation', COHORTS['validation'])
    if len(train) != 40 or len(val) != sum(len(COHORTS['validation'][s]) for s in SOURCES):
        raise ValueError('Wrong AE cohort count')
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    norm = B.raw_normalizers(train, 499)
    model = ae_model(norm)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    train_targets = B.target_cache(train, 'raw', 499)
    val_targets = B.target_cache(val, 'raw', 499)
    examples = {source: [(i, t) for i, sim in enumerate(train)
                         if sim[0].source_name == source for t in range(500)] for source in SOURCES}
    folder.mkdir(parents=True)
    write_json(folder / 'raw_hashes.json', {'train': train_hashes, 'validation': val_hashes})
    history, best, best_epoch, steps = [], float('inf'), None, 0
    for epoch in range(101):
        if epoch:
            if epoch - 1 - best_epoch >= 20:
                break
            for source in SOURCES:
                random.shuffle(examples[source])
            model.train(); total = 0.0
            for start in range(0, 10000, 16):
                losses = [B.objective(model, norm, train, train_targets,
                    examples[source][start:start+16], target='raw') for source in SOURCES]
                loss = (losses[0] + losses[1]) / 2
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite AE loss')
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step(); steps += 1; total += float(loss.detach())
        score, source_scores = ae_validation(model, norm, val, val_targets)
        if not math.isfinite(score):
            raise FloatingPointError('Nonfinite AE validation loss')
        history.append({'epoch': epoch, 'train_loss': total/625 if epoch else None,
                        'validation_equal_source_mse': score,
                        'validation_by_source': source_scores, 'optimizer_steps': steps})
        write_json(folder / 'training_history.json', history)
        if score < best - 1e-8:
            best, best_epoch = score, epoch
            write_torch(folder / 'selected.pt', {'model_state_dict': copy.deepcopy(model.state_dict()),
                'normalizers': norm, 'latent_dim': 2, 'target': 'raw', 'seed': seed,
                'epoch': epoch, 'training_last_frame': 499,
                'selection': 'equal_source_normalized_coordinate_validation_mse'})
        print('AE', seed, epoch, score, best_epoch, flush=True)
    write_json(folder / 'fit_completed.json', {'status': 'completed', 'stage': 'ae',
        'seed': seed, 'job_id': os.environ.get('PBS_JOBID'), 'selected_epoch': best_epoch,
        'selected_validation_mse': best, 'optimizer_steps': steps,
        'selected_checkpoint_sha256': sha(folder / 'selected.pt'),
        'normalizers_sha256': norm_hash(norm), 'raw_hashes_sha256': sha(folder / 'raw_hashes.json'),
        'history_sha256': sha(folder / 'training_history.json'),
        'protocol_sha256': sha(CODE / 'protocol.json'),
        'code_manifest_sha256': sha(CODE / 'manifest.json'),
        'wall_seconds': time.monotonic()-started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def load_ae(seed: int):
    folder = OUT / f's{seed}' / 'ae'
    receipt = json.loads((folder / 'fit_completed.json').read_text())
    if receipt['seed'] != seed or receipt['protocol_sha256'] != sha(CODE / 'protocol.json') or \
            sha(folder / 'selected.pt') != receipt['selected_checkpoint_sha256']:
        raise ValueError('Selected AE receipt changed')
    bundle = torch.load(folder / 'selected.pt', map_location='cpu', weights_only=False)
    norm = bundle['normalizers']
    if bundle['epoch'] != receipt['selected_epoch'] or norm_hash(norm) != receipt['normalizers_sha256']:
        raise ValueError('Selected AE bundle changed')
    model = ae_model(norm)
    model.load_state_dict(bundle['model_state_dict'], strict=True)
    model.eval().requires_grad_(False)
    return model, norm, receipt


@torch.no_grad()
def encode_records(ae, norm, sims: list, *, all_frames: bool) -> list[dict]:
    records = []
    for sim in sims:
        record = M.prepare_record(sim)
        record['h0'] = L.static_reference(ae, norm, sim)
        times = list(range(500)) if all_frames else [0, 1]
        z = L.encode_times(ae, norm, sim, times)
        if z.shape != (len(times), 2) or record['h0'].shape[1] != 16:
            raise ValueError('AE latent/reference shape changed')
        records.append({'source': record['source'], 'trajectory_id': record['trajectory_id'],
                        'z': z, 'h0': record['h0'], 'record': record})
    return records


def latent_stats(train: list[dict]) -> dict:
    z = torch.cat([r['z'] for r in train])
    dz = torch.cat([r['z'][1:] - r['z'][:-1] for r in train])
    acceleration = torch.cat([r['z'][2:] - 2*r['z'][1:-1] + r['z'][:-2] for r in train])
    return {'z_mean': z.mean(0), 'z_std': z.std(0).clamp_min(1e-6),
            'dz_mean': dz.mean(0), 'dz_std': dz.std(0).clamp_min(1e-6),
            'acceleration_mean': acceleration.mean(0),
            'acceleration_std': acceleration.std(0).clamp_min(1e-6)}


def prop_batch(records: list[dict], examples: list[tuple[int, int]]):
    indices = [i for i, _ in examples]
    state = torch.stack([records[i]['z'][t-1:t+1] for i,t in examples])
    truth = torch.stack([records[i]['z'][t+1:t+17] for i,t in examples])
    tokens = pad_sequence([records[i]['h0'] for i in indices], batch_first=True)
    lengths = torch.tensor([len(records[i]['h0']) for i in indices])
    mask = torch.arange(tokens.shape[1])[None, :] >= lengths[:, None]
    if state.shape != (len(examples), 2, 2) or truth.shape != (len(examples), 16, 2):
        raise ValueError('Bad H16 prop window')
    return state, truth, tokens, mask


def prop_step(model, state, encoded, mask, stats):
    z0, z1 = state[:, 0], state[:, 1]
    velocity = z1 - z0
    phase = torch.cat(((z1 - stats['z_mean']) / stats['z_std'],
                       (velocity - stats['dz_mean']) / stats['dz_std']), dim=-1)
    out = model(phase, encoded, mask)
    following = z1 + velocity + stats['acceleration_mean'] + stats['acceleration_std']*out
    return following, torch.stack((z1, following), dim=1)


def prop_losses(model, records, examples, stats):
    state, truth, tokens, mask = prop_batch(records, examples)
    encoded = model.encode_tokens(tokens, mask)
    errors = []
    for k in range(16):
        following, state = prop_step(model, state, encoded, mask, stats)
        errors.append(((following - truth[:, k]) / stats['dz_std']).square().mean())
    return errors[0], torch.stack(errors).mean()


@torch.no_grad()
def latent_validation(model, records, stats):
    model.eval()
    result = {}
    for source in SOURCES:
        examples = [(i,t) for i,r in enumerate(records) if r['source'] == source
                    for t in VAL_STARTS]
        sums = [0.0, 0.0]
        for offset in range(0,len(examples),64):
            part = examples[offset:offset+64]
            one, h16 = prop_losses(model, records, part, stats)
            sums[0] += float(one)*len(part); sums[1] += float(h16)*len(part)
        result[source] = {'one_step': sums[0]/len(examples), 'h16': sums[1]/len(examples),
                          'windows': len(examples)}
    return result


@torch.no_grad()
def rollout_latents(model, records, stats):
    model.eval()
    paths = []
    for offset in range(0,len(records),24):
        part = records[offset:offset+24]
        tokens = pad_sequence([r['h0'] for r in part], batch_first=True)
        lengths = torch.tensor([len(r['h0']) for r in part])
        mask = torch.arange(tokens.shape[1])[None,:] >= lengths[:,None]
        encoded = model.encode_tokens(tokens, mask)
        state = torch.stack([r['z'][:2] for r in part])
        predicted = [state[:,0], state[:,1]]
        for _ in range(2,201):
            following, state = prop_step(model, state, encoded, mask, stats)
            predicted.append(following)
        full = torch.stack(predicted, dim=1)
        paths.extend(full[i].detach().cpu() for i in range(len(part)))
    return paths


@torch.no_grad()
def physical_paths(records, ae, norm, model, stats, *, mode: str):
    if mode == 'rollout':
        latent_paths = rollout_latents(model, records, stats)
    elif mode == 'ae':
        latent_paths = [r['z'][:201] for r in records]
    else:
        raise ValueError(mode)
    paths = []
    for item, z in zip(records, latent_paths, strict=True):
        record = item['record']
        decoded = L.decode_many(ae, norm, record, z)
        if mode == 'rollout':
            decoded[:2] = record['positions'][:2]
        truth = M.physical_truth(record)
        predicted = M.physical_xy(record, decoded)
        if mode == 'rollout':
            predicted[:2] = truth[:2]
        paths.append((record, truth, predicted))
    return paths


def score_paths(paths, horizons):
    entries = []
    for record, truth, prediction in paths:
        if truth.shape != prediction.shape or truth.shape[0] != 201:
            raise ValueError('Physical path shape changed')
        sides = directional_side_indices_from_box(record['physical_reference'],quantile=.1)
        for h in horizons:
            kw = {'frame_index':np.arange(h+1),'min_frames':8,
                  'min_axial_total_strain':1e-3}
            actual = T.frame_time_ols_p_ratio(truth[:h+1],sides,**kw)
            estimated = T.frame_time_ols_p_ratio(prediction[:h+1],sides,**kw)
            entries.append({'source':record['source'],'trajectory_id':record['trajectory_id'],
                'horizon':h,'true_p_ratio':actual['p_ratio'],
                'pred_p_ratio':estimated['p_ratio'],'true_valid':actual['valid'],
                'pred_valid':estimated['valid'],
                'true_axial_span':actual['fitted_axial_total_strain'],
                'pred_axial_span':estimated['fitted_axial_total_strain'],
                'true_valid_frames':actual['valid_frames'],
                'pred_valid_frames':estimated['valid_frames']})
    rows = pd.DataFrame(entries).sort_values(['source','trajectory_id','horizon'])
    summary = summarize_rows(rows)
    expected = {(r['source'],r['trajectory_id'],h) for r,_,_ in paths for h in horizons}
    if len(rows) != len(expected) or set(zip(rows.source,rows.trajectory_id,rows.horizon)) != expected:
        raise ValueError('Physical score identities changed')
    return rows, summary


def summarize_rows(rows):
    summaries = []
    for (source,h),group in rows.groupby(['source','horizon'],sort=True):
        result = S.scalar_prediction_metrics(group.true_p_ratio,group.pred_p_ratio)
        valid = group.true_valid.astype(bool) & group.pred_valid.astype(bool)
        summaries.append({'source':source,'horizon':h,'p_ratio_r2':result['p_ratio_r2'],
            'p_ratio_mae':result['mae'],'valid':result['valid'],'total':result['total'],
            'true_valid':result['true_valid'],'pred_nonfinite':result['pred_nonfinite'],
            'sign_correct':int(((np.sign(group.true_p_ratio) == np.sign(group.pred_p_ratio)) & valid).sum()),
            'sign_total':int(valid.sum())})
    summary = pd.DataFrame(summaries)
    return summary


def validation_check(model, records, stats, ae, norm, folder, epoch):
    paths = physical_paths(records, ae, norm, model, stats, mode='rollout')
    rows, summary = score_paths(paths, [200])
    target = folder / 'validation' / f'epoch_{epoch:03d}'
    if target.exists():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    rows.to_csv(target/'per_network.csv', index=False)
    summary.to_csv(target/'summary.csv', index=False)
    scores, counts = {}, {}
    for source in SOURCES:
        group = rows[rows.source == source]
        item = summary[summary.source == source]
        if len(group) != len(COHORTS['validation'][source]) or len(item) != 1:
            raise ValueError('Validation cohort identity changed')
        counts[source] = {'total': len(group), 'true_valid': int(group.true_valid.sum()),
                          'pred_valid': int(group.pred_valid.sum()), 'valid': int(item.iloc[0].valid),
                          'position_finite': sum(bool(np.isfinite(pred).all()) for rec,truth,pred in paths
                                                 if rec['source'] == source)}
        scores[source] = float(item.iloc[0].p_ratio_r2)
    eligible = all(all(counts[source][key] == counts[source]['total']
                       for key in ('true_valid','pred_valid','valid','position_finite')) and
                   math.isfinite(scores[source]) for source in SOURCES)
    result = {'epoch': epoch, 'eligible': eligible,
              'equal_source_h200_r2': float(np.mean(list(scores.values()))) if eligible else None,
              'source_h200_r2': {s: scores[s] if math.isfinite(scores[s]) else None for s in SOURCES},
              'source_counts': counts, 'rows_sha256': sha(target/'per_network.csv'),
              'summary_sha256': sha(target/'summary.csv')}
    write_json(target/'check.json', result)
    return result


def save_prop_recovery(folder, epoch, model, optimizer, scheduler, examples, history,
                       checks, best_epoch, best_score, nonimproving):
    write_json(folder/'training_history.json', history)
    write_json(folder/'validation_history.json', checks)
    write_torch(folder/'recovery.pt', {'epoch': epoch, 'model': model.state_dict(),
        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
        'examples': examples, 'history': history, 'checks': checks,
        'best_epoch': best_epoch, 'best_score': best_score,
        'nonimproving_checks': nonimproving,
        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        'torch_rng': torch.get_rng_state(),
        'selected_sha256': sha(folder/'selected.pt') if best_epoch is not None else None,
        'history_sha256': sha(folder/'training_history.json'),
        'validation_sha256': sha(folder/'validation_history.json'),
        'protocol_sha256': sha(CODE/'protocol.json'),
        'code_manifest_sha256': sha(CODE/'manifest.json')})


def fit_prop(seed: int, rows: dict):
    folder = OUT/f's{seed}'/'prop'
    if (folder/'fit_completed.json').exists():
        raise FileExistsError(folder/'fit_completed.json')
    started = time.monotonic()
    ae, norm, ae_receipt = load_ae(seed)
    train_sims, train_hashes = load_sims(rows, 'train', COHORTS['train'])
    val_sims, val_hashes = load_sims(rows, 'validation', COHORTS['validation'])
    train = encode_records(ae, norm, train_sims, all_frames=True)
    val = encode_records(ae, norm, val_sims, all_frames=True)
    del train_sims, val_sims
    stats = latent_stats(train)
    examples = [(i,t) for i in range(len(train)) for t in range(1,484)]
    if len(examples) != 40*483:
        raise ValueError('Training window count changed')
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = PhaseAccelerationPropagator()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
        factor=.5, patience=2, threshold=1e-4, threshold_mode='abs', min_lr=1e-6)
    folder.mkdir(parents=True, exist_ok=True)
    raw_receipt = folder/'raw_hashes.json'
    if raw_receipt.exists():
        if json.loads(raw_receipt.read_text()) != {'train':train_hashes,'validation':val_hashes}:
            raise ValueError('Prop input identities changed')
    else:
        write_json(raw_receipt, {'train':train_hashes,'validation':val_hashes})
    recovery = folder/'recovery.pt'
    if recovery.exists():
        state = torch.load(recovery, map_location='cpu', weights_only=False)
        if state['protocol_sha256'] != sha(CODE/'protocol.json') or \
                state['code_manifest_sha256'] != sha(CODE/'manifest.json') or \
                state['history_sha256'] != sha(folder/'training_history.json') or \
                state['validation_sha256'] != sha(folder/'validation_history.json') or \
                (state['selected_sha256'] and state['selected_sha256'] != sha(folder/'selected.pt')):
            raise ValueError('Prop recovery mismatch')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        examples = state['examples']; history = state['history']; checks = state['checks']
        best_epoch, best_score = state['best_epoch'], state['best_score']
        nonimproving, completed = state['nonimproving_checks'], state['epoch']
    else:
        if set(x.name for x in folder.iterdir()) != {'raw_hashes.json'}:
            raise FileExistsError('Unrecognized partial prop output')
        first_loss = latent_validation(model,val,stats)
        first = validation_check(model,val,stats,ae,norm,folder,0)
        first['latent_validation'] = first_loss
        checks = [first]
        history = [{'epoch':0,'train_h16_mse':None,'optimizer_steps':0,
                    'validation_latent':first_loss,'validation_physical':first,
                    'lr':1e-4}]
        best_epoch, best_score, nonimproving = None, None, 0
        if first['eligible']:
            best_epoch, best_score = 0, first['equal_source_h200_r2']
            write_torch(folder/'selected.pt', {'model_state_dict':copy.deepcopy(model.state_dict()),
                'stats':stats,'seed':seed,'epoch':0,'optimizer_steps':0,
                'selected_ae_sha256':ae_receipt['selected_checkpoint_sha256'],
                'selection':'response_informed_validation_equal_source_h200_p_ratio_r2',
                'selection_score':best_score})
            scheduler.step(best_score)
        save_prop_recovery(folder,0,model,optimizer,scheduler,examples,history,
                           checks,best_epoch,best_score,nonimproving)
        completed = 0
    steps = history[-1]['optimizer_steps']
    termination = 'maximum_epochs'
    for epoch in range(completed+1,201):
        if best_epoch is not None and epoch-1-best_epoch >= 20:
            termination = 'patience20_completed_epochs'; break
        random.shuffle(examples)
        model.train(); total = 0.0
        for offset in range(0,len(examples),64):
            part = examples[offset:offset+64]
            _, loss = prop_losses(model,train,part,stats)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite H16 latent loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step(); steps += 1; total += float(loss.detach())*len(part)
        latent = latent_validation(model,val,stats)
        check = None
        if epoch % 2 == 0:
            check = validation_check(model,val,stats,ae,norm,folder,epoch)
            check['latent_validation'] = latent
            checks.append(check)
            if check['eligible'] and (best_score is None or
                                      check['equal_source_h200_r2'] > best_score+1e-4):
                best_epoch, best_score, nonimproving = epoch, check['equal_source_h200_r2'], 0
                write_torch(folder/'selected.pt', {'model_state_dict':copy.deepcopy(model.state_dict()),
                    'stats':stats,'seed':seed,'epoch':epoch,'optimizer_steps':steps,
                    'selected_ae_sha256':ae_receipt['selected_checkpoint_sha256'],
                    'selection':'response_informed_validation_equal_source_h200_p_ratio_r2',
                    'selection_score':best_score})
            else:
                nonimproving += 1
            if best_epoch is not None:
                scheduler.step(check['equal_source_h200_r2'] if check['eligible'] else -1e12)
        history.append({'epoch':epoch,'train_h16_mse':total/len(examples),
                        'optimizer_steps':steps,'validation_latent':latent,
                        'validation_physical':check,'lr':optimizer.param_groups[0]['lr']})
        save_prop_recovery(folder,epoch,model,optimizer,scheduler,examples,history,
                           checks,best_epoch,best_score,nonimproving)
        print('PROP',seed,epoch,best_epoch,best_score,flush=True)
    if best_epoch is None:
        raise ValueError('No eligible validation checkpoint; explicit fit failure')
    selected_check = folder/'validation'/f'epoch_{best_epoch:03d}'/'check.json'
    write_json(folder/'fit_completed.json', {'status':'completed','stage':'prop',
        'seed':seed,'job_id':os.environ.get('PBS_JOBID'),'completed_epoch':history[-1]['epoch'],
        'termination':termination,'selected_epoch':best_epoch,'selected_validation_r2':best_score,
        'selected_checkpoint_sha256':sha(folder/'selected.pt'),
        'selected_validation_check_sha256':sha(selected_check),
        'selected_ae_sha256':ae_receipt['selected_checkpoint_sha256'],
        'optimizer_steps':steps,'train_windows_per_epoch':len(examples),
        'raw_hashes_sha256':sha(raw_receipt),'history_sha256':sha(folder/'training_history.json'),
        'validation_history_sha256':sha(folder/'validation_history.json'),
        'protocol_sha256':sha(CODE/'protocol.json'),
        'code_manifest_sha256':sha(CODE/'manifest.json'),
        'wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def score_frozen(seed: int, rows: dict):
    folder = OUT/f's{seed}'/'score'
    if folder.exists():
        raise FileExistsError(folder)
    ae, norm, ae_receipt = load_ae(seed)
    prop_folder = OUT/f's{seed}'/'prop'
    receipt = json.loads((prop_folder/'fit_completed.json').read_text())
    if receipt['status'] != 'completed' or receipt['seed'] != seed or \
            receipt['selected_ae_sha256'] != ae_receipt['selected_checkpoint_sha256'] or \
            sha(prop_folder/'selected.pt') != receipt['selected_checkpoint_sha256']:
        raise ValueError('Prop not frozen or receipt changed')
    bundle = torch.load(prop_folder/'selected.pt',map_location='cpu',weights_only=False)
    if bundle['epoch'] != receipt['selected_epoch'] or \
            bundle['selected_ae_sha256'] != receipt['selected_ae_sha256']:
        raise ValueError('Selected prop bundle changed')
    model = PhaseAccelerationPropagator()
    model.load_state_dict(bundle['model_state_dict'],strict=True)
    model.eval().requires_grad_(False)
    folder.mkdir(parents=True)
    outputs = {}
    for cohort in ('validation','iid','ood'):
        cohort_dir = folder/cohort
        cohort_dir.mkdir()
        hashes = {source:{} for source in SOURCES}
        collected = {'ae':[],'rollout':[]}
        for source in SOURCES:
            ids = COHORTS[cohort][source]
            for offset in range(0,len(ids),8):
                subset = {s:(ids[offset:offset+8] if s==source else []) for s in SOURCES}
                sims, batch_hashes = load_sims(rows,cohort,subset)
                hashes[source].update(batch_hashes[source])
                records = encode_records(ae,norm,sims,all_frames=True)
                del sims
                for mode in ('ae','rollout'):
                    paths = physical_paths(records,ae,norm,model,bundle['stats'],mode=mode)
                    network_rows, _ = score_paths(paths,P['horizons'])
                    collected[mode].append(network_rows)
                del records
        write_json(cohort_dir/'raw_hashes.json',hashes)
        outputs[cohort] = {}
        for mode in ('ae','rollout'):
            per_network = pd.concat(collected[mode],ignore_index=True).sort_values(
                ['source','trajectory_id','horizon'])
            expected = {(s,i,h) for s in SOURCES for i in COHORTS[cohort][s]
                        for h in P['horizons']}
            if len(per_network)!=len(expected) or \
                    set(zip(per_network.source,per_network.trajectory_id,per_network.horizon))!=expected:
                raise ValueError(f'Incomplete frozen score: {cohort}/{mode}')
            summary = summarize_rows(per_network)
            per_network.to_csv(cohort_dir/f'{mode}_per_network.csv',index=False)
            summary.to_csv(cohort_dir/f'{mode}_source_horizon.csv',index=False)
            outputs[cohort][mode] = {'per_network_sha256':sha(cohort_dir/f'{mode}_per_network.csv'),
                                     'source_horizon_sha256':sha(cohort_dir/f'{mode}_source_horizon.csv')}
    write_json(folder/'completed.json',{'status':'completed','seed':seed,
        'job_id':os.environ.get('PBS_JOBID'),'selected_ae_sha256':ae_receipt['selected_checkpoint_sha256'],
        'selected_prop_sha256':receipt['selected_checkpoint_sha256'],
        'protocol_sha256':sha(CODE/'protocol.json'),
        'code_manifest_sha256':sha(CODE/'manifest.json'),'outputs':outputs,
        'reserved_ids_used':False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('ae','prop','score'))
    parser.add_argument('seed',type=int,choices=P['seeds'])
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    validate_protocol()
    manifest = json.loads((CODE/'manifest.json').read_text())
    for name, digest in manifest.items():
        if sha(CODE/name) != digest:
            raise ValueError(f'Frozen code changed: {name}')
    for name, digest in json.loads((CODE/'source_manifest.json').read_text()).items():
        if sha(CODE/name) != digest:
            raise ValueError(f'Frozen source changed: {name}')
    rows = input_rows()
    if args.stage == 'ae':
        fit_ae(args.seed,rows)
    elif args.stage == 'prop':
        fit_prop(args.seed,rows)
    else:
        score_frozen(args.seed,rows)


if __name__ == '__main__':
    main()
