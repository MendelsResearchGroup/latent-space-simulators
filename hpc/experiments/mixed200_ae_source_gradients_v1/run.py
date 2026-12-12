"""Matched equal-source and PCGrad warm AE fits; one arm/order seed per PBS job."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lss.dynamics._compat import training as frozen_training

import evaluate as E  # Frozen checkpoint-validation evaluator and linked helpers.

ROOT = Path('/rg/mendels_prj/alexander.z/latent-space-simulators')
CODE = Path(__file__).resolve().parent
P = json.loads((CODE / 'protocol.json').read_text())
SOURCES = tuple(P['source_order'])
HORIZONS = tuple(P['validation_horizons'])


def pcgrad_function():
    path = ROOT / P['training_helper']
    if Path(frozen_training.__file__).resolve() != path or E.sha(path) != P['training_helper_sha256']:
        raise ValueError('Wrong frozen PCGrad implementation')
    return frozen_training._pcgrad_combined_gradients


def atomic_save(path: Path, item) -> None:
    temp = path.with_suffix(path.suffix + '.pending')
    torch.save(item, temp)
    temp.replace(path)


def atomic_json(path: Path, item: dict) -> None:
    temp = path.with_suffix(path.suffix + '.pending')
    temp.write_text(json.dumps(item, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def load_source_ids(manifest: dict, first: int, last: int):
    """Generalize the frozen validation loader to explicit manifest IDs."""
    simulations, hashes = [], {}
    for source in SOURCES:
        hashes[source] = {}
        for network in range(first, last + 1):
            row = manifest['datasets'][source]['records'][network]
            if int(row['source_index']) != network:
                raise ValueError(f'Raw manifest ID mismatch: {source}/{network}')
            path = Path(row['trajectory_path'])
            actual = E.sha(path)
            if actual != row['trajectory_sha256']:
                raise ValueError(f'Raw trajectory changed: {source}/{network}')
            frames = torch.load(path, map_location='cpu', weights_only=False)
            if not isinstance(frames, list) or len(frames) != 1500:
                raise ValueError(f'Raw trajectory length changed: {source}/{network}')
            sim = frames[:500]
            if any(int(graph.time) != 200 * frame for frame, graph in enumerate(sim)):
                raise ValueError(f'Raw cadence changed: {source}/{network}')
            for graph in sim:
                graph.source_sim_id = network
            E.repository_data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
            E.repository_data.normalize_dataset_coordinates(
                sim, mode='position_normalization', pos_dim=2)
            E.repository_data.tag_simulation_source(sim, source)
            if int(sim[0].source_sim_id) != network or str(sim[0].source_name) != source:
                raise ValueError(f'Normalized identity changed: {source}/{network}')
            simulations.append(sim)
            hashes[source][str(network)] = actual
            del frames
    return simulations, hashes


@torch.no_grad()
def validation(model, norm, simulations, baseline_rows, folder: Path, epoch: int):
    model.eval()
    paths, coordinate = [], {source: [] for source in SOURCES}
    for sim in simulations:
        record = E.M.prepare_record(sim)
        record['positions'] = record['positions'][:201]
        record['h0'] = E.L.static_reference(model, norm, sim)
        z = E.L.encode_times(model, norm, sim, list(range(201)))
        recon = E.L.decode_many(model, norm, record, z)
        truth = record['positions']
        scale = (truth[0].amax(0) - truth[0].amin(0)).clamp_min(1e-6)
        standardized_error = ((recon - truth) / scale / norm['target_std']).square().mean(-1)
        coordinate[record['source']].append(float(standardized_error.mean()))
        paths.append((record, E.M.physical_truth(record), E.M.physical_xy(record, recon)))
    rows, summary = E.score_physical_paths(paths, HORIZONS)
    E.check_truth(rows, baseline_rows)
    rows.to_csv(folder / f'validation_epoch_{epoch:03d}_per_network.csv', index=False)
    summary.to_csv(folder / f'validation_epoch_{epoch:03d}_source_horizon.csv', index=False)
    score_by_source, eligibility, validity_by_source = {}, {}, {}
    for source in SOURCES:
        entry = summary[(summary.source == source) & (summary.horizon == 200)].iloc[0]
        matching = rows[(rows.source == source) & (rows.horizon == 200)]
        eligible = (len(matching) == 40 and int(entry.total) == 40
                    and int(entry.true_valid) == 40 and int(entry.valid) == 40
                    and bool(matching.pred_valid.astype(bool).all())
                    and np.isfinite(float(entry.p_ratio_r2)))
        eligibility[source] = bool(eligible)
        score_by_source[source] = float(entry.p_ratio_r2)
        validity_by_source[source] = {'true_valid': int(entry.true_valid),
            'pred_valid': int(matching.pred_valid.astype(bool).sum()),
            'valid': int(entry.valid), 'total': int(entry.total)}
    result = {'epoch': epoch, 'eligible': all(eligibility.values()),
              'eligible_by_source': eligibility, 'h200_r2': score_by_source,
              'h200_counts': validity_by_source,
              'mean_h200_r2': float(np.mean(list(score_by_source.values()))) if all(eligibility.values()) else None,
              'raw_coordinate_mse_by_source': {s: float(np.mean(v)) for s, v in coordinate.items()},
              'source_horizon_sha256': E.sha(folder / f'validation_epoch_{epoch:03d}_source_horizon.csv'),
              'per_network_sha256': E.sha(folder / f'validation_epoch_{epoch:03d}_per_network.csv')}
    atomic_json(folder / f'validation_epoch_{epoch:03d}.json', result)
    return result


def gradient_diagnostic(losses, parameters):
    vectors = []
    for loss in losses.values():
        grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        vectors.append([g.detach() if g is not None else torch.zeros_like(p)
                        for g, p in zip(grads, parameters)])
    dot = sum(float((a * b).sum()) for a, b in zip(*vectors))
    norms = [math.sqrt(sum(float(g.square().sum()) for g in vec)) for vec in vectors]
    return {'source_gradient_norms': dict(zip(SOURCES, norms)),
            'source_gradient_cosine': dot / (norms[0] * norms[1]) if all(n > 0 for n in norms) else None,
            'sampled_first_batch_only': True}


def checkpoint(model, norm, seed, training_epoch, best_epoch, best_score, best_record_sha256):
    return {'model_state_dict': copy.deepcopy(model.state_dict()),
            'normalizers': {name: tensor.cpu().clone() for name, tensor in norm.items()},
            'latent_dim': 2, 'target': 'raw', 'seed': 123, 'order_seed': seed,
            'training_epoch': training_epoch, 'response_best_epoch': best_epoch,
            'response_best_validation_mean_h200_r2': best_score,
            'response_best_validation_record_sha256': best_record_sha256,
            'training_last_frame': 499, 'source': P['study']}


def main(arm: str, seed: int):
    torch.set_num_threads(8)
    start = time.monotonic()
    folder = ROOT / 'notebooks/results/mixed200_ae_source_gradients_v1' / f'{arm}_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'completed.json').exists():
        raise FileExistsError('Arm already completed')
    manifest, frozen = E.verify_inputs()
    if E.sha(ROOT / P['initial_checkpoint']) != P['initial_checkpoint_sha256']:
        raise ValueError('Warm checkpoint changed')
    if E.sha(ROOT / P['frozen_evaluator']) != P['frozen_evaluator_sha256'] or \
            E.sha(ROOT / P['frozen_evaluator_protocol']) != P['frozen_evaluator_protocol_sha256']:
        raise ValueError('Frozen evaluator changed')
    pcgrad = pcgrad_function()
    train, train_hashes = load_source_ids(manifest, 0, 59)
    val, val_hashes = load_source_ids(manifest, 60, 99)
    if len(train) != 120 or len(val) != 80:
        raise ValueError('Unexpected train/validation count')
    atomic_json(folder / 'raw_trajectory_hashes.json', {'train': train_hashes, 'validation': val_hashes})
    targets = E.D.C.BASE.target_cache(train, 'raw', 499)
    model, norm = E.D.load_ae(ROOT / P['initial_checkpoint'], 2)
    if E.norm_sha(norm) != P['frozen_normalizer_sha256']:
        raise ValueError('Warm AE normalizers changed')
    model.requires_grad_(True)
    parameters = list(model.parameters())
    optimizer = torch.optim.Adam(parameters, lr=1e-5, weight_decay=1e-5)
    baseline_rows = pd.read_csv(ROOT / E.PROTOCOL['frozen_inputs']['baseline_ae_rows']['path'])
    state_path = folder / 'recovery.pt'
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['arm'] != arm or state['order_seed'] != seed or state['protocol_sha256'] != E.sha(CODE / 'protocol.json'):
            raise ValueError('Recovery identity mismatch')
        selected_checkpoint_file = state['selected_checkpoint_file']
        if E.sha(folder / selected_checkpoint_file) != state['selected_checkpoint_sha256']:
            raise ValueError('Selected checkpoint changed during recovery')
        best_record_path = folder / f"validation_epoch_{state['best_epoch']:03d}.json"
        if E.sha(best_record_path) != state['best_validation_record_sha256']:
            raise ValueError('Selected validation record changed during recovery')
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        torch.set_rng_state(state['torch_rng_state'])
        random.setstate(state['python_rng_state'])
        np.random.set_state(state['numpy_rng_state'])
        epoch0, best_epoch, best_score = state['completed_epoch'], state['best_epoch'], state['best_score']
        no_improve_checks, steps, history = state['no_improve_checks'], state['optimizer_steps'], state['history']
        best_record_sha = state['best_validation_record_sha256']
    else:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        epoch0, best_epoch, no_improve_checks, steps, history = 0, 0, 0, 0, []
        initial = validation(model, norm, val, baseline_rows, folder, 0)
        if not initial['eligible']:
            raise ValueError('Initial warm AE failed physical validity gate')
        old = pd.read_csv(ROOT / E.PROTOCOL['frozen_inputs']['baseline_ae_summary']['path'])
        for source in SOURCES:
            expected = float(old[(old.source == source) & (old.horizon == 200)].iloc[0].p_ratio_r2)
            if abs(initial['h200_r2'][source] - expected) > 1e-5:
                raise ValueError(f'Epoch0 physical replay changed: {source}')
        best_score = initial['mean_h200_r2']
        best_record_sha = E.sha(folder / 'validation_epoch_000.json')
        selected_checkpoint_file = 'selected_epoch_000.pt'
        atomic_save(folder / selected_checkpoint_file,
                    checkpoint(model, norm, seed, 0, 0, best_score, best_record_sha))
        history.append({'epoch': 0, 'steps': 0, **initial, 'lr': 1e-5})
        atomic_json(folder / 'history.json', {'rows': history})
    for epoch in range(epoch0 + 1, 101):
        if epoch - 1 - best_epoch >= 20:
            break
        model.train()
        source_rows = {}
        for source_index, source in enumerate(SOURCES):
            rows = [(i, t) for i in range(source_index * 60, (source_index + 1) * 60) for t in range(500)]
            # Independent deterministic source permutations, identical across arms.
            random.Random(seed * 1000003 + 2 * epoch + source_index).shuffle(rows)
            source_rows[source] = rows
        digest = hashlib.sha256()
        for source in SOURCES:
            for i, t in source_rows[source]:
                digest.update(i.to_bytes(2, 'little') + t.to_bytes(2, 'little'))
        total_loss = {source: 0.0 for source in SOURCES}
        sampled = None
        for batch in range(1875):
            losses = {source: E.D.C.BASE.objective(model, norm, train, targets,
                      source_rows[source][batch * 16:(batch + 1) * 16], target='raw')
                      for source in SOURCES}
            if not all(bool(torch.isfinite(loss)) for loss in losses.values()):
                raise FloatingPointError(f'Nonfinite source loss at epoch {epoch}, batch {batch}')
            if batch == 0:
                sampled = gradient_diagnostic(losses, parameters)
            optimizer.zero_grad(set_to_none=True)
            if arm == 'mean':
                (sum(losses.values()) / 2).backward()
            else:
                adjusted = pcgrad(losses, parameters)
                for parameter, gradient in zip(parameters, adjusted):
                    parameter.grad = gradient
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            for source in SOURCES:
                total_loss[source] += float(losses[source].detach())
        checked = epoch % 2 == 0
        assessed = validation(model, norm, val, baseline_rows, folder, epoch) if checked else None
        if assessed is not None:
            if assessed['eligible'] and assessed['mean_h200_r2'] > best_score + 1e-4:
                best_epoch, best_score, no_improve_checks = epoch, assessed['mean_h200_r2'], 0
                best_record_sha = E.sha(folder / f'validation_epoch_{epoch:03d}.json')
                selected_checkpoint_file = f'selected_epoch_{epoch:03d}.pt'
                atomic_save(folder / selected_checkpoint_file, checkpoint(
                    model, norm, seed, epoch, best_epoch, best_score, best_record_sha))
            else:
                no_improve_checks += 1
                if no_improve_checks >= 6:
                    for group in optimizer.param_groups:
                        group['lr'] = max(1e-6, group['lr'] * .5)
                    no_improve_checks = 0
        row = {'epoch': epoch, 'steps': steps, 'order_sha256': digest.hexdigest(),
               'train_raw_mse_by_source': {s: total_loss[s] / 1875 for s in SOURCES},
               'sampled_gradient': sampled, 'lr': optimizer.param_groups[0]['lr'],
               'validation': assessed, 'best_epoch': best_epoch, 'best_score': best_score}
        history.append(row)
        atomic_json(folder / 'history.json', {'rows': history})
        atomic_save(state_path, {'arm': arm, 'order_seed': seed,
            'protocol_sha256': E.sha(CODE / 'protocol.json'), 'completed_epoch': epoch,
            'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
            'torch_rng_state': torch.get_rng_state(), 'python_rng_state': random.getstate(),
            'numpy_rng_state': np.random.get_state(), 'best_epoch': best_epoch,
            'best_score': best_score, 'no_improve_checks': no_improve_checks,
            'optimizer_steps': steps, 'history': history,
            'selected_checkpoint_file': selected_checkpoint_file,
            'selected_checkpoint_sha256': E.sha(folder / selected_checkpoint_file),
            'best_validation_record_sha256': best_record_sha})
        print('EPOCH', arm, seed, epoch, steps, best_epoch, best_score, flush=True)
    completed_epoch = history[-1]['epoch']
    termination_reason = ('validation_patience_20' if completed_epoch - best_epoch >= 20
                          else 'max_100_epochs')
    selected_temp = folder / 'selected_ae.pt.pending'
    shutil.copyfile(folder / selected_checkpoint_file, selected_temp)
    selected_temp.replace(folder / 'selected_ae.pt')
    atomic_save(folder / 'terminal_ae.pt', checkpoint(
        model, norm, seed, completed_epoch, best_epoch, best_score, best_record_sha))
    selected_record_path = folder / f'validation_epoch_{best_epoch:03d}.json'
    selected_record = json.loads(selected_record_path.read_text())
    if E.norm_sha(norm) != P['frozen_normalizer_sha256']:
        raise ValueError('Frozen AE normalizers changed before completion')
    receipt = {'status': 'completed', 'arm': arm, 'order_seed': seed, 'job_id': os.environ.get('PBS_JOBID'),
               'completed_epoch': completed_epoch, 'termination_reason': termination_reason,
               'optimizer_steps': steps, 'best_epoch': best_epoch,
               'best_validation_mean_h200_r2': best_score, 'selected_ae_sha256': E.sha(folder / 'selected_ae.pt'),
               'terminal_ae_sha256': E.sha(folder / 'terminal_ae.pt'),
               'protocol_sha256': E.sha(CODE / 'protocol.json'),
               'code_manifest_sha256': E.sha(CODE / 'manifest.json'),
               'raw_trajectory_hash_receipt_sha256': E.sha(folder / 'raw_trajectory_hashes.json'),
               'history_sha256': E.sha(folder / 'history.json'),
               'selected_validation_record': selected_record_path.name,
               'selected_validation_record_sha256': E.sha(selected_record_path),
               'selected_validation_h200_r2': selected_record['h200_r2'],
               'selected_validation_h200_counts': selected_record['h200_counts'],
               'frozen_normalizer_sha256': E.norm_sha(norm),
               'frozen_inputs_sha256': frozen,
               'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'wall_seconds': time.monotonic() - start}
    atomic_json(folder / 'completed.json', receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=P['arms'])
    parser.add_argument('order_seed', type=int, choices=P['order_seeds'])
    args = parser.parse_args()
    main(args.arm, args.order_seed)
