"""Frozen-AE60 full-200 decoded normalized-position propagator fine-tuning."""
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
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common as M
import latent as L
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mixed200_reduced_decoded_position_finetune'
PROTOCOL = json.loads((CODE / 'protocol.json').read_text())
SOURCES = PROTOCOL['sources']
LOSS_FRAMES = (20, 50, 100, 150, 200)


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = imported('decoded_position_frozen_full200', ROOT / PROTOCOL['frozen_helpers']['full200_run'])
D = imported('decoded_position_frozen_dimension', ROOT / PROTOCOL['frozen_helpers']['dimension_run'])
C, P = D.C, D.P
assert LOSS_FRAMES == R.LOSS_FRAMES and (50, 100, 200) == R.VAL_FRAMES


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs():
    for label in ('frozen_ae', 'warmstart_prop', 'warmstart_autonomous_summary',
                  'data_manifest', 'split'):
        assert M.sha(ROOT / PROTOCOL[label]) == PROTOCOL[label + '_sha256'], label
    helper = PROTOCOL['frozen_helpers']
    for label in ('full200_run', 'dimension_run', 'count_run', 'prop_run',
                  'matched_common', 'matched_latent'):
        assert M.sha(ROOT / helper[label]) == helper[label + '_sha256'], label
    assert M.sha(ROOT / PROTOCOL['ae_reconstruction'] / 'source_horizon_summary.csv') == PROTOCOL['ae_reconstruction_summary_sha256']
    cache = ROOT / PROTOCOL['validation_cache']
    assert M.sha(cache / 'receipt.json') == PROTOCOL['validation_cache_receipt_sha256']
    assert M.sha(cache / 'validation.pt') == PROTOCOL['validation_cache_sha256']
    receipt = json.loads((cache / 'receipt.json').read_text())
    assert receipt['status'] == 'completed' and receipt['ae_sha256'] == PROTOCOL['frozen_ae_sha256']
    assert receipt['files_sha256']['validation'] == PROTOCOL['validation_cache_sha256']
    assert receipt['validation_ids'] == list(range(60, 80))
    assert receipt['validation_frames_encoded'] == [0, 1]
    manifest = json.loads((ROOT / PROTOCOL['data_manifest']).read_text())
    split = json.loads((ROOT / PROTOCOL['split']).read_text())
    assert manifest['status'] == 'complete' and split['sources'] == SOURCES
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    assert split['reserved_final_ids_start'] == 120
    for source in SOURCES:
        item = manifest['datasets'][source]
        assert M.sha(Path(item['cache_path'])) == item['cache_sha256']
    ae, norm = D.load_ae(ROOT / PROTOCOL['frozen_ae'], 2)
    ae.eval().requires_grad_(False)
    bundle = torch.load(ROOT / PROTOCOL['warmstart_prop'], map_location='cpu', weights_only=False)
    stats = bundle['stats']
    assert stats['fit_networks'] == 40 and stats['fit_start_range'] == [1, 491]
    assert stats['context_mean'].shape == stats['context_std'].shape == (16,)
    prop = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    prop.load_state_dict(bundle['model_state_dict'], strict=True)
    assert state_hash(prop.state_dict()) == PROTOCOL['warmstart_model_state_sha256']
    assert bundle['selection_rule'] == 'predeclared_terminal'
    assert bundle['optimizer_steps'] == 36840
    return manifest, ae, norm, prop, stats


@torch.no_grad()
def cache_train(sims: list, ae, norm, folder: Path):
    assert len(sims) == 120
    records = []
    for index, sim in enumerate(sims):
        seed_pack = R.pack([sim], [(0, 1)])
        z1, h0, context = R.encode_seed(ae, norm, seed_pack)
        assert z1.shape == (1, 2) and context.shape == (1, 16)
        assert h0.shape[0] == len(seed_pack['batch'])
        assert torch.count_nonzero(seed_pack['batch']) == 0
        targets = {}
        for frame in LOSS_FRAMES:
            frame_pack = R.pack([sim], [(0, frame)])
            target = R.target(frame_pack, norm)
            assert target.shape == (len(h0), 2)
            targets[frame] = target.detach().clone()
        name = str(sim[0].source_name)
        trajectory_id = int(sim[0].source_sim_id)
        records.append({'source': name, 'trajectory_id': trajectory_id,
            'z1': z1[0].detach().clone(), 'h0': h0.detach().clone(),
            'context': context[0].detach().clone(), 'targets': targets,
            'node_count': len(h0)})
        if index % 20 == 19:
            print('CACHE', index + 1, flush=True)
    for source in SOURCES:
        assert [record['trajectory_id'] for record in records
                if record['source'] == source] == list(range(60))
    cache_path = folder / 'fixed_train_cache.pt'
    torch.save(records, cache_path)
    M.dump(folder / 'fixed_train_cache_receipt.json', {'status': 'completed',
        'frozen_ae_sha256': PROTOCOL['frozen_ae_sha256'],
        'data_manifest_sha256': PROTOCOL['data_manifest_sha256'],
        'training_ids': list(range(60)), 'sources': SOURCES,
        'network_count': len(records), 'seed_frame': 1,
        'target_frames': LOSS_FRAMES, 'normalized_displacement_target_from_R_target': True,
        'cache_sha256': M.sha(cache_path),
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    return records


def cached_loss(ae, prop, norm, stats, records: list[dict], indices: list[int]):
    items = [records[index] for index in indices]
    sizes = [item['node_count'] for item in items]
    z = torch.stack([item['z1'] for item in items])
    h0 = torch.cat([item['h0'] for item in items])
    context = torch.stack([item['context'] for item in items])
    batch = torch.repeat_interleave(torch.arange(len(items)), torch.tensor(sizes))
    assert z.shape == (len(items), 2) and context.shape == (len(items), 16)
    assert len(batch) == len(h0) == sum(sizes)
    targets = {frame: torch.cat([item['targets'][frame] for item in items])
               for frame in LOSS_FRAMES}
    losses = []
    for frame in range(2, 201):
        z = R.step(prop, stats, z, context)
        if frame in targets:
            decoded = ae.decode(z, h0, batch)
            losses.append(R.graph_mse(decoded, targets[frame], batch, len(items)))
    assert len(losses) == len(LOSS_FRAMES)
    return torch.stack(losses).mean()


def first_batch_equivalence(ae, prop, norm, stats, sims, records, indices, folder: Path):
    started = time.monotonic()
    assert len(indices) == 8
    prop.train()
    prop.zero_grad(set_to_none=True)
    cached = cached_loss(ae, prop, norm, stats, records, indices)
    cached.backward()
    cached_value = float(cached.detach())
    cached_grads = {name: parameter.grad.detach().clone()
                    for name, parameter in prop.named_parameters()}
    assert all(parameter.grad is None for parameter in ae.parameters())
    del cached
    prop.zero_grad(set_to_none=True)
    gc.collect()
    reference = R.train_batch(ae, prop, norm, stats, sims, indices)
    reference.backward()
    reference_value = float(reference.detach())
    gradient_differences = {}
    within_grad_tolerance = {}
    for name, parameter in prop.named_parameters():
        difference = (cached_grads[name] - parameter.grad).abs()
        tolerance = 1e-6 + 1e-5 * parameter.grad.abs()
        gradient_differences[name] = {'max_absolute': float(difference.max()),
            'max_scaled': float((difference / tolerance).max())}
        within_grad_tolerance[name] = bool((difference <= tolerance).all())
    assert all(parameter.grad is None for parameter in ae.parameters())
    loss_difference = abs(cached_value - reference_value)
    passed = loss_difference <= 1e-6 and all(within_grad_tolerance.values())
    M.dump(folder / 'first_batch_equivalence.json', {'status': 'passed' if passed else 'failed',
        'indices': indices, 'cached_loss': cached_value, 'reference_R_train_batch_loss': reference_value,
        'absolute_loss_difference': loss_difference, 'loss_absolute_tolerance': 1e-6,
        'gradient_elementwise_tolerance': '1e-6 + 1e-5 * abs(reference_gradient)',
        'gradient_differences': gradient_differences,
        'within_gradient_tolerance': within_grad_tolerance,
        'ae_parameter_gradients_all_none': True,
        'wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    prop.zero_grad(set_to_none=True)
    del reference, cached_grads
    gc.collect()
    if not passed:
        raise RuntimeError('cached first-batch loss/gradient differs from frozen R.train_batch')


def validate(prop, stats, validation, ae, norm):
    return P.validate(prop, 1, stats, validation, ae, norm)


def reuse_ae(folder: Path):
    source = ROOT / PROTOCOL['ae_reconstruction']
    output = folder / 'ae_reconstruction' / 'development'
    output.mkdir(parents=True)
    hashes = {}
    for name in ('source_horizon_summary.csv', 'per_network_prefix.csv', 'per_network_frame.csv'):
        shutil.copy2(source / name, output / name)
        assert M.sha(output / name) == M.sha(source / name)
        hashes[name] = M.sha(source / name)
    assert hashes['source_horizon_summary.csv'] == PROTOCOL['ae_reconstruction_summary_sha256']
    M.dump(folder / 'ae_reconstruction' / 'reuse_receipt.json', {
        'frozen_ae_sha256': PROTOCOL['frozen_ae_sha256'],
        'source': str(source.relative_to(ROOT)), 'file_sha256': hashes,
        'same_development_split_physical_inverse_and_ols_estimator': True})


@torch.no_grad()
def development_items(manifest, ae, norm):
    split = {'sources': SOURCES, 'development_ids': list(range(80, 120))}
    items = []
    for sim in M.development_sims(manifest, split):
        record = M.prepare_record(sim)
        record['h0'] = L.static_reference(ae, norm, sim)
        z = L.encode_times(ae, norm, sim, [0, 1])
        assert z.shape == (2, 2)
        context = record['h0'].mean(0)
        record['context'] = context
        items.append((record, z, context))
    assert len(items) == 80
    for source in SOURCES:
        assert [record['trajectory_id'] for record, _, _ in items
                if record['source'] == source] == list(range(80, 120))
    return items


@torch.no_grad()
def evaluate(folder: Path, checkpoint_name: str, prop, stats, ae, norm, items):
    prop.eval()
    paths = []
    for record, z, context in items:
        current = z[1]
        future = []
        for _ in range(2, 201):
            current = R.step(prop, stats, current[None], context[None]).squeeze(0)
            future.append(current)
        decoded = L.decode_many(ae, norm, record, torch.stack(future))
        positions = torch.cat((record['positions'][:2], decoded), dim=0)
        truth = M.physical_truth(record)
        physical = M.physical_xy(record, positions)
        physical[:2] = truth[:2]
        paths.append((record, truth, physical))
    M.assert_baseline_truth_parity(paths)
    output = folder / checkpoint_name
    C.score_paths(output, 'latent', paths, SOURCES)
    prediction = pd.read_csv(output / 'latent/development/per_network_prefix.csv')
    reconstruction = pd.read_csv(folder / 'ae_reconstruction/development/per_network_prefix.csv')
    pair = prediction.merge(reconstruction, on=['source', 'trajectory_id', 'horizon'],
                            suffixes=('_rollout', '_ae'), validate='one_to_one')
    assert len(pair) == 80 * 3
    for key in ('true_p_ratio', 'true_axial_span', 'true_transverse_span'):
        np.testing.assert_allclose(pair[key + '_rollout'], pair[key + '_ae'],
                                   rtol=0, atol=1e-12, equal_nan=True)
    table = pd.read_csv(output / 'latent/development/source_horizon_summary.csv')
    assert len(table) == 6 and set(table.horizon) == {100, 150, 200}
    assert set(table.source) == set(SOURCES) and table.total.eq(40).all()
    return M.sha(output / 'latent/development/source_horizon_summary.csv')


def assert_warmstart_physical_parity(folder: Path):
    old = pd.read_csv(ROOT / PROTOCOL['warmstart_autonomous_summary'])
    new = pd.read_csv(folder / 'warmstart/latent/development/source_horizon_summary.csv')
    old = old.sort_values(['source', 'horizon']).reset_index(drop=True)
    new = new.sort_values(['source', 'horizon']).reset_index(drop=True)
    assert list(old.columns) == list(new.columns)
    assert old[['source', 'horizon', 'mode']].equals(new[['source', 'horizon', 'mode']])
    assert old.shape == new.shape == (6, len(old.columns))
    differences = {}
    for name in old.columns.difference(['source', 'horizon', 'mode', 'valid', 'total',
                                        'true_valid', 'pred_nonfinite', 'axial_span_valid',
                                        'transverse_span_valid']):
        left, right = old[name].to_numpy(float), new[name].to_numpy(float)
        assert np.array_equal(np.isnan(left), np.isnan(right))
        differences[name] = float(np.nanmax(np.abs(left - right)))
        assert differences[name] <= 1e-10, name
    for name in ('valid', 'total', 'true_valid', 'pred_nonfinite', 'axial_span_valid',
                 'transverse_span_valid'):
        assert old[name].equals(new[name]), name
    M.dump(folder / 'warmstart_physical_parity.json', {
        'status': 'passed',
        'historical_summary_sha256': PROTOCOL['warmstart_autonomous_summary_sha256'],
        'new_summary_sha256': M.sha(folder / 'warmstart/latent/development/source_horizon_summary.csv'),
        'max_absolute_differences': differences,
        'tolerance': 1e-10, 'counts_exact': True})


def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    M.seed_everything(123)
    manifest, ae, norm, prop, stats = verify_inputs()
    folder = OUT / 'frozen_ae60_prop20_full200'
    folder.mkdir(parents=True, exist_ok=False)
    initial_state = state_hash(prop.state_dict())
    torch.save({'model_state_dict': copy.deepcopy(prop.state_dict()), 'stats': stats,
        'optimizer_steps': 0, 'selection_rule': 'frozen_warmstart_parity_only'},
        folder / 'prop_warmstart.pt')
    train_sims, unused_val_sims = C.load_partitions(manifest,
        {'sources': SOURCES, 'train_ids': list(range(60))})
    assert len(train_sims) == 120 and len(unused_val_sims) == 40
    del unused_val_sims
    gc.collect()
    records = cache_train(train_sims, ae, norm, folder)
    validation = torch.load(ROOT / PROTOCOL['validation_cache'] / 'validation.pt',
                            map_location='cpu', weights_only=False)
    assert len(validation) == 40
    assert all(item['z'].shape == (2, 2) and item['context'].shape == (16,)
               for item in validation)
    for source in SOURCES:
        assert [item['trajectory_id'] for item in validation
                if item['source'] == source] == list(range(60, 80))
    optimizer = torch.optim.Adam(prop.parameters(), lr=1e-4, weight_decay=1e-5)
    M.dump(folder / 'recipe.json', {'job_id': os.environ.get('PBS_JOBID'), 'seed': 123,
        'protocol_sha256': M.sha(CODE / 'protocol.json'),
        'code_manifest_sha256': M.sha(CODE / 'manifest.json'),
        'frozen_ae_sha256': PROTOCOL['frozen_ae_sha256'],
        'warmstart_prop_sha256': PROTOCOL['warmstart_prop_sha256'],
        'warmstart_initial_state_sha256': initial_state,
        'warmstart_stats_fit_networks': stats['fit_networks'],
        'fixed_train_cache_sha256': M.sha(folder / 'fixed_train_cache.pt'),
        'train_ids': list(range(60)), 'validation_ids': list(range(60, 80)),
        'development_ids': list(range(80, 120)),
        'position_frames': LOSS_FRAMES, 'batch_size': 8,
        'passes': 200, 'updates_per_pass': 15, 'updates_expected': 3000,
        'prefix_diagnostic_step': 1000, 'terminal_primary_step': 3000,
        'validation_initial_and_every_updates': 150,
        'validation_frames': [50, 100, 200],
        'response_training_or_selection': False, 'final_test_used': False})
    initial_score, initial_by_source = validate(prop, stats, validation, ae, norm)
    assert np.isfinite(initial_score)
    history = [{'optimizer_steps': 0, 'epoch': 0, 'train_normalized_position_mse': float('nan'),
        'val_autonomous_physical_position_mse_diagnostic_only': initial_score,
        **{f'val_{source}': value for source, value in initial_by_source.items()}}]
    M.seed_everything(123)
    order = list(range(120))
    order_digest = hashlib.sha256()
    steps = 0
    for epoch in range(1, 201):
        random.shuffle(order)
        prop.train()
        total = 0.0
        for start in range(0, 120, 8):
            indices = order[start:start + 8]
            if steps == 0:
                first_batch_equivalence(ae, prop, norm, stats, train_sims,
                                        records, indices, folder)
            for index in indices:
                order_digest.update(index.to_bytes(2, 'little'))
            loss = cached_loss(ae, prop, norm, stats, records, indices)
            assert bool(torch.isfinite(loss))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert all(parameter.grad is None for parameter in ae.parameters())
            torch.nn.utils.clip_grad_norm_(prop.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) / 15
            if steps == 1:
                del train_sims
                gc.collect()
            if steps == 1000:
                assert order_digest.hexdigest() == PROTOCOL['expected_order_sha256_prefix1000']
                torch.save({'model_state_dict': copy.deepcopy(prop.state_dict()),
                    'stats': stats, 'optimizer_steps': steps,
                    'selection_rule': 'predeclared_prefix1000_diagnostic'},
                    folder / 'prop_prefix1000.pt')
            if steps % 150 == 0:
                score, by_source = validate(prop, stats, validation, ae, norm)
                assert np.isfinite(score) and all(np.isfinite(value) for value in by_source.values())
                history.append({'optimizer_steps': steps, 'epoch': epoch,
                    'train_normalized_position_mse': total,
                    'val_autonomous_physical_position_mse_diagnostic_only': score,
                    **{f'val_{source}': value for source, value in by_source.items()}})
                pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
                print('STEP', steps, score, flush=True)
                prop.train()
        assert steps == epoch * 15
    assert steps == 3000 and len(history) == 21
    assert order_digest.hexdigest() == PROTOCOL['expected_order_sha256_full3000']
    torch.save({'model_state_dict': copy.deepcopy(prop.state_dict()),
        'stats': stats, 'optimizer_steps': steps,
        'selection_rule': 'predeclared_terminal3000_primary'},
        folder / 'prop_terminal3000.pt')
    M.dump(folder / 'fit_completed.json', {'status': 'completed',
        'job_id': os.environ.get('PBS_JOBID'),
        'frozen_ae_sha256': PROTOCOL['frozen_ae_sha256'],
        'warmstart_prop_sha256': PROTOCOL['warmstart_prop_sha256'],
        'initial_state_sha256': initial_state,
        'training_order_sha256': order_digest.hexdigest(),
        'prefix1000_order_sha256': PROTOCOL['expected_order_sha256_prefix1000'],
        'warmstart_checkpoint_sha256': M.sha(folder / 'prop_warmstart.pt'),
        'prefix1000_checkpoint_sha256': M.sha(folder / 'prop_prefix1000.pt'),
        'terminal3000_checkpoint_sha256': M.sha(folder / 'prop_terminal3000.pt'),
        'optimizer_continued_after_prefix': True, 'optimizer_steps': steps,
        'passes': 200, 'validation_checks': len(history),
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del validation, records, optimizer
    gc.collect()
    reuse_ae(folder)
    dev = development_items(manifest, ae, norm)
    summaries = {}
    for name, checkpoint in (('warmstart', 'prop_warmstart.pt'),
                             ('prefix1000', 'prop_prefix1000.pt'),
                             ('terminal3000', 'prop_terminal3000.pt')):
        saved = torch.load(folder / checkpoint, map_location='cpu', weights_only=False)
        prop.load_state_dict(saved['model_state_dict'], strict=True)
        assert all(torch.equal(saved['stats'][key], stats[key]) for key in
                   ('z_mean', 'z_std', 'dz_mean', 'dz_std', 'prev_dz_mean',
                    'prev_dz_std', 'context_mean', 'context_std'))
        summaries[name] = evaluate(folder, name, prop, saved['stats'], ae, norm, dev)
    assert_warmstart_physical_parity(folder)
    M.dump(folder / 'completed.json', {'status': 'completed',
        'job_id': os.environ.get('PBS_JOBID'),
        'frozen_ae_sha256': PROTOCOL['frozen_ae_sha256'],
        'warmstart_prop_sha256': PROTOCOL['warmstart_prop_sha256'],
        'warmstart_checkpoint_sha256': M.sha(folder / 'prop_warmstart.pt'),
        'prefix1000_checkpoint_sha256': M.sha(folder / 'prop_prefix1000.pt'),
        'terminal3000_checkpoint_sha256': M.sha(folder / 'prop_terminal3000.pt'),
        'autonomous_summary_sha256': summaries,
        'ae_reconstruction_summary_sha256': M.sha(folder / 'ae_reconstruction/development/source_horizon_summary.csv'),
        'development_ids': list(range(80, 120)), 'horizons': [100, 150, 200],
        'sources': SOURCES, 'final_test_used': False,
        'wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == '__main__':
    argparse.ArgumentParser().parse_args()
    main()
