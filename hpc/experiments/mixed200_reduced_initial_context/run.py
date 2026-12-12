"""Matched frozen-AE initial-latent context versus zero-pad propagators."""
from __future__ import annotations

import argparse
import copy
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
from lss.dynamics.experiment import seed_everything
from lss.dynamics.propagator import DeltaLatentDynamicsMLP

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mixed200_reduced_initial_context'
PROTOCOL = json.loads((CODE / 'protocol.json').read_text())
SOURCES = PROTOCOL['sources']
INITIAL_HASH = 'f45ebd41a233734e1648f45aa69fd5a1c72f4d4d37cf6364be7a53ffcf0372f1'


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = imported('initial_context_frozen_dimension', ROOT / PROTOCOL['frozen_helpers']['dimension_run'])
C, P = D.C, D.P


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs():
    for label in ('frozen_ae', 'data_manifest', 'split'):
        assert M.sha(ROOT / PROTOCOL[label]) == PROTOCOL[label + '_sha256'], label
    helper = PROTOCOL['frozen_helpers']
    for label in ('dimension_run', 'count_run', 'prop_run', 'matched_common', 'matched_latent'):
        assert M.sha(ROOT / helper[label]) == helper[label + '_sha256'], label
    assert M.sha(ROOT / helper['base_code'] / 'src/lss/dynamics/propagator.py') == helper['base_propagator_sha256']
    cache = ROOT / PROTOCOL['latent_cache']
    assert M.sha(cache / 'receipt.json') == PROTOCOL['latent_cache_receipt_sha256']
    receipt = json.loads((cache / 'receipt.json').read_text())
    assert receipt['status'] == 'completed' and receipt['ae_sha256'] == PROTOCOL['frozen_ae_sha256']
    assert receipt['train_ids'] == list(range(60)) and receipt['validation_ids'] == list(range(60, 80))
    assert receipt['train_records'] == 120 and receipt['validation_records'] == 40
    assert receipt['frames_per_train_network'] == 500 and receipt['validation_frames_encoded'] == [0, 1]
    assert receipt['files_sha256'] == {
        'training': PROTOCOL['latent_cache_train_sha256'],
        'validation': PROTOCOL['latent_cache_validation_sha256']}
    assert M.sha(cache / 'training.pt') == PROTOCOL['latent_cache_train_sha256']
    assert M.sha(cache / 'validation.pt') == PROTOCOL['latent_cache_validation_sha256']
    source = ROOT / PROTOCOL['ae_reconstruction']
    assert M.sha(source / 'source_horizon_summary.csv') == PROTOCOL['ae_reconstruction_summary_sha256']
    for name in ('per_network_prefix.csv', 'per_network_frame.csv'):
        assert (source / name).is_file()
    manifest = json.loads((ROOT / PROTOCOL['data_manifest']).read_text())
    split = json.loads((ROOT / PROTOCOL['split']).read_text())
    assert manifest['status'] == 'complete' and split['sources'] == SOURCES
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    assert split['reserved_final_ids_start'] == 120
    for source_name in SOURCES:
        item = manifest['datasets'][source_name]
        assert M.sha(Path(item['cache_path'])) == item['cache_sha256']
    ae, norm = D.load_ae(ROOT / PROTOCOL['frozen_ae'], 2)
    assert set(norm) == {'target_mean', 'target_std', 'node_feature_mean', 'node_feature_std',
                         'edge_mean', 'edge_std', 'ref_edge_mean', 'ref_edge_std'}
    return cache, manifest, ae, norm


def append_context(context: torch.Tensor, z0: torch.Tensor, arm: str) -> torch.Tensor:
    assert context.shape == (16,) and z0.shape == (2,)
    suffix = z0 if arm == 'initial_z0' else torch.zeros_like(z0)
    result = torch.cat((context, suffix))
    assert result.shape == (18,)
    return result


def arm_records(cache: Path, arm: str):
    train = torch.load(cache / 'training.pt', map_location='cpu', weights_only=False)
    validation = torch.load(cache / 'validation.pt', map_location='cpu', weights_only=False)
    assert len(train) == 120 and len(validation) == 40
    for source in SOURCES:
        assert [item['trajectory_id'] for item in train if item['source'] == source] == list(range(60))
        assert [item['trajectory_id'] for item in validation if item['source'] == source] == list(range(60, 80))
    assert all(item['z'].shape == (500, 2) and item['context'].shape == (16,) for item in train)
    assert all(item['z'].shape == (2, 2) and item['context'].shape == (16,) for item in validation)
    base_stats = P.statistics(train)
    assert base_stats['fit_networks'] == 120 and base_stats['fit_start_range'] == [1, 491]
    z0 = torch.stack([item['z'][0] for item in train])
    z0_mean, z0_std = z0.mean(0), z0.std(0).clamp_min(1e-6)
    stats = dict(base_stats)
    tail_mean = z0_mean if arm == 'initial_z0' else torch.zeros_like(z0_mean)
    tail_std = z0_std if arm == 'initial_z0' else torch.ones_like(z0_std)
    stats['context_mean'] = torch.cat((base_stats['context_mean'], tail_mean))
    stats['context_std'] = torch.cat((base_stats['context_std'], tail_std))
    assert torch.equal(stats['context_mean'][:16], base_stats['context_mean'])
    assert torch.equal(stats['context_std'][:16], base_stats['context_std'])
    assert all(torch.equal(stats[key], base_stats[key]) for key in
               ('z_mean', 'z_std', 'dz_mean', 'dz_std', 'prev_dz_mean', 'prev_dz_std'))
    for item in train + validation:
        item['context'] = append_context(item['context'], item['z'][0], arm)
    assert all(item['context'].shape == (18,) for item in train + validation)
    if arm == 'zero_pad':
        assert all(torch.count_nonzero(item['context'][-2:]) == 0 for item in train + validation)
    return train, validation, stats, base_stats, z0_mean, z0_std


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
def development_items(manifest: dict, ae, norm, arm: str):
    split = {'sources': SOURCES, 'development_ids': list(range(80, 120))}
    items = []
    for sim in M.development_sims(manifest, split):
        record = M.prepare_record(sim)
        record['h0'] = L.static_reference(ae, norm, sim)
        z = L.encode_times(ae, norm, sim, [0, 1])
        assert z.shape == (2, 2)
        context = append_context(record['h0'].mean(0), z[0], arm)
        record['context'] = context
        items.append((record, z, context))
    assert len(items) == 80
    for source in SOURCES:
        assert [record['trajectory_id'] for record, _, _ in items
                if record['source'] == source] == list(range(80, 120))
    return items


@torch.no_grad()
def evaluate(folder: Path, checkpoint_name: str, model, stats, ae, norm, items):
    model.eval()
    paths = []
    for record, z, context in items:
        previous, current = z[0], z[1]
        future = []
        for _ in range(2, 201):
            following = P.step(model, 1, stats, previous[None], current[None],
                               context[None]).squeeze(0)
            previous, current = current, following
            future.append(following)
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


def main(arm: str):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    cache, manifest, ae, norm = verify_inputs()
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=False)
    train, validation, stats, base_stats, z0_mean, z0_std = arm_records(cache, arm)
    M.dump(folder / 'recipe.json', {'job_id': os.environ.get('PBS_JOBID'), 'arm': arm,
        'seed': 123, 'protocol_sha256': M.sha(CODE / 'protocol.json'),
        'code_manifest_sha256': M.sha(CODE / 'manifest.json'),
        'frozen_ae_sha256': PROTOCOL['frozen_ae_sha256'],
        'latent_cache_receipt_sha256': PROTOCOL['latent_cache_receipt_sha256'],
        'latent_cache_train_sha256': PROTOCOL['latent_cache_train_sha256'],
        'latent_cache_validation_sha256': PROTOCOL['latent_cache_validation_sha256'],
        'train_ids': list(range(60)), 'validation_ids': list(range(60, 80)),
        'development_ids': list(range(80, 120)), 'training_starts': [1, 491],
        'train_graph_count': 120, 'batch_size': 32, 'updates_per_pass': 1842,
        'prefix20_updates': 36840, 'terminal60_updates': 110520,
        'validation_every_updates': 1842, 'validation_frames': [50, 100, 200],
        'context_dim': 18, 'mean16_stats_from_frozen_P_statistics': True,
        'z0_train_mean': z0_mean.tolist(), 'z0_train_std': z0_std.tolist(),
        'base_context_mean_sha256': state_hash({'base_context_mean': base_stats['context_mean']}),
        'base_context_std_sha256': state_hash({'base_context_std': base_stats['context_std']}),
        'response_training_or_selection': False, 'final_test_used': False})
    # The two jobs reseed after cache loading; model tensors and Python row order match.
    seed_everything(123)
    model = DeltaLatentDynamicsMLP(2, 64, context_dim=18, graph_context_dim=18,
                                   context_pool_mode='mean')
    initial_hash = state_hash(model.state_dict())
    assert initial_hash == INITIAL_HASH
    assert sum(p.numel() for p in model.parameters()) == 5634
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(120) for t in range(1, 492)]
    assert len(rows) == 58920
    order_digest = hashlib.sha256()
    history = []
    steps = 0
    loss_arm = {'history': 1, 'loss_horizon': 8}
    for epoch in range(60):
        random.shuffle(rows)
        for i, t in rows:
            order_digest.update(i.to_bytes(2, 'little'))
            order_digest.update(t.to_bytes(2, 'little'))
        model.train()
        total = 0.0
        for offset in range(0, len(rows), 32):
            part = rows[offset:offset + 32]
            loss = P.training_loss(model, loss_arm, stats, train, part)
            assert bool(torch.isfinite(loss))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
        assert steps == (epoch + 1) * 1842
        score, source_scores = P.validate(model, 1, stats, validation, ae, norm)
        assert np.isfinite(score) and all(np.isfinite(value) for value in source_scores.values())
        history.append({'epoch': epoch, 'optimizer_steps': steps,
            'train_standardized_free_run_mse': total / len(rows),
            'val_autonomous_physical_position_mse_diagnostic_only': score,
            **{f'val_{name}': value for name, value in source_scores.items()}})
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
        print(arm, epoch, steps, score, flush=True)
        if epoch == 19:
            assert order_digest.hexdigest() == PROTOCOL['expected_order_sha256_prefix20']
            torch.save({'model_state_dict': copy.deepcopy(model.state_dict()),
                'stats': stats, 'selected_epoch': epoch, 'optimizer_steps': steps,
                'selection_rule': 'predeclared_prefix20_diagnostic'}, folder / 'prop_prefix20.pt')
    assert steps == 110520 and len(history) == 60
    assert order_digest.hexdigest() == PROTOCOL['expected_order_sha256_full60']
    torch.save({'model_state_dict': copy.deepcopy(model.state_dict()),
        'stats': stats, 'selected_epoch': 59, 'optimizer_steps': steps,
        'selection_rule': 'predeclared_terminal60_primary'}, folder / 'prop_terminal60.pt')
    M.dump(folder / 'fit_completed.json', {'status': 'completed', 'job_id': os.environ.get('PBS_JOBID'),
        'arm': arm, 'frozen_ae_sha256': PROTOCOL['frozen_ae_sha256'],
        'initial_state_sha256': initial_hash, 'training_order_sha256': order_digest.hexdigest(),
        'prefix20_order_sha256': PROTOCOL['expected_order_sha256_prefix20'],
        'prefix20_checkpoint_sha256': M.sha(folder / 'prop_prefix20.pt'),
        'terminal60_checkpoint_sha256': M.sha(folder / 'prop_terminal60.pt'),
        'passes': 60, 'optimizer_steps': steps, 'validation_checks': len(history),
        'prefix20_optimizer_kept_live': True, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train, validation, optimizer
    reuse_ae(folder)
    dev = development_items(manifest, ae, norm, arm)
    summaries = {}
    for name, checkpoint_name in (('prefix20', 'prop_prefix20.pt'),
                                  ('terminal60', 'prop_terminal60.pt')):
        saved = torch.load(folder / checkpoint_name, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model_state_dict'], strict=True)
        assert saved['optimizer_steps'] == (36840 if name == 'prefix20' else 110520)
        summaries[name] = evaluate(folder, name, model, saved['stats'], ae, norm, dev)
    M.dump(folder / 'completed.json', {'status': 'completed', 'job_id': os.environ.get('PBS_JOBID'),
        'arm': arm, 'frozen_ae_sha256': PROTOCOL['frozen_ae_sha256'],
        'prefix20_checkpoint_sha256': M.sha(folder / 'prop_prefix20.pt'),
        'terminal60_checkpoint_sha256': M.sha(folder / 'prop_terminal60.pt'),
        'autonomous_summary_sha256': summaries,
        'ae_reconstruction_summary_sha256': M.sha(folder / 'ae_reconstruction/development/source_horizon_summary.csv'),
        'horizons': [100, 150, 200], 'sources': SOURCES,
        'development_ids': list(range(80, 120)), 'final_test_used': False,
        'wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('initial_z0', 'zero_pad'))
    main(parser.parse_args().arm)
