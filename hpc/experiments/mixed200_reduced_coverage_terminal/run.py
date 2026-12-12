"""Complete the AE20/60 x propagator20/60 terminal coverage comparison."""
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
from lss.dynamics.experiment import seed_everything

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mixed200_reduced_coverage_terminal'
PROTOCOL = json.loads((CODE / 'protocol.json').read_text())
SOURCES = PROTOCOL['sources']


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = imported('coverage_frozen_dimension', ROOT / PROTOCOL['frozen_helpers']['dimension_run'])
C, P = D.C, D.P
F = imported('coverage_frozen_prepare', ROOT / PROTOCOL['frozen_helpers']['prop_prepare'])


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs(arm: str):
    for label in ('baseline_ae', 'expanded_ae', 'historical_baseline_selected',
                  'baseline_training_cache', 'data_manifest', 'split'):
        assert M.sha(ROOT / PROTOCOL[label]) == PROTOCOL[label + '_sha256'], label
    assert M.sha(ROOT / PROTOCOL['baseline_cache_manifest']) == PROTOCOL['baseline_cache_manifest_sha256']
    for label in ('dimension_run', 'count_run', 'prop_run', 'prop_prepare', 'matched_common', 'matched_latent'):
        helper = PROTOCOL['frozen_helpers']
        assert M.sha(ROOT / helper[label]) == helper[label + '_sha256'], label
    manifest = json.loads((ROOT / PROTOCOL['data_manifest']).read_text())
    split = json.loads((ROOT / PROTOCOL['split']).read_text())
    assert manifest['status'] == 'complete' and split['sources'] == SOURCES
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    assert split['reserved_final_ids_start'] == 120
    for source in SOURCES:
        item = manifest['datasets'][source]
        assert M.sha(Path(item['cache_path'])) == item['cache_sha256']
    baseline = torch.load(ROOT / PROTOCOL['baseline_ae'], map_location='cpu', weights_only=False)
    expanded = torch.load(ROOT / PROTOCOL['expanded_ae'], map_location='cpu', weights_only=False)
    assert baseline['latent_dim'] == expanded['latent_dim'] == 2
    assert baseline['target'] == expanded['target'] == 'raw'
    assert baseline['seed'] == expanded['seed'] == 123
    assert baseline['training_last_frame'] == expanded['training_last_frame'] == 499
    norm_keys = {'target_mean', 'target_std', 'node_feature_mean', 'node_feature_std',
                 'edge_mean', 'edge_std', 'ref_edge_mean', 'ref_edge_std'}
    assert set(baseline['normalizers']) == set(expanded['normalizers']) == norm_keys
    assert all(torch.equal(baseline['normalizers'][key], expanded['normalizers'][key])
               for key in norm_keys)
    cache_receipt = json.loads((ROOT / PROTOCOL['baseline_training_cache_manifest']).read_text())
    assert M.sha(ROOT / PROTOCOL['baseline_training_cache_manifest']) == PROTOCOL['baseline_training_cache_manifest_sha256']
    assert cache_receipt['status'] == 'completed'
    assert cache_receipt['frozen_ae_sha256'] == PROTOCOL['baseline_ae_sha256']
    assert cache_receipt['training_sha256'] == PROTOCOL['baseline_training_cache_sha256']
    old_receipt = json.loads((ROOT / PROTOCOL['baseline_cache_manifest']).read_text())
    assert old_receipt['status'] == 'completed'
    assert old_receipt['frozen_ae_sha256'] == PROTOCOL['baseline_ae_sha256']
    for part in ('validation', 'development'):
        assert M.sha((ROOT / PROTOCOL['baseline_cache_manifest']).parent / f'{part}.pt') == old_receipt['files_sha256'][part]
    if arm == 'baseline':
        # Historical more-data runner seeded before this baseline-AE constructor.
        ae, norm = M.load_ae()
    else:
        ae, norm = D.load_ae(ROOT / PROTOCOL['expanded_ae'], 2)
    assert all(torch.equal(norm[key], baseline['normalizers'][key]) for key in norm_keys)
    return manifest, ae, norm


def records(arm: str, manifest: dict, ae, norm, folder: Path):
    if arm == 'baseline':
        cache = ROOT / PROTOCOL['baseline_training_cache']
        train = torch.load(cache, map_location='cpu', weights_only=False)
        old = (ROOT / PROTOCOL['baseline_cache_manifest']).parent
        validation = torch.load(old / 'validation.pt', map_location='cpu', weights_only=False)
        cache_hashes = {'training': M.sha(cache), 'validation': M.sha(old / 'validation.pt'),
                        'development': M.sha(old / 'development.pt')}
    else:
        train_sims, val_sims = C.load_partitions(manifest,
            {'sources': SOURCES, 'train_ids': list(range(60))})
        assert len(train_sims) == 120 and len(val_sims) == 40
        train = [F.encode(sim, ae, norm, list(range(500)), False) for sim in train_sims]
        validation = [F.encode(sim, ae, norm, [0, 1], True) for sim in val_sims]
        del train_sims, val_sims
        gc.collect()
        cache_dir = folder / 'cache'
        cache_dir.mkdir()
        torch.save(train, cache_dir / 'training.pt')
        torch.save(validation, cache_dir / 'validation.pt')
        cache_hashes = {'training': M.sha(cache_dir / 'training.pt'),
                        'validation': M.sha(cache_dir / 'validation.pt')}
        M.dump(cache_dir / 'receipt.json', {'status': 'completed',
            'ae_sha256': PROTOCOL['expanded_ae_sha256'], 'files_sha256': cache_hashes,
            'train_ids': list(range(60)), 'validation_ids': list(range(60, 80)),
            'frames_per_train_network': 500, 'validation_frames_encoded': [0, 1],
            'train_records': 120, 'validation_records': 40,
            'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    assert len(train) == 120 and len(validation) == 40
    for source in SOURCES:
        assert [r['trajectory_id'] for r in train if r['source'] == source] == list(range(60))
        assert [r['trajectory_id'] for r in validation if r['source'] == source] == list(range(60, 80))
    assert all(r['z'].shape == (500, 2) and r['context'].shape == (16,) for r in train)
    assert all(r['z'].shape[1] == 2 and r['z'].shape[0] >= 2 for r in validation)
    return train, validation, cache_hashes


def reuse_ae_reconstruction(arm: str, folder: Path):
    source = ROOT / PROTOCOL['ae_reconstruction_sources'][arm]
    target = folder / 'ae_reconstruction' / 'development'
    target.mkdir(parents=True)
    hashes = {}
    for name in ('source_horizon_summary.csv', 'per_network_prefix.csv', 'per_network_frame.csv'):
        shutil.copy2(source / name, target / name)
        assert M.sha(target / name) == M.sha(source / name)
        hashes[name] = M.sha(source / name)
    assert hashes['source_horizon_summary.csv'] == PROTOCOL['ae_reconstruction_summary_sha256'][arm]
    table = pd.read_csv(target / 'source_horizon_summary.csv')
    assert set(table['source']) == set(SOURCES)
    assert {100, 150, 200}.issubset(set(table['horizon']))
    assert table[table.horizon.isin((100, 150, 200))]['total'].eq(40).all()
    M.dump(folder / 'ae_reconstruction' / 'reuse_receipt.json', {
        'ae_checkpoint_sha256': PROTOCOL[f'{arm}_ae_sha256'],
        'source': str(source.relative_to(ROOT)), 'file_sha256': hashes,
        'same_split_physical_inverse_and_ols_estimator': True})


@torch.no_grad()
def evaluate(arm: str, folder: Path, model, stats, ae, norm, manifest: dict):
    model.eval()
    paths = []
    if arm == 'baseline':
        old = (ROOT / PROTOCOL['baseline_cache_manifest']).parent
        development = torch.load(old / 'development.pt', map_location='cpu', weights_only=False)
        assert len(development) == 80
        items = ((item['record'], item['z'][:2], item['context']) for item in development)
    else:
        def expanded_items():
            split = {'sources': SOURCES, 'development_ids': list(range(80, 120))}
            for sim in M.development_sims(manifest, split):
                record = M.prepare_record(sim)
                record['h0'] = L.static_reference(ae, norm, sim)
                context = record['h0'].mean(0)
                z = L.encode_times(ae, norm, sim, [0, 1])
                yield record, z, context
        items = expanded_items()
    for record, z, context in items:
        record['context'] = context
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
    assert len(paths) == 80
    M.assert_baseline_truth_parity(paths)
    C.score_paths(folder, 'latent', paths, SOURCES)
    reuse_ae_reconstruction(arm, folder)
    truth_new = pd.read_csv(folder / 'latent/development/per_network_prefix.csv')
    truth_old = pd.read_csv(folder / 'ae_reconstruction/development/per_network_prefix.csv')
    merged = truth_new.merge(truth_old, on=['source', 'trajectory_id', 'horizon'],
                             suffixes=('_new', '_old'), validate='one_to_one')
    assert len(merged) == 80 * 3
    np.testing.assert_allclose(merged.true_p_ratio_new, merged.true_p_ratio_old,
                               rtol=0, atol=1e-12, equal_nan=True)
    for column in ('true_axial_span', 'true_transverse_span'):
        np.testing.assert_allclose(merged[column + '_new'], merged[column + '_old'],
                                   rtol=0, atol=1e-12, equal_nan=True)


def main(arm: str):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    seed_everything(123)
    manifest, ae, norm = verify_inputs(arm)
    folder = OUT / f'{arm}_ae_prop60_terminal'
    folder.mkdir(parents=True, exist_ok=False)
    train, validation, cache_hashes = records(arm, manifest, ae, norm, folder)
    stats = P.statistics(train)
    assert stats['fit_networks'] == 120 and stats['fit_start_range'] == [1, 491]
    # Match each historical AE row's own propagator initialization flow.
    if arm == 'expanded':
        seed_everything(123)
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    initial_hash = state_hash(model.state_dict())
    expected_initial = {
        'baseline': 'baa7b3a914c65e16d7d4a80e46448fe06aaf8abae156e27f5432035831e98a84',
        'expanded': '5d84ccafacb829280ed344d97103157562a251d88fede4c4e08e9a362c64ff0f'}
    assert initial_hash == expected_initial[arm]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(120) for t in range(1, 492)]
    assert len(rows) == 58920
    M.dump(folder / 'recipe.json', {'job_id': os.environ.get('PBS_JOBID'), 'arm': arm,
        'seed': 123, 'protocol_sha256': M.sha(CODE / 'protocol.json'),
        'code_manifest_sha256': M.sha(CODE / 'manifest.json'),
        'ae_sha256': M.sha(ROOT / PROTOCOL[f'{arm}_ae']),
        'train_ids': list(range(60)), 'validation_ids': list(range(60, 80)),
        'development_ids': list(range(80, 120)), 'cache_sha256': cache_hashes,
        'training_starts': [1, 491], 'passes': 20, 'batches_per_pass': 1842,
        'optimizer_updates': 36840, 'batch_size': 32, 'validation_every_updates': 614,
        'validation_frames': [50, 100, 200], 'terminal_primary': True,
        'physical_position_best_diagnostic': True,
        'response_training_or_selection': False, 'final_test_used': False})
    order_digest = hashlib.sha256()
    history = []
    best = float('inf')
    selected_epoch = selected_step = None
    steps = 0
    loss_arm = {'history': 1, 'loss_horizon': 8}
    old_selected = (torch.load(ROOT / PROTOCOL['historical_baseline_selected'],
                               map_location='cpu', weights_only=False) if arm == 'baseline' else None)
    for epoch in range(20):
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
            if steps % 614 == 0:
                score, by_source = P.validate(model, 1, stats, validation, ae, norm)
                assert np.isfinite(score) and all(np.isfinite(value) for value in by_source.values())
                history.append({'epoch': epoch, 'optimizer_steps': steps,
                    'train_standardized_free_run_mse_so_far': total / (offset + len(part)),
                    'val_autonomous_physical_position_mse_diagnostic_only': score,
                    **{f'val_{name}': value for name, value in by_source.items()}})
                pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
                if arm == 'baseline' and steps == 614:
                    assert old_selected['selected_optimizer_step'] == 614
                    assert all(torch.equal(model.state_dict()[key], value)
                               for key, value in old_selected['model_state_dict'].items())
                    M.dump(folder / 'historical_selected_parity.json', {
                        'historical_checkpoint_sha256': PROTOCOL['historical_baseline_selected_sha256'],
                        'selected_optimizer_step': 614, 'state_tensors_bit_exact': True,
                        'historical_validation_mse': old_selected['validation_mse'],
                        'new_validation_mse': score})
                if score < best * (1 - 1e-6):
                    best, selected_epoch, selected_step = score, epoch, steps
                    torch.save({'model_state_dict': copy.deepcopy(model.state_dict()),
                        'stats': stats, 'selected_epoch': epoch,
                        'selected_optimizer_step': steps, 'validation_mse': score},
                        folder / 'prop_physical_best_diagnostic.pt')
                model.train()
        assert steps == (epoch + 1) * 1842
        print(arm, epoch, steps, score, flush=True)
    assert steps == 36840 and len(history) == 60
    assert order_digest.hexdigest() == PROTOCOL['matched_training_order_sha256']
    model.eval().requires_grad_(False)
    torch.save({'model_state_dict': copy.deepcopy(model.state_dict()), 'stats': stats,
        'selected_epoch': 19, 'optimizer_steps': steps,
        'selection_rule': 'predeclared_terminal'}, folder / 'prop_terminal.pt')
    M.dump(folder / 'fit_completed.json', {'status': 'completed', 'job_id': os.environ.get('PBS_JOBID'),
        'terminal_checkpoint_sha256': M.sha(folder / 'prop_terminal.pt'),
        'physical_best_diagnostic_sha256': M.sha(folder / 'prop_physical_best_diagnostic.pt'),
        'physical_best_epoch': selected_epoch, 'physical_best_step': selected_step,
        'physical_best_validation_mse': best, 'initial_state_sha256': initial_hash,
        'training_order_sha256': order_digest.hexdigest(), 'terminal_epoch': 19,
        'passes': 20, 'optimizer_steps': steps, 'validation_checks': len(history),
        'train_graph_count': 120, 'unique_starts_per_pass': len(rows),
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train, validation, old_selected, optimizer
    gc.collect()
    evaluate(arm, folder, model, stats, ae, norm, manifest)
    M.dump(folder / 'completed.json', {'status': 'completed', 'job_id': os.environ.get('PBS_JOBID'),
        'arm': arm, 'ae_sha256': PROTOCOL[f'{arm}_ae_sha256'],
        'prop_terminal_sha256': M.sha(folder / 'prop_terminal.pt'),
        'autonomous_summary_sha256': M.sha(folder / 'latent/development/source_horizon_summary.csv'),
        'ae_reconstruction_summary_sha256': M.sha(folder / 'ae_reconstruction/development/source_horizon_summary.csv'),
        'horizons': [100, 150, 200], 'sources': SOURCES,
        'development_ids': list(range(80, 120)), 'final_test_used': False,
        'wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('baseline', 'expanded'))
    main(parser.parse_args().arm)
