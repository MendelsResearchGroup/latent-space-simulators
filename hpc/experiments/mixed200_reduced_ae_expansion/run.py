"""Warm-start raw2D AE on 60/source, then original20/source terminal k8 prop."""
from __future__ import annotations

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
OUT = ROOT / 'notebooks/results/mixed200_reduced_ae_expansion'
PROTOCOL = json.loads((CODE / 'protocol.json').read_text())
AE_TRAIN_IDS = list(range(60))
PROP_TRAIN_IDS = PROTOCOL['prop_train_ids']
SOURCES = PROTOCOL['sources']
STARTS = tuple(range(1, 492))
MAX_RSS_KIB = 14 * 1024 * 1024


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = imported('frozen_dimension_runner', ROOT / PROTOCOL['frozen_helpers']['dimension_run'])
C, P = D.C, D.P


def rss_gate(folder: Path, stage: str) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    M.dump(folder / f'{stage}_resource_receipt.json', {
        'stage': stage, 'peak_rss_kib': rss, 'limit_kib': MAX_RSS_KIB,
        'within_limit': rss <= MAX_RSS_KIB})
    if rss > MAX_RSS_KIB:
        raise RuntimeError(f'{stage}: peak RSS {rss} KiB exceeds 14 GiB predeclared gate')


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs() -> tuple[dict, dict, dict]:
    for label in ('baseline_ae', 'data_manifest', 'split'):
        assert M.sha(ROOT / PROTOCOL[label]) == PROTOCOL[label + '_sha256']
    for label in ('dimension_run', 'count_run', 'prop_run', 'matched_common', 'matched_latent'):
        helpers = PROTOCOL['frozen_helpers']
        assert M.sha(ROOT / helpers[label]) == helpers[label + '_sha256']
    manifest = json.loads((ROOT / PROTOCOL['data_manifest']).read_text())
    split = json.loads((ROOT / PROTOCOL['split']).read_text())
    assert manifest['status'] == 'complete' and split['sources'] == SOURCES
    assert split['train_ids_by_count']['20'] == PROP_TRAIN_IDS
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    assert split['reserved_final_ids_start'] == 120
    for source in SOURCES:
        item = manifest['datasets'][source]
        assert M.sha(Path(item['cache_path'])) == item['cache_sha256']
    baseline = torch.load(ROOT / PROTOCOL['baseline_ae'], map_location='cpu', weights_only=False)
    assert baseline['latent_dim'] == 2 and baseline['target'] == 'raw'
    assert baseline['seed'] == 123 and baseline['training_last_frame'] == 499
    assert baseline['selected_epoch'] == 1
    assert set(baseline['normalizers']) == {
        'target_mean', 'target_std', 'node_feature_mean', 'node_feature_std',
        'edge_mean', 'edge_std', 'ref_edge_mean', 'ref_edge_std'}
    assert all(torch.isfinite(v).all() for v in baseline['normalizers'].values())
    return manifest, split, baseline


def ae_bundle(model, norm, manifest, selected_epoch: int, score: float) -> dict:
    return {'model_state_dict': copy.deepcopy(model.state_dict()),
        'normalizers': {key: value.cpu().clone() for key, value in norm.items()},
        'latent_dim': 2, 'target': 'raw', 'seed': 123,
        'selected_epoch': selected_epoch, 'selected_validation_loss': score,
        'training_last_frame': 499,
        'source': C.source_spec(manifest, SOURCES, AE_TRAIN_IDS, list(range(60, 80)))}


def fit_ae(folder: Path, manifest: dict, baseline: dict) -> tuple[torch.nn.Module, dict]:
    train_sims, val_sims = C.load_partitions(manifest,
        {'sources': SOURCES, 'train_ids': AE_TRAIN_IDS})
    assert len(train_sims) == 120 and len(val_sims) == 40
    norm = baseline['normalizers']
    train_targets = C.BASE.target_cache(train_sims, 'raw', 499)
    val_targets = C.BASE.target_cache(val_sims, 'raw', 499)
    rss_gate(folder, 'after_load_and_targets')
    ae, loaded_norm = D.load_ae(ROOT / PROTOCOL['baseline_ae'], 2)
    assert all(torch.equal(norm[key], loaded_norm[key]) for key in norm)
    ae.requires_grad_(True)
    optimizer = torch.optim.Adam(ae.parameters(), lr=3e-5, weight_decay=1e-5)
    rows = [(i, t) for i in range(120) for t in range(500)]
    assert len(rows) == 60000
    initial_sha = state_hash(ae.state_dict())
    initial_score, initial_by_source = C.ae_validation(ae, norm, val_sims, val_targets, SOURCES)
    assert np.isfinite(initial_score) and all(np.isfinite(v) for v in initial_by_source.values())
    best, best_epoch = initial_score, -1
    torch.save(ae_bundle(ae, norm, manifest, -1, best), folder / 'ae_best_diagnostic.pt')
    history = [{'epoch': -1, 'optimizer_steps': 0,
                'train_raw_loss': float('nan'), 'val_raw': initial_score,
                **{f'val_raw_{source}': value for source, value in initial_by_source.items()}}]
    steps = 0
    order_digest = hashlib.sha256()
    fit_started = time.monotonic()
    for epoch in range(10):
        random.shuffle(rows)
        for i, t in rows:
            order_digest.update(i.to_bytes(2, 'little'))
            order_digest.update(t.to_bytes(2, 'little'))
        ae.train()
        total = 0.0
        for offset in range(0, len(rows), 32):
            part = rows[offset:offset + 32]
            loss = C.BASE.objective(ae, norm, train_sims, train_targets, part, target='raw')
            assert bool(torch.isfinite(loss))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps == 1:
                rss_gate(folder, 'after_first_ae_batch')
            total += float(loss.detach()) * len(part)
        assert steps == (epoch + 1) * 1875
        score, by_source = C.ae_validation(ae, norm, val_sims, val_targets, SOURCES)
        assert np.isfinite(score) and all(np.isfinite(v) for v in by_source.values())
        history.append({'epoch': epoch, 'optimizer_steps': steps,
            'train_raw_loss': total / len(rows), 'val_raw': score,
            **{f'val_raw_{source}': value for source, value in by_source.items()}})
        pd.DataFrame(history).to_csv(folder / 'ae_history.csv', index=False)
        print('AE_EXPANSION', epoch, steps, score, flush=True)
        if score < best - 1e-8:
            best, best_epoch = score, epoch
            torch.save(ae_bundle(ae, norm, manifest, epoch, score), folder / 'ae_best_diagnostic.pt')
    assert steps == 18750
    terminal = folder / 'ae_terminal.pt'
    torch.save(ae_bundle(ae, norm, manifest, 9, history[-1]['val_raw']), terminal)
    terminal_hash = M.sha(terminal)
    assert all(torch.equal(norm[key], baseline['normalizers'][key]) for key in norm)
    M.dump(folder / 'ae_fit_completed.json', {'status': 'completed',
        'job_id': os.environ.get('PBS_JOBID'), 'baseline_ae_sha256': PROTOCOL['baseline_ae_sha256'],
        'terminal_checkpoint_sha256': terminal_hash,
        'best_diagnostic_checkpoint_sha256': M.sha(folder / 'ae_best_diagnostic.pt'),
        'best_diagnostic_epoch': best_epoch, 'best_diagnostic_validation_loss': best,
        'terminal_epoch': 9, 'terminal_passes': 10, 'optimizer_steps': steps,
        'initial_state_sha256': initial_sha,
        'training_order_sha256': order_digest.hexdigest(),
        'normalizer_source': 'exact_baseline_checkpoint_no_refit',
        'fit_wall_seconds': time.monotonic() - fit_started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims, train_targets, val_targets, optimizer, rows
    gc.collect()
    ae.eval().requires_grad_(False)
    return ae, norm


def fit_prop(folder: Path, ae, norm, manifest: dict) -> tuple[torch.nn.Module, dict]:
    train_sims, val_sims = C.load_partitions(manifest,
        {'sources': SOURCES, 'train_ids': PROP_TRAIN_IDS})
    train, val = M.prepare_records(train_sims), M.prepare_records(val_sims)
    C.add_latents(ae, norm, train_sims, train, list(range(500)))
    C.add_latents(ae, norm, val_sims, val, [0, 1])
    assert len(train) == len(val) == 40
    assert all(record['z'].shape == (500, 2) for record in train)
    assert all(record['z'].shape == (2, 2) for record in val)
    validation = [{'record': record, 'z': record['z'], 'context': record['context'],
                   'source': record['source']} for record in val]
    stats = P.statistics(train)
    assert stats['fit_start_range'] == [1, 491] and stats['fit_networks'] == 40
    seed_everything(123)
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    initial_sha = state_hash(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in STARTS]
    assert len(rows) == 19640
    history = []
    order_digest = hashlib.sha256()
    steps = 0
    started = time.monotonic()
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
        assert steps == (epoch + 1) * 614
        score, by_source = P.validate(model, 1, stats, validation, ae, norm)
        assert np.isfinite(score) and all(np.isfinite(v) for v in by_source.values())
        history.append({'epoch': epoch, 'optimizer_steps': steps,
            'train_standardized_free_run_mse': total / len(rows),
            'val_autonomous_physical_position_mse_diagnostic_only': score,
            **{f'val_{source}': value for source, value in by_source.items()}})
        pd.DataFrame(history).to_csv(folder / 'prop_history.csv', index=False)
        print('PROP_EXPANSION', epoch, steps, score, flush=True)
    assert steps == 36840
    model.eval().requires_grad_(False)
    torch.save({'model_state_dict': copy.deepcopy(model.state_dict()), 'stats': stats,
        'selected_epoch': 59, 'optimizer_steps': steps,
        'selection_rule': 'predeclared_terminal'}, folder / 'prop_terminal.pt')
    M.dump(folder / 'prop_fit_completed.json', {'status': 'completed',
        'job_id': os.environ.get('PBS_JOBID'), 'terminal_epoch': 59,
        'terminal_passes': 60, 'optimizer_steps': steps,
        'checkpoint_sha256': M.sha(folder / 'prop_terminal.pt'),
        'ae_terminal_checkpoint_sha256': M.sha(folder / 'ae_terminal.pt'),
        'initial_state_sha256': initial_sha,
        'training_order_sha256': order_digest.hexdigest(),
        'validation_checks_diagnostic_only': 60,
        'fit_wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims, train, val, validation
    gc.collect()
    return model, stats


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    seed_everything(123)
    manifest, _, baseline = verify_inputs()
    folder = OUT / 'expanded60_terminal'
    folder.mkdir(parents=True, exist_ok=False)
    M.dump(folder / 'recipe.json', {
        'job_id': os.environ.get('PBS_JOBID'), 'seed': 123,
        'protocol_sha256': M.sha(CODE / 'protocol.json'),
        'code_manifest_sha256': M.sha(CODE / 'manifest.json'),
        'baseline_ae_sha256': PROTOCOL['baseline_ae_sha256'],
        'data_manifest_sha256': PROTOCOL['data_manifest_sha256'],
        'split_sha256': PROTOCOL['split_sha256'],
        'ae_train_ids': AE_TRAIN_IDS, 'prop_train_ids': PROP_TRAIN_IDS,
        'validation_ids': list(range(60, 80)),
        'development_ids': list(range(80, 120)),
        'ae_terminal_pass': 10, 'prop_terminal_pass': 60,
        'response_training_or_selection': False, 'final_test_used': False})
    ae, norm = fit_ae(folder, manifest, baseline)
    del baseline
    gc.collect()
    prop, stats = fit_prop(folder, ae, norm, manifest)
    D.evaluate(folder, ae, norm, prop, stats, manifest, 2)
    for mode in ('ae_reconstruction', 'latent'):
        summary = folder / mode / 'development/source_horizon_summary.csv'
        table = pd.read_csv(summary)
        assert len(table) == 6 and set(table['horizon']) == {100, 150, 200}
        assert set(table['source']) == set(SOURCES) and table['total'].eq(40).all()
    M.dump(folder / 'completed.json', {'status': 'completed',
        'job_id': os.environ.get('PBS_JOBID'),
        'ae_terminal_checkpoint_sha256': M.sha(folder / 'ae_terminal.pt'),
        'prop_terminal_checkpoint_sha256': M.sha(folder / 'prop_terminal.pt'),
        'ae_reconstruction_summary_sha256': M.sha(folder / 'ae_reconstruction/development/source_horizon_summary.csv'),
        'autonomous_summary_sha256': M.sha(folder / 'latent/development/source_horizon_summary.csv'),
        'development_ids': list(range(80, 120)), 'sources': SOURCES,
        'horizons': [100, 150, 200], 'final_test_used': False,
        'total_wall_seconds': time.monotonic() - started,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == '__main__':
    main()
