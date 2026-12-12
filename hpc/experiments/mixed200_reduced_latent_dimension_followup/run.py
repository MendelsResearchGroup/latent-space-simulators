"""Matched reduced-T latent-dimension follow-up: frozen LR2D or fresh raw4D AE."""
from __future__ import annotations

import argparse
import copy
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
import latent as L
from lss.dynamics.canonical import (CanonicalDynamicsConfig,
                                    make_canonical_autoencoder,
                                    make_canonical_propagator)
from lss.dynamics.experiment import seed_everything

ROOT = Path(os.environ['LSS_PROJECT_ROOT'])
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'notebooks/results/mixed200_reduced_latent_dimension_followup'
PROTOCOL = json.loads((CODE / 'protocol.json').read_text())
TRAIN_IDS = PROTOCOL['train_ids']
SOURCES = PROTOCOL['sources']
VAL_FRAMES = (50, 100, 200)
PROP_STARTS = tuple(range(1, 492))


def imported(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C = imported('frozen_reduced_count_run', ROOT / PROTOCOL['frozen_helpers']['count_run'])
P = imported('frozen_reduced_prop_run', ROOT / PROTOCOL['frozen_helpers']['prop_run'])


def inputs():
    for label, key in [('count_run','count_run_sha256'), ('prop_run','prop_run_sha256'),
                       ('matched_common','matched_common_sha256'),
                       ('matched_latent','matched_latent_sha256')]:
        assert M.sha(ROOT / PROTOCOL['frozen_helpers'][label]) == PROTOCOL['frozen_helpers'][key]
    manifest_path = ROOT / PROTOCOL['data_manifest']
    split_path = ROOT / PROTOCOL['split']
    assert M.sha(manifest_path) == PROTOCOL['data_manifest_sha256']
    assert M.sha(split_path) == PROTOCOL['split_sha256']
    assert M.sha(ROOT / PROTOCOL['matched_d2_baseline']) == PROTOCOL['matched_d2_baseline_sha256']
    manifest, split = json.loads(manifest_path.read_text()), json.loads(split_path.read_text())
    assert manifest['status'] == 'complete' and split['sources'] == SOURCES
    assert split['train_ids_by_count']['20'] == TRAIN_IDS
    assert split['validation_ids'] == list(range(60, 80))
    assert split['development_ids'] == list(range(80, 120))
    for name in SOURCES:
        cache = manifest['datasets'][name]
        assert M.sha(Path(cache['cache_path'])) == cache['cache_sha256']
    return manifest, split


def ae_model(dim: int, norm: dict):
    model = make_canonical_autoencoder(pos_dim=2, node_feature_dim=2,
        edge_feature_dim=4, reconstruction_dim=2,
        config=CanonicalDynamicsConfig(latent_dim=dim))
    model.edge_mode = 'compact_stored'
    model.set_edge_normalization(norm['edge_mean'], norm['edge_std'],
                                 norm['ref_edge_mean'], norm['ref_edge_std'])
    return model


def load_ae(path: Path, dim: int):
    bundle = torch.load(path, map_location='cpu', weights_only=False)
    assert bundle['latent_dim'] == dim and bundle['target'] == 'raw'
    assert bundle['training_last_frame'] == 499 and bundle['seed'] == 123
    norm = bundle['normalizers']
    model = ae_model(dim, norm)
    model.load_state_dict(bundle['model_state_dict'], strict=True)
    model.eval().requires_grad_(False)
    return model, norm


def fit_ae4(folder: Path, manifest: dict, train_sims: list, val_sims: list):
    norm = C.BASE.raw_normalizers(train_sims, 499)
    train_targets = C.BASE.target_cache(train_sims, 'raw', 499)
    val_targets = C.BASE.target_cache(val_sims, 'raw', 499)
    model = ae_model(4, norm)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i,t) for i in range(len(train_sims)) for t in range(500)]
    assert len(rows) == 20000
    history, best, steps = [], float('inf'), 0
    started = time.monotonic()
    for epoch in range(61):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0, len(rows), 32):
            part = rows[start:start+32]
            loss = C.BASE.objective(model, norm, train_sims, train_targets, part, target='raw')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
        score, by_source = C.ae_validation(model, norm, val_sims, val_targets, SOURCES)
        assert np.isfinite(score) and all(np.isfinite(v) for v in by_source.values())
        history.append({'epoch':epoch, 'optimizer_steps':steps,
            'train_raw_loss':total/len(rows), 'val_raw':score,
            **{f'val_raw_{n}':v for n,v in by_source.items()}})
        pd.DataFrame(history).to_csv(folder/'ae_history.csv', index=False)
        print('AE4', epoch, score, flush=True)
        if score < best-1e-8:
            best, best_epoch = score, epoch
            torch.save({'model_state_dict':copy.deepcopy(model.state_dict()),
                'normalizers':{k:v.cpu() for k,v in norm.items()}, 'latent_dim':4,
                'target':'raw', 'seed':123, 'selected_epoch':best_epoch,
                'selected_validation_loss':best, 'training_last_frame':499,
                'source':C.source_spec(manifest, SOURCES, TRAIN_IDS, list(range(60,80)))},
                folder/'ae.pt')
    selected, norm = load_ae(folder/'ae.pt', 4)
    M.dump(folder/'ae_fit_completed.json', {'status':'completed',
        'job_id':os.environ.get('PBS_JOBID'), 'selected_epoch':best_epoch,
        'selected_validation_loss':best, 'optimizer_steps':steps,
        'unique_train_graphs':len(rows), 'passes':61,
        'checkpoint_sha256':M.sha(folder/'ae.pt'),
        'parameter_count':sum(p.numel() for p in selected.parameters()),
        'train_wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    return selected, norm


def fit_prop(folder: Path, ae, norm, dim: int, train_sims: list, val_sims: list):
    train, val = M.prepare_records(train_sims), M.prepare_records(val_sims)
    C.add_latents(ae, norm, train_sims, train, list(range(500)))
    C.add_latents(ae, norm, val_sims, val, [0,1])
    assert all(record['z'].shape == (500,dim) for record in train)
    assert all(record['z'].shape == (2,dim) for record in val)
    validation_items = [{'record':record, 'z':record['z'],
                         'context':record['context'], 'source':record['source']}
                        for record in val]
    stats = P.statistics(train)
    seed_everything(123)
    model = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=dim))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rows = [(i,t) for i in range(40) for t in PROP_STARTS]
    assert len(rows) == 19640
    arm = {'history':1, 'loss_horizon':8}
    history, best, steps = [], float('inf'), 0
    started = time.monotonic()
    for epoch in range(60):
        random.shuffle(rows)
        model.train()
        total = 0.0
        for start in range(0, len(rows), 32):
            part = rows[start:start+32]
            loss = P.training_loss(model, arm, stats, train, part)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += float(loss.detach()) * len(part)
        score, by_source = P.validate(model, 1, stats, validation_items, ae, norm)
        assert np.isfinite(score) and all(np.isfinite(v) for v in by_source.values())
        history.append({'epoch':epoch, 'optimizer_steps':steps,
            'train_standardized_free_run_mse':total/len(rows),
            'val_autonomous_physical_position_mse':score,
            **{f'val_{name}':v for name,v in by_source.items()}})
        pd.DataFrame(history).to_csv(folder/'latent_history.csv', index=False)
        print('PROP', folder.name, epoch, score, flush=True)
        if not np.isfinite(best) or score < best*(1-1e-6):
            best, best_epoch = score, epoch
            torch.save({'model_state_dict':copy.deepcopy(model.state_dict()),
                'stats':stats, 'selected_epoch':best_epoch, 'validation_mse':best},
                folder/'latent.pt')
    selected = torch.load(folder/'latent.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model_state_dict'])
    model.eval().requires_grad_(False)
    M.dump(folder/'latent_fit_completed.json', {'status':'completed',
        'job_id':os.environ.get('PBS_JOBID'), 'selected_epoch':best_epoch,
        'selected_validation_mse':best, 'relative_selection_tolerance':1e-6,
        'optimizer_steps':steps, 'unique_starts_per_pass':len(rows), 'passes':60,
        'checkpoint_sha256':M.sha(folder/'latent.pt'),
        'ae_checkpoint_sha256':M.sha(folder/'ae.pt'),
        'trained_parameter_count':sum(p.numel() for p in model.parameters()),
        'fit_wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    return model, stats


@torch.no_grad()
def evaluate(folder: Path, ae, norm, prop, stats, manifest: dict, dim: int):
    paths = {'ae_reconstruction':[], 'latent':[]}
    split = {'sources':SOURCES, 'development_ids':list(range(80,120))}
    for sim in M.development_sims(manifest, split):
        record = M.prepare_record(sim)
        record['h0'] = L.static_reference(ae, norm, sim)
        context = record['h0'].mean(0)
        z0,z1 = L.encode_times(ae, norm, sim, [0,1])
        assert z0.shape == z1.shape == (dim,)
        previous, current = z0, z1
        future = []
        for _ in range(2,201):
            following = P.step(prop, 1, stats, previous[None], current[None],
                               context[None]).squeeze(0)
            previous, current = current, following
            future.append(following)
        decoded = L.decode_many(ae, norm, record, torch.stack(future))
        autonomous = torch.cat((record['positions'][:2], decoded), dim=0)
        truth = M.physical_truth(record)
        autonomous_xy = M.physical_xy(record, autonomous)
        autonomous_xy[:2] = truth[:2]
        paths['latent'].append((record, truth, autonomous_xy))
        z_all = L.encode_times(ae, norm, sim, list(range(201)))
        reconstruction = L.decode_many(ae, norm, record, z_all)
        paths['ae_reconstruction'].append((record, truth, M.physical_xy(record, reconstruction)))
    for rows in paths.values():
        M.assert_baseline_truth_parity(rows)
    for mode, rows in paths.items():
        C.score_paths(folder, mode, rows, SOURCES)


def main(arm_name: str):
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    seed_everything(123)
    manifest, split = inputs()
    arm = PROTOCOL['arms'][arm_name]
    dim = arm['latent_dim']
    folder = OUT / arm_name
    folder.mkdir(parents=True, exist_ok=False)
    M.dump(folder/'recipe.json', {'arm':arm_name, 'latent_dim':dim, 'physical_dim':2,
        'seed':123, 'job_id':os.environ.get('PBS_JOBID'),
        'protocol_sha256':M.sha(CODE/'protocol.json'),
        'code_manifest_sha256':M.sha(CODE/'manifest.json'),
        'data_manifest_sha256':M.sha(ROOT/PROTOCOL['data_manifest']),
        'split_sha256':M.sha(ROOT/PROTOCOL['split']),
        'train_ids':TRAIN_IDS, 'validation_ids':list(range(60,80)),
        'development_ids':list(range(80,120)), 'prop_training_starts':[1,491],
        'prop_validation_frames':VAL_FRAMES, 'response_training_or_selection':False,
        'final_test_used':False})
    train_sims, val_sims = C.load_partitions(manifest,
        {'sources':SOURCES, 'train_ids':TRAIN_IDS})
    if arm_name == 'lr3e5_d2':
        checkpoint = ROOT / arm['ae_checkpoint']
        assert M.sha(checkpoint) == arm['ae_sha256']
        ae, norm = load_ae(checkpoint, 2)
        (folder/'ae.pt').symlink_to(checkpoint)
        M.dump(folder/'ae_fit_completed.json', {'status':'reused',
            'source_job_id':'4801602.zeus-master', 'checkpoint_sha256':arm['ae_sha256'],
            'ae_retrained':False})
    else:
        assert arm_name == 'baseline_d4' and dim == 4
        ae, norm = fit_ae4(folder, manifest, train_sims, val_sims)
    prop, stats = fit_prop(folder, ae, norm, dim, train_sims, val_sims)
    del train_sims, val_sims
    evaluate(folder, ae, norm, prop, stats, manifest, dim)
    M.dump(folder/'completed.json', {'status':'completed',
        'job_id':os.environ.get('PBS_JOBID'), 'latent_dim':dim, 'physical_dim':2,
        'ae_checkpoint_sha256':M.sha(folder/'ae.pt'),
        'latent_checkpoint_sha256':M.sha(folder/'latent.pt'),
        'development_sources':SOURCES, 'development_ids':list(range(80,120)),
        'horizons':(100,150,200), 'final_test_used':False,
        'total_wall_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=tuple(PROTOCOL['arms']), required=True)
    main(parser.parse_args().arm)
