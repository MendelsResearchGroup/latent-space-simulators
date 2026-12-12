"""Read-only replay of corrected intra gradients for the original five networks.

Outputs only diagnostic JSON; never ranks into a production stage or runs physics.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / 'hpc/experiments/mini_temperature200_ae40_node_geometry'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT.parent / 'MetaForge/src'),
                str(ROOT / 'tools/analysis'),
                str(ROOT / 'hpc/experiments/mini_temperature200_frames500'), str(PRIOR)]
import rank_nodes as old
from precision_route import latent

IDS = (80, 95, 106, 115, 119)
FRAMES = (1, 5, 10, 20, 50)
SAVED = old.OUT / 'v2/stage1'
FROZEN = ROOT / 'notebooks/results/mini_temperature200_ae40_node_geometry_larger/fixed_boundary_v2'
OUT = ROOT / 'notebooks/results/mini_temperature200_ae40_intra_motion10_precisionfix/audit_original5_precision'


def cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else None


def measure(index: int) -> dict:
    if index not in IDS:
        raise ValueError(index)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    recipe = json.loads((old.MODEL / 'recipe.json').read_text())
    bundle = old._load_ae_cache(old.MODEL / 'ae.pt', recipe['config'], device='cpu')
    if bundle['params']['edge_mode'] != 'compact_stored':
        raise ValueError('Unexpected edge mode')
    bundle['ae'].eval()
    for parameter in bundle['ae'].parameters():
        parameter.requires_grad_(False)
    manifest = json.loads(old.MANIFEST.read_text())
    record = manifest['datasets']['stiffness_low']['records'][index]
    if old.sha(Path(record['trajectory_path'])) != record['trajectory_sha256']:
        raise ValueError('Original trajectory hash mismatch')
    sim = old.load_one(bundle, manifest, 'stiffness_low', index)[:51]
    if len(sim) != 51:
        raise ValueError('Expected 51 observed frames')
    network = old.ORIGINALS / f'network_{index:05d}' / 'network.lmp'
    lines = network.read_text().splitlines(keepends=True)
    atoms, _ = old.original_atoms(lines, len(sim[0].x))
    coeff, bonds = old.parse_lammps_data(lines)
    pairs = [tuple(sorted(map(int, p))) for p in sim[0].edge_index.T.tolist()]
    if set(pairs) != set(bonds):
        raise ValueError('Original topology mismatch')
    k = np.asarray([coeff[bonds[p]][1] for p in pairs])
    rest = np.asarray([coeff[bonds[p]][2] for p in pairs])
    if np.max(abs(k - sim[0].reference_context_edge_attr[:, 3].numpy())) > 5.1e-7:
        raise ValueError('Physical/model K mismatch')
    w = torch.tensor(k * rest, dtype=torch.float32)
    bundle['ae'].double()
    bundle['normalizers'] = {key: (value.double() if isinstance(value, torch.Tensor) else value)
                             for key, value in bundle['normalizers'].items()}
    delta = torch.zeros((len(atoms), 2), dtype=torch.float64, requires_grad=True)
    z0 = latent(bundle, sim, atoms, w, delta, 0)
    parity = {}
    for frame in (0,) + FRAMES:
        z = latent(bundle, sim, atoms, w, delta, frame).detach()
        parity[str(frame)] = float((z - old.standard(bundle, sim, frame)).abs().max())
        bundle['ae'].double()
    if max(parity.values()) > 1e-5:
        raise ValueError(f'Zero-edit parity failed: {parity}')
    gradients = []
    for frame in FRAMES:
        z = latent(bundle, sim, atoms, w, delta, frame)
        previous = latent(bundle, sim, atoms, w, delta, frame - 1)
        tangent = z.detach() - previous.detach()
        tangent /= tangent.norm()
        gradients.append(torch.autograd.grad((z - z0).dot(tangent), delta, retain_graph=True)[0].detach())
    stacked = torch.stack(gradients)
    score = stacked.norm(dim=2).mean(0).numpy()
    signed = stacked.mean(0).numpy()
    saved_dir = SAVED / f'network_{index:05d}'
    old_selection = json.loads((saved_dir / 'selection.json').read_text())
    if old_selection['model_sha256'] != old.sha(old.MODEL / 'ae.pt') or old_selection['network_sha256'] != old.sha(network):
        raise ValueError('Saved v2 model/network hash mismatch')
    graph = pd.read_csv(saved_dir / 'node_gradients.csv')
    graph = graph[graph.objective == 'intra'].sort_values('node_id')
    if graph.node_id.tolist() != list(range(len(atoms))):
        raise ValueError('Saved gradient rows mismatch')
    fixed = graph.fixed.to_numpy(bool)
    if np.flatnonzero(fixed).tolist() != old_selection['fixed_node_ids']:
        raise ValueError('Saved fixed mask mismatch')
    movable = np.flatnonzero(~fixed).tolist()
    count = math.ceil(.05 * len(movable))
    old_score = graph.score.to_numpy(float)
    old_signed = graph[['signed_gradient_x', 'signed_gradient_y']].to_numpy(float)
    old_order = sorted(movable, key=lambda node: (-old_score[node], node))
    new_order = sorted(movable, key=lambda node: (-score[node], node))
    old_nodes, new_nodes = old_order[:count], new_order[:count]
    frozen = json.loads((FROZEN / 'frozen_selection.json').read_text())
    frozen_rows = frozen['selection'][str(index)]['intra']['top_nodes']
    if [row['node_id'] for row in frozen_rows] != old_nodes:
        raise ValueError('Frozen physical selection differs from saved v2 ranking')
    frozen_conditions = json.loads((FROZEN / 'frozen_designs.json').read_text())['conditions']
    actual = next(row for row in frozen_conditions if row['trajectory_id'] == index
                  and row['objective'] == 'intra' and row['kind'] == 'top' and row['polarity'] == 1)
    if actual['node_ids'] != old_nodes:
        raise ValueError('Frozen design node order mismatch')
    actual_vectors = np.asarray(actual['delta_xy'], dtype=float)
    radius = float(frozen['amplitudes'][str(index)]['achieved_max_displacement'])
    expected_old = old_signed[old_nodes] / np.linalg.norm(old_signed[old_nodes], axis=1).max() * radius
    if np.max(abs(actual_vectors - expected_old)) > 1e-10:
        raise ValueError('Actual frozen vectors mismatch saved v2 gradients')
    def vectors(nodes: list[int]) -> np.ndarray:
        values = signed[nodes]
        return values / np.linalg.norm(values, axis=1).max() * radius
    proposed_old_nodes = vectors(old_nodes)
    proposed_new_nodes = vectors(new_nodes)
    rows = []
    for slot, node in enumerate(old_nodes):
        a, b = actual_vectors[slot], proposed_old_nodes[slot]
        rows.append({'node_id': node, 'old_rank': slot + 1, 'new_rank': new_order.index(node) + 1,
                     'old_score': float(old_score[node]), 'corrected_score': float(score[node]),
                     'old_signed_gradient': old_signed[node].tolist(), 'corrected_signed_gradient': signed[node].tolist(),
                     'actual_frozen_vector': a.tolist(), 'corrected_vector_same_node': b.tolist(),
                     'vector_cosine': cosine(a, b),
                     'relative_vector_error': float(np.linalg.norm(b - a) / np.linalg.norm(a))})
    per_frame = {}
    for j, frame in enumerate(FRAMES):
        past = graph[f'frame{frame}_gradient_norm'].to_numpy(float)
        now = np.linalg.norm(stacked[j].numpy(), axis=1)
        per_frame[str(frame)] = {'old_mean_movable_norm': float(np.mean(past[movable])),
                                 'corrected_mean_movable_norm': float(np.mean(now[movable])),
                                 'relative_norm_error_median_movable': float(np.median(abs(now[movable] - past[movable]) /
                                                                                     np.maximum(past[movable], 1e-12)))}
    old_flat, new_flat = old_signed[movable].ravel(), signed[movable].ravel()
    return {'network_id': index, 'frames': FRAMES, 'model_sha256': old.sha(old.MODEL / 'ae.pt'),
            'trajectory_sha256': record['trajectory_sha256'], 'network_sha256': old.sha(network),
            'saved_gradient_csv_sha256': old.sha(saved_dir / 'node_gradients.csv'),
            'frozen_selection_sha256': old.sha(FROZEN / 'frozen_selection.json'),
            'precision_route_sha256': old.sha(Path(__file__).parent / 'precision_route.py'),
            'precision_packer_sha256': old.sha(Path(__file__).parent / 'precision_packer.py'),
            'zero_edit_parity': parity, 'movable_count': len(movable), 'top_count': count,
            'old_selected': old_nodes, 'corrected_selected': new_nodes,
            'selected_overlap': len(set(old_nodes) & set(new_nodes)),
            'old_vs_corrected_signed_gradient_cosine_all_movable': cosine(old_flat, new_flat),
            'old_vs_corrected_signed_gradient_relative_l2_all_movable': float(np.linalg.norm(new_flat - old_flat) /
                                                                                np.linalg.norm(old_flat)),
            'per_frame': per_frame, 'old_selected_vector_comparison': rows,
            'corrected_selected_proposed_vectors': [{'node_id': node, 'vector': vector.tolist()}
                                                    for node, vector in zip(new_nodes, proposed_new_nodes)],
            'inference_limit': 'Diagnostic replay only; corrected vectors were not physically verified.'}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, choices=IDS, required=True)
    args = parser.parse_args()
    result = measure(args.index)
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / f'network_{args.index:05d}.json'
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'network_id': args.index, 'selected_overlap': result['selected_overlap'],
                      'top_count': result['top_count'],
                      'gradient_cosine': result['old_vs_corrected_signed_gradient_cosine_all_movable']}), flush=True)


if __name__ == '__main__':
    main()
