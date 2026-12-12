"""Differentiable frame-zero route with absolute physical K, including exact zero."""
from __future__ import annotations
import copy
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'hpc/experiments/mini_temperature200_ae40_node_geometry'),
                str(ROOT / 'hpc/experiments/mini_temperature200_ae40_node_joint10')]
import rank_nodes as original
from precision_packer import batch_delta_graphs
from lss.dynamics.training import latent_step


def spring_mapping(info, graph):
    """Physical bond order and the index of its value at every graph edge copy."""
    bonds = list(info['bonds'].items())
    if len({pair for pair, _ in bonds}) != len(bonds) or len({typ for _, typ in bonds}) != len(bonds):
        raise ValueError('Physical spring identity is not one-to-one')
    lookup = {pair: i for i, (pair, _) in enumerate(bonds)}
    copies = []
    for a, b in graph.edge_index.T.tolist():
        pair = tuple(sorted((int(a), int(b))))
        if pair not in lookup:
            raise ValueError(f'Graph edge lacks physical spring {pair}')
        copies.append(lookup[pair])
    if set(copies) != set(range(len(bonds))):
        raise ValueError('Physical spring absent from graph')
    baseline = torch.tensor([info['coeff'][typ][1] for _, typ in bonds], dtype=torch.float64)
    graph_k = graph.reference_context_edge_attr[:, 3].double()
    if not torch.allclose(graph_k, baseline[torch.tensor(copies)], atol=5.1e-7, rtol=0):
        raise ValueError('Graph and physical spring K disagree')
    return bonds, torch.tensor(copies, dtype=torch.long), baseline


def rollout_latents(bundle, sim, atoms, delta, delta_k, edge_to_spring, baseline_k, targets=(1,5,10,20,50)):
    if len(sim) != 1:
        raise ValueError('Autonomous route requires frame zero only')
    graph = sim[0]
    pairs = graph.edge_index.long()
    if delta.shape != (len(atoms), 2) or edge_to_spring.shape != (pairs.shape[1],) or delta_k.ndim != 1 or baseline_k.shape != delta_k.shape:
        raise ValueError('Independent edit shape mismatch')
    if bool((edge_to_spring < 0).any()) or bool((edge_to_spring >= len(delta_k)).any()):
        raise ValueError('Invalid physical spring mapping')
    move = delta.double()
    physical_k = baseline_k.double() + delta_k.double()
    if bool((physical_k < -1e-12).any()):
        raise ValueError('Negative physical spring K')
    k_edge = physical_k[edge_to_spring]
    half = graph.reference_box_half_extent.double()
    box = 2*half
    source = torch.as_tensor(atoms, dtype=torch.float64)
    _, rest = original.min_image(source+move, pairs, box)
    if bool((rest <= 0).any()) or not bool(torch.isfinite(k_edge).all()):
        raise ValueError('Invalid physical edit')
    item = copy.copy(graph)
    base = graph.x.double()
    item.x = base.clone()
    item.x[:, :2] = base[:, :2] + move/half
    if hasattr(graph, 'pos') and isinstance(graph.pos, torch.Tensor):
        item.pos = item.x[:, :2]
    vector0, length0 = original.min_image(base[:, :2], pairs, graph.box_tensor.double())
    vector, length = original.min_image(item.x[:, :2], pairs, graph.box_tensor.double())
    stored = graph.edge_attr.double()
    item.edge_attr = torch.cat((stored[:, :2]+vector-vector0,
        (stored[:, 2]+length-length0)[:, None], k_edge[:, None]), dim=1)
    reference0 = graph.reference_context_positions[:, :2].double()
    vector0, length0 = original.min_image(reference0, pairs, box)
    reference = reference0+move
    vector, length = original.min_image(reference, pairs, box)
    stored_ref = graph.reference_context_edge_attr.double()
    item.reference_context_positions = reference
    item.reference_context_edge_attr = torch.cat((stored_ref[:, :2]+vector-vector0,
        (stored_ref[:, 2]+length-length0)[:, None], k_edge[:, None]), dim=1)
    params = bundle['params']
    packed = batch_delta_graphs([[item]], [(0,0)], pos_dim=2, device='cpu',
        node_feature_mode=params['node_feature_mode'], edge_mode=params['edge_mode'])
    norm = bundle['normalizers']
    node = (packed['node_feature']-norm['node_feature_mean'])/norm['node_feature_std']
    edge = (packed['edge_attr']-norm['edge_mean'])/norm['edge_std']
    ref_edge = (packed['ref_edge_attr']-norm['ref_edge_mean'])/norm['ref_edge_std']
    ae = bundle['ae']
    z, _ = ae.encode(node, packed['ref_pos'], edge, ref_edge,
                     packed['edge_index'], packed['batch'])
    context = ae.encode_reference_graph(packed['ref_pos'], ref_edge, packed['edge_index']).mean(dim=0)
    outputs = {}
    state = z[0]
    for frame in range(1, max(targets)+1):
        state = latent_step(bundle['dyn'], state, bundle['latent_stats'], loss_mode='delta', context=context)
        if frame in targets:
            outputs[frame] = state
    return z[0], context, outputs
