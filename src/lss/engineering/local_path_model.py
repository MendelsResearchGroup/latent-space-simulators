"""Frozen-AE local path sensitivities and geometry-only teacher-forced reconstruction."""
from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from graph_utils.box import Box

from lss.data import normalize_dataset_coordinates, normalize_dataset_edges, tag_simulation_source
from lss.dynamics.training import decode_latent_positions
from lss.engineering.latent_direction import encode_with_k, grouped_springs


def physical_inverse(normalized_positions: torch.Tensor, reference) -> torch.Tensor:
    """Invert the reference-box coordinate map without severing tensor gradients."""
    if getattr(reference, "coordinate_normalization", None) != "position_normalization":
        raise ValueError("Expected a position-normalized reference graph")
    half = reference.reference_box_half_extent[:2].to(normalized_positions)
    center = reference.reference_box_center[:2].to(normalized_positions)
    return normalized_positions[..., :2] * half + center


def geometry_simulation_from_physical(
    template_graphs: Sequence,
    reference_positions: np.ndarray,
    reference_box: np.ndarray,
    supplied_positions: np.ndarray,
    supplied_boxes: np.ndarray,
    physical_k_by_pair: Mapping[tuple[int, int], float],
    *,
    source: str,
    index: int,
) -> list:
    """Use supplied positions/boxes with a fixed original reference and stiffness.

    Frame zero is the high-precision original reference. Later frames use only
    supplied physical geometry; their spring K and reference context remain the
    original network's values. This is teacher forcing, not a forecast.
    """
    positions = np.asarray(supplied_positions, dtype=np.float64)
    boxes = np.asarray(supplied_boxes, dtype=np.float64)
    reference_positions = np.asarray(reference_positions, dtype=np.float64)
    reference_box = np.asarray(reference_box, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[-1] != 2 or \
       boxes.shape != (len(positions), 4) or reference_positions.shape != positions.shape[1:] or \
       reference_box.shape != (4,) or len(template_graphs) != len(positions):
        raise ValueError("Physical trajectory/reference/template shapes disagree")
    if len(positions) < 2 or not np.isfinite(positions).all() or \
       not np.isfinite(boxes).all() or not np.isfinite(reference_positions).all() or \
       not np.isfinite(reference_box).all():
        raise ValueError("Physical trajectory/reference invalid")
    originals = list(template_graphs)
    base_edges = originals[0].edge_index.long()
    base_pairs = [tuple(sorted(map(int, pair))) for pair in base_edges.T.tolist()]
    if set(base_pairs) != set(physical_k_by_pair) or len(base_pairs) != len(set(base_pairs)):
        raise ValueError("Original physical K mapping does not match unique stored springs")
    k = torch.as_tensor([physical_k_by_pair[pair] for pair in base_pairs], dtype=torch.float64)
    if not torch.isfinite(k).all() or bool((k <= 0).any()):
        raise ValueError("Original physical spring K must be positive and finite")
    output = []
    for t, template in enumerate(originals):
        if not torch.equal(template.edge_index.long(), base_edges):
            raise ValueError(f"Original template topology changed at frame {t}")
        graph = copy.deepcopy(template)
        physical_position = reference_positions if t == 0 else positions[t]
        bounds = reference_box if t == 0 else boxes[t]
        if bounds[1] <= bounds[0] or bounds[3] <= bounds[2]:
            raise ValueError(f"Invalid physical box at frame {t}")
        graph.x = torch.as_tensor(physical_position.copy(), dtype=torch.float64)
        graph.box = Box(*map(float, bounds), -0.1, 0.1)
        if getattr(graph, "pos", None) is not None:
            graph.pos = graph.x.clone()
        edge = graph.edge_attr.detach().double().clone()
        if edge.ndim != 2 or edge.shape[0] != len(base_pairs) or edge.shape[1] < 4:
            raise ValueError(f"Original edge feature shape changed at frame {t}")
        source_index, target_index = base_edges
        vector = graph.x[target_index, :2] - graph.x[source_index, :2]
        period = torch.as_tensor([bounds[1]-bounds[0], bounds[3]-bounds[2]], dtype=torch.float64)
        vector = vector - torch.round(vector/period) * period
        edge[:, :2] = vector
        edge[:, 2] = torch.linalg.vector_norm(vector, dim=1)
        edge[:, 3] = k
        graph.edge_attr = edge
        output.append(graph)
    normalize_dataset_edges([output], edge_multiplicity=1, edge_vector_dim=2)
    normalize_dataset_coordinates([output], mode="position_normalization", pos_dim=2)
    tag_simulation_source(output, source)
    for graph in output:
        graph.source_sim_id = index
    return output


def path_stiffness_derivative(bundle64: dict, sim: list, physical_k_by_pair: Mapping,
                              *, stage_frame: int, tangent_frame: int) -> dict:
    """Differentiate the fixed original latent tangent projection at one frame."""
    if not 0 <= stage_frame < tangent_frame < len(sim):
        raise ValueError("Stage/tangent frame outside supplied trajectory")
    pairs, group_index, _ = grouped_springs(sim)
    if set(pairs) != set(physical_k_by_pair):
        raise ValueError("Physical spring map differs from encoded graph")
    k = torch.tensor([physical_k_by_pair[pair] for pair in pairs],
                     dtype=torch.float64, requires_grad=True)
    z_stage = encode_with_k(bundle64, sim, frame=stage_frame,
                            group_index=group_index, physical_k=k)
    with torch.no_grad():
        z_tangent = encode_with_k(bundle64, sim, frame=tangent_frame,
                                 group_index=group_index, physical_k=k)
    motion = z_tangent-z_stage.detach()
    norm = torch.linalg.vector_norm(motion)
    if not torch.isfinite(norm) or float(norm) <= 1e-12:
        raise ValueError("Original local latent tangent is undefined")
    unit = (motion/norm).detach()
    if z_stage.numel() != 2:
        raise ValueError("Declared AE20 local latent must be two-dimensional")
    jac = torch.stack([torch.autograd.grad(z_stage[j], k, retain_graph=True)[0]
                       for j in range(2)])
    gradient = unit @ jac
    if not torch.isfinite(jac).all() or not torch.isfinite(gradient).all():
        raise ValueError("Nonfinite local latent derivative")
    return {"pairs": pairs, "group_index": group_index,
            "physical_k": k.detach(), "z_stage": z_stage.detach(),
            "z_tangent": z_tangent.detach(), "unit_tangent": unit,
            "jacobian_dz_dk": jac.detach(), "projection_gradient_dk": gradient.detach()}


def teacher_forced_positions(bundle: dict, sim: list,
                             physical_k_by_pair: Mapping[tuple[int, int], float],
                             frames: Sequence[int]) -> dict:
    """Reconstruct supplied physical frames with original K/static context only."""
    if not frames or any(frame < 0 or frame >= len(sim) for frame in frames):
        raise ValueError("Requested reconstruction frames outside supplied trajectory")
    pairs, group_index, _ = grouped_springs(sim)
    if set(pairs) != set(physical_k_by_pair):
        raise ValueError("Original K mapping differs from encoded graph")
    dtype = next(bundle["ae"].parameters()).dtype
    k = torch.as_tensor([physical_k_by_pair[pair] for pair in pairs], dtype=dtype)
    latent, normalized, physical = [], [], []
    with torch.no_grad():
        for frame in frames:
            z = encode_with_k(bundle, sim, frame=int(frame),
                              group_index=group_index, physical_k=k)
            reconstructed = decode_latent_positions(
                bundle["ae"], sim, z, int(frame), pos_dim=2,
                ae_target_mode=bundle["params"]["ae_target_mode"],
                normalizers=bundle["normalizers"], device="cpu")
            latent.append(z.detach().cpu().numpy())
            normalized.append(reconstructed.detach().cpu().numpy())
            physical.append(physical_inverse(reconstructed, sim[0]).detach().cpu().numpy())
    return {"z": np.stack(latent), "reconstructed_normalized_positions": np.stack(normalized),
            "reconstructed_physical_positions": np.stack(physical)}
