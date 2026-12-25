"""Physical boundary p-ratio scoring for frozen latent trajectories.

The fit is the engineering OLS10–50 estimator on reconstructed physical
positions. Response labels are targets for validation only, never decoder inputs.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

import numpy as np
import torch

from hpc.experiments.lens_local_cv_v1 import gradients as G
from lss.dynamics import spatial_jepa_lowt as SPATIAL


FRAMES = 51
FIT = np.arange(10, 51, dtype=np.float64)
SOURCES = ("node_low", "stiffness_low")
SIDES = ("left", "right", "top", "bottom")


@dataclass(frozen=True)
class Network:
    source: str
    index: int
    nodes: int
    context: torch.Tensor
    reference: torch.Tensor
    scale: torch.Tensor
    half: torch.Tensor
    center: torch.Tensor
    sides: dict[str, np.ndarray]
    true_p: float


@dataclass(frozen=True)
class Prepared:
    ae: torch.nn.Module
    target_mean: torch.Tensor
    target_std: torch.Tensor
    networks: tuple[Network, ...]
    total_per_source: int


def _source(ref) -> str:
    dataset = str(ref.source_dataset)
    if dataset.startswith("mini_node"):
        return "node_low"
    if dataset.startswith("mini_stiff"):
        return "stiffness_low"
    raise ValueError(f"Unexpected low-T source: {dataset}")


def _boundary_p(positions: np.ndarray, sides: dict[str, np.ndarray]) -> tuple[float | None, str | None]:
    if positions.ndim != 3 or positions.shape[0] != FRAMES or positions.shape[2] != 2:
        raise ValueError("Expected 51 physical position frames with two coordinates")
    if not np.isfinite(positions).all():
        return None, "nonfinite_positions"
    width = positions[:, sides["right"], 0].mean(1) - positions[:, sides["left"], 0].mean(1)
    height = positions[:, sides["top"], 1].mean(1) - positions[:, sides["bottom"], 1].mean(1)
    if abs(width[0]) <= 1e-12 or abs(height[0]) <= 1e-12:
        return None, "degenerate_frame_zero_boundary"
    axial = (width - width[0]) / width[0]
    transverse = (height - height[0]) / height[0]
    slope_x = float(np.polyfit(FIT, axial[10:51], 1)[0])
    slope_y = float(np.polyfit(FIT, transverse[10:51], 1)[0])
    if not math.isfinite(slope_x) or not math.isfinite(slope_y) or abs(slope_x) <= 1e-12:
        return None, "undefined_axial_fit"
    p = -slope_y / slope_x
    return (float(p), None) if math.isfinite(p) else (None, "nonfinite_p")


def prepare(ae: torch.nn.Module, norm: dict, simulations: list) -> Prepared:
    """Cache static decoder context and exact 51-frame physical p targets."""
    parameter = next(ae.parameters())
    if parameter.device.type != "cpu" or parameter.dtype != torch.float32:
        raise ValueError("The frozen AE must be CPU float32")
    if not simulations:
        raise ValueError("At least one complete simulation is required")
    normalizers = {key: value.detach().cpu().float() for key, value in norm.items()}
    ae.eval()
    contexts, _ = SPATIAL.prepared(ae, normalizers, simulations)
    networks = []
    seen = set()
    counts = {source: 0 for source in SOURCES}
    for sim, context in zip(simulations, contexts):
        if len(sim) < FRAMES:
            raise ValueError("A simulation lacks 51 frames")
        ref = sim[0]
        if str(getattr(ref, "coordinate_normalization", "")) != "position_normalization":
            raise ValueError("Expected position-normalized low-T graphs")
        source, index = _source(ref), int(ref.source_sim_id)
        if (source, index) in seen:
            raise ValueError(f"Duplicate simulation: {source}/{index}")
        seen.add((source, index))
        counts[source] += 1
        nodes = len(ref.x)
        if context.shape[0] != nodes:
            raise ValueError(f"Decoder context node count changed: {source}/{index}")
        sides = {key: np.asarray(value, dtype=np.int64)
                 for key, value in G.directional_side_indices_from_box(ref, quantile=.1).items()
                 if key in SIDES}
        if set(sides) != set(SIDES) or any(len(x) == 0 or np.any(x < 0) or np.any(x >= nodes)
                                                for x in sides.values()):
            raise ValueError(f"Invalid fixed boundary groups: {source}/{index}")
        half = ref.reference_box_half_extent[:2].detach().cpu().double()
        center = ref.reference_box_center[:2].detach().cpu().double()
        reference = ref.x[:, :2].detach().cpu().float()
        scale = (reference.max(0).values - reference.min(0).values).clamp_min(1e-6)
        true_positions = np.stack([(graph.x[:, :2].detach().cpu().double() * half + center).numpy()
                                   for graph in sim[:FRAMES]])
        true_p, failure = _boundary_p(true_positions, sides)
        if failure is not None:
            raise ValueError(f"Invalid true physical p {source}/{index}: {failure}")
        # Use identical precision for both parity checks. Strains are only ~1e-3,
        # so subtracting spans in float32 can shift the fitted ratio.
        historical_p, _ = G.path_progress(sim)
        cached_p, _ = _boundary_p(np.stack([g.x[:, :2].numpy() for g in sim[:FRAMES]]), sides)
        physical_p, _ = _boundary_p(np.stack([g.x[:, :2].double().numpy() for g in sim[:FRAMES]]), sides)
        if (not math.isclose(cached_p, historical_p, rel_tol=0, abs_tol=1e-8)
                or not math.isclose(true_p, physical_p, rel_tol=0, abs_tol=1e-8)):
            raise ValueError(f"Engineering p parity failed {source}/{index}")
        networks.append(Network(source, index, nodes, context.detach().cpu().float(),
                                reference, scale, half, center, sides, true_p))
    if not counts[SOURCES[0]] or counts[SOURCES[0]] != counts[SOURCES[1]]:
        raise ValueError(f"Source cohorts must be nonempty and balanced: {counts}")
    return Prepared(ae, normalizers["target_mean"], normalizers["target_std"],
                    tuple(networks), counts[SOURCES[0]])


def evaluate(prepared: Prepared, z: torch.Tensor) -> dict:
    """Decode each 51-frame path in one batch and score both sources equally."""
    if not isinstance(z, torch.Tensor) or z.device.type != "cpu" or z.dtype != torch.float32:
        raise ValueError("z must be a CPU float32 tensor")
    if z.shape != (len(prepared.networks), FRAMES, 2):
        raise ValueError(f"Expected z shape {(len(prepared.networks), FRAMES, 2)}")
    rows = []
    all_finite = True
    with torch.inference_mode():
        for i, network in enumerate(prepared.networks):
            if not bool(torch.isfinite(z[i]).all()):
                rows.append(dict(source=network.source, index=network.index,
                                 true_p=network.true_p, predicted_p=None,
                                 valid=False, failure="nonfinite_latent", frames_valid=0,
                                 frames_total=FRAMES))
                all_finite = False
                continue
            batch = torch.arange(FRAMES, dtype=torch.long).repeat_interleave(network.nodes)
            context = network.context.repeat(FRAMES, 1)
            decoded = prepared.ae.decode(z[i], context, batch)
            if decoded.shape != (FRAMES * network.nodes, 2):
                raise ValueError(f"Decoder position shape changed: {network.source}/{network.index}")
            target = decoded * prepared.target_std + prepared.target_mean
            normalized = network.reference[None] + target.reshape(FRAMES, network.nodes, 2) * network.scale
            positions = (normalized.double() * network.half + network.center).numpy()
            predicted_p, failure = _boundary_p(positions, network.sides)
            if not np.isfinite(positions).all():
                all_finite = False
            rows.append(dict(source=network.source, index=network.index,
                             true_p=network.true_p, predicted_p=predicted_p,
                             valid=failure is None, failure=failure,
                             frames_valid=FRAMES if failure is None else 0,
                             frames_total=FRAMES))
    valid_per_source = {source: sum(row["valid"] for row in rows if row["source"] == source)
                        for source in SOURCES}
    source_r2 = {}
    for source in SOURCES:
        subset = [row for row in rows if row["source"] == source]
        if len(subset) != prepared.total_per_source or valid_per_source[source] != len(subset):
            source_r2[source] = None
            continue
        truth = np.asarray([row["true_p"] for row in subset])
        predicted = np.asarray([row["predicted_p"] for row in subset])
        denominator = float(np.square(truth - truth.mean()).sum())
        value = 1.0 - float(np.square(predicted - truth).sum()) / denominator if denominator > 0 else float("nan")
        source_r2[source] = value if math.isfinite(value) else None
    valid_score = all_finite and all(value is not None for value in source_r2.values())
    score = float(statistics.mean(source_r2.values())) if valid_score else None
    return dict(score=score, source_r2=source_r2,
                valid_per_source=valid_per_source, total_per_source=prepared.total_per_source,
                all_finite=all_finite, eligible_for_selection=valid_score, rows=rows)
