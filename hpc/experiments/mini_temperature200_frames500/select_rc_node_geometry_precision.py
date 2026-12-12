"""Precision diagnostic for ID107's failed float32 finite-difference gate.

The frozen encoder weights and exact perturbation ladder are unchanged. Packing
retains the production float32 feature calculation, then the encoder forward is
performed in float64 to reduce subtraction error between nearby outputs.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

import select_rc_node_geometry as original
from lss.dynamics.simulation import batch_delta_graphs

standard_ae = None
load_bundle = original.load_experiment_bundle
standard_encode = original.encode_frame_latent


def double_bundle(*args, **kwargs):
    global standard_ae
    bundle = load_bundle(*args, **kwargs)
    standard_ae = copy.deepcopy(bundle["ae"])
    bundle["ae"] = bundle["ae"].double()
    bundle["normalizers"] = {key: value.double() if isinstance(value, torch.Tensor) else value
                             for key, value in bundle["normalizers"].items()}
    return bundle


def float32_standard(_ae, sim, frame, **kwargs):
    kwargs["normalizers"] = {key: value.float() if isinstance(value, torch.Tensor) else value
                             for key, value in kwargs["normalizers"].items()}
    return standard_encode(standard_ae, sim, frame, **kwargs)


def double_latent(bundle, sim, atoms, delta, frame):
    ref = sim[0]
    edge_index = ref.edge_index.long()
    half = ref.reference_box_half_extent.to(delta)
    atom_tensor = torch.as_tensor(atoms, dtype=delta.dtype)
    box = 2 * half
    old_rest = original.min_image(atom_tensor, edge_index, box)[1]
    new_rest = original.min_image(atom_tensor + delta, edge_index, box)[1]
    if (new_rest <= 0).any():
        raise ValueError("Collapsed original rest length")
    stiffness = ref.reference_context_edge_attr[:, 3] + (1 / new_rest - 1 / old_rest)
    shifted = []
    for graph in sim[:frame + 1]:
        item = copy.copy(graph)
        item.x = graph.x.clone()
        item.x[:, :2] = graph.x[:, :2] + delta / half
        if hasattr(graph, "pos") and isinstance(graph.pos, torch.Tensor):
            item.pos = item.x[:, :2]
        vector, length = original.min_image(item.x[:, :2], edge_index, graph.box_tensor.to(delta))
        item.edge_attr = torch.cat([vector, length[:, None], stiffness[:, None]], dim=1)
        shifted.append(item)
    physical_ref = ref.reference_context_positions[:, :2] + delta
    vector, length = original.min_image(physical_ref, edge_index, box)
    shifted[0].reference_context_positions = physical_ref
    shifted[0].reference_context_edge_attr = torch.cat([vector, length[:, None], stiffness[:, None]], dim=1)
    packed = batch_delta_graphs([shifted], [(0, frame)], pos_dim=2, device="cpu",
                                node_feature_mode=bundle["params"]["node_feature_mode"],
                                edge_mode=bundle["params"]["edge_mode"])
    norms = bundle["normalizers"]
    node = (packed["node_feature"].double() - norms["node_feature_mean"]) / norms["node_feature_std"]
    edge = (packed["edge_attr"].double() - norms["edge_mean"]) / norms["edge_std"]
    reference = (packed["ref_edge_attr"].double() - norms["ref_edge_mean"]) / norms["ref_edge_std"]
    z, _ = bundle["ae"].encode(node, packed["ref_pos"].double(), edge, reference,
                                packed["edge_index"], packed["batch"])
    return z[0]


def main():
    index = 107
    out = original.ROOT / "notebooks/results/mini_temperature200_rc_edge_sensitivity/node_geometry_diverse5_mean01/stage1/network_00107"
    failure_log = out.parents[1] / "logs/stage1_4713223.zeus-master.log"
    v1_sha = original.sha(Path(original.__file__))
    original.load_experiment_bundle = double_bundle
    original.encode_frame_latent = float32_standard
    original.latent_for_delta = double_latent
    try:
        original.main(index, out)
    except Exception as error:
        original.dump(out.parent / "network_00107_precision_failure.json", {
            "source_script_sha256": v1_sha, "precision_script_sha256": original.sha(Path(__file__)),
            "float32_failure_log_sha256": original.sha(failure_log),
            "status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    path = out / "selection_stage1.json"
    record = json.loads(path.read_text())
    numeric = record["finite_diff_ladder"]
    analytic = float(numeric[0]["analytic"])
    reference_analytic = 0.007621400989592075
    if abs(analytic - reference_analytic) > .05 * abs(reference_analytic):
        raise ValueError(f"Float64 encoder analytic gradient shifted >5%: {analytic}")
    record["float32_script_sha256"] = v1_sha
    record["script_sha256"] = original.sha(Path(__file__))
    record["float32_failure_log_sha256"] = original.sha(failure_log)
    record["precision_diagnostic"] = {
        "model_weights": "frozen seed123 AE, cast to float64 without training",
        "feature_packing": "unchanged production float32 packing, cast to float64 before encoder",
        "ladder_fractions_mean_rest": [.001, .002, .005],
        "float32_analytic": reference_analytic,
        "float64_encoder_analytic": analytic,
        "analytic_relative_difference": abs(analytic - reference_analytic) / abs(reference_analytic),
        "gate": "at least two of three finite differences within max(1e-4, 5% analytic)"}
    original.dump(path, record)


if __name__ == "__main__":
    main()
