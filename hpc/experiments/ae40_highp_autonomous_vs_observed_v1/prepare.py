"""Freeze matched autonomous and observed node edits from pristine originals."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_highp_autonomous_vs_observed_v1"
CAL = ROOT / "notebooks/results/ae40_matched_inter_direction_v1"
PROP = ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_propagator_seed123"
IDS = (85, 107, 115)
FRAMES = (1, 5, 10, 20, 50)
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "tools/analysis"), str(CODE)]
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_matched_inter_rerank10_v1 import prepare as rerank
from hpc.experiments.ae40_matched_inter_direction_v1.calibration import interpolate
from lss.dynamics._compat.training import LatentNormalizer
from lss.dynamics.training import encode_frame_latent, encode_reference_context, latent_step
from lss.dynamics.propagator import make_latent_propagator
from independent_route import latent
from route import rollout_latents


def load_models():
    recipe = json.loads((PROP / "propagator_recipe.json").read_text())
    raw = torch.load(PROP / "propagator.pt", map_location="cpu", weights_only=False)
    cfg = recipe["config"]
    if (cfg["propagator_model"], cfg["propagator_loss"], cfg["propagator_use_static_context"],
        cfg["propagator_context_pool"], cfg["graph_context_dim"], cfg["ae_config"]["latent_dim"]) != \
       ("delta_mlp", "delta", True, "mean", 16, 2):
        raise ValueError("Frozen propagator recipe changed")
    model = make_latent_propagator(2, 64, model_type="delta_mlp", context_dim=16,
                                    graph_context_dim=16).double().eval()
    model.load_state_dict(raw["dyn_state_dict"])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    keys = ("z_mean", "z_std", "dz_mean", "dz_std", "z_next_mean", "z_next_std",
            "context_mean", "context_std")
    stats = LatentNormalizer.from_dict({key: raw["stats"][key].double() for key in keys})
    return model, stats


def directions_for_schedule():
    calibration = json.loads((CAL / "calibration.json").read_text())
    with np.load(CAL / "calibration_paths.npz") as saved:
        paths = {name: saved[name] for name in ("ids", "progress", "z")}
    if paths["ids"].tolist() != list(range(60, 80)) or \
       calibration["calibration_ids"] != list(range(60, 80)):
        raise ValueError("Calibration IDs changed")
    for frame in FRAMES:
        error = float(np.max(np.abs(paths["progress"][:, frame] - 2e-5*frame)))
        if error > 1e-7:
            raise ValueError(f"Calibration progress differs from imposed schedule: {frame}, {error}")
    directions = {}
    for frame in FRAMES:
        progress = 2e-5 * frame  # erate=-1e-5, timestep=.01, 200 MD steps/frame.
        low = np.mean([interpolate(paths["progress"][i-60], paths["z"][i-60], progress)
                       for i in calibration["low_ids"]], axis=0)
        high = np.mean([interpolate(paths["progress"][i-60], paths["z"][i-60], progress)
                        for i in calibration["high_ids"]], axis=0)
        difference = high-low
        magnitude = float(np.linalg.norm(difference))
        if not np.isfinite(magnitude) or magnitude <= 0:
            raise ValueError("Undefined calibration direction")
        directions[str(frame)] = (difference/magnitude).tolist()
    return directions


def canonical_zero_edit_check(bundle, sim, states):
    """Compare the precision route with the saved model's canonical float32 route."""
    ae = copy.deepcopy(bundle["ae"]).float().eval()
    dyn = copy.deepcopy(bundle["dyn"]).float().eval()
    normalizers = {key: value.float() for key, value in bundle["normalizers"].items()}
    stats = LatentNormalizer.from_dict({key: value.float() for key, value in
        bundle["latent_stats"].as_dict().items()})
    z = encode_frame_latent(ae, [sim[0]], 0, pos_dim=2,
        node_feature_mode="normalized_delta", normalizers=normalizers, device="cpu")
    context = encode_reference_context(ae, [sim[0]], pos_dim=2,
        normalizers=normalizers, device="cpu", pool_mode="mean")
    maximum = 0.0
    for frame in range(1, 51):
        z = latent_step(dyn, z, stats, loss_mode="delta", context=context)
        if frame in states:
            maximum = max(maximum, float((z.double()-states[frame].detach()).abs().max()))
    if not math.isfinite(maximum) or maximum > 1e-3:
        raise ValueError(f"Canonical float32/precision rollout parity failed: {maximum}")
    return maximum


def projections(arm, bundle, sim, atoms, delta, directions):
    if arm == "rollout":
        _, _, states = rollout_latents(bundle, sim, atoms, delta, FRAMES)
        return [states[frame].dot(torch.as_tensor(directions[str(frame)], dtype=torch.float64))
                for frame in FRAMES]
    zero_k = torch.zeros(sim[0].edge_index.shape[1], dtype=torch.float64)
    return [latent(bundle, sim, atoms, delta, zero_k, frame).dot(
        torch.as_tensor(directions[str(frame)], dtype=torch.float64)) for frame in FRAMES]


def score(arm, bundle, sim, atoms, delta, directions):
    return torch.stack(projections(arm, bundle, sim, atoms, delta, directions)).mean()


def ranked(arm, bundle, sim, info, delta, directions):
    x = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
    terms = projections(arm, bundle, sim, info["atoms"], x, directions)
    gradients = [torch.autograd.grad(term, x, retain_graph=i < len(terms)-1)[0].detach().numpy()
                 for i, term in enumerate(terms)]
    norms = np.linalg.norm(np.stack(gradients), axis=2).mean(axis=0)
    movable = np.flatnonzero(~info["fixed"].detach().cpu().numpy().astype(bool)).tolist()
    count = math.ceil(.05*len(movable))
    if count < 1 or not np.isfinite(norms).all():
        raise ValueError("Undefined node rank")
    return sorted(movable, key=lambda node: (-float(norms[node]), node))[:count]


def directional_check(arm, bundle, sim, atoms, delta, direction, directions, rest):
    x = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.grad(score(arm, bundle, sim, atoms, x, directions), x)[0]
    unit = torch.tensor(direction, dtype=torch.float64)
    unit /= unit.norm()
    analytic = float((gradient*unit).sum())
    ladder = []
    for fraction in (1e-3, 5e-4, 2.5e-4):
        eps = fraction*rest
        plus = float(score(arm, bundle, sim, atoms, x.detach()+eps*unit, directions))
        minus = float(score(arm, bundle, sim, atoms, x.detach()-eps*unit, directions))
        numeric = (plus-minus)/(2*eps)
        if not np.isfinite([analytic, numeric]).all() or \
           abs(numeric-analytic) > max(1e-4, .05*abs(analytic)):
            raise ValueError(f"Nonzero directional gradient mismatch: {analytic}, {numeric}")
        ladder.append({"fraction_mean_rest": fraction, "numeric": numeric})
    return {"analytic": analytic, "ladder": ladder}


def stage(index, arm, probe=False):
    if index not in IDS or arm not in ("rollout", "observed"):
        raise ValueError("Out-of-scope network or arm")
    torch.set_num_threads(4)
    protocol = json.loads((CODE / "protocol.json").read_text())
    for path, expected in ((base.MODEL, protocol["ae_sha256"]),
                           (PROP / "propagator.pt", protocol["propagator_sha256"]),
                           (base.MANIFEST, protocol["manifest_sha256"]),
                           (CAL / "calibration.json", protocol["calibration_sha256"]),
                           (CAL / "calibration_paths.npz", protocol["calibration_paths_sha256"])):
        if base.sha(path) != expected:
            raise ValueError(f"Pinned artifact changed: {path}")
    frame_input = (0,) if arm == "rollout" else (0, *FRAMES)
    info, bundle, sim, input_audit, rank = observed.load_inputs(index, frame_input)
    if arm == "rollout" and len(sim) != 1:
        raise ValueError("Autonomous arm loaded future target frames")
    script = info["script"].read_text()
    required = ("timestep 0.01", "fix compression all deform 1 x erate -1e-05 units box remap x",
                "dump trajectory all custom 200", "run 299800")
    if any(script.count(token) != 1 for token in required):
        raise ValueError("Imposed compression schedule changed")
    directions = directions_for_schedule()
    dyn, stats = load_models()
    bundle["dyn"] = dyn
    bundle["latent_stats"] = stats
    rest = float(np.mean([row[2] for row in info["coeff"].values()]))
    delta = np.zeros_like(info["atoms"])
    q0 = float(score(arm, bundle, sim, info["atoms"], torch.tensor(delta), directions))
    if not math.isfinite(q0):
        raise ValueError("Nonfinite original objective")
    zero_k = torch.zeros(sim[0].edge_index.shape[1], dtype=torch.float64)
    z0_expected = latent(bundle, [sim[0]], info["atoms"], torch.tensor(delta), zero_k, 0).detach()
    z0, context, states = rollout_latents(bundle, [sim[0]], info["atoms"],
                                          torch.tensor(delta), FRAMES)
    z0_error = float((z0-z0_expected).abs().max())
    if z0_error > 1e-10 or not torch.isfinite(context).all() or \
       not all(torch.isfinite(value).all() for value in states.values()):
        raise ValueError("Zero-edit autonomous route parity/finite check failed")
    canonical_error = canonical_zero_edit_check(bundle, sim, states) if probe else None
    if probe:
        order = ranked(arm, bundle, sim, info, delta, directions)
        x = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
        gradient = torch.autograd.grad(score(arm, bundle, sim, info["atoms"], x, directions), x)[0].detach().numpy()
        direction = np.zeros_like(delta); direction[order] = -gradient[order]
        direction /= np.linalg.norm(direction[order], axis=1).max()
        check = directional_check(arm, bundle, sim, info["atoms"], delta, direction, directions, rest)
        base.dump(OUT / f"probe_{index}_{arm}.json", {"q0": q0, "z0_parity": z0_error,
            "canonical_float32_full50_max_error": canonical_error,
            "selected_nodes": order, "gradient_check": check,
            "input_audit": input_audit, "protocol_sha256": base.sha(CODE / "protocol.json")})
        return
    q = q0; trace = []; fd_check = None
    for step in range(1, 11):
        nodes = ranked(arm, bundle, sim, info, delta, directions)
        x = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
        gradient = torch.autograd.grad(score(arm, bundle, sim, info["atoms"], x, directions), x)[0].detach().numpy()
        direction = np.zeros_like(delta); direction[nodes] = -gradient[nodes]
        maximum = float(np.linalg.norm(direction[nodes], axis=1).max())
        if not np.isfinite(maximum) or maximum <= 0:
            raise ValueError("Undefined group gradient")
        direction /= maximum
        attempts = []; accepted = False
        for halve in range(9):
            candidate = delta + (.01*rest/2**halve)*direction
            ok, reason = rerank.feasible(info, candidate, delta)
            qc = None
            if ok:
                qc = float(score(arm, bundle, sim, info["atoms"], torch.tensor(candidate), directions))
                if not math.isfinite(qc):
                    ok = False; reason = "nonfinite_q"
                elif qc >= q-1e-12:
                    ok = False; reason = "insufficient_ml_decrease"
            attempts.append({"halvings": halve, "accepted": ok, "reason": reason, "q": qc})
            if ok:
                if fd_check is None:
                    fd_check = directional_check(arm, bundle, sim, info["atoms"], delta,
                                                 direction, directions, rest)
                delta = candidate; q = qc; accepted = True; break
        trace.append({"step": step, "nodes": nodes, "accepted": accepted,
                      "q": q, "attempts": attempts})
    nodes = np.flatnonzero(np.any(delta != 0, axis=1)).tolist()
    vectors = delta[nodes]
    condition_id = f"node_low_{index:05d}_{arm}_s10"
    ok, reason = rerank.feasible(info, delta, np.zeros_like(delta))
    row = {"condition_id": condition_id, "trajectory_id": index, "arm": arm,
           "node_ids": nodes, "requested_delta_xy": vectors.tolist(),
           "feasible": bool(ok), "infeasible_reason": None if ok else reason,
           "q0": q0, "q_final": q, "q_gain": q0-q, "accepted_steps": sum(t["accepted"] for t in trace),
           "distinct_moved_count": len(nodes), "mean_rest": rest}
    if ok:
        lines, node_changes, spring_changes = base.exporter.edited_file(info, list(zip(nodes, vectors)), [])
        actual = np.zeros_like(delta)
        for change in node_changes:
            actual[change["node_id"]] = change["actual_delta_xy"]
        rounded_ok, rounded_reason = rerank.feasible(info, actual, np.zeros_like(delta))
        if not rounded_ok:
            row.update(feasible=False, infeasible_reason="rounded_"+rounded_reason)
        else:
            directory = OUT / "frozen_inputs" / condition_id
            directory.mkdir(parents=True, exist_ok=False)
            network = directory / "network.lmp"
            run_script = directory / "in.compression"
            network.write_text("".join(lines))
            run_script.write_text(script.replace("run 299800", "run 10000"))
            if any(abs(change["edited_k"]-change["original_k"]) > 1e-10 for change in spring_changes):
                raise ValueError("Spring K changed")
            row.update(network_path=str(network.relative_to(OUT)), network_sha256=base.sha(network),
                       script_path=str(run_script.relative_to(OUT)), script_sha256=base.sha(run_script),
                       node_changes=node_changes, spring_changes=spring_changes)
    stage_path = OUT / "stage" / f"network_{index:05d}_{arm}.json"
    base.dump(stage_path, {"trajectory_id": index, "arm": arm, "input_audit": input_audit,
        "source_network_sha256": base.sha(info["network"]),
        "source_trajectory_sha256": input_audit["target_trajectory_sha256"],
        "original_fixed_side_indices": json.loads((observed.PARENT / "frozen_designs.json").read_text())["networks"][str(index)]["original_fixed_side_indices"],
        "thermal_seed": info["record"]["thermal_seed"], "schedule": {str(f): 2e-5*f for f in FRAMES},
        "directions": directions, "unedited_rollout_latents": {str(f): states[f].detach().tolist() for f in FRAMES},
        "zero_edit_z0_parity": z0_error, "q0": q0, "trace": trace, "fd_check": fd_check,
        "conditions": [row], "job_id": os.getenv("PBS_JOBID"),
        "protocol_sha256": base.sha(CODE / "protocol.json")})
    base.dump(OUT / "stage" / f"network_{index:05d}_{arm}_receipt.json",
              {"stage_sha256": base.sha(stage_path), "job_id": os.getenv("PBS_JOBID"),
               "trajectory_id": index, "arm": arm, "feasible": int(row["feasible"]), "total": 1})
    print(index, arm, "q_gain", q0-q, "feasible", row["feasible"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--arm", choices=("rollout", "observed"), required=True)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    stage(args.index, args.arm, args.probe)
