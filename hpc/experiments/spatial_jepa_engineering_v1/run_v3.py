"""Freeze a matched node-edit pilot using two completed predictors."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[2]
OUT = ROOT / "notebooks/results/spatial_jepa_engineering_v1"
PROTOCOL = CODE / "protocol.json"
P = json.loads(PROTOCOL.read_text())
META = ROOT.parent / "lss-dependencies/MetaForge/src"
OLD = ROOT / "hpc/experiments/mini_temperature200_frames500"
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(META), str(OLD)]
os.environ["LSS_PROJECT_ROOT"] = str(ROOT)

from hpc.experiments.paper_spatial_jepa_evidence_v2 import evaluate_v3 as E
from hpc.experiments.mini_temperature200_ae40_node_joint10.export_design import edited_file
from hpc.experiments.mixed200_max2k_thermal3_v1.generate_replicates import render_seed
from hpc.experiments.ml_only_engineering.thermal_metric import frame_time_ols_p_ratio_torch
# The frozen dynamics loader imports its snapshot's lss package. The
# engineering checker lives in the current shared engineering package.
import lss.engineering
lss.engineering.__path__.append(str(ROOT / "src/lss/engineering"))
from lss.engineering.fast_geometry import FastGeometryChecker
from lss.engineering.geometry import boundary_constraints, local_length_scales
from lss.engineering.planarity import PlanarConstraints
from prepare_rc_node_geometry import original_box
from prepare_rc_physical import parse_lammps_data, sha
from select_rc_node_geometry import original_atoms

V = E.V
Q = P["optimizer"]
HORIZON = 200


def dump(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Frozen input changed: {path}")


def load_models():
    V.DEVICE = V.J.DEVICE = torch.device("cpu")
    V.verify_manifest()
    R = V.H.frozen_modules()
    models = {}
    for arm, protocol in P["models"].items():
        folder = ROOT / protocol["path"]
        for name in ("selected_ae.pt", "selected_prop.pt", "train_statistics.pt"):
            checked(folder / name, protocol[name])
        ae, norm = V.J.warm_model()
        V.S.widen_node_input(ae)
        state = torch.load(folder / "selected_ae.pt", map_location="cpu", weights_only=False)
        ae.load_state_dict(state["ae_state_dict"], strict=True)
        prop = R.RollingHistoryGraphPropagator(attention=True)
        checkpoint = torch.load(folder / "selected_prop.pt", map_location="cpu", weights_only=False)
        prop.load_state_dict(checkpoint["model_state_dict"], strict=True)
        stats = torch.load(folder / "train_statistics.pt", map_location="cpu", weights_only=False)
        models[arm] = (ae.eval().requires_grad_(False), prop.eval().requires_grad_(False), norm, stats)
    return R, models


def read_case(source, ident):
    trajectory = V.J.source_dir(source) / f"network_{ident:05d}.pt"
    directory = trajectory.parent.parent / "runs" / trajectory.stem
    network = directory / "network.lmp"
    script = directory / "in.compression"
    sim = torch.load(trajectory, map_location="cpu", weights_only=False)[:3]
    if len(sim) != 3 or [int(frame.time) for frame in sim] != [0, 200, 400]:
        raise ValueError(f"Bad observed history {source}/{ident}")
    raw = sim[0].clone()
    temperature = P["physics"]["temperature_assignments_K"][P["ids"].index(ident)]
    original_seed = P["physics"]["thermal_seed_bases"][0] + 1 + ident
    if float(raw.temperature_K) != temperature or int(raw.thermal_seed) != original_seed or bool(raw.lj_active):
        raise ValueError(f"Unexpected thermal metadata {source}/{ident}")
    V.J.data.normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
    V.J.data.normalize_dataset_coordinates(sim, mode="position_normalization", pos_dim=2)
    ref = sim[0]
    lines = network.read_text().splitlines(keepends=True)
    coeff, bonds = parse_lammps_data(lines)
    atoms, atom_locations = original_atoms(lines, len(raw.x))
    lower, box = original_box(lines)
    edges = ref.edge_index.numpy()
    if set(map(tuple, edges.T)) != set(bonds):
        raise ValueError(f"Native and model topology differ {source}/{ident}")
    k = np.array([coeff[bonds[tuple(pair)]][1] for pair in edges.T])
    if not np.allclose(k, ref.reference_context_edge_attr[:, 3].numpy(), rtol=1e-6, atol=1e-6):
        raise ValueError(f"Native and model stiffness differ {source}/{ident}")
    sides, fixed, _, _ = boundary_constraints(ref, raw)
    model_box = ref.reference_box_half_extent.numpy() * 2
    info = {
        "lines": lines, "coeff": coeff, "bonds": bonds, "atoms": atoms, "atom_locations": atom_locations,
        "lower": lower, "box": box, "ref": ref, "physical": raw, "fixed": fixed,
        "model_planar": PlanarConstraints(ref.reference_context_positions.numpy(), edges, model_box, .05),
        "physical_planar": PlanarConstraints(atoms, edges, box, .05), "scales": local_length_scales(ref),
    }
    return {
        "source": source, "id": ident, "sim": sim, "info": info, "temperature_K": temperature,
        "sides": {key: list(map(int, value)) for key, value in sides.items()}, "script": script,
        "native_seed": original_seed, "network": network,
        "input_sha256": {str(path): sha(path) for path in (trajectory, network, script)},
    }


def geometry_values(pos, index, box):
    vectors = pos[index[1]] - pos[index[0]]
    vectors = vectors - torch.round(vectors / box) * box
    return torch.cat((vectors, vectors.norm(dim=-1, keepdim=True)), dim=-1)


class Predictor:
    def __init__(self, R, model, case, device):
        ae, prop, norm, stats = model
        self.R = R
        self.dtype = torch.float64 if device.type == "cpu" else torch.float32
        self.device = device
        self.ae = ae.to(device=device, dtype=self.dtype)
        self.prop = prop.to(device=device, dtype=self.dtype)
        self.norm = {key: value.to(device=device, dtype=self.dtype) for key, value in norm.items()}
        self.stats = {key: stats[key].to(device=device, dtype=self.dtype)
                      for key in ("z_mean", "z_std", "dz_mean", "dz_std", "context_mean", "context_std")}
        self.sides = case["sides"]
        ref = case["sim"][0]
        self.observed = self.tensor(torch.stack([frame.x[:, :2] for frame in case["sim"]]))
        self.boxes = [self.tensor(frame.box_tensor) for frame in case["sim"]]
        self.index = ref.edge_index.to(device)
        self.ref_phys = self.tensor(ref.reference_context_positions)
        self.ref_features = self.tensor(ref.reference_context_edge_attr)
        self.center = self.tensor(ref.reference_box_center)
        self.half = self.tensor(ref.reference_box_half_extent)
        self.physical_geometry = geometry_values(self.ref_phys, self.index, self.half * 2)
        self.obs_geometry = [geometry_values(x, self.index, box) for x, box in zip(self.observed, self.boxes)]
        self.stored = [self.tensor(frame.edge_attr) for frame in case["sim"]]
        self.mask = torch.zeros((1, len(self.ref_phys)), dtype=torch.bool, device=device)
        self.visible = self.tensor(np.zeros((len(self.ref_phys), 1)))

    def tensor(self, value):
        return torch.as_tensor(value, dtype=self.dtype, device=self.device)

    def path(self, delta):
        n = self.norm
        ref_phys = self.ref_phys + delta
        # Anchor edit-induced geometry changes to the exact frozen stored features.
        geom = self.ref_features[:, :3] + (
            geometry_values(ref_phys, self.index, self.half * 2) - self.physical_geometry)
        static_edge = torch.cat((geom, self.ref_features[:, 3:]), dim=-1)
        h0 = self.ae.encode_reference_graph(ref_phys, (static_edge - n["ref_edge_mean"]) / n["ref_edge_std"],
                                            self.index)
        observed = self.observed + delta / self.half
        baseline = observed[0]
        scale = (baseline.amax(0) - baseline.amin(0)).clamp_min(1e-6)
        geom = [stored[:, :3] + (geometry_values(x, self.index, box) - original)
                for x, box, stored, original in zip(observed, self.boxes, self.stored, self.obs_geometry)]
        z = []
        for x, values in zip(observed, geom):
            change = values - geom[0]
            edge = torch.cat((change, change[:, 2:] / geom[0][:, 2:].clamp_min(1e-6)), dim=-1)
            node = ((x - baseline) / scale - n["node_feature_mean"]) / n["node_feature_std"]
            encoded = V.S.encode_nodes(self.ae, torch.cat((node, self.visible), dim=-1), h0,
                                        (edge - n["edge_mean"]) / n["edge_std"], self.index)
            z.append(self.ae.pool(encoded))
        history = torch.stack(z)
        context, tokens = self.R.context_features(self.prop, h0.mean(0)[None, :], h0[None, :, :],
                                                  self.mask, self.stats)
        window = history[None, :, :]
        future = []
        for _ in range(3, HORIZON + 1):
            following = self.R.step(self.prop, window, context, self.stats, tokens, self.mask)
            future.append(following[0])
            window = torch.cat((window[:, 1:], following[:, None]), dim=1)
        positions = [observed]
        nodes = len(h0)
        for part in torch.stack(future).split(32):
            batch = torch.arange(len(part), device=self.device).repeat_interleave(nodes)
            decoded = self.ae.decode(part, h0.repeat(len(part), 1), batch).reshape(len(part), nodes, 2)
            positions.append(baseline + (decoded * n["target_std"] + n["target_mean"]) * scale)
        return torch.cat(positions) * self.half + self.center, history, h0

    def fit(self, delta):
        physical, _, _ = self.path(delta)
        return frame_time_ols_p_ratio_torch(physical.double(), self.sides)

    def score(self, delta):
        fit = self.fit(delta)
        if not eligible(fit):
            return None
        return fit["p_ratio"]


def eligible(fit):
    return fit["valid"] and float(fit["fitted_axial_total_strain"].detach()) <= -.001


def native_export(case, delta):
    info = case["info"]
    moves = [(node, delta[node]) for node in np.flatnonzero(np.any(delta != 0, axis=1))]
    lines, nodes, springs = edited_file(info, moves, [])
    rounded, _ = original_atoms(lines, len(delta))
    np.testing.assert_allclose(rounded - info["atoms"], delta, atol=6e-11, rtol=0)
    coeff, bonds = parse_lammps_data(lines)
    if bonds != info["bonds"] or any(coeff[key][1] != before[1] for key, before in info["coeff"].items()):
        raise ValueError("Native export changed topology or stiffness")
    if not moves and lines != info["lines"]:
        raise ValueError("Zero-edit export is not byte-identical")
    return "".join(lines), rounded - info["atoms"], nodes, springs


def candidate_step(delta, direction, support, max_step, cap):
    candidate = delta.copy()
    candidate[support] += max_step * direction
    norms = np.linalg.norm(candidate[support], axis=1).clip(min=1e-20)
    candidate[support] *= np.minimum(1, cap / norms)[:, None]
    return candidate


def optimize(case, predictor, checker, sign, support, initial_p, rest):
    zero = np.zeros_like(case["info"]["atoms"])
    delta, current_p = zero.copy(), initial_p
    trace = []
    for step in range(Q["max_updates"]):
        variable = predictor.tensor(delta).requires_grad_()
        value = predictor.score(variable)
        if value is None:
            raise ValueError("Accepted reference has invalid predicted strain")
        gradient, = torch.autograd.grad(sign * value, variable)
        direction = -gradient[support].detach().cpu().numpy().astype(float)
        norm = np.linalg.norm(direction, axis=1).max()
        if not np.isfinite(norm):
            raise ValueError("Nonfinite edit gradient")
        if norm == 0:
            trace.append({"step": step, "reason": "zero_gradient", "accepted": False})
            break
        direction /= norm
        attempts = []
        for halve in range(Q["max_halvings"] + 1):
            candidate = candidate_step(delta, direction, support,
                                       rest * Q["max_step_fraction_mean_rest"] / 2**halve,
                                       rest * Q["max_displacement_fraction_mean_rest"])
            valid, reason = checker.check(candidate, delta)
            if valid:
                with torch.no_grad():
                    result = predictor.score(predictor.tensor(candidate))
                predicted = float(result) if result is not None else None
                valid = predicted is not None and sign * (current_p - predicted) > Q["strict_improvement"]
                reason = "accepted" if valid else "ml_invalid_or_no_strict_improvement"
            else:
                predicted = None
            attempts.append({"halvings": halve, "reason": reason, "predicted_p": predicted})
            if valid:
                delta, current_p = candidate, predicted
                break
        trace.append({"step": step + 1, "accepted": valid, "attempts": attempts})
        if not valid:
            break
    return delta, trace


def freeze(case, name, delta, row):
    if row["status"] != "frozen":
        return row
    directory = OUT / "designs" / name
    directory.mkdir(parents=True, exist_ok=False)
    network, rounded, nodes, springs = native_export(case, delta)
    network_path = directory / "network.lmp"
    network_path.write_text(network)
    raw = case["script"].read_text()
    required = ("run 20000", "run 299800", "timestep 0.01", "dump trajectory all custom 200",
                "fix compression all deform 1 x erate -1e-05 units box remap x")
    if any(raw.count(token) != 1 for token in required):
        raise ValueError(f"Native protocol drift: {case['script']}")
    scripts = []
    for base in P["physics"]["thermal_seed_bases"]:
        seed = base + 1 + case["id"]
        text = render_seed(raw, case["native_seed"], seed).replace("run 299800", "run 40000")
        path = directory / f"in.seed_{seed}"
        path.write_text(text)
        scripts.append({"seed": seed, "path": str(path.relative_to(OUT)), "sha256": sha(path)})
    return {**row, "network": str(network_path.relative_to(OUT)), "network_sha256": sha(network_path),
            "scripts": scripts, "nodes": nodes, "incident_springs": springs,
            "max_displacement": float(np.linalg.norm(rounded, axis=1).max()),
            "displacement_l2": float(np.linalg.norm(rounded)), "moved_nodes": len(nodes)}


def optimize_case(R, models, case, device):
    info = case["info"]
    zero = np.zeros_like(info["atoms"])
    checker = FastGeometryChecker(info)
    valid, reason = checker.check(zero, zero)
    rest = float(np.mean([value[2] for value in info["coeff"].values()]))
    label = f"{case['source']}_{case['id']:05d}"
    common = {"source": case["source"], "id": case["id"], "temperature_K": case["temperature_K"],
              "sides": case["sides"], "source_sha256": case["input_sha256"], "mean_rest": rest}
    original = f"{label}_original"
    rows = [freeze(case, original, zero, {**common, "condition": original, "arm": "original",
                                          "status": "frozen" if valid else "failed", "reason": reason})]
    for arm, model in models.items():
        initial, gradient = None, None
        if valid:
            predictor = Predictor(R, model, case, device)
            variable = predictor.tensor(zero).requires_grad_()
            baseline = predictor.fit(variable)
            if eligible(baseline):
                gradient, = torch.autograd.grad(baseline["p_ratio"], variable)
                initial = float(baseline["p_ratio"].detach())
                axial_initial = float(baseline["fitted_axial_total_strain"].detach())
                scores = np.linalg.norm(gradient.detach().cpu().numpy(), axis=1)
                movable = np.flatnonzero(~info["fixed"].numpy())
                ranked = sorted(movable.tolist(), key=lambda node: (-scores[node], node))
                support = ranked[:math.ceil(Q["support_fraction_movable"] * len(movable))]
                if not np.isfinite(scores).all() or not support:
                    raise ValueError("Invalid gradient ranking")
        for direction in Q["directions"]:
            name = f"{label}_{arm}_{direction}"
            row = {**common, "condition": name, "arm": arm, "direction": direction,
                   "status": "failed", "reason": reason if not valid else "invalid_original_predicted_p"}
            if initial is not None:
                sign = 1 if direction == "lower" else -1
                delta, trace = optimize(case, predictor, checker, sign, support, initial, rest)
                _, rounded, _, _ = native_export(case, delta)
                okay, reason = checker.check(rounded, delta)
                with torch.no_grad():
                    final = predictor.fit(predictor.tensor(rounded)) if okay else None
                final_valid = final is not None and eligible(final)
                row.update(status="frozen" if final_valid else "failed", support=support,
                           reason=reason if not okay else ("valid" if final_valid else "invalid_rounded_prediction"),
                           trace=trace, predicted_original_p=initial,
                           predicted_original_axial_strain=axial_initial,
                           predicted_axial_strain=float(final["fitted_axial_total_strain"]) if final_valid else None,
                           predicted_p=float(final["p_ratio"]) if final_valid else None)
                row = freeze(case, name, delta, row)
            rows.append(row)
    return rows


def compatibility(R, models):
    receipts = []
    for source in P["sources"]:
        ident = P["ids"][0]
        case = read_case(source, ident)
        native_export(case, np.zeros_like(case["info"]["atoms"]))
        sim, _ = E.load_network(source, ident)
        for arm, model in models.items():
            ae, prop, norm, stats = model
            with torch.no_grad():
                record = E.record_for(R, ae, norm, sim)
                _, _, baseline = R.rollout_paths(prop, [record], stats, ae, norm)[0]
                baseline_fit = frame_time_ols_p_ratio_torch(torch.as_tensor(baseline), case["sides"])
            predictor = Predictor(R, copy.deepcopy(model), case, torch.device("cpu"))
            delta = predictor.tensor(np.zeros_like(case["info"]["atoms"])).requires_grad_()
            physical, history, h0 = predictor.path(delta)
            fit = frame_time_ols_p_ratio_torch(physical, case["sides"])
            nerr = float((physical.detach() - baseline).abs().max())
            perr = abs(float(fit["p_ratio"].detach() - baseline_fit["p_ratio"]))
            zerr = float((history.detach() - record["z"][:3]).abs().max())
            herr = float((h0.detach() - record["record"]["h0"]).abs().max())
            if max(nerr, perr, zerr, herr) > 1e-4 or not np.isfinite([nerr, perr, zerr, herr]).all():
                raise ValueError(f"Zero-edit parity failed {source}/{arm}: {nerr}, {perr}, {zerr}, {herr}")
            grad, = torch.autograd.grad(fit["p_ratio"], delta)
            movable = np.flatnonzero(~case["info"]["fixed"].numpy())
            node = int(movable[np.argmax(np.abs(grad.detach().numpy()[movable, 0]))])
            direction = torch.zeros_like(delta)
            direction[node, 0] = 1
            trial = predictor.tensor(np.zeros_like(case["info"]["atoms"]))
            trial[node, 0] = 1e-4
            checker = FastGeometryChecker(case["info"])
            feasible, reason = checker.check(trial.numpy(), np.zeros_like(trial.numpy()))
            if not feasible:
                raise ValueError(f"Finite-difference fixture infeasible {source}: {reason}")
            _, _, _, springs = native_export(case, trial.numpy())
            if not springs or len(springs) != int((case["info"]["ref"].edge_index == node).sum()):
                raise ValueError("Incident rest-length edit mismatch")
            trial.requires_grad_()
            value = predictor.score(trial)
            derivative, = torch.autograd.grad(value, trial)
            eps = 1e-5
            with torch.no_grad():
                numeric = float((predictor.score(trial + direction * eps) -
                                 predictor.score(trial - direction * eps)) / (2 * eps))
            analytic = float(derivative[node, 0])
            if abs(numeric - analytic) > max(1e-5, 0.05 * abs(analytic)) or not np.isfinite(numeric):
                raise ValueError(f"Gradient mismatch {source}/{arm}: {numeric}, {analytic}")
            receipt = {"source": source, "id": ident, "arm": arm, "position_error_max": nerr,
                       "p_error": perr, "z_error_max": zerr, "h0_error_max": herr,
                       "gradient_node": node, "fd": numeric, "analytic": analytic,
                       "zero_edit_p": float(fit["p_ratio"].detach()), "zero_edit_grad": grad.detach().tolist(),
                       "source_sha256": case["input_sha256"]}
            receipts.append(receipt)
            print("PARITY", source, arm, nerr, perr, numeric, analytic, flush=True)
    return receipts


def gpu_compatibility(R, models, inputs, receipt, device):
    checks = []
    for row in receipt["checks"]:
        case = inputs[row["source"], row["id"]]
        predictor = Predictor(R, models[row["arm"]], case, device)
        delta = predictor.tensor(np.zeros_like(case["info"]["atoms"])).requires_grad_()
        fit = predictor.fit(delta)
        gradient, = torch.autograd.grad(fit["p_ratio"], delta)
        cpu_gradient = np.asarray(row["zero_edit_grad"])
        gpu_gradient = gradient.detach().cpu().numpy()
        p_error = abs(float(fit["p_ratio"].detach()) - row["zero_edit_p"])
        grad_error = np.linalg.norm(gpu_gradient - cpu_gradient) / max(np.linalg.norm(cpu_gradient), 1e-8)
        if not np.isfinite([p_error, grad_error]).all() or p_error > 1e-4 or grad_error > .05:
            raise ValueError(f"GPU compatibility failed: {row['source']}/{row['arm']}: {p_error}, {grad_error}")
        checks.append({"source": row["source"], "arm": row["arm"], "p_error_abs": p_error,
                       "gradient_error_relative_l2": float(grad_error)})
    return checks


def main(action):
    started = time.monotonic()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    R, models = load_models()
    code = {name: sha(CODE / name) for name in ("protocol.json", "run_v3.py", "verify_v3.py")}
    if action == "check":
        dump(OUT / "compatibility.json", {"code_sha256": code, "checks": compatibility(R, models),
                                         "elapsed_seconds": time.monotonic() - started})
        return
    receipt = OUT / "compatibility.json"
    compatibility_receipt = json.loads(receipt.read_text())
    prior_cpu_code = {name: sha(CODE / name) for name in ("protocol.json", "run_v2.py", "verify_v2.py")}
    if compatibility_receipt["code_sha256"] != prior_cpu_code:
        raise ValueError("Compatibility receipt code identity changed")
    device = torch.device("cuda")
    checked(Path(P["physics"]["lammps"]), P["physics"]["lammps_sha256"])
    inputs = {(source, ident): read_case(source, ident) for source in P["sources"] for ident in P["ids"]}
    resolved = {"code_sha256": code, "models": P["models"], "compatibility_sha256": sha(receipt),
                "host": platform.node(), "environment": sys.executable, "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(device), "cudnn_enabled": torch.backends.cudnn.enabled, "pid": os.getpid(),
                "gpu_compatibility": gpu_compatibility(R, models, inputs, compatibility_receipt, device),
                "source_sha256": {f"{s}_{i}": case["input_sha256"] for (s, i), case in inputs.items()}}
    dump(OUT / "frozen_protocol.json", resolved)
    print("READY", resolved["gpu_compatibility"], flush=True)
    all_rows = []
    for (source, ident), case in inputs.items():
        tick = time.monotonic()
        rows = optimize_case(R, models, case, device)
        all_rows.extend(rows)
        dump(OUT / f"stage_{source}_{ident:05d}.json", rows)
        print("FROZEN", source, ident, len(all_rows), f"network_seconds={time.monotonic()-tick:.2f}",
              flush=True)
    if len(all_rows) != P["final_designs"] or len({r["condition"] for r in all_rows}) != len(all_rows):
        raise ValueError("Incomplete global freeze")
    dump(OUT / "global_freeze.json", {"code_sha256": code, "designs": all_rows,
                                     "frozen_protocol_sha256": sha(OUT / "frozen_protocol.json"),
                                     "elapsed_seconds": time.monotonic() - started,
                                     "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                                     "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "optimize"))
    action = parser.parse_args().action
    # Native PyTorch GRU keeps gradients available in frozen evaluation mode.
    with torch.backends.cudnn.flags(enabled=False):
        main(action)
