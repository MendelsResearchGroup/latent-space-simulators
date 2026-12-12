"""Freeze sparse AE1 PC1-gradient designs after both original references exist."""
from __future__ import annotations

import importlib.util
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import ACQUISITION, EARLY, OUT, PRIOR, ROOT, declared_protocol, dump, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PRIOR / "code_snapshot/src"))
from graph_utils import directional_side_indices_from_box
from lss.dynamics.training import encode_frame_latent
from lss.engineering.latent_direction import encode_with_k, grouped_springs, restore_ae
from lss.engineering.local_path_model import geometry_simulation_from_physical
from hpc.experiments.mini_temperature200_early_path.prepare import script_for

spec = importlib.util.spec_from_file_location(
    "frozen_original_spring_parser", EARLY / "code_snapshot/prepare_rc_physical.py")
parser = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = parser
spec.loader.exec_module(parser)


def references(protocol: dict) -> dict[int, dict]:
    done_path = ACQUISITION / "run_complete.json"
    done = json.loads(done_path.read_text())
    acquisition_protocol = json.loads((ACQUISITION / "protocol.json").read_text())
    if done["status"] != "completed" or done["originals_valid"] != 2 or \
       done["originals_total"] != 2 or \
       acquisition_protocol["parent_protocol_sha256"] != sha(OUT / "protocol.json") or \
       acquisition_protocol["network_ids"] != [89, 118]:
        raise ValueError("Both frozen original references are required before intervention preparation")
    refs = {}
    for index in protocol["cohort"]["ordered_ids"]:
        if index in (89, 118):
            result = json.loads((ACQUISITION / f"networks/{index}/result.json").read_text())
            if not result["valid"] or result["frames_valid"] != 101 or \
               result["geometry_frames_checked"] != 101:
                raise ValueError(f"Unchanged original reference invalid: {index}")
            npz = ACQUISITION / f"networks/{index}/trajectory.npz"
            raw = ACQUISITION / f"networks/{index}/trajectory.lammpstrj"
            if sha(npz) != result["trajectory_npz_sha256"] or \
               sha(raw) != result["raw_dump_sha256"]:
                raise ValueError(f"Acquired original reference changed: {index}")
            refs[index] = {"npz": npz, "dump": raw, "frames": 101}
        else:
            entry = protocol["inputs"]["existing_full_precision_baselines"][str(index)]
            npz = Path(entry["path"])
            raw = npz.parent / "trajectory.lammpstrj"
            if sha(npz) != entry["sha256"] or not raw.is_file():
                raise ValueError(f"Existing original reference changed: {index}")
            refs[index] = {"npz": npz, "dump": raw, "frames": 500}
    return refs


def finite_difference(bundle: dict, sim: list, group_index: torch.Tensor,
                      k: torch.Tensor, u: torch.Tensor, grad: torch.Tensor,
                      pairs: list, top8: list[int], median: float) -> list[dict]:
    checks = []
    for index in top8:
        epsilon = min(1e-4 * median, .25 * float(k[index]))
        probes = []
        for sign in (-1, 1):
            edited = k.detach().clone()
            edited[index] += sign * epsilon
            with torch.no_grad():
                z = encode_with_k(bundle, sim, frame=0, group_index=group_index,
                                  physical_k=edited)
            probes.append(float(u @ z))
        numeric = (probes[1] - probes[0]) / (2 * epsilon)
        analytic = float(grad[index])
        error = abs(numeric - analytic) / max(abs(analytic), 1e-10)
        if not np.isfinite(error) or error > 1e-4:
            raise ValueError(f"Initial PC1 gradient finite difference failed: {pairs[index]}")
        checks.append({"pair": list(pairs[index]), "epsilon_k": epsilon,
                       "analytic": analytic, "numeric": numeric,
                       "relative_error": error})
    return checks


def prepare_one(index: int, protocol: dict, source: dict, reference: dict,
                bundle32: dict, bundle64: dict, u: torch.Tensor) -> tuple[list, dict]:
    local = OUT / "networks" / str(index)
    local.mkdir(parents=True)
    original = source["original_network"]
    cached = source["cached_graph"]
    script = source["original_script"]
    for entry in (original, cached, script):
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Original source changed: {index}")
    coeff, bonds = parser.parse_lammps_data(Path(original["path"]).read_text().splitlines(keepends=True))
    pairs = sorted(bonds)
    k_numpy = np.asarray([coeff[bonds[pair]][1] for pair in pairs], dtype=np.float64)
    rest = np.asarray([coeff[bonds[pair]][2] for pair in pairs], dtype=np.float64)
    if len(pairs) < 8 or np.any(k_numpy <= 0) or np.any(rest <= 0):
        raise ValueError(f"Original spring inventory invalid: {index}")
    with np.load(reference["npz"], allow_pickle=False) as saved:
        pos = saved["positions"][:101].copy()
        box = saved["boxes"][:101].copy()
        steps = saved["steps"][:101].copy()
    raw = list(torch.load(cached["path"], map_location="cpu", weights_only=False))[:101]
    if len(raw) != 101 or pos.shape != (101, raw[0].x.shape[0], 2) or \
       box.shape != (101, 4) or not np.array_equal(steps, np.arange(101) * 200):
        raise ValueError(f"Original physical/cached trajectory mismatch: {index}")
    sides = directional_side_indices_from_box(raw[0], quantile=.10)
    k_by_pair = {pair: float(k_numpy[j]) for j, pair in enumerate(pairs)}
    sim = geometry_simulation_from_physical(raw, pos[0], box[0], pos, box,
                                            k_by_pair, source="stiffness_low", index=index)
    group_pairs, group_index, graph_k = grouped_springs(sim)
    if group_pairs != pairs:
        raise ValueError(f"Physical spring/graph ordering changed: {index}")
    canonical = encode_frame_latent(bundle32["ae"], sim, 0, pos_dim=2,
                                    node_feature_mode=bundle32["params"]["node_feature_mode"],
                                    normalizers=bundle32["normalizers"], device="cpu").detach()
    direct = encode_with_k(bundle32, sim, frame=0, group_index=group_index,
                           physical_k=graph_k).detach()
    parity = float(torch.max(torch.abs(canonical - direct)))
    if parity > 1e-5:
        raise ValueError(f"Frozen AE1 encoder parity failed: {index}")
    k = torch.tensor(k_numpy, dtype=torch.float64, requires_grad=True)
    z0 = encode_with_k(bundle64, sim, frame=0, group_index=group_index, physical_k=k)
    if z0.shape != (2,) or not torch.isfinite(z0).all():
        raise ValueError(f"Expected two-dimensional frozen AE1 latent: {index}")
    grad = torch.autograd.grad(u @ z0, k)[0].detach()
    if not torch.isfinite(grad).all():
        raise ValueError(f"Nonfinite PC1 spring gradient: {index}")
    ranking = sorted(range(len(pairs)), key=lambda j: (-abs(float(grad[j])), pairs[j]))
    top8 = ranking[:8]
    if any(float(grad[j]) == 0 for j in top8):
        raise ValueError(f"Undefined signed top-eight edit: {index}")
    median = float(np.median(k_numpy))
    checks = finite_difference(bundle64, sim, group_index, k.detach(), u, grad,
                               pairs, top8, median)
    np.savez_compressed(local / "reference.npz", positions=pos, boxes=box, steps=steps,
                        **{f"side_{name}": np.asarray(sides[name], dtype=np.int64)
                           for name in ("left", "right", "top", "bottom")})
    original_script = Path(script["path"]).read_text()
    choices = [("baseline", 0, "baseline", "baseline", [])]
    for count in (4, 8):
        for amplitude in (.02, .10):
            for direction in ("high", "low"):
                choices.append(("target", count, amplitude, direction, top8[:count]))
    rows = []
    for arm, count, amplitude, direction, chosen in choices:
        did = (f"between_{index}_baseline" if arm == "baseline" else
               f"between_{index}_top{count}_{int(amplitude * 100):02d}_{direction}")
        edits = k.detach().clone()
        changes = []
        for j in chosen:
            sign = (1 if float(grad[j]) > 0 else -1) * (1 if direction == "high" else -1)
            magnitude = min(amplitude * median, .5 * float(k_numpy[j]))
            new_k = float(k_numpy[j] + sign * magnitude)
            if new_k <= 0:
                raise ValueError(f"Nonpositive edited K: {did}/{pairs[j]}")
            changes.append({"pair": list(pairs[j]), "bond_type": bonds[pairs[j]],
                            "old_k": float(k_numpy[j]), "new_k": new_k,
                            "rest_length": float(rest[j]), "delta_k": sign * magnitude})
            edits[j] = new_k
        with torch.no_grad():
            z_edited = encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                                     physical_k=edits)
        path = OUT / "frozen_inputs" / did
        path.mkdir(parents=True)
        shutil.copy2(original["path"], path / "network.lmp")
        (path / "in.compression").write_text(script_for(original_script, changes))
        rows.append({"design_id": did, "trajectory_id": index,
                     "source": "stiffness_low", "arm": arm,
                     "edge_count": count, "amplitude_median_k": amplitude,
                     "direction": direction,
                     "amplitude": ("baseline" if arm == "baseline" else
                                   f"{amplitude:.2f}"),
                     "orientation": direction, "trial": -1,
                     "changes": changes,
                     "positive_pc1_projection_before": float(u @ z0.detach()),
                     "positive_pc1_projection_after": float(u @ z_edited),
                     "actual_finite_positive_pc1_shift": float(u @ (z_edited - z0.detach())),
                     "network_path": str((path / "network.lmp").relative_to(OUT)),
                     "network_sha256": sha(path / "network.lmp"),
                     "script_path": str((path / "in.compression").relative_to(OUT)),
                     "script_sha256": sha(path / "in.compression")})
    if len(rows) != 9:
        raise ValueError("Expected one baseline and eight logical interventions")
    selection = {"trajectory_id": index, "source": "stiffness_low",
                 "model_seed": 456, "model_sha256": protocol["model"]["sha256"],
                 "reference_sha256": sha(local / "reference.npz"),
                 "original_network_sha256": original["sha256"],
                 "canonical_fp32_parity_max_abs": parity, "z0_original": z0.detach().tolist(),
                 "positive_p_pc1_unit": u.tolist(), "median_positive_k": median,
                 "spring_count": len(pairs), "top8_pairs": [list(pairs[j]) for j in top8],
                 "finite_difference_checks": checks,
                 "original_springs": [{"pair": list(pair), "bond_type": bonds[pair],
                                       "original_k": float(k_numpy[j]),
                                       "rest_length": float(rest[j]),
                                       "positive_pc1_derivative_dk": float(grad[j]),
                                       "absolute_rank": ranking.index(j) + 1}
                                      for j, pair in enumerate(pairs)]}
    dump(local / "selection.json", selection)
    return rows, {"trajectory_id": index, "selection_sha256": sha(local / "selection.json"),
                  "reference_sha256": sha(local / "reference.npz"),
                  "design_count": len(rows), "spring_count": len(pairs),
                  "fd_checks": len(checks)}


def main() -> None:
    started = time.monotonic()
    torch.set_num_threads(1)
    for name in ("networks", "frozen_inputs", "selection.json", "frozen_designs.json",
                 "source_manifest.json", "code_snapshot"):
        if (OUT / name).exists():
            raise FileExistsError(f"Intervention preparation already started: {name}")
    protocol = declared_protocol()
    refs = references(protocol)
    if sha(ROOT / "hpc/experiments/mini_temperature200_early_path/prepare.py") != \
       sha(EARLY / "code_snapshot/prepare.py"):
        raise ValueError("Active original-script recipe differs from frozen snapshot")
    if sha(protocol["model"]["checkpoint"]) != protocol["model"]["sha256"]:
        raise ValueError("Frozen AE1 checkpoint changed")
    analysis = json.loads(Path(protocol["analysis"]["path"]).read_text())
    if analysis["middle_six"]["ordered_ids"] != protocol["cohort"]["ordered_ids"]:
        raise ValueError("Frozen middle-original cohort changed")
    u = torch.tensor(protocol["direction"]["positive_p_pc1_unit"], dtype=torch.float64)
    if u.shape != (2,) or abs(float(torch.linalg.vector_norm(u)) - 1) > 1e-10:
        raise ValueError("Frozen PC1 unit changed")
    bundle32 = restore_ae(protocol["model"]["checkpoint"])
    bundle64 = restore_ae(protocol["model"]["checkpoint"], dtype=torch.float64)
    designs, summaries = [], []
    for index in protocol["cohort"]["ordered_ids"]:
        rows, summary = prepare_one(index, protocol,
                                    protocol["inputs"]["selected_original_sources"][str(index)],
                                    refs[index], bundle32, bundle64, u)
        designs.extend(rows)
        summaries.append(summary)
    if len(designs) != 54 or len({row["design_id"] for row in designs}) != 54:
        raise ValueError("Expected 54 frozen logical conditions")
    representatives = {}
    for row in designs:
        identity = (row["network_sha256"], row["script_sha256"])
        row["physical_run_id"] = representatives.setdefault(identity, row["design_id"])
    physical_runs = [row["design_id"] for row in designs
                     if row["physical_run_id"] == row["design_id"]]
    dump(OUT / "selection.json", {"protocol_sha256": sha(OUT / "protocol.json"),
                                  "networks": summaries,
                                  "design_ids": [row["design_id"] for row in designs]})
    snapshot = OUT / "code_snapshot"
    snapshot.mkdir()
    files = []
    for name in ("common.py", "freeze_reference.py", "run_reference.py",
                 "submit_reference.py", "reference.pbs", "prepare.py", "run.py",
                 "collect.py", "submit.py", "verify.pbs"):
        shutil.copy2(HERE / name, snapshot / name)
        files.append({"path": name, "sha256": sha(snapshot / name)})
    manifest = {"snapshot_root": "code_snapshot", "files": files,
                "protocol_sha256": sha(OUT / "protocol.json"),
                "selection_sha256": sha(OUT / "selection.json"),
                "analysis_sha256": sha(protocol["analysis"]["path"]),
                "reference_acquisition_protocol_sha256": sha(ACQUISITION / "protocol.json"),
                "reference_acquisition_run_complete_sha256": sha(ACQUISITION / "run_complete.json"),
                "original_reference_sha256": {str(index): {"npz": sha(refs[index]["npz"]),
                                                           "dump": sha(refs[index]["dump"])}
                                             for index in refs},
                "prior_source_manifest_sha256": sha(PRIOR / "source_manifest.json"),
                "prior_physical_runner_sha256": sha(EARLY / "code_snapshot/run.py"),
                "elapsed_seconds": time.monotonic() - started,
                "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    dump(OUT / "source_manifest.json", manifest)
    dump(OUT / "frozen_designs.json", {
        "status": "frozen_before_intervention_physics",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "selection_sha256": sha(OUT / "selection.json"),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "logical_condition_count": 54, "physical_run_count": len(physical_runs),
        "physical_runs": physical_runs,
        "designs": designs})
    print(json.dumps({"logical_conditions": 54,
                      "physical_runs": len(physical_runs),
                      "frozen_designs_sha256": sha(OUT / "frozen_designs.json")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
