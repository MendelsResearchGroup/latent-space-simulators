"""Freeze three AE20 initial-direction matrices before any new LAMMPS runs."""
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

from common import (EARLY, IDS, MODEL, MODEL_SRC, OUT, PRIOR, ROOT,
                    protocol, read, require, sha, write)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODEL_SRC))
from lss.dynamics.training import encode_frame_latent
from lss.engineering.latent_direction import encode_with_k, grouped_springs, restore_ae
from lss.engineering.local_path_model import geometry_simulation_from_physical
from hpc.experiments.mini_temperature200_early_path.prepare import script_for

spec = importlib.util.spec_from_file_location(
    "ae20_between_frozen_original_spring_parser", EARLY / "code_snapshot/prepare_rc_physical.py")
parser = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = parser
spec.loader.exec_module(parser)


def finite_difference(bundle: dict, sim: list, group_index: torch.Tensor,
                      k: torch.Tensor, u: torch.Tensor, grad: torch.Tensor,
                      pairs: list, selected: list[int], median: float) -> list[dict]:
    checks = []
    for j in selected:
        epsilon = min(1e-4 * median, .25 * float(k[j]))
        estimates = []
        for sign in (-1, 1):
            probe = k.clone()
            probe[j] += sign * epsilon
            with torch.no_grad():
                z = encode_with_k(bundle, sim, frame=0, group_index=group_index,
                                  physical_k=probe)
            estimates.append(float(u @ z))
        numeric = (estimates[1] - estimates[0]) / (2 * epsilon)
        analytic = float(grad[j])
        relative = abs(numeric - analytic) / max(abs(analytic), 1e-10)
        require(np.isfinite(relative) and relative <= 1e-4,
                f"Selected AE20 K gradient FD failed: {pairs[j]}")
        checks.append({"pair": list(pairs[j]), "epsilon_k": epsilon,
                       "analytic": analytic, "numeric": numeric,
                       "relative_error": relative})
    return checks


def prior_matches(network_sha: str, script_sha: str) -> list[dict]:
    """Reuse a physical outcome only when complete frozen inputs match exactly."""
    matches = []
    for study in (PRIOR, ROOT / "notebooks/results/mini_temperature200_early_unfiltered",
                  ROOT / "notebooks/results/mini_temperature200_early_direction_cohort",
                  EARLY):
        frozen_path = study / "frozen_designs.json"
        if not frozen_path.is_file():
            continue
        frozen = read(frozen_path)
        designs = frozen.get("designs", [])
        for row in designs:
            if (row.get("network_sha256"), row.get("script_sha256")) != (network_sha, script_sha):
                continue
            did = row.get("physical_run_id", row["design_id"])
            directory = study / "runs" / did
            result_path = directory / "result.json"
            trajectory = directory / "trajectory.npz"
            if not result_path.is_file() or not trajectory.is_file():
                continue
            result = read(result_path)
            if result.get("valid") and result.get("trajectory_npz_sha256") == sha(trajectory):
                matches.append({"study": str(study), "design_id": did,
                                "result_path": str(result_path), "result_sha256": sha(result_path),
                                "trajectory_path": str(trajectory),
                                "trajectory_sha256": sha(trajectory)})
    return matches


def prepare_network(index: int, declaration: dict, calibration: dict,
                    bundle32: dict, bundle64: dict) -> tuple[list[dict], dict]:
    source = declaration["inputs"][str(index)]
    for kind in ("cached_graph", "original_network", "original_script"):
        entry = source["original"][kind]
        require(sha(entry["path"]) == entry["sha256"], f"Original input changed: {index}/{kind}")
    for kind in ("reference", "baseline"):
        if kind == "reference":
            entry = source[kind]
            require(sha(entry["path"]) == entry["sha256"], f"Prior reference changed: {index}")
        else:
            entry = source[kind]
            require(sha(entry["trajectory_path"]) == entry["trajectory_sha256"] and
                    sha(entry["result_path"]) == entry["result_sha256"],
                    f"Prior baseline changed: {index}")
    original = source["original"]
    coeff, bonds = parser.parse_lammps_data(
        Path(original["original_network"]["path"]).read_text().splitlines(keepends=True))
    pairs = sorted(bonds)
    k_numpy = np.asarray([coeff[bonds[pair]][1] for pair in pairs], dtype=np.float64)
    rest = np.asarray([coeff[bonds[pair]][2] for pair in pairs], dtype=np.float64)
    require(len(pairs) >= 8 and np.all(k_numpy > 0) and np.all(rest > 0),
            f"Original spring inventory invalid: {index}")
    with np.load(source["reference"]["path"], allow_pickle=False) as saved:
        pos, box, steps = (saved[name].copy() for name in ("positions", "boxes", "steps"))
    graph = list(torch.load(original["cached_graph"]["path"],
                            map_location="cpu", weights_only=False))[:101]
    require(len(graph) == 101 and pos.shape == (101, graph[0].x.shape[0], 2) and
            box.shape == (101, 4) and np.array_equal(steps, np.arange(101) * 200),
            f"Original high-precision geometry invalid: {index}")
    k_by_pair = {pair: float(k_numpy[j]) for j, pair in enumerate(pairs)}
    sim = geometry_simulation_from_physical(
        graph, pos[0], box[0], pos, box, k_by_pair,
        source="stiffness_low", index=index)
    group_pairs, group_index, graph_k = grouped_springs(sim)
    require(group_pairs == pairs, f"Original physical-K graph inventory mismatch: {index}")
    canonical = encode_frame_latent(bundle32["ae"], sim, 0, pos_dim=2,
                                    node_feature_mode=bundle32["params"]["node_feature_mode"],
                                    normalizers=bundle32["normalizers"], device="cpu").detach()
    direct = encode_with_k(bundle32, sim, frame=0, group_index=group_index,
                           physical_k=graph_k).detach()
    parity = float(torch.max(torch.abs(canonical - direct)))
    require(parity <= 1e-5, f"Frozen AE20 canonical/direct parity failed: {index}")
    k = torch.tensor(k_numpy, dtype=torch.float64, requires_grad=True)
    z0 = encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                       physical_k=k)
    require(tuple(z0.shape) == (2,) and torch.isfinite(z0).all(),
            f"Invalid AE20 initial latent: {index}")
    median = float(np.median(k_numpy))
    script = Path(original["original_script"]["path"]).read_text()
    local = OUT / "networks" / str(index)
    local.mkdir(parents=True)
    designs = []
    selections = {}
    for direction_id in declaration["calibration"]["direction_ids"]:
        unit = torch.tensor(calibration["directions"][direction_id]["unit"], dtype=torch.float64)
        require(abs(float(torch.linalg.vector_norm(unit)) - 1) <= 1e-10,
                f"Frozen AE20 direction is not unit: {direction_id}")
        gradient = torch.autograd.grad(unit @ z0, k, retain_graph=True)[0].detach()
        require(torch.isfinite(gradient).all(), f"Nonfinite AE20 K gradient: {index}/{direction_id}")
        ranking = sorted(range(len(pairs)), key=lambda j: (-abs(float(gradient[j])), pairs[j]))
        top8 = ranking[:8]
        require(all(float(gradient[j]) != 0 for j in top8),
                f"Zero selected AE20 direction gradient: {index}/{direction_id}")
        fd = finite_difference(bundle64, sim, group_index, k.detach(), unit,
                               gradient, pairs, top8, median)
        selections[direction_id] = {
            "unit": unit.tolist(), "z0": z0.detach().tolist(),
            "gradient_ranking": [{"pair": list(pairs[j]), "bond_type": bonds[pairs[j]],
                                  "original_k": float(k_numpy[j]), "rest_length": float(rest[j]),
                                  "gradient_dk": float(gradient[j]), "absolute_rank": rank}
                                 for rank, j in enumerate(ranking, start=1)],
            "top8_pairs": [list(pairs[j]) for j in top8],
            "finite_difference_checks": fd}
        for count in (4, 8):
            for amplitude in (.02, .10):
                for orientation in ("high", "low"):
                    code = "02" if amplitude == .02 else "10"
                    did = f"ae20_{index}_{direction_id}_top{count}_{code}_{orientation}"
                    edited = k.detach().clone()
                    changes = []
                    for j in top8[:count]:
                        sign = (1 if gradient[j] > 0 else -1) * (1 if orientation == "high" else -1)
                        magnitude = min(amplitude * median, .5 * float(k_numpy[j]))
                        new_k = float(k_numpy[j] + sign * magnitude)
                        require(new_k > 0, f"Nonpositive frozen spring K: {did}/{pairs[j]}")
                        changes.append({"pair": list(pairs[j]), "bond_type": bonds[pairs[j]],
                                        "old_k": float(k_numpy[j]), "new_k": new_k,
                                        "rest_length": float(rest[j]), "delta_k": sign * magnitude,
                                        "capped": bool(.5 * float(k_numpy[j]) < amplitude * median)})
                        edited[j] = new_k
                    with torch.no_grad():
                        z1 = encode_with_k(bundle64, sim, frame=0, group_index=group_index,
                                           physical_k=edited)
                    shift = float(unit @ (z1 - z0.detach()))
                    require(np.isfinite(shift) and
                            ((shift > 0) if orientation == "high" else (shift < 0)),
                            f"Frozen edit fails intended finite encoding direction: {did}")
                    folder = OUT / "frozen_inputs" / did
                    folder.mkdir(parents=True)
                    shutil.copy2(original["original_network"]["path"], folder / "network.lmp")
                    (folder / "in.compression").write_text(script_for(script, changes))
                    designs.append({"design_id": did, "trajectory_id": index,
                                    "source": "stiffness_low", "direction_id": direction_id,
                                    "arm": "target", "edge_count": count,
                                    "amplitude_median_k": amplitude,
                                    "amplitude": f"{amplitude:.2f}",
                                    "orientation": orientation, "trial": -1,
                                    "changes": changes,
                                    "positive_direction_projection_before": float(unit @ z0.detach()),
                                    "positive_direction_projection_after": float(unit @ z1),
                                    "actual_finite_positive_direction_shift": shift,
                                    "network_path": str((folder / "network.lmp").relative_to(OUT)),
                                    "network_sha256": sha(folder / "network.lmp"),
                                    "script_path": str((folder / "in.compression").relative_to(OUT)),
                                    "script_sha256": sha(folder / "in.compression")})
    write(local / "selection.json", {"trajectory_id": index,
                                      "calibration_sha256": sha(OUT / "calibration.json"),
                                      "reference_sha256": source["reference"]["sha256"],
                                      "baseline_trajectory_sha256": source["baseline"]["trajectory_sha256"],
                                      "original_network_sha256": original["original_network"]["sha256"],
                                      "z0_original": z0.detach().tolist(),
                                      "canonical_fp32_parity_max_abs": parity,
                                      "median_positive_original_k": median,
                                      "spring_count": len(pairs), "directions": selections})
    require(len(designs) == 24, f"Expected 24 intervention conditions: {index}")
    return designs, {"trajectory_id": index, "selection_sha256": sha(local / "selection.json"),
                     "reference_sha256": source["reference"]["sha256"],
                     "baseline_trajectory_sha256": source["baseline"]["trajectory_sha256"],
                     "spring_count": len(pairs), "canonical_fp32_parity_max_abs": parity,
                     "finite_difference_checks": sum(len(x["finite_difference_checks"])
                                                     for x in selections.values())}


def main() -> None:
    start = time.monotonic()
    for name in ("networks", "frozen_inputs", "selection.json", "frozen_designs.json",
                 "source_manifest.json", "code_snapshot", "runs", "job_ledger.json"):
        if (OUT / name).exists():
            raise FileExistsError(f"AE20 intervention preparation already started: {name}")
    declaration = protocol()
    calibration = read(OUT / "calibration.json")
    require(calibration["protocol_sha256"] == sha(OUT / "protocol.json") and
            calibration["model_checkpoint_sha256"] == declaration["model"]["checkpoint_sha256"] and
            list(calibration["directions"]) == sorted(declaration["calibration"]["direction_ids"]),
            "Both/three declared AE20 directions are not frozen")
    require(sha(MODEL) == declaration["model"]["checkpoint_sha256"] and
            sha(EARLY / "code_snapshot/prepare.py") ==
            sha(ROOT / "hpc/experiments/mini_temperature200_early_path/prepare.py"),
            "Frozen AE20 model or original edit-script recipe changed")
    torch.set_num_threads(1)
    bundle32 = restore_ae(MODEL)
    bundle64 = restore_ae(MODEL, dtype=torch.float64)
    designs, network_records = [], []
    for index in IDS:
        rows, record = prepare_network(index, declaration, calibration,
                                       bundle32, bundle64)
        designs.extend(rows)
        network_records.append(record)
    require(len(designs) == 144 and len({row["design_id"] for row in designs}) == 144,
            "Expected all 144 frozen AE20 edits")
    representatives = {}
    prior_reuses = []
    for row in designs:
        identity = (row["network_sha256"], row["script_sha256"])
        prior = prior_matches(*identity)
        if prior:
            row["reused_prior"] = prior[0]
            prior_reuses.append(row["design_id"])
        else:
            row["reused_prior"] = None
        row["physical_run_id"] = representatives.setdefault(identity, row["design_id"])
    for row in designs:
        representative = next(x for x in designs if x["design_id"] == row["physical_run_id"])
        if representative["reused_prior"] is not None:
            row["reused_prior"] = representative["reused_prior"]
    physical_runs = [row["design_id"] for row in designs
                     if row["physical_run_id"] == row["design_id"] and
                     row["reused_prior"] is None]
    write(OUT / "selection.json", {
        "protocol_sha256": sha(OUT / "protocol.json"),
        "calibration_sha256": sha(OUT / "calibration.json"),
        "networks": network_records,
        "logical_design_ids": [row["design_id"] for row in designs]})
    snapshot = OUT / "code_snapshot"
    snapshot.mkdir()
    files = []
    for name in ("common.py", "declare.py", "calibrate.py", "prepare.py", "run.py",
                 "collect.py", "submit.py", "verify.pbs"):
        source = HERE / name
        require(source.is_file(), f"Required AE20 source absent before freeze: {name}")
        shutil.copy2(source, snapshot / name)
        files.append({"path": name, "sha256": sha(snapshot / name)})
    write(OUT / "source_manifest.json", {
        "snapshot_root": "code_snapshot", "files": files,
        "protocol_sha256": sha(OUT / "protocol.json"),
        "calibration_sha256": sha(OUT / "calibration.json"),
        "calibration_rows_sha256": sha(OUT / "calibration_rows.csv"),
        "selection_sha256": sha(OUT / "selection.json"),
        "prior_physical_runner_sha256": sha(EARLY / "code_snapshot/run.py"),
        "prior_physical_helper_sha256": sha(ROOT / "notebooks/results/mini_temperature200_weak_restoration/code_snapshot/run_physical.py"),
        "prior_spring_parser_sha256": sha(EARLY / "code_snapshot/prepare_rc_physical.py"),
        "frozen_model_src_sha256": {name: sha(MODEL_SRC / f"lss/engineering/{name}.py")
                                    for name in ("latent_direction", "local_path_model", "early_path_metrics")},
        "prior_exact_reuses": prior_reuses,
        "elapsed_seconds": time.monotonic() - start,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    write(OUT / "frozen_designs.json", {
        "status": "frozen_before_intervention_physics",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "calibration_sha256": sha(OUT / "calibration.json"),
        "selection_sha256": sha(OUT / "selection.json"),
        "source_manifest_sha256": sha(OUT / "source_manifest.json"),
        "logical_intervention_count": 144,
        "reused_baseline_count": 6,
        "new_physical_run_count": len(physical_runs),
        "new_physical_run_ids": physical_runs,
        "prior_exact_reuse_count": len(prior_reuses),
        "designs": designs})
    print(json.dumps({"logical_interventions": 144,
                      "new_physical_runs": len(physical_runs),
                      "prior_exact_reuses": len(prior_reuses),
                      "frozen_designs_sha256": sha(OUT / "frozen_designs.json")}))


if __name__ == "__main__":
    main()
