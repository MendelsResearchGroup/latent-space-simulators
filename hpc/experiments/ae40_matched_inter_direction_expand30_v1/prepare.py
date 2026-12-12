"""Freeze geometry-only matched latent-direction edits before physical verification."""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import ROOT, CODE, OUT, CAL_OUT, MANIFEST, MODEL, IDS, LMP, BINARY, sha, dump, load_module, verify_freeze

sys.path[:0] = [str(CODE), str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10")]
rank = load_module("matched_inter_rank_for_freeze", CODE / "rank.py")
exporter = load_module("matched_inter_fixed_k_exporter", ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/export_design.py")
fixed = load_module("matched_inter_fixed_side_geometry", ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry_fixed_boundary_v2/prepare.py")

FRAMES = (1, 5, 10, 20, 50)
MIN_FACTOR = .2
FACTORS = tuple(2.0 ** -i for i in range(3))  # 1, .5, .25; next half falls below .2
TRIALS = 10


def selection_and_moves(index, info):
    directory = OUT / "stage1" / f"network_{index:05d}"
    selected_path = directory / "selection.json"
    gradients_path = directory / "node_gradients.csv"
    selection = json.loads(selected_path.read_text())
    if selection["trajectory_id"] != index or selection["source"] != "node_low" or \
       selection["model_sha256"] != sha(MODEL) or \
       selection["network_sha256"] != sha(info["network"]) or \
       selection["trajectory_sha256"] != info["record"]["trajectory_sha256"] or \
       selection["manifest_sha256"] != sha(MANIFEST) or \
       selection["calibration_paths_npz_sha256"] != sha(CAL_OUT / "calibration_paths.npz") or \
       selection["script_sha256"] != sha(CODE / "rank.py") or \
       selection["node_gradients_sha256"] != sha(gradients_path) or \
       set(map(int, selection["directions"])) != set(FRAMES) or \
       max(selection["zero_edit_parity"].values()) > 1e-5 or \
       sum(bool(row["within_tolerance"]) for row in selection["finite_difference"]["node"]["ladder"]) < 2:
        raise ValueError(f"Rank/source mismatch {index}")
    gradients = pd.read_csv(gradients_path)
    movable = np.flatnonzero(~info["fixed"].numpy()).tolist()
    count = math.ceil(.05 * len(movable))
    if len(gradients) != len(info["atoms"]) or gradients.item_id.tolist() != list(range(len(info["atoms"]))) or \
       gradients.fixed.to_numpy(bool).tolist() != info["fixed"].numpy().tolist() or \
       selection["top_count"]["node"] != count:
        raise ValueError(f"Rank table shape/fixed mismatch {index}")
    chosen = gradients.loc[~gradients.fixed].sort_values(["score", "item_id"], ascending=[False, True]).head(count)
    top_ids = chosen.item_id.astype(int).tolist()
    if top_ids != selection["selected_item_ids"]["node"]:
        raise ValueError(f"Selected rank nodes mismatch {index}")
    vectors = chosen[["signed_gradient_x", "signed_gradient_y"]].to_numpy(float)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or np.any(norms <= 0):
        raise ValueError(f"Invalid gradient vectors {index}")
    directions = vectors / norms.max()
    population = [node for node in movable if node not in set(top_ids)]
    if len(population) < count:
        raise ValueError(f"Insufficient control nodes {index}")
    rng = random.Random(20261026 + index)
    groups = []
    seen = set()
    for _ in range(TRIALS):
        for attempt in range(100000):
            draw = rng.sample(population, count)
            signature = frozenset(draw)
            if signature not in seen:
                break
        else:
            raise ValueError(f"Could not draw ten unique control groups {index}")
        seen.add(signature)
        groups.append(draw)
    return selection, top_ids, directions, groups, population


def all_edits(top_ids, directions, groups, radius, factor):
    yield "baseline", -1, 0, []
    for kind, trial, nodes in [("top", -1, top_ids)] + [("random", i, group) for i, group in enumerate(groups)]:
        for polarity in (1, -1):
            moves = [(int(node), np.asarray(polarity * radius * factor * directions[slot], float))
                     for slot, node in enumerate(nodes)]
            yield kind, trial, polarity, moves


def main():
    if (OUT / "global_freeze.json").exists() or (OUT / "frozen_inputs").exists():
        raise FileExistsError("This study has already begun freezing designs")
    torch.set_num_threads(4)
    protocol_path = CODE / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    manifest = json.loads(MANIFEST.read_text())
    if protocol["data"]["evaluation_ids"] != list(IDS) or \
       protocol["data"]["calibration_ids"] != list(range(60, 80)) or \
       protocol["direction"]["frames"] != list(FRAMES) or \
       protocol["edits"]["designs_per_network"] != 23 or \
       protocol["edits"]["controls_per_polarity"] != TRIALS or \
       protocol["constraints"]["minimum_factor"] != MIN_FACTOR or \
       protocol["model"]["checkpoint_sha256"] != sha(MODEL) or \
       protocol["data"]["manifest_sha256"] != sha(MANIFEST) or \
       Path(protocol["verification"]["lammps_wrapper"]) != LMP or \
       Path(protocol["verification"]["lammps_binary"]) != BINARY:
        raise ValueError("Frozen protocol and implementation disagree")
    if not set(IDS).issubset(set(manifest["split"]["heldout_development"])) or max(IDS) >= 120:
        raise ValueError("Network cohort crosses final-test boundary")
    if not (CAL_OUT / "calibration.json").exists() or not (CAL_OUT / "calibration_paths.npz").exists():
        raise FileNotFoundError("Matched calibration has not completed")
    calibration = json.loads((CAL_OUT / "calibration.json").read_text())
    if len(calibration["low_ids"]) != 5 or len(calibration["high_ids"]) != 5 or \
       not set(calibration["low_ids"] + calibration["high_ids"]).issubset(set(range(60, 80))):
        raise ValueError("Unexpected calibration response groups")
    prepared = {}
    for index in IDS:
        info, bundle, sim = rank.load_rank_inputs(index)
        selected, top_ids, directions, groups, population = selection_and_moves(index, info)
        if selected["calibration_sha256"] != sha(CAL_OUT / "calibration.json"):
            raise ValueError(f"Calibration changed since ranking {index}")
        radius = .05 * float(np.mean([row[2] for row in info["coeff"].values()]))
        checks = []
        factor = None
        for candidate in FACTORS:
            failures = []
            for kind, trial, polarity, moves in all_edits(top_ids, directions, groups, radius, candidate):
                if kind == "baseline":
                    continue
                okay, reason = fixed.feasible_fixed_sides(info, moves)
                if not okay:
                    failures.append({"kind": kind, "trial": trial, "polarity": polarity, "reason": reason})
            checks.append({"factor": candidate, "failures": failures})
            if not failures:
                factor = candidate
                break
        prepared[index] = {"selection": selected,
                           "top_ids": top_ids, "directions": directions, "groups": groups,
                           "population": population, "radius": radius, "factor": factor,
                           "geometry_attempts": checks}
        del info, bundle, sim
    inputs = OUT / "frozen_inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    designs = []
    networks = {}
    for index in IDS:
        row = prepared[index]
        info, bundle, sim = rank.load_rank_inputs(index)
        common = {"thermal_seed": info["record"]["thermal_seed"],
                  "source_network_sha256": sha(info["network"]),
                  "source_script_sha256": sha(info["script"]),
                  "source_trajectory_sha256": info["record"]["trajectory_sha256"],
                  "rank_selection_sha256": sha(OUT / "stage1" / f"network_{index:05d}" / "selection.json"),
                  "geometry_attempts": row["geometry_attempts"],
                  "original_fixed_side_indices": {name: sorted(map(int, values)) for name, values in info["sides"].items()},
                  "top_node_ids": row["top_ids"], "random_node_groups": row["groups"],
                  "eligible_random_node_ids": row["population"],
                  "requested_max_displacement": row["radius"], "geometry_factor": row["factor"]}
        if row["factor"] is None or row["factor"] < MIN_FACTOR:
            networks[str(index)] = {**common, "status": "freeze_failed",
                                    "failure": "No shared feasible geometry factor at or above 0.2"}
            del info, bundle, sim
            continue
        networks[str(index)] = {**common, "status": "frozen", "failure": None}
        zero = torch.zeros_like(torch.as_tensor(info["atoms"], dtype=torch.float64))
        q0 = float(rank.score_edit(bundle, sim, info["atoms"],
                                   zero,
                                   row["selection"]["directions"]).detach())
        delta_k = torch.zeros(sim[0].edge_index.shape[1], dtype=torch.float64)
        base_z = {str(frame): rank.latent(bundle, sim, info["atoms"], zero,
                                           delta_k, frame).detach() for frame in FRAMES}
        for slot, (kind, trial, polarity, moves) in enumerate(all_edits(
                row["top_ids"], row["directions"], row["groups"], row["radius"], row["factor"])):
            design_id = f"node_low_{index:05d}_{slot:03d}"
            directory = inputs / design_id
            directory.mkdir()
            if kind == "baseline":
                data = info["network"].read_bytes()
                node_changes, spring_changes = [], []
            else:
                lines, node_changes, spring_changes = exporter.edited_file(info, moves, [])
                data = "".join(lines).encode()
            network = directory / "network.lmp"
            network.write_bytes(data)
            script = directory / "in.compression"
            original_script = info["script"].read_text()
            if original_script.count("run 299800") != 1 or original_script.count("run 20000") != 1 or \
               f'velocity all create 1e-07 {info["record"]["thermal_seed"]}' not in original_script:
                raise ValueError(f"Original thermal script changed {index}")
            script.write_text(original_script.replace("run 299800", "run 10000"))
            actual = np.zeros_like(info["atoms"])
            for change in node_changes:
                actual[change["node_id"]] = change["actual_delta_xy"]
            q = float(rank.score_edit(bundle, sim, info["atoms"],
                                      torch.as_tensor(actual, dtype=torch.float64),
                                      row["selection"]["directions"]).detach())
            latent_shift = {str(frame): (rank.latent(bundle, sim, info["atoms"],
                                                     torch.as_tensor(actual, dtype=torch.float64),
                                                     delta_k, frame).detach() - base_z[str(frame)]).tolist()
                            for frame in FRAMES}
            designs.append({"design_id": design_id, "trajectory_id": index, "kind": kind,
                            "trial": trial, "polarity": polarity,
                            "node_ids": [node for node, _ in moves],
                            "requested_delta_xy": [vector.tolist() for _, vector in moves],
                            "node_changes": node_changes, "spring_changes": spring_changes,
                            "conditional_ae_q": q, "conditional_ae_delta_q": q - q0,
                            "conditional_ae_latent_shift_by_frame": latent_shift,
                            "network_path": str(network.relative_to(OUT)), "network_sha256": sha(network),
                            "script_path": str(script.relative_to(OUT)), "script_sha256": sha(script)})
        del info, bundle, sim, zero, delta_k, base_z
    aliases = {}
    for design in designs:
        aliases.setdefault(design["network_sha256"], []).append(design["design_id"])
    frozen = {"protocol_sha256": sha(protocol_path), "calibration_sha256": sha(CAL_OUT / "calibration.json"),
              "calibration_paths_sha256": sha(CAL_OUT / "calibration_paths.npz"),
              "calibration_csv_sha256": sha(CAL_OUT / "calibration_paths.csv"),
              "model_sha256": sha(MODEL), "lammps_wrapper_sha256": sha(LMP),
              "lammps_binary_sha256": sha(BINARY), "networks": networks, "designs": designs,
              "network_hash_aliases": {digest: names for digest, names in aliases.items() if len(names) > 1},
              "conditional_q_description": "Frozen-AE re-encoding of imposed static edits on observed frames; diagnostic only, not autonomous edited dynamics"}
    dump(OUT / "frozen_designs.json", frozen)
    receipt = {"status": "globally_frozen_before_lammps", "protocol_sha256": sha(protocol_path),
               "job_id": os.environ.get("PBS_JOBID"),
               "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
               "networks_total": 30, "networks_frozen": sum(n["status"] == "frozen" for n in networks.values()),
               "networks_failed": sum(n["status"] == "freeze_failed" for n in networks.values()),
               "designs_total": len(designs), "design_hashes": {d["design_id"]: d["network_sha256"] for d in designs}}
    dump(OUT / "global_freeze.json", receipt)
    if receipt["networks_failed"] == 0:
        verify_freeze()
    print(json.dumps({key: receipt[key] for key in ("networks_frozen", "networks_failed", "designs_total", "frozen_designs_sha256")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
