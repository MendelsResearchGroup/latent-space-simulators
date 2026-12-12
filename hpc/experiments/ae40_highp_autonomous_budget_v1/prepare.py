"""Extend the frozen autonomous node edit to predeclared 50/100/200 budgets."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
import torch

from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import prepare as pilot
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as base
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_matched_inter_rerank10_v1 import prepare as rerank

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_highp_autonomous_budget_v1"
PILOT = ROOT / "notebooks/results/ae40_highp_autonomous_vs_observed_v1"
IDS = (85, 107, 115)
BUDGETS = (50, 100, 200)


def stage(index):
    if index not in IDS:
        raise ValueError(index)
    torch.set_num_threads(4)
    protocol = json.loads((CODE / "protocol.json").read_text())
    pilot_protocol = json.loads((PILOT / "global_freeze.json").read_text())
    if (protocol["ids"] != list(IDS) or protocol["budgets"] != list(BUDGETS) or
        protocol["parent_global_freeze_sha256"] != base.sha(PILOT / "global_freeze.json") or
        pilot_protocol["status"] != "nine_designs_frozen_before_lammps"):
        raise ValueError("Frozen pilot/budget scope changed")
    for path, expected in ((base.MODEL, protocol["ae_sha256"]),
                           (pilot.PROP / "propagator.pt", protocol["propagator_sha256"]),
                           (base.MANIFEST, protocol["manifest_sha256"]),
                           (pilot.CAL / "calibration.json", protocol["calibration_sha256"]),
                           (pilot.CAL / "calibration_paths.npz", protocol["calibration_paths_sha256"])):
        if base.sha(path) != expected:
            raise ValueError(f"Frozen model/source/calibration changed: {path}")
    info, bundle, sim, input_audit, _ = observed.load_inputs(index, (0,))
    if len(sim) != 1 or input_audit["normalized_target_frames"] != 1:
        raise ValueError("Future target frames entered autonomous preparation")
    script = info["script"].read_text()
    required = ("timestep 0.01", "fix compression all deform 1 x erate -1e-05 units box remap x",
                "dump trajectory all custom 200", "run 299800")
    if any(script.count(token) != 1 for token in required):
        raise ValueError("Original imposed compression protocol changed")
    directions = pilot.directions_for_schedule()
    dyn, stats = pilot.load_models()
    bundle["dyn"] = dyn; bundle["latent_stats"] = stats
    rest = float(np.mean([row[2] for row in info["coeff"].values()]))
    delta = np.zeros_like(info["atoms"])
    q0 = float(pilot.score("rollout", bundle, sim, info["atoms"], torch.tensor(delta), directions))
    if not math.isfinite(q0):
        raise ValueError("Nonfinite original objective")
    parent_path = PILOT / "stage" / f"network_{index:05d}_rollout.json"
    parent = json.loads(parent_path.read_text())
    if parent["trajectory_id"] != index or abs(parent["q0"]-q0) > 1e-10 or \
       parent["source_network_sha256"] != base.sha(info["network"]) or \
       parent["source_trajectory_sha256"] != input_audit["target_trajectory_sha256"]:
        raise ValueError("Pilot starting state mismatch")
    q = q0; trace = []; snapshots = {}; stalled_at = None
    for step in range(1, 201):
        nodes = pilot.ranked("rollout", bundle, sim, info, delta, directions)
        x = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
        gradient = torch.autograd.grad(pilot.score("rollout", bundle, sim, info["atoms"], x,
                                                   directions), x)[0].detach().numpy()
        direction = np.zeros_like(delta); direction[nodes] = -gradient[nodes]
        maximum = float(np.linalg.norm(direction[nodes], axis=1).max())
        if not np.isfinite(maximum):
            raise ValueError("Nonfinite group gradient")
        if maximum <= 0:
            trace.append({"step": step, "nodes": nodes, "accepted": False, "q": q,
                          "attempts": [{"halvings": None, "accepted": False,
                                        "reason": "zero_group_gradient", "q": None}]})
            stalled_at = step
            break
        direction /= maximum
        attempts = []; accepted = False
        for halve in range(9):
            candidate = delta + (.01*rest/2**halve)*direction
            ok, reason = rerank.feasible(info, candidate, delta)
            qc = None
            if ok:
                qc = float(pilot.score("rollout", bundle, sim, info["atoms"],
                                       torch.tensor(candidate), directions))
                if not math.isfinite(qc):
                    ok = False; reason = "nonfinite_q"
                elif qc >= q-1e-12:
                    ok = False; reason = "insufficient_ml_decrease"
            attempts.append({"halvings": halve, "accepted": ok, "reason": reason, "q": qc})
            if ok:
                delta = candidate; q = qc; accepted = True; break
        trace.append({"step": step, "nodes": nodes, "accepted": accepted, "q": q,
                      "attempts": attempts})
        if not accepted:
            stalled_at = step
        if step == 10:
            old = parent["conditions"][0]
            saved = np.zeros_like(delta)
            saved[old["node_ids"]] = old["requested_delta_xy"]
            delta_error = float(np.max(np.abs(saved-delta)))
            q_error = abs(float(old["q_final"])-q)
            if delta_error > 1e-10 or q_error > 1e-10 or \
               [row["accepted"] for row in trace] != [row["accepted"] for row in parent["trace"]]:
                raise ValueError(f"First10 pilot parity failed: {delta_error}, {q_error}")
            prefix = {"parent_stage_sha256": base.sha(parent_path),
                      "max_abs_delta_difference": delta_error, "abs_q_difference": q_error}
        if step in BUDGETS:
            snapshots[step] = {"delta": delta.copy(), "q": q,
                               "actual_steps": step, "stalled_at": stalled_at}
        if step == 10 or step in BUDGETS or not accepted:
            base.dump(OUT / f"progress_{index:05d}.json",
                {"trajectory_id": index, "step": step, "q": q,
                 "accepted": accepted, "stalled_at": stalled_at,
                 "accepted_steps": sum(row["accepted"] for row in trace),
                 "protocol_sha256": base.sha(CODE / "protocol.json")})
        if not accepted:
            break
    if len(trace) < 10:
        raise ValueError("Pilot first10 parity was not reached")
    for budget in BUDGETS:
        if budget not in snapshots:
            snapshots[budget] = {"delta": delta.copy(), "q": q,
                                  "actual_steps": len(trace), "stalled_at": stalled_at}
    conditions = []
    for budget in BUDGETS:
        state = snapshots[budget]
        saved = state["delta"]
        nodes = np.flatnonzero(np.any(saved != 0, axis=1)).tolist()
        vectors = saved[nodes]
        condition_id = f"node_low_{index:05d}_rollout_s{budget:03d}"
        ok, reason = rerank.feasible(info, saved, np.zeros_like(saved))
        row = {"condition_id": condition_id, "trajectory_id": index, "arm": "rollout",
               "budget": budget, "actual_steps": state["actual_steps"],
               "stalled_at": state["stalled_at"], "carried_after_stall": state["actual_steps"] < budget,
               "node_ids": nodes, "requested_delta_xy": vectors.tolist(),
               "feasible": bool(ok), "infeasible_reason": None if ok else reason,
               "q0": q0, "q_final": state["q"], "q_gain": q0-state["q"],
               "distinct_moved_count": len(nodes), "mean_rest": rest,
               "achieved_max_fraction_mean_rest": float(np.linalg.norm(vectors, axis=1).max()/rest) if nodes else 0.0,
               "achieved_l2_fraction_mean_rest": float(np.linalg.norm(vectors)/rest),
               "accepted_steps": sum(row["accepted"] for row in trace[:state["actual_steps"]])}
        if ok:
            lines, node_changes, spring_changes = base.exporter.edited_file(
                info, list(zip(nodes, vectors)), [])
            actual = np.zeros_like(saved)
            for change in node_changes:
                actual[change["node_id"]] = change["actual_delta_xy"]
            rounded_ok, rounded_reason = rerank.feasible(info, actual, np.zeros_like(saved))
            if not rounded_ok:
                row.update(feasible=False, infeasible_reason="rounded_"+rounded_reason)
            else:
                directory = OUT / "frozen_inputs" / condition_id
                directory.mkdir(parents=True, exist_ok=False)
                network = directory / "network.lmp"
                run_script = directory / "in.compression"
                network.write_text("".join(lines))
                run_script.write_text(script.replace("run 299800", "run 10000"))
                if any(abs(change["edited_k"]-change["original_k"]) > 1e-10
                       for change in spring_changes):
                    raise ValueError("Spring stiffness changed")
                row.update(network_path=str(network.relative_to(OUT)),
                           network_sha256=base.sha(network),
                           script_path=str(run_script.relative_to(OUT)),
                           script_sha256=base.sha(run_script),
                           node_changes=node_changes, spring_changes=spring_changes)
        conditions.append(row)
    stage_path = OUT / "stage" / f"network_{index:05d}.json"
    base.dump(stage_path, {"trajectory_id": index, "arm": "rollout",
        "input_audit": input_audit, "source_network_sha256": base.sha(info["network"]),
        "source_trajectory_sha256": input_audit["target_trajectory_sha256"],
        "original_fixed_side_indices": parent["original_fixed_side_indices"],
        "thermal_seed": info["record"]["thermal_seed"],
        "directions": directions, "schedule": {str(f): 2e-5*f for f in pilot.FRAMES},
        "q0": q0, "trace": trace, "stalled_at": stalled_at, "prefix_parity": prefix,
        "conditions": conditions, "job_id": os.getenv("PBS_JOBID"),
        "protocol_sha256": base.sha(CODE / "protocol.json")})
    base.dump(OUT / "stage" / f"network_{index:05d}_receipt.json",
        {"trajectory_id": index, "stage_sha256": base.sha(stage_path),
         "job_id": os.getenv("PBS_JOBID"), "feasible": sum(row["feasible"] for row in conditions),
         "total": 3})
    print(index, "steps", len(trace), "stalled_at", stalled_at,
          "q_gain", q0-q, "feasible", sum(row["feasible"] for row in conditions), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--index", type=int, required=True)
    stage(parser.parse_args().index)
