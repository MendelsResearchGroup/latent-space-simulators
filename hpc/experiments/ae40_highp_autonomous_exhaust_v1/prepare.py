"""Freeze exhausted-group edits guided by autonomous frozen-model motion."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
import torch

from hpc.experiments.ae40_highp_autonomous_vs_observed_v1 import prepare as pilot
from hpc.experiments.ae40_highp_obs1_vs5_v1 import prepare as observed
from hpc.experiments.ae40_matched_inter_exhaust_v1 import prepare as prior
from graph_utils import directional_side_indices_from_box

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_highp_autonomous_exhaust_v1"
IDS = (85, 107, 115)
FRAMES = (1, 5, 10, 20, 50)


def rerank_remaining(bundle, sim, info, delta, directions, retired, count):
    x = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
    terms = pilot.projections("rollout", bundle, sim, info["atoms"], x, directions)
    gradients = [torch.autograd.grad(term, x, retain_graph=i < len(terms)-1)[0].detach().numpy()
                 for i, term in enumerate(terms)]
    norms = np.linalg.norm(np.stack(gradients), axis=2).mean(axis=0)
    if not np.isfinite(norms).all():
        raise ValueError("Nonfinite autonomous per-frame gradient")
    movable = np.flatnonzero(~info["fixed"].detach().cpu().numpy().astype(bool)).tolist()
    remaining = [node for node in movable if node not in retired]
    nodes = sorted(remaining, key=lambda node: (-float(norms[node]), node))[:count]
    return nodes, norms


def stage(index):
    if index not in IDS:
        raise ValueError(index)
    torch.set_num_threads(4)
    protocol = json.loads((CODE / "protocol.json").read_text())
    if (protocol["ids"] != list(IDS) or protocol["endpoints"] != ["step40", "terminal"] or
        protocol["attempt_cap"] != 1000):
        raise ValueError("Frozen exhaust scope changed")
    for path, expected in ((prior.MODEL, protocol["ae_sha256"]),
                           (pilot.PROP / "propagator.pt", protocol["propagator_sha256"]),
                           (prior.MANIFEST, protocol["manifest_sha256"]),
                           (pilot.CAL / "calibration.json", protocol["calibration_sha256"]),
                           (pilot.CAL / "calibration_paths.npz", protocol["calibration_paths_sha256"])):
        if prior.sha(path) != expected:
            raise ValueError(f"Frozen model/source/calibration changed: {path}")
    info, bundle, sim, input_audit, _ = observed.load_inputs(index, (0,))
    if len(sim) != 1 or input_audit["normalized_target_frames"] != 1:
        raise ValueError("Future target frames entered autonomous preparation")
    script = info["script"].read_text()
    required = ("timestep 0.01", "fix compression all deform 1 x erate -1e-05 units box remap x",
                "dump trajectory all custom 200", "run 299800")
    if any(script.count(token) != 1 for token in required):
        raise ValueError("Original compression protocol changed")
    directions = pilot.directions_for_schedule()
    dyn, stats = pilot.load_models()
    bundle["dyn"] = dyn; bundle["latent_stats"] = stats
    rest = float(np.mean([row[2] for row in info["coeff"].values()]))
    delta = np.zeros_like(info["atoms"])
    q0 = float(pilot.score("rollout", bundle, sim, info["atoms"], torch.tensor(delta), directions))
    if not math.isfinite(q0):
        raise ValueError("Nonfinite original objective")
    movable = np.flatnonzero(~info["fixed"].detach().cpu().numpy().astype(bool)).tolist()
    count = math.ceil(.05*len(movable))
    support, norms = rerank_remaining(bundle, sim, info, delta, directions, set(), count)
    initial_support = support.copy()
    history = [{"start_attempt": 1, "support": support.copy(), "retired_before": 0,
                "ranking": "autonomous_mean_frame_gradient_norm",
                "selected_scores": [float(norms[n]) for n in support]}]
    qprev = q0; path_budget = 0.0; attempt_count = 0; accepted_count = 0
    first_positive_gain = None; low_gain_streak = 0
    retired = set(); retired_groups = []; visited = set(support); trace = []; snapshots = {}

    def snapshot(label, termination):
        snapshots[label] = {"delta": delta.copy(), "q": qprev,
            "attempt_count": attempt_count, "actual_step": accepted_count,
            "path_budget": path_budget, "groups_retired": len(retired_groups),
            "nodes_visited_count": len(visited), "termination": termination,
            "terminal_before_40": termination == "exhausted" and attempt_count < 40,
            "retirement_reason_counts": {reason: sum(g["reason"] == reason for g in retired_groups)
                for reason in ("geometry_blocked", "ml_blocked", "zero_gradient", "plateau")}}

    def retire(reason):
        nonlocal support, first_positive_gain, low_gain_streak
        retired.update(support); visited.update(support)
        retired_groups.append({"support": support.copy(), "reason": reason,
            "after_attempt": attempt_count, "after_accepted": accepted_count,
            "first_positive_gain": first_positive_gain, "low_gain_streak": low_gain_streak})
        if len(retired) == len(movable):
            support = []
            return
        support, ranked_norms = rerank_remaining(bundle, sim, info, delta, directions, retired, count)
        visited.update(support)
        history.append({"start_attempt": attempt_count+1, "support": support.copy(),
            "retired_before": len(retired), "ranking": "autonomous_mean_frame_gradient_norm",
            "selected_scores": [float(ranked_norms[n]) for n in support]})
        first_positive_gain = None; low_gain_streak = 0

    while support and attempt_count < protocol["attempt_cap"]:
        x = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
        q = pilot.score("rollout", bundle, sim, info["atoms"], x, directions)
        gradient = torch.autograd.grad(q, x)[0].detach().numpy()
        if not math.isfinite(float(q.detach())) or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite autonomous Q/gradient")
        direction = np.zeros_like(delta); direction[support] = gradient[support]
        maximum = float(np.linalg.norm(direction[support], axis=1).max())
        if not math.isfinite(maximum):
            raise ValueError("Nonfinite group gradient")
        if maximum <= 0:
            retire("zero_gradient")
            continue
        direction = -direction/maximum
        attempt_count += 1
        attempts = []; accepted = False; old_q = qprev
        for halve in range(9):
            candidate = delta + (.01*rest/(2**halve))*direction
            ok, reason = prior.feasible(info, candidate, delta)
            qc = None
            if ok:
                qc = float(pilot.score("rollout", bundle, sim, info["atoms"],
                                       torch.tensor(candidate, dtype=torch.float64), directions))
                if not math.isfinite(qc):
                    ok = False; reason = "nonfinite_q"
                elif qc > qprev+1e-12:
                    ok = False; reason = "ml_q_increase"
            attempts.append({"halvings": halve, "feasible": bool(ok), "reason": reason, "q": qc})
            if ok:
                delta = candidate; qprev = qc; accepted = True; accepted_count += 1
                path_budget += .01*rest/(2**halve)
                break
        gain = old_q-qprev if accepted else None
        if accepted:
            first_positive_gain, low_gain_streak, threshold = prior.gain_state(
                first_positive_gain, low_gain_streak, gain)
        else:
            threshold = max(1e-12, .01*(first_positive_gain or 0.0))
        trace.append({"attempt": attempt_count, "accepted": accepted,
            "actual_step": accepted_count, "support": support.copy(), "attempts": attempts,
            "q": qprev, "gain": gain, "plateau_threshold": threshold,
            "low_gain_streak": low_gain_streak, "path_budget": path_budget})
        if not accepted:
            retire(prior.blocked_reason(attempts))
        elif low_gain_streak >= 5:
            retire("plateau")
        if attempt_count == 40:
            snapshot("step40", "in_progress" if support else "exhausted")
        if attempt_count % 25 == 0 or not support:
            prior.dump(OUT / f"progress_{index:05d}.json", {"trajectory_id": index,
                "attempt_count": attempt_count, "accepted_count": accepted_count,
                "groups_retired": len(retired_groups), "q": qprev,
                "protocol_sha256": prior.sha(CODE / "protocol.json")})
    termination = "exhausted" if not support else "budget_limited"
    snapshot("terminal", termination)
    if "step40" not in snapshots:
        snapshots["step40"] = snapshots["terminal"].copy()
        snapshots["step40"]["terminal_before_40"] = True
    conditions = []
    for endpoint in protocol["endpoints"]:
        state = snapshots[endpoint]; saved = state["delta"]
        nodes = np.flatnonzero(np.any(saved != 0, axis=1)).tolist()
        vectors = saved[nodes]
        condition_id = f"node_low_{index:05d}_{endpoint}_rollout"
        ok, reason = prior.feasible(info, saved, np.zeros_like(saved))
        row = {"condition_id": condition_id, "trajectory_id": index, "endpoint": endpoint,
               "arm": "rollout", "actual_step": state["actual_step"],
               "attempt_count": state["attempt_count"], "node_ids": nodes,
               "requested_delta_xy": vectors.tolist(), "feasible": bool(ok),
               "infeasible_reason": None if ok else reason, "q0": q0, "q_final": state["q"],
               "q_gain": q0-state["q"], "distinct_moved_count": len(nodes),
               "mean_rest": rest, "groups_retired": state["groups_retired"],
               "nodes_visited_count": state["nodes_visited_count"],
               "retirement_reason_counts": state["retirement_reason_counts"],
               "termination": state["termination"],
               "terminal_before_40": state["terminal_before_40"],
               "path_budget_fraction_mean_rest": float(state["path_budget"]/rest),
               "achieved_max_fraction_mean_rest": float(np.linalg.norm(vectors, axis=1).max()/rest) if nodes else 0.0,
               "achieved_l2_fraction_mean_rest": float(np.linalg.norm(vectors)/rest)}
        if ok:
            lines, node_changes, spring_changes = prior.exporter.edited_file(info, list(zip(nodes, vectors)), [])
            actual = np.zeros_like(saved)
            for change in node_changes:
                actual[change["node_id"]] = change["actual_delta_xy"]
            rounded_ok, rounded_reason = prior.feasible(info, actual, np.zeros_like(saved))
            if not rounded_ok:
                row.update(feasible=False, infeasible_reason="rounded_"+rounded_reason)
            else:
                directory = OUT / "frozen_inputs" / condition_id
                directory.mkdir(parents=True, exist_ok=False)
                network = directory / "network.lmp"; run_script = directory / "in.compression"
                network.write_text("".join(lines))
                run_script.write_text(script.replace("run 299800", "run 10000"))
                if any(abs(c["edited_k"]-c["original_k"]) > 1e-10 for c in spring_changes):
                    raise ValueError("Spring stiffness changed")
                row.update(network_path=str(network.relative_to(OUT)), network_sha256=prior.sha(network),
                           script_path=str(run_script.relative_to(OUT)), script_sha256=prior.sha(run_script),
                           node_changes=node_changes, spring_changes=spring_changes)
        conditions.append(row)
    stage_path = OUT / "stage" / f"network_{index:05d}.json"
    prior.dump(stage_path, {"trajectory_id": index, "arm": "rollout", "input_audit": input_audit,
        "source_network_sha256": prior.sha(info["network"]),
        "source_trajectory_sha256": input_audit["target_trajectory_sha256"],
        "original_fixed_side_indices": {key: sorted(map(int, value)) for key, value in
            directional_side_indices_from_box(
                torch.load(info["record"]["trajectory_path"], map_location="cpu", weights_only=False)[0],
                quantile=.1).items()},
        "thermal_seed": info["record"]["thermal_seed"], "directions": directions,
        "schedule": {str(f): 2e-5*f for f in FRAMES}, "q0": q0,
        "initial_support": initial_support, "support_history": history,
        "retired_groups": retired_groups, "retired_node_ids": sorted(retired),
        "trace": trace, "termination": termination, "attempt_count": attempt_count,
        "actual_step": accepted_count, "conditions": conditions,
        "job_id": os.environ["PBS_JOBID"], "protocol_sha256": prior.sha(CODE / "protocol.json")})
    prior.dump(OUT / "stage" / f"network_{index:05d}_receipt.json", {
        "trajectory_id": index, "stage_sha256": prior.sha(stage_path),
        "job_id": os.environ["PBS_JOBID"],
        "feasible": sum(c["feasible"] for c in conditions), "total": 2})
    print(index, "attempts", attempt_count, "retired", len(retired_groups),
          "termination", termination, "feasible", sum(c["feasible"] for c in conditions), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--index", type=int, required=True)
    stage(parser.parse_args().index)
