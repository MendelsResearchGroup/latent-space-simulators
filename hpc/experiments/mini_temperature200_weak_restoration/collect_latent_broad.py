"""Collect all broad latent-restoration outcomes, including invalid designs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_latent_broad import physical

PRIMARY = "p_boundary_fit_30_499"
METRICS = (PRIMARY, "p_boundary_endpoint_499", "p_box_fit_30_499")
COUNTS = ("frames_valid", "frames_total", "boundary_fit_valid_frames",
          "boundary_fit_total_frames", "box_fit_valid_frames", "box_fit_total_frames")


def baseline_replay(out: Path, index: int, did: str, original_sha: str) -> dict:
    records = json.loads(physical.DATA_MANIFEST.read_text())["datasets"]["stiffness_low"]["records"]
    record = records[index]
    trajectory = Path(record["trajectory_path"])
    if physical.sha(trajectory) != original_sha or record["trajectory_sha256"] != original_sha:
        raise ValueError(f"Cached original trajectory changed: {index}")
    source = torch.load(trajectory, map_location="cpu", weights_only=False)[:500]
    if len(source) != 500:
        raise ValueError(f"Cached original lacks 500 frames: {index}")
    xy = np.stack([graph.x[:, :2].detach().cpu().double().numpy() for graph in source])
    boxes = np.asarray([[graph.box.x1, graph.box.x2, graph.box.y1, graph.box.y2]
                        for graph in source], dtype=float)
    with np.load(out/"runs"/did/"trajectory_0_499.npz") as replay:
        replay_xy, replay_boxes, steps = replay["positions"], replay["boxes"], replay["steps"]
    if replay_xy.shape != xy.shape or replay_boxes.shape != boxes.shape or steps.tolist() != physical.STEPS:
        raise ValueError(f"Baseline replay shape/cadence changed: {index}")
    xy_error = float(np.max(np.abs(replay_xy-xy)))
    box_error = float(np.max(np.abs(replay_boxes-boxes)))
    return dict(trajectory_id=index, baseline_design_id=did, frames_checked=500,
                position_max_abs=xy_error, box_bound_max_abs=box_error,
                position_tolerance=1e-5, box_bound_tolerance=1e-10,
                valid=bool(xy_error <= 1e-5 and box_error <= 1e-10))


def arm_summary(arm: str, comparisons: list[dict], cohort_count: int) -> dict:
    rows = [row for row in comparisons if row["arm"] == arm]
    complete_rows = [row for row in rows if row["comparison_complete"]]
    advantages = np.asarray([row["target_minus_random_mean"] for row in complete_rows], dtype=float)
    mean = float(np.mean(advantages)) if len(advantages) else None
    sd = float(np.std(advantages, ddof=1)) if len(advantages) > 1 else None
    if len(advantages):
        rng = np.random.default_rng(20261005)
        boot = np.mean(advantages[rng.integers(0, len(advantages), size=(10000, len(advantages)))], axis=1)
        ci = [float(value) for value in np.percentile(boot, [2.5, 97.5])]
    else:
        ci = [None, None]
    wins = sum(row["target_minus_random_mean"] > 0 for row in complete_rows)
    positive = sum(row["target_delta_p"] > 0 for row in complete_rows)
    n = len(complete_rows)
    sign_p = float(sum(math.comb(n, k) for k in range(wins, n+1))/2**n) if n else None
    full = n == cohort_count and len(rows) == cohort_count
    return dict(arm=arm, networks_valid=n, networks_total=cohort_count,
                aggregate_scope="full_declared_cohort" if full else "valid_only_descriptive_if_incomplete",
                mean_target_minus_random_mean=mean, sd_target_minus_random_mean=sd,
                bootstrap_seed=20261005, bootstrap_replicates=10000,
                bootstrap_ci95=ci, wins_over_random_mean=wins,
                positive_physical_deltas=positive, exact_one_sided_sign_p=sign_p,
                declared_criterion_met=bool(full and mean is not None and mean > .01 and
                    ci[0] is not None and ci[0] > 0 and wins >= 12 and positive >= 13))


def collect(out: Path) -> None:
    torch.set_num_threads(1)
    protocol_path, frozen_path = out/"protocol.json", out/"frozen_designs.json"
    protocol, frozen = (json.loads(path.read_text()) for path in (protocol_path, frozen_path))
    batch = json.loads((out/"run_batch.json").read_text())
    if frozen["protocol_sha256"] != physical.sha(protocol_path) or \
       batch["frozen_designs_sha256"] != physical.sha(frozen_path) or \
       batch["planned_design_ids"] != [row["design_id"] for row in frozen["designs"]]:
        raise ValueError("Broad frozen batch identity changed")
    if batch["parent_physical_runner_sha256"] != physical.sha(Path(physical.__file__)):
        raise ValueError("Frozen physical scorer changed")
    designs = {row["design_id"]: row for row in frozen["designs"]}
    originals = {row["trajectory_id"]: row for row in frozen["originals"]}
    results = {}
    for did, design in designs.items():
        path = out/"runs"/did/"result.json"
        row = json.loads(path.read_text()) if path.exists() else dict(
            design_id=did, status="failed", valid=False, error="Missing result.json")
        if row["design_id"] != did:
            raise ValueError(f"Physical result ID changed: {did}")
        results[did] = row
    ids = [*protocol["cohort_ids"], *protocol["ancillary_ids"]]
    baselines = {}
    for index in ids:
        condition = next(row for row in frozen["conditions"] if row["trajectory_id"] == index
                         and row["arm"] == "baseline")
        did = condition["design_id"]
        if results[did].get("valid"):
            try:
                parity = baseline_replay(out, index, did, originals[index]["original_trajectory_sha256"])
            except Exception as error:
                parity = dict(trajectory_id=index, baseline_design_id=did, valid=False,
                              error=f"{type(error).__name__}: {error}")
        else:
            parity = dict(trajectory_id=index, baseline_design_id=did, valid=False,
                          error=results[did].get("error") or "Baseline physical run invalid")
        baselines[index] = parity
    physical.dump(out/"baseline_replay.json", [baselines[index] for index in ids])
    baseline_result = {index: results[baselines[index]["baseline_design_id"]] for index in ids}
    rows = []
    for condition in frozen["conditions"]:
        index, did = condition["trajectory_id"], condition["design_id"]
        result, design, base = results[did], designs[did], baseline_result[index]
        valid = bool(result.get("valid") and baselines[index]["valid"])
        row = dict(condition_id=f"stiffness_low_{index}_{condition['arm']}_{condition['trial']}",
                   **condition, valid=valid, physical_valid=bool(result.get("valid")),
                   baseline_replay_valid=bool(baselines[index]["valid"]),
                   status=result["status"], error=result.get("error") or
                   (None if baselines[index]["valid"] else "Baseline replay mismatch"),
                   geometry_valid=result.get("geometry_valid", False),
                   geometry_frames_checked=result.get("geometry_frames_checked", 0),
                   geometry_first_failure=result.get("geometry_first_failure"),
                   network_sha256=design["network_sha256"], script_sha256=design["script_sha256"],
                   trajectory_sha256=result.get("trajectory_sha256"),
                   source_result_path=str(out/"runs"/did/"result.json"),
                   source_result_sha256=physical.sha(out/"runs"/did/"result.json")
                       if (out/"runs"/did/"result.json").exists() else None)
        for metric in METRICS:
            row[metric] = result.get(metric)
            row[f"delta_{metric}"] = float(result[metric]-base[metric]) if valid else None
        for field in COUNTS:
            row[field] = result.get(field)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/"physical_results.csv", index=False)
    comparisons = []
    for index in protocol["cohort_ids"]:
        network = [row for row in rows if row["trajectory_id"] == index]
        controls = [row for row in network if row["arm"] == "random"]
        if len(controls) != 20:
            raise ValueError(f"Random control count changed: {index}")
        good = [row for row in controls if row["valid"]]
        deltas = [row[f"delta_{PRIMARY}"] for row in good]
        for arm in protocol["arms"]:
            target = next(row for row in network if row["arm"] == arm)
            delta = target[f"delta_{PRIMARY}"]
            complete = bool(target["valid"] and len(good) == 20)
            below = sum(value < delta for value in deltas) if delta is not None else None
            ge = sum(value >= delta for value in deltas) if delta is not None else None
            comparisons.append(dict(trajectory_id=index, arm=arm,
                baseline_valid=bool(baselines[index]["valid"]), target_design_id=target["design_id"],
                target_valid=bool(target["valid"]), random_valid=len(good), random_total=20,
                comparison_complete=complete, target_delta_p=delta,
                random_mean=float(np.mean(deltas)) if deltas else None,
                random_sd=float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
                random_median=float(np.median(deltas)) if deltas else None,
                random_deltas=deltas, count_random_strictly_below=below,
                count_random_greater_equal=ge, random_rank_tail_p=(1+ge)/21 if complete else None,
                target_minus_random_mean=delta-float(np.mean(deltas)) if complete else None,
                error=target["error"] if not target["valid"] else None))
    pd.DataFrame([{key: json.dumps(value) if isinstance(value, list) else value
                   for key, value in row.items()} for row in comparisons]).to_csv(
                       out/"arm_comparisons.csv", index=False)
    arm_summaries = [arm_summary(arm, comparisons, len(protocol["cohort_ids"]))
                     for arm in protocol["arms"]]
    ancillary = [row for row in rows if row["trajectory_id"] in protocol["ancillary_ids"]]
    summary = dict(status="collected", job_id=batch["job_id"],
        protocol_sha256=physical.sha(protocol_path), frozen_designs_sha256=physical.sha(frozen_path),
        selection_sha256=physical.sha(out/"selection.json"),
        source_manifest_sha256=physical.sha(out/"source_manifest.json"),
        designs_total=len(designs), designs_valid=sum(bool(row.get("valid")) for row in results.values()),
        conditions_total=len(rows), conditions_valid=sum(bool(row["valid"]) for row in rows),
        failed_design_ids=[did for did, result in results.items() if not result.get("valid")],
        baseline_replay=[baselines[index] for index in ids],
        comparisons=comparisons, arms=arm_summaries, ancillary=ancillary,
        primary_arm=protocol["primary_arm"],
        physical_results_sha256=physical.sha(out/"physical_results.csv"),
        arm_comparisons_sha256=physical.sha(out/"arm_comparisons.csv"),
        collector_sha256=physical.sha(Path(__file__)))
    physical.dump(out/"summary.json", summary)
    print(json.dumps(dict(designs_valid=summary["designs_valid"], designs_total=len(designs),
                          conditions_valid=summary["conditions_valid"], conditions_total=len(rows),
                          primary=next(row for row in arm_summaries if row["arm"] == protocol["primary_arm"]))),
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    collect(parser.parse_args().output_root.resolve())


if __name__ == "__main__":
    main()
