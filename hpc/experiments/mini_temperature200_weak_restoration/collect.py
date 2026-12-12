"""Collect every declared weak-restoration outcome without selecting a winner."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_physical import DATA_MANIFEST, IDS, STEPS, dump, sha

PRIMARY = "p_boundary_fit_30_499"
SECONDARY = ("p_boundary_endpoint_499", "p_box_fit_30_499")


def baseline_check(out: Path, design_id: str, index: int, trajectory_sha256: str) -> dict:
    records = json.loads(DATA_MANIFEST.read_text())["datasets"]["stiffness_low"]["records"]
    record = records[index]
    path = Path(record["trajectory_path"])
    if sha(path) != trajectory_sha256 or record["trajectory_sha256"] != trajectory_sha256:
        raise ValueError(f"Cached original changed before collection: {index}")
    source = torch.load(path, map_location="cpu", weights_only=False)[:500]
    if len(source) != 500:
        raise ValueError(f"Cached original lacks 500 frames: {index}")
    original_xy = np.stack([graph.x[:, :2].detach().cpu().double().numpy() for graph in source])
    original_box = np.asarray([[graph.box.x1, graph.box.x2, graph.box.y1, graph.box.y2]
                               for graph in source], dtype=float)
    with np.load(out/"runs"/design_id/"trajectory_0_499.npz") as replay:
        positions, boxes, steps = replay["positions"], replay["boxes"], replay["steps"]
    if positions.shape != original_xy.shape or boxes.shape != original_box.shape or steps.tolist() != STEPS:
        raise ValueError(f"Baseline replay shape/cadence differs: {index}")
    xy_error = float(np.max(np.abs(positions-original_xy)))
    box_error = float(np.max(np.abs(boxes-original_box)))
    return dict(trajectory_id=index, baseline_design_id=design_id,
                frames_checked=500, position_max_abs=xy_error,
                box_bound_max_abs=box_error, position_tolerance=1e-5,
                box_bound_tolerance=1e-10,
                valid=bool(xy_error <= 1e-5 and box_error <= 1e-10))


def finite_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    out = args.output_root.resolve()
    torch.set_num_threads(1)
    frozen_path, protocol_path = out/"frozen_designs.json", out/"protocol.json"
    frozen = json.loads(frozen_path.read_text())
    protocol = json.loads(protocol_path.read_text())
    batch = json.loads((out/"run_batch.json").read_text())
    if frozen["protocol_sha256"] != sha(protocol_path) or batch["frozen_designs_sha256"] != sha(frozen_path):
        raise ValueError("Frozen physical provenance changed")
    if batch["planned_design_ids"] != [row["design_id"] for row in frozen["designs"]]:
        raise ValueError("Physical batch identity differs from frozen matrix")
    designs = {row["design_id"]: row for row in frozen["designs"]}
    originals = {int(row["trajectory_id"]): row for row in frozen["originals"]}
    results = {}
    for did, design in designs.items():
        path = out/"runs"/did/"result.json"
        row = json.loads(path.read_text()) if path.exists() else dict(
            design_id=did, status="failed", valid=False, error="Missing result.json")
        row["physical_valid"] = bool(row.get("valid"))
        row["source"] = design["source"]
        row["trajectory_id"] = design["trajectory_id"]
        row["network_sha256"] = design["network_sha256"]
        row["script_sha256"] = design["script_sha256"]
        results[did] = row
    baselines = {}
    for index in IDS:
        matches = [row for row in frozen["conditions"]
                   if int(row["trajectory_id"]) == index and row["arm"] == "baseline"]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one frozen baseline: {index}")
        did = matches[0]["design_id"]
        result = results[did]
        if result["physical_valid"]:
            try:
                parity = baseline_check(out, did, index, originals[index]["original_trajectory_sha256"])
            except Exception as error:
                parity = dict(trajectory_id=index, baseline_design_id=did, valid=False,
                              error=f"{type(error).__name__}: {error}")
        else:
            parity = dict(trajectory_id=index, baseline_design_id=did, valid=False,
                          error=result.get("error") or "Baseline physical run invalid")
        baselines[index] = parity
    dump(out/"baseline_replay.json", [baselines[index] for index in IDS])

    condition_rows = []
    for condition in frozen["conditions"]:
        index, did = int(condition["trajectory_id"]), condition["design_id"]
        result = results[did]
        valid = bool(result["physical_valid"] and baselines[index]["valid"])
        row = dict(condition_id=f"stiffness_low_{index}_{condition['arm']}_{condition['trial']}",
                   **condition, valid=valid, status=result["status"],
                   physical_valid=result["physical_valid"],
                   geometry_valid=result.get("geometry_valid", False),
                   geometry_frames_checked=result.get("geometry_frames_checked", 0),
                   baseline_replay_valid=baselines[index]["valid"],
                   error=result.get("error") or
                   (None if baselines[index]["valid"] else "Baseline replay mismatch"),
                   geometry_first_failure=result.get("geometry_first_failure"),
                   trajectory_sha256=result.get("trajectory_sha256"),
                   network_sha256=designs[did]["network_sha256"],
                   script_sha256=designs[did]["script_sha256"])
        for field in (PRIMARY, *SECONDARY, "frames_valid", "frames_total",
                      "boundary_fit_valid_frames", "boundary_fit_total_frames",
                      "box_fit_valid_frames", "box_fit_total_frames"):
            row[field] = result.get(field)
        for field in (PRIMARY, *SECONDARY):
            base = results[next(item["design_id"] for item in frozen["conditions"]
                                if int(item["trajectory_id"]) == index and item["arm"] == "baseline")]
            row[f"delta_{field}"] = (float(result[field]-base[field]) if valid else None)
        condition_rows.append(row)
    pd.DataFrame(condition_rows).to_csv(out/"physical_results.csv", index=False)
    by_arm = [arm for arm in protocol["intervention"]["rankings"]]
    comparisons = []
    for index in IDS:
        network_rows = [row for row in condition_rows if int(row["trajectory_id"]) == index]
        controls = [row for row in network_rows if row["arm"] == "random"]
        if len(controls) != protocol["controls"]["count_per_network"]:
            raise ValueError(f"Random control count changed: {index}")
        random_valid = [row for row in controls if row["valid"]]
        random_deltas = [row[f"delta_{PRIMARY}"] for row in random_valid]
        for arm in by_arm:
            targets = [row for row in network_rows if row["arm"] == arm]
            if len(targets) != 1:
                raise ValueError(f"Target condition count changed: {index}/{arm}")
            target = targets[0]
            delta = target[f"delta_{PRIMARY}"]
            complete = bool(target["valid"] and len(random_valid) == len(controls))
            count_below = sum(value < delta for value in random_deltas) if delta is not None else None
            count_ge = sum(value >= delta for value in random_deltas) if delta is not None else None
            comparisons.append(dict(trajectory_id=index, arm=arm,
                baseline_valid=baselines[index]["valid"], target_design_id=target["design_id"],
                target_valid=target["valid"], random_valid=len(random_valid), random_total=len(controls),
                comparison_complete=complete, target_delta_p=delta,
                random_mean=finite_mean(random_deltas),
                random_sd=float(np.std(random_deltas, ddof=1)) if len(random_deltas)>1 else None,
                random_median=float(np.median(random_deltas)) if random_deltas else None,
                random_deltas=random_deltas, count_random_strictly_below=count_below,
                count_random_greater_equal=count_ge,
                random_rank_tail_p=(1+count_ge)/(1+len(random_deltas))
                    if complete else None,
                target_minus_random_mean=(delta-float(np.mean(random_deltas)))
                    if complete else None,
                error=target["error"] if not target["valid"] else None))
    pd.DataFrame([{key: json.dumps(value) if isinstance(value, list) else value
                   for key, value in row.items()} for row in comparisons]).to_csv(
                       out/"arm_comparisons.csv", index=False)
    arm_summaries = []
    for arm in by_arm:
        rows = [row for row in comparisons if row["arm"] == arm]
        complete = all(row["comparison_complete"] for row in rows)
        mean_advantage = finite_mean([row["target_minus_random_mean"] for row in rows
                                      if row["target_minus_random_mean"] is not None])
        arm_summaries.append(dict(arm=arm, networks_valid=sum(row["comparison_complete"] for row in rows),
            networks_total=len(rows), all_target_changes_positive=bool(complete and all(
                row["target_delta_p"] > 0 for row in rows)),
            all_targets_above_95pct_random=bool(complete and all(
                row["count_random_strictly_below"] / row["random_total"] > .95 for row in rows)),
            mean_target_minus_random_mean=mean_advantage,
            declared_criterion_met=bool(complete and mean_advantage is not None and
                all(row["target_delta_p"] > 0 for row in rows) and
                all(row["count_random_strictly_below"] / row["random_total"] > .95 for row in rows) and
                mean_advantage >= .01)))
    network_completion = [dict(trajectory_id=index,
        designs_valid=sum(bool(row["physical_valid"]) for row in results.values()
                          if int(row["trajectory_id"]) == index),
        designs_total=sum(int(row["trajectory_id"]) == index for row in results.values()),
        conditions_valid=sum(bool(row["valid"]) for row in condition_rows
                             if int(row["trajectory_id"]) == index),
        conditions_total=sum(int(row["trajectory_id"]) == index for row in condition_rows),
        baseline_replay_valid=baselines[index]["valid"]) for index in IDS]
    summary = dict(status="collected", job_id=batch["job_id"],
        frozen_designs_sha256=sha(frozen_path), protocol_sha256=sha(protocol_path),
        collector_sha256=sha(Path(__file__)), designs_total=len(designs),
        designs_valid=sum(row["physical_valid"] for row in results.values()),
        conditions_total=len(condition_rows), conditions_valid=sum(row["valid"] for row in condition_rows),
        failed_design_ids=[did for did, row in results.items() if not row["physical_valid"]],
        baseline_replay=[baselines[index] for index in IDS], networks=network_completion,
        comparisons=comparisons, arms=arm_summaries,
        physical_results_sha256=sha(out/"physical_results.csv"),
        arm_comparisons_sha256=sha(out/"arm_comparisons.csv"))
    dump(out/"summary.json", summary)
    print(json.dumps({"conditions_valid":summary["conditions_valid"],
                      "conditions_total":summary["conditions_total"],
                      "arms":arm_summaries}, indent=2), flush=True)


if __name__ == "__main__":
    main()
