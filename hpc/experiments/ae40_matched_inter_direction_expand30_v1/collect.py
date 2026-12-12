"""Audit all declared signed interventions, including failures."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch

from common import ROOT, OUT, CAL_OUT, MANIFEST, IDS, sha, dump, load_module, verify_freeze

sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry")]
prior = load_module("matched_inter_prior_physical_audit", ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10/collect.py")
prior.OUT = OUT


def checked_result(design):
    path = OUT / "runs" / design["design_id"] / "result.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result["design_id"] != design["design_id"]:
            raise ValueError(f"Wrong result ID for {design['design_id']}")
    else:
        result = {"design_id": design["design_id"], "status": "failed", "valid": False,
                  "error": "Missing physical result"}
    physical_valid = bool(result.get("valid"))
    audit = prior.geometry(design) if physical_valid else {
        "geometry_valid": False, "geometry_failure": "Physical run failed", "geometry_frames_checked": 0}
    result.update(audit)
    result["physical_valid"] = physical_valid
    result["valid"] = bool(physical_valid and audit["geometry_valid"])
    return result


def main():
    torch.set_num_threads(1)
    if not (OUT / "global_freeze.json").exists():
        ledger = json.loads((OUT / "job_ledger.json").read_text())
        dump(OUT / "upstream_failure.json", {
            "status": "upstream_failure", "reason": "No successful global freeze receipt; no LAMMPS work was authorized",
            "job_ids": ledger["jobs"], "frozen_prior_calibration_receipt_exists": (CAL_OUT / "calibration.json").exists(),
            "rank_receipts_present": {str(index): (OUT / "stage1" / f"network_{index:05d}" / "selection.json").exists()
                                      for index in IDS},
            "planned_designs": 690, "physical_results_are_available": False})
        return
    try:
        frozen, receipt = verify_freeze(allow_failed=True)
    except (ValueError, FileNotFoundError, KeyError) as error:
        dump(OUT / "upstream_failure.json", {
            "status": "invalid_global_freeze", "reason": f"{type(error).__name__}: {error}",
            "planned_designs": 690, "physical_results_are_available": False})
        return
    if receipt["networks_failed"]:
        dump(OUT / "upstream_failure.json", {
            "status": "global_freeze_failed", "reason": "A required network had no feasible shared geometry factor",
            "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
            "global_freeze_sha256": sha(OUT / "global_freeze.json"),
            "failed_networks": {key: value["failure"] for key, value in frozen["networks"].items()
                                if value["status"] == "freeze_failed"},
            "planned_designs": 690, "physical_results_are_available": False})
        return
    manifest = json.loads(MANIFEST.read_text())
    jobs = {}
    for index in IDS:
        path = OUT / f"run_batch_{index:05d}.json"
        if path.exists():
            batch = json.loads(path.read_text())
            if batch["global_freeze_sha256"] != sha(OUT / "global_freeze.json") or \
               batch["frozen_designs_sha256"] != sha(OUT / "frozen_designs.json"):
                raise ValueError(f"Physical batch used different freeze {index}")
            jobs[str(index)] = batch["job_id"]
        else:
            jobs[str(index)] = None
    designs = {d["design_id"]: d for d in frozen["designs"]}
    outcomes = {key: checked_result(d) for key, d in designs.items()}
    replay = {}
    for index in IDS:
        if frozen["networks"][str(index)]["status"] == "freeze_failed":
            replay[str(index)] = {"valid": False, "error": frozen["networks"][str(index)]["failure"]}
            continue
        baseline = next(d for d in designs.values() if d["trajectory_id"] == index and d["kind"] == "baseline")
        outcome = outcomes[baseline["design_id"]]
        if outcome["physical_valid"]:
            try:
                replay[str(index)] = prior.baseline_check(index, baseline["design_id"], manifest)
            except (ValueError, OSError, KeyError) as error:
                replay[str(index)] = {"valid": False, "error": f"{type(error).__name__}: {error}"}
        else:
            replay[str(index)] = {"valid": False, "error": outcome.get("error", "Baseline failed")}
    dump(OUT / "baseline_replay.json", replay)
    rows = []
    for index in IDS:
        by_network = [d for d in designs.values() if d["trajectory_id"] == index]
        if not by_network:
            for kind, trial in [("top", -1)] + [("random", j) for j in range(10)]:
                for sign in (1, -1):
                    rows.append({"trajectory_id": index, "kind": kind, "trial": trial, "polarity": sign,
                                 "design_id": None, "valid": False, "error": frozen["networks"][str(index)]["failure"],
                                 "delta_p": None, "expected_signed_delta_p": None,
                                 "conditional_ae_delta_q": None})
            continue
        baseline = next(d for d in by_network if d["kind"] == "baseline")
        base = outcomes[baseline["design_id"]]
        for design in by_network:
            if design["kind"] == "baseline":
                continue
            result = outcomes[design["design_id"]]
            valid = bool(result["valid"] and base["valid"] and replay[str(index)]["valid"])
            delta = float(result["p_boundary_fit_10_50"] - base["p_boundary_fit_10_50"]) if valid else None
            rows.append({"trajectory_id": index, "kind": design["kind"], "trial": design["trial"],
                         "polarity": design["polarity"], "design_id": design["design_id"],
                         "network_sha256": design["network_sha256"], "valid": valid,
                         "physical_valid": result["physical_valid"], "geometry_valid": result["geometry_valid"],
                         "geometry_frames_checked": result["geometry_frames_checked"],
                         "baseline_replay_valid": replay[str(index)]["valid"],
                         "error": result.get("error") or result.get("geometry_failure") or
                                  (None if base["valid"] else "Baseline invalid") or
                                  (None if replay[str(index)]["valid"] else "Baseline replay mismatch"),
                         "p_boundary_fit_10_50": result.get("p_boundary_fit_10_50"),
                         "baseline_p_boundary_fit_10_50": base.get("p_boundary_fit_10_50"),
                         "delta_p": delta, "expected_signed_delta_p": delta * design["polarity"] if valid else None,
                         "conditional_ae_delta_q": design["conditional_ae_delta_q"],
                         "frames_valid": result.get("frames_valid"), "frames_total": result.get("frames_total"),
                         "boundary_fit_valid_frames": result.get("boundary_fit_valid_frames"),
                         "boundary_fit_total_frames": result.get("boundary_fit_total_frames")})
    table = pd.DataFrame(rows)
    if len(table) != 660:
        raise ValueError(f"Expected 660 declared signed edits, got {len(table)}")
    table.to_csv(OUT / "physical_effects.csv", index=False)
    comparisons = []
    networks = []
    for index in IDS:
        subset = table[table.trajectory_id == index]
        top = subset[subset.kind == "top"]
        plus = top[top.polarity == 1].iloc[0]
        minus = top[top.polarity == -1].iloc[0]
        plus_ok = bool(plus.valid and plus.delta_p > 0)
        minus_ok = bool(minus.valid and minus.delta_p < 0)
        pair_valid = bool(plus.valid and minus.valid)
        paired = bool(plus.valid and minus.valid and plus.p_boundary_fit_10_50 > minus.p_boundary_fit_10_50)
        networks.append({"trajectory_id": index, "freeze_status": frozen["networks"][str(index)]["status"],
                         "source_network_sha256": frozen["networks"][str(index)]["source_network_sha256"],
                         "rank_selection_sha256": frozen["networks"][str(index)]["rank_selection_sha256"],
                         "guided_plus_network_sha256": plus.get("network_sha256"),
                         "guided_minus_network_sha256": minus.get("network_sha256"),
                         "baseline_replay_valid": replay[str(index)]["valid"],
                         "guided_plus_valid": bool(plus.valid), "guided_minus_valid": bool(minus.valid),
                         "guided_plus_delta_p": plus.delta_p, "guided_minus_delta_p": minus.delta_p,
                         "guided_plus_correct": plus_ok, "guided_minus_correct": minus_ok,
                         "guided_pair_valid": pair_valid,
                         "paired_p_plus_gt_p_minus": paired, "both_correct": plus_ok and minus_ok,
                         "all_designs_valid": int(sum(outcomes[d["design_id"]]["valid"] for d in designs.values()
                                                      if d["trajectory_id"] == index)),
                         "all_designs_total": 23})
        for sign in (1, -1):
            guided = top[top.polarity == sign].iloc[0]
            controls = subset[(subset.kind == "random") & (subset.polarity == sign)]
            valid_controls = controls[controls.valid]
            median = float(valid_controls.expected_signed_delta_p.median()) if len(valid_controls) else None
            comparisons.append({"trajectory_id": index, "polarity": sign,
                                "guided_valid": bool(guided.valid), "guided_total": 1,
                                "control_valid": len(valid_controls), "control_total": 10,
                                "guided_delta_p": guided.delta_p,
                                "guided_expected_signed_delta_p": guided.expected_signed_delta_p,
                                "control_median_expected_signed_delta_p": median,
                                "guided_abs_delta_p": abs(guided.delta_p) if guided.valid else None,
                                "control_median_abs_delta_p": float(valid_controls.delta_p.abs().median())
                                if len(valid_controls) else None,
                                "guided_beats_control_median": bool(guided.valid and median is not None and
                                                                    guided.expected_signed_delta_p > median),
                                "guided_sign_correct": plus_ok if sign == 1 else minus_ok})
    pd.DataFrame(comparisons).to_csv(OUT / "signed_control_comparison.csv", index=False)
    pd.DataFrame(networks).to_csv(OUT / "network_effects.csv", index=False)
    summary = {"job_ids": jobs, "frozen_designs_sha256": sha(OUT / "frozen_designs.json"),
               "global_freeze_sha256": sha(OUT / "global_freeze.json"),
               "designs_valid": sum(bool(r["valid"]) for r in outcomes.values()),
               "designs_total": 690, "designs_frozen": len(designs),
               "baseline_replay_valid": sum(bool(r["valid"]) for r in replay.values()),
               "baseline_replay_total": 30,
               "signed_effects_valid": int(table.valid.sum()), "signed_effects_total": 660,
               "guided_plus_correct": sum(n["guided_plus_correct"] for n in networks),
               "guided_plus_total": 30, "guided_minus_correct": sum(n["guided_minus_correct"] for n in networks),
               "guided_minus_total": 30, "signed_arms_correct": sum(n["guided_plus_correct"] + n["guided_minus_correct"] for n in networks),
               "signed_arms_total": 60, "paired_order_correct": sum(n["paired_p_plus_gt_p_minus"] for n in networks),
               "paired_order_valid": sum(n["guided_pair_valid"] for n in networks),
               "paired_order_total": 30, "both_correct": sum(n["both_correct"] for n in networks),
               "both_total": 30, "guided_beats_control_median": sum(c["guided_beats_control_median"] for c in comparisons),
               "control_comparisons_total": 60, "networks_freeze_failed": receipt["networks_failed"]}
    dump(OUT / "physical_completion.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
