"""Describe physical stiffness-budget confounding in the frozen broad study.

Fits a separate response-versus-sum(delta K) line to each original network's
twenty uniform-random controls. This is a post-verification description, not a
design-selection rule or a causal adjustment.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "notebooks/results/mini_temperature200_weak_restoration/latent_broad_followup"
PRIMARY = "p_boundary_fit_30_499"
ROWS_PATH = OUT / "budget_response_network_arms.csv"
DIAGNOSTIC_PATH = OUT / "budget_response_diagnostic.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_frozen_inputs() -> tuple[dict, dict, dict, dict, list[dict]]:
    protocol_path = OUT / "protocol.json"
    frozen_path = OUT / "frozen_designs.json"
    results_path = OUT / "physical_results.csv"
    summary_path = OUT / "summary.json"
    protocol, frozen, summary = (read_json(path) for path in
                                 (protocol_path, frozen_path, summary_path))
    if summary["status"] != "collected":
        raise ValueError("Broad physical study has not been collected")
    if frozen["protocol_sha256"] != sha(protocol_path) or \
       summary["protocol_sha256"] != sha(protocol_path) or \
       summary["frozen_designs_sha256"] != sha(frozen_path) or \
       summary["physical_results_sha256"] != sha(results_path):
        raise ValueError("Broad frozen protocol, designs, or collected results changed")
    if summary["conditions_total"] != protocol["conditions_total"] or \
       protocol["conditions_total"] != 402:
        raise ValueError("Broad condition matrix is incomplete")
    with results_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(frozen["conditions"]):
        raise ValueError("Physical condition rows differ from frozen matrix")
    return protocol, frozen, summary, {"protocol": sha(protocol_path),
        "frozen_designs": sha(frozen_path), "summary": sha(summary_path),
        "physical_results": sha(results_path),
        "source_manifest": sha(OUT / "source_manifest.json"),
        "selection": sha(OUT / "selection.json")}, rows


def checked_rows(frozen: dict, physical_rows: list[dict]) -> tuple[dict, dict]:
    designs = {row["design_id"]: row for row in frozen["designs"]}
    if len(designs) != len(frozen["designs"]):
        raise ValueError("Duplicate frozen design ID")
    by_key = {}
    for row in physical_rows:
        key = (int(row["trajectory_id"]), row["arm"], int(row["trial"]))
        if key in by_key:
            raise ValueError(f"Duplicate physical condition: {key}")
        by_key[key] = row
    for condition in frozen["conditions"]:
        key = (condition["trajectory_id"], condition["arm"], condition["trial"])
        if key not in by_key or by_key[key]["design_id"] != condition["design_id"]:
            raise ValueError(f"Frozen/physical condition mismatch: {key}")
    if len(by_key) != len(frozen["conditions"]):
        raise ValueError("Unexpected physical condition")
    return designs, by_key


def budget(design: dict) -> float:
    changes = design["changes"]
    if len(changes) != 4:
        raise ValueError(f"Expected four restored springs: {design['design_id']}")
    increments = np.asarray([float(row["new_k"]) - float(row["old_k"])
                             for row in changes], dtype=float)
    if not np.isfinite(increments).all() or np.any(increments <= 0):
        raise ValueError(f"Invalid physical K additions: {design['design_id']}")
    return float(increments.sum())


def effect(row: dict) -> float | None:
    if row["valid"] not in ("True", "False"):
        raise ValueError(f"Invalid physical validity field: {row['condition_id']}")
    if row["valid"] == "False":
        return None
    value = float(row[f"delta_{PRIMARY}"])
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite valid physical response: {row['condition_id']}")
    return value


def fit_controls(budgets: np.ndarray, responses: np.ndarray) -> tuple[float, float, float]:
    if len(budgets) != 20 or len(responses) != 20:
        raise ValueError("Exactly twenty controls required for response fit")
    if np.ptp(budgets) <= 1e-12:
        raise ValueError("Control K budgets have no slope-identifying variation")
    design = np.column_stack((np.ones(20), budgets))
    intercept, slope = np.linalg.lstsq(design, responses, rcond=None)[0]
    fitted = intercept + slope * budgets
    total = float(np.square(responses-responses.mean()).sum())
    residual = float(np.square(responses-fitted).sum())
    r2 = 1.0 - residual/total if total > 1e-24 else None
    return float(intercept), float(slope), r2


def aggregate(arm: str, rows: list[dict], total: int) -> dict:
    valid = [row for row in rows if row["diagnostic_valid"]]
    values = np.asarray([row["target_minus_control_budget_fit"] for row in valid], dtype=float)
    raw = np.asarray([row["target_minus_random_mean"] for row in valid], dtype=float)
    n = len(values)
    if n:
        rng = np.random.default_rng(20261005)
        draws = rng.integers(0, n, size=(10000, n))
        adjusted_ci = np.percentile(values[draws].mean(axis=1), [2.5, 97.5]).tolist()
        raw_ci = np.percentile(raw[draws].mean(axis=1), [2.5, 97.5]).tolist()
    else:
        adjusted_ci = raw_ci = None
    return {"arm": arm, "networks_valid": n, "networks_total": total,
            "scope": "full_declared_cohort" if n == total else "valid_only_descriptive_if_incomplete",
            "networks_target_budget_outside_control_range": sum(
                row["target_budget_outside_control_range"] for row in valid),
            "adjusted_mean": float(values.mean()) if n else None,
            "adjusted_sample_sd": float(values.std(ddof=1)) if n > 1 else None,
            "adjusted_bootstrap_ci95": adjusted_ci,
            "unadjusted_mean": float(raw.mean()) if n else None,
            "unadjusted_sample_sd": float(raw.std(ddof=1)) if n > 1 else None,
            "unadjusted_bootstrap_ci95": raw_ci}


def main() -> None:
    if ROWS_PATH.exists() or DIAGNOSTIC_PATH.exists():
        raise FileExistsError("Budget diagnostic already exists")
    protocol, frozen, summary, input_sha, physical_rows = load_frozen_inputs()
    designs, by_key = checked_rows(frozen, physical_rows)
    arms = protocol["arms"]
    output = []
    for index in protocol["cohort_ids"]:
        controls = [by_key[(index, "random", trial)] for trial in range(20)]
        control_budget = np.asarray([budget(designs[row["design_id"]])
                                     for row in controls], dtype=float)
        control_effect = [effect(row) for row in controls]
        valid_controls = sum(value is not None for value in control_effect)
        if valid_controls == 20:
            responses = np.asarray(control_effect, dtype=float)
            intercept, slope, r2 = fit_controls(control_budget, responses)
            random_mean = float(responses.mean())
        else:
            intercept = slope = r2 = random_mean = None
        for arm in arms:
            target = by_key[(index, arm, -1)]
            target_budget = budget(designs[target["design_id"]])
            target_effect = effect(target)
            complete = target_effect is not None and valid_controls == 20
            predicted = intercept + slope * target_budget if complete else None
            output.append({"trajectory_id": index, "arm": arm,
                "target_design_id": target["design_id"],
                "target_valid": target_effect is not None,
                "random_valid": valid_controls, "random_total": 20,
                "diagnostic_valid": complete,
                "failure": None if complete else
                    ("target_invalid" if target_effect is None else "random_controls_incomplete"),
                "target_sum_delta_k": target_budget,
                "control_sum_delta_k_min": float(control_budget.min()),
                "control_sum_delta_k_max": float(control_budget.max()),
                "control_sum_delta_k_mean": float(control_budget.mean()),
                "target_budget_outside_control_range": bool(
                    target_budget < control_budget.min() or target_budget > control_budget.max()),
                "control_fit_intercept": intercept, "control_fit_slope": slope,
                "control_fit_r2": r2, "target_delta_p": target_effect,
                "random_mean_delta_p": random_mean,
                "predicted_control_delta_p_at_target_budget": predicted,
                "target_minus_control_budget_fit": target_effect-predicted if complete else None,
                "target_minus_random_mean": target_effect-random_mean if complete else None})
    if len(output) != len(protocol["cohort_ids"]) * len(arms):
        raise ValueError("Budget diagnostic arm matrix incomplete")
    fields = list(output[0])
    with ROWS_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    diagnostic = {"study": "post_verification_broad_stiffness_budget_diagnostic",
        "status": "descriptive_only", "source": protocol["source"],
        "primary_arm": protocol["primary_arm"], "primary_metric": PRIMARY,
        "analysis_script_path": str(Path(__file__).resolve().relative_to(ROOT)),
        "analysis_script_sha256": sha(Path(__file__)),
        "budget_diagnostic_declaration_sha256": sha(OUT / "budget_diagnostic_declaration.json"),
        "input_sha256": input_sha, "row_csv_sha256": sha(ROWS_PATH),
        "frozen_conditions_total": len(frozen["conditions"]),
        "collected_conditions_valid": summary["conditions_valid"],
        "collected_conditions_total": summary["conditions_total"],
        "main_networks_total": len(protocol["cohort_ids"]),
        "ancillary_ids_excluded": protocol["ancillary_ids"],
        "method": "Per network, OLS with intercept on only twenty uniform-random control delta-p values versus sum(new_k-old_k); predict at each target sum-delta-k. The residual is descriptive, especially outside the control budget range; it is not a causal correction.",
        "bootstrap_seed": 20261005, "bootstrap_replicates": 10000,
        "bootstrap_unit": "original_network",
        "arms": [aggregate(arm, [row for row in output if row["arm"] == arm],
                           len(protocol["cohort_ids"])) for arm in arms],
        "invalid_network_arms": [
            {"trajectory_id": row["trajectory_id"], "arm": row["arm"],
             "reason": row["failure"], "random_valid": row["random_valid"],
             "random_total": row["random_total"]}
            for row in output if not row["diagnostic_valid"]]}
    DIAGNOSTIC_PATH.write_text(json.dumps(diagnostic, indent=2, sort_keys=True,
                                          allow_nan=False) + "\n")
    print(json.dumps({"network_arms": len(output), "valid": sum(
        row["diagnostic_valid"] for row in output),
        "diagnostic_sha256": sha(DIAGNOSTIC_PATH)}, sort_keys=True))


if __name__ == "__main__":
    main()
