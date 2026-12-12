"""Read-only first-order audit of frozen low-T JEPA engineering edits.

Run with ``./tools/remote.py exec -- /home/alexz/miniconda3/envs/modular-network-simulator/bin/python tools/analysis/jepa_gradient_audit.py``.
This recomputes the original, frozen objective gradients at the unedited networks;
it does not train, optimize, select designs, or invoke the simulator.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hpc.experiments.paper_jepa_lowt_engineering_v1 import run


STUDY = ROOT / "notebooks/results/paper_jepa_lowt_engineering_v1"
OUTPUT = ROOT / "docs/research/jepa_gradient_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fraction(rows, predicate):
    return {"valid": sum(bool(predicate(r)) for r in rows), "total": len(rows)}


def distribution(values):
    a = np.asarray(values, dtype=float)
    return {"count": len(a), "median": float(np.median(a)),
            "min": float(np.min(a)), "q25": float(np.quantile(a, .25)),
            "q75": float(np.quantile(a, .75)), "max": float(np.max(a))}


def main() -> None:
    frozen = json.loads((STUDY / "frozen_designs.json").read_text())
    physical = json.loads((STUDY / "physical_results.json").read_text())
    completion = json.loads((STUDY / "physical_completion.json").read_text())
    assert sha(STUDY / "physical_results.json") == completion["results_sha256"]
    design_by_id = {d["design_id"]: d for d in frozen["designs"]}
    assert len(design_by_id) == len(physical) == 1800
    for name, expected in frozen["code_sha256"].items():
        assert sha(run.CODE / name) == expected, name
    checkpoint = ROOT / "notebooks/results/paper_jepa_lowt_v1/forty_s123/selected_ae.pt"
    assert sha(checkpoint) == frozen["model_checkpoint_sha256"]
    assert sha(STUDY / "frozen_designs.json") == json.loads((STUDY / "global_freeze.json").read_text())["frozen_designs_sha256"]

    path = np.load(STUDY / "calibration_paths.npz")
    record = json.loads((STUDY / "calibration.json").read_text())
    assert sha(STUDY / "calibration_paths.npz") == record["paths_sha256"]
    cal = {"ids": path["ids"].tolist(), "p": path["p"],
           "progress": path["progress"], "z": path["z"],
           "low_ids": record["low_ids"], "high_ids": record["high_ids"]}
    assert set(design_by_id) == {r["design_id"] for r in physical}
    rows = []
    for network_id in run.IDS:
        info = run.read_network(network_id)
        stacks, _, parity, _, nearest = run.gradients(info, cal)
        ranking = json.loads((STUDY / f"rankings/network_{network_id:05d}.json").read_text())
        assert nearest == ranking["auxiliary_nearest_calibration_id"]
        assert max(parity.values()) < 1e-5
        for objective in ("within", "between"):
            selected = ranking["selected"][objective]
            selected_grad = stacks[objective].mean(0).numpy()[selected]
            normalized = selected_grad / np.linalg.norm(selected_grad, axis=1).max()
            assert np.allclose(normalized, ranking["vectors"][objective], atol=1e-9)
        baseline = next(r for r in physical if r["trajectory_id"] == network_id and r["kind"] == "baseline")
        assert baseline["valid"]
        baseline_p = float(baseline["p_boundary_fit_10_50"])
        for r in physical:
            if r["trajectory_id"] != network_id or r["kind"] == "baseline":
                continue
            design = design_by_id[r["design_id"]]
            objective = design["objective"]
            mean_grad = stacks[objective].mean(0).numpy()
            prediction = sum(float(np.dot(mean_grad[c["node_id"]], c["actual_delta_xy"]))
                             for c in design["node_changes"])
            measured = float(r["p_boundary_fit_10_50"] - baseline_p) if r["valid"] else None
            rows.append({"design_id": r["design_id"], "network_id": network_id,
                         "objective": objective, "kind": r["kind"], "polarity": r["polarity"],
                         "trial": r["trial"], "predicted_objective_change": prediction,
                         "measured_delta_p": measured, "valid": bool(r["valid"]),
                         "status": r["status"]})
    summary = {}
    for objective in ("within", "between"):
        relevant = [r for r in rows if r["objective"] == objective]
        valid = [r for r in relevant if r["valid"]]
        per_network = []
        for network_id in run.IDS:
            group = [r for r in valid if r["network_id"] == network_id]
            controls = [r for r in group if r["kind"] == "random"]
            guided = [r for r in group if r["kind"] == "top"]
            def rho(subset):
                return float(spearmanr([r["predicted_objective_change"] for r in subset],
                                       [r["measured_delta_p"] for r in subset]).statistic)
            per_network.append({"network_id": network_id, "valid": len(group), "planned": 22,
                                "spearman_all": rho(group), "spearman_controls": rho(controls),
                                "sign_all": fraction(group, lambda r: np.sign(r["predicted_objective_change"]) == np.sign(r["measured_delta_p"])),
                                "sign_controls": fraction(controls, lambda r: np.sign(r["predicted_objective_change"]) == np.sign(r["measured_delta_p"])),
                                "guided": guided})
        summary[objective] = {
            "valid": len(valid), "planned": len(relevant),
            "guided_valid": sum(r["kind"] == "top" for r in valid), "guided_planned": 80,
            "controls_valid": sum(r["kind"] == "random" for r in valid), "controls_planned": 800,
            "sign_all": fraction(valid, lambda r: np.sign(r["predicted_objective_change"]) == np.sign(r["measured_delta_p"])),
            "sign_guided": fraction([r for r in valid if r["kind"] == "top"], lambda r: np.sign(r["predicted_objective_change"]) == np.sign(r["measured_delta_p"])),
            "sign_controls": fraction([r for r in valid if r["kind"] == "random"], lambda r: np.sign(r["predicted_objective_change"]) == np.sign(r["measured_delta_p"])),
            "spearman_all": distribution([r["spearman_all"] for r in per_network]),
            "spearman_controls": distribution([r["spearman_controls"] for r in per_network]),
            "per_network": per_network,
        }
    report = {
        "scope": "Read-only frozen first-order objective gradients at original networks against final physical p changes; no design selection or physical feedback.",
        "interpretation": "Between is response-calibrated: positive predicted objective change is intended to raise physical p. Within projects observed trajectory latent motion and has no calibrated physical-p sign; its sign and rank comparisons against signed physical p are descriptive only. Local linearization omits nonlinear finite-edit effects and rest-length changes.",
        "study": "paper_jepa_lowt_engineering_v1", "source": "node_low", "ids": [80, 119],
        "model_seed": 123, "split": {"train": [[0, 19], [40, 59]], "validation": [20, 39], "calibration": [60, 79], "heldout_engineering": [80, 119]},
        "estimator": run.P["verification"]["physical_estimator"],
        "job": json.loads((STUDY / "launch_review.json").read_text())["job"],
        "host": platform.node(), "environment": __import__("sys").executable,
        "sha256": {name: sha(STUDY / name) for name in ["frozen_designs.json", "physical_results.json", "calibration.json", "calibration_paths.npz"]},
        "frozen_code_sha256": frozen["code_sha256"], "model_checkpoint_sha256": frozen["model_checkpoint_sha256"],
        "summary": summary, "rows": rows,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_network"}
                      for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
