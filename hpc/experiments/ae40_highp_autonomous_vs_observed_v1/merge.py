"""Freeze all six edited designs and three original controls before physics."""
from __future__ import annotations
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_highp_autonomous_vs_observed_v1"
from hpc.experiments.ae40_matched_inter_dose_v1.common import sha, dump, MANIFEST
from hpc.experiments.ae40_matched_inter_direction_v1 import rank


def main():
    if (OUT / "global_freeze.json").exists():
        raise FileExistsError("Study already globally frozen")
    protocol = json.loads((CODE / "protocol.json").read_text())
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    protocol_hash = sha(CODE / "protocol.json")
    if ledger["protocol_sha256"] != protocol_hash or ledger["jobs"]["merge"] != os.environ["PBS_JOBID"]:
        raise ValueError("Merge provenance mismatch")
    rows = []; networks = {}
    manifest = json.loads(MANIFEST.read_text())
    for index in protocol["ids"]:
        stages = {}
        for arm in protocol["arms"]:
            path = OUT / "stage" / f"network_{index:05d}_{arm}.json"
            receipt_path = OUT / "stage" / f"network_{index:05d}_{arm}_receipt.json"
            stage = json.loads(path.read_text()); receipt = json.loads(receipt_path.read_text())
            if (stage["job_id"] != ledger["jobs"][f"stage_{index}_{arm}"] or
                receipt["stage_sha256"] != sha(path) or receipt["job_id"] != stage["job_id"] or
                stage["protocol_sha256"] != protocol_hash or len(stage["trace"]) != 10 or
                len(stage["conditions"]) != 1 or
                (stage["conditions"][0]["accepted_steps"] > 0 and stage["fd_check"] is None)):
                raise ValueError(f"Incomplete stage: {index}/{arm}")
            if arm == "rollout" and stage["input_audit"]["normalized_target_frames"] != 1:
                raise ValueError("Autonomous arm read future frames")
            row = stage["conditions"][0]
            if row["feasible"]:
                for field in ("network", "script"):
                    if sha(OUT / row[f"{field}_path"]) != row[f"{field}_sha256"]:
                        raise ValueError("Edited file hash changed")
            rows.append(row); stages[arm] = stage
        first, second = (stages[arm] for arm in protocol["arms"])
        keys = ("source_network_sha256", "source_trajectory_sha256", "thermal_seed",
                "original_fixed_side_indices", "schedule", "directions")
        if any(first[key] != second[key] for key in keys):
            raise ValueError(f"Arm source/calibration mismatch: {index}")
        source = manifest["datasets"]["node_low"]["records"][index]
        if sha(Path(source["trajectory_path"])) != first["source_trajectory_sha256"]:
            raise ValueError("Original trajectory changed")
        original = OUT / "frozen_inputs" / f"node_low_{index:05d}_original"
        original.mkdir(parents=True, exist_ok=False)
        network = original / "network.lmp"; script = original / "in.compression"
        original_info = rank.read_network(index, manifest)
        shutil.copyfile(original_info["network"], network)
        source_script = original_info["script"].read_text()
        if source_script.count("run 299800") != 1:
            raise ValueError("Original compression script changed")
        script.write_text(source_script.replace("run 299800", "run 10000"))
        if sha(network) != first["source_network_sha256"]:
            raise ValueError("Original network hash changed")
        rows.append({"condition_id": f"node_low_{index:05d}_original", "trajectory_id": index,
            "arm": "original", "feasible": True, "infeasible_reason": None,
            "network_path": str(network.relative_to(OUT)), "network_sha256": sha(network),
            "script_path": str(script.relative_to(OUT)), "script_sha256": sha(script)})
        networks[str(index)] = {key: first[key] for key in keys}
        networks[str(index)]["stages"] = {arm: sha(OUT / "stage" / f"network_{index:05d}_{arm}.json")
                                               for arm in protocol["arms"]}
    if len(rows) != 9 or len({row["condition_id"] for row in rows}) != 9:
        raise ValueError("Incomplete frozen condition matrix")
    dump(OUT / "frozen_designs.json", {"study": protocol["study"],
        "protocol_sha256": protocol_hash, "networks": networks, "conditions": rows,
        "counts": {"edited": 6, "original": 3, "feasible": sum(row["feasible"] for row in rows)}})
    dump(OUT / "global_freeze.json", {"status": "nine_designs_frozen_before_lammps",
        "job_id": os.environ["PBS_JOBID"], "protocol_sha256": protocol_hash,
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json"), "conditions_total": 9})


if __name__ == "__main__": main()
