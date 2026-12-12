"""Freeze six autonomous exhaust endpoints and three originals before physics."""
from __future__ import annotations
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_highp_autonomous_exhaust_v1"
from hpc.experiments.ae40_matched_inter_dose_v1.common import sha, dump, MANIFEST
from hpc.experiments.ae40_matched_inter_direction_v1 import rank


def main():
    if (OUT / "global_freeze.json").exists():
        raise FileExistsError("Study already globally frozen")
    protocol = json.loads((CODE / "protocol.json").read_text())
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    protocol_hash = sha(CODE / "protocol.json")
    if ledger["protocol_sha256"] != protocol_hash or ledger["jobs"]["merge"] != os.environ["PBS_JOBID"]:
        raise ValueError("Merge job/protocol mismatch")
    manifest = json.loads(MANIFEST.read_text())
    rows = []; networks = {}
    for index in protocol["ids"]:
        path = OUT / "stage" / f"network_{index:05d}.json"
        receipt_path = OUT / "stage" / f"network_{index:05d}_receipt.json"
        stage = json.loads(path.read_text()); receipt = json.loads(receipt_path.read_text())
        if (stage["job_id"] != ledger["jobs"][f"stage_{index}"] or
            stage["protocol_sha256"] != protocol_hash or
            receipt["stage_sha256"] != sha(path) or receipt["job_id"] != stage["job_id"] or
            stage["input_audit"]["normalized_target_frames"] != 1 or
            len(stage["conditions"]) != 2 or
            {row["endpoint"] for row in stage["conditions"]} != set(protocol["endpoints"]) or
            receipt["total"] != 2 or
            receipt["feasible"] != sum(row["feasible"] for row in stage["conditions"])):
            raise ValueError(f"Stage receipt/matrix mismatch: {index}")
        for row in stage["conditions"]:
            if row["feasible"]:
                for field in ("network", "script"):
                    if sha(OUT / row[f"{field}_path"]) != row[f"{field}_sha256"]:
                        raise ValueError("Edited input hash changed")
            elif not row["infeasible_reason"]:
                raise ValueError("Unlabelled geometry infeasibility")
            rows.append(row)
        source = manifest["datasets"]["node_low"]["records"][index]
        if sha(Path(source["trajectory_path"])) != stage["source_trajectory_sha256"]:
            raise ValueError("Original trajectory changed")
        info = rank.read_network(index, manifest)
        directory = OUT / "frozen_inputs" / f"node_low_{index:05d}_original"
        directory.mkdir(parents=True, exist_ok=False)
        network = directory / "network.lmp"; script = directory / "in.compression"
        shutil.copyfile(info["network"], network)
        source_script = info["script"].read_text()
        if source_script.count("run 299800") != 1:
            raise ValueError("Original compression run changed")
        script.write_text(source_script.replace("run 299800", "run 10000"))
        if sha(network) != stage["source_network_sha256"]:
            raise ValueError("Original network hash changed")
        rows.append({"condition_id": f"node_low_{index:05d}_original", "trajectory_id": index,
            "arm": "original", "endpoint": "original", "feasible": True, "infeasible_reason": None,
            "network_path": str(network.relative_to(OUT)), "network_sha256": sha(network),
            "script_path": str(script.relative_to(OUT)), "script_sha256": sha(script)})
        networks[str(index)] = {key: stage[key] for key in
            ("source_network_sha256", "source_trajectory_sha256", "original_fixed_side_indices",
             "thermal_seed", "schedule", "directions", "termination", "attempt_count")}
        networks[str(index)]["stage_sha256"] = sha(path)
    if len(rows) != 9 or len({row["condition_id"] for row in rows}) != 9:
        raise ValueError("Incomplete 6+3 design matrix")
    dump(OUT / "frozen_designs.json", {"study": protocol["study"],
        "protocol_sha256": protocol_hash, "networks": networks, "conditions": rows,
        "counts": {"edited": 6, "original": 3,
                   "feasible": sum(row["feasible"] for row in rows)}})
    dump(OUT / "global_freeze.json", {"status": "nine_designs_frozen_before_lammps",
        "job_id": os.environ["PBS_JOBID"], "protocol_sha256": protocol_hash,
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json"), "conditions_total": 9})


if __name__ == "__main__": main()
