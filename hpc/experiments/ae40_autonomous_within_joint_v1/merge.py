"""Freeze nine terminal arm designs and three originals before physics."""
from __future__ import annotations
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/ae40_autonomous_within_joint_v1"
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
    hashes_path = OUT / "source_snapshot/hashes.json"
    if ledger["source_snapshot_hashes_sha256"] != sha(hashes_path):
        raise ValueError("Source snapshot ledger mismatch")
    for relative, expected in json.loads(hashes_path.read_text()).items():
        if sha(ROOT / relative) != expected or sha(OUT / "source_snapshot" / relative) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    parent_dir = ROOT / "notebooks/results/ae40_highp_autonomous_exhaust_v1"
    for key, parent_path in (("parent_protocol_sha256", ROOT / "hpc/experiments/ae40_highp_autonomous_exhaust_v1/protocol.json"),
                             ("parent_global_freeze_sha256", parent_dir / "global_freeze.json"),
                             ("parent_frozen_designs_sha256", parent_dir / "frozen_designs.json")):
        if sha(parent_path) != protocol[key]:
            raise ValueError(f"Pinned parity parent changed: {parent_path}")
    parent = json.loads((parent_dir / "frozen_designs.json").read_text())
    manifest = json.loads(MANIFEST.read_text())
    rows = []; networks = {}
    for index in protocol["ids"]:
        path = OUT / "stage" / f"network_{index:05d}.json"
        receipt_path = OUT / "stage" / f"network_{index:05d}_receipt.json"
        stage = json.loads(path.read_text()); receipt = json.loads(receipt_path.read_text())
        if sha(parent_dir / "stage" / f"network_{index:05d}.json") != protocol["parent_stage_sha256"][str(index)]:
            raise ValueError(f"Pinned parity stage changed: {index}")
        if (stage["job_id"] != ledger["jobs"][f"stage_{index}"] or
            stage["protocol_sha256"] != protocol_hash or
            receipt["stage_sha256"] != sha(path) or receipt["job_id"] != stage["job_id"] or
            stage["input_audit"]["normalized_target_frames"] != 1 or
            len(stage["conditions"]) != 3 or
            {row["arm"] for row in stage["conditions"]} != set(protocol["arms"]) or
            receipt["total"] != 3 or
            receipt["feasible"] != sum(row["feasible"] for row in stage["conditions"])):
            raise ValueError(f"Stage receipt/matrix mismatch: {index}")
        before = next(c for c in parent["conditions"] if c["trajectory_id"] == index and c.get("endpoint") == "terminal")
        between = next(c for c in stage["conditions"] if c["arm"] == "between")
        parity = stage["between_parity"]
        if (parity["parent_stage_sha256"] != protocol["parent_stage_sha256"][str(index)] or
            parity["max_abs_delta_difference"] > 1e-10 or parity["abs_q_difference"] > 1e-10 or
            parity["attempt_difference"] != 0 or before["attempt_count"] != between["attempt_count"] or
            before["feasible"] != between["feasible"] or abs(before["q_final"]-between["q_final"]) > 1e-10):
            raise ValueError(f"Between objective parity failed: {index}")
        earlier = {int(node): tuple(vector) for node, vector in zip(before["node_ids"], before["requested_delta_xy"])}
        current = {int(node): tuple(vector) for node, vector in zip(between["node_ids"], between["requested_delta_xy"])}
        if earlier.keys() != current.keys() or any(max(abs(a-b) for a,b in zip(earlier[node],current[node])) > 1e-10 for node in earlier):
            raise ValueError(f"Between edit parity failed: {index}")
        for row in stage["conditions"]:
            if row["trajectory_id"] != index or row["arm"] not in protocol["arms"]:
                raise ValueError("Edited condition identity changed")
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
             "thermal_seed", "schedule", "directions")}
        networks[str(index)]["stage_sha256"] = sha(path)
    if len(rows) != 12 or len({row["condition_id"] for row in rows}) != 12:
        raise ValueError("Incomplete 9+3 design matrix")
    dump(OUT / "frozen_designs.json", {"study": protocol["study"],
        "protocol_sha256": protocol_hash, "networks": networks, "conditions": rows,
        "counts": {"edited": 9, "original": 3,
                   "feasible": sum(row["feasible"] for row in rows)}})
    dump(OUT / "global_freeze.json", {"status": "twelve_designs_frozen_before_lammps",
        "job_id": os.environ["PBS_JOBID"], "protocol_sha256": protocol_hash,
        "frozen_designs_sha256": sha(OUT / "frozen_designs.json"), "conditions_total": 12})


if __name__ == "__main__": main()
