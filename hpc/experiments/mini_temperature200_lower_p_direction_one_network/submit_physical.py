#!/usr/bin/env python3
"""Freeze both original-prefix LAMMPS inputs and submit once from zeus."""
from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mini_temperature200_lower_p_direction_one_network/physical_v1"
LMP = ROOT.parent / "DL-course-project/.runtime/lammps/bin/lmp"
BINARY = ROOT.parent / "DL-course-project/.runtime/lammps-2023/lammps/lmp"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1048576),b""):h.update(block)
    return h.hexdigest()


def main():
    ledger_path=OUT/"job_ledger.json"
    if ledger_path.exists():
        ledger=json.loads(ledger_path.read_text())
        if ledger["job_id"] is not None or ledger["status"]!="prepared":
            raise FileExistsError("Physical job already submitted or finished")
    else:
        if not (OUT/"frozen_designs.json").exists():
            subprocess.run([sys.executable,str(CODE/"prepare_physical.py")],check=True)
        frozen=json.loads((OUT/"frozen_designs.json").read_text())
        if frozen["protocol_sha256"]!=sha(OUT/"protocol.json") or frozen["status"]!="frozen_before_lammps":
            raise ValueError("Physical inputs/protocol are not frozen")
        source=json.loads((ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json").read_text())["datasets"]["stiffness_low"]["records"][81]
        paths={"protocol":OUT/"protocol.json","frozen_designs":OUT/"frozen_designs.json",
            "source_manifest":OUT/"source_manifest.json","runner_snapshot":OUT/"code_snapshot/run_physical.py",
            "prepare":CODE/"prepare_physical.py","pbs":CODE/"physical.pbs",
            "lammps_wrapper":LMP,"lammps_binary":BINARY,
            "cached_source_trajectory":Path(source["trajectory_path"]),
            "cached_data_manifest":ROOT/"notebooks/results/mini_temperature200_frames500/data_manifest.json"}
        for d in frozen["designs"]:
            paths[d["design_id"]+"_network"]=OUT/d["network_path"]
            paths[d["design_id"]+"_script"]=OUT/d["script_path"]
        ledger={"status":"prepared","job_id":None,
            "resources":{"queue":"mendels_q","place":"free:shared","cpus":2,"memory_gb":4,"walltime":"00:30:00"},
            "sha256":{key:sha(path) for key,path in paths.items()},"submission_attempts":[]}
        ledger_path.write_text(json.dumps(ledger,indent=2,sort_keys=True)+"\n")
    if sha(LMP)!=ledger["sha256"]["lammps_wrapper"] or sha(BINARY)!=ledger["sha256"]["lammps_binary"]:
        raise ValueError("Frozen LAMMPS runtime changed")
    host="local" if socket.gethostname().split(".")[0]=="zeus" else "zeus"
    try:
        job=submit_qsub([str(CODE/"physical.pbs")],host=host)
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append({"host":host,"status":"failed","exit_code":error.returncode,
                                               "stderr":error.stderr})
        ledger_path.write_text(json.dumps(ledger,indent=2,sort_keys=True)+"\n")
        raise
    ledger["submission_attempts"].append({"host":host,"status":"accepted","job_id":job})
    ledger.update(status="submitted",job_id=job)
    ledger_path.write_text(json.dumps(ledger,indent=2,sort_keys=True)+"\n")
    print(job)


if __name__=="__main__":
    main()
