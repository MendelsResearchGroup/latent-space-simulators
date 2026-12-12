#!/usr/bin/env python3
"""Freeze the precision pair and declared stronger case, then submit once."""
from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

CODE=Path(__file__).resolve().parent
PHYSICAL=ROOT/"notebooks/results/mini_temperature200_lower_p_direction_one_network/physical_v1"
PREC=PHYSICAL/"precision_replay"
STRONG=PHYSICAL/"stronger_step_v1"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def main():
    ledger_path=PREC/"job_ledger.json"
    if ledger_path.exists():
        ledger=json.loads(ledger_path.read_text())
        if ledger["status"]!="prepared" or ledger["job_id"] is not None:
            raise FileExistsError("Precision follow-up already submitted")
    else:
        if not (PREC/"frozen_inputs.json").exists():
            subprocess.run([sys.executable,str(CODE/"prepare_precision_followup.py")],check=True)
        paths={"precision_protocol":PREC/"protocol.json","precision_inputs":PREC/"frozen_inputs.json",
            "strong_protocol":STRONG/"protocol.json","strong_inputs":STRONG/"frozen_inputs.json",
            "code_manifest":PREC/"code_manifest.json","pbs":CODE/"precision_followup.pbs",
            "lammps_wrapper":ROOT.parent/"DL-course-project/.runtime/lammps/bin/lmp",
            "lammps_binary":ROOT.parent/"DL-course-project/.runtime/lammps-2023/lammps/lmp",
            "base_source_manifest":PHYSICAL/"source_manifest.json",
            "base_frozen_evaluator":PHYSICAL/"code_snapshot/run_physical.py"}
        for root,label in ((PREC,"precision"),(STRONG,"strong")):
            frozen=json.loads((root/"frozen_inputs.json").read_text())
            if frozen["status"]!="frozen_before_lammps" or frozen["protocol_sha256"]!=sha(root/"protocol.json"):
                raise ValueError("Follow-up design/protocol not frozen")
            for d in frozen["designs"]:
                paths[label+"_"+d["design_id"]+"_network"]=root/d["network_path"]
                paths[label+"_"+d["design_id"]+"_script"]=root/d["script_path"]
        ledger={"status":"prepared","job_id":None,"resources":{"queue":"mendels_q","place":"free:shared",
          "cpus":2,"memory_gb":4,"walltime":"00:30:00"},
          "sha256":{k:sha(p) for k,p in paths.items()},"submission_attempts":[]}
        ledger_path.write_text(json.dumps(ledger,indent=2,sort_keys=True)+"\n")
    host="local" if socket.gethostname().split(".")[0]=="zeus" else "zeus"
    try:
        job=submit_qsub([str(CODE/"precision_followup.pbs")],host=host)
    except subprocess.CalledProcessError as error:
        ledger["submission_attempts"].append({"host":host,"status":"failed","exit_code":error.returncode,
                                               "stderr":error.stderr})
        ledger_path.write_text(json.dumps(ledger,indent=2,sort_keys=True)+"\n")
        raise
    ledger["submission_attempts"].append({"host":host,"status":"accepted","job_id":job})
    ledger.update(status="submitted",job_id=job)
    ledger_path.write_text(json.dumps(ledger,indent=2,sort_keys=True)+"\n")
    print(job)


if __name__=="__main__":main()
