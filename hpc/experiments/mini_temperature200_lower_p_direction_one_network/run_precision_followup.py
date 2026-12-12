#!/usr/bin/env python3
"""Run exactly the three separately frozen graphs; preserve all LAMMPS outcomes."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT=Path(os.environ["LSS_PROJECT_ROOT"])
PHYSICAL=ROOT/"notebooks/results/mini_temperature200_lower_p_direction_one_network/physical_v1"
PREC=PHYSICAL/"precision_replay"
STRONG=PHYSICAL/"stronger_step_v1"
LMP=ROOT.parent/"DL-course-project/.runtime/lammps/bin/lmp"
BINARY=ROOT.parent/"DL-course-project/.runtime/lammps-2023/lammps/lmp"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")


def main():
    ledger=json.loads((PREC/"job_ledger.json").read_text())
    if sha(LMP)!=ledger["sha256"]["lammps_wrapper"] or sha(BINARY)!=ledger["sha256"]["lammps_binary"]:
        raise ValueError("Frozen LAMMPS executable changed")
    matrices=[]
    for root,expected in ((PREC,["original","top4_delta_w_001"]),(STRONG,["top4_delta_w_005"])):
        protocol=root/"protocol.json";manifest=root/"frozen_inputs.json"
        frozen=json.loads(manifest.read_text())
        if frozen["status"]!="frozen_before_lammps" or frozen["protocol_sha256"]!=sha(protocol):
            raise ValueError("Follow-up physical design not frozen")
        if [d["design_id"] for d in frozen["designs"]]!=expected:
            raise ValueError("Follow-up physical design list changed")
        for d in frozen["designs"]:
            if sha(root/d["network_path"])!=d["network_sha256"] or sha(root/d["script_path"])!=d["script_sha256"]:
                raise ValueError("Follow-up physical input hash mismatch")
            matrices.append((root,d))
    if (PREC/"runs").exists() or (STRONG/"runs").exists():
        raise FileExistsError("Follow-up physical runs already exist")
    dump(PREC/"run_batch.json",{"job_id":os.environ.get("PBS_JOBID"),"started_at_unix":time.time(),
      "planned_designs":[d["design_id"] for _,d in matrices],
      "precision_manifest_sha256":sha(PREC/"frozen_inputs.json"),
      "strong_manifest_sha256":sha(STRONG/"frozen_inputs.json"),
      "runner_sha256":sha(Path(__file__))})
    for root,d in matrices:
        name=d["design_id"]
        run=root/"runs"/name
        run.mkdir(parents=True)
        result={"design_id":name,"job_id":os.environ.get("PBS_JOBID"),"status":"failed",
                "error":None,"started_at_unix":time.time()}
        try:
            for basename,key in (("network.lmp","network_sha256"),("in.compression","script_sha256")):
                src=root/d["network_path" if basename=="network.lmp" else "script_path"]
                dst=run/basename
                dst.write_bytes(src.read_bytes())
                if sha(dst)!=d[key]:raise ValueError("Copied frozen input hash mismatch")
            with (run/"stdout.log").open("w") as stdout,(run/"stderr.log").open("w") as stderr:
                completed=subprocess.run([str(LMP),"-screen","none","-in","in.compression"],
                    cwd=run,stdout=stdout,stderr=stderr,check=False,timeout=900)
            result["lammps_returncode"]=completed.returncode
            if completed.returncode:
                raise RuntimeError(f"LAMMPS exit {completed.returncode}")
            result.update(status="completed",trajectory_sha256=sha(run/"trajectory.lammpstrj"),
                          compression_sha256=sha(run/"compression.dat"),log_sha256=sha(run/"log.lammps"))
        except Exception as error:
            result["error"]=f"{type(error).__name__}: {error}"
            log=run/"log.lammps"
            result["log_tail"]=log.read_text(errors="replace")[-2400:] if log.exists() else ""
        result["finished_at_unix"]=time.time()
        dump(run/"result.json",result)
        print(name,result["status"],flush=True)
    dump(PREC/"run_complete.json",{"job_id":os.environ.get("PBS_JOBID"),"finished_at_unix":time.time(),
       "designs_total":3,"design_ids":[d["design_id"] for _,d in matrices]})


if __name__=="__main__":main()
