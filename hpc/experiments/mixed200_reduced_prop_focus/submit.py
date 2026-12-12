"""Freeze shared cache and submit four dependent propagator arms."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime,timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT/"hpc/experiments/mixed200_reduced_prop_focus"
OUT = ROOT/"notebooks/results/mixed200_reduced_prop_focus"
CODE = OUT/"code_v1"
FILES = ("protocol.json","prepare.py","run.py","run.pbs","submit.py")


def sha(path:Path)->str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def write(path:Path,item:dict)->None:
    path.write_text(json.dumps(item,indent=2,sort_keys=True)+"\n")


def verify_snapshot(folder:Path,expected_manifest:str):
    assert sha(folder/"manifest.json")==expected_manifest
    for name,digest in json.loads((folder/"manifest.json").read_text()).items():
        assert sha(folder/name)==digest,name


def inputs(protocol):
    baseline = ROOT/protocol["frozen_ae"]
    assert sha(baseline)==protocol["frozen_ae_sha256"]
    assert json.loads((baseline.parent/"completed.json").read_text())["status"]=="completed"
    base,matched = ROOT/protocol["base_frozen_code"],ROOT/protocol["matched_frozen_code"]
    verify_snapshot(base,protocol["base_manifest_sha256"])
    verify_snapshot(matched,protocol["matched_code_manifest_sha256"])
    split_path,data_path = ROOT/protocol["split"],ROOT/protocol["data_manifest"]
    split,manifest = json.loads(split_path.read_text()),json.loads(data_path.read_text())
    assert manifest["status"]=="complete"
    assert split["sources"]==protocol["sources"]
    assert len(split["train_ids_by_count"]["20"])==20
    assert split["validation_ids"]==list(range(60,80))
    assert split["development_ids"]==list(range(80,120))
    assert split["reserved_final_ids_start"]==120
    cache_sha = {}
    for name in protocol["sources"]:
        entry = manifest["datasets"][name]
        assert sha(Path(entry["cache_path"]))==entry["cache_sha256"]
        cache_sha[name] = entry["cache_sha256"]
    return {"frozen_ae_sha256":sha(baseline),"base_manifest_sha256":sha(base/"manifest.json"),
        "matched_manifest_sha256":sha(matched/"manifest.json"),
        "split_sha256":sha(split_path),"data_manifest_sha256":sha(data_path),
        "source_cache_sha256":cache_sha}


def freeze():
    assert not CODE.exists() and not (OUT/"job_ledger.json").exists()
    protocol = json.loads((HERE/"protocol.json").read_text())
    source_receipt = inputs(protocol)
    OUT.mkdir(parents=True,exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE/name,CODE/name)
    write(CODE/"manifest.json",{name:sha(CODE/name) for name in FILES})
    record = {"status":"prepared","study":protocol["study"],"prepared_at":datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256":sha(CODE/"manifest.json"),"arms":list(protocol["arms"]),
        "jobs":{},"baseline_ae_job_id":protocol["frozen_ae_job_id"],
        "historical_propagator_job_id":protocol["historical_propagator_job_id"],
        **source_receipt,"resources":protocol["resources"]}
    write(OUT/"job_ledger.json",record)
    return record


def submit():
    path = OUT/"job_ledger.json"
    record = json.loads(path.read_text())
    assert record["status"] in ("prepared","partially_submitted")
    protocol = json.loads((CODE/"protocol.json").read_text())
    assert sha(CODE/"manifest.json")==record["code_manifest_sha256"]
    for name,digest in json.loads((CODE/"manifest.json").read_text()).items():
        assert sha(CODE/name)==digest,name
    assert all(record[key]==value for key,value in inputs(protocol).items())
    base,matched = ROOT/protocol["base_frozen_code"],ROOT/protocol["matched_frozen_code"]
    for arm in ["prepare",*record["arms"]]:
        if arm in record["jobs"]:
            continue
        env = f"LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base},LSS_ARM={arm}"
        args = ["-v",env]
        if arm!="prepare":
            dependency = "depend=afterok:"+record["jobs"]["prepare"]
            if arm==record["arms"][-1]:
                # At most three factorial arms run concurrently while the
                # previously approved LR/count/direct jobs remain active.
                dependency += ",afterany:"+record["jobs"][record["arms"][0]]
            args += ["-W",dependency]
        args.append(str(CODE/"run.pbs"))
        job = submit_qsub(args,host="zeus")
        record["jobs"][arm]=job
        record["status"]="partially_submitted"
        record["last_submission_at"]=datetime.now(timezone.utc).isoformat()
        write(path,record)
    record["status"]="submitted"
    write(path,record)
    return record


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation",choices=("freeze","submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation=="freeze" else submit(),indent=2,sort_keys=True))
