"""Freeze and submit one evaluation-only extra-network analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

HERE=ROOT/"hpc/experiments/mixed200_reduced_heldout_expansion"
OUT=ROOT/"notebooks/results/mixed200_reduced_heldout_expansion"
CODE=OUT/"code_v1"
FILES=("protocol.json","run.py","run.pbs","submit.py")


def sha(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def write(path:Path,item:dict):
    path.write_text(json.dumps(item,indent=2,sort_keys=True)+"\n")


def verify_snapshot(path:Path,expected:str):
    assert sha(path/"manifest.json")==expected
    for name,digest in json.loads((path/"manifest.json").read_text()).items():
        assert sha(path/name)==digest,name


def inputs(protocol):
    baseline=ROOT/protocol["frozen_ae"]
    assert sha(baseline)==protocol["frozen_ae_sha256"]
    verify_snapshot(ROOT/protocol["matched_frozen_code"],protocol["matched_code_manifest_sha256"])
    verify_snapshot(ROOT/protocol["base_frozen_code"],protocol["base_code_manifest_sha256"])
    split_path,manifest_path=ROOT/protocol["split"],ROOT/protocol["data_manifest"]
    split,manifest=json.loads(split_path.read_text()),json.loads(manifest_path.read_text())
    assert split["sources"]==protocol["sources"]
    extra=sorted(set(range(60))-set(split["train_ids_by_count"]["20"]))
    assert extra==protocol["additional_ids"] and len(extra)==40
    assert split["validation_ids"]==list(range(60,80))
    assert split["development_ids"]==list(range(80,120))
    assert split["reserved_final_ids_start"]==120
    cache={}
    for name in protocol["sources"]:
        entry=manifest["datasets"][name]
        assert sha(Path(entry["cache_path"]))==entry["cache_sha256"]
        cache[name]=entry["cache_sha256"]
    original=ROOT/protocol["original_prefix"]
    assert original.is_file()
    return {"frozen_ae_sha256":sha(baseline),"split_sha256":sha(split_path),
        "data_manifest_sha256":sha(manifest_path),"source_cache_sha256":cache,
        "original_prefix_sha256":sha(original),
        "matched_manifest_sha256":sha(ROOT/protocol["matched_frozen_code"]/"manifest.json"),
        "base_manifest_sha256":sha(ROOT/protocol["base_frozen_code"]/"manifest.json")}


def freeze():
    assert not CODE.exists() and not (OUT/"job_ledger.json").exists()
    protocol=json.loads((HERE/"protocol.json").read_text())
    source=inputs(protocol)
    OUT.mkdir(parents=True,exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE/name,CODE/name)
    write(CODE/"manifest.json",{name:sha(CODE/name) for name in FILES})
    receipt={"status":"prepared","study":protocol["study"],
        "prepared_at":datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256":sha(CODE/"manifest.json"),
        "frozen_ae_job_id":protocol["frozen_ae_job_id"],"job_id":None,
        "additional_ids":protocol["additional_ids"],**source,
        "resources":protocol["resources"]}
    write(OUT/"job_ledger.json",receipt)
    return receipt


def submit():
    path=OUT/"job_ledger.json"
    receipt=json.loads(path.read_text())
    assert receipt["status"]=="prepared" and receipt["job_id"] is None
    protocol=json.loads((CODE/"protocol.json").read_text())
    assert sha(CODE/"manifest.json")==receipt["code_manifest_sha256"]
    for name,digest in json.loads((CODE/"manifest.json").read_text()).items():
        assert sha(CODE/name)==digest,name
    assert all(receipt[key]==value for key,value in inputs(protocol).items())
    base,matched=ROOT/protocol["base_frozen_code"],ROOT/protocol["matched_frozen_code"]
    env=f"LSS_CODE_ROOT={CODE},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}"
    receipt["job_id"]=submit_qsub(["-v",env,str(CODE/"run.pbs")],host="zeus")
    receipt["status"]="submitted"
    receipt["submitted_at"]=datetime.now(timezone.utc).isoformat()
    write(path,receipt)
    return receipt


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("operation",choices=("freeze","submit"))
    args=parser.parse_args()
    print(json.dumps(freeze() if args.operation=="freeze" else submit(),indent=2,sort_keys=True))
