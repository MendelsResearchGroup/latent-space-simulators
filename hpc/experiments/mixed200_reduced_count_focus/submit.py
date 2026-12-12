"""Freeze and submit three count/specialization arms without refitting joint20."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT/"hpc/experiments/mixed200_reduced_count_focus"
OUT = ROOT/"notebooks/results/mixed200_reduced_count_focus"
CODE = OUT/"code_v1"
FILES = ("protocol.json","run.py","run.pbs","submit.py")


def sha(path:Path)->str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def write(path:Path,item:dict)->None:
    path.write_text(json.dumps(item,indent=2,sort_keys=True)+"\n")


def check_sources(protocol):
    split_path,data_path = ROOT/protocol["split"],ROOT/protocol["data_manifest"]
    split,manifest = json.loads(split_path.read_text()),json.loads(data_path.read_text())
    assert manifest["status"] == "complete"
    assert split["validation_ids"] == list(range(60,80))
    assert split["development_ids"] == list(range(80,120))
    assert split["reserved_final_ids_start"] == 120
    assert protocol["arms"]["joint5"]["train_ids"] == split["train_ids_by_count"]["10"][:5]
    assert protocol["arms"]["joint10"]["train_ids"] == split["train_ids_by_count"]["10"]
    assert protocol["arms"]["stiffness20"]["train_ids"] == split["train_ids_by_count"]["20"]
    caches = {}
    for arm in protocol["arms"].values():
        for name in arm["sources"]:
            entry = manifest["datasets"][name]
            assert sha(Path(entry["cache_path"])) == entry["cache_sha256"]
            caches[name] = entry["cache_sha256"]
            if "train_temperature_K_per_source" in arm:
                assert [entry["records"][i]["temperature_K"] for i in arm["train_ids"]] == arm["train_temperature_K_per_source"]
    assert set(caches) == set(split["sources"])
    return {"split_sha256":sha(split_path),"data_manifest_sha256":sha(data_path),
            "cache_sha256":caches}


def check_snapshot(folder:Path,expected_manifest_sha:str)->None:
    manifest_path = folder/"manifest.json"
    assert sha(manifest_path) == expected_manifest_sha
    for name,digest in json.loads(manifest_path.read_text()).items():
        assert sha(folder/name) == digest,name


def freeze():
    assert not CODE.exists() and not (OUT/"job_ledger.json").exists()
    protocol = json.loads((HERE/"protocol.json").read_text())
    base,matched = ROOT/protocol["base_frozen_code"],ROOT/protocol["matched_frozen_code"]
    assert sha(base/"run.py") == protocol["base_run_sha256"]
    check_snapshot(base,protocol["base_manifest_sha256"])
    check_snapshot(matched,protocol["matched_code_manifest_sha256"])
    baseline = ROOT/protocol["baseline_reused"]/"ae.pt"
    assert sha(baseline) == protocol["baseline_ae_sha256"]
    assert json.loads(baseline.parent.joinpath("completed.json").read_text())["status"] == "completed"
    source_hashes = check_sources(protocol)
    OUT.mkdir(parents=True,exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE/name,CODE/name)
    write(CODE/"manifest.json",{name:sha(CODE/name) for name in FILES})
    record = {"status":"prepared","study":protocol["study"],"arms":list(protocol["arms"]),
        "jobs":{},"prepared_at":datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256":sha(CODE/"manifest.json"),
        "base_run_sha256":sha(base/"run.py"),"base_manifest_sha256":sha(base/"manifest.json"),
        "matched_manifest_sha256":sha(matched/"manifest.json"),
        "baseline_checkpoint_sha256":sha(baseline),"baseline_job_id":protocol["baseline_ae_job_id"],
        **source_hashes,"resources":protocol["resources"]}
    write(OUT/"job_ledger.json",record)
    return record


def submit():
    path = OUT/"job_ledger.json"
    record = json.loads(path.read_text())
    assert record["status"] in ("prepared","partially_submitted")
    protocol = json.loads((CODE/"protocol.json").read_text())
    assert sha(CODE/"manifest.json") == record["code_manifest_sha256"]
    for name,digest in json.loads((CODE/"manifest.json").read_text()).items():
        assert sha(CODE/name) == digest,name
    base,matched = ROOT/protocol["base_frozen_code"],ROOT/protocol["matched_frozen_code"]
    assert sha(base/"run.py") == record["base_run_sha256"]
    check_snapshot(base,record["base_manifest_sha256"])
    check_snapshot(matched,record["matched_manifest_sha256"])
    assert sha(ROOT/protocol["baseline_reused"]/"ae.pt") == record["baseline_checkpoint_sha256"]
    sources = check_sources(protocol)
    assert all(sources[key] == record[key] for key in sources)
    for arm in record["arms"]:
        if arm in record["jobs"]:
            continue
        env = f"LSS_CODE_ROOT={CODE},LSS_BASE_CODE={base},LSS_MATCHED_CODE={matched},LSS_ARM={arm}"
        job = submit_qsub(["-v",env,str(CODE/"run.pbs")],host="zeus")
        record["jobs"][arm] = job
        record["status"] = "partially_submitted"
        record["last_submission_at"] = datetime.now(timezone.utc).isoformat()
        write(path,record)
    record["status"] = "submitted"
    write(path,record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation",choices=("freeze","submit"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.operation=="freeze" else submit(),indent=2,sort_keys=True))
