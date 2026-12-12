"""Freeze reviewed graph-context code and submit one prep plus four gated fits."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0,str(ROOT))
from hpc.submission import submit_qsub

HERE=ROOT/"hpc/experiments/mixed200_graph_context_v1"
OUT=ROOT/"notebooks/results/mixed200_graph_context_v1"
CODE=OUT/"code_v1"
LEDGER=OUT/"job_ledger.json"
OLD=ROOT/"notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
MULTI=ROOT/"notebooks/results/mixed200_multistep_training_v1/code_v1"
FILES=("protocol.json","reference_graph_context.py","model.py","prepare_graphs.py",
       "fit.py","checks.py","collect.py","prepare.pbs","fit.pbs","submit.py")


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")


def verify_inputs(protocol):
    if sha(OLD/"manifest.json") != protocol["old_code_manifest_sha256"] or \
            sha(MULTI/"manifest.json") != protocol["matched_multistep_code_manifest_sha256"] or \
            sha(OLD.parent/"cache/receipt.json") != protocol["prepared_cache_receipt_sha256"] or \
            sha(OLD.parent/"raw_data_manifest.json") != protocol["raw_data_manifest_sha256"]:
        raise ValueError("Frozen source/cache/manifest changed")
    old_protocol=json.loads((OLD/"protocol.json").read_text())
    if sha(ROOT/old_protocol["frozen_ae"]) != protocol["frozen_ae_sha256"]:
        raise ValueError("Frozen AE changed")
    receipt=json.loads((OLD.parent/"cache/receipt.json").read_text())
    for name,digest in receipt["files_sha256"].items():
        if sha(OLD.parent/"cache"/f"{name}.pt") != digest:
            raise ValueError(f"Prepared {name} cache changed")
    if receipt["validation_gt_h200_valid_per_source"] != {s:40 for s in protocol["sources"]}:
        raise ValueError("Validation GT count changed")
    for seed,metadata in protocol["warm_checkpoints"].items():
        path=ROOT/metadata["path"]
        selected=json.loads((path.parent/"selected_frozen.json").read_text())
        if sha(path) != metadata["sha256"] or \
                selected["selected_checkpoint_sha256"] != metadata["sha256"] or \
                selected["selected_epoch"] != metadata["selected_epoch"]:
            raise ValueError(f"Warm checkpoint changed: {seed}")


def freeze():
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("Study already frozen")
    protocol=json.loads((HERE/"protocol.json").read_text())
    verify_inputs(protocol)
    checks=json.loads((OUT/"checks_receipt.json").read_text())
    if checks["status"] != "passed_no_training_or_physical_evaluation" or \
            checks["test_response_used"] or checks["training_or_optimizer_step"]:
        raise ValueError("Focused checks did not pass")
    for name,key in (("protocol.json","protocol_sha256"),("checks.py","checks_sha256"),
                     ("model.py","model_sha256"),
                     ("prepare_graphs.py","prepare_sha256"),("fit.py","fit_sha256")):
        if sha(HERE/name) != checks[key]:
            raise ValueError(f"Focused check source changed: {name}")
    shared=ROOT/"src/lss/dynamics/reference_graph_context.py"
    if sha(shared) != checks["graph_block_sha256"] or \
            sha(shared) != sha(HERE/"reference_graph_context.py"):
        raise ValueError("Reusable/frozen graph block changed or differs")
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE/name,CODE/name)
    dump(CODE/"manifest.json",{name:sha(CODE/name) for name in FILES})
    dump(LEDGER,{"status":"frozen_before_submission",
        "frozen_at_utc":datetime.now(timezone.utc).isoformat(),
        "code_manifest_sha256":sha(CODE/"manifest.json"),
        "checks_receipt_sha256":sha(OUT/"checks_receipt.json"),
        "shared_graph_block_sha256":sha(shared),
        "old_code_manifest_sha256":protocol["old_code_manifest_sha256"],
        "matched_multistep_code_manifest_sha256":protocol["matched_multistep_code_manifest_sha256"],
        "frozen_ae_sha256":protocol["frozen_ae_sha256"],
        "resources":protocol["resources"],"dependencies":protocol["dependencies"],
        "jobs":{},"final_test_job":False})
    print("FROZEN",sha(CODE/"manifest.json"))


def submit():
    ledger=json.loads(LEDGER.read_text())
    if ledger["status"] not in ("frozen_before_submission","partly_submitted") or \
            sha(CODE/"manifest.json") != ledger["code_manifest_sha256"] or \
            sha(OUT/"checks_receipt.json") != ledger["checks_receipt_sha256"]:
        raise ValueError("Frozen code/check receipt mismatch")
    for name,digest in json.loads((CODE/"manifest.json").read_text()).items():
        if sha(CODE/name) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    protocol=json.loads((CODE/"protocol.json").read_text())
    if protocol["dependencies"] != ledger["dependencies"]:
        raise ValueError("Dependency protocol changed")
    verify_inputs(protocol)
    matched=ROOT/"notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base=ROOT/"notebooks/results/mixed200_ae_denoise/code_v1"
    env_base=f"LSS_CODE_ROOT={CODE},LSS_OLD_CODE={OLD},LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}"
    if "prep" not in ledger["jobs"]:
        dependency=protocol["dependencies"]["prep_afterany"]
        job=submit_qsub(["-W",f"depend=afterany:{dependency}","-v",env_base,
                         str(CODE/"prepare.pbs")],host="zeus")
        ledger["jobs"]["prep"]={"job_id":job,"dependency":f"afterany:{dependency}"}
        ledger["status"]="partly_submitted"
        dump(LEDGER,ledger)
        print("prep",job,flush=True)
    prep=ledger["jobs"]["prep"]["job_id"]
    for arm,seed in (("neighbor_mp",123),("neighbor_mp",456),
                     ("local_control",123),("local_control",456)):
        key=f"{arm}_s{seed}"
        if key in ledger["jobs"]:
            continue
        conditions=[f"afterok:{prep}"]
        if key == "neighbor_mp_s456":
            conditions.append("afterany:4819247")
        if arm == "local_control":
            upstream=ledger["jobs"][f"neighbor_mp_s{seed}"]["job_id"]
            conditions.append(f"afterany:{upstream}")
        dependence=",".join(conditions)
        job=submit_qsub(["-W",f"depend={dependence}","-v",
            env_base+f",LSS_ARM={arm},LSS_SEED={seed}",str(CODE/"fit.pbs")],host="zeus")
        ledger["jobs"][key]={"job_id":job,"dependency":dependence,
                              "arm":arm,"seed":seed}
        ledger["status"]="partly_submitted"
        dump(LEDGER,ledger)
        print(key,job,flush=True)
    ledger["status"]="all_five_submitted"
    ledger["submitted_at_utc"]=datetime.now(timezone.utc).isoformat()
    dump(LEDGER,ledger)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("freeze","submit"))
    args=parser.parse_args()
    {"freeze":freeze,"submit":submit}[args.action]()
