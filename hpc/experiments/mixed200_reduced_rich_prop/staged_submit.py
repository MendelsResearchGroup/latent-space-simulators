"""Freeze and submit one inference-only staged 100/source test."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT / "hpc/experiments/mixed200_reduced_rich_prop"
OUT = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/staged_test"
CODE = OUT / "code_v1"
RICH = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
LEDGER = OUT / "job_ledger.json"
FILES = ("staged_protocol.json", "staged_test.py", "staged_test.pbs", "staged_submit.py")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, item):
    path.write_text(json.dumps(item, indent=2, sort_keys=True) + "\n")


def verify_inputs(protocol):
    assert sha(RICH / "manifest.json") == protocol["frozen_rich_code_manifest_sha256"]
    rich = json.loads((RICH / "protocol.json").read_text())
    assert sha(ROOT / rich["frozen_ae"]) == protocol["frozen_ae_sha256"]
    assert sha(ROOT / rich["historical_reference_propagator"]) == protocol["historical_prop20_sha256"]
    selected = {}
    for name in protocol["frozen_models"]:
        folder = OUT.parent / name
        receipt = json.loads((folder / "selected_frozen.json").read_text())
        fit = json.loads((folder / "fit_completed.json").read_text())
        assert receipt["status"] == "frozen_before_final_test" and not receipt["test_response_used"]
        assert fit["status"] == "completed" and sha(folder / "best_response.pt") == receipt["selected_checkpoint_sha256"]
        selected[name] = receipt["selected_checkpoint_sha256"]
    return selected


def freeze():
    assert not CODE.exists() and not LEDGER.exists()
    protocol = json.loads((HERE / "staged_protocol.json").read_text())
    selected = verify_inputs(protocol)
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    ledger = {"status": "frozen", "frozen_staged_code_manifest_sha256": sha(CODE / "manifest.json"),
              "frozen_rich_code_manifest_sha256": protocol["frozen_rich_code_manifest_sha256"],
              "selected_checkpoint_sha256": selected,
              "historical_prop20_sha256": protocol["historical_prop20_sha256"],
              "frozen_ae_sha256": protocol["frozen_ae_sha256"],
              "queue": protocol["queue"], "resources": protocol["resources"],
              "original_final_job_untouched": "4813893.zeus-master"}
    dump(LEDGER, ledger)
    return ledger


def submit():
    ledger = json.loads(LEDGER.read_text())
    assert ledger["status"] == "frozen"
    assert sha(CODE / "manifest.json") == ledger["frozen_staged_code_manifest_sha256"]
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        assert sha(CODE / name) == digest
    protocol = json.loads((CODE / "staged_protocol.json").read_text())
    assert verify_inputs(protocol) == ledger["selected_checkpoint_sha256"]
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    env = (f"LSS_STAGED_CODE={CODE},LSS_FROZEN_RICH_CODE={RICH},"
           f"LSS_MATCHED_CODE={matched},LSS_BASE_CODE={base}")
    job = submit_qsub(["-v", env, str(CODE / "staged_test.pbs")], host="zeus")
    ledger["job_id"] = job
    ledger["status"] = "submitted"
    dump(LEDGER, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("freeze", "submit"))
    args = parser.parse_args()
    print(json.dumps({"freeze": freeze, "submit": submit}[args.operation](), indent=2, sort_keys=True))
