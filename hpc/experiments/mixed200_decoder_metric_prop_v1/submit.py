"""Verify, freeze, and submit the two matched fine-tune arms once approved."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/mixed200_decoder_metric_prop_v1"
OUT = ROOT / "notebooks/results/mixed200_decoder_metric_prop_v1"
CODE = OUT / "code_v1"
LEDGER = OUT / "job_ledger.json"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
KIN = ROOT / "notebooks/results/mixed200_kinematic_prop_v1/code_v2"
FILES = ("fit.py", "fit.pbs", "protocol.json", "submit.py", "collect.py")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub  # noqa: E402


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def verify_inputs(protocol: dict):
    if protocol["arms"] != ["latent_metric", "decoder_metric"] or protocol["seed"] != 123:
        raise ValueError("unexpected paired design")
    for path, key in (
        (OLD / "cache/receipt.json", "prepared_cache_receipt_sha256"),
        (OLD / "code_v1/manifest.json", "old_code_manifest_sha256"),
        (KIN / "manifest.json", "kinematic_code_manifest_sha256"),
        (OLD / "history_mean_s123/best_response.pt", "old_selected_checkpoint_sha256"),
        (OLD / "history_mean_s123/selected_frozen.json", "old_selected_frozen_sha256"),
        (OLD / "history_mean_s123/validation_history.json", "old_validation_history_sha256"),
        (OLD / "history_mean_s123/validation/epoch_004/per_network.csv",
         "old_selected_validation_per_network_sha256"),
        (OLD / "history_mean_s123/validation/epoch_004/source_horizon_summary.csv",
         "old_selected_validation_summary_sha256"),
        (ROOT / "notebooks/results/mixed200_reduced_ae_expansion/expanded60_terminal/ae_terminal.pt",
         "frozen_ae_sha256"),
    ):
        if sha(path) != protocol[key]:
            raise ValueError(f"frozen input hash changed: {path}")
    for directory in (KIN, OLD / "code_v1"):
        for name, digest in json.loads((directory / "manifest.json").read_text()).items():
            if sha(directory / name) != digest:
                raise ValueError(f"frozen source file changed: {directory / name}")
    receipt = json.loads((OLD / "cache/receipt.json").read_text())
    if receipt["validation_gt_h200_valid_per_source"] != {
        source: 40 for source in protocol["sources"]
    }:
        raise ValueError("validation truth validity changed")
    for name in ("training", "validation", "statistics"):
        if sha(OLD / "cache" / f"{name}.pt") != receipt["files_sha256"][name]:
            raise ValueError(f"prepared {name} cache changed")
    sys.path[:0] = [str(KIN), str(OLD / "code_v1")]
    from kinematic_propagator import KinematicPropagator
    from history_graph_propagator import RollingHistoryGraphPropagator

    checkpoint = torch.load(OLD / "history_mean_s123/best_response.pt",
                            map_location="cpu", weights_only=False)
    if checkpoint["epoch"] != 4:
        raise ValueError("old selection epoch changed")
    old = RollingHistoryGraphPropagator(attention=False)
    new = KinematicPropagator("delta_long64")
    if set(old.state_dict()) != set(new.state_dict()):
        raise ValueError("old and new state keys differ")
    old.load_state_dict(checkpoint["model_state_dict"], strict=True)
    new.load_state_dict(checkpoint["model_state_dict"], strict=True)
    for key in old.state_dict():
        if not torch.equal(old.state_dict()[key], new.state_dict()[key]):
            raise ValueError(f"warm-start tensor changed: {key}")
    # Fail before job creation if protocol/provenance cannot serialize natively.
    json.dumps({"seed": protocol["seed"], "starts": protocol["training_starts"],
                "offsets": protocol["supervised_offsets"]})
    return {"status": "preflight_passed", "state_keys": len(old.state_dict()),
            "checkpoint_sha256": sha(OLD / "history_mean_s123/best_response.pt"),
            "training_cache_sha256": receipt["files_sha256"]["training"]}


def freeze():
    if CODE.exists() or LEDGER.exists():
        raise FileExistsError("study already frozen")
    protocol = json.loads((HERE / "protocol.json").read_text())
    checked = verify_inputs(protocol)
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    dump(CODE / "manifest.json", {name: sha(CODE / name) for name in FILES})
    ledger = {"status": "frozen_before_submission",
              "frozen_at": datetime.now(timezone.utc).isoformat(),
              "code_manifest_sha256": sha(CODE / "manifest.json"),
              "frozen_input_preflight": checked,
              "resources": protocol["resources"], "jobs": {},
              "final_test_job": False}
    OUT.mkdir(parents=True, exist_ok=True)
    dump(LEDGER, ledger)
    return ledger


def submit():
    ledger = json.loads(LEDGER.read_text())
    if ledger["status"] not in ("frozen_before_submission", "partly_submitted"):
        raise ValueError("bad submission state")
    if sha(CODE / "manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("frozen manifest changed")
    for name, digest in json.loads((CODE / "manifest.json").read_text()).items():
        if sha(CODE / name) != digest:
            raise ValueError(f"frozen code changed: {name}")
    protocol = json.loads((CODE / "protocol.json").read_text())
    verify_inputs(protocol)
    matched = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
    base = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
    for arm in protocol["arms"]:
        if arm in ledger["jobs"]:
            continue
        env = (f"LSS_CODE_ROOT={CODE},LSS_KIN_CODE={KIN},"
               f"LSS_OLD_CODE={OLD / 'code_v1'},LSS_MATCHED_CODE={matched},"
               f"LSS_BASE_CODE={base},LSS_ARM={arm}")
        job = submit_qsub(["-v", env, str(CODE / "fit.pbs")], host="zeus")
        ledger["jobs"][arm] = job
        ledger["status"] = "partly_submitted"
        dump(LEDGER, ledger)
    ledger["status"] = "both_submitted"
    dump(LEDGER, ledger)
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "freeze", "submit"))
    action = parser.parse_args().action
    print(json.dumps({"preflight": lambda: verify_inputs(json.loads((HERE / "protocol.json").read_text())),
                      "freeze": freeze, "submit": submit}[action](), indent=2))
