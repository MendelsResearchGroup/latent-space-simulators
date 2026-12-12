#!/usr/bin/env python3
"""Evaluation-only recovery for frozen motion-origin code_v1 edge-mode omission."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path

import torch


ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
OUT = ROOT / "notebooks/results/one_traj_motion_origin_200_v1"
FROZEN = OUT / "source_snapshot/code_v1"
RUN_PATH = FROZEN / "run.py"
PROTOCOL_PATH = FROZEN / "protocol.json"
RUN_SHA = "01a9f0eb97c93f98d0cc50a0005a4becf46645d3e2f7fedc04febde4eee23f6a"
PROTOCOL_SHA = "154b0171dbeaa8f58131e3a18d30e42f2c60b37e4ef7b21d7da125709c1d98e8"
OLD_EVAL_JOB = "4831654"
OLD_COLLECT_JOB = "4831655"
PROVENANCE = OUT / "evaluation_recovery_provenance.json"


def frozen_run():
    spec = importlib.util.spec_from_file_location("frozen_motion_origin_code_v1", RUN_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import frozen code_v1 runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.sha(RUN_PATH) != RUN_SHA or module.sha(PROTOCOL_PATH) != PROTOCOL_SHA:
        raise RuntimeError("Frozen runner/protocol hash changed")
    if Path(module.__file__).resolve() != RUN_PATH.resolve():
        raise RuntimeError("Imported runner is not the frozen snapshot")
    original = module.make_model

    def compact_model(normalizers):
        model = original(normalizers)
        model.edge_mode = "compact_stored"
        return model

    module.make_model = compact_model
    return module


def check(run) -> None:
    """One frozen train network, frames 0/1, no development response labels."""
    manifest = run.manifest_checked()
    prepared, prep_receipt = run.prepared_checked()
    sim = run.load_split(manifest, [0], "train", ("node_low",))[0]
    folder = OUT / "fits/full_s123"
    receipt = json.loads((folder / "completed.json").read_text())
    checkpoint = folder / "checkpoint.pt"
    if receipt["status"] != "completed" or run.sha(checkpoint) != receipt["checkpoint_sha256"]:
        raise RuntimeError("Focused checkpoint failed completion/hash check")
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if bundle["initial_state_sha256"] != prep_receipt["initial_state_sha256"]["123"]:
        raise RuntimeError("Focused checkpoint initial state changed")
    model = run.make_model(prepared["normalizers"])
    model.load_state_dict(bundle["ae_state_dict"], strict=True)
    model.eval()
    norm = prepared["normalizers"]
    evaluator, evaluator_sources = run.load_evaluator()
    reference, _ = evaluator.pref(sim[0])
    parity = []
    with torch.no_grad():
        for frame in (0, 1):
            data = run.packed([sim], [(0, frame)])
            direct, z_direct = model(
                (data["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"],
                data["ref_pos"],
                (data["edge_attr"] - norm["edge_mean"]) / norm["edge_std"],
                (data["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"],
                data["edge_index"], data["batch"],
            )
            z_helper = run.encode_frame_latent(model, sim, frame, pos_dim=2,
                node_feature_mode="normalized_delta", normalizers=norm, device="cpu")
            z_error = float((z_helper.reshape(-1) - z_direct.reshape(-1)).abs().max())
            graph = run.decode_latent_to_graph(model, sim, z_helper, frame, pos_dim=2,
                ae_target_mode="normalized_delta", normalizers=norm, device="cpu")
            model_ref = sim[0].x[:, :2].float()
            scale = (model_ref.max(dim=0).values - model_ref.min(dim=0).values).clamp_min(1e-6)
            direct_position = model_ref + (direct * norm["target_std"] + norm["target_mean"]) * scale
            decode_error = float((graph.x[:, :2] - direct_position).abs().max())
            physical = evaluator.physical(graph, sim[0])
            if not torch.isfinite(physical.x).all() or not math.isfinite(z_error + decode_error):
                raise RuntimeError("Nonfinite focused helper/physical result")
            if z_error > 2e-6 or decode_error > 2e-6:
                raise RuntimeError(f"Compact helper parity failed frame{frame}: z={z_error}, decode={decode_error}")
            parity.append({"frame": frame, "max_abs_z_error": z_error,
                           "max_abs_decoded_position_error": decode_error,
                           "physical_inversion_finite": True})
    print(json.dumps({"status": "passed", "frozen_runner_sha256": RUN_SHA,
        "frozen_protocol_sha256": PROTOCOL_SHA,
        "focused_checkpoint_sha256": receipt["checkpoint_sha256"],
        "correction": "set model.edge_mode='compact_stored' after original make_model",
        "train_node_low_id0_parity": parity, "frozen_evaluator_sources": evaluator_sources},
        indent=2), flush=True)


def archive_failed_attempt(run) -> dict:
    old_eval = OUT / "evaluation"
    archived_eval = OUT / f"evaluation_failed_{OLD_EVAL_JOB}"
    old_collection = OUT / "collection.json"
    archived_collection = OUT / f"collection_incomplete_{OLD_COLLECT_JOB}.json"
    if not old_eval.is_dir() or any(old_eval.iterdir()):
        raise RuntimeError("Expected the old evaluation directory to exist and be empty")
    if archived_eval.exists() or archived_collection.exists() or PROVENANCE.exists():
        raise RuntimeError("Recovery archive/provenance already exists; refusing overwrite")
    if not old_collection.is_file():
        raise RuntimeError("Expected old incomplete collection receipt")
    old = json.loads(old_collection.read_text())
    if old.get("status") != "incomplete" or old.get("job_id") != f"{OLD_COLLECT_JOB}.zeus-master":
        raise RuntimeError("Unexpected old collection identity/status")
    record = {"old_evaluation_job_id": f"{OLD_EVAL_JOB}.zeus-master",
              "old_collection_job_id": old["job_id"],
              "old_collection_sha256": run.sha(old_collection),
              "archived_evaluation_directory": str(archived_eval),
              "archived_collection_path": str(archived_collection)}
    old_eval.rename(archived_eval)
    old_collection.rename(archived_collection)
    return record


def evaluate(run) -> None:
    # All nine original fit receipts and hashes are checked before touching failure records.
    fits = run.all_fit_receipts()
    archive = archive_failed_attempt(run)
    record = {"status": "started", "recovery_script_sha256": run.sha(Path(__file__)),
              "frozen_runner_sha256": RUN_SHA, "frozen_protocol_sha256": PROTOCOL_SHA,
              "correction": "Only set model.edge_mode='compact_stored' after original make_model; frozen evaluation otherwise unchanged",
              "no_training_or_checkpoint_changes": True,
              "fit_checkpoint_sha256": {f"{arm}_s{seed}": receipt["checkpoint_sha256"]
                                        for (arm, seed), receipt in fits.items()},
              "recovery_job_id": os.environ.get("PBS_JOBID"), **archive}
    run.save_json(PROVENANCE, record)
    run.evaluate()
    record["status"] = "evaluation_completed"
    record["evaluation_completed_sha256"] = run.sha(OUT / "evaluation/completed.json")
    run.save_json(PROVENANCE, record)


def collect(run) -> None:
    record = json.loads(PROVENANCE.read_text())
    if record["status"] != "evaluation_completed":
        raise RuntimeError("Recovered evaluation has not completed")
    run.collect()
    current = json.loads((OUT / "collection.json").read_text())
    if current["status"] != "completed":
        raise RuntimeError("Recovered collection did not complete")
    record["status"] = "completed"
    record["collection_sha256"] = run.sha(OUT / "collection.json")
    run.save_json(PROVENANCE, record)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "evaluate", "collect"))
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    run = frozen_run()
    if args.command == "check":
        check(run)
    elif args.command == "evaluate":
        evaluate(run)
    else:
        collect(run)


if __name__ == "__main__":
    main()
