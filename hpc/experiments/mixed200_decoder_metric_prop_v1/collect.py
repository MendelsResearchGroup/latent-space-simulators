"""Collect only validation-selected outcomes for the paired fine-tune."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OUT = ROOT / "notebooks/results/mixed200_decoder_metric_prop_v1"
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect():
    ledger = json.loads((OUT / "job_ledger.json").read_text())
    protocol = json.loads((OUT / "code_v1/protocol.json").read_text())
    if ledger["status"] != "both_submitted" or set(ledger["jobs"]) != set(protocol["arms"]):
        raise ValueError("both jobs have not been submitted")
    if sha(OUT / "code_v1/manifest.json") != ledger["code_manifest_sha256"]:
        raise ValueError("frozen code changed")
    entries = []
    ae_summary = OLD / "validation_ae_source_horizon_summary.csv"
    ae_receipt = json.loads((OLD / "cache/receipt.json").read_text())
    ae_summary_hash = sha(ae_summary)
    if ae_summary_hash != ae_receipt["validation_ae_summary_sha256"]:
        raise ValueError("frozen AE validation summary changed")
    ae = pd.read_csv(ae_summary)
    ae_h200 = ae[ae.horizon.eq(200)]
    if set(ae_h200.source) != set(protocol["sources"]) or not (
        (ae_h200.valid == 40) & (ae_h200.total == 40) & (ae_h200.true_valid == 40)
    ).all():
        raise ValueError("frozen AE h200 validity changed")
    ae["arm"] = "frozen_ae_reconstruction"
    ae["seed"] = 123
    ae["selected_epoch"] = pd.NA
    entries.append(ae)
    baseline_summary = OLD / "history_mean_s123/validation/epoch_004/source_horizon_summary.csv"
    if sha(baseline_summary) != protocol["old_selected_validation_summary_sha256"]:
        raise ValueError("frozen baseline summary changed")
    baseline = pd.read_csv(baseline_summary)
    baseline["arm"] = "frozen_baseline_delta_k16"
    baseline["seed"] = 123
    baseline["selected_epoch"] = 4
    entries.append(baseline)
    fit_receipts = {}
    initial_states = set()
    epoch_orders = {}
    for arm in protocol["arms"]:
        folder = OUT / f"{arm}_s123"
        fit_path = folder / "fit_completed.json"
        fit = json.loads(fit_path.read_text())
        if fit["status"] != "completed" or fit["job_id"] != ledger["jobs"][arm]:
            raise ValueError(f"fit not completed: {arm}")
        if fit["test_response_used"]:
            raise ValueError("test boundary violated")
        initial_states.add(fit["initial_state_sha256"])
        history = pd.read_csv(folder / "training_history.csv")
        epoch_orders[arm] = {
            int(row.epoch): row.epoch_training_order_sha256
            for row in history.itertuples(index=False) if int(row.epoch) > 0}
        if sha(folder / "best_response.pt") != fit["best_response_sha256"]:
            raise ValueError(f"selected checkpoint changed: {arm}")
        if sha(folder / "validation_history.json") != fit["validation_history_sha256"]:
            raise ValueError(f"selection history changed: {arm}")
        frozen = json.loads((folder / "selected_frozen.json").read_text())
        if frozen["status"] != "frozen_before_any_held_out_evaluation" or frozen["test_response_used"]:
            raise ValueError(f"selected checkpoint not frozen: {arm}")
        if frozen["selected_checkpoint_sha256"] != fit["best_response_sha256"] or \
                frozen["fit_completed_sha256"] != sha(fit_path) or \
                frozen["validation_history_sha256"] != fit["validation_history_sha256"]:
            raise ValueError(f"frozen selection ledger differs: {arm}")
        epoch = int(fit["selected_epoch"])
        summary_path = folder / "validation" / f"epoch_{epoch:03d}" / "source_horizon_summary.csv"
        checks = json.loads((folder / "validation_history.json").read_text())
        selected_checks = [check for check in checks if int(check["epoch"]) == epoch]
        if len(selected_checks) != 1 or sha(summary_path) != selected_checks[0]["summary_sha256"]:
            raise ValueError(f"selected summary differs from selection history: {arm}")
        summary = pd.read_csv(summary_path)
        h200 = summary[summary.horizon.eq(200)]
        if set(h200.source) != set(protocol["sources"]) or not (
            (h200.valid == 40) & (h200.total == 40) & (h200.true_valid == 40)
        ).all():
            raise ValueError(f"selected full-validity gate failed: {arm}")
        summary["arm"] = arm
        summary["seed"] = 123
        summary["selected_epoch"] = epoch
        entries.append(summary)
        fit_receipts[arm] = {"fit_completed_sha256": sha(fit_path),
                             "selected_frozen_sha256": sha(folder / "selected_frozen.json"),
                             "selected_checkpoint_sha256": fit["best_response_sha256"],
                             "selected_summary_sha256": sha(summary_path),
                             "job_id": fit["job_id"], "selected_epoch": epoch,
                             "optimizer_steps": fit["optimizer_steps"],
                             "budget_limited": fit["budget_limited"]}
    if len(initial_states) != 1:
        raise ValueError("paired arms did not share exact initialization")
    common_epochs = set.intersection(*(set(order) for order in epoch_orders.values()))
    if not common_epochs or any(len({order[epoch] for order in epoch_orders.values()}) != 1
                                for epoch in common_epochs):
        raise ValueError("paired arms did not share training order on overlapping epochs")
    combined = pd.concat(entries, ignore_index=True).sort_values(
        ["arm", "source", "horizon"])
    combined.to_csv(OUT / "validation_selected_summary.csv", index=False)
    receipt = {"status": "completed_validation_only", "seed": 123,
               "arms": fit_receipts,
               "matched_initial_state_sha256": next(iter(initial_states)),
               "matched_training_order_epochs": len(common_epochs),
               "frozen_baseline_summary_sha256": protocol["old_selected_validation_summary_sha256"],
               "frozen_ae_summary_sha256": ae_summary_hash,
               "combined_summary_sha256": sha(OUT / "validation_selected_summary.csv"),
               "code_manifest_sha256": ledger["code_manifest_sha256"],
               "test_response_used": False,
               "claim_boundary": protocol["claim_boundary"]}
    (OUT / "aggregate_completed.json").write_text(json.dumps(receipt, indent=2,
                                                               sort_keys=True) + "\n")
    return receipt


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2))
