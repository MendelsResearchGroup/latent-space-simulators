"""Read-only audit of frozen paper thermal response predictions."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks/results/paper_spatial_jepa_evidence_v2"
DEST = ROOT / "docs/research/jepa_thermal_audit.json"
SEEDS = (123, 456, 786, 1024, 2048)
SOURCES = ("node_mixed", "stiffness_mixed")
ARMS = ("warm_ae", "masked_ae", "spatial_jepa")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stats(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "seed_sd": float(np.std(values, ddof=1)),
            "per_seed": dict(zip(map(str, SEEDS), map(float, values), strict=True))}


def main() -> None:
    completed = json.loads((OUT / "evaluation_completed.json").read_text())
    ledger = json.loads((OUT / "frozen_selection_ledger.json").read_text())
    files = {"ae": OUT / "heldout_ae_per_network.csv",
             "rollout": OUT / "heldout_rollout_per_network.csv",
             "ae_summary": OUT / "heldout_ae_source_horizon.csv",
             "rollout_summary": OUT / "heldout_rollout_source_horizon.csv"}
    for key, receipt_key in (("ae", "ae_per_network_sha256"),
                             ("rollout", "rollout_per_network_sha256"),
                             ("ae_summary", "ae_summary_sha256"),
                             ("rollout_summary", "rollout_summary_sha256")):
        assert sha(files[key]) == completed[receipt_key], key
    assert sha(OUT / "frozen_selection_ledger.json") == completed["ledger_sha256"]
    protocol = ROOT / "hpc/experiments/paper_spatial_jepa_evidence_v2/protocol.json"
    assert sha(protocol) == completed["protocol_sha256"]
    job_path = ROOT / "notebooks/results/remote_jobs/paper_spatial_jepa_evidence_v2_heldout_eval/receipt.json"
    job_done = job_path.with_name("completed.json")
    job = json.loads(job_path.read_text())
    assert json.loads(job_done.read_text())["exit_code"] == 0
    ae = pd.read_csv(files["ae"])
    roll = pd.read_csv(files["rollout"])
    summary = pd.read_csv(files["rollout_summary"])
    aelook = ae.set_index(["ae_checkpoint_sha256", "source", "trajectory_id", "horizon"])
    rlook = roll.set_index(["label", "source", "trajectory_id", "horizon"])
    output = {"question": "Does the stiffness response gain arise from reconstruction or autonomous propagation?",
              "analysis_host": platform.node(), "analysis_python": sys.executable,
              "evaluation_host": completed["host"], "evaluation_environment": completed["environment"],
              "estimator": "Physical position inversion; fixed original q=0.1 boundary groups; p=-OLS transverse slope/OLS axial slope on frames 0..200. Scalar p error is decomposed at the per-network level.",
              "split": {"train_ids": [0, 59], "validation_ids": [60, 99], "heldout_ids": [100, 199],
                        "horizon": 200, "temperature_K": [0.01, 2], "sources": list(SOURCES)},
              "provenance": {"evaluation_receipt_sha256": sha(OUT / "evaluation_completed.json"),
                             "frozen_selection_ledger_sha256": completed["ledger_sha256"],
                             "protocol_sha256": completed["protocol_sha256"],
                             "evaluator_sha256": completed["evaluator_sha256"],
                             "input_sha256": {key: sha(path) for key, path in files.items()},
                             "job_receipt": str(job_path.relative_to(ROOT)),
                             "job_receipt_sha256": sha(job_path), "job_completed_sha256": sha(job_done),
                             "job_pid": job["pid"], "job_started_utc": job["started_utc"],
                             "selections": ledger["selections"]},
              "latent_dimension": {"analyzed": 2,
                                   "matched_4d_three_arm_five_seed_frame200": "No frozen matched 4D spatial-JEPA/masked-AE/warm-AE evaluation artifact found in notebooks/results; this audit cannot attribute dimension effects."},
              "sources": {}}
    for source in SOURCES:
        entries = {}
        response = {}
        for arm in ARMS:
            arm_entries = []
            for seed in SEEDS:
                label = f"{arm}_s{seed}"
                checkpoint = ledger["selections"][label]["ae_checkpoint_sha256"]
                reconstruction = aelook.loc[(checkpoint, source, slice(None), 200)].sort_index()
                rollout = rlook.loc[(label, source, slice(None), 200)].sort_index()
                assert len(reconstruction) == len(rollout) == 100
                assert np.array_equal(reconstruction.index.to_numpy(), rollout.index.to_numpy())
                assert reconstruction.true_valid.all() and reconstruction.pred_valid.all()
                assert rollout.true_valid.all() and rollout.pred_valid.all()
                truth = rollout.true_p_ratio.to_numpy()
                assert np.allclose(truth, reconstruction.true_p_ratio.to_numpy(), atol=1e-12, rtol=0)
                e_ae = reconstruction.pred_p_ratio.to_numpy() - truth
                e_prop = rollout.pred_p_ratio.to_numpy() - reconstruction.pred_p_ratio.to_numpy()
                e_total = rollout.pred_p_ratio.to_numpy() - truth
                assert np.allclose(e_total, e_ae + e_prop, atol=1e-12, rtol=0)
                tss = np.sum((truth - truth.mean()) ** 2)
                ae_r2 = 1 - np.sum(e_ae ** 2) / tss
                rollout_r2 = 1 - np.sum(e_total ** 2) / tss
                recorded = summary[(summary.label == label) & (summary.source == source) & (summary.horizon == 200)].iloc[0]
                assert abs(rollout_r2 - recorded.p_ratio_r2) < 1e-9
                terms = {"ae_mse": float(np.mean(e_ae ** 2)),
                         "propagation_mse": float(np.mean(e_prop ** 2)),
                         "cross_2mean": float(2 * np.mean(e_ae * e_prop)),
                         "total_mse": float(np.mean(e_total ** 2)),
                         "ae_bias": float(np.mean(e_ae)),
                         "ae_scatter_variance": float(np.var(e_ae)),
                         "propagation_bias": float(np.mean(e_prop)),
                         "propagation_scatter_variance": float(np.var(e_prop)),
                         "total_bias": float(np.mean(e_total)),
                         "total_scatter_variance": float(np.var(e_total))}
                assert abs(terms["total_mse"] - sum(terms[k] for k in ("ae_mse", "propagation_mse", "cross_2mean"))) < 1e-12
                assert abs(terms["total_mse"] - terms["total_bias"] ** 2 - terms["total_scatter_variance"]) < 1e-12
                arm_entries.append({"seed": seed, "valid": 100, "total": 100,
                                    "ae_r2": float(ae_r2), "rollout_r2": float(rollout_r2), **terms})
            entries[arm] = arm_entries
            response[arm] = {metric: stats([item[metric] for item in arm_entries])
                             for metric in ("ae_r2", "rollout_r2", "ae_mse", "propagation_mse",
                                            "cross_2mean", "total_mse", "ae_bias", "ae_scatter_variance",
                                            "propagation_bias", "propagation_scatter_variance",
                                            "total_bias", "total_scatter_variance")}
            response[arm]["valid_per_seed"] = "100/100"
        contrasts = {}
        for control in ("warm_ae", "masked_ae"):
            contrasts[f"spatial_jepa_minus_{control}"] = {
                metric: stats([entries["spatial_jepa"][i][metric] - entries[control][i][metric]
                               for i in range(len(SEEDS))])
                for metric in ("ae_r2", "rollout_r2", "ae_mse", "propagation_mse", "cross_2mean", "total_mse")}
        output["sources"][source] = {"arms": response, "contrasts": contrasts}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({s: {a: {m: round(v[m]["mean"], 5) for m in ("ae_r2", "rollout_r2", "ae_mse", "propagation_mse", "cross_2mean")}
                            for a, v in x["arms"].items()} for s, x in output["sources"].items()}, indent=2))


if __name__ == "__main__":
    main()
