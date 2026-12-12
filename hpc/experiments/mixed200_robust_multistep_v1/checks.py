"""Focused, train-only numeric checks for the fixed robust objective."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_robust_multistep_v1"
AUDIT = ROOT / "notebooks/results/mixed200_training_loss_audit_v1"
P = json.loads((HERE / "protocol.json").read_text())
os.environ["LSS_PROJECT_ROOT"] = str(ROOT)
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1"
MATCHED = ROOT / "notebooks/results/mixed200_reduced_matched_rollout/code_v1"
BASE = ROOT / "notebooks/results/mixed200_ae_denoise/code_v1"
for dependency in (ROOT / "src", BASE / "src", BASE, MATCHED, OLD, HERE,
                   Path("/rg/mendels_prj/alexander.z/MetaForge/src")):
    sys.path.insert(0, str(dependency))
import train_robust as TRAIN


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    for path, key in ((AUDIT / "per_window.csv", "audit_per_window_sha256"),
                      (AUDIT / "completed.json", "audit_completed_sha256"),
                      (AUDIT / "code_v1/manifest.json", "audit_code_manifest_sha256")):
        if sha(path) != P[key]:
            raise ValueError(f"Frozen train-only audit input changed: {path}")
    receipt = json.loads((AUDIT / "completed.json").read_text())
    if receipt["status"] != "completed" or not receipt["training_only"] or \
            receipt["validation_or_test_loaded"] or receipt["rows_per_seed"] != 1200:
        raise ValueError("Train-only audit receipt changed")
    with (AUDIT / "per_window.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2400 or {(int(row["seed"]), row["source"]) for row in rows} != \
            {(seed, source) for seed in P["seeds"] for source in P["sources"]}:
        raise ValueError("Audit rows are not the declared two-seed train sample")
    raw = np.asarray([float(row["raw192_mse"]) for row in rows], dtype=np.float64)
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("Nonfinite/negative raw audit loss")
    delta = float(np.quantile(np.sqrt(raw), .75, method="linear"))
    if delta != P["delta"] or delta != TRAIN.DELTA:
        raise ValueError("Shared delta differs from frozen 75th percentile")
    values = torch.tensor([0.0, 1e-12, 1e-6, delta**2, 1e4, 1e12],
                          dtype=torch.float64, requires_grad=True)
    transformed = TRAIN.radial_pseudo_huber(values)
    gradient = torch.autograd.grad(transformed.sum(), values)[0]
    expected = (1 + values.detach() / delta**2).rsqrt()
    if not bool(torch.isfinite(transformed).all() and torch.isfinite(gradient).all()) or \
            not torch.allclose(gradient, expected, rtol=1e-12, atol=1e-12) or \
            float(transformed[0].detach()) != 0 or float(gradient[0].detach()) != 1 or \
            abs(float((transformed[2] / values[2]).detach()) - 1) > 1e-8:
        raise ValueError("Robust loss/analytic derivative check failed")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[(int(row["seed"]), row["source"])][int(row["trajectory_id"])].append(float(row["raw192_mse"]))
    concentration = {}
    for seed in P["seeds"]:
        concentration[str(seed)] = {}
        for source in P["sources"]:
            networks = grouped[(seed, source)]
            if len(networks) != 60 or any(len(x) != 10 for x in networks.values()):
                raise ValueError("Train-only network/start sample changed")
            totals = {}
            for network_id, losses in networks.items():
                tensor = torch.tensor(losses, dtype=torch.float64)
                totals[network_id] = {"raw": float(tensor.sum()),
                                      "rho": float(TRAIN.radial_pseudo_huber(tensor).sum())}
            ranked_raw = sorted(totals, key=lambda i: (-totals[i]["raw"], i))
            ranked_rho = sorted(totals, key=lambda i: (-totals[i]["rho"], i))
            total_raw = sum(totals[i]["raw"] for i in totals)
            total_rho = sum(totals[i]["rho"] for i in totals)
            concentration[str(seed)][source] = {
                "top1_network_id_raw": ranked_raw[0],
                "top1_raw_fraction": totals[ranked_raw[0]]["raw"] / total_raw,
                "top1_network_id_rho": ranked_rho[0],
                "top1_rho_fraction": totals[ranked_rho[0]]["rho"] / total_rho,
                "top5_raw_fraction": sum(totals[i]["raw"] for i in ranked_raw[:5]) / total_raw,
                "top5_rho_fraction": sum(totals[i]["rho"] for i in ranked_rho[:5]) / total_rho,
                "top10_raw_fraction": sum(totals[i]["raw"] for i in ranked_raw[:10]) / total_raw,
                "top10_rho_fraction": sum(totals[i]["rho"] for i in ranked_rho[:10]) / total_rho,
            }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks_receipt.json").write_text(json.dumps({
        "status": "passed_numeric_train_only_no_model_or_response_evaluation",
        "question": P["question"], "delta": delta,
        "delta_method": P["delta_definition"], "numeric_raw_values": values.detach().tolist(),
        "numeric_rho_values": transformed.detach().tolist(),
        "numeric_autograd_derivative": gradient.detach().tolist(),
        "numeric_analytic_derivative": expected.tolist(),
        "sampled_objective_concentration_not_gradient_norm": concentration,
        "audit_per_window_sha256": P["audit_per_window_sha256"],
        "audit_completed_sha256": P["audit_completed_sha256"],
        "audit_code_manifest_sha256": P["audit_code_manifest_sha256"],
        "protocol_sha256": sha(HERE / "protocol.json"),
        "checks_script_sha256": sha(HERE / "checks.py"),
        "train_script_sha256": sha(HERE / "train_robust.py"),
        "training_or_optimizer_step": False, "validation_or_test_read": False,
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
