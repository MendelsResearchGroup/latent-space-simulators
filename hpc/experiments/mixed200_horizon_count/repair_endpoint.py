"""Recover endpoint summaries from saved post-fit rows without touching run artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from evaluate import summarize


ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
STUDY = ROOT / "notebooks/results/mixed200_horizon_count"
OUT = STUDY / "diagnostics_v1/endpoint_repair"
CELLS = STUDY / "code_v1/cells.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tag(cell: dict) -> str:
    return f"n{cell['count']}_h{cell['horizon']}_d{cell['latent_dim']}_s{cell['seed']}"


def repair() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cells = json.loads(CELLS.read_text())
    status, matrix = [], []
    for cell in cells:
        name = tag(cell)
        run = STUDY / name
        completed = run / "completed.json"
        row = {"tag": name, **cell, "status": "pending"}
        if completed.exists() and json.loads(completed.read_text())["status"] == "completed":
            frame_path = run / "development/per_network_frame.csv"
            prefix_path = run / "development/per_network_prefix.csv"
            frames, prefix = pd.read_csv(frame_path), pd.read_csv(prefix_path)
            summary = summarize(prefix, frames)
            assert len(summary) == 2 * 3 * 7
            assert (summary.endpoint_total == 40).all()
            assert (summary.total == 40).all()
            assert set(summary.source) == {"node_mixed", "stiffness_mixed"}
            assert set(summary["mode"]) == {"ae_reconstruction", "teacher_forced_one_step", "autonomous_delta_mlp"}
            corrected = summary.rename(columns={"horizon": "eval_horizon"})
            corrected.insert(0, "tag", name)
            corrected["count"] = cell["count"]
            corrected["train_horizon"] = cell["horizon"]
            corrected["latent_dim"] = cell["latent_dim"]
            corrected["seed"] = cell["seed"]
            corrected.to_csv(OUT / f"{name}_source_horizon.csv", index=False)
            matrix.append(corrected)
            row.update(status="repaired", frame_sha256=sha(frame_path), prefix_sha256=sha(prefix_path),
                       completed_sha256=sha(completed))
        status.append(row)
    pd.DataFrame(status).to_csv(OUT / "status.csv", index=False)
    if matrix:
        combined = pd.concat(matrix, ignore_index=True)
        combined.to_csv(OUT / "source_horizon_matrix.csv", index=False)
        aggregate = []
        for keys, group in combined.groupby(
            ["count", "train_horizon", "latent_dim", "source", "mode", "eval_horizon"], sort=True
        ):
            if len(group) < 2:
                continue
            aggregate.append(dict(zip(
                ("count", "train_horizon", "latent_dim", "source", "mode", "eval_horizon"), keys
            )) | {
                "completed_seeds": len(group), "finite_r2_seeds": int(group.p_ratio_r2.notna().sum()),
                "seed_ids": ",".join(map(str, sorted(group.seed))),
                "p_ratio_r2_mean": float(group.p_ratio_r2.mean()),
                "p_ratio_r2_sd": float(group.p_ratio_r2.std(ddof=1)),
                "valid_total": int(group.valid.sum()), "declared_total": int(group.total.sum()),
            })
        pd.DataFrame(aggregate).to_csv(OUT / "replicated_seed_summary.csv", index=False)
    receipt = {
        "status": "complete" if all(row["status"] == "repaired" for row in status) else "partial",
        "repaired": sum(row["status"] == "repaired" for row in status), "declared": len(status),
        "job_id": os.environ.get("PBS_JOBID"), "repair_script_sha256": sha(Path(__file__)),
        "cells_sha256": sha(CELLS), "output": str(OUT),
        "frozen_run_files_mutated": False,
        "defect": "Frozen evaluator filtered frames.mode (DataFrame method), yielding endpoint_total=0; corrected filter uses frames['mode'].",
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(repair(), indent=2, sort_keys=True))
