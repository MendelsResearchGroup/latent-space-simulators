"""Account for every declared cell and aggregate only actual seed replications."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
OUT = ROOT / "notebooks/results/mixed200_horizon_count"


def task_tag(count: int, horizon: int, latent_dim: int, seed: int) -> str:
    return f"n{count}_h{horizon}_d{latent_dim}_s{seed}"


def collect() -> None:
    code = Path(os.environ["LSS_CODE_ROOT"])
    cells = json.loads((code / "cells.json").read_text())
    statuses, summaries = [], []
    for cell in cells:
        tag = task_tag(cell["count"], cell["horizon"], cell["latent_dim"], cell["seed"])
        folder = OUT / tag
        completed = folder / "completed.json"
        status = "completed" if completed.exists() and json.loads(completed.read_text())["status"] == "completed" else "incomplete"
        statuses.append({"tag": tag, **cell, "status": status,
                         "fit_completed": (folder / "fit_completed.json").exists(),
                         "evaluation_completed": completed.exists()})
        if status == "completed":
            frame = pd.read_csv(folder / "development/source_horizon_summary.csv")
            frame.insert(0, "tag", tag)
            frame = frame.rename(columns={"horizon": "eval_horizon"})
            frame["count"] = cell["count"]
            frame["train_horizon"] = cell["horizon"]
            frame["latent_dim"] = cell["latent_dim"]
            frame["seed"] = cell["seed"]
            summaries.append(frame)
    pd.DataFrame(statuses).to_csv(OUT / "task_status.csv", index=False)
    if summaries:
        matrix = pd.concat(summaries, ignore_index=True)
        matrix.to_csv(OUT / "source_horizon_matrix.csv", index=False)
        aggregate = []
        for (count, horizon, latent_dim, source, mode, eval_horizon), group in matrix.groupby(
            ["count", "train_horizon", "latent_dim", "source", "mode", "eval_horizon"], sort=True
        ):
            if len(group) < 2:
                continue
            aggregate.append({
                "count": count, "train_horizon": horizon, "latent_dim": latent_dim,
                "source": source, "mode": mode, "eval_horizon": eval_horizon,
                "completed_seeds": len(group), "declared_seeds": 3,
                "finite_r2_seeds": int(group.p_ratio_r2.notna().sum()),
                "seed_ids": ",".join(map(str, sorted(group.seed))),
                "p_ratio_r2_mean": float(group.p_ratio_r2.mean()),
                "p_ratio_r2_sd": float(group.p_ratio_r2.std(ddof=1)),
                "valid_total": int(group.valid.sum()), "declared_total": int(group.total.sum()),
            })
        pd.DataFrame(aggregate).to_csv(OUT / "replicated_seed_summary.csv", index=False)
    (OUT / "collection.json").write_text(json.dumps({
        "status": "complete" if all(row["status"] == "completed" for row in statuses) else "partial",
        "job_id": os.environ.get("PBS_JOBID"), "completed": sum(row["status"] == "completed" for row in statuses),
        "declared": len(statuses),
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    collect()
