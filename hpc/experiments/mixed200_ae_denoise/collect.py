"""Account for every frozen AE-only cell without selecting a winner."""
import json
import os
from pathlib import Path

import pandas as pd


root = Path(os.environ["LSS_PROJECT_ROOT"])
out = root / "notebooks/results/mixed200_ae_denoise"
code = Path(os.environ["LSS_CODE_ROOT"])
cells = json.loads((code / "protocol.json").read_text())["cells"]
statuses, summaries = [], []
for cell in cells:
    tag = f"h{cell['train_horizon']}_d{cell['latent_dim']}_{cell['target']}_s123"
    folder = out / tag
    completion = folder / "completed.json"
    done = completion.exists() and json.loads(completion.read_text()).get("status") == "completed"
    statuses.append({"tag": tag, **cell, "status": "completed" if done else "incomplete",
                     "fit_completed": (folder / "fit_completed.json").exists()})
    if done:
        summary = pd.read_csv(folder / "development/source_horizon_summary.csv")
        summary.insert(0, "tag", tag)
        summary["train_horizon"] = cell["train_horizon"]
        summary["latent_dim"] = cell["latent_dim"]
        summary["target"] = cell["target"]
        summary["seed"] = 123
        summary = summary.rename(columns={"horizon": "eval_horizon"})
        summaries.append(summary)
pd.DataFrame(statuses).to_csv(out / "task_status.csv", index=False)
if summaries:
    pd.concat(summaries, ignore_index=True).to_csv(out / "source_horizon_matrix.csv", index=False)
(out / "collection.json").write_text(json.dumps({
    "status": "complete" if all(row["status"] == "completed" for row in statuses) else "partial",
    "job_id": os.environ.get("PBS_JOBID"), "completed": sum(row["status"] == "completed" for row in statuses),
    "declared": len(statuses)
}, indent=2, sort_keys=True) + "\n")
