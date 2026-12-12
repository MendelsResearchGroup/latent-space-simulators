#!/usr/bin/env python3
"""Freeze and submit the count-40 propagator and dependent first-50 evaluator."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from hpc.submission import submit_qsub

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/mini_temperature200_bend_scaling"
STUDY = ROOT / "notebooks/results/mini_temperature200_bend_scaling"
CODE = STUDY / "count40_propagator_code_v1"
BASE = ROOT / "notebooks/results/mini_temperature200_frames500/code_v6"
AE = STUDY / "count40_seed123"
FILES = ("prop40_run.py", "prop40_evaluate.py", "prop40_fit.pbs",
         "prop40_evaluate.pbs", "prop40_submit.py")


def sha(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    assert not CODE.exists()
    assert not (STUDY / "count40_propagator_seed123").exists()
    assert json.loads((AE / "completed.json").read_text())["ae_sha256"] == sha(AE / "ae.pt")
    assert (BASE / "manifest.json").is_file()
    CODE.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    manifest = {
        "files": {name: sha(CODE / name) for name in FILES},
        "base_code_manifest_sha256": sha(BASE / "manifest.json"),
        "base_train_sha256": sha(BASE / "train.py"),
        "base_evaluate_sha256": sha(BASE / "evaluate.py"),
        "ae_sha256": sha(AE / "ae.pt"),
        "ae_recipe_sha256": sha(AE / "recipe.json"),
        "data_manifest_sha256": sha(ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"),
    }
    (CODE / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (STUDY / "count40_propagator_logs").mkdir(exist_ok=False)
    training = submit_qsub([str(CODE / "prop40_fit.pbs")], host="zeus")
    evaluation = submit_qsub(["-W", f"depend=afterok:{training}", str(CODE / "prop40_evaluate.pbs")], host="zeus")
    ledger = {"status": "submitted", "training_job_id": training, "evaluation_job_id": evaluation,
              "evaluation_dependency": f"afterok:{training}",
              "submitted_at": datetime.now(timezone.utc).isoformat(),
              "snapshot": str(CODE.relative_to(ROOT)), "manifest_sha256": sha(CODE / "manifest.json"),
              "resources": {"queue": "mendels_q", "placement": "place=free:shared",
                            "ncpus": 8, "mem": "16gb"},
              "eval_ids": list(range(80, 120)), "eval_frames": list(range(1, 51)),
              "final_test_used": False}
    (STUDY / "count40_propagator_jobs.json").write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    print(json.dumps(ledger, indent=2))


if __name__ == "__main__":
    main()
