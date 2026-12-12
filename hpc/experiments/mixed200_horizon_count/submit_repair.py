"""Freeze and submit one post-fit endpoint repair after the existing array."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub

HERE = ROOT / "hpc/experiments/mixed200_horizon_count"
STUDY = ROOT / "notebooks/results/mixed200_horizon_count"
OUT = STUDY / "diagnostics_v1/endpoint_repair"
CODE = OUT / "code_v1"
ARRAY = "4797415[].zeus-master"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    ledger = json.loads((STUDY / "job_ledger.json").read_text())
    assert ledger["array_job_id"] == ARRAY
    assert ledger["status"] == "submitted"
    assert not CODE.exists() and not (OUT / "submission.json").exists()
    CODE.mkdir(parents=True)
    for name in ("evaluate.py", "repair_endpoint.py", "repair_endpoint.pbs", "test_repair_endpoint.py", "submit_repair.py"):
        shutil.copy2(HERE / name, CODE / name)
    manifest = {path.name: sha(path) for path in sorted(CODE.iterdir()) if path.is_file()}
    (CODE / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    result = {
        "status": "prepared", "array_job_id": ARRAY,
        "frozen_repair_code_manifest_sha256": sha(CODE / "manifest.json"),
        "original_code_manifest_sha256": ledger["code_manifest_sha256"],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (OUT / "submission.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    job = submit_qsub(["-W", f"depend=afterany:{ARRAY}", "-v", f"LSS_REPAIR_CODE={CODE}",
                       str(CODE / "repair_endpoint.pbs")], host="zeus")
    result.update(status="submitted", repair_job_id=job, submitted_at=datetime.now(timezone.utc).isoformat())
    (OUT / "submission.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
