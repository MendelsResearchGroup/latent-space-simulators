#!/usr/bin/env python3
"""Freeze the bounded 200MD tiny-edge study, then submit its declared seeds."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hpc.submission import submit_qsub


HERE = ROOT / "hpc/experiments/tiny_edge_mlp_200"
OUT = ROOT / "notebooks/results/tiny_edge_mlp_200"
CODE = OUT / "code_v1"
LEGACY = ROOT / "notebooks/results/tiny_edge_mlp/code_v1"
DATA = ROOT / "notebooks/results/mini_temperature200_frames500"
SEEDS = (123, 456, 786)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if CODE.exists():
        if (OUT / "job_ledger.json").exists():
            raise FileExistsError(f"Submission ledger already exists: {OUT / 'job_ledger.json'}")
        # A scheduler transport failure can occur before qsub accepts any job.
        # Reuse only this just-created, hash-checked snapshot; never overwrite it.
        required = {"run.py", "pipeline.pbs", "legacy_run.py", "tiny_edge_ae.py", "evaluate.py", "data_manifest.json", "manifest.json"}
        if {path.name for path in CODE.iterdir() if path.is_file()} != required:
            raise RuntimeError(f"Incomplete frozen snapshot: {CODE}")
    else:
        CODE.mkdir(parents=True)
        copies = {
            HERE / "run.py": CODE / "run.py",
            HERE / "pipeline.pbs": CODE / "pipeline.pbs",
            LEGACY / "run.py": CODE / "legacy_run.py",
            LEGACY / "tiny_edge_ae.py": CODE / "tiny_edge_ae.py",
            LEGACY / "evaluate.py": CODE / "evaluate.py",
        }
        for source, destination in copies.items():
            shutil.copy2(source, destination)
        # The legacy runner names its validated input keys ``trainval_*``.  This
        # compact manifest is a schema adapter over the immutable 200MD cache,
        # whose canonical names are ``cache_*``; no data are copied or rewritten.
        raw_manifest = json.loads((DATA / "data_manifest.json").read_text())
        loader_manifest = json.loads(json.dumps(raw_manifest))
        for entry in loader_manifest["datasets"].values():
            entry["trainval_path"] = entry["cache_path"]
            entry["trainval_sha256"] = entry["cache_sha256"]
        loader_manifest["tiny_edge_loader_adapter"] = {
            "frame_prefix": [0, 199],
            "raw_manifest_sha256": sha(DATA / "data_manifest.json"),
            "path_mapping": "datasets.*.trainval_path <- datasets.*.cache_path",
        }
        (CODE / "data_manifest.json").write_text(json.dumps(loader_manifest, indent=2, sort_keys=True) + "\n")
        manifest = {path.name: sha(path) for path in sorted(CODE.iterdir()) if path.is_file()}
        (CODE / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    ledger = {
        "study": "tiny_edge_mlp_200",
        "status": "submitting",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "code_root": str(CODE.relative_to(ROOT)),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "raw_data_manifest_sha256": sha(DATA / "data_manifest.json"),
        "loader_data_manifest_sha256": sha(CODE / "data_manifest.json"),
        "legacy_study_code_manifest_sha256": sha(LEGACY / "manifest.json"),
        "seeds": list(SEEDS),
        "frame_prefix": [0, 199],
        "cadence_md_steps": 200,
        "splits": {"train": [0], "validation": {"node_low": list(range(20, 28)), "stiffness_low": list(range(20, 27))}, "evaluation": list(range(40, 120))},
        "resources": {"queue": "mendels_q", "ncpus": 8, "mem": "16gb", "place": "free:shared"},
        "jobs": {},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    ledger_path = OUT / "job_ledger.json"
    for seed in SEEDS:
        job = submit_qsub(["-v", f"LSS_PROJECT_ROOT={ROOT},LSS_CODE_ROOT={CODE},LSS_SEED={seed}", str(CODE / "pipeline.pbs")], host="zeus")
        ledger["jobs"][str(seed)] = job
        ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    ledger["status"] = "submitted"
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    print(json.dumps(ledger, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
