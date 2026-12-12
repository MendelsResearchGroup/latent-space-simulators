"""Freeze reviewed sources and exact protocol before any scheduler submission."""
from __future__ import annotations

import json
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = ROOT / "hpc/experiments/mixed200_max2k_history_ablation_v1"
OUT = ROOT / "notebooks/results/mixed200_max2k_history_ablation_v1/retry_v2"
CODE = OUT / "code_v2"

def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

FILES = ("protocol.json", "fit_ablation.py", "ensemble_data.py", "ensemble_scoring.py",
         "prepare.pbs", "fit.pbs", "collect.pbs", "collect.py", "submit.py", "checks.py",
         "check_receipt.json", "freeze.py")
MODELS = {"history_ablation.py": ROOT / "src/lss/dynamics/history_ablation.py",
          "history3_model_frozen.py": ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1/history_graph_propagator.py"}


def main() -> None:
    if CODE.exists() or (OUT / "job_ledger.json").exists():
        raise FileExistsError("Study already frozen/submitted")
    check = json.loads((HERE / "check_receipt.json").read_text())
    if check["status"] != "passed" or check["protocol_sha256"] != sha(HERE / "protocol.json") or \
            check["fit_sha256"] != sha(HERE / "fit_ablation.py") or \
            check["checks_sha256"] != sha(HERE / "checks.py"):
        raise ValueError("Focused checks missing or stale")
    protocol = json.loads((HERE / "protocol.json").read_text())
    if sha(ROOT / protocol["frozen_ae"]["path"]) != protocol["frozen_ae"]["sha256"]:
        raise ValueError("Frozen AE changed")
    for name, digest in protocol["source_sha256"].items():
        source = MODELS[name] if name in MODELS else \
            ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1" / name \
            if name == "history_graph_propagator.py" else HERE / name
        if sha(source) != digest or check["pinned_source_sha256"][name] != digest:
            raise ValueError(f"Pinned source changed: {name}")
    if sha(HERE / "history3_model_frozen.py") != protocol["source_sha256"]["history_graph_propagator.py"]:
        raise ValueError("Private C source differs from frozen rich source")
    for name, digest in protocol["training_cache_sha256"].items():
        if sha(ROOT / protocol["training_cache"] / name) != digest:
            raise ValueError(f"Training cache changed: {name}")
    OUT.mkdir(parents=True, exist_ok=True)
    CODE.mkdir()
    for name in FILES:
        shutil.copy2(HERE / name, CODE / name)
    for name, source in MODELS.items():
        shutil.copy2(source, CODE / name)
    manifest = {name: sha(CODE / name) for name in (*FILES, *MODELS)}
    dump(CODE / "manifest.json", manifest)
    dump(OUT / "job_ledger.json", {"status": "frozen_before_submission",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha(CODE / "protocol.json"),
        "code_manifest_sha256": sha(CODE / "manifest.json"),
        "jobs": {}, "attempts": {}, "final_test_used": False})
    print("FROZEN", sha(CODE / "manifest.json"), flush=True)


if __name__ == "__main__":
    main()
