"""Frozen warm-AE control and paired spatial-JEPA evidence follow-up."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

os.environ.setdefault("LSS_PROJECT_ROOT", str(Path(__file__).resolve().parents[3]))
from hpc.experiments.paper_spatial_jepa_2d_v3 import run as V

ROOT = V.ROOT
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_spatial_jepa_evidence_v2"
ORIGINAL = V.OUT
P = json.loads((CODE / "protocol.json").read_text())


def prepare_warm() -> None:
    """Create explicit cache aliases only after exact state and hash checks."""
    V.verify_manifest()
    torch.set_num_threads(6)
    V.DEVICE = V.J.DEVICE = torch.device("cpu")
    origin = ORIGINAL / "spatial_jepa_s456"
    ae_receipt = json.loads((origin / "ae_completed.json").read_text())
    if ae_receipt["status"] != "completed" or ae_receipt["selected_epoch"] != 0:
        raise ValueError("Seed 456 selected AE is not frozen epoch 0")
    for key, filename in (("selected_ae_sha256", "selected_ae.pt"),
                          ("train_cache_sha256", "train_cache.pt"),
                          ("validation_cache_sha256", "validation_cache.pt"),
                          ("train_statistics_sha256", "train_statistics.pt")):
        if V.J.sha(origin / filename) != ae_receipt[key]:
            raise ValueError(f"Frozen source artifact changed: {filename}")
    selected = torch.load(origin / "selected_ae.pt", map_location="cpu", weights_only=False)
    warm, _norm = V.J.warm_model()
    V.S.widen_node_input(warm)
    warm_state = warm.state_dict()
    selected_state = selected["ae_state_dict"]
    if warm_state.keys() != selected_state.keys():
        raise ValueError("Warm and seed 456 AE parameter keys differ")
    differences = {key: float((warm_state[key].cpu() - selected_state[key].cpu()).abs().max())
                   for key in warm_state}
    if any(value != 0 for value in differences.values()):
        raise ValueError("Seed 456 selected AE differs from widened warm AE")
    if V.J.sha(ROOT / V.P["warm_ae"]) != V.P["warm_ae_sha256"]:
        raise ValueError("Warm AE checkpoint changed")
    # The v3 selected epoch-0 state equals the widened warm state. Its frozen
    # helper derives both normalizers from the same pinned warm checkpoint.
    common = {"source": str(origin.relative_to(ROOT)), "source_ae_receipt_sha256": V.J.sha(origin / "ae_completed.json"),
              "selected_ae_sha256": ae_receipt["selected_ae_sha256"],
              "parameter_count": len(differences), "max_parameter_difference": max(differences.values()),
              "warm_ae_sha256": V.P["warm_ae_sha256"], "protocol_sha256": V.J.sha(CODE / "protocol.json"),
              "frozen_runner_sha256": V.J.sha(V.CODE / "run.py"),
              "wrapper_sha256": V.J.sha(CODE / "run.py"), "host": platform.node(),
              "python": sys.version, "torch": torch.__version__}
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in P["seeds"]:
        folder = OUT / f"warm_ae_s{seed}"
        folder.mkdir(exist_ok=True)
        for filename in ("selected_ae.pt", "train_cache.pt", "validation_cache.pt", "train_statistics.pt",
                         "ae_reconstruction_per_network.csv", "ae_reconstruction_source_horizon.csv"):
            link = folder / filename
            target = origin / filename
            if link.is_symlink():
                if link.resolve() != target.resolve():
                    raise ValueError(f"Existing alias changed: {link}")
            elif link.exists():
                raise FileExistsError(link)
            else:
                link.symlink_to(target)
        receipt = {**ae_receipt, "arm": "warm_ae", "seed": seed,
                   "stage": "cache_alias_only_no_ae_fit", "original_ae_arm": "spatial_jepa",
                   "original_ae_seed": 456, "cache_alias_identity_sha256": V.J.sha(origin / "ae_completed.json"),
                   "evidence_protocol_sha256": common["protocol_sha256"],
                   "evidence_wrapper_sha256": common["wrapper_sha256"]}
        path = folder / "ae_completed.json"
        if path.exists():
            if json.loads(path.read_text()) != receipt:
                raise ValueError("Warm cache alias receipt changed")
        else:
            V.J.dump(path, receipt)
    V.J.dump(OUT / "warm_identity.json", common)


def fit_warm(seed: int) -> None:
    if seed not in P["seeds"]:
        raise ValueError(seed)
    if not (OUT / "warm_identity.json").is_file():
        raise RuntimeError("Warm identity and aliases not prepared")
    V.OUT = OUT
    V.fit_propagator("warm_ae", seed)


def alias_seed456_prop() -> None:
    """Reuse the deterministic same-seed fit when its inputs are identical."""
    source = ORIGINAL / "spatial_jepa_s456"
    target = OUT / "warm_ae_s456"
    original = json.loads((source / "prop_completed.json").read_text())
    if original["status"] != "completed" or original["seed"] != 456:
        raise ValueError("Source seed 456 propagator is not complete")
    if V.J.sha(source / "selected_prop.pt") != original["selected_prop_sha256"]:
        raise ValueError("Source seed 456 propagator checkpoint changed")
    for filename in ("selected_ae.pt", "train_cache.pt", "validation_cache.pt", "train_statistics.pt"):
        if (target / filename).resolve() != (source / filename).resolve():
            raise ValueError(f"Seed 456 fit input differs: {filename}")
    link = target / "selected_prop.pt"
    if link.is_symlink():
        if link.resolve() != (source / "selected_prop.pt").resolve():
            raise ValueError("Seed 456 propagator alias changed")
    elif link.exists():
        raise FileExistsError(link)
    else:
        link.symlink_to(source / "selected_prop.pt")
    receipt = {**original, "arm": "warm_ae", "stage": "prop_alias_only_no_fit",
               "source_arm": "spatial_jepa", "source_seed": 456,
               "source_receipt_sha256": V.J.sha(source / "prop_completed.json"),
               "reason": "Exact same seed, warm AE state, train/validation caches, statistics and frozen fit code"}
    path = target / "prop_completed.json"
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError("Seed 456 propagator alias receipt changed")
    else:
        V.J.dump(path, receipt)


def main() -> None:
    prepare_warm()
    if len(sys.argv) == 2 and sys.argv[1] == "--prepare-only":
        return
    if len(sys.argv) != 1:
        raise ValueError("Only --prepare-only is supported")
    status_path = OUT / "worker_status.json"
    status = {"status": "running", "host": platform.node(), "pid": os.getpid(),
              "protocol_sha256": V.J.sha(CODE / "protocol.json"),
              "wrapper_sha256": V.J.sha(CODE / "run.py"), "started_at": time.time(), "fits": []}
    V.J.dump(status_path, status)
    for seed in P["seeds"]:
        folder = OUT / f"warm_ae_s{seed}"
        if seed == 456 and not (folder / "prop_completed.json").exists():
            alias_seed456_prop()
        if (folder / "prop_completed.json").exists():
            receipt = json.loads((folder / "prop_completed.json").read_text())
            if receipt["status"] != "completed":
                raise ValueError(f"Warm fit failed: {seed}")
            status["fits"].append({"seed": seed, "status": "already_completed",
                                   "receipt_sha256": V.J.sha(folder / "prop_completed.json")})
            continue
        status["current"] = seed
        V.J.dump(status_path, status)
        fit_warm(seed)
        receipt = json.loads((folder / "prop_completed.json").read_text())
        if receipt["status"] != "completed":
            raise ValueError(f"Warm fit failed: {seed}")
        status["fits"].append({"seed": seed, "status": "completed",
                               "receipt_sha256": V.J.sha(folder / "prop_completed.json")})
        V.J.dump(status_path, status)
    status.update(status="completed", current=None, finished_at=time.time())
    V.J.dump(status_path, status)


if __name__ == "__main__":
    main()
