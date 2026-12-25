"""Serial unmasked AE5/AE10 fits, nested within the frozen AE20 cohort."""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import torch

from hpc.experiments.lens_invariant_paper_v1 import run as R
from hpc.experiments.lens_invariant_v1 import evaluate as E, model as I
from hpc.experiments.paper_jepa_lowt_rollout_v1 import core as C


J = I.J
ROOT = J.ROOT / "notebooks/results/lens_size_v1/training"
CODE = Path(__file__).resolve().parent
JOB_ID = "lens_size_fit_v1"
QUEUE = [(size, seed) for size in (5, 10) for seed in (123, 456, 1024)]
RULE = (
    "Unmasked invariant AE with the lens_invariant_paper_v1 AE20 architecture, "
    "training_inputs, optimizer, validation loss, selection and stopping. "
    "For each source, train on IDs 0..4 (AE5) or 0..9 (AE10), nested within "
    "AE20 IDs 0..19. Validate both on IDs 20..39. One 500-frame trajectory "
    "per network. Seed order 123,456,1024 within AE5, then AE10. "
    "No physical response inputs, labels, or propagator."
)


def _paths():
    ae_source = Path(R.ae.__file__).resolve()
    code = {
        CODE / "train.py", ae_source, Path(R.__file__).resolve(),
        Path(I.__file__).resolve(), Path(E.__file__).resolve(), Path(I.A.__file__).resolve(),
        Path(I.A.J.__file__).resolve(),
        J.ROOT / "hpc/experiments/lens_invariant_v1/train.py",
        J.ROOT / "src/lss/dynamics/periodic_encoder.py",
        Path(C.__file__).resolve(), Path(C.base.__file__).resolve(),
        Path(C.base.SPATIAL.__file__).resolve(),
        J.ROOT / "hpc/experiments/paper_jepa_lowt_rollout_v1/protocol.json",
        J.ROOT / "hpc/experiments/paper_jepa_lowt_v1/protocol.json",
    }
    data = {J.ROOT / C.base.P["data_manifest"], *C.base._data_paths().values()}
    return ae_source, sorted(code), sorted(data)


def _snapshot(ae_source: Path, code: list[Path]) -> Path:
    for source in code:
        destination = ROOT / "snapshot" / source.relative_to(J.ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            J.checked(destination, J.sha(source))
        else:
            shutil.copyfile(source, destination)
            J.checked(destination, J.sha(source))
    source = ae_source.read_text()
    old_guard = "len(sims) not in (2, 40, 120)"
    old_message = "Expected 1, 20, or 60 training networks per family and paired validation"
    assert source.count(old_guard) == 1 and source.count(old_message) == 1
    modified = source.replace(old_guard, "len(sims) not in (10, 20)")
    modified = modified.replace(old_message, "Expected 5 or 10 training networks per family and paired validation")
    assert modified.count("len(sims) not in (10, 20)") == 1
    assert modified.replace("len(sims) not in (10, 20)", old_guard).replace(
        "Expected 5 or 10 training networks per family and paired validation", old_message
    ) == source
    patched = ROOT / "snapshot" / "ae_size.py"
    if patched.exists():
        if patched.read_text() != modified:
            raise ValueError(f"Frozen AE size snapshot changed: {patched}")
    else:
        patched.write_text(modified)
    return patched


def _plan(code: list[Path], data: list[Path], patched: Path):
    hashes = {str(path): J.sha(path) for path in [*code, *data]}
    plan = ROOT / "plan.json"
    if plan.exists():
        record = json.loads(plan.read_text())
        if record["job_id"] != JOB_ID or record["queue"] != [list(x) for x in QUEUE] or record["hashes"] != hashes:
            raise ValueError("Training plan or its frozen inputs changed")
        J.checked(patched, record["snapshot_ae_sha256"])
        return
    J.dump(plan, dict(job_id=JOB_ID, rule=RULE, queue=QUEUE, hashes=hashes,
        snapshot_ae=str(patched), snapshot_ae_sha256=J.sha(patched),
        host=platform.node(), pid=os.getpid(), python=sys.executable,
        torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), started=time.time()))


def _fit_module(patched: Path):
    spec = importlib.util.spec_from_file_location("lens_size_v1_frozen_ae", patched)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _identities(sims):
    return [[str(sim[0].source_name), int(sim[0].source_sim_id)] for sim in sims]


def _subset(sims, size: int):
    assert len(sims) == 40
    sources = (str(sims[0][0].source_name), str(sims[20][0].source_name))
    assert sources[0] != sources[1]
    expected = [[source, index] for source in sources for index in range(20)]
    assert _identities(sims) == expected
    return sims[:size] + sims[20:20 + size], sources


def _ready(folder: Path, size: int, seed: int):
    path = folder / "ready.json"
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    selected = json.loads((folder / "selected.json").read_text())
    if record["size"] != size or record["seed"] != seed or record["job_id"] != JOB_ID:
        raise ValueError(f"Wrong ready receipt: {path}")
    if record["ae_sha256"] != selected["ae_sha256"]:
        raise ValueError(f"Checkpoint receipt mismatch: {path}")
    if len(record["target_z"]) != 2 or not all(math.isfinite(x) for x in record["target_z"]):
        raise ValueError(f"Invalid frozen target: {path}")
    J.checked(folder / "ae.pt", record["ae_sha256"])
    J.checked(folder / "recipe.json", selected["recipe_sha256"])
    J.checked(folder / "history.json", selected["history"])
    return True


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("AE size fitting requires the PC GPU")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    ae_source, code, data = _paths()
    patched = _snapshot(ae_source, code)
    _plan(code, data, patched)
    ae = _fit_module(patched)
    started = time.time()
    all_train = R.load("twenty", "train")
    validation = R.load("twenty", "validation")
    calibration = J.load_split("forty", "calibration")
    node70 = [sim for sim in calibration if str(sim[0].source_name) == "node_low"
              and int(sim[0].source_sim_id) == 70]
    assert len(node70) == 1 and _identities(node70) == [["node_low", 70]]
    train_ids = _identities(all_train)
    val_ids = _identities(validation)
    assert len(val_ids) == 40
    for source in (train_ids[0][0], train_ids[20][0]):
        assert [row for row in val_ids if row[0] == source] == [[source, i] for i in range(20, 40)]
    for size, seed in QUEUE:
        folder = ROOT / f"n{size}_s{seed}"
        if _ready(folder, size, seed):
            print(time.ctime(), "ready", folder.name, flush=True)
            continue
        if folder.exists():
            raise FileExistsError(f"Incomplete fit requires inspection: {folder}")
        sims, sources = _subset(all_train, size)
        folder.mkdir()
        fit_started = time.time()
        td, vd, norm = R.training_inputs(sims, validation)
        stats = {key: value.cpu() for key, value in norm.items()}
        J.dump(folder / "recipe.json", dict(job_id=JOB_ID, size=size, seed=seed,
            params=I.PARAMS, train=_identities(sims), validation=val_ids,
            sources=sources, plan_sha256=J.sha(ROOT / "plan.json"),
            snapshot_ae_sha256=J.sha(patched), started=fit_started))
        print(time.ctime(), "fitting", folder.name, flush=True)
        model = ae.fit(folder, seed, sims, td, vd, stats)
        target_z = E.cache(model, stats, node70, 32, 2, device="cpu")["z"][0, 0].tolist()
        assert len(target_z) == 2 and all(math.isfinite(x) for x in target_z)
        del model, td, vd, norm, stats
        selected = json.loads((folder / "selected.json").read_text())
        J.checked(folder / "ae.pt", selected["ae_sha256"])
        J.dump(folder / "ready.json", dict(job_id=JOB_ID, size=size, seed=seed,
            ae_sha256=selected["ae_sha256"], selected_sha256=J.sha(folder / "selected.json"),
            target_z=target_z, target_source="node_low", target_index=70,
            elapsed_seconds=time.time() - fit_started, host=platform.node(),
            python=sys.executable, torch=torch.__version__, completed=time.time()))
        print(time.ctime(), "ready", folder.name, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    complete = [f"n{size}_s{seed}" for size, seed in QUEUE if _ready(ROOT / f"n{size}_s{seed}", size, seed)]
    if len(complete) != len(QUEUE):
        raise ValueError("Training queue incomplete")
    J.dump(ROOT / "completed.json", dict(job_id=JOB_ID, completed=complete,
        plan_sha256=J.sha(ROOT / "plan.json"), elapsed_seconds=time.time() - started,
        host=platform.node(), time=time.time()))


if __name__ == "__main__":
    main()
