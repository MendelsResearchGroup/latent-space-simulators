"""Serial paper-recipe fits for locked low-temperature repeat cohorts."""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

from hpc.experiments.lens_invariant_paper_v1 import run as paper
from hpc.experiments.lens_repeat_v1 import fit_ae


J = paper.J
ROOT = J.ROOT / "notebooks/results/lens_repeat_v1"
FITS = ROOT / "fits"
FAMILIES = ("node_low", "stiffness_low")
SPLITS = (*[f"p{i}" for i in range(1, 6)], *[f"t{i}" for i in range(1, 4)])
SEEDS = (123, 456, 1024)
CODE = (Path(__file__).resolve(), Path(fit_ae.__file__).resolve())


def read(path: Path):
    return json.loads(path.read_text())


def identities(sims):
    return [(str(s[0].source_name), int(s[0].source_sim_id)) for s in sims]


def locked_protocol():
    protocol_path = ROOT / "protocol.json"
    lock_path = ROOT / "lock.json"
    protocol_hash = J.sha(protocol_path)
    lock = read(lock_path)
    if lock["sha256"] != protocol_hash:
        raise ValueError("Protocol SHA-256 does not match lock.json")
    protocol = read(protocol_path)
    if tuple(protocol["seeds"]) != SEEDS:
        raise ValueError("The protocol must declare seeds 123, 456, 1024 in order")
    splits = protocol["splits"]
    for split in SPLITS:
        cohort = splits[split]
        count = 1 if split.startswith("p") else 10
        for family in FAMILIES:
            ids = cohort[family]
            if (len(ids) != count or ids != sorted(set(ids)) or
                    any(type(i) is not int or i < 0 or i > 19 for i in ids)):
                raise ValueError(f"Invalid {split}/{family} cohort")
    return protocol_hash, J.sha(lock_path), splits


def frozen_parent():
    plan_path = paper.ROOT / "plan.json"
    plan = read(plan_path)
    for group in ("code", "data"):
        for path, digest in plan[group].items():
            J.checked(Path(path), digest)
    return J.sha(plan_path), plan


def verify_completed(folder: Path, protocol_hash: str, lock_hash: str, plan_hash: str):
    receipt = read(folder / "completed.json")
    recipe = read(folder / "recipe.json")
    if (recipe["protocol_sha256"] != protocol_hash or
            recipe["lock_sha256"] != lock_hash or
            recipe["paper_plan_sha256"] != plan_hash or
            recipe["code"] != {str(path): J.sha(path) for path in CODE}):
        raise ValueError(f"Completed fit has different inputs or code: {folder}")
    expected = set(receipt["hashes"])
    present = {path.name for path in folder.iterdir() if path.is_file()} - {"completed.json"}
    if present != expected:
        raise ValueError(f"Completed fit has missing or unexpected files: {folder}")
    for name, digest in receipt["hashes"].items():
        J.checked(folder / name, digest)
    frozen = read(folder / "frozen.json")
    for name in ("ae", "initial", "prop", "recipe"):
        if name in frozen:
            J.checked(folder / ("recipe.json" if name == "recipe" else f"{name}.pt"), frozen[name])
    if folder.name.startswith("p") and "initial" not in frozen:
        raise ValueError(f"Missing initial checkpoint seal: {folder}")
    return receipt


def train_fit(split: str, seed: int, cohorts, protocol_hash: str, lock_hash: str,
              plan_hash: str, plan: dict, training, validation):
    folder = FITS / f"{split}_s{seed}"
    if folder.exists():
        if not (folder / "completed.json").is_file():
            raise FileExistsError(f"Partial fit requires manual inspection: {folder}")
        verify_completed(folder, protocol_hash, lock_hash, plan_hash)
        print(f"verified completed {folder.name}", flush=True)
        return

    selected_ids = cohorts[split]
    lookup = {(family, sim_id): sim for sim in training
              for family, sim_id in [identities([sim])[0]]}
    sims = [lookup[(family, sim_id)] for family in FAMILIES
            for sim_id in selected_ids[family]]
    if identities(validation) != [(family, i) for family in FAMILIES for i in range(20, 40)]:
        raise ValueError("Validation must contain IDs 20..39 in source-major order")
    folder.mkdir()
    J.dump(folder / "recipe.json", dict(
        split=split, seed=seed, params=paper.I.PARAMS,
        train=identities(sims), validation=identities(validation),
        protocol_sha256=protocol_hash, lock_sha256=lock_hash,
        paper_plan_sha256=plan_hash, paper_code=plan["code"], data=plan["data"],
        code={str(path): J.sha(path) for path in CODE},
        selection=dict(ae="equal family validation node MSE; strict gain >1e-8; earliest tie; patience 12",
                       propagator="equal family mean validation autonomous folded physical p R2 at frame 199; all 20/20 valid in both families; epochs 0,2,...,200; strict gain >1e-4; earliest tie; patience 20; response-informed"),
        evaluation=dict(families=FAMILIES, ids=list(range(40, 120)), horizon=199,
                        estimator="paper low-temperature folded endpoint, physical coordinates"),
        host=platform.node(), python=sys.executable, torch=torch.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), pid=os.getpid(),
        started=time.time()))
    td, vd, norm = paper.training_inputs(sims, validation)
    stats = {key: value.cpu() for key, value in norm.items()}
    model = fit_ae.fit(folder, seed, sims, td, vd, stats, save_initial=split.startswith("p"))
    del td, vd
    tr = paper.cache(model, stats, sims, 500)
    va = paper.cache(model, stats, validation, 500)
    reader = paper.score.Readout(model, norm, validation, False, {})
    dynamics, scale = paper.prop.fit(folder, seed, tr, va, reader.assess)
    frozen = dict(ae=J.sha(folder / "ae.pt"), prop=J.sha(folder / "prop.pt"),
                  recipe=J.sha(folder / "recipe.json"), validated=time.time(),
                  response_informed=True)
    if split.startswith("p"):
        frozen["initial"] = J.sha(folder / "initial.pt")
    J.dump(folder / "frozen.json", frozen)
    J.save(folder / "validation_paths.pt", dict(identity=va["identity"],
           observed=va["z"][:, :200].cpu(),
           rollout=paper.prop.rollout(dynamics, scale, va).cpu()))
    output = paper.evaluate(folder, "twenty", model, stats, dynamics, scale)
    completed = dict(fit=folder.name, time=time.time(), summary=output,
                     hashes={p.name: J.sha(p) for p in folder.iterdir() if p.is_file()})
    if split.startswith("p"):
        initial = torch.load(folder / "initial.pt", map_location="cpu", weights_only=False)
        if initial["seed"] != seed or initial["params"] != paper.I.PARAMS:
            raise ValueError("Initial AE checkpoint does not match the fit recipe")
        initial_model = paper.I.build(initial["stats"])
        initial_model.load_state_dict(initial["ae_state_dict"], strict=True)
        initial_model.eval().requires_grad_(False)
        target = paper.load("twenty", "evaluation")[70 - 40]
        if identities([target]) != [("node_low", 70)]:
            raise ValueError("Expected node_low ID70 as the initial engineering target")
        initial_path = paper.cache(initial_model, initial["stats"], [target], 1)
        manifest = read(J.ROOT / J.P["data_manifest"])
        completed["initial_target_z"] = initial_path["z"][0, 0].detach().cpu().tolist()
        completed["target_source"] = "node_low"
        completed["target_index"] = 70
        completed["target_trajectory_sha256"] = manifest["datasets"]["node_low"]["records"][70]["trajectory_sha256"]
    J.dump(folder / "completed.json", completed)
    scores = {measure: {family: (row["r2"], row["valid"], row["total"])
                        for family, row in output[measure].items()}
              for measure in ("reconstruction", "rollout")}
    print(f"completed {folder.name}: {scores}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", choices=[f"{split}_s{seed}" for split in SPLITS for seed in SEEDS],
                        help="Run one predeclared fit; default runs all 24 in cohort-major order")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        raise RuntimeError("The paper recipe requires the PC GPU")
    protocol_hash, lock_hash, cohorts = locked_protocol()
    plan_hash, plan = frozen_parent()
    training = paper.load("twenty", "train")
    validation = paper.load("twenty", "validation")
    if identities(training) != [(family, i) for family in FAMILIES for i in range(20)]:
        raise ValueError("Paper training archive must contain IDs 0..19 by family")
    FITS.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for seed in SEEDS:
            if args.fit and args.fit != f"{split}_s{seed}":
                continue
            train_fit(split, seed, cohorts, protocol_hash, lock_hash, plan_hash, plan,
                      training, validation)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
