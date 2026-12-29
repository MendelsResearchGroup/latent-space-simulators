"""Serial raw-increment propagator ablation on frozen paper encoders."""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch

from hpc.experiments.lens_invariant_paper_v1 import run as paper
from hpc.experiments.lens_raw_step_v1 import raw_prop


J = paper.J
ROOT = J.ROOT / "notebooks/results/lens_raw_step_v1/attempt_02"
FITS = ROOT / "fits"
load_split = lru_cache(maxsize=3)(paper.load)
FAMILIES = {"n10": ("node_low", "stiffness_low"),
            "mixed": ("node_mixed", "stiffness_mixed")}
SEEDS = {"n10": (123, 456, 1024), "mixed": (123, 456, 1024, 786, 2048)}
ARMS = ("raw_delta", "raw_all")
QUEUE = [(cohort, seed, arm) for cohort in ("n10", "mixed")
         for seed in SEEDS[cohort] for arm in ARMS]
CODE = (Path(__file__).resolve(), Path(raw_prop.__file__).resolve())


def read(path: Path):
    return json.loads(path.read_text())


def identities(sims):
    return [(str(s[0].source_name), int(s[0].source_sim_id)) for s in sims]


def input_plan():
    plan_path, lock_path = ROOT/"plan.json", ROOT/"lock.json"
    plan = read(plan_path)
    if read(lock_path)["sha256"] != J.sha(plan_path):
        raise ValueError("Raw-step plan lock mismatch")
    if (plan["study"] != "lens_raw_step_v1" or tuple(plan["arms"]) != ARMS or
            tuple(plan["low_seeds"]) != SEEDS["n10"] or
            tuple(plan["mixed_seeds"]) != SEEDS["mixed"]):
        raise ValueError("Raw-step plan changed predeclared arms or seeds")
    for name, digest in plan["hashes"].items():
        J.checked(Path(name), digest)
    for path in CODE:
        if plan["hashes"].get(str(path)) != J.sha(path):
            raise ValueError(f"Runner source not sealed in plan: {path}")
    return J.sha(plan_path), J.sha(lock_path), plan


def baseline_folder(cohort: str, seed: int):
    if cohort == "n10":
        return J.ROOT/"notebooks/results/lens_sample_curve_v1"/f"paired_n10_s{seed}"
    return paper.ROOT/f"mixed_s{seed}"


def baseline_checkpoint(cohort: str, seed: int):
    base = baseline_folder(cohort, seed)
    frozen = read(base/"frozen.json")
    for name in ("ae", "prop"):
        J.checked(base/f"{name}.pt", frozen[name])
    if "recipe" in frozen:
        J.checked(base/"recipe.json", frozen["recipe"])
    receipt = read(base/"completed.json") if (base/"completed.json").is_file() else None
    if receipt is not None:
        for name, digest in receipt["hashes"].items():
            J.checked(base/name, digest)
    recipe = read(base/"recipe.json")
    if recipe["seed"] != seed:
        raise ValueError(f"Baseline seed mismatch: {base}")
    checkpoint = torch.load(base/"ae.pt", map_location="cpu", weights_only=False)
    if checkpoint["seed"] != seed or checkpoint["params"] != paper.I.PARAMS:
        raise ValueError(f"Baseline AE schema mismatch: {base}")
    links = {name: J.sha(base/name) for name in
             ("ae.pt", "prop.pt", "recipe.json", "frozen.json", "summary.json",
              "reconstruction.json", "rollout.json", "validation_paths.pt")}
    return base, checkpoint, recipe, links


def verify_completed(folder: Path, plan_hash: str, lock_hash: str):
    receipt = read(folder/"completed.json")
    recipe = read(folder/"recipe.json")
    if (receipt["fit"] != folder.name or recipe["plan_sha256"] != plan_hash or
            recipe["lock_sha256"] != lock_hash or
            recipe["code"] != {str(p): J.sha(p) for p in CODE}):
        raise ValueError(f"Completed raw-step fit belongs to a different recipe: {folder}")
    expected = set(receipt["hashes"])
    present = {p.name for p in folder.iterdir() if p.is_file()} - {"completed.json"}
    if expected != present:
        raise ValueError(f"Completed raw-step fit has missing or extra files: {folder}")
    for name, digest in receipt["hashes"].items():
        J.checked(folder/name, digest)
    frozen = read(folder/"frozen.json")
    for name in ("prop", "recipe"):
        J.checked(folder/("prop.pt" if name == "prop" else "recipe.json"), frozen[name])


def data_for(cohort: str, seed: int, checkpoint, baseline_recipe, base: Path):
    regime = "twenty" if cohort == "n10" else "mixed"
    train_sims = load_split(regime, "train")
    val_sims = load_split(regime, "validation")
    families = FAMILIES[cohort]
    if cohort == "n10":
        train_sims = train_sims[:10]+train_sims[20:30]
        train_ids = [(f, i) for f in families for i in range(10)]
        val_ids = [(f, i) for f in families for i in range(20, 40)]
    else:
        train_ids = [(f, i) for f in families for i in range(60)]
        val_ids = [(f, i) for f in families for i in range(60, 100)]
    if identities(train_sims) != train_ids or identities(val_sims) != val_ids:
        raise ValueError("Raw-step input identities do not match original cohorts")
    if baseline_recipe["train"] != [list(x) for x in train_ids] or baseline_recipe["validation"] != [list(x) for x in val_ids]:
        raise ValueError(f"Baseline training or validation differs: {base}")
    stats = checkpoint["stats"]
    model = paper.I.build(stats)
    model.load_state_dict(checkpoint["ae_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    tr = paper.cache(model, stats, train_sims, 500)
    va = paper.cache(model, stats, val_sims, 500)
    original_validation = torch.load(base/"validation_paths.pt", map_location="cpu", weights_only=False)
    if (tr["identity"] != train_ids or va["identity"] != val_ids or
            original_validation["identity"] != val_ids):
        raise ValueError("Frozen AE identities differ from baseline")
    computed = va["z"][:, :200].cpu()
    observed = original_validation["observed"]
    max_error = float((computed - observed).abs().max())
    print("validation latent max absolute difference", base.name, max_error, flush=True)
    torch.testing.assert_close(computed, observed, rtol=1e-5, atol=2e-5)
    reader = paper.score.Readout(model, {k: v.cuda() for k, v in stats.items()},
                                 val_sims, cohort == "mixed", {})
    return model, stats, tr, va, reader, max_error


def evaluate(folder: Path, cohort: str, model, stats, dynamics, scale, arm: str):
    regime = "twenty" if cohort == "n10" else "mixed"
    sims = load_split(regime, "evaluation")
    families = FAMILIES[cohort]
    expected = [(f, i) for f in families for i in
                (range(40, 120) if cohort == "n10" else range(100, 200))]
    if identities(sims) != expected:
        raise ValueError("Held-out analysis identities changed")
    data = paper.cache(model, stats, sims, 200)
    targets = paper.mixed.targets() if cohort == "mixed" else {}
    reader = paper.score.Readout(model, {k: v.cuda() for k, v in stats.items()},
                                 sims, cohort == "mixed", targets)
    initial = dict(data, z=data["z"][:, :1])
    rollout = raw_prop.rollout(dynamics, scale, initial, arm)
    if not torch.equal(rollout[:, 0], data["z"][:, 0]):
        raise ValueError("Autonomous rollout did not preserve its initial state")
    J.save(folder/"paths.pt", dict(z=data["z"].cpu(), rollout=rollout.cpu(),
                                    identity=data["identity"]))
    scored = reader.score(rollout, True)
    J.dump(folder/"rollout.json", scored)
    return scored["summary"]


def fit_one(cohort: str, seed: int, arm: str, plan_hash: str, lock_hash: str,
            prepared=None):
    folder = FITS/f"{cohort}_s{seed}_{arm}"
    if folder.exists():
        if not (folder/"completed.json").is_file():
            raise FileExistsError(f"Partial raw-step fit needs inspection: {folder}")
        verify_completed(folder, plan_hash, lock_hash)
        print(f"verified completed {folder.name}", flush=True)
        return prepared
    if prepared is None:
        base, checkpoint, baseline_recipe, links = baseline_checkpoint(cohort, seed)
        prepared = (base, links, *data_for(cohort, seed, checkpoint, baseline_recipe, base))
    base, links, model, stats, train, val, reader, max_error = prepared
    folder.mkdir()
    J.dump(folder/"recipe.json", dict(
        fit=folder.name, cohort=cohort, seed=seed, arm=arm,
        train=train["identity"], validation=val["identity"],
        evaluation=dict(families=FAMILIES[cohort], ids=list(range(40, 120)) if cohort == "n10"
                        else list(range(100, 200)), horizon=199,
                        estimator="paper physical side10 folded endpoint" if cohort == "n10"
                        else "paper physical side10 OLS 0..199 against three-run mean strains"),
        inputs=dict(z="training-only standardized z" if arm == "raw_delta" else "raw z",
                    context="training-only standardized c0" if arm == "raw_delta" else "raw c0",
                    target="raw latent increment", loss="raw latent-increment MSE"),
        selection="response-informed validation autonomous physical p R2; equal family mean, all valid; epoch 0 then every two, gain >1e-4, earliest tie, patience 20, cap 200",
        baseline=str(base), baseline_hashes=links, ae_sha256=links["ae.pt"],
        validation_latent_max_abs_difference=max_error,
        plan_sha256=plan_hash, lock_sha256=lock_hash,
        code={str(p): J.sha(p) for p in CODE},
        host=platform.node(), python=sys.executable, torch=torch.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), pid=os.getpid(),
        started=time.time()))
    try:
        dynamics, scale = raw_prop.fit(folder, seed, train, val, reader.assess, arm)
    except RuntimeError as exc:
        J.dump(folder/"failed.json", dict(fit=folder.name, reason=str(exc), time=time.time(),
                                           recipe_sha256=J.sha(folder/"recipe.json"),
                                           history_sha256=J.sha(folder/"prop_history.json")
                                           if (folder/"prop_history.json").is_file() else None))
        raise
    frozen = dict(ae=links["ae.pt"], prop=J.sha(folder/"prop.pt"),
                  recipe=J.sha(folder/"recipe.json"), validated=time.time(),
                  response_informed=True, baseline=links["prop.pt"])
    J.dump(folder/"frozen.json", frozen)
    J.save(folder/"validation_paths.pt", dict(identity=val["identity"],
           observed=val["z"][:, :200].cpu(),
           rollout=raw_prop.rollout(dynamics, scale, val, arm).cpu()))
    rollout_summary = evaluate(folder, cohort, model, stats, dynamics, scale, arm)
    baseline_summary = read(base/"summary.json")
    summary = dict(rollout=rollout_summary,
                   baseline_rollout=baseline_summary["rollout"],
                   baseline_reconstruction=baseline_summary["reconstruction"])
    J.dump(folder/"summary.json", summary)
    J.dump(folder/"completed.json", dict(fit=folder.name, time=time.time(),
           hashes={p.name: J.sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f"completed {folder.name}: {rollout_summary}", flush=True)
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", choices=[f"{cohort}_s{seed}_{arm}" for cohort, seed, arm in QUEUE])
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        raise RuntimeError("Raw-step fits require the PC GPU")
    plan_hash, lock_hash, _ = input_plan()
    FITS.mkdir(parents=True, exist_ok=True)
    for cohort in ("n10", "mixed"):
        load_split.cache_clear()
        for seed in SEEDS[cohort]:
            prepared = None
            for arm in ARMS:
                if args.fit and args.fit != f"{cohort}_s{seed}_{arm}":
                    continue
                prepared = fit_one(cohort, seed, arm, plan_hash, lock_hash, prepared)
            del prepared
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
