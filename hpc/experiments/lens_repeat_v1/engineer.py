"""Sealed, resumable trained/untrained AE1 ensemble engineering repeats.

Run on the PC with ``python -m hpc.experiments.lens_repeat_v1.engineer
--pairs p0 p1 --workers 10``. Every new physical design is sealed before replay.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import os
import platform
import sys
import time
import traceback

import numpy as np
import torch

from hpc.experiments.lens_ae1_ensemble_v1 import run as R


F, P, I, save, read = R.F, R.P, R.I, R.save, R.read
ROOT = R.D.ROOT / "lens_repeat_v1"
OUT = ROOT / "engineering"
ARCHIVE = R.OUT
ABLATION = R.D.STUDY / "ablation_v1"
SEEDS = R.SEEDS
PAIRS = tuple(f"p{index}" for index in range(6))
ARMS = ("trained", "untrained")
RULE = (
    "For each sealed training pair, optimize all 71 untouched originals with the exact "
    "frozen three AE1 relative squared CV distance objective and periodic position-only "
    "search. Each fit encodes node_low ID70 in its own coordinates. The untrained arm "
    "uses the saved pre-training weights and the corresponding trained fit's normalization. "
    "Seeds 123/456/1024, one original start, unchanged cell, topology and stiffnesses, "
    "150-cycle cap, original thermal seed, all 51 verification frames, box p OLS10-50. "
    "The terminal accepted structure is sealed before its only LAMMPS verification. "
    "All planned cases and failures are retained; outcomes never select edits or restarts. "
    "p0 trained results are reused from the read-only archived ensemble."
)


def _checked(path: Path, expected: str) -> None:
    if P.sha(path) != expected:
        raise ValueError(f"Hash mismatch: {path}")


def _protocol() -> tuple[dict, str, dict]:
    path = ROOT / "protocol.json"
    digest = P.sha(path)
    _checked(path, read(ROOT / "lock.json")["sha256"])
    protocol = read(path)
    engineering = protocol["engineering"]
    if (tuple(engineering["pairs"]) != PAIRS or tuple(engineering["seeds"]) != SEEDS
            or tuple(protocol["seeds"]) != SEEDS or engineering["reference"] != 70
            or engineering["cycles"] != 150):
        raise ValueError("Root engineering protocol differs from the frozen recipe")
    _checked(ARCHIVE / "plan.json", engineering["source_plan_sha256"])
    _checked(ARCHIVE / "plan.json", read(ARCHIVE / "lock.json")["sha256"])
    source = read(ARCHIVE / "plan.json")
    for dependency in (Path(R.__file__), Path(R.D.__file__), Path(F.__file__),
                       Path(F.inputs.__file__), Path(I.__file__),
                       Path(R.E.O.optimizer.__file__), Path(R.ensemble.__file__),
                       Path(R.D.certificate.__file__), P.LMP):
        path = Path(dependency).resolve()
        _checked(path, source["hashes"][str(path)])
    originals = sorted(F.inputs.cohort(), key=lambda j: (j["index"], j["source"]))
    if originals != source["originals"] or len(originals) != 71:
        raise ValueError("Engineering cohort differs from the archived 71 originals")
    if [(r["source"], r["index"]) for r in originals[:2]] != [
        ("node_low", 200), ("stiffness_low", 200)
    ]:
        raise ValueError("Priority pair ID200 changed")
    for pair in PAIRS:
        ids = protocol["splits"][pair]
        if set(ids) != set(F.inputs.SOURCES) or not all(
            isinstance(ids[source], list) and len(ids[source]) == 1
            for source in F.inputs.SOURCES
        ):
            raise ValueError(f"Invalid one-trajectory pair: {pair}")
    return protocol, digest, source


def _trained_target(fit: Path) -> list[float]:
    cache_path = fit / "paths.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    ids = [(str(source), int(index)) for source, index in cache["identity"]]
    target = cache["z"][ids.index(("node_low", 70)), 0].tolist()
    if len(target) != 2 or not np.isfinite(target).all():
        raise ValueError(f"Invalid trained reference: {fit}")
    return target


def _members(pair: str, arm: str, protocol: dict, archive: dict) -> list[dict]:
    members = []
    for seed in SEEDS:
        if pair == "p0":
            original = next(m for m in archive["members"] if m["seed"] == seed)
            fit = Path(original["folder"])
            ae_sha = original["target"]["ae"]
            _checked(fit / "ae.pt", ae_sha)
            if arm == "trained":
                target = original["target"]["z"]
                if target != _trained_target(fit):
                    raise ValueError(f"Archived trained reference changed: {fit}")
                initial_path = None
            else:
                ablation_plan = ABLATION / "plan.json"
                _checked(ablation_plan, read(ABLATION / "lock.json")["sha256"])
                record = read(ablation_plan)["targets"][str(seed)]
                initial_path = ABLATION / f"initial_{seed}.pt"
                _checked(initial_path, record["initial_sha"])
                target = record["untrained"]
        else:
            fit = ROOT / "fits" / f"{pair}_s{seed}"
            frozen = read(fit / "frozen.json")
            ae_sha = frozen["ae"]
            for name in ("ae", "initial", "recipe"):
                _checked(fit / f"{name}.{'json' if name == 'recipe' else 'pt'}", frozen[name])
            recipe = read(fit / "recipe.json")
            expected_train = sorted([source, index] for source in F.inputs.SOURCES
                                    for index in protocol["splits"][pair][source])
            expected_val = sorted([source, index] for source in F.inputs.SOURCES
                                  for index in range(20, 40))
            if (recipe["seed"] != seed or recipe["params"] != I.PARAMS
                    or recipe["split"] != pair or sorted(recipe["train"]) != expected_train
                    or sorted(recipe["validation"]) != expected_val):
                raise ValueError(f"Fit recipe differs from sealed split: {fit}")
            complete = read(fit / "completed.json")
            if (complete["target_source"] != "node_low"
                    or complete["target_index"] != 70):
                raise ValueError(f"Fresh reference identity changed: {fit}")
            for filename in ("ae.pt", "initial.pt", "recipe.json", "paths.pt"):
                _checked(fit / filename, complete["hashes"][filename])
            initial_path = fit / "initial.pt"
            target = (_trained_target(fit) if arm == "trained"
                      else complete["initial_target_z"])
        if len(target) != 2 or not np.isfinite(target).all():
            raise ValueError(f"Invalid {arm} reference: {fit}")
        members.append({
            "seed": seed, "folder": str(fit.resolve()),
            "target": {"source": "node_low", "index": 70, "z": target,
                       "ae": ae_sha},
            "initial": str(initial_path.resolve()) if initial_path else None,
            "initial_sha256": P.sha(initial_path) if initial_path else None,
            "recipe_sha256": P.sha(fit / "recipe.json"),
            "frozen_sha256": P.sha(fit / "frozen.json"),
            "paths_sha256": P.sha(fit / "paths.pt"),
            "completed_sha256": P.sha(fit / "completed.json") if pair != "p0" else None,
        })
    return members


def _arm_plan(pair: str, arm: str, protocol: dict, protocol_sha: str,
              archive: dict, originals: list[dict]) -> tuple[Path, dict, str]:
    folder = OUT / pair / arm
    members = _members(pair, arm, protocol, archive)
    immutable = {
        "rule": RULE, "pair": pair, "arm": arm, "protocol_sha256": protocol_sha,
        "source_plan_sha256": P.sha(ARCHIVE / "plan.json"),
        "code_sha256": P.sha(Path(__file__)), "ensemble_code_sha256": P.sha(Path(R.__file__)),
        "originals": originals, "members": members,
        "archived_results_sha256": P.sha(ARCHIVE / "results.json") if pair == "p0" and arm == "trained" else None,
    }
    path = folder / "plan.json"
    if path.exists():
        plan = read(path)
        if any(plan[key] != value for key, value in immutable.items()):
            raise ValueError(f"Existing arm plan changed: {folder}")
        digest = P.sha(path)
        _checked(path, read(folder / "lock.json")["sha256"])
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "members").mkdir()
        plan = dict(immutable, host=platform.node(), python=sys.executable,
                    version=sys.version, torch=torch.__version__, numpy=np.__version__,
                    pid=os.getpid(), time=time.time())
        save(path, plan)
        digest = P.sha(path)
        save(folder / "lock.json", {"sha256": digest,
                                   "protocol_sha256": protocol_sha, "time": time.time()})
    links = folder / "members"
    links.mkdir(exist_ok=True)
    for member in members:
        link = links / f"s{member['seed']}"
        if link.is_symlink():
            if link.resolve() != Path(member["folder"]):
                raise ValueError(f"Member symlink changed: {link}")
        elif link.exists():
            raise ValueError(f"Expected member symlink: {link}")
        else:
            link.symlink_to(member["folder"], target_is_directory=True)
    return folder, plan, digest


_ORIGINAL_LOAD_OPT = I.load_opt
_MODEL_CACHE = {}


def _untrained_load_opt(seed: int):
    model = _ORIGINAL_LOAD_OPT(seed)
    member = next(m for m in _ACTIVE_MEMBERS if m["seed"] == seed)
    path = Path(member["initial"])
    _checked(path, member["initial_sha256"])
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["seed"] != seed or state["params"] != I.PARAMS:
        raise ValueError(f"Untrained state recipe mismatch: {path}")
    if any(not torch.equal(state["stats"][key], model.norm[key].float())
           for key in I.KEYS):
        raise ValueError(f"Untrained normalization differs from trained fit: {path}")
    model.ae.load_state_dict(state["ae_state_dict"], strict=True)
    return model


def _cached_load_opt(seed: int):
    key = (str(I.ROOT), _ACTIVE_ARM, seed)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = (_untrained_load_opt(seed) if _ACTIVE_ARM == "untrained"
                             else _ORIGINAL_LOAD_OPT(seed))
    return _MODEL_CACHE[key]


def _set_context(folder: Path, plan: dict, digest: str):
    global _ACTIVE_ARM, _ACTIVE_MEMBERS
    _checked(folder / "plan.json", digest)
    _ACTIVE_ARM = plan["arm"]
    _ACTIVE_MEMBERS = plan["members"]
    R.OUT = folder
    F.OUT = folder
    I.ROOT = folder / "members"
    I.load_opt = _cached_load_opt
    torch.set_num_threads(1)


def _finish_saved_response(row: dict, case_folder: Path) -> None:
    frozen = read(case_folder / "freeze.json")
    receipt = frozen["verification"]
    result = read(case_folder / "edited" / "response.json")
    if receipt["thermal_seed"] != 904298 + row["index"]:
        raise ValueError("Thermal seed changed")
    if (not result["valid"] or result["geometry_frames_checked"] != 51
            or result["box_fit_valid_frames"] != 41):
        raise ValueError(f"Invalid saved verification: {result['geometry_first_bad']}")
    for field in ("box", "boundary"):
        value = result[f"p_{field}_fit_10_50"]
        if not np.isfinite(value):
            raise ValueError("Nonfinite measured response")
        row[f"{field}_edited"] = value
        row[f"{field}_reduction"] = row[f"{field}_original"] - value
    row.update(valid=True, stage="complete",
               response_sha256=P.sha(case_folder / "edited" / "response.json"))


def _seal_result(result_path: Path, plan_sha: str) -> dict:
    row = read(result_path)
    lock_path = result_path.with_name("result.lock.json")
    digest = P.sha(result_path)
    if lock_path.exists():
        lock = read(lock_path)
        if lock["sha256"] != digest or lock["plan"] != plan_sha:
            raise ValueError(f"Result seal changed: {result_path}")
    else:
        save(lock_path, {"sha256": digest, "plan": plan_sha, "time": time.time()})
    return row


def _one(original: dict, folder: Path, plan: dict, digest: str) -> dict:
    case = f"{original['source']}_{original['index']:05d}"
    case_folder = folder / case
    result_path = case_folder / "result.json"
    _set_context(folder, plan, digest)
    if result_path.exists():
        row = _seal_result(result_path, digest)
        if row["case"] != case or row["network_sha256"] != original["network_sha256"]:
            raise ValueError(f"Result identity changed: {result_path}")
        if (case_folder / "seal.json").exists():
            _checked(case_folder / "freeze.json", read(case_folder / "seal.json")["sha256"])
        return row
    try:
        if not case_folder.exists():
            row = R.initial(original, plan["members"], digest)
        else:
            row = read(case_folder / "initial.json")
            if row["case"] != case or row["network_sha256"] != original["network_sha256"]:
                raise ValueError("Initial identity changed")
            if row["stage"] == "ready":
                _checked(case_folder / "directions.npz", row["directions"])
        if row["stage"] != "ready":
            save(result_path, row)
            return _seal_result(result_path, digest)
        seal_path = case_folder / "seal.json"
        if seal_path.exists():
            frozen = read(case_folder / "freeze.json")
            seal = read(seal_path)["sha256"]
            _checked(case_folder / "freeze.json", seal)
            if frozen["plan"] != digest or frozen["case"] != case:
                raise ValueError("Sealed design identity changed")
            row = dict(frozen["metrics"], seal=seal, stage="verify")
            if (case_folder / "edited" / "response.json").exists():
                _finish_saved_response(row, case_folder)
            else:
                F.verify(row, case_folder)
            save(result_path, row)
            return _seal_result(result_path, digest)
        R.design(original, plan["members"], digest, row)
        return _seal_result(result_path, digest)
    except Exception as error:
        failure = dict(source=original["source"], index=original["index"],
                       case=case, network_sha256=original["network_sha256"],
                       box_original=original["box_original"],
                       boundary_original=original["boundary_original"],
                       high=original["high"], valid=False, stage="case_error",
                       error=repr(error), traceback=traceback.format_exc())
        case_folder.mkdir(exist_ok=True)
        save(result_path, failure)
        return _seal_result(result_path, digest)


def _archived_rows(folder: Path, archive: dict, digest: str) -> list[dict]:
    source = read(ARCHIVE / "results.json")
    originals = archive["originals"]
    by_case = {row["case"]: row for row in source}
    if len(source) != 71 or len(by_case) != 71:
        raise ValueError("Archived trained ensemble is incomplete")
    rows = []
    for original in originals:
        case = f"{original['source']}_{original['index']:05d}"
        row = by_case[case]
        source_path = ARCHIVE / case / "result.json"
        if row != read(source_path) or row["network_sha256"] != original["network_sha256"]:
            raise ValueError(f"Archived trained case differs: {case}")
        _checked(ARCHIVE / case / "freeze.json", read(ARCHIVE / case / "seal.json")["sha256"])
        rows.append(dict(row, archive=str(source_path), archive_sha256=P.sha(source_path)))
    save(folder / "results.json", rows)
    save(folder / "completed.json", {
        "plan": digest, "archive": P.sha(ARCHIVE / "results.json"),
        "results": P.sha(folder / "results.json"), "total": 71,
        "valid": sum(row["valid"] for row in rows), "time": time.time(),
    })
    return rows


def _run_pair(plans: list[tuple[Path, dict, str]], workers: int) -> dict[str, list[dict]]:
    pair = plans[0][1]["pair"]
    originals = plans[0][1]["originals"]
    archived = {}
    active = []
    for folder, plan, digest in plans:
        if pair == "p0" and plan["arm"] == "trained":
            archived["trained"] = _archived_rows(folder, read(ARCHIVE / "plan.json"), digest)
        else:
            active.append((folder, plan, digest))
    rows = {plan["arm"]: {} for _, plan, _ in active}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        # The two ID200 originals enter first. Subsequent trained/untrained
        # tasks alternate within each original, independent of observed response.
        tasks = {}
        for original in originals:
            for folder, plan, digest in active:
                future = pool.submit(_one, original, folder, plan, digest)
                tasks[future] = (original, plan["arm"])
        for future in as_completed(tasks):
            original, arm = tasks[future]
            case = f"{original['source']}_{original['index']:05d}"
            try:
                row = future.result()
            except Exception as error:
                raise RuntimeError(f"Worker failed outside case recording: {arm}/{case}") from error
            rows[arm][case] = row
            print(time.ctime(), pair, arm, len(rows[arm]), case,
                  row["stage"], row.get("cycles"), row.get("box_edited"),
                  row.get("error"), flush=True)
    for folder, plan, digest in active:
        ordered = [rows[plan["arm"]][f"{original['source']}_{original['index']:05d}"]
                   for original in originals]
        save(folder / "results.json", ordered)
        save(folder / "completed.json", {
            "plan": digest, "results": P.sha(folder / "results.json"),
            "total": len(ordered), "valid": sum(row["valid"] for row in ordered),
            "time": time.time(),
        })
        archived[plan["arm"]] = ordered
    return archived


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", nargs="+", choices=PAIRS, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("Expected 1 to 16 CPU workers")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    protocol, protocol_sha, archive = _protocol()
    originals = archive["originals"]
    for pair in args.pairs:
        plans = [_arm_plan(pair, arm, protocol, protocol_sha, archive, originals)
                 for arm in ARMS]
        completed = _run_pair(plans, args.workers)
        for arm, rows in completed.items():
            print(time.ctime(), pair, arm, "complete",
                  sum(row["valid"] for row in rows), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
