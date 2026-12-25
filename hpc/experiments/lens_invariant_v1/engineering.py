"""Frozen invariant-AE engineering on six preregistered development originals."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import os
import platform
import shutil
import sys
import time

import numpy as np
import torch

from hpc.experiments.lens_one_target_budget_v1 import run as B
from hpc.experiments.lens_periodic_v1 import run as Q
from lss.engineering.periodic import wrap_move
from .model import load_opt

P, O, V, save, read = B.P, B.O, B.V, B.save, B.read
ROOT = P.ROOT / "notebooks/results/lens_invariant_v1"
ARMS = ("periodic_positions", "periodic_joint", "springs", "fixed_positions")
RULE = """Exploratory ranks 1-3 of both existing high-p development families, one node_low ID70
calibration target, each frozen seed's invariant AE and its native zero-motion latent. All arms
restart from pristine networks. Squared Euclidean latent distance, no response term. Original
cell/topology, .035 mean-rest node step, .70 net node cap, swept periodic geometry, 150 cycles,
one start, Armijo up to 8 halvings. Joint and spring arms redistribute K at ratios .5-2,
fixed total K and .08 step. Springs freeze positions; fixed control freezes original side nodes.
Canonical wrapping for model/export, continuous positions for path checks. Seal all designs
before final LAMMPS, 1e-7 K original seed and 51 unwrapped frames. Box p OLS10-50 primary.
Report every endpoint and paired prior box controls, including failures. No physics feedback."""


def plan(seed):
    base = ROOT / f"s{seed}"
    target_path, ae_path = base / "target.json", base / "ae.pt"
    if not target_path.is_file() or not ae_path.is_file():
        raise FileNotFoundError("Frozen invariant AE and target are required")
    target = read(target_path)
    if target["source"] != "node_low" or target["index"] != 70 or len(target["z"]) != 2:
        raise ValueError("Unexpected invariant calibration target")
    previous_path = Q.OUT / "results.json"
    if not (previous_path.is_file() and (Q.OUT / "completed.json").is_file()):
        raise FileNotFoundError("Completed lens_periodic_v1 comparison is required")
    if read(Q.OUT / "completed.json")["results"] != P.sha(previous_path):
        raise ValueError("Previous periodic summary hash changed")
    previous = {(r["source"], r["index"]): r for r in read(previous_path)}
    prior_jobs = [j for j in read(B.OUT / "plan.json")["inputs"]
                  if j["arm"] == "positions" and j["rank"] <= 3]
    if len(prior_jobs) != 6 or len(previous) != 6:
        raise ValueError("Expected six matched development originals")
    jobs = []
    for j in prior_jobs:
        old = previous[j["source"], j["index"]]
        if not old["valid"] or old["original"] != j["original"]:
            raise ValueError(f"Invalid prior periodic pair {j['source']}/{j['index']}")
        for arm in ARMS:
            jobs.append(dict(j, arm=arm, target=target,
                             prior_periodic_box=old["box_edited"],
                             prior_fixed_box=j["box150"]))
    jobs.sort(key=lambda j: (j["rank"] != 1, j["arm"] != "periodic_positions",
                             j["rank"], j["source"], ARMS.index(j["arm"])))
    out = base / "engineering"
    out.mkdir(exist_ok=False)
    paths = [Path(__file__), Path(sys.modules[load_opt.__module__].__file__), ae_path,
             base / "selected.json", base / "recipe.json", target_path,
             previous_path, B.OUT / "plan.json", Path(B.__file__),
             Path(Q.__file__), Path(P.__file__), Path(O.__file__),
             Path(sys.modules[wrap_move.__module__].__file__),
             Path(sys.modules[O.optimizer.__name__].__file__),
             Path(sys.modules[Q.PeriodicCheck.__module__].__file__)]
    hashes = {}
    for source in paths:
        key = str(source.resolve())
        hashes[key] = P.sha(source)
        # Basenames can repeat (for example, run.py), so retain the source tree.
        copy = out / "snapshot" / source.resolve().relative_to(P.ROOT.parent)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, copy)
        if P.sha(copy) != hashes[key]:
            raise ValueError(f"Snapshot mismatch: {source}")
    save(out / "plan.json", dict(seed=seed, rule=RULE, jobs=jobs, hashes=hashes,
         lammps=P.sha(P.LMP), host=platform.node(), python=sys.executable,
         torch=torch.__version__, workers=6, time=time.time(), pid=os.getpid()))
    seal = P.sha(out / "plan.json")
    save(out / "lock.json", dict(sha256=seal, time=time.time()))
    return out, jobs, seal


def optimize(info, job, folder, seed):
    model = load_opt(seed)
    r = O.graph(info)
    target = torch.as_tensor(job["target"]["z"], dtype=torch.float64)
    ref, lower, cell = (torch.from_numpy(info[k]) for k in ("atoms", "lower", "box"))
    zero = torch.zeros_like(ref)
    k = torch.from_numpy(info["k"])
    one = torch.ones_like(k)
    fixed = torch.from_numpy(info["fixed"]).clone() if job["arm"] == "fixed_positions" else torch.zeros(len(ref), dtype=torch.bool)
    if job["arm"] == "springs":
        fixed.fill_(True)
    lo, hi = (one, one) if job["arm"] in ("periodic_positions", "fixed_positions") else (.5 * one, 2 * one)
    checker = O.guard(info, r) if job["arm"] == "fixed_positions" else Q.guard_for(info, r).check
    calls = 0
    started = time.time()

    def encode(move, ratios):
        wrapped, _ = wrap_move(ref, move, lower, cell)
        return model.latent(r, wrapped, ratios.log())

    def score(move, ratios):
        nonlocal calls
        if torch.is_grad_enabled() and move.requires_grad:
            calls += 1
            if calls == 1 or calls % 25 == 0:
                save(folder / "activity.json", dict(cycle=calls, seconds=time.time()-started))
        return (encode(move, ratios) - target).square().sum()

    with torch.no_grad():
        initial = float(score(zero, one).sqrt())
    search = O.optimizer.search(score, zero, fixed, info["mean_rest"], checker,
                                k, lo, hi, displacement_cap=.7, max_cycles=150,
                                exclude_fixed_stiffness=True)
    move, ratios = search.pop("move"), search.pop("ratios")
    if search["attempts"] != calls or not checker(move, zero):
        raise ValueError("Optimizer trajectory mismatch")
    with torch.no_grad():
        wrapped, images = wrap_move(ref, move, lower, cell)
        if not torch.allclose(wrapped + images * cell, move, atol=1e-12, rtol=0):
            raise ValueError("Image error")
        if (move[fixed] != 0).any() or move.norm(dim=1).max() > .7*info["mean_rest"]+1e-10:
            raise ValueError("Position budget violation")
        if (ratios < lo-1e-12).any() or (ratios > hi+1e-12).any() or abs(float(k@(ratios-one))) > 1e-9:
            raise ValueError("K budget violation")
        z = encode(move, ratios)
        torch.testing.assert_close(z,model.latent(r,move,ratios.log()),atol=1e-10,rtol=1e-10)
        distance = float((z-target).norm())
        if abs(distance**2-search["final_score"]) > 1e-9:
            raise ValueError("Final model score mismatch")
    save(folder / "trace.json", search.pop("history"))
    save(folder / "optimization.json", dict(search, trace=P.sha(folder / "trace.json")))
    return wrapped.numpy(), move.numpy(), ratios.numpy(), images.numpy(), dict(
        initial_distance=initial, distance=distance, z=z.tolist(),
        cycles=search["attempts"], stop=search["stop_reason"],
        wrapped_nodes=int(images.any(1).sum()),
        max_move_fraction=float(move.norm(dim=1).max())/info["mean_rest"],
        changed_springs=int(((ratios-1).abs()>1e-8).sum()))


def export(info, folder, wrapped, ratios, continuous, arm):
    if arm == "fixed_positions" and np.any(wrapped[info["fixed"]] != 0):
        raise ValueError("Frozen side moved")
    details = dict(info, fixed=np.zeros_like(info["fixed"]),
                   pairs=[tuple(map(int, pair)) for pair in info["pairs"]])
    receipt = P.export(details, folder, wrapped, np.log(ratios))
    lines = (folder / "network.lmp").read_text().splitlines()
    actual = np.asarray([lines[info["atom_locations"][i]].split()[4:6]
                         for i in range(len(wrapped))], dtype=float)
    if np.max(abs(actual-(info["atoms"]+wrapped))) > 6e-11:
        raise ValueError("Exported position mismatch")
    # The inherited fixed-width writer can concatenate a type and K when K
    # reaches its field width. Write explicit separators for changed springs.
    for slot, pair in enumerate(details["pairs"]):
        bond_type = info["bonds"][pair]
        line, old_k, old_rest = info["coeff"][bond_type]
        if ratios[slot] != 1 or np.any(wrapped[list(pair)] != 0):
            if np.any(wrapped[list(pair)] != 0):
                vector = actual[pair[1]] - actual[pair[0]]
                vector -= np.round(vector/info["box"])*info["box"]
                rest = float(np.linalg.norm(vector))
            else:
                rest = old_rest
            lines[line] = f"{bond_type} {old_k*ratios[slot]:.10f} {rest:.10f}"
    (folder / "network.lmp").write_text("\n".join(lines)+"\n")
    receipt["network_sha256"] = P.sha(folder / "network.lmp")
    written = np.asarray([float(lines[info["coeff"][info["bonds"][p]][0]].split()[1])
                          for p in details["pairs"]])
    if np.max(abs(written-info["k"]*ratios)) > 5.1e-11 or abs(sum(written)-sum(info["k"])) > len(written)*5.1e-11:
        raise ValueError("Exported spring mismatch")
    from graph_utils import directional_side_indices_from_box
    from types import SimpleNamespace
    lo, hi = info["lower"], info["lower"] + info["box"]
    if not ((actual >= lo) & (actual < hi)).all():
        raise ValueError("Noncanonical serialized coordinates")
    probe = SimpleNamespace(x=torch.from_numpy(actual), box=dict(x1=lo[0], x2=hi[0], y1=lo[1], y2=hi[1]))
    sides = directional_side_indices_from_box(probe, quantile=.1)
    script = folder / "in.compression"
    text = script.read_text()
    if text.count("id type x y z vx") != 1:
        raise ValueError("Unexpected LAMMPS dump columns")
    script.write_text(text.replace("id type x y z vx", "id type x y z xu yu vx"))
    receipt["script_sha256"] = P.sha(script)
    receipt.update(P.verification_info(info))
    receipt.update(atoms=actual.tolist(), sides={key: value.tolist() for key,value in sides.items()})
    return receipt


def work(job, seal, out, seed):
    case = f"{job['source']}_{job['index']:05d}_{job['arm']}"
    folder = Path(out) / case
    folder.mkdir()
    row = dict(job, case=case, valid=False, stage="prepare")
    try:
        if seal != P.sha(Path(out) / "plan.json"):
            raise ValueError("Plan seal changed")
        info, prior = V.prepare(job["rank"], job["source"])
        if any(job[key] != value for key,value in prior.items()) or job["original"] != info["original_sha256"]:
            raise ValueError("Original identity changed")
        row["stage"] = "optimize"
        wrapped, continuous, ratios, images, metrics = optimize(info, job, folder, seed)
        row.update(metrics)
        row["stage"] = "export"
        receipt = export(info, folder / "edited", wrapped, ratios, continuous, job["arm"])
        save(folder / "freeze.json", dict(plan=seal, case=case, verification=receipt,
             continuous_move=continuous.tolist(), images=images.tolist(), ratios=ratios.tolist(),
             optimization=P.sha(folder / "optimization.json")))
        digest = P.sha(folder / "freeze.json")
        save(folder / "seal.json", dict(sha256=digest, time=time.time()))
        row.update(seal=digest, stage="verify")
        if P.sha(folder / "freeze.json") != digest:
            raise ValueError("Design seal changed")
        result = P.verify(folder / "edited", receipt)
        save(folder / "edited/response.json", result)
        if not result["valid"] or result["geometry_frames_checked"] != 51 or result["box_fit_valid_frames"] != 41:
            raise ValueError(f"Invalid physical response: {result['geometry_first_bad']}")
        row.update(valid=True, stage="complete", box_edited=result["p_box_fit_10_50"],
                   box_reduction=job["box_original"]-result["p_box_fit_10_50"],
                   boundary_edited=result["p_boundary_fit_10_50"],
                   extra_vs_prior_periodic=job["prior_periodic_box"]-result["p_box_fit_10_50"],
                   extra_vs_prior_fixed=job["prior_fixed_box"]-result["p_box_fit_10_50"])
    except B.ERRORS as error:
        row.update(error=repr(error))
    save(folder / "result.json", row)
    return row


def main(seed):
    os.nice(12)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out, jobs, seal = plan(seed)
    rows = []
    with ProcessPoolExecutor(6, mp_context=get_context("fork")) as pool:
        pending = [pool.submit(work, job, seal, out, seed) for job in jobs]
        for task in as_completed(pending):
            row = task.result()
            rows.append(row)
            save(out / "results.json", rows)
            print(time.ctime(), row["case"], row.get("box_edited"), row.get("error"), flush=True)
    if len(rows) != 24:
        raise ValueError("Incomplete engineering matrix")
    summary = {}
    for source in V.SOURCES:
        for arm in ARMS:
            group = [r for r in rows if r["source"] == source and r["arm"] == arm]
            good = [r for r in group if r["valid"]]
            summary[f"{source}_{arm}"] = dict(valid=len(good), total=len(group),
                failed=[r["index"] for r in group if not r["valid"]],
                mean_box_reduction=float(np.mean([r["box_reduction"] for r in good])) if good else None,
                lower=sum(r["box_reduction"] > 0 for r in good),
                negative=sum(r["box_edited"] < 0 for r in good))
    save(out / "summary.json", summary)
    save(out / "completed.json", dict(results=P.sha(out / "results.json"),
         summary=P.sha(out / "summary.json"), time=time.time()))
    with (P.ROOT / "notebooks/latent_space/experiment_results_index.md").open("a") as handle:
        print(f"\nlens_invariant_v1 seed {seed} engineering complete: "
              f"[all endpoints](../results/lens_invariant_v1/s{seed}/engineering/results.json), "
              f"[summary](../results/lens_invariant_v1/s{seed}/engineering/summary.json). "
              "Box p OLS10-50 primary; three development ranks per family, four arms, all endpoints reported.", file=handle)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m hpc.experiments.lens_invariant_v1.engineering SEED")
    main(int(sys.argv[1]))
