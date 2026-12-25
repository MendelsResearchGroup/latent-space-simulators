"""Small AE-only, block-sealed physical engineering pilot.

Run one subprocess per seed and stage:
    python -m hpc.experiments.lens_edge_v1.pilot 123 first
    python -m hpc.experiments.lens_edge_v1.pilot 123 rest
Both unmasked model arms are sealed together before physical verification.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from hpc.experiments.lens_dense_v1 import collect as dense
from hpc.experiments.lens_roll40_k_v1 import pipeline as prior
from hpc.experiments.lens_wide_v1 import design as wide
from lss.engineering import spring_steps
from . import api

C = wide.C
ROOT = C.ROOT
CODE = Path(__file__).resolve().parent
P = json.loads((CODE / "pilot_protocol.json").read_text())
OUT = ROOT / "notebooks/results/lens_edge_v1/pilot"
MOTION = ROOT / "notebooks/results/lens_motion_k_v1/s123/freeze.json"
LABELS = ("x6", "k_forward", "k_reverse")


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    C.dump(Path(path), value)


def code_hashes():
    files = [CODE / name for name in ("pilot.py", "pilot_protocol.json", "api.py", "protocol.json")]
    files += [Path(wide.__file__), Path(wide.geometry.__file__), Path(wide.physical.__file__),
              Path(C.__file__), Path(spring_steps.__file__)]
    return {str(path.relative_to(ROOT)): C.sha(path) for path in files}


def identities(stage):
    start, stop = P["stages"][stage]
    return [(source, i) for source in P["families"] for i in range(start, stop + 1)]


def calibration():
    if C.sha(MOTION) != "c8a43e88a05b87d43fbbb530437f8ac4701ebd567c2eae730c3eee9529259511":
        raise ValueError("Calibration cohort changed")
    frozen = read(MOTION)
    groups = frozen["calibration"]["stiffness_low"]["low"] + frozen["calibration"]["stiffness_low"]["high"]
    if len(groups) != 10 or len(set(groups)) != 10:
        raise ValueError("Invalid five-by-five calibration groups")
    chosen = {}
    for sim in C.J.load_split("forty", "calibration"):
        index = int(sim[0].source_sim_id)
        if sim[0].source_dataset.startswith("mini_node") and index in (70, 73):
            chosen["node", index] = [sim[0]]
        if sim[0].source_dataset.startswith("mini_stiff") and index in groups:
            chosen["stiffness", index] = [sim[0], sim[50]]
    if len(chosen) != 12:
        raise ValueError("Calibration graphs missing")
    return frozen, groups, chosen


@lru_cache(maxsize=8)
def model(seed, arm):
    ae, norm, receipt = api.load(seed, arm)
    ae = ae.double().eval().requires_grad_(False)
    norm = {key: value.double() for key, value in norm.items()}
    bundle = dict(ae=ae, normalizers=norm,
                  params=dict(node_feature_mode="normalized_delta", edge_mode="compact_stored"))
    if receipt["masked_training"] is not False:
        raise ValueError("Pilot requires an unmasked AE")
    return bundle, receipt


def directions(seed, arm, groups, chosen):
    pair = model(seed, arm)

    def point(family, index, frame):
        info = prior.motion.G.info_for(family + "_low", index, {index: chosen[family, index]})
        return C.conditional_latent(info, torch.zeros(info["atoms"].shape, dtype=torch.float64), frame)

    with patch.object(C, "model_bundle", return_value=pair), torch.no_grad():
        initial = point("node", 70, 0) - point("node", 73, 0)
        late = torch.stack([point("stiffness", i, 1) for i in groups])
        motion = late[5:].mean(0) - late[:5].mean(0)
    if (not torch.isfinite(torch.stack((initial, motion))).all() or
            initial.norm() <= 0 or motion.norm() <= 0):
        raise ValueError("Degenerate calibration direction")
    return initial / initial.norm(), motion / motion.norm()


def original(source, index, frozen):
    name = f"{source}_{index:05d}"
    record = frozen["networks"][name]
    info = wide.physical.read_network(source, index)
    if (wide.physical.verification_info(info) != record["verification"] or
            info["source_network_sha256"] != record["original"]):
        raise ValueError(f"Original network changed: {name}")
    info["sim"] = [info["sim"][0], info["sim"][50]]
    return info, record


def _design_one(seed, arm, source, index, stage, d0, d50):
    frozen = read(MOTION)
    info, record = original(source, index, frozen)
    pair = model(seed, arm)
    name = f"{source}_{index:05d}"
    folder = OUT / f"s{seed}" / stage
    x = np.zeros_like(info["atoms"])
    k = torch.tensor(info["k"], dtype=torch.float64)
    free = np.flatnonzero(~info["fixed"])
    if not len(free):
        raise ValueError(f"No free nodes: {name}")
    rows = []
    with patch.object(C, "model_bundle", return_value=pair):
        # Initial-position path: original start, all free sites, exactly six updates.
        attempts, scores = [], []
        failed = False
        for step in range(1, 7):
            xt = torch.from_numpy(x).requires_grad_()
            score = -C.conditional_latent(info, xt, 0).dot(d0)
            gx = torch.autograd.grad(score, xt)[0]
            if not torch.isfinite(score) or not torch.isfinite(gx).all():
                raise ValueError(f"Nonfinite x gradient {name}/{step}")
            scores.append(float(score.detach()))
            gradient = -gx.detach().numpy()
            amount = np.linalg.norm(gradient[free], axis=1).max()
            move = np.zeros_like(x)
            if amount > 0:
                move[free] = gradient[free] * (.05 * info["mean_rest"] / amount)
                new, log = wide.geometry.advance(info, x, move, "standard")
                attempts.append(log)
                if log["success"]:
                    if np.linalg.norm(new - x, axis=1).max() > .05 * info["mean_rest"] * (1 + 1e-9):
                        raise ValueError("X step budget exceeded")
                    x = new
                else:
                    failed = True
                    break
        label = f"{arm}_{name}_x6"
        row = dict(arm=arm, source=source, index=index, name=name, edit="x6", label=label,
                   selected_nodes=free.tolist(), attempts=attempts, scores=scores,
                   delta=x.tolist(), k=k.tolist(), verification=record["verification"])
        if failed:
            row.update(status="geometry_failed", failure=f"blocked at step {step}")
        else:
            if np.any(x[info["fixed"]]) or np.any(k.numpy() != info["k"]):
                raise ValueError("X edit changed boundary or K")
            row.update(status="frozen", **wide.export(folder / "physics" / label, info, x, k.numpy()))
        rows.append(row)

        # Both observed-motion K directions use the same original gradient.
        zero = torch.zeros(info["atoms"].shape, dtype=torch.float64)
        original_k = torch.tensor(info["k"], dtype=torch.float64, requires_grad=True)
        dk = original_k - info["sim"][0].reference_context_edge_attr[:, 3].double()
        score = (C.conditional_latent(info, zero, 1, dk) -
                 C.conditional_latent(info, zero, 0, dk)).dot(d50)
        gk = torch.autograd.grad(score, original_k)[0]
        if not torch.isfinite(score) or not torch.isfinite(gk).all():
            raise ValueError(f"Nonfinite K gradient {name}")
        radius = .005 * float(original_k.mean())
        for sign, edit in ((-1, "k_forward"), (1, "k_reverse")):
            changed = spring_steps.projected_step(original_k.detach(), sign * gk.detach(), radius)
            if (changed < 0).any() or not torch.isfinite(changed).all():
                raise ValueError("Invalid K projection")
            label = f"{arm}_{name}_{edit}"
            row = dict(arm=arm, source=source, index=index, name=name, edit=edit, label=label,
                       score=float(score.detach()), gradient=gk.detach().tolist(),
                       delta=np.zeros_like(x).tolist(), k=changed.tolist(),
                       verification=record["verification"], status="frozen")
            row.update(wide.export(folder / "physics" / label, info, np.zeros_like(x), changed.numpy()))
            rows.append(row)
    return rows


def _verify(row, folder, digest):
    label = row["label"]
    info = dict(row["verification"], network_sha256=row["graph"], script_sha256=row["script"])
    try:
        result = wide.physical.verify(folder / "physics" / label, info)
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        result = dict(status="failed", valid=False, error=f"{type(exc).__name__}: {exc}",
                      network_sha256=row["graph"], script_sha256=row["script"])
    result.update(label=label, freeze=digest)
    dump(folder / "results" / f"{label}.json", result)
    return result


def freeze(seed, stage, pool):
    folder = OUT / f"s{seed}" / stage
    frozen_path = folder / "freeze.json"
    if frozen_path.exists():
        receipt = read(frozen_path)
        if (read(folder / "seal.json")["sha256"] != C.sha(frozen_path) or
                receipt["seed"] != seed or receipt["stage"] != stage or
                receipt["code"] != code_hashes() or receipt["calibration_sha256"] != C.sha(MOTION) or
                receipt["lammps_sha256"] != C.sha(C.LMP) or
                receipt["models"] != {arm: model(seed, arm)[1] for arm in P["model_arms"]}):
            raise ValueError("Pilot freeze changed")
        return receipt
    calibration_record, groups, chosen = calibration()
    fits = {arm: model(seed, arm) for arm in P["model_arms"]}
    axes = {arm: directions(seed, arm, groups, chosen) for arm in P["model_arms"]}
    for arm in P["model_arms"]:
        if len(axes[arm][0]) != 2 or len(axes[arm][1]) != 2:
            raise ValueError("Expected 2D axes")
    jobs, batches = {}, {}
    for arm in P["model_arms"]:
        d0, d50 = axes[arm]
        for source, index in identities(stage):
            key = f"{arm}_{source}_{index:05d}"
            saved = folder / "designs" / f"{key}.json"
            if saved.exists():
                batches[key] = read(saved)
            else:
                jobs[pool.submit(_design_one, seed, arm, source, index, stage, d0, d50)] = (key, saved)
    for future in as_completed(jobs):
        key, saved = jobs[future]
        batches[key] = future.result()
        dump(saved, batches[key])
    rows = [row for key in sorted(batches) for row in batches[key]]
    expected = {f"{arm}_{source}_{index:05d}_{edit}" for arm in P["model_arms"]
                for source, index in identities(stage) for edit in LABELS}
    if len(rows) != len(expected) or {row["label"] for row in rows} != expected:
        raise ValueError("Incomplete pilot designs")
    receipt = dict(job=P["job"], seed=seed, stage=stage, identities=identities(stage),
                   models={arm: fits[arm][1] for arm in P["model_arms"]},
                   axes={arm: dict(d0=axes[arm][0].tolist(), d50=axes[arm][1].tolist())
                         for arm in P["model_arms"]},
                   calibration_groups=groups, calibration_sha256=C.sha(MOTION),
                   code=code_hashes(),
                   lammps_sha256=C.sha(C.LMP), host=platform.node(), environment=sys.executable,
                   workers=P["workers"], designs=rows, sealed_at=time.time())
    dump(frozen_path, receipt)
    dump(folder / "seal.json", dict(sha256=C.sha(frozen_path), time=time.time()))
    print(f"Sealed {len(rows)} designs for seed {seed} {stage}: {C.sha(frozen_path)}", flush=True)
    return receipt


def verify(seed, stage, pool, receipt):
    folder = OUT / f"s{seed}" / stage
    digest = C.sha(folder / "freeze.json")
    if (digest != read(folder / "seal.json")["sha256"] or
            C.sha(C.LMP) != receipt["lammps_sha256"]):
        raise ValueError("Pilot verification inputs changed")
    jobs, results = {}, []
    for row in receipt["designs"]:
        if row["status"] != "frozen":
            continue
        label = row["label"]
        C.J.checked(folder / "physics" / label / "network.lmp", row["graph"])
        C.J.checked(folder / "physics" / label / "in.compression", row["script"])
        dest = folder / "results" / f"{label}.json"
        if dest.exists():
            result = read(dest)
            if (result["freeze"] != digest or result["network_sha256"] != row["graph"] or
                    result["script_sha256"] != row["script"]):
                raise ValueError(f"Changed result {dest}")
            results.append(result)
        else:
            jobs[pool.submit(_verify, row, folder, digest)] = label
    for future in as_completed(jobs):
        results.append(future.result())
        if len(results) % 10 == 0:
            print(f"Verified {len(results)}/{sum(r['status'] == 'frozen' for r in receipt['designs'])} "
                  f"seed {seed} {stage}", flush=True)
    dump(folder / "verification.json", dict(freeze=digest, host=platform.node(),
         environment=sys.executable, lammps_sha256=receipt["lammps_sha256"],
         total=len(results), valid=sum(r["valid"] is True for r in results),
         rows=sorted(results, key=lambda r: r["label"]), completed_at=time.time()))


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(seed, stage):
    folder = OUT / f"s{seed}" / stage
    frozen, verified = read(folder / "freeze.json"), read(folder / "verification.json")
    digest = C.sha(folder / "freeze.json")
    if (read(folder / "seal.json")["sha256"] != digest or verified["freeze"] != digest or
            verified["total"] != len(verified["rows"]) or
            verified["valid"] != sum(r["valid"] is True for r in verified["rows"])):
        raise ValueError("Pilot verification mismatch")
    baselines = {(name, arm): row for (name, arm), row in dense.parent_rows().items()}
    physical = {row["label"]: row for row in verified["rows"]}
    if (len(physical) != len(verified["rows"]) or
            set(physical) != {d["label"] for d in frozen["designs"] if d["status"] == "frozen"}):
        raise ValueError("Incomplete pilot physical results")
    rows = []
    for d in frozen["designs"]:
        result = physical.get(d["label"])
        valid = result is not None and result["valid"] is True
        if result is not None:
            if (result["freeze"] != digest or result["network_sha256"] != d["graph"] or
                    result["script_sha256"] != d["script"]):
                raise ValueError(f"Physical hash mismatch {d['label']}")
            if valid and (result["status"] != "completed" or result["geometry_valid"] is not True or
                          result["geometry_frames_checked"] != 51 or
                          result["frames_valid"] != result["frames_total"] or result["frames_total"] != 51):
                raise ValueError(f"Invalid physical geometry {d['label']}")
        base = baselines[d["name"], "f100"]
        row = dict(seed=seed, stage=stage, arm=d["arm"], source=d["source"], index=d["index"],
                   name=d["name"], edit=d["edit"], label=d["label"], valid=valid,
                   status="completed" if valid else d["status"] if result is None else "physical_failed",
                   error="" if valid else d.get("failure", "geometry_failed") if result is None else
                   result.get("error", result.get("geometry_first_bad", result["status"])),
                   graph_sha256=d.get("graph"), script_sha256=d.get("script"),
                   trajectory_sha256=result.get("trajectory_sha256") if result else None,
                   freeze_sha256=digest)
        for estimator in ("boundary", "box"):
            original_p = float(base[f"{estimator}_original"])
            edited = None
            if valid:
                if (result[f"{estimator}_fit_valid_frames"] != 41 or
                        result[f"{estimator}_fit_total_frames"] != 41):
                    raise ValueError(f"Invalid {estimator} fit {d['label']}")
                edited = float(result[f"p_{estimator}_fit_10_50"])
                if not math.isfinite(edited):
                    raise ValueError("Nonfinite physical p")
            row.update({f"{estimator}_original": original_p,
                        f"{estimator}_edited": edited,
                        f"{estimator}_delta": edited - original_p if valid else None,
                        f"{estimator}_crossing": original_p > 0 > edited if valid else False})
        rows.append(row)
    write_csv(folder / "changes.csv", rows)
    lookup = {(r["arm"], r["source"], int(r["index"]), r["edit"]): r for r in rows}
    paired = []
    for source, index in identities(stage):
        for edit in LABELS:
            edge = lookup["edge", source, index, edit]
            node = lookup["node", source, index, edit]
            both = edge["valid"] and node["valid"]
            paired.append(dict(source=source, index=index, edit=edit, edge_valid=edge["valid"],
                 node_valid=node["valid"], paired_valid=both,
                 edge_delta=edge["boundary_delta"], node_delta=node["boundary_delta"],
                 edge_minus_node=(edge["boundary_delta"] - node["boundary_delta"]) if both else None,
                 edge_status=edge["status"], node_status=node["status"]))
    write_csv(folder / "paired.csv", paired)
    summary = []
    for source in P["families"]:
        for edit in LABELS:
            for arm in P["model_arms"]:
                subset = [r for r in rows if r["source"] == source and r["edit"] == edit and r["arm"] == arm]
                success = [r for r in subset if r["valid"]]
                changes = [r["boundary_delta"] for r in success]
                summary.append(dict(source=source, edit=edit, arm=arm, valid=len(success),
                     planned=len(subset), lower=sum(x < 0 for x in changes),
                     decrease_at_least_0p01=sum(x <= -.01 for x in changes),
                     positive_to_negative=sum(r["boundary_crossing"] for r in success),
                     median_delta=statistics.median(changes) if changes else None,
                     geometry_failed=sum(r["status"] == "geometry_failed" for r in subset),
                     physical_failed=sum(r["status"] == "physical_failed" for r in subset)))
    write_csv(folder / "summary.csv", summary)
    dump(folder / "completion.json", dict(seed=seed, stage=stage, planned=len(rows),
         valid=sum(r["valid"] for r in rows), freeze_sha256=digest,
         verification_sha256=C.sha(folder / "verification.json"),
         changes_sha256=C.sha(folder / "changes.csv"), paired_sha256=C.sha(folder / "paired.csv"),
         summary_sha256=C.sha(folder / "summary.csv"), completed_at=time.time()))
    print(f"{stage} seed {seed}: {sum(r['valid'] for r in rows)}/{len(rows)} valid; "
          f"paired rows {len(paired)}", flush=True)


def main(seed, stage):
    if seed not in P["seeds"] or stage not in P["stages"]:
        raise ValueError("Unknown seed or stage")
    torch.set_num_threads(1)
    folder = OUT / f"s{seed}" / stage
    # `physical.read_network` uses this cache. Populate once in the parent so
    # the four forked workers share the large trajectory tensors copy-on-write.
    calibration()
    C.J.load_split("forty", "evaluation")
    with ProcessPoolExecutor(max_workers=P["workers"], mp_context=mp.get_context("fork")) as pool:
        receipt = freeze(seed, stage, pool)
        if not (folder / "verification.json").exists():
            verify(seed, stage, pool, receipt)
        collect(seed, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("stage", choices=("first", "rest"))
    args = parser.parse_args()
    main(args.seed, args.stage)
