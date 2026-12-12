#!/usr/bin/env python3
"""Matched frozen 20-vs-40 training-count physical-to-latent path study."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "notebooks/results/mini_temperature200_frames500"
OUT = ROOT / "notebooks/results/narrative03_200md/physical_to_latent_20_vs_40"
BOX = ROOT / "notebooks/results/narrative03_200md/orthogonal_rotation/curves.csv"
SELECTION = ROOT / "notebooks/results/narrative03_200md/selection.csv"
OLD_LATENT = BASE / "joint_low/test/low_temperature_latents.csv"
EARLY = ROOT / "notebooks/results/mini_temperature200_bend_scaling/early_curves.csv"
MANIFEST = BASE / "data_manifest.json"
RUNS = {20: BASE / "joint_low", 40: ROOT / "notebooks/results/mini_temperature200_bend_scaling/count40_seed123"}
FRAMES = np.arange(21)
FAMILIES = ("node_low", "stiffness_low")
MODELS = ("physical2", "compression1", "linear_y", "time_template")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bend(path):
    return path - path[0] - FRAMES[:, None] / 20 * (path[-1] - path[0])


def relative(pred, truth):
    norm = np.linalg.norm(truth)
    return float(np.linalg.norm(pred - truth) / norm) if norm > 0 else float("nan")


def exact_boxes():
    boxes = {}
    duplicates = 0
    for row in read(BOX):
        if row["model"] != "orthogonal":
            continue
        family, identity, frame = row["family"], int(row["trajectory_id"]), int(row["frame"])
        if family not in FAMILIES or identity not in range(60, 120) or frame not in FRAMES:
            continue
        minus, plus = float(row["minus_true"]), float(row["plus_true"])
        key = family, identity, frame
        value = ((plus - minus) / 2, (plus + minus) / 2)
        if key in boxes:
            assert boxes[key] == value, f"Conflicting duplicate true strain: {key}"
            duplicates += 1
        else:
            boxes[key] = value
    assert len(boxes) == 2 * 60 * 21, len(boxes)
    return boxes, duplicates


def load_old_latents():
    latents = {}
    for row in read(OLD_LATENT):
        family, identity, frame = row["source"], int(row["trajectory_id"]), int(row["frame"])
        if family in FAMILIES and identity in range(60, 120) and frame in FRAMES:
            key = family, identity, frame
            assert key not in latents, key
            latents[key] = (float(row["z0"]), float(row["z1"]))
    assert len(latents) == 2 * 60 * 21, len(latents)
    return latents


def export_new_latents(manifest):
    frozen = BASE / "code_v6"
    for root in (frozen / "src", ROOT.parent / "MetaForge/src"):
        sys.path.insert(0, str(root))
    from lss.data import normalize_dataset_coordinates, normalize_dataset_edges
    from lss.dynamics.experiment import _load_ae_cache
    from lss.dynamics.training import encode_frame_latent

    torch.set_num_threads(8)
    recipe = json.loads((RUNS[40] / "recipe.json").read_text())
    result = _load_ae_cache(RUNS[40] / "ae.pt", recipe["config"], device="cpu")
    result["ae"].eval()
    params, norm = result["params"], result["normalizers"]
    latents = {}
    for row in read(EARLY):
        family, identity, frame = row["source"], int(row["trajectory_id"]), int(row["frame"])
        if int(row["count"]) == 40 and family == "node_low" and identity in range(60, 120) and frame in FRAMES:
            key = family, identity, frame
            assert key not in latents, key
            latents[key] = (float(row["dz0"]), float(row["dz1"]))
    assert len(latents) == 60 * 21, len(latents)
    trajectory_hashes = {}
    with torch.no_grad():
        for family in ("stiffness_low",):
            for identity in range(60, 120):
                record = manifest["datasets"][family]["records"][identity]
                path = Path(record["trajectory_path"])
                assert int(record["source_index"]) == identity and path.stem == f"network_{identity:05d}"
                digest = sha(path)
                assert digest == record["trajectory_sha256"], path
                trajectory_hashes[f"{family}/{identity}"] = digest
                trajectory = torch.load(path, map_location="cpu", weights_only=False)[:21]
                assert len(trajectory) == 21
                normalize_dataset_edges([trajectory], edge_multiplicity=int(params.get("edge_multiplicity", 1)), edge_vector_dim=int(params.get("edge_vector_dim", 2)))
                normalize_dataset_coordinates([trajectory], mode="position_normalization", pos_dim=2)
                for graph in trajectory:
                    graph.source_name = family
                for frame in FRAMES:
                    z = encode_frame_latent(result["ae"], trajectory, int(frame), pos_dim=2,
                                            node_feature_mode=params["node_feature_mode"], normalizers=norm,
                                            device="cpu").detach().cpu().reshape(-1).numpy()
                    assert z.shape == (2,) and np.isfinite(z).all()
                    latents[family, identity, int(frame)] = tuple(map(float, z))
                if identity % 10 == 9:
                    print(f"exported count40 {family} through {identity}", flush=True)
                del trajectory
    assert len(latents) == 2520
    return latents, trajectory_hashes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("latent40.csv", "per_network.csv", "summary.csv", "heldout_curves.csv", "provenance.json"):
        if (OUT / name).exists():
            raise FileExistsError(OUT / name)
    manifest = json.loads(MANIFEST.read_text())
    boxes, duplicate_count = exact_boxes()
    selected = {(r["source"], int(r["trajectory_id"])) for r in read(SELECTION)}
    assert all(sum(f == family for f, _ in selected) == 5 for family in FAMILIES)
    old = load_old_latents()
    new, trajectory_hashes = export_new_latents(manifest)
    save(OUT / "latent40.csv", [{"source": f, "trajectory_id": i, "frame": t,
                                  "dz0": z[0] - new[f, i, 0][0], "dz1": z[1] - new[f, i, 0][1]}
                                  for (f, i, t), z in sorted(new.items())])
    all_latents = {20: old, 40: new}
    metrics, curves, summaries, coefficients = [], [], [], {}
    for count, latent in all_latents.items():
        coefficients[str(count)] = {}
        for family in FAMILIES:
            strain, dz = {}, {}
            for identity in range(60, 120):
                e = np.array([boxes[family, identity, int(t)] for t in FRAMES])
                z = np.array([latent[family, identity, int(t)] for t in FRAMES])
                assert e.shape == z.shape == (21, 2) and np.isfinite(e).all() and np.isfinite(z).all()
                assert np.max(np.abs(e[0])) < 1e-14
                strain[identity], dz[identity] = e, z - z[0]
            train_e = np.concatenate([strain[i][1:] for i in range(60, 80)])
            train_z = np.concatenate([dz[i][1:] for i in range(60, 80)])
            A = np.linalg.lstsq(train_e, train_z, rcond=None)[0]
            a_only = np.linalg.lstsq(train_e[:, :1], train_z, rcond=None)[0][0]
            template = np.mean(np.stack([bend(dz[i]) / strain[i][-1, 0] for i in range(60, 80)]), axis=0)
            a, b = A
            coefficients[str(count)][family] = {
                "a_epsilon_x": a.tolist(), "b_epsilon_y": b.tolist(), "compression_only_a": a_only.tolist(),
                "direction_cosine": float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)),
                "map_condition_number": float(np.linalg.cond(A)),
                "calibration_strain_condition_number": float(np.linalg.cond(train_e)),
                "calibration_time_template_per_endpoint_epsilon_x": template.tolist(),
            }
            for identity in range(60, 120):
                e, truth = strain[identity], dz[identity]
                linear_e = np.column_stack((e[:, 0], e[-1, 1] * e[:, 0] / e[-1, 0]))
                preds = {"physical2": e @ A, "compression1": e[:, :1] * a_only,
                         "linear_y": linear_e @ A, "time_template": e[-1, 0] * template}
                for model, pred in preds.items():
                    metrics.append({"count": count, "family": family,
                                    "cohort": "calibration20" if identity < 80 else "heldout40",
                                    "trajectory_id": identity, "selected_five_auxetic": int((family, identity) in selected),
                                    "model": model, "full_relative_l2": relative(pred, truth) if model != "time_template" else float("nan"),
                                    "bend_relative_l2": relative(bend(pred) if model != "time_template" else pred, bend(truth)),
                                    "true_bend_norm": float(np.linalg.norm(bend(truth)))})
                    if identity >= 80 and model != "time_template":
                        for t in FRAMES:
                            curves.append({"count": count, "family": family, "trajectory_id": identity,
                                           "model": model, "frame": int(t), "true_dz0": truth[t, 0],
                                           "true_dz1": truth[t, 1], "pred_dz0": pred[t, 0], "pred_dz1": pred[t, 1],
                                           "epsilon_x": e[t, 0], "epsilon_y": e[t, 1]})
            for cohort, ids in (("all40", set(range(80, 120))),
                                ("selected_five", {i for f, i in selected if f == family})):
                for model in MODELS:
                    current = [r for r in metrics if r["count"] == count and r["family"] == family
                               and r["model"] == model and r["trajectory_id"] in ids]
                    assert len(current) == len(ids)
                    full = np.array([r["full_relative_l2"] for r in current])
                    bends = np.array([r["bend_relative_l2"] for r in current])
                    summaries.append({"count": count, "family": family, "cohort": cohort, "model": model,
                                      "median_full_relative_l2": float(np.nanmedian(full)) if model != "time_template" else float("nan"),
                                      "median_bend_relative_l2": float(np.median(bends)),
                                      "valid": int(np.isfinite(bends).sum()), "total": len(ids)})
    save(OUT / "per_network.csv", metrics)
    save(OUT / "heldout_curves.csv", curves)
    save(OUT / "summary.csv", summaries)
    provenance = {
        "question": "Does training on 40 rather than 20 networks per family improve the matched physical-to-latent early-path explanation?",
        "split": {"calibration_ids": [60, 79], "evaluation_ids": [80, 119], "frames": [0, 20],
                  "selected_five_ids": {f: sorted(i for ff, i in selected if ff == f) for f in FAMILIES}},
        "fit": "Family-specific no-intercept pooled OLS Delta z = epsilon_x*a + epsilon_y*b, frames1..20; independently fitted for each frozen model; controls match original notebook06 but use common calibration60..79.",
        "metric": "Per-network full-vector and chord-bend relative L2, then median across networks; time template bend only.",
        "box_definition": "epsilon_x=(plus_true-minus_true)/2; epsilon_y=(plus_true+minus_true)/2, exact box strains in original coordinates; duplicate selected-example rows asserted identical then deduplicated.",
        "box_duplicate_rows_removed": duplicate_count, "checkpoint_sha256": {str(k): sha(v / "ae.pt") for k, v in RUNS.items()},
        "recipe_sha256": {str(k): sha(v / "recipe.json") for k, v in RUNS.items()},
        "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (BOX, SELECTION, OLD_LATENT, EARLY, MANIFEST)},
        "latent40_note": "All latent40.csv values are Delta z from frame zero. Node values reuse the frozen count40 early_curves.csv; stiffness values are newly encoded from direct per-ID trajectory files. Internal analysis also subtracts frame zero from each source path.",
        "trajectory_sha256": trajectory_hashes, "script_sha256": sha(Path(__file__)),
        "job_id": os.environ.get("PBS_JOBID", "local"), "coefficients": coefficients,
        "scope": "Frozen post-fit development diagnostic; exact physical descriptors use observed heldout boxes; no final-test use, retraining, autonomous rollout, per-network scaling, or response-informed fitting.",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
