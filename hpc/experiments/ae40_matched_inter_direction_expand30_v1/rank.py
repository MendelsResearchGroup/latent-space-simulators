"""Rank independent fixed-K node gradients of target-matched latent directions."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / "hpc/experiments/mini_temperature200_ae40_node_geometry"
JOINT = ROOT / "hpc/experiments/mini_temperature200_ae40_node_joint10"
FIXED = ROOT / "hpc/experiments/mini_temperature200_ae40_node_fixedk40"
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"),
                str(ROOT / "tools/analysis"),
                str(ROOT / "hpc/experiments/mini_temperature200_frames500"),
                str(PRIOR), str(JOINT), str(FIXED), str(Path(__file__).parent)]
import rank_nodes as old
from independent_route import latent
from source_independent import read_network
from hpc.experiments.ae40_matched_inter_direction_v1.calibration import interpolate

OUT = ROOT / "notebooks/results/ae40_matched_inter_direction_expand30_v1"
CAL_OUT = ROOT / "notebooks/results/ae40_matched_inter_direction_v1"
IDS = tuple(range(90, 120))
CAL = tuple(range(60, 80))
FRAMES = (1, 5, 10, 20, 50)


def load_calibration() -> tuple[dict, dict[str, np.ndarray]]:
    path = CAL_OUT / "calibration.json"
    calibration = json.loads(path.read_text())
    expected = {"calibration_ids": list(CAL), "frames": list(FRAMES),
                "source": "node_low", "model_seed": 123,
                "model_sha256": old.sha(old.MODEL / "ae.pt"),
                "model_recipe_sha256": old.sha(old.MODEL / "recipe.json"),
                "manifest_sha256": old.sha(old.MANIFEST),
                "protocol_sha256": old.sha(ROOT / "hpc/experiments/ae40_matched_inter_direction_v1/protocol.json"),
                "calibration_paths_npz_sha256": old.sha(CAL_OUT / "calibration_paths.npz"),
                "calibration_paths_csv_sha256": old.sha(CAL_OUT / "calibration_paths.csv"),
                "calibration_script_sha256": old.sha(ROOT / "hpc/experiments/ae40_matched_inter_direction_v1/calibration.py")}
    if any(calibration[key] != value for key, value in expected.items()):
        raise ValueError("Calibration identity/hash mismatch")
    with np.load(CAL_OUT / "calibration_paths.npz") as saved:
        paths = {name: saved[name] for name in ("ids", "p", "progress", "z")}
    if (paths["ids"].tolist() != list(CAL) or paths["p"].shape != (20,) or
        paths["progress"].shape != (20, 51) or paths["z"].shape[0:2] != (20, 51) or
        not np.isfinite(paths["z"]).all()):
        raise ValueError("Calibration path shape/content mismatch")
    ordered = sorted(CAL, key=lambda i: (float(paths["p"][i - CAL[0]]), i))
    if calibration["low_ids"] != ordered[:5] or calibration["high_ids"] != ordered[-5:]:
        raise ValueError("Calibration groups mismatch")
    return calibration, paths


def target_directions(calibration: dict, paths: dict[str, np.ndarray],
                      target_progress: dict[str, float]) -> tuple[dict, dict, dict, dict]:
    directions, low_means, high_means, separations = {}, {}, {}, {}
    for frame in FRAMES:
        key = str(frame)
        c = target_progress[key]
        def group_mean(group: list[int]) -> np.ndarray:
            return np.mean([interpolate(paths["progress"][i - CAL[0]],
                                        paths["z"][i - CAL[0]], c) for i in group], axis=0)
        low = group_mean(calibration["low_ids"])
        high = group_mean(calibration["high_ids"])
        difference = high - low
        magnitude = float(np.linalg.norm(difference))
        if not math.isfinite(magnitude) or magnitude <= 0:
            raise ValueError(f"Undefined target-specific matched direction frame {frame}")
        directions[key] = (difference / magnitude).tolist()
        low_means[key] = low.tolist(); high_means[key] = high.tolist()
        separations[key] = magnitude
    return directions, low_means, high_means, separations


def load_rank_inputs(index: int) -> tuple[dict, dict, list]:
    """Load the raw fixed-K source and float64 frozen AE for ranking or edit scoring."""
    if index not in IDS:
        raise ValueError(f"Out-of-scope development original {index}")
    torch.set_num_threads(4)
    manifest = json.loads(old.MANIFEST.read_text())
    if index not in manifest["split"]["heldout_development"]:
        raise ValueError("Target outside development split")
    info = read_network(index, manifest)
    recipe = json.loads((old.MODEL / "recipe.json").read_text())
    bundle = old._load_ae_cache(old.MODEL / "ae.pt", recipe["config"], device="cpu")
    if (bundle["params"]["edge_mode"], bundle["params"]["node_feature_mode"]) != ("compact_stored", "normalized_delta"):
        raise ValueError("Unexpected frozen AE route")
    bundle["ae"].eval().double()
    for parameter in bundle["ae"].parameters():
        parameter.requires_grad_(False)
    bundle["normalizers"] = {key: value.double() if isinstance(value, torch.Tensor) else value
                              for key, value in bundle["normalizers"].items()}
    sim = old.load_one(bundle, manifest, "node_low", index)[:51]
    if len(sim) != 51 or [int(graph.time) for graph in sim] != list(range(0, 10001, 200)):
        raise ValueError("Expected exact original 51-frame cadence")
    return info, bundle, sim


def score_edit(bundle: dict, sim: list, atoms: np.ndarray, delta_pos: torch.Tensor,
               directions: dict[str, list[float]]) -> torch.Tensor:
    """Mean frozen d_f · z_edited(f), with physical K held fixed."""
    delta_pos = torch.as_tensor(delta_pos, dtype=torch.float64)
    delta_k = torch.zeros(sim[0].edge_index.shape[1], dtype=torch.float64)
    return torch.stack([latent(bundle, sim, atoms, delta_pos, delta_k, frame).dot(
        torch.as_tensor(directions[str(frame)], dtype=torch.float64).detach())
                        for frame in FRAMES]).mean()


def fd_ladder(bundle: dict, sim: list, atoms: np.ndarray, directions: dict,
              node: int, gradient: torch.Tensor, mean_rest: float) -> list[dict]:
    direction = gradient[node] / gradient[node].norm()
    analytic = float(gradient[node].dot(direction))
    ladder = []
    for fraction in (.001, .002, .005):
        epsilon = fraction * mean_rest
        positive = torch.zeros_like(gradient); negative = torch.zeros_like(gradient)
        positive[node] = epsilon * direction; negative[node] = -epsilon * direction
        numeric = float((score_edit(bundle, sim, atoms, positive, directions) -
                         score_edit(bundle, sim, atoms, negative, directions)) / (2 * epsilon))
        ladder.append({"epsilon": epsilon, "analytic": analytic, "numeric": numeric,
                       "within_tolerance": abs(numeric - analytic) <= max(1e-4, .05 * abs(analytic))})
    if sum(row["within_tolerance"] for row in ladder) < 2:
        raise ValueError(f"Exact Q finite-difference ladder failed at node {node}: {ladder}")
    return ladder


def main(index: int) -> None:
    target = OUT / "stage1" / f"network_{index:05d}"
    if target.exists():
        raise FileExistsError(target)
    calibration, paths = load_calibration()
    info, bundle, sim = load_rank_inputs(index)
    lx = np.asarray([graph.box.x2 - graph.box.x1 for graph in sim], dtype=np.float64)
    progress = 1.0 - lx / lx[0]
    if np.any(np.diff(progress) < -1e-9):
        raise ValueError("Target original axial box progress is not monotone")
    target_progress = {str(frame): float(progress[frame]) for frame in FRAMES}
    directions, low_means, high_means, separations = target_directions(calibration, paths, target_progress)
    atoms = info["atoms"]
    zero = torch.zeros((len(atoms), 2), dtype=torch.float64)
    delta_k = torch.zeros(sim[0].edge_index.shape[1], dtype=torch.float64)
    parity = {}
    for frame in (0,) + FRAMES:
        measured = latent(bundle, sim, atoms, zero, delta_k, frame).detach()
        reference = old.standard(bundle, sim, frame)
        bundle["ae"].double()
        parity[str(frame)] = float((measured - reference).abs().max())
    if max(parity.values()) > 1e-5:
        raise ValueError(f"Zero-edit AE parity failed: {parity}")
    delta = zero.requires_grad_(True)
    frame_gradients = []
    for frame in FRAMES:
        d = torch.as_tensor(directions[str(frame)], dtype=torch.float64).detach()
        score = latent(bundle, sim, atoms, delta, delta_k, frame).dot(d)
        frame_gradients.append(torch.autograd.grad(score, delta)[0].detach())
    gradients = torch.stack(frame_gradients)
    signed = gradients.mean(dim=0)
    magnitude = gradients.norm(dim=2).mean(dim=0)
    fixed = info["fixed"].detach().cpu().numpy().astype(bool)
    movable = np.flatnonzero(~fixed).tolist()
    count = math.ceil(.05 * len(movable))
    selected = sorted(movable, key=lambda node: (-float(magnitude[node]), node))[:count]
    if not selected or not torch.isfinite(signed).all() or any(float(signed[node].norm()) <= 0 for node in selected):
        raise ValueError("Undefined selected node gradients")
    physical_rest = np.asarray([value[2] for value in info["coeff"].values()], dtype=np.float64)
    mean_rest = float(physical_rest.mean())
    ladder = fd_ladder(bundle, sim, atoms, directions, selected[0], signed, mean_rest)
    rows = [{"item_id": node, "fixed": bool(fixed[node]), "selected": node in selected,
             "score": float(magnitude[node]), "signed_gradient_x": float(signed[node, 0]),
             "signed_gradient_y": float(signed[node, 1]),
             **{f"frame{frame}_gradient_magnitude": float(gradients[j, node].norm())
                for j, frame in enumerate(FRAMES)}} for node in range(len(atoms))]
    target.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(target / "node_gradients.csv", index=False)
    old.dump(target / "selection.json", {
        "trajectory_id": index, "source": "node_low", "model_seed": 123,
        "frames": list(FRAMES), "calibration_ids": list(CAL),
        "low_ids": calibration["low_ids"], "high_ids": calibration["high_ids"],
        "target_progress": target_progress, "directions": directions,
        "interpolated_low_mean": low_means, "interpolated_high_mean": high_means,
        "diagnostic_group_separation": separations,
        "fixed_node_ids": np.flatnonzero(fixed).tolist(), "nodes_total": len(atoms),
        "movable_count": len(movable), "top_count": {"node": count},
        "selected_item_ids": {"node": selected},
        "mean_original_rest_length": mean_rest,
        "original_k_rest_max_abs_from_one": info["original_w_max_abs_from_one"],
        "zero_edit_parity": parity,
        "finite_difference": {"node": {"item_id": selected[0], "ladder": ladder}},
        "objective": "Q(delta)=mean over frames of fixed target-specific d_f dot observed-motion-conditioned z_edited(f)",
        "ranking": "mean per-frame node gradient norm; signed edit vector is mean per-frame gradient",
        "gradient_route": "independent delta_positions; delta_K=0; physical K fixed; reference and observed positions shifted together",
        "model_sha256": old.sha(old.MODEL / "ae.pt"),
        "model_recipe_sha256": old.sha(old.MODEL / "recipe.json"),
        "manifest_sha256": old.sha(old.MANIFEST),
        "protocol_sha256": old.sha(Path(__file__).with_name("protocol.json")),
        "trajectory_sha256": info["record"]["trajectory_sha256"],
        "network_sha256": old.sha(info["network"]),
        "calibration_sha256": old.sha(CAL_OUT / "calibration.json"),
        "calibration_paths_npz_sha256": old.sha(CAL_OUT / "calibration_paths.npz"),
        "node_gradients_sha256": old.sha(target / "node_gradients.csv"),
        "script_sha256": old.sha(Path(__file__)),
        "anchored_route_sha256": old.sha(JOINT / "independent_route.py"),
        "precision_packer_sha256": old.sha(JOINT / "precision_packer.py"),
        "source_reader_sha256": old.sha(FIXED / "source_independent.py"),
        "job_id": os.environ.get("PBS_JOBID")})
    print(json.dumps({"index": index, "selected": selected, "zero_edit_parity": parity,
                      "finite_difference": ladder}, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    main(parser.parse_args().index)
