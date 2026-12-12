"""Declare both AE20 calibration methods before fitting either direction."""
from __future__ import annotations

import json
from pathlib import Path

from common import (ARCHIVED, DATA_MANIFEST, EARLY, FRAMES, IDS, MODEL,
                    MODEL_SRC, OUT, PRIOR, ROOT, read, require, sha, write)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if any((OUT / name).exists() for name in
           ("protocol.json", "calibration.json", "frozen_designs.json", "runs")):
        raise FileExistsError("AE20 between-original study already declared or started")
    old = read(PRIOR / "protocol.json")
    prior_summary = read(PRIOR / "summary.json")
    require(old["cohort"]["ordered_ids"] == list(IDS) and
            prior_summary["logical_conditions_physical_valid"] == 54 and
            prior_summary["pairs_valid"] == 24 and
            sha(MODEL) == "9c40cc31e08738276f82dbf58f3d9371d235dbb50b61fef8e391bf817b7aec97",
            "Frozen prior cohort or AE20 checkpoint changed")
    recipe = read(FRAMES / "joint_low/recipe.json")
    complete = read(FRAMES / "joint_low/completed.json")
    require(recipe["seed"] == 123 and recipe["training_ids"] == list(range(20)) and
            recipe["heldout_development_ids"] == list(range(40, 120)) and
            complete["checkpoint_sha256"]["ae"] == sha(MODEL),
            "AE20 training provenance changed")
    network_sources = {}
    for index in IDS:
        key = str(index)
        source = old["inputs"]["selected_original_sources"][key]
        reference = PRIOR / f"networks/{index}/reference.npz"
        baseline_id = f"between_{index}_baseline"
        baseline_dir = PRIOR / "runs" / baseline_id
        baseline_result = read(baseline_dir / "result.json")
        baseline_npz = baseline_dir / "trajectory.npz"
        require(baseline_result["valid"] and
                baseline_result["trajectory_npz_sha256"] == sha(baseline_npz),
                f"Original baseline unavailable: {index}")
        for name, entry in source.items():
            if name in ("cached_graph", "original_network", "original_script"):
                require(sha(entry["path"]) == entry["sha256"],
                        f"Original source changed: {index}/{name}")
        network_sources[key] = {"original": source,
                                "reference": {"path": str(reference), "sha256": sha(reference)},
                                "baseline": {"design_id": baseline_id,
                                             "trajectory_path": str(baseline_npz),
                                             "trajectory_sha256": sha(baseline_npz),
                                             "result_path": str(baseline_dir / "result.json"),
                                             "result_sha256": sha(baseline_dir / "result.json")}}
    write(OUT / "protocol.json", {
        "status": "declared_before_calibration_or_gradients",
        "study": "mini_temperature200_between_initial_ae20",
        "question": "Does a larger frozen AE make calibration-derived initial-latent directions more locally reliable on the same six original networks?",
        "cohort": {"source": "stiffness_low", "ordered_ids": list(IDS),
                   "selection_source": str(PRIOR / "protocol.json"),
                   "selection_rule": old["cohort"]["rule"],
                   "calibration_ids_inclusive": [40, 79],
                   "exposed_evaluation_ids_inclusive": [80, 119],
                   "reserved_final_ids_inclusive": [120, 199],
                   "no_outcome_adaptation": True},
        "model": {"checkpoint": str(MODEL), "checkpoint_sha256": sha(MODEL),
                  "seed": 123, "latent_dim": 2,
                  "training_ids_inclusive": [0, 19],
                  "checkpoint_selection": "previously frozen checkpoint selected without response supervision; no new checkpoint selection"},
        "calibration": {"direction_ids": ["pc1_positive_p", "full_ols_positive_p",
                                           "single_coordinate_positive_p"],
                        "frame": 0, "source": "cached original stiffness_low normalized graph, same frozen model encoder",
                        "physical_response": "archived true normalized boundary strains, separate OLS-intercept fits x/y over frames80..100, p=-slopeY/slopeX",
                        "pc1_positive_p": "SVD PC1 of centered initial z on IDs40..79, oriented so calibration OLS slope of p on PC1 is positive",
                        "full_ols_positive_p": "OLS with intercept of p on centered raw 2D initial z on IDs40..79; unit=coefficient/norm",
                        "single_coordinate_positive_p": "select raw z0/z1 by largest absolute Pearson r with p on calibration IDs40..79 only, tie by coordinate index; orient unit by correlation sign; fit p on centered selected coordinate with intercept",
                        "score_both": "R2, Pearson r, RMSE, valid/total for calibration40..79 and exposed80..119; retain both regardless score"},
        "selection": {"direction_ids": ["pc1_positive_p", "full_ols_positive_p",
                                        "single_coordinate_positive_p"],
                      "originals": 6, "edge_counts": [4, 8],
                      "amplitude_fractions": [0.02, 0.10],
                      "orientations": ["high", "low"],
                      "logical_interventions": 144, "reused_baselines": 6,
                      "ranking": "all original positive physical K by descending absolute d(unit dot frame0 z)/dK, canonical pair tie",
                      "signed_edit": "high follows derivative sign, low opposite; per selected edge magnitude min(a*median_positive_original_K,0.5*original_K)",
                      "finite_difference": "centered selected-union top8 edges, epsilon=min(1e-4*medianK,0.25*K), relative tolerance1e-4",
                      "deduplication": "exact identical network and complete input script only; preserve all logical condition IDs"},
        "physics": {"edit_after_unchanged_equilibration": True,
                    "thermal_seed": "904298 + original trajectory ID, unchanged original script",
                    "dump_precision": "%.17g", "dump_every_md_steps": 200,
                    "frame_range_inclusive": [0, 100],
                    "baseline_reuse": "hash-pinned previous-between unchanged baseline 101 positions/velocities/boxes/steps; no new baseline run",
                    "no_verification_feedback": True},
        "metrics": {"primary": "physical pfit80..100 original fixed sides, each condition frame0 normalized widths/heights",
                    "secondary": "extra nonaffine q and cosine frames1..100 versus same-network baseline and original path",
                    "validity": "101/101 geometry, common frame0 positions/velocities/box, same axial loading",
                    "ae": "teacher-forced geometry-only reconstructed physical positions and pfit80..100, source-wise and per-original R2 valid/total; save decoded positions; no autonomous rollout"},
        "resources": {"queue": "mendels_q", "place": "free:shared", "cpus": 4,
                      "memory_gb": 4, "walltime": "00:30:00", "max_workers": 4,
                      "threads_per_lammps": 1},
        "inputs": network_sources,
        "source_hashes": {"archived_true_boundary_strains": sha(ARCHIVED),
                          "data_manifest": sha(DATA_MANIFEST),
                          "ae20_training_recipe": sha(FRAMES / "joint_low/recipe.json"),
                          "ae20_training_complete": sha(FRAMES / "joint_low/completed.json"),
                          "prior_between_protocol": sha(PRIOR / "protocol.json"),
                          "prior_between_summary": sha(PRIOR / "summary.json"),
                          "prior_between_frozen_designs": sha(PRIOR / "frozen_designs.json"),
                          "prior_physical_runner": sha(EARLY / "code_snapshot/run.py"),
                          "prior_physical_helper": sha(EARLY / "code_snapshot/prepare_rc_physical.py"),
                          "model_helper_latent": sha(MODEL_SRC / "lss/engineering/latent_direction.py"),
                          "model_helper_local_path": sha(MODEL_SRC / "lss/engineering/local_path_model.py"),
                          "model_helper_training": sha(MODEL_SRC / "lss/dynamics/training.py")},
        "claim_boundary": "One frozen AE20 seed, response-calibrated downstream directions, exposed development originals and one thermal seed each; no autonomous or held-out reliability claim."})
    print(json.dumps({"protocol_sha256": sha(OUT / "protocol.json"),
                      "declared_direction_ids": ["pc1_positive_p", "full_ols_positive_p",
                                                 "single_coordinate_positive_p"]}))


if __name__ == "__main__":
    main()
