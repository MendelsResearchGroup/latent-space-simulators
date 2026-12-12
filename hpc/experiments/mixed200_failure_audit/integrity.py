"""Validation-only raw-data, AE-cache, physical-inverse, and score audit."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = ROOT / "notebooks/results/mixed200_failure_audit/data_integrity"
sys.path.insert(0, str(OLD / "code_v1"))
import run as baseline
from graph_utils import directional_side_indices_from_box
from lss.data import normalize_dataset_coordinates, normalize_dataset_edges
from thermal_metric import frame_time_ols_p_ratio

SOURCES = ("node_mixed", "stiffness_mixed")
IDS = (60, 61, 70, 80, 90, 99)
FRAMES = (0, 1, 2, 20, 100, 200)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def h200_table(path):
    table = pd.read_csv(path)
    return table[table.horizon.eq(200)].set_index(["source", "trajectory_id"]).sort_index()


def audit_saved_scores():
    ae_rows_path = OLD / "validation_ae_per_network.csv"
    ae_summary_path = OLD / "validation_ae_source_horizon_summary.csv"
    receipt = json.loads((OLD / "cache/receipt.json").read_text())
    if sha(ae_rows_path) != receipt["validation_ae_rows_sha256"] or \
            sha(ae_summary_path) != receipt["validation_ae_summary_sha256"]:
        raise ValueError("AE validation row/summary hash changed")
    tables = {"ae_reconstruction": h200_table(ae_rows_path)}
    summaries = {"ae_reconstruction": pd.read_csv(ae_summary_path)}
    file_hashes = {"ae_rows": sha(ae_rows_path), "ae_summary": sha(ae_summary_path)}
    for arm in ("history_mean", "history_attention"):
        folder = OLD / f"{arm}_s123"
        frozen = json.loads((folder / "selected_frozen.json").read_text())
        checkpoint = folder / "best_response.pt"
        if sha(checkpoint) != frozen["selected_checkpoint_sha256"]:
            raise ValueError(f"{arm} selected checkpoint hash changed")
        selected = folder / "validation" / f"epoch_{frozen['selected_epoch']:03d}"
        history = json.loads((folder / "validation_history.json").read_text())
        chosen = next(x for x in history if x["epoch"] == frozen["selected_epoch"])
        if sha(selected / "per_network.csv") != chosen["per_network_sha256"] or \
                sha(selected / "source_horizon_summary.csv") != chosen["summary_sha256"]:
            raise ValueError(f"{arm} selected validation artifact hash changed")
        tables[arm] = h200_table(selected / "per_network.csv")
        summaries[arm] = pd.read_csv(selected / "source_horizon_summary.csv")
        file_hashes[f"{arm}_checkpoint"] = sha(checkpoint)
        file_hashes[f"{arm}_rows"] = sha(selected / "per_network.csv")
        file_hashes[f"{arm}_summary"] = sha(selected / "source_horizon_summary.csv")
    base = tables["ae_reconstruction"]
    expected = pd.MultiIndex.from_product([SOURCES, range(60,100)], names=base.index.names)
    if len(base) != 80 or not base.index.equals(expected):
        raise ValueError("AE validation IDs or source order changed")
    checks = {}
    for model, table in tables.items():
        if len(table) != 80 or not table.index.equals(base.index):
            raise ValueError(f"{model} validation row alignment changed")
        if not np.allclose(table.true_p_ratio.to_numpy(float), base.true_p_ratio.to_numpy(float),
                           rtol=0, atol=1e-10):
            raise ValueError(f"{model} true p values differ from AE rows")
        model_checks = {}
        for source in SOURCES:
            part = table.loc[source]
            true = part.true_p_ratio.to_numpy(float)
            pred = part.pred_p_ratio.to_numpy(float)
            valid = np.isfinite(true) & np.isfinite(pred)
            if valid.sum() != 40:
                raise ValueError(f"{model}/{source} h200 valid count changed")
            independent_r2 = 1 - np.square(pred[valid]-true[valid]).sum() / \
                np.square(true[valid]-true[valid].mean()).sum()
            saved = summaries[model]
            row = saved[saved.source.eq(source) & saved.horizon.eq(200)].iloc[0]
            if int(row.valid) != 40 or int(row.total) != 40 or \
                    abs(independent_r2-float(row.p_ratio_r2)) > 1e-12:
                raise ValueError(f"{model}/{source} independent R2 replay failed")
            model_checks[source] = {"r2": float(independent_r2), "valid": 40, "total": 40}
        checks[model] = model_checks
    return tables, file_hashes, checks


def main():
    started = time.monotonic()
    torch.set_num_threads(2)
    prepared = json.loads((OLD / "cache/receipt.json").read_text())
    if prepared["status"] != "completed" or \
            prepared["validation_gt_h200_valid_per_source"] != {s:40 for s in SOURCES}:
        raise ValueError("prepared cache receipt mismatch")
    train, val, stats, _ = baseline.load_prepared()
    del train, stats
    by_key = {(x["source"], x["trajectory_id"]): x for x in val}
    if len(by_key) != 80:
        raise ValueError("validation cache has duplicate keys")
    tables, score_hashes, score_checks = audit_saved_scores()
    old = json.loads((OLD / "raw_data_manifest.json").read_text())
    ae, norm = baseline.D.load_ae(ROOT / baseline.P["frozen_ae"], 2)
    ae.eval().requires_grad_(False)
    rows, metadata = [], {}
    for source in SOURCES:
        entry = old["datasets"][source]
        raw_manifest = Path(entry["raw_manifest_path"])
        raw_recipe = Path(entry["raw_recipe_path"])
        if sha(raw_manifest) != entry["raw_manifest_sha256"] or \
                sha(raw_recipe) != entry["raw_recipe_sha256"]:
            raise ValueError(f"{source} raw manifest/recipe hash changed")
        raw = json.loads(raw_manifest.read_text())
        raw_recipe_data = json.loads(raw_recipe.read_text())
        generator_hashes = {}
        for relative, expected_hash in raw_recipe_data["code_sha256"].items():
            code_path = ROOT.parent / "MetaForge" / relative
            actual_hash = sha(code_path)
            if actual_hash != expected_hash:
                raise ValueError(f"{source} generator source changed: {relative}")
            generator_hashes[relative] = actual_hash
        config = raw_recipe_data["config"]
        if config["equilibration_steps"] != 20000 or config["sample_every"] != 200 or \
                config["trajectory_frames"] != 1500:
            raise ValueError(f"{source} generator time protocol changed")
        recorded = entry["records"]
        if len(raw["records"]) != 200 or len(recorded) != 200:
            raise ValueError("raw manifest count changed")
        for i in range(100):
            a, b = recorded[i], raw["records"][i]
            if not (a["source_index"] == b["source_index"] == i and
                    a["source_chunk"] == b["source_chunk"] and
                    a["thermal_seed"] == b["thermal_seed"] and
                    float(a["temperature_K"]) == float(b["temperature_K"]) and
                    a["trajectory_sha256"] == b["sha256"]):
                raise ValueError(f"{source} raw metadata changed at ID{i}")
        chunks = {name: {recorded[i]["source_chunk"] for i in ids} for name, ids in
                  (("train",range(60)),("validation",range(60,100)))}
        if len(chunks["train"]) != 60 or len(chunks["validation"]) != 40 or \
                chunks["train"] & chunks["validation"]:
            raise ValueError(f"{source} source-chunk split collision")
        metadata[source] = {"raw_manifest_sha256": sha(raw_manifest),
                            "raw_recipe_sha256": sha(raw_recipe),
                            "raw_cache_sha256_recorded": entry["cache_sha256"],
                            "generator_code_sha256": generator_hashes,
                            "equilibration_steps_before_compression_dump": 20000,
                            "compression_dump_first_steps": [0, 200],
                            "validation_ids": [60,99], "validation_count": 40,
                            "unique_train_chunks": 60, "unique_validation_chunks": 40,
                            "temperature_counts_validation": entry["cohort_metadata"]["validation"]["temperature_counts"]}
        for trajectory_id in IDS:
            record = recorded[trajectory_id]
            path = Path(record["trajectory_path"])
            raw_hash = sha(path)
            if raw_hash != record["trajectory_sha256"]:
                raise ValueError(f"{source}/{trajectory_id} raw trajectory hash changed")
            run = path.parent.parent / "runs" / f"network_{trajectory_id:05d}"
            lammps_input = run / "in.compression"
            dump_path = run / "trajectory.lammpstrj"
            lammps_text = lammps_input.read_text()
            events = ("read_data network.lmp", "minimize ", "run 20000",
                      "reset_timestep 0", "dump trajectory all custom 200",
                      "dump_modify trajectory first yes", "fix compression all deform",
                      "run 299800")
            positions = [lammps_text.index(event) for event in events]
            if positions != sorted(positions):
                raise ValueError(f"{source}/{trajectory_id} LAMMPS event order changed")
            dump_steps = []
            with dump_path.open() as stream:
                for line in stream:
                    if line.strip() == "ITEM: TIMESTEP":
                        dump_steps.append(int(next(stream).strip()))
                        if len(dump_steps) == 2:
                            break
            if dump_steps != [0, 200]:
                raise ValueError(f"{source}/{trajectory_id} first raw dump timestamps changed")
            frames = torch.load(path, map_location="cpu", weights_only=False)
            if len(frames) != 1500:
                raise ValueError("raw frame count changed")
            sim = frames[:500]
            if any(int(g.source_index) != trajectory_id or int(g.thermal_seed) != record["thermal_seed"] or
                   float(g.temperature_K) != float(record["temperature_K"]) or int(g.time) != 200*t
                   for t,g in enumerate(sim)):
                raise ValueError(f"{source}/{trajectory_id} raw frame metadata changed")
            raw_xy = torch.stack([g.x[:,:2].double() for g in sim[:201]]).numpy()
            for graph in sim:
                graph.source_name = source
                graph.source_sim_id = trajectory_id
            # Exact loader order: canonicalize stored edges, then normalize all
            # frames to the frame-zero physical reference box.
            normalize_dataset_edges(sim, edge_multiplicity=1, edge_vector_dim=2)
            normalize_dataset_coordinates(sim, mode="position_normalization", pos_dim=2)
            rebuilt = baseline.M.prepare_record(sim)
            cached = by_key[(source, trajectory_id)]
            c = cached["record"]
            normalized_diff = float((rebuilt["positions"][:201]-c["positions"][:201]).abs().max())
            inverse_diff = float(np.max(np.abs(baseline.M.physical_truth(rebuilt)-raw_xy)))
            cached_inverse_diff = float(np.max(np.abs(baseline.M.physical_truth(c)-raw_xy)))
            half_diff = float((rebuilt["half"]-c["half"]).abs().max())
            center_diff = float((rebuilt["center"]-c["center"]).abs().max())
            ref_diff = float((rebuilt["ref_physical"]-c["ref_physical"]).abs().max())
            if not torch.equal(rebuilt["edge_index"], c["edge_index"]) or \
                    not torch.equal(rebuilt["stiffness"], c["stiffness"]):
                raise ValueError(f"{source}/{trajectory_id} edge/stiffness alignment changed")
            h0 = baseline.L.static_reference(ae, norm, sim)
            z = baseline.L.encode_times(ae, norm, sim, list(FRAMES))
            h0_diff = float((h0-c["h0"]).abs().max())
            context_diff = float((h0.mean(0)-cached["context"]).abs().max())
            latent_diff = float((z-cached["z"][list(FRAMES)]).abs().max())
            sides = directional_side_indices_from_box(rebuilt["physical_reference"], quantile=.1)
            fit = frame_time_ols_p_ratio(raw_xy, sides, frame_index=np.arange(201),
                    min_frames=8, min_axial_total_strain=1e-3)
            old_row = tables["ae_reconstruction"].loc[(source,trajectory_id)]
            p_diff = abs(float(fit["p_ratio"])-float(old_row.true_p_ratio))
            axial_span_diff = abs(float(fit["slope_x"])*200-float(old_row.true_axial_span))
            if (normalized_diff > 1e-6 or inverse_diff > 2e-5 or cached_inverse_diff > 2e-5 or
                    max(half_diff,center_diff,ref_diff) > 2e-5 or
                    max(h0_diff,context_diff) > 2e-6 or latent_diff > 1e-5 or
                    not bool(fit["valid"]) or p_diff > 1e-6 or axial_span_diff > 1e-6):
                raise ValueError(f"{source}/{trajectory_id} raw/cache/AE/response mismatch: "
                                 f"{normalized_diff},{inverse_diff},{h0_diff},{latent_diff},{p_diff}")
            rows.append({"source": source, "trajectory_id": trajectory_id,
                "source_chunk": record["source_chunk"], "temperature_K": record["temperature_K"],
                "thermal_seed": record["thermal_seed"], "raw_trajectory_sha256": raw_hash,
                "lammps_input_sha256": sha(lammps_input),
                "dump_first_step": dump_steps[0], "dump_second_step": dump_steps[1],
                "normalized_position_max_abs": normalized_diff,
                "raw_physical_inverse_max_abs": inverse_diff,
                "cached_physical_inverse_max_abs": cached_inverse_diff,
                "half_max_abs": half_diff, "center_max_abs": center_diff,
                "physical_reference_max_abs": ref_diff,
                "h0_max_abs": h0_diff, "context_max_abs": context_diff,
                "latent_max_abs": latent_diff,
                "raw_vs_saved_true_p_abs": p_diff,
                "raw_vs_saved_true_axial_span_abs": axial_span_diff,
                "raw_h200_valid": bool(fit["valid"]),
                "raw_h200_p_ratio": float(fit["p_ratio"])})
            del frames, sim, rebuilt, cached
    if len(rows) != 12:
        raise ValueError("selected raw spotcheck count changed")
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).sort_values(["source", "trajectory_id"])
    table.to_csv(OUT / "selected_raw_spotchecks.csv", index=False)
    receipt = {"status": "passed", "scope": "validation_IDs60_99_only",
        "selected_ids_per_source": list(IDS), "frames_checked": list(FRAMES),
        "tolerances": {"normalized_position":1e-6, "physical_inverse":2e-5,
                       "h0_and_context":2e-6, "latent_reencoding":1e-5,
                       "raw_vs_saved_true_p":1e-6},
        "generator_event_sequence": "minimize source graph, equilibrate 20000 MD steps, reset timestep to 0, start compression dump with first frame at compression step 0, then step 200; both frames are after equilibration",
        "raw_trajectory_hashes_verified": 12,
        "selected_raw_h200_valid": {s: int(table[table.source.eq(s)].raw_h200_valid.sum()) for s in SOURCES},
        "validation_gt_h200_valid_from_frozen_cache": {s:40 for s in SOURCES},
        "metadata": metadata, "frozen_score_artifacts_sha256": score_hashes,
        "independent_saved_h200_r2_replay": score_checks,
        "max_differences": {name: float(table[name].max()) for name in (
            "normalized_position_max_abs", "raw_physical_inverse_max_abs",
            "cached_physical_inverse_max_abs", "half_max_abs", "center_max_abs",
            "physical_reference_max_abs", "h0_max_abs", "context_max_abs",
            "latent_max_abs", "raw_vs_saved_true_p_abs",
            "raw_vs_saved_true_axial_span_abs")},
        "selected_raw_spotchecks_sha256": sha(OUT / "selected_raw_spotchecks.csv"),
        "audit_code_sha256": sha(Path(__file__)),
        "wall_seconds": time.monotonic()-started,
        "final_test_accessed": False}
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": receipt["status"], "wall_seconds":receipt["wall_seconds"],
                      "max_differences":receipt["max_differences"]}, indent=2))


if __name__ == "__main__":
    main()
