"""Three matched warm-start AE/propagator adaptations, without response supervision."""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import common as M
import latent as L
from lss.dynamics.canonical import CanonicalDynamicsConfig, make_canonical_propagator
from lss.dynamics.simulation import batch_delta_graphs

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_ae_adaptation"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
VAL_FRAMES = (50, 100, 200)
TRAIN_TIMES = tuple(sorted(set(int(round(x)) for x in np.linspace(1, 491, 32))))
assert len(TRAIN_TIMES) == 32 and TRAIN_TIMES[0] == 1 and TRAIN_TIMES[-1] == 491


class TemperatureAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 16, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, standardized_temperature: torch.Tensor) -> torch.Tensor:
        return self.linear(standardized_temperature.reshape(-1, 1))


class Propagator(nn.Module):
    def __init__(self, baseline_state: dict, with_temperature: bool):
        super().__init__()
        self.base = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
        self.base.load_state_dict(baseline_state, strict=True)
        self.with_temperature = with_temperature
        if with_temperature:
            old = self.base.net[0]
            assert isinstance(old, nn.Linear) and old.in_features == 18 and old.out_features == 64
            expanded = nn.Linear(19, 64)
            with torch.no_grad():
                expanded.weight[:, :18].copy_(old.weight)
                expanded.weight[:, 18].zero_()
                expanded.bias.copy_(old.bias)
            self.base.net[0] = expanded

    def forward(self, normalized_z: torch.Tensor, normalized_context: torch.Tensor,
                normalized_temperature: torch.Tensor) -> torch.Tensor:
        if not self.with_temperature:
            return self.base(normalized_z, normalized_context)
        context = self.base.context_projection(normalized_context)
        return self.base.net(torch.cat((normalized_z, context,
                                        normalized_temperature.reshape(-1, 1)), dim=-1))


def temperature_map(manifest: dict) -> dict[tuple[str, int], float]:
    mapping = {}
    for source in PROTOCOL["sources"]:
        records = manifest["datasets"][source]["records"]
        assert len(records) == 120
        for i, entry in enumerate(records):
            assert entry["source_index"] == i
            value = float(entry["temperature_K"])
            assert value in (0.01, 0.1, 1.0, 2.0, 4.0, 6.0)
            mapping[(source, i)] = value
    return mapping


def sim_key(sim: list) -> tuple[str, int]:
    return str(sim[0].source_name), int(sim[0].source_sim_id)


def training_temperature_stats(train_sims: list, mapping: dict) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.tensor([mapping[sim_key(sim)] for sim in train_sims], dtype=torch.float32)
    assert len(values) == 40
    return values.mean(), values.std().clamp_min(1e-6)


def temperature_for_rows(sims: list, rows: list[tuple[int, int]], mapping: dict,
                         mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    values = torch.tensor([mapping[sim_key(sims[i])] for i, _ in rows], dtype=torch.float32)
    return (values - mean) / std


def pack(sims: list, rows: list[tuple[int, int]]) -> dict:
    return batch_delta_graphs(sims, rows, pos_dim=2, device="cpu",
                              node_feature_mode="normalized_delta", edge_mode="compact_stored")


def encode(ae: nn.Module, adapter: TemperatureAdapter | None, norm: dict,
           packed: dict, normalized_temperature: torch.Tensor):
    node = (packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"]
    edge = (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"]
    ref_edge = (packed["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"]
    h0 = ae.encode_reference_graph(packed["ref_pos"], ref_edge, packed["edge_index"])
    if adapter is not None:
        h0 = h0 + adapter(normalized_temperature)[packed["batch"]]
    z = ae.encode_latent(node, h0, edge, packed["edge_index"], packed["batch"])
    context = torch.stack([h0[packed["batch"] == j].mean(0) for j in range(len(z))])
    return z, h0, context


def mean_graph_loss(prediction: torch.Tensor, target: torch.Tensor,
                    batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    error = (prediction - target).square().mean(-1)
    return torch.stack([error[batch == j].mean() for j in range(num_graphs)]).mean()


def standardized_target(packed: dict, norm: dict) -> torch.Tensor:
    return (packed["node_feature"] - norm["target_mean"]) / norm["target_std"]


def next_z(prop: Propagator, stats: dict, current: torch.Tensor,
           context: torch.Tensor, normalized_temperature: torch.Tensor) -> torch.Tensor:
    dz = prop((current - stats["z_mean"]) / stats["z_std"],
              (context - stats["context_mean"]) / stats["context_std"],
              normalized_temperature)
    return current + dz * stats["dz_std"] + stats["dz_mean"]


def batch_loss(ae: nn.Module, adapter: TemperatureAdapter | None, prop: Propagator,
               norm: dict, stats: dict, sims: list, rows: list[tuple[int, int]],
               mapping: dict, temperature_mean: torch.Tensor, temperature_std: torch.Tensor,
               future_position_loss: bool) -> tuple[torch.Tensor, tuple[float, float, float]]:
    temp = temperature_for_rows(sims, rows, mapping, temperature_mean, temperature_std)
    observed_pack = pack(sims, rows)
    seed, h0, context = encode(ae, adapter, norm, observed_pack, temp)
    observed_decoded = ae.decode(seed, h0, observed_pack["batch"])
    reconstruction = mean_graph_loss(observed_decoded, standardized_target(observed_pack, norm),
                                     observed_pack["batch"], len(rows))
    # Only propagator parameters receive the common latent-loss gradient.
    latent_current, latent_context = seed.detach(), context.detach()
    # The dynamics-aware branch is independent so its future loss reaches AE.
    future_current = seed if future_position_loss else None
    latent_terms, future_terms = [], []
    for k in range(1, 9):
        latent_current = next_z(prop, stats, latent_current, latent_context, temp)
        if future_position_loss:
            future_current = next_z(prop, stats, future_current, context, temp)
        future_pack = pack(sims, [(i, t + k) for i, t in rows])
        with torch.no_grad():
            true_z, _, _ = encode(ae, adapter, norm, future_pack, temp)
        latent_terms.append(((latent_current - true_z.detach()) / stats["dz_std"]).square().mean())
        if future_position_loss and k in (1, 4, 8):
            assert future_current is not None
            decoded = ae.decode(future_current, h0, observed_pack["batch"])
            future_terms.append(mean_graph_loss(decoded, standardized_target(future_pack, norm),
                                                observed_pack["batch"], len(rows)))
    latent = torch.stack(latent_terms).mean()
    future = torch.stack(future_terms).mean() if future_terms else reconstruction.new_zeros(())
    loss = reconstruction + latent + future
    return loss, (float(reconstruction.detach()), float(latent.detach()), float(future.detach()))


def decode_positions(ae, norm: dict, record: dict, h0: torch.Tensor,
                     latents: torch.Tensor) -> torch.Tensor:
    nodes = len(h0)
    output = []
    for start in range(0, len(latents), 32):
        part = latents[start:start + 32]
        batch = torch.arange(len(part)).repeat_interleave(nodes)
        decoded = ae.decode(part, h0.repeat(len(part), 1), batch).reshape(len(part), nodes, 2)
        displacement = decoded * norm["target_std"] + norm["target_mean"]
        ref = record["positions"][0]
        scale = (ref.amax(0) - ref.amin(0)).clamp_min(1e-6)
        output.append(ref + displacement * scale)
    return torch.cat(output)


@torch.no_grad()
def seed_from_sim(ae, adapter, norm: dict, sim: list, normalized_temperature: torch.Tensor):
    packed = pack([sim], [(0, 1)])
    z1, h0, context = encode(ae, adapter, norm, packed, normalized_temperature.reshape(1))
    return z1, h0, context


@torch.no_grad()
def validate(ae, adapter, prop, norm: dict, stats: dict, val_sims: list,
             mapping: dict, temperature_mean: torch.Tensor, temperature_std: torch.Tensor):
    ae.eval(); prop.eval()
    if adapter is not None:
        adapter.eval()
    totals = {source: [] for source in PROTOCOL["sources"]}
    for sim in val_sims:
        record = M.prepare_record(sim)
        temp = (torch.tensor([mapping[sim_key(sim)]], dtype=torch.float32)
                - temperature_mean) / temperature_std
        current, h0, context = seed_from_sim(ae, adapter, norm, sim, temp)
        saved = []
        for frame in range(2, 201):
            current = next_z(prop, stats, current, context, temp)
            if frame in VAL_FRAMES:
                saved.append(current[0])
        decoded = decode_positions(ae, norm, record, h0, torch.stack(saved))
        truth = record["positions"][list(VAL_FRAMES)]
        errors = ((decoded - truth) * record["half"]).square().mean((1, 2))
        totals[record["source"]].append(float(errors.mean()))
    source_scores = {source: float(np.mean(values)) for source, values in totals.items()}
    return float(np.mean(list(source_scores.values()))), source_scores


@torch.no_grad()
def evaluate(ae, adapter, prop, norm: dict, stats: dict, manifest: dict, split: dict,
             mapping: dict, temperature_mean: torch.Tensor, temperature_std: torch.Tensor,
             folder: Path) -> None:
    ae.eval(); prop.eval()
    if adapter is not None:
        adapter.eval()
    paths = {"latent": [], "ae_reconstruction": []}
    for sim in M.development_sims(manifest, split):
        record = M.prepare_record(sim)
        temp = (torch.tensor([mapping[sim_key(sim)]], dtype=torch.float32)
                - temperature_mean) / temperature_std
        current, h0, context = seed_from_sim(ae, adapter, norm, sim, temp)
        predicted_z = []
        for frame in range(2, 201):
            current = next_z(prop, stats, current, context, temp)
            predicted_z.append(current[0])
        autonomous = torch.cat((record["positions"][:2],
                                decode_positions(ae, norm, record, h0, torch.stack(predicted_z))), dim=0)
        recon_z = []
        for start in range(0, 201, 32):
            times = list(range(start, min(start + 32, 201)))
            packed = pack([sim], [(0, t) for t in times])
            z, _, _ = encode(ae, adapter, norm, packed, temp.expand(len(times)))
            recon_z.append(z)
        reconstruction = decode_positions(ae, norm, record, h0, torch.cat(recon_z))
        truth = M.physical_truth(record)
        for mode, estimates in (("latent", autonomous), ("ae_reconstruction", reconstruction)):
            prediction = M.physical_xy(record, estimates)
            if mode == "latent":
                prediction[:2] = truth[:2]
            paths[mode].append((record, truth, prediction))
    M.assert_baseline_truth_parity(paths["latent"])
    for mode, rows in paths.items():
        M.score_paths(folder / mode, mode, rows)


@torch.no_grad()
def assert_full_graph_zero_edit_parity(ae, adapter, prop, norm, stats, sim,
                                       mapping, temperature_mean, temperature_std) -> None:
    """Check the exact initial AE and rollout on a real training graph."""
    ae.eval(); prop.eval()
    if adapter is not None:
        adapter.eval()
    record = M.prepare_record(sim)
    temperature = ((torch.tensor([mapping[sim_key(sim)]], dtype=torch.float32)
                    - temperature_mean) / temperature_std)
    baseline_h0 = L.static_reference(ae, norm, sim)
    packed = pack([sim], [(0, t) for t in (0, 1, 50, 200)])
    z, h0, context = encode(ae, adapter, norm, packed, temperature.expand(4))
    baseline_z = L.encode_times(ae, norm, sim, [0, 1, 50, 200])
    assert torch.allclose(h0[:len(baseline_h0)], baseline_h0, atol=1e-6, rtol=1e-6)
    assert torch.allclose(z, baseline_z, atol=1e-6, rtol=1e-6)
    baseline_record = dict(record, h0=baseline_h0)
    baseline_reconstruction = L.decode_many(ae, norm, baseline_record, baseline_z)
    edited_reconstruction = decode_positions(ae, norm, record, h0[:len(baseline_h0)], z)
    assert torch.allclose(edited_reconstruction, baseline_reconstruction, atol=1e-6, rtol=1e-6)
    baseline_prop = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
    baseline_prop.load_state_dict(torch.load(ROOT / PROTOCOL["baseline_prop"], map_location="cpu",
                                             weights_only=False)["model_state_dict"], strict=True)
    original, edited = baseline_z[1:2], z[1:2]
    baseline_context = baseline_h0.mean(0, keepdim=True)
    edited_context = context[1:2]
    original_saved, edited_saved = [], []
    for frame in range(2, 201):
        baseline_delta = baseline_prop(
            (original - stats["z_mean"]) / stats["z_std"],
            (baseline_context - stats["context_mean"]) / stats["context_std"])
        original = original + baseline_delta * stats["dz_std"] + stats["dz_mean"]
        edited = next_z(prop, stats, edited, edited_context, temperature)
        assert torch.allclose(edited, original, atol=1e-6, rtol=1e-6)
        if frame in VAL_FRAMES:
            original_saved.append(original[0])
            edited_saved.append(edited[0])
    baseline_rollout = L.decode_many(ae, norm, baseline_record, torch.stack(original_saved))
    edited_rollout = decode_positions(ae, norm, record, h0[:len(baseline_h0)],
                                      torch.stack(edited_saved))
    assert torch.allclose(edited_rollout, baseline_rollout, atol=1e-6, rtol=1e-6)


def main(arm_name: str) -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    M.seed_everything(123)
    arm = PROTOCOL["arms"][arm_name]
    assert M.sha(ROOT / PROTOCOL["baseline_ae"]) == PROTOCOL["baseline_ae_sha256"]
    assert M.sha(ROOT / PROTOCOL["baseline_prop"]) == PROTOCOL["baseline_prop_sha256"]
    base, manifest, split, train_sims, val_sims = M.load_inputs()
    mapping = temperature_map(manifest)
    temp_mean, temp_std = training_temperature_stats(train_sims, mapping)
    ae, norm = M.load_ae()
    ae.requires_grad_(True)
    baseline = torch.load(ROOT / PROTOCOL["baseline_prop"], map_location="cpu", weights_only=False)
    stats = baseline["stats"]
    assert stats["fit_networks"] == 40 and stats["fit_start_range"] == [1, 491]
    adapter = TemperatureAdapter() if arm["temperature_conditioned"] else None
    prop = Propagator(baseline["model_state_dict"], arm["temperature_conditioned"])
    # Exact zero-edit parity: adapter and extra T column contribute identically zero.
    with torch.no_grad():
        reference = make_canonical_propagator(config=CanonicalDynamicsConfig(latent_dim=2))
        reference.load_state_dict(baseline["model_state_dict"], strict=True)
        test_z = torch.tensor([[0.13, -0.37], [0.41, 0.29]])
        test_context = torch.zeros(2, 16)
        test_temp = torch.tensor([-0.7, 1.2])
        assert torch.equal(prop(test_z, test_context, test_temp), reference(test_z, test_context))
        if adapter is not None:
            assert torch.count_nonzero(adapter(test_temp)) == 0
    assert_full_graph_zero_edit_parity(ae, adapter, prop, norm, stats, train_sims[0],
                                       mapping, temp_mean, temp_std)
    ae_parameters = list(ae.parameters()) + (list(adapter.parameters()) if adapter is not None else [])
    optimizer = torch.optim.Adam([
        {"params": ae_parameters, "lr": 1e-5},
        {"params": list(prop.parameters()), "lr": 1e-4}], weight_decay=1e-5)
    rows = [(i, t) for i in range(40) for t in TRAIN_TIMES]
    assert len(rows) == 1280 and max(TRAIN_TIMES) + 8 == 499
    folder = OUT / arm_name
    folder.mkdir(exist_ok=False)
    M.dump(folder / "recipe.json", {"arm": arm_name, "job_id": os.environ.get("PBS_JOBID"),
        "seed": 123, "baseline_ae_sha256": PROTOCOL["baseline_ae_sha256"],
        "baseline_prop_sha256": PROTOCOL["baseline_prop_sha256"],
        "code_manifest_sha256": M.sha(CODE / "manifest.json"),
        "protocol_sha256": M.sha(CODE / "protocol.json"),
        "data_manifest_sha256": M.sha(ROOT / PROTOCOL["data_manifest"]),
        "split_sha256": M.sha(ROOT / PROTOCOL["split"]),
        "train_times": TRAIN_TIMES, "train_ids": split["train_ids_by_count"]["20"],
        "temperature_mean": float(temp_mean), "temperature_std": float(temp_std),
        "temperature_conditioned": arm["temperature_conditioned"],
        "future_position_loss": arm["future_position_loss"],
        "train_passes": 20, "batch_graphs": 32, "validation_frames": VAL_FRAMES,
        "response_training_or_selection": False, "final_test_used": False})
    best, steps, history = float("inf"), 0, []
    for epoch in range(20):
        random.shuffle(rows)
        ae.train(); prop.train()
        if adapter is not None:
            adapter.train()
        totals = np.zeros(4, dtype=float)
        for start in range(0, len(rows), 32):
            part = rows[start:start + 32]
            loss, terms = batch_loss(ae, adapter, prop, norm, stats, train_sims, part,
                                     mapping, temp_mean, temp_std, arm["future_position_loss"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ae_parameters + list(prop.parameters()), 1.0,
                                           error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            totals += np.array([float(loss.detach()), *terms])
        score, source_scores = validate(ae, adapter, prop, norm, stats, val_sims,
                                        mapping, temp_mean, temp_std)
        assert np.isfinite(score) and all(np.isfinite(x) for x in source_scores.values())
        history.append({"epoch": epoch, "optimizer_steps": steps,
            "train_total_mse": totals[0] / 40, "train_reconstruction_mse": totals[1] / 40,
            "train_latent_k8_mse": totals[2] / 40, "train_future_position_mse": totals[3] / 40,
            "val_autonomous_physical_position_mse": score,
            **{f"val_{name}": value for name, value in source_scores.items()}})
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(arm_name, epoch, score, flush=True)
        if not np.isfinite(best) or score < best * (1 - 1e-6):
            best, best_epoch = score, epoch
            torch.save({"ae_state_dict": copy.deepcopy(ae.state_dict()),
                        "adapter_state_dict": copy.deepcopy(adapter.state_dict()) if adapter is not None else None,
                        "prop_state_dict": copy.deepcopy(prop.state_dict()),
                        "selected_epoch": best_epoch, "validation_mse": best,
                        "temperature_mean": temp_mean, "temperature_std": temp_std,
                        "baseline_prop_stats": stats}, folder / "model.pt")
    checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
    ae.load_state_dict(checkpoint["ae_state_dict"])
    prop.load_state_dict(checkpoint["prop_state_dict"])
    if adapter is not None:
        adapter.load_state_dict(checkpoint["adapter_state_dict"])
    M.dump(folder / "fit_completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "selected_epoch": best_epoch, "selected_validation_mse": best,
        "relative_selection_tolerance": 1e-6, "optimizer_steps": steps, "passes": 20,
        "unique_windows_per_pass": len(rows), "checkpoint_sha256": M.sha(folder / "model.pt"),
        "baseline_ae_sha256": PROTOCOL["baseline_ae_sha256"],
        "baseline_prop_sha256": PROTOCOL["baseline_prop_sha256"],
        "trained_parameters": {"ae": sum(p.numel() for p in ae.parameters()),
                               "adapter": sum(p.numel() for p in adapter.parameters()) if adapter is not None else 0,
                               "prop": sum(p.numel() for p in prop.parameters())},
        "fit_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    del train_sims, val_sims
    evaluate(ae, adapter, prop, norm, stats, manifest, split, mapping, temp_mean, temp_std, folder)
    M.dump(folder / "completed.json", {"status": "completed", "job_id": os.environ.get("PBS_JOBID"),
        "checkpoint_sha256": M.sha(folder / "model.pt"),
        "development_ids": split["development_ids"], "sources": PROTOCOL["sources"],
        "primary_horizons": [100, 150, 200], "saved_horizons": list(M.HORIZONS),
        "modes": ["ae_reconstruction", "latent"],
        "final_test_used": False, "total_wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=tuple(PROTOCOL["arms"]), required=True)
    main(parser.parse_args().arm)
