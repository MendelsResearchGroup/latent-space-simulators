#!/usr/bin/env python3
"""Frozen two-arm, low-T 200-frame AE-coordinate decorrelation pilot."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from lss.dynamics.experiment import seed_everything, train_latent_autoencoder_experiment
from lss.dynamics._compat.experiment import _expand_component_configs
from lss.dynamics.simulation import ae_target_tensor, batch_delta_graphs

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mini_temperature200_decorrelation"
BASE = ROOT / "notebooks/results/mini_temperature200_frames500/joint_low"
PRETRAINED = BASE / "ae.pt"
MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
SOURCES = ("node_low", "stiffness_low")
FRAMES = 200
EPS = 1e-8

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def dump(path, value): Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def source_spec(manifest):
    mix = []
    for name in SOURCES:
        mix.append({"name": name, "label": name, "path": manifest["datasets"][name]["cache_path"],
                    "train_count": 20, "val_count": 20,
                    "split_indices": {"train": list(range(20)), "val": list(range(20, 40)), "test": []}})
    return {"name": "joint_low", "label": "joint_low", "path": mix[0]["path"], "dataset_name": "joint_low",
            "source_name": "joint_low", "coordinate_normalization": "position_normalization", "dataset_mixture": mix}

def config():
    cfg = json.loads((BASE / "recipe.json").read_text())["config"]
    cfg.update(cache_path="", force_train=True, should_train_propagator=False, should_rollout=False,
               pretrained_ae_cache_path=str(PRETRAINED), pretrained_ae_require_matching_normalizers=False,
               pretrained_ae_skip_stat_fitting=True, force_train_autoencoder=False, model_seed=123)
    cfg["ae_config"]["max_train_frames_per_sim"] = FRAMES
    cfg["ae_config"]["max_val_frames_per_sim"] = FRAMES
    return _expand_component_configs(cfg)

def packed_forward(model, sims, rows, params, norm):
    packed = batch_delta_graphs(sims, rows, pos_dim=2, device="cpu", node_feature_mode=params["node_feature_mode"], edge_mode=params["edge_mode"])
    target = (ae_target_tensor(packed, params["ae_target_mode"]) - norm["target_mean"]) / norm["target_std"]
    prediction, latent = model((packed["node_feature"] - norm["node_feature_mean"]) / norm["node_feature_std"], packed["ref_pos"],
        (packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"], (packed["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"], packed["edge_index"], packed["batch"])
    graph_mse = torch.stack([(prediction[packed["batch"] == i] - target[packed["batch"] == i]).square().mean() for i in range(len(rows))])
    return graph_mse, latent

@torch.no_grad()
def baseline_std(model, sims, params, norm):
    values = {name: [] for name in SOURCES}
    model.eval()
    for idx, sim in enumerate(sims):
        name = str(sim[0].source_name)
        rows = [(idx, frame) for frame in range(FRAMES)] + [(idx, 0)]
        _, z = packed_forward(model, sims, rows, params, norm)
        delta = z[:FRAMES] - z[FRAMES]
        values[name].append((delta - delta.mean(dim=0, keepdim=True)).detach())
    result = {name: torch.cat(parts).std(dim=0, unbiased=False).clamp_min(EPS) for name, parts in values.items()}
    assert all(torch.isfinite(x).all() and (x > 0).all() for x in result.values())
    return result

def penalties(latent, batch_indices, sims, baselines):
    # First 32 latents are ordered four trajectories x eight frames; final four are z(0).
    current, origin = latent[:32].reshape(4, 8, -1), latent[32:36]
    dz = current - origin[:, None, :]
    centered = dz - dz.mean(dim=1, keepdim=True)
    variance = centered.square().mean(dim=1)
    corr = (centered[..., 0] * centered[..., 1]).mean(dim=1) / torch.sqrt(variance[:, 0] * variance[:, 1] + EPS)
    correlation = corr.square().mean()
    variance_terms = []
    for source in SOURCES:
        selected = [i for i, idx in enumerate(batch_indices) if str(sims[idx][0].source_name) == source]
        if selected:
            std_current = torch.sqrt(centered[selected].reshape(-1, 2).square().mean(dim=0) + EPS)
            variance_terms.append(torch.relu(0.25 - std_current / baselines[source]).square().mean())
    variance_floor = torch.stack(variance_terms).mean()
    assert torch.isfinite(correlation) and torch.isfinite(variance_floor)
    return correlation, variance_floor

def schedules():
    raw = json.loads((CODE / "frame_schedule.json").read_text())
    return raw["epochs"], raw["validation_frames"]

def train(arm, result, out):
    model, params, norm = result["ae"], result["params"], result["normalizers"]
    for p in model.parameters(): p.requires_grad_(True)
    train_data, val_data = result["train_data"], result["val_data"]
    assert len(train_data) == len(val_data) == 40
    epoch_schedules, val_frames = schedules()
    baselines = baseline_std(model, train_data, params, norm)
    dump(out / "baseline_latent_std.json", {k: v.tolist() for k, v in baselines.items()})
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    best, best_state, bad = float("inf"), None, 0
    history = []
    @torch.no_grad()
    def validate():
        model.eval(); scores = []
        for start in range(0, len(val_data), 4):
            rows = [(idx, f) for idx in range(start, start + 4) for f in val_frames]
            mse, _ = packed_forward(model, val_data, rows, params, norm)
            scores.extend(mse.tolist())
        return float(np.mean(scores))
    best, best_state = validate(), copy.deepcopy(model.state_dict())
    history.append({"epoch": 0, "train_position_mse": float("nan"), "train_correlation_squared": float("nan"), "train_variance_floor": float("nan"), "val_position_mse": best, "checkpoint_metric": "val_position_mse"})
    for epoch, spec in enumerate(epoch_schedules, 1):
        model.train(); mse_values=[]; corr_values=[]; var_values=[]
        for batch in spec["batches"]:
            indices, sampled = batch["trajectory_indices"], batch["nonzero_frames"]
            rows = [(idx, frame) for idx, frames in zip(indices, sampled) for frame in frames] + [(idx, 0) for idx in indices]
            mse, z = packed_forward(model, train_data, rows, params, norm)
            recon = mse[:32].mean()
            corr, varfloor = penalties(z, indices, train_data, baselines)
            loss = recon if arm == "control" else recon + 0.01 * corr + 0.01 * varfloor
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True); optimizer.step()
            mse_values.append(float(recon.detach())); corr_values.append(float(corr.detach())); var_values.append(float(varfloor.detach()))
        value = validate()
        row = {"epoch": epoch, "train_position_mse": float(np.mean(mse_values)), "train_correlation_squared": float(np.mean(corr_values)), "train_variance_floor": float(np.mean(var_values)), "val_position_mse": value, "checkpoint_metric": "val_position_mse"}
        history.append(row); pd.DataFrame(history).to_csv(out / "train_history.csv", index=False)
        if value < best - 1e-8: best, best_state, bad = value, copy.deepcopy(model.state_dict()), 0
        else: bad += 1
        if bad >= 5: break
    assert best_state is not None
    model.load_state_dict(best_state)
    result["stats"] = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in result["stats"].items()}
    bundle = {"kind": "ae_only", "source_spec": source_spec(json.loads(MANIFEST.read_text())), "params": params,
              "ae_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "stats": result["stats"], "ae_history": history,
              "fine_tuning": {"arm": arm, "pretrained_sha256": sha(PRETRAINED), "best_val_position_mse": best, "epochs_completed": len(history)}}
    torch.save(bundle, out / "ae.pt")
    dump(out / "fit_completed.json", {"status": "completed", "arm": arm, "checkpoint_sha256": sha(out / "ae.pt"), "best_val_position_mse": best, "epochs_completed": len(history)})

def penalty_guard():
    z = torch.randn(36, 2, requires_grad=True); sims = [[type("G", (), {"source_name": "node_low"})()], [type("G", (), {"source_name": "stiffness_low"})()]] * 2
    corr, floor = penalties(z, [0, 1, 2, 3], sims, {"node_low": torch.ones(2), "stiffness_low": torch.ones(2)})
    (corr + floor).backward(); assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    constant = torch.zeros(36, 2, requires_grad=True); corr, floor = penalties(constant, [0, 1, 2, 3], sims, {"node_low": torch.ones(2), "stiffness_low": torch.ones(2)})
    (corr + floor).backward(); assert torch.isfinite(constant.grad).all() and float(floor) > 0

def main():
    p=argparse.ArgumentParser(); p.add_argument("--arm", choices=("control", "decorrelated")); p.add_argument("--penalty-guard", action="store_true"); p.add_argument("--init-check", action="store_true"); a=p.parse_args()
    if a.penalty_guard: penalty_guard(); print("penalty gradient and constant guard passed"); return
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); seed_everything(123); random.seed(123)
    suffix=os.environ.get("LSS_RUN_SUFFIX", "")
    out=OUT/f"{a.arm}{suffix}"
    manifest=json.loads(MANIFEST.read_text()); assert all(sha(Path(manifest["datasets"][n]["cache_path"])) == manifest["datasets"][n]["cache_sha256"] for n in SOURCES)
    cfg=config(); result=train_latent_autoencoder_experiment(source_spec(manifest), cfg, device="cpu")
    frozen=torch.load(PRETRAINED,map_location="cpu",weights_only=False)
    assert all(torch.equal(result["ae"].state_dict()[k].cpu(), v.cpu()) for k,v in frozen["ae_state_dict"].items())
    assert all(torch.equal(result["normalizers"][k].cpu(), frozen["stats"][k].cpu()) for k in result["normalizers"])
    assert len(result["train_data"]) == len(result["val_data"]) == 40
    if a.init_check:
        print("full initialization check passed: frozen state/normalizers and 40/40 low-T splits", flush=True); return
    out.mkdir(exist_ok=False)
    dump(out/"recipe.json", {"arm":a.arm,"run_suffix":suffix,"config":cfg,"pretrained_checkpoint":str(PRETRAINED),"pretrained_sha256":sha(PRETRAINED),"data_manifest_sha256":sha(MANIFEST),"protocol_sha256":sha(CODE/"protocol.json"),"schedule_sha256":sha(CODE/"frame_schedule.json"),"response_used_for_training_or_selection":False})
    train(a.arm,result,out)
if __name__ == "__main__": main()
