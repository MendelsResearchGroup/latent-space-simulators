"""Regenerate historical H16 latent illustrations from frozen PC artifacts."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lss-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from lss.plotting import PAPER_COLORS, apply_editorial_style, style_axes

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
FROZEN = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
WARM = ROOT / "notebooks/results/paper_spatial_jepa_2d_v3/spatial_jepa_s456"
PROP_CODE = FROZEN / "code_v1/history_graph_propagator.py"
EXAMPLES = (("node_mixed", 62), ("stiffness_mixed", 77))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(6)
    receipt = json.loads((WARM / "ae_completed.json").read_text())
    assert receipt["status"] == "completed"
    assert json.loads((WARM / "ae_selected_frozen.json").read_text())["selected_epoch"] == 0
    assert sha(WARM / "validation_cache.pt") == receipt["validation_cache_sha256"]
    old = json.loads((FROZEN / "history_attention_s123/selected_frozen.json").read_text())
    prop_path = FROZEN / "history_attention_s123/best_response.pt"
    assert sha(prop_path) == old["selected_checkpoint_sha256"]
    cache = torch.load(WARM / "validation_cache.pt", map_location="cpu", weights_only=False)
    selected = [next(x for x in cache if (x["source"], x["trajectory_id"]) == key)
                for key in EXAMPLES]
    state = torch.load(prop_path, map_location="cpu", weights_only=False)
    assert state["epoch"] == old["selected_epoch"] == 6
    stats = torch.load(FROZEN / "cache/statistics.pt", map_location="cpu", weights_only=False)
    assert all(torch.equal(state["stats"][k], stats[k]) if isinstance(stats[k], torch.Tensor)
               else state["stats"][k] == stats[k] for k in stats)
    spec = importlib.util.spec_from_file_location("frozen_history_graph_propagator", PROP_CODE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.RollingHistoryGraphPropagator(attention=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    values = [item["record"]["h0"] for item in selected]
    lengths = torch.tensor([len(value) for value in values])
    tokens = pad_sequence(values, batch_first=True)
    mask = torch.arange(tokens.shape[1])[None, :] >= lengths[:, None]
    encoded = model.encode_tokens(tokens, mask)
    context = torch.stack([item["context"] for item in selected])
    context = (context - stats["context_mean"]) / stats["context_std"]
    ground = torch.stack([item["z"][:201] for item in selected])
    window = ground[:, :3].clone()
    generated = [window[:, t] for t in range(3)]
    for _ in range(3, 201):
        delta = model((window - stats["z_mean"]) / stats["z_std"], context,
                      encoded_tokens=encoded, padding_mask=mask)
        following = window[:, -1] + delta * stats["dz_std"] + stats["dz_mean"]
        generated.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    auto = torch.stack(generated, dim=1).numpy()
    ground = ground.numpy()
    assert np.array_equal(ground[:, :3], auto[:, :3])
    assert np.isfinite(ground).all() and np.isfinite(auto).all()
    raw_root = Path("/home/alexz/lss-data/mini_temperature_200_1500frames_max2K/mixed")
    dirs = {"node_mixed": "mini_node_optimized_200_500",
            "stiffness_mixed": "mini_stiff_optimized_200_1500"}
    metadata = {}
    rows = []
    for index, (source, ident) in enumerate(EXAMPLES):
        path = raw_root / dirs[source] / "trajectories" / f"network_{ident:05d}.pt"
        frame = torch.load(path, map_location="cpu", weights_only=False)[0]
        temp = float(frame.temperature_K)
        metadata[source] = {"id": ident, "temperature_K": temp,
                            "thermal_seed": int(frame.thermal_seed), "raw_sha256": sha(path)}
        for t in range(201):
            rows.append({"source": source, "trajectory_id": ident, "temperature_K": temp,
                         "frame": t, "gt_z0": float(ground[index, t, 0]),
                         "gt_z1": float(ground[index, t, 1]),
                         "auto_z0": float(auto[index, t, 0]),
                         "auto_z1": float(auto[index, t, 1])})
    paths = pd.DataFrame(rows)
    csv_path = OUT / "historical_thermal_latent_regenerated.csv"
    paths.to_csv(csv_path, index=False)

    apply_editorial_style("light")
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.65), constrained_layout=True)
    for col, (source, ident) in enumerate(EXAMPLES):
        path = paths.loc[paths.source.eq(source) & paths.trajectory_id.eq(ident)].sort_values("frame")
        temp = metadata[source]["temperature_K"]
        for row_idx, dim in enumerate((0, 1)):
            ax = axes[row_idx, col]
            ax.plot(path.frame, path[f"gt_z{dim}"], color=PAPER_COLORS["blue"], lw=1.55,
                    label="Encoded ground truth")
            ax.plot(path.frame, path[f"auto_z{dim}"], color=PAPER_COLORS["orange"], lw=1.55,
                    label="Autonomous · seed 123")
            ax.axvspan(0, 2, color=PAPER_COLORS["light"], alpha=.25, linewidth=0)
            ax.set(xlabel="Frame" if row_idx == 1 else "", ylabel=f"Raw $z_{dim}$",
                   title=(f"{'Node-mixed' if col == 0 else 'Stiffness-mixed'} · ID {ident} · {temp:g} K" if row_idx == 0 else ""))
            style_axes(ax)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("Raw latent trajectories · original thermal realization only", fontsize=13.5, y=1.02)
    fig.text(.5, -.02, "Each example is the lower-median absolute frame-200 p error among six pre-existing metadata-selected traces per source. These traces are single-realization illustrations; the three-run response comparison is in the main figure.",
             ha="center", va="top", fontsize=8, wrap=True)
    save(fig, "thermal_latent_traces")
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.5), constrained_layout=True)
    for ax, (source, ident) in zip(axes, EXAMPLES):
        path = paths.loc[paths.source.eq(source) & paths.trajectory_id.eq(ident)].sort_values("frame")
        temperature = metadata[source]["temperature_K"]
        for prefix, color, label in (("gt", PAPER_COLORS["blue"], "Encoded ground truth"),
                                     ("auto", PAPER_COLORS["orange"], "Autonomous · seed 123")):
            x, y = path[f"{prefix}_z0"].to_numpy(), path[f"{prefix}_z1"].to_numpy()
            ax.plot(x, y, color=color, lw=1.65, alpha=.92, label=label)
            ax.scatter(x[2], y[2], color=color, marker="o", s=35, edgecolor="white", linewidth=.5, zorder=4)
            ax.scatter(x[-1], y[-1], color=color, marker="s", s=45, edgecolor="white", linewidth=.5, zorder=4)
            ax.annotate("", xy=(x[110], y[110]), xytext=(x[95], y[95]),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "mutation_scale": 11})
        ax.set(xlabel="Raw $z_0$", ylabel="Raw $z_1$",
               title=f"{'a' if source == EXAMPLES[0][0] else 'b'}  {'Node optimized' if source == EXAMPLES[0][0] else 'Stiffness optimized'} · ID {ident} · {temperature:g} K")
        style_axes(ax)
    axes[0].legend(loc="best", fontsize=8)
    save(fig, "thermal_latent_paths")
    (OUT / "historical_thermal_latent_regeneration.json").write_text(json.dumps({
        "status": "regenerated; original untracked figure bytes unavailable",
        "source": "epoch-0 warm AE validation cache on original max2K thermal data",
        "examples": metadata, "observed_frames": [0, 1, 2], "autonomous_frames": [3, 200],
        "first_three_frames_exact": True, "all_201_frames_finite": True,
        "cache_sha256": sha(WARM / "validation_cache.pt"), "stats_sha256": sha(FROZEN / "cache/statistics.pt"),
        "prop_sha256": sha(prop_path), "prop_epoch": 6, "prop_code_sha256": sha(PROP_CODE),
        "csv_sha256": sha(csv_path),
        "figure_sha256": {f"{stem}.{ext}": sha(OUT / f"{stem}.{ext}")
                          for stem in ("thermal_latent_traces", "thermal_latent_paths")
                          for ext in ("pdf", "png")}}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
