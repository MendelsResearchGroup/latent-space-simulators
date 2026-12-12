"""Restore the paper latent illustrations from frozen spatial-JEPA validation data."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lss-matplotlib")
os.environ.setdefault("LSS_PROJECT_ROOT", str(Path(__file__).resolve().parents[4]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from lss.plotting import PAPER_COLORS, apply_editorial_style, style_axes

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent / "jepa_thermal_latents"
FROZEN = ROOT / "notebooks/results/paper_spatial_jepa_2d_v3/spatial_jepa_s123"
PROP_CODE = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100/code_v1/history_graph_propagator.py"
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
    ae_receipt = json.loads((FROZEN / "ae_completed.json").read_text())
    prop_receipt = json.loads((FROZEN / "prop_completed.json").read_text())
    assert ae_receipt["status"] == prop_receipt["status"] == "completed"
    assert ae_receipt["seed"] == prop_receipt["seed"] == 123
    for name in ("validation_cache", "train_statistics"):
        assert sha(FROZEN / f"{name}.pt") == ae_receipt[f"{name}_sha256"]
    assert sha(FROZEN / "selected_prop.pt") == prop_receipt["selected_prop_sha256"]
    assert prop_receipt["selected_epoch"] == 22

    spec = importlib.util.spec_from_file_location("frozen_history_graph_propagator", PROP_CODE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cache = torch.load(FROZEN / "validation_cache.pt", map_location="cpu", weights_only=False)
    stats = torch.load(FROZEN / "train_statistics.pt", map_location="cpu", weights_only=False)
    selected = [next(x for x in cache if (x["source"], x["trajectory_id"]) == key)
                for key in EXAMPLES]
    model = module.RollingHistoryGraphPropagator(attention=True)
    checkpoint = torch.load(FROZEN / "selected_prop.pt", map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == prop_receipt["selected_epoch"]
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    window = torch.stack([item["z"][:3] for item in selected])
    context = torch.stack([item["context"] for item in selected])
    values = [item["record"]["h0"] for item in selected]
    lengths = torch.tensor([len(value) for value in values])
    tokens = pad_sequence(values, batch_first=True)
    mask = torch.arange(tokens.shape[1])[None, :] >= lengths[:, None]
    standardized_context = (context - stats["context_mean"]) / stats["context_std"]
    encoded = model.encode_tokens(tokens, mask)
    generated = [window[:, t] for t in range(3)]
    for _ in range(3, 201):
        standardized_window = (window - stats["z_mean"]) / stats["z_std"]
        delta = model(standardized_window, standardized_context,
                      encoded_tokens=encoded, padding_mask=mask)
        following = window[:, -1] + delta * stats["dz_std"] + stats["dz_mean"]
        generated.append(following)
        window = torch.cat((window[:, 1:], following[:, None]), dim=1)
    auto = torch.stack(generated, dim=1).numpy()
    ground = torch.stack([item["z"] for item in selected]).numpy()
    assert auto.shape == ground.shape == (2, 201, 2)
    assert np.array_equal(auto[:, :3], ground[:, :3])
    assert np.isfinite(auto).all() and np.isfinite(ground).all()

    raw = Path("/home/alexz/lss-data/mini_temperature_200_1500frames_max2K/mixed")
    directories = {"node_mixed": "mini_node_optimized_200_500",
                   "stiffness_mixed": "mini_stiff_optimized_200_1500"}
    rows, metadata = [], {}
    for index, (source, ident) in enumerate(EXAMPLES):
        raw_path = raw / directories[source] / "trajectories" / f"network_{ident:05d}.pt"
        frame0 = torch.load(raw_path, map_location="cpu", weights_only=False)[0]
        temperature = float(frame0.temperature_K)
        metadata[source] = {"trajectory_id": ident, "temperature_K": temperature,
                            "thermal_seed": int(frame0.thermal_seed), "raw_sha256": sha(raw_path)}
        for t in range(201):
            rows.append({"source": source, "trajectory_id": ident,
                         "temperature_K": temperature, "frame": t,
                         "gt_z0": float(ground[index, t, 0]),
                         "gt_z1": float(ground[index, t, 1]),
                         "auto_z0": float(auto[index, t, 0]),
                         "auto_z1": float(auto[index, t, 1])})
    csv_path = OUT / "thermal_latent_jepa_paths.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    apply_editorial_style("light")
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.65), constrained_layout=True)
    for col, (source, ident) in enumerate(EXAMPLES):
        part = pd.DataFrame(rows).query("source == @source")
        temp = metadata[source]["temperature_K"]
        for row_idx, dim in enumerate((0, 1)):
            ax = axes[row_idx, col]
            ax.plot(part.frame, part[f"gt_z{dim}"], color=PAPER_COLORS["blue"], lw=1.55,
                    label="Encoded ground truth")
            ax.plot(part.frame, part[f"auto_z{dim}"], color=PAPER_COLORS["orange"], lw=1.55,
                    label="Autonomous · JEPA seed 123")
            ax.axvspan(0, 2, color=PAPER_COLORS["light"], alpha=.25, linewidth=0)
            ax.set(xlabel="Frame" if row_idx == 1 else "", ylabel=f"Raw $z_{dim}$",
                   title=(f"{'Node-mixed' if col == 0 else 'Stiffness-mixed'} · ID {ident} · {temp:g} K"
                          if row_idx == 0 else ""))
            style_axes(ax)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("Raw JEPA latent trajectories · original thermal realization", fontsize=13.5, y=1.02)
    save(fig, "thermal_latent_traces")

    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.5), constrained_layout=True)
    for ax, (source, ident) in zip(axes, EXAMPLES):
        part = pd.DataFrame(rows).query("source == @source")
        for prefix, color, label in (("gt", PAPER_COLORS["blue"], "Encoded ground truth"),
                                     ("auto", PAPER_COLORS["orange"], "Autonomous · JEPA seed 123")):
            x, y = part[f"{prefix}_z0"].to_numpy(), part[f"{prefix}_z1"].to_numpy()
            ax.plot(x, y, color=color, lw=1.65, alpha=.92, label=label)
            ax.scatter(x[2], y[2], color=color, marker="o", s=35, edgecolor="white", linewidth=.5, zorder=4)
            ax.scatter(x[-1], y[-1], color=color, marker="s", s=45, edgecolor="white", linewidth=.5, zorder=4)
            ax.annotate("", xy=(x[110], y[110]), xytext=(x[95], y[95]),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "mutation_scale": 11})
        temp = metadata[source]["temperature_K"]
        ax.set(xlabel="Raw $z_0$", ylabel="Raw $z_1$",
               title=f"{'a' if source == EXAMPLES[0][0] else 'b'}  "
                     f"{'Node optimized' if source == EXAMPLES[0][0] else 'Stiffness optimized'} · "
                     f"ID {ident} · {temp:g} K")
        style_axes(ax)
    axes[0].legend(loc="best", fontsize=8)
    save(fig, "thermal_latent_paths")

    provenance = {"source": "frozen spatial JEPA 2D v3 validation cache",
                  "host": platform.node(), "seed": 123, "selected_prop_epoch": 22,
                  "validation_only": True, "observed_frames": [0, 1, 2],
                  "autonomous_frames": [3, 200], "latent_units": "raw, unaligned 2D JEPA AE coordinates",
                  "examples": metadata, "first_three_frames_exact": True,
                  "all_201_frames_finite": True,
                  "validation_cache_sha256": sha(FROZEN / "validation_cache.pt"),
                  "train_statistics_sha256": sha(FROZEN / "train_statistics.pt"),
                  "selected_prop_sha256": sha(FROZEN / "selected_prop.pt"),
                  "frozen_prop_class_sha256": sha(PROP_CODE),
                  "paths_csv_sha256": sha(csv_path),
                  "figures_sha256": {f"{stem}.{ext}": sha(OUT / f"{stem}.{ext}")
                                      for stem in ("thermal_latent_traces", "thermal_latent_paths")
                                      for ext in ("pdf", "png")}}
    (OUT / "thermal_latent_jepa_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
