"""Plot frozen original and terminal design references for the three coordinate runs."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lss.plotting import PAPER_COLORS, apply_editorial_style

_plotting_path = Path(__file__).resolve().parents[2] / "src/lss/engineering/exhaustion_plotting.py"
_spec = importlib.util.spec_from_file_location("reference_plotting", _plotting_path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_draw_reference, _reference_graph = _module._draw_reference, _module._reference_graph


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "notebooks/results/ae40_highp_autonomous_coordinate_v1"
OUT = RUN / "visualizations"
IDS = (85, 107, 115)
P = {85: (0.35096862877988644, 0.12953442139946822),
     107: (0.37310706857276255, 0.13193619880109111),
     115: (0.36505038636092546, 0.16571792791576384)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    freeze = json.loads((RUN / "frozen_designs.json").read_text())
    conditions = {(c["trajectory_id"], c["endpoint"]): c for c in freeze["conditions"]}
    effects = list(csv.DictReader((RUN / "physical_effects.csv").open()))
    validity = {(int(r["trajectory_id"]), r["endpoint"]): r["valid"] == "True"
                for r in effects if r["endpoint"] in ("original", "terminal")}
    measured = {(int(r["trajectory_id"]), r["endpoint"]): float(r["p_boundary_fit_10_50"])
                for r in effects if r["endpoint"] in ("original", "terminal")}
    apply_editorial_style()
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 12.7), layout="constrained")
    records = []
    for row, network_id in enumerate(IDS):
        graphs = []
        for endpoint in ("original", "terminal"):
            c = conditions[network_id, endpoint]
            path = RUN / c["network_path"]
            digest = sha256(path)
            if digest != c["network_sha256"]:
                raise ValueError(f"Frozen network hash mismatch: {path}")
            if not validity[network_id, endpoint]:
                raise ValueError(f"Invalid physical result: {network_id}/{endpoint}")
            if not np.isclose(measured[network_id, endpoint], P[network_id][endpoint == "terminal"], atol=1e-12):
                raise ValueError(f"Physical p mismatch: {network_id}/{endpoint}")
            graphs.append(_reference_graph(path))
            records.append({"network_id": network_id, "endpoint": endpoint,
                            "condition_id": c["condition_id"],
                            "network_path": str(path.relative_to(ROOT)), "network_sha256": digest,
                            "physical_p_boundary_fit_10_50": measured[network_id, endpoint],
                            "physical_valid": "true"})
        original, terminal = graphs
        if set(original.nodes) != set(terminal.nodes) or set(original.edges) != set(terminal.edges):
            raise ValueError(f"Topology mismatch: {network_id}")
        old = np.asarray([original.nodes[n]["pos"] for n in sorted(original.nodes)])
        new = np.asarray([terminal.nodes[n]["pos"] for n in sorted(terminal.nodes)])
        delta = new - old
        moved = np.linalg.norm(delta, axis=1) > 1e-8
        if not moved.any():
            raise ValueError(f"No node motion: {network_id}")
        colors = (PAPER_COLORS["slate"], PAPER_COLORS["blue"])
        for col, (graph, color, title) in enumerate(zip(graphs, colors, ("Original", "Terminal · 20 sweeps"))):
            ax = axes[row, col]
            _draw_reference(ax, graph, color, "-", 7, .85)
            ax.set_title(f"{title} · physical p = {P[network_id][col]:.4f}", fontsize=10)
        ax = axes[row, 2]
        _draw_reference(ax, original, PAPER_COLORS["slate"], "--", 6, .38)
        _draw_reference(ax, terminal, PAPER_COLORS["blue"], "-", 6, .75)
        ax.quiver(old[moved, 0], old[moved, 1], delta[moved, 0], delta[moved, 1],
                  angles="xy", scale_units="xy", scale=1, color=PAPER_COLORS["orange"],
                  width=.0027, alpha=.85, zorder=5)
        ax.set_title(f"Overlay · {moved.sum()} nodes moved, arrows 1×", fontsize=10)
        extent = np.vstack((old, new))
        low = extent.min(axis=0) - .35
        high = extent.max(axis=0) + .35
        for panel in axes[row]:
            panel.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal",
                      xlabel="Reference x", ylabel="Reference y")
            panel.grid(False)
            panel.tick_params(labelsize=7)
        axes[row, 0].text(-.12, .5, f"ID {network_id}", transform=axes[row, 0].transAxes,
                          rotation=90, va="center", ha="center", fontsize=12, fontweight="bold")
    fig.suptitle("Frozen network designs · reference positions before compression\n"
                 "Physical p from LAMMPS frames 10–50; periodic wrap edges hidden", fontsize=13)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "original_vs_terminal.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    with (OUT / "original_vs_terminal_sources.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
