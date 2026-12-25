"""Editorial visual audit of the frozen ID 228 position edit."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "notebooks/results/lens_size_v1/design/n1_s123"
OUT = ROOT / "notebooks/results/lens_size_v1/example"
CASE = "node_low_00228_s123_periodic_positions"
INK = "#233447"
MUTED = "#647487"
BLUE = "#23799a"
ORANGE = "#db753b"
PAPER = "#fbfaf7"


def lammps(path: Path):
    lines = path.read_text().splitlines()
    atoms = int(next(line.split()[0] for line in lines if line.strip().endswith("atoms")))
    bonds = int(next(line.split()[0] for line in lines if line.strip().endswith("bonds")))
    xline = next(line for line in lines if line.strip().endswith("xlo xhi"))
    yline = next(line for line in lines if line.strip().endswith("ylo yhi"))
    bounds = np.array([[float(x) for x in xline.split()[:2]], [float(x) for x in yline.split()[:2]]])
    def section(label, count):
        start = next(i for i, line in enumerate(lines) if line.startswith(label + " #")) + 1
        rows = [line.split() for line in lines[start:] if line.strip()][:count]
        return rows
    xyz = np.empty((atoms, 2))
    for row in section("Atoms", atoms):
        xyz[int(row[0]) - 1] = [float(row[4]), float(row[5])]
    edges = np.array([[int(row[2]) - 1, int(row[3]) - 1]
                      for row in section("Bonds", bonds)], dtype=int)
    return xyz, edges, bounds


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.edgecolor": "#bdc6cc", "figure.facecolor": PAPER,
        "axes.facecolor": PAPER, "savefig.facecolor": PAPER})


def frame(ax, x, edges, bounds, featured, title, label):
    span = bounds[:, 1] - bounds[:, 0]
    delta = x[edges[:, 1]] - x[edges[:, 0]]
    local = np.all(np.abs(delta) < span / 2, axis=1)
    segments = x[edges[local]]
    ax.add_collection(LineCollection(segments, colors="#9aa8ac", linewidths=.66, alpha=.43, zorder=1))
    ax.scatter(x[:, 0], x[:, 1], s=10, facecolor="#66838a", edgecolor="none", alpha=.76, zorder=2)
    ax.scatter(x[featured, 0], x[featured, 1], s=29, facecolor=ORANGE,
               edgecolor=PAPER, linewidth=.52, zorder=3)
    ax.set(xlim=bounds[0], ylim=bounds[1], aspect="equal", xlabel="x", ylabel="y")
    ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_yticks([-6, -3, 0, 3, 6])
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=13)
    ax.text(0, 1.005, label, transform=ax.transAxes, color=MUTED, fontsize=10)
    return int((~local).sum())


def structure(original, edited, edges, bounds, move, result):
    count = int(np.ceil(.12 * len(original)))
    featured = np.argsort(np.linalg.norm(move, axis=1))[-count:]
    # Choose a dense cluster of highlighted nodes, away from the cell seam.
    width = 3.8
    candidates = original[featured]
    margin = np.min(np.column_stack((candidates - bounds[:, 0], bounds[:, 1] - candidates)), axis=1)
    score = np.array([np.sum(np.all(np.abs(candidates - center) < width / 2, axis=1))
                      for center in candidates]) + .1 * np.minimum(margin, width)
    center = candidates[np.argmax(score)]
    center = np.clip(center, bounds[:, 0] + width / 2 + .15, bounds[:, 1] - width / 2 - .15)
    extent = (center[0] - width / 2, center[0] + width / 2,
              center[1] - width / 2, center[1] + width / 2)

    fig = plt.figure(figsize=(16.1, 6.45), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, .91], wspace=.12)
    ax0, ax1, ax2 = [fig.add_subplot(gs[0, i]) for i in range(3)]
    omitted0 = frame(ax0, original, edges, bounds, featured, "Original network",
                     f"box p = {result['box_original']:+.3f}")
    omitted1 = frame(ax1, edited, edges, bounds, featured, "Position edit",
                     f"box p = {result['box_edited']:+.3f}")
    for ax in (ax0, ax1):
        ax.add_patch(Rectangle((extent[0], extent[2]), width, width, fill=False,
                               edgecolor=BLUE, linewidth=1.4, linestyle=(0, (4, 3)), zorder=5))
    ax2.set_title("Local movement", loc="left", fontsize=15, fontweight="bold", pad=13)
    ax2.text(0, 1.005, "Original nodes and continuous displacement", transform=ax2.transAxes,
             color=MUTED, fontsize=10)
    local_nodes = np.flatnonzero((original[:, 0] >= extent[0]) & (original[:, 0] <= extent[1]) &
                                 (original[:, 1] >= extent[2]) & (original[:, 1] <= extent[3]))
    local_set = set(local_nodes.tolist())
    local_edges = np.array([e for e in edges if e[0] in local_set and e[1] in local_set and
                            np.all(np.abs(original[e[1]] - original[e[0]]) < (bounds[:, 1] - bounds[:, 0]) / 2)])
    if len(local_edges):
        ax2.add_collection(LineCollection(original[local_edges], colors="#a8b4b7",
                                          linewidths=.7, alpha=.52, zorder=1))
    ax2.scatter(original[local_nodes, 0], original[local_nodes, 1], s=17,
                color="#66838a", alpha=.7, zorder=2)
    chosen = np.intersect1d(featured, local_nodes)
    ax2.scatter(original[chosen, 0], original[chosen, 1], s=45, color=ORANGE,
                edgecolor=PAPER, linewidth=.7, zorder=4)
    for i in chosen:
        ax2.annotate("", xy=original[i] + move[i], xytext=original[i],
                     arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.0,
                                     mutation_scale=8, shrinkA=3, shrinkB=0), zorder=5)
    ax2.set(xlim=extent[:2], ylim=extent[2:], aspect="equal", xlabel="x", ylabel="y")
    ax2.grid(alpha=.12)
    fig.suptitle("One network, two physical responses", x=.05, ha="left",
                 fontsize=20, fontweight="bold")
    fig.text(.05, .015, f"ID 228 · seed 123 · 172 nodes · 494 bonds · {count} most moved nodes in orange. "
             f"Periodic crossing bonds omitted ({omitted0} original, {omitted1} edited).",
             fontsize=10, color=MUTED)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "network_228_before_after.png"
    fig.savefig(path, dpi=190, bbox_inches="tight", pad_inches=.23)
    plt.close(fig)
    return path, count, len(chosen), omitted0, omitted1


def strain_chart(original_path, edited_path, result):
    def curve(path):
        a = np.genfromtxt(path, names=True)
        assert len(a) == 51 and np.all(np.diff(a["step"]) > 0)
        imposed = (1 - a["lx"] / a["lx"][0]) * 100
        transverse = (a["ly"] / a["ly"][0] - 1) * 100
        return imposed, transverse
    xo, yo = curve(original_path)
    xe, ye = curve(edited_path)
    assert np.max(np.abs(xo - xe)) < 1e-5
    fig, ax = plt.subplots(figsize=(10.2, 4.5), layout="constrained")
    ax.axvspan(xo[10], xo[50], color="#e7edf0", alpha=.55, zorder=0)
    ax.plot(xo, yo, color=BLUE, lw=2.1, label=f"Original · p = {result['box_original']:+.3f}")
    ax.plot(xe, ye, color=ORANGE, lw=2.1, label=f"Edited · p = {result['box_edited']:+.3f}")
    ax.scatter([xo[10], xo[50]], [yo[10], yo[50]], color=BLUE, s=24, zorder=4)
    ax.scatter([xe[10], xe[50]], [ye[10], ye[50]], color=ORANGE, s=24, zorder=4)
    ax.axhline(0, color="#7d8d98", lw=.75)
    ax.set(xlabel="Imposed axial compression (%)", ylabel="Transverse box strain (%)",
           xlim=(0, max(xo.max(), xe.max()) * 1.025))
    ax.grid(alpha=.17)
    ax.legend(frameon=False, loc="best")
    ax.set_title("The fitted transverse slope changes sign", loc="left",
                 fontsize=17, fontweight="bold", pad=14)
    ax.text(0, 1.01, "Raw 51-frame curves · shaded: frames 10–50 used for box p OLS",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    path = OUT / "network_228_box_strain.png"
    fig.savefig(path, dpi=190, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)
    return path


def main():
    style()
    plan = json.loads((BASE / "plan.json").read_text())
    job = next(j for j in plan["jobs"] if j["case"] == CASE)
    folder = BASE / CASE
    original_path = Path(job["original"]["folder"])
    result = json.loads((folder / "result.json").read_text())
    freeze = json.loads((folder / "freeze.json").read_text())
    original, edges, bounds = lammps(original_path / "network.lmp")
    edited, edited_edges, edited_bounds = lammps(folder / "edited/network.lmp")
    move = np.asarray(freeze["continuous_move"], dtype=float)
    assert result["valid"] and result["case"] == CASE and np.array_equal(edges, edited_edges)
    assert np.array_equal(bounds, edited_bounds) and move.shape == original.shape
    span = bounds[:, 1] - bounds[:, 0]
    reconstructed = (original + move - bounds[:, 0]) % span + bounds[:, 0]
    error = float(np.max(np.abs(reconstructed - edited)))
    assert error < 2e-5, error
    image, count, zoom_count, omitted0, omitted1 = structure(original, edited, edges, bounds, move, result)
    chart = strain_chart(original_path / "compression.dat", folder / "edited/compression.dat", result)
    print(json.dumps(dict(network=str(image), strain=str(chart), featured=count,
        zoom_featured=zoom_count, omitted_periodic_bonds=[omitted0, omitted1],
        continuous_to_wrapped_max_error=error, box_p=[result["box_original"], result["box_edited"]])))


if __name__ == "__main__":
    main()
