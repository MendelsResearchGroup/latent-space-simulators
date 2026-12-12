"""Explain the frozen local-path projection using measured original and edited paths."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "notebooks/results/mini_temperature200_local_path"
FIGURES = OUT / "visualizations"
sys.path.insert(0, str(ROOT / "src"))
from lss.plotting import PAPER_COLORS, apply_editorial_style
metric_spec = importlib.util.spec_from_file_location(
    "local_path_metrics", ROOT / "src/lss/engineering/local_path_metrics.py")
metric = importlib.util.module_from_spec(metric_spec)
metric_spec.loader.exec_module(metric)
nonaffine_motion, PATH = metric.nonaffine_motion, metric.PATH


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as values:
        return {key: values[key].copy() for key in values.files}


def bonds(path: Path) -> list[tuple[int, int]]:
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("Bonds"))
    pairs = []
    for line in lines[start + 1:]:
        fields = line.split("#")[0].split()
        if not fields:
            if pairs:
                break
            continue
        pairs.append((int(fields[2]) - 1, int(fields[3]) - 1))
    if len(pairs) != 403 or len(set(tuple(sorted(pair)) for pair in pairs)) != 403:
        raise ValueError("Original network bond identity changed")
    return pairs


def clip_segment(a: np.ndarray, b: np.ndarray, box: np.ndarray):
    """Clip one minimum-image bond piece to the physical periodic cell."""
    delta = b - a
    lo = np.array([box[0], box[2]])
    hi = np.array([box[1], box[3]])
    t0, t1 = 0.0, 1.0
    for axis in (0, 1):
        if abs(delta[axis]) < 1e-14:
            if a[axis] < lo[axis] or a[axis] > hi[axis]:
                return None
        else:
            s0 = (lo[axis] - a[axis]) / delta[axis]
            s1 = (hi[axis] - a[axis]) / delta[axis]
            t0 = max(t0, min(s0, s1))
            t1 = min(t1, max(s0, s1))
            if t1 <= t0:
                return None
    return np.stack((a + t0 * delta, a + t1 * delta))


def periodic_segments(positions: np.ndarray, box: np.ndarray,
                      pairs: list[tuple[int, int]]) -> list[np.ndarray]:
    lengths = np.array([box[1] - box[0], box[3] - box[2]])
    segments = []
    for i, j in pairs:
        displacement = positions[j] - positions[i]
        displacement -= np.round(displacement / lengths) * lengths
        for ix, iy in product((-1, 0, 1), repeat=2):
            a = positions[i] + np.array([ix, iy]) * lengths
            segment = clip_segment(a, a + displacement, box)
            if segment is not None:
                segments.append(segment)
    return segments


def vector_panel(ax, positions: np.ndarray, box: np.ndarray,
                 network_pairs: list[tuple[int, int]], selected: list[tuple[int, int]],
                 reference: np.ndarray, edit: np.ndarray | None, color: str,
                 title: str, subtitle: str, reference_magnification: float,
                 edit_magnification: float) -> None:
    ax.add_collection(LineCollection(periodic_segments(positions, box, network_pairs),
                                   colors=PAPER_COLORS["light"], linewidths=.55,
                                   alpha=.43, zorder=1))
    ax.add_collection(LineCollection(periodic_segments(positions, box, selected),
                                   colors=PAPER_COLORS["orange"], linewidths=2.1,
                                   alpha=.98, zorder=3))
    ax.scatter(positions[:, 0], positions[:, 1], s=5.5, c=PAPER_COLORS["slate"],
               alpha=.65, zorder=4)
    ax.quiver(positions[:, 0], positions[:, 1], reference[:, 0] * reference_magnification,
              reference[:, 1] * reference_magnification, angles="xy", scale_units="xy", scale=1,
              color=PAPER_COLORS["blue"], width=.0048, headwidth=3.3, headlength=4.4,
              alpha=.87 if edit is None else .43, zorder=5)
    if edit is not None:
        ax.quiver(positions[:, 0], positions[:, 1], edit[:, 0] * edit_magnification,
                  edit[:, 1] * edit_magnification, angles="xy", scale_units="xy", scale=1,
                  color=color, width=.0052, headwidth=3.4, headlength=4.3,
                  alpha=.88, zorder=6)
    lx, ly = box[1] - box[0], box[3] - box[2]
    ax.set_xlim(box[0] - .04 * lx, box[1] + .04 * lx)
    ax.set_ylim(box[2] - .04 * ly, box[3] + .04 * ly)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc="left", pad=9)
    ax.text(.02, .02, subtitle, transform=ax.transAxes, fontsize=9,
            ha="left", va="bottom", color=PAPER_COLORS["ink"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=.86, pad=3))


def signed_cosine(reference: np.ndarray, effect: np.ndarray) -> np.ndarray:
    numerator = np.sum(reference * effect, axis=(1, 2))
    denominator = np.linalg.norm(reference.reshape(len(reference), -1), axis=1) * \
        np.linalg.norm(effect.reshape(len(effect), -1), axis=1)
    return np.divide(numerator, denominator, out=np.full(len(reference), np.nan),
                     where=denominator > 1e-20)


def main() -> None:
    protocol_path, frozen_path, summary_path = (OUT / name for name in
        ("protocol.json", "frozen_designs.json", "summary.json"))
    protocol, frozen, summary = (json.loads(path.read_text()) for path in
                                 (protocol_path, frozen_path, summary_path))
    if summary["status"] != "collected" or summary["protocol_sha256"] != sha(protocol_path) or \
       summary["frozen_designs_sha256"] != sha(frozen_path) or \
       summary["reference_sha256"] != sha(OUT / "reference.npz") or \
       summary["conditions_valid"] != 85 or summary["path_metrics_valid"] != 85:
        raise ValueError("Completed valid local-path study required for direction figure")
    reference_data = read_npz(OUT / "reference.npz")
    designs = frozen["designs"]
    baseline = next(row for row in designs if row["arm"] == "baseline")
    targets = {row["orientation"]: row for row in designs
               if row["arm"] == "target" and row["amplitude"] == "large"}
    if set(targets) != {"forward", "reverse"}:
        raise ValueError("Large signed target pair absent")
    loaded = {}
    for key, design in (("baseline", baseline), *targets.items()):
        path = OUT / "runs" / design["design_id"] / "trajectory.npz"
        result = json.loads((OUT / "runs" / design["design_id"] / "result.json").read_text())
        if not result["valid"] or result["trajectory_npz_sha256"] != sha(path):
            raise ValueError(f"Physical target changed: {design['design_id']}")
        loaded[key] = read_npz(path)
    ref_positions, ref_boxes = reference_data["positions"], reference_data["boxes"]
    stage = ref_positions[200]
    original_u = nonaffine_motion(ref_positions, ref_boxes, stage)
    baseline_u = nonaffine_motion(loaded["baseline"]["positions"],
                                  loaded["baseline"]["boxes"], stage)
    extras = {name: nonaffine_motion(loaded[name]["positions"], loaded[name]["boxes"], stage)
              - baseline_u for name in targets}
    r = original_u[PATH]
    q = {name: float(np.sum(r * extras[name][PATH]) / np.sum(r * r)) for name in targets}
    cosine = {name: float(np.sum(r * extras[name][PATH]) /
                   (np.linalg.norm(r) * np.linalg.norm(extras[name][PATH]))) for name in targets}
    frame = 250
    node_dot = {name: np.sum(original_u[frame] * extras[name][frame], axis=1)
                for name in targets}
    snapshot_cosine = {name: float(np.sum(original_u[frame] * extras[name][frame]) /
        (np.linalg.norm(original_u[frame]) * np.linalg.norm(extras[name][frame]))) for name in targets}
    z = reference_data["z_original"]
    if z.shape != (51, 2):
        raise ValueError("Frozen original latent path must cover frames200..250")
    pairs = bonds(Path(protocol["inputs"]["original_network"]["path"]))
    selected = [tuple(change["pair"]) for change in targets["forward"]["changes"]]
    if set(selected) != {tuple(change["pair"]) for change in targets["reverse"]["changes"]}:
        raise ValueError("Forward/reverse selected spring set differs")
    apply_editorial_style()
    forward_color = PAPER_COLORS["red"]
    reverse_color = PAPER_COLORS["purple"]
    reference_scale, edit_scale = 100.0, 30000.0
    fig = plt.figure(figsize=(15.5, 8.5), constrained_layout=False)
    grid = fig.add_gridspec(2, 3, height_ratios=(.83, 1.2), hspace=.37, wspace=.13,
                           left=.065, right=.98, bottom=.10, top=.88)
    ax_z = fig.add_subplot(grid[0, 0])
    ax_c = fig.add_subplot(grid[0, 1:])
    axes = [fig.add_subplot(grid[1, col]) for col in range(3)]
    frames = np.arange(200, 251)
    ax_z.plot(z[:, 0], z[:, 1], color=PAPER_COLORS["blue"], lw=1.7, alpha=.48)
    ax_z.scatter(z[:, 0], z[:, 1], c=frames, cmap="Blues", s=12, alpha=.72, zorder=3)
    ax_z.annotate("", xy=z[10], xytext=z[0],
                  arrowprops=dict(arrowstyle="-|>", color=PAPER_COLORS["ink"],
                                  lw=2.7, mutation_scale=18))
    for index, label, offset in ((0, "200", (-30, -14)), (10, "210", (6, 7)),
                                 (50, "250", (6, -11))):
        ax_z.scatter(*z[index], s=40, color=PAPER_COLORS["ink"], zorder=5)
        ax_z.annotate(label, z[index], xytext=offset, textcoords="offset points", fontsize=9)
    ax_z.set(xlabel="latent 1", ylabel="latent 2", title="Original latent path · arrow = frame 200 → 210")
    ax_z.set_aspect("equal", adjustable="box")
    ax_z.grid(alpha=.32)
    for name, color, label in (("forward", forward_color, "forward"),
                               ("reverse", reverse_color, "reverse")):
        curve = signed_cosine(r, extras[name][PATH])
        ax_c.plot(np.arange(201, 251), curve, color=color, lw=2.0,
                  label=f"{label}: window cos {cosine[name]:+.3f}; q {q[name]:+.6f}")
        ax_c.scatter([frame], [curve[-1]], color=color, s=29, zorder=4)
    ax_c.axhline(0, color=PAPER_COLORS["ink"], lw=.9, alpha=.75)
    ax_c.axvline(frame, color=PAPER_COLORS["light"], lw=.9, ls="--")
    ax_c.set(xlabel="physical frame", ylabel="alignment (cosine)",
             title="Physical path alignment")
    ax_c.set_xlim(201, 250)
    ax_c.set_ylim(-1, 1)
    ax_c.set_yticks([-1, 0, 1], ["−1 opposite", "0 perpendicular", "+1 parallel"])
    ax_c.grid(axis="y", alpha=.32)
    ax_c.legend(loc="upper left", fontsize=8.2)
    box = loaded["baseline"]["boxes"][frame]
    positions = loaded["baseline"]["positions"][frame]
    r_snapshot = original_u[frame]
    vector_panel(axes[0], positions, box, pairs, selected, r_snapshot, None,
                 PAPER_COLORS["blue"], "Original node displacement · frame 250",
                 "blue: original non-affine motion", reference_scale, edit_scale)
    vector_panel(axes[1], positions, box, pairs, selected, r_snapshot, extras["forward"][frame],
                 forward_color, "Large forward edit · extra motion",
                 f"frame cosine {snapshot_cosine['forward']:+.3f} · "
                 f"{int(np.sum(node_dot['forward'] > 0))}/140 local dots > 0",
                 reference_scale, edit_scale)
    vector_panel(axes[2], positions, box, pairs, selected, r_snapshot, extras["reverse"][frame],
                 reverse_color, "Large reverse edit · extra motion",
                 f"frame cosine {snapshot_cosine['reverse']:+.3f} · "
                 f"{int(np.sum(node_dot['reverse'] < 0))}/140 local dots < 0",
                 reference_scale, edit_scale)
    fig.suptitle("What the local latent direction means", fontsize=17, x=.065, ha="left", y=.975)
    fig.text(.065, .921, "Large signed stiffness edits have small positive/negative projections; "
             "most extra motion is not parallel to the original path.", fontsize=11.5)
    fig.legend(handles=[Line2D([0], [0], color=PAPER_COLORS["blue"], lw=2, label="original R"),
        Line2D([0], [0], color=forward_color, lw=2, label="forward extra motion"),
        Line2D([0], [0], color=reverse_color, lw=2, label="reverse extra motion"),
        Line2D([0], [0], color=PAPER_COLORS["orange"], lw=3, label="four selected springs")],
        loc="lower center", ncol=4, bbox_to_anchor=(.52, .018), fontsize=9.5)
    fig.text(.065, .055, "Arrow display magnification: original ×100; forward/reverse extra ×30,000 "
             "(shared edit scale). Edit arrows magnified 300× more for visibility; "
             "lengths across colors are not comparable. Fixed frame 250; window q uses frames 201–250.",
             fontsize=9.2, color=PAPER_COLORS["slate"])
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / "local_direction_large.png"
    fig.savefig(path, dpi=230)
    plt.close(fig)
    manifest = {"figure": str(path.relative_to(ROOT)), "figure_sha256": sha(path),
                "script_sha256": sha(Path(__file__)),
                "protocol_sha256": sha(protocol_path), "summary_sha256": sha(summary_path),
                "reference_sha256": sha(OUT / "reference.npz"),
                "baseline_design_id": baseline["design_id"],
                "target_design_ids": {name: row["design_id"] for name, row in targets.items()},
                "frame": frame, "window": [201, 250],
                "reference_arrow_magnification": reference_scale,
                "shared_edit_arrow_magnification": edit_scale,
                "window_q": q, "window_cosine": cosine,
                "frame_cosine": snapshot_cosine,
                "frame_local_node_alignment_counts": {
                    name: {"positive": int(np.sum(values > 0)),
                           "negative": int(np.sum(values < 0)),
                           "zero": int(np.sum(values == 0))}
                    for name, values in node_dot.items()}}
    (FIGURES / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"figure": str(path), "sha256": manifest["figure_sha256"],
                      "window_q": q, "window_cosine": cosine}, sort_keys=True))


if __name__ == "__main__":
    main()
