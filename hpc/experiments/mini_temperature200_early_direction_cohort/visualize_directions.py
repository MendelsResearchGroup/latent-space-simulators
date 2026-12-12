"""Show measured frame-100 node motion and fitted p response for eight originals."""
from __future__ import annotations

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "notebooks/results/mini_temperature200_early_path"
NEW = ROOT / "notebooks/results/mini_temperature200_early_direction_cohort"
FIGURES = NEW / "visualizations"
sys.path.insert(0, str(ROOT / "src"))
from lss.plotting import PAPER_COLORS, apply_editorial_style


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as values:
        return {name: values[name].copy() for name in values.files}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def bonds(path: Path) -> list[tuple[int, int]]:
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("Bonds"))
    pairs: list[tuple[int, int]] = []
    for line in lines[start + 1 :]:
        fields = line.split("#")[0].split()
        if not fields:
            if pairs:
                break
            continue
        if len(fields) < 4:
            break
        pairs.append((int(fields[2]) - 1, int(fields[3]) - 1))
    require(len(pairs) == len({tuple(sorted(p)) for p in pairs}) and len(pairs) > 0,
            f"Invalid bond list {path}")
    return pairs


def clip(a: np.ndarray, b: np.ndarray, box: np.ndarray) -> np.ndarray | None:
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
    length = np.array([box[1] - box[0], box[3] - box[2]])
    segments: list[np.ndarray] = []
    for i, j in pairs:
        delta = positions[j] - positions[i]
        delta -= np.round(delta / length) * length
        for ix, iy in product((-1, 0, 1), repeat=2):
            a = positions[i] + np.array([ix, iy]) * length
            segment = clip(a, a + delta, box)
            if segment is not None:
                segments.append(segment)
    return segments


def nonaffine(positions: np.ndarray, boxes: np.ndarray,
              original_frame0: np.ndarray) -> np.ndarray:
    require(positions.ndim == 3 and positions.shape[0] == 101 and boxes.shape == (101, 4),
            "Expected 101 physical frames")
    length = np.stack((boxes[:, 1] - boxes[:, 0], boxes[:, 3] - boxes[:, 2]), axis=-1)
    require(np.all(length > 0), "Nonpositive physical box")
    affine = np.empty_like(positions)
    affine[:, :, 0] = boxes[:, 0, None] + (original_frame0[None, :, 0] - boxes[0, 0]) * (
        length[:, 0, None] / length[0, 0])
    affine[:, :, 1] = original_frame0[None, :, 1]
    residual = positions - affine
    residual -= np.round(residual / length[:, None, :]) * length[:, None, :]
    require(np.all(np.abs(residual[1:]) < .25 * length[1:, None, :]),
            "Periodic path exceeds quarter-box guard")
    return residual - residual.mean(axis=1, keepdims=True)


def boundary_p(positions: np.ndarray, sides: dict[str, np.ndarray]) -> float:
    width = positions[:, sides["right"], 0].mean(1) - positions[:, sides["left"], 0].mean(1)
    height = positions[:, sides["top"], 1].mean(1) - positions[:, sides["bottom"], 1].mean(1)
    t = np.arange(80, 101, dtype=float)
    centered = t - t.mean()
    sx = float(centered @ ((width - width[0]) / width[0])[80:101] / (centered @ centered))
    sy = float(centered @ ((height - height[0]) / height[0])[80:101] / (centered @ centered))
    require(abs(sx) > 1e-12, "Undefined physical axial fit")
    return -sy / sx


def trajectory(study: Path, design: dict) -> tuple[dict[str, np.ndarray], dict]:
    folder = study / "runs" / design["design_id"]
    result = read_json(folder / "result.json")
    path = folder / "trajectory.npz"
    require(result["valid"] and result["trajectory_npz_sha256"] == sha(path),
            f"Invalid or changed physical trajectory {design['design_id']}")
    arrays = read_npz(path)
    require(np.array_equal(arrays["steps"], np.arange(101) * 200),
            f"Trajectory cadence changed {design['design_id']}")
    return arrays, {"design_id": design["design_id"], "result_sha256": sha(folder / "result.json"),
                    "trajectory_npz_sha256": sha(path), "trajectory_raw_sha256": result["trajectory_sha256"]}


def load_network(network_id: int, new_protocol: dict, old_protocol: dict,
                 new_designs: list[dict], old_designs: list[dict]) -> dict:
    if network_id in (80, 84):
        study = OLD
        key = str(network_id)
        config = old_protocol["networks"][key]
        designs = [d for d in old_designs if d["trajectory_id"] == network_id]
    else:
        study = NEW
        key = f"stiffness_low_{network_id:05d}"
        config = new_protocol["new_networks"][key]
        designs = [d for d in new_designs if d["network_key"] == key]
    local = study / "networks" / key
    reference = read_npz(local / "reference.npz")
    selection = read_json(local / "selection.json")
    expected = {name: next(d for d in designs if d["arm"] == "baseline") if name == "baseline"
                else next(d for d in designs if d["arm"] == "target" and
                          d["amplitude"] == "large" and d["orientation"] == name)
                for name in ("baseline", "forward", "reverse")}
    data, identities = {}, {}
    for name, design in expected.items():
        data[name], identities[name] = trajectory(study, design)
    for name in ("forward", "reverse"):
        require(np.max(np.abs(data[name]["positions"][0] - data["baseline"]["positions"][0])) <= 1e-12,
                f"ID{network_id} edited frame0 differs")
        require(np.max(np.abs(data[name]["boxes"][:, :2] - data["baseline"]["boxes"][:, :2])) <= 1e-10,
                f"ID{network_id} imposed x box differs")
    sides = {name: reference[f"side_{name}"] for name in ("left", "right", "top", "bottom")}
    pairs = bonds(Path(config["inputs"]["original_network"]["path"]))
    selected = {tuple(sorted(change["pair"])) for change in expected["forward"]["changes"]}
    require(len(selected) == 4 and selected == {tuple(sorted(c["pair"])) for c in expected["reverse"]["changes"]},
            f"ID{network_id} signed target spring mismatch")
    original_u = nonaffine(reference["positions"], reference["boxes"], reference["positions"][0])
    baseline_u = nonaffine(data["baseline"]["positions"], data["baseline"]["boxes"],
                           reference["positions"][0])
    R = original_u[1:]
    denominator = float(np.sum(R * R))
    require(denominator > 1e-20, f"ID{network_id} original path has zero norm")
    extra, q, cosine, p = {}, {}, {}, {}
    p["baseline"] = boundary_p(data["baseline"]["positions"], sides)
    for name in ("forward", "reverse"):
        arrays = data[name]
        extra[name] = nonaffine(arrays["positions"], arrays["boxes"], reference["positions"][0]) - baseline_u
        q[name] = float(np.sum(R * extra[name][1:]) / denominator)
        cosine[name] = float(np.sum(R * extra[name][1:]) /
                             (np.linalg.norm(R) * np.linalg.norm(extra[name][1:])))
        p[name] = boundary_p(arrays["positions"], sides)
    forward_field = extra["forward"][1:]
    reverse_field = extra["reverse"][1:]
    pair_cosine = float(np.sum(forward_field * reverse_field) /
                        (np.linalg.norm(forward_field) * np.linalg.norm(reverse_field)))
    snapshot_cosine = float(np.sum(forward_field[-1] * reverse_field[-1]) /
                            (np.linalg.norm(forward_field[-1]) * np.linalg.norm(reverse_field[-1])))
    require(np.isfinite(pair_cosine) and np.isfinite(snapshot_cosine),
            f"ID{network_id} undefined forward/reverse extra-field cosine")
    return {"network_id": network_id, "study": study, "key": key, "protocol_sha256": sha(study / "protocol.json"),
            "reference_sha256": sha(local / "reference.npz"), "selection_sha256": sha(local / "selection.json"),
            "selection": selection, "identities": identities, "pairs": pairs, "selected": selected,
            "positions": data["baseline"]["positions"][100], "box": data["baseline"]["boxes"][100],
            "original": original_u[100], "extra": {name: extra[name][100] for name in extra},
            "q": q, "cosine": cosine, "p": p,
            "posthoc_descriptive_forward_reverse_extra_field_cosine_1_100": pair_cosine,
            "posthoc_descriptive_forward_reverse_extra_field_cosine_frame100": snapshot_cosine}


def draw_network(ax, info: dict, arrows: np.ndarray, color: str, scale: float,
                 title: str, subtitle: str) -> None:
    pos, box = info["positions"], info["box"]
    segments = periodic_segments(pos, box, info["pairs"])
    selected_pairs = [pair for pair in info["pairs"] if tuple(sorted(pair)) in info["selected"]]
    selected_segments = periodic_segments(pos, box, selected_pairs)
    ax.add_collection(LineCollection(segments, colors=PAPER_COLORS["light"], lw=.35, alpha=.7, zorder=1))
    ax.add_collection(LineCollection(selected_segments, colors=PAPER_COLORS["orange"], lw=1.6, zorder=3))
    ax.scatter(pos[:, 0], pos[:, 1], s=2.3, color=PAPER_COLORS["slate"], alpha=.65, zorder=4)
    ax.quiver(pos[:, 0], pos[:, 1], arrows[:, 0] * scale, arrows[:, 1] * scale,
              angles="xy", scale_units="xy", scale=1, color=color, width=.004,
              headwidth=3.4, headlength=4.4, alpha=.88, zorder=5)
    decorate(ax, box, title, subtitle)


def decorate(ax, box: np.ndarray, title: str, subtitle: str) -> None:
    lx, ly = box[1] - box[0], box[3] - box[2]
    ax.set_xlim(box[0] - .035 * lx, box[1] + .035 * lx)
    ax.set_ylim(box[2] - .035 * ly, box[3] + .035 * ly)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc="left", fontsize=10, pad=5)
    ax.text(.01, -.055, subtitle, transform=ax.transAxes, ha="left", va="top", fontsize=8.3,
            linespacing=1.22, color=PAPER_COLORS["ink"], clip_on=False)


def magnifications(info: dict) -> tuple[float, float]:
    length = min(info["box"][1] - info["box"][0], info["box"][3] - info["box"][2])
    original = np.percentile(np.linalg.norm(info["original"], axis=1), 95)
    edit = np.percentile(np.concatenate([np.linalg.norm(info["extra"][name], axis=1)
                                         for name in ("forward", "reverse")]), 95)
    require(original > 0 and edit > 0, f"ID{info['network_id']} zero arrow scale")
    return .07 * length / original, .07 * length / edit


def response_label(info: dict, name: str, scale: float) -> str:
    original = info["p"]["baseline"]
    if name == "baseline":
        return f"Original p = {original:+.6f}\narrows ×{scale:.2g}"
    edited = info["p"][name]
    return (f"Original p = {original:+.6f}\n"
            f"Edited p = {edited:+.6f}\n"
            f"Δp = {edited-original:+.6f}\n"
            f"arrows ×{scale:.2g}")


def representative_81(info: dict, scales: tuple[float, float]) -> Path:
    """Show the first declared positive-p original at a readable panel size."""
    require(info["network_id"] == 81, "Representative identity changed")
    original_scale, edit_scale = scales
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.4), constrained_layout=False)
    draw_network(axes[0], info, info["original"], PAPER_COLORS["blue"], original_scale,
                 "Original motion", response_label(info, "baseline", original_scale))
    for column, name, color in ((1, "forward", PAPER_COLORS["red"]),
                                (2, "reverse", PAPER_COLORS["purple"])):
        draw_network(axes[column], info, info["extra"][name], color, edit_scale,
                     f"{name.capitalize()} extra motion", response_label(info, name, edit_scale))
    fig.suptitle("Opposite stiffness edits on original network 81", x=.045, y=.965,
                 ha="left", fontsize=17)
    fig.text(.045, .91, "Actual frame-100 node motion · p from fitted boundary strains, frames 80–100 · "
             "gold marks four edited springs.", fontsize=10.4)
    fig.subplots_adjust(left=.045, right=.985, top=.86, bottom=.24, wspace=.12)
    fig.text(.045, .055, "Blue: original nonaffine motion. Red/purple: edit minus unchanged baseline. "
             "Forward and reverse arrows share one magnification; blue uses its stated separate scale. "
             "ID 81 was selected before intervention outcomes.", fontsize=9.1)
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / "non_auxetic_81_frame100.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def main() -> None:
    old_protocol = read_json(OLD / "protocol.json")
    new_protocol = read_json(NEW / "protocol.json")
    old_frozen = read_json(OLD / "frozen_designs.json")
    new_frozen = read_json(NEW / "frozen_designs.json")
    require(new_frozen["status"] == "frozen_before_lammps" and
            new_frozen["protocol_sha256"] == sha(NEW / "protocol.json") and
            old_frozen["protocol_sha256"] == sha(OLD / "protocol.json"), "Frozen cohort identity changed")
    ids = (80, 81, 82, 84, 90, 94, 95, 96)
    info = [load_network(i, new_protocol, old_protocol, new_frozen["designs"], old_frozen["designs"])
            for i in ids]
    scales = {row["network_id"]: magnifications(row) for row in info}
    apply_editorial_style()
    fig, axes = plt.subplots(8, 3, figsize=(14.5, 29), constrained_layout=False)
    for r, row in enumerate(info):
        n = row["network_id"]
        original_scale, edit_scale = scales[n]
        draw_network(axes[r, 0], row, row["original"], PAPER_COLORS["blue"], original_scale,
                     f"ID {n} · original motion", response_label(row, "baseline", original_scale))
        for c, name, color in ((1, "forward", PAPER_COLORS["red"]),
                               (2, "reverse", PAPER_COLORS["purple"])):
            draw_network(axes[r, c], row, row["extra"][name], color, edit_scale,
                         f"{name.capitalize()} · extra motion", response_label(row, name, edit_scale))
    fig.suptitle("Early compression response across all eight original networks", x=.035, y=.995,
                 ha="left", fontsize=18)
    fig.text(.035, .982, "Actual frame-100 node motion · p from fitted boundary strains, frames 80–100. "
             "Blue = original nonaffine motion; red/purple = edit minus same-network baseline. "
             "Gold = four edited springs.",
             fontsize=10)
    fig.subplots_adjust(left=.035, right=.985, top=.969, bottom=.055, wspace=.08, hspace=.43)
    fig.text(.035, .025, "Original and edit arrows use different display magnifications, printed on each panel; "
             "forward and reverse share one scale per network. All eight networks and both large signed edits are shown.",
             fontsize=9)
    FIGURES.mkdir(exist_ok=True)
    figure = FIGURES / "early_direction_all8_frame100.png"
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    representative = representative_81(next(row for row in info if row["network_id"] == 81),
                                       scales[81])
    records = []
    for row in info:
        n = row["network_id"]
        records.append({"trajectory_id": n, "study": str(row["study"].relative_to(ROOT)),
                        "protocol_sha256": row["protocol_sha256"], "reference_sha256": row["reference_sha256"],
                        "selection_sha256": row["selection_sha256"], "designs": row["identities"],
                        "node_count": len(row["positions"]), "spring_count": len(row["pairs"]),
                        "selected_pairs": [list(p) for p in sorted(row["selected"])],
                        "original_arrow_magnification": scales[n][0],
                        "shared_forward_reverse_arrow_magnification": scales[n][1],
                        "p_boundary_fit_80_100": row["p"],
                        "delta_p_edited_minus_original": {name: row["p"][name]-row["p"]["baseline"]
                                                          for name in ("forward", "reverse")},
                        "window_q_1_100": row["q"],
                        "window_cosine_1_100": row["cosine"],
                        "posthoc_descriptive_forward_reverse_extra_field_cosine_1_100":
                        row["posthoc_descriptive_forward_reverse_extra_field_cosine_1_100"],
                        "posthoc_descriptive_forward_reverse_extra_field_cosine_frame100":
                        row["posthoc_descriptive_forward_reverse_extra_field_cosine_frame100"]})
    manifest = {"figure": str(figure.relative_to(ROOT)), "figure_sha256": sha(figure),
                "representative_81_figure": str(representative.relative_to(ROOT)),
                "representative_81_figure_sha256": sha(representative),
                "script_sha256": sha(Path(__file__)), "old_frozen_designs_sha256": sha(OLD / "frozen_designs.json"),
                "new_frozen_designs_sha256": sha(NEW / "frozen_designs.json"),
                "frame": 100, "window": [1, 100], "amplitude": "large", "network_ids": list(ids),
                "arrow_metric": "Original nonaffine frame100 motion after affine x-box map and centroid removal; edited extra motion relative to same-network baseline. Frame0 is common. Arrow magnification is display-only.",
                "records": records}
    (FIGURES / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"figure": str(figure), "figure_sha256": manifest["figure_sha256"],
                      "representative_81_figure": str(representative),
                      "representative_81_figure_sha256": manifest["representative_81_figure_sha256"],
                      "networks": len(records)}, indent=2))


if __name__ == "__main__":
    main()
