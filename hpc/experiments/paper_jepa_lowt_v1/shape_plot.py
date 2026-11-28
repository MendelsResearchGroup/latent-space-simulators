"""Render Figure 2's fixed early-shape examples from frozen JEPA curve exports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from hpc.experiments.paper_jepa_lowt_v1 import core as C
from hpc.experiments.paper_jepa_lowt_v1.two import normalized
from lss.plotting import PAPER_COLORS, apply_editorial_style, style_axes


OUT = C.OUT / "two_evaluation"
SOURCES = ("node_low", "stiffness_low")
AXES = ("dz0", "dz1")
EXAMPLES = {source: tuple(C.P["figure2_display_ids"][source][:3]) for source in SOURCES}
COLORS = (PAPER_COLORS["blue"], PAPER_COLORS["red"], PAPER_COLORS["green"])


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def render(curves: pd.DataFrame, coefficients: list[dict], destination: Path) -> dict:
    """Draw both overlays and their chord residuals; retain invalid fixed IDs."""
    destination = destination.resolve()
    required = {"arm", "source", "axis", "trajectory_id", "frame", "latent", "physical_mixture"}
    if required - set(curves):
        raise ValueError(f"Missing curve fields: {sorted(required - set(curves))}")
    shown = curves.loc[curves.arm.eq("spatial_jepa")]
    directions = {(item["source"], item["axis"]): item["direction_ex_ey"]
                  for item in coefficients if item["arm"] == "spatial_jepa"}
    if set(directions) != {(source, axis) for source in SOURCES for axis in AXES}:
        raise ValueError("Expected four frozen JEPA physical-mixture directions")
    apply_editorial_style("light")
    validity = {}
    outputs = {}
    for chord_removed, stem in ((False, "figure2_spatial_jepa_shapes"),
                                (True, "figure2_spatial_jepa_bends")):
        figure, panels = plt.subplots(2, 2, figsize=(9.1, 6.4), sharex=True, layout="constrained")
        for row, source in enumerate(SOURCES):
            for column, axis_name in enumerate(AXES):
                axis = panels[row, column]
                a, b = directions[(source, axis_name)]
                status = {}
                for color, ident in zip(COLORS, EXAMPLES[source]):
                    part = shown.loc[shown.source.eq(source) & shown.axis.eq(axis_name)
                                     & shown.trajectory_id.eq(ident)].sort_values("frame")
                    if part.frame.tolist() != list(range(21)):
                        raise ValueError(f"Wrong frozen example frames: {source}/{axis_name}/{ident}")
                    latent, latent_valid, _ = normalized(part.latent.to_numpy(float))
                    mixture, mixture_valid, _ = normalized(part.physical_mixture.to_numpy(float))
                    eligible = bool(latent_valid and mixture_valid)
                    status[str(ident)] = eligible
                    if not eligible:
                        continue
                    if chord_removed:
                        chord = np.linspace(0, 1, 21)
                        latent = latent - chord
                        mixture = mixture - chord
                    axis.plot(range(21), latent, color=color, linewidth=1.6)
                    axis.plot(range(21), mixture, color=color, linewidth=1.3,
                              linestyle="--", alpha=.83)
                key = f"{source}|{axis_name}"
                if not chord_removed:
                    validity[key] = status
                elif status != validity[key]:
                    raise ValueError("Shape and bend eligibility changed")
                source_label = "Node-position" if source == "node_low" else "Spring-stiffness"
                axis.set_title(rf"{source_label}: $\Delta z_{{{column}}}$ vs "
                               + rf"${a:+.2f}\varepsilon_x {b:+.2f}\varepsilon_y$")
                axis.axhline(0, color=PAPER_COLORS["slate"], linewidth=.7, alpha=.6)
                axis.set_xticks((0, 5, 10, 15, 20))
                if row == 1:
                    axis.set_xlabel("Frame (200 MD steps per frame)")
                if column == 0:
                    axis.set_ylabel("Chord residual" if chord_removed else "Endpoint-normalized change")
                invalid = [ident for ident, good in status.items() if not good]
                if invalid:
                    axis.text(.98, .03, f"Invalid endpoint: {', '.join(invalid)}",
                              transform=axis.transAxes, ha="right", va="bottom", fontsize=8,
                              bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
                if column == 1:
                    handles = [Line2D([0], [0], color=color, linewidth=1.5, label=f"ID {ident}")
                               for color, ident in zip(COLORS, EXAMPLES[source]) if status[str(ident)]]
                    if handles:
                        axis.legend(handles=handles, frameon=False, fontsize=7, loc="best")
                style_axes(axis)
        figure.suptitle("Solid: JEPA latent change  ·  dashed: fixed physical strain mixture",
                       fontsize=11)
        pdf = destination / f"{stem}.pdf"
        png = destination / f"{stem}.png"
        figure.savefig(pdf, bbox_inches="tight")
        figure.savefig(png, dpi=180, bbox_inches="tight")
        plt.close(figure)
        outputs[stem] = {"pdf": pdf.name, "pdf_sha256": sha(pdf),
                         "png": png.name, "png_sha256": sha(png)}
    return {"outputs": outputs, "arm": "spatial_jepa",
            "calibration_ids_per_source": [60, 79],
            "evaluation_ids_per_source": [80, 119],
            "frames": [0, 20], "md_steps_per_frame": 200,
            "fixed_ids": {key: list(value) for key, value in EXAMPLES.items()},
            "valid_fixed_examples": validity,
            "selection": "First three previously fixed display IDs per source; no response or shape-based replacement",
            "normalization": "Each latent and physical curve separately divided by its own frame-20 endpoint after the frozen 5%-of-max endpoint threshold",
            "residual": "Normalized curve minus linear frame0-to-frame20 chord"}


def main() -> None:
    receipt = json.loads((OUT / "completed.json").read_text())
    frozen = json.loads((OUT / "coefficients_frozen.json").read_text())
    if receipt["status"] != "completed" or frozen["status"] != "frozen_before_evaluation":
        raise ValueError("Figure 2 model or calibration is not frozen")
    if sha(OUT / "plot_curves.csv") != receipt["plot_curves_sha256"]:
        raise ValueError("Figure 2 curves changed after completion")
    if sha(OUT / "coefficients_frozen.json") != receipt["coefficients_sha256"]:
        raise ValueError("Figure 2 calibration changed after completion")
    if any((OUT / f"{stem}.{extension}").exists()
           for stem in ("figure2_spatial_jepa_shapes", "figure2_spatial_jepa_bends")
           for extension in ("pdf", "png")):
        raise FileExistsError("Figure 2 already rendered; preserve its provenance")
    curves = pd.read_csv(OUT / "plot_curves.csv")
    provenance = render(curves, frozen["coefficients"], OUT)
    provenance["input_hashes"] = {
        "plot_curves_sha256": receipt["plot_curves_sha256"],
        "coefficients_frozen_sha256": receipt["coefficients_sha256"],
        "completed_sha256": sha(OUT / "completed.json"),
        "plotter_sha256": sha(Path(__file__)),
    }
    C.dump(OUT / "shape_plot_provenance.json", provenance)


if __name__ == "__main__":
    main()
