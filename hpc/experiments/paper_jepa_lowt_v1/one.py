"""Frozen Figure 1 spatial-JEPA and warm-encoder physical-response evaluation.

The regional objective and checkpoint choice live in core/train.py. This file
only reads all selected checkpoints, freezes their identities, then opens the
held-out development cohort. Response is never used to train or select an AE.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("LSS_PROJECT_ROOT", str(Path(__file__).resolve().parents[3]))
from hpc.experiments.paper_jepa_lowt_v1 import core


ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve()
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/paper_jepa_lowt_v1/one_evaluation"
OLD = ROOT / "notebooks/results/mini_temperature200_lowt_one"
FROZEN_EVALUATOR = ROOT / "notebooks/results/mini_temperature200_frames500/code_v6/evaluate.py"
DATA_MANIFEST = ROOT / "notebooks/results/mini_temperature200_frames500/data_manifest.json"
SEEDS = (123, 456, 786)
SOURCES = ("node_low", "stiffness_low")
IDS = tuple(range(40, 120))
ARMS = ("warm", "spatial_jepa")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def frozen_evaluator():
    spec = importlib.util.spec_from_file_location("lowt_one_frozen_evaluator", FROZEN_EVALUATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError("Frozen endpoint evaluator could not be imported")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def baseline_tables() -> dict[int, pd.DataFrame]:
    result = {}
    for seed in SEEDS:
        folder = OLD / f"seed{seed}"
        receipt = json.loads((folder / "completed.json").read_text())
        if receipt["status"] != "completed" or receipt["checkpoint_sha256"] != sha(folder / "ae.pt"):
            raise ValueError(f"Frozen warm checkpoint identity mismatch: {seed}")
        table = pd.read_csv(folder / "initial_latents.csv")
        if len(table) != 160 or not table.seed.eq(seed).all():
            raise ValueError(f"Wrong baseline table shape: {seed}")
        for source in SOURCES:
            part = table.loc[table.source.eq(source)]
            if sorted(part.trajectory_id.tolist()) != list(IDS):
                raise ValueError(f"Wrong baseline held-out IDs: {seed}/{source}")
        if not np.isfinite(table[["z0", "z1", "final_endpoint_p_ratio"]].to_numpy()).all():
            raise ValueError(f"Nonfinite baseline value: {seed}")
        table = table.set_index(["source", "trajectory_id"]).sort_index()
        old_summary = pd.read_csv(folder / "summary.csv")
        for source in SOURCES:
            part = table.loc[source]
            recorded = old_summary.loc[old_summary.source.eq(source)].iloc[0]
            for coordinate in ("z0", "z1"):
                for method in ("pearson", "spearman"):
                    key = f"{coordinate}_final_p_{method}"
                    measured = part[coordinate].corr(part.final_endpoint_p_ratio, method=method)
                    if not np.isclose(measured, recorded[key], rtol=0, atol=1e-12):
                        raise ValueError(f"Frozen baseline correlation mismatch: {seed}/{source}/{key}")
            if (int(recorded.valid), int(recorded.total)) != (80, 80):
                raise ValueError("Frozen baseline validity mismatch")
        result[seed] = table
    reference = result[SEEDS[0]].final_endpoint_p_ratio
    for seed in SEEDS[1:]:
        if not reference.equals(result[seed].final_endpoint_p_ratio):
            raise ValueError("Historical physical targets differ across warm seeds")
    return result


def selection_gate(destination: Path) -> tuple[dict[tuple[str, int], tuple], dict]:
    models, selections = {}, {}
    for seed in SEEDS:
        warm = core.load_warm("one", seed, device="cpu")
        selected = core.load_selected("one", seed, device="cpu")
        models[("warm", seed)] = warm
        models[("spatial_jepa", seed)] = selected
        receipt = selected[2]
        for key in ("selected_epoch", "selected_ae_sha256", "warm_ae_sha256",
                    "max_abs_parameter_change_from_warm", "changed_tensor_count",
                    "representation_changed", "response_informed_selection"):
            if key not in receipt:
                raise KeyError(f"Missing frozen selection field: {key}")
        if receipt["response_informed_selection"] is not False:
            raise ValueError("Figure 1 encoder selection must exclude physical response")
        if receipt["selected_epoch"] == 0 and (
            receipt["representation_changed"] or receipt["max_abs_parameter_change_from_warm"] != 0
            or receipt["changed_tensor_count"] != 0
        ):
            raise ValueError("Epoch-zero selected encoder differs from warm initialization")
        selected_folder = OUT.parent / f"one_s{seed}"
        selections[str(seed)] = {
            "selected_epoch": receipt["selected_epoch"],
            "selected_checkpoint_sha256": receipt["selected_ae_sha256"],
            "selected_receipt_sha256": sha(selected_folder / "ae_selected_frozen.json"),
            "warm_checkpoint_sha256": receipt["warm_ae_sha256"],
            "warm_receipt_sha256": sha(OLD / f"seed{seed}/completed.json"),
            "warm_baseline_csv_sha256": sha(OLD / f"seed{seed}/initial_latents.csv"),
            "warm_baseline_summary_sha256": sha(OLD / f"seed{seed}/summary.csv"),
            "max_abs_parameter_change_from_warm": receipt["max_abs_parameter_change_from_warm"],
            "changed_tensor_count": receipt["changed_tensor_count"],
            "representation_changed": receipt["representation_changed"],
        }
    ledger = {
        "status": "all_three_encoder_selections_frozen_before_heldout_read",
        "study": "paper_jepa_lowt_v1/one", "host": platform.node(),
        "environment": sys.executable, "python": sys.version, "torch": torch.__version__,
        "evaluation_script_sha256": sha(Path(__file__)),
        "shared_core_sha256": sha(CODE / "core.py"),
        "training_protocol_sha256": sha(CODE / "protocol.json"),
        "frozen_endpoint_evaluator_sha256": sha(FROZEN_EVALUATOR),
        "data_manifest_sha256": sha(DATA_MANIFEST),
        "selection": selections,
        "boundary": "All selected AEs frozen before IDs40--119/source are opened; no p-ratio in training or checkpoint selection.",
    }
    dump(destination / "frozen_selection_ledger.json", ledger)
    return models, ledger


def summaries(per_network: pd.DataFrame, ledger: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    associations, reconstructions = [], []
    for (arm, seed, source), part in per_network.groupby(["arm", "seed", "source"], sort=True):
        valid = np.isfinite(part.z0) & np.isfinite(part.z1) & np.isfinite(part.true_p_ratio)
        selected = ledger["selection"][str(seed)]
        row = {"arm": arm, "seed": seed, "source": source,
               "selected_epoch": 0 if arm == "warm" else selected["selected_epoch"],
               "representation_changed": False if arm == "warm" else selected["representation_changed"],
               "max_abs_parameter_change_from_warm": 0.0 if arm == "warm" else selected["max_abs_parameter_change_from_warm"],
               "changed_tensor_count": 0 if arm == "warm" else selected["changed_tensor_count"],
               "valid": int(valid.sum()), "total": len(part)}
        for coordinate in ("z0", "z1"):
            for method in ("pearson", "spearman"):
                value = part.loc[valid, coordinate].corr(part.loc[valid, "true_p_ratio"], method=method)
                row[f"{coordinate}_{method}"] = float(value)
                row[f"abs_{coordinate}_{method}"] = abs(float(value))
                row[f"{coordinate}_{method}_defined"] = bool(math.isfinite(value))
        associations.append(row)
        recon_valid = np.isfinite(part.true_p_ratio) & np.isfinite(part.reconstructed_p_ratio)
        target = part.loc[recon_valid, "true_p_ratio"].to_numpy(float)
        prediction = part.loc[recon_valid, "reconstructed_p_ratio"].to_numpy(float)
        sst = float(np.square(target - target.mean()).sum()) if len(target) else math.nan
        r2 = 1 - float(np.square(prediction - target).sum()) / sst if sst > 0 else math.nan
        reconstructions.append({"arm": arm, "seed": seed, "source": source,
                                "horizon": 499, "estimator": "folded_physical_endpoint_fixed_frame0_q0.10",
                                "p_ratio_r2": r2,
                                "p_ratio_mae": float(np.abs(prediction - target).mean()) if len(target) else math.nan,
                                "valid": int(recon_valid.sum()), "total": len(part)})
    association = pd.DataFrame(associations)
    reconstruction = pd.DataFrame(reconstructions)
    aggregate = []
    for (arm, source), part in association.groupby(["arm", "source"], sort=True):
        for coordinate in ("z0", "z1"):
            for method in ("pearson", "spearman"):
                column = f"{coordinate}_{method}"
                absolute = f"abs_{column}"
                aggregate.append({"arm": arm, "source": source, "coordinate": coordinate,
                                  "correlation": method, "seed_count": len(part),
                                  "defined_seed_count": int(part[f"{column}_defined"].sum()),
                                  "signed_mean": float(part[column].mean()),
                                  "signed_sample_sd": float(part[column].std(ddof=1)),
                                  "absolute_mean": float(part[absolute].mean()),
                                  "absolute_sample_sd": float(part[absolute].std(ddof=1)),
                                  "valid_min": int(part.valid.min()),
                                  "valid_max": int(part.valid.max()), "total_per_seed": 80})
    recon_aggregate = []
    for (arm, source), part in reconstruction.groupby(["arm", "source"], sort=True):
        recon_aggregate.append({"arm": arm, "source": source, "horizon": 499,
                                "seed_count": len(part),
                                "defined_seed_count": int(np.isfinite(part.p_ratio_r2).sum()),
                                "mean_p_ratio_r2": float(part.p_ratio_r2.mean()),
                                "sample_sd_p_ratio_r2": float(part.p_ratio_r2.std(ddof=1)),
                                "valid_min": int(part.valid.min()),
                                "valid_max": int(part.valid.max()),
                                "total_per_seed": 80})
    return association, reconstruction, pd.DataFrame(aggregate), pd.DataFrame(recon_aggregate)


def figure_one(per_network: pd.DataFrame, association: pd.DataFrame, destination: Path,
               source_hashes: dict[str, str], published_destination: Path | None = None) -> dict:
    """All three selected JEPA seeds, with no display-seed selection."""
    destination = destination.resolve()
    published_destination = (published_destination or destination).resolve()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lss.plotting import PAPER_COLORS, apply_editorial_style, style_axes

    shown = per_network.loc[per_network.arm.eq("spatial_jepa")]
    if len(shown) != 3 * 2 * 80:
        raise ValueError("Figure 1 needs every held-out network and all three JEPA seeds")
    apply_editorial_style("light")
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 10.0), sharey="col", layout="constrained")
    colors = {"node_low": PAPER_COLORS["blue"],
              "stiffness_low": PAPER_COLORS["orange"]}
    for row, seed in enumerate(SEEDS):
        for column, source in enumerate(SOURCES):
            axis = axes[row, column]
            subset = shown.loc[shown.seed.eq(seed) & shown.source.eq(source)]
            if len(subset) != 80 or set(subset.trajectory_id) != set(IDS):
                raise ValueError(f"Incomplete Figure 1 panel: {seed}/{source}")
            axis.scatter(subset.z0, subset.true_p_ratio, s=17, alpha=.72,
                         color=colors[source], edgecolors="none", rasterized=True)
            axis.axhline(0, color=PAPER_COLORS["slate"], linewidth=.7, alpha=.5, zorder=0)
            metrics = association.loc[association.arm.eq("spatial_jepa")
                                      & association.seed.eq(seed)
                                      & association.source.eq(source)]
            if len(metrics) != 1:
                raise ValueError(f"Missing Figure 1 correlation: {seed}/{source}")
            item = metrics.iloc[0]
            axis.text(.03, .97,
                      rf"$r={item.z0_pearson:+.3f}$, $\rho={item.z0_spearman:+.3f}$"
                      + f"\n{int(item.valid)}/{int(item.total)} valid",
                      transform=axis.transAxes, va="top", ha="left", fontsize=9,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": .86, "pad": 2})
            axis.set_title(("Node-position" if column == 0 else "Spring-stiffness")
                           + f" · seed {seed}")
            axis.set_xlabel(r"Raw initial $z_0$")
            if column == 0:
                axis.set_ylabel(r"Folded frame-499 $p_{\rm end}$")
            style_axes(axis)
    pdf = destination / "figure1_spatial_jepa.pdf"
    png = destination / "figure1_spatial_jepa.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    provenance = {
        "figure_pdf": str((published_destination / pdf.name).relative_to(ROOT)),
        "figure_pdf_sha256": sha(pdf),
        "figure_png": str((published_destination / png.name).relative_to(ROOT)),
        "figure_png_sha256": sha(png),
        "source_hashes": source_hashes, "arm": "spatial_jepa", "seeds": list(SEEDS),
        "source_panels": list(SOURCES), "heldout_ids_per_source": [40, 119],
        "display": "All three seeds and all held-out networks; no training examples or response-based display selection.",
        "axes": "Raw unrotated/unscaled frame-0 z0 versus historical folded physical frame-499 endpoint p-ratio",
        "metric_annotation": "Signed Pearson r and Spearman rho; valid/total per seed and source",
    }
    dump(destination / "figure1_spatial_jepa_provenance.json", provenance)
    return provenance


@torch.no_grad()
def evaluate() -> None:
    started = time.monotonic()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise FileExistsError(f"Completed or incomplete Figure 1 output already exists: {OUT}")
    staging = Path(tempfile.mkdtemp(prefix="one_evaluation.pending.", dir=OUT.parent))
    models, ledger = selection_gate(staging)
    baseline = baseline_tables()
    heldout = core.load_split("one", "heldout")
    if [(str(sim[0].source_name), int(sim[0].source_sim_id)) for sim in heldout] != [
        (source, ident) for source in SOURCES for ident in IDS
    ]:
        raise ValueError("Wrong held-out cohort or source ordering")
    evaluator = frozen_evaluator()
    from graph_utils import directional_side_indices_from_box

    rows = []
    for sim in heldout:
        source, ident = str(sim[0].source_name), int(sim[0].source_sim_id)
        reference, _ = evaluator.pref(sim[0])
        sides = directional_side_indices_from_box(reference, quantile=0.10)
        truth = evaluator.physical(sim[499], sim[0])
        true_p = float(evaluator.pratio(reference, truth, sides))
        if not math.isfinite(true_p):
            raise ValueError(f"Invalid true folded endpoint response: {source}/{ident}")
        for seed in SEEDS:
            old = baseline[seed].loc[(source, ident)]
            if not math.isclose(true_p, float(old.final_endpoint_p_ratio), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Historical physical endpoint estimator parity failed: {seed}/{source}/{ident}")
            for arm in ARMS:
                ae, normalizers, _ = models[(arm, seed)]
                ae.eval()
                z = core.unmasked_latent(ae, normalizers, sim, 0).detach().cpu().reshape(-1)
                if z.numel() != 2 or not bool(torch.isfinite(z).all()):
                    raise ValueError(f"Invalid initial latent: {arm}/{seed}/{source}/{ident}")
                if arm == "warm" and not np.allclose(z.numpy(), old[["z0", "z1"]].to_numpy(float), rtol=0, atol=1e-5):
                    raise ValueError(f"Historical warm initial-latent parity failed: {seed}/{source}/{ident}")
                reconstructed = core.reconstruct_frame(ae, normalizers, sim, 499)
                predicted_physical = evaluator.physical(reconstructed, sim[0])
                predicted_p = float(evaluator.pratio(reference, predicted_physical, sides))
                rows.append({"arm": arm, "seed": seed, "source": source, "trajectory_id": ident,
                             "z0": float(z[0]), "z1": float(z[1]),
                             "true_p_ratio": true_p, "reconstructed_p_ratio": predicted_p,
                             "initial_input_frame": 0, "reconstruction_input_frame": 499,
                             "endpoint_frame": 499, "md_steps_per_frame": 200,
                             "estimator": "folded_physical_endpoint_fixed_frame0_q0.10"})
    network = pd.DataFrame(rows)
    if len(network) != 960:
        raise ValueError("Expected 3 seeds x 2 arms x 2 sources x 80 networks")
    association, reconstruction, aggregate, recon_aggregate = summaries(network, ledger)
    for name, table in (("per_network", network), ("association_seed_summary", association),
                        ("ae_reconstruction_seed_summary", reconstruction),
                        ("association_seed_aggregate", aggregate),
                        ("ae_reconstruction_seed_aggregate", recon_aggregate)):
        table.to_csv(staging / f"{name}.csv", index=False)
    figure = figure_one(network, association, staging, {
        "per_network_sha256": sha(staging / "per_network.csv"),
        "association_seed_summary_sha256": sha(staging / "association_seed_summary.csv"),
        "frozen_selection_ledger_sha256": sha(staging / "frozen_selection_ledger.json"),
    }, published_destination=OUT)
    completed = {"status": "completed", "study": "paper_jepa_lowt_v1/one",
                 "host": platform.node(), "environment": sys.executable,
                 "frozen_selection_ledger_sha256": sha(staging / "frozen_selection_ledger.json"),
                 "per_network_sha256": sha(staging / "per_network.csv"),
                 "association_seed_summary_sha256": sha(staging / "association_seed_summary.csv"),
                 "ae_reconstruction_seed_summary_sha256": sha(staging / "ae_reconstruction_seed_summary.csv"),
                 "association_seed_aggregate_sha256": sha(staging / "association_seed_aggregate.csv"),
                 "ae_reconstruction_seed_aggregate_sha256": sha(staging / "ae_reconstruction_seed_aggregate.csv"),
                 "figure_pdf_sha256": figure["figure_pdf_sha256"],
                 "figure_provenance_sha256": sha(staging / "figure1_spatial_jepa_provenance.json"),
                 "train_ids_per_source": [0], "validation_ids_per_source": [20, 39],
                 "heldout_ids_per_source": [40, 119], "seeds": list(SEEDS),
                 "frame_zero_boundary_quantile": 0.10, "endpoint_frame": 499,
                 "md_steps_per_frame": 200, "response_in_training_or_selection": False,
                 "association_valid_per_source_seed": association[["seed", "source", "arm", "valid", "total"]].to_dict("records"),
                 "reconstruction_valid_per_source_seed": reconstruction[["seed", "source", "arm", "valid", "total"]].to_dict("records"),
                 "elapsed_seconds": time.monotonic() - started,
                 "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    dump(staging / "completed.json", completed)
    if OUT.exists():
        raise FileExistsError(f"Figure 1 output appeared during staged evaluation: {OUT}")
    staging.rename(OUT)
    print(json.dumps(completed, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    evaluate()
