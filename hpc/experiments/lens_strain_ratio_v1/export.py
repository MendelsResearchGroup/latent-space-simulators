"""Export ordinary endpoint p for the existing low-temperature manuscript figures.

Reads sealed historical rescoring and frozen fit metadata. Writes only the
three named figure data tables, their provenance, and the training-size README.
Plot rendering remains in the manuscript's existing figure scripts.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import torch


PROJECT = Path(__file__).resolve().parents[3]
PAPER = PROJECT / "paper_spatial_jepa_revision"
ARCHIVE = PROJECT / "notebooks/results"
SCORE = ARCHIVE / "lens_strain_ratio_v1/historical"
SAMPLE = ARCHIVE / "lens_sample_curve_v1"
DYNAMICS = PAPER / "source_data/figure_data/invariant_dynamics"
SIZE = PAPER / "source_data/figure_data/training_size"
SOURCES = ("node_low", "stiffness_low")
IDS = tuple(range(40, 120))
FIG2 = "one_s123"
FIG3 = "paired_n10_s123"
SIZE_COLUMNS = (
    "arm n_per_family seed measure source status valid total r2 mae "
    "initial_cv1_abs_r selected_epoch input input_sha256 failure"
).split()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def table(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def csv_table(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def checked(path: Path, digest: str) -> None:
    if sha(path) != digest:
        raise ValueError(f"Frozen source hash differs: {path}")


def historical() -> tuple[list[dict], list[dict], dict]:
    completed = read(SCORE / "completed.json")
    plan = SCORE / "plan.json"
    checked(plan, read(SCORE / "lock.json")["sha256"])
    for name, digest in completed["files"].items():
        checked(SCORE / name, digest)
    if completed["plan"] != sha(plan):
        raise ValueError("Historical rescoring plan changed")
    summary = read(SCORE / "summary.json")
    if (summary["fits"] != 33 or summary["measure_streams"] != 51
            or summary["network_rows"] != 8160
            or summary["valid_strain"] != 8160
            or summary["truth_fold_branches"] or summary["predicted_fold_branches"]
            or summary["failures"]):
        raise ValueError("Incomplete ordinary endpoint rescoring")
    networks = table(SCORE / "per_network.csv")
    fits = table(SCORE / "per_fit.csv")
    if len(networks) != 8160 or len(fits) != 204:
        raise ValueError("Rescoring table size changed")
    return networks, fits, summary


def select(rows: list[dict], fit: str, measure: str) -> list[dict]:
    selected = [r for r in rows if r["fit"] == fit and r["measure"] == measure]
    keys = [(r["source"], int(r["index"])) for r in selected]
    expected = [(source, index) for source in SOURCES for index in IDS]
    if keys != expected or not all(r["strain_valid"] == "True" for r in selected):
        raise ValueError(f"Ordinary response cohort differs: {fit}/{measure}")
    return selected


def export_fig2(networks: list[dict]) -> dict:
    selected = select(networks, FIG2, "rollout")
    fit = ARCHIVE / "lens_invariant_paper_v1" / FIG2
    path = fit / "paths.pt"
    paths = torch.load(path, map_location="cpu", weights_only=False)
    keys = [(str(source), int(index)) for source, index in paths["identity"]]
    if keys != [(r["source"], int(r["index"])) for r in selected]:
        raise ValueError("Figure 2 saved latent order differs")
    z0 = paths["z"][:, 0, 0].tolist()
    rows = [dict(source=r["source"], index=r["index"], z0=z,
                 measured_p=r["true_strain"], autonomous_p=r["predicted_strain"],
                 valid=r["strain_valid"]) for r, z in zip(selected, z0)]
    output = DYNAMICS / "one_trajectory.csv"
    csv_table(output, ["source", "index", "z0", "measured_p", "autonomous_p", "valid"], rows)
    return dict(figure="Figure 2", fit=FIG2, seed=123,
                estimator="ordinary endpoint strain ratio, side10, frames 0–199",
                paths=dict(path=str(path.relative_to(PROJECT)), sha256=sha(path)),
                rescoring=dict(path=str((SCORE / "per_network.csv").relative_to(PROJECT)),
                               sha256=sha(SCORE / "per_network.csv")),
                export=dict(path=str(output.relative_to(PAPER)), sha256=sha(output)),
                valid={"node_low": "80/80", "stiffness_low": "80/80"})


def export_fig3(networks: list[dict], fits: list[dict]) -> dict:
    rows = []
    metrics = {}
    selected_artifacts = {}
    for mode in ("reconstruction", "rollout"):
        selected = select(networks, FIG3, mode)
        rows.extend(dict(source=r["source"], index=r["index"], mode=mode,
                         measured_p=r["true_strain"],
                         predicted_p=r["predicted_strain"],
                         valid=r["strain_valid"], failure=r["failure"])
                    for r in selected)
        path = SAMPLE / FIG3 / f"{mode}.json"
        selected_artifacts[mode] = dict(path=str(path.relative_to(PROJECT)),
                                        sha256=sha(path),
                                        selection_estimator=("validation displacement MSE" if mode=="reconstruction" else "validation folded endpoint p"))
        metrics[mode] = {}
        for source in SOURCES:
            match = [r for r in fits if (r["fit"], r["measure"], r["estimator"],
                                          r["source"]) == (FIG3, mode, "strain", source)]
            if len(match) != 1 or (match[0]["valid"], match[0]["total"]) != ("80", "80"):
                raise ValueError(f"Missing Fig3 ordinary metric: {mode}/{source}")
            m = match[0]
            metrics[mode][source] = dict(r2=float(m["r2"]), mae=float(m["mae"]),
                                         valid=80, total=80)
    output = DYNAMICS / "deformation_response.csv"
    csv_table(output, ["source", "index", "mode", "measured_p",
                       "predicted_p", "valid", "failure"], rows)
    return dict(figure="Figure 3", fit=FIG3, seed=123,
                estimator="ordinary endpoint strain ratio, side10, frames 0–199",
                historical_checkpoint_selection="AE by validation displacement MSE, propagator by validation folded endpoint p",
                selected_artifacts=selected_artifacts,
                rescoring=dict(path=str((SCORE / "per_network.csv").relative_to(PROJECT)),
                               sha256=sha(SCORE / "per_network.csv"),
                               fit_metrics_sha256=sha(SCORE / "per_fit.csv")),
                export=str(output.relative_to(PAPER)), export_sha256=sha(output),
                metrics=metrics,
                check="Each source/mode has IDs 40–119 with 80/80 ordinary p values.")


def selection_epoch(source_row: dict) -> int:
    path = PROJECT / source_row["input"]
    checked(path, source_row["input_sha256"])
    folder = path.parent
    measure = source_row["measure"]
    if measure == "reconstruction":
        selected = folder / "selected.json"
        epoch = read(selected)["selected_epoch"]
    else:
        history = folder / "prop_history.json"
        epoch = read(history)["best_epoch"]
    if int(source_row["selected_epoch"]) != epoch:
        raise ValueError(f"Frozen selected epoch differs: {path}")
    return epoch


def export_size(fits: list[dict]) -> dict:
    original = SAMPLE / "per_fit.csv"
    old_rows = table(original)
    if len(old_rows) != 108:
        raise ValueError("Archived training-size table differs")
    lookup = {(r["arm"], int(r["n_per_family"]), int(r["seed"]),
               r["measure"], r["source"]): r
              for r in fits if r["estimator"] == "strain"}
    rows = []
    for archived in old_rows:
        arm, n, seed, measure, source = (
            archived["arm"], int(archived["n_per_family"]),
            int(archived["seed"]), archived["measure"], archived["source"])
        measured_arm = "paired" if arm == "fixed" and n == 20 else arm
        measured = lookup[measured_arm, n, seed, measure, source]
        if (measured["valid"], measured["total"], measured["status"]) != ("80", "80", "scored"):
            raise ValueError(f"Incomplete size score: {arm}/{n}/{seed}/{measure}/{source}")
        selection_epoch(archived)
        row = {column: archived[column] for column in SIZE_COLUMNS}
        row.update(r2=measured["r2"], mae=measured["mae"],
                   initial_cv1_abs_r=(measured["initial_cv1_abs_r"]
                                      if measure == "reconstruction" else ""),
                   valid=measured["valid"], total=measured["total"])
        rows.append(row)
    output = SIZE / "per_fit.csv"
    csv_table(output, SIZE_COLUMNS, rows)
    return dict(estimator="ordinary endpoint strain ratio, side10, frames 0–199",
                historical_selection_estimator="folded endpoint p on validation; selected epochs and archived source hashes unchanged",
                folded_selection_table=dict(path=str(original.relative_to(PROJECT)),
                                            sha256=sha(original)),
                ordinary_rescoring=dict(plan_sha256=sha(SCORE / "plan.json"),
                                         per_network_sha256=sha(SCORE / "per_network.csv"),
                                         per_fit_sha256=sha(SCORE / "per_fit.csv"),
                                         summary_sha256=sha(SCORE / "summary.json"),
                                         code_sha256=sha(Path(__file__))),
                output=dict(path=str(output.relative_to(PAPER)), sha256=sha(output),
                            rows=len(rows), valid=108 * 80, total=108 * 80),
                fixed_n20="Reuses paired n20 ordinary rollout scores and the original folded-selected epoch.")


README = """# Figure S1. Training set size at low temperature

Run `python figures/training_size.py` from the manuscript directory to redraw the figure from [per_fit.csv](per_fit.csv). Each row describes one family in one fit. Models share both families during training. Each network contributes one 500-frame trajectory at 10⁻⁷ K. The first n networks in each family form the training cohort, with n equal to 1, 2, 3, 5, 10 or 20. IDs 20–39 provide validation and IDs 40–119 provide evaluation in each family. All three fits (seeds 123, 456 and 1024) use the same networks at a given size.

| Panel | Rows and statistic |
|---|---|
| a | On the paired reconstruction rows, `initial_cv1_abs_r` gives the absolute Pearson correlation of the first coordinate at frame 0 with measured ordinary endpoint p. The sign of the learned coordinate can vary across fits. |
| b | On the paired reconstruction rows, `r2` measures ordinary p from positions reconstructed using each observed frame. |
| c | On the paired rollout rows, `r2` measures ordinary p predicted from frame 0. The autoencoder and propagator train on the same n trajectories per family. |
| d | On the fixed rollout rows, only the propagator trains on n trajectories per family. Each seed uses its frozen 20-trajectory autoencoder. Panels c and d share the 20-trajectory endpoint. |

All panels use the same 80 evaluation networks per family. Ordinary endpoint p is the negative ratio of transverse to axial fractional boundary-span changes from frame 0 to frame 199, with the initial groups comprising the nearest 10% of nodes to each boundary fixed. Filled markers represent the mean of three scores computed separately. Open markers show the individual fits, shifted horizontally for readability.

We selected the autoencoder by validation displacement error and the propagator by the original bounded endpoint estimate of p on validation networks. We then evaluated the frozen checkpoints using the ordinary strain ratio. The `selected_epoch`, `input`, and `input_sha256` columns identify the original fits. The `r2`, `mae` and `initial_cv1_abs_r` columns use the ordinary strain ratio. At fixed n=20, the paired n=20 endpoint is reused. [Provenance](provenance.json) links the immutable archived table and the new rescoring files.
"""


def main() -> None:
    networks, fits, summary = historical()
    fig2 = export_fig2(networks)
    fig3 = export_fig3(networks, fits)
    size = export_size(fits)
    dynamic_provenance = DYNAMICS / "provenance.json"
    dynamic = read(dynamic_provenance)
    dynamic["one_trajectory"] = fig2
    dynamic["deformation_response"] = fig3
    dynamic["ordinary_rescoring"] = dict(
        group="historical", plan_sha256=sha(SCORE / "plan.json"),
        completed_sha256=sha(SCORE / "completed.json"),
        per_network_sha256=sha(SCORE / "per_network.csv"),
        per_fit_sha256=sha(SCORE / "per_fit.csv"),
        maximum_folded_parity=summary["maximum_folded_parity"],
        valid_strain=summary["valid_strain"], total=summary["network_rows"])
    dump(dynamic_provenance, dynamic)
    size_provenance = SIZE / "provenance.json"
    existing = read(size_provenance)
    existing["estimator"] = size["estimator"]
    existing["historical_selection_estimator"] = size["historical_selection_estimator"]
    existing["ordinary_rescoring"] = size["ordinary_rescoring"]
    existing["ordinary_export"] = size["output"]
    existing["fixed_n20"] = size["fixed_n20"]
    existing["folded_archive_table"] = size["folded_selection_table"]
    existing["cv1_summary_role"] = "Archived folded-p correlation reference; ordinary correlations are in the exported per_fit.csv."
    dump(size_provenance, existing)
    (SIZE / "README.md").write_text(README)
    print("Figure 2", fig2["export"]["sha256"])
    print("Figure 3", fig3["export_sha256"])
    print("Training size", size["output"]["sha256"])


if __name__ == "__main__":
    main()
