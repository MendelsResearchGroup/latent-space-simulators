"""Collect frozen low-temperature JEPA Figure 1/2 evidence after both evaluations."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.environ["LSS_PROJECT_ROOT"]).resolve() if "LSS_PROJECT_ROOT" in os.environ else Path(__file__).resolve().parents[3]
RESULTS = ROOT / "notebooks/results/paper_jepa_lowt_v1"
INDEX = ROOT / "notebooks/latent_space/experiment_results_index.md"
BEGIN = "<!-- paper_jepa_lowt_v1_collected_results begin -->"
END = "<!-- paper_jepa_lowt_v1_collected_results end -->"
SECTION = "### Low-temperature spatial JEPA for Figures 1 and 2"
SEEDS = (123, 456, 786)
SOURCES = ("node_low", "stiffness_low")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_completed(directory: Path, table_names: tuple[str, ...]) -> tuple[dict, dict[str, pd.DataFrame]]:
    receipt = json.loads((directory / "completed.json").read_text())
    if receipt["status"] != "completed":
        raise ValueError(f"Incomplete evaluation: {directory}")
    tables = {}
    for name in table_names:
        path = directory / f"{name}.csv"
        if sha(path) != receipt[f"{name}_sha256"]:
            raise ValueError(f"Completed evaluation table changed: {path}")
        tables[name] = pd.read_csv(path)
    return receipt, tables


def number(value: float) -> str:
    return f"{float(value):+.3f}" if math.isfinite(float(value)) else "undefined"


def mean_sd(mean: float, sd: float) -> str:
    return f"{number(mean)} ± {float(sd):.3f}" if math.isfinite(float(sd)) else number(mean)


def _one(directory: Path) -> tuple[list[str], dict]:
    receipt, tables = read_completed(directory, (
        "per_network", "association_seed_summary", "association_seed_aggregate",
        "ae_reconstruction_seed_summary", "ae_reconstruction_seed_aggregate"))
    if receipt["response_in_training_or_selection"] is not False:
        raise ValueError("Figure 1 response selection boundary changed")
    ledger_path = directory / "frozen_selection_ledger.json"
    if sha(ledger_path) != receipt["frozen_selection_ledger_sha256"]:
        raise ValueError("Figure 1 freeze ledger changed")
    ledger = json.loads(ledger_path.read_text())
    if ledger["status"] != "all_three_encoder_selections_frozen_before_heldout_read":
        raise ValueError("Figure 1 held-out freeze gate missing")
    network = tables["per_network"]
    association = tables["association_seed_summary"]
    aggregate = tables["association_seed_aggregate"]
    reconstruction = tables["ae_reconstruction_seed_summary"]
    recon_aggregate = tables["ae_reconstruction_seed_aggregate"]
    expected = {(arm, seed, source) for arm in ("warm", "spatial_jepa")
                for seed in SEEDS for source in SOURCES}
    if set(zip(association.arm, association.seed, association.source)) != expected:
        raise ValueError("Figure 1 seed/source/arm coverage changed")
    if set(zip(reconstruction.arm, reconstruction.seed, reconstruction.source)) != expected:
        raise ValueError("Figure 1 reconstruction coverage changed")
    if len(network) != 960 or len(association) != 12 or len(reconstruction) != 12:
        raise ValueError("Figure 1 table sizes changed")
    for (arm, seed, source), part in network.groupby(["arm", "seed", "source"]):
        if sorted(part.trajectory_id.tolist()) != list(range(40, 120)):
            raise ValueError(f"Figure 1 identities changed: {arm}/{seed}/{source}")
        a = association.loc[association.arm.eq(arm) & association.seed.eq(seed)
                            & association.source.eq(source)].iloc[0]
        r = reconstruction.loc[reconstruction.arm.eq(arm) & reconstruction.seed.eq(seed)
                               & reconstruction.source.eq(source)].iloc[0]
        association_valid = np.isfinite(part[["z0", "z1", "true_p_ratio"]].to_numpy()).all(axis=1)
        reconstruction_valid = np.isfinite(part[["true_p_ratio", "reconstructed_p_ratio"]].to_numpy()).all(axis=1)
        if (int(a.valid), int(a.total)) != (int(association_valid.sum()), 80):
            raise ValueError("Figure 1 association validity disagrees with per-network data")
        if (int(r.valid), int(r.total)) != (int(reconstruction_valid.sum()), 80):
            raise ValueError("Figure 1 reconstruction validity disagrees with per-network data")
        for axis in ("z0", "z1"):
            for method in ("pearson", "spearman"):
                value = part.loc[association_valid, axis].corr(
                    part.loc[association_valid, "true_p_ratio"], method=method)
                recorded = float(a[f"{axis}_{method}"])
                if not (math.isnan(value) and math.isnan(recorded)) and not math.isclose(
                    value, recorded, rel_tol=0, abs_tol=1e-10
                ):
                    raise ValueError(f"Figure 1 correlation changed: {arm}/{seed}/{source}/{axis}/{method}")
        truth = part.loc[reconstruction_valid, "true_p_ratio"].to_numpy(float)
        predicted = part.loc[reconstruction_valid, "reconstructed_p_ratio"].to_numpy(float)
        denominator = float(np.square(truth - truth.mean()).sum()) if len(truth) else math.nan
        score = 1 - float(np.square(predicted - truth).sum()) / denominator if denominator > 0 else math.nan
        recorded = float(r.p_ratio_r2)
        if not (math.isnan(score) and math.isnan(recorded)) and not math.isclose(
            score, recorded, rel_tol=0, abs_tol=1e-9
        ):
            raise ValueError(f"Figure 1 reconstruction R2 changed: {arm}/{seed}/{source}")
    if len(aggregate) != 16 or len(recon_aggregate) != 4:
        raise ValueError("Figure 1 seed aggregates incomplete")
    lines = ["## Figure 1 — raw initial coordinates and reconstructed response", "",
             "Folded physical frame-499 endpoint $p$ uses fixed frame-zero 10% boundary sides. "
             "Initial coordinates use frame 0; AE reconstruction uses the observed frame 499. "
             "These are separate association and reconstruction scores. IDs 40–119/source were "
             "opened after all three selected encoders froze. No response entered training or selection.", ""]
    for seed in SEEDS:
        entry = ledger["selection"][str(seed)]
        lines.append(f"- JEPA seed {seed}: selected epoch {entry['selected_epoch']}; "
                     f"representation changed={str(entry['representation_changed']).lower()} "
                     f"({entry['changed_tensor_count']} changed tensors; maximum parameter delta "
                     f"{float(entry['max_abs_parameter_change_from_warm']):.3g}).")
    lines += ["", "| Source | Encoder | Raw $z_0$: Pearson $r$; Spearman $\\rho$ | "
              "Raw $z_1$: Pearson $r$; Spearman $\\rho$ | AE reconstruction $R^2$ | Valid/total per seed: association; reconstruction |",
              "| --- | --- | --- | --- | --- | --- |"]
    for source in SOURCES:
        for arm in ("spatial_jepa", "warm"):
            block = aggregate.loc[aggregate.source.eq(source) & aggregate.arm.eq(arm)]
            rec = recon_aggregate.loc[recon_aggregate.source.eq(source) & recon_aggregate.arm.eq(arm)]
            if len(block) != 4 or len(rec) != 1:
                raise ValueError("Figure 1 aggregate source coverage changed")
            def corr(axis: str) -> str:
                pearson = block.loc[block.coordinate.eq(axis) & block.correlation.eq("pearson")].iloc[0]
                spearman = block.loc[block.coordinate.eq(axis) & block.correlation.eq("spearman")].iloc[0]
                return (f"{mean_sd(pearson.signed_mean, pearson.signed_sample_sd)} "
                        f"(|r| {mean_sd(pearson.absolute_mean, pearson.absolute_sample_sd)}); "
                        f"{mean_sd(spearman.signed_mean, spearman.signed_sample_sd)} "
                        f"(|ρ| {mean_sd(spearman.absolute_mean, spearman.absolute_sample_sd)})")
            row = rec.iloc[0]
            assoc = block.iloc[0]
            lines.append(f"| {source} | {arm} | {corr('z0')} | {corr('z1')} | "
                         f"{mean_sd(row.mean_p_ratio_r2, row.sample_sd_p_ratio_r2)} | "
                         f"{int(assoc.valid_min)}–{int(assoc.valid_max)}/80; "
                         f"{int(row.valid_min)}–{int(row.valid_max)}/80 |")
    lines += ["", "Per-seed signed and absolute correlations, R², and validity are in the "
              "Figure 1 CSV artifacts; an undefined correlation or R² stays undefined.", ""]
    return lines, {"receipt_sha256": sha(directory / "completed.json"),
                   "ledger_sha256": sha(ledger_path), "host": receipt["host"],
                   "environment": receipt["environment"]}


def _two(directory: Path) -> tuple[list[str], dict]:
    receipt, tables = read_completed(directory, ("per_network", "plot_curves"))
    if receipt["response_used_for_training_or_selection"] is not False or receipt["final_test_used"] is not False:
        raise ValueError("Figure 2 training/evaluation boundary changed")
    coefficients_path = directory / "coefficients_frozen.json"
    if sha(coefficients_path) != receipt["coefficients_sha256"]:
        raise ValueError("Figure 2 calibration coefficients changed")
    coefficients = json.loads(coefficients_path.read_text())
    if coefficients["status"] != "frozen_before_evaluation":
        raise ValueError("Figure 2 calibration freeze missing")
    selected = json.loads((directory.parent / "forty_s123/ae_selected_frozen.json").read_text())
    if selected["selected_ae_sha256"] != receipt["selected_ae_sha256"] or selected["selected_epoch"] != receipt["selected_epoch"]:
        raise ValueError("Figure 2 selected encoder changed")
    if len(tables["plot_curves"]) != 2 * 2 * 2 * 40 * 21:
        raise ValueError("Figure 2 plotted curve coverage changed")
    network = tables["per_network"]
    if len(network) != 2 * 2 * 2 * 2 * 40:
        raise ValueError("Figure 2 score coverage changed")
    lines = ["## Figure 2 — early normalized deformation shapes", "",
             "Calibration IDs 60–79/source fixed the strain-mixture directions before "
             "evaluation on IDs 80–119/source. Frames 0–20 are 200 MD steps apart. "
             "Each curve is divided by its own frame-20 endpoint when valid; chord residuals "
             "subtract the normalized endpoint line. The time template is the mean "
             "calibration latent path, not an evaluation-fitted curve.", "",
             f"- JEPA seed 123: selected epoch {selected['selected_epoch']}; "
             f"representation changed={str(selected['representation_changed']).lower()} "
             f"({selected['changed_tensor_count']} changed tensors).", "",
             "| Encoder | Source/axis | Valid fixed mixture; time template | "
             "Median shape RMSE: mixture; template | Median bend discrepancy: mixture; template | "
             "Paired wins mixture/template/tie: shape; bend (valid/40) |",
             "| --- | --- | --- | --- | --- | --- |"]
    recorded_summary = {(item["arm"], item["source"], item["axis"], item["method"]): item
                        for item in receipt["summary"]}
    recorded_pairs = {(item["arm"], item["source"], item["axis"], item["metric"]): item
                      for item in receipt["paired_vs_template"]}
    if len(recorded_summary) != 16 or len(receipt["summary"]) != 16 or len(recorded_pairs) != 16 or len(receipt["paired_vs_template"]) != 16:
        raise ValueError("Figure 2 receipt has incomplete or duplicate summary groups")
    invalid = []
    for arm in ("spatial_jepa", "warm_ae"):
        for source in SOURCES:
            for axis in ("dz0", "dz1"):
                group = network.loc[network.arm.eq(arm) & network.source.eq(source)
                                    & network.axis.eq(axis)]
                methods = {method: part.set_index("trajectory_id").sort_index()
                           for method, part in group.groupby("method")}
                if set(methods) != {"calibration_best", "latent_time_shape_template"}:
                    raise ValueError(f"Figure 2 methods changed: {arm}/{source}/{axis}")
                mix, template = methods["calibration_best"], methods["latent_time_shape_template"]
                if mix.index.tolist() != list(range(80, 120)) or template.index.tolist() != list(range(80, 120)):
                    raise ValueError(f"Figure 2 evaluation IDs changed: {arm}/{source}/{axis}")
                medians = {}
                for method, part in methods.items():
                    good = part.loc[part.shape_valid]
                    item = recorded_summary[(arm, source, axis, method)]
                    if (len(good), len(part)) != (item["valid"], item["total"]):
                        raise ValueError("Figure 2 summary validity mismatch")
                    for metric in ("shape_rmse", "bend_discrepancy"):
                        measured = float(good[metric].median()) if len(good) else math.nan
                        saved = item[f"median_{metric}"]
                        if not (math.isnan(measured) and saved is None) and not math.isclose(
                            measured, float(saved), rel_tol=0, abs_tol=1e-9
                        ):
                            raise ValueError("Figure 2 median changed")
                        medians[method, metric] = measured
                    if item["invalid_ids"]:
                        invalid.append(f"{arm}/{source}/{axis}/{method}: {item['invalid_ids']}")
                win_text = []
                for metric in ("shape_rmse", "bend_discrepancy"):
                    a = mix[metric].to_numpy(float)
                    b = template[metric].to_numpy(float)
                    valid = mix.shape_valid.to_numpy(bool) & template.shape_valid.to_numpy(bool) & np.isfinite(a) & np.isfinite(b)
                    diff = a[valid] - b[valid]
                    wins = (int((diff < 0).sum()), int((diff > 0).sum()), int((diff == 0).sum()))
                    item = recorded_pairs[(arm, source, axis, metric)]
                    if wins != (item["physical_better"], item["template_better"], item["ties"]) or int(valid.sum()) != item["valid"]:
                        raise ValueError("Figure 2 paired wins changed")
                    win_text.append(f"{wins[0]}/{wins[1]}/{wins[2]} ({int(valid.sum())}/40)")
                lines.append(f"| {arm} | {source}/{axis} | "
                             f"{recorded_summary[(arm, source, axis, 'calibration_best')]['valid']}/40; "
                             f"{recorded_summary[(arm, source, axis, 'latent_time_shape_template')]['valid']}/40 | "
                             f"{number(medians['calibration_best', 'shape_rmse'])}; "
                             f"{number(medians['latent_time_shape_template', 'shape_rmse'])} | "
                             f"{number(medians['calibration_best', 'bend_discrepancy'])}; "
                             f"{number(medians['latent_time_shape_template', 'bend_discrepancy'])} | "
                             f"{win_text[0]}; {win_text[1]} |")
    if invalid:
        lines += ["", "Invalid endpoint IDs retained in denominators: " + "; ".join(invalid) + "."]
    lines.append("")
    return lines, {"receipt_sha256": sha(directory / "completed.json"),
                   "coefficients_sha256": sha(coefficients_path),
                   "selected_receipt_sha256": sha(directory.parent / "forty_s123/ae_selected_frozen.json"),
                   "host": receipt["host"], "environment": receipt["environment"]}


def build_block(one_directory: Path, two_directory: Path) -> tuple[str, dict]:
    one_lines, one_provenance = _one(one_directory)
    two_lines, two_provenance = _two(two_directory)
    text = "\n".join([
        "# Low-temperature spatial JEPA: Figures 1 and 2", "",
        "Frozen low-temperature study; no predictor or engineering result is inferred here. "
        "The Figure 1 folded physical endpoint estimator is distinct from the "
        "time-fit response used in thermal forecasting.", "",
        *one_lines, *two_lines,
        "Evidence: [study protocol](../../../hpc/experiments/paper_jepa_lowt_v1/protocol.json), "
        "[Figure 1 receipt](one_evaluation/completed.json), "
        "[Figure 2 receipt](two_evaluation/completed.json).",
        "",
    ])
    return text, {"one": one_provenance, "two": two_provenance}


def update_index(block_sha256: str) -> None:
    import_file = INDEX
    link = (f"{BEGIN}\nCompleted low-temperature spatial JEPA result: "
            f"[source-wise Figure 1/2 metrics](../results/paper_jepa_lowt_v1/collection.md) "
            f"(SHA-256 `{block_sha256}`). Warm controls, selected epochs and all valid/total "
            f"counts are retained in that result block and its frozen receipts.\n{END}\n")
    lock_path = RESULTS / "collection_index.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = import_file.read_text()
        if SECTION not in original:
            raise ValueError("Low-temperature JEPA section missing from experiment index")
        if BEGIN in original or END in original:
            begin = original.index(BEGIN)
            end = original.index(END) + len(END)
            if original[begin:end] != link.rstrip("\n"):
                raise ValueError("Existing collection index block differs; inspect before editing")
            return
        start = original.index(SECTION)
        next_heading = re.search(r"(?m)^### ", original[start + len(SECTION):])
        stop = start + len(SECTION) + next_heading.start() if next_heading else len(original)
        section = original[start:stop]
        section = section.replace(
            "PC submission pending SSH authentication. Four fits outstanding, no job IDs or measured low-temperature JEPA outcomes. ", "")
        updated = original[:start] + section.rstrip() + "\n\n" + link + "\n" + original[stop:]
        # Check once more before atomic replacement; an uncoordinated writer must not be silently overwritten.
        if import_file.read_text() != original:
            raise RuntimeError("Experiment index changed during collection")
        with tempfile.NamedTemporaryFile("w", dir=import_file.parent,
                                         prefix="experiment_results_index.collect.", delete=False) as tmp:
            tmp.write(updated)
            temporary = Path(tmp.name)
        os.chmod(temporary, import_file.stat().st_mode)
        temporary.replace(import_file)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    block, inputs = build_block(RESULTS / "one_evaluation", RESULTS / "two_evaluation")
    submission_path = RESULTS / "pbs_submission.json"
    submission = json.loads(submission_path.read_text())
    jobs = submission["jobs"]
    if any(jobs[stage]["status"] != "submitted" or not jobs[stage].get("job_id")
           for stage in ("one_123", "one_456", "one_786", "forty_123", "figure_one", "figure_two")):
        raise ValueError("PBS job identities are incomplete")
    job_text = ", ".join(f"{stage} {jobs[stage]['job_id']}" for stage in
                         ("one_123", "one_456", "one_786", "forty_123", "figure_one", "figure_two"))
    block += f"PBS jobs: {job_text}. [Submission receipt](pbs_submission.json).\n"
    inputs["submission"] = {"receipt_sha256": sha(submission_path),
                            "job_ids": {stage: row["job_id"] for stage, row in jobs.items() if "job_id" in row}}
    output = RESULTS / "collection.md"
    if output.exists():
        if output.read_text() != block:
            raise ValueError("Existing collected result differs; preserve and inspect it")
    else:
        with tempfile.NamedTemporaryFile("w", dir=RESULTS, prefix="collection.md.pending.", delete=False) as tmp:
            tmp.write(block)
            temporary = Path(tmp.name)
        temporary.replace(output)
    digest = sha(output)
    completed = {"status": "completed", "study": "paper_jepa_lowt_v1",
                 "result_file": str(output.relative_to(ROOT)), "result_sha256": digest,
                 "index_file": str(INDEX.relative_to(ROOT)),
                 "collector_sha256": sha(Path(__file__)),
                 "host": platform.node(), "environment": sys.executable,
                 "evaluation_inputs": inputs}
    receipt = RESULTS / "collection_completed.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        stable = set(completed) - {"host", "environment"}
        if any(previous.get(key) != completed[key] for key in stable):
            raise ValueError("Existing collection receipt differs")
    else:
        previous = None
    update_index(digest)
    if previous is None:
        temporary = receipt.with_suffix(".json.pending")
        temporary.write_text(json.dumps(completed, indent=2, sort_keys=True) + "\n")
        temporary.replace(receipt)
    print(f"COLLECTED {output} {digest}", flush=True)


if __name__ == "__main__":
    main()
