"""Collect robust-fit validation selections; keep AE reconstruction separate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = ROOT / "notebooks/results/mixed200_robust_multistep_v1"
P = json.loads((Path(__file__).parent / "protocol.json").read_text())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected(rows: list, model: str, seed: int, folder: Path, expected: str | None = None) -> str:
    frozen = json.loads((folder / "selected_frozen.json").read_text())
    completed = json.loads((folder / "fit_completed.json").read_text())
    if frozen["test_response_used"] or \
            sha(folder / "fit_completed.json") != frozen["fit_completed_sha256"] or \
            completed["status"] != "completed":
        raise ValueError(f"Invalid frozen selection receipt: {model}/seed{seed}")
    checkpoint = folder / "best_response.pt"
    if sha(checkpoint) != frozen["selected_checkpoint_sha256"] or \
            (expected is not None and sha(checkpoint) != expected):
        raise ValueError(f"Selected checkpoint identity changed: {model}/seed{seed}")
    history_path = folder / "validation_history.json"
    if sha(history_path) != frozen["validation_history_sha256"]:
        raise ValueError("Validation history changed after selection")
    history = json.loads(history_path.read_text())
    best_epoch, best_score = None, None
    for check in history:
        if check["eligible"] and (best_score is None or check["score"] > best_score + 1e-4):
            best_epoch, best_score = check["epoch"], check["score"]
    if best_epoch != frozen["selected_epoch"] or \
            abs(best_score - frozen["selection_validation_h200_mean_r2"]) > 1e-12:
        raise ValueError(f"Validation selection replay failed: {model}/seed{seed}")
    check = next(x for x in history if x["epoch"] == best_epoch)
    folder_epoch = folder / "validation" / f"epoch_{best_epoch:03d}"
    summary_path = folder_epoch / "source_horizon_summary.csv"
    rows_path = folder_epoch / "per_network.csv"
    if sha(summary_path) != check["summary_sha256"] or sha(rows_path) != check["per_network_sha256"]:
        raise ValueError("Selected validation rows changed")
    summary = pd.read_csv(summary_path)
    h200 = summary[summary.horizon.eq(200)].set_index("source")
    for source in P["sources"]:
        if int(h200.loc[source, "valid"]) != 40 or int(h200.loc[source, "total"]) != 40 or \
                int(h200.loc[source, "true_valid"]) != 40 or \
                int(h200.loc[source, "pred_nonfinite"]) != 0 or \
                not np.isfinite(float(h200.loc[source, "p_ratio_r2"])):
            raise ValueError("Selected checkpoint lost full source validity")
    for _, item in summary.iterrows():
        rows.append({"model": model, "seed": seed, **item.to_dict()})
    return sha(checkpoint)


def collect_or_failure(rows: list, failures: list, hashes: dict, model: str,
                       arm: str, seed: int, folder: Path) -> None:
    key = f"{arm}_s{seed}"
    if (folder / "selected_frozen.json").exists():
        hashes[key] = selected(rows, model, seed, folder)
        return
    completed_path = folder / "fit_completed.json"
    completed = json.loads(completed_path.read_text())
    if completed["status"] != "selection_failure":
        raise ValueError(f"Missing selected artifact for active/nonfailed job: {key}")
    failures.append({"arm": arm, "seed": seed, "status": "selection_failure",
                     "fit_completed_sha256": sha(completed_path)})


def main() -> None:
    receipt = json.loads((OLD / "cache/receipt.json").read_text())
    ae_path = OLD / "validation_ae_source_horizon_summary.csv"
    if sha(ae_path) != receipt["validation_ae_summary_sha256"]:
        raise ValueError("Frozen AE validation summary changed")
    rows = [{"model": "ae_reconstruction", "seed": None, **item.to_dict()}
            for _, item in pd.read_csv(ae_path).iterrows()]
    selected_hashes = {}
    failures = []
    for seed in P["seeds"]:
        key = f"history_attention_s{seed}"
        selected_hashes[key] = selected(rows, "frozen_attention_k16", seed, OLD / key,
                                        P["warm_checkpoints"][str(seed)]["sha256"])
        collect_or_failure(rows, failures, selected_hashes, "fixed_truncated_mse",
                           "fixed_truncated", seed,
                           ROOT / P["matched_control_artifacts"].format(seed=seed))
        for arm in P["arms"]:
            key = f"{arm}_s{seed}"
            collect_or_failure(rows, failures, selected_hashes, arm, arm, seed, OUT / key)
    table = pd.DataFrame(rows).sort_values(["model", "seed", "source", "horizon"], na_position="first")
    target = OUT / "validation_source_horizon.csv"
    table.to_csv(target, index=False)
    paired_rows = []
    for (model, source, horizon), group in table[table.seed.notna()].groupby(
            ["model", "source", "horizon"], sort=True):
        metrics = pd.to_numeric(group.p_ratio_r2, errors="raise").to_numpy(dtype=float)
        finite = metrics[np.isfinite(metrics)]
        paired_rows.append({"model": model, "source": source, "horizon": int(horizon),
            "seed_count": int(group.seed.nunique()),
            "finite_metric_seed_count": int(len(finite)),
            "p_ratio_r2_seed_mean": float(np.mean(finite)) if len(finite) else np.nan,
            "p_ratio_r2_seed_sd": float(np.std(finite, ddof=1)) if len(finite) >= 2 else np.nan,
            "minimum_valid": int(group.valid.min()), "minimum_total": int(group.total.min()),
            "minimum_true_valid": int(group.true_valid.min()),
            "maximum_pred_nonfinite": int(group.pred_nonfinite.max())})
    paired = pd.DataFrame(paired_rows)
    pair_target = OUT / "validation_two_seed_source_horizon.csv"
    paired.to_csv(pair_target, index=False)
    old = paired[(paired.model == "frozen_attention_k16") & paired.horizon.eq(200)].set_index("source")
    if len(old) != 2 or any(int(old.loc[source, "finite_metric_seed_count"]) != 2 or
                            int(old.loc[source, "minimum_valid"]) != 40 for source in P["sources"]):
        raise ValueError("Frozen attention pair incomplete")
    for source in P["sources"]:
        if abs(float(old.loc[source, "p_ratio_r2_seed_mean"]) -
               P["frozen_attention_pair_validation_h200_mean_r2"][source]) > 1e-12:
            raise ValueError("Frozen attention pair mean changed")
    def complete_pair(model: str) -> tuple[bool, pd.DataFrame]:
        part = paired[(paired.model == model) & paired.horizon.eq(200)].set_index("source")
        full = len(part) == 2 and all(
            int(part.loc[source, "seed_count"]) == 2 and
            int(part.loc[source, "finite_metric_seed_count"]) == 2 and
            int(part.loc[source, "minimum_true_valid"]) == 40 and
            int(part.loc[source, "minimum_valid"]) == 40 and
            int(part.loc[source, "minimum_total"]) == 40 and
            int(part.loc[source, "maximum_pred_nonfinite"]) == 0 and
            np.isfinite(float(part.loc[source, "p_ratio_r2_seed_mean"]))
            for source in P["sources"])
        return bool(full), part

    old_full, old = complete_pair("frozen_attention_k16")
    if not old_full:
        raise ValueError("Frozen attention h200 pair incomplete")
    matched_full, matched = complete_pair("fixed_truncated_mse")
    flags = {}
    for arm in P["arms"]:
        full, part = complete_pair(arm)
        flags[arm] = {"two_seed_full40_each": bool(full),
                      "useful_interpretation_flag_only": bool(full and
                          float(part.loc["stiffness_mixed", "p_ratio_r2_seed_mean"] -
                                old.loc["stiffness_mixed", "p_ratio_r2_seed_mean"]) >= .05 and
                          float(part.loc["node_mixed", "p_ratio_r2_seed_mean"] -
                                old.loc["node_mixed", "p_ratio_r2_seed_mean"]) >= -.02)}
        flags[arm]["matched_fixed_truncated_mse_two_seed_full40_each"] = matched_full
        flags[arm]["robust_minus_matched_mse_h200_seed_mean_r2"] = (
            {source: float(part.loc[source, "p_ratio_r2_seed_mean"] -
                           matched.loc[source, "p_ratio_r2_seed_mean"])
             for source in P["sources"]} if full and matched_full else None)
    (OUT / "validation_collected.json").write_text(json.dumps({
        "status": "completed", "split": "validation_ids_60_99_per_source",
        "selected_checkpoint_sha256": selected_hashes,
        "selection_failures": failures, "ae_summary_sha256": sha(ae_path),
        "ae_reconstruction_reported_separately_from_autonomous_rollout": True,
        "source_horizon_sha256": sha(target),
        "two_seed_source_horizon_sha256": sha(pair_target),
        "interpretation_flags_not_checkpoint_selection": flags,
        "final_test_used": False,
    }, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
