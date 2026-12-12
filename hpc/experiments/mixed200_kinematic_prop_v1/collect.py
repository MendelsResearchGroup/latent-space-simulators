"""Collect frozen validation outcomes only; no test cache is opened."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OLD = ROOT / "notebooks/results/mixed200_reduced_rich_prop_60_40_100"
OUT = ROOT / "notebooks/results/mixed200_kinematic_prop_v1"
P = json.loads((Path(__file__).parent / "protocol.json").read_text())


def sha(path):
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    old_receipt = json.loads((OLD / "cache/receipt.json").read_text())
    ae_file = OLD / "validation_ae_source_horizon_summary.csv"
    if sha(ae_file) != old_receipt["validation_ae_summary_sha256"]:
        raise ValueError("frozen validation AE summary changed")
    ae = pd.read_csv(ae_file)
    rows = []
    for _, row in ae.iterrows():
        rows.append({"model": "ae_reconstruction", "seed": 123, **row.to_dict()})
    checkpoint_hashes = {}
    failures = []
    def append_selected(model_name, folder, seed, *, historical):
        frozen_path = folder / "selected_frozen.json"
        if not frozen_path.exists():
            if historical:
                raise FileNotFoundError(frozen_path)
            fit_path = folder / "fit_completed.json"
            fit = json.loads(fit_path.read_text())
            if fit["status"] != "selection_failure":
                raise ValueError(f"missing selected artifact despite nonfailure: {folder}")
            failures.append({"arm": model_name, "seed": seed, "status": "selection_failure",
                             "fit_completed_sha256": sha(fit_path)})
            return
        frozen = json.loads(frozen_path.read_text())
        if frozen["status"] != ("frozen_before_final_test" if historical else "frozen_before_any_new_test") or frozen["test_response_used"]:
            raise ValueError("checkpoint not frozen before test")
        checkpoint = folder / "best_response.pt"
        if sha(checkpoint) != frozen["selected_checkpoint_sha256"]:
            raise ValueError("selected checkpoint hash changed")
        epoch = frozen["selected_epoch"]
        summary_path = folder / "validation" / f"epoch_{epoch:03d}" / "source_horizon_summary.csv"
        history = json.loads((folder / "validation_history.json").read_text())
        check = next(r for r in history if r["epoch"] == epoch)
        if sha(summary_path) != check["summary_sha256"]:
            raise ValueError("selected validation summary hash changed")
        for _, row in pd.read_csv(summary_path).iterrows():
            rows.append({"model": model_name, "seed": seed, **row.to_dict()})
        checkpoint_hashes[f"{model_name}_s{seed}"] = sha(checkpoint)

    for seed in P["seeds"]:
        append_selected("frozen_delta_k16", OLD / f"history_mean_s{seed}", seed, historical=True)
    for arm in P["arms"]:
        for seed in P["seeds"]:
            append_selected(arm, OUT / f"{arm}_s{seed}", seed, historical=False)
    detail = pd.DataFrame(rows).sort_values(["model", "seed", "source", "horizon"])
    detail.to_csv(OUT / "validation_source_horizon_by_seed.csv", index=False)
    detail["finite_r2"] = detail.p_ratio_r2.notna() & detail.p_ratio_r2.map(lambda x: abs(x) < float("inf"))
    summary = (detail.groupby(["model", "source", "horizon"], as_index=False)
               .agg(seed_count=("seed", "size"), mean_r2=("p_ratio_r2", "mean"),
                    sd_r2=("p_ratio_r2", "std"), finite_r2_seed_count=("finite_r2", "sum"),
                    valid_sum=("valid", "sum"),
                    total_sum=("total", "sum")))
    summary.to_csv(OUT / "validation_source_horizon_seed_summary.csv", index=False)
    (OUT / "validation_collected.json").write_text(json.dumps({
        "status": "completed", "split": "validation_ids_60_99_per_source",
        "checkpoint_sha256": checkpoint_hashes,
        "selection_failures": failures,
        "ae_summary_sha256": sha(ae_file),
        "by_seed_sha256": sha(OUT / "validation_source_horizon_by_seed.csv"),
        "seed_summary_sha256": sha(OUT / "validation_source_horizon_seed_summary.csv"),
        "final_test_used": False}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
