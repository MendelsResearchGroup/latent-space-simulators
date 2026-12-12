"""Validation-only frozen-selection comparison; run only after all fits freeze."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OLD=ROOT/"notebooks/results/mixed200_reduced_rich_prop_60_40_100"
MULTI=ROOT/"notebooks/results/mixed200_multistep_training_v1"
OUT=ROOT/"notebooks/results/mixed200_graph_context_v1"
CODE=Path(__file__).resolve().parent
P=json.loads((CODE/"protocol.json").read_text())

spec=importlib.util.spec_from_file_location("frozen_multistep_collector",MULTI/"code_v1/collect.py")
if spec is None or spec.loader is None:
    raise RuntimeError("Frozen multistep selected-check helper missing")
oldcollect=importlib.util.module_from_spec(spec)
spec.loader.exec_module(oldcollect)


def main():
    if oldcollect.sha(MULTI/"code_v1/manifest.json") != P["matched_multistep_code_manifest_sha256"]:
        raise ValueError("Frozen selected-check helper manifest changed")
    receipt=json.loads((OLD/"cache/receipt.json").read_text())
    ae_path=OLD/"validation_ae_source_horizon_summary.csv"
    if oldcollect.sha(ae_path) != receipt["validation_ae_summary_sha256"] or \
            oldcollect.sha(OLD/"cache/receipt.json") != P["prepared_cache_receipt_sha256"]:
        raise ValueError("Frozen AE validation summary changed")
    ae=pd.read_csv(ae_path)
    expected={(s,h) for s in P["sources"] for h in (100,150,200)}
    if set(zip(ae.source,ae.horizon)) != expected or len(ae) != len(expected):
        raise ValueError("AE validation source/horizon rows changed")
    ae.to_csv(OUT/"validation_ae_source_horizon.csv",index=False)
    rows=[]
    selected_hashes={}
    arms=("legacy_attention_k16","curriculum_truncated","neighbor_mp","local_control")
    for seed in P["seeds"]:
        locations={
            "legacy_attention_k16":OLD/f"history_attention_s{seed}",
            "curriculum_truncated":MULTI/f"curriculum_truncated_s{seed}",
            "neighbor_mp":OUT/f"neighbor_mp_s{seed}",
            "local_control":OUT/f"local_control_s{seed}"}
        for arm in arms:
            folder=locations[arm]
            if not (folder/"selected_frozen.json").exists():
                raise FileNotFoundError(f"Required selected checkpoint not frozen: {folder}")
            if arm=="legacy_attention_k16":
                selected_hashes[f"{arm}_s{seed}"]=oldcollect.selected(
                    rows,arm,seed,folder,P["warm_checkpoints"][str(seed)]["sha256"])
            else:
                selected_hashes[f"{arm}_s{seed}"]=oldcollect.selected(rows,arm,seed,folder)
    table=pd.DataFrame(rows).sort_values(["model","seed","source","horizon"])
    if len(table) != len(arms)*len(P["seeds"])*len(expected) or \
            set(zip(table.source,table.horizon)) != expected:
        raise ValueError("Selected validation comparison rows incomplete")
    h200_rows=table[table.horizon.eq(200)]
    if any(int(row.valid) != 40 or int(row.true_valid) != 40 or int(row.total) != 40
           for row in h200_rows.itertuples()):
        raise ValueError("Selected h200 validation comparison lost full40/40 validity")
    detail_path=OUT/"validation_selected_source_horizon.csv"
    table.to_csv(detail_path,index=False)
    table["finite_metric"] = np.isfinite(table.p_ratio_r2.to_numpy(float))
    table["finite_r2"] = table.p_ratio_r2.where(table.finite_metric)
    paired=table.groupby(["model","source","horizon"],as_index=False).agg(
        seed_count=("seed","nunique"),
        finite_metric_seed_count=("finite_metric","sum"),
        p_ratio_r2_seed_mean=("finite_r2","mean"),
        p_ratio_r2_seed_sd=("finite_r2","std"),
        minimum_valid=("valid","min"),minimum_total=("total","min"),
        minimum_true_valid=("true_valid","min"),
        maximum_pred_nonfinite=("pred_nonfinite","max"))
    if any(paired.seed_count.ne(2)):
        raise ValueError("Two-seed comparison incomplete")
    paired.loc[paired.finite_metric_seed_count.ne(2),
               ["p_ratio_r2_seed_mean","p_ratio_r2_seed_sd"]] = np.nan
    if any(paired[paired.horizon.eq(200)].finite_metric_seed_count.ne(2)):
        raise ValueError("Selected h200 response metric undefined")
    paired_path=OUT/"validation_two_seed_source_horizon.csv"
    paired.to_csv(paired_path,index=False)
    wide=table.pivot(index=["seed","source","horizon"],columns="model",values="finite_r2")
    if wide.loc[wide.index.get_level_values("horizon") == 200].isna().any().any():
        raise ValueError("Paired h200 validation comparison incomplete")
    delta=(wide["neighbor_mp"]-wide["local_control"]).rename("neighbor_minus_local_r2").reset_index()
    delta_path=OUT/"validation_neighbor_minus_local_by_seed.csv"
    delta.to_csv(delta_path,index=False)
    delta_summary=delta.groupby(["source","horizon"],as_index=False).agg(
        two_seed_mean=("neighbor_minus_local_r2","mean"),
        two_seed_sample_sd=("neighbor_minus_local_r2","std"),
        seed_count=("seed","nunique"),
        finite_paired_seed_count=("neighbor_minus_local_r2","count"))
    delta_summary.loc[delta_summary.finite_paired_seed_count.ne(2),
                      ["two_seed_mean","two_seed_sample_sd"]] = np.nan
    delta_summary_path=OUT/"validation_neighbor_minus_local_summary.csv"
    delta_summary.to_csv(delta_summary_path,index=False)
    h200=paired[paired.horizon.eq(200)].set_index(["model","source"])
    flags={}
    for arm in P["arms"]:
        stiffness=float(h200.loc[(arm,"stiffness_mixed"),"p_ratio_r2_seed_mean"] -
                        h200.loc[("legacy_attention_k16","stiffness_mixed"),"p_ratio_r2_seed_mean"])
        node=float(h200.loc[(arm,"node_mixed"),"p_ratio_r2_seed_mean"] -
                   h200.loc[("legacy_attention_k16","node_mixed"),"p_ratio_r2_seed_mean"])
        flags[arm]={"stiffness_gain_vs_legacy_attention":stiffness,
                    "node_gain_vs_legacy_attention":node,
                    "useful_interpretation_flag_only":bool(stiffness>=.05 and node>=-.02)}
    report={"status":"completed","split":"validation_ids_60_99_per_source",
        "selected_checkpoint_sha256":selected_hashes,
        "ae_summary_sha256":oldcollect.sha(ae_path),
        "validation_ae_source_horizon_sha256":oldcollect.sha(OUT/"validation_ae_source_horizon.csv"),
        "validation_selected_source_horizon_sha256":oldcollect.sha(detail_path),
        "validation_two_seed_source_horizon_sha256":oldcollect.sha(paired_path),
        "validation_neighbor_minus_local_by_seed_sha256":oldcollect.sha(delta_path),
        "validation_neighbor_minus_local_summary_sha256":oldcollect.sha(delta_summary_path),
        "interpretation_flags_not_selection":flags,
        "connectivity_claim_requires_neighbor_outperform_matched_local":True,
        "final_test_used":False}
    (OUT/"validation_collected.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
