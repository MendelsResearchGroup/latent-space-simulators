"""Evaluation-only extra-network parity audit for the frozen reduced-T AE."""
from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import common as M
import latent as L
from lss.dynamics.experiment import resolve_train_val_test
from lss.dynamics.response_metrics import scalar_prediction_metrics
from lss.plotting import PAPER_COLORS, apply_editorial_style

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT/"notebooks/results/mixed200_reduced_heldout_expansion"
PROTOCOL = json.loads((CODE/"protocol.json").read_text())
HORIZONS = (10,20,50,100,150,200)


def audit_inputs():
    assert M.sha(ROOT/PROTOCOL["frozen_ae"]) == PROTOCOL["frozen_ae_sha256"]
    manifest_path,split_path = ROOT/PROTOCOL["data_manifest"],ROOT/PROTOCOL["split"]
    manifest,split = json.loads(manifest_path.read_text()),json.loads(split_path.read_text())
    assert manifest["status"] == "complete" and split["sources"] == PROTOCOL["sources"]
    train = split["train_ids_by_count"]["20"]
    extra = sorted(set(range(60))-set(train))
    assert extra == PROTOCOL["additional_ids"] and len(extra)==40
    assert split["validation_ids"] == list(range(60,80))
    assert split["development_ids"] == list(range(80,120))
    assert split["reserved_final_ids_start"] == 120
    assert not set(extra)&(set(train)|set(split["validation_ids"])|set(split["development_ids"]))
    bundle = torch.load(ROOT/PROTOCOL["frozen_ae"],map_location="cpu",weights_only=False)
    assert bundle["latent_dim"]==2 and bundle["target"]=="raw" and bundle["seed"]==123
    assert bundle["training_last_frame"]==499
    for mixture in bundle["source"]["dataset_mixture"]:
        assert mixture["name"] in split["sources"]
        assert mixture["split_indices"]["train"]==train
        assert mixture["split_indices"]["val"]==split["validation_ids"]
    topology = {}
    for name in split["sources"]:
        entry = manifest["datasets"][name]
        assert M.sha(Path(entry["cache_path"]))==entry["cache_sha256"]
        records = entry["records"]
        assert len(records)>=120 and all(records[i]["source_index"]==i for i in range(120))
        cohorts = {"additional":extra,"fit":train,"validation":split["validation_ids"],
                   "original_development":split["development_ids"]}
        hashes = {cohort:{records[i]["frame0_topology_sha256"] for i in ids}
                  for cohort,ids in cohorts.items()}
        topology[name] = {"unique_additional":len(hashes["additional"]),
            "additional_vs_fit":len(hashes["additional"]&hashes["fit"]),
            "additional_vs_validation":len(hashes["additional"]&hashes["validation"]),
            "additional_vs_original_development":len(hashes["additional"]&hashes["original_development"]),
            "duplicate_additional_ids":[i for i in extra if sum(
                records[j]["frame0_topology_sha256"]==records[i]["frame0_topology_sha256"]
                for j in extra)>1]}
    return manifest,split,extra,topology


def extra_simulations(manifest,source,ids):
    entry = manifest["datasets"][source]
    path = entry["cache_path"]
    spec = {"name":source,"label":source,"path":path,"dataset_name":source,
        "source_name":source,"coordinate_normalization":"position_normalization",
        "dataset_mixture":[{"name":source,"label":source,"path":path,
            "train_count":0,"val_count":len(ids),
            "split_indices":{"train":[],"val":ids,"test":[]}}]}
    _,sims,_,_ = resolve_train_val_test(spec,{"pos_dim":2},split_seed=123)
    assert [int(sim[0].source_sim_id) for sim in sims]==ids
    assert all(len(sim)==500 and int(sim[200].time)==40000 for sim in sims)
    return sims


@torch.no_grad()
def evaluate_additional(manifest,split,extra,ae,norm):
    paths=[]
    for source in split["sources"]:
        for sim in extra_simulations(manifest,source,extra):
            record = M.prepare_record(sim)
            record["h0"] = L.static_reference(ae,norm,sim)
            z = L.encode_times(ae,norm,sim,list(range(201)))
            prediction = L.decode_many(ae,norm,record,z)
            paths.append((record,M.physical_truth(record),M.physical_xy(record,prediction)))
    assert len(paths)==80
    M.score_paths(OUT/"additional","ae_reconstruction",paths)


def summarize(original:pd.DataFrame,additional:pd.DataFrame):
    original,additional = original.copy(),additional.copy()
    original["cohort"]="original_80_119"
    additional["cohort"]="additional_00_59_unused"
    combined = pd.concat([original,additional],ignore_index=True)
    assert not combined.duplicated(["source","trajectory_id","horizon"]).any()
    combined.to_csv(OUT/"combined_per_network_prefix.csv",index=False)
    expanded = pd.concat((combined,combined.assign(cohort="combined_80")),ignore_index=True)
    rows=[]
    for (cohort,source,horizon),group in expanded.groupby(["cohort","source","horizon"]):
        expected = 80 if cohort=="combined_80" else 40
        assert len(group)==expected
        score = scalar_prediction_metrics(group.true_p_ratio,group.pred_p_ratio)
        row = {"cohort":cohort,"source":source,"horizon":horizon,
               "p_ratio_r2":score["p_ratio_r2"],"p_ratio_mae":score["mae"],
               "valid":score["valid"],"total":score["total"],
               "true_valid":score["true_valid"],"pred_nonfinite":score["pred_nonfinite"]}
        for component in ("axial","transverse"):
            truth = group[f"true_{component}_span"].to_numpy(dtype=float)
            pred = group[f"pred_{component}_span"].to_numpy(dtype=float)
            mask = np.isfinite(truth)&np.isfinite(pred)
            row[f"{component}_span_mae"] = float(np.abs(truth[mask]-pred[mask]).mean()) if mask.any() else float("nan")
            row[f"{component}_span_valid"] = int(mask.sum())
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["source","horizon","cohort"])
    summary.to_csv(OUT/"source_horizon_summary.csv",index=False)
    old = summary[(summary.source=="stiffness_mixed")&(summary.horizon==200)&
                  (summary.cohort=="original_80_119")].iloc[0]
    assert old.valid==40 and old.total==40
    assert abs(old.p_ratio_r2-.44407973079968677)<1e-12
    old_rows = original[(original.source=="stiffness_mixed")&(original.horizon==200)]
    assert old_rows.true_p_ratio.min() < -2.0  # retain prior negative outlier
    return expanded,summary


def parity_plot(expanded:pd.DataFrame,summary:pd.DataFrame):
    apply_editorial_style("light")
    cohorts = (("original_80_119","Original · IDs 80–119"),
               ("additional_00_59_unused","Additional · unused IDs 0–59"),
               ("combined_80","Combined · 80 networks"))
    selected = expanded[(expanded.source=="stiffness_mixed")&(expanded.horizon==200)]
    values = selected[selected.cohort=="combined_80"]
    low = min(values.true_p_ratio.min(),values.pred_p_ratio.min())
    high = max(values.true_p_ratio.max(),values.pred_p_ratio.max())
    pad = .07*(high-low)
    low,high=low-pad,high+pad
    fig,axes = plt.subplots(1,3,figsize=(14.2,5.0),constrained_layout=True)
    for ax,(cohort,title) in zip(axes,cohorts):
        group = selected[selected.cohort==cohort]
        score = summary[(summary.source=="stiffness_mixed")&(summary.horizon==200)&
                        (summary.cohort==cohort)].iloc[0]
        ax.plot([low,high],[low,high],color=PAPER_COLORS["slate"],lw=1.1,ls="--",zorder=1)
        ax.scatter(group.true_p_ratio,group.pred_p_ratio,s=32,color=PAPER_COLORS["blue"],
                   edgecolor="white",linewidth=.35,alpha=.82,zorder=2)
        ax.set(xlim=(low,high),ylim=(low,high),title=title,
               xlabel="Ground-truth p-ratio")
        ax.set_aspect("equal",adjustable="box")
        ax.text(.035,.965,f"R² = {score.p_ratio_r2:.3f} · {int(score.valid)}/{int(score.total)} valid",
                transform=ax.transAxes,ha="left",va="top",fontsize=9,
                bbox={"facecolor":"white","edgecolor":"none","alpha":.85,"pad":3})
    axes[0].set_ylabel("AE reconstructed p-ratio")
    fig.suptitle("Stiffness · AE reconstruction · frame 200 · strain fit 0–200",fontsize=13)
    path=OUT/"stiffness_parity_original_additional_combined.png"
    fig.savefig(path,dpi=220,bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    started=time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    manifest,split,extra,topology=audit_inputs()
    ae,norm=M.load_ae()
    evaluate_additional(manifest,split,extra,ae,norm)
    old_path=ROOT/PROTOCOL["original_prefix"]
    original=pd.read_csv(old_path)
    additional=pd.read_csv(OUT/"additional/development/per_network_prefix.csv")
    for source in PROTOCOL["sources"]:
        for table,ids in ((original,split["development_ids"]),(additional,extra)):
            h200=table[(table.source==source)&(table.horizon==200)]
            assert sorted(h200.trajectory_id.tolist())==ids
    expanded,summary=summarize(original,additional)
    plot=parity_plot(expanded,summary)
    M.dump(OUT/"completed.json",{"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "code_manifest_sha256":M.sha(CODE/"manifest.json"),
        "protocol_sha256":M.sha(CODE/"protocol.json"),
        "frozen_ae_sha256":PROTOCOL["frozen_ae_sha256"],
        "split_sha256":M.sha(ROOT/PROTOCOL["split"]),
        "data_manifest_sha256":M.sha(ROOT/PROTOCOL["data_manifest"]),
        "original_prefix_sha256":M.sha(old_path),
        "additional_ids":extra,"original_ids":split["development_ids"],
        "topology_audit":topology,"source_cache_sha256":{
            n:manifest["datasets"][n]["cache_sha256"] for n in PROTOCOL["sources"]},
        "artifacts_sha256":{"additional_prefix":M.sha(OUT/"additional/development/per_network_prefix.csv"),
            "combined_prefix":M.sha(OUT/"combined_per_network_prefix.csv"),
            "summary":M.sha(OUT/"source_horizon_summary.csv"),"parity_plot":M.sha(plot)},
        "additional_is_final_test":False,"final_ids_ge_120_touched":False,
        "wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=="__main__":
    main()
