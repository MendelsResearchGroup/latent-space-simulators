"""Encode the frozen AE once and save disjoint train/validation/development caches."""
from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path

import torch

import common as M
import latent as L

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT/"notebooks/results/mixed200_reduced_prop_focus"
PROTOCOL = json.loads((CODE/"protocol.json").read_text())


@torch.no_grad()
def encode(sim,ae,norm,times,keep_positions):
    record = M.prepare_record(sim)
    h0 = L.static_reference(ae,norm,sim)
    item = {"source":record["source"],"trajectory_id":record["trajectory_id"],
            "z":L.encode_times(ae,norm,sim,times),"context":h0.mean(0)}
    if keep_positions:
        record["positions"] = record["positions"][:201]
        record["h0"] = h0
        item["record"] = record
    return item


def main():
    started = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    M.seed_everything(123)
    assert M.sha(ROOT/PROTOCOL["frozen_ae"]) == PROTOCOL["frozen_ae_sha256"]
    base,manifest,split,train_sims,val_sims = M.load_inputs()
    ae,norm = M.load_ae()
    cache = OUT/"cache"
    cache.mkdir(exist_ok=False)
    training = [encode(sim,ae,norm,list(range(500)),False) for sim in train_sims]
    validation = [encode(sim,ae,norm,list(range(500)),True) for sim in val_sims]
    for name,items,ids in (("training",training,split["train_ids_by_count"]["20"]),
                            ("validation",validation,split["validation_ids"])):
        for source in split["sources"]:
            assert [r["trajectory_id"] for r in items if r["source"]==source] == ids
        assert all(r["z"].shape == (500,2) for r in items)
        torch.save(items,cache/f"{name}.pt")
    del train_sims,val_sims,training,validation
    development,ae_paths = [],[]
    for sim in M.development_sims(manifest,split):
        item = encode(sim,ae,norm,list(range(201)),True)
        record = item["record"]
        record["context"] = item["context"]
        reconstruction = L.decode_many(ae,norm,record,item["z"])
        truth = M.physical_truth(record)
        ae_paths.append((record,truth,M.physical_xy(record,reconstruction)))
        development.append(item)
    for source in split["sources"]:
        assert [r["trajectory_id"] for r in development if r["source"]==source] == split["development_ids"]
    M.assert_baseline_truth_parity(ae_paths)
    torch.save(development,cache/"development.pt")
    M.score_paths(OUT/"ae_reconstruction","ae_reconstruction",ae_paths)
    files = {name:M.sha(cache/f"{name}.pt") for name in ("training","validation","development")}
    M.dump(cache/"cache_manifest.json",{"status":"completed","job_id":os.environ.get("PBS_JOBID"),
        "files_sha256":files,"frozen_ae_sha256":PROTOCOL["frozen_ae_sha256"],
        "protocol_sha256":M.sha(CODE/"protocol.json"),
        "code_manifest_sha256":M.sha(CODE/"manifest.json"),
        "data_manifest_sha256":M.sha(ROOT/PROTOCOL["data_manifest"]),
        "split_sha256":M.sha(ROOT/PROTOCOL["split"]),
        "train_ids":split["train_ids_by_count"]["20"],
        "validation_ids":split["validation_ids"],"development_ids":split["development_ids"],
        "counts":{"training":40,"validation":40,"development":80},
        "frames":{"training":500,"validation":500,"development":201},
        "development_used_for_training_or_selection":False,
        "wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__=="__main__":
    main()
