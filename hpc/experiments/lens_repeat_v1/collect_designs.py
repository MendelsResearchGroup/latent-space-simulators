"""Audit and summarize the archived control or the entire sealed design study."""
from pathlib import Path
import argparse
import datetime
import platform
import statistics
import sys

import numpy as np

from hpc.experiments.lens_repeat_v1 import design_summary as ds
from hpc.experiments.lens_repeat_v1.plan import write, OUT
from hpc.experiments.lens_repeat_v1.predictions import csv_write


def summarize(rows, summary, historical):
    means = []
    for family, pairs in summary["pairs"].items():
        for pair, record in pairs.items():
            for arm, a in record["arms"].items():
                means.append(dict(source=family, pair=pair, arm=arm, valid=a["valid"], total=a["total"],
                     p_lower=a["lower"], conversions=a["converted_positive"], positive=a["positive_originals"],
                     negative_final=sum(r["valid"] and r["box_edited"]<0 for r in rows
                           if (r["source"],r["pair"],r["arm"])==(family,pair,arm)),
                     all_descent=a["all_descent"], **{k:a[k]["mean"] for k in ds.FIELDS}))
        if historical:
            continue
        section = summary["fresh_p1_p5"][family]
        paired_gains = [val["box_gain"]["mean"] for pair,val in pairs.items() if pair!="p0"]
        section["box_gain"]["sd_across_pair_means"] = statistics.stdev(paired_gains)
        for arm in ds.ARMS:
            arm_rows = [r for r in rows if r["source"]==family and r["arm"]==arm and r["pair"]!="p0"]
            arm_stats = section["arms"][arm]
            arm_stats["all_descent"] = sum(r["all_descent"] is True for r in arm_rows)
            arm_stats["original_positive_trials"] = sum(r["box_original"]>0 for r in arm_rows)
            arm_stats["negative_final"] = sum(r["valid"] and r["box_edited"]<0 for r in arm_rows)
            arm_stats["lost_negative"] = sum(r["valid"] and r["box_original"]<0<=r["box_edited"] for r in arm_rows)
            for field in ds.FIELDS:
                split_means = [rec["arms"][arm][field]["mean"] for pair,rec in pairs.items() if pair!="p0"]
                arm_stats[field] = {"mean": statistics.mean(split_means),
                                    "sd_across_pair_means":statistics.stdev(split_means)}
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope",choices=["p0","all"])
    args=parser.parse_args()
    historical=args.scope=="p0"
    dest=OUT/("historical_summary" if historical else "design_summary")
    if dest.exists():
        raise FileExistsError(dest)
    rows, summary = ds.collect_p0() if historical else ds.collect()
    means=summarize(rows,summary,historical)
    dest.mkdir()
    csv_write(dest/"network_results.csv",rows)
    csv_write(dest/"draws.csv",means)
    write(dest/"summary.json",summary)
    files = [Path(__file__), Path(ds.__file__), Path(__file__).with_name("predictions.py"),
             OUT/"lock.json", OUT/"protocol.json"]
    for key in summary["pairs"]["node_low"]:
        for arm in ds.ARMS:
            plan = OUT/"engineering"/key/arm/"plan.json"
            ds.checked(OUT/"frozen_code"/"engineer.py", ds.read(plan)["code_sha256"])
            files.extend([plan,plan.with_name("completed.json")])
    write(dest/"provenance.json", dict(host=platform.node(), python=sys.executable,
          numpy=np.__version__,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          source_hashes={str(x):ds.digest(x) for x in files},
          outputs={x.name:ds.digest(x) for x in dest.iterdir()}))
    for family in ds.FAMILIES:
        data=summary["pairs"][family]["p0"] if historical else summary["fresh_p1_p5"][family]
        print(family, data["box_gain"],flush=True)
    print("rows valid/total",sum(r["valid"] for r in rows), len(rows), flush=True)


if __name__ == "__main__":
    main()
