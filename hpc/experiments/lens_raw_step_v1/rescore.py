"""Report low-temperature candidate rollouts on the revised endpoint scale."""
from pathlib import Path
import os
import platform
import sys
import time

import torch

from hpc.experiments.lens_strain_ratio_v1 import run as ratio
from hpc.experiments.lens_raw_step_v1 import collect as study


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    target = study.ROOT / "strain"
    selection = study.OUT / "summary.json"
    choice = study.read(selection)["choice"]
    plan = study.read(study.ROOT / "plan.json")
    ratio.checked(study.ROOT / "plan.json", study.read(study.ROOT / "lock.json")["sha256"])
    files = [selection,study.ROOT/"plan.json",Path(__file__),Path(ratio.__file__)]
    fits = []
    for seed in plan["low_seeds"]:
        ae = study.baseline_dir("n10",seed)/"ae.pt"
        ratio.checked(ae,plan["hashes"][str(ae)])
        files.append(ae)
        for arm in plan["arms"]:
            folder = study.ROOT/"fits"/f"n10_s{seed}_{arm}"
            receipt=study.read(folder/"completed.json")
            for name in ("paths.pt","rollout.json","frozen.json"):
                ratio.checked(folder/name,receipt["hashes"][name])
                files.append(folder/name)
            ratio.checked(ae,study.read(folder/"frozen.json")["ae"])
            fits.append(dict(group="normalization",arm=arm,n_per_family=10,seed=seed,
                             fit=folder.name,folder=folder,ae=ae,measures=("rollout",),
                             initial=folder/"paths.pt"))
    target.mkdir()
    ratio.write_json(target/"plan.json",dict(rule=ratio.RULE,
        purpose="Separate reporting metric for six low-temperature rollouts. Frozen choice unchanged.",
        candidate_fits=[f["fit"] for f in fits],selection_before_rescoring=choice,
        started=time.time(),host=platform.node(),python=sys.executable,torch=torch.__version__,
        pid=os.getpid(),inputs={str(p):ratio.sha(p) for p in files}))
    physical = ratio.physical_inputs()
    rows, scores = [], []
    for fit in fits:
        data, metrics=ratio.score_fit(fit,physical)
        rows.extend(data)
        scores.extend(metrics)
        print(fit["fit"],len(rows),flush=True)
    assert len(rows)==960 and len(scores)==24
    ratio.write_csv(target/"per_fit.csv",ratio.FIT_COLUMNS,scores)
    ratio.write_csv(target/"per_network.csv",ratio.NETWORK_COLUMNS,rows)
    ratio.write_json(target/"aggregate.json",ratio.aggregate(fits,scores))
    ratio.write_json(target/"completed.json",dict(finished=time.time(),total=len(rows),
        valid=sum(r["strain_valid"] for r in rows),flags=sum(r["parity_flag"] for r in rows),
        max_error=max(r["folded_prediction_parity"] for r in rows),
        branches=sum(r["predicted_fold_branch"] for r in rows),
        compressive=sum(r["predicted_compressing"] for r in rows),
        outputs={f.name:ratio.sha(f) for f in target.iterdir()}))


if __name__=="__main__":
    main()
