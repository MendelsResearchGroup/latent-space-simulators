"""Audit signed strain estimates and separate fit variation from network uncertainty."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import platform
import sys

import numpy as np

from hpc.experiments.lens_repeat_v1 import predictions as pred
from hpc.experiments.lens_repeat_v1.plan import read, write, sha, RESULTS, FAMILIES, SEEDS

ROOT = RESULTS / "lens_strain_ratio_v1"
REPEAT = RESULTS / "lens_repeat_v1"
DEST = ROOT / "verified"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit(folder, expected, archives, checks):
    plan = read(folder / "plan.json")
    pred.check(folder / "plan.json", read(folder / "lock.json")["sha256"])
    pred.check(folder / "run_frozen.py", plan["code"][str(Path(__file__).with_name("run.py").resolve())])
    for path, value in plan["inputs"].items():
        pred.check(Path(path), value)
    for name in ("plan.json","lock.json","run_frozen.py","per_fit.csv","per_network.csv"):
        archives[str(folder/name)] = sha(folder/name)
    rows = read_csv(folder / "per_network.csv")
    scores = read_csv(folder / "per_fit.csv")
    pred.require(len(rows)==plan["planned_network_rows"]==expected, "Unexpected observation count")
    stream = defaultdict(list)
    for row in rows:
        stream[(row["fit"],row["measure"],row["source"])].append(row)
    pred.require(len(scores)==len(stream)*2==4*plan["measure_count"], "Unexpected fit count")
    flags, errors, axial, ratios = [], [], [], []
    truth, vectors = {}, {}
    for (fit, measure, source), cases in stream.items():
        cases.sort(key=lambda row:int(row["index"]))
        pred.require([int(x["index"]) for x in cases]==list(range(40,120)), "Wrong cohort")
        by_est = {s["estimator"]:s for s in scores if
                  (s["fit"],s["measure"],s["source"])==(fit,measure,source)}
        archive = read(Path(by_est["folded"]["source_path"]))
        stored = {r["index"]:r for r in archive["rows"] if r["source"]==source}
        for r in cases:
            index = int(r["index"])
            item = stored[index]
            pred.require(item["valid"] and r["folded_valid"]==r["strain_valid"]=="True",
                         "Missing valid endpoint")
            for k, val in (("true",item["true_p"]), ("predicted",item["predicted_p"])):
                dw, db = float(r[k+"_dw"]), float(r[k+"_db"])
                w0, b0 = float(r["w0"]), float(r["b0"])
                pred.require(dw<0 and abs(dw)>=abs(db), "Expansion or branch change")
                folded, strain = float(r[k+"_folded"]), float(r[k+"_strain"])
                error = abs(folded-val)
                errors.append(error)
                axial.append(-dw/w0)
                ratios.append(abs(strain))
                if error > plan["folded_tolerance"]:
                    flags.append(dict(fit=fit,measure=measure,source=source,index=index,
                                      field=k,error=error,archived=val,cpu=folded))
                pred.require(np.sign(val)==np.sign(folded)==np.sign(strain), "Sign mismatch")
                pred.require(abs(strain-folded*w0/b0) < 1e-12, "Incorrect aspect-ratio correction")
        for estimator in ("folded","strain"):
            row = by_est[estimator]
            y, v = (np.array([float(r[key+"_"+estimator]) for r in cases])
                    for key in ("true","predicted"))
            pred.require(np.array_equal(y,truth.setdefault((source,estimator),y)), "Target drift")
            pred.require(abs(pred.r2(y,v)-float(row["r2"])) < 1e-10, "R2 mismatch")
            pred.require(abs(np.mean(np.abs(v-y))-float(row["mae"])) < 1e-10, "MAE mismatch")
            pred.require(int(row["valid"])==int(row["total"])==80,"Invalid source count")
            if estimator=="strain":
                vectors[(fit,measure,source)] = (y,v)
    shifts = defaultdict(list)
    for r in scores:
        if r["estimator"]=="strain":
            # The archived fit name encodes both draw and seed, even where
            # the first export used a shared p or t arm for several draws.
            shifts[(r["fit"].rsplit("_s",1)[0],r["measure"],r["source"])].append(
                float(r["r2"])-read(Path(r["source_path"]))["summary"][r["source"]]["r2"])
    pred.require(all(len(x)==3 for x in shifts.values()), "Incomplete draw")
    checks[plan["group"]] = dict(rows=expected, valid=expected, sign_changes=0,
        reverse_branches=0, minimum_axial_compression=min(axial), max_abs_p=max(ratios),
        maximum_cpu_archive_difference=max(errors), tolerance=plan["folded_tolerance"],
        above_tolerance=flags, largest_absolute_shift_in_seed_mean_r2=max(
            abs(float(np.mean(s))) for s in shifts.values()))
    return [s for s in scores if s["estimator"]=="strain"], vectors


def main():
    protocol = read(REPEAT/"protocol.json")
    pred.check(REPEAT/"protocol.json",read(REPEAT/"lock.json")["sha256"])
    archives = {str(REPEAT/"protocol.json"):sha(REPEAT/"protocol.json")}
    checks = {}
    history, vectors = audit(ROOT/"historical",8160,archives,checks)
    fresh, other = audit(ROOT/"new/audit",7680,archives,checks)
    vectors.update(other)
    table = {(s["fit"],s["measure"],s["source"]):s for s in history+fresh}
    selections, intervals = [], []
    for family in FAMILIES:
        rng = np.random.default_rng(protocol["uncertainty"]["seed"])
        ix = rng.integers(0,80,size=(protocol["uncertainty"]["draws"],80))
        for group, draws in pred.GROUPS.items():
            for measure in pred.MEASURES:
                scores, boot = [], np.zeros(len(ix))
                for draw in draws:
                    for seed in SEEDS:
                        fit = pred.path_for(draw,seed).name
                        row = table[fit,measure,family]
                        y,v = vectors[fit,measure,family]
                        ys = y[ix]
                        denom = np.sum((ys - ys.mean(axis=1,keepdims=True))**2,axis=1)
                        boot += 1-np.sum((ys-v[ix])**2,axis=1)/denom
                        record = dict(group=group,draw=draw,seed=seed,family=family,
                            measure=measure,last_frame=199,valid=80,total=80,r2=float(row["r2"]),
                            mae=float(row["mae"]),abs_r_z1=float(row["initial_cv1_abs_r"]),
                            negative=int(np.count_nonzero(v<0)))
                        scores.append(record)
                        selections.append(record)
                point = pred.stats(scores)
                separate = [pred.stats([r for r in scores if r["draw"]==d]) for d in draws]
                within = math.sqrt(np.mean([r["sd"]**2 for r in separate]))
                between = np.std([r["mean"] for r in separate],ddof=1) if len(draws)>1 else ""
                lo, hi = np.quantile(boot/len(scores),[.025,.975])
                intervals.append(dict(group=group,family=family,measure=measure,**point,
                    network_lower=lo,network_upper=hi,within_draw_sd=within,sd_of_draw_means=between))
    DEST.mkdir()
    pred.csv_write(DEST/"fits.csv",selections)
    pred.csv_write(DEST/"estimates.csv",intervals)
    write(DEST/"checks.json",checks)
    write(DEST/"provenance.json",dict(host=platform.node(),python=sys.executable,
        numpy=np.__version__,utc=datetime.now(timezone.utc).isoformat(),
        inputs=archives,source={str(p):sha(p) for p in [Path(__file__),Path(pred.__file__)]},
        outputs={f.name:sha(f) for f in DEST.iterdir()},
        estimator="-(db/b0)/(dw/w0) at frame 199. Bootstrap resamples 80 complete networks by family, holding all fits fixed."))
    print(checks)


if __name__=="__main__":
    main()
