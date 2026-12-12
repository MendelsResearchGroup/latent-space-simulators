"""Independently audit the completed ID80 local path study from saved arrays.

NumPy and the standard library only. Never import the production scorer or
collector. Refuse to open individual physical outcomes before collection ends.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "notebooks/results/mini_temperature200_local_path"
AUDIT = OUT / "independent_result_audit.json"
STAGE = 200
PATH = slice(201, 251)
FIT = np.arange(205, 251, dtype=np.float64)
STEPS = np.arange(251, dtype=np.int64) * 200


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def same(actual, expected, label: str, *, atol: float = 1e-10) -> None:
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
    elif isinstance(actual, bool) or isinstance(expected, bool):
        if actual is not expected:
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
    elif isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if not math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=atol):
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
    elif actual != expected:
        raise ValueError(f"{label}: {actual!r} != {expected!r}")


def checked_hash(path: Path, expected: str, hashes: dict[str, str]) -> None:
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"Input hash changed: {path}")
    hashes[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = actual


def centered_slope(values: np.ndarray) -> float:
    y = np.asarray(values[205:251], dtype=np.float64)
    x = FIT - FIT.mean()
    return float(np.dot(x, y-y.mean()) / np.dot(x, x))


def local_p(positions: np.ndarray, sides: dict) -> dict:
    if positions.shape != (251, 140, 2) or not np.isfinite(positions).all():
        raise ValueError("Physical position array invalid")
    groups = {name: np.asarray(sides[name], dtype=np.int64)
              for name in ("left", "right", "bottom", "top")}
    if any(len(value) == 0 or np.any(value < 0) or np.any(value >= 140)
           for value in groups.values()):
        raise ValueError("Frozen fixed-side indices invalid")
    width = positions[:, groups["right"], 0].mean(axis=1) - positions[:, groups["left"], 0].mean(axis=1)
    height = positions[:, groups["top"], 1].mean(axis=1) - positions[:, groups["bottom"], 1].mean(axis=1)
    if min(abs(width[STAGE]), abs(height[STAGE])) <= 1e-12:
        raise ValueError("Degenerate stage dimensions")
    sx = centered_slope((width-width[STAGE])/width[STAGE])
    sy = centered_slope((height-height[STAGE])/height[STAGE])
    if abs(sx) <= 1e-12:
        raise ValueError("Undefined local axial slope")
    return {"p_boundary_fit_205_250": -sy/sx,
            "boundary_fit_slope_x": sx, "boundary_fit_slope_y": sy,
            "boundary_fit_valid_frames": 46, "boundary_fit_total_frames": 46}


def deformed_motion(positions: np.ndarray, boxes: np.ndarray,
                    stage_positions: np.ndarray) -> np.ndarray:
    if positions.shape != (251, 140, 2) or boxes.shape != (251, 4) or \
       stage_positions.shape != (140, 2) or not np.isfinite(positions).all() or \
       not np.isfinite(boxes).all():
        raise ValueError("Physical path shape or finiteness invalid")
    lengths = np.column_stack((boxes[:,1]-boxes[:,0], boxes[:,3]-boxes[:,2]))
    if np.any(lengths <= 0):
        raise ValueError("Nonpositive physical box length")
    expected = np.empty_like(positions)
    expected[:,:,0] = boxes[:,0,None] + (stage_positions[None,:,0]-boxes[STAGE,0]) * \
        (lengths[:,0,None]/lengths[STAGE,0])
    expected[:,:,1] = stage_positions[None,:,1]
    residual = positions-expected
    # Independent periodic wrap: map into [-L/2,L/2) by modulo, then remove centroid.
    wrapped = np.remainder(residual + lengths[:,None,:]/2, lengths[:,None,:]) - lengths[:,None,:]/2
    if np.any(np.abs(wrapped[PATH]) >= .25*lengths[PATH,None,:]):
        raise ValueError("Ambiguous minimum-image displacement")
    return wrapped-wrapped.mean(axis=1,keepdims=True)


def projection(reference: np.ndarray, perturbation: np.ndarray) -> dict:
    if reference.shape != perturbation.shape or reference.shape != (50, 140, 2):
        raise ValueError("Projection path shape changed")
    denominator = float(np.einsum("ijk,ijk->", reference, reference))
    if denominator <= 1e-20:
        raise ValueError("Original path projection denominator invalid")
    numerator = float(np.einsum("ijk,ijk->", reference, perturbation))
    norm2 = float(np.einsum("ijk,ijk->", perturbation, perturbation))
    return {"q": numerator/denominator,
            "rms_motion_difference": float(np.sqrt(np.mean(np.sum(perturbation*perturbation,axis=-1)))),
            "path_cosine": numerator/math.sqrt(denominator*norm2) if norm2 > 0 else None,
            "reference_norm_squared": denominator}


def rank_average(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(order):
        j = i+1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i+1+j)/2
        i = j
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3 or np.ptp(x) <= 0 or np.ptp(y) <= 0:
        return None
    a,b=x-x.mean(),y-y.mean()
    return float(np.dot(a,b)/math.sqrt(float(np.dot(a,a)*np.dot(b,b))))


def correlations(pairs: list[dict], subset: str) -> dict:
    rows = [row for row in pairs if row["pair_valid"] and
            (row["arm"] == "random" if subset == "random20" else True)]
    x = np.asarray([row["predicted_finite_latent_pair_effect"] for row in rows],float)
    y = np.asarray([row["D"] for row in rows],float)
    p = pearson(x,y)
    s = pearson(rank_average(x),rank_average(y)) if p is not None else None
    return {"subset":subset,"valid":len(rows),"total":20 if subset=="random20" else 21,
            "pearson_r":p,"spearman_rho":s,"scope":"descriptive_within_one_original"}


def load_saved(path: Path) -> dict:
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key].copy() for key in data.files}


def table(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_number(text: str) -> float | None:
    return None if text in ("", "nan", "NaN", "None") else float(text)


def check_table_row(stored: dict, computed: dict, label: str) -> None:
    for key,value in computed.items():
        if key not in stored:
            raise ValueError(f"{label}: missing table column {key}")
        if isinstance(value,bool):
            same(stored[key].lower()=="true",value,f"{label}/{key}")
        elif value is None or isinstance(value,(int,float,np.number)):
            same(csv_number(stored[key]),value,f"{label}/{key}")
        else:
            same(stored[key],str(value),f"{label}/{key}")


def original_dump_prefix(path: Path) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    # Parse only the first 201 frames of the independent high-precision prior dump.
    positions,velocities,boxes=[],[],[]
    with path.open() as source:
        for frame in range(201):
            if source.readline().strip()!="ITEM: TIMESTEP":
                raise ValueError("Prior dump timestep header changed")
            if int(source.readline()) != frame*200 or source.readline().strip()!="ITEM: NUMBER OF ATOMS":
                raise ValueError("Prior dump cadence/count header changed")
            count=int(source.readline())
            if count!=140 or not source.readline().startswith("ITEM: BOX BOUNDS"):
                raise ValueError("Prior dump atom count/box header changed")
            x1,x2=map(float,source.readline().split()[:2])
            y1,y2=map(float,source.readline().split()[:2])
            source.readline()  # z bounds
            header=source.readline().split()
            if header[:2]!=["ITEM:","ATOMS"]:
                raise ValueError("Prior dump atom header changed")
            columns={name:j for j,name in enumerate(header[2:])}
            if not all(name in columns for name in ("id","x","y","vx","vy")):
                raise ValueError("Prior dump position/velocity fields changed")
            xyz=np.empty((140,2),float); vel=np.empty_like(xyz); seen=set()
            for _ in range(140):
                fields=source.readline().split(); atom=int(fields[columns["id"]])-1
                if atom<0 or atom>=140 or atom in seen:
                    raise ValueError("Prior dump duplicate atom ID")
                seen.add(atom)
                xyz[atom]=[float(fields[columns["x"]]),float(fields[columns["y"]])]
                vel[atom]=[float(fields[columns["vx"]]),float(fields[columns["vy"]])]
            if len(seen)!=140:
                raise ValueError("Prior dump missing atom")
            positions.append(xyz);velocities.append(vel);boxes.append([x1,x2,y1,y2])
    return np.stack(positions),np.stack(velocities),np.asarray(boxes)


def completed_gate() -> dict:
    summary_path=OUT/"summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Local-path summary absent; no physical outcome was read")
    summary=read(summary_path)
    if summary.get("status")!="collected" or summary.get("conditions_total")!=85 or \
       summary.get("pairs_total")!=42:
        raise ValueError("Local-path study not fully collected")
    return summary


def main() -> None:
    summary=completed_gate()  # All later reads are after this gate.
    if AUDIT.exists():
        raise FileExistsError(f"Independent local-path audit already exists: {AUDIT}")
    protocol,frozen,manifest,selection=(read(OUT/name) for name in
        ("protocol.json","frozen_designs.json","source_manifest.json","selection.json"))
    batch,complete=read(OUT/"run_batch.json"),read(OUT/"run_complete.json")
    hashes={}
    for name in ("protocol.json","frozen_designs.json","source_manifest.json","selection.json",
                 "reference.npz","counterfactual_stage.npz","correlation_declaration.json",
                 "run_batch.json","run_complete.json","physical_results.csv",
                 "paired_results.csv","model_reconstructions.npz"):
        path=OUT/name
        digest=sha(path)
        hashes[str(path.relative_to(ROOT))]=digest
        key=name.removesuffix(".json").removesuffix(".npz").removesuffix(".csv")+"_sha256"
        if key in summary and summary[key]!=digest:
            raise ValueError(f"Collected artifact hash changed: {name}")
    if frozen["protocol_sha256"]!=sha(OUT/"protocol.json") or \
       frozen["selection_sha256"]!=sha(OUT/"selection.json") or \
       frozen["source_manifest_sha256"]!=sha(OUT/"source_manifest.json") or \
       manifest["protocol_sha256"]!=sha(OUT/"protocol.json") or \
       manifest["selection_sha256"]!=sha(OUT/"selection.json") or \
       manifest["reference_sha256"]!=sha(OUT/"reference.npz") or \
       manifest["counterfactual_stage_sha256"]!=sha(OUT/"counterfactual_stage.npz") or \
       manifest["correlation_declaration_sha256"]!=sha(OUT/"correlation_declaration.json") or \
       selection["reference_sha256"]!=sha(OUT/"reference.npz") or \
       batch["frozen_designs_sha256"]!=sha(OUT/"frozen_designs.json") or \
       batch["protocol_sha256"]!=sha(OUT/"protocol.json") or \
       batch["source_manifest_sha256"]!=sha(OUT/"source_manifest.json") or \
       complete["status"]!="completed" or complete["designs_run"]!=85 or \
       complete["designs_planned"]!=85:
        raise ValueError("Frozen/physical batch identity changed")
    if batch["planned_design_ids"]!=[row["design_id"] for row in frozen["designs"]] or \
       batch["declared_input_sha256"]!={name:row["sha256"] for name,row in protocol["inputs"].items()} or \
       batch["lammps_wrapper_sha256"]!=manifest["lammps_wrapper_sha256"] or \
       batch["lammps_binary_sha256"]!=manifest["lammps_binary_sha256"]:
        raise ValueError("Physical batch planned inputs or binary identity changed")
    for entry in manifest["files"]:
        path=OUT/manifest["snapshot_root"]/entry["path"]
        checked_hash(path,entry["sha256"],hashes)
    for entry in protocol["inputs"].values():
        checked_hash(Path(entry["path"]),entry["sha256"],hashes)
    reference=load_saved(OUT/"reference.npz")
    if reference["positions"].shape!=(251,140,2) or reference["boxes"].shape!=(251,4) or \
       not np.array_equal(reference["steps"],STEPS):
        raise ValueError("Frozen original reference changed")
    sides={name:reference[f"side_{name}"] for name in ("left","right","bottom","top")}
    stage=reference["positions"][STAGE]
    r=deformed_motion(reference["positions"],reference["boxes"],stage)[PATH]
    designs=frozen["designs"]
    if len(designs)!=85 or len({row["design_id"] for row in designs})!=85:
        raise ValueError("Frozen design identity/count changed")
    base=next(row for row in designs if row["arm"]=="baseline")
    base_id=base["design_id"]
    outcomes,arrays,reports={}, {}, []
    for design in designs:
        did=design["design_id"]
        for kind in ("network","script"):
            checked_hash(OUT/design[f"{kind}_path"],design[f"{kind}_sha256"],hashes)
            copied=OUT/"runs"/did/("network.lmp" if kind=="network" else "in.compression")
            checked_hash(copied,design[f"{kind}_sha256"],hashes)
        result_path=OUT/"runs"/did/"result.json"
        result=read(result_path)
        if result.get("design_id")!=did:
            raise ValueError(f"Physical result ID changed: {did}")
        hashes[str(result_path.relative_to(ROOT))]=sha(result_path)
        npz=OUT/"runs"/did/"trajectory.npz"
        dump=OUT/"runs"/did/"trajectory.lammpstrj"
        report={"design_id":did,"physical_valid":bool(result.get("valid")),
                "result_sha256":sha(result_path)}
        if npz.is_file():
            checked_hash(npz,result["trajectory_npz_sha256"],hashes)
            checked_hash(dump,result["trajectory_sha256"],hashes)
            saved=load_saved(npz)
            if saved["positions"].shape!=(251,140,2) or saved["velocities"].shape!=(251,140,2) or \
               saved["boxes"].shape!=(251,4) or not np.array_equal(saved["steps"],STEPS):
                raise ValueError(f"Saved physical trajectory shape/cadence changed: {did}")
            arrays[did]=saved
            report["trajectory_npz_sha256"]=sha(npz)
        elif result.get("valid"):
            raise FileNotFoundError(f"Valid physical condition lacks saved trajectory: {did}")
        outcomes[did]=result
        reports.append(report)
    if base_id not in arrays:
        raise ValueError("Baseline trajectory missing")
    baseline=arrays[base_id]
    prior_pos,prior_vel,prior_boxes=original_dump_prefix(Path(protocol["inputs"]["physical_reference_dump"]["path"]))
    prefix_prior={"position_max_abs":float(np.max(np.abs(baseline["positions"][:201]-prior_pos))),
                  "velocity_max_abs":float(np.max(np.abs(baseline["velocities"][:201]-prior_vel))),
                  "box_max_abs":float(np.max(np.abs(baseline["boxes"][:201]-prior_boxes)))}
    if any(value>1e-10 for value in prefix_prior.values()):
        raise ValueError(f"Baseline prefix differs from prior original dump: {prefix_prior}")
    stage_common=reference["positions"][STAGE]
    baseline_u=deformed_motion(baseline["positions"],baseline["boxes"],stage)
    design_metric={}
    max_p_error,max_q_error,max_prefix_error=0.0,0.0,0.0
    for design in designs:
        did=design["design_id"]
        result=outcomes[did]
        if did not in arrays:
            continue
        saved=arrays[did]
        prefix={key:float(np.max(np.abs(saved[key][:201]-baseline[key][:201])))
                for key in ("positions","velocities","boxes")}
        if any(value>1e-12 for value in prefix.values()):
            raise ValueError(f"Condition prefix differs from split baseline: {did}/{prefix}")
        max_prefix_error=max(max_prefix_error,*prefix.values())
        reported_prefix=({"positions":prefix_prior["position_max_abs"],
                          "velocities":prefix_prior["velocity_max_abs"],
                          "boxes":prefix_prior["box_max_abs"]} if did==base_id else prefix)
        for key,field in (("positions","prefix_position_max_abs"),
                          ("velocities","prefix_velocity_max_abs"),
                          ("boxes","prefix_box_max_abs")):
            same(result.get(field),reported_prefix[key],f"{did}/{field}",atol=1e-12)
        if not result.get("valid"):
            continue
        u=deformed_motion(saved["positions"],saved["boxes"],stage)
        proj=projection(r,u[PATH]-baseline_u[PATH])
        p=local_p(saved["positions"],sides)
        design_metric[did]={**proj,**p,"u":u}
        reports[designs.index(design)].update(q=proj["q"],
            p_boundary_fit_205_250=p["p_boundary_fit_205_250"],prefix=prefix)
    physical_rows=table(OUT/"physical_results.csv")
    if len(physical_rows)!=85 or [row["design_id"] for row in physical_rows]!=[row["design_id"] for row in designs]:
        raise ValueError("Physical-results table order/identity changed")
    for design,row in zip(designs,physical_rows):
        did=design["design_id"]
        same(row["physical_valid"].lower()=="true",bool(outcomes[did].get("valid")),f"{did}/table-valid")
        if did in design_metric:
            metric=design_metric[did]
            check_table_row(row,{key:metric[key] for key in
                ("q","rms_motion_difference","path_cosine","reference_norm_squared",
                 "p_boundary_fit_205_250","boundary_fit_slope_x","boundary_fit_slope_y",
                 "boundary_fit_valid_frames","boundary_fit_total_frames")},did)
            max_q_error=max(max_q_error,abs(float(row["q"])-metric["q"]))
            max_p_error=max(max_p_error,abs(float(row["p_boundary_fit_205_250"])-metric["p_boundary_fit_205_250"]))
    paired=[]
    for amp in ("small","large"):
        for arm in ("target","random"):
            for trial in ([-1] if arm=="target" else range(20)):
                group=[d for d in designs if d["amplitude"]==amp and d["arm"]==arm and d["trial"]==trial]
                if len(group)!=2 or {d["orientation"] for d in group}!={"forward","reverse"}:
                    raise ValueError(f"Frozen orientation pairing changed: {amp}/{arm}/{trial}")
                forward=next(d for d in group if d["orientation"]=="forward")
                reverse=next(d for d in group if d["orientation"]=="reverse")
                fid,rid=forward["design_id"],reverse["design_id"]
                valid=fid in design_metric and rid in design_metric
                pair={"amplitude":amp,"arm":arm,"trial":trial,
                      "forward_design_id":fid,"reverse_design_id":rid,"pair_valid":valid,
                      "predicted_finite_latent_pair_effect":(
                          forward["predicted_signed_latent_projection"]-
                          reverse["predicted_signed_latent_projection"])/2}
                if valid:
                    fu,ru=design_metric[fid]["u"],design_metric[rid]["u"]
                    fproj=projection(r,fu[PATH]-baseline_u[PATH])
                    rproj=projection(r,ru[PATH]-baseline_u[PATH])
                    sym=projection(r,(fu[PATH]-ru[PATH])/2)
                    same(sym["q"],(fproj["q"]-rproj["q"])/2,f"{amp}/{arm}/{trial}/D")
                    pair.update(q_forward=fproj["q"],q_reverse=rproj["q"],D=sym["q"],
                        forward_rms_motion_difference=fproj["rms_motion_difference"],
                        reverse_rms_motion_difference=rproj["rms_motion_difference"],
                        symmetric_rms_motion_difference=sym["rms_motion_difference"],
                        forward_path_cosine=fproj["path_cosine"],reverse_path_cosine=rproj["path_cosine"],
                        symmetric_path_cosine=sym["path_cosine"],
                        reference_norm_squared=sym["reference_norm_squared"],
                        forward_p_boundary_fit_205_250=design_metric[fid]["p_boundary_fit_205_250"],
                        reverse_p_boundary_fit_205_250=design_metric[rid]["p_boundary_fit_205_250"])
                paired.append(pair)
    if len(paired)!=42:
        raise ValueError("Expected 42 signed pairs")
    pair_rows=table(OUT/"paired_results.csv")
    if len(pair_rows)!=42:
        raise ValueError("Stored pair table count changed")
    max_d_error=0.0
    for expected,stored in zip(paired,pair_rows):
        check_table_row(stored,expected,f"pair/{expected['amplitude']}/{expected['arm']}/{expected['trial']}")
        if expected["pair_valid"]:
            max_d_error=max(max_d_error,abs(float(stored["D"])-expected["D"]))
    amplitudes=[]
    for amp in ("small","large"):
        subset=[x for x in paired if x["amplitude"]==amp]
        target=next(x for x in subset if x["arm"]=="target")
        random=[x for x in subset if x["arm"]=="random" and x["pair_valid"]]
        complete=bool(target["pair_valid"] and len(random)==20)
        ds=np.asarray([x["D"] for x in random],float)
        rank=(1+sum(abs(x)>=target["D"] for x in ds))/21 if complete else None
        row={"amplitude":amp,"target_pair_valid":target["pair_valid"],
             "random_pairs_valid":len(random),"random_pairs_total":20,
             "target_D":target.get("D"),"target_q_forward":target.get("q_forward"),
             "target_q_reverse":target.get("q_reverse"),
             "random_D_mean":float(ds.mean()) if len(ds) else None,
             "random_D_sample_sd":float(ds.std(ddof=1)) if len(ds)>1 else None,
             "random_abs_D_max":float(np.max(np.abs(ds))) if len(ds) else None,
             "random_rank_tail_p":rank,
             "target_signed_ordering":bool(complete and target["q_forward"]>0>target["q_reverse"]),
             "correlations":[correlations(subset,name) for name in ("random20","all21")]}
        amplitudes.append(row)
    if len(summary["amplitudes"])!=2:
        raise ValueError("Collected amplitude summary count changed")
    for expected,stored in zip(amplitudes,summary["amplitudes"]):
        for key,value in expected.items():
            if key=="correlations":
                for a,b in zip(value,stored[key]):
                    for k,v in a.items():same(b[k],v,f"{expected['amplitude']}/correlation/{a['subset']}/{k}")
            else:same(stored[key],value,f"{expected['amplitude']}/{key}")
    small=amplitudes[0]
    primary=bool(all(outcomes[d["design_id"]].get("valid") for d in designs) and
        len(design_metric)==85 and small["target_signed_ordering"] and
        small["target_D"]>small["random_abs_D_max"])
    same(summary["primary_small_success"],primary,"primary_small_success")
    same(summary["conditions_valid"],sum(bool(x.get("valid")) for x in outcomes.values()),"conditions_valid")
    same(summary["path_metrics_valid"],len(design_metric),"path_metrics_valid")
    same(summary["pairs_valid"],sum(x["pair_valid"] for x in paired),"pairs_valid")
    model_report={"included":False}
    model_path=OUT/"model_reconstructions.npz"
    if model_path.is_file():
        model=load_saved(model_path)
        ids=model["design_ids"].tolist()
        if len(ids)!=len(set(ids)) or model["decoded_positions"].shape!=(len(ids),51,140,2) or \
           model["latent_paths"].shape!=(len(ids),51,2):
            raise ValueError("Saved model reconstruction shape/identity changed")
        model_by_id={did:(model["decoded_positions"][j],model["latent_paths"][j]) for j,did in enumerate(ids)}
        if base_id not in model_by_id:
            raise ValueError("Model reconstruction baseline missing")
        base_recon,base_z=model_by_id[base_id]
        max_model_p_error,max_model_q_error,max_encoded_error=0.0,0.0,0.0
        reconstructed_p=[];actual_p=[]
        baseline_full=np.concatenate((np.repeat(base_recon[:1],200,axis=0),base_recon),axis=0)
        try:
            model_base_u=deformed_motion(baseline_full,baseline["boxes"],base_recon[0])
        except ValueError:
            model_base_u=None
        model_valid=0
        for did,(decoded,zpath) in model_by_id.items():
            full=np.concatenate((np.repeat(decoded[:1],200,axis=0),decoded),axis=0)
            encoded=float(np.mean((zpath[1:]-base_z[1:]) @ np.asarray(selection["unit_tangent"])))
            row=next(x for x in physical_rows if x["design_id"]==did)
            same(csv_number(row["ae_encoded_path_progress_mean"]),encoded,f"{did}/encoded-progress")
            max_encoded_error=max(max_encoded_error,abs(csv_number(row["ae_encoded_path_progress_mean"])-encoded))
            try:
                if model_base_u is None:
                    raise ValueError("AE baseline decoded motion invalid")
                motion=deformed_motion(full,arrays[did]["boxes"],base_recon[0])
                q=projection(r,motion[PATH]-model_base_u[PATH])["q"]
                p=local_p(full,sides)["p_boundary_fit_205_250"]
            except ValueError:
                model_ok=False
            else:
                model_ok=True
                model_valid+=1
                same(csv_number(row["ae_reconstructed_p_boundary_fit_205_250"]),p,f"{did}/model-p")
                same(csv_number(row["ae_geometry_q"]),q,f"{did}/model-q")
                max_model_p_error=max(max_model_p_error,abs(csv_number(row["ae_reconstructed_p_boundary_fit_205_250"])-p))
                max_model_q_error=max(max_model_q_error,abs(csv_number(row["ae_geometry_q"])-q))
                if did in design_metric:
                    actual_p.append(design_metric[did]["p_boundary_fit_205_250"])
                    reconstructed_p.append(p)
            same(row.get("ae_diagnostic_valid","").lower()=="true",model_ok,f"{did}/AE diagnostic validity")
        if len(actual_p)>=2:
            truth=np.asarray(actual_p);pred=np.asarray(reconstructed_p)
            denom=float(np.dot(truth-truth.mean(),truth-truth.mean()))
            r2=1-float(np.dot(pred-truth,pred-truth))/denom if denom>1e-20 else None
            rmse=float(np.sqrt(np.mean((pred-truth)**2)))
        else:r2=rmse=None
        same(summary["ae_reconstruction_post_fit_p"]["r2"],r2,"AE p R2")
        same(summary["ae_reconstruction_post_fit_p"]["rmse"],rmse,"AE p RMSE")
        same(summary["ae_reconstruction_post_fit_p"]["valid"],len(actual_p),"AE p valid")
        same(summary["ae_reconstruction_post_fit_p"]["total"],85,"AE p total")
        same(summary["ae_diagnostics_valid"],model_valid,"AE diagnostics valid")
        model_report={"included":True,"reconstructions":len(ids),"p_valid":len(actual_p),
                      "max_p_error":max_model_p_error,"max_q_error":max_model_q_error,
                      "max_encoded_progress_error":max_encoded_error}
    report={"status":"independently_audited","estimator":"minimum-image x-affine residual, centroid subtraction; centered OLS frames205..250",
            "audited_input_sha256":hashes,"conditions":len(designs),"saved_trajectories":len(arrays),
            "condition_metrics_valid":len(design_metric),"pairs":len(paired),
            "prefix_vs_prior":prefix_prior,"max_prefix_vs_baseline_abs":max_prefix_error,
            "max_q_abs_error":max_q_error,"max_p_abs_error":max_p_error,
            "max_D_abs_error":max_d_error,"amplitudes":amplitudes,
            "primary_small_success":primary,"model_diagnostics":model_report,
            "design_audits":reports}
    AUDIT.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"audit_path":str(AUDIT),"audit_sha256":sha(AUDIT),
        "conditions":len(designs),"saved_trajectories":len(arrays),
        "max_q_abs_error":max_q_error,"max_p_abs_error":max_p_error,
        "max_D_abs_error":max_d_error,"model_diagnostics":model_report},indent=2))


if __name__=="__main__":
    main()
