"""Collect the locked raw-step ablation without using analysis scores for selection."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch


PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "notebooks/results/lens_raw_step_v1/attempt_02"
OUT = ROOT / "summary"
FAMILIES = {"n10": ("node_low", "stiffness_low"),
            "mixed": ("node_mixed", "stiffness_mixed")}
SEEDS = {"n10": (123, 456, 1024), "mixed": (123, 456, 1024, 786, 2048)}
ARMS = ("raw_delta", "raw_all")
ORDER = ("raw_all", "raw_delta", "baseline")


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b, tolerance=1e-10):
    return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=0, abs_tol=tolerance)


def describe(values, valid, total):
    return dict(mean=statistics.mean(values) if values else None,
                sd=statistics.stdev(values) if len(values)>1 else None,
                fits=len(values), valid=valid, total=total)


def check_history(history, seed, families, count, label):
    require(history["seed"] == seed, f"{label}: history seed mismatch")
    rows = history["evaluations"]
    require(rows and [r["epoch"] for r in rows] == list(range(0, rows[-1]["epoch"]+1, 2))
            and rows[-1]["epoch"] <= 200, f"{label}: validation cadence changed")
    best_epoch, best_score, stale = None, -math.inf, 0
    for row in rows:
        require(set(row["sources"]) == set(families), f"{label}: validation sources changed")
        eligible = True
        for family in families:
            item = row["sources"][family]
            require(item["total"] == count and 0 <= item["valid"] <= count,
                    f"{label}: validation count changed")
            require("one_step_standardized_mse" in item and
                    "rollout_state_standardized_mse" in item,
                    f"{label}: standardized diagnostics missing")
            eligible &= item["valid"] == count and item["rollout_p_r2"] is not None and math.isfinite(item["rollout_p_r2"])
        expected = (sum(row["sources"][f]["rollout_p_r2"] for f in families)/2
                    if eligible else None)
        require(row["eligible"] == eligible and
                (equal(row["selection_score"], expected) if eligible
                 else row["selection_score"] is None),
                f"{label}: eligibility or score differs from source metrics")
        improved = eligible and (best_epoch is None or expected > best_score+1e-4)
        require(row["selected"] == improved, f"{label}: selection tie rule changed")
        if improved:
            best_epoch, best_score, stale = row["epoch"], expected, 0
        else:
            stale += 2
        if stale >= 20 and best_epoch is not None:
            require(row is rows[-1], f"{label}: history continued past patience")
    recorded_epoch = history["best_epoch"] if "best_epoch" in history else history["current_best_epoch"]
    recorded_score = history["best_score"] if "best_score" in history else history["current_best_score"]
    require(recorded_epoch == best_epoch and
            (equal(recorded_score, best_score) if best_epoch is not None
             else recorded_score is None),
            f"{label}: selected epoch/score differs from history")
    if best_epoch is not None:
        selected = next(r for r in rows if r["epoch"] == best_epoch)
        require(selected["eligible"], f"{label}: selected epoch ineligible")
        return best_epoch, {f: selected["sources"][f]["rollout_p_r2"] for f in families}, rows
    return None, {f: None for f in families}, rows


def baseline_dir(cohort, seed):
    if cohort == "n10":
        return PROJECT / "notebooks/results/lens_sample_curve_v1" / f"paired_n10_s{seed}"
    return PROJECT / "notebooks/results/lens_invariant_paper_v1" / f"mixed_s{seed}"


def metric(summary, kind, family, total, label):
    item = summary[kind][family]
    require(item["total"] == total and 0 <= item["valid"] <= total,
            f"{label}: analysis count changed")
    for key in ("r2", "mae"):
        require(item[key] is None or math.isfinite(item[key]),
                f"{label}: nonfinite analysis {key}")
    return item


def checked_baseline(cohort, seed, plan, evidence):
    folder = baseline_dir(cohort, seed)
    families = FAMILIES[cohort]
    count = 20 if cohort == "n10" else 40
    total = 80 if cohort == "n10" else 100
    for name in ("recipe.json", "frozen.json", "prop_history.json", "summary.json",
                 "ae.pt", "prop.pt", "rollout.json", "reconstruction.json"):
        path = folder/name
        require(plan["hashes"][str(path)] == sha(path), f"Baseline input hash mismatch: {path}")
        evidence[str(path)] = sha(path)
    recipe = read(folder/"recipe.json")
    frozen = read(folder/"frozen.json")
    require(recipe["seed"] == seed and frozen["ae"] == sha(folder/"ae.pt")
            and frozen["prop"] == sha(folder/"prop.pt"),
            f"{folder}: baseline receipt mismatch")
    epoch, validation, history_rows = check_history(read(folder/"prop_history.json"), seed,
                                                     families, count, str(folder))
    require(epoch is not None, f"{folder}: baseline lacked an eligible checkpoint")
    expected = plan["validation_baseline"][f"{cohort}_s{seed}"]
    require(all(equal(validation[f], expected[f]) for f in families),
            f"{folder}: locked baseline validation differs")
    summary = read(folder/"summary.json")
    for family in families:
        for kind in ("reconstruction", "rollout"):
            metric(summary, kind, family, total, str(folder))
    return epoch, validation, summary, frozen, sum(not r["eligible"] for r in history_rows)


def checked_candidate(cohort, seed, arm, plan_hash, lock_hash, baseline_frozen, evidence):
    folder = ROOT/"fits"/f"{cohort}_s{seed}_{arm}"
    require(folder.is_dir(), f"Unfinished missing fit: {folder}")
    complete, failed = folder/"completed.json", folder/"failed.json"
    require(complete.is_file() != failed.is_file(),
            f"Fit must have exactly one completed or failed receipt: {folder}")
    recipe_path = folder/"recipe.json"
    recipe = read(recipe_path)
    require(recipe["fit"] == folder.name and recipe["cohort"] == cohort and
            recipe["seed"] == seed and recipe["arm"] == arm and
            recipe["plan_sha256"] == plan_hash and recipe["lock_sha256"] == lock_hash and
            recipe["ae_sha256"] == baseline_frozen["ae"] and
            recipe["baseline_hashes"]["prop.pt"] == baseline_frozen["prop"],
            f"Candidate recipe mismatch: {folder}")
    evidence[str(recipe_path)] = sha(recipe_path)
    families = FAMILIES[cohort]
    count = 20 if cohort == "n10" else 40
    total = 80 if cohort == "n10" else 100
    history_path = folder/"prop_history.json"
    if history_path.is_file():
        history = read(history_path)
        require(history["arm"] == arm, f"Candidate history arm mismatch: {folder}")
        epoch, validation, rows = check_history(history, seed, families, count, str(folder))
        evidence[str(history_path)] = sha(history_path)
    else:
        require(failed.is_file(), f"Completed fit has no history: {folder}")
        epoch, validation, rows = None, {f: None for f in families}, []
    if failed.is_file():
        failure = read(failed)
        require(failure["fit"] == folder.name and failure["recipe_sha256"] == sha(recipe_path),
                f"Failed receipt mismatch: {folder}")
        if history_path.is_file():
            require(failure["history_sha256"] == sha(history_path),
                    f"Failed history hash mismatch: {folder}")
        evidence[str(failed)] = sha(failed)
        return dict(status="failed", epoch=epoch, validation=validation,
                    summary=None, history_rows=len(rows),
                    ineligible_epochs=sum(not r["eligible"] for r in rows),
                    failure=failure["reason"])
    receipt = read(complete)
    require(receipt["fit"] == folder.name, f"Completion identity mismatch: {folder}")
    expected_files = set(receipt["hashes"])
    actual_files = {p.name for p in folder.iterdir() if p.is_file()} - {"completed.json"}
    require(expected_files == actual_files, f"Completed fit file set differs: {folder}")
    for name, digest in receipt["hashes"].items():
        path = folder/name
        require(sha(path) == digest, f"Completed fit hash mismatch: {path}")
        evidence[str(path)] = digest
    evidence[str(complete)] = sha(complete)
    frozen = read(folder/"frozen.json")
    require(frozen["ae"] == baseline_frozen["ae"] and
            frozen["baseline"] == baseline_frozen["prop"] and
            frozen["recipe"] == sha(recipe_path) and
            frozen["prop"] == sha(folder/"prop.pt") and
            frozen["response_informed"] is True,
            f"Candidate freeze receipt mismatch: {folder}")
    checkpoint = torch.load(folder/"prop.pt", map_location="cpu", weights_only=False)
    require(checkpoint["seed"] == seed and checkpoint["arm"] == arm and
            checkpoint["epoch"] == epoch and equal(checkpoint["score"], history["best_score"]),
            f"Checkpoint selection mismatch: {folder}")
    require(epoch is not None, f"Completed fit has no eligible validation checkpoint: {folder}")
    summary = read(folder/"summary.json")
    scored = read(folder/"rollout.json")["summary"]
    require(summary["rollout"] == scored,
            f"Candidate rollout summary differs from scored rows: {folder}")
    for family in families:
        metric(summary, "rollout", family, total, str(folder))
    return dict(status="completed", epoch=epoch, validation=validation,
                summary=summary, history_rows=len(rows),
                ineligible_epochs=sum(not r["eligible"] for r in rows), failure=None)


def main():
    require(not OUT.exists(), f"Refusing to overwrite summary: {OUT}")
    plan_path, lock_path = ROOT/"plan.json", ROOT/"lock.json"
    plan_hash, lock_hash = sha(plan_path), sha(lock_path)
    plan = read(plan_path)
    require(read(lock_path)["sha256"] == plan_hash and plan["study"] == "lens_raw_step_v1" and
            tuple(plan["arms"]) == ARMS and tuple(plan["low_seeds"]) == SEEDS["n10"] and
            tuple(plan["mixed_seeds"]) == SEEDS["mixed"], "Locked raw-step plan differs")
    expected_queue = [f"{cohort}_s{seed}_{arm}" for cohort in ("n10", "mixed")
                      for seed in SEEDS[cohort] for arm in ARMS]
    require(plan["queue"] == expected_queue and plan["margin"] == .01,
            "Locked queue or margin differs")
    evidence = {str(plan_path): plan_hash, str(lock_path): lock_hash}
    for name, digest in plan["hashes"].items():
        path = Path(name)
        require(sha(path) == digest, f"Plan input hash mismatch: {path}")
        evidence[str(path)] = digest
    rows = []
    by_fit = {}
    for cohort in ("n10", "mixed"):
        total = 80 if cohort == "n10" else 100
        for seed in SEEDS[cohort]:
            epoch, validation, baseline, frozen, baseline_ineligible = checked_baseline(
                cohort, seed, plan, evidence)
            fit_key = f"{cohort}_s{seed}"
            by_fit[fit_key] = {"baseline": dict(status="completed", epoch=epoch,
                                                 validation=validation, summary=baseline,
                                                 ineligible_epochs=baseline_ineligible,
                                                 failure=None)}
            for arm in ARMS:
                by_fit[fit_key][arm] = checked_candidate(cohort, seed, arm, plan_hash,
                                                           lock_hash, frozen, evidence)
            for arm in ("baseline", *ARMS):
                item = by_fit[fit_key][arm]
                for family in FAMILIES[cohort]:
                    analysis = (item["summary"]["rollout"][family]
                                if item["summary"] is not None else None)
                    ae = baseline["reconstruction"][family]
                    rows.append(dict(cohort=cohort, seed=seed, arm=arm, family=family,
                                     status=item["status"], selected_epoch=item["epoch"],
                                     validation_r2=item["validation"][family],
                                     validation_valid=(20 if cohort == "n10" else 40)
                                     if item["validation"][family] is not None else 0,
                                     validation_total=20 if cohort == "n10" else 40,
                                     ae_r2=ae["r2"], ae_mae=ae["mae"],
                                     ae_valid=ae["valid"], ae_total=total,
                                     rollout_r2=analysis["r2"] if analysis else None,
                                     rollout_mae=analysis["mae"] if analysis else None,
                                     rollout_valid=analysis["valid"] if analysis else 0,
                                     rollout_total=total,
                                     ineligible_epochs=item["ineligible_epochs"],
                                     failure=item.get("failure")))
    summary = dict(validation={}, evaluation={}, choice=None,
                   criterion=dict(margin=plan["margin"], order=ORDER,
                                  selection_split="validation only"))
    for cohort in ("n10", "mixed"):
        summary["validation"][cohort] = {}
        summary["evaluation"][cohort] = {}
        for family in FAMILIES[cohort]:
            v, e = {}, {}
            for arm in ("baseline", *ARMS):
                group = [r for r in rows if r["cohort"] == cohort and r["family"] == family
                         and r["arm"] == arm]
                vv = [r["validation_r2"] for r in group if r["validation_r2"] is not None]
                v[arm] = describe(vv, sum(r["validation_valid"] for r in group),
                                  sum(r["validation_total"] for r in group))
                ae = [r["ae_r2"] for r in group if r["ae_r2"] is not None]
                rr = [r["rollout_r2"] for r in group if r["rollout_r2"] is not None]
                rm = [r["rollout_mae"] for r in group if r["rollout_mae"] is not None]
                e[arm] = dict(ae_r2=describe(ae, sum(r["ae_valid"] for r in group),
                                             sum(r["ae_total"] for r in group)),
                              ae_mae=describe([r["ae_mae"] for r in group if r["ae_mae"] is not None],
                                              sum(r["ae_valid"] for r in group),
                                              sum(r["ae_total"] for r in group)),
                              rollout_r2=describe(rr, sum(r["rollout_valid"] for r in group),
                                                   sum(r["rollout_total"] for r in group)),
                              rollout_mae=describe(rm, sum(r["rollout_valid"] for r in group),
                                                    sum(r["rollout_total"] for r in group)),
                              failed_fits=sum(r["status"] == "failed" for r in group),
                              ineligible_validation_epochs=sum(r["ineligible_epochs"] for r in group),
                              total_fits=len(group))
            for arm in ARMS:
                paired = [by_fit[f"{cohort}_s{seed}"]["baseline"]["validation"][family]
                          - by_fit[f"{cohort}_s{seed}"][arm]["validation"][family]
                          for seed in SEEDS[cohort]
                          if by_fit[f"{cohort}_s{seed}"][arm]["validation"][family] is not None]
                v[arm]["paired_loss_vs_baseline"] = statistics.mean(paired) if paired else None
                v[arm]["paired_fits"] = len(paired)
                v[arm]["margin_pass"] = (all(by_fit[f"{cohort}_s{seed}"][arm]["status"] == "completed"
                                             for seed in SEEDS[cohort]) and
                                          len(paired) == len(SEEDS[cohort]) and
                                          v[arm]["paired_loss_vs_baseline"] <= plan["margin"])
            summary["validation"][cohort][family] = v
            summary["evaluation"][cohort][family] = e
    summary["candidate_pass"] = {arm: all(summary["validation"][cohort][family][arm]["margin_pass"]
                                          for cohort in ("n10", "mixed") for family in FAMILIES[cohort])
                                 for arm in ARMS}
    summary["choice"] = next(arm for arm in ORDER if arm == "baseline" or summary["candidate_pass"][arm])
    OUT.mkdir(parents=True)
    csv_path = OUT/"per_fit.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = OUT/"summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    provenance = dict(host=platform.node(), python=sys.executable, pid=os.getpid(),
                      time=time.time(), code_sha256=sha(Path(__file__)),
                      plan_sha256=plan_hash, lock_sha256=lock_hash,
                      input_hashes=evidence,
                      output_hashes={"per_fit.csv": sha(csv_path), "summary.json": sha(summary_path)},
                      selection="validation only; evaluation tabulated after choice")
    (OUT/"provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False)+"\n")
    print(f"Raw-step selected arm: {summary['choice']}; summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
