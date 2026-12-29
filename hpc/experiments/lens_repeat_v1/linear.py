"""Independent stress-free whole-network sign check of the sealed AE1 ensemble.

Read only archived originals and terminal designs. No design search or simulator
is involved. The first solve reproduces the fixed-shear C=B-N calculation in
lens_gap_mechanics_v1; the second solves force and transverse-stress balance.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from hpc.experiments.lens_gap_mechanics_v1.mechanics import readgraph
from lss.engineering import linear_response


BASE = ROOT / "notebooks/results/lens_ae1_ensemble_v1"
OUT = ROOT / "notebooks/results/lens_repeat_v1/linear"
PLAN = BASE / "plan.json"
NETWORKS = BASE / "networks.csv"
SOURCES = ("node_low", "stiffness_low")
TOL = 1e-8


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def save(name: str, value):
    path = OUT / name
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def checked_hash(path: Path, expected: str) -> str:
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}: {actual} != {expected}")
    return actual


def linear_moduli(x, box, edges, k):
    """Same weighted extension projection and translation pin as normal_moduli."""
    n = len(x)
    i, j = edges.T
    v = x[j] - x[i]
    v -= box * np.rint(v / box)
    lengths = np.linalg.norm(v, axis=1)
    if min(lengths) <= 0 or min(k) <= 0 or min(box) <= 0:
        raise ValueError("Nonpositive length, stiffness or cell size")
    w = v * (np.sqrt(2 * k / np.prod(box)) / lengths)[:, None]
    b = w * v
    a = coo_matrix(
        (np.column_stack((-w, w)).ravel(),
         (np.repeat(np.arange(len(i)), 4),
          (2 * edges[:, :, None] + np.arange(2)).ravel())),
        shape=(len(i), 2 * n),
    ).tocsc()
    g = a[:, 2:]
    u = splu((g.T @ g).tocsc()).solve(g.T @ b)
    internal = g @ u
    rest = b - internal
    if np.max(np.abs(g.T @ rest)) > TOL:
        raise ValueError("Force imbalance")
    affine = b.T @ b
    nonaffine = internal.T @ internal
    relaxed = rest.T @ rest
    np.testing.assert_allclose(relaxed + nonaffine, affine, rtol=1e-8, atol=1e-10)
    if np.linalg.eigvalsh(relaxed)[0] <= 1e-12:
        raise ValueError("Singular normal stiffness")
    p = float(relaxed[0, 1] / relaxed[1, 1])
    p_second = float(linear_response.equilibrium(x, box, edges, k)[0])
    if abs(p - p_second) >= TOL:
        raise ValueError(f"Two-solve disagreement: {p} versus {p_second}")
    return {
        "p_linear": p,
        "p_force_balance": p_second,
        "two_solve_abs": abs(p - p_second),
        "p_affine": float(affine[0, 1] / affine[1, 1]),
        "cross_affine": float(affine[0, 1]),
        "cross_nonaffine": float(nonaffine[0, 1]),
        "cross_relaxed": float(relaxed[0, 1]),
        "transverse_affine": float(affine[1, 1]),
        "transverse_nonaffine": float(nonaffine[1, 1]),
        "transverse_relaxed": float(relaxed[1, 1]),
        "affine_matrix": affine.tolist(),
        "nonaffine_matrix": nonaffine.tolist(),
        "relaxed_matrix": relaxed.tolist(),
    }


def cases():
    plan = read_json(PLAN)
    originals = {(r["source"], int(r["index"])): r for r in plan["originals"]}
    with NETWORKS.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 71 or len(originals) != 71:
        raise ValueError("Expected 71 frozen originals and 71 paired response rows")
    if {tuple((r["source"], int(r["index"]))) for r in rows} != set(originals):
        raise ValueError("Response rows differ from the frozen original set")
    if not all(r["valid"] == "True" for r in rows):
        raise ValueError("Sealed response table contains invalid cases")
    return plan, [(r, originals[r["source"], int(r["index"])]) for r in rows]


def run_case(response_row, original, arm, plan_sha):
    source, index = response_row["source"], int(response_row["index"])
    case = response_row["case"]
    row = {"source": source, "index": index, "case": case, "arm": arm,
           "valid": False, "p_box_ols_10_50": float(response_row["box_original" if arm == "original" else "box_edited"])}
    try:
        folder = Path(original["folder"])
        source_network = folder / "network.lmp"
        checked_hash(source_network, original["network_sha256"])
        checked_hash(folder / "baseline.json", original["baseline_sha256"])
        if arm == "original":
            network = source_network
            response = folder / "baseline.json"
            expected_network = original["network_sha256"]
            archived_inputs = {"source_template": checked_hash(folder / "template", original["template_sha256"])}
        else:
            design = BASE / case
            freeze_path = design / "freeze.json"
            seal = read_json(design / "seal.json")
            checked_hash(freeze_path, seal["sha256"])
            freeze = read_json(freeze_path)
            verification = freeze["verification"]
            if freeze["plan"] != plan_sha or verification["source_network_sha256"] != original["network_sha256"]:
                raise ValueError("Freeze references a different plan or original network")
            if verification["source_script_sha256"] != original["template_sha256"]:
                raise ValueError("Freeze source template differs from original plan")
            checked_hash(folder / "template", verification["source_script_sha256"])
            network = design / "edited/network.lmp"
            response = design / "edited/response.json"
            expected_network = verification["network_sha256"]
            checked_hash(network, expected_network)
            checked_hash(design / "edited/in.compression", verification["script_sha256"])
            checked_hash(response, response_row["response_sha256"])
            archived_inputs = {"freeze": digest(freeze_path),
                               "source_template": verification["source_script_sha256"],
                               "edited_script": verification["script_sha256"],
                               "response": digest(response)}
        if abs(float(read_json(response)["p_box_fit_10_50"]) - row["p_box_ols_10_50"]) >= 1e-10:
            raise ValueError("Box response differs from paired table")
        graph = readgraph(network)
        if arm == "edited":
            source_graph = readgraph(source_network)
            for old, new in zip(source_graph[1:], graph[1:]):
                np.testing.assert_allclose(old, new, atol=6e-11, rtol=0)
        result = linear_moduli(*graph)
        row.update(result)
        row.update(valid=True, network_sha256=expected_network,
                   archived_inputs=archived_inputs,
                   box_abs=abs(result["p_linear"] - row["p_box_ols_10_50"]),
                   sign_agrees=(result["p_linear"] < 0) == (row["p_box_ols_10_50"] < 0),
                   negative_margin=-result["p_linear"])
    except (OSError, ValueError, KeyError, AssertionError, RuntimeError,
            np.linalg.LinAlgError) as error:
        row.update(error=repr(error), trace=traceback.format_exc())
    return row


def summarize(rows):
    groups = {}
    for source in SOURCES:
        for arm in ("original", "edited"):
            group = [r for r in rows if r["source"] == source and r["arm"] == arm]
            valid = [r for r in group if r["valid"]]
            negative = [r for r in valid if r["p_linear"] < 0]
            summary = {
                "valid": len(valid), "total": len(group),
                "sign_agreement": sum(r["sign_agrees"] for r in valid),
                "negative": len(negative),
                "failures": [{"index": r["index"], "error": r["error"]} for r in group if not r["valid"]],
            }
            if valid:
                summary.update(
                    max_two_solve_abs=max(r["two_solve_abs"] for r in valid),
                    max_box_abs=max(r["box_abs"] for r in valid),
                    min_negative_margin=min(r["negative_margin"] for r in negative) if negative else None,
                    max_negative_margin=max(r["negative_margin"] for r in negative) if negative else None,
                    mean_p_linear=float(np.mean([r["p_linear"] for r in valid])),
                    mean_p_box_ols_10_50=float(np.mean([r["p_box_ols_10_50"] for r in valid])),
                    moduli={key: {"mean": float(np.mean([r[key] for r in valid])),
                                    "min": min(r[key] for r in valid), "max": max(r[key] for r in valid)}
                            for key in ("cross_affine", "cross_relaxed", "transverse_affine", "transverse_relaxed")},
                )
            groups[source + "/" + arm] = summary
    return groups


def main():
    os.nice(8)
    plan, pairs = cases()
    plan_sha = digest(PLAN)
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {str(p): digest(p) for p in (PLAN, NETWORKS, Path(__file__),
               Path(readgraph.__code__.co_filename), Path(linear_response.__file__))}
    save("plan.json", {"question": "Do sealed ensemble originals and edits retain their whole-network signs under stress-free linear elasticity?",
                       "rule": "All 71 frozen originals and all 71 sealed terminal designs; no response filtering. Minimum-image springs, reset rest lengths, fixed shear, free transverse stress, C=B-N, p=C12/C22. Compare to box OLS frames 10-50.",
                       "host": platform.node(), "python": sys.executable, "numpy": np.__version__,
                       "scipy": scipy.__version__, "pid": os.getpid(), "started": time.time(),
                       "files": inputs, "expected_cases": 142})
    rows = []
    for response_row, original in pairs:
        for arm in ("original", "edited"):
            row = run_case(response_row, original, arm, plan_sha)
            rows.append(row)
            print(time.ctime(), len(rows), row["case"], arm, row.get("p_linear"), row.get("error"), flush=True)
        save("results.json", rows)
        save("summary.json", summarize(rows))
    save("completed.json", {"total": len(rows), "valid": sum(r["valid"] for r in rows),
                            "finished": time.time(), "hashes": {name: digest(OUT / name)
                            for name in ("plan.json", "results.json", "summary.json")}})


if __name__ == "__main__":
    main()
