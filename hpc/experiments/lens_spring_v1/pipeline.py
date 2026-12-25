"""Project the same initial latent direction onto physical stiffness edits."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

from hpc.experiments.lens_dense_v1 import pipeline as dense
from hpc.experiments.lens_dense_v1 import collect as baseline
from hpc.experiments.lens_dense_v1.pipeline import C, F, parent, physical, read
from lss.engineering import spring_steps

CODE = Path(__file__).resolve().parent
P = read(CODE / "protocol.json")
OUT = dense.OUT.parent / P["job"]
FREEZE = OUT / "freeze.json"
PAIR = OUT.parent / "lens_pair_v1/direction.json"


def status(stage, **details):
    row = dict(stage=stage, time=time.time(), pid=os.getpid(), **details)
    C.dump(OUT / "status.json", row)
    print(row, flush=True)


def export(info, name, n, k, scores, counts):
    arm = f"k100_iter{n}"
    label = f"{name}_{arm}"
    folder = OUT / "physics" / label
    lines = spring_steps.spring_lines(info, k)
    coeff, bonds = C.parse_lammps_data(lines)
    if bonds != info["bonds"] or any(coeff[b][2] != v[2] for b, v in info["coeff"].items()):
        raise ValueError(f"Topology or rest length changed: {label}")
    np.testing.assert_array_equal(k, [coeff[bonds[pair]][1] for pair in info["pairs"]])
    script = info["script"].read_text()
    if script.count("run 299800") != 1:
        raise ValueError(f"Unexpected compression script: {label}")
    folder.mkdir(parents=True, exist_ok=False)
    network, run = folder / "network.lmp", folder / "in.compression"
    network.write_text("".join(lines))
    run.write_text(script.replace("run 299800", "run 10000"))
    return dict(name=name, label=label, arm=arm, steps=n, completed_steps=n,
                status="frozen", graph=C.sha(network), script=C.sha(run),
                eligible=len(k), k=k.tolist(), zero_count=int((k == 0).sum()),
                score_initial=scores[0], score_final=scores[-1],
                scores=scores.copy(), zero_counts=counts.copy())


def design(name, net, direction):
    info = physical.read_network(net["source"], net["index"])
    if (physical.verification_info(info) != net["verification"]
            or info["source_network_sha256"] != net["original"]
            or info["thermal_seed"] != 904298 + net["index"]):
        raise ValueError(f"Original changed: {name}")
    np.testing.assert_array_equal(info["k"], net["k"])
    ref = info["sim"][0]
    cached = ref.reference_context_edge_attr[:, 3].double()
    torch.testing.assert_close(cached, ref.edge_attr[:, 3].double(), rtol=0, atol=5.1e-7)
    initial = torch.as_tensor(info["k"], dtype=torch.float64)
    torch.testing.assert_close(cached, initial, rtol=0, atol=5.1e-7)
    path = parent.OUT / "gradients" / f"{name}.npz"
    C.J.checked(path, net["gradient"])
    with np.load(path) as saved:
        np.testing.assert_array_equal(info["pairs"], saved["pairs"])
        np.testing.assert_allclose(cached.numpy(), saved["k"], rtol=0, atol=1.e-12)
        saved_z = saved["z0"]
        saved_grad = direction.numpy() @ saved["Jk0"]
    dx = torch.zeros(info["atoms"].shape, dtype=torch.float64)
    # Use the cached feature as the offset so even exact zero reaches the encoder.
    def latent(k):
        return C.conditional_latent(info, dx, 0, k - cached)

    # Chain rule against the previous log-K Jacobian at the unedited cache.
    check = cached.detach().clone().requires_grad_()
    z = latent(check)
    g, = torch.autograd.grad(z.dot(direction), check)
    np.testing.assert_allclose(z.detach().numpy(), saved_z, atol=1.e-8, rtol=1.e-6)
    np.testing.assert_allclose((g * cached).numpy(), saved_grad, atol=1.e-8, rtol=1.e-6)

    k = initial.clone()
    radius = P["increment"] * float(initial.mean())
    scores, counts, rows = [], [], []
    for n in range(max(P["steps"]) + 1):
        k = k.detach().requires_grad_()
        score = latent(k).dot(direction)
        if not torch.isfinite(score):
            raise ValueError(f"Nonfinite latent score: {name} step {n}")
        scores.append(float(score.detach()))
        counts.append(int((k == 0).sum()))
        if n in P["steps"]:
            rows.append(export(info, name, n, k.detach().numpy(), scores, counts))
        if n < max(P["steps"]):
            gradient, = torch.autograd.grad(score, k)
            k = spring_steps.projected_step(k.detach(), gradient, radius)
    return rows


def prepare():
    torch.set_num_threads(1)
    if (OUT / "physics").exists() or FREEZE.exists():
        raise FileExistsError(OUT)
    C.J.checked(dense.FREEZE, P["parent_freeze_sha256"])
    C.J.checked(PAIR, P["direction_sha256"])
    base, pair = read(dense.FREEZE), read(PAIR)
    networks = base["networks"]
    names = {f"{s}_{i:05d}" for s in ("node_low", "stiffness_low") for i in range(80, 120)}
    if (read(dense.OUT / "seal.json")["sha256"] != P["parent_freeze_sha256"]
            or set(networks) != names or (pair["high"], pair["low"]) != (73, 70)
            or base["checkpoint"] != C.sha(C.ROOT / parent.P["checkpoint"])
            or pair["checkpoint"] != base["checkpoint"] or P["steps"] != [20, 40]):
        raise ValueError("Input or cohort mismatch")
    direction = torch.tensor(pair["direction"], dtype=torch.float64)
    np.testing.assert_array_equal(direction.numpy(), base["direction"])
    np.testing.assert_allclose(float(direction.norm()), 1., atol=1.e-12, rtol=0)
    code = dict(base["code"])
    for path in [CODE / "pipeline.py", CODE / "protocol.json", CODE / "collect.py",
                 Path(spring_steps.__file__), Path(baseline.__file__), PAIR, dense.FREEZE,
                 dense.OUT / "seal.json", Path(C.batch_delta_graphs.__code__.co_filename),
                 Path(C.parse_lammps_data.__code__.co_filename),
                 C.ROOT / "hpc/experiments/mini_temperature200_rc40_early/run_physical.py"]:
        code[str(path.relative_to(C.ROOT))] = C.sha(path)
    for path, digest in code.items():
        C.J.checked(C.ROOT / path, digest)
    receipt = dict(code=code, host=platform.node(), python=sys.executable, pid=os.getpid(),
                   start=time.time(), torch=torch.__version__, job=P["job"], workers=P["workers"],
                   lammps=C.sha(C.LMP), checkpoint=base["checkpoint"], direction=base["direction"],
                   parent_freeze=P["parent_freeze_sha256"])
    C.dump(OUT / "protocol_receipt.json", receipt)
    C.model_bundle()
    C.J.load_split("forty", "evaluation")
    designs = []
    with ThreadPoolExecutor(max_workers=P["workers"]) as pool:
        futures = [pool.submit(design, name, net, direction) for name, net in networks.items()]
        for future in futures:
            designs.extend(future.result())
            if len(designs) == 2 or len(designs) % 10 == 0:
                status("designing", prepared=len(designs), total=160,
                       endpoints_with_zero=sum(d["zero_count"] > 0 for d in designs))
    expected = {f"{name}_k100_iter{n}" for name in names for n in P["steps"]}
    if len(designs) != 160 or {r["label"] for r in designs} != expected:
        raise ValueError("Incomplete spring matrix")
    C.dump(FREEZE, dict(**receipt, networks=networks, designs=designs, end=time.time()))
    C.dump(OUT / "seal.json", dict(sha256=C.sha(FREEZE), timestamp=time.time()))


def main():
    if not FREEZE.exists():
        status("preparing")
        prepare()
    if not (OUT / "verification.json").exists():
        with patch.multiple(F, OUT=OUT, FREEZE=FREEZE, WORKERS=P["workers"], status=status):
            F.verify()
    status("collecting")
    from . import collect
    collect.main()
    index = C.ROOT / "notebooks/latent_space/experiment_results_index.md"
    entry = (OUT / "index_entry.md").read_text().strip()
    if entry not in index.read_text():
        with index.open("a") as stream:
            stream.write("\n\n" + entry + "\n")
    status("completed", report=str(OUT / "report.md"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        status("failed", error=traceback.format_exc())
        raise
