"""One spatial-residual loss arm using the frozen full200 training/evaluation path."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import torch

ROOT = Path(os.environ["LSS_PROJECT_ROOT"])
CODE = Path(__file__).resolve().parent
OUT = ROOT / "notebooks/results/mixed200_reduced_spatial_loss"
PROTOCOL = json.loads((CODE / "protocol.json").read_text())
FULL200 = ROOT / PROTOCOL["full200_frozen_code"]
spec = importlib.util.spec_from_file_location("frozen_full200_spatial_parent", FULL200 / "run.py")
assert spec is not None and spec.loader is not None
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def undirected_graph_filter(edge_index: torch.Tensor, batch: torch.Tensor):
    """Return Sx=.5(x+one-hop mean), with duplicate edges removed and isolates fixed."""
    pair = torch.unique(torch.sort(edge_index.long(), dim=0).values, dim=1)
    assert bool((pair[0] != pair[1]).all())
    src = torch.cat((pair[0], pair[1]))
    dst = torch.cat((pair[1], pair[0]))
    assert bool((batch[src] == batch[dst]).all())
    counts = torch.zeros((len(batch), 1), dtype=torch.float32, device=batch.device)
    counts.index_add_(0, dst, torch.ones((len(dst), 1), dtype=counts.dtype, device=batch.device))

    def apply(values: torch.Tensor) -> torch.Tensor:
        sums = torch.zeros_like(values).index_add_(0, dst, values[src])
        neighbor = torch.where(counts > 0, sums / counts.clamp_min(1), values)
        return 0.5 * (values + neighbor)

    return apply


def spatial_train_batch(ae, prop, norm: dict, stats: dict, sims: list,
                        indices: list[int]) -> torch.Tensor:
    rows = [(i, 1) for i in indices]
    seed_pack = B.pack(sims, rows)
    z, h0, context = B.encode_seed(ae, norm, seed_pack)
    smooth = undirected_graph_filter(seed_pack["edge_index"], seed_pack["batch"])
    frames = tuple(PROTOCOL["train"]["position_frames"])
    targets = {frame: B.target(B.pack(sims, [(i, frame) for i in indices]), norm)
               for frame in frames}
    losses = []
    for frame in range(2, 201):
        z = B.step(prop, stats, z, context)
        if frame in targets:
            residual = ae.decode(z, h0, seed_pack["batch"]) - targets[frame]
            zero = torch.zeros_like(residual)
            raw = B.graph_mse(residual, zero, seed_pack["batch"], len(indices))
            coherent = B.graph_mse(smooth(residual), zero, seed_pack["batch"], len(indices))
            losses.append(raw + coherent)
    assert len(losses) == len(frames)
    return torch.stack(losses).mean()


def main(arm: str) -> None:
    assert arm == "frozen_ae" and PROTOCOL["arms"] == [arm]
    # The frozen parent owns data loading, full recurrence, checkpointing, and
    # observed-path versus autonomous physical evaluation. Only its batch loss
    # and artifact destination are replaced for this one declared arm.
    B.PROTOCOL = PROTOCOL
    B.CODE = CODE
    B.OUT = OUT
    B.LOSS_FRAMES = tuple(PROTOCOL["train"]["position_frames"])
    B.VAL_FRAMES = tuple(PROTOCOL["checkpoint"]["validation_frames"])
    B.train_batch = spatial_train_batch
    B.main(arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=PROTOCOL["arms"], required=True)
    main(parser.parse_args().arm)
