"""Export frozen selected latent trajectories for visual comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from hpc.experiments.paper_jepa_2d_v1 import run_v3 as J


@torch.no_grad()
def main(arm: str, seed: int):
    if arm not in J.P["arms"] or seed not in J.P["seeds"]:
        raise ValueError((arm, seed))
    folder = J.OUT / f"{arm}_s{seed}"
    selected = json.loads((folder / "selected_frozen.json").read_text())
    if selected["arm"] != arm or selected["seed"] != seed:
        raise ValueError("Selected identity changed")
    checkpoint = folder / f"selected_epoch_{selected['selected_epoch']:03d}.pt"
    if J.sha(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed")
    result_path = folder / "latent_rollout_validation_frames0_20.csv"
    receipt_path = folder / "postfit_rollout_receipt.json"
    if result_path.exists() or receipt_path.exists():
        raise FileExistsError("Postfit latent export already exists")
    sims, hashes = J.load_raw(60, 64)
    ae, norm = J.warm_model()
    stats = J.frozen_stats()
    R = J.H.frozen_modules()
    model = R.RollingHistoryGraphPropagator(attention=True).to(J.DEVICE)
    saved = torch.load(checkpoint, map_location=J.DEVICE, weights_only=False)
    if saved["epoch"] != selected["selected_epoch"] or saved["protocol_sha256"] != selected["protocol_sha256"]:
        raise ValueError("Selected checkpoint metadata changed")
    ae.load_state_dict(saved["ae_state_dict"], strict=True)
    model.load_state_dict(saved["predictor_state_dict"], strict=True)
    ae.eval(); model.eval()
    h0 = J.static_h0(ae, norm, sims)
    rows = []
    for i, sim in enumerate(sims):
        source, ident = str(sim[0].source_name), int(sim[0].source_sim_id)
        latent, _, _ = J.encode(ae, norm, sims, h0, [(i, t) for t in range(3)])
        window = latent[None]
        context, tokens, mask = J.contexts(model, h0, [i], stats)
        path = [latent[t] for t in range(3)]
        for _ in range(3, 21):
            following = window[:, -1] + (
                model((window - stats["z_mean"]) / stats["z_std"], context,
                      encoded_tokens=tokens, padding_mask=mask) * stats["dz_std"] + stats["dz_mean"])
            path.append(following[0])
            window = torch.cat((window[:, 1:], following[:, None]), dim=1)
        for frame, z in enumerate(path):
            rows.append({"source": source, "trajectory_id": ident, "frame": frame,
                         "z0": float(z[0]), "z1": float(z[1])})
    table = pd.DataFrame(rows, columns=("source", "trajectory_id", "frame", "z0", "z1"))
    if len(table) != 10 * 21:
        raise ValueError("Postfit export row count changed")
    table.to_csv(result_path, index=False)
    J.dump(receipt_path, {"status": "completed", "arm": arm, "seed": seed,
        "selected_epoch": selected["selected_epoch"],
        "selected_checkpoint_sha256": selected["checkpoint_sha256"],
        "source_ids": [60, 64], "frames": [0, 20],
        "frames_0_to_2": "encoded observed true positions",
        "frames_3_to_20": "autonomous predictor; no future true position encoding",
        "columns": list(table.columns), "rows": len(table),
        "csv_path": str(result_path.relative_to(J.ROOT)), "csv_sha256": J.sha(result_path),
        "raw_trajectory_hashes": hashes,
        "postfit_export_code_sha256": J.sha(Path(__file__))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=J.P["arms"], required=True)
    parser.add_argument("--seed", type=int, choices=J.P["seeds"], required=True)
    args = parser.parse_args()
    main(args.arm, args.seed)
