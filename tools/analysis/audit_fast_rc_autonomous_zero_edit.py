"""Check that the zero-edit graph path reproduces the autonomous baseline."""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "MetaForge/src"), str(ROOT / "tools/analysis")]

from graph_utils import directional_side_indices_from_box
from lss.dynamics.capacity import load_experiment_bundle
from lss.dynamics.position_evaluation import _pref
from run_200md_rc_edge_sensitivity import BASE, MODEL, OUT as RC_OUT, grouped_springs, load_one, sha
from fast_rc_model_edits import edited_reference
from fast_rc_autonomous_edits import rollout


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    recipe = json.loads((MODEL / "propagator_recipe.json").read_text())
    bundle = load_experiment_bundle(MODEL / "propagator.pt", cfg=recipe["config"], device="cpu")
    for model in (bundle["ae"], bundle["dyn"]):
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    decoder = copy.deepcopy(bundle["ae"]).double().eval()
    original = [load_one(bundle, manifest, "stiffness_low", 119)[0]]
    pairs, group_index, k = grouped_springs(original)
    edited, delta = edited_reference(original, pairs, group_index, k, [])
    if torch.any(delta != 0):
        raise ValueError("Zero edit changed stiffness")
    pref, _ = _pref(original[0])
    sides = directional_side_indices_from_box(pref, quantile=.10)
    p0 = pref.x[:, :2].numpy()
    width = float(p0[sides["right"], 0].mean() - p0[sides["left"], 0].mean())
    height = float(p0[sides["top"], 1].mean() - p0[sides["bottom"], 1].mean())
    with torch.no_grad():
        base = rollout(bundle, decoder, original[0], sides, width, height)
        route = rollout(bundle, decoder, edited[0], sides, width, height)
    differences = {name: float(np.max(np.abs(left-right))) for name, left, right in
                   zip(("latent", "physical_position", "strain"), base, route)}
    if max(differences.values()) > 1e-10:
        raise ValueError(f"Zero-edit route parity failure: {differences}")
    out = RC_OUT / "autonomous_additive05/zero_edit_audit.json"
    out.write_text(json.dumps({"max_abs_difference": differences,
                               "script_sha256": sha(Path(__file__)),
                               "job_id": os.environ.get("PBS_JOBID")}, indent=2) + "\n")
    print(differences)


if __name__ == "__main__":
    main()
