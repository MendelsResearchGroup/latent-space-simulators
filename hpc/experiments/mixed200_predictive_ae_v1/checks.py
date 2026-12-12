"""Focused local checks for the new causal input and gradient-routing risks."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

import evaluate as E
import run as S
import train_predictive as T
expand_warm_ae = T.expand_warm_ae
make_first_order_propagator = T.make_first_order_propagator
pack_history = T.pack_history
joint_losses = T.joint_losses
route_gradients = T.route_gradients


ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text())
OUT = ROOT / "notebooks/results/mixed200_predictive_ae_v1"


def flat_grad(module):
    return torch.cat([p.grad.detach().reshape(-1) for p in module.parameters()])


def main():
    torch.set_num_threads(1)
    manifest, _ = T.verify_inputs()
    sims, hashes = S.load_source_ids(manifest, 0, 0)
    if len(sims) != 2:
        raise ValueError("Expected two training-only sentinel trajectories")
    targets = E.D.C.BASE.target_cache(sims, "raw", 499)
    old, norm = E.D.load_ae(ROOT / P["frozen_inputs"]["warm_ae"]["path"], 2)
    if E.norm_sha(norm) != P["frozen_normalizer_sha256"]:
        raise ValueError("Frozen AE normalizer changed")
    expanded = expand_warm_ae(old)
    old.eval(); expanded.eval()
    parity = []
    with torch.no_grad():
        for i in range(2):
            for t in (0, 1, 2, 100):
                rows = [(i, t)]
                old_packed = E.D.C.BASE.batch_delta_graphs(
                    sims, rows, pos_dim=2, device="cpu",
                    node_feature_mode="normalized_delta", edge_mode="compact_stored")
                old_pred, old_z = old(
                    (old_packed["node_feature"] - norm["node_feature_mean"]) /
                    norm["node_feature_std"], old_packed["ref_pos"],
                    (old_packed["edge_attr"] - norm["edge_mean"]) / norm["edge_std"],
                    (old_packed["ref_edge_attr"] - norm["ref_edge_mean"]) / norm["ref_edge_std"],
                    old_packed["edge_index"], old_packed["batch"])
                z, h0, packed = pack_history(expanded, norm, sims, targets, rows)
                new_pred = expanded.decode(z, h0, packed["batch"])
                parity.append({"source": sims[i][0].source_name, "frame": t,
                               "z_max_abs": float((old_z - z).abs().max()),
                               "reconstruction_max_abs": float((old_pred - new_pred).abs().max())})
        max_parity = max(max(r["z_max_abs"], r["reconstruction_max_abs"]) for r in parity)
        if max_parity > 2e-6:
            raise ValueError("Expanded E6 failed old E2 current-frame parity")
        prefix, _, _ = pack_history(expanded, norm, sims, targets, [(0, 2)])
        poisoned = [x.clone() for x in targets]
        poisoned[0][3:] += 1000
        prefix_poisoned, _, _ = pack_history(expanded, norm, sims, poisoned, [(0, 2)])
        if not torch.equal(prefix, prefix_poisoned):
            raise ValueError("Observed prefix depends on future GT")
    stats = torch.load(ROOT / P["frozen_inputs"]["latent_stats"]["path"],
                       map_location="cpu", weights_only=False)
    finite_path = torch.zeros(201, 2, 2)
    if not T.complete_finite_path(finite_path):
        raise ValueError("Finite full-path gate rejects complete path")
    finite_path[200, 0, 0] = float("nan")
    if T.complete_finite_path(finite_path):
        raise ValueError("Finite full-path gate accepted a late invalid frame")
    torch.manual_seed(123)
    initial_prop = make_first_order_propagator()
    rows = [(0, 2), (1, 2)]
    gradients = {}
    updates = {}
    for arm in P["arms"]:
        ae = copy.deepcopy(expanded).train()
        prop = copy.deepcopy(initial_prop).train()
        ae_optimizer = torch.optim.Adam(ae.parameters(), lr=1e-5, weight_decay=1e-5)
        prop_optimizer = torch.optim.Adam(prop.parameters(), lr=1e-4, weight_decay=1e-5)
        current, future = joint_losses(ae, prop, norm, stats, sims, targets, rows)
        current_only = torch.cat([g.reshape(-1) for g in torch.autograd.grad(
            current, tuple(ae.parameters()), retain_graph=True)])
        future_only = torch.cat([g.reshape(-1) for g in torch.autograd.grad(
            future, tuple(ae.parameters()), retain_graph=True)])
        grad_norms = route_gradients(current, future, ae, prop, arm=arm)
        gradients[arm] = {"ae": flat_grad(ae).clone(), "prop": flat_grad(prop).clone()}
        expected = current_only if arm == "reconstruction_gradient_control" \
            else current_only + future_only
        if not torch.allclose(gradients[arm]["ae"], expected, atol=1e-6, rtol=1e-5):
            raise ValueError("AE objective received an unintended gradient")
        before = torch.cat([p.detach().reshape(-1) for p in prop.parameters()])
        ae_optimizer.step(); prop_optimizer.step()
        after = torch.cat([p.detach().reshape(-1) for p in prop.parameters()])
        updates[arm] = after - before
        gradients[arm]["losses"] = {"current": float(current.detach()),
                                   "future": float(future.detach())}
        gradients[arm]["norms"] = grad_norms
        if not torch.isfinite(after).all() or not torch.isfinite(gradients[arm]["ae"]).all():
            raise ValueError("Non-finite 10-step training gradient")
    control, joint = P["arms"]
    prop_grad_delta = float((gradients[control]["prop"] - gradients[joint]["prop"]).abs().max())
    prop_step_delta = float((updates[control] - updates[joint]).abs().max())
    ae_grad_delta = float((gradients[control]["ae"] - gradients[joint]["ae"]).norm())
    if prop_grad_delta > 1e-6 or prop_step_delta > 1e-8 or ae_grad_delta <= 1e-8:
        raise ValueError("Paired gradient-route comparison failed")
    report = {"status": "passed", "scope": "training IDs0 only, one network/source, no validation or test",
              "checks_script_sha256": T.sha(Path(__file__)),
              "protocol_sha256": T.sha(HERE / "protocol.json"),
              "predictive_module_sha256": T.sha(T.PREDICTIVE_PATH),
              "raw_trajectory_sha256": hashes, "warm_parity": parity,
              "warm_parity_max_abs": max_parity,
              "future_poison_prefix_exact": True,
              "complete_201_frame_finiteness_gate_passed": True,
              "prop_gradient_max_abs_between_arms": prop_grad_delta,
              "prop_first_adam_step_max_abs_between_arms": prop_step_delta,
              "ae_gradient_difference_l2": ae_grad_delta,
              "first_batch_losses": {arm: gradients[arm]["losses"] for arm in P["arms"]},
              "first_batch_preclip_norms": {arm: gradients[arm]["norms"] for arm in P["arms"]}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preflight_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
