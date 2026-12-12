"""Focused 2D parity and 4D tensor checks for the width-study H8 port."""
from pathlib import Path

import torch
import pytest

from hpc.experiments.jepa_width_v1 import propagate as W


def test_h8_two_dimensional_loss_and_rollout_match_frozen(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    folder = root / "notebooks/results/paper_spatial_jepa_2d_v3/spatial_jepa_s123"
    if not (folder / "train_cache.pt").is_file():
        pytest.skip("Requires PC-only frozen H8 training cache")
    monkeypatch.setenv("LSS_PROJECT_ROOT", str(root))
    from hpc.experiments.paper_spatial_jepa_2d_v3 import run as V
    from hpc.experiments.paper_latent_h8_v1 import run as H

    torch.set_num_threads(6)
    R = V.H.frozen_modules()
    train = torch.load(folder / "train_cache.pt", map_location="cpu", weights_only=False)
    val = torch.load(folder / "validation_cache.pt", map_location="cpu", weights_only=False)
    stats = torch.load(folder / "train_statistics.pt", map_location="cpu", weights_only=False)
    bundle = torch.load(V.J.ROOT / V.J.P["warm_ae"], map_location="cpu", weights_only=False)
    norm = bundle["normalizers"]
    ae = V.J.make_canonical_autoencoder(pos_dim=2, node_feature_dim=2,
        edge_feature_dim=4, reconstruction_dim=2,
        config=V.J.CanonicalDynamicsConfig(latent_dim=2))
    ae.set_edge_normalization(norm["edge_mean"], norm["edge_std"],
                              norm["ref_edge_mean"], norm["ref_edge_std"])
    ae.load_state_dict(bundle["model_state_dict"], strict=True)
    V.S.widen_node_input(ae)
    ae.load_state_dict(torch.load(folder / "selected_ae.pt", map_location="cpu", weights_only=False)["ae_state_dict"], strict=True)
    ae.cpu().eval().requires_grad_(False)
    norm = {key: value.cpu() for key, value in norm.items()}
    state = torch.load(folder / "selected_prop.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    original = R.RollingHistoryGraphPropagator(attention=True).cpu().eval()
    generic = W._model_class()(attention=True, latent_dim=2).cpu().eval()
    original.load_state_dict(state, strict=True)
    generic.load_state_dict(state, strict=True)
    examples = [(0, 2), (60, 100)]
    legacy_batch = H.examples_batch(R, train, examples, True)
    generic_batch = W._batch(train, examples, train=True, dim=2)
    for old, new in zip(legacy_batch, generic_batch):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    with torch.no_grad():
        old_loss = H.losses(R, original, legacy_batch, stats)
        new_loss = W._losses(generic, generic_batch, stats)
        for old, new in zip(old_loss, new_loss):
            torch.testing.assert_close(old, new, rtol=0, atol=0)
        old_paths = R.rollout_paths(original, val[:2], stats, ae, norm)
        new_paths = W.rollout_paths(generic, val[:2], stats, ae, norm, R)
    for (_, truth_old, pred_old), (_, truth_new, pred_new) in zip(old_paths, new_paths):
        torch.testing.assert_close(truth_old, truth_new, rtol=0, atol=0)
        torch.testing.assert_close(pred_old, pred_new, rtol=0, atol=0)


def test_four_dimensional_h8_shapes_and_gradients():
    torch.set_num_threads(6)
    torch.manual_seed(123)
    model = W._model_class()(attention=True, latent_dim=4)
    z = torch.randn(12, 4)
    token = torch.randn(7, 16)
    records = [{"z": z, "context": token.mean(0), "h0": token}]
    batch = W._batch(records, [(0, 2)], train=True, dim=4)
    assert batch[0].shape == (1, 3, 4)
    assert batch[1].shape == (1, 8, 4)
    stats = {"z_mean": torch.zeros(4), "z_std": torch.ones(4),
             "dz_mean": torch.zeros(4), "dz_std": torch.ones(4),
             "context_mean": torch.zeros(16), "context_std": torch.ones(16)}
    one, h8 = W._losses(model, batch, stats)
    assert torch.isfinite(one) and torch.isfinite(h8)
    h8.backward()
    assert model.head[-1].weight.grad is not None
    assert torch.isfinite(model.head[-1].weight.grad).all()
