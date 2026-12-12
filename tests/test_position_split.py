import pytest
import torch
from lss.dynamics.position_evaluation import evaluate_autoencoder, evaluate


@pytest.mark.parametrize("method", [evaluate, evaluate_autoencoder])
def test_explicit_split_uses_corresponding_data(method, tmp_path):
    model = torch.nn.Linear(1, 1)
    result = dict(ae=model, dyn=model, normalizers={}, params={}, latent_stats={},
                  val_data=[[1]], test_data=[[1, 2]])
    kwargs = dict(output=tmp_path, seed=123, latent_dim=2, horizon=2)
    with pytest.raises(ValueError, match="validation simulation 0 has 1 frames"):
        method(result, **kwargs)
    with pytest.raises(ValueError, match="test simulation 0 has 2 frames"):
        method(result, split="test", **kwargs)
    result.pop("test_data")
    with pytest.raises(KeyError, match="test_data"):
        method(result, split="test", **kwargs)
