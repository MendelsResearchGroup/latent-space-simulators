"""Verify exact warm-start parity and four-coordinate training on two train IDs."""
import torch
from .run import V, J, expand, Predictor


def check():
    warm, norm = J.warm_model()
    four = expand(warm, 123)
    V.S.widen_node_input(warm)
    sims, _ = J.load_raw(0, 0)
    static, edges = V.prepared(warm, norm, sims)
    with torch.no_grad():
        for i in (0, 1):
            z, w = [V.unmasked_latent(m, norm, sims, static, edges, (i, 20)) for m in (warm, four)]
            torch.testing.assert_close(z, w[:2], atol=1e-5, rtol=1e-5)
            b = torch.zeros(len(static[i]), dtype=torch.long, device=V.DEVICE)
            torch.testing.assert_close(warm.decode(z[None], static[i], b),
                                       four.decode(w[None], static[i], b), atol=1e-5, rtol=1e-5)
    terms = V.spatial_losses(four, four, Predictor().to(V.DEVICE), norm, torch.ones(4, device=V.DEVICE),
                             sims, static, edges, [(0, 20), (1, 20)], 123, 0, "spatial_jepa")
    (terms[0] + terms[1]).backward()
    grad = four.decoder_token_proj.weight.grad[:, 2:]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    print("Matched warm outputs and trainable added columns", float(grad.norm()))


if __name__ == "__main__":
    check()
