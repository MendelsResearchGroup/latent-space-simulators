"""CUDA gradient of the frozen, frame-zero AE projection for disjoint graphs."""
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import torch
from hpc.experiments.lens_edge_v1 import pilot


class Batch:
    def __init__(self, infos, ae, norm, direction):
        self.ae, self.norm, self.direction = ae, norm, direction
        frames = [i['sim'][0] for i in infos]
        self.counts = [len(i['atoms']) for i in infos]
        self.graph = torch.repeat_interleave(torch.arange(len(infos)), torch.tensor(self.counts)).cuda()
        self.index = torch.cat([f.edge_index.long() + int(offset) for f, offset in
                                zip(frames, np.cumsum([0] + self.counts[:-1]))], dim=1).cuda()
        self.box = torch.cat([2 * f.reference_box_half_extent.double().expand(f.edge_index.size(1), 2)
                              for f in frames]).cuda()
        self.positions = torch.cat([f.reference_context_positions[:, :2].double() for f in frames]).cuda()
        self.stored = torch.cat([f.reference_context_edge_attr[:, :4].double() for f in frames]).cuda()
        self.original = self.geometry(self.positions)
        # Frame zero has zero normalized displacement and zero relative edge change.
        self.node = torch.cat([(-norm['node_feature_mean'] / norm['node_feature_std']).expand(len(self.positions), -1),
                               self.positions.new_zeros((len(self.positions), 1))], dim=1)
        self.edge = (-norm['edge_mean'] / norm['edge_std']).expand(self.index.shape[1], -1)

    def geometry(self, pos):
        diff = pos[self.index[1]] - pos[self.index[0]]
        vec = diff - (diff / self.box).round() * self.box
        return torch.cat((vec, vec.norm(dim=1, keepdim=True)), dim=1)

    def evaluate(self, moves):
        x = torch.from_numpy(np.concatenate(moves)).cuda().requires_grad_()
        pos = self.positions + x
        edited = self.stored[:, :3] + self.geometry(pos) - self.original
        attr = torch.cat((edited, self.stored[:, 3:4]), dim=1)
        # Same float feature cast as the original batch_delta_graphs path.
        ref = (attr.float().double() - self.norm['ref_edge_mean']) / self.norm['ref_edge_std']
        h = self.ae.encode_reference_graph(pos.float().double(), ref, self.index)
        z, _ = pilot.C.J.SPATIAL.B.encode(self.ae, self.node, h, self.edge, self.index,
                                          self.graph, len(self.counts))
        score = z @ self.direction
        grad, = torch.autograd.grad(score.sum(), x)
        s, g = score.detach().cpu().numpy(), grad.cpu().numpy()
        if not np.isfinite(g).all() or not np.isfinite(s).all():
            raise ValueError('Nonfinite score or gradient')
        return s, np.split(g, np.cumsum(self.counts[:-1]))


def encoder(pair, axis):
    model, _ = pair
    return (deepcopy(model['ae']).cuda(), {k: v.cuda() for k,v in model['normalizers'].items()},
            torch.tensor(axis, device='cuda', dtype=torch.float64))


def check(batch, pair, infos, axis):
    # Packed disjoint GPU autograd must reproduce the actual pilot path in both families.
    moves = [np.zeros_like(info['atoms']) for info in infos]
    for i, info in enumerate(infos):
        if i % 2:
            moves[i][~info['fixed'], 0] = .001 * info['mean_rest']
    scores, grads = batch.evaluate(moves)
    errors = []
    with patch.object(pilot.C, 'model_bundle', return_value=pair):
        for i, info in enumerate(infos):
            x = torch.from_numpy(moves[i]).requires_grad_()
            z = pilot.C.conditional_latent(info, x, 0)
            score = z.dot(torch.tensor(axis, dtype=torch.double))
            gradient, = torch.autograd.grad(score, x)
            np.testing.assert_allclose(scores[i], score.detach().numpy(), atol=1e-8, rtol=1e-6)
            np.testing.assert_allclose(grads[i], gradient.numpy(), atol=1e-8, rtol=1e-5)
            errors.append(float(np.abs(grads[i]-gradient.numpy()).max()))
    return errors
