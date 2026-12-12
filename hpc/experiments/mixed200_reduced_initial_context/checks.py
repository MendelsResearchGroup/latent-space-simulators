"""Read-only synthetic context-shape and control-feature compatibility check."""
from __future__ import annotations

import torch

import run as R


def main():
    time = torch.arange(500, dtype=torch.float32)
    train = [
        {'z': torch.stack((torch.sin(time / 25 + i), torch.cos(time / 34 + i)), dim=-1),
         'context': torch.linspace(-1, 1, 16) + i}
        for i in range(2)
    ]
    base = R.P.statistics(train)
    z0 = torch.stack([item['z'][0] for item in train])
    mean, std = z0.mean(0), z0.std(0).clamp_min(1e-6)
    model = R.DeltaLatentDynamicsMLP(2, 64, context_dim=18,
                                     graph_context_dim=18, context_pool_mode='mean')
    for arm in ('initial_z0', 'zero_pad'):
        context = R.append_context(train[0]['context'], train[0]['z'][0], arm)
        stats = dict(base)
        stats['context_mean'] = torch.cat((base['context_mean'],
            mean if arm == 'initial_z0' else torch.zeros(2)))
        stats['context_std'] = torch.cat((base['context_std'],
            std if arm == 'initial_z0' else torch.ones(2)))
        assert context.shape == stats['context_mean'].shape == stats['context_std'].shape == (18,)
        assert torch.equal(stats['context_mean'][:16], base['context_mean'])
        assert torch.equal(stats['context_std'][:16], base['context_std'])
        if arm == 'zero_pad':
            assert torch.count_nonzero(context[-2:]) == 0
        else:
            assert torch.equal(context[-2:], train[0]['z'][0])
        with torch.no_grad():
            following = R.P.step(model, 1, stats, train[0]['z'][0][None],
                                 train[0]['z'][1][None], context[None])
        assert following.shape == (1, 2) and bool(torch.isfinite(following).all())
    print('context18 synthetic feature and P.step shape checks passed')


if __name__ == '__main__':
    main()
