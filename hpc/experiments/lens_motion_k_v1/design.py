"""Use observed original motion and frozen AE derivatives only."""
from pathlib import Path

import numpy as np
import torch

from hpc.experiments.lens_local_cv_v1 import gradients as G
from hpc.experiments.lens_spring_v1.pipeline import C, physical, read, spring_steps

CODE = Path(__file__).resolve().parent
P = read(CODE / 'protocol.json')
SOURCES = ('node_low', 'stiffness_low')
FRAMES = (1, 20, 50)


def encoder(info):
    # The normalized-delta packer needs only the reference and query graphs.
    sim = info['sim']
    pairs = {t: dict(info, sim=[sim[0], sim[t]]) for t in FRAMES}
    dx = torch.zeros(info['atoms'].shape, dtype=torch.float64)
    cached = sim[0].reference_context_edge_attr[:, 3].double()
    for t in (0, *FRAMES):
        torch.testing.assert_close(sim[t].edge_attr[:, 3].double(), cached, rtol=0, atol=5.1e-7)

    def z(k, t):
        if t == 0:
            return C.conditional_latent(info, dx, 0, k - cached)
        return C.conditional_latent(pairs[t], dx, 1, k - cached)
    return z, cached


@torch.no_grad()
def calibration(source):
    prefix = ('mini_node', 'mini_stiff')[SOURCES.index(source)]
    sims = {int(s[0].source_sim_id): s for s in C.J.load_split('forty', 'calibration')
            if s[0].source_dataset.startswith(prefix)}
    if sorted(sims) != list(range(60, 80)):
        raise ValueError(source)
    paths = {i: G.path_progress(sim) for i, sim in sims.items()}
    order = sorted(sims, key=lambda i: (paths[i][0], i))
    selected = order[:5] + order[-5:]
    points = []
    for i in selected:
        z, k = encoder(G.info_for(source, i, sims))
        points.append(torch.stack([z(k, t) for t in FRAMES]).numpy())
    points = np.stack(points)
    delta = points[5:].mean(0) - points[:5].mean(0)
    norm = np.linalg.norm(delta, axis=1)
    if not np.isfinite(norm).all() or min(norm) <= 0:
        raise ValueError('Undefined calibration axis')
    axes = delta / norm[:, None]
    progress = np.stack([paths[i][1] for i in order])[:, list(FRAMES)]
    return dict(low=selected[:5], high=selected[5:], ranked_ids=order,
                ranked_p=[paths[i][0] for i in order], compression=progress.tolist(),
                frames=list(FRAMES), points=points.tolist(), norms=norm.tolist(),
                angle_1_50=float(np.degrees(np.arccos(np.clip(axes[0] @ axes[-1], -1, 1)))),
                axes={str(t): d.tolist() for t, d in zip(FRAMES, axes)})


def export(out, info, name, arm, k, steps):
    label = f'{name}_{arm}'
    folder = out / 'physics' / label
    lines = spring_steps.spring_lines(info, k)
    coeff, bonds = C.parse_lammps_data(lines)
    if bonds != info['bonds'] or any(coeff[b][2] != v[2] for b, v in info['coeff'].items()):
        raise ValueError(label)
    np.testing.assert_array_equal(k, [coeff[bonds[p]][1] for p in info['pairs']])
    script = info['script'].read_text()
    if script.count('run 299800') != 1:
        raise ValueError(label)
    folder.mkdir(parents=True, exist_ok=False)
    network, run = folder / 'network.lmp', folder / 'in.compression'
    network.write_text(''.join(lines))
    run.write_text(script.replace('run 299800', 'run 10000'))
    return dict(name=name, label=label, arm=arm, steps=steps, completed_steps=steps,
                status='frozen', graph=C.sha(network), script=C.sha(run),
                eligible=len(k), k=k.tolist(), zero_count=int((k == 0).sum()))


def design(out, seed, name, net, cal):
    source, index = net['source'], net['index']
    info = physical.read_network(source, index)
    if (physical.verification_info(info) != net['verification']
            or info['source_network_sha256'] != net['original']):
        raise ValueError(name)
    np.testing.assert_array_equal(info['k'], net['k'])
    z, cached = encoder(info)
    d = {int(t): torch.tensor(a, dtype=torch.float64) for t, a in cal[source]['axes'].items()}
    if seed == 123:
        # Parity of the two-graph route and direct K derivative against the full-prefix archive.
        path = G.OUT / f'{name}.npz'
        C.J.checked(path, net['gradient'])
        test = cached.clone().requires_grad_()
        with np.load(path) as archive:
            np.testing.assert_array_equal(info['pairs'], archive['pairs'])
            for t in FRAMES:
                j = G.FRAMES.index(t)
                dz = z(test, t) - z(test, 0)
                g, = torch.autograd.grad(d[t].dot(dz), test)
                np.testing.assert_allclose(dz.detach(), archive['z'][j]-archive['z0'], atol=1e-8)
                np.testing.assert_allclose(g * cached, d[t].numpy() @ (archive['Jk'][j]-archive['Jk0']), atol=1e-8)

    original = torch.tensor(info['k'], dtype=torch.float64, requires_grad=True)
    mean = float(original.detach().mean())
    states = {t: z(original, t) for t in (0, *FRAMES)}
    scores = {key: d[a].dot(states[t] - states[0])
              for key, (a, t) in P['motion_axes_and_frames'].items()}
    scores.update(static50=d[50].dot(states[0]), state50=d[50].dot(states[50]))
    descent = {arm: -torch.autograd.grad(s, original, retain_graph=True)[0]
               for arm, s in scores.items()}
    descent['reverse50'] = -descent['motion50']
    rng = np.random.default_rng([P['permutation_seed'], seed, SOURCES.index(source), index])
    descent['random50'] = descent['motion50'][rng.permutation(len(original))]
    rows = []
    for arm, g in descent.items():
        proposal = spring_steps.projected_step(original.detach(), g, P['small'] * mean)
        rows.append(export(out, info, name, arm, proposal.numpy(), 1))
    k, g = original.detach(), descent['motion50']
    trace = [float(scores['motion50'].detach())]
    for step in range(1, max(P['endpoints']) + 1):
        k = spring_steps.projected_step(k.detach(), g, P['large'] * mean).requires_grad_()
        score = d[50].dot(z(k, 50) - z(k, 0))
        trace.append(float(score.detach()))
        if step in P['endpoints']:
            row = export(out, info, name, f'iter{step}', k.detach().numpy(), step)
            rows.append(dict(row, motion_scores=trace.copy()))
        if step < max(P['endpoints']):
            g = -torch.autograd.grad(score, k)[0]
    return rows
