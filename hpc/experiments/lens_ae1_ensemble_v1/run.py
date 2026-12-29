"""One three-encoder position design per original, followed by sealed physical replay."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import os
import platform
import shutil
import sys
import time
import traceback

import numpy as np
import torch

from hpc.experiments.lens_size_v1 import design as D
from lss.engineering import ensemble

F, P, I, save, read = D.F, D.P, D.I, D.save, D.read
E = F.E
NAME = 'lens_ae1_ensemble_v1'
OUT = D.ROOT / NAME
BASELINE = D.ROOT / 'lens_ae1_ae40_audit_v1/networks.csv'
SEEDS = (123, 456, 1024)
WORKERS = 10
RULE = """Same previously evaluated training-held-out 31 node and 40 stiffness originals
as lens_one_only_v1. Frozen invariant 2D seeds 123,456,1024, trained on ID 0 in each
family, validation 20-39. Reference is the same known low-p calibration original node 70
at frame zero, encoded separately. For each original minimize the equal mean over fits
of squared CV distance divided by that fit's squared distance at the untouched original.
Denominators stay fixed. No p in scoring, no decoder, propagator or simulator feedback.
Original cell, connectivity and k. All positions free, rest lengths reset. Same periodic
swept geometry and node 211 image certificate, .035 mean-rest steps and .70 net cap,
eight halvings, 150 cycles maximum, terminal accepted state only. Single start. Measure
all initial directions first. Priority physical pair ID 200 by family, then remaining
originals independent of outcomes. Seal every final network before its only verification.
Same LAMMPS 1e-7 K, thermal seed 904298+ID, geometry all 51 frames, box p OLS with
intercept 10-50 primary, boundary sensitivity. Include all failures as nonwins.
Primary by family: mean reduction in p vs original, paired gain = average of three
single-design p values minus ensemble p within original, percentile 95% intervals
10000 resamples of original networks, seed 20261228. Report versus each fit, wins
vs average/all three, conversions of positive originals, high subset secondary.
Compare negative original position gradients in physical node order via flattened
pair cosines and overlap of top ceil(N/10) nodes by magnitude relative to random sets.
Record whether the initial jointly proposed feasible direction is descent for every
member and each final distance fraction. Secondary: compare archived single-design
terminal moves, new re-entrant sites (widest incident angle >180 degrees), and initial
agreement vs physical effect across originals. No tuning or selection from outcomes."""


def plan():
    parent = D.OUT / 'plan.json'
    assert P.sha(parent) == read(D.OUT / 'lock.json')['sha256']
    assert P.sha(parent) == '31856fa5119f805254c9e2b429a3cd81312064c778fcc7c15d134f0f1a8fa115'
    originals = sorted(F.inputs.cohort(), key=lambda j: (j['index'], j['source']))
    assert len({j['topology'] for j in originals}) == len(originals) == 71
    assert [j['index'] for j in originals[:2]] == [200, 200]
    assert P.sha(BASELINE) == 'd41fe8a27f6fb051a04599274644feda558fe01d8e22418c63863d6128acff10'
    paths = {parent, BASELINE, P.LMP, Path(__file__), Path(ensemble.__file__), Path(__file__).with_name('compare.py'),
             D.STUDY / 'one/completed.json', D.STUDY / 'one/results.json',
             F.inputs.ROOT / 'protocol.json', F.inputs.ROOT / 'cohort.json'}
    for name, digest in read(parent)['hashes'].items():
        path = Path(name)
        if path.suffix == '.py' or path == P.LMP:
            assert P.sha(path) == digest, name
            paths.add(path)
    for name, module in list(sys.modules.items()):
        if name.startswith(('high_t_opt.', 'lss.engineering.', 'lss.dynamics.', 'hpc.experiments.lens_')):
            file = getattr(module, '__file__', '')
            if file and file.endswith('.py'):
                paths.add(Path(file).resolve())
    members = []
    for seed in SEEDS:
        folder = D.OUT / f'n1_s{seed}'
        source = (folder / f's{seed}').resolve()
        path = folder / 'plan.json'
        prior = read(path)
        assert P.sha(path) == read(folder / 'lock.json')['sha256']
        assert prior['n'] == 1 and prior['parent'] == P.sha(parent) and prior['seed'] == seed
        assert prior['recipe'] == P.sha(source / 'recipe.json')
        recipe = read(source / 'recipe.json')
        assert recipe['params'] == I.PARAMS and recipe['seed'] == seed
        for key, ids in [('train', [0]), ('validation', range(20, 40))]:
            assert sorted(recipe[key]) == sorted([s, i] for s in F.inputs.SOURCES for i in ids)
        jobs = prior['jobs']
        target = jobs[0]['target']
        assert [j['original'] for j in jobs] == originals
        assert all(j['seed'] == seed and j['arm'] == F.PRIMARY and j['target'] == target for j in jobs)
        assert target['source'] == 'node_low' and target['index'] == 70
        assert target['ae'] == P.sha(source / 'ae.pt') == read(source / 'frozen.json')['ae']
        assert P.sha(source / 'paths.pt') == prior['reference_sha']
        cache = torch.load(source / 'paths.pt', map_location='cpu', weights_only=False)
        ids = [(str(s), int(i)) for s, i in cache['identity']]
        assert cache['z'][ids.index(('node_low', 70)), 0].tolist() == target['z']
        members.append(dict(seed=seed, target=target, folder=str(source), plan=P.sha(path)))
        paths.add(path)
        paths.update(source / name for name in ('ae.pt', 'selected.json', 'recipe.json', 'frozen.json', 'paths.pt'))
    OUT.mkdir(exist_ok=False)
    (OUT / 'members').mkdir()
    for member in members:
        (OUT / 'members' / f"s{member['seed']}").symlink_to(member['folder'], target_is_directory=True)
    hashes = {}
    for p in sorted(paths):
        p = p.resolve()
        hashes[str(p)] = P.sha(p)
        if p.suffix == '.py':
            copy = OUT / 'snapshot' / p.relative_to(P.ROOT.parent)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, copy)
            assert P.sha(copy) == hashes[str(p)]
    save(OUT / 'plan.json', dict(rule=RULE, originals=originals, members=members, hashes=hashes,
         host=platform.node(), python=sys.executable, version=sys.version, torch=torch.__version__,
         numpy=np.__version__, workers=WORKERS, job=NAME, pid=os.getpid(), time=time.time()))
    digest = P.sha(OUT / 'plan.json')
    save(OUT / 'lock.json', dict(sha256=digest, time=time.time()))
    print(time.ctime(), 'Locked', digest, flush=True)
    return digest


def model_inputs(original, members):
    info = F.inputs.prepare(original)
    graph = E.O.graph(info)
    ref, lower, box, k = (torch.from_numpy(info[key]) for key in ('atoms', 'lower', 'box', 'k'))
    models = [I.load_opt(m['seed']) for m in members]
    target = ref.new_tensor([m['target']['z'] for m in members])
    zero = torch.zeros_like(ref)
    one = torch.ones_like(k)

    def encode(move, ratios):
        wrapped, _ = E.wrap_move(ref, move, lower, box)
        return torch.stack([m.latent(graph, wrapped, ratios.log()) for m in models])

    with torch.no_grad():
        start = encode(zero, one)
    objective = ensemble.RelativeDistances(start, target)
    guard = D.certificate.precise if D.certificate.select(original) else D.GUARD
    return info, graph, models, encode, start, objective, guard(info, graph).check


def initial(original, members, digest):
    case = f"{original['source']}_{original['index']:05d}"
    folder = OUT / case
    folder.mkdir()
    row = {k: original[k] for k in ('source', 'index', 'high', 'network_sha256',
                                    'box_original', 'boundary_original')}
    row.update(case=case, valid=False, stage='directions')
    try:
        assert P.sha(OUT / 'plan.json') == digest
        info, _, _, encode, start, objective, check = model_inputs(original, members)
        move = torch.zeros_like(torch.from_numpy(info['atoms']), requires_grad=True)
        ratios = torch.ones_like(torch.from_numpy(info['k']))
        losses = objective(encode(move, ratios))
        directions = torch.stack([-torch.autograd.grad(loss, move, retain_graph=True)[0]
                                  for loss in losses])
        joint = -torch.autograd.grad(losses.mean(), move)[0]
        torch.testing.assert_close(directions.mean(0), joint, atol=1e-11, rtol=1e-10)
        zero = move.detach()
        proposal = E.O.optimizer._position_target(zero, -joint, torch.zeros(len(move), dtype=torch.bool),
                                                info['mean_rest'], .70)
        feasible, _ = E.O.optimizer._guard_positions(zero, proposal, check)
        decreases = (directions * feasible).sum(dim=(1, 2))
        metrics = ensemble.movement_agreement(directions)
        metrics.update(all_descent=bool((decreases > 0).all()), predicted_drops=decreases.tolist())
        np.savez(folder / 'directions.npz', seeds=SEEDS, descent=directions.numpy(),
                 joint=joint.numpy(), first_proposal=feasible.numpy())
        row.update(z_initial=start.tolist(), initial_distances=objective.initial.sqrt().tolist(),
                   agreement=metrics, directions=P.sha(folder / 'directions.npz'), stage='ready')
    except E.B.ERRORS as exc:
        row.update(error=repr(exc), traceback=traceback.format_exc())
    save(folder / 'initial.json', row)
    return row


def design(original, members, digest, row):
    folder = OUT / row['case']
    if row['stage'] != 'ready':
        save(folder / 'result.json', row)
        return row
    try:
        assert P.sha(OUT / 'plan.json') == digest
        assert read(folder / 'initial.json') == row and P.sha(folder / 'directions.npz') == row['directions']
        row['stage'] = 'optimize'
        info, graph, models, encode, start, objective, check = model_inputs(original, members)
        assert row['z_initial'] == start.tolist()
        ref, lower, box, k = (torch.from_numpy(info[key]) for key in ('atoms', 'lower', 'box', 'k'))
        zero = torch.zeros_like(ref)
        fixed = torch.zeros(len(ref), dtype=torch.bool)
        one = torch.ones_like(k)
        calls = 0
        started = time.time()

        def score(move, ratios):
            nonlocal calls
            if torch.is_grad_enabled() and move.requires_grad:
                calls += 1
                if calls == 1 or calls % 25 == 0:
                    save(folder / 'activity.json', dict(cycle=calls, seconds=time.time() - started))
            return objective(encode(move, ratios)).mean()

        search = E.O.optimizer.search(score, zero, fixed, info['mean_rest'], check, k, one, one,
                                      displacement_cap=.70, max_cycles=150, exclude_fixed_stiffness=True)
        move, ratios = search.pop('move'), search.pop('ratios')
        assert check(move, zero) and torch.equal(ratios, one)
        assert calls == search['attempts'] <= 150 and search['initial_score'] == 1.
        with torch.no_grad():
            wrapped, images = E.wrap_move(ref, move, lower, box)
            torch.testing.assert_close(wrapped + images * box, move, atol=1e-12, rtol=0)
            max_move = float(move.norm(dim=1).max()) / info['mean_rest']
            assert max_move <= .70 + 1.e-10
            z = encode(move, ratios)
            unwrapped = torch.stack([m.latent(graph, move, ratios.log()) for m in models])
            torch.testing.assert_close(z, unwrapped, atol=1e-10, rtol=1e-10)
            values = objective(z)
            assert abs(float(values.mean()) - search['final_score']) < 1.e-10
        save(folder / 'trace.json', search.pop('history'))
        save(folder / 'optimization.json', dict(search, trace=P.sha(folder / 'trace.json')))
        row.update(z=z.tolist(), fractions=values.sqrt().tolist(), score=search['final_score'],
                   cycles=calls, stop=search['stop_reason'], max_move_fraction=max_move,
                   wrapped_nodes=int(images.any(1).sum()), changed_springs=0, stage='export')
        receipt = E.export(info, folder / 'edited', wrapped.numpy(), ratios.numpy(), move.numpy(), F.PRIMARY)
        save(folder / 'freeze.json', dict(plan=digest, case=row['case'], verification=receipt,
             continuous_move=move.tolist(), images=images.tolist(), ratios=ratios.tolist(),
             initial=P.sha(folder / 'initial.json'), optimization=P.sha(folder / 'optimization.json'),
             metrics=row))
        seal = P.sha(folder / 'freeze.json')
        save(folder / 'seal.json', dict(sha256=seal, time=time.time()))
        row.update(seal=seal, stage='verify')
        F.verify(row, folder)
    except E.B.ERRORS as exc:
        row.update(error=repr(exc), traceback=traceback.format_exc())
    save(folder / 'result.json', row)
    return row


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(12)
    digest = plan()
    locked = read(OUT / 'plan.json')
    assert digest == read(OUT / 'lock.json')['sha256'] == P.sha(OUT / 'plan.json')
    for name, expected in locked['hashes'].items():
        assert P.sha(Path(name)) == expected, name
    I.ROOT = OUT / 'members'
    F.OUT = OUT
    originals, members = locked['originals'], locked['members']
    rows = []
    with ProcessPoolExecutor(WORKERS, mp_context=get_context('fork')) as pool:
        tasks = [pool.submit(initial, j, members, digest) for j in originals]
        directions = [task.result() for task in tasks]
        save(OUT / 'directions.json', directions)
        for source in F.inputs.SOURCES:
            good = [r['agreement'] for r in directions if r['source'] == source and 'agreement' in r]
            print(time.ctime(), 'Gradients', source, len(good),
                  {key: np.mean([m[key] for m in good]) for key in ('cosine','top_overlap','all_descent')},
                  flush=True)
        jobs = list(zip(originals, directions))
        for stage in [jobs[:2], jobs[2:]]:
            tasks = [pool.submit(design, j, members, digest, r) for j, r in stage]
            for task in as_completed(tasks):
                row = task.result()
                rows.append(row)
                save(OUT / 'results.json', rows)
                print(time.ctime(), len(rows), row['case'], row['stage'], row.get('cycles'),
                      row.get('box_edited'), row.get('error'), flush=True)
    assert len(rows) == len({r['case'] for r in rows}) == 71
    assert P.sha(BASELINE) == locked['hashes'][str(BASELINE)]
    from .compare import collect
    collect(rows, OUT, BASELINE)
    save(OUT / 'completed.json', dict(total=len(rows), valid=sum(r['valid'] for r in rows),
         time=time.time(), plan=digest, files={f: P.sha(OUT / f) for f in (
             'directions.json', 'results.json', 'networks.csv', 'summary.json')}))


if __name__ == '__main__':
    main()
