"""Lock the LENS replication before fitting or evaluating any new model."""
from pathlib import Path
from itertools import combinations
import datetime
import hashlib
import json
import platform
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'notebooks/results'
OUT = RESULTS / 'lens_repeat_v1'
SEEDS = [123, 456, 1024]
FAMILIES = ('node_low','stiffness_low')
SPLIT_SEED = 20261229
BOOT_SEED = 20261230
ARCHIVE = RESULTS / 'lens_ae1_ensemble_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with path.open('x') as fp:
        json.dump(obj, fp, indent=2, allow_nan=False)
        fp.write('\n')


def main():
    OUT.mkdir(exist_ok=True)
    # Family-specific random permutations, never conditioned on a measured response.
    rng = random.Random(SPLIT_SEED)
    singles = {s:rng.sample(range(1,20), 5) for s in FAMILIES}
    splits = {'p0':{s:[0] for s in FAMILIES}}
    for i in range(5):
        splits[f'p{i+1}'] = {s:[singles[s][i]] for s in FAMILIES}
    tens = [f't{i}' for i in range(1,4)]
    for split in tens:
        splits[split] = {s:sorted(rng.sample(range(20),10)) for s in FAMILIES}
    manifest = RESULTS / 'mini_temperature200_frames500/data_manifest.json'
    data = read(manifest)['datasets']
    for s in FAMILIES:
        assert [r['source_index'] for r in data[s]['records']] == list(range(120))
        assert len({r['frame0_topology_sha256'] for r in data[s]['records']}) == 120
        assert all(all(0 <= i < 20 for i in item[s]) for item in splits.values())
    assert sha(ARCHIVE/'plan.json') == read(ARCHIVE/'lock.json')['sha256']
    deps = [Path(__file__),manifest,ARCHIVE/'plan.json',ARCHIVE/'completed.json',
            ARCHIVE/'networks.csv',RESULTS/'lens_fresh_holdout_v1/protocol.json',
            RESULTS/'lens_invariant_paper_v1/plan.json',RESULTS/'lens_sample_curve_v1/plan.json',
            RESULTS/'lens_sergey_ost_v1/tables/intervals_all_horizons.csv',
            RESULTS/'lens_gap_mechanics_v1/mechanics/summary.json']
    protocol = dict(
        study=OUT.name,
        host=platform.node(), python=sys.executable, environment=sys.version,
        time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        inputs={str(p.relative_to(ROOT)):sha(p) for p in deps},
        seeds=SEEDS, splits=splits, split_seed=SPLIT_SEED,
        sampling='p0 is the historical pair. Randomly draw five distinct IDs per family without replacement from 1..19, pair in draw order. Independently draw 3 size-10 subsets per family from 0..19, no replacement within a subset. Training sets may overlap. No selection on outcomes or redraws. Draws are not new test sets.',
        subset_overlap={s:{a+'_'+b:sorted(set(splits[a][s]) & set(splits[b][s])) for a,b in combinations(tens,2)} for s in FAMILIES},
        validation=list(range(20,40)), evaluation=list(range(40,120)),
        training='Same frozen paper recipe, fresh invariant 2D, 16 fixed context, train-only normalization. One low-T 500-frame path per ID. Three fixed initializations per draw. Both families shared. No p or strain supervision. AE validation displacement error across families, earliest improvement >1e-8, patience 12, cap 60. Freeze before propagator fitting. Record epoch 0 and every 2 validation rollout p R2, one-step and latent state losses. Propagator selection is response-informed on validation only. Equal family mean, require all 20/20 per family, earliest gain >1e-4, patience 20, cap 200. Evaluate frozen checkpoints once on reused analysis cohort. Separately report AE and rollouts by source, mean and sample SD over fits and draw means. Predictions are conditional on this cohort. No independent final test.',
        estimator='Physical coordinates. 10% fixed frame-0 side groups, endpoint changes of opposing mean spans from 0 to 199. p=-dw*db/max(dw^2,db^2), largest absolute change >1e-12. Require finite values and report valid/total. No post-hoc sign exclusions.',
        engineering=dict(seeds=SEEDS,reference=70,cycles=150,pairs=['p0','p1','p2','p3','p4','p5'],
            source_plan_sha256=sha(ARCHIVE/'plan.json'),originals={s:[x['index'] for x in read(ARCHIVE/'plan.json')['originals'] if x['source']==s] for s in FAMILIES},
            rule='One three-encoder optimization per original per arm per pair. Start from each of the same 71 untouched originals. Reuse p0 trained endpoints. Matched untrained weights at initialization, same training-pair normalization, same node 70 calibration reference (selected on measured p), separately encoded in each model. Relative squared distances averaged equally. Follow locked source geometry, no crossings, .035 mean spring lengths per step, .70 net cap, 8 halvings, 150 cycles. Fixed cell, connectivity, stiffnesses, reset rest lengths. Single start and last accepted geometry only. No simulator during search. Seal and hash every endpoint before independent LAMMPS, 1e-7 K, seed 904298+ID. Geometry valid all 51 frames. Primary p box OLS 10..50, boundary sensitivity. Include failures as nonwins. No outcome changes to objective, constraints, number of fits, comparisons, or datasets. ID200 both families first.'),
        primary='Per family for p1..5, average paired gain in physical p reduction (initialization p minus trained p), averaged over training draws within original then whole originals. Paired intervals conditional on the five draws. Report each pair and p0 separately, valid/total by arm, conversion counts from positive p, fraction consistently converted, reductions and sign reversals, accepted steps, displacement and gradient agreement. If any failure, include all denominators for success and use full valid paired cases for continuous effects with coverage. No seed selection.',
        uncertainty=dict(seed=BOOT_SEED, draws=10000,
           method='Percentile 95% paired bootstrap of entire held-out originals within family, retaining their fit and arm identities. Report SD across split means separately from within-split initialization SD. Use paired original packing for two stiffness laws and keep repeats nested. No treating seeds or thermal repeats as independent networks.'),
        independent='Original p0 cohort only, all 71 originals plus 71 frozen designs. Stress-free fixed-shear, free transverse response from relaxed C12/C22 and independent equilibrium solve. Compare signs and closest-to-zero endpoint to measured p, no exclusions, no redesign.',
        retained='Reuse the five mixed LENS/GNN seeds, all original mixed repeats, and all 20 geometry-control packings under two stiffness laws. Audit identity and uncertainty without refitting them.')
    write(OUT/'protocol.json',protocol)
    write(OUT/'lock.json',dict(sha256=sha(OUT/'protocol.json')))
    print(sha(OUT/'protocol.json'),json.dumps(splits),protocol['subset_overlap'])


if __name__=='__main__':
    main()
