# Network engineering log

## Engineering goal clarified — 2026-09-08

User requires gradients through the frozen ML model to guide edits to an original network, preferably using the AE alone, with a learned propagator if needed. LAMMPS must only verify final frozen designs and must not influence optimization. Recorded in AGENTS.md, CONTRIBUTING.md, README.md and `docs/research/engineering_goal.md`. Historical simulator-guided negative-Reid53 results remain valid physical demonstrations but do not meet this goal.

Read-only code/recipe audit confirms the earlier `engineering_endpoint_v1` baseline used 150 ML-only Adam updates with downstream initial-latent ridge readout, learning rate0.02, ±0.25 log-stiffness bound, frozen AE seed786. Frozen manifest943fd615237c67cad58e95073b867c4abeb1fb3d7d89adbe69d5351fa7b85f. The existing final physical checks improved3/3 Reid and1/3 low-T graphs; all6/6 were valid and0/6 attained negative p-ratio. Exact source/index changes and controls are in the original entry below. These are reused historical results, not a new experiment or a blind new test of already inspected networks. No new jobs or duplicate evaluations launched for this protocol clarification.

## Endpoint engineering validation — 2026-09-07

Completed exploratory validation only; final test untouched. Frozen 2D AE job
`4670957.zeus-master` and helper endpoint reproduction `4670994.zeus-master`
succeeded before source jobs `4670995.zeus-master` (Reid) and
`4670996.zeus-master` (dePablo low-T). Each source completed 3/3 selected
validation-design candidates, seed 786. The frozen code manifest is
`notebooks/results/network_design/code_endpoint_v1/hashes.json` with manifest
SHA-256 `943fd615237c67cad58e95073b867c4abeb1fb3d7d89adbe69d5351fa7b85f`.

Protocol: 150 bounded log-stiffness steps (±0.25) using a standardized initial
2D latent affine ridge readout (ridge 0.01); original, designed, opposite,
five matched-random, and uniform-scale variants. Physics reports the first-to-
last unwrapped boundary-node ratio under 2D quasistatic compression to matched
final x scale, y stress zero, fixed shear, with initial/final output only.

| Source | Candidate | Designed minus original | Random controls beaten | Uniform-scale change |
|---|---:|---:|---:|---:|
| Reid | 2 | -0.001548 | 2/5 | +1.66e-08 |
| Reid | 53 | -0.002052 | 3/5 | +1.26e-08 |
| Reid | 59 | -0.003162 | 5/5 | -3.58e-09 |
| dePablo low-T | 70 | -0.002369 | 3/5 | -1.14e-06 |
| dePablo low-T | 78 | +0.000339 | 2/5 | -2.30e-07 |
| dePablo low-T | 96 | +0.009402 | 0/5 | -3.56e-09 |

Reid has 3/3 negative physical changes. dePablo low-T has one negative and two
positive changes. The observed random-control comparisons and one-seed,
validation-subdivision results do not establish reliable engineering.

Machine-readable sources: `notebooks/results/network_design/engineering_endpoint_v1/engineering_summary.json`,
`submission_recipe.json`, `reid/reid_engineering_comparison.csv`, and
`depablo_low_temp/depablo_low_temp_engineering_comparison.csv`. The collector
was `4670998.zeus-master` after-any dependency on both source jobs.

### Source-calibrated engineering launched — 2026-09-07

User clarified that dataset-specific ascending/descending latent order must be
established before editing. On the existing10 calibration graphs/source,
Pearson(initial z0, final p): Reid -0.97599; dePablo low-T +0.98243;
z1: Reid -0.97195; low-T -0.99521. Notebook06 explicitly computes signed
within-dataset correlations before its absolute-correlation summary; its
cross-network ordering motivates this intervention experiment but does not
by itself establish local edit response.

Previous signed-control audit: `engineering_endpoint_v1/terra_direction_audit.json`.
Only low-T96 improved with the previous opposite edit; low-T78 worsened in both
directions. New local-gradient pilot4671363 uses the same frozenAE and source
ridge readout, removes uniform log-stiffness scaling from directions, and tests
±0.01/0.05/0.15/0.25 before four rounds of physics-accepted updates versus equal-
budget random directions. Its autograd vs finite-difference relative error is
0.000170. Early low-T96 endpoint p falls0.189101→0.185308 at +0.25 local step;
this is a probe result, not yet final optimized/control-confirmed performance.
Pilot recipes/evaluations: `network_design/direction_v1/`.

The main follow-up uses four separate calibration graphs/source, chosen at
ranks0/3/6/9 of the10 calibration responses. Compare z0,z1,PC1 and ridge2D,
with ±0.025/0.1 local normalized gradients. Choose one source-level policy/sign
by improvement count then median small-edit change, using calibration only.
A policy is marked reliable only with at least3/4 small-edit improvements.
Apply to the existing disjoint Reid2/53/59 and low-T70/78/96 design networks.
Four arms: calibrated fixed sign, calibrated bidirectional, original ridge
fixed sign, random bidirectional. Each starts unchanged, gets4 proposals×4
rounds, max|log(k/k0)|0.25, accepts only physical decreases>1e-5. Finer60-step
endpoint confirmations compare original and all final candidates (normal30).
556 planned physical evaluations; fixed geometry/topology and zero springs.
One random seed per candidate (786+index); no multi-seed robustness claimed.
AE unchanged, response used only downstream, no final test. ExistingAE was
trained with the101-frame prefix; this held-frozen intervention comparison
does not claim to validate full-trajectory AE reconstruction.

Exact recipes, hashes, split IDs, jobs/dependencies, individual successes and
failures: `network_design/calibrated_direction_v1/{plan.json,jobs.jsonl,code/hashes.json}`.
Shared mendels_q8CPU16GB per job, collector1CPU2GB. Dependent automatic collection
saves source-wise valid/total counts and paired control differences. Inspection:
`notebooks/network_design/02_source_calibrated_engineering.ipynb`.

### Local-gradient pilot completed — 2026-09-07

Validation-design low-T96 pilot `4671363.zeus-master` completed 44/44 physical
evaluations (seed786; final test untouched). The frozen AE/readout local-gradient
check agreed with finite difference (relative error0.000170). Both arms had four
rounds of four physical proposals (16 per arm) and accepted four rounds. Under the
finer 60-step confirmation, AE-gradient changed endpoint p
0.189101→0.183233 (-0.005868); equal-budget bidirectional random changed it
0.189101→0.187210 (-0.001891). The AE arm's reduction exceeded random by0.003977
(3.10× its absolute reduction). This is one candidate and one seed, so it does
not establish reliable engineering. Physics was 2D quasistatic matched endpoint
compression, y stress zero/fixed shear, using the unwrapped first-to-last
boundary-node ratio; response remained downstream only.

Inputs and exact 30-step/60-step values: `network_design/direction_v1/terra_summary.json`,
`depablo_low_temp_96_s786/{completed.json,summary.csv,optimization.csv,gradient_check.json}`.
For context, `old_vs_local_direction.json` finds centered old versus local
gradient cosine -0.1079 and fractions at the edit bound 60.87% versus0.23%; the
directions are not a pure reversal comparison.

### Additional stochastic controls submitted — 2026-09-07

Twelve random-only repeats4671470–81 add seeds123+index and456+index to the
main786+index control for each of the six design networks. Each gets the same
four rounds, four proposals/round, ±0.25 log-stiffness bound and physical
acceptance rule as the main random arm;19 first/last physics evaluations
include original and final60-step confirmation. No deterministic AE arm is
repeated. Shared mendels_q8CPU8GB, justified by the same prepared workload
whose preparation peaked below3GB. Main architecture/training allocations
remain8CPU16GB. Collector4671482 depends on all12 repeats and six main
optimization jobs, saving source-wise valid/total counts and per-network
comparisons against all three random seeds. Artifacts and exact jobs:
`network_design/random_direction_replicates_v1/`. No AE-seed robustness or
untouched test-set conclusion is implied by repeating random controls.

### Joint latent direction audit and inverse-Jacobian test — 2026-09-07

Terra's frozen local sensitivity audit covers4 calibration+3 design graphs per
source. Across calibration graphs z0/z1 correlate+0.996 for Reid and-0.990 for
low-T. Centered stiffness-Jacobian rows correlate positively in both sources.
The old ridge-gradient latent movement follows Reid's PC1 ordering (cos0.979–1),
but is almost perpendicular/opposite for low-T (cos-0.147–0.021). This does not
show impossibility of moving along that ordering: both latent Jacobians are
full rank with modest condition numbers (Reid3.20–6.29, low-T2.32–4.04).
Audit data/code/hashes: `network_design/calibrated_direction_v1/latent_direction_audit.{json,md,py}`.

New targeted test: choose the signed PC1 direction from the calibration graphs,
then solve the centered damped inverse Jacobian for a minimum-norm spring edit
that moves BOTH standardized latent coordinates along that direction. Normalize
maximum log-step, four rounds/four positive proposals each, same0.25 total bound,
physical acceptance>1e-5, and60-step confirmation. Save linearized and actual
latent alignment for every proposal, plus graphs and physical results. Six
original design networks,114 endpoint simulations, same frozen AE; labels only
in downstream calibration/edit acceptance. Compare against calibrated scalar
z1 and the existing3 random seeds; no deterministic baseline duplication.
Exact recipe/jobs/code hashes: `network_design/tangent_direction_v1/`.
Shared mendels_q8CPU8GB; automatic source-wise collector1CPU2GB depends on all
six jobs plus completed prior random/control aggregation. Validation only.

### Source-calibrated engineering collection

Completed 6/6 design networks; failed 0, missing 0. Source-wise metrics and paired random comparisons: `network_design/calibrated_direction_v1/source_results.csv`, `network_results.csv`, `paired_vs_random.csv`. Four independent calibration graphs/source select a common coordinate and sign; all design labels are disjoint from calibration. Physics-accepted optimization and 60-increment confirmation remain exploratory validation, not final test.

### Engineering random-control replication collected

Additional random-seed jobs completed 12/12. Combined with the original random arm, each design network has up to3 equal-budget random optimizers. Source-wise valid/total counts and paired comparisons: `network_design/random_direction_replicates_v1/source_comparisons.csv`, `paired_comparisons.csv`. Validation only; three random seeds do not establish AE seed robustness.

### Joint-latent-direction engineering collected

Completed 6/6 inverse-Jacobian PC1 design jobs. Source-wise counts and comparisons: `network_design/tangent_direction_v1/source_results.csv`, `network_results.csv`, `paired_comparison.csv`. Same frozen AE, source-calibration PC1 orientation, four rounds/four proposals, first-last physical acceptance and60-increment confirmation. Validation only.

### Best physically verified designs exported

Six original/engineered graph pairs and LAMMPS network inputs: `network_design/best_verified_designs_v1/`. Geometry/topology unchanged, zero springs preserved, |log(k/k0)|<=0.25 checked. Each winner selected among seven confirmed method/seed candidates; this is engineering selection, not an unbiased method comparison. Exact recipe/hash/protocol per-network provenance.json; source/network results summary.csv.

### Engineering conclusion after source calibration and controls — 2026-09-07

All experiment chains and collectors completed:8 calibration jobs136/136 physical
checks; six main jobs420/420 checks;12 extra random jobs228/228; six inverse-
Jacobian jobs114/114; earlier pilot44/44. Total942 completed endpoint simulations.
Rechecked counts from per-run artifacts below. Frozen AE has not changed.

The simple source-calibrated z1 fixed-sign optimizer improved6/6 design networks.
The bidirectional version found identical final graphs/responses for these six;
no per-network sign reversal was needed here. All reductions below use60-step
confirmation and fresh unchanged baselines, after four accepted local updates:

| Source | Index | Original | Calibrated z1 | Change | Reduction |
|---|---:|---:|---:|---:|---:|
| depablo_low_temp | 70 | 0.331294 | 0.328653 | -0.002640 | 0.80% |
| depablo_low_temp | 78 | 0.356878 | 0.355500 | -0.001377 | 0.39% |
| depablo_low_temp | 96 | 0.189101 | 0.183553 | -0.005548 | 2.93% |
| reid | 2 | 0.224348 | 0.204250 | -0.020098 | 8.96% |
| reid | 53 | 0.090498 | 0.051186 | -0.039312 | 43.44% |
| reid | 59 | 0.163656 | 0.132941 | -0.030716 | 18.77% |

Against three equal-budget random seeds/network, calibrated z1 beats the random
mean on3/3 Reid and2/3 low-T; it beats all three controls on all Reid graphs and
low-T96. Low-T70 beats2/3 controls; low-T78 loses to3/3 controls. Thus physical
engineering succeeds on these six, with stronger evidence of useful AE guidance
for Reid than uniformly across low-T. This is one frozenAE seed and six selected
validation-design graphs, not final-test generalization evidence.

Inverse-Jacobian PC1 follows the joint latent ordering accurately, yet improves
only1/3 low-T (70);78/96 accept no changes. It improves3/3 Reid, with slightly
better source mean(-0.031371 vs calibrated-0.030042), but does not justify replacing
the simpler scalar method across both sources. Exact paired counts and failures
are retained, including these negative results. The source-order correlation
is useful but does not by itself specify every physically beneficial stiffness
intervention. Original validation graphs already have heterogeneous stiffnesses,
so that property alone cannot explain the direction mismatch; scope is14 prepared
validation refs, not the full training distribution.

Deliverable: `network_design/best_verified_designs_v1/` contains six best confirmed
original/engineered graph pairs and LAMMPS network inputs, plus per-network recipe,
hashes and method provenance. Export4671574 completed with six successful graph
checks (geometry/topology unchanged, positive/zero stiffness constraints retained).
Those winners include random controls and should not be used as an AE-only
performance table. Main calibrated results and random comparisons remain separate.
Notebook `notebooks/network_design/02_source_calibrated_engineering.ipynb` runs
with the collected results, plots inline and exports no figures.

### Targeted continuation to negative p-ratio — 2026-09-07

User requested engineering one network until negative p-ratio. Choose Reid53,
closest verified result: original0.09049822, best tangent design0.04956001.
Continue the exact saved log-stiffness edit with the same frozenAE. At each
round compare inverse-Jacobian PC1 and calibrated z1 directions at steps0.05/
0.1/0.2; accept only physical improvements>1e-5. The old0.25 experiment bound
is expanded progressively min(1.5,0.4+0.15*round), relative to original stiffness,
to permit crossing zero. Positions/topology stay fixed; positive springs and
zeros preserved. Seed839 random bidirectional fallback only on a stall;24-round
initial budget. Target≤-0.005 must pass both60 and120 compression increments,
with the same first-last unwrapped response and x compression as before.
Frozen code/manifest: `network_design/negative_reid53_v1_code/`; evaluations,
accepted edits, failed attempts, final graph and confirmation dumps:
`network_design/negative_reid53_v1/`. Shared mendels_q8CPU8GB, no host pin.
This is targeted downstream engineering on a validation graph, not AE training
or a generalization benchmark. Target attainment awaits physical results.

### Negative p-ratio achieved on Reid53 — 2026-09-07

PBS4671579 completed in79.05s, maxRSS722592kB,22/22 physical evaluations valid.
Original first/last p=+0.09049821990; prior optimized design=+0.04956001489.
Three accepted continuation rounds: tangent→0.0291421 at bound0.4, calibrated
z1→0.0102586 at bound0.55, calibrated z1→-0.00601217538 at bound0.7.
Negative endpoint response confirmed at60 increments=-0.006012175382014793 and
120 increments=-0.0060121753920150895. Same2D quasistatic x compression scale
0.9700107, y stresszero, fixed shear, first/last unwrapped boundary-node response.
The box-based diagnostic is also negative (about-0.010628). Positions/topology
unchanged; all positive stiffnesses remain positive; achieved multipliers relative
to original0.546115–2.013753. No random fallback was needed. AE frozen; source
calibration and physical acceptance only downstream, no final test or generalized
negative-response guarantee. Stop on target attainment; no further optimization.

Artifacts: `network_design/negative_reid53_v1/{summary.json,recipe.json,optimization.csv,
evaluations.csv,engineered.pt,engineered_network.lmp,original.pt,confirmed_initial.dump,
confirmed_final.dump}`. Original registry-response metadata cleared on edited graph.
Exact script and parent snapshot hashes saved; graph SHA256
2bf3d8e5755d79d5ae6c354411dae6c845030f2257259bf8768a8a31be46960f.
The engineering notebook includes the continuation and confirmation table.

### Node-position and stiffness engineering to p <= -0.1 — 2026-09-07

User explicitly requested position edits, multiple networks, target-0.1 and fast
execution. Prior evidence: source-calibrated z1 improved6/6 with 5/6 beating random
mean; inverse-Jacobian joint latent direction helped Reid but failed two low-T
networks. Reid53 now has confirmed p=-0.006012 after stiffness continuation.

New comparison: Reid2/53/59 and low-T70/78/96 × stiffness-only / positions-only /
joint edits. Every mode starts from the same best previous stiffness graph per
network; Reid53 uses the negative design. This is a continuation comparison,
not a from-scratch or untouched-test benchmark. Frozen AE/normalizers/readouts.
Each step tests z1 and inverse-Jacobian PC1 at step0.1/0.2/0.4; accept measured
physical decreases>1e-5. On a stall, four seeded random directions with both signs.
Up to40 rounds; after six consecutive stalls terminate with best design and an
explicit unmet-target result. Confirm target p<=-0.1 with60 and120 increments.

Geometry edits update physical reference positions, physical minimum-image
vectors/lengths, normalized positions/vectors/lengths together. Zero displacement
features at the new reference frame are retained. MetaForge write_network rebuilds
spring rest lengths from current geometry; no topology reuse. Box, topology,
boundary measurement nodes and side memberships fixed; positive stiffnesses and
zeros retained. Total |log(k/k_original)|<=2, maximum node movement<=half its
original shortest incident bond. Reject bond lengths outside[0.25,1.75] original
and node separations below0.1 original minimum. These are downstream engineering
constraints; no expert-observable AE training or selection.

Geometry identity and canonicalize→normalize→encode round-trip checks passed on
Reid53/low-T96. Position and stiffness gradients agree with finite differences
(relative errors0.00330/0.00472 Reid;0.000533/0.0000416 low-T). Raw physical edge
order must be canonicalized before comparing AE inputs. Checks:
`network_design/check_geometry_contract.py`, results `network_design/geometry_contract_verification.json`.

Speed: one independent shared mendels_q job per network/mode,8CPU8GB4h, no pins.
Four simultaneous candidate simulations, each OMP/BLAS/MKL1; parent Torch4threads.
Each candidate uses its own graph clone/output directory. Cache exact repeated
edits within a run; retain actual simulation and proposal/rejection counts.
Measured earlier optimizer RSS about0.7GiB (separate LAMMPS process not included),
so keep8GB until concurrent workload measured. Two joint smoke jobs first.

Root owns geometry/model reasoning; Terra owns PBS submission/monitoring/collector.
Snapshots, exact recipes/splits/hashes/jobs, failures and per-source results:
`network_design/geometry_target_v1/`; smoke attempts `network_design/geometry_smoke_v1/`.
Notebook `notebooks/network_design/03_geometry_and_stiffness_design.ipynb` displays
results inline without figure exports. No claim of reaching-0.1 yet.

### Geometry matrix submitted; first -0.1 confirmations — 2026-09-07

Both joint2-round smokes passed: Reid53 (4672359) start-0.00601218→-0.06083078,
low-T96 (4672360) +0.18323287→+0.13699384, each15/15 valid and120-step confirmed.
Frozen geometry_target_v1/code manifest SHA256:
84b6a3930367b51c213230ed7ea9798e2ab2c9ddc203473303b2edf6d57242e8.
Full18 unique jobs submitted with recipe saved before launch and snapshot hashes
in each ledger row. Job IDs by source/index, stiffness/positions/joint:
Reid2:4672362/63/64; Reid53:4672365/66/67; Reid59:4672368/69/71;
low-T70:4672372/73/75; low-T78:4672376/78/79; low-T96:4672380/81/82.
All .zeus-master, mendels_q8CPU8GB4h shared without host pins.
Afterany collector4672383 depends on all18 (1CPU2GB). Exact job mapping,
configuration and hashes: geometry_target_v1/jobs.jsonl and submission_recipe.json.

Early terminal successes: Reid53 stiffness4672365 reached120-step p=-0.10344072336
in5 rounds (34/34 valid); Reid53 joint4672367 reached-0.10232924983 in4 rounds
(28/28 valid). Both exited0 with no geometry rejects. These stop at target;
therefore their final p values are not an equal-budget method ranking. Other runs
remain in progress at this entry; source-level success rates await collection.

### Verified engineering animations recovered — 2026-09-08

User requested a notebook showing original and engineered negative-p-ratio
animations. Recovered the selected Reid53 stiffness-only design from donor
geometry_target_v1/reid_53_stiffness, preserving its summary, recipe, edits and
graphs. The original is pristine raw Reid53 frame0; the earlier negative design
was only the continuation start and is not substituted for the original.
Original/engineered graph SHA256: c8b8a0d4331e5608fba9a8a8c183f513c64e4353560596a0ce87f3721d45af10 /
b410ac79404d44b561989e5dee854c1d28ed999b6ab713bd268224c79bc4d90e.

Fresh physical replays PBS4674995(original) and4674996(engineered), shared
mendels_q1CPU2GB, write121 actual relaxed states each: initial state plus120
quasistatic compression increments, x-scale0.9700107, transverse y stresszero,
fixed shear,2D enforcement. No animation-frame interpolation or optimization.
Original endpoint p=+0.09049821987696514 (prior+0.09049821989813585; error2.12e-11);
engineered p=-0.10344072336031537 (exact prior match). Same first-to-current
unwrapped boundary-node estimator;120/120 finite post-initial values for each
variant, initial p undefined. Geometry, topology and zero-stiffness pattern
unchanged; positive springs remain positive. Graph140nodes/401stored edges.

Portable payload and provenance: notebooks/results/engineering_animation/reid53/
{trajectories.npz,metadata.json,provenance_manifest.json}; payload SHA256
0329991c55569d5184358eb4f2066894e4be33439dd06d6e327d1d7c5b832df9.
Runner SHA2563d80248b982fe7c4e5fe6cdd4dff96f8b0ff7a5290ea4fcdd4ecee2fe8e0d252;
external simulator/helper hashes and exact scripts/input/dumps retained. Initial
PBS4674980/4674981 failed before LAMMPS due interpreter dependencies and remain
recorded. No AE training or final-test evaluation occurred; this is a targeted,
physically accepted engineering example, not generalization or method-ranking
evidence. Notebook: notebooks/network_design/01_verified_negative_pratio.ipynb.

Engineering notebook execution verified: two embedded playable HTML animations
and one inline response PNG; nine notebooks/74 code cells and eight data files
passed the project checker. Each animation displays every second saved physical
state at actual displacement scale, with the final state included; all121 states
remain in the portable payload. Notebook rendering uses reduced display DPI to
keep the self-contained file practical (~21.6MB); physical data are unchanged.

### ML-only gradient engineering matrix — 2026-09-08

User explicitly requested new engineering and continued diagnosis if unsuccessful. New study `notebooks/results/ml_only_engineering_v1/` starts from pristine Reid2/53/59 and low-T70/78/96, never simulator-selected designs. These are previously examined validation-development graphs, not an untouched test. Frozen AE seed786 and existing source readouts use original calibration responses downstream only; no AE training, checkpoint selection, or simulator-selected policy/sign is introduced.

Hypothesis: differentiate the current source-calibrated latent readout locally throughout optimization, with greater allowed stiffness changes than the earlier ±0.25 baseline. Compare scalar z1 versus joint ridge2D readouts, each at |log(k/k0)|<=0.7 and2.0. All24 arms use250 Adam steps, lr0.02, target predicted p=-0.15, loss relu(pred+0.15)^2 +0.001 mean(active log-edit squared)+0.01 relu(standardized latent displacement-3)^2; select minimum ML loss including step0. Fixed nodes/topology, positive springs positive and zeros unchanged. Finite-difference initial gradient checks precede optimization. This is a response-calibrated latent proxy experiment, not decoded-position autonomous engineering or multi-model-seed evidence.

Controls: twelve matched-magnitude permutation/random-sign edits, seed123+index, one per network/bound using the ridge edit magnitude; six unchanged originals. All42 final graphs and edits are hashed in a manifest after every optimizer finishes. Optimization process prohibits child processes. A separate afterok job checks every hash before any LAMMPS evaluation, then verifies every graph at120 quasistatic compression increments using the existing physical first/last unwrapped boundary-node estimator. No final physical score affects an edit, early stop, restart, or winner. All arms, failures, source-wise counts and targets are retained. Failed development evidence may motivate a separately documented new model/study; it cannot become simulator feedback within this frozen search or an untouched-test claim.

Runner `hpc/experiments/ml_only_engineering/run.py`; exact frozen recipes, job IDs, code hashes, optimization histories, gradients and final outcomes remain in the result directory. Pending outcomes; no target attainment claimed.

### Centered stiffness-gradient follow-up predeclared — 2026-09-08

Before inspecting any new final physical result, saved v1 ML edits revealed almost uniform log-stiffness increases: ridge Reid2 mean0.1848/SD0.0002, low-T70 mean0.1311/SD0.0001. Existing uniform-scale physical controls in the historical endpoint study already establish negligible response change under that operation. This is a concrete proxy-exploitation diagnosis, not evidence of negative engineering success. The two v1 bounds did not bind most solutions and often produce identical designs; do not interpret repeated bound outcomes as independent evidence.

New independent study `notebooks/results/ml_only_engineering_v2/` preserves all v1 artifacts. Same pristine six development networks, frozen model/readouts,24arms and250-step ML-only recipe, but subtract active-gradient mean and project every Adam update onto zero-sum active log stiffness intersect the predeclared ±bound box. Bisection50 iterations, mean tolerance1e-6; this preserves geometric-mean stiffness and prevents uniform scaling. Random controls now permute signed centered edits, preserving mean, norm and bound. No current LAMMPS score chooses this edit or any iterate. All42 finals freeze before separate final verification. One AE seed; this remains development, not a held-out reliability demonstration. Exact jobs/recipes/hashes in each result directory.

V1 optimizer4675254 completed; initial verifier4675255 failed before any physics due an old frozen helper signature lacking compression_steps. Verification-only retry4675268 uses the already checked current endpoint helper and unchanged final-manifest SHA683ae6...f879b; complete hashes retained in artifacts. No optimizer rerun to repair this failure.

### Fixed-budget latent-direction engineering predeclared — 2026-09-08

Inspection of frozen v2 optimizer histories, before inspecting v2 physical results, showed that reaching the surrogate target often terminated useful edit growth through ML checkpoint selection: Reid53 z1 reached predicted-0.149 at step11 with max|log edit|0.232 despite bound2. This does not imply actual physical target attainment. Predeclare independent v3 to test the direction itself without trusting the affine readout's response magnitude.

`notebooks/results/ml_only_engineering_v3/`: same six pristine development networks × z1/ridge2D × fixed bound2 =12ML finals, six signed-permutation controls and six originals (24total). Use150 steps of centered max-absolute-normalized gradient descent, step0.05; project active log edits to zero mean and ±2 after each step. Minimize the signed frozen affine readout directly; select minimum ML objective, with no predicted-p target stopping, response-based acceptance, or latent-distance penalty. The extrapolated readout is a directional proxy and cannot be assumed to be a calibrated p-ratio prediction. All finals freeze and hash before any physical check, same120-step endpoint protocol. This tests the user's AE-only gradient-guidance hypothesis with stronger network redistribution; it is not a new AE fit, a simulator-guided continuation, or an untouched test.

Runner `hpc/experiments/ml_only_engineering/run_direction.py`; all prior protocols/results retained. V2 jobs4675275/4675276; v3 exact job IDs and frozen hashes in submission_status.json. Root owns scientific logs, operational agent owns queue/status artifacts.

### Development results collected; new-network and position-rollout checks — 2026-09-08

All three initial studies completed and every graph/edit/recipe hash passed the collector: v1 42/42, v2 42/42, v3 24/24 valid final physical evaluations (108total, including controls/originals). All60 initial finite-difference gradient checks passed; largest relative error0.0001273194. Inline notebook `notebooks/network_design/02_ml_only_engineering.ipynb` executed and reread with two saved PNGs. Full review, all final rows, source summaries and provenance: `notebooks/results/ml_only_engineering_review/`.

Uniform-scaling v1 mostly leaves physical p unchanged despite negative readout values. Centered target-based v2 improves all3/3 Reid and3/3 low-T for each policy/bound, beating each matched random control. At bound2 z1 meanchange=-0.0737017 Reid/-0.0313755 low-T. Stronger fixed-budget v3 improves3/3 Reid, with2/3 negative and1/3 <=-0.1 for each policy, but improves only1/3 low-T and worsens70/78. v3 z1 physical original→final: Reid2 .2243479→.0807838,53 .0904982→-.1446267,59 .1636564→-.0139853; low-T70 .3312937→.3500932,78 .3568775→.4193429,96 .1891007→.1293262. All measured after designs froze; no optimization feedback. One frozen AE seed; cannot guarantee reliability from these development networks.

V4 transfers the exact predeclared v3 method to previously unengineered AE-validation IDs: Reid57/15 and low-T105/152, selected in original validation order outside both readout calibration and previous six design IDs. No response-based ID selection. Prepare4675313 passed exact zero-error parity on normalized/physical-reference fields against known initial graphs, using only raw frame0, unchanged source readouts and frozen protocol compression scale. Optimize4675314 and final-only verify4675315;8ML+4signed-permutation+4original=16finals. This is new engineering-validation evidence, not the project's reserved final test. Artifacts `ml_only_engineering_v4/`.

Low-T follow-up `ml_only_engineering_rollout_v1/` replaces the latent-response proxy with differentiable physical positions from frozen AE+propagator. Two existing reference-simplification R16/D4/context16 bundles (seeds786/123), each low-T70/78/96. Model-only restore uses stored weights/stats and loads no trajectories; only pristine initial references are supplied. No fitting or response checkpoint selection (propagator metricnull). Single initial encoding and static16D context,199 autonomous delta-MLP steps, tensor decoder and exact physical inversion. Fixed original quantile0.10 sidegroups; endpoint estimator min reciprocal ratio with epsilon1e-12. The old published rollout R² was normalized-coordinate and is not reused as primary physical performance evidence.

Six ML finals plus six signed-permutation controls and three originals (15). Optimize150 Adamsteps lr0.02, zero-mean log-stiffness box±2, minimum downstream ML loss: relu(predicted physical p+0.15)^2 +.001mean(active logedit²) + squared relative predicted-compression error against the fixed protocol. Future observed positions and response labels are never used. Centered finite-difference gradient check before each arm; all model parameters frozen. Every final graph/edit hashes before separate120-step LAMMPS verification. Root review fixed physical edge-order mapping and exact metric/normalization contracts; both model-only loader checks passed. This is a new development hypothesis, not simulator-guided correction of a frozen design. Exact PBS identities, hashes, failures and results retained with artifacts.

### ML-only engineering collection complete — 2026-09-08

All authorized chains finished. Final verifiers4675268(v1),4675276(v2),4675287(v3),4675315(v4),4675329(position-rollout) exited0. Final counts42/42+42/42+24/24+16/16+15/15=139/139 valid, including originals/controls. Optimizers4675254/4675275/4675286/4675314/4675328; new-reference preparation4675313. Original failed verifier4675255 retained. Complete code/recipe/final-graph hashes, job resources and statuses are in per-study ledgers and `ml_only_engineering_review/provenance.json`. All five final manifests were checked against every graph and edit before collecting; no simulator feedback entered any optimizer.

Fresh engineering-validation v4 (same fixed-budget v3 method without tuning): both policies improve2/2 Reid and2/2 low-T, each beating its matched random control. z1 originals→finals: Reid57 +.0217835→-.1018818 (new conversion); Reid15 -.1444513→-.2735943; low-T105 -.6033957→-.6224349; low-T152 -.5039466→-.5534723. The latter three were already negative and must not be counted as positive-to-negative successes. Across development+new-validation Reid, z1 converts53/59/57; one frozen AE seed, not a universal reliability guarantee or reserved final-test claim.

Position-based autonomous engineering did not repair positive-p low-T intervention prediction: each seed improves only1/3 (network78), worsens70/96, and yields0/3 negative designs. Final mean physical changes: seed123 +.006838878; seed786 +.007835880. All6/6 ML final checks and6/6 initial autograd finite-difference checks valid (max relative gradient error .0110511). Post-fit physical-position rollout p-ratio R² at199 on each model's own three final designs: seed123 -9.284894, seed786 -2.369055; seed mean±SD -5.826975±4.890237, valid6/6 total, each3/3. MAE .203036/.107761 (mean±SD .155398±.067370). This is an edited-design development diagnostic after ML optimization, not the standard shared validation cohort or evidence that AE reconstruction fails. Estimator, original physical side groups, inversion and future-state exclusion are retained in the frozen runner.

Final evidence: all_final_results.csv, source_summary.csv (separate conversion/new-target counts), rollout_engineered_prediction_metrics.csv, and review.md under `notebooks/results/ml_only_engineering_review/`. The practical demonstrated result is AE-gradient-guided engineering without simulator feedback, with useful new-network transfer; reliable negative-target attainment on positive-p low-T networks remains open. No additional jobs are left running by this task.

### High-initial-response engineering with position edits — 2026-09-08

User requested harder high-p original networks and explicitly requested position-only edits, noting dePablo may be more naturally engineered through geometry. Clarified the gradient path: differentiate the frozen latent readout through z=encoder(original-network parameters), then update physical spring stiffnesses and/or initial positions; AE weights remain fixed. No direct optimization of a detached latent code and no LAMMPS edit selection.

Read-only screening of the original engineering AE declared train+validation pool:40/40 Reid and40/40 low-T valid existing raw frame0→199 physical endpoint-side estimates (quantile0.10, epsilon1e-12). No new physics or final-test access. Highest two/source: Reid65(train) .387292660 and93(validation/readout-calibration) .381288253; low-T50(train) .368578922 and13(train) .364224068. These are response-selected targeted development examples, not held-out generalization. Existing raw trajectories differ slightly from final quasistatic replay; screening values are not substituted for final physical baselines (known Reid53 difference .004553). Exact80 rows, split IDs, raw dataset hashes, valid counts, and parity comparisons: `high_pratio_engineering/screening/`. Screen4675379 completed rows but failed JSON serialization; repair4675384 preserved the failure and completed records. No LAMMPS screening.

Study `high_pratio_engineering/study_v1/`: four original networks × stiffness bound2 / stiffness bound4 / positions-only (stiffness fixed) / joint bound4 =16 ML designs; eight signed-permutation stiffness controls and four originals,28finals. Same frozen2D AE seed786 and z1 readout. Up to150 centered/block-max-normalized gradient steps with ML-only backtracking at .05/.025/.0125/.00625; choose minimum visited ML score. Stiffness log edits have zero active mean and prescribed bounds. Geometry edits scale q by0.25 original shortest incident bond and bound node displacement by0.5 that length. Fixed original box/topology and quantile0.10 boundary nodes; interior coordinates clipped inside boundary-side extents. Reject only nonfinite/invalid geometry, bond lengths outside0.25..1.75 original, pair separation below0.1 original minimum, or changed measurement groups. Recompute normalized and physical edge vectors/lengths, physical reference positions and spring rest lengths consistently. Position-only export asserts exact original stiffness; spring-only export asserts exact original positions. No matched random-geometry control is claimed.

Prepare4675403 passed exact zero-error initial preprocessing parity. Root review corrected source-wise bundle counts, global freeze gate, positional projection units, zero-edit encoder parity, early per-block finite-difference gates, graph export checks and verification provenance. Optimize4675413 exited0 (1:02,731556kB), froze all28 designs before verify4675414 started. The verifier checks every graph/edit hash, then reports all120-step physical replays; no physical score can modify any design. Exact immutable code, recipes, histories, geometry/gradient checks, jobs and final results retained in study artifacts. Pending physical outcomes; no high-p target success claimed yet.

### High-p geometry results and feasible-gradient follow-up — 2026-09-08

Study_v1 verifier4675414 exited0,28/28 valid (7:18,745396kB), frozen global manifest SHA e59399182e9c719fa484dd112efd3f5da11bc0b930640ebfe5dc75b8c7f0e373. Positions-only improves all four high-p originals; neither stiffness-only bound improves any of them. No negative final among the16ML arms. Exact source-wise counts and all final values are retained in study_v1/results.csv and review artifacts. Position-only original→final:
- reid 65: 0.387370291 → 0.335775118.
- reid 93: 0.381988592 → 0.294475216.
- depablo_low_temp 13: 0.363512008 → 0.317482605.
- depablo_low_temp 50: 0.369090053 → 0.310853048.

Terminal ML-only diagnosis in geometry_stop_audit.json: all four positions-only arms stop because1–2 overlong bonds involve2–4 nodes; none of the tested backtracks violates pair separation or measurement-side membership. Their displacement radius is also active. This establishes constraint stopping, not an ML optimum or a failure of geometry gradients.

Predeclared study_v2 reuses the same pristine high-p development originals and frozen2D/seed786 AE plus historical z1 response-calibrated directional proxy. No training, final-test access, new screening, or simulator-selected starts. Compare positions-only movement radius0.5 versus1.0 original shortest incident bond, and joint radius1.0 with small zero-mean log-stiffness bound0.25. Keep box/topology/side-boundary nodes fixed, original bond-length interval0.25..1.75 and minimum pair separation0.1 original minimum.400 ML gradient steps, block-max normalization and backtracking .05/.025/.0125/.00625. When geometric rejection blocks every backtrack, temporarily mask the offending bond/pair endpoint position gradients and retry, up to16 mask retries per iteration; reset mask next iteration. Choose only the minimum frozen readout over valid iterates. Recompute initial geometry and rest lengths consistently; position-only stiffness remains exact.

Four networks×3MLarms=12ML; four original baselines and four permuted movable-node q-field controls from the radius1.0 position arm give20finals. Control seeds123+networkID; project to position constraints and geometrically halve displacement until valid (maximum25 attempts), without ML or physical score selection. Report resulting norm ratio; these controls are not necessarily norm matched. All20 design/edit hashes freeze globally before a separate120-step LAMMPS verifier. Initial finite-difference and zero-edit parity gates retained. Runner run_geometry_feasible.py; immutable code, recipes, hashes, jobs and failures in high_pratio_engineering/study_v2. Reused development graphs and completed prior-study diagnosis are explicit; this is not a new blind test. Pending outcomes.

### Position-gradient budget extension predeclared — 2026-09-08

Study_v2 optimizer4675464 completed all12MLarms at400 steps, exit0,3:41,728564kB; verifier4675465 is running. All eight position-only ML histories still improve over their final50steps (signed-readout decrease0.0111..0.0988). First Reid physical rows have already been observed:65 position radii0.5/1.0 give.07017083/.05737785 from.38737029;93 gives.06916634/.14486576 from.38198859. No pretense that this new declaration precedes all prior physical feedback: this is a separate targeted DEVELOPMENT study, with no reused graph becoming a fresh blind test.

Study_v3 tests whether additional ML budget improves the geometry direction: same four pristine originals, frozen2D/seed786 model/readout, both position-only radii0.5/1.0, exact stiffness preservation, same feasibility-mask/backtracking/geometry constraints, and1200 steps instead of400. Both radii retained for every source; no physical winner selection or edited starting graph. EightMLfinals + four original baselines + four feasible permuted radius1.0 geometry controls =16. Control seeds123+ID and deterministic geometry-only shrinking unchanged. Freeze/hash all16 before separate120-step final LAMMPS verification; no physics within optimization, stopping, or iterate selection. Initial parity/finite-difference checks retained. Runner run_geometry_long.py; all artifacts/jobs/failures under high_pratio_engineering/study_v3. V2 remains unchanged and all its outcomes will be reported.

### Feasible-position gradient results collected — 2026-09-08

Study_v2 completed: optimizer4675464 exit0,3:41,728564kB; final verifier4675465 exit0,4:02,743868kB.20/20 valid, frozen global manifest SHA d4ddd07c734f522bf98ffa1ff3f6d871493b4c2da996ef118dfd52470c267d59. All12ML designs improve physical p-ratio, including2/2 per source in each arm;0negative/12ML,0<=-0.1/12ML. All arms completed400 steps, versus early stops in study_v1. One frozen AE seed786; these are targeted reused development networks, not seedreplication or held-out generalization.

| Source | ID | Original | Positions radius0.5 | Positions radius1.0 | Joint radius1.0/logbound0.25 |
| --- | --- | --- | --- | --- | --- |
| reid | 65 | 0.387370291 | 0.070170830 | 0.057377853 | 0.098892393 |
| reid | 93 | 0.381988592 | 0.069166343 | 0.144865762 | 0.162630061 |
| depablo_low_temp | 13 | 0.363512008 | 0.152710004 | 0.089129130 | 0.083955714 |
| depablo_low_temp | 50 | 0.369090053 | 0.123320862 | 0.102165792 | 0.100380069 |

Radius1.0 position edits beat all4 feasible permutation controls, but controls required deterministic0.5 shrinking and have q norm ratios0.491756/0.492132/0.497807/0.499383; do not claim matched edit magnitude. No physical result selected an iterate, restart, or final winner. Position-only stiffness is exact and positive springs/topology/box/measurement groups preserved; physical rest lengths follow edited geometry. R² from reconstructed/predicted positions is not measured by this AE latent-proxy engineering study; do not represent the historical z1 affine score as a calibrated position rollout prediction.

All results/controls, immutable hashes, finite-difference/identity checks, optimizer histories and physical inputs/dumps are retained under high_pratio_engineering/study_v2. Notebook03 is being updated with every declared arm. The separately predeclared1200-step study_v3 is running, with no target attainment assumed.

### Longer position-only budget results collected — 2026-09-08

Study_v3 finished: optimizer4675486 exit0,7:54,731244kB; verifier4675487 exit0,3:20,743640kB.16/16 valid, frozen global manifest SHA50ba6dab486089f0a7542a24f3520c75daa933a0e2a2c3b6ce2590ac1b39ed4b. All8ML finals improve physical p-ratio (2/2 per source in each radius), but0/8 are negative and0/8 reach-0.1. Every corresponding1200-budget final also improves over its400-budget physical result. Seven arms reached1200; low-T13 radius1.0 stopped at827 after no accepted feasible descent. One frozen AE seed786; no independent seedreplication claim.

| Source | ID | Original | Positions radius0.5 | Positions radius1.0 |
| --- | --- | --- | --- | --- |
| reid | 65 | 0.387370291 | 0.049448836 | 0.009107695 |
| reid | 93 | 0.381988592 | 0.043504126 | 0.059287910 |
| depablo_low_temp | 13 | 0.363512008 | 0.138949904 | 0.077234588 |
| depablo_low_temp | 50 | 0.369090053 | 0.102983994 | 0.061259904 |

Both source/radius groups have valid2/2,total2; source means and exact control normratios in source_summary.csv and review.md. Radius1.0 ML designs beat all4 feasible permutation controls, which remain non-norm-matched. None of these targeted high-p cases is a negative-p success: Reid65 final+.009107695 is still positive. Gradients guide physical initial-position edits through the frozen AE latent readout; stiffness is held exactly fixed, topology and box fixed, rest lengths recomputed. This substantially improves response without simulator feedback, while reliable high-positive→negative target attainment remains open. Increasing ML budget helps these cases but does not establish calibrated response prediction or generalization to unobserved interventions.

All three high-p studies preserved:28/28+20/20+16/16=64/64 valid physical evaluations including repeated originals and controls, not64independent networks. All model training remains positions/trajectories/graph only; these engineering studies use an explicitly historical response-calibrated downstream z1 proxy, not physical-position rollout R². Prior five ML-only studies remain139/139; no result was overwritten. Notebook03 includes each study, all declared arms/controls, source counts and saved inline figures. Both v2/v3 PBS chains complete; no further engineering jobs left running by this task.

Notebook03 final execution reread confirms4 embedded PNGs and0 execution errors. Final project check passed with donor venv:11notebooks,83codecells,8datafiles. An initial check with defaultpython failed because graph_utils is absent from that interpreter; reran the established project environment, without changing code or results.

### Joint-parameter follow-up predeclared — 2026-09-08

User requested joint initial-position and stiffness engineering, plus thermal mixed-T engineering with a linear fit across frames. Existing joint400-step bound0.25 evidence does not establish superiority over positions alone: it improves all4high-p cases but is worse than radius1.0 positions-only in3/4. Predeclare a longer joint-budget comparison to the completed positions1200 study; reuse its four pristine development originals, frozen2D AE seed786 and historical downstream z1 readout, fixed box/topology/side nodes and radius1.0 geometry limits. Joint log-stiffness bounds0.25 and1.0, zero active mean, same1200-step normalized gradient/feasibility-mask/backtracking algorithm and minimum valid ML score selection. EightML + four originals + four controls =16finals. Controls permute both centered log stiffness and movable-node q fields from joint bound1, seed123+ID; geometric-only q shrinking allowed and reported, stiffness permutation preserves norm/mean. No physical score selects a start/iterate/arm, all final hashes freeze globally before final120-step quasistatic verification. This is reused targeted development, not held-out reliability or independent model-seed replication. Artifacts high_pratio_engineering/joint_v1, runner run_joint_long.py. Mixed-T protocol audit is separate; endpoint quasistatic validation will not be mislabeled thermal verification.

### Mixed-temperature joint engineering predeclared — 2026-09-08

User requests thermal/mixed-T original-network engineering and a linear fit across frames for p-ratio. Protocol audit found no original mixed-T thermostat/integrator/damping/timestep/mass/deformation provenance in repository/donor/MetaForge; the user has been asked for its location. Existing endpoint helper is athermal and will not be used or labeled as thermal verification. Optimization and existing-trajectory metric evaluation can proceed independently; no thermal physics may run until its protocol is explicitly resolved and frozen.

New mixed-T validation cohort: first ID per temperature in the existing20-ID validation ordering, without response screening: T0.1→47,1→68,5→140,10→161,20→242,30→268. Use only these original frame0 graphs for optimization, no final-test access. Transfer the unchanged historical low-T z1 affine readout and frozen2D AE seed786; no mixed-T response calibration or model fitting. This is a zero-shot directional proxy, not autonomous position prediction. Source was excluded from original AE/readout fitting; six networks, one perT, do not establish reliability across networks at eachT.

Compare position-only versus joint log-stiffness bound0.25 for all six originals, fixed geometry radius1.0 local shortest bond, original box/topology/side nodes, bond lengths0.25..1.75 original, minimum separation0.1 original minimum, zero active-mean stiffness logs. Same1200-step normalized-gradient/ML-backtracking/feasibility-masking protocol, minimum valid historical ML score, finite-difference and zero-edit parity gates. TwelveML + six pristine originals + six controls =24 globally frozen designs. Controls independently permute joint-bound0.25 centered logstiffness and movable-node q, seed123+ID; geometrically halve q as needed, report resulting normratios. Allgraph/edit hashes freeze before any thermal verification. Runner run_thermal.py and prepare_thermal.py, artifacts thermal_joint_engineering/study_v1. No optimization depends on future observed frames or physical response.

Thermal primary estimator predeclared: fixed initial quantile0.10 boundary groups, physical unwrapped node coordinates; width/height engineering strains. OLS fits WITH intercept separately versus saved frame index over ALL200 frames: eps_x=a_x+b_x*t and eps_y=a_y+b_y*t; p=-b_y/b_x for known x-driven compression. No reciprocal-min branch, response-selected window, endpoint substitution, or strain gate. Require>=8 finite pairedframes and fitted axial total strain magnitude>=1e-3; report all valid/total and invalid cases. Existing raw trajectories unwrap fractional-coordinate minimum-image increments through each evolving box, assumption below halfbox/frame explicitly retained. Fit R² for strain-versus-frame is a temporal noise diagnostic, not model p-ratio prediction R². Final thermal verification should use three declared noise seeds with matched original/edited protocols; model seed remains786 and thermal-seed SD must not be mislabeled model-seed SD. Exact thermal simulation protocol remains pending provenance, no physics submitted for this cohort yet.

### Thermal metric and diagnostic precision repair — 2026-09-08

Implemented thermal_metric.py with NumPy and differentiable Torch versions of the predeclared two-OLS slope-ratio estimator. Affine negative-p synthetic example, noisy NumPy/Torch parity (absolute difference5.55e-17), and degenerate invalid-return tests pass. Existing selected validation trajectories:6/6 valid, each200/200 finite, graph time0..299893 at uniform1507 cadence, x-box ratio0.9700107. Measured original p at T0.1/1/5/10/20/30 is +.210245/-.480160/+.352443/+.327606/-.245716/-.626450. Three are alreadynegative; do not count them as engineering conversions. Artifacts thermal_engineering_audit/raw_linear_fit.csv, metric_checks.json and raw_linear_fit_recipe.json preserve exactsourcehashes/IDs/counts/estimator and temporal-fit R² (not modelpredictionR²).

Thermal preparation4675596 completed exit0,31s,1128664kB with frame0 physical inversion checks. Initial optimizer4675597 failed at first initialposition FD gate before ML search/globalmanifest/physics (original reference export exists). Failure/recipe/snapshot retained at thermal_joint_engineering/study_v1. Diagnostic finite_difference_precision_audit.json reproduces weak derivative7.25319e-5: float32 central-difference relative error grows from.000178 at eps.03 to.02649 at.01,.04127 at.003,.18874 at.001,.26987 at.0003. This is numerical cancellation, not evidence of a wrong gradient.

Repair uses fixed central-difference probe epsilon.01 for all initialchecks, retaining tolerance.1 and exactsame model, gradient-based optimization, seed, objective, budget and cohort. All12 source/block preflightchecks pass, maximumrelative.02649375; fulltable finite_difference_repaired_preflight.json. Retry artifact thermal_joint_engineering/study_v1_retry preservesfailedstudy_v1 and reusesits preparedbundle readonly; no data/model fitting rerun. All24 designs stillfreeze beforeany thermalphysics. Thermal verification protocol remains unresolved; no thermal verifier submitted. Exactretryjob/snapshot hashes inledger.

### New finite-temperature verification protocol frozen — 2026-09-08

User explicitly said Continue after the missing original generation recipe was reported. Proceed with a separately declared NEW thermal test, not a claim of dataset-protocol reproduction. All24 mixed-T originals/ML edits/controls already froze globally before this declaration, and no thermal physical outcomes have been inspected. Exact protocol and dependency hashes: thermal_joint_engineering/study_v1_retry/thermal_protocol.json.

Six recordedT values0.1/1/5/10/20/30K; three initial Maxwell velocity seeds786/123/456 paired across originals and variants. Metal units,2D enforce2d, periodic box, harmonic springs and zero-angle coefficients, explicit mass1e6amu overriding the athermal init.mod dummy mass1e-20. Timestep.001ps. Initial minimization with fixedx/y-zero-stress relaxation, then100000steps thermal equilibration with Nose-Hoover temperature chain3/damping1ps and y-only zero-pressure barostat chain3/damping10ps. Reset timestep; apply x scale.9700107 continuously over299893steps with remapx, y still zero-pressure coupled. Save200 frames at0,1507,...,299893; these cadence/box-scale choices match observedmetadata but thermostat/mass/timestep provenance is NEW. All-frame OLS estimator stays predeclared; fixed initial frozen-graph sidegroups andphysicalunwrapped xu/yu positions. Eachsimulationtimeout600s; allfailurespreserved. ReferenceLAMMPS fix_nh/fix_deform/fix_enforce2d officialdocs linked inprotocol.

24designs×3velocityseeds=72finalevaluations (36ML,18control,18original). Six temperaturejobs, each1CPU2GB free:shared, nohostpins,3hwalllimit; independentoutputs and noMLcallbacks. Hash everydesign/edit, modelrecipe, metric, verifier, LAMMPS and exporter beforephysics. Thermal-seed mean/SD and pairedchanges use newprotocol originals, not previously observedrawtrajectory values. This test measures newthermal response; it cannot establish exact replay of originaldataset conditions or broadreliability from one network perT. No physical score can revise any frozen design, objective, start, or final-selection rule.

Metric validity flag repaired to require finite p and axial-fit threshold, rather than merely eightfiniteframes. The earlier synthetic affine example was positive+.3 (previous prose callingitnegative was inaccurate); retainedthatcaseandaddedanexplicitnegative-.3 case. No originalbaselinevalueoroptimization changed.

### Longer joint results collected — 2026-09-08

Joint optimizer4675575 completed exit0 (7:34,730848kB), verifier4675579 completed16/16 valid. Frozen manifest SHA b5093507438100be4019ea6fe02a41023aa9cab2618292fed37f6339a5a15fb3. All8ML finals improve versus matched pristine originals (2/2 per source/bound);0negative,0<=-0.1. Samefourtargeteddevelopmentnetworks/frozen2D AE seed786, no held-out reliability or independent-seed replication. Controls and all physical rows retained.

| Source | ID | Joint bound0.25 | Joint bound1 | Prior matched positions-only |
| --- | --- | --- | --- | --- |
| reid | 65 | 0.060263458 | 0.129303203 | 0.009107695 |
| reid | 93 | 0.079099037 | 0.095987647 | 0.059287910 |
| depablo_low_temp | 13 | 0.073764503 | 0.093734492 | 0.077234588 |
| depablo_low_temp | 50 | 0.061050176 | 0.041388250 | 0.061259904 |

Joint optimization is not uniformly superior: bound0.25 is slightlybetter on bothlow-T examples andworseonbothReid; bound1 isbetteronlow-T50 andworseontheotherthree. This comparison reportsbothpredeclaredbounds without selecting a physical winner. Modelscoreimprovement is not calibrated intervention-response prediction. Exact source summaries in source_summary.csv; alljob/code/recipe/designhashes and failures in joint_v1. Completedpos/geometryevidence retained separately.

### Thermal training/calibration overlap audit — 2026-09-08

Exact frozen AE provenance recovered: reid_lowT_2d_s786, checkpoint SHA62d9476c47f4024df0395d7dc14d4942a86f5c1baafb438ceb3ec6681be6dcc7. Audited actual20Reid+20low-T AE training initialgraphs and20historicalreadoutcalibration initialgraphs, all40/40 and20/20 valid. Six selected mixed-T graphs have0/6 matches against AE training under node-count/canonical undirected node-labelededgepairs and pairedstiffness hashes. Two match historicallow-T readout-calibration graphs exactly in topology/stiffness: mixedT47→lowT47 andmixedT161→lowT161. Their geometry hashes differ. The otherfourmixedT IDs68/140/242/268 have no calibration match. Exact IDs/hashes/provenance and limitations at thermal_engineering_audit/training_overlap.json.

Therefore source exclusion from AE/readout fitting does NOT establish unseen-topology calibration disjointness. In particular the0.1K negative-conversion case is a new thermal-state/intervention result on a calibration topology, not an unseen-topology reliability demonstration. Allsixpredeclaredcases will stillbe reported; no replacing a case or physicalwinner selection. Hash mismatch is not proof of arbitrary graph-isomorphism disjointness.

### Ten positive Reid originals: comparison predeclared — 2026-09-08

User requests optimizing10positive-p Reid networks. Existing screening has EXACTLY10positive Reid validation originals, so includeall10inpreviousvalidationorder:93,84,96,97,52,59,57,53,2,74. No newresponsewindow/threshold tuning or reservedfinal-test access. Original existingtrajectoryp ranges+.0229..+.3813; rawscreen isselectionevidence, notsubstitutionforthe matchedfinalphysicalbaseline. cohort.json under reid_positive10/study_v1 preserves IDs, rawscreenvalues, split, screenhashes andper-IDreadout/previousengineeringoverlap. FiveIDs93/84/96/97/52 were historicalreadoutcalibration; fiveIDs93/59/57/53/2 werepreviouslyengineered. This is a positive-response-selected validation/development cohort, not an entirelyunseen-network reliabilitybenchmark.

Freeze existing2D AE seed786 andhistoricalReid z1 affine readout, nofit/newexpert supervision. Comparepositions-only versusjointlog-stiffnessbound.25 foreachnetwork, physicalmovementradius1.0 shortestoriginalincidentbond(qradius4), sameexistinggeometry/box/topology/fixedboundary/zero-meank constraints.1200steps normalizedgradientdescent withMLbacktracking .05/.025/.0125/.00625 andup to16offendingnode-mask retries;minimumvalidMLscore selection. InitialFDprobeeps.01 andtolerance.1 pluszeroeditencoderparity; numericalFDchange followsdocumentedfloat32precisionaudit, notoptimizerchange. Ten joint controls independentlypermute centeredstiffnesslogs andmovableq fields, local seed123+ID, deterministicgeometry-onlyq halvinguntilfeasible, reportnormratios.

10originals+20ML+10controls=40globallyfrozendesigns. Reuse the identical completedReid93 positions1200/radius1.0 andjoint1200/bound.25 outputs, with exactreference/design/hash checks andpriorhistoryprovenance; do not use either as an initialization for furtheroptimization. Reuse its original+twoMLphysicalmeasurements frommatchedprevious120-stepcompressionstudies;verifyitsnewjointcontrol andallother9networks onlyafterall40hashesfreeze (37newphysicalchecks+3reusedresults). All outcomesincludingfailuresreported; no physicalwinnerselection orsimulatorfeedback. Sameexistingquasistaticxcompressionwithyrelaxation, no thermalvelocityseeds. Modelp-ratioR² frompredictedpositions is notmeasuredbythishistorical-latent-proxy engineering comparison;actualphysicalnegative-p attainment is reportedseparately.

Implementation/submission delegatedTerra; routinewaiting/checks delegatedLuna perusercostpreference. Exactfrozenrecipes/code/model/datahashes/jobs/resources under reid_positive10/study_v1. No rootbusy-waitingforlongsimulations.

### Thermal final collection complete — 2026-09-08

All72/72 declaredfinalthermal checksvalid, each200/200frames.24globallyfrozenoriginal/ML/controlgraphs×threevelocityseeds, onefrozen2DAEseed786. Separate NEW thermalprotocol; notexactGTgeneratorreproduction. Independenttemperaturejobs4675668(T.1),4675672(T1),4675673(T5),4675669(T10),4675671(T20),4675670(T30). ProtocolSHA9ddf60e71b26f4de13bd2e3b1563ebfed40cb09e250c474da515f3cf8e29c708; finalmanifesthash and all source/result/dependencychecks retainedinverification_completed.json andperjobledgers. Luna completedroutinewaitingperuserrequest. Collector verifies all72keys/designhashes andperTcompletion/recipe/protocolhashes, retains temperaturediagnostics andpairedoriginal baselines. graph_utils/legacy side-group implementations agree24/24frozendesigns; sourcehashes in side_group_implementation_parity.json.

| T(K)/ID | Original mean p | Positions mean±SD | Joint mean±SD |
| --- | --- | --- | --- |
| 0.1/47 | +0.210048 | -0.077158±0.001640 | -0.080985±0.002242 |
| 1/68 | -0.491530 | -0.386559±0.004893 | -0.371974±0.006791 |
| 5/140 | +0.356487 | +0.063676±0.003651 | +0.056992±0.002873 |
| 10/161 | +0.329195 | +0.058582±0.007519 | +0.080616±0.005689 |
| 20/242 | -0.307993 | -0.312457±0.043528 | -0.313914±0.035210 |
| 30/268 | -0.568519 | -0.505509±0.061501 | -0.480874±0.057856 |

Everytableentryhas3/3validvelocityseeds. Bothmodesconvert thepositive0.1Koriginal to negativein3/3seeds (one topology);5K/10Kimprovebutremainpositive. Alreadynegative1K/30KcasesbecomeLESSnegativeunderbothMLmodes, showing unreliable directionthere;20Kmeanchangeissmallrelativevelocity-seedvariation. Bothmodesimprove meanresponseon4/6network-temperaturecases; no universalorheldout-topologyreliabilityclaim. 0.1K/10Ktopologiesoverlaphistoricallow-Treadoutcalibration (geometrydiffers); other4have noauditmatch, andall6have noAEtraininghashmatch. This is not graph-isomorphism proof. Three alreadynegative originals mustnotbecounted asconversions. Allcontrols/failuresretained; q controlsnotnormmatched. Thermal-seedSD isnotmodel-seedSD. Primarylinearfit usesphysicalunwrappedpositions andtwoOLSstrain-vs-frame slopes, notendpoint minreciprocal orlatentproxy magnitude. Thesephysicalengineeringresults arenotAEreconstruction/autonomousrolloutp-ratioR².

Final tables thermal_results.csv andthermal_summary.csv; notebook04 savedwithrawlinearfitplots andnewthermalphysicalmean±SDcomparison. OriginalmissingGTprotocol remains a limitation; userclarified desiretomatchGT and no exactGTreplay hasbeenclaimed. Newlyrequested10positiveReidbatch is a separate declaredquasistaticcompressioncomparison.


### Positive-Reid10 batch submitted (2026-09-08)

Prepared and submitted the predeclared ten-positive validation cohort: PBS `4675802.zeus-master` prepare (4 CPUs/2 GB/20 min), `4675803.zeus-master` optimize (4 CPUs/4 GB/60 min, afterok prepare), and `4675804.zeus-master` final verification (1 CPU/2 GB/60 min, afterok optimize), all `mendels_q`, `place=free:shared`. Frozen code/dependency manifest: `notebooks/results/reid_positive10/study_v1/code/dependency_manifest.json`, SHA256 `c1f0a39be84e6df1266b0d33d852d49af28f0007cf855052aa2124603cf0706a`. Submission ledger: `notebooks/results/reid_positive10/study_v1/submission_status.json`. Expected 40 final records: 10 originals, 20 ML designs, 10 permutation controls; 3 explicitly reused prior measurements and 37 new final simulations. No results available at submission. Luna assigned operational monitoring only; every predeclared result and failure will be collected.


### Adam comparison and numerical-check recovery predeclared — 2026-09-08

User requested Adam with patience-based early stopping. Separate `reid_positive10/adam_v1`: same ten positive validation/development Reid originals and frozen2D/seed786 AE plus historical response-calibrated z1 readout; no fitting or new response supervision. Both positions-only radius4 and joint radius4/log-stiffness bound0.25, starting pristine. Projected Adam lr0.02, betas(0.9,0.999), eps1e-8, max1200 updates; raw gradients masked for fixed/inactive variables, active stiffness gradient centered, no block-max normalization. Project each proposal onto existing bounds; halve the entire projected displacement up to16 times for geometric feasibility only. If none feasible retain current parameters; Adam moments still advance. Feasible updates may increase ML objective. Retain strict minimum feasible ML score including initial and final update. Early stop after50 consecutive updates without cumulative best improvement >1e-5 against the last patience-reset best; log steps, patience, acceptance scale, stopping reason. All20 ML finals,10 originals,10 signed-permutation controls globally hash before final120-step compression verification; no physical selection or feedback. Same constraints/control seeds123+ID and estimator as original comparison. One model seed, response-selected development cohort with documented calibration/prior-engineering overlap; not unseen reliability or position-prediction R². Compare achieved objective, physical p, executed steps and timing without presuming Adam is better.

Original baseline optimize4675803 stopped on Reid84 initial random-direction gradient check before completefreeze or any newphysics. Preserve study_v1 and traceback. Exact position derivative approximately−2.909e-5 versus float32 FD−2.533e-5 at epsilon.01, relative error.1292. Diagnostic sweep on all10 showed more severe cancellation on52 (random derivative3.816e-6, FD signflip at.01). Changed only numerical probe to the projected gradient direction within each editable block, fixed epsilon.01 and unchanged tolerance.1. All20/20 diagnostic probes pass, worstrelative error0.0005293. Exact scripts/results at reid_positive10/gradient_audit; no model/optimizer/physical feedback modification. Baseline recovery `study_v1_retry` reuses hashed prepared data readonly, preserves exact optimizer recipe and original93 completed-output reuse. Adam uses the same repaired gate. Neither starts from failedattempt edited outputs. All final outcomes including failures retained.


Baseline numerical-check recovery submitted: optimizer `4675877.zeus-master` (4CPUs/4GB/60min), final verifier `4675878.zeus-master` (1CPU/2GB/60min, afterok), mendels_q/free:shared. Dependency manifest SHA256 `5f8ac837119d7b79cca8faec4943271addfeb6e71f7c38d8661834374b04bae6` at `reid_positive10/study_v1_retry/code/dependency_manifest.json`. No optimization recipe change, no new physical result at submission.


Adam comparison submitted: optimize `4675889.zeus-master` (4CPUs/4GB/60min), verify `4675890.zeus-master` (1CPU/2GB/60min, afterok), `mendels_q`/`free:shared`. Immutable dependency manifest SHA256 `7545375110ec2d86dd5a8e812149be645d054220b7669ecdb55cde9d68fecf34` at `reid_positive10/adam_v1/code/dependency_manifest.json`. All40 Adam-study final measurements are new. Real frozen-model smoke on ID84 with2updates perarm passed graph constraints and4/4 exported hashes; both final-update minima retained. Compilation/diff checks pass; smoke harness/completion summaries retained in implementation_checks. This smoke checks implementation, not physical efficacy. Luna assigned both baseline-retry and Adam chains; no final results available at submission.


### Adam positive-Reid10 final verification collected — 2026-09-08

Optimizer4675889 and verifier4675890 completed;40/40 final physical evaluations valid (10originals,20ML,10controls),40/40 design/edit hashes verified. Frozen manifestSHA `1e048f27087d7302b631b2140e173db8374c7d6f24a0b1bb09de870c676751d6`; resultsCSV SHA `d47ae9d814a42f767b30dc23f5f2b607dec06818fac3f7e59951dfaa6482753d`. All20ML improve matched original p; positions4/10negative, joint5/10negative. Joint lower than positions10/10. No final physical feedback to optimizer or selection. OneAEseed786; no model-seed mean/SD estimate. Earlystopping100–128steps; all20arms patience50.

| Reid ID | Original | Positions | Joint |
| --- | --- | --- | --- |
| 93 | +0.381989 | +0.212933 | +0.208034 |
| 84 | +0.145364 | +0.034627 | -0.021575 |
| 96 | +0.071640 | -0.035423 | -0.083945 |
| 97 | +0.180748 | +0.079202 | +0.037481 |
| 52 | +0.278101 | +0.185327 | +0.154308 |
| 59 | +0.163656 | +0.041421 | +0.008403 |
| 57 | +0.021784 | -0.001141 | -0.023149 |
| 53 | +0.090498 | -0.045090 | -0.093093 |
| 2 | +0.224348 | +0.127923 | +0.091918 |
| 74 | +0.037355 | -0.005762 | -0.033035 |

All controls retained in results.csv. Highest-positive original93 remainspositive (+.382→+.208joint); improvedlatentproxy is not uniformly negativephysicalresponse. Cohort response-selected validation/development with previouslydocumented calibration/priorengineeringoverlap; not heldout reliability. This reports finalphysicalengineering endpointp, not autonomous-position or AEreconstructionp-ratioR². User now prioritizes Adam; no additional optimizer experiments launched.


### Overnight joint-Adam matrices predeclared — 2026-09-08

User explicitly requested joint-only hyperparameter sweeps on the same10positiveReid developmentnetworks and5mixedTnetworks pertemperature, then authorized expanded overnight experiments. No change to frozenAE2D/modelseed786 or historical source-specific z1 readouts; no expert supervision, checkpoint selection, or simulator-in-optimization. Everyarm starts pristine. Comparing physicalresults tomorrow is retrospective development recipe assessment, not selecting a simulator-verified winning design and calling it blindMLreliability. Preserve everyarm, control, failure andvalid/total.

Reid matrix: learningrate0.005/0.02/0.08 × zero-mean log-stiffnessbound0.25/1.0 × patience50/150 × feasibilityhandling whole_proposal/mask_blocking_nodes =24jointsettings × same10originals. Radius4 (maxone shortestoriginalincidentbond),1200Adamupdates,defaultbetas/eps, absolute min_delta1e-5, strictminimumfeasibleMLscore inclinitial/final. Mask-mode hypothesis: one blockedgeometry constraint may stop all Adam coordinates; after17wholeproposalhalvingattempts fail, freeze offendingnode positionincrements atcurrentvalues, retain stiffnessproposal, retryup to16maskpasses, resetmasknextupdate. Geometry/box/topology/fixedboundary/pair-distance/bondconstraints identical inbothmodes. NoMLdecrease-requiredacceptance, noLAMMPS duringoptimization. Matched controlsseed123+ID independentlypermute centeredlogstiffness andmovableq, geometricalshrinking only; notfullynormmatched. Reuse existingidenticalwhole/lr.02/bound.25/patience50 Adam10ML+10controls+10originalmeasurements onlyascompletedoutcomes, neverstarts.23newsettings×20finals=460newphysicschecks; globalfreeze validatesall490records (240ML,240controls,10originals) BEFORE ANYnewphysics. Shared4CPU2GB optimizerjobs,1CPU2GB final120stepathermalcompressionchecks. Compare recipe mean/medianphysicalp,negativecount,pairedchange,validcount andsteps; analyze matchedfactor effects ratherthan just minimumobservedwinner. One modelseed and response-selecteddevelopment cohort; noseedSD or unseenreliabilityclaim.

Thermal matrix fixed independently of Reid sweepoutcomes: A(lr.02,bound.25,patience50), B(lr.005,bound.25,patience150), C(lr.02,bound1,patience150), all jointwholeproposal Adam,radius4,max1200,min_delta1e-5. These compare existingrecipe,slower/longer, andwider/longer; jointfactorchanges inB/C are explicit, notisolatedcausalestimates.5networks eachT0.1/1/5/10/20/30 =30originals. Validation hasonly20rows(4/4/3/3/3/3), so retainall20 andfillto5each fromoriginaltrainorder(10additionaldevelopmentrows), noresponseaccess/selection or reservedtest. IDs: .1=[47,44,36,39,13];1=[68,96,70,78,77];5=[140,118,136,109,145];10=[161,191,158,198,151];20=[242,208,221,229,234];30=[268,250,262,265,290]. Cohortmanifest records exactsplits/hashes; training/calibration overlap audit separate. Directthermalframe0 edits through frozen low-TtrainedAE/readout, never correspondinglowTgeometry.30original+90ML+90controls=210globallyfrozendesigns; pairedvelocityseeds786/123/456 ->630thermalfinalchecks. Same previouslydeclaredNEWthermalprotocol: 100000equilsteps,299893xcompressionsteps,.9700107scale,200savedframes,metalunits/mass1e6/dt.001, NoseHooverT/ybarostat. OriginalGTgeneratorremainsunavailable; this is NOT exactGTreproduction. All-framephysicalp fromtwoOLSstrain-versus-frame fitswithintercept andfixedsidegroups; p=-slope_y/slope_x, finite/axialthreshold unchanged. 30pernetwork verificationjobs1CPU2GB4h; strictglobalfreeze beforeall. Report network-levelmeans/thermalSD with3/3seedvalidcounts, all5networks perT, alreadynegativeoriginals separatelyfrompositive→negativeconversions; modelseedSD unavailable. No finalphysicsfeedback, earlystop or restarts. Oneoptimizer4CPU2GB2h afterprepare4CPU2GB20min; no whole-node reservations/hostpins. Collectors andinline notebook plannedforovernightresults; routinewaitingdelegatedLuna.


Thermal30 cohort overlapaudit complete:30/30frame0graphs compared with40declaredAEtraininggraphs and20historicalreadoutcalibrationgraphs;4/30 exactnode-labelledtopology/stiffness matches AEtrain (mixed13/77/145/198),5/30matchreadoutcalibration (47/118/136/161/191). Geometry differs inallmatches. ExactIDs/hashes/method in thermal_adam30/study_v1/training_overlap.json; nonmatchdoesnotruleout relabelledisomorphism. This explicitlylimits unseen-networkclaims; no cohortreplacement or correspondinglowTgeometry used.


### Overnight joint-Adam pipelines submitted — 2026-09-08

Reid24: submissionledger `notebooks/results/reid_joint_sweep/study_v1/submission_status.json` SHA256 `30fef7fabac99532734650a8dc437174c002dbadb3fa70d7dcf84b1be825205e`; frozen dependency manifest `notebooks/results/reid_joint_sweep/study_v1/code/dependency_manifest.json` SHA256 `97bd8d405eb4b14bdc3a3695900337c8e5cf3a4bc31b4c1452a00ea4d5b47929`. Exact per-cell/per-ID jobidentities and dependencies retained inledger.

Thermal30×3: submissionledger `notebooks/results/thermal_adam30/study_v1/submission_status.json` SHA256 `238cb2d7920be739889bc2f74ba7f14946450a254fc3a1c8b5d9d530d1230ac2`; frozen dependency manifest `notebooks/results/thermal_adam30/study_v1/code/dependency_manifest.json` SHA256 `060656ca1911e4d5daa73d541365977423a5d71087ad063588f35052891f66cf`. Exact per-cell/per-ID jobidentities and dependencies retained inledger.

Reid:23newoptimizerjobs4676000–4676024(noncontiguous; exactmappinginledger), globalfreeze `4676025.zeus-master`,23verifiers4676026–4676048, collector `4676049.zeus-master`. 24totalsettingsincludingreusedbaseline;490finalrecords,460newphysics. All16initiallycompletedoptimizercells had no traceback at rootcheck; remainingrunning. Thermalprepare `4676061.zeus-master`, optimize `4676062.zeus-master`,30per-IDverifiers4676063–4676092, collector `4676093.zeus-master`;210designs/630checks. Allthermaljobsdependonglobalfreeze; nomeasurementsusedforoptimization. Sharedresources exactlyaspredeclared.

Implementation validation: Reidwhole+mask one-ID/two-update actualfrozenmodelsmokes pass; mixedT47 three-recipes/two-update smokeexports7/7designs withtemperature,positive/negative200frameOLS andthermalinputgeneration pass. Numericalall30gradientpreflight delegatedread-only. Rootreviewfixed per-kind control separation incollectors, missingpartialjobhandling, actualhash/protocolchecks. Notebook05 executes existingbaselineplot andpendingstates; separateclearlysynthetic/tmpfixture exercisesfull24×10heatmap andsixthermalpanels (3inlinePNGs) successfully. No syntheticvalueswritten toscientificresults.

Automaticreport job `4676102.zeus-master` runsafteranybothcollectors,1CPU2GB20min. It saves inline Editorial notebook `notebooks/network_design/05_joint_adam_sweeps.ipynb` and appends complete/partial source-wise results toindex/engineeringlog; reportcode andnotebook-at-submission hashes at overnight_engineering_report/code/hashes.json. No rootbusywaiting; Luna assignedoperationalmonitoring. No guarantee of completedresults ifjobsfail; failureswillremainvisible.


Thermal30 postlaunch numericalpreflight:60/60 projected-gradientchecks pass (30IDs×spring/position), maximumrelativeerror6.756186726659167e-05 atfixedeps.01, tolerance.1. Exact artifact thermal_adam30/study_v1/preflight_all_gradients.json. No optimization/design changes or simulationcalls.


### Overnight joint-Adam collection — 2026-09-08T21:55:49.842713+00:00

Reid: 490/490 valid finalrecords including explicitlyreused30baseline records; all24predeclaredrecipes reported. ResultsSHA `0b4a61d03fec6d36e96c4e7f11b54063ad9327b67317965692e4131cb1325f09`.

| Recipe | Valid/10 | Negative/10 | Mean physical p | Mean change | Mean steps |
| --- | --- | --- | --- | --- | --- |
| lr0.005_b0.25_p150_mask_blocking_nodes | 10/10 | 5/10 | 0.018804 | -0.140745 | 438.8 |
| lr0.005_b0.25_p150_whole_proposal | 10/10 | 5/10 | 0.023427 | -0.136121 | 415.8 |
| lr0.005_b0.25_p50_mask_blocking_nodes | 10/10 | 5/10 | 0.018994 | -0.140555 | 231.7 |
| lr0.005_b0.25_p50_whole_proposal | 10/10 | 5/10 | 0.023434 | -0.136114 | 218.0 |
| lr0.005_b1_p150_mask_blocking_nodes | 10/10 | 7/10 | -0.044039 | -0.203588 | 531.1 |
| lr0.005_b1_p150_whole_proposal | 10/10 | 7/10 | -0.041846 | -0.201394 | 408.9 |
| lr0.005_b1_p50_mask_blocking_nodes | 10/10 | 7/10 | -0.044030 | -0.203578 | 237.8 |
| lr0.005_b1_p50_whole_proposal | 10/10 | 7/10 | -0.041838 | -0.201386 | 224.1 |
| lr0.02_b0.25_p150_mask_blocking_nodes | 10/10 | 7/10 | 0.001969 | -0.157580 | 1059.7 |
| lr0.02_b0.25_p150_whole_proposal | 10/10 | 5/10 | 0.024531 | -0.135017 | 238.3 |
| lr0.02_b0.25_p50_mask_blocking_nodes | 10/10 | 7/10 | 0.003852 | -0.155696 | 255.1 |
| lr0.02_b0.25_p50_whole_proposal | 10/10 | 5/10 | 0.024535 | -0.135013 | 102.2 |
| lr0.02_b1_p150_mask_blocking_nodes | 10/10 | 7/10 | -0.062550 | -0.222098 | 1025.1 |
| lr0.02_b1_p150_whole_proposal | 10/10 | 7/10 | -0.045512 | -0.205060 | 214.6 |
| lr0.02_b1_p50_mask_blocking_nodes | 10/10 | 7/10 | -0.059057 | -0.218605 | 250.7 |
| lr0.02_b1_p50_whole_proposal | 10/10 | 7/10 | -0.045510 | -0.205059 | 102.3 |
| lr0.08_b0.25_p150_mask_blocking_nodes | 10/10 | 9/10 | -0.094140 | -0.253689 | 655.8 |
| lr0.08_b0.25_p150_whole_proposal | 10/10 | 5/10 | 0.024280 | -0.135269 | 168.4 |
| lr0.08_b0.25_p50_mask_blocking_nodes | 10/10 | 9/10 | -0.095372 | -0.254920 | 507.5 |
| lr0.08_b0.25_p50_whole_proposal | 10/10 | 5/10 | 0.024280 | -0.135269 | 68.4 |
| lr0.08_b1_p150_mask_blocking_nodes | 10/10 | 8/10 | -0.122526 | -0.282075 | 851.4 |
| lr0.08_b1_p150_whole_proposal | 10/10 | 7/10 | -0.048195 | -0.207744 | 169.9 |
| lr0.08_b1_p50_mask_blocking_nodes | 10/10 | 8/10 | -0.122549 | -0.282097 | 708.0 |
| lr0.08_b1_p50_whole_proposal | 10/10 | 7/10 | -0.048195 | -0.207744 | 69.9 |

Thermal: 630/630 valid finalchecks; observed 630, missing 0. ResultsSHA `d6859016c4bb676af167bc1114d35f8a891501b5a92aab58c914e8786d3ae61e`. Per-ID/per-recipe thermal-seedmeans/SD andvalid/total in thermal_summary.csv.

| T | Recipe | Networks with3/3valid | Mean of network p means | Negative network means | Positive→negative network means |
| --- | --- | --- | --- | --- | --- |
| 0.1 | A | 5/5 | -0.265950 | 4/5 | 2/3 |
| 0.1 | B | 5/5 | -0.262401 | 4/5 | 2/3 |
| 0.1 | C | 5/5 | -0.272733 | 4/5 | 2/3 |
| 1 | A | 5/5 | -0.084541 | 3/5 | 2/4 |
| 1 | B | 5/5 | -0.077722 | 3/5 | 2/4 |
| 1 | C | 5/5 | -0.079653 | 3/5 | 2/4 |
| 5 | A | 5/5 | -0.271839 | 3/5 | 0/2 |
| 5 | B | 5/5 | -0.267201 | 3/5 | 0/2 |
| 5 | C | 5/5 | -0.258963 | 3/5 | 0/2 |
| 10 | A | 5/5 | -0.168689 | 3/5 | 1/3 |
| 10 | B | 5/5 | -0.166363 | 3/5 | 1/3 |
| 10 | C | 5/5 | -0.146384 | 3/5 | 1/3 |
| 20 | A | 5/5 | -0.386252 | 5/5 | 1/1 |
| 20 | B | 5/5 | -0.384249 | 5/5 | 1/1 |
| 20 | C | 5/5 | -0.346581 | 5/5 | 1/1 |
| 30 | A | 5/5 | -0.401809 | 4/5 | 1/2 |
| 30 | B | 5/5 | -0.394691 | 4/5 | 1/2 |
| 30 | C | 5/5 | -0.340059 | 4/5 | 1/2 |

These are retrospective development comparisons on onefrozen2DAE/modelseed786 with historicalresponsecalibratedz1 readouts, not autonomouspositionp-ratioR² or heldoutreliability. Thermalspread isvelocity-seedSD, notmodelseedSD; identical separatelydeclarednewthermalprotocol, notGTgeneratorreplay. Thermalcohort20val+10train,4/30AEtrainingtopology/stiffnessmatches and5/30readoutcalibrationmatches; geometrydiffers. Allphysicalfailures/controls retained, no physicalfeedback duringoptimization orfinal-designselection. Notebook05 savedwithinlineEditorialplots.


### Morning interpretation and inline-plot repair — 2026-09-09

Both sweeps complete: Reid490/490validrecords (30reusedbaseline,460newchecks);thermal630/630validnewchecks. BestReidconversioncount amongpredeclaredrecipes: lr.08,bound.25,patience50,maskblockingnodes ->9/10negative,meanp−.0953715 (originalmean+.1595483), versusbaseline5/10,mean+.0245348. Bound1sameotherparameters haslowestmean−.122549 but8/10negative;thesearedifferentdevelopmentobjectives, notoneunambiguouswinner. ID93 remains+0.034060 in9/10recipe; ID52onlyslightlynegativeapproximately−.001, so conversioncountisnotallstronglyauxetic. Mainfactorpattern: blockingnodemask enableslargeLR; longerpatienceoftenaddsstepswithoutmaterialphysicalimprovement. Do notchooseindividualphysicallybestdesigns andclaimblindMLselection.

ThermalAandB eachlowernetworkmeanp30/30;C29/30. Eachconverts7/15initiallypositivenetworkmeans; alreadynegative15originalsarenotconversions. PerTconversioncounts .1:2/3,1:2/4,5:0/2,10:1/3,20:1/1,30:1/2. Allnetworkmeanestimates3/3validthermalvelocityseeds;onefrozenmodelseed. Node-labeledtopologyoverlap andnewthermalprotocol limitationsremainunchanged.

Overnight reportactuallysaved0inlinePNGs becausePBSforcedAgg. Correctednotebook05 with explicitinlinebackend andreran:3inlinePNGs nowpersist (completedbaseline,24×10Reidheatmap,sixthermalpanels), exactnewnotebookhash in overnight_engineering_report/inline_plot_repair.json. Originalreportcompletionpreserved;scientificCSVresults unchanged.


### Compact Adam presentation and frozen trajectory replay — 2026-09-09

User explicitly requests replacing engineeringnotebooks01–05 withonecompactAdam-only presentation: all10Reid and30mixedT before/afterstatistics, nooptimizerorpositions-onlycomparisons, severalactualtrajectoryGIFs. DisplaysameglobalReidrecipe lr.08/bound.25/patience50/mask for all10, thermalrecipeA for all30. Recipechoice isretrospectivedevelopment, notblindselection. Keepallcohortoutcomesincludingnonconversions andallhistoricalresult/log/provenanceartifacts.

FiveReidGIFs arefirstfivecohortIDs93/84/96/97/52, includeshardpositive93 andbarelynegative52. Endpointevaluationssavedonlyinitial/finaldumps; rerunexactfrozenoriginal+finalgraphsunderunchanged120incrementcompression (.9700107scale) with121physicalframedumps. Freezeinputhashes first, requireendpointparity1e-6; nooptimization,edit,calibration,parameteradjustmentorwinnerselection. Preserveeveryreplay/failure. TwoexistingthermalGIFsusefixedseed786, recipeA, lowestIDpositive-to-negativemeanexampleat20K(234)and30K(262), explicitlyillustrationsselectedforpresentation; full30statsremain. Thermalsourcesalreadyhave200actualframes; no newthermalsimulations. SevenGIFs4.000seconds each, allactual121/200frames, periodicbondrendering,fixedmatchedaxes,nointerpolationormotionexaggeration. Exactsource/graph/trajectory/helper/LMP/codehashes andPBSjobsretainedunderadam_showcase.


Adam showcase trajectory jobs completed: Reid93/84/96/97/52 jobs4676271–4676275, existingthermalGIF renderjobs4676276–4676277, collection4676278. All10/10frozenReidreplayendpoints match priorphysicalresults withmaxabsoluteerror5.551115123125783e-17;121/121frames each. BoththermalGIFsourcesretain200/200frames. All7renderedGIFs use4.000seconds. Initialcomputehost qsub wrapperreturnedexplanatorytextwithzeroexitstatus, nowpreserved as submission_rejected_compute_host.json; job-IDregexvalidationadded andactualjobswere submittedthroughSSHloginserver. No automaticapprovalrejection or scientificfailure; no duplicateLAMMPS jobs fromrejectedattempt.

User-requestedengineeringnotebooks01–05 deletedandreplacedwith01_adam_engineering.ipynb andsmallread-onlypresentationhelper. Currentdocslinksupdated;historicalresultdirectories/logs/recipes retained. Compactstatisticsincludeall10Reid/all30thermalnetworks, positive→negative denominators10/15 and3-seedthermalmeans/SD. AllReidnonconversionsremainvisible. Notebookhasonepairedstatisticsfigureand7embeddedGIFs, nooptimizer/positions-onlycomparison. GIFpalette/resolutioncompactionchangesonlypresentation, preservesphysicalframesand4splayback. Finalasset/nbhashes capturedinshowcasecompletionmetadata.


### Repository organization and single-network engineering verification — 2026-09-09

Active code is now grouped under `src/lss/dynamics/` (AE/propagator architectures, training, post-fit evaluation and analysis) and `src/lss/engineering/` (frozen model loading, geometric edits, joint Adam, final verification and animation). Retired CV/full-space, peptide, Hessian, matched-GNN and older inverse-design implementations moved to `src/lss/past_experiments/`. Small legacy import aliases preserve historical checkpoint loading. Notebook groups are `notebooks/dynamics/`, `notebooks/engineering/`, and `notebooks/past_experiments/`; dated logs and frozen result snapshots retain their historical paths. See `docs/project_structure.md`.

The shared propagator training default was corrected from response-R² selection to validation loss. Cache version 4 includes the default checkpoint metric so old implicit response-selected caches cannot match the new default. Existing explicitly configured historical recipes and frozen snapshots are unchanged. The full runnable suite passed 64 tests and six subtests; three tests depending on an absent external historical script were archived with their source and explanation, while the independent old-model test remains runnable.

`notebooks/engineering/02_engineer_one_network.ipynb` executes pristine Reid 84 through the local frozen AE/readout, joint Adam, saved final graph hashes, final-only athermal LAMMPS compression, and a comparison GIF. This is a known development-case refactor verification, not a new held-out reliability experiment. Recipe: learning rate 0.08, log-stiffness bound 0.25, patience 50, maximum 1200 steps, min_delta 1e-5, position radius 4, blocking-node masking; strict lowest feasible ML score including the original. The frozen model/readout comes from `reid_positive10/study_v1/prepared/reid/prepare/prepared.pt`; the source is raw `data/reid_200_frames.pt` frame zero. Optimization stopped at 594 steps with best calibrated ML score -1.0305200815200806. The downstream calibrated latent score is not an autonomous prediction of positions.

Run: `runs/engineering/reid84_known_case_20260909T065036Z`. Both declared final-only checks completed locally, with no PBS job: physical p-ratio original +0.14536385489933665, optimized -0.1892959352030621, 2/2 valid designs, 121/121 actual frames each, retained-frame versus separate endpoint difference zero. Protocol: 120 x-compression increments to scale 0.9700106999999999 with y box relaxation and the established side-displacement endpoint estimator. No thermal velocity seeds apply to this athermal check; one known network and one frozen model, so no seed-SD or unseen-network claim. Original and optimized graph hashes, dataset/bundle/source hashes, LAMMPS binary identity, protocol, logs and trajectory hashes are in the run artifacts. No simulation output affected optimizer acceptance, stopping or design selection.

The notebook embeds the optimization plot, before/after table and all-frame GIF. The GIF is also saved beside it in `notebooks/engineering/Engineer one Reid network/`; 640×336, 64 colors, 121 frames, 4,000 ms. The existing cohort notebook and all seven GIFs remain together under `notebooks/engineering/`, including the full Reid and mixed-temperature cohort statistics.

Comparison with the earlier cohort CSV is approximate, not bit-for-bit full-run parity: historical Reid 84 used 555 Adam steps, predicted score -1.0304474830627441 and physical p-ratio -0.1890635266367446. The reorganized end-to-end run used 594 steps and physical p-ratio -0.1892959352030621, a difference of -0.0002324085663174824; original p-ratios agree within 5.6e-17. The separate two-step learning-rate-0.02 extraction test is exact. The full-run discrepancy is retained rather than tuning against LAMMPS to eliminate it.
The notebook fixes Torch CPU threads to 1; the historical sweep runner fixed them to 4 (`hpc/experiments/reid_joint_sweep/run.py`). This is a concrete execution-setting difference and a possible source of floating-point optimizer divergence; causality has not been established. No physical result was used to retune the recipe.

Final notebook execution and persistence audit: the first 594-step draft did not save raw history/edits; an ML-only recovery failed exact graph parity and is recorded as a failure, not attached as the original history. An earlier background kernel retry was subsequently found complete as `runs/engineering/reid84_known_case_20260909T065259Z`; it is a separate full known-case run and is retained. Root executed the final notebook as `runs/engineering/reid84_known_case_20260909T070419Z` after adding history/edits persistence before verification. These two updated executions match byte-for-byte for history.csv and edits.pt, both stop at 565 steps with frozen ML score -1.0302908420562744, and both physically verify original +0.14536385489933665 → optimized -0.18743888736952807. The final notebook and adjacent GIF show this latest result, not the earlier draft. All three original/final pairs are retained: 6/6 valid physical checks, 121 frames each; repeated checks of one known network are not six independent engineered examples. No recipe was retuned from physical results.

All three runs now have hash-verified source snapshots. The final two preserve history and edits with hashes in the pre-verification frozen recipe. The initial kernel socket-permission failure, missing first-draft history, failed exact recovery, and interrupted duplicate ML-only recovery remain documented. Final execution request, notebook source, launcher, all-run metrics and notebook/GIF hashes are under `notebooks/results/engineering_workflow/`. Final checks: four executed notebook code cells, no error outputs, GIF 640×336 / 121 frames / 4,000 ms, exact current-run history/edit persistence, matching current-run repeats.


### Documentation and current-import cleanup — 2026-09-09

Current documentation now starts at `docs/README.md`; superseded plans, audits and historical validation moved to `docs/past_experiments/`. Engineering-goal instructions and dated scientific evidence are preserved. Log references were updated to relocated documents without changing findings.

Removed runtime module aliases (`lss.latent`, `lss.models`, retired top-level modules), the dynamics model re-export facade, legacy Box-module injection, unused plotting/geometry aliases, the no-op reference-context switch and ignored stiffness-exponent argument. Current callers import concrete dynamics or explicit past-experiment modules.

Converted a separate engineering working bundle to `models/engineering/reid_frozen_ae.pt` with `tools/migrations/checkpoint_imports.py`; historical source remains unchanged. Source SHA256 b137ccfce3991d43fff5a7a57c271f0eb87327d83028d8fb834662e6d3e754ff; converted SHA256 404dd51f938a0cd358714e2a72569d17a4fba5e9d131be2cf1d087407604024e. Only pickle import references changed; other ZIP members/tensor storage were preserved. Conversion manifest includes the tool hash and all rewritten references. Engineering notebook setup now points to this working copy, while historical outputs and manifests remain untouched. All six raw dataset pickle inventories already used current types, so data were not converted.

Validation: 69 tests passed. Converted-model Reid 84 check (two joint Adam steps, learning rate .02, bound .25, one CPU thread, remaining optimizer defaults unchanged) exactly reproduced initial score .043594829738140106 and final score .007926616817712784 without loading legacy modules. The score is the existing calibrated downstream proxy, not a physical or autonomous position prediction. `models/engineering/validation.json` records the check. No new training, LAMMPS verification, p-ratio evaluation, split change or final-test use.


### Interior spring crossings in the Adam Reid showcase — 2026-09-09

User reported edges lying over one another inside engineered networks. Read-only audit of all10 saved original/optimized Reid design pairs for `lr0.08_b0.25_p50_mask_blocking_nodes` confirms proper interior crossings introduced by position optimization: original0/10 designs with crossings, optimized10/10. Crossing pair counts by ID:2=40,52=32,53=39,57=16,59=38,74=30,84=66,93=53,96=30,97=33. These are present in saved designs before LAMMPS; the audit excludes shared-node joints and wrapping edges, so it is independent of periodic rendering. It is conservative, omitting collinear overlaps, near contacts and periodic-edge intersections. No mixed-T or other-run validity claim follows.

The current geometry checks enforce length bounds, pairwise node separation and boundary memberships but omit spring–spring intersections. The reported physical p-ratios remain unchanged, but all10 audited optimized designs fail the newly explicit planar no-crossing requirement. Added that requirement to docs/research/engineering_goal.md and a concise failure annotation to engineering notebook01 without executing it. No optimizer implementation, frozen historical artifact, selection rule, simulation or notebook output was regenerated. A corrected constrained study must have a new frozen recipe and remain ML-only; geometric feasibility checks do not require LAMMPS.

Exact graph paths/hashes, crossing node-index pairs, counts, audit code and four passing analytic geometry checks are under notebooks/results/engineering_geometry_audit/. No images inspected or new jobs submitted.


### Planar joint-Adam rerun, prospectively declared — 2026-09-09

User authorized re-optimizing the same10 Reid and30 mixed-temperature networks with crossing prevention, followed by GIFs. Start from their original physical frame-zero networks, never the prior engineered graphs or matched low-T counterparts. Retain frozen model seed786 and historical calibrated z1 readouts; these scores are downstream response-calibrated proxies, not autonomous position predictions. Reid uses lr0.08/bound0.25/patience50; mixed-T uses arm-A lr0.02/bound0.25/patience50. Both: joint raw-gradient Adam, max1200steps, min_delta1e-5, radius4, unchanged topology/box/boundary nodes and strict lowest feasible frozen-ML score. Blocking-node masking is retained for Reid and explicitly added to the thermal arm-A hyperparameters to handle geometric obstructions. No physical-response-based stopping, editing, restarts or selection.

New PlanarConstraints checks all neighboring periodic images, proper intersections, nonincident contacts, and collinear overlaps while permitting ordinary shared-node joints. Accepted states require pair clearance min(0.05×median original spring length,0.5×original pair clearance), with a numerical tolerance floor. Analytic orientation roots detect contacts during the full linear interpolation from the previous accepted state, so an Adam move cannot jump through another spring and emerge crossing-free. Fixed periodic bond images and noncollapse are also enforced. Twelve geometry tests cover these cases, including a sampled independent orientation oracle. Full suite passed81tests and6subtests. A3-step Reid84 smoke preserved zero periodic contacts while reducing the frozen proxy0.04359483→−0.21449578; no LAMMPS was run for that smoke.

Freeze every final graph and all40 outcomes before final-only verification. Reid retains its120-increment athermal compression protocol; thermal retains the separately declared finite-T protocol,3paired Maxwell velocity seeds786/123/456 and200frames, with p-ratio from minus the transverse/axial strain-vs-frame OLS slope ratio. This is the existing declared thermal protocol, not a recovered original dataset generator. Every final physical trajectory will be audited for contacts; contact failures remain failures even if p-ratio is negative and cannot feed back into optimization. Save all40 comparison GIFs, including failures when trajectories exist, for4seconds in notebooks/engineering/Planar Adam engineering/. Display IDs are fixed before physical results: Reid93/84/96/97/52; thermal47/68/140/161/242/268. Notebook03 is a plotting/view layer over saved results; do not execute notebooks or inspect rendered images.

Exact cohorts, model migrations/tensor checks, frozen code/recipes, geometry audit, submissions, failures and results live under notebooks/results/planar_engineering/study_v1 and hpc/experiments/planar_engineering. Optimization uses shared mendels_q without host pins. Initial test import failed when MetaForge/src was missing from PYTHONPATH; adding the required auxetic dependency resolved it, and the full suite passed. No scientific recipe was selected by this environment repair.

### User-cancelled slow cases and released final verification — 2026-09-09

At the user's request, cancelled unfinished mixedT_thermal_armA indices36 and268 (optimizationjobs4677343/4677366), without using physical verification outcomes. Preserved them as cancelled_by_user in the original40-case manifest; retained all10Reid+28thermal alreadyfrozen designs unchanged. Brieflyheldglobalfreeze4677371 whilewriting cancellationrecords, thenreleased; gatecompleted with40/40recorded outcomes,38frozen+2cancelled. Cancelledtheir pendingfinaljobs4677385/4677408; originalcollector4677413 was alreadyfinished/dependency-cancelled whenqdelreporteditfinished. Replacementcollector4677469 dependsafteranythe38retainedfinaljobs. Noresponse-based edits or selection; no rerunning cancelled optimizations. Exactrecords:study_v1/user_cancellation.json,revised_collection_submission.json,global_frozen_outcomes.json. Notebook03_planar_adam_engineering.ipynb added asunexecuted cached-results/GIF view; fixeddisplayIDs retained,including cancelled268 withunavailablelabel.

### Interim notebook data publication — 2026-09-09

UserhitFileNotFoundErrorforsummary.csv becausefinalcollector4677469stillawaitsverification/GIFchains. Addedcollect_progress.py producingreal40-row summary.csv andcollection_progress.json withoutwritingcollection_completed.json orchangingfrozenverificationcode. Notebook03explicitlylabelsprogresssnapshot andpendingcases; no placeholderphysicalmetrics. Snapshot:10Reidtrajectory_crossing;thermal1completed,5trajectory_crossing,22verification_pending,2cancelled;14GIFrecords. Theseareinterimcountsfromconcurrentjobs,notfinalperformance; crossingsdetectedduringfinalphysicsdespitenocrossinginitialdesignconstraint. Fullseedcountsrequiredformeans. Localvenvpandasread40rowsandnotebooksyntaxpassed; didnotexecute/rendernotebook. Automaticfinalcollectorremainsqueuedandwillreplaceprogresssummary.

### Visual versus detected contacts: focused check — 2026-09-09

UserobservedGIFslookcrossing-free. Reviewedrenderer/verifierperiodicgeometry; bothusecurrentboxminimum-imagesegments. RootindependentlytestedReid93optimizedphysicaltrajectory withlongdouble signedorientations, excluding sharednodes: edges18–32 and33–47 strictlyintersect atframe59 and120, inthesamecell. Firstintersectionfractionsonedges0.999904046/0.718199636,only9.54648e-5physicalunitsfromnode32; final0.897578461/0.646460215,0.1022504unitsfromnode32(boxwidth14.58215),roughly2pixelsinthefullGIFpanel. This explainswhythefirstcontactishiddenbyanodemarker andconfirmsoneactualcrossingcase,notall35flags. Originalcheckerframe59has3nonsharedflags/frame120has16nonsharedflags. Evidenceandtrajectoryhash:study_v1/flag_audit/reid93_independent_confirmation.json. Nofigureinspection,newphysics,designchanges,ormetricchanges. Terra's initialbrute-forceauditwasterminatedforcost; nofullcohortindependentconfirmationclaimed.


### One-network AE: signed lower-p stiffness gradients — 2026-10-02

Frozen low-T one-network-per-family AE seed456 (two trajectories total), original
stiffness81, endpoint p=+.048694. Calibrate initial-latent PC1 on IDs40–79;
score IDs80–119, physical fixed-side frame499 endpoint at200MD cadence.
PBS4724036 exit0. Proxy R² .90147 calibration/.71173 evaluation (40/40 each),
but target proxy−.08606; this is a downstream directional proxy only.
All517/517 w=KL0 gradients favor stiffening. Top feasible pairs91–92,158–172,
145–158,177–178 increased byΔw=.01 lower the re-encoded proxy by.00046749;
all six declared budgets retained, parity and finite-difference checks pass.
No physical verification or autonomous forecast. Exact protocol, gradient signs,
edit sizes, hashes, job/failure records and results:
`notebooks/results/mini_temperature200_lower_p_direction_one_network/`;
visual workflow: `notebooks/engineering/12_lower_p_latent_direction.ipynb`.


### LAMMPS verification of the one-network-AE direction — 2026-10-02

Stiffness81, frozen AE seed456; original versus same four-edge Δw=.01 and
user-requested .05, original low-T1e-7 thermal seed904379, frame499/99,800MD.
PBS4724915 physical runs succeeded but scorer box-shape failure required
postprocessing recovery. PBS4724928 retained both original designs and added
separately frozen .05;17-digit output resolved coordinate-rounding uncertainty.
High-precision physical endpoint p: .04867769724 original, .04867456395 at.01,
.04871688385 at.05;3/3 valid designs,500/500 frames and periodic-planarity checks
each. Small step changes p by−3.13e-6; larger step increases it by3.92e-5.
Separate boundary/box strain-fit p30–499 increases for both steps. Thus larger
model-directed edits did not establish a useful physical direction. All selection
used the frozen ML proxy; .05 is explicitly an adaptive user-requested follow-up.
Single network/model seed/thermal seed; no full-gradient or random-control test.
Exact estimators, designs, hashes, failures and results are in
`notebooks/results/mini_temperature200_lower_p_direction_one_network/physical_v1/`.


### Weak-spring ranking audit collected; restoration test declared — 2026-10-04

Audit4722095 completed all20 weak-pool networks among40 stiffness_low IDs80–119.
AE40 seed123, observed original frames1/5/10/20/50: dw top4 median weak fraction
.25 versus median graph baseline.22356;13/20 above their own baseline, median
within-network enrichment1.05956. This is modest representation sensitivity,
not physical importance. All gradients/provenance remain in
`mini_temperature200_along_weak_audit/`;20/40 networks have no weak pool.

User-requested restoration development test uses only stiffness_low: IDs100/119/86,
the three lowest recorded original endpoint p among eligible IDs80–119 (weak
counts81/91/120). ID119 was previously engineered; cohort is response-selected,
not independent confirmation. Restore exactly four original w=KL0<=.01 springs
to K=1/L0. Three declared rankings: AE40 observed-motion |dscalar/dw|(1-w),
seed456 initial calibrated-p signed gradient times(1-w), and exact individual
full-restoration proxy change. The latter two reuse the frozen one-network-per-
family AE and historical IDs40–79 PC/OLS readout, not position prediction.
Compare20 uniform random weak four-subsets per network, seed20261004+ID, plus
originals:72 condition rows before deduplication. All conditions reported.
Original lowT1e-7 thermal scripts/seeds,20,000 equilibration steps,500frames at200MD,
17-digit dumps. Primary fixed-side normalized strain-fit p30–499; historical
endpoint499 and box fit are separate secondary metrics. Audit all500frames.
Each method's declared criterion: positive effects and >95% random effects on
all3 networks, mean advantage over random means>=.01, all comparisons valid.
Protocol frozen before preparation/physics; exact designs will freeze before
LAMMPS, which cannot alter selection. No new notebooks/training/final-test use.
Artifacts `mini_temperature200_weak_restoration/`; protocol SHA256
`46685a9e87c31948c339042ba7f7a5e2d3b788b5f52f942b6503c1d517b911ab`.

Before preparation/physics, added fourth predeclared arm: absolute initial proxy
gradient times(1-w), testing importance independently of its sign. This matters
if all signed derivatives favor decreasing p on restoration. Same controls,
75condition rows before deduplication; original declaration preserved as
`protocol_initial_declaration.json`. Final pre-preparation protocol SHA256
`be6782c4344874149da85c016892d8dec8295a707c438ba49694972c51666289`.

User-requested pre-preparation amendment adds frozen AE20 seed123 (joint_low),
with matching signed/absolute initial gradients and exact finite-restoration
rankings. Its downstream PC1/OLS readout uses original stiffness IDs40–79 only;
no AE training, response-based checkpoint choice, or autonomous prediction.
Seven ML arms plus20 shared random controls and baseline per network gives84
condition rows before deduplication. Model seed and training count differ,
so this is a model comparison, not isolated evidence for training-count effects.
Earlier protocol versions preserved; amended protocol SHA256
`35acab3f3621226dd576126f312a156e27c6ed8789b4c015b417dfee3d184f08`. No preparation or physical outcomes preceded the amendment.

Preparation completed:84 conditions deduplicated to81 physical designs;18/18
FP64 gradient checks pass (max relative error7.72e-8). Independent token audit
confirms exactly four weak K restorations per edited design and no other graph
change. AE20 signed selections predict positive proxy changes on3/3 originals;
one-network seed456 proxy predicts negative changes for all its selections.
PBS4728941 submitted shared8CPU/16GB mendels_q,1h cap. Final-design manifest SHA
`3d91df0a4e2aa8340fb6d365dd2d5143648b2b5d5b1b52cdac01d59769bc7436`.
No physical results yet. Pre-physics original-association diagnostic (40/40)
finds seed456 proxy/meanK r=-.99053; proxy/p r=.86906 becomes partial r=-.27796
controlling meanK. This supports an aggregate-stiffness confounding hypothesis,
not identified causality; no model or edit was changed from this diagnostic.

Before inspecting physical p outcomes (41/81 parent runs completed, validity
counts only), declared AE20 full-latent follow-up. Original-calibration PC1/OLS
R²=.15739; using both centered latent coordinates gives full2D OLS R²=.47904
(40/40 each). Freeze this full2D downstream readout and repeat signed/absolute/
finite-restoration ranking, same3originals and20parent random controls/network.
Nine target conditions maximum; identical parent designs may reuse their exact
verification. No AE training, physical-feedback selection, or hidden winner.
Parent frozen study unchanged and fully reported. Follow-up protocol SHA256
`0f1cda03bfee298c93b145c620c44f2cdeeaef904ead6933964b7d3f77fcc69a`,
artifacts `mini_temperature200_weak_restoration/ae20_full_latent_followup/`.

Main restoration verification4728941 completed exit0:81/81 unique designs,
84/84 conditions,40,500/40,500 geometry frames valid. Wall7:12,CPU46:46,
peak1,245,780KB. Three baseline replays pass; independent raw-dump/OLS audit
of21/21 unique baseline/ML designs agrees within3.52e-14 (10,500frames).
Original fitted p30–499 for100/119/86:−.504901/−.423965/−.323807.
Random mean increases:.05649/.03402/.02963 (20/20 controls each).
Counts of random effects beaten by each target, in that same network order:
along-motion2/12/2; one-network signed16/0/6, absolute14/16/8, finite16/0/6;
AE20 signed16/3/4, absolute7/9/19, finite13/3/15 (denominator20 each).
All7 methods miss the declared three-network criterion. Mean advantages over
random means respectively−.03114/+.00101/+.01952/+.00296/+.00859/−.00572/+.00512
for along/one-signed/one-absolute/one-finite/20-signed/20-absolute/20-finite.
Large restorations change physical p substantially, but sensitivity ranking
superiority remains unestablished. Full per-design metrics and failures (none)
are in `physical_results.csv`, `summary.json`, and independent audit artifacts.

After inspecting these main outcomes, declared a separate autonomous-response
follow-up: frozen AE20+deltaMLP seed123, original-frame0 only, differentiate
physical decoded boundary strain-fit p30–499 through initial latent, static
propagator context and decoder reference context to K. Two rankings (signed
and absolute derivative times restoration delta), same three originals and
parent random controls, six target conditions maximum. Single fixed ranking,
no physical feedback in optimization. Existing frozen held-out source-wise
endpoint499 R² is AE reconstruction .93725 and autonomous .75593 (40/40 each),
so future-position prediction is a justified alternative to the latent proxy;
these scores do not establish intervention reliability. Full-latent follow-up
remains separately reported. Autonomous protocol SHA256
`c2a2e63c83f31dbba906e1e4c36ee3c5419c4a96e9f97425b5d8a7902259b76b`,
artifacts `mini_temperature200_weak_restoration/autonomous_followup/`.

Full-latent follow-up4728948 completed exit0:9/9 new designs and72/72 combined
conditions valid (63 parent baselines/controls reused). Wall1:53,CPU5:11,
peak851,328KB; fixed-design SHA256
`6c7e98f10a93cb28bd80423e713a7660803fbe260b90f4272c0a20d1acd41c8b`.
All3 methods raise physical fitted p on3/3; none meets the declared criterion.
Random effects beaten (100/119/86,out of20):full-signed8/11/3,
full-absolute6/18/20,full-finite8/9/8. Mean advantages−.01901/+.01199/−.01130.
For86, full-absolute pairs(46,62),(48,62),(61,76),(63,78) yield Δp+.081468
versus random mean+.029629 (SD.019731),20/20 beaten, nominal rank-tail1/21.
This is an exploratory example amid multiple tested methods, not independent
ranking reliability. Its frozen proxy predicted Δp−.100206, opposite physical
sign: importance magnitude and signed response prediction remain distinct.
All9 finite-difference checks passed (max relative error7.94e-8).

Autonomous follow-up4729087 completed exit0:5/5 new designs,69/69 combined
conditions valid (63 parent baselines/controls reused);4CPU/8GB shared,
wall1:26,CPU2:30,peak809,136KB. Frozen design manifest SHA256
`246be7522925453e3fbca36a6ecb5e459c9815ad376654be381869770defc8e5`.
Same stiffness_low originals100/119/86, AE20+deltaMLP seed123, paired thermal
seeds904398/904417/904384 and random seeds20261104/20261123/20261090.
Canonical FP32 predicted-position parity exact on3/3;9/9 FP64 derivative
checks pass (max relative error1.13e-7). Preparation peak18.52GiB; future
preparation needs at least24GiB. Four pre-design attempts failed/stopped for
missing torch, missing PyG, unnecessary full-data loading, and nested recipe
lookup; exact attempts/interpreter/code preserved in runtime_versions.json.
No physical failures. Original stiffness IDs80–119 frozen-checkpoint p R²
with normalized boundary strain fits30–499: AE reconstruction .92105,
autonomous .75432 (40/40 each, seed123 only); endpoint499 scores remain
separately .93725/.75593. These are original-response, not intervention scores.

Autonomous signed target Δp for100/119/86:+.051487/+.039562/−.004964;
absolute:−.000553/+.092867/−.004964.
Random effects beaten respectively12/12/1 and4/20/1 of20 each;
mean advantages over random means−.011349/−.010928. Neither arm meets
the declared criterion. For119, absolute ranking pairs(3,4),(23,24),(24,34),
(36,45) produce fitted p−.423965→−.331099 versus random mean Δp+.034017;
20/20 beaten, nominal tail1/21. As with the full-latent86 example, this is
exploratory among multiple methods, not independent confirmation.

Combined results:12 methods,36/36 network–method comparisons,95/95 distinct
physical runs and47,500/47,500 geometry frames valid;99 unique logical
conditions after shared-control reuse. No method meets the full declared
three-network criterion. Large restorations produce material physical changes
and two network–method examples exceed all20 controls, but gradient ranking
and response direction are not reliable across this development cohort.
Correct differentiation, original-response R² and prior distributed optimization
success do not establish useful sparse intervention gradients. Preserve all
outcomes; do not select a different method per network as a validated policy.
Combined CSV/JSON and independent hash/count/arithmetic review are under
`mini_temperature200_weak_restoration/`; CSV SHA256
`7f543d82c57b24c38b6e1f523eafd2ed8b3e9cade5b4af95c17cce952a59ec31`.

### Initial latent-vector influence restoration declared — 2026-10-04

User requests p-readout-free importance: originals stiffness_low100/119/86,
same weak w<=.01 pool, restore top4 to w=1 (K=1/L0). Frozen AE20 seed123
and AE1-per-family seed456 each use two rankings: full vector Jacobian norm
||dz0/dw_e||(1-w_e), and exact single-restoration ||z0(edited)-z0(original)||.
Raw Euclidean latent norm at frame0; no p readout, response direction, training,
propagator or later-frame inputs. Twelve target conditions, same20random
controls/original and paired thermal seeds from parent; reuse exact duplicate
designs only. Same fitted p30–499,500frame geometry audit and per-arm success
criterion. Adaptive development cohort after prior results, not confirmation.
Freeze all model-selected designs before final LAMMPS; report all outcomes.
Artifacts `mini_temperature200_weak_restoration/latent_norm_followup/`;
protocol SHA256 `c210f1df4caac42acb3b47d6de59126148f07456d33d91043cf44aeecb7aec54`.

Latent-vector preparation completed:12 target conditions,10 exact parent
design reuses,2 new designs (AE20 finite-restoration norm on119/86).
All36 component finite-difference checks pass, max vector relative error
7.71e-8; independent584score/12ranking audit passes. Exact-zero counts0/0/0;
weak pools81/91/120. New inputs alter exactly four weak K tokens each and
retain parent scripts byte-for-byte. Preparation10.56s,peak762,260KiB.
Frozen design SHA256
`82e4e6a0827bd84a4dece69cc80b18ff307560b4f55467cfdeb0ca268cedb503`.
PBS4729358 submitted mendels_q4CPU/8GB,free:shared,30min cap; no results yet.

Latent-vector verification4729358 completed exit0:2/2 new designs,75/75
conditions and12/12 network–arm comparisons valid;63/63 reused baselines/
controls. New geometry1,000/1,000frames valid. Wall1:05,CPU1:26,
peak762,900KB. Independent raw-dump/OLS checks exactly reproduce both new
primary fits. No preparation or physical failures. All4arms raise p on3/3.
In network order100/119/86, AE20 Jacobian-norm Δp=.011489/.027615/.063862,
beating7/9/19 of20 random controls; mean advantage−.005722. AE20 exact
finite latent displacement Δp=.011489/.059228/.052580, beating7/16/17;
mean advantage+.001055. One-network Jacobian and finite norms select identical
sets, Δp=.093919/.057600/.027179, beating14/16/8; mean advantage+.019522.
No arm meets the declared three-network criterion; each full-restoration-norm
model beats the random mean on2/3 originals. This is mixed development
evidence for latent influence as physical importance, not reliable ranking.
AE20 finite new119 p−.423965→−.364737,86−.323807→−.271227.
Post-freeze descriptive sensitivity geometry: AE1 weak-edge Jacobian columns
have>99.99% squared norm in one singular direction; AE20 has92.7–94.7%.
This helps explain repeated selections, without establishing causal relevance.
All scores,displacements,selections,reuses,checks and provenance are in
`latent_norm_followup/`; physical_results.csv SHA256 `f7ff387ac736a44ad2083b6ca5188ea5d56a78ce554e3701adee63422b0312ab`.
Previous combined12method artifacts remain unchanged; this follow-up is separate.

### Broad latent-influence restoration: completed — 2026-10-04

Question: do four weak springs chosen by initial-latent influence raise physical
p more than four uniformly random weak springs? Same stiffness_low source;
16 structurally eligible originals 80,84,90,94,95,96,97,98,99,101,104,106,
107,108,109,115; no p-based selection, previous100/119/86 excluded.
These are exposed development originals; final IDs120–199 remain untouched.
ID92 has only four weak springs and is ancillary, without a ranking comparison.

Freeze AE20seed123 and AE1seed456; score frame0 vector-Jacobian norm times
restoration size, or exact single-restoration latent displacement norm. Top4
w=K*L0<=.01 springs restored to w=1 (K=1/L0), then simultaneous verification.
Primary AE20 finite norm; other arms secondary. Twenty unique uniform random
four-subsets/network, seed20261004+ID; paired thermal seed904298+ID.
Primary p: fixed original side IDs, each trajectory own frame0 strain reference,
OLS axial/transverse strains over frames30–499. All500 geometry frames checked.
Network bootstrap B10000 seed20261005; success requires16/16 valid, mean
advantage>.01,95%CI lower>0, >=12 wins over random mean and >=13 positive effects.
All designs were hashed before physics; no verification-guided selection.

PBS4731044:8CPU/8GB,mendels_q,free:shared,90min; exit0,wall1:18:18,
CPU10:03:58,peak1,554,292KB. All389/389 unique physical runs passed geometry.
Official302/402 conditions valid,12/16 network comparisons per arm: the frozen
absolute baseline tolerance1e-5 excludes90/99/101/107 (~5.04e-5 residual).
This is archive precision: six-significant-digit rounding then float32 matches
those four complete cached trajectories exactly; box errors<1.2e-12. Preserve
this official result and report all16 only as post-hoc precision sensitivity.
A requested walltime-only extension was refused by scheduler(exit159); the
unchanged job completed within90min. No physical run failed or needed recovery.

Training-scaled AE20 secondary arm: inverse covariance from TRAIN stiffness
IDs0–19 frame0 latents, sample /19, eigenvalue floor .001*maximum (inactive).
Rank sqrt(delta-z.T M delta-z); same16 networks and broad controls. Eight exact
broad reuses plus eight new designs; PBS4731103,4CPU/4GBshared mendels_q30min,
exit0,wall4:20,CPU13:46,peak940,464KB. New8/8 valid; official264/352 conditions,
12/16 comparisons. Raw AE20 finite remains primary.

Official valid-only results (12/16 networks each; uncertainty resamples networks):

| Arm | Mean advantage | Sample SD | 95% CI | Above random mean | Positive delta p |
| --- | ---: | ---: | --- | --- | --- |
| AE20 Jacobian | +0.004289 | 0.025192 | [-0.008139, +0.019246] | 6/12 | 11/12 |
| AE20 finite (primary) | +0.004936 | 0.024366 | [-0.007040, +0.019125] | 6/12 | 11/12 |
| AE1 Jacobian | +0.012715 | 0.027364 | [-0.001372, +0.028216] | 7/12 | 12/12 |
| AE1 finite | +0.008116 | 0.028345 | [-0.006060, +0.024388] | 5/12 | 12/12 |
| AE20 scaled finite | +0.004970 | 0.023663 | [-0.006606, +0.019000] | 7/12 | 11/12 |

None meets the frozen criterion; every official advantage CI includes zero.
Post-hoc all16 precision sensitivity also fails: primary AE20 finite advantage
+.004691 (SD.021566,95%CI[-.004656,.015583]),8/16 wins,15/16 positive changes.
Other broad arms likewise have CIs spanning zero and only8–9/16 wins.
Ancillary92: p -.067693 to -.045626,delta+.022067 (2/2 physical conditions).

Independent centered-OLS audit reproduced all397 trajectories,198500 frames,
all condition identities and five summaries; max p error2.22e-16. Frozen-input
checks covered4580 scores,64 rankings,320 random groups and389 inputs;192 FD
component checks max vector relative error9.99e-8. Whitening independently
checked20 embeddings,2290 scores,16 rankings and8 new inputs. No notebook edits.
Descriptive random-control regression on total physical deltaK does not resolve
AE1 specificity:11/12 targets require extrapolation. Its nominal adjusted CI
is not evidence of a matched-budget advantage. Other adjusted CIs span zero.
Initial-latent vector cancellation and equilibration drift are small in most
cases; these diagnostics did not change designs. AE20 original-position p-fit
R2 on this narrow auxetic subset is -.540 reconstruction and -1.988 autonomous
(16/16,seed123); do not confuse broad-source R2 with intervention reliability.

Artifacts: `mini_temperature200_weak_restoration/latent_broad_followup/` and
`latent_whitened_followup/`, including protocols, source snapshots, selections,
physical tables, job ledgers, independent_result_audit.json, budget diagnostics,
and separate quantization sensitivity. Detailed hashes/seeds/recipes are frozen
in those artifacts. Broad protocol SHA370b1f85337234c3b5666a0d931891c056d6f1e31a927a8d5e2fbc06064b0df0;
broad designs SHAcd7e5162db7c63b2b65c4e679cabf18bd9d0e6b442ea2820fb374aee2b6143d8.
Whitened designs SHA6354ec3cd816cf60c2d2f137eee397ad612245c6f71b6fba10880c2d1d2795a6.
Conclusion: restoring weak springs generally increases p, but latent sensitivity
has not established reliable superiority to random weak-edge selection.

### Local compression-path intervention completed — 2026-10-04

Question: does a frozen AE compression-path tangent identify microscopic spring
edits that advance/reverse actual non-affine deformation more than matched random
edits? Original stiffness_low80, AE20seed123, stage200, tangent unit(z210−z200),
continuation to250; source and stage fixed before gradients/outcomes. One exposed
development original/model/thermal seed; final IDs120–199 untouched.

Top4 of299 eligible springs by |tangent dot dz200/dK|: zero-based pairs(25,35),
(24,35),(25,47),(35,47), all forward signs increaseK. Eligibility K>=.25median
positiveK; signed per-spring deltaK .01581466 primary and .0790733 secondary;
positiveK preserved, w may exceed1. Twenty random four-edge groups matched to
originalK/rest-length quartile slots and exact signed budgets, seed20261084;
same groups at both amplitudes. Freeze85 conditions before physics. No p readout,
training, simulator-guided selection, clipping or outcome-dependent stopping.

All runs replay the same original Langevin/NPH prefix, thermal seed904378, then
run40000 start0 stop50000 / edit bond_coeff / run10000 start0 stop50000. Same fixes
and RNG history at branch. Prescribed affine x compression and centroid motion
removed; transverse response retained. Primary q projects edited-minus-baseline
motion frames201–250 onto frozen original non-affine path; D=(qforward−qreverse)/2.
Success requires small targetD>max|20randomD|, qforward>0>qreverse, all85valid.
Local pfit205–250 uses originalframe0 sides and stage200 width/height references.

PBS4731469:4CPU/4GB,free:shared,mendels_q30min;exit0,wall8:02,CPU25:37,
peak948,784KB.85/85 physical/path conditions and42/42 pairs valid;21,335/21,335
geometry frames passed. Every edited prefix exactly equals split baseline;
baseline vs prior original prefix max position4.22e-13,velocity3.18e-14,box2.55e-13.
All edited imposed x boxes match baseline exactly. Split vs uninterrupted
continuation differs by max position1.72e-7; all effects use the common split
baseline. No preparation, simulation, geometry or collector failure.

| Amplitude | q forward | q reverse | Target D | Random D mean / SD | Max random abs D | Random abs effects beaten |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Small (primary) | .000129928 | -.000137944 | .000133936 | .000119092 / .000289973 | .000865571 | 8/20 |
| Large (secondary) | .000594404 | -.000780639 | .000687521 | .000597011 / .001464414 | .004351953 | 8/20 |

Signed ordering holds at both amplitudes; frozen primary criterion fails
(random rank-tail13/21=.61905). Physical symmetric RMS small2.1361e-6 versus
random mean3.5753e-6;large1.0720e-5 versus1.7961e-5. Model-only latent effect grows
approximately fivefold, as does physical D, but target importance is not superior.
Predeclared descriptive random20 correlation between finite signed latent effect
and physical D: Pearson−.40785/−.40569,Spearman−.42105/−.44060 (small/large,20/20
per amplitude). Including selected target: Pearson−.20303/−.19998,Spearman−.36494/
−.38182 (21/21 each). These repeated amplitudes are not independent replications.

Secondary physical p: unchanged−.154756; small forward−.154887/reverse−.154597;
large forward−.155295/reverse−.153613. Paired absolute p response exceeds17/20
small and16/20 large controls (rank-tail4/21 and5/21), roughly1.66/1.90 times
mean absolute random response. This modest RC effect does not pass the primary
whole-path criterion and cannot validate general ranking reliability.

Geometry-only teacher-forced AE analysis fixes ORIGINAL K/static context for
all measured trajectories; it is not autonomous prediction. Encoded signed
progress exceeds13/20 controls at both amplitudes, but decoded path-projection
magnitude exceeds0/20. Original-K AE reconstructed local p205–250: R2−74201.96,
RMSE.120328 (85/85,seed123 only; no seed SD). Baseline reconstructed p−.275033
versus actual−.154756; narrow intervention-response variation amplifies the R2
penalty. This is poor local response reconstruction, not a coordinate-MSE or
whole-model verdict. No autonomous rollout metric is claimed for this study.

Eight FD checks pass,max relative9.18e-10; independent seeded ranking/budget/
script audit covers85 inputs and130 frozen source files. Independent completed
physical and decoded audits reproduce all85 trajectories/42pairs, max q error
2.92e-15,p1.11e-16,D1.44e-15. Preparation6.35s,peak795,268KiB. No notebooks/figures.
Artifacts: `mini_temperature200_local_path/` contains protocol, correlation
predeclaration, immutable source snapshot, selections, all inputs/trajectories,
physical/paired CSVs, decoded arrays, audits and job ledger. Protocol SHA
beea0f1b2c094fcf1c1d179bb2b518b879d42c7e94c998e3f1a79f79aba53fdd;
frozen designs SHA324eacd934eae4428b2131dc8f842437ebdd37d0f917735f113cac7b59fc392b;
summary SHAcc80ba2db24d4fbc0e40c2a4236e4bd444cbb0bb36ed1e081c3d656577e42dd3.
Conclusion: correct physical forward/reverse signs for this selected set, modest
secondary p sensitivity, but no demonstrated superiority for path attribution or
decoded response. Random-control latent/physical correlation is negative here.

Requested direction visualization (2026-10-04): existing large-amplitude results,
fixed frame250, no new simulations. `visualizations/local_direction_large.png`
shows the latent tangent and original versus extra physical motion; provenance
and display scales are in its manifest. Across all50/50 post-edit frames, aggregate
projection signs are positive for stiffening and negative for softening, but
whole-window cosines are only +0.0840 and −0.0913 (85.18° and95.24°).
Thus forward/reverse means the sign of a small projected component; most extra
motion is perpendicular to the original deformation, not strongly following it.

Early direction measurement (2026-10-04), requested frames0→100: same exposed
original stiffness_low80, AE20seed123 and original thermal seed904378. Full-precision
physical positions encoded with original K; input/source hashes verified against
the frozen protocol. Cadence200MDsteps verified101/101 frames; encodings finite3/3
at0,10,100. z0=(−.83880388,−2.14309530), z100=(1.13872757,−3.76025640);
delta=(1.97753145,−1.61716111), norm2.55457251, unit=(.77411443,−.63304569).
Cosine against0→10=.96633961. This is an endpoint direction from observed data,
not an autonomous prediction or tested intervention. No new jobs/designs; no
measurement failures. Script and machine-readable provenance in
`mini_temperature200_local_path/early_direction_0_100/`.

### Early compression-path intervention — preparation, 2026-10-04

Question: do frame0 stiffness edits selected along original unit(z100−z0) produce
signed physical path changes and later p-ratio sensitivity beyond random edits?
User requested original80 and another trajectory;84 is next development ID,
fixed before new intervention results. Same AE20seed123, thermal904298+ID,
random20261004+ID. Original equilibration preserved; edit at compression frame0,
save every200MDsteps through100 (20,000compression steps). Four edges ranked by
absolute signed projection gradient at0, eligibilityK>=.25median positiveK;
budgets.02median primary/.10median secondary,20matched random sets and both signs,
85conditions/network,170total frozen before any new LAMMPS.
Primary retains prior path criterion on frames1–100 (positive forward/negative
reverse, small targetD above all20 absolute randomD); pfit80–100 and absolute
paired p response versus controls are secondary, with no assumed p direction.
Post-fit geometry-only AE p reconstruction R2 also reported, not autonomous
prediction. Source reference data define the direction; this is a trajectory-
informed development experiment, not unseen-network reliability. New artifacts
`mini_temperature200_early_path/`; no new physical results yet.

Preparation complete:170/170 designs frozen, FD16/16 pass (max relative1.13e-8),
19.24s,peak834,100KiB,130 source files snapshotted. ID80 unit(.77411443,−.63304569),
top pairs(25,35),(25,47),(35,47),(13,25), all positive signs;299/403 eligible.
ID84 unit(.68372021,−.72974426), pairs(74,112),(74,90),(90,91),(112,113), all positive;
607/819 eligible. Pair IDs zero-based. Per-edge deltaK small/large80=.01581466/
.0790733,84=.0157091/.0785455. Frozen designs SHA256
a8dc696950614000623590861289bc224ffd0b700d050df36351fe33d08c007e.

Independent input audit passes all170 designs/130 source hashes, seeded matched
groups, recomputed signed ranking/budgets and exact post-equilibration script
placement. PBS4732722.zeus-master submitted via shared normalzeus helper:
mendels_q4CPU/4GB,place=free:shared,30min cap. Physical results pending.

Completed4732722 exit0,wall17:10,CPU50:27,peak1,067,496KB;170/170 valid conditions,
84/84 pairs and17,170/17,170 geometry frames. No failures. Independent raw-dump/
NPZ/OLS/path/decoded audit passes; maxp difference5.6e-16,maxD9.6e-17.
Direction-focused interpretation requested by user:80 has qforward>0>qreverse
at both amplitudes;84 is reversed at both. Both have opposite physical projection
signs under opposite edits, but only1/2 originals follows the intended orientation.

| ID / amplitude | p baseline | p forward | p reverse | q forward | q reverse |
| --- | ---: | ---: | ---: | ---: | ---: |
| 80 small | -.130519659 | -.130613214 | -.130337862 | .0000387975 | -.0000405184 |
| 80 large | -.130519659 | -.130158887 | -.129724354 | .000173312 | -.000211900 |
| 84 small | -.227022540 | -.226966657 | -.227082115 | -.0000166877 | .0000199534 |
| 84 large | -.227022540 | -.226787579 | -.227343263 | -.0000519091 | .000130838 |

Physical cosines forward/reverse80:small .10727/−.10819,large .10388/−.10700;
84:small−.04208/.04867,large−.02791/.05960. Mostly perpendicular edit motion.
Small p changes straddle baseline on2/2;large on1/2 (80both raise p). Paired
absolute p effects beat17/20 and9/20 controls for80small/large;19/20 and20/20
for84. Positive-target pathD beats6/20 for80 at both;84targetD is negative, so
neither original meets the frozen primary path criterion. These magnitude
rankings are separate from the user's direction-only question.
AE geometry-only reconstructed p80–100 R2/RMSE:80−37996.099/.0648934,
84−2041.520/.00496511,85/85 each;seed123,one thermal seed/original,no seedSD.
No autonomous prediction claimed. Frozen summary SHA256
cbedc37ca3067684f2d429c8d35bdfbe0ab9a9574ab61d0f846525b7b47a809b.

### Direct-direction cohort — completed, 2026-10-04

User requested more networks without new random controls, direction-focused
motion/p comparisons, arrow views and non-auxetic originals. Reuse80/84 five
target/baseline conditions; retain new90/94/95/96 and add81/82, lowest positive
archived p80–100 IDs among80–119 (+.048054/.075597). Same source stiffness_low,
frozen AE20seed123, thermal904298+ID, frame0 edit/unit(z100−z0), same4-edge
signed .02/.10medianK budgets, end100/pfit80–100. Six new originals ×5conditions
=30verification designs; no new random controls. Baseline classification uses
archived TRUE boundary strains only at explicit user request, not predicted
responses or intervention outcomes; all selected originals retained regardless
new measured p. Original-only full-precision reference acquisition81/82 supplies
input trajectories before gradients; these original inputs/scripts are frozen
first and not used to score or select proposals. All30 intervention designs will
be saved/hashed before final verification. Direction summaries distinguish
qF*qR<0, intended versus reversed q orientation, and (pF−p0)*(pR−p0)<0; no
post-hoc forward/backward relabeling. New root
`mini_temperature200_early_direction_cohort/`; cohort selection script/hash saved.

Nonauxetic original-only reference acquisition81/82 frozen and root-audited:
same original network bytes; scripts add17-digit dumps and shorten compression
to20,000steps only, no bond edits. Protocol SHAf481b0f2f2d629fe802b6694c0f1c26bbb911e05bdf0175b5ebc94e2c91c4975;
source manifest SHAfdd8ae9616f3ba2b670d84f46a6bd4340692a5b3288abd7d2148db24809353f6.
PBS4732803.zeus-master,2CPU/4GB,mendels_q,free:shared,15min cap,2workers;
thermal904379/904380. IDs retained regardless acquired responses. Input-data
acquisition only; final intervention designs/verification remain separate.

Reference4732803 completed exit0:2/2 originals,202/202 geometry frames,wall24s,
CPU23s,peak686,780KB. No failures. Direction-cohort preparation32.22s,
peak829,056KiB;30/30 final designs,48/48 FD checks pass(maxrelative1.02e-6).
Independent input audit passes30scripts/networks,132source hashes,10reused
outcomes, exact raw-reference/NPZ parity, side IDs, signed rankings and budgets.
All six new originals have all-positive selected gradients; finite forward and
reverse latent projections have intended signs for both amplitudes. No new
random controls. ProtocolSHA3cf22e4043a06476f5e168d61d0feec3e4d795ec55088337f1d622f1e0a477ba;
frozen designsSHAaf79990cdeccf3974a9cb5091885e38c14fe0be2cf93ed25d11f00a6a088367f.

Verification submitted via normalzeus, PBS4732955.zeus-master,4CPU/4GB,mendels_q,
free:shared,30min cap. Shared SSH call timed out at15s after invoking qsub;
ledger preserves ambiguous response and read-only resolution. Scheduler exact
Submit_arguments and hash-matched run_batch identify4732955; no retry/duplicate
job, no input changes. This is a submission-response issue, not physics failure.

4732955 completed exit0,wall6:30,CPU10:08,peak848,764KB. New30/30 plus reused10/10
conditions valid,16/16 signed pairs,4,040/4,040 evaluated physical frames, all
pfit windows21/21. Independent raw/NPZ/OLS/q/decoded audit passes; max physicalp
discrepancy5.56e-16,q9.52e-17. No physical/geometry failures.

| Original | Baseline p80–100 | Small forward p change | Small forward q sign |
| --- | ---: | --- | --- |
| 80 | -.130520 | decreases | positive |
| 81 (nonauxetic) | +.048116 | decreases | negative |
| 82 (nonauxetic) | +.075523 | decreases | negative |
| 84 | -.227023 | increases | negative |
| 90 | -.249671 | decreases | positive |
| 94 | -.130642 | increases | positive |
| 95 | -.246208 | decreases | positive |
| 96 | -.118541 | decreases | positive |

Small reverse edits give opposite p changes8/8 and opposite q signs8/8. Large
edits retain q reversal8/8; p reversal7/8 (80both raise p). Intended latent-to-
physical q orientation holds5/8 (80/90/94/95/96), reversed3/8 (81/82/84), both
amplitudes. Nonauxetic81/82 show p forward-down/reverse-up at both amplitudes
and remain nonauxetic. No claim of universal orientation or superiority to random.
Post-hoc descriptive F-extra versus R-extra full-field cosines, frames1–100:
small−.999993..−.993395,large−.999846..−.944619; nearly opposite complete extra
motion fields despite weak alignment to original path. Not a predeclared metric.

AE geometry-only teacher-forced p80–100 reconstruction R2=.8961831,RMSE.0379436,
40/40 across stiffness_low. Within-original five-condition R2 all negative
(−74566.34..−754.76),5/5 each; between-network spread drives pooled fit quality.
One AEseed123,one thermal seed/original,no seedSD; no autonomous rollout/readout.
Final summarySHA3d8eabb76a2c8f41cd853bf870244844edec24242db1420339b7ef2d309325f3.
Semantic reporting correction: frozen collector's generic p_direction labels
`model_aligned/reversed` encode +/- patterns only and do not imply a predicted p
sign. Frozen code/results retained; active collector labels corrected, and
hash-pinned `direction_report.json` uses literal increase/decrease labels.
ReportSHAc1aae210395e0d1c0e7a7d3cff229143ae28726892486098ff76fda70bb4380a.
Requested arrow/bond-shortening maps use all8 originals at fixedframe100/large
amplitude, explicit arrow magnifications and shared F/R scales; bond colors are
relative length changes versus unchanged baseline, not a claim of collapse.

Root visually reviewed final all8 overview and fixed lowest-positive-ID81
standalone. Both distinguish frame100 arrows/bonds, q/cos1–100 and pfit80–100.
`visualizations/early_direction_all8_frame100.png` SHA
3fae25153154b17cf75727f2aaf65b89fae5ae6c55b3dacb29172e85ac7c4939;
`visualizations/non_auxetic_81_frame100.png` SHA
2afa1b260628cefed50344edb7feab306f28de01af7b74d2bdf94abcf7cfa017.
Figure manifest preserves source hashes and display scales; no physics rerun.

2026-10-04 figure revision requested by user: both figures now show original,
forward extra, and reverse extra motion only; spring-length panels removed.
Labels give original/edited p and signed edited-minus-original delta p from
the unchanged frames80–100 fit (16/16 deltas checked). Root visually reviewed
both figures. Updated overview SHA6fafab8640e582ee6aed1a45c8792cb486ff127a96c9bfafdf00bfa5098e6c45;
ID81 SHA8a1d0cfe2df72d04901a43aee1233b4cd20ba556b987477966bcdb24e99c6058.
Updated manifest records hashes/scales; no simulation or result changes.

### Unfiltered early-direction verification — declared, 2026-10-04

User requested LAMMPS verification including strongest-gradient soft springs.
Same eight exposed stiffness_low originals80/81/82/84/90/94/95/96 and frozen
AE20seed123; rank all springs by absolute d[u·z0]/dK, u=unit(z100−z0), pair tie.
Top4 each; all selected signs positive. Forward-only +.02/+ .10median positive K,
no cutoff, clipping, reverse arm, random controls, or outcome-dependent changes.
Reuse eight baselines and two identical80 forward designs;14new designs across
seven originals. All final designs/hashes frozen before LAMMPS. Thermal904298+ID,
frame0 post-equilibration edits, cadence200MD, end100, pfit80–100; q/cosine of
extra nonaffine motion1–100. Compare directions with frozen filtered forward
results; no predicted p-sign or random-superiority claim. Report geometry validity,
all outcomes/failures, AE geometry-only reconstruction p R² separately; no rollout.
Artifacts: mini_temperature200_early_unfiltered/. No new training or final-test use.

User expanded before physics to top8 as well as top4, including both directions.
Final preparation matrix supersedes above14-new count: full-increment forward
arms for top4/top8 at .02/.10medianK, plus symmetric forward/reverse arms for
both counts/amplitudes with per-edge magnitude min(a*medianK,0.5*K_original).
This cap preserves positive stiffness and exact paired +/- steps; capped and full
budgets reported separately. All64 top8 gradients positive. Deduplicate exact
designs/reuse with explicit logical-condition mapping; freeze expanded matrix
and all hashes before verification. User hypothesis is stiffening increases p;
AE tangent itself does not predict p sign. No outcome-dependent selection.

Expanded unfiltered preparation frozen:96 logical/89 unique designs,4 exact prior
ID80 reuses,85new simulations,8 reused baselines. FD64/64 passes; independent
input audit passes132source hashes, all rankings/budgets/reuses/scripts. Top8
contains24/64 previously excluded edges. ProtocolSHA4c6e21f272b73ecb5921197797753e459313336d53cffbb09f8bddec123b1a8f;
designSHA9c4f927db5cb1bb8b8902fa5ee00b4b4b000d387822b9a23e05bc427384e803b.
Initial preparation stopped on overstrict FP32 K parity before outputs; tolerance
corrected to1e-5 and preparation rerun; no physical outcomes preceded correction.

Verification submitted PBS4733683.zeus-master,4CPU/4GB,mendels_q,free:shared,
30mincap. First sandbox SSH DNS failure occurred before qsub; successful retry
through normal zeus recorded in ledger. No duplicate submission;85new pending.

### Between-original initial-latent direction — declared, 2026-10-04

User requested separate higher/lower-p edits after within-path verification.
Freeze AE1seed456 (trained stiffness_low/node_low ID0 only); historical initial
PC1 from calibration40–79, oriented by pfit80–100 slope. Unit high-p direction
[-.84508835117,-.53462667228], low opposite; calR².911918 and exposed80–119
R².728027,40/40 each. Response-calibrated downstream direction, not autonomous
position prediction. Select six originals nearest calibration median p−.08820217
among80–119:92/96/89/80/94/118; selection precedes new physical outcomes, exact
recipe/source hashes in mini_temperature200_between_initial_direction/analysis/.
Unrestricted absolute d(u·z0)/dK top4/top8, high/low signed symmetric per-edge
magnitude min(.02/.10medianpositiveK,.5Koriginal),48 logical final edits;6baselines.
Original frame0 post-equilibration edits, thermal904298+ID,200MD cadence,end100,
pfit80–100. Freeze all final edits before verification; no feedback/restarts/randoms.
Retain every design/failure; geometry and reconstruction p R² separately,no rollout.
Original-only89/118 acquisition frozen and root-audited: byte-identical graphs,
only17digit dumps and shortenedcompression20k. ProtocolSHA15e93f060b0d67d3e23fb5779fab24c72aa30b37b2e1a3a195937f53760ca087.
No candidate edits in acquisition; final IDs120–199 untouched.

Unfiltered verification4733683 completed:85/85new physical designs valid,0failures;
89/89 unique edits +8/8 reused baselines,96/96 logical conditions. Independent
rawdump/NPZ,OLS p80–100,q/cos1–100,aliases and decoded-p audit passes.
Full-forward stiffening p-increase counts (8/8valid each): top4small5,large6;
top8small7,large8. Symmetric B p straddles baseline top4/top8 small8/8 each,
large6/8 each; q opposite signs small8/8 each,large7/8 and6/8. Intended q
orientation top4small3/8,large3/8;top8small2/8,large3/8. Thus eight-edge full
stiffening raises p consistently here, but latent-path physical orientation is
not universal and large symmetric edits need not reverse either response.
AE geometry-only reconstructed p R² .891851,RMSE.0376155 (stiffness_low97/97
unique baseline+edit conditions); all8 within-original R² negative (−13385.27
to−45.43, each complete11/11,10/10,11/11,13/13×5 by ID order). One AEseed123,
one thermal seed/original; no seedSD/autonomous rollout/random-superiority claim.
SummarySHAf3bc48196a5051a317c1ee3b328775a686769952442e4abc26e90ca855fa8ebe.
Root reviewed top4/top8 B-large arrow figures with p0,pedit,delta and no length
panels; tiny delta formatting corrected. Provenance/scales in visualization manifest.

Next-study unchanged reference acquisition4733708 completed2/2originals89/118,
202/202frames andgeometry valid; zero intervention edits. Model-only preparation
of previously declared between-original designs follows; no verification feedback.

Unfiltered4733683 accounting: exit0,wall7:13,CPU26:06,peak877860KiB;
FD64/64 maxrelative6.02e-10. Detailed accounting/prep-attempt record retained.
Between-original model-only preparation freezes54logical/distinct scripts
(48edits+6baseline compatibility replays); reference4733708 is complete2/2.
Frozen designsSHAbe8a194bcf25e0c2ba8f5345fa9a0b53afe9ebf06e0b0c0a037dc55a6fb20811;
independent input audit pending before intervention verification.

Between-original preflight found PBS frozen-src path absent; corrected before
physics with old PBS/source/design manifests preserved in prephysics_revision_history.
No graph/edit/objective changed. Revised designsSHAa469ccb74d94f369cd401399ecad522dcd184f8a6f603f56ba010fd8a5bf9ab0,
sourceSHA263f4bf2749688a0fa9d7a4d9a8b0386ebf4fc61dd7105f6c49b7c46ccf228ee.
Independent audit passes54scripts/graphs,4447springranks,FD48/48,288signededits,
calibration/split/cohort,referencehashes and48/48 finite high/low latent shifts.
No cap binds; all selected gradients favor softening for high-p, stiffening for
low-p. This sign is retained as model prediction, not corrected from physics.

Between-original verification submitted4733733.zeus-master through normalzeus,
4CPU/4GB,mendels_q,free:shared,30mincap;54conditions. FD48/48 maxrelative2.48e-10.

Between-original4733733 complete:54/54 physical conditions valid,24/24 pairs,
5454/5454 geometryframes. Independent rawdump/NPZ,inputhashes,commonframe0,
box,OLS p80–100,q/cos/D and sign-count audit passes. Finite initial encoding
moves intended direction48/48. Physical high-p increases13/24,low-p decreases
11/24,both expected10/24; opposite p signs20/24,q opposite24/24. Stratified
both-expected / opposite-p counts (denominator6 each): top4small4/6,6/6;
top4large3/6,5/6;top8small2/6,5/6;top8large1/6,4/6. Same6 originals repeated
acrosssettings, not24 independent networks. ID118 bothsigns4/4settings;
92/94 consistently reversed4/4 each;96 3/4,89 2/4,80 1/4 bothcorrect.
Strong between-original latent/p association does not establish reliable local
intervention orientation; no global sign flip or outcome-based winner chosen.
AE geometry-only p reconstruction R²−.0587185,RMSE.0443012 stiffness_low54/54;
per-original9/9 all negative (−858403.82..−505.83), one AEseed456/one thermal
seed peroriginal,noSD/no autonomous rollout. Independent audit checks stored AE
p values/aggregation; collector omitted decoded-coordinate artifacts, so no
independent coordinate-level AE-p recomputation claimed. Physical raw audit full.
SummarySHAc9259c7bc9400a7b1a1dad6d5c6fc6cd61cac1ebd7fcf17f31ea9bca750817ac.
PhysicalCSV8975efa8dd3a6d887359fbc770a303f6285306004cb7a8347a0eb3308fbcef35;
pairedCSV508a9ec68bdb1535eb09403c407683b1b30648e391ad3213928a0f29f1b1fff1.

Between-study PBS accounting: reference4733708 exit0,wall1:16,CPU1:26,
peak793972KB; verification4733733 exit0,wall8:56,CPU22:02,peak973580KB.
Ledgers retain exact sharedresource requests/submission attempts; no physical failures.

Requested between-original figures completed and root visually reviewed: initial
latent/calibrated direction with exact local shifts, top4/top8 physical arrow
comparisons (all6,large), and all24 paired delta-p plot. Original/edited p and
signed delta shown; goldselectedsprings; no spring-length panels; scales explicit.
Visualizations manifestSHA414db24f515c7c2e1084b9b77ade0aef5ca50396fe454b56673e900c5ef537e8.
All requested studies/figures complete; no pending simulations or notebooks.

2026-10-05 requested within-network paired delta-p figure completed from existing
unfiltered B-symmetric results:32pairs/64logical conditions valid; no new physics.
Root independently reproduced p-opposite counts top4small8/8,large6/8;
top8small8/8,large6/8 (28/32); q-opposite29/32, intended qF>0>qR11/32.
Forward is unit(z100−z0), not an assumed higher-p direction. Plot includes all8
original p labels, bothedgecounts/amplitudes, shared axis and explicit symmetric
cap. Root visually reviewed visualizations/paired_within_delta_p_all32.png,
SHA77539a0ee2cf140edead969326618a04fd11c3deda36c23e7e841b6b40acfd86;
separate paired_within_manifest.json records source hashes. Existing artifacts unchanged.

2026-10-05 lowest-p between-direction attribution (no edits/newphysics): same
AE1seed456/cal40–79 positive PC1 direction, six lowest original pfit80–100 in
exposed80–119:100/119/86/98/106/90. Archived p−.392919/−.385196/−.296200/
−.281710/−.258487/−.249725. Existing fullprecision originalframe0 refs, all3098
springgradients saved; canonicalparity exact,FD24/24 maxrelative5.10e-10.
Top4 verysoft(KL0<=.01)0/4 on6/6; originalweak pools81/283,91/342,120/591,
78/369,124/482,229/1031. SelectedKL0 .981635.. .998289, allK>median and all
higher-p gradients negative. Root independently checked saved rankings/thresholds.
No intervention-response prediction verified; no new R²/physics/training implied.
Artifacts mini_temperature200_between_initial_direction/lowest_p_gradient_audit/;
protocolSHA51524b3da90c3b690c5dfa305e85668906911337145226fa7bab630d49abcb88;
resultsSHA329a37356164329e6ba474699792bea51e92cfe77248b969d0e8e3b812014992.

2026-10-05 user-requested independent sign recheck of lowest-p attribution:
exact IDs100/119/86/98/106/90, physical-K gradients and KL0<=.01. Calibration
positive-PC1 sign recomputed from raw40–79: slope+.6562892805473608. Recomputed
3098/3098 gradients match saved values(maxabs1.01e-16); all3098negative, including
723/723verysoft; no positive or zero candidates. Strongest-soft and strongest-all
one-edge stiffening probes12/12 decrease positive-PC projection; centralFDmax
relative4.72e-10. Root checked exactcohort/counts/probes. Soft edges can still rank
high:119 strongestsoft rank6 (~87% topgradient). These are fixedgeometry encoder
partials/readout shifts, not physical-p derivatives. No LAMMPS/editdesigns.
Initial independent recheck accidentally used middle-six and K<=.01; root caught
scope mismatch; diagnostic_previous_scope files retained and excluded. Correct
sign_recheck.json SHA5d66320a3c22fef4229270bc3f881008e3cccc1fd93d7a098468e3e3088145f3.

### AE20 between-original redo — declared, 2026-10-05

User requested repeating between-direction experiments and lowest-p attribution
using AE20. Frozen joint_low AEseed123 checkpointSHA9c40cc31e08738276f82dbf58f3d9371d235dbb50b61fef8e391bf817b7aec97.
Predeclare both directions before calibration/intervention outcomes: PRIMARY
PC1 of originalcal40–79 initiallatents, oriented by pfit80–100OLS; SECONDARY
full2DOLS p on centered rawz, normalized coefficient direction. PriorAE20 logs
show weakPC1 versus fuller2D association; both reported,no outcome-basedchoice.
Same sixmiddle originals92/96/89/80/94/118 and a=.02/.10medianK,top4/top8,
high/low symmetric peredge min(a medianK,.5Koriginal),all springs eligible.
96logical edits plus6reusedbaselines; exactinputdedup and reusedresults allowed.
Freeze all designs/source before newphysics. Same originalframe0posteq,thermal
904298+ID,200MDcadence,end100,pfit80–100,q/cos1–100,allframegeometry. Cal40–79,
exposed80–119,final120–199 untouched. No AEtraining or responsecheckpointselection;
both objectives explicitly downstreamresponse-calibrated,not autonomous forecasts.
Separate lowest6 attribution100/119/86/98/106/90 on both frozen directions;
verysoftKL0<=.01,all/softsignedcounts,top4/top8,FD checks,noextra lowestphysics.
Report sourcewise/peroriginal AEgeometry reconstructionpR² separately andsave
reconstructedcoordinates; no autonomousrollout orseedSD. Newstudy root
mini_temperature200_between_initial_ae20/. Within-path already usedAE20 and
is not duplicated. OriginalAE1signaudit finalhash updated61a23e1d4b21b924d16854516b23cd42d4787ef2bb72a3164b9d2b9a258cae96;
extra source/cohortchecks added without changing its counts.

User prephysics steering: individualAE20 coordinate may correlate withp. Cal40–79
Pearson z0−.559337645,z1+.254141400; exposed80–119 z0−.634023660,z1+.440948739,
40/40each. Thus PC1 andsinglecoordinate differ. Before anynewphysics, root adds
THIRD singlecoordinate arm: max absolute calPearson only,index tie=>z0, high=-e0;
fit intercept/slope oncal, retainbothpriorPC1/fullOLS arms,no winnerselection.
Now144logical edits+6reusebaseline beforeexactdedup. Preserve declarationhistory
and freezeexpandedallarmmatrix beforeverification. Lowestsix attribution usesall3.

AE20 final3direction calibration beforegradient/physics: protocolSHA8b95262a36c52a9c08bf3ca439c8e6b454d090000f3da5a60faa8f1c58a22715,
calibrationSHAd2cebedf50807a3a7ad97cfc426b53c66371405682876f4236e62d26e1d36f5c.
Cal/exposedR² (40/40each) PC1 .147359/.247741,fullOLS .465673/.395836,
singlez0 .312859/.384321. Singleaxis selectionusescalonly. Earlierprotocolmetadata
checkpoint-selection wording corrected withoutchangingfrozencheckpoint; historysaved.
Lowest6AE20 auditcomplete,3098/3098springs per direction,6/6originals. Verysoft
KL0<=.01 total723; positivehigherpgradients PC1 261/723,fullOLS361/723,z0 299/723
versusAE1zero. Top4verysoft counts8/24,2/24,5/24 respectively; top8 14/48,8/48,
12/48. AllcentralFD25/25,28/28,26/26 pass,maxrelative<1e-9; canonicalparity0.
Root independently checksCSVcounts. Modelonlyattribution,no lowest-p edits/physics.
Exactprovenance/results in newstudy/lowest_p_gradient_audit/; plots/workflowpending.

AE20 prephysicsfreeze144logical edits,140newruns,4 exactpriorID80 PC1top4
bothamplitudes/orientations reused plus6unchangedbaselines. FD144/144 passes,
canonicalparitymax0; all144 finiteencodedhigh/lowshifts intended. Runnerpreflight
passes,independentinputauditpending. Frozen designsSHA87faf6c284e6f9749fe80937c94b5dbf8bd3b628de3f5ec3bcf42cc80db0b7eb;
sourceSHA619a9b15b4ef701c05e71b97d183f2e2f14eb506a8ed1cb488889771cb05c011.

AE20 collector undefined-physical-p retention corrected beforephysics; preserve
prior collector/sourcemanifest/frozenmetadata in prephysics_revision_history/.
All designrows andinputscripts unchanged. FinaldesignSHA0407bcd7a3d8f16784cd8075ae09d1ecf01eed0a1199096e5812abc3d320bc26;
sourceSHAf0f7622f24d4de600b2696b40a65df9ddf310f29103d4f398d207189ff7aba5e.
Independentinputauditpasses46763checks:80original reencodings andphysicalp,
all3readouts/gradients/ranks,144FD,864signededits,158cappedrecords,finitehighlow
shifts,4exactreuse and6baselines,140newscripts unchanged equil/frame0injection.
No newphysical outcomes preceded audit; submission authorized.

AE20 first PBS attempt4737362 exited1 after2s beforephysics: relocated frozen
common.py resolved project root incorrectly. Failed job/logs/source preserved;
no runs or run_batch produced. Corrected root resolution and documented retry
handling only; all144 scientific designs and140 input scripts unchanged.
Exact frozen PBS-environment import/preflight and independent bounded source
audit pass. Current designsSHA707b45618966caa66ca93f8d83a088b73dd65e837c623af9e0a99bec599eb8f2,
manifestSHA77c091012e973c283f3f9c0fe670414ed96f99d6fa1d161ec146f4802217893d.
Retry4737388 submitted through shared normal-zeus helper,4CPU/4GB,mendels_q,
place=free:shared; physical results pending. No scientific changes from failure.

AE20 verification collected, 2026-10-05: PBS4737388 completed all140/140 new
physical runs; four exact prior edits and six baselines give150/150 valid
stiffness_low conditions and72/72 valid high/low pairs. Same frozen six originals,
top4/8, a=.02/.10, seed123 AE, thermal904298+ID, cadence200MD, pfit80–100.
Both intended p signs: PC1 6/24, fullOLS10/24, singlez0 10/24. Opposite p signs:
20/24,20/24,21/24; opposite physical q signs22/24,24/24,24/24 respectively.
High increases8/24,13/24,13/24; low decreases8/24,11/24,10/24. Singlez0 both
correct by top4small/top4large/top8small/top8large=3/6,2/6,2/6,3/6.
All144 finite latent projections move as intended, but physical orientation is
not reliable. These24 settings repeat six originals; no random superiority,
held-out engineering reliability, or improvement from AE20 is established.
AE geometry-only reconstruction p R²=-.4972402654, RMSE=.0526740886,150/150;
each original25/25 valid, all six within-original R² negative. This diagnostic
teacher-forces observed geometry with original K; no autonomous rollout.
One model seed and one thermal seed per original, no seed mean/SD. AE1 versus
AE20 also changes model seed, so it does not isolate training-count effects.
SummarySHA8aab3e40b7fa2fcf568f195b027e816e617439da9d887335dd09bf9bc9bc9643;
raw trajectories, decoded coordinates, full strata and provenance retained in
mini_temperature200_between_initial_ae20/. Independent final audit pending.

AE20 final independent result audit PASSED: all150 raw/NPZ trajectories,
physical p/q/pair counts, saved decoded-position p/R² and six direct AE physical
inverse checks agree. PBS4737388 exit0, wall00:20:11, CPU01:02:48, peak888064KB,
4 CPUs; prior import-only failure4737362 preserved. Root reviewed latent map,
all three all24 p-comparison plots, and all-six singlez0 top4-large motion arrows
with original/edited p and delta p. Figure provenance: visualizations/manifest.json,
SHA232db387f391958705dc4489d3491905173dcc7b8918c9d377eb27793b20a6d2.
No designs or direction labels were changed after physical verification.

2026-10-05: Added executed `notebooks/engineering/13_within_trajectory_ae20_results.ipynb` as a compact viewer for the existing within-trajectory AE20 study. Three original PNGs embedded (all32 paired p changes, top4/top8 large symmetric motion maps), plus source-loaded direction counts and separate reconstruction p R². All six code cells executed; embedded images match original bytes. No new experiments, metrics, or figures.

2026-10-05 — Within-trajectory gradient-proportional test declared.
User requests magnitude-weighted edits. Reuse AE20 seed123, eight original
stiffness_low networks80/81/82/84/90/94/95/96, u=unit(z100-z0), top4/top8
physical-K gradients, a=.02/.10medianK. Let b_e=min(a medianK,.5K_e), B=sum b_e.
Use one eta=min(B/sum|g|, min_e .5K_e/|g_e|); proportional forward delta=eta*g,
reverse=-eta*g. Preserve exact gradient ratios by reducing the whole step at a
soft-edge constraint. Matched sign-only controls use sign(g)*b_e*(B_actual/B)
and its negative, with B_actual=sum|eta*g|, to match achieved L1 budgets.
128 logical edits before exact input dedup/reuse, plus8 existing baselines.
Freeze all designs before LAMMPS; no simulator-guided selection or adaptation.
Same frame0 post-equilibration injection, thermal904298+ID,200MD cadence,end100,
pfit80–100,q/cos1–100,all-frame geometry. Report all outcomes, per-setting
budgets/limits, opposite p/q signs and intended q orientation; no assumed p-sign.
Save decoded coordinates; AE reconstruction p R² separately, no autonomous
rollout. One model/thermal seed per original; final120–199 untouched. Artifacts:
mini_temperature200_within_proportional/. Preparation/audit pending; no physics yet.

Proportional preparation and independent input audit pass:128 logical edits,
106 distinct designs,92 new simulations,14 exact previous reuses,22 aliases;
64/64 selected-edge FD checks pass. All matched controls share achieved L1 budget.
Global soft-edge constraints reduce many steps; both nominal budgets can map to
one proportional design, retained as explicit aliases. Preserved prephysics
metadata_v0 corrected stale inherited arm/count descriptions, with unchanged
scientific design rows/input scripts. Final designsSHA885e7ae33f688385b5fe0c903ab960261d89e1280e2f801a3d61639067ea41fa;
sourceSHAd1bf2a26c180b79254519ba30306e3d34555371f45c9214153963252e29d5ff1.
Independent audit6752checks plus relocated frozen-runner preflight pass.
PBS4738268 submitted via shared normal-zeus helper,4CPU/4GB,mendels_q,
place=free:shared. Initial attempt failed local DNS before connection; ledger
retains it and accepted retry. No physical results yet; collector runs after physics.

Proportional verification collected:92/92 new simulations valid,14 exact reuses
and8 baselines yield114/114 unique valid conditions;128/128 logical edits and
64/64 paired settings valid. Proportional versus matched-sign: intended q
orientation4/32 vs11/32; opposite q32/32 vs32/32; opposite p31/32 vs31/32.
By top4small/top4large/top8small/top8large, intended q P=2/8,2/8,0/8,0/8;
S=3/8,3/8,2/8,3/8. All106 unique finite latent shifts have intended signs.
Thus exact magnitude allocation did not fix physical orientation; no direction
flip or design revision after verification. Repeated settings on eight originals
include22 exact aliases. Global eta cap active25/32 settings; achieved nominal
budget fraction .007455414..1.0, exactly matched between allocation arms.
Legacy cap_active/capped_edge_count fields mark globally constrained settings,
not independently clipped edges; no selected-edge ratios were clipped.
AE geometry-only reconstruction p R² .904371403,RMSE .037712361,114/114
stiffness_low conditions; per-original counts15/15,17/17,17/17,13/13×5, all
within-original R² negative. No autonomous rollout, seedSD, random-control or
held-out reliability claim. SummarySHAbdf5a881bbf2ba4484a4f810dde5fa7bb611df0c6785ffc415a5bbecd715d924.
Root reviewed matched p/q comparison plots and updated notebook13, preserving
old results;11 code cells executed,5 embedded images. Figure manifestSHA
40557b5d694a2a3d4ef2b98bafe0af0cb0a86f3199138945ffdc9ff1ae0ede69.
Independent final result audit/accounting pending.

Final proportional audit PASSED, zero failures:92/92 new raw dumps exactly match
NPZ; physical p/q/cos, decoded p/R²,128logical rows and64pair counts recomputed.
106/106 unique edited-design geometry records validated against hash-pinned
runner outputs and raw/NPZ parity. Duplicate serial replay of the same geometry
helper was stopped (exit130, analysis/audit_attempts.json); final audit uses the
completed all-frame physics geometry records, not a second geometry replay.
Final auditSHAddc5c587f4fa3e55f2813e12a7698b3b87ccc62d6924fa0dc5bb16d06318f246. PBS4738268 exit0,wall18:02,CPU51:24,
peak891128KB,4CPU/4GBshared; job ledger/accounting complete. Notebook13 executed
and five embedded PNGs verified, including both reviewed matched-allocation plots.

### Separate high-T optimization pilot — launched 2026-10-13

Question: can the completed mixed-only autonomous simulator guide lower-p
stiffness edits? Sibling `../high-t-opt/runs/pilot_v1`; modelseed123, original
IDs40/42/48/41/44/53 per node_mixed/stiffness_mixed selected by temperature only.
100 Adam updates lr.02, zero-mean logK±.25, min autonomous time-fit p30–199,
ML axial feasibility; fixed geometry/topology. Original and permuted-edit controls,
all36 graphs frozen before108 final archived-protocol thermal replays; three paired
thermal seeds. No simulator feedback or final120–199 use. AE/rollout pR² separate.
PBS model4791688, verification4791689[], collector4791693; shared resources.
Six compatibility/gradient/hash tests pass; existing high-T training reused.
Submission array-ID parser failure recovered without duplicate jobs; failed
preparation and all provenance retained. Results pending; one-model-seed pilot.

### Separate high-T optimization pilot — collected

Artifacts: `/rg/mendels_prj/alexander.z/high-t-opt/runs/pilot_v1`. Model seed123; mixed-only frozen 2D AE+deltaMLP; 12 metadata-selected development originals, final120–199 untouched. 100 Adam steps, lr.02, logK±.25; all36 designs frozen before108 paired-seed thermal checks.
node_mixed ae_reconstruction h99 time-fit p R² 0.9539 (6/6).
node_mixed ae_reconstruction h199 time-fit p R² 0.9846 (6/6).
node_mixed autonomous_rollout h99 time-fit p R² 0.8924 (6/6).
node_mixed autonomous_rollout h199 time-fit p R² 0.9181 (6/6).
stiffness_mixed ae_reconstruction h99 time-fit p R² -0.4619 (6/6).
stiffness_mixed ae_reconstruction h199 time-fit p R² 0.6246 (6/6).
stiffness_mixed autonomous_rollout h99 time-fit p R² 0.2999 (6/6).
stiffness_mixed autonomous_rollout h199 time-fit p R² 0.2950 (6/6).
Physical status counts: {'completed': 102, 'invalid_geometry': 6}. All outcomes retained; one model seed, no model-seed SD or final-test reliability claim. Jobs in jobs.json.

### High-T joint-method reproduction — launched 2026-10-14

User-requested old planar thermal method applied to `../high-t-opt/runs/joint_v1`,
same12 development originals as pilot (per source IDs40/42/48/41/44/53,
T0.1/1/5/10/20/30K). Frozen mixed-only 2D AE seed123; source-specific affine z1
readout calibrated on20–39: node R² .811265, stiffness .085956 (20/20 each).
This is downstream response calibration, not autonomous position prediction;
AE/rollout diagnostics reused with hashes from identical pilot checkpoint/cohort.
Joint positions/K Adam lr.02, logbound.25, patience50, max1200, min_delta1e-5,
radius4 and swept periodic crossing prevention. Both readouts freeze before
search; all12 outcomes and successful graph pairs freeze before final physics.
Direct geometry-derived rest lengths for both original/optimized, new equilibration
with archived high-T thermostat/cadence; three paired seed offsets0/1e6/2e6,
72 declared physical conditions. This differs from pilot post-equil K injection.
Final120–199 untouched, one model seed, no held-out reliability claim.
Calibration4793522 completed; optimization4793523[], freeze4793524,
verification4793525[], collection4793526. Shared mendels_q/free:shared;
optimization4CPU4GB percase from measured <.8GiB two-step compatibility checks.
Seven model/export tests passed, all12 pristine geometries valid; 72-row synthetic
collector failure-accounting test passed. Exact recipes/hashes/jobs/failures in run.
Physics pending; no engineering success inferred from calibration or learned score.

### High-T joint_v1 slow-search diagnosis — 2026-10-14

11/12 searches completed; node_mixed41 reached the frozen1200-step budget.
Its history shows1179 masking steps, median accepted scale2^-14,1137 strict
improvements and last material improvement at1199; final100 score gain8.03e-5.
Tiny feasible steps repeatedly reset patience50, causing ~93min runtime rather
than a stall. node44 remains active; exact iteration unavailable because history
is written only at completion. Read-only debugger inspection detached cleanly;
Python stack helper unavailable, native stack in NumPy reduction (not sufficient
to identify exact Python call). No recipe/snapshot/design changes or cancellations.
Final physics remains gated on all12 outcomes. Future recipe should expose live
iteration/patience/accepted-scale timing and assess meaningful-progress stopping;
these are not retroactive changes to the frozen run.

### High-T joint_v1 verification recovery — 2026-10-14

All12 searches completed and reduced the frozen calibrated score; node41/44
used all1200steps. Original freeze4793524 failed before any LAMMPS: Box lacks
value equality, so separately loaded identical boxes failed an identity check.
Corrected verification checks the exact six finite bounds. Three regression tests
passed, including all12 actual frozen pairs and a changed-bound rejection.
`../high-t-opt/runs/joint_v1_verification_recovery` preserves identical protocol,
24 graph hashes and designs.json; original snapshot/failure remain unchanged.
Only verifier box comparison changed in a new hashed source snapshot; provenance
and test results retained there. No rerun optimization or physical feedback.
Recovery preparation4793887, final physics4793888[], collector4793889 submitted
through shared helper/mendels_q/free:shared. Physical results pending.

### Separate high-T joint-edit reproduction — joint_v1_verification_recovery completed

Run `/rg/mendels_prj/alexander.z/high-t-opt/runs/joint_v1_verification_recovery`; status completed; 12 development originals, one model seed, source-specific response-calibrated z1 readout (not autonomous positions). All 72 declared conditions accounted for; physical statuses {'completed': 47, 'invalid_geometry': 25}. Frozen protocol, hashes, failures and job identities are in run artifacts including jobs.json.
node_mixed: paired 3/18, physical 21/36, design decreases 1/1 valid of 6 declared, negative conversions 0 seed pairs across 0 designs (0 by design-mean sign); pooled paired thermal-seed Δp -0.10606 ± 0.0013821.
stiffness_mixed: paired 9/18, physical 26/36, design decreases 2/3 valid of 6 declared, negative conversions 0 seed pairs across 0 designs (0 by design-mean sign); pooled paired thermal-seed Δp 0.0020626 ± 0.023992.
Development cohort only; final test untouched and model-seed SD unavailable.

### Mixed-T 200-MD shared AE, one trajectory per type — launched 2026-10-14

User requested node/stiffness mixed-T200MD data and latent–p association after
training on one trajectory/type. New sibling run `../high-t-opt/runs/mixed200_one_v1`:
shared reference16 AE with two training trajectories total, ID15/node_mixed and
ID15/stiffness_mixed (first10K IDs in originaltrain0–19, metadata-only choice).
500frames0–499 at200MD/frame, endpoint99800MD. Matched2D/4D×seeds123/456/786;
validation20–39/source; development40–119/source80; final120–199 untouched.
No p/strain/T inputs, labels or checkpoint selection; no propagator. Reuse exact
200MD code_v6 uniform-frame fit: one warmup epoch then max60,patience12,lr1e-4,
weight_decay1e-5; warmup max-source and subsequent equal-source mean coordinate
validation loss. Existing four-source one-each model is not this two-source fit.
Postfit: all frame0 latent coordinates vs physical time-slope p150–499, separately
source/temp, Pearson/Spearman, valid/total, all signed seeds and |r| mean/SD (axes
may rotate); separate physical AE reconstruction pR² at499, fitquality x/y.
Own-frame0 spans, fixed original q.1 groups,350finiteframes,min fitted axial.001.
Compatibility4D encode/backward/restore passed; three estimator tests passed;
raw/inverted physical p differed9.1e-9 on one trajectory; collector failure fixture
passed. Exact hashes/recipes/failures remain in run artifacts. Six-job array
4793969[] trains then evaluates; collector4793970 afterany; shared mendels_q,
8CPU16GB/task, no host pins. Training/evaluation pending, no correlation result yet.

### Mixed-T shared AE reduced to 50 training frames — 2026-10-14

User replaces500-frame training with first50frames. Cancelled4793969[] and
collector4793970 (qdel exit0; scheduler confirmed terminal), retaining original
`../high-t-opt/runs/mixed200_one_v1` snapshots/partial artifacts and cancellation
receipt. Fresh `runs/mixed200_one_f50_v1` retains two10K ID15 originals, shared
AE2D/4D×seeds123/456/786, same splits and optimizer. Training AND coordinate
checkpoint validation now frames0..49 (MD0..9800); all four fitted normalizers
use exactly those training frame rows. Hashed source caches remain500frames;
only postfit heldout evaluation accesses later frames. Physical p150..499 remains
unchanged; AE reconstruction at499 is explicitly temporal extrapolation.
Frozen uniform helper differs only FRAMES500→50; original snapshots unchanged.
Frame-index/config and notebook/report syntax checks passed, no redundantfit smoke.
Array4793982[] fit+evaluate, collector4793983 afterany, mendels_q8CPU16GB shared.
Fresh fits, no checkpoint reuse from cancelled run. Results pending.

### Mixed-T 200-MD one-trajectory AE — mixed200_one_f50_v1 completed

Run `/rg/mendels_prj/alexander.z/high-t-opt/runs/mixed200_one_f50_v1`; 6/6 tasks complete, 2D/4D × seeds123/456/786; shared AE training uses source ID15 at10K for each mixed-T type, frames0–49 (last9,800 MD steps); validation IDs20–39 also use frames0–49. Development IDs40–119, final120–199 untouched. Physical p is post-fit frames150–499; AE reconstruction at499 is temporal extrapolation beyond the training window. no propagator or response-based training/selection. Failures and job identities in task_status.csv and jobs.json.
node_mixed D2 AE reconstruction p R² undefined, valid/declared 0/240 (240 observed) over 0/3 metric seeds.
node_mixed D4 AE reconstruction p R² undefined, valid/declared 0/240 (240 observed) over 0/3 metric seeds.
stiffness_mixed D2 AE reconstruction p R² undefined, valid/declared 0/240 (240 observed) over 0/3 metric seeds.
stiffness_mixed D4 AE reconstruction p R² undefined, valid/declared 0/240 (240 observed) over 0/3 metric seeds.
Latent correlations are observational and axis-sign dependent; all-axis signed per-seed and |r| aggregates are in CSV. Training only at10K does not establish all-temperature coverage.

### Node-mixed autonomous rollout edit trial — node_rollout_v2 completed

Run `/rg/mendels_prj/alexander.z/high-t-opt/runs/node_rollout_v2`; frozen seed123 AE+deltaMLP, six exposed node_mixed development originals, position-only and joint position/K arms, 100 full-gradient Adam steps each. All 12 arm outcomes and 54 physical conditions accounted for; statuses {'completed': 48, 'invalid_geometry': 6}. Direct-design thermal replay rebuilds rest lengths and newly equilibrates all variants. Final IDs120–199 untouched.
position_only: paired 15/18; physical 33/36 (shared originals counted within each arm); design decreases 5/6 declared, negative conversions 0/6 designs; pooled paired Δp -0.033502 ± 0.025193 pooled network×thermal-seed SD (not pure thermal uncertainty).
joint: paired 15/18; physical 33/36 (shared originals counted within each arm); design decreases 5/6 declared, negative conversions 0/6 designs; pooled paired Δp -0.02893 ± 0.022492 pooled network×thermal-seed SD (not pure thermal uncertainty).
Model seed SD unavailable; one frozen model. The reused pilot AE reconstruction and autonomous rollout p-ratio R² are reported separately in summary.json and do not measure intervention accuracy. Physical results never selected an edit.

Recovery/recipe audit (2026-10-15): optimization4796729[], freeze4796730, physics4796731[] completed; submission interruption omitted the verification ledger entry and collector launch. Recovered scheduler record; collected existing54 receipts locally without reruns. Original IDs40/42/48/41/44/53 at0.1/1/5/10/20/30K; three paired thermal offsets0/1e6/2e6. Full199-step gradients, pfit30–199,100Adam updates lr.02; positions≤6.25% shortest incident spring, fixed boundaries, swept periodic planarity; joint mean-zero logK±.25; axial strain≥.001 and0.5–1.5 original prediction. Earliest best feasible ML score, no simulator feedback. All six geometry failures are edited ID41; valid reductions14/15 seed pairs position-only,13/15 joint. ID53 mean reduction is smaller than its thermal SD. Exact hashes/checks in frozen protocol, source manifest and compatibility receipt.

Independent audit passed:242 source hashes,18 frozen graphs,12×100-step earliest-best histories and54 saved-trajectory p fits (max recomputation error3.3e−16). Edited-design autonomous p R²: position-only .92755±.00884, joint .86169±.02123; each thermal replicate5/6 valid networks (15/18 total), SD across thermal repeats, one model seed. Predicted versus measured mean Δp R² .1118/−14.3841 and MAE .01882/.07866,5/6 networks per arm: absolute p ranking remains good but effect magnitude, especially joint edits, is unreliable. Frozen audit and script under sibling run/audit/. Notebook04 reviewed with all12 design rows and physical-failure labels; editable source keeps outputs clear.

### Matched all-four node-rollout engineering — launched 2026-10-15

User-authorized model-only comparison with `../high-t-opt/runs/node_rollout_v2`, new run `node_rollout_all4_v1`. Same six original node_mixed IDs40/42/48/41/44/53 at0.1/1/5/10/20/30K, position-only/joint edits,100Adam steps lr.02, full199-step rollout and physical pfit30–199, identical geometry/axial constraints and earliest-best ML-only selection. All18 graphs freeze before54 final thermal conditions (three paired seeds); final120–199 untouched. No simulator-selected initialization or feedback.
Frozen all-four seed1232D AE+deltaMLP;80train trajectories (20/source,40paired topology identities), validation8/8node and7/7stiffness low/mixed;200frames at1000MD. Different saved training/validation recipes: model comparison, not isolated data ablation. New six-original AE pR² h99/199 .9423/.9556, autonomous .9432/.9601,6/6each; no model-seed SD. Full-gradient check and6/6pristine feasibility passed; inherited scientific code byte-identical, actualmanifest/checkpoint checks and2failure-accounting tests passed.
Optimize4797190[], freeze4797191, physics4797192[], collector4797193 submitted through shared helper, mendels_q/free:shared. Optimize4CPU8GB (measured peak4.64GiB), freeze2CPU6GB, physics1CPU2GB. Comparison retains all failures and reports same-seed cases valid in both models, alongside full declared counts. Exact recipes, hashes, model-training provenance and new evaluation frozen in run artifacts. Results pending; notebook05 reads paired comparison.

### Matched all-four node-rollout trial — node_rollout_all4_v1 completed

Run `/rg/mendels_prj/alexander.z/high-t-opt/runs/node_rollout_all4_v1`; frozen all-four-source seed123 AE+deltaMLP, six exposed node_mixed development originals, position-only and joint position/K arms, 100 full-gradient Adam steps each. All 12 arm outcomes and 54 physical conditions accounted for; statuses {'completed': 48, 'invalid_geometry': 6}. Direct-design thermal replay rebuilds rest lengths and newly equilibrates all variants. Final IDs120–199 untouched.
position_only: paired 15/18; physical 33/36 (shared originals counted within each arm); design decreases 5/6 declared, negative conversions 0/6 designs; pooled paired Δp -0.033997 ± 0.025386 network×thermal-seed SD.
joint: paired 15/18; physical 33/36 (shared originals counted within each arm); design decreases 5/6 declared, negative conversions 0/6 designs; pooled paired Δp -0.022613 ± 0.018309 network×thermal-seed SD.
Matched position_only comparison with node_rollout_v2: valid all-four 15/18, prior 15/18, common 15/18; mean complete-case Δ(Δp) -0.00049541. This is descriptive, not winner selection.
Matched joint comparison with node_rollout_v2: valid all-four 15/18, prior 15/18, common 15/18; mean complete-case Δ(Δp) 0.0063173. This is descriptive, not winner selection.
Model seed SD unavailable; one frozen model. New all-four AE reconstruction and autonomous rollout p-ratio R² are reported separately in summary.json and do not measure intervention accuracy. Physical results never selected an edit.

All-four final audit and sibling cleanup (2026-10-15):253 source hashes,18 graphs,12×100-step selection histories and54 saved physical p fits independently verified; max p discrepancy3.3e−16. Original physical responses match prior run exactly. Both arms decrease14/15 valid paired responses; ID41 invalid geometry3/3 perarm, alloutcomes retained. Edited-design autonomous p R² position-only .97923±.00428 and joint .93754±.00993,5/6 networks perthermalrepeat (15/18total); SD across3thermalrepeats, one modelseed. Δp-prediction R² .135/−27.363 (5/6each) remains weak despite better absolute response prediction. No convincing engineering gain: common-case mean ΔΔp−.000495 position-only,+.006317joint.
User requested no notebooks. Deleted sibling's five editable notebooks; moved ten prepare/submit commands into scripts/, six setup records into diagnostics/, retained high_t_opt/ and tests/, removed active caches and collector notebook execution. All5486 frozen run-tree entries and21 protocol/source-manifest hashes unchanged. Ten module CLI checks and13tests passed. Final audit/reproducer under sibling diagnostics/node_rollout_all4_audit.json and scripts/audit_all4_results.py; cleanup ledger in diagnostics/cleanup_log.json. No notebook generation or new experiments.

### Historical AE-guided high-positive mixed-T transfer — predeclared 2026-10-15

User requests retrying the original successful AE-guided method on high-T and final verification. Planned sibling run `high_t_opt/runs/historical_ae_high_t_v1`: freeze original seed786 2D Reid/low-T AE and unchanged historical low-T affine z1 readout; no fitting or propagator. Before screening, fix cohort rule: node_mixed development IDs40–119, top two valid positive original time-fit p values within each T5/10/20/30K, ties ascending ID. Evaluate original trajectories only, frames30–199, fixed frame0 quantile.1 sides; retain all screening rows and hashes. This is positive-response-selected development, not a held-out reliability test; final IDs120–199 untouched.

Compare positions-only and joint mean-zero logK bounded±.25, up to1200 normalized block-gradient updates with strict ML-decrease backtracking .05/.025/.0125/.00625; earliest lowest feasible ML score including original. Position radius one shortest incident spring; fixed topology/box/boundary groups. Reuse current swept periodic planarity in addition to historical length/separation constraints: deliberately stricter than the original study. One permuted joint control per original, seed123+ID, geometry-only shrinking recorded without claiming norm matching. Freeze/hash all designs before final LAMMPS; never use verification to revise/select designs.

Final verification: archived current-dataset temperature/integrator/cadence, new direct-design minimization/equilibration with geometric rest lengths, original thermal seed plus offsets0/1000000/2000000 paired across variants. Physical p from separate axial/transverse affine time fits over frames30–199, minus slope ratio; axial total≥.001, trajectory crossing failures retained. Planned eight originals × four variants × three seeds =96 conditions if screening yields two positives per temperature. Report every failure and valid/total count; thermal SD is not model-seed SD. Compatibility/source audits and job identities pending; historical proxy is not an autonomous position prediction.

Prelaunch screening completed80/80valid originals; selected5K96/65,10K85/115,20K107/71,30K53/94 (original p.324721/.224662,.378694/.364741,.381685/.350299,.362645/.335703). Selected8source trajectories have zero fractional image jumps abovehalfbox (maxstep.01119). Freeze a measurement-only improvement beforeoptimization: append xu/yu dump fields to archived scripts and use unwrapped physical positions for final p fits; preserve archived dynamics and save wrapped coordinates for contact checks, with image-jump and wrapped/unwrapped metric audits. Screening unchanged because no image jumps were found. This usescurrentfit30–199, distinct fromhistoricalthermalstudy'sall200framefit.

Frozen historical AE diagnostic on selected8: reconstructed-position time-fit p R²−124.635668, MAE.385198,8/8valid (170/170fitframes each); one modelseed786, no autonomousprediction. Narrow positive-response range affectsR² but largeMAE also indicates poortransfer. Physicalinverseerror<2.3e−7; preparedAE tensorwiseidenticaltooriginalcheckpointSHA62d9476c47f4024df0395d7dc14d4942a86f5c1baafb438ceb3ec6681be6dcc7. Keep the predeclaredengineeringrun unchanged: reconstruction performance alone neither establishes nor refutes useful interventiongradients. Diagnostic script/data hashes storedwithrun; no responsebasedmodelselection.

### Historical AE high-T positive-network transfer — launched 2026-10-15

User-authorized `../high-t-opt/runs/historical_ae_high_t_v1`: original frozen2D seed786 Reid/low-T AE + unchanged low-T affine z1 readout; no new fit/propagator. Node_mixed development selection fixed before screening: top2validpositive originalp per5/10/20/30K amongIDs40–119, all80screenedvalid; selected96/65,85/115,107/71,53/94. This is response-screeneddevelopment, notfinal-test reliability.
Positions-only/joint logK±.25 (mean-zero),1200normalizedgradient updates maximum, strictMLdescent/backtracking, radius1 shortestincidentbond, current sweptperiodicplanarity. One jointpermutationcontrol peroriginal(seed123+ID); earliestlowestfeasibleMLscore. Eightoriginals+24edited/controlfinals globallyhashed before96pairedthermalconditions. Archivedtemp/integrator/cadence, rebuiltgeometricrestlengths/new equilibration; addxu/yu observationonly; physicaltimefit30–199 fixedoriginalq.1groups, all200framecontactaudit. Reportallfailures; noLAMMPSfeedback.
FrozenAE reconstructionphysicalp R²−124.635668,MAE.385198,8/8valid; noautonomousmetric. ExactoldAEweights verified; noresponsebasedmodelselection. Compatibility8/8zeroparity,16/16gradientblocks(maxrelative.00643), oneprojectedupdateperarm andcontrol passed, peak741MiB; twoverifier/failureaccountingtests passed.
Submitted sharedmendels_q jobs: optimize4797406[] (4CPU4GB),freeze4797407(2CPU4GB),verify4797408[](1CPU2GB),collect4797411(1CPU2GB),placefree:shared. Freezeafteranyoptimization retainsfailedarms; physicsafterokglobalfreeze; collectorafteranyphysics. ProtocolSHA845ae8724ab81701832e93d39bdae62c3d100866d4070b9851132603441715ac; source_manifestSHAe5cb463f81ec97aeea5ebbb7e39e4d436a7ce6e69eacd2868c0fe494f795d283. Exactcode/source/split/seed/job hashes inrun; tests in siblingtests anddiagnostics. Finalresults pending; no notebooks.

### Historical AE high-T positive-network transfer — completed 2026-10-15

`../high-t-opt/runs/historical_ae_high_t_v1`: all16ML optimizations and8permutedcontrols frozen; all96thermal conditions collected, no missing/solver/optimizer failures. Original24/24 andcontrol24/24 geometricallyvalid; position-only0/24 andjoint0/24 valid (all48MLtrajectories have spring contacts/crossings). Thus0/8valid engineerednetworks perMLarm and no valid negativeconversion; meanphysicalMLΔp undefined underdeclaredgeometrycriterion. Contacts appear in14–178 savedframes forpositions,22–174 forjoint;11/24eacharm alreadycontacting at firstpostequilibration frame. Threejoint thermalrealizations have rawnegativep, allinvalidgeometry and notsuccesses.
Control meanpairedΔp−.02850355 (24/24validpairs,7/8networkmeanslower,22/24seedpairslower), no negativeconversion. Controls geometryshrunk to.5 for7/8 and.25 for1/8, so notmatchededitmagnitude. HistoricalAEproxy improvement didnotestablish physicallyvalid high-Tengineering. Source-manifest131/131hashes and allfinalsummaryartifacthashesverified. Samejobs4797406[]/4797407/4797408[]/4797411; oneAEseed786, pairedthermaloffsets0/1e6/2e6, nofuturephysicsfeedback/modelrevision. FrozenreconstructionpR²−124.635668,8/8valid remainsseparate; noautonomousmodel.

Contact audit: all32/32 frozen original/edited/control graphs contact-free under frozenplanaritychecker; contacts emerge duringphysicalreplay. PerMLarm11/24alreadycontactatfirstpostequilibrationframe and13/24developcontactlater (firstframes0–102position,0–101joint). RepresentativeID96seed904394 independentlyrecomputedfromNPZ: bothMLarms firstcontactframe7, original/controlnevercontact. This locates onsetbutdoesnotidentifyauniquephysicalmechanism.

### Smaller edits and stiffness-only follow-up — predeclared 2026-10-15

User requests smaller position changes and stiffness-only engineering after historical_ae_high_t_v1 produced0/48geometricallyvalidMLthermal trajectories. New `../high-t-opt/runs/historical_ae_small_edits_v2`: same8pristine node_mixed development originals(5K96/65,10K85/115,20K107/71,30K53/94), frozenhistorical2DAEseed786 + unchangedlow-Taffinez1 readout, nofit/propagator/newresponse screening. Reusefrozenmodel andpostfitAEdiagnostics; finalIDs120–199untouched.
Compare stiffness_only (allinitialpositions exactlyfixed, q=0) versus joint (node displacement≤5% shortestoriginalincidentbond, qradius.2 versusprior4). Both mean-zero active logK±.25 (Kfactor exp±.25), same1200normalizedgradientML-onlyupdatesmaximum, strictbacktracking .05/.025/.0125/.00625, earliestlowestfeasibleMLscore includingoriginal, samegeometricchecks. Onejointpermutationcontrol peroriginal(seed123+ID), geometry-onlyshrinking reported; 8originals+16ML+8controls ×3thermaloffsets0/1e6/2e6 =96plannedconditions. Freezeallfinalgraphs/inputs globallybeforeLAMMPS; unchangedarchivedtemperature/integrator/cadence, newdirectdesignminimization/equilibration, xu/yu physicaltimefits30–199 andall200savedframecontactchecks.
This targeteddevelopmentfollowup changesallowededits using priorstudy feedback; it is not a blindreplication. No simulationfeedback within the newoptimization. Smallerinitialedits do notguarantee validityduringphysicalmotion. Everydeclaredresult/failure retained, thermalSDseparatefrommodelseed. Codechecks/jobIDs pending; oldrunssnapshots/results preserved.

Prelaunch user revision: cap position edits TENtimes belowpreviousrun, i.e.10% shortestincidentbond (qradius.4), replacingproposed5%/qradius.2 beforeanyoptimization. Stiffness-onlyq=0 andallotherdeclaredchoices unchanged.

### Stiffness-only and ten-times-smaller joint edits — launched 2026-10-15

`../high-t-opt/runs/historical_ae_small_edits_v2`, user-authorizedfollowup. Same8originalnode_mixedIDs96/65at5K,85/115at10K,107/71at20K,53/94at30K andfrozen2Dseed786AE/unchangedlowTz1readout. Norescreening/newfit/propagator. Stiffness-onlyq=0 versusjointqradius.4 (10%shortestincidentbond, userrevisionfrominitial5%proposal), bothzero-meanlogK±.25; same1200normalizedgradientML-onlyupdatesmaximumandstrictdescentbacktracking. Original+twoMLarms+jointpermutationcontrol×3pairedthermaloffsets =96declaredphysicalconditions. Allfinaldesignshashedbeforearchivedthermalverification; xu/yuOLS30–199, all200savedframecontacts; everyfailure retained.
Eightoriginalzeroparity/16FDblocks passed(maxrelative.00643),16boundedone-stepupdatesaccepted, stiffness-onlygeometrybitexactandqmax0, jointcapchecked; fivefocusedcontract/verificationtestspassed. PeakcompatibilityRSS746MiB. Originalv1hashesunchanged; code/runtime/model/evaluationreusedfromfrozenparent. AEreconstructionpR²−124.635668(valid8/8), noautonomousmetric; no reevaluation/retrainingneeded.
Jobsoptimize4797587[](4CPU4GB),freeze4797588(2CPU4GB),verify4797590[](1CPU2GB),collect4797591(1CPU2GB),sharedmendels_q/free:shared. ProtocolSHA805730158c463f8120586018f89f590781df2ce473d4727227beb9f745dfa34a; source_manifestSHA926cecee676fe3c430c6636649a6ef5c8e2ae3d5808665c253b2197b6e1de3e7. Newrecipeinformedbypriorverification, butnosimulatorfeedbackwithinoptimization andnofinaltestaccess. Results pending. Reproducibletestsandreceiptsunder siblingtests/diagnostics; no notebooks.

### Stiffness-only and ten-times-smaller joint edits — completed 2026-10-15

`../high-t-opt/runs/historical_ae_small_edits_v2`: all16ML+8control designs frozen and96/96thermalconditions valid; no crossings in200savedframes each, no response/solver/optimizer failures or missingconditions. Stiffness-only meanpairedΔp−.000268997,6/8networkmeanslower and13/24seedpairslower (24/24validpairs). Joint10%cap meanΔp−.018125233,7/8networkmeanslower and20/24seedpairslower(24/24valid). Permutedjointcontrol meanΔp−.004259197,7/8networkmeanslower,17/24seedpairslower(24/24valid). Nonegativeconversioninanyarm. Jointoutperformscontrolmeanin7/8networks, descriptiveonly; oneAEseed786/threepairedthermalseedspernetwork, reusedpositive-response-selecteddevelopmentcohort.
The smallereditrecipe avoidsallgeometryfailuresseeninpriorlarge-editstudy, but doesnotestablishgeneralreliability. Stiffness-onlyeffectnegligibleonaverage; jointimprovementmodest. No newmodel/retraining, samehistoricalresponse-calibratedproxy; frozenAEreconstructionpR²−124.635668(8/8valid), noautonomousmetric. All133sourcehashes andfinalsummaryartifacthashesverified; originalthermalmeansexactlymatchpriorrun. Jobs4797587[]/4797588/4797590[]/4797591 completewithallplannedoutcomes; resultsreportedwithoutphysicalwinnerselection.

### Wider stiffness bounds first — predeclared 2026-10-15

User authorizes larger caps first, after the small-edit study. New sibling run `historical_ae_wider_stiffness_v3` compares joint log-stiffness bounds±0.5 and±1.0 (K/K0≈0.607–1.649 and0.368–2.718), keeping the position cap at10% shortest original incident spring (q radius.4). Both enforce zero mean active logK. Current normalized-gradient/strict-ML-descent optimizer remains unchanged to isolate cap changes; Adam is not introduced in this study. Same1200update maximum, backtracking .05/.025/.0125/.00625, earliest minimum feasible ML score including original, fixed topology/box/boundaries and swept periodic planarity.
Same8pristine node_mixed originals96/65 at5K,85/115 at10K,107/71 at20K,53/94 at30K; frozen historical2D seed786 AE and unchanged low-T affine z1 response proxy, no new fitting/screening/propagator. No shuffled controls per user request. Original+joint_k05+joint_k10 ×8networks ×3pairedthermaloffsets0/1e6/2e6 =72declaredconditions,48paired comparisons. Freeze all24graphs and physical inputs before anyLAMMPS; same archived thermal settings, geometric rest lengths/new equilibration, unwrapped xu/yu slope-ratio pfit30–199 and all200savedframe contacts. Retain all failures/outcomes and original baselines; never select an edit/restart using physics.
Development follow-up informed by previous results, not untouched engineering reliability. Reuse frozen checkpoint diagnostics (AE reconstructionpR²−124.635668,8/8valid; no autonomousmetric). Old artifacts preserved; implementation checks/jobs pending.

Read-only v2 cap audit supports testing widerbounds: ineacharm3516/3518uniquespringlogs within1e−4of±.25; joint775/776movablenodesatq≈.4. Stiffness-only124–215updates, joint429–1045; all16stoppedfornoacceptableMLstep before1200, so simplyincreasingiterationbudgetisnotmotivated. Capoccupancydoesnotpredictphysicalimprovement.

### Wider stiffness bounds, unchanged 10% geometry cap — launched 2026-10-15

User-authorized `../high-t-opt/runs/historical_ae_wider_stiffness_v3`: two joint arms `joint_k05`/`joint_k10`, zero-mean logK bounds±.5/±1, sameqradius.4 (10%shortestincidentbond). Same8pristine node_mixed originals96/65at5K,85/115at10K,107/71at20K,53/94at30K; frozen2DAEseed786 andunchangedhistorical lowTz1responseproxy. Currentnormalizedgradient/strictMLdescentrecipe staysfixed(1200max,.05/.025/.0125/.00625backtracking); noAdamchange/newfit/rescreening/propagator. No shuffledcontrols peruser;8originals+16MLdesigns×3pairedthermaloffsets =72physicalconditions/48pairs. Allfinalgraphs/inputsfreeze beforeLAMMPS, samearchivedthermalsettings, xu/yufit30–199, all200savedframecontacts, allfailuresreported.
V2cap audit:3516/3518springeditsat±.25ineacharm, joint775/776movablenodesatpositioncap; allstoppedbefore1200, so widerKtestsabindingconstraint. Audit+reproducer saved siblingdiagnostics/scripts. V3bounded8originalparity/16FDblocks pass(maxrelative.00643),16one-stepupdatesaccepted; fivefocusedtests coveractualcaps, zeromean, geometry, 72/48failureaccounting andoldrunhashpreservation. PeakRSS744MiB; prepared133sourcehashespass. ReusefrozenAEreconstructionpR²−124.635668(8/8valid), noautonomousmetric.
Submittedoptimize4797686[](4CPU4GB),freeze4797687(2CPU4GB),verify4797688[](1CPU2GB),collect4797690(1CPU2GB),mendels_q/free:shared. ProtocolSHAd972f35928f20d3441fa1477ed9c85eff963ec5984756e18c1bf3e74545f3b9c; source_manifestSHA08e6c31caf8f8d96a09e2da51a7a204e88c5e48808f35dd282d2405b148191ae. Freshoriginalstarts; noMLdesignselectionfromphysicalresults. Developmentfollowupmotivatedbypriorresults, notheldoutreliability. Results pending; no notebooks.

### Wider stiffness bounds — results collected 2026-10-16

`../high-t-opt/runs/historical_ae_wider_stiffness_v3`: all16MLdesigns and8originals verified,72/72physicalconditions completed/valid; no trajectorycontacts, invalidresponses, optimizer/solver failures or missingconditions. joint_k05: meanpairedΔp−.011777720,5/8networkmeanslower,16/24seedpairslower,24/24validpairs. joint_k10: meanΔp+.011085683,3/8networkmeanslower,9/24seedpairslower,24/24validpairs. Nonegativeconversion. NetworkΔpSD .03016989/.04621202 respectively; poolednetwork×seedSD .03116232/.05310847, not purethermalor modelseeduncertainty.
Earlierjoint±.25 withsame10%geometrycap: meanΔp−.018125233,7/8lower. Widercapshurtmeanresponse despiteall16proxydecreases; no validnegativepdesign. Alloriginalthermalmeansexactlymatchv2. This is evidenceofweakinterventionpredictionbythecalibratedlatentproxy, notgeometryfailureorproofthatmoreiterationswillhelp. Reuseddevelopmentcohort/oneAEseed786, notheldoutreliability; noAdamchangeornewfit. All133sourcehashes andsummaryartifacthashesverified. Jobs4797686[]/4797687/4797688[]/4797690, exactfrozenrecipe/inputs/results retained; nofutureexperimentlaunchedfromtheseoutcomes.


### All-four-source AE-only joint editing — declared 2026-10-16

User chose the newer node/stiffness low/mixed-temperature AE rather than another historical seed786 trial. Planned sibling run `all4_ae_joint_adam_v1`: frozen reference16 2D seed123 AE, checkpoint SHA3662a61b533761a252cec48847b476ca05bb65c79bd77489c12da89068e520fb; 80 training trajectories/40 paired structures, IDs0–19 per source. No AE retraining or propagator. New downstream response-calibrated affine readout uses both frame-zero latent coordinates, train-only standardization and fixed ridge alpha1 with unpenalized intercept; targets are original fixed-q.1-boundary physical strain-vs-frame p fits30–199. Validation8/8/7/7 by source is diagnostic only; no response-based checkpoint or hyperparameter selection. This proxy is not autonomous prediction of positions.
One joint Adam arm: lr.02, max1200 updates, patience50 with min_delta1e-5; zero-mean logK±.25, position radius.4 (10% shortest incident spring), fixed boundaries/topology/box, swept periodic planarity and blocking-node masking. Earliest lowest feasible ML score including original; start from the same eight pristine positive node_mixed development originals96/65,85/115,107/71,53/94 at5/10/20/30K. No shuffled controls; eight originals plus eight edited designs, three paired thermal seeds =48 final physical conditions. Freeze all designs before LAMMPS; retain archived thermal settings and report all failures. Final IDs120–199 unused. This changes model, readout and optimizer together, not an isolated Adam comparison; reused development data does not establish held-out reliability.
Upfront readout diagnostic: all80train and30validation targets valid. Validation downstream readout R²/MAE: node_low .544/.266 (8/8), node_mixed .587/.271 (8/8), stiffness_low −.114/.265 (7/7), stiffness_mixed −.215/.276 (7/7). Weak stiffness-source readout is recorded without retuning. Separate frozen-AE reconstruction evaluation and implementation checks pending; no jobs launched yet.


Preparation resumed 2026-10-17 after interruption before launch. Frozen all-four AE observed-trajectory reconstruction on the selected eight high-T originals: physical p R² −1.82170745, MAE .06942887, 8/8 valid, frames30–199; no autonomous metric. Separate downstream frame-zero readout on this selected cohort: R² −43.55556, MAE .293015, 8/8; two proxy-negative originals remain physically positive. Neither diagnostic was used to retune the frozen model/readout/recipe. All four training dataset hashes match the recorded manifest. Eight zero-edit checks passed (maximum latent error8.17e−8), all16 stiffness/position finite-difference blocks passed (maximum relative error3.23e−6), and all eight bounded one-step Adam updates passed. Focused tests verify binding stiffness/position projections and all48 physical conditions remain reported with one failed optimization (synthetic45completed+3failed; not physical evidence). Run submission pending installation; no new scientific outcome yet.


### All-four-source AE-only joint trial — launched 2026-10-17

`../high-t-opt/runs/all4_ae_joint_adam_v1` submitted through the shared helper: optimize4800093[], freeze4800094, verify4800095[], collect4800096, mendels_q/free:shared. Same declared model/readout/Adam recipe and eight original development networks; final-test boundary unchanged. Optimize4CPU4GB, freeze2CPU4GB, verify1CPU2GB, collect1CPU2GB. All151 frozen source hashes independently verified. ProtocolSHAab36e6a0da410c8bde020a810ac32881f0c73e1ddb24a3bbdae1324db2c6f1a5; source_manifestSHA3469fe3dadea02d272b7639e693595b1dfa9cc3970c2e89f0b2782107a692bb8. All final designs are hashed before48 final physical conditions; all optimization/physics failures remain reported. Jobs are submitted; physical results pending. Active scripts and frozen tests/provenance are organized under the sibling project; no notebooks generated.


### All-four-source AE-only joint trial — completed 2026-10-17

`../high-t-opt/runs/all4_ae_joint_adam_v1`: all8 optimizations frozen; all48 final physical conditions completed/valid, no detected trajectory contacts, invalid responses, missing or failed cases. Joint mean paired Δp−.0134757233 (24/24 valid pairs),6/8 network means lower,17/24 thermal pairs lower; no negative conversions. Across-network ΔpSD .0181040; pooled network×thermal SD .0199485, not model-seed uncertainty. Same8 response-screened development originals, one modelseed123; not held-out reliability. All final-summary artifact hashes verified. Jobs4800093[]/4800094/4800095[]/4800096. Downstream response-calibrated proxy and observed-trajectory AE reconstruction diagnostics remain distinct from physical intervention results.


### Reduced-temperature optimization — declared 2026-10-17

User requests working physical optimization on `~/data/mini_temperature_200_1500frames_reduced_temperature`. Inventory: four branches ×200 trajectories×1500frames, cadence200MD. Both low branches (T1e−7K) have all200 trajectory hashes, archived network exports and compression scripts identical to the prior200MD dataset; frozen joint_low seed123 AE/propagator can be reused without retraining. New mixed branches span .01/.1/1/2/4/6K and differ from prior trajectories; no transfer claim yet. Low-T model trained20node+20stiffness original trajectories, IDs0..19/source, frames0..499. AE SHA9c40cc31e08738276f82dbf58f3d9371d235dbb50b61fef8e391bf817b7aec97. No response enters AE/propagator training or checkpoint selection.
New sibling study `reduced_temperature_opt_v1`: three predeclared joint-edit objectives: train-only standardized ridge(alpha1) on frame0 latent2D; same ridge on latent2D plus pooled16D learned reference context; frozen autonomous499-transition rollout with gradients detached every10transitions, edited static context/decoder live. Both readouts use40train originals only, validation40diagnostic only; calibrated scores are not autonomous positions. Rollout forward/objective is unchanged by truncation; no observed future frames enter engineering. Primary response is physical fixed-original-q.1 strain-time OLS150..499, preserving30,000MD fit start. For rollout constrain fitted axial strain≥.001 and axial slope0.5–1.5 original prediction.
Common budget200Adamupdates, lr.02, patience50/min_delta1e−5, zero-mean logK±.25, positions≤10% shortest incident spring, fixed box/topology/boundaries, swept periodic planarity, blocking-node masking; earliest minimum feasible ML score including original. Select4highestpositive validp per low source among developmentIDs40..79 (tiesascendingID): node73/53/71/49, stiffness64/69/55/78;80/80 screening fits valid. Screening script/data hashes and all outcomes retained. IDs80..119 reserved for prospective engineering validation;120..199 untouched. Start from originals, no simulator-selected engineered initialization or within-search feedback.
Eight originals+24edited designs×3paired thermal seeds =96 final physical conditions; no shuffled controls. Freeze every final design before LAMMPS. Preserve archived20k-equilibration/299800-compression-step thermal protocol, dt.01/200MD output/1500frames, actualT and integrator; primaryp150..499, contact audit all1500savedframes. Reused development comparison, one frozen model seed; no reliability or negative-response claim before verification. Implementation and compatibility checks underway; no new jobs yet.


Frozen reduced-temperature transfer diagnostic launched2026-10-17 as4800122[].zeus-master, four source tasks8CPU16GB each,mendels_q/free:shared. Run `../high-t-opt/runs/reduced_temperature_transfer_v1`: existingjoint_low seed123 AE+propagator only, no newfit/checkpointselection. All four new-data branches, validationIDs20..39/source, observed500frames/499autonomous transitions at200MD; separate AE/rollout physicalpOLS150..499, fixedoriginalq.1groups, ownframe0 spans, absaxialstrain≥.001. All declared80 validation cases retained; nofinaltest. Source/checkpoint/runtime/evaluationrecipe hashes frozen: protocol6ba13e6ce744428ab5c0798da013b874942973c7af719ea0ca12dff14faa2216, source_manifest1e68271b9911f1803d60e95623bf80c03c36503ad43ff7ffe34fb8a458f52123. Evaluation scriptunder sibling scripts; results pending.


### Frozen reduced-temperature transfer — completed 2026-10-17

`../high-t-opt/runs/reduced_temperature_transfer_v1`, job4800122[], frozenjoint_low seed123,80validation originals (20/source), no training/selection/finaltest. PhysicalpOLS150–499 on500frames at200MD; AE reconstruction and499-transition autonomous rollout separate. Source AE R²/MAE(valid/total), rollout R²/MAE(valid/total):
node_low: AE 0.964991/0.055682 (20/20), rollout 0.964430/0.050485 (20/20).
stiffness_low: AE 0.899268/0.055839 (20/20), rollout 0.718704/0.104072 (20/20).
node_mixed: AE -3.188863/0.328983 (17/20), rollout 0.891715/0.077601 (20/20).
stiffness_mixed: AE -0.480427/0.271106 (18/20), rollout 0.431963/0.165121 (20/20).
One modelseed, no seedSD. All80raw targets valid; invalid AE fitted responses retained in counts. Row hashes verified. Lower mixed-temperature rollout transfer is useful especially fornode networks, but observed-state AE reconstruction and stiffness response remain weaker. These are predictive diagnostics, not evidence of successful interventions.


### Reduced-temperature optimization — launched 2026-10-17

`../high-t-opt/runs/reduced_temperature_opt_v1`: all three predeclared arms submitted on the same eight original low-T networks. ae_z4800132[], ae_context4800133[], rollout4800134[], globalfreeze4800135, final96-condition physics4800136[], collector4800137; sharedmendels_q/free:shared, fourCPU/task, static4GB androllout24GB, atmost4concurrenttasks perarm. Largeststiffness69 (328nodes/936springs) measured13.98GiB onegradient;24GB providesheadroom. Frozen162sourcefiles independentlyverified; protocolSHA63ff4318e6bfec4503b98ae2e748f64db08831fd8107254a76a8b17a665851fa, source_manifestSHA1fd307050bef84faef05cfb19ab4c8d5f5cf170c39939d233e61ed235658b3f4.
Exact500-frame forwardp/slope parity with/without truncation passed; locallyfrozen-boundary finite differences agree with stiffness/position truncatedgradients (relative1.77e−7/7.47e−10). Largestcasezeroeditlatenterror2.46e−8 andoriginalphysicalexport/fixednodes/topology/box exact. Synthetic failureaccounting96conditions (93completed+3optimizerfailed),72pairs/24designs passed; notphysicalresults. Train-onlyridge2D/18Dcoefficients independentlyreproduced. Nonaccepted staging/network submission attempts andcorrected sharedpath submission are retained underdiagnostics; no stagingjobaccepted. Optimizersrunning; physicsblockeduntilallfinaldesignsarefrozen. No newtraining or physicalinterventionresult yet.


### Mixed-temperature-trained AE engineering — declared 2026-10-17

Corrected scope: train fresh AEs on both new mixed-temperature node/stiffness branches (.01/.1/1/2/4/6K), then engineer at1/2/4/6K. Sibling `mixed_temperature_ae_opt_v1`; matched reference16 latent2D/4D, seed123, trainIDs0–19/source and validation20–39/source. Fifty evenly spaced original frames0–499 per trajectory (200MD original cadence), 40 train/40 validation trajectories. One warmup epoch then ≤60 uniform coordinate-MSE epochs, batch32/lr1e−4/wd1e−5/clip1/patience12/min_delta1e−8, equal-source coordinate validation checkpoint including epoch0. No response supervision/selection, no propagator or pretrained initialization. Post-fit AE physical p R²/MAE and valid/total reported separately by source and temperature on full observed500frames, fixed q.1 boundary strain-time OLS150–499 using own frame0 spans.
Two fixed train-only ridge(alpha1) proxies per AE: latent alone and latent+16D reference context; validation diagnostic only. These calibrated scalar readouts are not autonomous predicted positions. Eight positive-p development originals selected by highest original p per source×temperature amongIDs40–79: node65/49/73/53 and stiffness64/49/55/60 at1/2/4/6K respectively; screening80/80 valid. IDs80–119 reserved,120–199 untouched. Four arms×8 originals=32 joint designs: Adam≤200/lr.02/patience50/min_delta1e−5, zero-mean logK±.25, positions≤10% incident spring, fixed boundaries/box/topology, swept periodic geometry constraints; earliest minimum feasible ML score including original. Global model/readout freeze before search and all final graphs hashed before physics. Eight originals+32 edits×3 paired thermal seeds=120 final conditions, original archived temperatures and simulation settings; primary p150–499, contact audit all1500frames. No shuffled controls or simulator feedback. One model seed and screened development cohort; no reliability claim. Preparation/review underway; job identities and hashes to follow.


### Mixed-temperature-trained AE engineering — launched 2026-10-17

`../high-t-opt/runs/mixed_temperature_ae_opt_v1` full dependency chain submitted through shared zeus helper: fresh2D/4D training4800167[], model/readout freeze4800168,32optimizations4800169[], designfreeze4800170,120-condition finalphysics4800171[], collector4800172. Shared mendels_q/free:shared; training8CPU16GB, optimization4CPU4GB, verification1CPU2GB. ProtocolSHA89e08d9a9a9a3e11643e69f6cb7c31ae87b89ac39a592e768d1ed9f6a9d241a3; source_manifestSHA3afced8df59ed6d561efad29d564209fc7e18bffd92a7a2e4043b73b6cca79bc;146/146 source hashes independently verified after install. Focused4D adapter test: zero-edit error1.14e−9; stiffness/position finite-difference relative errors≤1.26e−5 for both heads. Existing4D checkpoint used for API testing only, never training initialization. Eight archived thermal scripts preserve original-seed replay exactly. Failure fixture retains120conditions/96pairs/32designs with one optimizer failure producing3explicit failed conditions. Warmup checkpoint uses max-source coordinate validation; subsequent uniform fit uses equal-source mean, both p-free. No new physical outcome yet.


### Mixed-temperature-trained AE engineering — interim 2026-10-17

Both fresh AEs and32/32 optimizations completed; model receipts/checkpoint/readout/AE-evaluation hashes verified. Validation reconstruction physicalpOLS150–499 R²/MAE:2D node .878105/.112010 (20/20), stiffness .353181/.178722 (20/20);4D node .923996/.082131 (20/20), stiffness .337844/.156022 (20/20). One seed123; no autonomous model. Best uniform coordinate epochs29/51. IDs0–19/source contain no6K training trajectories despite the overall mixed source spanning.01–6K;6K is represented in validation/engineering, so it is temperature extrapolation here.
Final LAMMPS interim snapshot107/120 completed and valid, no detected contacts or negatives; verification4800171[3]/[4] still running, collector4800172 dependency-held. Incomplete arm paired meanΔp (lower/valid pairs):2D latent −.008186 (16/23),2D latent+context −.023060 (19/21),4D latent −.020850 (18/21),4D latent+context −.012502 (14/18); differing completed cohorts prohibit final arm ranking. All32 designs frozen beforephysics, designSHA550d1b05b4a103cb36eef1fe6763b280e3f48b366eb9274fd2a57bf5f8fb959d. Pending13 conditions retained; no design revision or physical-result selection.


### Single-network 1 K stiffness-cap probe — declared 2026-10-17

User stops new multi-temperature sweeps and requests mechanism-focused improvement. `node65_1k_stiffness_cap_v1`: pristine node_mixed65 at1K, frozen mixed-trained2D seed123 AE + ae_context ridge; only change logK cap±.25→±.5. Position cap remains10% shortest incident spring, Adam200max/lr.02/patience50/min_delta1e−5, fixed boundary/box/topology, swept periodic constraints and earliest lowest feasible ML score unchanged. Parent trial had279/352 springs at cap;72steps/patience stop; predictedp .0190357→−.0649799 but physical three-seed mean .2596525→.2417843. This is a development diagnostic of cap limitation and readout overprediction, not reliability evidence. Start original, never warm-start from physically evaluated edited designs. Freeze model/recipe/source before optimization and final design before physics;3thermal seeds904363/1904363/2904363, archived1K protocol and pOLS150–499/contact audit1500frames. Reuse hashed prior original and old-cap physical baselines; no new controls, training, model selection or simulator feedback. Implementation pending.


Single-network1K cap probe launched2026-10-17: optimizer4800578 completed79steps/patience50, same originalscore .0190356948, selected proxy−.1045625514 (priorcap−.0649798941). Frozen graphSHAef9e79a61093aa19eff36ac9bd0db41d014f4ebed11797be2026fcc9beab7775. Three-seed finalverification4800579[], collector4800580, mendels_q/free:shared;opt4CPU4GB/verify1CPU2GB. ProtocolSHA0f2f90c24ebdd9a28ba71413378a094120f02de592431120c0e9116bc72a599d; source_manifestSHA6f8a1e2e17054446988d11b1dc2daf17ce76a59b87ae2297df4ecddb1f643545;134/134 frozenfiles independentlyverified. Existing parent diagnostic:76/124 nodes at positioncap (77moved), all72 oldsteps fullaccepted/no backtracking/masking; physical pairedΔ−.0178682 SD.0129093 (3/3), demonstrating proxy overprediction alongside binding editcaps. New physical result pending; no negative-response claim from proxy.


### Single-network1K stiffness-cap probe — completed2026-10-17

`node65_1k_stiffness_cap_v1`, jobs4800578/4800579[]/4800580:3/3 finalthermal replays valid,350/350fitframes each,no contacts/imagejumps. Node_mixed65,1K,frozen2Dseed123 ae_context; widerlogK±.5 only, same10%positioncap. Originalphysicalpmean .259652484; priorcap .241784327; newcap .243276340 SD.022263368. Pairednew−original Δ−.016376144 SD.022712898 (3/3valid,2/3lower); new−old Δ+.001492013 SD.010475827 (3/3valid). Widercap provides no demonstrated additionalphysicalimprovement; none negative. Proxy improves−.064979894→−.104562551 despite physicalplateau. All79stepsaccepted, no geometrybacktracking/masking;beststep29. Resultanddesignhashes independentlyverified. Singledevelopmentnetwork/one modelseed; uncertainty is thermalSD. Calibration/intervention mismatch remains, so simply increasingstiffnesscap is unsupported as remedy; no verification-based designrevision.


### Initial latent/response correlation — 2026-10-18

Frozen mixed_temperature_ae_opt_v1 2D/4D seed123 AEs, originalframe0 only; no fitting or optimization. TrainIDs0–19/source, validation20–39/source; target originalphysicalpOLS150–499, mixedtemperatures pooled within source. All20/20 valid per source/split/model. 2D Pearsonr/Spearmanrho: trainnode z0 .491361/.473684,z1 .727302/.681203; validationnode z0 .799989/.736842,z1 .825309/.852632. Trainstiffness z0 .019197/.003008,z1 .031710/.088722; validationstiffness z0−.466280/−.472180,z1−.530219/−.587970. Thus node initial-latent association is substantial; stiffness association is split-inconsistent. Existing2D latent-only readout validationR² node .455620,stiffness−.421392, distinct from rawcoordinate r and reconstructed-positionR². 4D validation Pearsonr node(z0..3)=.474245/.748338/.064658/.711482;stiffness=.266190/.117081/.165356/.289245. Checkpoint/cachehashes verified; re-encoded latent→savedreadout predictionparity≤8.65e−7. No finaltest accessed; one modelseed, no modelseedSD. Pooled-temperature correlation does not establish fixed1K intervention direction or physical gradient reliability. Detailed rows/script/metrics stored with run diagnostics/initial_latent_correlation.


### Three-network direct initial-latent hypothesis — declared2026-10-18

User requests quick3network test of initiallatent direction, no multitemperature sweep. Planned `latent_z1_1k_three_v1`: frozen mixed-trained2Dseed123 AE SHA f94796ce283835ab280cbcbf00e1cda81de51f2f3810de9efbcd9b4e80dc53f4; minimize raw initial z1(index1) directly, no ridge prediction/loss. Direction fixed from node training r+.727302 (validation+.825309 diagnostic only). Choose top3positive valid originalphysicalp node_mixed at1K among existingdevelopmentIDs40–79:65(.230839),58(.192257),63(.123889); tiesascendingID. Source rawframe0 starts; no engineered warmstart. Same jointAdam max200/lr.02/patience50/min_delta1e−5, logK±.25zeroMean, qradius.4=10%bond, fixedboundaries/box/topology/sweptperiodicconstraints. Earliest minimum feasiblez1 includingoriginal; latent score has no p units. One modelseed; response-screened development study, no finaltest or reliabilityclaim.
Freeze protocol/model/source beforesearch and all3finaldesigns beforeLAMMPS.3paired thermal seeds/network (904298+ID plus0/1m/2m), original1K20kequil/299800compression/dt.01/dump200; primaryphysicalpOLS150–499, contactauditall1500frames.18conditions reported: reuse3original65conditions with hashes, launch15new (6original58/63+9edited). No randomcontrols, no physicsfeedback/restarts/physicalwinnerselection. Explicitly test whether cross-network initial-latent correlation translates to intervention on each fixed network. Implementation and focused objectivechecks pending.


Direct-z1 three-network1K probe launched2026-10-18 at `../high-t-opt/runs/latent_z1_1k_three_v1`: optimize4801573[], globalfreeze4801574,15newthermalconditions4801575[],collector4801576; sharedmendels_q/free:shared,opt4CPU4GB/verify1CPU2GB. ProtocolSHAeebe8bce5944c8c8004d3664b2083f2767beeed7fffd34e0f7e7a1657139d38d; source_manifestSHAfcf814471124776e04b88e7002e9557d9cf252567a2321dbf80d5dbc757c9af4;135/135frozenfiles independentlyverified. Directloss rawz[1] codebranch precedes ridge; readoutcoefficients omitted in focusedcheck leave score/gradient exactlyunchanged. Existing loader still hashes readoutartifact for sharedloadingcontract; it does not enterobjective. Zeroeditlatentparity3.70e−8; finite-difference relativeerrors stiffness4.94e−6/position1.26e−7. Syntheticaccounting18conditions/9pairs retains explicitfailed/missingcases. Original65 physicalidentity checked before reusing3baseline results. Node58optimizationcompleted200steps: rawz1−2.715836→−2.956264; otheroutcomes/physicalresults pending. Latentscores are not predictedp.


### Two-trajectory mixed-source AE comparison — declared2026-10-18

User asks whether a shared AE trained on one mixed node plus one mixed stiffness trajectory has stronger initial-latent/p association. New `mixed_two_trajectory_ae_v1`: fresh canonicalreference16 latent2D/4D,seed123, new mixedsources as mixed_temperature_ae_opt_v1. SelectID1/source, lowest trainingID at1K (not pselected); source datasetsmixed, each chosen trajectoryfixed1K. Trainingexactly2trajectories×50 originalframes evenlyspaced0..499; coordinatevalidationIDs20–39/source×same50frames. No p/strain inputs/loss/checkpointselection. Baseline40trajectory models use identicalsources/framewindow/validationIDs/seed/dims. Old mixed200_one_f50_v1 uses previous10Kdata+frames0..49 and cannotanswer matchednewdataquestion.
Reuse warmup1epoch then uniformcoordinatefit max60/patience12/min_delta1e−8,Adam1e−4/wd1e−5/batch32/clip1. Match uniform optimizerbudget and validationfrequency by repeating100unique trainingframeindices20times per trainingepoch:2000samplevisits/epoch,63updates,maximum3780updates, same asbaseline. No extra uniqueframes; recordactualupdates/repeats. Warmuponeepoch uses smaller dataset, explicitly distinct exposure. Trainonlynormalizers. Postfit sourcewise initiallatent Pearson/Spearman on20validationnetworks/source, allcoordinates withoutselectingwinner; AE reconstructedphysicalpR²/MAE/counts full500observedframes, q.1originalgroups/ownframe0spans OLS150–499. No ridgefitting/engineering/LAMMPS. Two trainingpoints cannotestablish meaningfultrainingcorrelation. One seedperdim, no seedSD; validationusedfor coordinatecheckpointselection, finalIDs120–199 untouched. Existingdirect-z1 engineeringrun continues independently. Preparation pending.


Two-trajectory side-study launched2026-10-18: `../high-t-opt/runs/mixed_two_trajectory_ae_v1`, training4801607[](2D/4Dseed123), afteranycollector4801608, sharedmendels_q/free:shared;train8CPU16GB permodel. ProtocolSHAd0967948bc538a1944ed724e5bb6924c6d02606261a8dd2344e82916cf2e4a54; source_manifestSHA69dce72f0619b9d45272b4c929507394e2f96215503fac183dcb387385d29f1b.179/179localfrozenfiles independentlyverified,234totalmanifestinputs including raw/cache/baselineartifacts; preparerchecks source/raw/cache/baselinecheckpoint/metric hashes. Focused config/split/budget checkpassed and independentreview confirmed train-onlynormalization, exact2train/40validationtrajectories, all-axis correlation, estimatorparity andfailureaccounting. Constantlatentcoordinates yield explicitlyundefinedcorrelation instead of aborting. No ridgefit, physics, or engineering performed inthisside-study. Trainingresults pending.


### Two-trajectory mixed-source AE comparison — completed2026-10-18

`../high-t-opt/runs/mixed_two_trajectory_ae_v1`, training4801607[]/collector4801608: both models complete, seed123, trainID1/source at1K with50frames each; validationIDs20–39/source, all20/20 valid for every correlation and reconstructed-p metric. Best coordinate epochs2D3/4D4; actual uniform Adam updates945/1008 (matched per-epoch budget, early stopping determines total). Eight checkpoint/correlation/reconstruction/row hashes independently verified against summary.json. No failures.
Mean absolute initial-coordinate Pearson r, baseline40trajectories→2trajectories:2D node .812649→.088960, stiffness .498250→.165058;4D node .499681→.643828, stiffness .209468→.232430. Mean absolute Spearman:2D node .794737→.024812, stiffness .530075→.005263;4D node .499248→.706767, stiffness .179323→.077444. All axes retained in machine-readable summary; axis-dependent descriptive aggregates do not establish invariant latent information. New2D Pearson(z0,z1):node .101131/−.076788,stiffness−.152149/.177967;new4D(z0..3):node−.563012/.688804/−.652441/.671053,stiffness−.118865/.305828/−.212321/.292706.
Reconstructed-position pOLS150–499 R²/MAE (20/20 each):2D node−1.061431/.549301,stiffness .189321/.231963;4D node−.432986/.453507,stiffness .166259/.231698. Baseline R² node/stiffness2D .878105/.353181;4D .923996/.337844. Hypothesis not supported overall:4D node coordinate association improves descriptively, but2D association and both models' physical-response reconstruction worsen. One modelseed, no seedSD; fewer trajectories also removes temperature diversity (both selected1K). No autonomous rollout or engineering claim, finaltest untouched. Full provenance and metrics in run summary/receipts.


### Two-trajectory all-frame 2D AE — declared2026-10-18

User requests all frames after weak50-frame initial correlations, retaining2D focus. New sibling `mixed_two_trajectory_allframes_v1`: same mixed-source ID1/node and ID1/stiffness, both1K, fresh reference16 2D AE seed123, all1500 original frames0–1499 per trajectory at200MD cadence (3000unique train frames). No repeats, batch32/94updates per uniformepoch, max60/patience12/lr1e−4/wd1e−5/clip1 plus1warmup epoch; train-only normalization. Validation same IDs20–39/source and prior50 evenly spaced frames0–499, coordinate-only checkpoint selection. Post-fit compare both initial coordinates separately (Pearson/Spearman, no axis-average headline), plus physical reconstructed-p R²/MAE/counts on same500observed-frame validation targets, OLS150–499/q.1originalsidegroups/ownframe0spans. Frozen prior2D two-trajectory50frame and40trajectory models are references. Expanded training horizon, framecount and updatebudget are explicit co-changes; not an isolated cadence/density experiment. No response inputs/loss/checkpointselection, no propagator/engineering/physics, finalIDs120–199 untouched. One seed, no seedSD; historical1000MD four-source recipe is not reproduced. Preparation/submission pending.


Two-trajectory all-frame2D study launched2026-10-18: training4801944, afteranycollector4801945, sharedmendels_q/free:shared,8CPU16GB48h train/1CPU2GB1h collect. Run `../high-t-opt/runs/mixed_two_trajectory_allframes_v1`; protocolSHA c0bf9938f64f125e0ac7dd68329d8d2a0d235c46e1fee5591ff4d1a2be810246, manifestSHA b7faa6f95956406792f45a8c8ee76334274f96a66a7c0aee126f7cdf2a5dcec2. Parent independently verified141local non-cache frozenfiles; preparation verified source/raw/cache/reference inputs. Actual normalized-loader check passed originalID1/source with1500frames each, validationIDs20–39/source with50frames each, frame_skip1/max_train1500/max_val50, no test. Loader18.15s/973252KBpeakRSS, caches46/76MB. Canonical source-mean warmup and uniformepochs each94updates; train-only normalization reviewed. Initial submission approvalreview timed out beforeexecution; retryaccepted withoutduplicates. No training smoke or response-based selection. Results pending.


### Two-trajectory all-frame2D AE — completed2026-10-18

`mixed_two_trajectory_allframes_v1`, jobs4801944/4801945 finished; seed123, same2 original1K trajectories×1500frames, validationIDs20–39/source. Best coordinate epoch1, stopped epoch13 after1222 uniformAdamupdates. Four checkpoint/result hashes independently verified against summary. Initial-latent Pearson/Spearman:node z0−.941646/−.953383,z1+.934250/+.951880;stiffness z0−.704674/−.642105,z1+.683971/+.596992;all20/20valid each. Prior2trajectory50frame Pearson node+.101131/−.076788,stiffness−.152149/+.177967;40trajectory50frame node+.799989/+.825309,stiffness−.466280/−.530219. Thus full-frame training substantially strengthens initial-latent ordering in thisseed; both axes reported, no averaging/selection. Physical reconstructed-p R²/MAE node−.084957/.386064,stiffness .100186/.245488 (20/20each), still weak despite strong initialassociation. Same physical OLS150–499 evaluation; training horizon and frame/updatebudget co-change. One seed/no seedSD, validation is coordinate-checkpoint cohort, finaltest untouched. Supports latent-association hypothesis for this recipe, not intervention-gradient reliability or autonomous predictions.


### All-frame2D direct-latent engineering — declared2026-10-18

User requests optimization through completed two-trajectory×1500frame2D AE. New `allframes_latent_z1_1k_three_v1`: checkpointSHA07c5acffa4c974e866697ccc5b43fb641fcdb71b2929ce95a4eb2031b5ef4b16,seed123; retain rawinitialz1 coordinate and minimize it, no ridge/readout/propagator. Newnode validation correlation+.934250 fixes positive orientation; explicitly development-calibrated, not train-only or independentfinaltest evidence. Same pristine node_mixed65/58/63 at1K selected previously from originalpositivep cohort; no engineeredwarmstarts. Same jointAdam≤200/lr.02/patience50/min_delta1e−5,logK±.25zeroMean,position≤10%shortestincidentbond, fixedboundary/box/topology and sweptperiodicgeometry,earliestminimumfeasiblez1 includingoriginal. Freeze newmodel/objective/config beforesearch and all3finalgraphs beforeLAMMPS. Reuse9originalthree-seed baselines only after exactgraph/script/temperature/seed/hash checks;9neweditedfinalreplays,18reportedconditions includingfailures. Original1K20kequil/299800compression/dt.01/dump200;physicalpOLS150–499 and1500framecontactaudit. No controls requested, physicsfeedback/restarts/physicalwinnerselection prohibited. This tests intervention usefulness of stronginitialcorrelation despite weakAEp reconstruction. One modelseed/developmentcohort, finalIDs120–199 untouched. Focusednewcheckpoint adapter/gradientchecks and submission pending.


Three-network direct-z1 original-model probe completed (review2026-10-18): `latent_z1_1k_three_v1`,4801573[]/4801574/4801575[]/4801576. All18/18physicalconditions valid, nine/nine pairededits lower, none negative. Eighteen resultreceipt hashes independentlyverified. Meanoriginal→edited p and pairedΔSD over3seeds/network:65 .259652→.226614, Δ−.033038 SD.018479;58 .220604→.207267, Δ−.013337 SD.008880;63 .147569→.124356, Δ−.023213 SD.006530. All3optimizations200steps, frozen beforephysics; old40trajectory2Dmodelseed123. Positive development evidence fordirectlatent objective, not finaltest/reliability or negativep success. No outcome-driven changes to declared newallframe experiment.


All-frame2D z1 engineering launched2026-10-18: `allframes_latent_z1_1k_three_v1`,opt4802064[],globalfreeze4802065,9editedphysics4802066[],collector4802067. Sharedmendels_q/free:shared,opt4CPU4GB/verify1CPU2GB. ProtocolSHA937cc6cc09b4bd6425212911598afb9aa3ff65e9d6106eca2a549942d7deb87d;manifestSHA8c1ec57de659e08b1f7f0d0b2a868ff3add86b6b46fce436108a09ba4aee0184. Parent135/135frozensourcefiles verified. New rawlatent loader has no readout artifact/attributes; zeroeditlatenterror1.19e−8,finite-difference relativeerrors stiffness1.92e−6/position1.61e−7. Synthetic18condition/9pair accounting retains9reusedoriginals plusfailed/missingedits. Exactbaseline identities checked before9originalreuses. All3designs must globallyfreeze beforephysics. Results pending; no physicaloutcome claims.


### Forty-trajectory all-frame2D AE and propagator — declared2026-10-18

User requests20mixed node+20mixed stiffness complete trajectories, followedbypropagator. Planned `mixed_forty_allframes_dynamics_v1`: trainIDs0–19/source (40×1500=60000frames,200MDcadence), validation20–39/source,seed123,2D reference16AE fresh. Training source IDs span.01/.1/1/2/4K;6K is extrapolation in validation. Uniformtrainframes no repeats, batch32/lr1e−4/wd1e−5/clip1,max60/patience12/min_delta1e−8 plus1warmup; preserve earlier50validationframes0–499 coordinatecheckpoint criterion. Trainnormalizers only. FreezeAE then canonicaldeltaMLP64/staticreferencecontext16mean on ALL1499consecutive transitions/traintrajectory; full1500frame validationIDs20–39, one-step latentdelta loss, equal-source reduction,lr1e−4/wd1e−5/max60/patience12/min_delta1e−8. No p/strain/T/sourceID inputs/loss/checkpointselection, no readout.
Postfit sourcewise reconstructedpositions and autonomousframe0 rollout pR²/MAE separately at100(OLS30–100),499(OLS150–499,primarymatched),1499(OLS150–1499), fixedq.1originalboundarygroups, ownframe0spans, originalphysicalcoordinateinversion,minabsfittedaxialstrain.001. Autonomousmodelgets initialstate/staticgraph only, no latertruepositions/box. Report everyvalid/total count plus initial z0/z1Pearson/Spearman against originalp150–499. Validationselected checkpoints, notfinaltest;IDs120–199 untouched. One seed/no seedSD. No engineering/physics; existingallframeengineeringcontinues separately. Resource/loader and compatibilitychecks justifiedby60kframes and newlyaddedpropagator; preparationpending.


Forty-trajectory all-frame2D AE+propagator launched2026-10-18: `mixed_forty_allframes_dynamics_v1`, cache4802098,AE4802099,prop4802100,evaluation4802101,collector4802102; afteranychain checks upstreamreceipts and preservesfailures. Sharedmendels_q/free:shared;AE8CPU24GB96h,prop8CPU24GB24h,evaluation8CPU16GB24h,cache4CPU16GB4h. ProtocolSHA02e3cb2f7771b116fc7ea0627679ebd3eff2d14b6689fe69b7f95abcdd615c39;manifestSHA7b2783dd3bea3564656d4fe6653839f622fbf19c8a5bf029a2d44f99ce7f19b9. Parent145localfrozensource/recipe/PBSfiles verified. Representative12000normalizedframes loaded26.02s,peak1213984KB;24GB allowsheadroom for120000framepropinput/modeloverheads.
Canonicalone-step API re-encodes frozenAE everyepoch, so implementation caches exact z/context once withhashes and train-onlypopulationstats, then trains samecanonicaldeltaMLP64/context16 usingAdamW/equal-source normalizeddeltaMSE,clip1,60/12/1e−8 lifecycle. Focused32mixed-source-row canonical/cached parity lossdiff1.19e−7,clippedgradientmaxdiff1.26e−8;physicalOLS499 matches priorhelper exactly onvalidationID20. Independentreview confirmed explicit40train/40validation identities, full1500trainframes/1499transitions, sparse50AEvalidation/fullpropvalidation, nofuturetruth in autonomouslatent_step ordecoder([frame0],index0), fullfixedOLS windows/nonfiniteinvalidity andhorizon-specificfailurelabels. Initialz0/z1 separately, AEphysicalR² and autonomousphysicalR² separatelyat100/499/1499 withvalid/total; no result yet.


All-frame2D direct-z1 engineering completed2026-10-18: `allframes_latent_z1_1k_three_v1`,4802064[]/4802065/4802066[]/4802067. All18/18physicalconditions valid (9originalreuses+9newedited), all9/9pairededits lower, no negatives or trajectorycontacts. Eighteenphysicalreceipt hashes independentlyverified. Source node_mixed1K, modelseed123,3thermal seeds/network. Meanoriginal→edited p,pairedΔSD:65 .259652→.236852,Δ−.022801 SD.009922;58 .220604→.190453,Δ−.030151 SD.008023;63 .147569→.096863,Δ−.050706 SD.000886;3/3valid each. Correspondingold40trajectoryAE editedmeans .226614/.207267/.124356: newAE largerreductions on58/63 but smalleron65; do notselectwinnerpernetwork. Jointrawz1optimization65/68/69steps, all3designs frozenbeforephysics. Developmentcohort/one modelseed, nofinaltest reliabilityclaim.


### Deeper all-frame2D direct-z1 optimization — declared2026-10-18

User requests deeperoptimization withtwo-trajectoryAE. `allframes_latent_z1_deeper_1k_three_v1`: samefrozen2Dseed123checkpoint07c5acffa4c974e866697ccc5b43fb641fcdb71b2929ce95a4eb2031b5ef4b16,rawinitialz1objective,samepristineoriginalnode65/58/63 at1K. PreviousMLruns stopped65/68/69stepspatience50; selecteddesigns158/352,156/365,160/367 logK entriesat±.25 andmaxqnorm.4; finalstepsfullacceptedwithoutgeometrymasking/backtracking. NewfixedjointrecipeAdam≤1200/lr.005/patience150/min_delta1e−5,zeroMeanlogK±.5,q_radius.8=20%shortestincidentbond,allothergeometry/fixedboundary/box/topologyconstraintsunchanged. Earliestminimumfeasiblez1 includingoriginal;oneoriginalstart/no restarts. Budget/lr/capsco-change,notisolatedcausalablation. Freezeprotocolbeforesearch/all3designsbeforephysics. Reuse9hashedoriginalbaselines,9neweditedthermalreplays,18conditionsreportedinclfailures. Original1K/3pairedseeds/network,20kequil/299800compression/dt.01/dump200,pOLS150–499,contactauditall1500frames. No physicsacceptance/stopping/winnerselection. One modelseed/developmentnetworks;nofinaltestclaim. Preparationpending.


Deeper all-frame2D z1 run launched2026-10-18: `allframes_latent_z1_deeper_1k_three_v1`,optimizer4802126[],globalfreeze4802127,nineeditedphysics4802128[],collector4802129. Sharedmendels_q/free:shared,opt4CPU4GB/verify1CPU2GB. ProtocolSHA8f196160252960d4850750b19985f860cdc713f0d9e3f4567b6a1853df940bd4;manifestSHAa9be8135600fff87eb84c8aab3cf330a445dd32e5dbe2301dcb63fc01da71f13. Parent135/135frozensourcefiles andfixed1200/.005/150/.5/.8config independentlyverified. Threepristineoriginals passnewconstraintfeasibility andzeroeditencoding maxerror1.43e−8;unchangedAEgradientchecks reused. Same9hashedoriginalbaselines;9neweditedreplays only afterglobaldesignfreeze. Results pending.


### Deeper all-frame2D z1 optimization — completed2026-10-18

`allframes_latent_z1_deeper_1k_three_v1`,4802126[]/4802127/4802128[]/4802129, all3MLoptimizations completed306/316/294steps (IDs65/58/63),patience150, allfrozenbeforephysics. Eighteenphysicalreceipt hashes independentlyverified. Nineoriginalbaselinesvalid; edited6/9valid (2/3designs all3seedsvalid). Node65 failsgeometry in3/3thermalreplays:171/160/147contactframes outof1500; excludeits fittedpfromsuccessmetrics despite350/350finitefitframes. Node58 originalmean .220604→edited .130471 SD.047623,pairedΔ−.090133 SD.021332,3/3valid/lower. Node63 .147569→.036130 SD.025186,pairedΔ−.111439 SD.003230,3/3valid/lower; individualeditedp .009449/.039449/.059491. Prior narrowerallframemeans .190453/.096863 respectively. Validfitcounts350/350 each. No validnegativep. Wider/slower/longerrecipe improves physicalreduction on58/63 but causesdynamicgeometryfailure on65; reportall3,notwinnerselection. One modelseed/developmentcohort; thermalSD not modeluncertainty.


### Wide-stiffness/position-cap joint matrix — declared2026-10-18

Userauthorizescontinuediteration towardnegativep and confirmsjointnode/stiffnessediting. New `allframes_wide_stiffness_position_matrix_v1`: samefrozen2trajectory1500frame2Dseed123AE SHA07c5acffa4c974e866697ccc5b43fb641fcdb71b2929ce95a4eb2031b5ef4b16,rawinitialz1minimize; same3pristineoriginalnode65/58/63 at1K. Twoarms bothzeroMeanlogK±1.0, positionsq_radius.4(10%incidentbond) versus.8(20%);Adam≤1200/lr.005/patience150/min_delta1e−5,samefixedboundary/box/topology/sweptgeometryandclearance. Priorwiderrecipe selectedKcap171/352,157/365,159/367 andpositioncap76/77moved,81/81,79/82;nooptimizerbacktracking/masking, but65failsdynamicgeometry3/3. Hypothesis:widerstiffnessrange permitsfurtherresponsechange;smallerpositioneditsmayimprovephysicalvalidity. Botharmsjointedits; this is notstiffness-onlytraining. All6finaldesigns globallyfreeze BEFOREanynewLAMMPS;18neweditedreplays+9hashedoriginalbaselines=27reportedconditions/18pairs,includingeveryfailure. Original1K/3thermal seeds/network,pOLS150–499/contactaudit1500frames. No physicsfeedback/restarts/winnerselection/engineeredwarmstart. One modelseed/developmentcohort,nofinaltestclaim. Preparationpending.


Wide-stiffness position-cap matrix launched2026-10-18: `allframes_wide_stiffness_position_matrix_v1`,6optimizerarray4802165[],globalfreeze4802166,18editedverification4802167[],collector4802168. Sharedmendels_q/free:shared,opt4CPU4GB/verify1CPU2GB. RootprotocolSHA7ff6298993869fe696238cf20f86abef28fd33436c98ecfdf32738126a0db985,rootmanifestSHA7c0cbb4dd37dca68f13c860da8696131304b18e27b310af13497780384c347b4. Parent406/406root+twochildfrozensourceentries independentlyverified; sixpristineconfig/originalchecks feasible,zeroeditmax1.43e−8;syntheticaccounting27conditions/18pairs/9distinctoriginals/6designs retainsfailure. BothlogK±1,1200/.005/patience150,onlypositionradius.4/.8differs. Matrixglobalgate hashesbotharmdesignmanifests beforeanyphysics;childstandalonesubmissionblocked andchildverificationchecksrootgate. Nineoriginalbaselinesdeduplicatedincombinedreport. Results pending.


### Near-zero stiffness joint position matrix — declared2026-10-18

Userclarifies springsmustreachpracticallyzero. Current±1logK floor exp(−1)=.368 cannotdo so; zeroMeanlogconstraint additionallyrestrictsweakeningmanysprings. New `allframes_nearzero_stiffness_position_matrix_v1`: samefrozen2trajectoryfullframe2Dseed123AE/rawinitialz1,pristine65/58/63at1K, twojointarmspositions10%/20% (q.4/.8). OptimizeDIRECTrelative stiffnessmultipliers s=k/k0 initialized1, bounds[1e−4,exp(1)], NOzeroMeanloggradient/projection. LogAdam lr.005×1200 cannottraverse9.21logunitsefficiently; directmultipliers allownearzero withinbudget. Score/geometry useslog(s), storededitsremainlogstiffness withexplicitparameterizationreceipt. SameAdam1200/.005/patience150/min_delta1e−5,earliestminimumfeasibleincludingoriginal;allothergeometry/fixedboundary/topologyconstraintspreserved, edgesremainpositiveandtopologyunchanged. Parameterization andscaleconservationchangeexplicitly,notisolatedlowerboundablation. Existing±1matrixjobs/snapshotsunchanged. All6designsgloballyfrozenbefore18newLAMMPSreplays;9hashedoriginalreuses=27conditions/18pairs,reportallfailures. Same1K/3seeds/pOLS150–499/contactaudit1500frames. No physicsfeedback/restarts/winnerselection/engineeredwarmstarts. Preparationandnewparametergradient/projectionchecks pending.


Near-zero jointmatrix launched2026-10-18: `allframes_nearzero_stiffness_position_matrix_v1`,6optimizations4802183[],globalfreeze4802184,18editedphysics4802185[],collector4802186. RootprotocolSHAbe4b7450cb003dd84cd21eb2c2c4ee1f44f81b5291bd07362ccee7219d8243b8;manifestSHA27ab23997ca92dc8212078ce1ff6adccc7c9e46768d6dfe4f169f87aff131212. Parent406/406root+childfrozensourceentries verified. Directmultipliers[1e−4,e],nozeroMeanprojection/gradient,positionsq.4/.8,1200/.005/patience150. FocusedFDrelativeerrors s5.06e−8/position1.61e−9, all6pristinefeasible, allspringfloorprojectionacceptedwithoutmeanrecenter;27condition/18pairfailureaccounting passed. Adamleafsclamped beforelog; exportstoredlog(s) plusdirects andmin/max/floorcounts. Sameall6globalfreeze gate. Sharedmendels_q/free:shared,opt4CPU4GB/verify1CPU2GB. Priorwide4802165chain untouched. Results pending.


Near-zero direct-multiplier matrix completed2026-10-18:4802183[]/4802184/4802185[]/4802186,all27/27conditionsvalid incl18newedited,all6designs3/3valid,no negativep. Parent27physicalreceipt hashes verified. Originalpmeans65/58/63=.259652/.220604/.147569. Position10% editedmeans=.224578/.205287/.140767;pairedΔSD=.020831/.018378/.015697,meanΔ=−.035075/−.015317/−.006802. Position20% editedmeans=.170540/.165233/.107144;pairedΔSD=.016126/.016973/.014557,meanΔ=−.089112/−.055371/−.040425. Eachsource/networkcell3/3valid. Near-zero permission didnotyieldweaksprings:optimizerinsteadfavoredglobalstiffening; inspectselectedmultiplierreceipts. Previousmean-preservingdeeper20%trial58/63=.130471/.036130,with65invalidgeometry. Thusnew20%trialrestores65validitybutdoesnotimprove58/63physicalreduction despitebetterrawlatentobjective. Directparameterization/lowerbound/removalofscaleconstraintco-changed;cannotattributecausesuniquely. One modelseed,developmentcohort,thermalSD only;no winnerselection orfinaltestclaim.


### 0.1 K single-network joint optimization — declared2026-10-18

Userrequests0.1Knetwork. New `allframes_nearzero_node47_0p1k_v1`: pristine node_mixed47 selectedhighestpositive originalp amongexistingfrozen0.1KdevelopmentIDs40–79 (p.327804;otherpositive74 .325819). Samefrozen2trajectory1K-trained2Dseed123AE SHA07c5acffa4c974e866697ccc5b43fb641fcdb71b2929ce95a4eb2031b5ef4b16/rawinitialz1; explicit1Ktraining→0.1Kengineeringtransfer, notnewAEtraining. TwojointarmsdirectK/k0∈[1e−4,e],no meanconservation,positions10%/20%(q.4/.8);Adam1200/.005/patience150/min_delta1e−5,earliestminimumfeasibleincludingoriginal,allgeometry/fixedboundaryconstraintsretained. Bothoriginal-startdesignsfrozenbeforeANYphysics. Threefreshoriginal+6edited=9conditions/6pairs, seeds904345/1904345/2904345, archived0.1Kvelocity/Langevin,dt.01/equil20k/compression299800/dump200, pOLS150–499/contactaudit1500frames. Reportbothdesigns/allfailures,no winnerselection/physicsfeedback/restarts. One modelseed/one developmentnetwork, finaltestuntouched. Preparationpending.


0.1Knode47 near-zero jointprobe launched2026-10-18: `allframes_nearzero_node47_0p1k_v1`,twooptimizations4802288[],both-designfreeze4802290,ninephysics4802291[],collector4802293. Sharedmendels_q/free:shared,opt4CPU4GB/verify1CPU2GB. ProtocolSHA2615cf95fccef8485e2548686df7dbb0d1e3f438347cc9524f2b8536eac79b81,manifestSHA7f9e0c6c6c789d0548c804ce34539a879ea4c9685d4b02cec232a832e9b00117. Parent136/136frozensourcefilesverified,temperature.1K/seeds904345,1904345,2904345 confirmed. Focused136atom390bondoriginalexport/scriptparity andbothq.4/.8pristinefeasibilitypassed;zeroeditmax4.39e−9;directmultiplierfloorprojectionfeasible;synthetic9conditions/6pairs retains4failures. Bothdesignsfrozenbeforefresh3original+6editedLAMMPSreplays. Positivez1orientationcomesfrommixed-temperaturevalidationof1K-trainedAE,not1K-onlyvalidation. Results pending.


### Broader 0.1 K joint optimization — declared 2026-10-18

`allframes_nearzero_bothsources_0p1k_v1`: user requests larger stiffness/position caps and both datasets. Every positive-p original in frozen 0.1 K development screening IDs40–79: node_mixed47/74 and stiffness_mixed69/74/42 (seeds904345/904372/904367/904372/904340). Same frozen 2D seed123 two-trajectory full-frame AE SHA07c5acffa4c974e866697ccc5b43fb641fcdb71b2929ce95a4eb2031b5ef4b16; training1K, engineering0.1K. Minimize raw initial z1, no ridge/propagator. Joint direct relative stiffness [1e−4,5], no mean constraint; positions20%/30% shortest incident spring (q_radius.8/1.2). Adam1200/lr.005/patience150/min_delta1e−5; pristine frame0 starts, earliest feasible minimum including original, unchanged fixed boundaries/box/topology/swept geometry. All10 designs globally frozen before new LAMMPS. Three paired seeds/network (original,+1m,+2m):30 edited+15 original conditions,30 pairs. Only complete exact node47 original baselines may be reused if identity/hashes verified and reuse fixed before preparation; otherwise originals fresh. Archived0.1K scripts,dt.01/equil20000/compression299800/dump200; physical strain OLS150–499, original q.1 boundary groups, own initial spans, axial threshold.001; contact audit1500frames. Report all10 designs, source/arm/network valid/total and thermal SD, including failures. No simulation feedback/restarts/winner selection/final-test use/reliability claim. Existing node47 run unchanged. Preparation pending.


Broader 0.1 K joint run submitted 2026-10-18: `allframes_nearzero_bothsources_0p1k_v1`, optimize4802309[], global freeze4802310, 45 physical replays4802311[], collector4802312. Fresh15 originals fixed before preparation;30 edited,30 paired differences,10 designs across node47/74 and stiffness69/74/42. Arms explicitly node20/node30, relative stiffness[1e−4,5], q.8/1.2. Protocol SHA cfc755580dd5cc576e3c683ccd3e7ed3fca7475a571b683483005eeb05928cc6; manifest SHA93cafbe0acdc08df49f81adbacab7ee7a7813e2a91b42585c896b4a86d0edf9d. Parent independently verified136 frozen files plus source/original hashes and fixed recipe. Five source archive/export checks and10/10 zero-edit/floor feasibility checks passed; max encoding discrepancy1.97e−8. Synthetic accounting retains5 failures among45 conditions/30 pairs. Source-aware identities prevent node74/stiffness74 collision. Sharedmendels_q/free:shared,opt4CPU4GB,physical1CPU2GB. All10-design freeze precedes physics; completed results require350/350 fit frames,1500 contact-audited frames and zero contacts. Results pending.


### Broader 0.1 K joint optimization — completed

`allframes_nearzero_bothsources_0p1k_v1`, jobs4802309[]/4802310/4802311[]/4802312. All10 optimizations completed1200 steps; all45/45 physical conditions valid, including30/30 edited (node12/12, stiffness18/18), all30/30 paired edits lower, no negative p or contacts. Parent verified45 physical receipt hashes and protocol/design hashes;350/350 fit frames and1500 contact-audited frames each. Same frozen1K-trained 2Dseed123AE, direct stiffness[1e−4,5], positions20%/30%,3 paired thermal seeds/network.
node_mixed/47 node20: original 0.329750, edited 0.290620 SD 0.002567, paired delta -0.039130 SD 0.001029;3/3 valid.
node_mixed/47 node30: original 0.329750, edited 0.246662 SD 0.002235, paired delta -0.083088 SD 0.000999;3/3 valid.
node_mixed/74 node20: original 0.331131, edited 0.323511 SD 0.002160, paired delta -0.007620 SD 0.004324;3/3 valid.
node_mixed/74 node30: original 0.331131, edited 0.302217 SD 0.001731, paired delta -0.028914 SD 0.004625;3/3 valid.
stiffness_mixed/69 node20: original 0.360109, edited 0.312197 SD 0.001416, paired delta -0.047912 SD 0.004556;3/3 valid.
stiffness_mixed/69 node30: original 0.360109, edited 0.258730 SD 0.001662, paired delta -0.101379 SD 0.004268;3/3 valid.
stiffness_mixed/74 node20: original 0.186538, edited 0.166322 SD 0.001835, paired delta -0.020216 SD 0.003532;3/3 valid.
stiffness_mixed/74 node30: original 0.186538, edited 0.118477 SD 0.003630, paired delta -0.068061 SD 0.005120;3/3 valid.
stiffness_mixed/42 node20: original 0.148078, edited 0.118960 SD 0.000831, paired delta -0.029118 SD 0.004938;3/3 valid.
stiffness_mixed/42 node30: original 0.148078, edited 0.068079 SD 0.001475, paired delta -0.079998 SD 0.005119;3/3 valid.
30% cap lowers physical p more than20% on all5 networks. Development cohort and one model seed; thermal SD only, no held-out reliability claim.


### Slack and budget matrix at 0.1 K — declared

User requests wider bounds and investigation of step count/size. Audit of prior10 designs: all selected step1200 and still improved z1 in final100 steps; all updates full-scale, no masking/backtracking. Most movable nodes at cap; stiffness-source270–607 springs at5x ceiling. All springs stiffened (minimum multipliers2.12–4.17); no approach to near-zero floor. Raw latent descent need not imply physical improvement.
`allframes_slack_budget_bothsources_0p1k_v1`: same five pristine development originals node47/74, stiffness69/74/42; same frozen2Dseed123AE SHA07c5acffa4c974e866697ccc5b43fb641fcdb71b2929ce95a4eb2031b5ef4b16, raw initial z1. Four arms all Adam3000 steps,patience150,min_delta1e−5,floor1e−4,no mean constraint: long30(position30%,Kmax5,lr.005); slack50(50%,5,.005); slack50_k10(50%,10,.005); slack50_k10_fast(50%,10,.01). Physical position fractions correspond q1.2/2.0. Earliest feasible minimum including pristine original; same fixed boundaries/box/topology/swept geometry; no restarts. Prior1200step30% gives budget comparator; adjacent new arms isolate position cap, stiffness cap, learning rate. All20 final designs globally frozen before60 new edited LAMMPS simulations;15 exact hashed original reuses from preceding0.1K run,75 reported conditions/60 pairs. Same3 paired seeds/network,archived0.1K scripts,OLS150–499,contact audit1500frames. Report all arms/source/network outcomes including failures,thermal SD and valid/total; no simulation feedback or winner selection. Development cohort/one modelseed, no finaltest claim. Preparation pending.


ML-only objective diagnostic for preceding five node30 designs: pristine/joint scores reproduce receipts within1e−8. Uniform stiffness scaling to each selected geometric mean alone produces95–97% of the joint raw-z1 decrease; stiffness-only deltas −5.93 to−6.98 versus position-only −.175 to−.267. Contributions are nonlinear and not additive. This diagnoses strong sensitivity to overall stiffness; it does not establish physical effects of those diagnostic edits. No new LAMMPS or design selection used. Full hashed audit saved with next run diagnostics.


Slack/budget matrix submitted: `allframes_slack_budget_bothsources_0p1k_v1`;20 optimizations4802566[],global freeze4802567,60 edited replays4802568[],collector4802569. Protocol SHA1f7a091d63345c5e99cd31debc73a1062b2d7cb46fbb69a4ef7af838831c0ace; manifest SHA39a953c28c48d99507977af0571532322453ed2300c6b941d6c853355e335ce8. Parent verified138 frozen files and every source/original/baseline hash, all four fixed recipes.15 exact prior originals reused;75 reported conditions/60 pairs.20/20 pristine encoding/floor checks passed,max error1.97e−8; upper-cap10 projection and real prepared-protocol20-index/60-input mapping passed. Synthetic missing-design collection retains60 failures plus15 valid baseline reuses; no physics invoked in checks. Diagnostics include prior optimizer audit and ML-only stiffness-decomposition audit. Sharedmendels_q/free:shared,4CPU4GB optimization,1CPU2GB verification. All20 designs frozen before new LAMMPS. Results pending.


### Scheduling amendment — early verification requested

User explicitly requests LAMMPS on already-completed designs while remaining optimizations run. At request17/20 final design receipts complete; three stiffness69 wide-position optimizations still running. Amend the global-all20-before-physics scheduling requirement to immutable per-batch final-design freezing before that batch's physics. Preserve every optimization recipe/start/budget/objective/selection rule and all20 intended outputs; no early physical result may alter running optimization, stopping, or final selection. Preserve original frozen protocol/snapshot and record amendment separately. Early17 designs imply51 edited replays, remaining3 imply9; retain15 original baseline reuses and75 total reported conditions. Avoid duplicate replays and keep failures; replacement downstream scheduling pending review.


Early verification launched per user timing amendment:17 completed final designs/51 inputs frozen in `allframes_slack_budget_bothsources_0p1k_v1/early_replay_v1`; parent independently verified all result/graph/edit/history and51 graph/network/script hashes. Manifest SHA64421528ef961a0f2b7fe3c8bed63db33ef92db0630f21a3e1f59776e91928e0; amendment SHA93bad7114e5849d75469c3cf51248a53defea12aa09bf797e466ba0284697f44. Early51 LAMMPS array4803018[] running. Original optimization4802566[] and freezer4802567 retained unchanged; only held original verifier4802568[]/collector4802569 canceled. Replacement importer4803019 depends on early batch and retained freezer, hashes/identity-checks early results; remaining nine original-snapshot verifier indices27–35 run4803020[],collector4803021,amendment annotation4803022. Exact75 conditions/60 pairs retained without duplicate physics or feedback to optimization. Frozen original recipe retained with explicit superseding timing amendment; final summary will identify that all20-before-any-physics no longer applies.


Partial early replay status: 11/51 early conditions returned; 3 valid, 8 geometry-invalid. At check node74 long30 valid3/3, mean p .299505 SD .003023 versus original .331131 and1200-step30% .302217. Node74 position50% arms have crossings (all returned seeds), including Kmax10/fast; their fitted p is not a successful outcome. Per-result frozen-input/manifest identities checked and1500 audited frames confirmed. Remaining simulations and3 optimizations still pending; partial, not final cohort evidence.


### Full engineering flow review

User requests diagnosis before further optimization changes. Read-only audits saved under sibling `runs/allframes_slack_budget_bothsources_0p1k_v1/review/` with hash manifest. No concrete gradient/export/thermal-script/p-estimator bug identified in inspected paths: selected export/reload z1 parity≤2.78e−9, prior direct-s/q finite-difference errors5.06e−8/1.61e−9. Position edits intentionally reset geometric bond rest lengths; gradients validate ML implementation, not physical intervention accuracy. Current AE trained2 distinct1K trajectories,1500frames each, no explicit temperature conditioning. Validation initial-z1 ranges node[−3.091,−1.957], stiffness[−1.170,−.034]; selected edited values around−6..−8 extrapolate far beyond association evidence. Reconstructed physicalpR² node−.08496/stiffness.10019 (20/20 each) remains weak; currentAE has no propagator. Uniform stiffness scaling alone produces95–97% of joint raw-z1 decrease.
Latest partial early replay24/51: node long30 valid6/6, three wider-position arms geometry-invalid18/18 returned; first contacts atframes728–1160, after primaryOLS150–499 but inside declared1500-frame validity audit. Node47 long30 mean.261992 versus prior1200step30% .246662 despite lower z1; node74 .299505 versus.302217. Thus more proxy descent does not monotonically improve physics. No recipe changed.
Forty-trajectory full-frame AE currently has history through7epochs, no completion receipt/propagator evaluation; no finished new rollout claim. Existing frozen reduced-temperature-transfer joint_low model has mixed autonomous499-step pR² .891715(node)/.431963(stiffness),20/20 each, different low-T training and not proof of intervention gradients. Recommended direction: response objective from validated autonomous positions with same strain-fit definition, conservative node bounds and constrained total stiffness to remove uniform-scale shortcut; validate directional intervention behavior separately before large edits. These are recommendations, no new experiment/model selection or launch.


### Forty mixed-temperature full-frame AE/propagator — completed, reporting recovered 2026-10-19

`mixed_forty_allframes_dynamics_v1`, jobs4802098/4802099/4802100/4802101/4802102 finished. Train20node+20stiffness IDs0–19,1500frames each; validation20–39/source, modelseed123,2D. AE best coordinate epoch1, stopped13,24375 uniformupdates; propagator best epoch60,112440 updates,59960 trainingtransitions. AE SHA0447ac49a10a2f77d94f54a7fa1b2df0bc117aa7f18f33952faf23b56884ab9c; propagator SHA1dfd6f7d3a9048be12639a5031ed4a2913761bef4effb4d93bbe23c0718cf8f9. Evaluation completed all240 physical and40 latent rows then JSON summary failed on numpy.int64 horizon key. Recovered aggregation only from complete saved rows, no inference/training rerun; preserved original failed completed.json/log/snapshot. Active evaluator casts horizon to nativeint; repair script under sibling scripts/recover_mixed_forty_summary.py. Parent independently verified row/latent/checkpoint/summary/failure-record hashes. Recovery summarySHA38d96fafba39f1bc63d10b9bc39486c0de46070fb31387ca0d949d60d91db662, under evaluation/recovery/.
Physical p R²/MAE AE versus autonomous, node/stiffness separately: h499 OLS150–499:node AE.925425/.082368,rollout.925246/.069540;stiffness AE.688105/.110696,rollout.461077/.156313;all20/20. h1499 OLS150–1499:node AE.977195/.043861,rollout.976061/.043532;stiffness AE.955925/.038035,rollout.695006/.115885;all20/20. h100 OLS30–100:node AE−.641198/.171479(5/20),rollout.012077/.491273(5/20);stiffness AE−1.281739/.490407(7/20),rollout−.482857/.214997(5/20). Short-window truthvalid16/20 each,predvalidnode5/stiffness6 forrollout; inadequate predicted axialstrain invalidates many ratios. No successful100-step claim.
Recovery includes source×temperature×horizon metrics. At499 temperature counts per source .01/.1/1/2/4/6K=5/1/1/5/3/5. Single-case.1/1K R² undefined;4K rolloutR² node.375900/stiffness−.555279 (3/3each).6K is outside trainingtemperaturecoverage. Singlemodelseed,no seedSD or finaltest; no engineering gradient reliability claim. Currentuser requests waitfor directlymixed-trainedpair; readyfor bounded intervention assessment under agreed fixedtotalK/modestpositions, not furthercapincreases.


### Frozen mixed-model shorter horizons — declared 2026-10-19

User requests200 or500 rollout steps. Existing499-transition response is approximately500; evaluate exact200/500 transitions (201/501frames) on unchanged40 validation originals IDs20–39/source,seed123, frozen completed mixed40 full-frame AE/propagator. New `short_horizons_200_500_v1` diagnostic under mixed_forty_allframes_dynamics_v1; no training/engineering/model selection. Physicalp OLS60–200 and150–500 (30% warmup convention), plus499 OLS150–499 for exact prior-parity check; originalq.1boundarygroups,each trajectory ownframe0 spans,physicalinverse,absfittedaxial≥.001. Evaluate AEreconstruction and autonomous separately, source/source×temperature withvalid/total andMAE/R²; one modelseed/no seedSD, finaltest untouched. Rolloutonly500steps, savewidth/height sequences for later aggregation; nofuturepositions/box in autonomous model. Same200MD/frame, so200/500rolloutsteps correspond40000/100000MD. Declaration beforelaunch; preparationpending.


### Mixed40 autonomous-response engineering — declared 2026-10-19

User authorizes rollout-gradient optimization after agreeing fixed total stiffness, modest positions and intervention validation. New `mixed40_rollout_budget_0p1k_v1`: frozen directlymixed40 full-frame2Dseed123AE SHA0447ac49a10a2f77d94f54a7fa1b2df0bc117aa7f18f33952faf23b56884ab9c and propagator SHA1dfd6f7d3a9048be12639a5031ed4a2913761bef4effb4d93bbe23c0718cf8f9. Same pristine five development originals node47/74,stiffness69/74/42 at.1K. Objective minus transverse/axial predicted strain slopes, OLS150–499 after499 autonomous transitions (500frames); edited static context anddecoderlive, physicalinverse andowninitialspans, originalq.1groups, nofuturetruth/rawlatent/readout objective. Full temporal derivative; no10-step detach; decoder activation checkpointing allowed.
Direct s=k/k0 bounds[1e−4,5] with bounded weighted projection preserving arithmetic sum(k0*s)=sum(k0); near-zero individual springs allowed, no geometric-mean constraint. Jointpositions capped10% shortestincident spring(q.4), samefixedboundary/box/topology/sweptgeometry. Adam100/lr.02/patience25/min_delta1e−5, earliestfeasibleminimum includingoriginal, no restarts/warmstarts. Predicted fitted axialstrain mustcompress by≥.001 and axial slope remain0.5–1.5 baseline; reject infeasibleMLcandidate only. Fivefinaldesignsgloballyfrozenbefore15editedLAMMPS;15exacthashed0.1Koriginalreuses=30conditions/15pairs,3pairedthermal seeds/network,samearchivedphysics and1500framecontactaudit. Reporteveryfailure, no simulatorfeedback/winnerselection/finaltest use. Preflight finite differences through fullobjective and physical-decoder parity plus weightedbudget projection/resource measurement justified beforelaunch. Scientificrecipe frozenbeforeoptimization; preparationpending. Short200/500 horizon evaluation remains separate, no horizon selection from its outcomes for thisrecipe.


Short-horizon frozen diagnostic completed: `mixed_forty_allframes_dynamics_v1/short_horizons_200_500_v1`, job4804171,8CPU16GBsharedmendels_q. Protocol SHAab16d6a6f71baf79c17b82aabbc83444466066df7166a062d04c1b2ed79208ea; scriptSHAf84abd33992d5632aac07874eb84f479146a008195a04d89c597887557e97c58. All240 source/ID/horizon/mode rows and40 boundary-span CSVs saved; h499 parity maxp error2.22e−16. Agent independently verified artifact/span hashes, summarySHAa5c15c5c2b5893b108826d7713ed116bf721e05aed0344b8cc6018b35280860b. h200 OLS60–200 node AE R².572181/MAE.205375(19/20),rollout.622936/.199487(20/20);stiffness AE.110141/.443087(19/20),rollout−.062711/.460329(20/20). h500 OLS150–500 node AE.926997/.081143,rollout.927557/.068684;stiffness AE.690356/.110386,rollout.462405/.155923;all20/20. Same directlymixed40 full-frame2Dseed123 checkpoints, no training/engineering, no modelseedSD. Longer horizon producesmoreaccurate response estimates, particularly stiffness; preserve separatelydeclared499engineeringrecipe ratherthanselecthorizonposthoc.


Mixed40 rollout-gradient engineering launched: `mixed40_rollout_budget_0p1k_v1`, optimization4804218[] (five pristine0.1K networks), globalfreeze4804219, final15LAMMPS4804220[],collector4804221. Unchanged declared499-transition physical-p objective/100Adam/.02/seed123, fixed arithmetic totalK, individual multipliers[1e-4,5],10% node cap; allfinaldesigns frozen before physics. Fifteen exact original baselines reused;30conditions/15paired comparisons,3thermal seeds/network. ProtocolSHA502e1818abf7b6ab3de6078d9b7f6736d2a619106394920b75b6fd25389769a1; source manifestSHAd583dd4cf0b6352765ffb03e95032c104f9949c048afda15744f4d4d21347d11. Parent verified all177 frozen files, exactcohort/config andPBS; driverSHAe6d417c562975612190ac76a68d58e128cd80220724e48a1dad84998537bced6. Full499-step numerical derivative relativeerrors5.16e-9(stiffness)/1.42e-8(positions), canonicalzeroedit p difference3.59e-7; boundedprojection preserves feasible1e-4 floor andphysicalKsum. All5 original predictedcompressions valid. Largestgraph328nodes:forward7.47s/backward10.43s,17.24GiB peak; measured allocation4CPU32GB8h/sharedmendels_q/free:shared. Frozen diagnostics include receipts; missing-design accounting retains all30conditions/15pairs and explicitfailure. Freeze depends afterany optimization, physics afterok freeze, collection afterany physics. Numerical checks establish implementation correctness, not physical intervention reliability. Optimization and final physical results pending.


Mixed40 rollout engineering partial status: all5 optimizations complete,39–40Adam steps, stopped patience25; all5 predictedp decreased, no negativeprediction. node47 .373448→.295908,node74 .305892→.243939,stiff69 .315072→.302372,stiff74 .172148→.160697,stiff42 .173254→.162393. All selected designs hit10% positioncap; selected stiffness multipliers globally .7735–1.2581,none atfloor,relative totalK error≤2.19e-16. Globalfreeze4804219 completed; physics4804220[] has7/15 results and8 running,collector4804221 held. Returned7/7 valid/no contacts: node47 originalmean.329750→edited.317037 SD.002307(3/3);node74 .331131→.320657 SD.006646(3/3);stiff74 firstseed.216833 versusoriginal3seedmean.186538 (only1/3 returned; notpairedmean conclusion). Stiff69/42 pending0/3each. Physicalimprovement smallerthan modelprediction fornodes; stiffness evidenceincomplete. Parent checked frozenprotocol/designmanifest/outcome/graph hashes andallreturned graph/network/script identities; no design orrecipe changes. Singlemodelseed123,developmentcohort,thermalSD only.


### Revised free-stiffness short-rollout engineering — declared 2026-10-19
User explicitly removes fixed-total stiffness and requests larger node edits/shorter rollout. Superseding recipe for new `mixed40_rollout_free_200_0p1k_v1`: same frozen mixed40 AE/propagator seed123 and five pristine development originals at0.1K;200 autonomous transitions,physicalp OLS60–200,full temporalgradient,no detach; individual s[1e-4,5] clamped only,no totalK constraint,30% shortestincident spring nodecap(q1.2). Adam100/lr.02/patience25/min_delta1e-5; originalgeometry/boundary/axialvalidityguard andearliestfeasibleminimum selection retained. Frozen priorrun untouched,no engineeredwarmstarts. All5finaldesigns globallyfrozenbefore15finalLAMMPS,3pairedseeds each and15hashedoriginalreuses; primaryphysical comparison retainsOLS150–499/full1500framecontactaudit,shortobjectivewindow separatelyidentified. Existing200h validationR² node.622936/stiffness−.062711,20/20each,so shorterobjectiveaccuracy is anexplicitlimitation,not evidence ofreliable gradients. No physicsscore used forsearch orselection. Preparationpending.


Free-stiffness200-step revision launched: `mixed40_rollout_free_200_0p1k_v1`; opt4804316[](5/5running),freeze4804317,15finalreplays4804318[],collect4804319. ProtocolSHA934859745ee058c55a0e478c14fbaabb92be44fcd0f6d6b75fe22f4be66f211e; manifestSHAdb02a0690331acdeb1a6dd18251b5543067d7d163097ad4f3dbed16cabbbca30; parentverified192frozenfiles andPBS. Same mixed40AE/prop,5originals,modelseed123 and3thermal seeds;200transitions/OLS60–200,fullgradient,30%nodecap,individualK/k0[1e-4,5]only,no totalKconstraint,100Adam/.02/patience25. Primaryphysical OLS150–499 retained; supplementaryobjective-window60–200 computedfororiginalsandeditsoverhashedsavedtrajectories;1500framecontactaudit. Focused200stepFDrelativeerrors3.22e-9K/1.50e-8positions;5/5originals validpredictedcompression (axialtotal−.00175to−.00242). Failureaccounting retains30conditions/15pairswithinvalids.4CPU32GB8hopt;sharedmendels_q/free:shared;afteranyopt/globalfreeze/afterokphysics/afteranycollection. Prior499fixedbudgetrun untouched. No newoptimization/physicsresults yet.


Free-stiffness200-step engineering completed: mixed40_rollout_free_200_0p1k_v1, jobs4804316[]/4804317/4804318[]/4804319; same frozen recipe/modelseed123, five development originals, three paired thermal seeds each. All5 optimizers used100steps and predictnegativep(−.283to−.375). Physicalverification15/15valid, zero contacts/imagejumps across1500frames; all30conditions/15pairs accounted. Parent verified192source hashes, protocol/design/summary coupling and15physicalinput identities. SummarySHA17f12f180e55b7dfefd4873ad0decdc0686e3e0095ad65285367e1db4179a90a.
node_mixed/47: primaryOLS150–499 originalmean0.329750→edited0.335640 thermalSD0.002793(3/3); matchedshortOLS60–200 0.308508→0.276631 SD0.001030(3/3).
node_mixed/74: primaryOLS150–499 originalmean0.331131→edited0.312072 thermalSD0.016762(3/3); matchedshortOLS60–200 0.303280→0.290370 SD0.033258(3/3).
stiffness_mixed/69: primaryOLS150–499 originalmean0.360109→edited0.372442 thermalSD0.008352(3/3); matchedshortOLS60–200 0.355475→0.376285 SD0.058788(3/3).
stiffness_mixed/74: primaryOLS150–499 originalmean0.186538→edited0.206059 thermalSD0.002851(3/3); matchedshortOLS60–200 0.200533→0.211688 SD0.094880(3/3).
stiffness_mixed/42: primaryOLS150–499 originalmean0.148078→edited0.154634 thermalSD0.001706(3/3); matchedshortOLS60–200 0.154894→0.166867 SD0.017546(3/3).
Primarysource mean paired delta node−.006585(6/6),stiffness+.012803(9/9); overall+.005048(15/15). Onlynode74 improvesprimarymean; bothnodesimprove shortwindowmean butallstiffnessmeansworsen. No physicalnegativep in eitherwindow. Thus strong predictednegative response doesnottransfer tophysicalinterventions; cannotblame solely measurementwindow mismatch. All5hit30%nodecap; totalK ratiosnode.702/.726,stiff69/74/42=1.425/1.261/1.258. No newselection or experiments. One modelseed; reportedSDthermalonly, nofinaltestclaim.


### Mixed40 AE-only latent-coordinate engineering — declared 2026-10-19
User authorizes trying latentcoordinate objective with20-per-sourceAE. New mixed40_latent_direction_0p1k_v1: frozen mixed40AE SHA0447ac49a10a2f77d94f54a7fa1b2df0bc117aa7f18f33952faf23b56884ab9c,2Dseed123,no propagator. Select coordinate maximumabsolutePearson against true_p_499 from existing validationIDs20–39/source initial_latent_rows.csv,20/20 each: nodez0 r−.357700/Spearman−.275188,z1+.773291/+.830075;stiffz0+.165355/−.093233,z1−.319116/−.294737. Thus frozenobjective node+z1,stiff−z1, rawsignedcoordinate; downstreamresponse-calibrated direction,not autonomousphysicalp prediction ortraining/checkpoint supervision. Same fivepristine0.1Kdevelopmentoriginals,individualK/k0[1e-4,5],free totalK,30%nodecap(q1.2),100Adam/lr.02/patience25/min_delta1e-5,earliestfeasibleminimumincludingoriginal;geometry/boundaryguard unchanged,no rollout-specific axialguard. All5finaldesignsfrozenbefore15LAMMPS,3pairedthermal seeds/network,15hashedoriginalreuses=30conditions/15pairs. PrimaryphysicalOLS150–499/full1500framecontactaudit;reportallfailures/sourcecounts/thermalSD. Correlations/signs andsourceCSVhash freeze beforesearch. Weakstiffnessassociation makes this exploratory,not evidenceofuseful gradients. Finaltestuntouched; preparationpending.


Mixed40 AE-only signed-coordinate engineering launched: mixed40_latent_direction_0p1k_v1; opt4804412[](5/5running),globalfreeze4804414,15finalLAMMPS4804415[],collector4804416. ProtocolSHA859ed77c8586e510a677f775f3f08342210d38a19f4d2617f4adf8b60ea05e21; manifestSHA79bdc83e1d8090c9edd377b92a17f66a3cd190d949737365f13fa581933b2260; parentverified177frozenfiles andPBS. DirectionreceiptSHA9970965237a2d014fa4d04e83396f26320a92b78b0cd4cff66882215a3c6eb4f:20/20validation/source, nodeaxis1 sign+1,stiffaxis1 sign−1, selectedbeforeoptimization. SameAE/modelseed123/fiveoriginals/3thermal seeds,100Adam/.02/patience25,free totalK,individual[1e-4,5],30%positions,primaryphysicalOLS150–499 and1500framecontactaudit. ModuleSHA719d5cb759ce072de6fc39f9ebc0e65eae28bf848509d1da28c6e75e0804664f; driverSHAc2e38e2038b7c28b937d2c3a6480fa07a268189c5e7f0eba0b04079f64d94c0c. No propagator orphysicalp objective insearch; signedlatent score and2Dcoordinates explicitlyrecorded, outsidevalidationrange diagnostic only. Node47/stiff69 FDrelativeerrorsK3.62e-7/8.44e-9,positions3.32e-9/3.82e-9; pristinepackedlatentparity≤3.49e-8. Largestgraph328nodes AEforward/backward.034/.016s,peak.754GiB;4CPU4GB8hsharedmendels_q/free:shared. All30conditions/15pairs retained;finaltestuntouched. Optimizationandphysicalresultspending.


Mixed40 AE-only trial partial status: all5 optimizations completed100updates; parentcheckedoutcomeprotocol/manifest andgraph/edit/historyhashes. Allsignedobjectivesimproved; node47 z1−3.100843→−4.795453,node74−2.561092→−4.326418;stiff69−2.932623→−1.379165,stiff74−2.950717→−1.392185,stiff42−2.934077→−1.333515. Allselectedcoordinatesoutside sourcevalidationranges (node74originalalreadyoutside); this isextrapolation,not physicalp evidence. Allhit30%nodecap;floorcountsnode47/74=50/19,stiff69/74/42=311/196/287. TotalKratios1.426/1.360/1.623/1.400/1.375respectively. No physicalresults yet(0/15);qstatglobalfreezer4804414running,physics4804415[]dependencyheld,collector4804416held. No failureobserved orrecipechange.


Mixed40 AE-only signed-coordinate trial completed: mixed40_latent_direction_0p1k_v1,jobs4804412[]/4804414/4804415[]/4804416. Declared20-per-sourceAE/modelseed123,sourcewisez1sign,100Adam/.02/freeK/30%nodecap unchanged. All15editedconditionsvalid(350/350fitframes,1500contactaudit,zero contacts/imagejumps);30conditions/15pairs retained. Parentverified177frozenfiles,5designoutcomes/graphs and15physicalinputhashes. SummarySHA5de2ebe4aff918181e27e92779f7f5e2c92571fa5591731e78c16a7c6f273afd.
node_mixed/47: originalpmean0.329750→edited0.327068 thermalSD0.025442; pairedDelta-0.002681 SD0.023844,3/3valid.
node_mixed/74: originalpmean0.331131→edited0.246523 thermalSD0.003636; pairedDelta-0.084608 SD0.002706,3/3valid.
stiffness_mixed/69: originalpmean0.360109→edited0.185987 thermalSD0.083721; pairedDelta-0.174122 SD0.089558,3/3valid.
stiffness_mixed/74: originalpmean0.186538→edited0.008667 thermalSD0.149012; pairedDelta-0.177871 SD0.151198,3/3valid.
stiffness_mixed/42: originalpmean0.148078→edited0.204110 thermalSD0.081529; pairedDelta0.056032 SD0.084446,3/3valid.
SourcepairedmeanDelta node−.043645(6/6),stiffness−.098654(9/9);overall−.076650(15/15),11/15paireddecreases,4/5networkmeanslowerthoughnode47effectsmallrelativevariation. Stiff74 seed1904372p−.163062,otherseeds+.085238/+.103825:mean+.008667 SD.149012;oneverifiednegative realization,notreproduciblynegative design. Stiff42 worsensmean. All5latentcoordinatesextrapolateoutsidevalidationrange. ThisAE-onlyobjectiveoutperforms priorfree200rollout onthisdevelopmentcohortbutthermalvariabilityislarge;singlemodelseed,nofinaltestreliabilityclaim. Noadditionalexperimentsorwinnerselection.


### Mixed40 combined2D latent direction — declared
Userauthorizescombinedz0/z1 trial. New mixed40_latent_linear2d_0p1k_v1: same2Dmixed40AEseed123,fivepristine0.1Koriginals;sourcewiseOLSwithintercept true_p_499~z0+z1 on20validationIDs20–39/source. FixedOLS/nohyperparametersearch; diagnosticleave-one-network-out2D versusz1-only(eachfoldtrained19),R²/MAE20/20 andfoldpredictionssaved. Finalall20rawlatentOLSslopesb normalizedw=b/||b||2; minimizew dotz (interceptexcluded),sourcewisefrozenbeforesearch. Response-calibratedobjective,not autonomousp;AEtraining/checkpointunchanged. Run2Dregardlessdiagnosticcomparison,no modelselectionorengineeringlabelsusedforfit. Same100Adam/.02/patience25/min_delta1e-5,free totalK,individual[1e-4,5],30%nodecap/geometryconstraints,earliestfeasibleminimumincludingoriginal. All5designsfrozenbefore15physics,3pairedseeds,15hashedoriginalreuse,primaryphysicalOLS150–499/full1500contactaudit;reportallfailures. Saveinitial/finalz/objective/calibratedp separately;outsidevalidationrangediagnostic only. Priorfrozenrunsuntouched,finaltestuntouched;preparationpending.


Combined2D direction diagnostic (noengineeringyet): independentparentOLS matches proposedrecipe. Node rawslopes[−.1750692446,1.3541791937],intercept3.6325418505,unitdirection[−.1282136977,.9917465643];stiff rawslopes[.0371517178,−.8482145906],intercept−2.4622079195,unitdirection[.0437579509,−.9990421621]. Leave-one-network-outR²/MAE:node2D .391294/.258634 versusz1only .475006/.239050;stiff2D−.338744/.304400 versusz1only−.072416/.278117;all20/20 each,oneAEseed. Addedcoordinate doesnotimprovecrossvalidatedp prediction. Userinformed;proceedpredeclared2Dengineeringtrialwithoutposthocdirectionselection.


Combined2D latent engineering submitted: mixed40_latent_linear2d_0p1k_v1,opt4804494[],globalfreeze4804495,15finalLAMMPS4804496[],collect4804497. ProtocolSHA46e1e14a07e4fd9ecf08ae7b050fc5b6054c4b9c0feacc27a00afe78fcd3744c;manifestSHA448f6d430fb92f8502a0098b12d65337c0f465d74963464c5b824267a55d385b. Parentverified177files,40leave-one-outtrain/testexclusions,andindependentOLSweights/slopes/LOOR²parity. OLSreceiptSHA25d06800ddd1711a539e7fa09ed30c06624fe304e6ebc80afa7541ce320969af;moduleSHA2c4208d764cf06b2a7b65df172c1e474f1c36f7941b0270f5ab81d0170793154;driverSHAead42125151064c3668501e73e9d9f82f1b1781eaa1dca3ba3140035065417f0. ExactdeclaredsameAEseed123/fivepristineoriginals/100Adam/.02/30%nodes/freeK[1e-4,5],sourceunitOLSdirectionsnode[−.128214,.991747],stiff[.043758,−.999042]. Calibrationheadexplicitlydistinctfromautonomousprediction;directionfituses20validationIDs20–39/source,not engineeringlabels. FocusedweightedFDmaxrelativeerror1.41e-8,packedparity≤3.49e-8,RSS.755GiB.4CPU4GB8hopt,sharedmendels_q/free:shared;all5globallyfrozenbefore15physics,3pairedseeds,30conditions/15pairs,primaryphysicalOLS150–499/full1500contactaudit. Priorfrozenrunsunchanged. Optimization/physicsresultspending.


Combined2D latent engineering completed: mixed40_latent_linear2d_0p1k_v1,jobs4804494[]/4804495/4804496[]/4804497;samefrozenrecipe/AEseed123/fiveoriginals/3thermal seeds. All5optimizers100updates,allobjectiveslower. Physical14/15valid,oneinvalidgeometry(stiff42seed904340,42contactframes);all30conditions/15pairsretained. Parentverified177sources,protocol/design/summarycoupling,5outcomes/graphsand15physicalinputhashes. SummarySHAba410f96a570f64b6d932b6e9637879a4d9741e564d45542b1acaaf306a31105.
node_mixed/47: originalmean0.329750→edited0.296996 thermalSD0.039167,valid3/3;pairedDelta-0.032753.
node_mixed/74: originalmean0.331131→edited0.180987 thermalSD0.009434,valid3/3;pairedDelta-0.150145.
stiffness_mixed/69: originalmean0.360109→edited0.193402 thermalSD0.107142,valid3/3;pairedDelta-0.166707.
stiffness_mixed/74: originalmean0.186538→edited0.017833 thermalSD0.106702,valid3/3;pairedDelta-0.168705.
stiffness_mixed/42: originalmean0.148078→edited0.124875 thermalSD0.082327,valid2/3;pairedDelta-0.026176.
SourcepairedDelta node−.091449(6/6),stiff−.132324(8/9);overall−.114806(14/15),not unconditionalsuccessbecauseonefailureexcludedfromnumericmean. Comparedpriorz1node47/74means.327068/.246523→.296996/.180987,improved;stiff69/74 .185987/.008667→.193402/.017833,slightlyworse. Stiff42valid-onlymean.124875not directlycomparableto3/3old.204110;onefailuremustremainexplicit. Stiff74onevalidnegativeseed−.100197,others+.046235/+.107460,meanpositive. Notreproduciblynegative;substantialthermalvariability. SingleAEseed/developmentcohort,nofinaltestclaim;nonewselectionortrial.


### Forty-per-source full-trajectory AE — declared
UserrequestsAE40node+40stiffnessmixedtrajectories,allframes. New mixed_eighty_allframes_ae_v1: canonicalreference16 2Dseed123,trainoriginalIDs0–19plus80–99/source (80networks×1500frames=120000),preservevalidationIDs20–39/source andengineering42/47/69/74;finaltest120–199untouched. IDsselectedbyfixedindexwithoutresponsefiltering. Datasetmanifest/all80filesexist;trainingtemperatures.01,.1,1,2,4,6K (6Knewrelative20-per-source),so comparisonchangesnetworkcountandtemperaturecoverage. Samepriorposition-onlyrecipe:onewarmupepoch thenuniformcoordinateMSEmax60epochs/patience12,batch32/lr1e-4/wd1e-5/clip1;checkpointcoordinatevalidationonly,no p supervision/selection. Fulltrainingframes0–1499/no subsampling;checkpointvalidation50linspaceframes0–499/sourceoriginalvalidationnetworkssamepreviousrecipe. PostfitAEphysicalpR²/MAE/source/countsat499OLS150–499 and1499OLS150–1499,physicalinverse/originalq.1boundarygroups/owninitialspans,initial2Dlatentcorrelationsdiagnostic. AEonly,nopropagator/engineering/physicslaunched;singleseed2Dmatchedcurrentuserfocus. Cache→train→postfitevaluate→collect chainpendingresource/inputreview;preservefrozenpreviousstudies.


Forty-per-source full-frame AE submitted: mixed_eighty_allframes_ae_v1,cache4804554→AE4804555→postfitAEevaluate4804557→collect4804558. ProtocolSHA4449b02373d6aec4557460416b13d1a30f32fe6f14426bcb0aa55e0d02c28c1f;manifestSHA3c26bbdb446fd7f9eee8c29b4ea4ba2dde203cbc81fe51cc11a5c6a7e577216d;AErecipeSHA048b222f029744d8fe9a478be889936fff3095659a0321c2caa6e5bfa7d1c0d5;scriptSHA88df3bf56e72777e3e882309674be912636b58ff8583520340accdbdcd21b454. Parentverified277frozenfiles,split/mixtureindices/recipe/PBS. Training80originalsIDs0–19+80–99/source,all1500frames200MDcadence=120000frames;4×20traincachegroups preserveoriginalIDs,2×20sparsevalidationgroupsIDs20–39 remainheldout. Temperatures.01/.1/1/2/4/6K count9/5/10/3/8/5persource. 2Dcanonicalreference16seed123,onewarmup+uniformmax60/patience12,3750updates/epoch,coordinate-onlycheckpointselection. PostfitAEpR²/MAE/source/T/horizon499/1499withvalidcountsandinitial2Dcorrelations;no propagator/engineering/LAMMPS. PriorAEmeasured3.79GiBpeak/8h03m,cache1.61GiB;newsharedmendels_q/free:sharedAE8CPU16GB96h,cache4CPU8GB4h,evaluation8CPU16GB24h,collector1CPU2GB1h. All80rawfilesmatchedmanifest/fullcadence;inputauditSHA7909bb9c2f32268f4dd0c78421530ee45ddae159811f7a9df6ce5bf0962eef47. Finaltest120–199andfiveengineeringoriginals excluded. Results pending.


Mixed-eighty AE partial status: cache4804554 complete; AE4804555 running2h08m,8CPU/~4.94GiB RSS. Warmup plus2uniformepochs recorded(7500uniformupdates);coordinatevalidationepoch0 .264725,epoch1 .268174,epoch2 .275497,so no improvement overwarmup yet. Thissecondarymetricdoesnotestablishphysicalp quality; frozenrecipecontinues unchanged. AEcompletion/postfitpmetrics notyetavailable; evaluation4804557 andcollector4804558 dependencyheld.


### Eighty-per-source full-trajectory AE — declared
User requests separate AE80each alongside running40each. New mixed_160_allframes_ae_v1:160mixedoriginals×1500frames=240000frames,2Dcanonicalreference16seed123,unchangedposition-onlywarmup1+uniformmax60/patience12/batch32/lr1e-4/wd1e-5/clip1;7500uniformupdates/epoch. Preserveexisting0–19+80–99/source,addlowest40eligibleIDsbelow120 excludingvalidation20–39 andengineeringunion42/47/69/74; addedIDs=[40, 41, 43, 44, 45, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 70, 71, 72, 73, 75, 76, 77, 78, 79, 100, 101, 102, 103]. Noresponsefiltering. Validation20–39/source50linspaceframes0–499 unchanged;final120–199untouched. PostfitAEphysicalp/source/Tat499OLS150–499 and1499OLS150–1499 plusinitiallatentcorrelations,nopropagator/engineering/physics. Reuse4old20traincaches,build4additional20caches;frozenpreviousstudies/running4804555chainunchanged. DefaultAE8CPU16GB/sharedmendels_q/free:shared basedoncurrent40each~5.13GiBmemory;newinputaudit/preparationpending.
