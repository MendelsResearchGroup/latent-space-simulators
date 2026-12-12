# Learning collective mechanical coordinates from trajectories

Draft paper skeleton, 28 October 2026. Focus: disordered spring networks saved
every 200 MD steps, from trajectory learning to mechanical interpretation,
prediction, and physical modification.

The [LaTeX manuscript](manuscript.tex) is the text for iteration. This
file retains the fuller figure plan and evidence requirements.

## Journal target

Aim first at **Nature Communications**. The proposed contribution connects
learned collective coordinates, mechanics under thermal noise, and physically
verified control. This is a scientific positioning choice, not a readiness or
acceptance prediction; the journal seeks important advances for specialists
across disciplines ([scope](https://www.nature.com/ncomms/ncomms/aims)).
**Communications Physics** is the alternative if the strongest contribution
remains a focused computational mechanics result
([scope](https://www.nature.com/commsphys/aims)).
Preparation reference: [Nature Communications author instructions](https://www.nature.com/ncomms/submit/how-to-submit).

Latent-space mechanical design is already established, including graph-based
generative models coupled to property predictors
([Zheng et al., 2023](https://www.nature.com/articles/s41467-023-42068-x)).
Position this work around learning from deformation trajectories without
mechanical-response targets, examining the resulting coordinates, and testing
their usefulness for prediction and physical control. Do not claim priority
without a fuller literature comparison.

## Central claim

A graph-conditioned autoencoder learns a compact dynamical representation
whose plane captures compression progress and nonlinear transverse response.
That representation supports prediction of mean mechanical response and,
after a small response calibration, gradient-guided physical edits.

The two-dimensional bottleneck represents dynamic information **conditional
on the reference graph**. Static graph information also reaches the decoder;
the entire network is not compressed into two numbers. Physical interpretation
and engineering calibration occur after training and are not unsupervised
discoveries of uniquely named axes.

## Abstract skeleton

1. **Problem:** microscopic network motion is high-dimensional, whereas useful
   mechanical response may depend on a few collective quantities.
2. **Approach:** learn a graph-conditioned two-dimensional representation from
   positions and trajectories, then train a latent propagator.
3. **Representation:** distinguish initial structural response ordering from
   the richer deformation paths represented after broader trajectory exposure.
4. **Prediction:** evaluate mechanical response from autonomously decoded
   positions under thermal noise, separately from AE reconstruction.
5. **Control:** use frozen-model gradients to select physical node edits,
   verify all designs afterward, and quantify directional response and the
   feasibility cost of larger edits.

## Introduction

Open with the mechanics question: can trajectories reveal collective
coordinates that are useful beyond reconstructing the training motion?
Explain why neither low position error nor a visually smooth latent path
alone establishes mechanical understanding. Introduce the three tests of a
useful representation: physical interpretation, autonomous prediction, and
intervention verified independently of the learned model.

## Results and five main figures

### 1 Sparse trajectory training reveals structural response ordering

**Question:** what generalizes when the AE sees only one trajectory from each
low-temperature family?

**Figure 1:** original one-trajectory model's raw initial z0 versus final
response, with both families overlaid and training networks marked. Use the
previously selected seed456 display (80 held-out development networks per
family), without a calibrated response readout. Put seed summaries and the
later matched-exposure/random-encoder control in the supplement; describe
the static-context route in Methods.

**Current evidence:** the one-trajectory study uses 500 frames per family and
three seeds. Strongest raw-axis absolute correlations on 80/80 development
networks per family are seed-stable for stiffness networks
(0.860/0.913/0.911) but not node networks (0.891/0.961/0.165). Show this as
response organization, not autonomous prediction. Related random-encoder and
static-descriptor studies already show response ordering; they are prior
evidence, not matched controls for this historical three-seed, 500-frame study.
The new controlled comparison below tests the learning increment under its
own shared preprocessing recipe.

**Completed matched control:** with new common, static-only preprocessing,
full-trajectory initial-latent readout R² is 0.676±0.437 node and 0.696±0.011
stiffness across three seeds (40/40 per source/seed), versus untrained
0.856±0.072 and 0.098±0.757. Static zero-displacement training collapses;
two-frame training collapses in two of three seeds. Initial ordering therefore
does not establish dynamics-dependent discovery. These are post-training
response readouts; full-trajectory AE physical reconstruction R² at frame499
is approximately zero in this matched recipe. Do not replace the historical
recipe's scores with these or present the recipes as equivalent. Exact results:
[matched exposure study](../../results/one_traj_motion_origin_200_v1/evaluation/summary.json).

Source: [paper notebook 01](01_single_trajectory.ipynb).

### 2 Broader training resolves richer mechanical motion

**Question:** does exposure to more networks add deformation information beyond
initial structural ordering?

**Figure 2:** matched one-versus-many raw latent paths; early bends overlaid
with fixed physical strain mixtures; held-out shape and bend errors; a compact
low-temperature reconstruction-versus-rollout comparison.

**Interpretation:** the latent plane mixes compression progress and nonlinear
transverse response. For the frozen 40-per-family model, the following
calibration-only combinations describe endpoint-normalized shapes over
frames 0–20:

| Family | Shape associated with Δz0 | Shape associated with Δz1 |
| --- | --- | --- |
| Node optimized | εy − 0.440 εx | εy + 0.163 εx |
| Stiffness optimized | εy − 1.455 εx | εy + 0.154 εx |

Median relative normalized-bend discrepancies are 0.121/0.200 for node and
0.265/0.153 for stiffness, on 40/40 evaluation networks each. These mixtures
outperform a calibration-only average latent time curve. Their physical weights
are fitted after training; curve normalization does not establish universal
amplitudes or exact aspect-ratio/area coordinates. One stiffness calibration
endpoint is unstable, leaving 19/20 calibration paths for that coordinate.

The existing one-versus-twenty display also changes model seed. A causal
training-count claim needs a matched-seed comparison, not just those panels.

Sources: [paper notebook 02](02_latent_dynamics.ipynb),
[physical shape analysis](../../results/narrative03_200md/ae40_strain_shapes/summary.json).

### 3 Latent dynamics predict mean response under thermal noise

**Question:** can autonomous latent dynamics preserve mechanical response
without reproducing each thermal fluctuation?

**Figure 3:** observed encoded paths versus autonomous latent paths; separate
AE and rollout p-ratio R² through frame 200; parity plots colored by
temperature; matched direct-GNN and simple dynamical baselines.

**Current evidence:** on new 0.01–2 K validation trajectories, frozen models
trained on the earlier 0.01–6 K data predict smoother paths with useful physical
response. Averaging three paired strain curves before estimating p gives
frame-200 AE reconstruction R² of 0.967 node / 0.909 stiffness. Autonomous
rollout gives 0.837 ± 0.021 / 0.728 ± 0.101 across two propagator seeds,
40/40 valid networks per family and seed. Each rollout observes frames 0–2.
The averaging changes both GT and prediction estimates and is not proof that
the model generates thermal fluctuations.

This is validation transfer within the trained temperature range, not
temperature extrapolation. The current setting has **no completed matched GNN
comparison**. Match graph information, observed history, temperature access,
network splits, training opportunities, and response estimator before making
a comparative claim. Include persistence/constant-velocity and a simple
reduced-coordinate baseline to test what the learned AE contributes.

Sources: [paper notebook 03](03_mixed_temperature.ipynb),
[three-realization results](../../results/mixed200_max2k_thermal3_v1/analysis/attention_seed_summary.csv).
The notebook currently displays the single-realization transfer result;
three-realization aggregation is a separate completed analysis.

### 4 Latent directions guide physical network modifications

**Question:** are learned sensitivities useful for changing real mechanical
response, rather than merely moving encoded points?

**Figure 4:** distinguish along-trajectory motion from between-network
separation; visualize selected nodes and actual edits; compare physical
absolute response changes against equal-budget random edits; show signed
higher/lower response for the separately calibrated direction.

**Current evidence:** within-motion node selection beats the random-control
median in 53/60 signed magnitude comparisons on the thirty-network extension.
A distinct, response-calibrated between-network direction gives the intended
physical sign in 56/60 edits, with both signs correct on 28/30 networks. Keep
these as separate objectives and tests; magnitude sensitivity does not imply
directional control. The earlier ten networks and extension may be pooled
descriptively, not counted as independent paired edits.

The AE is trained on 40 networks per family; these physical edits concern
node-optimized networks. Positions move, incident rest lengths update, and
spring stiffness stays fixed. The gradient conditions on the original observed
motion; it does not autonomously predict the edited trajectory. Calibration
uses known high/low response networks after AE training. All designs freeze
before final LAMMPS verification, with no simulator feedback in selection.

Source: [paper notebook 04](04_within_trajectory_edits.ipynb).

### 5 Larger edits expose a response and feasibility tradeoff

**Question:** does stronger movement along a fixed direction produce larger
physical changes, and where does feasible control break down?

**Figure 5:** paired response-versus-dose curves from pristine originals;
same-dose random controls; valid/planned networks at every dose; examples of
successful changes and rejected geometries.

**Current evidence:** eight predeclared lower-response doses were tested on
forty node networks. At 1×, response decreases for 37/40; at 2× it decreases
for 34/38 valid designs and falls further than at 1× in 34/38. Geometry
eligibility drops from 40/40 at 1× to 10/40 at 10×. Compare paired networks
when discussing stronger doses; medians over changing valid subsets are not
a dose-response curve for one fixed population.

No verified edit converted an initially positive response to negative among
the thirteen positive originals. The current claim is controlled response
steering, not reliable creation of auxetic designs. These dose tests reuse
explored development networks and one AE/thermal seed.

Source: [dose results](../../results/ae40_matched_inter_dose_v1/dose_summary.csv).

## Discussion

The scientific result is a useful collective representation, not unique
physical names for individual neurons. Separate the roles of the AE,
propagator, reference context, and post-training calibration. Discuss why
accurate mean response can coexist with a smoother predicted path, and why
reconstruction accuracy does not guarantee reliable intervention gradients.
Treat limited extrapolation, seed variation, and geometry failure as the
boundaries of the demonstrated method.

## Methods skeleton

- Network families, physical simulation, thermal realizations, and the
  200-MD sampling interval. State frame count and physical duration separately.
- Exact network-level train, validation, physical-readout calibration,
  engineering-development, and untouched-test splits. Group matched thermal
  realizations and low/mixed-T versions by physical structure to prevent leakage.
- Graph-conditioned AE, two-dimensional dynamic bottleneck, static-context
  route, inputs, normalizers, coordinate objective, and checkpoint rule.
- Frozen encoder and autonomous propagator, observed prefix, training horizons,
  and declared response-informed validation selection where used. Older frozen
  studies retain their original selection rules.
- Physical p-ratio from decoded positions using fixed initial boundary groups.
  Keep historical endpoint and strain-time OLS estimators distinct; a final
  matched benchmark must freeze one common estimator and horizon. Box lengths
  used for interpretation are measured GT descriptors, not model inputs.
- Source-specific calibration of physical shape fits and engineering direction;
  endpoint normalization, chord subtraction, instability thresholds, controls,
  and valid/total counts.
- ML-only edits, fixed stiffness/rest-length convention, geometry constraints,
  globally frozen designs, paired final LAMMPS verification, and every failure.
- Statistics at the network level, paired edit signs and thermal realizations,
  model-seed mean/SD, and uncertainty resampled over networks rather than frames.

## Completion criteria before submission

1. Freeze the final 200-MD evaluation protocol and run the matched direct GNN,
   reduced-coordinate, and static/random-encoder controls. Do not assume the
   latent simulator wins.
2. Repeat the representation and physical-control tests across model seeds on
   genuinely fresh networks. Freeze recipes and designs before opening final
   response results; report all planned outcomes and the size of the effects.
3. Separate training-count, family, temperature, and estimator changes in the
   presentation. The existing low-T AE1/20/40 and mixed-T AE60 studies are not
   one matched experiment or a single checkpoint.

These are evidence requirements for the proposed narrative, not authorization
to launch new runs. Detailed recipes, seeds, hashes, jobs, failures and metrics
remain in the [experiment index](../experiment_results_index.md) and linked
run artifacts.
