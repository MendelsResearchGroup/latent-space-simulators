# Experiment results index

### One versus five observed frames — declared 2026-11-03

`ae40_highp_obs1_vs5_v1`: node_low IDs85,87,89,94,95,96,102,106,107,113,115,117,
all original p>0.1. Compare static1 frame0 versus early5 frames0–4, starting
both from untouched originals. Same frozen AE40 seed123 and calibrated
high/low-p groups on IDs60–79; model is not retrained. Target input is truncated
before normalization. Same individual-node optimizer, geometry, fixed K,
rest-length updates,20-sweep/3000-attempt limit; freeze sweep5+terminal for
both arms (48 designs) before original-seed LAMMPS OLS10–50 and51-frame geometry
audit. Compare all12 paired outcomes, report every failure; no physics-guided
selection. No notebooks. Replaces unsubmitted early5-versus-spread5 study;
its compatibility probes are retained as superseded artifacts. Submitted38/38
jobs: stages4859071–4859094, merge4859095, physics4859096–4859107,
collector4859108. Static1 probe normalized exactly1 targetframe, encoder
parity4.94e-7, finite feasible gradient with Q gain4.79e-4. Earlier early5
probe reused with provenance. Results pending; exact recipe, frozen sources,
model/calibration hashes and accepted jobs are in study artifacts.

Completed audit:48/48 feasible physical designs valid through all51 frames.
At terminal, static1 lowers p10/12, median Δp−.011798; early5 lowers p10/12,
median Δp−.011254. Static1 has lower final p in10/12 paired networks, median
paired difference−.000523. Neither produces negative p. At sweep5, each lowers
p3/12 (median changes+.001022/+.001449). Similar modest terminal reductions;
no demonstrated benefit from firstfive versus frame0 on this cohort. These
fresh-start coordinate runs differ from the earlier exhausted-group recipe,
so do not interpret their smaller reduction as an isolated observation effect.
Primary verified receipt hashes and all48 full51-frame geometry validity.

### High-p individual-node continuation — declared 2026-11-03

`ae40_highp_coordinate_continue_v1`: frozen AE40 seed123, node_low development
IDs85,87,89,94,95,96,102,106,107,113,115,117 (all original physical p>0.1).
Continue each predeclared terminal ML iterate from exhaust_v1, without choosing
starts by edited physical p. Same calibrated directions, original observed
motion, fixed K, updated rest lengths and all existing geometry constraints.
Each sweep ranks all movable nodes, then recomputes the gradient for each
individual update. Try the full descent vector; when blocked, try separate
x/y descent moves and accept the better feasible ML score. Blocked nodes are
eligible again next sweep; preserve all accumulated edits. Maximum node step
.01 original mean rest length, eight halvings, strictly improving Q by>1e-12.
Stop on a sweep with no accepted moves, two sweeps with gain<=max(1e-10,
1e-6*abs(start Q)),20 sweeps or3000 node attempts. Freeze sweep5 and terminal
endpoints for all12 before physical verification (24 designs); carry early
terminal explicitly. Same51-frame physics and OLS10–50 p, full geometry audit.
Compare to original and parent terminal, report all failures and limitations;
no random-control superiority claim. Stage4CPU16GB, physics2CPU8GB,
collector4CPU8GB, mendels_q free:shared. Submitted26/26 jobs: stages
4858994–4859005, merge4859007, physics4859008–4859019, collector4859020.
ID107 starting Q reproduced within2.71e-16; feasible/axis/blocked probes passed.
Results pending.
No notebooks requested. Exact source/model hashes, recipe, starts and job
identities will be preserved in study artifacts.

### Exhaust node groups before reselection — declared 2026-11-03

`ae40_matched_inter_exhaust_v1`: same frozen AE40 seed123, node_low IDs80–119,
calibrated lower-p objective and original observed displacements. Start from
pristine originals and optimize the original top5% movable nodes, refreshing
movement gradients each update. Retire a group after a blocked update across
all nine step sizes, zero gradient, or five consecutive accepted gains no
greater than max(1e-12,1% of that group's first positive accepted gain).
Rerank remaining non-retired movable nodes using mean per-frame gradient
norm; preserve all previous edits and exclude retired groups permanently.
Use the same .01 mean-rest maximum incremental move, eight halvings, fixed K,
updated rest lengths and geometry constraints. Stop when all groups retire or
at1000 update attempts; a budget-limited run is not labelled exhausted.

Freeze step40 and terminal designs before physics, with ten uniform
permutations of the full movable-node displacement field (including zeros)
per endpoint:880 planned conditions. These controls preserve vector budgets
and moved-node counts; they need not exclude guided nodes, since the final
union may cover every movable node. No geometry repair or physical feedback.
Same51-frame simulation and physical OLS10–50 p estimator. Compare step40
with both prior methods, terminal with its own step40 and the original,
tracking distinct nodes, movement budgets, retirement reasons and valid/total.
Submitted 2026-11-03: stages4858691–4858730, global freeze4858731,
physics4858732–4858771, collector4858772 (82/82 accepted on zeus-master).
ID80 compatibility check:12/12 accepted updates, first10 edits reproduce
the fixed-support run within1.2e-14; directional gradient check passed.
Plateau/block/permutation checks passed. Completed and independently audited
2026-11-03: 407/407 feasible simulations passed full51-frame geometry checks;
473/880 planned conditions were infeasible before simulation. Guided endpoints
valid40/40 each. Step40 lowers p35/40, median Δp−.006465; terminal lowers p39/40,
median Δp−.081997. Terminal improves on own step40 in39/40, median paired
Δp−.072344; two networks newly negative (IDs84,113). Terminal worsening is
reported in the full table, not excluded. 39/40 exhaust groups,1/40 hits1000
attempts; all722 group retirements geometry-blocked, median454.5 attempts.
Median distinct moved nodes grows from7.5 at40 to80 at terminal; median maximum
node shift is0.609 original mean rest lengths at terminal. This is cumulative
many-node editing, not a sparse fixed-budget gain. Terminal controls only1/400
feasible: no complete-ten-control comparison or superiority claim there.
Step40 controls326/400 valid, guided below random median14/16 complete sets.
Completion receipt and CSV hashes verified; exact source/model hashes, seeds,
job identities and per-network outcomes remain in the study artifacts.
No all-node or every-step-reranking arm was added.
Standalone plots: all40 paired outcomes and actual-scale original/terminal
reference overlays for ID-selected examples80,90,100,110. Notebook section
removed at user request; result artifacts and figure previews retained.
High-initial-p display requested: all12 networks with original p>0.1
improve (12/12 valid), median Δp-0.114183; one becomes negative (ID113).
The highest four original-p examples are107,115,117,85, selected solely by
baseline p; all remain positive after editing. Standalone plots only.

### Repeated edits and ten-step reranking — completed; reviewed 2026-11-03

Both audits complete. Fixed-support:1217/1217 simulated conditions valid,
103/1320 planned geometry-infeasible. Reranking:796/796 simulated conditions
valid,84/880 planned geometry-infeasible. All guided endpoints valid40/40;
no simulation or trajectory-geometry failures. Same frozen AE40 seed123,
node_low IDs80–119 and original thermal seeds; recipes/jobs below unchanged.

Reranked endpoints20/40 lower physical p in36/40 and34/40; median changes
−.003035/−.005525. From20 to40,27/40 decrease further. Against fixed support,
20-step outcomes are5 better/26 identical/9 worse;40-step outcomes are
12 better/15 identical/13 worse. Reranking changes selected sets in14/40 and
27/40 respectively; median final distinct moved nodes6 versus initial5.
No consistent paired advantage from reranking; aggregate medians alone do
not establish one. Complete-ten-control median wins23/26 and19/20 (40 planned
comparisons per endpoint); no new negative-p crossings. Fixed-support results
remain36/40,36/40,33/40 reductions at10/20/40, with fixed-direction comparisons
16/38,16/32,5/16 as previously reported. One-model/thermal-seed development
evidence, with different total node counts under reranking.
Primary independently checked CSV hashes, paired counts and support turnover.
Exact completion receipts, hashes and source-wise tables are in each study's
`physical_completion.json`, `milestone_summary.csv` and per-design effects CSV.

### Refresh important nodes every ten steps — declared 2026-11-03

`ae40_matched_inter_rerank10_v1`: same frozen AE40 seed123, node_low
development IDs80–119, calibrated lower-p objective and geometry/step budgets
as iterative_v1. Start pristine originals; first10 steps must reproduce the
fixed-support run. Rerank all movable nodes at steps11/21/31 by mean per-frame
gradient norm (frames1/5/10/20/50); keep the top5% fixed within each block and
recalculate their movement gradients each step. Previously moved nodes retain
their edits when dropped. Geometry-blocked blocks may resume at the next
scheduled rerank; simulator outcomes never select nodes or steps.
Verify endpoints20/40, plus ten uniform random-node controls carrying the same
final vectors and distinct-node count:880 planned conditions, globally frozen
before LAMMPS. Compare with fixed-support20/40 and original physical p using
the same OLS10–50 estimator and full51-frame geometry checks. Track support
turnover, total distinct nodes and achieved movement; reranking can involve
more nodes, so it is not a fixed-total-node-count comparison. First10-step
physical evidence is reused. Implementation/submission pending; exact source
hashes, seeds and job identities will be saved with the study artifacts.

Launched: all82 jobs accepted. Forty preparation jobs4858414–4858454
(4858451 excluded), global freeze4858456, physical4858457–4858496,
collector4858497. Collector also waits for parent audit4858338; its six-CPU
geometry audit uses the same checks in parallel. ID80 prefix check passed:
first10 cumulative edits differ by at most1.17e-14 from fixed support.
Exact recipes, code hashes, dependency receipts and archived probe are under
`notebooks/results/ae40_matched_inter_rerank10_v1/`. No new physical results yet.

### Iterative edits resumed; manuscript references — 2026-11-03

The first nonzero-edit directional gradient check passed on ID80; old trial
artifacts are preserved under `preliminary_20261102/` and the successful local
probe under `local_probe_id80_20261103/`. Forty preparation jobs4858248–4858289
(nonconsecutive) were
accepted for all40 node_low networks and observed running. Exact accepted
jobs, resolved preconnection DNS failure, protocol and source-snapshot hashes:
`notebooks/results/ae40_matched_inter_iterative_v1/job_ledger.json`.
Same declared objective/budgets; no physical results yet. Global-freeze
job4858294, forty physical jobs4858295–4858337 (nonconsecutive), and
collector4858338 are accepted with dependencies. They verify only the
globally frozen designs and retain every failure. Exact dependencies are
recorded in the downstream submission receipt and job ledger.

Runtime update: all40 preparation jobs passed. Global freeze contains1320
conditions:1217 feasible and103 geometry-infeasible. All1217 feasible LAMMPS
runs completed with valid physical measurements (40/40 batch receipts, zero
simulation failures). Collector4858338 is checking every saved trajectory for
geometry validity; final comparative metrics remain pending that audit.

Added six verified manuscript references: Mendels2023 CV-FEST, Salman2025
dynamical-data learning, Shteingolts2026 initialization and inverse design,
and Reid2018/2019 network design. Excluded withdrawn arXiv:2601.05860 after
primary-source review. Exact URLs/statuses/claim support:
`paper/citation_audit.json`. The citations establish methodological context,
not undocumented provenance of the exact archive structures. Manuscript PDF
compiled successfully; numerical results and figures unchanged.

### Recalculated-gradient lower-p edits — declared 2026-11-02

Stopped at time-budget review: no PBS jobs or LAMMPS verification submitted.
Draft preparation processed ID80 (22/33 geometry-feasible designs), but this
artifact predates added finite-score, gradient and rounded-export checks and
is NOT approved for physical verification. The updated preparation code has
only passed syntax checking; its new numerical checks remain unverified.
Merge/physical/submission chain is incomplete. No evidence yet that repeated
gradients improve physical p. Preserve the preliminary artifact separately
before any resumed preparation; do not treat it as a validated frozen study.

User requests repeated steps and a two-hour investigation (18:30–20:30 UTC).
`ae40_matched_inter_iterative_v1`: same frozen AE40 seed123, node_low IDs80–119,
original top5% movable-node support and matched-compression calibration directions
at frames1/5/10/20/50. Start each network from its pristine original; minimize
the existing conditional AE mean projection toward high p by recalculating
position gradients each step. Original observed displacements remain fixed;
K stays fixed and incident rest lengths follow edited geometry.
Forty steps at maximum .01 mean original rest length per step; save fixed
milestones10/20/40 (nominal prior-dose equivalents2×/4×/8×). Geometry and
ML-objective-only backtracking permits up to8 halvings, with stalled paths
retained and achieved budgets reported. Check original-to-current and successive
optimizer segments. Ten existing uniform non-top groups receive each final
guided vector set without amplitude repair; infeasible controls remain counted.
Reuse prior fixed-dose comparisons and baselines. Freeze all designs before
LAMMPS; no physical feedback or best-physical-iterate selection. Same51 frames,
physical boundary strain-time OLS10–50 and all-frame geometry audit. Report
physical reductions, paired change versus fixed direction, control wins,
valid/total, gradient turning and actual edit budgets. One-model/thermal-seed
development evidence, not autonomous edited dynamics. Implementation/staging
pending; exact protocol, source hashes and job receipts will accompany artifacts.

### Figure4 negative edits — 2026-11-02

Switched both illustrations to the archived negative edits of the same node90
network, with reversed latent-direction arrows. Verified physical p changes
from −0.029375 to −0.031972 (within) and −0.030827 (between), 2/2 valid edits,
using the existing boundary strain-time fit over frames10–50. No new simulation
or example selection. Figure5 unchanged; Figure4 provenance updated and the
manuscript recompiled successfully.

### Figure4 edit-construction redesign — 2026-11-02

Replaced the main Figure4 with actual AE40 node90 latent motion (frames0–20,
frame5 forward chord), low/high-five calibration means at matched compression,
and both frozen positive node-edit sets on the same original geometry.
Seven selected nodes per objective, two shared; physical arrows20×, graph_utils
draws the nonperiodic display links. Upper-left uses frame0-subtracted delta-z;
upper-right uses raw z. Frame5 illustrates directions, not the full five-frame
gradient objective. Reuses the previous ID90 illustration without outcome
selection; no inference/training/physics. Old magnitude-versus-random figure
retained as Supplementary fig:importancecontrol. Figure5 assets unchanged
(PDF SHA f3c419502a253f8f20ae6508277c44c2fa56b31718817a4d64c3389ec6ea56b8).
Source hashes and plotting details: paper/figures/edit_directions_and_nodes_provenance.json.
Manuscript compiled in place, references checked and Figure4 PDF page reviewed.

### Manuscript within-versus-between explanation — 2026-11-02

Added concise Results subsection and Figure5 using completed evidence only:
signed physical delta-p for both node-edit objectives (40 networks/sign/study),
and within-only transverse/axial slope contributions. No training or physics.
Within direction is post-hoc; between uses matched-compression high/low-p
calibration. Describes original frame20 projection association r=.948,
saved-gradient alignment40/40, and transverse dominance77/80; Methods give
the separate between objective and exact decomposition. Figure dots retain
all160 guided edits, original10/extension30 markers and arithmetic means.
No claim of universal latent axes or physical Jacobians. Source/output hashes
are in `paper/figures/within_between_response_provenance.json`; evidence map
updated. Saved manuscript compiled in place and Figure5 page visually checked.

### Within-motion direction mechanism audit — 2026-11-02

Question: why does the uncalibrated within-motion '+' edit usually raise p?
Saved-result audit only, frozen ordinary-loss AE40 seed123, node_low IDs80–119,
one paired thermal realization/network; original ten plus expansion thirty.
No training, inference, new physics, response-based edits or manuscript changes.
Recipes/jobs remain in fixedk40/joint10 and matched_inter original/expand30 logs.
Within Q projects delta-z onto frozen local time tangents at1/5/10/20/50;
reference and observed positions shift together, holding observed displacement
and physical K fixed. Rank uses mean gradient norm, edit uses mean signed
gradient. No p label or sign relabeling enters within selection.
Actual exported within-positive node vectors have positive first-order change
in the later calibrated high-p objective40/40; selected-node gradient cosine
median.758 (full movable gradient median.558, positive40/40). Top-set overlap
75/210 nodes: objectives align locally without identical rankings.
Physical audit:920/920 intra conditions valid (40 originals,80 guided,800
controls); all41/41 fit frames10–50. Recomputed boundary p=-by/bx agrees within
1.30e-13. Exact delta-p transverse term -delta_by/bx_edit dominates77/80 guided
edits; axial-slope relative change <=.183%. Guided mean delta-p +.002334/-.002073
for +/-; correct36/40 and35/40, both33/40. Controls mean+.000076/-.000043.
Original frame20 tangent-projected motion correlates with p at r=.948 (40/40);
early1/5/10/20 mean r=.916 (omits engineering frame50; cache ends20).
Evidence supports shared response sensitivity and altered transverse motion,
not pure time advance, a physical Jacobian, or universal/microscopic causality.
Post-hoc, model/cohort-specific; no independent prospective sign validation.
Scripts, source/code hashes and per-network/per-edit tables:
`notebooks/results/within_motion_mechanism_audit_v1/{physical,gradient,representation}/`.

### Manuscript fresh-test revision — 2026-11-02

No new experiments or model selection. Main thermal figure now shows frozen
H8 fresh30/source parity with shared AE reconstruction; all30/30/source/seed.
Main table retains H1/H8/H16 latent and H1 direct GNN results, including
negative R². Existing40 thermal3 comparison and historical H16 parity/traces
remain supplementary. Abstract is qualitative; Methods state H8 training,
fresh response-blind topology selection and the frozen final-test boundary.
Evidence map and figure provenance pin source hashes. All16 completed-output
hashes reverified; plotted R² recomputed from per-network values. Saved
`paper/manuscript.tex` compiled in place to `paper/manuscript.pdf` with Tectonic;
all figure paths/references resolve and the main thermal page was visually
checked. No connected document-control compiler was available.

### Thermal3 comparison and fresh structures — completed, checked 2026-11-02

Jobs4854841 (existing40/source comparison),4854860[] (fresh physics),4854861
(fresh evaluation) completed. Existing240/240 and fresh180/180 thermal runs
complete; no failed fresh triplets. All eight output hashes in each completion
receipt verified. Frozen recipes/splits/hashes are in the launch entries below;
no retraining or checkpoint selection. Seeds123/456; same frozen 2D AE60.
At h200, mean three physical strain curves before time-OLS p-ratio estimation:

| Model | Existing node | Existing stiffness | Fresh node | Fresh stiffness |
| --- | --- | --- | --- | --- |
| AE reconstruction | 0.966734 | 0.909209 | 0.969815 | 0.948448 |
| H1 latent rollout | 0.719096 ± 0.173411 | −0.415854 ± 0.524483 | 0.746552 ± 0.247454 | −0.625162 ± 0.803996 |
| H8 latent rollout (predeclared primary) | 0.850104 ± 0.016558 | 0.799449 ± 0.011080 | 0.923857 ± 0.011817 | 0.743878 ± 0.084322 |
| H16 latent rollout | 0.836571 ± 0.020985 | 0.727770 ± 0.100684 | 0.885987 ± 0.035493 | 0.500384 ± 0.181926 |
| H1 direct GNN rollout | 0.327583 ± 0.001572 | −2.894764 ± 3.926651 | 0.375084 ± 0.145364 | −2.556159 ± 3.854859 |

R², mean ± sample SD across two model seeds for rollouts; one shared AE.
Every table entry valid40/40 existing or30/30 fresh per source/seed. Existing
cohort is validation/development; fresh cohort is now evaluated final test.
H8 generalizes to previously unused structures; stiffness retains an AE–rollout
gap. H1 latent versus H1 GNN is horizon-matched; H8 versus GNN is not an
isolated bottleneck comparison. Unknown upstream optimization ancestry remains.
Persistence has0/40 and0/30 valid p-ratios (no fitted compression); constant
velocity fails: existing node−50.919(36/40),stiffness−42.342(34/40), fresh
node−53.760(27/30),stiffness−223.625(30/30). No failures omitted.
Artifacts: `notebooks/results/paper_matched_gnn60_v1/transfer_comparison_v1/`
and `notebooks/results/paper_fresh_structure30_v1/evaluation/`:
`completed.json`, source/model-seed summaries, paired comparisons, per-network
and per-replica scores/status, physical strain curves. Manuscript unchanged.

### Fresh-structure thermal test — launched 2026-11-01

Response-blind hash selection:30 node+30 stiffness groups outside both
current200 collections, localIDs200–229/source, no WL3 signature overlap.
Eligible unused groups31node/88stiffness; six temperatures .01/.05/.1/.5/1/2K,
five/source/temperature, assignment20261101; thermalbases904297/104729/224737
plus1+newID. Frozen MetaForge harmonic physics, first201frames at200MD cadence,
equil20k +compression40k MD steps. 180 planned conditions; no response screening
or replacement. Upstream optimization ancestry remains unknown.

Simulation array4854860[].zeus-master (18tasks, max10 concurrent,1CPU4GB4h)
and evaluation4854861.zeus-master (afterany array,8CPU16GB12h), sharedmendels_q
throughzeus. Frozen AE60 and H1/H8/H16 latent +H1GNN seeds123/456, plus
persistence/constantvelocity; H8 primary chosen BEFORE fresh physics.
Primaryh200, secondary100/150, thermal3 mean-strain OLS unchanged; report all
planned30/source, failures, shared-valid comparisons, recon versus rollout.
No refit, calibration or checkpoint selection on fresh outcomes.

Initial preparation stopped before output because original tar is absent;
rerun uses preserved first50 conversion files verified against their recorded
hashes and current200 manifest ancestry. Only static frame0 accessed for
selection. Bounded201-frame adapter check on old nodeID60 exactly reproduces
12 fields/AE reconstruction/H8 rollout; no new response was opened.
Frozen source/protocol/model inventory, selection, input hashes and jobs:
paper_fresh_structure30_v1/{code_v1,cohort_manifest.json,global_freeze.json,
adapter_parity.json,job_ledger.json}. Cohort SHAb5b0a71fea2b11c8f2edaefc1f119781896c02830bcfbcafdc08ce4255e726ee;
globalfreeze SHAaaf75543b6349b3c6c89c2ee55e7c01d86c53ae4a8c507e21cd7f2fdf942c901.
Completed results are recorded above. These are unseen topology groups for the current models,
not a claim of independently generated parent lineages.

### Frozen thermal3 predictor comparison — launched 2026-11-01

Job4854841.zeus-master accepted on shared mendels_q,8CPU16GB12h; initially
queued for qlist resources. Frozen H1/H8 latent and H1 direct GNN, seeds123/456,
same max2K validationIDs60–99/source and three thermal realizations. Reuse
hash-verified AE/H16 scores; add persistence/constant velocity from frames0–2.
Evaluate through100/150/200, average three complete physical strain curves
before OLS, report source R²/valid40, shared-valid comparisons and position MSE.
No training, refit, checkpoint selection or final-test access. Code/protocol,
checkpoint receipts and submission are frozen under paper_matched_gnn60_v1/
transfer_evaluation_code_v1 and transfer_evaluation_ledger.json (manifest SHA
289e0d437792e81b9224e137e008a66d82d00894265fa8014b7c44704d61ca28).
Original physical-helper dependency hashed before submission. Completed results above.

### Manuscript existing-evidence revision — 2026-11-01

No training, simulation, checkpoint selection or new test access. Added paired
shape-control table from frozen ae40_strain_shapes/per_network.csv (cal60–79,
eval80–119/source): physical-mixture bend error beats calibration time-template
on node z0/z1 34/40,38/40 and stiffness z0/z1 35/40,36/40; all40/40 valid.
Median/IQR retained in manuscript Table tab:shapecontrol; metric is relative
L2 error of endpoint-normalized chord residual, not amplitude error.
Added completed old0.01–6K single-realization H1GNN/H1/H8/H16 validation
table separately from max2K thermal3. Six H1/H8 checkpoint hashes and selected
source scores rechecked; recipes, seeds123/456, jobs and exact scores remain
in completion entry below. Clarified estimators, dataset provenance and
uniform-control limitations. Evidence paths are in paper/evidence_manifest.json;
pending evaluations/controls documented in paper/README.md. Main figures unchanged.

### Within-path magnitude figure audit — 2026-10-31

Frozen AE40 node-low fixed-K edits only; no new fit, LAMMPS, or figure changes.
Hash-verified pooled outcomes:80/80 guided,800/800 controls valid. Sign-averaged
per-network guided/random-median ratios have median3.069 pooled40 and2.657
extension30; positive paired gains35/40 and27/30. Pooled mean excess |Δp|
.001545, network-bootstrap95% [.001091,.002013] (20k,RNG20261031).
Removing three largest gains diagnostically retains mean.001304 and32/37
positive; full-cohort results remain primary. Mean fraction of random outcomes
below guided .811 pooled/.820 extension. Smallest random denominator.000111;
largest ratio10.198 is not at the smallest denominator. Median ratio differs
from ratio of means3.098. Evidence concerns group edit locations under equal
ordered moves, not global optimality, p direction, or individual-node causality.
One AE and paired thermal seed/network; controls not degree/environment matched.
Exact definitions/hashes/intervals: paper_node_importance_preview_v1/meaning_audit.json;
script tools/analysis/check_node_importance_effect.py. Manuscript unchanged.

### Paper horizon comparison — completion verified 2026-10-31

H8 jobs4845968/4845969 completed, selected epochs10/26 and early-stopped
30/46. Checkpoint, completion, training-history and validation-history hashes
match frozen receipts. Old0.01–6K single-realization validation h200 R²,
mean±sampleSD over seeds123/456: H1 node .644905±.095281 / stiffness
−.156676±.265660; H8 .686688±.024694 / .382097±.014016; historical H16
.691507±.002305 / .375662±.011238. All40/40 per source/seed. H8 largely
recovers H16 performance; not evidence of superiority from two seeds.

Direct H1 GNN jobs4845065/4845067 also complete, selected epochs8/20,
stopped28/40. Hashes verified likewise. Node .189509±.123700 / stiffness
−1.644625±1.850895, all40/40 per source/seed. H1-vs-H1 is the matched
training-horizon pipeline comparison; H8-vs-GNN1 is not horizon-matched.
These validation scores are NOT the paper's max2K thermal3 evaluation.
Next: frozen H1/H8/GNN1 evaluation on that existing three-realization cohort,
with archived H16/AE and persistence/constant-velocity controls. No new fit,
checkpoint selection, final-test access or manuscript numerical replacement.
Exact hashes and source-wise scores remain in each run's selected_frozen.json,
fit_completed.json and validation/epoch_*/source_horizon_summary.csv under
paper_latent_h8_v1 and paper_matched_gnn60_v1.

### Paper eight-step propagator — launched 2026-10-30

Question: recover the H16 stiffness advantage with shorter H8 training after
H1 underperformed. Fresh history-attention propagators, seeds123/456; same
frozen2D AE60, old0.01–6K trainIDs0–59 and validationIDs60–99/source,
frames0–499. Full-BPTT mean eight-state latent loss, starts2–491;
effectivebatch64/micro16. Observe frames0–2, autonomous evaluation through200.
Same H1/H16 response-informed validation selection: every2epochs, h200
equal-source p-ratio R², all40/40 valid each, >1e−4 improvement/earliest ties,
patience20/max200. No p/strain/T input or training loss; no final-test opening.

Jobs4845968/4845969 verified Running on shared mendels_q, 8CPU16GB36h.
Bounded real H8 batch and frozen imports passed; no response scores yet.
Recipe, frozen dependencies, splits and hashes:
`notebooks/results/paper_latent_h8_v1/{code_v1,job_ledger.json}`.
Manifest SHA73a894e6cba18d1073227f950b190de2e8eacc7d194d562a7636c8ddcf17baf9;
protocol SHA628d5c53021c178d9fea08e78a359f10eeb23ea435b524acbbeace070df4ffa0.
Existing H1 GNN jobs and manuscript unchanged. Compare H1/H8/H16 first on
this old-temperature single-realization validation cohort, not max2K thermal3.

### Paper matched one-step predictors — launched 2026-10-30

Question: retain useful autonomous response with one-step training only, then
compare latent and direct-GNN pipelines fairly. User replaced the initial H16
plan before any study jobs were submitted; short multi-step follow-up is only
contingent on the one-step results. Frozen raw2D AE60 unchanged; fresh
history-attention propagators and direct normalized-acceleration GNN64/4,
seeds123/456. Both train old0.01–6K IDs0–59/source, frames0–499, starts2–498
(59,640 windows/epoch), observe0,1,2 and roll autonomously through200.
Effective batch64/micro16, Adam1e−4/wd1e−5/clip1, max200 with response
validation0/every2 on old IDs60–99/source, h200 equal-source R², all40/40
valid each, >1e−4 improvement/earliest ties/patience20. No p/strain/T inputs
or training targets. Different state-space losses: pipeline comparison,
not an isolated causal bottleneck test. No fresh-network final test opened.

Preparation4845060 and latent4845061/4845062 verified Running; GNN4845065/
4845067 dependency-held after successful preparation. Shared mendels_q,
8CPU16GB36h each, through normal zeus. Real bounded checks passed: GNN H1
micro16 finite gradients, .101s/~.85GiB process RSS on one112-node network;
latent finite H1 batch including last start498; both autonomous predictions
unchanged after altering future GT. These are compatibility checks, not
response results or full-data memory estimates. Primary also verified frozen
snapshot imports (497 starts each). No new scientific scores yet.

Recipe/source/checkpoint/split hashes and jobs:
`notebooks/results/paper_matched_gnn60_v1/{code_v1,job_ledger.json}`.
Manifest SHAf4b453226e3533ab00b0dfbc0013a32621b78cd1f3e8b68c41b7089b8864c977;
protocol SHA49e0040f1d14214b7a855b519853f82a6c8df4bd36fd2800bbe0d24ea1bcd6e1.
Existing H16 scores remain historical references, not relabelled one-step.
New thermal3 comparison evaluator is an unfinished active draft, deliberately
excluded from the fit snapshot; complete/freeze it separately after the fits.
The manuscript's existing numerical results have not been replaced.

Interim status later30October: preparation complete115.3s/2.67GiB peak;
allfour fits verified Running. Latent seeds123/456 completed16/20epochs,
best eligible checkpoint still epoch2 each. Old-temperature single-realization
validation h200 node/stiffness R²: seed123 .712278/−.344526; seed456
.577531/.031174 (40/40 each). Matched historical H16 selected checkpoints
give .693137/.383609 and .689877/.367716 (40/40 each). Thus one-step has
not yet retained stiffness accuracy on this validation cohort. GNN seeds123/
456 completed5/6epochs; seed123 has no fully eligible check (latest h200
node−.439955 39/40, stiffness−1.493172 40/40), seed456 best eligible epoch2
node−.701411/stiffness−5.243986 (40/40 each). These are provisional,
response-selected validation results, NOT max2K thermal3 scores or final-test
results. No stopping, new training, horizon selection or manuscript replacement
was performed at this status check. Histories remain under each arm folder.

Completion check30October: both latent jobs finished successfully, stopped
at epoch22 and selected epoch2; checkpoint/training-history/validation-history
SHA256s match each completion receipt. Final old-temperature single-realization
validation h200 R² mean±sampleSD: node .644905±.095281, stiffness
−.156676±.265660, 40/40 per source/seed. No later improvement over the
interim results. GNN jobs remain Running at epochs16/25: seed123 best
eligible epoch8 .276978/−2.953405 node/stiffness, seed456 epoch20
.102039/−.335845, each40/40. GNN results provisional. New one-step max2K
thermal3 evaluation not yet performed; manuscript and historical H16 evidence
unchanged. No new jobs launched in this completion/status check.

### Paper Methods and completed estimator check — 2026-10-30

First sequential manuscript pass: checked recipes/selection/splits for original
AE1, low-T AE40 and thermal AE60 plus old-data H3/H16 attention propagators.
Thermal3 hashes trace to `mixed200_reduced_rich_prop_60_40_100` selected
epochs6/22 (jobs4813891/4813892, SHA476ba6ce…/faa942c4…), trained on0.01–6K
and transferred unchanged to max2K. These are NOT the separate new-data
`history_only_v1/retry_v2/context_on` models (selected28/34, different hashes).
Added physical estimators, calibration-only shape fit, exact within-motion
node-gradient objective and paired-network statistics. Original Fig1 and all
frozen models unchanged. No new training, simulations or test opening.

Recovered completed estimator audit job4832971.zeus-master; three output hashes
match `paper_response_estimator_audit_v1/initial_completion.json`. Directional
strain-time OLS0–499 two-axis readout, cal40–59/eval80–119, seeds123/456/786:
full node R² .676492±.433026, stiffness .694948±.012563; all40/40/source/seed.
Static -.148992/-.031650; two-frame .214576±.629719/.226306±.446793;
untrained .853904±.071531/.091216±.760489. This changes the response estimator,
not the frozen encoder; the original raw-axis Fig1 is a separate recipe.
Analysis SHA638547fd4a09d24a59103ce7271240d30a4aee9e161cd5b0453dce7dcf803ae0;
exact split/protocol/input/output hashes remain in the completion artifacts.

Next benchmark remains unlaunched. The old direct GNN differs in exposure,
observed prefix and checkpoint rule; it is not a matched comparator. The prior
structure audit already found project exposure of all200/source identities,
so fresh thermal seeds alone cannot supply a fresh-network final test.

### Paper evidence and figure audit — 2026-10-28

Scope: influential-node selection, not auxetic optimization. Existing frozen
AE40 seed123 within-motion node-only edits: extension30 guided60/60 and
random600/600 valid, 53/60 guided arms exceed matched random median.
Network-level mean paired excess |Δp|=.001476, bootstrap95% [.000987,.001968]
(20,000 resamples, RNG20261028, paired signs kept together). All800 pooled
controls copy exactly the guided displacement vectors onto non-top nodes.
Source-wise original10/extension30/pooled40 summaries and display selections:
`notebooks/results/paper_node_importance_summary_v1/`; no new simulations.

Measurement audit reproduces saved thermal three-realization OLS0–200 scores
and engineering OLS10–50 outcomes. A universal .001 fitted axial-span gate
would invalidate the short engineering interval (~.0008 span), so historical
window-specific validity is retained, not silently harmonized. Sensitivity
scores and input hashes: `notebooks/results/paper_response_estimator_audit_v1/`.
Initial-readout directional-estimator rescore accepted as4832971.zeus-master,
4CPU16GB3h shared mendels_q; running at submission check. No training or
reserved-test evaluation. Frozen script checks old endpoint/readout parity,
float64 physical inversion, and same cal40–59/eval80–119, seeds123/456/786.
One SSH exit255 without jobID preceded a checked non-duplicate retry.
Exact hashes/resources/receipt: `paper_response_estimator_audit_v1/` under
`notebooks/results/`. Results pending; no completion polling requested.

Primary reviewed five main manuscript figures and one supplementary bend plot;
figures use existing evidence, fixed/declared example selection, no test-set
opening. Manuscript: `notebooks/latent_space/paper/manuscript.tex`. Node plots
show actual selected positions and labelled12× arrows; thermal phase paths
are single-realization illustrations, parity uses averaged strains. LaTeX
source references/assets checked; compilation tool unavailable in this session.
Benchmark exposure audit found all200/source structures shared between old
and new temperature data; IDs100–199 were already evaluated historically.
These cannot be rebranded as an untouched final test. No matched GNN training
has been launched; prospective new structures remain needed for a fresh test.

### Reduced mixed-temperature AE and learning-rate follow-up — 2026-10-18

`notebooks/results/mixed200_reduced_temperature_ae/`: one canonical raw-target
2D AE, seed123, 20 matched network IDs/source, training frames0–499. New
temperatures .01/.1/1/2/4/6K replace old .1/1/5/10/20/30K; source networks,
thermal seeds, cadence and compression recipe match. Validation60–79 selects
on coordinates; development80–119 gets source/temperature physical time-OLS
p-ratio R² at horizons10/20/50/100/150/200 with valid/total counts. Final
IDs>=120 untouched. The existing all-T raw H499 run is the matched baseline.
Job4800140.zeus-master completed on `mendels_q`, 8CPU/16GB shared. Coordinate
validation selected epoch1 (loss .651360). At development horizon200, physical
time-OLS AE p-ratio R²: node .752773 (40/40 valid), stiffness .444080 (40/40).
At horizons10/20, fitted prediction validity is 0/40 node and 0/40–2/40
stiffness, so those R² values do not establish early-response accuracy. Full
source/horizon and temperature rows, saved physical positions, seed123 recipe,
source hashes and job identity are in the run artifacts. No propagator or
response-based training/selection.

Frozen-checkpoint estimator audit reproduced the primary 0..200 scores exactly.
Diagnostic 20..200 scores are node .760845 and stiffness .428805 (40/40 each);
50..200 gives .711255/.481030 (40/40); 100..200 gives .680538 (37/40)
and .567015 (31/40). Later windows change the measured response and validity;
they are not a correction or a basis for checkpoint selection. Exact fixed
frame-0 normalization, common-mask checks and per-network rows are in
`mixed200_reduced_ae_tuning/measurement_audit/`.

Separate frozen-checkpoint box audit on the same development80–119 and 0..200
window: GT fixed-node boundary p versus GT simulation-box p gives R² node
.916863 and stiffness .639725 (40/40 each), showing a material stiffness
measurement difference. Matched-estimator AE versus GT boundary remains
.752773/.444080 (40/40); AE boundary versus GT box is a cross-estimator
diagnostic .722265/.539978 (40/40), not a replacement score. The AE median
fitted axial span is smaller than GT boundary span in both sources. Exact
per-temperature rows, raw-trajectory hashes and estimator checks are in
`mixed200_reduced_ae_tuning/measurement_box_audit/`.
An affine fit to all-node positions is a worse GT box proxy than the registered
boundary measure: GT affine versus GT box R² node .890917/stiffness .546971,
MAE .102890/.127648 (40/40 each), versus boundary .916863/.639725 and
.075228/.092465. Matched AE-affine versus GT-affine R² is .759453/.558529;
the higher stiffness score does not validate an estimator change. AE-affine
versus GT box is cross-measurement only (.708263/.523637). Retain the primary
boundary estimator; full rows and checks are in
`mixed200_reduced_ae_tuning/measurement_affine_audit/`.

`notebooks/results/mixed200_reduced_ae_tuning/`: predeclared seed123 learning-rate
comparison on the exact cached data and split: constant3e-5, constant3e-4,
and a per-step linear ramp1e-5→1e-4 over the first5 of61 total passes. Reuse
the completed constant1e-4 baseline; no duplicate fit. Canonical raw-target2D
AE, trainframes0–499, Adam weight decay1e-5, batch32, clip1, equal-source
coordinate validation minimum across all epochs0–60. Same physical AE evaluator
at horizons10/20/50/100/150/200; final IDs>=120 untouched. Protocol and code
snapshot frozen before submission. Jobs4801602/4801603/4801604.zeus-master
accepted via normal zeus, 8CPU/16GB shared each, 36h wall; all completed. Report
all four arms; if naming a preferred arm, use the lowest raw-coordinate
validation minimum, never development p-ratio.

Completed LR comparison (seed123, h200 development p R² node/stiffness,
40/40 valid for each source/arm): baseline1e−4 .752773/.444080;
3e−5 .699855/.475476; 3e−4 .657777/.268461; ramp5
.692651/.480357. Selected epoch and equal-source raw-coordinate validation
minimum respectively: baseline1/.651360, 3e−5 5/.649956,
3e−4 0/.655068, ramp5 3/.652411. Thus 3e−5 is the predeclared
coordinate-preferred arm, not a development-response choice; the highest
single-seed stiffness AE p score is ramp5. All three new AE checkpoint hashes
match fit receipts; exact source/horizon and fitted-span rows are saved.
No rollout was trained for these three arms in this comparison.

### Reduced-T AE extra-network parity — launched 2026-10-19

`mixed200_reduced_heldout_expansion` evaluates only the frozen baseline raw2D
AE job4800140, seed123, on the 40/source IDs in 0..59 omitted from its exact
20/source training set; checkpoint and split agree. These additional IDs are
disjoint from validation60..79 and original development80..119; frame0
topology-hash metadata show 40 unique additional networks/source and zero
overlap with fit/validation/original development in either source. They are
newly evaluated held-out networks for this checkpoint, not untouched final
test IDs>=120. The registered physical q.1 boundary p estimator0..200 and
inverse are unchanged. Save additional40 and combined80 source-wise metrics
and labeled original/additional/combined stiffness parity; retain original
negative outlier. One evaluation-only job4804932, `mendels_q`, 8CPU16GB
shared/6h, running at submission. Frozen code manifest SHA256
`d5d5f2de4055c860e10ed5712e84281e6a636177833f9ea6cc51fc7b2d0b85ed`;
full exact IDs/hashes in ledger. No retraining or
response-based selection.

Job4804932 completed with all receipt/artifact SHA256s verified. At h200,
AE reconstructed-position p R² on stiffness is original40 .444080,
additional40 .631417, combined80 .490351 (valid40/40,40/40,80/80);
node is .752773/.730700/.748337 with the same counts. Original negative
stiffness outlier remains in the original and combined parity panels; plot
`mixed200_reduced_heldout_expansion/stiffness_parity_original_additional_combined.png`
uses common equal axes and identity lines. The additional cohort supports
nonzero AE stiffness reconstruction skill beyond the first40, but it came
from the unused original training-ID pool and is not the reserved final test.
No response-based fitting or model selection was done on either cohort.

### Reduced-T matched two-frame autonomous pilot — launched 2026-10-18

`notebooks/results/mixed200_reduced_matched_rollout/`, seed123: frozen raw2D AE
from job4800140 plus canonical latent-delta MLP64 versus direct normalized
acceleration GNN64/4 message-passing blocks; constant-velocity and independent
AE reconstruction are diagnostics. Both observe only exact frames0,1 and
predict2..200, with static frame0 reference/physical springs and no future
GT state/box/boundary forcing or response inputs. Exact 20 train IDs/source,
500 frames, transitions1..498, 60 full passes, batch32, Adam1e-4/wd1e-5,
clip1. Different latent-delta versus acceleration training losses make this a
pipeline comparison, not a causal bottleneck test. Both select minimum
equal-source physical one-step next-position MSE on fixed32 transition times
and validation IDs60..79/source, without p/strain selection. Development
IDs80..119/source will report source-wise physical boundary p R² with valid/40
at horizons10/20/50/100/150/200, fitted axial/transverse spans and coordinate
MSE; final IDs>=120 untouched. Frozen code manifest SHA256
`72f4d1f9e143ff3d1b475d4ba1882fae88c2449b9e1065324b9d33aaed87dacc`;
80/80 GT h200 p values matched baseline within2.22e−16 before launch.
Jobs4801789 latent/4801790 direct, `mendels_q`, 8CPU16GB shared, 36h wall,
both running at submission. Full split/data/checkpoint hashes,
recipe and job ledger are in the run artifacts.

Latent job4801789 completed, seed123, selected coordinate-validation epoch0
after all60 passes/37,380 updates. Autonomous latent
physical p R² at h100/150/200: node −.146264 (14/40), .496365 (40/40),
.737527 (40/40); stiffness −.129384 (21/40), −.178819 (39/40),
−.158079 (40/40). Separate frozen-AE reconstruction h200 remains node
.752773 and stiffness .444080 (40/40 each). At h200, autonomous fitted axial
compression-span MAE is .001712 node/.001433 stiffness (40/40 each), versus
AE reconstruction .000934/.001062; transverse-span MAE is .000840/.001084
versus AE .000545/.000709. Thus the stiffness autonomous response degrades
despite a valid ratio on all40 networks; coordinate/spans and source-wise
prefix rows are in the saved development artifacts. Final test untouched.

Direct GNN job4801790 completed, seed123, coordinate-validation epoch56,
37,380 updates; h200 autonomous p R² node .030081 (39/40 valid) and stiffness
−9.550557 (29/40), versus latent .737527/−.158079 (40/40 each). All80
saved direct physical position paths are finite; the 12 invalid h200 direct
p estimates have201/201 finite frames but fitted axial spans below the
registered absolute .001 gate, so invalid p does not mean numerical position
explosion. Direct h200 axial-span MAE node .013475/stiffness .005543, much
larger than latent .001712/.001433. One model seed, no seed SD; this compares
different model families/objectives, not a causal bottleneck effect. Frozen
checkpoint hashes and full source/horizon rows are in the run artifacts.

### Reduced-T stiffness follow-ups — launched 2026-10-18

Count/specialization study `mixed200_reduced_count_focus`: fresh raw2D
canonical AEs, seed123, joint5/source IDs31,30,59,42,33 (temperatures
6/.01/2/.1/1K, omits4K), joint10/source IDs31,30,59,42,33,25,54,4,41,37
(all six temperatures, uneven coverage), and stiffness-only20 using the
existing split's exact20 stiffness IDs. Reuse joint20 AE job4800140. All
use frames0..499, 61 full passes/batch32/Adam1e−4/wd1e−5/clip1 and raw
coordinate-only validation IDs60..79/source (stiffness only for specialized);
fewer networks mean fewer updates, not repeated examples. Each selected AE
then gets its own matched canonical two-frame latent-delta propagator on all
t1..498 for60 passes, selected by physical one-step position MSE. AE and
autonomous physical p/spans on development80..119 will be separate; final
IDs>=120 untouched. Jobs4802143 joint5/4802144 joint10/4802145 stiffness20
were launched shared8CPU16GB/36h. Frozen code manifest SHA256
`c9e547e314d179ff49f25e78d0f615372b60e7de4cb9f0b851c2af98c051e5ef`;
joint-arm outcomes below; no response supervision/selection.

Completed joint5/job4802143: h200 AE p R² node .758838 (40/40),
stiffness .313289 (40/40); autonomous .502338 (30/40), .070484 (38/40).
AE/prop selected epochs7/57. Joint10/job4802144: AE .581556/.306874
(40/40 each), autonomous .772962/−.007149 (40/40 each); epochs2/58.
Stiffness-only20/job4802145 remains separately reported below.
All six joint5/joint10 AE and propagator checkpoint hashes matched fit
receipts. Count-arm coordinate-validation losses are not directly comparable
across training normalizers/validation pools. One seed, no SD; fewer
networks did not resolve stiffness h200 autonomous response here.

Stiffness-only20 job4802145 subsequently completed, seed123; AE raw-coordinate
validation selected epoch1 (19,093 updates over61 passes) and its propagator
physical one-step position validation selected epoch12 (18,720 updates over60
passes). On stiffness development80..119 at h200, AE reconstructed-position
p R² is .072411 (40/40 valid), and autonomous rollout p R² is .024398
(40/40), versus reused joint20 AE .444080 and historical joint20 rollout
−.158079 (40/40 each). The slightly positive specialized rollout does not
offset much weaker reconstruction, and a single seed with different train
exposure and stiffness-only checkpoint-validation pool does not support a
joint-family interference explanation. Checkpoint SHA256s match fit receipts;
physical span/position rows and exact recipes are in the saved artifacts.

Separate fixed-AE propagator factorial `mixed200_reduced_prop_focus` keeps
AE4800140 frozen: history1 or2 crossed with one-step or eight-step
prediction-only latent loss, four seed123 arms on identical20/source IDs and
t1..491 starts, 60passes/batch32/Adam1e−4/wd1e−5/clip1. All select on
autonomous physical position MSE at frames50/100/200 across validation
60..79/source, never p/strain; development80..119 reports AE reconstruction
separately and rollout p/spans at h50/100/150/200, final>=120 untouched.
Historical job4801789 used a different transition/selection protocol and is
not a factorial arm. Shared frozen-AE encoding prep job4802148 is running;
arms h1_k1 4802149, h1_k8 4802150, h2_k1 4802151 are held afterok prep,
and h2_k8 4802152 also waits afterany h1_k1 to cap concurrent new arms at3
and total related running jobs at10. All8CPU16GB shared/36h. Frozen code
manifest SHA256 `3cbcece53e138b4d83514fac985ba91fc060383eb17a443398242b2431977f9b`;
all four arms and shared cache subsequently completed, one model seed so no
SD. Cache/checkpoint SHA256s verified against receipts, with no failures.
At h200, source-wise autonomous physical p R² (each valid40/40) and selected
autonomous-coordinate validation MSE are:

| Arm (job) | Selected epoch | Validation MSE | Node R² | Stiffness R² |
| --- | ---: | ---: | ---: | ---: |
| h1_k1 (4802149) | 1 | .000300178 | .770322 | −.171342 |
| h1_k8 (4802150) | 0 | .000300459 | .759348 | −.155080 |
| h2_k1 (4802151) | 0 | .000315695 | −1.259125 | −.036679 |
| h2_k8 (4802152) | 0 | .000301806 | .731090 | −.115627 |

All completed60passes/36,840 optimizer steps. Coordinate-selected h1_k1
slightly exceeds historical latent node R² .737527 but worsens its stiffness
R² −.158079→−.171342; no arm restores positive stiffness rollout R².
The h2_k1 stiffness gain accompanies severe node regression. AE
reconstruction remains separate at h200 node .752773/stiffness .444080
(40/40 each). This factorial did not resolve the stiffness autonomy gap;
no development-p-based arm selection or final-test use. Full h50/100/150/200
and axial/transverse span rows are in run artifacts.

Missing-terminal-artifact recovery `mixed200_reduced_h2_terminal` is
completed as job4813357 on shared `mendels_q` 8CPU/16GB/36h; frozen code
manifest SHA256
`213c4a06f10b2222efd45222dd9614b223ebd30ea5d29f314a8210f26af715bf`.
It exactly reruns the original h2_k8 seed123 20/source starts1..491,
60passes/36,840updates with the same frozen AE/cache and prediction-only
latent loss, but saves terminal pass59 before restoring the original
physical-coordinate-selected epoch0. The selected checkpoint's tensors,
normalizers and epoch must match the historical run; scalar training-history
differences are diagnostic. Both h1 and h2 observe only true frames0,1,
then roll out; h2 does not gain another observed frame. Development80..119
terminal checkpoint SHA256
`50521e941195a0bc6cfb08a7b8129845c4d73621263a47f6541ad580f8bcf391`;
physical-selected epoch0 tensors reproduced bit-exactly, train statistics
matched, and full scalar history agreed within1e−10. Independent audit
`notebooks/results/mixed200_reduced_h2_terminal/diagnostic/receipt.json`
recomputed all480 saved per-network prefix rows/12 source summaries with
max R² discrepancy4.44e−16 and exact counts. Terminal autonomous p R²
node/stiffness h100 .175566/.030807 (40/40,35/40), h150
.673404/−.007616 (40/40,39/40), h200 .808135/.224887
(40/40 each). H200 axial/transverse span MAE node .000638/.000574,
stiffness .001110/.000845 (40/40 each); frozen AE reconstruction remains
separate .752773/.444080 (40/40). H50 has only4/40 node and5/40
stiffness valid, so no early-horizon conclusion. Against existing h1_k8
terminal .824200/.199857, h2 changes node/stiffness h200 R² by
−.016064/+.025030; stiffness squared p-error improves on23/40 networks.
This is descriptive single-seed evidence, not robust h2 superiority or
development-based selection. The earlier sandbox
DNS submission attempt failed before PBS acceptance; normal zeus escalation
accepted this one job. No AE retraining, p/strain training/selection,
development-winner choice, or final>=120 use; one seed, no SD.

### Reduced-T frozen-AE propagator capacity pilot — submitted 2026-10-21

`mixed200_reduced_prop_capacity` tests whether canonical no-history latent MLP
width or longer prediction-only loss helps autonomous stiffness response while
preserving node response. Frozen AE4800140 and its hashed latent cache, exact
20/source training IDs and validation60..79/source are reused; no AE retraining.
Four seed123 arms are width16/32/128 with loss horizon8 and width64 with loss
horizon32. All use starts t1..467, 60 full passes, batch32, Adam1e−4/wd1e−5,
clip1, and train-only statistics. Checkpoints select earliest relative-1e−6
minimum equal-source autonomous physical position MSE at frames50/100/200,
never p/strain. Development80..119/source will report AE and rollout physical
boundary p R² separately at h50/100/150/200 with valid/total counts and span
errors; final IDs>=120 remain untouched. Historical width64/horizon8 job4802150
used starts1..491 and is a nonmatched comparator, not a new factorial arm.
Jobs4811145/4811146/4811147/4811148 correspond to width16-h8/width32-h8/
width128-h8/width64-h32, accepted and running on `mendels_q` with shared
8CPU/16GB each. Frozen code manifest SHA256
`ec574871ba6da3fd0fd28533e638d4f6c79ae541b657af1bfdf2011a591bf4fc`;
full cache/checkpoint/split hashes and job receipts are in the run artifacts.
All four completed without reported failures; saved checkpoint SHA256s match fit
receipts. At h200 the autonomous node/stiffness p R² values (all40/40 valid)
are width16-k8 .741387/−.145098, width32-k8 .732021/−.154082,
width128-k8 .633784/−.110529, and width64-k32 .806740/−.146105.
Coordinate validation selected epochs2/1/0/0 respectively, with MSE
.000300000/.000300707/.000302628/.000302014; all completed35,040 updates.
The width64-k32 node score is strongest among these arms but stiffness remains
negative. Historical width64-k8 h200 .759348/−.155080 (40/40) used different
starts/statistics. Frozen-AE reconstruction stays separate at h200
.752773/.444080 (40/40). At h50 node fitted p validity is0/40 in every
arm, so no early-response claim follows. Full h50/100/150/200 source-wise
validity and span-error rows are saved in each arm's development artifacts.
One model seed only, no seed-SD claim; no automatic sweep.

### Reduced-T propagator information pilot — submitted 2026-10-21

`mixed200_reduced_prop_information` tests whether an extra observed frame or
known simulation temperature improves autonomous response with AE4800140
frozen. Three fresh seed123 hidden64/two-GELU latent MLP arms use the same
20/source cached training IDs and starts t2..491: history2 without T, history3
without T, and history2 with train-standardized temperature_K from verified
source/ID metadata. The T input is an authorized known simulation condition,
not inferred; no extrapolation beyond the observed T grid is claimed. History2
arms observe true frames0,1 and predict from2; history3 observes true0,1,2
and predicts from3. Thus history3 has extra observed information. All use k8
prediction-only latent loss, 60 passes/batch32/Adam1e−4/wd1e−5/clip1 and
earliest relative-1e−6 minimum equal-source autonomous physical position MSE
at frames50/100/200 on validation60..79. No source, p, strain or time input,
loss or response-based selection. Development80..119/source uses unchanged
physical boundary time-OLS p0..h at h50/100/150/200; common raw position-error
comparison uses frames3..200, with exact observed prefixes recorded. Final
IDs>=120 untouched. Jobs4811161 history2-noT, 4811162 history3-noT and
4811163 history2+T accepted/running on shared `mendels_q` 8CPU/16GB/36h;
frozen code manifest SHA256
`0763dabb69b693f2fd50f8b59024c641fd90a6bd5546a26b6b52f68b0a30d97d`.
All three completed without reported failures; checkpoint SHA256s match fit
receipts. At h200 autonomous node/stiffness p R² (each40/40 valid) are
history2-noT .647869/−.110909, history3-noT .503336/−.184938, and
history2+T .691839/−.205963. Position-validation selected epoch0 for all,
with MSE .000301709/.000301039/.000300964 respectively; each completed
36,780 updates. Common physical position MSE over frames3..200 on node/
stiffness development is .000255246/.000505094, .000255350/.000503013,
and .000255313/.000503188 respectively (40/source). Frozen-AE reconstruction
h200 remains .752773/.444080 (40/40) separately. Extra observed frame2 did
not improve either source here; adding known T improved node versus the fresh
history2 control but worsened stiffness. This single-seed, same-grid pilot does
not establish T irrelevance or extrapolation behavior. H50 node fitted-p
validity is0/40 in all arms; full h50/100/150/200 source-wise counts and
span-error rows are in each development artifact. One seed, no SD; no new jobs.
Full temperature, split, cache, AE and code hashes are in the run ledger/recipes.

### Reduced-T matched warm-start AE adaptation — submitted 2026-10-21

`mixed200_reduced_ae_adaptation` tests a bounded training intervention, not
fresh AE superiority: control reconstruction adaptation, temperature-conditioned
AE/prop adaptation, and dynamics-aware AE/prop adaptation, all seed123 from
identical AE4800140 and h1-k8 propagator4802150 weights. The temperature arm
adds a zero-initialized known-T adapter to reference node features and a
zero-initialized propagator T input; real-graph baseline h0/latent/
reconstruction/rollout zero-edit parity passed for all arms before freeze.
The dynamics-aware arm alone adds decoded future-position error at k1/4/8 to
the common observed reconstruction and detached-target latent-k8 losses.
Both position terms use the same frozen standardized normalized-displacement
units; no p/strain input, loss or selection. Exact20/source training IDs,
fixed32 times1..491/network, 20 passes/batch32/Adam AE1e−5/prop1e−4,
wd1e−5/clip1; all baseline normalizers frozen, T statistics train-only.
Joint AE+prop checkpoints select minimum equal-source autonomous physical
position MSE at frames50/100/200 on validation60..79/source. AE and
autonomous physical boundary p at primary h100/150/200 will be reported
separately on development80..119/source, with valid/total and fitted spans;
final IDs>=120 untouched. The evaluator also saves diagnostic h10/20/50.
Jobs4811371 control, 4811372 temperature, 4811373 dynamics-aware completed
on shared `mendels_q` 8CPU/16GB/36h. Frozen code manifest SHA256
`3c83de7f539908bf3adab928a7495e1190c539b5daac6756a3a2efbe888930d3`;
full source/checkpoint/recipe hashes and job receipts are in the study ledger.
One seed only, no SD; post-fit outcomes below.

Completed adaptation: jobs4811371/4811372/4811373, all20passes and800updates;
all three checkpoints selected epoch0 by the predeclared equal-source autonomous
coordinate validation rule. Model SHA256 control
`519fe69acace861f9d093b709ab8f43f89f33255473633f04d4c242df56e6890`,
temperature `84f55691dab4290e1709f504a7c54cc98f7ae5027062991f59979f62a04c4ac0`,
dynamics-aware `57ed593ee4f221eeb26735c15bcd67c661127d2fbdf1cbe02343c75456b0965f`;
all verified against saved checkpoints. At h200, AE reconstruction p R²
node/stiffness: control .733337/.440342, temperature .733442/.440409,
dynamics-aware .740221/.438273; autonomous rollout: control
.734217/−.152305, temperature .734322/−.152278, dynamics-aware
.736624/−.150754. Every source/arm/mode has40/40 valid; exact h100/150,
fitted axial/transverse spans and failures remain in per-arm development CSVs.
This matched warm-start, single-seed test offers no evidence of a substantive
stiffness rollout gain; it does not rule out full AE retraining. No new jobs.

### Reduced-T stiffness-autonomy follow-ups — submitted 2026-10-21

`mixed200_reduced_latent_dimension_followup` uses the exact reduced-T 20/source
training IDs, validation60..79 and development80..119, seed123. Job4812165
reuses the coordinate-selected LR3e−5 2D raw AE (SHA256 `8b7150393452fd4e8874cfd76a4d2c92da97f972309c368fce1d03c81ad8b275`)
without refitting and trains the canonical hidden64 h1-k8 propagator. Job4812166
fits a fresh canonical raw-target 4D AE for61 full passes, then the same
dimension-matched propagator. Both propagators use all t1..491 starts,
60passes/batch32/Adam1e−4/wd1e−5/clip1 and earliest relative-1e−6 minimum
equal-source autonomous physical position MSE at validation frames50/100/200.
The 4D AE uses the original coordinate-only checkpoint rule; neither arm uses
p/strain/T/source labels in model input, loss or selection. True frames0,1 only
seed rollout; AE reconstruction and autonomous physical fixed-q.1 boundary p
at h100/150/200 are separate post-fit development outcomes. Final>=120 is
untouched. Both jobs completed, shared `mendels_q` 8CPU/16GB/36h;
code-manifest SHA256 `ac599210efc495b577d59405ad5b28106707d6d533cea4d3505097b8017dcf4e`.
Real-graph 4D encode/decode/prop-backward shape check passed. LR3e−5
job4812165 completed 60 passes/36,840 updates; prop checkpoint selected
epoch0, validation MSE .000299673253, checkpoint SHA256
`a63282ccf834baab6effd7824303e8c64c90904a4a8720dbe2df547601ee6e7a`.
At h200 AE reconstruction p R² node/stiffness .699855/.475476 and autonomous
.776497/−.175962, all four 40/40 valid. Autonomous axial/transverse fitted
span MAE: node .001120/.000637; stiffness .000756/.001100 (40/40 each).
Thus lower-LR AE improves stiffness reconstruction against baseline .444080,
but this propagator does not improve stiffness autonomous response over
historical −.155080. Final matched 4D job4812166 completed 61 AE passes
(38,125 updates, coordinate-selected epoch2) and60 propagator passes
(36,840 updates, physical-coordinate-selected epoch20). Final AE SHA256
`8ce7bda0ce612eb0452d93e9b5f865f56759feffa8c62e02ae381fb97efca827`
matches the provisional 4D snapshot exactly; propagator SHA256
`2f0ee5fb6cd330a2014c0a09a5acf9c831ab259aec65c87822c69a6efca61f6b`.
At h200 its AE reconstruction p R² node/stiffness is .535939/.299113,
and autonomous physical-selected rollout is .738419/.092912 (40/40 valid
each); the complete h100/150/200 source-wise rows, MAE, spans and counts
are saved. Per-network recomputation agrees with all12 summary rows to
≤2.22e−16. The final AE is the same snapshot used by job4812980, but this
original job's physical-selected propagator is a distinct checkpoint from
that snapshot follow-up's terminal-primary propagator. Thus no 4D AE
reconstruction gain over the matched 2D arms is shown; rollout comparisons
also differ in checkpoint selection. One seed, no seed SD; final>=120 untouched.

Provisional 4D snapshot follow-up `mixed200_reduced_4d_snapshot` job4812980
completed on shared `mendels_q` 8CPU/16GB/36h;
frozen code-manifest SHA256
`062e92b467b00b43f44d8fe1926b9029d7aeead95c53878f44474f346e709025`.
It atomically copied ongoing 4D AE job4812166's coordinate-best epoch2
checkpoint (before/copied/after SHA256 all
`8ce7bda0ce612eb0452d93e9b5f865f56759feffa8c62e02ae381fb97efca827`),
receipt SHA256 `57a8a6a3c3889579458e9b316b3f6004a2e754cdb910ef761462157969cec61a`.
This was a provisional prefix-best AE; the final 61-pass matched 4D AE
subsequently matched its SHA256 exactly. With this frozen copy, evaluate AE and
train fresh canonical 4D k8 prop seed123 on original20/source,
60passes/36,840updates, terminal59 primary with physical-best diagnostic;
development80..119 h100/150/200 physical p only postfit. No p/strain
training or selection, final>=120 untouched. The 4D propagator finished
60passes/36,840updates; terminal checkpoint SHA256
`8c27c190796953e17a14926eb0fec9e69abf490118638f85e949288b4d3526e2`.
Its provisional-snapshot AE reconstruction p R² node/stiffness at
h100 .469988/.308132 (32/40 each), h150 .612162/.352259
(38/40,39/40), h200 .535939/.299113 (40/40 each). Terminal autonomous
p R² at h100 .079485/−.124189 (38/40 each), h150
.527614/−.309471 (40/40,39/40), h200 .553060/.064220
(40/40 each). H200 axial/transverse span MAE AE node
.001058/.000540, stiffness .001026/.000734; autonomous node
.000573/.000707, stiffness .000906/.001020 (40/40 each). These
per-network results were independently recomputed against source summaries
to≤1e−12. They do not establish a 4D gain over the completed 2D AE or
terminal h1-k8 pilot; the final 61-pass 4D AE is still training, so this
snapshot must not be reported as the final matched 4D study. Secondary
physical-position-selected diagnostic chose epoch20 (checkpoint SHA256
`21be11240df44ecbfd57dcf1c7a8985fdc8e334ecbe1b5cdfac58bc3d19d07fc`,
validation MSE .0003020091); its h200 autonomous p R² is
node .738419/stiffness .092912 (40/40 each), with axial/transverse span
MAE node .000598/.000556 and stiffness .001034/.000925 (40/40 each).
The AE reconstruction under this same snapshot remains .535939/.299113;
all secondary source/horizon rows also independently match summaries
to≤1e−12. Job completion receipt records terminal and diagnostic hashes;
one seed, no SD.

Separate `mixed200_reduced_full_rollout` jobs4812160 (frozen baseline AE)
and4812161 (joint AE training) are running shared8CPU/16GB/24h, using the
same split and no response supervision; frozen code-manifest SHA256
`7d36c71de9087d6e14e06c4316e3a747c67f589f254fdd5013d6f6659c53f092`.
An eight-graph 200-step gradient check passed (peak RSS about4.3GiB);
both arms completed 200 passes/1,000 updates, but equal-source coordinate
validation selected the unchanged initial checkpoint (epoch−1, MSE
.000300459147) in both. Identical selected model SHA256
`18da718abcfb7b5defb919dcd82a2bb471d48b0336ce9c17a2bce20d30858dfe`.
At h200, both arms have AE node/stiffness p R² .752773/.444080 and
autonomous .759348/−.155080, every source/mode 40/40 valid. Autonomous
axial/transverse span MAE node .001104/.000641 and stiffness .000835/.001108
(40/40). No selected improvement under this 200-pass intervention; these are
the historical initial weights, not evidence that the trained final epochs
had identical response. Its distinct objective and checkpoint recipe are in
the frozen protocol, not interchangeable with the h1-k8/4D jobs above.

Terminal-checkpoint follow-up `mixed200_reduced_full_rollout_terminal`
completed as frozen-AE job4812880 and joint-AE job4812881, shared `mendels_q`
8CPU/16GB/24h. Frozen code-manifest SHA256
`d5292c09e9c1390136675db29870dc9438545d59617efea3f16aaa152b5acdc0`;
protocol and ledger are in its result directory. This reruns the same seed123
full200 physical-position-loss recipe (200passes/1,000updates), frozen
baseline AE+historical h1-k8 physical-selected prop start, and exact true
frames0/1; only the saving/evaluation of predeclared terminal pass200 is new.
The earlier validation-selected initial checkpoint remains diagnostic, not
the terminal result. Initial tensors are bit-exact to the historical run;
initial validation MSE differs by 2.06e−12 floating-point rounding. Postfit
development80..119 physical p/spans at h50/100/150/200, with separate joint
AE reconstruction, are evaluated independently. Joint-AE job4812881
completed 200passes/1,000updates; terminal checkpoint SHA256
`a7b9ef01362742d338643876ed1f088a2b5c549ceb01fdffcb690cdbdc832561`.
Historical initial AE/prop selected tensors remain bit-exact; its new
validation-selected diagnostic is still epoch−1. At terminal h100/150/200,
autonomous p R² node/stiffness is −.364015/−.106674 (40/40,38/40),
.305919/−.284804 (40/40,39/40), and .681967/.025203 (40/40 each).
At h50 autonomous p R² is undefined (valid node0/40, stiffness1/40),
not a finite negative score.
Terminal observed-path AE reconstruction p R² at h200 is separately
−5.973146/.005245 (40/40 each). H200 axial/transverse span MAE is
node .000450/.000652 and stiffness .000704/.001079 for rollout, versus
node .001205/.001416 and stiffness .001613/.001247 for AE reconstruction
(40/40 each). All source/horizon summaries independently match per-network
rows to≤1e−12. The joint objective trained future decoded positions only,
without a reconstruction-retention loss; this observed-path AE degradation
must not be generalized to all joint objectives. Frozen-AE job4812880
completed 200passes/1,000updates; terminal checkpoint SHA256
`dc7f5a2c4dbf06ce114e20980582251ae652d0d19ad2a68febf480027e5c3e21`,
with historical selected epoch−1 still bit-exact. Its terminal autonomous
p R² node/stiffness at h100/150/200 is −.049787/.070514
(40/40,31/40), .454090/−.165782 (40/40,39/40), and
.720229/.083594 (40/40 each). At h50 both source R² values use only2/40
valid predictions and are not reliable full-cohort summaries. Frozen AE
reconstruction remains separately .752773/.444080 at h200 (40/40 each).
Frozen-arm h200 autonomous axial/transverse span MAE: node
.000734/.000573, stiffness .000923/.001087 (40/40 each). All frozen-arm
source/horizon summaries independently match per-network rows to≤1e−12.
Neither terminal full200 arm exceeds the previously observed 8-step
terminal-propagator h200 response in this development-set, single-seed
comparison; training recipes differ. No p/strain input, loss or selection;
final>=120 untouched. One seed, no SD.

Validation-only full200 loss decomposition receipt
`notebooks/results/mixed200_reduced_full_rollout/loss_audit/receipt.json`
reproduces equal-source physical validation MSE .00030045914 with the frozen
checkpoint. At frame200, stiffness baseline residual normalized-displacement
energy .73920 versus target energy .87434, with .43330 in one-hop smooth,
.09469 local and .21122 cross terms; these components sum to the residual
energy and are not a thermal-noise fraction. The error is coherent enough to
motivate spatial diagnostics, but this calculation neither identifies its
cause nor changes the declared training objective.

Frozen-reference context diagnostic
`notebooks/results/mixed200_reduced_prop_focus/predictability_audit/context_geometry.json`:
mean(h0) is an affine function of two mean reference-position and four mean
incident-edge channels, so its centered rank is at most6 despite its 16D
width; observed train/validation rank6, first two PCs explain99.1%/98.9%.
The decoder still receives full per-node h0. Spatial information loss through
mean pooling is certain; its causal role in stiffness rollout error is not.
An out-of-distribution four-node toy ambiguity audit
`notebooks/results/mixed200_reduced_prop_focus/predictability_audit/stiffness_information_loss/receipt.json`
uses the actual frozen AE checkpoint SHA256
`59f5ce7243de9dfc6c5532d1a6df420694e4416a4ae7f69549f876ed621acd17`
and matching autoencoder source SHA256
`6cb9f8adf53fb9f431ea1850d054a383bc19b579cc31d7187e6f966abe325601`.
Two identical geometries/topologies
swap horizontal/vertical spring K while keeping every node's incident K sum
1.625; frozen h0, frame0 z, and decoded frame0 displacement agree exactly
in double precision, yet an unstressed central-force Hessian gives physical
p=2/3 versus .2 under the specified affine-x/free-y mechanics. This proves
a possible static-representation ambiguity for that toy, not collisions in
the real networks or the sole cause of measured stiffness rollout error;
observed frame1 dynamics could carry indirect stiffness information. No
training or response-based selection occurred.

One predeclared residual-attention context arm `mixed200_reduced_context_pool`
was launched as job4812186 on shared `mendels_q` 8CPU/16GB/24h. It reuses the
same frozen 2D AE, baseline h1-k8 propagator, exact full200 loss/split and
initial-plus-every5 equal-source coordinate checkpoint rule. The only change
is c=standardized mean(h0)+zero-initialized bias-free W×existing eight-token
StaticAttentionContextProjection(h0), with the original deltaMLP unchanged;
AE frozen, no p/strain/T/source input or selection. Real eight-graph preflight
had exact-zero initial context/next-latent deviation, W gradient L1 .0560
after first backward and attention gradient .000829 after second optimizer
step, peak3,878,432KiB. Preflight receipt at
`notebooks/results/mixed200_reduced_context_pool/preflight.json`; frozen code
manifest SHA256 `5859b6ff902afc312d0118aa4420c0edab3714740130d415388ba8e3fe333e5b`.
Postfit AE and autonomous physical h50/100/150/200 development outcomes
completed. Despite 200passes/1,000updates, coordinate validation selected
the zero-edit initial checkpoint (epoch−1, MSE .000300459147), checkpoint
SHA256 `d38ba65c1c1c02285c649b0f326071b183a0baf8029baaa7615dbd952e7224f2`.
At h200, AE p R² node/stiffness .752773/.444080 and autonomous
.759348/−.155080, all40/40 valid per source/mode; selected score CSVs are
byte-identical to the frozen full200 baseline (latent summary SHA256
`9eda54792712fbd778e78b801b972c54974a2725e0cab2513b749e0a38cc470e`).
Autonomous axial/transverse fitted-span MAE node .001104/.000641 and
stiffness .000835/.001108 (40/40). This attention intervention did not
improve the selected model under the declared coordinate rule; it does not
prove spatial context irrelevant. Final>=120 untouched; one seed, no SD.

Separate one-arm `mixed200_reduced_spatial_loss` job4812190 is running on
shared `mendels_q` 8CPU/16GB/24h. It holds the same frozen baseline2D AE,
propagator, exact20/source split, full200 unroll and unchanged equal-source
raw physical-coordinate validation/checkpoint rule; only the training loss
adds one-hop-smoothed residual MSE to raw normalized-displacement MSE, with
S=.5×(identity+unique-neighbor mean), isolated nodes mapped to themselves.
No response observable enters training/selection. A real eight-graph backward
had propagator gradient L1 3.78535, no AE gradient and peak4,176,712KiB;
frozen code-manifest SHA256
`fc5428de69ff5e3bbf76d384b71c9076140c7ca4284911fa5b336dc49654ffae`.
Protocol/job ledger are in `notebooks/results/mixed200_reduced_spatial_loss/`;
completed 200passes/1,000updates, but unchanged coordinate validation selected
the initial epoch−1 checkpoint (MSE .000300459147). Selected SHA256
`18da718abcfb7b5defb919dcd82a2bb471d48b0336ce9c17a2bce20d30858dfe`
and h200 scores are byte-identical to baseline: AE node/stiffness p R²
.752773/.444080, autonomous .759348/−.155080, all40/40 valid per
source/mode. Autonomous axial/transverse fitted-span MAE node
.001104/.000641, stiffness .000835/.001108 (40/40); all source/horizon rows
are saved. The added smoothed-error loss did not improve the selected model
under this coordinate rule; final-epoch weights were not selected and are
not a post-fit physical-response result. Final>=120 untouched.

`mixed200_reduced_prop_more_data` tests coverage alone: baseline AE4800140
frozen, all60 original IDs0..59/source used for propagator training, including
the prior noncontiguous20/source and40/source that had been used only in an
expanded-AE diagnostic; those extra IDs are now training examples, not
heldout for this arm. Reuse original20/source latent encodings, encode the
missing40/source, fit latent/context/delta statistics on all120 training
graphs only. Same seed123 canonical h1-k8 model/starts1..491, 20passes ×
1,842 batches/pass =36,840 updates (equal to original20/source 60passes),
batch32/Adam1e−4/wd1e−5/clip1. Validate every614 updates (60 checks) by the
unchanged equal-source autonomous physical position MSE50/100/200 on
validation60..79, earliest relative1e−6 minimum; no p/strain/T/source input
or selection. Original development80..119 p/spans at h100/150/200 remains
post-fit only; baseline AE reconstruction scores are reused by hashed reference,
not refit. Final>=120 untouched. Preparation job4812205 and dependent
training job4812206 completed. Shared `mendels_q` 8CPU/16GB/36h;
frozen code-manifest SHA256
`c606b6d4cad623828da6cc0754711e752917f349a0e7a6e81719b506868a95a5`.
Prep reused40 and encoded80 train records (cache SHA256
`3fe5a8ee0fb4380e0da311fe342de6150884e553e5bb640e861edb2e5615cc8a`,
peak3,854,004KiB); propagator completed36,840 updates/60 validation checks,
selected first check step614/epoch0, MSE .000300056910, checkpoint SHA256
`497e660655aff851df45e44c1d713a92a70156072eca57a1a11189b337ab5a89`.
At h200, unchanged AE reconstruction p R² node/stiffness .752773/.444080,
new autonomous .761012/−.137474, all40/40 valid per source/mode. New rollout
axial/transverse span MAE node .001238/.000777 and stiffness .000921/.001102
(40/40). Versus original20/source h1-k8 rollout .759348/−.155080,
equal-update expanded coverage gives only a small stiffness improvement, not
positive physical-response R²; one seed, no SD. Full h100/150 source-wise
counts/spans and physical paths are in the arm artifacts.
Cached validation-only ridge probe
`notebooks/results/mixed200_reduced_prop_more_data/predictability_audit/receipt.json`
shows lag100 latent-increment MSE 20→60/source node .294831→.277633,
stiffness .289613→.285784, with train-mean-relative R² node .2876→.3297,
stiffness .0627→.0784. Initial-state-to-frame200 relative R² changes
node −.1170→.2097 and stiffness −.1268→−.0969. These are latent-only
predictability diagnostics with cohort-specific train-mean baselines, not
physical p scores or response-based selection.
Frozen static-feature ridge diagnostic
`notebooks/results/mixed200_reduced_prop_more_data/static_feature_audit/receipt.json`
compares mean 96D AE pre-pool node features with current mean(h0)16 for
predicting z200−z1 from frozen initial features, λ=.1, all60/source train
and validation60..79. Stiffness latent MSE .61886→.56151 and
train-mean-relative R² −.1629→−.0552; node .36050→.30998 and
.2316→.3393 (20/20/source). Richer frozen static features help this
diagnostic but stiffness remains below the train-mean target baseline; no
physical p, model training, or checkpoint selection was involved.

Matched frozen-graph-context comparison `mixed200_reduced_frozen_graph_context`
was accepted as queued shared `mendels_q` jobs4812959 (mean(h0)16 padded
with80 exact zeros to96) and4812960 (frozen AE frame0 mean prepool96),
each8CPU/16GB/36h. Frozen code-manifest SHA256
`b1c1b7dfd9f020e7617444333ed18efb519646da8d8f2dd10b5da1a85b7e601c`;
protocol/ledger are in its result directory. Both arms have identical
96-input deltaMLP64 shape, initialization and training order, frozen AE,
original20/source cache/split, seed123, k8 starts1..491,
60passes/36,840updates. Context normalizers use training IDs only;
prepool features are frozen frame0 reference features, not future observations.
Terminal pass59 is predeclared; physical-coordinate validation is diagnostic.
Postfit development80..119 physical p/spans/counts at h100/150/200 and
separate reused AE reconstruction were planned. Control job4812959 failed
before training at line189's exact `torch.equal` assertion comparing the
first16 entries of its 96D `context_mean` with the original16D mean;
the difference was only 2.98e−8 from float32 reduction (std delta0).
Approved control-only code_v2 (manifest SHA256
`ac5840efbb003ca0c77bd2dc518df448bfe9a8a292afd1a6c6342f628a3b9c9c`)
reused the original train-only16D mean/std plus80 zero means/unit std;
recovery job4812977 completed without modifying the feature arm. The
unchanged feature job4812960 completed fitting and evaluation at terminal
pass59
(checkpoint SHA256
`dddcf17818cb035e396194546aeb65df7197a875acfea6235bc0032bb280e40b`),
with exact frame0 latent-cache parity (max abs0). Independently recomputed
feature-arm autonomous p R² node/stiffness: h100 −.073942/.007534
(40/40,38/40), h150 .433917/−.219176 (40/40,39/40), h200
.654535/.102849 (40/40 each); h200 axial/transverse span MAE node
.000752/.000660 and stiffness .001007/.000952 (40/40 each). Separate frozen
AE reconstruction remains .752773/.444080 at h200 (40/40 each). These are
feature-arm outcomes. Repaired control and feature have exactly matching
initial-state and training-order hashes and 36,840 updates. Independently
recomputed control p R² node/stiffness: h100 .162784/.050698
(40/40,36/40), h150 .653227/.003285 (40/40,39/40), h200
.823299/.162186 (40/40 each). Control h200 axial/transverse span MAE
node .000586/.000496 and stiffness .001120/.000862 (40/40 each).
Control checkpoint SHA256
`e2f772e357aeeff6af52c61668eb50138344f56bf9f13da0b37c542c735cc300`;
all paired source/horizon summaries independently agree with per-network
rows to≤1e−12. The richer frozen frame0 mean-prepool context did not
improve h200 p R² relative to this matched padded-mean control in the
single-seed pilot; no broader context-family conclusion. No p/strain
training or selection, final>=120 untouched; one seed, no SD.

`mixed200_reduced_prop_selection` job4812233 is running on shared
`mendels_q` 8CPU/16GB/36h. It reruns the exact frozen-AE baseline h1-k8
training, seed123, noncontiguous20/source IDs, 60passes/36,840 updates,
same cached latents and 614-step validation cadence. The sole diagnostic
change is independent checkpoint tracking: earliest relative1e−6 best
(A) original equal-source autonomous physical-position MSE50/100/200 and
(B) held-out eight-step prediction-only standardized latent MSE over every
validation60..79/source start1..491; terminal pass59 is saved separately
as a predeclared diagnostic. No initial checkpoint, p/strain input, loss or
selection. The physical-selected tensors are asserted bit-exact against
historical job4802150 before development evaluation. Each distinct checkpoint
will receive the unchanged physical p/spans at h100/150/200 on development
80..119, with AE reconstruction reused separately; identical weights reuse
one evaluation. This is a selector audit, not permission to choose the
development-p-best checkpoint as a training recipe. Final>=120 untouched.
Frozen code-manifest SHA256
`1ca421a94b668706c38a895e891b57905da037584bfe52efb318c4528a767e55`;
job completed 60passes/36,840updates and all60 declared validation checks.
The physical selector chose epoch0/step614, validation MSE .000300459148,
and its parameter tensors are bit-exact to historical job4802150; physical
source summary SHA256 `9eda54792712fbd778e78b801b972c54974a2725e0cab2513b749e0a38cc470e`
is also identical. Held-out k8 latent selector chose epoch3/step2456,
standardized validation MSE14.935135. Terminal epoch59/step36,840 is a
predeclared diagnostic, not a validation-selected checkpoint.
At h200 autonomous physical p R² node/stiffness, all40/40 valid per source:
physical-selected .759348/−.155080, latent-k8-selected .632072/.042265,
terminal .824200/.199857. Axial/transverse fitted-span MAE node/stiffness:
physical .001104/.000641 and .000835/.001108; latent-k8
.000522/.000703 and .000875/.000991; terminal .000667/.000587 and
.001218/.000885 (40/40 each). Frozen AE reconstruction remains separately
.752773/.444080 h200 (40/40). The latent criterion yields positive but weak
stiffness R² while degrading node; the terminal diagnostic is stronger on
both sources but was not selected by either validation rule (its final
physical MSE .000308029, latent MSE16.024213). These results expose a
checkpoint-objective mismatch in this single seed, not permission to select
the development-p-best epoch post hoc. Checkpoint SHA256s and h100/150
counts/spans are in run artifacts; final>=120 untouched, no seed SD.
Read-only paired h200 diagnostic
`notebooks/results/mixed200_reduced_prop_selection/diagnostic/terminal_vs_physical_h200.json`:
terminal reduces stiffness absolute p-error on27/40 networks, not just one;
ID108 contributes35.9% of net stiffness SSE gain but removing it leaves
physical/terminal R² −.313/.228 on the remaining39. Stiffness axial-span
MAE worsens .000835→.001218 while transverse improves .001108→.000885,
so the p gain is not uniform deformation gain. All40/40 primary values
remain unchanged; this post-fit diagnostic is not a selection rule.
Related read-only h200 association receipt
`notebooks/results/mixed200_reduced_prop_selection/diagnostic/h200_calibration_ordering.json`:
stiffness terminal Pearson(truth,prediction)=.4576, with in-sample affine-fit
R² ceiling .2094 versus actual uncalibrated .1999 (40/40); frozen AE
Pearson=.7417. Thus terminal stiffness error is not merely a global
bias/scale issue; the affine ceiling is descriptive on this same development
cohort, not an applied calibration or held-out score.

Explicitly response-informed validation-selector study
`mixed200_reduced_prop_response_selection` was accepted as PBS
job4812979 on shared `mendels_q` 8CPU/16GB/36h; frozen code-manifest
SHA256 `1d92e6fd8bbfcf29a413126fb14a990bb9e80c1d45ec0b88e6e8e9caedcb3dab`.
It reruns the exact frozen-AE seed123 h1-k8 training on original20/source
for 60passes/36,840updates, without p/strain in model inputs or loss.
At each pass an additional checkpoint rule maximizes equal-source h200
physical p R² on validation60..79/source only, requiring 20/20 valid GT
and predicted p in EACH source, absolute gain>1e−6 (earliest ties); ground
truth validity was independently confirmed 20/20 per source. The original
position-selected checkpoint and predeclared terminal pass59 remain
diagnostics. This deliberately relaxes response-blind checkpoint selection,
not response-blind training; development80..119 is postfit evaluation only,
final>=120 untouched. Response-selector ineligibility is recorded as a
failure rather than scoring a valid subset. Job4812979 completed 60passes/
36,840updates; physical-selected parameter tensors are bit-exact to the
historical baseline (epoch0). All60 response-validation checks were eligible
20/20 per source. The response-informed rule selected epoch19/step12,280,
validation equal-source h200 p R² .349286 (node .622865, stiffness .075707),
checkpoint SHA256
`1d242cd08ee57d8ed9eb9c4d8a0ad1c8e25585be1f37b9d669bc0bc755d2d8ac`.
Independent per-network validation and development recomputation confirms
the score and postfit source summaries to≤1e−12. Development autonomous
p R² node/stiffness for the response-selected checkpoint: h100
.114028/.089476 (40/40,38/40), h150 .630548/.011913 (40/40,39/40),
h200 .784887/.142239 (40/40 each). H200 axial/transverse span MAE node
.000813/.000490, stiffness .001016/.000872 (40/40 each). Frozen AE
reconstruction remains separately .752773/.444080 at h200 (40/40).
Historical physical-selected h200 rollout is .759348/−.155080; predeclared
terminal h200 diagnostic .824200/.199857 (all40/40). Thus this explicit
validation-response selector improves over the physical selector but does
not exceed the predeclared terminal checkpoint on the original development
cohort. It is not response-blind checkpoint selection, and no development
p winner was selected; one seed, no SD.
Read-only split-robustness receipt
`notebooks/results/mixed200_reduced_prop_response_selection/h1_k8_response_selector/diagnostic/validation_development_robustness/receipt.json`
confirms all60 validation epochs have20/20 valid per source; the
stiffness-only best at epoch17 has validation R² .0825 versus .0757 at
equal-source epoch19, a small difference. Terminal stiffness R² changes
from validation −.6106 to development +.1999 while development truth
variance is2.61× and p-MSE1.30× validation (development/validation p-MAE
.2358/.2585), so the R² sign change is not by itself improved physical
accuracy. These are descriptive split differences, not a noise ceiling,
causal claim, or new checkpoint selection.

Fixed-update early-window propagator pilot `mixed200_reduced_prop_early_window`
completed as job4812994, shared `mendels_q` 8CPU/16GB/36h;
frozen code-manifest SHA256
`5a54d7ac32f434d3eea6b3c241a8e6a4e0263362bcd2afa7c27b206280e5a8ed`,
terminal checkpoint SHA256
`4f2a8783bd580477b8489b8afc230cb3bb20a048930a29341bff3f385d4ceca5`.
It keeps the original frozen 2D AE,20/source train IDs and full-frame
train-only latent statistics; only h1-k8 loss starts change to1..192
(last target frame200). It runs153 full passes+120 batches to match the
baseline36,840 optimizer updates; terminal only, no validation/p selection.
Independently recomputed development h100/150/200 autonomous physical p R²
node/stiffness: .062811/−.019691 (37/40,33/40),
.597199/−.344723 (40/40,38/40), .782149/.096801 (40/40 each).
H200 axial/transverse span MAE node .001150/.000537, stiffness
.001004/.000942 (40/40 each). Separate frozen AE remains
.752773/.444080 h200 (40/40). Against the predeclared seed123 full-start
terminal comparator .824200/.199857 h200 (40/40), concentrating the
propagator loss on starts with targets through200 did not improve either
source. This is not a first-200-frame data study because AE/statistics still
used frames through499; one seed, no SD, final>=120 untouched.

AE coverage warm-start follow-up `mixed200_reduced_ae_expansion` job4812993
completed on shared `mendels_q` 8CPU/16GB/36h;
frozen code-manifest SHA256
`443079c131a5a32794c01127f9250ce8032eb358fa8acc0fc381c258294508dc`.
The baseline 2D AE weights and train-only normalizers are retained, then
raw-position AE fitting uses all60 original IDs0..59/source and500frames
for10passes/18,750updates at3e−5. Predeclared terminal AE is primary;
the initial-eligible coordinate-best is diagnostic. With terminal AE only,
train a fresh seed123 canonical h1-k8 prop on the original noncontiguous
20/source IDs for60passes/36,840updates; terminal prop primary,
coordinate-best diagnostic. Development80..119 AE/rollout physical p/spans
h100/150/200 postfit; final>=120 untouched. Load/target RSS3.67GiB and
first real batch/optimizer-step RSS4.41GiB passed the14GiB resource gate.
Both AE identity coverage and AE update budget change, so this cannot
isolate a count effect. Terminal AE checkpoint SHA256
`20b4d8103fe4b843e4d6100280bb41e457483e7dc34d143bd50e4e64174280b1`;
propagator terminal SHA256
`8bc6180d414436c5e5b9f93e5877fd9663c9b3433505f74e742984f9631b967a`.
Independent saved-row audit
`notebooks/results/mixed200_reduced_ae_expansion/expanded60_terminal/diagnostic/receipt.json`
reproduced all h100/150/200 source AE/rollout p/count/span summaries
(max R² difference2.22e−16, counts exact). At h200, AE reconstruction
p R² node/stiffness .842910/.548581 and autonomous rollout
.745376/.306052, all40/40 valid. H200 axial/transverse span MAE is
AE node .000459/.000367 and stiffness .000638/.000494; rollout node
.000866/.000509 and stiffness .001206/.000710 (40/40 each).
Relative to original20/source AE, stiffness AE squared p-error improves on
28/40 networks and median absolute error .14019→.07581; rollout stiffness
R² improves .199857→.306052 but only22/40 individual squared errors
improve and median absolute error worsens .11932→.14519. Node rollout
aggregate R² falls .824200→.745376 despite23/40 individual improvements.
Thus the AE reconstruction gain is real on this development cohort but
autonomous response gain is mixed, not a reliability result or isolated
network-count effect. No p/strain training or selection, final>=120 untouched;
one seed/no SD. RNG caveat for cross-AE comparisons: the original baseline
loaded AE after seeding, whereas the expanded-AE propagator explicitly
reseeded before construction, so their propagator initial weights differ;
within-AE coverage comparisons below match each row's own initializer.

Frozen stiffness latent-path diagnosis `mixed200_stiffness_latent_paths`,
job4813824 (PBS exit0, wall3:10, shared `mendels_q` 8CPU/8GB/1h), reused job4812993's
AE60/prop20 checkpoints and original train-only statistics. On stiffness
development IDs80..119, it encoded GT frames0..200 only for an oracle
diagnostic, rolled out autonomously from true frames0/1, and compared
7,960 one-step teacher-forced updates with persistence. Saved GT/AE/rollout
physical paths reproduced the frozen reference exactly (maximum difference0).
At h200, AE reconstruction p R² .548581 and autonomous rollout .306052,
both40/40 valid; h100 AE/rollout .517031 (36/40)/−.110855 (37/40),
h150 .769442 (39/40)/−.272414 (39/40). Teacher one-step raw-latent MSE
is .032109 versus persistence .031578 over7,960 pairs; it is lower on
only15/40 networks. Cumulative teacher-increment bias aligns with the
autonomous endpoint error on37/40 networks (positive vector cosine), and
its orthogonal-to-GT-displacement component exceeds the along-GT component
on29/40; median autonomous projected displacement is1.020× GT. Thus
the path-direction mismatch is not explained by a simple global speed
error. ID117 illustrates the discrepancy: encoded GT z1 stays nearly flat
while rollout z1 declines; h200 p is GT .30, AE .26, autonomous .09.
This is one model seed, no SD; thermal wiggle mismatch alone is not a
failure criterion, and these diagnostics do not prove missing history or
2D insufficiency. Full arrays, counts, input/code hashes and postfit
calculations are in the named result directory; final>=120 untouched.

Two-arm terminal propagator-coverage completion
`mixed200_reduced_coverage_terminal` completed as baseline-AE/prop60
job4813768 and expanded-AE/prop60 job4813769, shared `mendels_q`
8CPU/8GB/1h; frozen code-manifest SHA256
`99f6fc0fb0f757a3e03ebb9f10a87f435343e68fd5c0095de5f65f9f1a9d6efa`.
Each freezes its existing AE, trains canonical h1-k8 prop on all60 original
IDs0..59/source and500frames for20passes/36,840updates, and saves
predeclared terminal weights; validation physical-position checks are
diagnostic only. The two new arms match training order and each row's own
prior prop20 initializer, but baseline-AE versus expanded-AE initial
propagator weights differ due to historical RNG sequencing. Thus each
within-AE prop20→prop60 coverage contrast is interpretable; cross-AE
differences also involve AE coverage/update budget and propagator init.
Development80..119 physical p/spans h100/150/200 are postfit only;
final>=120 untouched, no response training/selection, one seed/no SD.
Both jobs exited0. Terminal prop checkpoint SHA256 baseline
`9676ffd23412abb772724c156eaa9ef9b0029abff07c212dcfe8618fee95a543`,
expanded `06eb4aeeb45cfee796e4062832db67936a6dab9dffe044af8dcfc811e022200f`.
Independent audit `notebooks/results/mixed200_reduced_coverage_terminal/diagnostic/receipt.json`
verified hashes, exact GT parity, and all source/horizon metrics/counts
to≤5.55e−16. At h200 within fixed AE rows, prop20→prop60 autonomous
p R² node/stiffness is baseline AE .824200/.199857→.760897/.006485
and expanded AE .745376/.306052→.813358/.018430, all40/40.
Separate AE reconstruction stays baseline .752773/.444080 and expanded
.842910/.548581 (40/40). H200 prop60 axial/transverse span MAE is
baseline node .000719/.000467, stiffness .001178/.000938; expanded
node .000748/.000384, stiffness .001361/.000951 (40/40).
Matched-update extra propagator coverage did not improve stiffness R²
in either AE row. Individual errors are mixed: expanded stiffness has
17/40 lower squared errors while median absolute error improves
.14519→.12219 despite aggregate R² falling; declining final training
loss is not physical-response quality or convergence evidence. No seed SD
or final-test use.

### Reduced-T richer propagator response-selection matrix — submitted 2026-10-22

`mixed200_reduced_rich_prop` tests canonical mean-context deltaMLP64,
rolling-three-frame GRU64 with mean16 context, and the same GRU with
four-head cross-attention to full frozen AE reference-node tokens, each at
propagator seeds123/456. The 2D expanded60 AE job4812993 is frozen;
train original IDs0..59/source over500frames, validation60..79/source,
postfit development80..119/source once per frozen selected checkpoint,
final>=120 untouched. All arms observe true frames0/1/2 and forecast3..200;
the canonical arm uses current z2 only, so this is not its historical
two-observation recipe. Shared train-only statistics; starts2..483, uniform
k16 prediction-only standardized latent loss, batch64, Adam1e−4/wd1e−5,
clip1. Validate fixed32 starts/network one-step/k16 latent loss each epoch;
at epoch0 and every two completed epochs score autonomous physical fixed-q.1
time-OLS p at h100/150/200. Checkpoint selection and early stopping use
the highest equal-source mean h200 validation p R² only when all20/20 per
source are valid; improvement>1e−4, earliest ties, patience20epochs after
first eligible, max200 safety ceiling. This is response-informed validation
selection, with no p/strain model input or training loss. Preparation
job4813831 was accepted Running; canonical jobs4813832/4813833,
mean-GRU jobs4813834/4813835, attention-GRU jobs4813836/4813837 were
accepted Held afterok preparation. All use shared `mendels_q` 8CPU/16GB,
prep2h/fits36h. Frozen code-manifest SHA256
`b609f3b5f2333e51735616327def1b829b42c2f25702c6b068345ad95848de0f`;
exact cache/checkpoint hashes and job mapping are in the ledger. Results
pending; no development-based selection or final-test evaluation.

Partial audited result (four completed jobs; attention pair still running):
response-selected epochs are canonical seeds123/456 6/6 and mean-GRU
seeds123/456 4/2. At development h200, canonical autonomous p R²
node .787574/.790978 (mean .789276, sample SD .002407) and stiffness
.160102/.202538 (mean .181320, SD .030006), all40/40 per source and
seed. Mean-GRU gives node .803892/.777386 (mean .790639, SD .018743)
and stiffness .223559/.240396 (mean .231978, SD .011906), all40/40.
The fixed AE reconstruction h200 is node .842910 and stiffness .548581,
40/40. h100/150 values and valid counts remain in each run's source
summary. Checkpoint/history/summary hashes match, the earliest eligible
improvement>1e−4 reproduces each selected epoch, and independently
recomputed h100/150/200 p R² differs by at most 3.3e−16. Across saved
validation checks, one-step loss is not a reliable monotone proxy for
physical response: Pearson loss-versus-h200 R² ranges from +.783 for
canonical seed123 node to −.877 for mean-GRU seed123 node; the per-source
Pearson/Spearman and counts are in `validation_loss_vs_rollout_r2.csv`.
This is a two-arm partial result only, with three observed true frames for
all arms (unlike historical two-frame runs). No final-test evaluation.

### Reduced-T richer propagator 60/40/100 split — submitted 2026-10-22

`mixed200_reduced_rich_prop_60_40_100` is a fresh rerun of the same three
predeclared propagator arms at seeds123/456 with the frozen 2D AE60.
Training is IDs0..59/source, 500frames; validation is IDs60..99/source,
40/source; test is IDs100..199/source, 100/source. The old 20/source
validation checkpoints are not reused. Autonomous physical h200 p R²
selects/early-stops from validation only, requiring 40/40 valid GT and
prediction per source; the training k16 loss, optimizer, three observed
frames, and horizons remain as above. The fixed retained two-frame
AE60/prop20 seed123 checkpoint is a historical test reference, not a
selection candidate. One test job is gated on all six fresh fits freezing
and hashing selected checkpoints; it reports AE reconstruction and rollout
at h100/150/200, source-wise for pooled100, former-development20, and
fresh80, with two-seed mean/sample SD for new propagators. The pooled
100/source test is **not fully blind**: IDs100..119 were previously inspected
development networks, while IDs120..199 are genuinely fresh. No test
response has yet been evaluated, and no test-based reselection is allowed.
Prep job4813885 accepted Queued (queue CPU limit); canonical fits
4813886/4813887, mean-GRU fits4813889/4813890, attention-GRU fits
4813891/4813892, and gated final evaluation4813893 accepted Held on
dependencies. Frozen code-manifest SHA256
`aabd71a8cfaadabbabb24d755456da2b2c31e28dabeb282815d8f1fd7476926e`;
exact dependencies and input hashes are in `job_ledger.json`. Targeted
architecture/inversion checks passed; saved validation GT h200 is 40/40
per source. Results pending; old jobs/snapshots remain untouched.
Operational resource revision: prep4813885 never ran and was held then
deleted after replacement prep4813928 was accepted with 6CPU/16GB,
six compute threads, and the exact frozen `code_v1/prepare.py`. The six
fit IDs and gated final-job ID remain unchanged; each fit now depends on
4813928, while final4813893 still depends on all six fits. The resource
wrapper SHA256 is
`e2806646ec2c766833ee2777a28f64fe2333b76493c56ce087c91d25947da66b`;
scientific code and selection protocol are unchanged. New prep was queued
at verification; no response result has been produced.
Queue migration: at the user's request all eight pending study jobs were
moved by `qmove` from `mendels_q` to `mendels_comb_q`, retaining job IDs,
CPU/memory/walltime, shared placement, code hashes, and dependency graph.
Prep4813928 entered Running after the move; six fits remained Held on prep,
and final4813893 remained Held on all six fits. No duplicate submissions
or test evaluation. Exact states/resources are in `queue_migration_receipt.json`.
Partial validation audit (five of six fits frozen; not test results):
prep4813928 completed in 965.6s, peak RSS 6.20GiB, with exact reused
training/statistics hashes, unchanged old-ID positions, max old-ID seed
latent difference 1.91e−6, and validation h200 GT 40/40 per source.
Selected h200 validation p R² node/stiffness by arm and seed is canonical
123 .666393/.168362 (epoch6), 456 .683423/.213747 (epoch6);
mean-GRU 123 .683530/.232434 (epoch4), 456 .691818/.185249 (epoch2);
attention-GRU 123 .693137/.383609 (epoch6), all40/40 per source.
Attention-GRU 456 was still fitting; its saved epoch22 best-so-far was
.689877/.367716, 40/40, **provisional**. Five selected-checkpoint,
validation-history, per-checkpoint, and summary hashes match; replaying
earliest eligible >1e−4 selection reproduces all five epochs. Final test
remains gated and unopened. See `partial_validation_audit.json` for hashes.
Staged test exception (user-requested immediate 100/source test): inference
job4815144 started on `mendels_comb_q` for the five already frozen
validation-selected models plus the fixed historical AE60/prop20 reference;
attention-GRU seed456 is excluded while its original fit continues. The
five checkpoint hashes and code snapshot are frozen in `staged_test/job_ledger.json`
(manifest SHA256 `8c29a9c819619e7f1c1de248628ac391cb078553945d5c997cf255bb0cd1474b`).
This staged job opens test100..199 only after recording those five hashes;
its results cannot feed the unchanged sixth fit or selection. The original
all-six final job4813893 and dependencies remain untouched. Its own later
"all six before test" gate is local to that job, not a claim about first
study-wide test access. The 100/source test includes 20 formerly inspected
development IDs and 80 fresh IDs. Job4815144 completed exit0 in 23:55;
the staged test boundary was consumed after the five frozen hashes were
recorded. Saved-output hashes and independent per-network h100/150/200
p R², MAE, and span-MAE recomputations match (maximum R² difference
3.4e−16); see `staged_test/audit_receipt.json`.

At h200 pooled100/source, frozen AE reconstruction p R² is node .846947
and stiffness .610683 (100/100 each). Autonomous canonical seeds123/456
give node .745930/.760948 (mean .753439, sample SD .010619) and stiffness
.320763/.310256 (mean .315510, SD .007430); mean-GRU gives node
.751891/.744929 (mean .748410, SD .004923) and stiffness
.334534/.340610 (mean .337572, SD .004296), all 100/100 per seed/source.
Attention-GRU seed123 alone gives node .725960 and stiffness .275248
(100/100); seed456 is not part of this staged test. The fixed older
two-observation prop20 reference gives node .555673 (100/100) and
stiffness −.049984 (99/100); it differs in training coverage and observed
frames and is not a matched arm. On genuinely fresh80 stiffness, AE is
.681313 (80/80), canonical mean .381253±.024127, mean-GRU
.391298±.007477 (both seeds 80/80), attention123 .350271 (80/80), and
historical prop20 −.400818 (79/80). Source/cohort/h100/150 metrics,
valid counts, MAE, spans, and temperature groups are in staged CSVs;
`source_horizon_seed_summary.csv` includes seed counts. Attention's
validation advantage did not transfer for its one staged seed; the
sixth fit and original all-six final job remain on their unchanged path.

All-six final test job4813893 completed on the frozen AE2D/propagator
60/40/100 split (train IDs0..59, validation60..99, test100..199 per
source), seeds123/456. The sixth attention seed456 selected epoch22 on
validation and its checkpoint/frozen-ledger hashes match; all 24 final
output hashes match `final_test_completed.json`, and that receipt plus
both aggregate CSV hashes match `aggregate_completed.json`. Physical
fixed-q.1 time-OLS p-ratio R² from reconstructed or autonomous predicted
positions at h200,
pooled100/source: AE reconstruction node .846947, stiffness .610683
(100/100 each; fixed one seed); canonical rollout node .753439±.010619,
stiffness .315510±.007430; mean-GRU .748410±.004923/.337572±.004296;
attention-GRU .688973±.052307/.238293±.052263 (two-seed mean/sample
SD, 200/200 seed-summed per source for every new arm). Fresh80/source:
AE .863479/.681313 (80/80); canonical .738392±.015867/.381253±.024127,
mean-GRU .732550±.000714/.391298±.007477, attention-GRU
.662295±.063348/.288153±.087848 (160/160 per source for each new
arm). Historical prop20 reference is .555673/−.049984 pooled
(node100/100, stiffness99/100) and .513803/−.400818 fresh
(node80/80, stiffness79/80), fixed one seed and not matched in context or
training. The 100/source pool includes 20 formerly inspected development
IDs; staged job4815144 accessed these test responses after five models
froze, while the sixth original fit and validation selection remained
immutable without test feedback. Job4813893's all-six-before-test gate
applied only within that job, so this is not a fully blind study-wide test.
H100/150 and cohort details are in the final CSVs.

Requested pooled100 stiffness h200 parity diagnostic for the three-frame
mean-GRU: all 100/100 networks are valid in each seed and retained in the
reported scores and plots. Network ID108 at 6K has ground-truth p-ratio
−2.291333 versus autonomous predictions −.301874/−.334733 for seeds
123/456; it contributes 38.76%/37.84% of their squared error. The top
three contribute 51.78%/50.38%, and top ten 74.51%/71.27%; absolute
error exceeds .2 for 34/40 networks. Excluding ID108 gives descriptive
R² .391664/.388119 only, not a replacement primary score or cohort
selection. No new training or checkpoint selection followed this audit.

Paired h200 parity on the same pooled100 IDs, colored by recorded
temperature, separates the fixed AE reconstruction from the prechosen
three-frame mean-GRU seed123 rollout (all 100/100 valid per source).
At strongly negative ground-truth p-ratio <−.5, stiffness has 9 networks:
AE MAE .474543 versus rollout seeds123/456 .793035/.768787; all nine
predictions remain negative in each model. Node has 23 such networks:
AE MAE .140428 versus rollout .194127/.196237. For stiffness ID108
(6K, truth −2.291333), AE predicts −.656471 and rollout predicts
−.301874/−.334733; IDs140 and184 show the same direction of additional
rollout attenuation. Thus AE reconstruction already understates the
largest negative responses, with further degradation after autonomous
propagation. These are frozen-checkpoint diagnostics, with no test-based
model or cohort selection; the all-network R² above remains primary.

Frozen latent-path diagnostic job4819141 (after job4819139 failed before
encoding because normalization was missing) plots raw AE truth encoding
and autonomous mean-GRU seed123 latents for hand-picked IDs100,108,140,
184,199/source, frames0..200 with observed frames0..2. The corrected
loader follows the frozen edge and position normalization order; its
2010-row CSV and plot hashes, model hashes, job identities, and frozen
h200 physical-score replay are in `latent_path_diagnostic/receipt.json`.
The selected examples diagnose trajectories, not cohort performance or
checkpoint selection.

ID108 raw-response audit uses its verified 6K trajectory and matched
1e−7K run from the same source chunk445 and thermal seed904406. At h200,
the declared fixed-q.1 boundary estimator reproduces truth −2.291333
with fitted axial/transverse spans −.002597/−.005951; the raw simulation
box independently gives −1.315166. At h150 the boundary estimate fails
the .001 axial-span threshold. The 6K boundary estimate falls to −.401092
at h499 and −.337814 at h1499 (box −.488833/−.360179), while matched
low-T boundary gives −.228184 at h200 and −.287912 at h1499. Thus a
strong short-window thermal transverse contraction is present in the
simulation box and amplified by the boundary/axial measurement; it does
not persist as a −2.29 response over the full trajectory. This is one
network diagnostic, not a change to the declared h200 target. Exact
windows, fit residuals, saved truth comparisons, input/output hashes,
series, and code are in `outlier108_diagnostic/`.

Post hoc accurate-response latent gallery uses the frozen mean-GRU
seed123 at h200 pooled100/source: valid absolute physical p-ratio error
≤.05 selects 31/100 node and 23/100 stiffness networks, with all six
recorded temperatures represented in each source. Extraction job4819174
completed for these 54 networks (10,854 frame rows), reusing two earlier
diagnostic paths; frozen h200 response replay differs by at most 2.08e−7.
The PDF and summary/page PNGs show raw AE versus autonomous latent paths
over frames0..200, with true frames0..2 observed and predictions3..200;
there is no latent alignment or smoothing. This held-out-response filter
selects illustrative examples after evaluation, not checkpoints or a new
whole-cohort score. Exact selection, source hashes, job and gallery output
hashes are in `accurate_p_latent_gallery/selection_receipt.json`,
`extraction_receipt.json`, and `gallery_receipt.json`.

### Frozen 2D AE checkpoint validation comparison — submitted 2026-10-24

`mixed200_ae_checkpoint_validation_v1` evaluates three existing raw-target
seed123 AE checkpoints, without fitting: the 60/source coordinate-best
epoch1 diagnostic and two 20/source coordinate-selected LR3e−5/ramp5
models. Their own saved normalizers, reference encodings and framewise
latents reconstruct every frame0..200 on exactly validation IDs60..99/
source; no true-prefix injection. Frozen physical q.1 time-OLS p R² is
scored at h100/150/200 with source-wise valid/total counts against the
hashed AE60 terminal reference (h200 node .918037, stiffness .759928,
40/40 each). Only those 80 per-network raw trajectories are loaded;
two baseline re-encoding sentinels and all-network GT parity gate scoring.
The 20/source models have different training coverage and were already
coordinate-selected on IDs60..79; this is response-informed validation
comparison, not fresh held-out testing or automatic checkpoint replacement.
One serial evaluation-only job4820411 was verified running on shared
`mendels_q` (6CPU/16GB/6h); no training or test job. Frozen code manifest
SHA256 `d2cdd7dd7279f43071d0d11fc49325224657b487e58731f03a66de41b38c7740`;
exact candidate, input, trajectory hashes and job identity are in
`code_v1/protocol.json` and `job_ledger.json`. Job4820411 finished PBS
exit0; h200 reconstructed-position p R² node/stiffness is AE60 terminal
.918037/.759928, AE60 coordinate-best .831473/.782608, LR3e−5 AE20
.618364/.640001, and ramp5 AE20 .665933/.536872 (each 40/40 valid
per source). Both baseline re-encoding sentinels and all80 networks'
GT horizon rows matched; all18 source-horizon R²/counts and output
hashes were replayed.
H100/150, per-network errors and validity are in each candidate's CSV;
receipt SHA256 `04e0b71a895226029e37ac335515ce4d6a2e2279bd2f56d8fffffdf5c119589d`.
This is validation response-informed assessment only; no checkpoint
was replaced or selected from it.

### Mixed200 2D AE source-gradient comparison — submitted 2026-10-24

`mixed200_ae_source_gradients_v1` asks whether resolving opposing
node/stiffness reconstruction gradients improves physical response over
their ordinary equal-source mean. Mean and PCGrad arms use identical
frozen AE2D seed123 terminal weights/normalizers and paired order seeds
123/456 (order replicates, **not** independent initializations), raw
position reconstruction loss only, all 500 frames of training IDs0..59/
source, and matched 16/source minibatch orders. AE reconstruction p R²
at h200 on validation IDs60..99/source selects checkpoints by equal-
source mean every two epochs, requiring 40/40 valid in each source;
strict >1e−4 improvement, earliest tie, patience20, max100. Selection
is response-informed validation; there is no new node-decline gate,
propagator, or test evaluation. Shared `mendels_q` 8CPU/16GB/96h jobs:
mean123/456 `4820439`/`4820441` after `4819497`/`4819498`, then
PCGrad123/456 `4820442`/`4820443` after their matched mean jobs; all
four were dependency-held at submission. Frozen manifest SHA256
`b6c237d7f81bb84b54c17b4c61b43bafea68b3373d43532bbd7edb52d7e069ad`;
check receipt SHA256 `77829b611f66f2e4338d16388487c3d869de29d85b58d362e3656a3a7cfd654d`.
Exact recipe, hashes, dependencies and reconciled pre-connection
submission failure are in `mixed200_ae_source_gradients_v1/{code_v1/protocol.json,job_ledger.json}`;
results pending.

### Mixed200 predictive 2D AE — submitted 2026-10-24

`mixed200_predictive_ae_v1` tests whether future decoded-position
gradients improve a forecastable 2D representation. Matched
reconstruction-gradient control versus predictive-joint arms share a
warm AE60 seed123, causal three-frame dynamic input, new first-order
attention-context latent propagator and position-only current/future
losses; only routing of future loss into AE parameters differs. Order/
propagator seeds123/456 are not independent AE initializations.
Training uses IDs0..59/source, frames0..499 and all29,400 ten-step
bases/source; validation IDs60..99/source selects by autonomous
physical h200 p R² equal-source, checks0/every2, strict >1e−4,
patience20, with 40/40 p-valid and complete finite 201-frame paths
required per source. AE reconstruction and rollout are reported
separately at h100/150/200; selection is response-informed validation,
with no p/strain loss or final-test use. Shared `mendels_q` 8CPU/16GB/
96h jobs: control123 `4820546` after `4820442`, joint123 `4820547`
after control; control456 `4820548` after `4820443`, joint456 `4820550`
after control. All four were verified dependency-held with exact
resources/variables; earlier jobs were untouched. Frozen code manifest
SHA256 `1ed4b9cb87aad2801f1dea071bc56f39fa7e71286c44913b216f5913e5cd3af5`;
focused warm-parity/causal-gradient/path-validity checks and exact
provenance are in `mixed200_predictive_ae_v1/{code_v1/preflight_checks.json,code_v1/protocol.json,job_ledger.json}`.
Results pending.

### Reduced-T 2D kinematic propagator matrix — submitted 2026-10-23

`mixed200_kinematic_prop_v1` tests next-latent kinematics and a longer
free-rollout loss against the frozen three-frame mean-GRU delta-k16
validation benchmark. Fixed AE2D60; train IDs0..59/source, 500 frames;
validation IDs60..99/source; seeds123/456; three observed frames.
Absolute-next, acceleration, and direction-speed train k16 from starts
2..483; delta-long64 trains k64 from starts2..435. All use GRU64,
mean16 context, free-rollout latent MSE, Adam1e−4, and no response,
strain, or temperature inputs/loss. Response-informed checkpoint
selection and early stopping use only autonomous physical fixed-q.1
time-OLS h200 validation p-ratio R² (equal-source mean; all40/40 per
source; >1e−4 improvement; earliest ties; epoch0/every2; patience20;
max200). Test IDs100..199/source remain excluded, with no test job.
Initial jobs absolute123/456 4819200/4819201, acceleration
4819202/4819204, direction-speed 4819205/4819206, and delta-long64
4819207/4819208 failed before optimizer/validation on NumPy-int64 recipe
JSON (zero updates, no response access); frozen `code_v1` and logs are
retained. A native-int serialization repair in frozen `code_v2` (manifest
SHA256 `8bab857264ae84e0aa8435c108f28794224a7af56cb3eb24440740c84d994acd`)
resubmitted shared `mendels_q` 6CPU/16GB/36h jobs: absolute
4819214/4819215, acceleration 4819216/4819217, direction-speed
4819218/4819219, delta-long64 4819220/4819221. Exact recipes, hashes,
failures, and jobs are in `code_v2/protocol.json`, `failed_v1.json`, and
`job_ledger_v2.json`. Completed validation-only selected outcomes (h200,
physical p-ratio R², 40/40 each source): direction-speed seed123
epoch4/job4819218 node .688976, stiffness .195281; seed456
epoch6/job4819219 node .661660, stiffness .190494; acceleration
seed456 epoch14/job4819217 node .686026, stiffness −.060342;
acceleration seed123 epoch18/job4819216 node .700395, stiffness
.093374; long64 seed123 epoch4/job4819220 node .649260, stiffness
.175866; long64 seed456 epoch4/job4819221 node .657622, stiffness
.183028. All six completed arms have 40/40 valid per source. The frozen
delta-k16 mean-GRU seed123 comparator is .683530/.232434, but is only
the matched warm-start control: the strongest earlier autonomous
validation model, attention seed123, reached .693137/.383609 (40/40
each; attention seed456 .689877/.367716). The separately measured
frozen AE reconstruction is .918037/.759928 (40/40 each). Selected
checkpoint/validation-history hashes and earliest-eligible selection were
independently audited. Absolute-next seeds123/456 jobs4819214/4819215
ran the full200 epochs (180,800 updates each) but had no eligible
full40/40 h200 validation checkpoint; they are recorded as selection
failures, not assigned a selected score. Final checks were node30/40
for both seeds and stiffness39/40 and37/40 respectively. The frozen
`validation_collected.json` preserves all six selections, both failures,
source/horizon counts and hashes; no final test was used.

Training-only decoder-Jacobian diagnostic for that matrix sampled 50 fixed
states (IDs0/15/30/45/59 per source, frames2/20/100/200/498) from the
frozen prepared cache and AE2D60, with no response labels or new fit.
The median decoder metric eigenvalue condition was 6.70 node/7.87
stiffness in raw z, or 6.39/7.50 in the actual dz-standardized loss
coordinates; none of 50 states had a near-null direction. This moderate
anisotropy motivates a controlled loss comparison but does not establish
that latent MSE causes response error. Exact Jacobian recipe, source
hashes, per-state values and receipt are in
`mixed200_kinematic_prop_v1/decoder_metric_diagnostic/`.

`mixed200_decoder_metric_prop_v1` is the validation-only paired test of
latent-standardized MSE versus frozen-AE standardized decoder-coordinate
MSE. Both arms warm-start the exact frozen mean-GRU seed123 epoch4
checkpoint (SHA256 `ad9b76c7469ffc9e3fa66c033587dab8eeb01ed58bc6f66b1fd241ee20b39b1b`),
share train IDs0..59/source, validation60..99/source, 500 frames,
three-frame observed prefix, identical 64-step free rollout and offsets
1/4/8/16/32/64, Adam3e−5 and no p/strain training loss or input.
Physical h200 p-ratio validation R² selects checkpoints (equal source,
40/40 each, >1e−4 improvement, earliest ties, check0/every2,
patience20/max200); test IDs100..199 are excluded. Local epoch0 replay
matched old validation rows within 5.63e−7; first-batch loss/gradient
checks passed for both arms with frozen AE parameters. Frozen code
manifest SHA256 `36bb72dc8ca8d6018cfc9e6ff4274f8bb9fdb787968fdf58ce5ec17deea9d2a2`;
shared `mendels_q` 6CPU/16GB/36h jobs latent 4819246 and decoder
4819247. Exact protocol, input hashes, checks and jobs are in
`mixed200_decoder_metric_prop_v1/code_v1/` and `job_ledger.json`.
Both jobs completed and passed epoch0 parity and first-batch gradient
checks. Strict validation selection retained warm epoch0 in both arms
(checkpoint SHA256 `d9047593116fb416c969ce22a75cf06c8420480451ce8fa1ac28ab06cdefe02a`);
each stopped at epoch20 after 65,100 updates. Latent and decoder-coordinate
arms both scored h200 node/stiffness .683530/.232434, 40/40 per source:
neither loss improved the autonomous physical response over the matched
warm start. Selected per-network rows, hashes and earliest-improvement
replay match `aggregate_completed.json` and `validation_selected_summary.csv`;
AE reconstruction is reported separately. This single-seed older mean-GRU
comparison is not the stronger attention pair, an independent reliability
estimate, or a final-test result.

`mixed200_memory_prop_v1` asks whether persistent GRU state helps the
same warm-started 2D mean-GRU64 predictor over 200 autonomous steps.
Rolling-reset reruns the GRU on the last three latents at every step;
persistent-memory consumes observed frames0..2 once and then carries
its internal 64D state using predicted latents only. Both arms copy the
frozen mean seed123 epoch4 weights/statistics, use train IDs0..59/source
(120 networks, 500 frames), validation60..99/source (40 each), fixed
starts2/25/50/75/100/150/200/250/299, batch16, all-200-step
dz-standardized latent MSE, Adam3e−5, and no p/strain input or training
loss. Response-informed selection is autonomous h200 physical p R² on
validation only, equal-source, all40/40 valid, >1e−4 earliest ties,
check0/every2, patience20/max200; final-test100..199 excluded.
Frozen code manifest SHA256 `dd327cb0b2efbed0d5ceb93616f0c16395dbefec80c0b83020ffe39628ae374b`,
preflight receipt SHA256 `d012487d03ba6a75b649526020c49dbb34fced0c3c82ef73ac658a0fe149157b`;
jobs rolling 4819262 and persistent 4819263 on shared `mendels_q`
6CPU/16GB/36h. Preflight 20-step rolling replay differs ≤7.15e−7,
persistent first step ≤5.96e−8, rolling epoch0 physical p ≤4.93e−7;
full-200 losses/gradients were finite and final-to-initial hidden-state
gradient nonzero. Exact recipe and checks are in the study's `code_v1/`,
`checks_receipt.json`, and `job_ledger.json`. No improvement or held-out
result is claimed yet; carrying 64D memory is explicitly not a
2D-Markov autonomous state.
Both jobs' actual in-run epoch0 and first-batch receipts passed with
identical 47,682-parameter initial state SHA256
`d398f1bb9d9397b53dca7054465a766971492f63795d9739ae0024a11dcb5024`,
finite gradients and no AE parameter gradients. Rolling reset replayed
the old validation h200 node/stiffness .683530/.232434 (40/40 each,
per-network p difference <4e−7); persistent memory before any update
gave −.069636/−.687762 (40/40 each). The latter is a different
untrained recurrence, not a post-fit comparison.
The memory pair has since completed validation selection (jobs
4819262/4819263, seed123, 40/40 per source, no test): rolling reset
selected unchanged epoch0 node/stiffness .683530/.232434; persistent
memory selected epoch10 .570758/.254540. The persistent stiffness
increase does not offset its node loss in the declared equal-source
criterion (.412649 versus .457982), so this paired trial shows no
aggregate improvement. Selected checkpoints and source-wise results
are preserved in `mixed200_memory_prop_v1/validation_collected.json`.

Validation-only `mixed200_oracle_drift_diagnostic`, job4819282,
completed without training or test access (frozen code manifest SHA256
`266fc387df26ac0e80ba1707d27032c5fc4e91488a13bd3e564f00543ce42821`).
Question: can a 2D straight latent path reproduce h200 AE response if
its line is fitted separately to each validation network's *future*
GT latents through frame200? Same AE2D60, IDs60..99/source, exact
physical truth positions0..2, frozen decoder/physical q.1 OLS scorer.
At h200 p R² node/stiffness: matched AE-prefix control
.917177/.758853; future-oracle free intercept+slope fitted z2..200
.924312/.788520; future-oracle slope forced through observed z2 and
fitted z3..200 .234281/.204642; observed-only z2−z1 velocity
−122.294 (35/40)/−59.952 (35/40). First three modes are 40/40 per
source. Original full-AE reconstruction is separately .918037/.759928
(40/40); it is not the matched-prefix control. Median future latent
RMSE/temporal-SD for free/anchored lines is node .609/.647 and
stiffness .471/.616. The free oracle uses GT future through200 even
when scoring h100/150, where its R² is much lower; it is not an
autonomous predictor or an attainable prefix-only ceiling.
Post-hoc offset audit on the unchanged 80 validation latents finds
the free line extrapolated back to t2 differs from actual z2 by median
norm .477/.546 (node/stiffness), 12.9%/14.5% of total |z200−z0|;
perpendicular offset median .345/.410 raw z. At 6K (8 networks/source),
anchored versus free h200 mean absolute p error is node .614/.170,
stiffness .380/.159, while the offset/total-drift ratio is larger than
at .01K; different networks confound a causal temperature claim.
This identifies early latent offset/curvature as a concrete limitation
of a z2-anchored constant-drift hypothesis, not proof that the offset
is predictable from three observed frames or that history is missing.
All 960 physical and 320 latent rows, source/T summaries, hashes,
estimators and oracle labels are in the study directory's
`completed.json` and `offset_analysis_receipt.json`.

Read-only frozen attention seed123 latent-error audit used train120 and
validation80 cached trajectories, observed z0..2 and autonomous z3..200,
checkpoint SHA256 `476ba6ced4d4415cd256c679f561bee721181610ec4e84490418be58bdf0b604`.
It orthogonally projects standardized latent error onto a per-trajectory
level plus linear time trend. Pooled projected error fraction is train
node/stiffness .624/.864 but validation .509/.459; at validation 6K it
is only .438/.392 (8 networks/source), whereas at .01K it is
.961/.955 (5/source). Median per-network fractions and slope/intercept
details are saved separately. Prefix and first-step frozen-model parity
are exact; no decoder, training or test access. Trend fraction is not a
direct physical p-ratio error attribution: its validation Spearman
association with absolute p error is −.051 node/−.270 stiffness.
These data make a trend-weighted loss numerically distinct but do not
show that suppressing high-temperature residual error is unnecessary.
Full source/T and per-network rows, autonomous paths and hashes are in
`mixed200_failure_audit/latent_trend_error/receipt.json`.

### Attention warm-start multistep training — submitted 2026-10-23

`mixed200_multistep_training_v1` tests fixed192 versus curriculum
16→64→192 horizons, crossed with full versus every-16-step truncated
backpropagation, seeds123/456. All eight copy their seed-matched frozen
attention-GRU checkpoints (SHA256 seed123
`476ba6ced4d4415cd256c679f561bee721181610ec4e84490418be58bdf0b604`,
seed456 `faa942c4c7e897f40a83def47620107ab02cc4fedd22d3cc9fbeca1273266f63`)
and fixed AE2D60; no new features or persistent state. Train IDs0..59
per source, 500 frames, every valid window start: 57,840/52,080/36,720
total examples at H16/64/192, batch64. All arms use identical
192-step autonomous validation forward paths and all-frame latent MSE;
truncation cuts only rolling-state gradients every16, not the forward
path or static-token-encoder gradients. Curriculum uses H16 epochs1–4,
H64 epochs5–8, H192 thereafter. Response-informed selection uses only
validation IDs60..99/source, physical h200 p R² equal-source with
40/40 validity each, >1e−4 earliest ties, checks0/every2,
patience30 (curriculum floor8), max200/recovery each epoch; no test job.
Predeclared useful flag after all fits is stiffness two-seed gain≥.05
with node mean no more than .02 below the frozen attention pair; it
does not select checkpoints. The earlier trend-weighted draft had
gradient cosine .999993 to raw loss and was archived before freeze,
never trained/submitted; the four submitted arms use raw all-frame MSE.
Frozen code manifest SHA256 `7f931a86806ee669a925dbf091a70a9ea61becc4b38acc275adcdf535ee228f9`,
checks receipt SHA256 `dac7967fff90c665d59b08c5b052861bce7070b889de32aa8743755387e73a20`;
shared `mendels_q` 6CPU/16GB/96h jobs fixed-full123/456 4819493/94,
fixed-truncated 4819495/96, curriculum-full 4819497/98,
curriculum-truncated 4819499/9500 (all initially running). Exact
protocol, checks and IDs are in `code_v1/protocol.json`,
`checks_receipt.json`, and `job_ledger.json`.
Fixed-full H192 seed123 job4819493 completed (PBS exit0) at epoch30,
early-stopped after17,220 updates. Response-selected validation
checkpoint remains epoch0 (SHA256 `e63e46bddb008f370266de0844fc623e36e22cc703d44a8b4122298c1444201f`):
h200 node/stiffness p R² .693137/.383609, each40/40 valid. The
`fixed_full_s123/{fit_completed.json,selected_frozen.json}` receipts,
selected checkpoint, validation history and source CSV hashes agree;
this single-seed completion alone was not a paired or held-out gain.
Fixed-truncated H192 jobs4819495/96 both completed (PBS exit0),
early-stopped at epochs32/30 after18,368/17,220 updates. Frozen
selection stayed at epochs2/0: validation h200 node p R²
`.695646±.008158` and stiffness `.380005±.017379` (mean±sample SD,
seeds123/456; 40/40 valid per source and seed). Source-wise seed123
was `.701415/.392294`, seed456 `.689877/.367716` (node/stiffness).
Checkpoints and `fixed_truncated_s{123,456}/` completion, selection,
history and selected-source CSV hashes agree. The stiffness mean is
only .004343 above the frozen attention reference .375662, below the
predeclared useful-gain threshold; no held-out gain is claimed.
Earlier paired validation h200 checks (mean±sample SD across
seeds123/456; 40/40 valid for each source and seed):

| Arm | Check epoch | Node R² | Stiffness R² |
| --- | ---: | ---: | ---: |
| Fixed full H192 | 16 | .680998±.013478 | .264427±.024858 |
| Fixed truncated H192 | 18 | .648427±.046562 | .230903±.053097 |
| Curriculum full H192 | 24 | .677601±.014380 | .251748±.059666 |
| Curriculum truncated H192 | 22 | .663187±.061523 | .231983±.116756 |

These earlier checks were provisional, not the response-selected
incumbents or final results. Under the declared >1e−4 rule, both
fixed-full seeds still retained epoch0. Both curriculum arms retained
epoch4 for seed123 and epoch6 for seed456. Curriculum stages have
different window counts/update totals from fixed H192 and are not
compute-matched. Lower latent loss has not consistently meant higher
physical p R²; validation response, not latent loss, selects the
checkpoints. Full histories, source-wise per-network metrics and
valid/total counts for every prior check remain in each run's
`validation_history.json` and `validation/` directory;
none were deleted. No useful or held-out gain is claimed.

All eight H192 fits now have completed receipts. Selected validation h200
node/stiffness R², mean±sample SD over seeds123/456 (40/40 valid per
source/seed): fixed-full `.691507±.002305/.375662±.011238`,
fixed-truncated `.695646±.008158/.380005±.017379`, curriculum-full
`.714124±.004573/.367566±.019589`, curriculum-truncated
`.711382±.000696/.377134±.006058`. The largest stiffness mean gain
over frozen attention `.375662` is only `.004343`; no arm meets the
predeclared `.05` useful-gain threshold. These are response-informed
validation selections, not final-test results. Selected epochs,
source-wise seed rows and receipt status are in
`mixed200_max2k_thermal3_v1/prior_models_audit.json`.

`mixed200_moderate_horizon_v1` now tests fully differentiable latent
prediction-only continuation at H1/16/20/30/50 × seeds123/456 from the
same seed-matched, response-selected attention-GRU warm checkpoints;
H1/H16 are continued-training controls, not fresh initializations or
update-matched comparisons. Frozen AE2D60, training IDs0..59/source
with all500frames, validation IDs60..99/source and autonomous h200
equal-source p R² selection (40/40 valid each, checks0/every2, strict
>1e−4, patience20) remain fixed; no p/strain training target or final
test. Ten dependency-held shared `mendels_q` 6CPU/16GB/96h jobs are
4820518/520/521/522/523/524/525/526/528/530; exact horizon/seed
mapping and four serial chains are in `mixed200_moderate_horizon_v1/job_ledger.json`.
Frozen manifest SHA256 `c675de44f386b8d915ed116259422710399ef6068e4c575eec80c8ea33cb3347`,
checks SHA256 `5a75f3c0e33df143dcb8104931680f62d8b1ab946389b7d98801fe1dcadd055d`;
all jobs were verified held at submission, with no earlier jobs changed.
Operational outcome: the eight H1/H16/H20/H30 jobs
`4820518/520/521/522/523/524/525/526` each exited1 **before any
optimizer update**. Frozen `fit.pbs` precreated the per-arm log folder,
then `fit.py` rejected that existing model-output folder; `afterany`
successors started after their failed parents as declared. The two
unstarted H50 jobs `4820528/530` were identity-checked H/su and
cancelled without running. Original code, job identities and eight
failure logs remain preserved; these are failures, not zero-valued
scientific results.

The same-science operational retry uses separate PBS logs and fresh
`retry_v2/H*_s*` model folders, with **all 32 scientific protocol fields
unchanged**. Frozen `code_v2/manifest.json` SHA256
`9ec246b126f519684c3812ee87840ad59d1356a02d7f5c0f08ce10b7ad7b44bc`;
focused check receipt SHA256
`af0e2ebef28a45ffb627949c1ee1872d5c4e96b29e454307f8edfe3f0ad3e56e`.
Three capacity-only `afterany` chains, 6CPU/16GB `free:shared`, are:
H20s123 `4821019` → H30s123 `4821020` → H1s123 `4821021` →
H50s123 `4821022` → H50s456 `4821023`; H20s456 `4821024` →
H30s456 `4821025` → H1s456 `4821026`; H16s123 `4821027` →
H16s456 `4821028`. All ten PBS code/seed/horizon/dependency identities
were checked; the three heads are training, each passed epoch0 physical
validation with 40/40 valid per source and completed its first real
64-graph optimizer batch. Epoch0 is a warm-checkpoint replay, **not a
training improvement**. Exact frozen inputs, failure receipts,
per-source epoch0 metrics, and ongoing histories are in
`mixed200_moderate_horizon_v1/{retry_v2/job_ledger.json,retry_v2/submission_verification.json}`.
H20 seed123 job4821019 completed at epoch20 (17,940 updates), frozen
selection epoch0: h200 node/stiffness `.693137/.383609`, each40/40.
H16 seed123 job4821027 completed at epoch24 (21,696 updates), frozen
selection epoch4: `.710890/.381417`, each40/40. Both exited0 under
validation patience20; selected checkpoint, history and source CSV
hashes match `retry_v2/H{20,16}_s123/` receipts. The seed456 H16/H20
fits also completed: H16 selected epoch4 and H20 epoch0. Paired
validation h200 node/stiffness mean±sample SD is H16
`.709455±.002030/.366494±.021105` and H20
`.691507±.002305/.375662±.011238` (40/40 each source/seed).
H1 seed123 and H30/H50 seed123 completed singly; H1/H30/H50 seed456
and any paired conclusion for those horizons remain pending. No
completed pair shows useful stiffness gain over frozen attention.
Full receipt status is in
`mixed200_max2k_thermal3_v1/prior_models_audit.json`.

Operational concurrency amendment (2026-10-24): the related-study
running cap rose from 10 to 16. One 1CPU/256MB five-minute user-held
`/usr/bin/true` release gate, `4820998`, was linked to six capacity-only
roots before release and finished Exit0; genuine AE→propagator
`afterok` links were unchanged. The gate and old-to-new dependency
states, the two rejected no-op clearing syntaxes, old H50 cancellation,
and exact 43 original research-job identities are in
`mixed200_max2k_training_v1/concurrency_amendment_20261024.json`.
No running job was stopped; the V2 three-head launch showed 14 running
user jobs, below the cap. This scheduling change is not an experimental
result.

Train-only loss-concentration audit, job4819937 (exit0), used frozen
attention seeds123/456 on IDs0..59/source, ten fixed H192 starts per
network: 1,200/36,720 possible windows per seed, no validation/test
or response data. Stiffness network53 alone contributed 37.43%/31.55%
of sampled raw latent MSE for seeds123/456; top5 contributed
78.22%/69.43%, top10 86.49%/80.81%. Node-source top1 shares were
17.41%/9.87%. All 2,400 rows, frozen hashes and source/ID/start counts
were audited; the first DNS-failed submission and accepted-but-timed-
out retry are retained in `mixed200_training_loss_audit_v1/`.
Concentration on this fixed sample is not the full-window objective
or gradient dominance; machine details are in `summary.json` and
`completed.json` there. No model was trained or selected in this audit.

### Max-2K frozen-model validation transfer — submitted 2026-10-24

`mixed200_max2k_frozen_validation_v1` evaluates the unchanged AE2D60
terminal and two selected history-attention propagators (seeds123/456)
on the new .01/.05/.1/.5/1/2 K mixed datasets, validation IDs60..99
per source only. Individual 1500-frame trajectories supply frames0..200
at 200 MD/frame; AE reconstructs all201, while autonomous rollout sees
only frames0..2. Frozen physical frame0 q=.1 boundary time-OLS p-ratio
is reported separately at h100/150/200 by source, with valid/total and
complete-finite-path counts, plus propagator seed mean/sample SD. This
is a frozen transfer diagnostic, not retraining, checkpoint selection,
or an unbiased final test. One shared `mendels_q` 6CPU/16GB/6h job
`4820704` was verified dependency-held afterany H1-seed123 tail
`4820521`; final IDs100..199 are excluded. Frozen code manifest SHA256
`16e89728dbe3f80754ce2e5ad65774c79436cf52a6baa0b62eabfb614c050f83`;
the two train-ID0 compatibility sentinels and future-z poisoning check
passed (receipt SHA256 `dedb276c290b3485923a267c1cd839b236b64e03234e19c3d342549a689e1a4d`).
Exact new raw/model/helper hashes, job identity and the pre-qsub
line-wrapping gate failure with no duplicate submission are in
`mixed200_max2k_frozen_validation_v1/{code_v1/protocol.json,job_ledger.json,submission_attempts.json}`.
Job `4820704` exited1 in final Pandas aggregation **after** saving all
AE and both propagator per-network/source-horizon physical CSVs; the
original job remains failed. A hash-checked aggregation-only recovery
(no model or physical rescoring) gives h200 AE reconstruction p R²
node `.952715` and stiffness `.860589`, each 40/40 valid. Autonomous
propagator h200 two-seed mean±sample SD is node `.812438±.021982` and
stiffness `.611513±.056724`; each seed/source has 40/40 valid and all
40/40 complete finite 201-frame predicted paths. h100/150 validity
can differ (e.g. stiffness h100 rollout 39/40 per seed); see all
source-wise counts and metrics in
`mixed200_max2k_frozen_validation_v1/aggregation_recovery/recovery_receipt.json`
(SHA256 `fb6fb94e6b80f5f9e4f788e4a45fbc758cb8a42584cadf4f31d678308c1f9de0`).
This is frozen-model transfer on validation, not new-data training,
checkpoint selection or final-test performance.
The refreshed `paper/03_mixed_temperature.ipynb` (SHA256
`7b2af55f1d3fa63450c40bf940d61f1567c279487f0d91d83e35aaba2cc93d94`)
adds four inline plots, including raw-GT encoded versus autonomous
z0/z1 traces through h200 for the lowest validation ID at each of six
temperatures per source (12 networks, 2,412 finite rows; observed0..2).
Read-only export job4821226 exited0; future-z poisoning and decoded
path parity passed, and h200 physical CSV parity errors were at most
9.46e−9 (AE) and 7.19e−8 (seed123 propagator). Selection IDs, traces,
hashes and full checks are in
`mixed200_max2k_trace_export_v1/{selection.csv,latent_paths.csv,receipt.json}`.
These plots reuse frozen validation models; they are not training or
final-test evidence.
The separate `mixed200_max2k_good_paths_v1` gallery (job4821315,
PBS exit0) displays post-hoc good examples from the same frozen AE
and seed123 propagator. All 23 validation trajectories passing
`|h200 p error|≤.05` (10/40 node, 13/40 stiffness) had finite
201-frame traces; the three lowest normalized raw-path RMSE per
source were then displayed: node IDs73/63/74, stiffness IDs92/64/76.
This response-filtered display does not change whole-cohort metrics
or checkpoints: the paths approximate the mean trajectories, not
exact thermal noise. The 4,623-frame receipt records unchanged
frozen code (manifest SHA256
`c8593a61ce20af8809c9199701708665c53a2d8641a6bb58d20cc3481c2a3df3`),
physical CSV parity ≤1.22e−7 and bit-identical future-z poisoning;
rankings and figure are in
`mixed200_max2k_good_paths_v1/{receipt.json,ranked_paths.csv,gallery.png}`.

### Max-2K fresh AE/propagator training — submitted 2026-10-24

`mixed200_max2k_training_v1` asks whether fresh 2D AEs and paired
three-frame history-attention H16 propagators trained only on the new
.01/.05/.1/.5/1/2 K trajectories improve physical response. Two
independent pipeline seeds123/456 each train IDs0..59/source on the
first500 frames, then validate on IDs60..99/source. AE reconstruction
and subsequent autonomous propagator checkpoints are selected
separately by equal-source physical h200 p-ratio R² on validation only
(40/40 true/pred valid and all201 predicted position frames finite per
source, checks0/every2, strict >1e−4, patience20); h100/150/200 and
valid/total counts are reported separately. No p/strain training
loss or final-test access. Shared `mendels_q` jobs are AE123 `4820707`
afterok Phase A `4820704`, prop123 `4820709` afterok AE123; AE456
`4820710` afterany H1 tail `4820524`, prop456 `4820711` afterok AE456.
All four were dependency-held; AEs use 8CPU/16GB and propagators
6CPU/16GB (96h, `free:shared`). Frozen code manifest SHA256
`715544de5de78795411197dd65a7b715afde38154a546dfeeae1f7ebf882de75`,
protocol SHA256 `4f46bfc4e895adc40860eb6f158b3f79938b1be0e3d92d056c67a64ddc8a8499`,
check receipt SHA256 `20831e50812657fd4d2a6d3be60d64292e095b6556fc7b20c3e42851f9565eb5`;
exact split, dependencies and hashes are in
`mixed200_max2k_training_v1/{code_v1/protocol.json,job_ledger.json}`.
This changes both training data and initialization relative to the
old warm-start AE, so it is not an isolated temperature causal ablation.
Operational update: original AE123 `4820707` exited265 without a
completed fit artifact; the cause is undetermined, and its dependent
prop123 `4820709` never ran. This is not a zero-valued AE result.
The unaffected AE456 `4820710` continued under its original dependency;
prop456 retained its genuine `afterok` dependency. The same
seed123 scientific recipe was relaunched into a separate operational
`retry_seed123` output via frozen `code_v2`: AE123 `4821040` was
verified running without the old dependency, and prop123 `4821041`
was held `afterok:4821040` at submission. Requests remain 8/6CPU, 16GB, 96h,
`mendels_q`, `free:shared`. Retry code manifest SHA256
`8874811c81b67cda8a972ce4fbf7daa3c140feabd83b331855e851f08c771543`,
operational manifest SHA256
`1088f664c13d60823117d2dadee720d3496d4ceac68d6526fb5de9132052c55f`;
exact attempt, identity and failure provenance are in
`mixed200_max2k_training_v1/retry_seed123/job_ledger.json`
(SHA256 `693f9cb3ec4ae4cb6b267247540bee73cede60b98ef4d320e637840f6434bd47`).
The earlier eligible epoch2 AE checks were provisional; all four
replacement/original fits completed with response-informed validation
selection and no final-test use. Selected AE epochs123/456 were16/28;
AE reconstructed-position h200 p R² was node
`.970056±.007571`, stiffness `.910917±.014776` (mean±sample SD).
Paired propagator selected epochs123/456 were66/14; autonomous h200
p R² was node `.792763±.117855`, stiffness
`.614500±.011138`. Each source/seed/stage had 40/40 valid h200 ratios
and 40/40 complete finite 201-frame physical paths. AE reconstruction
and autonomous rollout are separate outcomes; the latter remains
seed-dependent. Selected checkpoint, cache and raw-trajectory hashes,
all h100/150/200 seed rows with valid/total counts, and job IDs are in
`mixed200_max2k_thermal3_v1/prior_models_audit.json`. The
15-running-job launch snapshot stayed within the approved cap of 16.

### Max-2K history-only versus graph-context propagator — submitted 2026-10-24

`mixed200_max2k_history_only_v1` compares a three-observed-frame
history-only GRU (38,402 parameters) with the unchanged static-graph
attention GRU (68,514), fresh paired seeds123/456. The history-only
propagator sees only its rolling 2D latent history; the shared frozen
AE encoder/decoder still carries network/reference geometry. Both use
the same frozen AE2D60, new .01–2 K train IDs0..59/source and all500
frames, validation IDs60..99/source, full-BPTT H16 latent MSE over
57,840 windows/epoch, and autonomous physical h200 equal-source
checkpoint selection (epoch0/every2, strict >1e−4, all40/40 valid and
all201 predicted frames finite, patience20). No response, temperature,
strain or source label is a training input/loss; no final test.
The initial prep job4821319 exited1 before producing a cache because
its runner filename shadowed a frozen helper; dependent fit4821320
never trained. Their artifacts are retained. The operational V2 only
renamed the runner to `fit_history.py`; scientific protocol SHA256
`047c6681d4b80cd74ffa1fad12123fec6574b643358a7e58e017d2120c09ad89`
is unchanged, V2 manifest SHA256
`128b69add88ada180416297c7b4c69cd754ad97f8696b7996c8967e01a656c1d`.
At launch, prep4821325 was running (6CPU/8GB/2h); fits history123 4821326,
context123 4821328, history456 4821329, context456 4821330 were
dependency-held (6CPU/16GB/96h, `mendels_q`, `free:shared`). Each fit
requires successful prep; later `afterany` links serialize capacity.
Live scheduler observation counted 16 running jobs including prep;
the submission ledger's zero count is a parser error, not spare
capacity. Frozen recipe, failures, IDs and scheduler correction are
in `mixed200_max2k_history_only_v1/retry_v2/{code_v2/protocol.json,job_ledger.json,launch_observation.json}`.
All four V2 fits completed under response-informed validation selection;
the frozen AE reconstruction on this same max-2K validation set remains
separate at h200 node `.952715`, stiffness `.860589` (40/40 each).
History-only selected epochs123/456 were12/8 and autonomous h200
node/stiffness R² was `.006205±.017025/−.014594±.025550`;
context-on selected epochs were28/34 and scored
`.788874±.059880/.606742±.112264` (mean±sample SD, 40/40 valid and
40/40 complete finite 201-frame paths per source/seed). This paired
information/architecture contrast also changes parameter count, so it
does not isolate graph information alone. No final test or engineering
result is claimed. Checkpoint, shared-cache and raw hashes, all
h100/150/200 seed rows with valid/total counts, and completion receipts
are in `mixed200_max2k_thermal3_v1/prior_models_audit.json`.

### Max-2K three-realization thermal diagnostic — completed 2026-10-25

`mixed200_max2k_thermal3_v1` uses the existing validation IDs60..99
per node/stiffness source (40 each) at .01/.05/.1/.5/1/2 K. It reuses
the 80 existing seed-base904297 realizations and generates bases104729
and224737: 160 new full1500-frame, 200-MD-step-cadence trajectories.
Archived pristine networks and LAMMPS scripts are retained except for
the velocity/Langevin seed tokens. Older five-seed sets have mismatched
temperature assignments and cannot be reused. Generation worker0
`4822567` and workers1..7 array `4822568[]` both finished with PBS
Exit0 (each shared `mendels_q`, 1CPU/4GB/2h); local receipts show
40/40 complete for each source × new seed base, 160/160 new
trajectories and zero recorded failures. Together with the 80 reused
realizations, this gives three ground-truth trajectories per validation
network. Frozen evaluation `4822574` has cleared both dependencies and
completed (shared `mendels_q`, 6CPU/16GB/2h; 1437 s, peak RSS 1.56 GiB).
The unchanged paper03 AE and two propagators
score reconstructed versus autonomous positions separately at h100/150/200:
average three physical strain curves first, then fit time-OLS p-ratio,
never average individual p-ratios. Report source-wise valid/40 and
common-valid comparisons, retaining failures. No training, checkpoint
selection, final-test use, or engineering is part of this diagnostic.
Frozen recipe, launch and evaluation checks are in
`mixed200_max2k_thermal3_v1/{code_v1/protocol.json,job_ledger.json,analysis/evaluation_job_ledger.json,analysis/check_receipt.json}`.
The independent completed-artifact audit verified all seven output hashes,
160 new physics receipts, all 240 complete realizations, and 1,440
physical strain-curve p-ratio fits; original-r0 parity max absolute
error was `1.136e−6`. At h200, AE reconstruction node/stiffness R²
changed from single-r0 `.952715/.860589` to three-curve-mean
`.966734/.909209` (40/40 each). Autonomous attention rollout seeds
123/456 changed from node `.827982/.796895` to `.851410/.821732`
and stiffness `.651623/.571403` to `.798964/.656575` (40/40 per
source and seed). The three-curve-mean two-model-seed mean±sample SD
was node `.836571±.020985` and stiffness `.727770±.100684`, both
40/40 per seed; the corresponding single-r0 means were `.812438`
and `.611513`. At h100, the strict ensemble-valid counts were node
40/40 for AE and both rollout seeds, stiffness 38/40 for AE and
39/40 for each rollout seed; stiffness common-valid counts matched
those numbers. All h150/200 groups were 40/40. Exact h100/150/200
source/model rows, common masks, failures, seed statistics, hashes,
and the audit are in `mixed200_max2k_thermal3_v1/analysis/{source_horizon_summary.csv,attention_seed_summary.csv,completed.json,audit_completed.json}`.
This is a frozen-checkpoint, response-informed validation diagnostic,
not new training, a final-test result, or proof that thermal
fluctuations alone caused the gain: averaging changes both measured
ground truth and model predictions.

### Robust full-H192 objective — submitted 2026-10-24

`mixed200_robust_multistep_v1` asks whether softening extreme
training-window latent errors improves autonomous response. One
radial pseudo-Huber objective, seeds123/456, is matched to the
already-running fixed-truncated MSE pair; no new control fit or
architecture change. The single shared δ=7.514772758005088 was
frozen from the 75th percentile of all 2,400 train-only audit window
RMS values, not response scores. Both fits use frozen AE2D60 and
own-seed attention warm weights/statistics, train IDs0..59/source,
all500 frames and all36,720 valid H192 windows/epoch, batch64,
autonomous forward path with rolling-state gradients cut every16;
no network is dropped or p/strain/T used in training. Validation
selection remains h200 physical p R² equal-source on IDs60..99,
all40/40 true/pred valid per source, epoch0/every2, strict>1e−4
earliest tie and patience30. Existing AE reconstruction and matched
MSE rollout will be reported separately; no final-test job.
Frozen code manifest SHA256
`066a867869094e82f45345ea16eb3468fb8e5c5c43c42880179f97e81e85fbf7`,
checks receipt SHA256
`7b73f9932affcd8dfe96da62ea76c801d29541f3ed8b7df879125d60c06159f1`.
Shared `mendels_q` 6CPU/16GB/96h jobs seed123 4819967 and seed456
4819968 were submitted after prefix jobs 4819511/4819512;
PBS identities, resources and frozen-code roots were verified.
Exact recipe/dependencies are in `code_v1/protocol.json` and
`job_ledger.json`. Results pending; the predeclared two-seed
useful flag (stiffness +.05 with node decline ≤.02 versus frozen
attention) is interpretive, not checkpoint selection.
Operational priority amendment (2026-10-24): the same held jobs now
follow fixed-full parents 4819493/4819494, with prefix 4819511/4819512
after robust 4819967/4819968; all four remained system-held and the
10-running-fit cap unchanged. No job or scientific recipe was replaced.
Exact before/after states, stale reverse notifications and one rejected
dependency-clear attempt are in `dependency_amendment_attempt_20261024.json`.
Capacity-only update: robust seed123 `4819967` now runs after a
user-held 1CPU/256MB `/usr/bin/true` gate `4821123` finished Exit0;
the 16-running-job cap, frozen scientific recipe and next prefix
dependency are unchanged. Exact scheduler states and gate hash are in
`mixed200_robust_multistep_v1/capacity_release_20261024.json`.

### Attention propagator training-prefix comparison — submitted 2026-10-23

`mixed200_prefix_prop_v1` cold-starts the same historical
history-attention GRU (seeds123/456, matched original initial weights)
on train IDs0..59/source using only frames0..199 or0..299; the 500-frame
fits are already frozen references, not retrained. Frozen AE remains
the 2D model trained on 500 frames, so only propagator training prefix
and training-only latent statistics change. All valid free-k16 windows
are used: 21,840 for200 and33,840 for300, batch64, original
Adam1e−4/weight-decay1e−5/clip1, max200; no update-budget matching or
response input/loss. Validation retains IDs60..99/source/full500-frame
cache, observed0..2 then autonomous h200 physical q.1 p R², equal
source, all40/40 valid, >1e−4 earliest ties, epoch0/every2,
patience20; no eligible checkpoint is an explicit selection failure.
Preflight passed exact old500 statistics/initialization parity and a
future-NaN sentinel; no extra physical smoke or final-test job.
Frozen code manifest SHA256 `01ae152e4051c923f2b469e8ce9089f60fcb097051ad44cac9d79bdcd571d65f`,
preflight receipt SHA256 `5171c731162b57324aa4837b5973ff6e0937ea2fc2a51c0510e5c1ff31b4caae`.
Shared `mendels_q` 6CPU/16GB/96h: 200/seed123 job4819510 launched
immediately; 200/456 job4819511 waits `afterany` 4819493,
300/123 job4819512 waits4819494, 300/456 job4819513 waits4819495,
preserving the active-slot limit. Exact recipe, source hashes,
dependencies and jobs are in `code_v1/protocol.json`,
`preflight_receipt.json`, and `job_ledger.json`. Study results pending.
Partial result, 200-frame seed123 only: job4819510 exited0 and wrote a completed
in-job fit and frozen checkpoint, selected epoch16, early-stopped after
epoch36 (12,312 optimizer steps; selected checkpoint SHA256
`ea543ac76eb5d04bfed4e0e04d853fc8c50984a16c634288b701f9fef44f27d7`).
Validation h200 node/stiffness p R² is .569723/.263945, each 40/40;
the matched frozen 500-frame seed123 attention fit is
.693137/.383609, also 40/40. The same AE2D, split and initial model
weights were used; prefix-fitted latent statistics and optimizer-update
counts intentionally differ. Selected history/summary/checkpoint hashes,
earliest-improvement rule and IDs60..99/source were verified against
the per-network rows. This is one seed with no SD or whole-study
conclusion; 200/456 and both 300-frame fits remain pending, and no
final-test evaluation was used.

### Matched graph-context intervention — submitted 2026-10-23

`mixed200_graph_context_v1` tests whether explicit neighbor exchange
in static graph context helps beyond a same-parameter/feature local
incident-edge control, two arms × seeds123/456. Both warm their own
frozen attention-GRU seed checkpoint, retain AE2D60 and its decoder,
and use train IDs0..59/source (500 frames), validation60..99/source.
The new static residual branch has two width32 message-passing rounds
on normalized frame-zero reference geometry/edge features; zero-init
addition to old attention tokens preserves the warm-start output.
`neighbor_mp` uses neighbor state; `local_control` substitutes receiver
state with identical incident edges, features and parameter count.
Both match the already submitted curriculum-truncated H16/64/192
all-valid-window recipe (57,840/52,080/36,720 examples, batch64,
detach rolling z every16, all-state latent MSE). Selection remains
validation-only autonomous physical h200 p R², equal-source all40/40,
epoch0/every2, >1e−4 earliest tie, patience30/floor8; no response
input/loss or test job. Legacy attention and matched curriculum-
truncated pairs are references; a connectivity-specific claim requires
beating `local_control`, not just the older model. Preflight confirmed
warm parity, local permutation invariance versus neighbor sensitivity,
disconnected batching and finite gradients—not physical performance.
Frozen manifest SHA256 `2ee2f8afec50710f88013a9b17f5d0ee450148319d18c9bf0d16fd7e96cd8de6`,
checks receipt SHA256 `f4b6d7ec89dba0e3e918e537c1d56fdeee78ad6ebff4564f240fbae74c436adf`.
Shared `mendels_q` 6CPU/16GB prep4819675 waits afterany prefix4819510;
neighbor123 job4819676 follows prep, neighbor456 job4819679 also
waits afterany decoder4819247; local123/456 jobs4819681/4819682
follow prep and their corresponding neighbor job afterany. All five
were dependency-held at launch (prep2h, fits96h), preserving the
active-slot cap. A DNS-only failed submission attempt is retained in
`submission_attempts.json`; successful retry yielded these IDs without
duplicates. Exact graph recipe/dependencies are in `code_v1/protocol.json`
and `job_ledger.json`. Paired results were pending at submission.
Capacity-only amendment: local-control123 job4819681 is now running
after the one-use gate4821201 exited0; the cap remained16. The
frozen graph recipe/resources and other jobs were unchanged; exact
states and gate hash are in
`mixed200_graph_context_v1/capacity_release_20261024.json`.
Startup only: prep4819675 exited0 and produced the graph cache for all
120 training and 80 validation networks; its receipt links the cache
hashes and records raw hashes for train IDs0..59/source. Neighbor123
job4819676 started with epoch0 h200 node/stiffness .693137/.383609
(40/40 each), matching its frozen warm start; its first H16 batch had
finite loss/gradients, nonzero new-readout gradient and no AE gradients.
Cache/recipe and epoch0 summary hashes were checked; these startup
checks are not a trained response result.
Neighbor456 job4819679 also passed warm epoch0 h200 node/stiffness
.689877/.367716 (40/40 each) and its first H16 batch (loss13.302110,
nonzero new-readout gradient, no AE gradients); this is startup only,
not a trained response result.
At the latest common two-seed H64 check (epoch8), graph `neighbor_mp`
node/stiffness h200 R² was .699859±.011742/.303471±.038449 versus
h0-only `curriculum_truncated` .694614±.008364/.333555±.049879
(mean±sample SD; 40/40 per source and seed). Graph seed123 retains
epoch4 provisionally and seed456 retains epoch6. The first eight
training-order hashes match seed-wise; epoch8 rows, IDs60..99 and
hashes were checked.
This h0-only reference is not the new `local_control` arm, which remains
pending; no connectivity-specific, final or held-out gain is claimed.
Neighbor seed456 job4819679 subsequently completed, selected epoch6:
h200 node/stiffness `.715274/.362415` (40/40 each). Neighbor seed123
and both local-control arms still lack terminal fit receipts, so this
single-seed result does not establish a paired or connectivity-specific
gain. Receipt inventory is in
`mixed200_max2k_thermal3_v1/prior_models_audit.json`.
Read-only live-process audit found neighbor123 still CPU-active but
contending on dm03 (about 3 effective CPUs versus seed456's 6, with
no I/O-counter advance), not asleep or I/O-blocked; this does not prove
training progress or a sole cause. No job was changed; counters and
limitations are in `live_process_resource_audit_20261024.json`.
Two no-update training-only timing audits (jobs4820326/4820344,
both PBS F/exit0) used frozen epoch6 neighbor checkpoints and a fixed
B16 sample of train IDs0..7/source. Eight no-grad forward and eight
training-mode forward/backward conditions showed only modest thread
timing differences and no denormal slowdown: backward took .301–.328s,
gradients had no subnormals, and scalar losses/gradients agreed across
denormal modes,
and weights stayed unchanged. These limited starts2/250, H64 probes
do not explain every active-job window or host slowdown. Frozen code,
input hashes, timings and terminal records are in `runtime_audit_v1/`
and `runtime_backward_audit_v1/`; the latter's output-difference field
compares loss scalars, not per-step trajectories.
Training-only support audit found all 60/60 records per source have
different exact reference positions and node-index adjacency, with no
shared exact geometry+topology group in which to test whether mean
incident stiffness collides for different edge patterns. This neither
establishes pooling sufficiency or loss nor identifies a cause; full
counts and input hashes are in `training_support_audit.json`.

### Mixed200 validation failure diagnosis — completed 2026-10-23

Read-only audits on IDs60..99/source trace the h200 gap to response
prediction, concentrated in hotter networks, not an identified cache or
normalization bug. The strongest frozen autonomous validation arm,
attention seed123, has stiffness p R² .383609 versus AE reconstruction
.759928 (40/40 each); the 4K+6K 16/40 stiffness networks contribute
76.7% of its squared p error and 85.5% of AE squared error. Attention
stiffness MAE is .081/.080 at .01/.1K (5 each) versus .286/.267 at
4/6K (8 each). Temperature and network structure are confounded.
Retrospectively excluding 4–6K leaves the fixed validation cohort
.01/.1/1/2K, 24/40 networks per source (all models valid24/24):
AE reconstruction h200 p R² node/stiffness .938617/.923166;
preselected attention seed123 .821942/.683895 and seed456
.843719/.678467, mean±sample SD .832830±.015399 and
.681181±.003838. This is a post-hoc temperature-filtered diagnostic,
not checkpoint reselection, a new success population, or evidence that
the omitted hotter networks have accurate mean response. All six
frozen propagator rows, input hash, fixed estimator and caveat are in
`mixed200_failure_audit/error_decomposition/posthoc_h200_le2k_summary.csv`
and `posthoc_h200_le2k_receipt.json`.
Error-attribution hybrids give stiffness R² .940207 using true
transverse span with predicted axial span, versus .417174 using true
axial with predicted transverse (40/40); these hybrids are not
autonomous predictions and point to transverse-response error as the
larger contributor. A 12-trajectory raw spot-check verified hashes,
frame phase, AE re-encoding, normalization, physical inversion and
saved p truth within declared tolerances, but did not exhaustively
test every raw feature. Both initial compression frames follow 20,000
MD equilibration steps.
Archived-code architecture audit: frozen per-node static tokens `h0`
combine reference positions with mean incident compact edge features
(dx, dy, length, stiffness), without message passing at that static
stage; the framewise observed-z encoder does use two message-passing
steps on the full graph. The attention propagator receives `h0` tokens
and three observed z values, not raw edge connectivity or per-edge K
directly. Thus static context does not explicitly preserve each
stiffness–connectivity pairing, and accurate reconstruction from
framewise encoded z does not by itself establish constitutive
forecastability. K does enter `h0`, and observed z used the full graph:
this is a potential information bottleneck, not evidence that K is
absent, irrelevant, or the proven cause of the response gap. No graph-
context variant has been launched from this audit.
Saved-coordinate continuity audits found zero fractional x/y jumps
>0.5 across all 80 validation trajectories' first201 frames and all
120 training trajectories' first500 frames, every source/temperature
including the observed prefix; raw wrapping is therefore not the
observed failure mechanism at this sampling resolution (receipts in
`mixed200_failure_audit/data_integrity/wrapping_audit_receipt.json`
and `training_wrapping_audit_receipt.json`).

Training-only displacement decomposition on all 120 IDs0..59/source
found negligible bulk translation energy: for frames1..200, normalized
pooled translation/total fractions were node .102% and stiffness .0357%;
for frames1..499, .181% and .0535%. Physical-coordinate fractions using
each network's initial box half extent were similarly .0995%/.0289%
and .1710%/.0406%, respectively. Stiffness ID53 contributed only
.0203%/.0290% of its own normalized displacement energy at those windows;
the largest individual fractions were below .74% (node) and .37%
(stiffness). This makes removal of bulk translation an unpromising
explanation for the 2D AE response gap, without testing a centered AE.
The latent training cache supplied identity only; all positions came
from 120 manifest-hashed per-network training files, never validation
or test. Exact fractions, medians, top-ten IDs, formulas and hashes are
in `mixed200_failure_audit/training_translation_energy/{per_network.csv,receipt.json}`.

Full raw validation physical audit job4819299 completed exit0 after
an initial precision-only pre-output failure4819297 (preserved). All
80 native boxes have h200 axial span −.004; fixed-boundary versus
native-box h200 p disagreement MAE is node .0680/stiffness .0613,
median .0359/.0294. Boundary p flips sign from h200 to h1499 in
4/40 node and 7/40 stiffness; |change|>.2 occurs in 8/16 node and
9/16 stiffness at 4–6K, versus 0/42 pooled .01–1K. Stiffness ID70,
for example, shifts from h200 boundary/box +.6514/+.5841 to h1499
−.3356/−.3441: substantial temporal/thermal response remains under
the box measure, not merely a boundary-denominator artifact. Exact
source/T rows, hashes, failures and limitations are in
`mixed200_failure_audit/{error_decomposition,data_integrity,physical_response}/`.

Matched initial-context study `mixed200_reduced_initial_context` completed
with `initial_z0` job4813775 and `zero_pad` job4813776, both exit0,
shared `mendels_q` 8CPU/8GB/1h. Frozen code-manifest
SHA256 `7ee08f8c0ecf49c4a5c67529d43b50b9e976e5e9204451b846266f7510d22557`;
protocol and ledger are in the named results directory. Both freeze the
same expanded60 AE, train canonical h1-k8 propagators on IDs0..59/source,
500frames, seed123, 60passes/110,520updates, with matched 5,634 parameters,
initial weights, and training order. The only feature contrast appends the
observed frozen-AE frame0 latent z0 (2D, train-only standardized) versus
zeros2 to the prior mean16 static context; this does not increase the AE
bottleneck or use future observations. Prefix20/36,840-update checkpoints
diagnose duration; terminal60 is primary. Coordinate validation is diagnostic,
not a checkpoint selector; development80..119/source physical p/spans
h100/150/200 are postfit, frozen AE reconstruction reused, final>=120
untouched. No p/strain/T/source/time input or response supervision.
Independent `diagnostic/receipt.json` verified checkpoint/cache hashes,
same initialization/order, train-only z0 statistics and old16 context
statistics, exact physical truth, and all24 source/horizon/checkpoint
summaries/counts/spans to≤4.44e−16. H200 primary terminal60 autonomous
p R² node/stiffness is initial-z0 .270262/−.088469 versus zero-pad
.661606/−.106917, all40/40; diagnostic prefix20 is
.305314/.109302 versus .809874/.103919, all40/40. Frozen AE
reconstruction remains separately .842910/.548581 (40/40).
Training20→60passes lowers h200 p R² in both sources and both arms;
the small terminal stiffness aggregate advantage of z0 comes with much
worse node performance and worse median stiffness absolute error
(.18329 versus .15035). This single seed gives no useful overall gain
or general architecture conclusion; the prefix is not a selected winner,
and historical context16 is not parameter matched. No final test or seed SD.

Decoded-position fine-tune `mixed200_reduced_decoded_position_finetune`
completed as job4813787 (PBS exit0), shared `mendels_q`
8CPU/8GB/2h; frozen code-manifest SHA256
`dc5f4cc79148290bc0282be10846c0f90b4269608d46c84b2700cd54e40b9383`.
It freezes expanded60 AE SHA256 `20b4d8103fe4b843e4d6100280bb41e457483e7dc34d143bd50e4e64174280b1`
and warm-starts the existing prop20 SHA256
`8bc6180d414436c5e5b9f93e5877fd9663c9b3433505f74e742984f9631b967a`
(h200 autonomous node/stiffness .745376/.306052, 40/40), retaining its
40-network train-only statistics without refitting. On all60 IDs/source,
seed123, true frames0/1 only, the exact prior full200 normalized decoded-
position objective evaluates prediction-only frames20/50/100/150/200;
batch8, fresh Adam1e−4/wd1e−5/clip1, 200passes/3,000updates.
First-actual-batch loss/gradient parity gate passed: losses agree exactly,
all propagator gradients satisfy the declared elementwise tolerance, and
frozen-AE parameter gradients are absent. Prefix1,000 is
diagnostic with optimizer live; terminal3,000 is primary. There are21
coordinate-validation diagnostics, no checkpoint selection. The fit completed
200passes/3,000updates with optimizer state continued after the prefix.
Frozen AE, warm-start physical summaries, and all three saved checkpoint
SHA256s match their receipts. Independent per-network recomputation of all24
source/horizon/mode summaries, valid counts, MAE and axial/transverse spans
agrees to≤6.66e−16. At h200, primary terminal autonomous p R² is node
−.470428/stiffness −.147396 (40/40 each), versus warm-start
.745376/.306052 and diagnostic prefix1,000 .703159/.117862
(all40/40). Terminal h200 axial/transverse span MAE is node
.000632/.000555, stiffness .000992/.000920 (40/40 each).
This decoded-position fine-tune did not improve the declared autonomous
response objective, and the diagnostic prefix is not a selected winner.
The full postfit development80..119/source h100/150/200 p/MAE/count/span
rows are in the run artifacts;
AE reconstruction is reused separately (.842910/.548581 at h200,
40/40), final>=120 untouched. No response/strain/T/source/time input or
loss. This single warm-start changes objective, train coverage, and
optimizer state together, so no one-factor causal claim or seed SD.

Matched reference-edge-information study `mixed200_reference_edge_context`
was submitted as k-aware job4813332 and k-masked control job4813334,
shared `mendels_q` 8CPU/16GB/36h; frozen code-manifest SHA256
`f564e5bf3337877f463b3d1df2c36f6104f0f72487c9c0143415f56a8e25307c`.
Both seed123 arms warm-start the same baseline2D AE, use original20/source
IDs and500frames, fixed baseline normalizers, and add an identical
zero-initialized residual static reference-edge message to the reference16
MP encoder. Only the new message's normalized per-edge K differs: actual
K versus K masked to its training mean; both retain the old mean-K context.
AE fitting is30passes/18,750updates at3e−5; each terminal AE then feeds
a fresh matched h1-k8 propagator for60passes/36,840updates. AE and prop
terminal checkpoints are predeclared primary; coordinate-best is diagnostic.
Development80..119 AE reconstruction/autonomous physical p/spans at
h100/150/200 are postfit only; final>=120 untouched. No response input,
loss or selection. Both jobs were verified PBS running at20:30UTC;
both first real train-batch32 gates subsequently passed: baseline versus
zero-residual augmented output max abs difference0 in each arm; peak RSS
k-aware4,400,488KiB and K-masked4,404,568KiB below14GiB limit
(14,680,064KiB). Single-batch timings are recorded in each arm's
`first_batch_resource_receipt.json` and do not establish a speed advantage.
Both jobs completed PBS exit0. Their AE and propagator checkpoint SHA256s
match fit receipts; saved pair receipt confirms identical initial parameters,
training order and optimizer steps across arms. Per-network recomputation of
all24 AE/rollout source-horizon summaries, MAE, valid counts and axial/
transverse spans agrees to≤2.22e−16. At h200, AE reconstruction p R²
node/stiffness is K-aware .645423/.240502 versus K-masked
.654142/.247425 (39/40 valid in all four cases). Autonomous rollout is
K-aware .786288 (38/40)/−.272324 (37/40), versus K-masked .765536
(39/40)/−.004470 (34/40). The unequal valid sets limit direct comparison;
on the common h200 stiffness rollout mask (34/40), aware/masked R² is
−.227359/−.004470, still with one seed. Neither arm establishes improved
stiffness autonomous response. Source-wise h100/150/200 MAE, counts and fitted spans
are in the run artifacts. One model seed, no SD; toy static distinguishability
alone is not evidence of real-network improvement.

Two additional terminal-primary propagator-seed pilots
`mixed200_reduced_prop_terminal_seeds` were accepted as jobs4812284
(seed456) and4812285 (seed789), shared `mendels_q` 8CPU/16GB/36h.
The same frozen AEseed123, exact original20/source cached data, canonical
h1-k8 training and 60passes/36,840updates are retained; only propagator
initialization/order seeds vary. Terminal pass59 is predeclared primary,
with physical-coordinate and heldout-k8 latent validation-selected
checkpoints as secondary diagnostics; no p/strain training or selection.
Original development80..119 physical p/spans/counts at h100/150/200 will
be reported per seed, plus descriptive three-propagator-seed mean/SD including
the exploratory seed123 terminal pilot. This is not end-to-end AE-seed
replication or untouched confirmation; final>=120 remains reserved.
Frozen code-manifest SHA256
`86a8d077690af3cc97165a6b10d4a779cf96a2c8c540ca894c64e667a4207670`;
terminal checkpoints saved for both new seeds (SHA256 seed456
`52947a8caccba283b86dc62356732c010ac60253fb17213a25f3f2e779022ee1`,
seed789 `7ba2c5da1db01c7b6b5116967866cf5d61e80be13fe6e78ca7a80cff1b251111`).
Independent recomputation from per-network rows agrees with source summaries
at h100/150/200. Terminal-primary autonomous p R² node/stiffness at h100:
seed123 .149018/−.022775 (40/40,35/40), seed456 −.016886/.004629
(40/40,36/40), seed789 .120999/−.043395 (40/40,35/40); at h150:
seed123 .650673/−.068155, seed456 .589021/.021402, seed789
.649372/−.067228 (node40/40 and stiffness39/40 each); at h200:
seed123 .824200/.199857, seed456 .725459/.205559, seed789
.808362/.170846 (40/40 each). Descriptive h200 mean±sample SD over the
three propagator seeds is node .786007±.053031, stiffness .192087±.018615,
with fixed AEseed123; AE reconstruction remains separately .752773/.444080
(40/40 each). Seed456 h200 node axial/transverse span MAE
.000637/.000552, stiffness .001158/.000850; seed789 node
.000620/.000532, stiffness .001344/.000920 (40/40 each). All h100/150
span errors and per-network positions are in the saved artifacts.
Both new-seed jobs completed successfully; seed789 PBS exit0 and completed
receipt report 706.2s wall, with terminal SHA matching its fit receipt.
No development-p-best seed or checkpoint will be selected.

Terminal-horizon comparison `mixed200_reduced_terminal_horizons` completed:
k8 job4812383, k32 job4812384, k100 job4812385 on shared `mendels_q`
(each8CPU/16GB/36h); code-manifest SHA256
`3dee5f3efc898fadf4e27757fbd5ca5ae1b6e6923f31e63040c85e2db704cab2`.
All use the same frozen baseline 2D AE/cache/split, canonical deltaMLP64,
seed123, starts1..399 (15,960/pass), 60passes×499=29,940 updates,
Adam1e−4/weight decay1e−5/clip1; only the prediction-only free-run latent
loss horizon changes (8/32/100). Recorded initial-state and training-order
hashes match exactly across the three arms. Exact true frames0/1 seed rollout;
terminal pass59 is predeclared, coordinate validation diagnostic only. All
three completed receipts/checkpoint SHA256s are in run artifacts; independent
per-network recomputation agrees with source summaries at h100/150/200.
Autonomous physical p R² node/stiffness for k8: h100 .080228/−.042481
(40/40,36/40), h150 .632936/−.081136 (40/40,39/40), h200
.781210/.172813 (40/40 each); for k32: h100 .035266/−.096275
(40/40,35/40), h150 .619719/−.333532 (40/40,39/40), h200
.787940/.160672 (40/40 each); for k100: h100 −.014811/−.011992
(40/40,37/40), h150 .596530/−.328281 (40/40,39/40), h200
.755700/.150752 (40/40 each). H200 axial/transverse span MAE
node/stiffness: k8 .000544/.000570 and .001239/.000871; k32
.000736/.000686 and .001139/.000938; k100 .000730/.000556 and
.001089/.001165 (40/40 each). Separate frozen-AE reconstruction remains
.752773/.444080 at h200 (40/40). Longer prediction-loss horizons did not
improve stiffness h200 over matched k8 in this single-seed pilot; no seed SD.
The new k8 control has fewer starts/updates and explicit reseeding, so it is
not bit-exact to historical k8. No p/strain training or selection;
final>=120 untouched.

Frozen full-frame reuse diagnostic `mixed200_reduced_fullframe_reuse` job4812234
completed on shared `mendels_q` 8CPU/16GB/24h; code-manifest SHA256
`f10d795ef38166000b856cebdfbcdfaea938cfcc7fa8db71ad73671498453672`.
No training or response selection. The historical full-1500-frame 20/source
AE+propagator is evaluated on current development80..119/source; the
40/source full-frame AE is evaluated only on clean development100..119/source,
excluding its training IDs80..99. Matched IDs100..119 compare both frozen
full-frame AEs with current reduced-T baseline, physical q.1 fixed-boundary
OLS p/spans/counts at h100/150/200. This rerun seeds rollout with observed
frames0,1 and predicts2..200; archived full-frame rollout had encoded only
frame0, so its old numbers are not directly seed-matched. Different historical
train IDs and temperature coverage also prevent a causal training-count claim.
Final>=120 untouched; one model seed, no SD.
Job4812234 completed with PBS exit0; all cohort/mode source/horizon metrics
were independently recomputed from per-network rows (agreement≤1e−12).
At h200 on current development80..119 (40/source), full-frame20 AE
node/stiffness p R² .496385/.358747 and its true0/1-seeded autonomous
.727372/.191127, all40/40 valid. On clean matched100..119 (20/source):
full-frame20 AE .598087/.315861, autonomous .671080/.191319;
full-frame40 AE .747393/.511224; current reduced-T baseline AE
.719593/.426975, autonomous .823829/−.095370, all20/20 valid.
The full-frame40 model has no propagator in this comparison. These frozen
reuses show positive stiffness autonomy for the older full-frame20 model
under the same two-frame seed, but recipes differ in train IDs, frame count
and temperature coverage, so they do not identify which factor matters.
All h100/150 fitted spans, position errors and counts remain in saved
artifacts; no training or final-test use, one model seed.

Frozen-cache predictability diagnostic (no p/development labels), receipt
`notebooks/results/mixed200_reduced_prop_focus/predictability_audit/receipt.json`:
on validation60..79, train-mean-relative latent-increment R² for z-only
lag20 is node .029/stiffness .028 and lag100 .222/.123; adding mean context
did not help stiffness. These are not heldout-centered R² or physical-response
scores, and initial-to-frame200 prediction was negative. This motivates
long-horizon testing but does not establish an information bottleneck.
Separate validation-only train-mean latent time-template diagnostic
(`predictability_audit/latent_time_template.json`), h200 all20/20 per
source: stiffness autonomous frozen h1-k8 p R² −.2666, unanchored template
−.3879, observed-z1-anchored template −.2168, observed AE reconstruction
0.5941. Node corresponding 0.6272/0.0276/0.5167/0.5531. Time-indexed
templates use no p/dev/final
fitting and are diagnostics, not autonomous models; modest anchored-template
stiffness improvement does not recover physical response and loses node skill.

### Mixed-T lower-half AE control — submitted 2026-10-15

`notebooks/results/mixed200_lowhalf_ae/`: two raw-target, canonical 2D AE
cells, seed123, training frames0–200 or0–499. Lower-temperature training
uses20 networks/source at0.1/1/5K (7/7/6), retaining all10 lower-T IDs from
the existing all-T20 training split and replacing its10 higher-T IDs from
metadata-only pool0–59; exact IDs/hash in `split.json`. Only13 lower-T
validation IDs60–79/source select checkpoints; development80–119 retains
all40/source (lower19, higher21), with separate all/half/per-T postfit p-ratio
R², MAE and valid/total counts at stated horizons. Final>=120 untouched.
Frozen AE-only runner and physical estimator are reused unchanged by hash;
no denoising, propagator, response supervision or selection. Existing all-T
raw H200/H499 jobs4797733[] are the baselines on identical development IDs,
to be regrouped from saved positions after completion. Validation composition
also differs, so this compares complete recipes, not training-temperature
exposure alone. Independent split/adapter/packaging audit and focused import
check passed. Array4797749[] accepted via zeus; both tasks running at launch,
`mendels_q`, 8CPU16GB shared each,36h wall, cap2. Ledger records source,
split, data and frozen-code hashes. Results pending; completion requires both
`temperature_groups_completed=true` and grouped summary artifacts.

Both cells subsequently completed. At development h200, H499 AE time-fit
p-ratio R² is node .486 (38/40 valid) and stiffness .040 (37/40); H200 is
node −.364 (25/40) and stiffness −.010 (33/40). Seed123 only, so no seed SD.
These differ in selected training IDs and validation composition from the
all-temperature control; they do not isolate temperature exposure alone.

### Mixed-T 200-MD AE duration/target comparison — submitted 2026-10-15

`notebooks/results/mixed200_ae_denoise/`: 2D canonical AE only, four cells:
training frames0–200 or0–499 × raw displacement or centered 9-frame local-mean
target, seed123,20 mixed-T networks/source. Same nested train IDs as the
count/horizon study; validation60–79, development80–119, final>=120 untouched.
Raw observed frames and edges feed every encoder. Mean targets are clipped to
the training prefix and exactly zero at frame0; train-only raw normalizers,
one arm-specific warmup plus60 uniform epochs, own-target coordinate-validation
selection. The epoch budget is matched, not the gradient-update count. No
response, strain, temperature or source-label input/loss/selection; no
propagator. Evaluate observed-frame AE reconstruction through frame200 for all
cells with the established physical time-OLS p-ratio at h10/20/50/100/150/200
and endpoint p separately, retaining source-wise valid/total counts and saved
physical true/predicted positions. Independent full500-frame continuity audit
passed before local averaging; focused tests2/2 passed. Frozen code/protocol,
split/cache hashes, and exact job identity are in `job_ledger.json`.
Array4797733[] accepted via zeus on `mendels_q`, 8CPU/16GB shared per task,
36h wall, at most3 concurrent; first three running, fourth queued at launch.
Results pending; no training smoke or collector was run at submission.

Related latent-information probe, frozen jobs4797646[0]/[1]: a supervised
postfit source-specific affine readout from initial geometry, frame1, or
observed trajectory slopes is diagnostic only, not autonomous prediction.
For the central20/H100 cell, development R² was node .497/.447/.193 and
stiffness .025/.007/.256 respectively (39/40 valid/source); the slope feature
uses observed frames beyond that cell's training prefix. Full source/horizon
rows and provenance remain in `notebooks/results/mixed200_horizon_count/latent_diagnostic_v1/`;
no readout was used to
choose the new AE checkpoints.

### Mixed-T 200-MD count/horizon investigation — submitted 2026-10-15

`notebooks/results/mixed200_horizon_count/`: nested temperature-balanced
10/20/40 networks per family, AE+deltaMLP training through frame50/100/200
(inclusive51/101/201 frames), all autonomous forecasts frame0→200 (40,000MD).
Two mixed-T sources only; train pool0–59, fixed validation60–79 and exposed
held-out development80–119/source; final120–199 untouched. Metadata-only split
seed20261015 covers all six temperatures at every count, unlike old IDs0–19
which omitted30K. Exact IDs, recipes and hashes frozen in split.json/code_v1.
Nine2D cells atseed123; central20/H100 also seeds456/786 plus4Dseed123 control.
Same uniform coordinate-loss AE and one-step delta loss, same epoch budgets;
this is not an equal-gradient-update comparison. Normalizers and validation
use only the training prefix; no p/strain/T/source-label input or selection.

Separate reconstruction, teacher-forced one-step and autonomous positions at
h10/20/50/75/100/150/200. Primary p: separate time-OLS intercept fits of x/y
strains over0..h, minus slope ratio, original fixedq.1 node groups, each path's
own frame0 spans, >=8 finite frames and fitted axial span>=.001. Report
truth/prediction/paired valid counts; endpoint p is separate. Prefix-vs-full
truth diagnostics test estimator maturity, not improved forecast accuracy.
Old checkpoint rescoring on the same40/source is saved separately: h200
time-fit AE/rollout node .25373/.16191 (36/40,39/40), stiffness −.01335/−.02330
(37/40,39/40). At h50 old autonomous fitted p has only1/40 and0/40 valid;
do not interpret tiny-subset R². Old split differs from the new matched matrix.

Array4797415[] submitted via zeus,4 concurrent,8CPU16GB/task,mendels_q,
free:shared,8h wall; collector4797417 afterany of full array. Initial collector
dependency syntax afteranyarray was rejected; collector-only retry recorded,
no duplicate array or running-snapshot changes. Split/config/metric/collector
checks and independent code audit passed, no training smoke. Training/results
pending; ledger retains exact job identities, hashes and submission recovery.

2026-10-15 divide-and-conquer follow-up: user raised array concurrency to10;
scheduler change is recorded in job_ledger.json without modifying code_v1.
Five completed cells (2Dseed123,10/source H50/H100/H200 and20/source H50/H100)
revealed an endpoint-summary defect: `frames.mode` accessed a pandas method,
not the mode column. Corrected editable evaluate.py; running frozen source and
checkpoints unchanged. `diagnostics_v1/endpoint_repair/` recomputes summaries
from saved prediction rows; a regression check verifies40 endpoint rows and
exact rowwise R². Repair job4797637 runs after the original array to include
all completed cells. Original erroneous summaries remain as provenance.
For20/H100 at evaluation200, endpoint AE/rollout R² node−.00276/−.00111 and
stiffness−.03567/−.04187,40/40 each. Across these five cells, all three modes
have0/40 valid fitted predictions per source at200 (truth39/40); predicted
axial deformation is below the declared threshold, so primary fitted R² is
undefined, not zero. This already implicates reconstruction, not only drift.
Separate frozen latent diagnostics are scoped to10/H200 and20/H100: initial,
frame1 and observed-trajectory latent slopes vs true p0–200, every coordinate;
source-specific affine probes fit only those models' training networks and
evaluate80–119. These are supervised post-fit readouts, not autonomous
predictions; slope features use observed future frames. No retraining or
response-selected checkpoints. Probe artifacts: `latent_diagnostic_v1/`.
Two-cell post-fit array4797646[] submitted,8CPU16GB shared/task; no probe
results yet. Initial SSH failure preceded acceptance, verified before retry;
exact submission provenance and checkpoint hashes remain in its ledger.

### Paper-facing notebooks — 2026-10-15

Curated existing evidence in `notebooks/latent_space/paper/01`–`04` (see that
folder's README). No new training, simulations, selection or final-test access;
original notebooks and frozen run artifacts unchanged. All14 code cells execute,
with9 inline figures and no error outputs. Exact sources/estimators remain in
the notebook cells and run recipes; no competing notebook-generation scripts.

Low-T200MD one/source (`mini_temperature200_lowt_one`): all3 seeds retained;
seed456 is the previously selected display example, node association is not
seed-stable. Low-T20/source (`mini_temperature200_frames500/joint_low`,123):
frame499 endpoint AE/rollout R² node .954697/.957321, stiffness .935150/.801898,
80/80 each. Mixed-only1000MD (`mini_temperature1000_mixed_only`,123):
frames30–199 strain-fit AE/rollout R² node .904837/.919994, stiffness
.634639/.460448,80/80 each. The separate weak200MD result is explicit; no
matched simple-GNN comparison was found, so no GNN superiority claim is made.

Fixed-K node40 (`mini_temperature200_ae40_node_fixedk40`,AE40seed123): final
completion receipt confirms1350/1350 new designs and1840/1840 pooled conditions
valid. Along-path target |Δp| beats uniform-control median53/60 signed edits
on new30 (both signs25/30),69/80 pooled40 (both33/40). Pooled40 includes the
inspected10; opposite signs are paired, not independent networks. Observed
trajectory sensitivities guide physical node edits; magnitude superiority is
not directional p control or autonomous frame-zero engineering.

Research objective: compact shared mechanical-response coordinates and reliable
source-wise rollouts, including noisy-LJ and mixed-T transfer. Initial response
prediction, deformation reconstruction, and causal rollout are separate claims.
Latent dimension is open: explicitly compare 2D and 4D rather than assuming 4D.

## Read before choosing experiments

- `latent_matched_study_log.md`: current controlled studies, recipes, source-wise results, confounds, and scheduling changes.
- `06b_experiment_log.md`: historical mixed-T successes and current reconstruction attempts. Historical 0.901 mixed-T rollout used a 4D all-four AE but Reid + low-T-only delta propagator. Original checkpoint/full recipe unavailable; recent reconstructions are not exact replays.
- `07b_experiment_log.md`: historical source-wise dynamics/AE ablations, including positive mixed-T results and invalidated experiments. Read before re-testing an old idea.
- `latent_simulator_research_audit.md`: claim boundaries, historical evidence, and research gaps.

## Current machine-readable results

Paths below are relative to `notebooks/results/`.

| Study | Status at index update | Results / ledger | Key use |
|---|---|---|---|
| Matched representation screen | Complete | `latent_matched_study/` | Dimensions 2/4/6/8, shared vs separate AEs, three seeds |
| Matched dynamics and transfer | Complete | `latent_matched_rollouts/` | Frozen 8D AE; source-wise rollout failures and successes |
| AE-unseen mixed-T | 27 rollouts complete | `latent_no_mixed/sourcewise_aggregate.csv` | Excluding mixed-T from AE and propagator did not recover its rollout |
| CPU timing | Complete | `latent_full_ae_benchmark/multinode_summary.json` | Eight threads fastest observed full-data AE setting; shared-node timing can differ |
| In-memory normalization | Passed all 160,400 frames | `in_memory_normalization_audit/*.json` | Retain raw files with audited in-memory normalization |
| Motion baselines and drift | Nine complete | `latent_science_followup/diagnostics_aggregate.csv` | Learned acceleration beats LJ extrapolation; teacher forcing improves mixed-T |
| Low-data AE and probes | Six complete | `latent_science_followup/probes_aggregate.csv` | Separate 29-network/source calibration; initial information does not imply reconstruction |
| Matched horizon and AE update budget | Eighteen complete | `latent_controlled_followup/{stability,reconstruction,probes}_aggregate.csv` | Longer horizon/repeated samples did not solve all-source rollout/reconstruction |
| 06b reconstruction and dimensionality | Ten runs complete | `06b_4d_reconstruction/jobs.jsonl`, `d{dimension}_s{seed}/` | 2D mixed-T rollout 0.904 ± 0.012; 4D not necessary; LJ unresolved |

## Interpretation and operation

Read per-run `recipe.json` and `completed.json` before interpreting aggregates.
Job ledgers may include cancelled jobs and replacements: count completed run
directories, not submission lines. Preserve seed SD and source-wise valid/total
counts; do not treat repeated fixed-AE controls as independent AE seeds.

Use `mendels_q` and shared single-node placement; no explicit host pinning.
Run broader controlled matrices when justified, save all outcomes, and avoid
repeating resolved questions without identifying the new factor. Keep reserved
final-test data untouched during selection. Do not claim missing historical
artifacts have been exactly reproduced.

## Current working baseline

Reconstructed 06b 2D AE-all4 / delta-propagator-Reid+low-T gives validation
rollout R² 0.814/0.947/0.904 for Reid/low-T/mixed-T over five seeds. Preserve
it when adding LJ. This is propagator transfer, not AE-unseen mixed-T transfer.
LJ AE response reconstruction and rollout remain poor. Exact historical replay
is still unavailable, but strong mixed-T behavior is recovered on the current
validation split. See latest 06b log entry before proposing more experiments.

## Completed AE-exposure test

`06b_ae_mixed_ablation/`: five completed 2D excludes-mixed-T AE runs paired with the five
completed successful 2D includes-mixed-T baselines. Propagator always trains
only on Reid + low-T. Mixed-T is loaded only after model selection; source-wise
AE/rollout and paired contrasts confirm successful exclusion (mixed-T endpoint rollout
R² 0.868 ± 0.033) versus inclusion (0.904 ± 0.012). See 06b log for sample-budget and RNG
qualifications. AE exposure is not necessary for strong endpoint transfer in this recipe;
early-time performance and noisy-LJ remain unresolved.

## Active priority: repair noisy-LJ AE before dynamics

User explicitly requires adequate LJ reconstruction first. The successful
mixed-T-unseen AE's LJ frame-100 response R² is -0.011 ± 0.342; it is not fixed.
`lj_ae_repair/`: 40 AE-only runs, eight supported recipes × five seeds, covering
longer training, equal-source objective/selection, response-aware checkpoint
selection, width, 2D/4D, and LJ edge information. Mixed-T remains unavailable
until after fitting/selection. Full matrix and comparison qualifications are
in the latest 06b log entry. Preserve the successful transfer baselines and
advance to LJ propagator supervision only after representation evidence.

Automatic collection job `4670235.zeus-master` waits with `afterany` dependencies
on all 40 AE-study jobs. It writes aggregates, incomplete-run status and
`lj_ae_repair/review_packet.md`, plus a collection entry in the 06b log. This
schedules result collection even if some runs fail; it does not reopen the
assistant conversation or launch further training autonomously.

Partial AE review: 28/40 completed; three full five-seed recipes still have weak LJ response reconstruction (best of these: 0.210 ± 0.285). Saved `lj_ae_repair/prediction_diagnostics*` quantify bias, correlation, response spread and relative strain errors at all six frames. See latest 06b log. Strain-aware training is the next hypothesis; no LJ dynamics launched.

## Dynamics-only requirement and matched 6D/8D capacity study

User clarified the project-wide scientific requirement: learn from network
states/trajectories and structure, never add p-ratio, strain, or expert-derived
supervision. Expert observables remain post-training diagnostics, not training
inputs, objectives, or checkpoint/model-selection criteria. This supersedes the
previous proposed strain-aware objective; no such objective was implemented.
Historical response-selected AE and propagator runs remain recorded, but are
not compliant evidence of fully observable-blind learning. Future propagator
baselines also need state/trajectory-based selection.

New AE capacity matrix: dimension6 and dimension8, each seeds
3456456/123/456/786/2026. Matched against equal_source (2D) and dimension4:
width96, 32 tokens, four stored edge channels, normalized displacement input
and target, equal-source/graph MSE, worst-source validation reconstruction
checkpoint, 40 epochs/patience8, batch32, lr1e-4, weight decay1e-5, frames0–100,
20 train/20 validation each Reid/low-T/LJ. Mixed-T excluded until post-fit
validation; final test untouched. Disable the diagnostic per-epoch p-ratio
callback; it never selected checkpoints in the matched 2D/4D controls.
No additional expert features or LJ edge augmentation. No propagator training.
Prior 8D evidence used different width/edges/splits/source exposure and cannot
substitute for this matched comparison. Dimensional capacity remains a hypothesis.

Recipes/results/job ledger: `notebooks/results/lj_ae_capacity/`; frozen source
and hashes in `code_v1`. Runner/submitter/collector:
`scripts/{run,submit,aggregate}_lj_ae_capacity.py`. Configuration assertions
passed for all ten variants/seeds; shared mendels_q, 8 CPUs/32GB, no host pins.
Existing and new collectors rank only state reconstruction among eligible
non-response-selected recipes; p-ratio/strain tables remain diagnostic only.

Architecture research and overnight expansion delegated to Terra (`terra_shared_ae`) at user request. Durable instructions and primary-source hypotheses: `docs/past_experiments/research/shared_dynamics_architecture_brief.md`. Priorities: nonlinear neighbor message passing, pooling/capacity controls, followed conditionally by learned temporal state and rollout robustness. Broad queued AE experiments authorized after smoke checks; submission/results will be recorded by the executing agent.

Deeper architecture audit: `docs/past_experiments/research/shared_dynamics_deeper_audit.md`. Saved history diagnostics suggest LJ training error is also high (~0.30 normalized MSE vs ~0.33 validation); no irreducible-noise claim. Identified nonzero-mean standardized-edge reversal inconsistency in frozen model; algebraic check `scripts/audit_ae_edge_reversal.py`, downstream impact pending. Terra notified to isolate correction from architecture changes. Proposed encoder-vs-decoder latent optimization, latent-use controls, and predictive temporal objectives without expert supervision.

Consolidated execution plan: `docs/past_experiments/research/shared_dynamics_execution_plan.md`, assigned to Terra at user request. Stages A–F cover correctness controls, information-bottleneck diagnostics, broad spatial architectures, temporal representations/history, source interference and rollout robustness. Early independent work can queue after smoke checks; later stages depend on recorded state-based evidence.

## Completed AE collection and pipeline audit — 2026-09-07

All40 lj_ae_repair and all10 lj_ae_capacity runs completed; aggregates refreshed.
Matched LJ endpoint reconstruction diagnostic R² mean±SD: D2 -.202±1.435,
D4 .092±.235, D6 -.089±.391, D8 -.170±.620; five seeds and20/20 valid each.
Position MSE remains approximately8–9e-6. Full source-wise coordinate and
response summary: lj_ae_capacity/matched_dimension_summary.csv. More dimensions
alone have not resolved this recipe; no conclusion of dimensional impossibility.
All use historical uncorrected edge orientation; 6/8 disable diagnostic callback
while2/4 had callback without response-based selection. Expert metrics are
post-fit diagnostics only, not model-selection criteria.

Pipeline audit saved at docs/past_experiments/research/latent_pipeline_audit.md. Default cache
configuration matching is now enabled and regression-tested; current study
force-training means stale reuse does not explain its outcomes. Targeted active
pipeline suite:17 passed plus6 subtests, including batch-vs-single parity,
normalization inversion and future-data independence at fixed latent. Three
separate legacy simulator tests failed on stale argument signatures; recorded
rather than hidden. Edge-reversal corrected controls and architecture study
remain delegated to Terra, with smoke failures and retries preserved.

User reports working LJ AE elsewhere. Historical08/09 comparison saved in docs/past_experiments/research/lj_historical_positive_control.md:08 LJ R2 .6296 on30 vs .4681 on110;09 .468 on110 under ordinary reconstruction selection. Recent6D differs materially in data budget,width,decoder tokens,objective,edges and evaluation split; it was not a positive-control replay. Exact user example requested; checkpoint not found in current08/09 results directory inventory.

## Notebook08-inspired sweep and approved reserve migration

User approved moving30 reserved LJ networks into training. New authoritative
reserve manifest: notebooks/results/lj_ae_08_bridge/split_manifest.json; preserves
original historical manifest/hash and exact moved IDs. Training30/30/60 for
Reid/lowT/LJ, validation20 each; LJ reserve120 instead of150. Cross-source
node-labelled topology overlap checked; no other reserved IDs needed exclusion.
Never evaluate the former150 LJ reserve as an untouched final test after this
study. Mixed-T remains excluded fitting/selection.

40 runs: near08 anchor (D6,width192,tokens46,150frames) and isolated variants
D2,D4,D8,width128,tokens32,101frames,source_mean, each five seeds
3456456/123/456/786/2026. Anchor uses mean objective,50epochs/patience8,batch32,
lr1e-4,wd1e-5,5edge channels plus historical LJ distance3 augmentation.
All select ordinary validation reconstruction, no response callback. Historical
frozen model orientation retained to isolate recipe; corrected architectures
run separately under Terra. Not exact08 replay: seeds,validation split and
selection differ. Frame150 diagnostics extrapolate one beyond150frames0–149;
frame149 included explicitly. Broader evaluation5/10/25/50/75/100/125/149/150.

Eight expanded recipes passed assertions. Scripts run/submit/aggregate_lj_ae_08_bridge.py;
frozen code_v1/hashes,intended matrix,recipes and job ledger under lj_ae_08_bridge.
Submitter has an exclusive lock to prevent overlapping launcher duplicates.
Shared mendels_q8CPU32GB24h, no host pins. Collector afterany records incompletes.

## Near08 sweep submission complete

All40 intended variant/seed cells submitted. Earliest jobs show successful
training with30/30/60 trajectories and4500/4500/9000 training frames for the
150-frame recipes. Interruption stranded one accepted job outside the ledger:
tokens32 seed123 original4670689, recovered via recipe.json. Duplicate4670700
terminated on FileExistsError without overwriting/training; qdel found it already
terminal. Both attempts preserved in jobs/recovered_jobs and job logs. Collector
dependencies include original4670689, so it cannot collect before that run ends.
Submission now checks existing recipe records on resume as well as holding a
launcher lock. Matrix aggregation counts completed run directories, not attempts.
Exact collector ID and dependencies: lj_ae_08_bridge/collection_job.json.

Memory request update: future ordinary attention-AE jobs in lj_ae_08_bridge.pbs, lj_ae_capacity.pbs and lj_ae_repair.pbs now request16GB instead of32GB, retaining8CPUs/shared placement. User authorized resource reduction. Evidence: lj_ae_08_bridge/resource_snapshot.json (median6.7GiB,max7.2GiB observed during training; full validation peak not established). Current running allocations unchanged. Message-passing/optimization diagnostics keep their separate allocation until measured.

## New downstream network-design experiment

notebooks/network_design/01_latent_guided_stiffness_design.ipynb plus design.py,
run.py and shared8CPU16GB run.pbs. New reconstruction-selected2D AE trains
Reid/lowT20each with20validation each; no response labels enter AE training.
Source-specific downstream calibration first10validation networks, design pool
remaining10, selecting3high-response examples. FreezeAE; bounded log-stiffness
edits±.25, fixedgeometry/topology, zeros unchanged; opposite and5matched-norm
random controls. Current example defaultsReid. Not a replay of06; calibration
and design observations are distinct but both were AE validation, not finaltest.

Finite-difference gradients and bounds/export tests passed (2tests). Notebook
schema/code compilation passed. MetaForge sibling identified (user typed
MetaForce), physicalvalidation integrated via auxetic.run_elastic_simulation.
All locatedLAMMPS binaries currently fail libpng15.so.15 dependency, including
cluster login probe. Physical failures recorded explicitly; no claimed reduction.
Elastic-moduli p-ratio protocol is distinct from frame100 trajectory calibration;
compare each edited graph against its freshly simulated original.


### Network-design execution verification, 2026-09-07

Supersedes the LAMMPS blocker above: project-local pinned LAMMPS2023.8.2.3.1
with mpi4py-mpich3.1.5 runs successfully. Full tiny-training notebook smoke
completed 8/8 Reid physical evaluations; five gradient/export/pipeline tests
passed. Exact recipes, IDs, checkpoint, controls, CSVs and execution log:
`notebooks/results/network_design/smoke_reid_lowT_2d_s786/`.
This is an execution check (1 AE epoch, 2 training networks/source, 3 design
steps), not an efficacy experiment. Reid index2 original elastic p=0.29082325,
saved trajectory frame100=0.22551994 and final=0.22388364; no registry value on
this graph. MetaForge averaged-moduli response and boundary-side displacement
response are different protocols; baseline agreement remains unresolved.
Designed elastic change=-2.4e-7 despite improved latent readout: negative result,
not successful engineering. Calibration/design are validation subdivisions;
final test untouched. Preserved failed attempts include missing config field
in PBS4670942 and two legacy-package import collisions in smoke attempts.
Corrected full 40-epoch/patience8 recipe submitted PBS4670957, seed786,
8CPU16GB mendels_q free:shared; frozen source and hashes in network_design/code_v1,
external MetaForge hashes and job records beside it. Await full results.

### Network-design endpoint baseline audit v3, 2026-09-07

Validation-only endpoint audit complete: v2 PBS4670977 (Reid, maxRSS862808kB)
and PBS4670978 (dePablo low-T,1046364kB); unwrapped-coordinate v3 PBS4670982
(Reid,878196kB) and PBS4670983 (dePablo low-T,1033524kB). Each completed5/5.
Protocol: athermal quasistatic x-compression to the saved final x scale0.9700107,
y stress zero, fixed shear,30 minimization increments, with first/final metrics
only. V3 same-boundary side-ratio MAE/max: Reid0.021912/0.043951; dePablo
low-T0.001931/0.005630. DePablo index191 confirms the material wrapped-coordinate
artifact: wrapped error0.205940 becomes unwrapped error0.000376 (one saved final
node outside the box). Reid retains finite residuals up to0.043951; the original
saved trajectories are finite-rate and this replay is quasistatic, which may
contribute but has not been isolated as their cause. Inputs,
per-index values, box-nu errors and protocol-context elastic means:
`network_design/baseline_audit_v1/terra_endpoint_summary.{json,md}`; raw v3
tables: `network_design/baseline_audit_v1/{reid,depablo_low_temp}/endpoint_compression_v3/`.


### Endpoint network engineering queued, 2026-09-07

Uses the completed 5+5 baseline audit above. Frozen reconstruction-only 2D AE
PBS4670957 is the prerequisite. New helper reproduction PBS4670994 and training
must succeed before Reid PBS4670995 / dePablo PBS4670996 start. Each source uses
10 validation networks for downstream final-response ridge calibration, then
selects 3 high-response networks from the other10. Exact IDs will be written by
the notebook before physics. Labels never update or select the AE. Not finaltest.
150 bounded log-stiffness steps ±0.25, seed786+index; 5 matched random controls,
opposite direction, uniform scaling control and unchanged graph:27 simulations
per source. Validated2D compression, matched final x scale, y stresszero/fixed
shear; initial/final unwrapped response only. Readout validation against the
constant mean is also saved. Source-wise physical differences, random-control
comparisons, negative results and failures collected automatically. Recipes and
job/dependency records: network_design/engineering_endpoint_v1/submission_recipe.json;
frozen source hashes: network_design/code_endpoint_v1/hashes.json.
Pending, no engineering success claimed. Each design job8CPU16GB mendels_q shared.

### Endpoint network engineering completed, 2026-09-07

Exploratory validation-only endpoint engineering completed after AE4670957 and
helper4670994: Reid4670995 and dePablo low-T4670996 each completed3/3 candidates
at seed786. Final first-to-last unwrapped boundary-ratio designed-minus-original
changes: Reid indices2/53/59 = -0.001548/-0.002052/-0.003162, with2/5,3/5,5/5
matched random controls beaten; dePablo low-T indices70/78/96 =
-0.002369/+0.000339/+0.009402, with3/5,2/5,0/5 controls beaten. Uniform-scale
changes are near zero (absolute maximum1.14e-06). Same final endpoint protocol:
2D quasistatic compression to matched x scale, y stresszero, fixed shear,
initial/final unwrapped boundary ratio. One-seed validation subdivisions do not
establish reliable engineering. Exact recipe, code-manifest hash, candidate rows
and result paths: `network_engineering_log.md` and
`network_design/engineering_endpoint_v1/{engineering_summary.json,submission_recipe.json}`.


### User-authorized model simplification matrix — implementation/smoke stage

`reference_simplification_log.md` records prior context failures and the matched
new recipe: per-node reference96/16/8 × latent2/4 × five seeds, each with paired
propagator graph-context16/none on the exact same frozen AE. Reid+lowT20train/
20validation each; mixedT20validation only after both checkpoint selections;
no final test. AE reconstruction and propagator latent-delta loss select models,
no expert-observable selection.30 AE recipes /60 paired dynamics fits, with
eligible existing R96/D2/seed786 AE reuse. New smaller-reference model classes,
correct raw context sizing and bundle reload;10 targeted tests passed. Smoke
jobs4671230/31/32 test baseline and both reduced widths before the full matrix.
Artifacts and hashes: notebooks/results/reference_simplification/. Full status
and results are recorded in the dedicated log, ledger and source-wise collector.

### Source-specific latent direction and engineering follow-up — 2026-09-07

`network_engineering_log.md` records the signed-direction audit, pilot4671363,
and new calibration→selection→optimization dependency chain. Four separate
calibration networks/source compare z0/z1/PC1/ridge2D and both edit signs before
six disjoint design candidates. Four equal-budget optimization arms include
fixed source sign and random directions; first/last physics and finer endpoint
confirmation. Exact556-evaluation plan, frozen code and job ledger:
`network_design/calibrated_direction_v1/`. Exploratory validation, AE frozen,
no final test; no optimized/control-confirmed success claimed yet.

### Local-gradient direction pilot completed — 2026-09-07

Exploratory validation-design pilot PBS4671363 (dePablo low-T index96, seed786)
completed44/44 physical evaluations. Frozen-AE local-gradient versus
finite-difference check relative error0.000170. With equal budgets (four rounds
of four proposals per arm), 60-step endpoint confirmation gave AE-gradient
p0.189101→0.183233 (change -0.005868) and bidirectional random
0.189101→0.187210 (change -0.001891): additional reduction0.003977, 3.10×
random's absolute reduction. The candidate is a validation subdivision and final
test remains untouched; one candidate/seed does not establish reliable
engineering. First/last unwrapped boundary response under 2D quasistatic matched
compression is the physical metric, with p-ratio used only downstream. Full
machine-readable summary and provenance:
`network_design/direction_v1/terra_summary.json`; raw final confirmation:
`network_design/direction_v1/depablo_low_temp_96_s786/summary.csv`.

### Corrected full-span simplification sweep submitted — 2026-09-07

All three code_v2 smoke jobs4671316/17/18 passed, including both context modes
and saved-bundle reload.23 targeted/regression tests passed. Explicit full
configuration check covers AE frames0–199 and all199 propagator transitions.
The corrected30 AE /60 paired-propagator recipe matrix is now fully submitted,
with afterany collector4671446. All use mendels_q8CPU16GB shared, no host pins.
Seeds3456456/123/456/786/2026 × retained reference96/16/8 × latent2/4.
No reuse of the101-prefix engineering AE; all matched full-span AEs train fresh.
Exact jobs/dependencies: `reference_simplification/jobs.jsonl` (code_v2 non-smoke).
Preserve code_v1 cancellations and earlier smoke results as separate attempts.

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

### Geometry plus stiffness target -0.1 — implementation and smoke stage

`network_engineering_log.md` records the matched18-cell continuation matrix:
Reid2/53/59 + low-T70/78/96 × stiffness / positions / joint, same best prior
stiffness starts, frozenAE, validated differentiable physical/reference geometry.
Fixed box/topology/measurement boundaries; updated rest lengths; physical-only
edit acceptance and60/120-increment target confirmations. Four candidate processes
per8CPU shared job. Geometry checks passed; smoke runs precede full submission.
Artifacts `network_design/geometry_target_v1/` and `geometry_smoke_v1/`.

### Geometry target matrix and simplification sweep — 2026-09-07

18 geometry/stiffness jobs submitted with afterany collector4672383; early Reid53
stiffness and joint designs independently confirmed below-0.1. Exact job IDs and
provenance: network_engineering_log.md and network_design/geometry_target_v1/.
Remaining engineering outcomes pending; do not claim cross-network target success.

Reduced-reference code_v2: all30AE/60propagators complete across five seeds,
270 source rows,100/100 evaluations per source/config (20 unique networks).
Collector failure repaired and preserved. See reference_simplification_log.md and
reference_simplification/collection_code_v2/. Removing16D graph context hurts
every paired source/seed coordinate comparison; retain it. Per-node8D or16D
reference with4D latent has near-baseline endpoint rollout MSE across sources,
whereas2D with narrow reference costs about15–16% on low-T. No formal equivalence
or speedup established; no LJ or final test here. Mixed-T was unseen in both fits.
Keep96-reference/2D-latent control and investigate8-reference/4D-latent across full
trajectories before a default change. Expert response metrics remain post-fit only.

### LJ evidence reviewed for16D node-reference continuation — 2026-09-07

User prefers16D node reference and accepts a modest low-T loss. Keep16D graph
context; latent2/4/6/8 remains an empirical question. Completed bridge40/40 does
not establish robust LJ reconstruction: at last trained frame149, D2/4/6/8 LJ
MSE is2.094/2.108/2.130/2.084e-5 (five seeds;100/100 evaluations each), despite
near08 width/data/token budget. No bridge propagator was trained. Full-prefix
coverage and source-specific synthetic LJ edges confound comparison to the
compact-reference sweep. Shared architecture study30/40 complete; MP2/D2 has
five seeds and improves corrected-control coordinates, but LJ frame100 remains
8.252e-6. Ten uncompleted cells are directory-collision failures, not model
failures. Exact evidence, caveats and proposed conditional experiments:
`docs/past_experiments/research/compact_reference_lj_next_plan.md`. Plan only, no new submissions.
Prioritize matched shared/LJ-only reconstruction diagnostics with16D reference
and wide control, full-time coverage, then conditional propagator training.

User clarification: next noisy-LJ experiments MUST retain LJ-edge augmentation
through original spring-graph distance3 (new distance2/3 pairs, raw stiffness0,
relation indicator1). Shared five-channel edge schema; consistent train/val/inference.
Plan and AGENTS.md updated. Older four-channel architecture runs lack this
required representation and cannot settle LJ performance with the intended edges.

### Compact-reference LJ reconstruction execution prepared — 2026-09-07

User authorized continued reconstruction work and a motion/data audit. Exact
50-run first matrix and limitations: docs/past_experiments/research/compact_reference_lj_next_plan.md.
Mandatory LJ graph-distance3 edges (raw added stiffness0), five-channel schema,
full200-frame span, reference16 priority; latent2/4/6/8 + wider controls +MP2
with required edges + LJ-only reconstructibility controls; five seeds. No new
propagators until reconstruction evidence. LJ-only normalization/exposure differs;
do not claim isolated causal interference.21 active tests pass; five pre-existing
legacy tests reproduced failing in unchanged snapshot and recorded separately.
Three smoke jobs precede full sweep submission. Motion audit4672395 running.
Results/provenance: compact_lj_reconstruction/ and compact_lj_motion_audit/.

### First LJ motion and fitting evidence — 2026-09-07

Motion audit4672395 completed;10/10training networks/source,200frames each,
common5-channel schema with LJ distance3 augmentation. Fixed first10bridgeTRAIN
IDs, saved under compact_lj_motion_audit/. Coordinate RMS displacement fromframe0
mean: Reid.006855, low-T.006627, LJ.006741. Increment cosine atlag1 is>.9996 for
all three; atlag10 Reid.999082/low-T.999306/LJ.995366. This sampled LJ data is
smooth and similar in amplitude; no basis for assuming rapid irreducible noise.
No raw-versus-minimum-image increment differences in these30trajectories.

Best affine-map residual RMS mean: Reid.002111,low-T.001563,LJ.002847. Per-network
centered in-sample PCA residual fractions rank2/4/8: Reid3.538e-5/3.746e-7/2.182e-8;
low-T2.599e-6/7.427e-8/1.411e-8; LJ9.753e-4/5.216e-5/2.198e-6. These fit a separate
basis using all observed frames of each training network: optimistic descriptive
compression, NOT a sharedAE result or a forecast/generalization bound. Evidence
suggests learning network-specific spatial deformation deserves attention; a
large evolving latent is not the only candidate explanation. Per-frame follow-on
will compare AE errors to motion/affine baselines on matching training identities.

Historical gap audit: near08 five-seed selected-epoch LJ normalized train/val
reconstruction .31959±.01067/.33543±.00751; source_mean .32681±.00865/.33179±.00287.
Training numbers are online epoch averages at the validation-selected epoch,
NOT frozen-checkpoint reevaluations (historical_training_gap metadata). LJ error
was high even in fitting; this alone neither proves interference nor rules out
insufficient training. Metrics are coordinate-only, no mixed-T/p selection.

First compactLJ smokes4672416/17/18 failed before training on missing required
cfg early_stop_min_delta. All rawLJ preflights passed (2032added edges on selected
train graph, stiffness0/originaledgespreserved). code_v1 frozen and failure
artifacts preserved; runner correction and new immutable retry version required.

### Per-frame motion audit and review notebook

Follow-on4672421 completed exit0,2m20s,PBS peak5.55GB.6000 frame-level rows
(30training networks×200), persistence valid5970/6000 and extrapolation5940/6000.
Original audit4672395 and code preserved; frame_rows_v1.json and metadata are
separate artifacts. Atframe100, training-set mean best-affine coordinate MSE is
about6e-6 Reid,3e-6 low-T,8e-6 LJ. That LJ value is of similar order to historical
AE validation MSE, but samples differ; this is a hypothesis about missing spatial
deformation, not a matched performance comparison. Incoming AE train diagnostics
share the first5training IDs with this audit, enabling a valid matched residual
comparison. Affine/PCA fits use observed targets and are NOT forecasts or losses.

Review notebook: notebooks/latent_space/diagnostics/compact_lj_reconstruction.ipynb,
executed successfully with inline Editorial plots, no figure exports. Shows
training-motion summaries, per-network in-sample PCA, per-frame fitted baselines,
and any completed compact AE source/frame results. Partial runs remain labeled.

### Full compactLJ sweep queued — 2026-09-07

Corrected code_v2 smokes4672423/24/25 completed (213.6–222.4s, maxRSS5.63–5.65millionkB).
All3 fitted, produced source/frame controls and passed latent/decode bundle reload;
LJ original spring preservation,2032 added zero-stiffness relations on preflight
train graph, indicator schema and idempotence verified. Preserve failedcode_v1.
Training snapshot SHA256: 3fbd7c8d6e117ce462ef290fabef3592c2b786bb45a6b8325d4fb9f353eacfb9.

All50 unique variant/seed cells submitted from immutablecode_v2, job range
4672434.zeus-master through 4672486.zeus-master (not necessarily contiguous).
Exact mapping and hashes: compact_lj_reconstruction/jobs.jsonl; intended recipe
written before qsub. Shared mendels_q8CPU16GB24h, no pins. First full shared run
confirms30Reid/30low-T/60LJ and6000/6000/12000 training frames; first LJ-only run
confirms60LJ and12000frames. No final test. No full-run failures at this check;
scientific reconstruction outcomes still pending.

Afterany collector4672487.zeus-master depends on all50. Post-fit comparison job
4672488.zeus-master depends on collector,1CPU2GB15m shared. Separate immutable
analysis_code_v1 SHA256 6ec9ef83909f52142adbf47f7c5c071a3c4df85e5e28e77552c2a8950e78a89a.
It saves AE-versus-motion fits on exactly matching training IDs and paired
shared/LJ-only coordinate differences; caveats about optimistic target-fitted
baselines and unequal normalization/exposure are persisted. No automatic expert
selection or architecture promotion. Analysis code passed a matched synthetic
train/validation, incomplete-matrix execution check. All results remain reusable.

### Completed compact reconstruction sweep and decoder follow-up — 2026-09-08

All50code_v2 fits completed; collector4672487 and analysis4672488 produced complete
source/frame tables.5seeds×20held-out networks/source=100evaluations per cell;
training diagnostics5networks×5seeds=25, not independent100networks. LJ-only did
not rescue reconstruction. Atframe199 sharedR16D4 LJ MSE3.94145e-5±1.80e-7 vs
LJ-only4.08065e-5±6.13e-7; sharedD8 4.01114e-5±1.14e-6 vs LJ-only4.25195e-5±2.30e-6.
Shared is descriptively3.4%/5.7% better; fitted normalizers and update/checkpoint
exposure differ, so this is not an isolated causal interference test. No evidence
here that mixing is the primary reason LJ fails. Increasing z2→4→6→8 or reference
16→96 gives little LJ gain. MP2 modestly improves coordinates on all retained
sources and mixedT transfer, but residual LJ deformation remains substantial.

MatchedTRAIN LJ frame199 AE/best-affine MSE: attentionR16D4 1.030, LJonlyD4 1.108,
MP2D4 .979,MP2D8 .972. Swapping same-source/same-time codes increases error, so
latents are not entirely ignored; however, AE residual remains near affine-fit
scale. Both affine and PCA fitted baselines use observed targets and are strictly
diagnostic. PCA4 uses a different spatial basis AND a time-mean field fitted from
all200frames per network; it does not show that one shared4D AE/propagator works.
Its low rank supports testing compact codes, not assuming encoder/decoder adequacy.

Exact full grid, counts, seed SDs, recipes and checkpoint/exposure summaries:
compact_lj_reconstruction/{collection_code_v2,comparisons_code_v2,review_20260908}.
Shared24kframes/750batches per epoch vs LJ-only12k/375; selected epochs typically
6–11 shared vs33–49 LJonly. These do not equate optimization budgets.

Authorized next isolated architecture hypothesis: keep corrected attention
encoder and retained16D node reference, replace independent-node decoder with
2graph-isolated self-attention layers (hidden96,4heads,FF192,GELU,dropout0,
norm_firstTrue) after combining each node reference with latent-conditioned tokens.
Only transient decoder activations are96D; no96D stored bypass. No new expert
inputs/losses.20runs: sharedD2/4/8 andLJ-onlyD4 ×samefive seeds, matched previous
full-horizon/data/training recipe. Existing compact controls reused, not retrained.
11active model/pipeline tests pass including node permutation, graph isolation,
gradients and reload. Two integration smokes gate broad submission.

Parallel frozen-code diagnostics4673318/19/20: seeds123/456/786, sharedR16D4 and
LJ-onlyR16D4, first3TRAIN LJ IDs178/199/42,frames25/100/199. Optimize z only against
observed coordinates for200Adam steps from encoded and perturbed encoded codes;
AE weights fixed. This tests local decoder expressiveness versus encoded inference,
not a new forecast or an expert training target. Artifacts compact_lj_fitted_codes/.

### Frozen-code and spatial-residual diagnostics completed — 2026-09-08

Fitted-code jobs4673318/19/20 completed exit0, AEweight hashes unchanged. Three
training networks×three seeds permodel/frame=9evaluations (not9unique networks),
frames25/100/199. Best of two200step local Adam starts. SharedR16D4 mean encoded→
optimized MSE at100:8.033e-6→7.214e-6; at199:2.909e-5→2.622e-5. Mean per-case
relative reduction about10.5%/10.3%; early25 gain19.1%. LJ-only early25 gain43.5%,
later100/19914.1%/10.2%. Local optimization does not establish globaldecoder
limits, but does not recover the missing late deformation. Exact matched199
best-affine MSE2.683e-5 on these SAME3training IDs; optimized shared decoder
remains near affine residual scale. Artifacts compact_lj_fitted_codes/{s*/rows_v2.json,
best_start_rows.csv,source_frame_summary.csv,matched_optimistic_baselines.csv}.
rows_v2 corrects a start-specific field label without rerunning; original retained.

Spatial residual audit4673360 completed exit0.675 model/seed/network/frame
observations. Each variant/frame has60validation observations=20graphs×3seeds,
and15training observations=5graphs×3seeds. Orthogonal affine +non-affine error
decomposition passes every row. At199 validation, non-affine error accounts for
93.5% sharedR16D4,94.2%MP2R16D8,90.0%LJ-onlyR16D4. Predicted/true non-affine energy
ratios (ratio ofmeanenergies) .111/.141/.123; mean residual cosine .283/.316/.290.
Thus late error concentrates in underestimated and weakly aligned local motion;
this is more specific than calling LJ noisy. No such residual is a training loss
or checkpoint metric. Exact per-model/split/frame counts and outcomes:
compact_lj_spatial_residuals/{rows.json,variant_split_frame_summary.csv,recipe.json}.

Additional code inspection/algebraic check: the current reference encoder is an
affine projection of2position features +5mean incident-edge features on connected
nodes; 16 or96 output channels do not imply that many independent structural
features. Synthetic double-precision check has centeredrank7 and affine identity
error8.88e-16. Isolation mask caveat retained. This explains why merely widening
reference may add no information; it does not prove sufficiency/insufficiency for
these datasets. reference_information_audit.json records seed/codehashes. If
spatial decoding remains weak, nonlinear topology-aware reference encoding is a
separate motivated hypothesis; not yet launched or folded into currentcomparison.

### Spatial decoder matrix submitted — 2026-09-08

Both integration smokes passed:4673321 shared196.74s,4673322 LJ-only77.51s,
maxRSS5.64GB/4.46GB in decimal kB conversion. RequiredLJedges,source scopes,
finite diagnostics and exact checkpoint reloadverified. Immutablecode_v1 SHA256
42802bfb7aa67402172555b8116f0c85af617b9f79450e87c4cc80a36a41d88e.
All20 unique cells submitted4673337–4673356 with afteranycollector4673357.
Shared mendels_q8CPU16GB24h, no hostpin. Firstfull job measured6,327,228kB.
Results compact_lj_spatial_decoder/. Existing50baselinefits reused; no repeated
baseline training. Newdecoder effects pending.11active tests passed. Notebook11
refreshed with50complete baselinefits and inline frozen-code/PCA/affine diagnostics.

### Live scheduler verification after standalone migration — 2026-09-08

At 09:08:15 UTC (12:08:15 Israel), PBS reported 18/20 full spatial-decoder
runs finished with exit status 0; LJ-only D4 seeds456/786 (4673354/4673355)
were still running at approximately3h09m, using about4.5GiB each. All15 shared
D2/D4/D8 runs finished. Collector4673357 has a system dependency hold awaiting
only those two remaining jobs; this is expected afterany behavior.
Jobs still write under `/rg/mendels_prj/alexander.z/DL-course-project/`, so
the standalone repository's copied per-run status files are stale. No scientific
results synchronized or aggregated in this check. Exact job identities, states,
exit codes and resource measurements: `compact_lj_spatial_decoder/live_cluster_status_20260908.json`.

### Notebook cleanup and renumbering — 2026-09-08

Main notebook06 is now `01_mixed_dataset_shared_latent_space.ipynb`,06b is
`02_mixed_dataset_shared_latent_rollout.ipynb`, and09 is
`03_four_source_standard_ae_pca.ipynb`. Notebook11 is now the unnumbered
`notebooks/latent_space/diagnostics/compact_lj_reconstruction.ipynb` reader.
All four retained notebook contents are unchanged. User requested deletion of
the archived notebooks: legacy04,06c,both06d,07,07b,08,10a/10b; recover them
from Git history when needed. Results, exact recipes, historical experiment IDs,
logs and model implementations retain their paths. The notebook map records the
07b seed/cache discrepancy and10a/10b epoch-budget mismatch. No new scientific
results or training were produced by cleanup.

### Completed spatial-decoder comparison — 2026-09-08

All20 full runs4673337–4673356 and collector4673357 finished with PBS exit0. Last run finished12:47:14 Israel; collector finished12:47:35. All completed artifacts, checkpoints, logs and collector tables synchronized from the donor repository;234 files verified by SHA256. Exact sync manifest, final PBS states, reproducible comparison script, paired seed results and recipe audit: `notebooks/results/compact_lj_spatial_decoder/review_20260908/`. Original status snapshot retained as a historical observation.

Matched seeds3456456/123/456/786/2026, full200 frames,16D node reference, shared train30Reid/30low-T/60LJ, validation20/source; required graph-distance2/3 LJ relations and five-channel edges retained. Recipe assertions confirm identical paired data/split hashes and configured budgets except model/cache paths. New code manifest42802bfb7aa67402172555b8116f0c85af617b9f79450e87c4cc80a36a41d88e; baseline code hashes/checkpoint hashes and job mappings in comparison_metadata.json. Coordinate-only worst-source validation selection; mixed-T post-fit only, no final test.

Frame199 coordinate MSE, mean ± sample SD across five seeds. Every row has100/100 valid evaluations for each model (20 unique networks repeated across five seeds). Negative change means lower error; percentage is change of means, not mean paired percentage (both saved in CSV).

| Spatial variant | Source | Baseline MSE ± SD | Spatial MSE ± SD | Change | Improved seeds |
| --- | --- | --- | --- | --- | --- |
| ljonly_spatial_r16_d4 | lj_noisy | 4.08065e-05 ± 6.13e-07 | 4.35226e-05 ± 1.37e-06 | +6.66% | 0/5 |
| spatial_r16_d2 | depablo_mixed_temp | 3.76944e-05 ± 3.39e-06 | 3.24295e-05 ± 1.86e-06 | -13.97% | 5/5 |
| spatial_r16_d2 | depablo_low_temp | 1.44212e-05 ± 2.31e-06 | 1.17685e-05 ± 3.34e-07 | -18.39% | 5/5 |
| spatial_r16_d2 | lj_noisy | 3.99904e-05 ± 1.45e-06 | 3.90931e-05 ± 5.29e-07 | -2.24% | 2/5 |
| spatial_r16_d2 | reid | 3.19803e-05 ± 6.34e-07 | 3.20449e-05 ± 1.22e-06 | +0.20% | 3/5 |
| spatial_r16_d4 | depablo_mixed_temp | 3.78528e-05 ± 5.22e-06 | 3.10283e-05 ± 7.24e-07 | -18.03% | 5/5 |
| spatial_r16_d4 | depablo_low_temp | 1.47619e-05 ± 1.68e-06 | 1.25005e-05 ± 9.76e-07 | -15.32% | 4/5 |
| spatial_r16_d4 | lj_noisy | 3.94145e-05 ± 1.8e-07 | 3.86328e-05 ± 5.74e-07 | -1.98% | 5/5 |
| spatial_r16_d4 | reid | 3.16988e-05 ± 1.45e-06 | 3.07833e-05 ± 1.12e-06 | -2.89% | 4/5 |
| spatial_r16_d8 | depablo_mixed_temp | 3.74803e-05 ± 3.3e-06 | 3.16401e-05 ± 2.23e-06 | -15.58% | 5/5 |
| spatial_r16_d8 | depablo_low_temp | 1.45689e-05 ± 1.02e-06 | 1.21245e-05 ± 8.85e-07 | -16.78% | 5/5 |
| spatial_r16_d8 | lj_noisy | 4.01114e-05 ± 1.14e-06 | 3.89172e-05 ± 1.08e-06 | -2.98% | 4/5 |
| spatial_r16_d8 | reid | 3.14633e-05 ± 4.81e-07 | 3.24581e-05 ± 8.41e-07 | +3.16% | 1/5 |

At frame100 shared LJ coordinate error is2.25/3.07/3.66% higher for D2/4/8; at199 only2.24/1.98/2.98% lower. LJ-only D4 is7.62% worse at100 and6.66% worse at199 (allfive paired seeds worse at199). Late low-T and mixed-T reconstruction improve materially; Reid is small/inconsistent. This architecture has not resolved the coordinate reconstruction limitation. Larger latent dimensions still provide no clear LJ rescue.

Important claim boundary: no p-ratio reconstruction R² was computed in this new sweep. Coordinate MSE does not establish p-ratio failure. Shared spatialD4 LJ mean per-network displacement-explained score is0.8325 at100 and0.8077 at199 relative to zero displacement, so reconstruction is not wholly absent. This score is not p-ratio R². Historical poor p-ratio results concern earlier recipes. No propagator was trained.

Architecture changes parameter count/initialization and realized stopping epochs: configured budgets match, realized updates do not. Shared-vs-LJ-only also differs in fitted normalization/exposure. Allfive LJ-only recipe files incorrectly state shared_fit=true; source.dataset_mixture contains LJ only and training exposure confirms60LJ/12000 frames. Treat this as a metadata flag bug, not shared fitting; preserve original recipes.

Interpretation: decoder self-attention gives useful source-dependent coordinate gains but modest LJ gains. The earlier nonlinear topology-aware reference-encoding hypothesis remains motivated, not established. Post-fit p-ratio evaluation is still needed to answer the response-reconstruction question for these checkpoints; it must not enter fitting or selection.

### Primary success metric and frozen p-ratio evaluation — 2026-09-08

User clarified that post-fit p-ratio R² is the primary success metric, with
coordinate reconstruction error secondary and potentially acceptable for a
compact latent. This supersedes any implication that coordinate MSE alone
justifies rejecting the current AEs. AGENTS.md, CONTRIBUTING.md, README.md and
research status now state this explicitly. Training remains positions/dynamics/
structure-only, with state-based checkpoint selection and no response inputs,
losses or checkpoint selection.

Authorized backfill: all50 compact_lj_reconstruction/code_v2 and20 spatial
code_v1 frozen AEs, samefive seeds, exact20-network/source validation cohorts,
frames25/50/100/150/199. Shared models additionally evaluate the existing
mixed-T post-fit cohort. No final test and no propagator claim. Primary estimator
declared before inspecting results: physical-coordinate endpoint directional-side
p-ratio via graph_utils.calc_p_ratio_rollout_sides, same original frame0 side
groups for true and decoded positions. The same endpoint formula is also
reported in model coordinates for historical comparison: older bridge helpers
scored normalized positions, whose anisotropic scaling can change the raw
width/height-delta ratio. Physical evaluation explicitly inverts
reference_box_half_extent/reference_box_center and verifies true values against
raw data. Neither this coordinate-convention difference nor temperature-source
historical trajectory-estimator scores should be conflated. Do not choose the
estimator by observed R². Retain undefined predictions with valid/total counts.

Smokes must verify checkpoint hashes unchanged, required LJ relations, original
splits/data hashes, and coordinate parity with saved frame rows before broad
post-fit evaluation. Recover existing weights first; new training only for
irrecoverable missing artifacts. Evaluation scripts/artifacts are under
hpc/experiments/compact_lj_pratio/ and notebooks/results/compact_lj_pratio/.

### Frozen p-ratio evaluation launched after correctness checks — 2026-09-08

All70 existing checkpoints were found; no training reruns needed. Full post-fit
jobs4674041–4674110 submitted,1CPU16GB each,mendels_q,place=free:shared,no pins.
Exact seeds/studies/checkpoint hashes and immutable source snapshots:
compact_lj_pratio/jobs.jsonl,intended_matrix.json,execution_summary.json.
Evaluation runner SHA25665b2da9aa5e34df1d56b05a8e717696b11e3667974fb50275514485fc7daef7f.

Final smokes4674035(shared) and4674036(LJ-only spatial) completed400/100rows;
checkpoints unchanged; max saved coordinate-MSE differences3.64e-11/1.82e-11.
Independent raw-data p-ratio parity max5.32e-6 shared and2.67e-6 LJ-only.
Allfour raw dataset hashes verified. Actual-runner synthetic inverse test
includes a non-square reference and decoded graphs lacking normalization
metadata. Exact physical reference positions must define side groups: inverse
roundoff otherwise changes ties on regular LJ boundary grids. Inverse scales
come from untouched reference metadata, never the minimal decoded graph.

Preserved provisional/failed smoke attempts: mutable-path3989/3990;3995 wrapper
absolute-path prefix failure;4003 omitted mixed-T evaluation;4010/4011 metadata
loss in cloned graphs;4026/4027 wrongly required historical coordinate rows for
new frame150. Final evaluation checks all common historical frames25/50/100/199;
frame150 is additionally evaluated against raw physical p-ratio reference.
No failed provisional output enters the final70-run collection.

### Completed primary-metric backfill — 2026-09-08

All70 frozen AEs evaluated successfully; jobs4674041–4674110 exit0. All23,500/
23,500 network-frame predictions finite;235 source/frame cells with five seeds,
100/100 evaluations each (20 unique validation networks). Mixed-T remains
post-fit reconstruction transfer; no final test, propagator, or training rerun.
Exact source/seed tables, rawtrue/pred p-ratios, paired comparisons and provenance:
`notebooks/results/compact_lj_pratio/review.md` and its linked collection/ files.

Primary metric changes the interpretation: LJ reconstruction is meaningful but
moderate and horizon-dependent, not wholly absent. Standard shared2D gives
physical endpoint p-ratio R²0.451±0.020 at100,0.413±0.269 at199. MP2D4 gives
0.633±0.095 at100 but0.127±0.284 at199. Standard shared4D0.335±0.112/0.360±0.074;
spatial4D0.206±0.286/0.315±0.470; spatial8D0.437±0.317/0.406±0.254. Wider96ref/8D
late score0.457±0.195 is not an established winner. Increasing latent size is
not a monotonic solution. Spatial2D's slight coordinate improvement at199 comes
with paired p-ratio R² deterioration-0.453±0.248 (5/5 seeds worse). LJ-only D4
-0.105±0.323/-1.262±0.870 at100/199; LJ-only spatial worse still. Shared/LJ-only
normalization and exposure differ; do not interpret as isolated interference.

Other source responses remain strong despite coordinate residuals: shared2D
Reid0.931/0.956, low-T0.932/0.945, mixed-T0.840/0.898 at100/199. MP2D4 gives
Reid0.950/0.924, low-T0.988/0.991, mixed-T0.884/0.923. Exact SDs and100/100 counts
for every variant/source/horizon in review.md and source_frame_aggregate.csv.

All checkpoints unchanged; max savedcoordinate-MSE delta8.73e-11; max inverse
physical p-ratio reference discrepancy from rawdata5.32e-6. Physical primary and
historical model-coordinate metrics separately recorded. Do not equate these
endpoint scores with prior temperature-source trajectory estimators. No expert
inputs, losses, or checkpoint selection were introduced.

### Matched message-passing dimension and autonomous response study — 2026-09-08

User requested matched 2D message passing, autonomous propagation, and inline
source-wise p-ratio R² versus step plots comparing reconstruction with rollout.
LJ R² >= 0.4 at the declared nonzero horizons is the desired outcome, not a
checkpoint-selection rule or a promised result. Retain all negative/undefined
scores. AE reconstruction is an observed-frame reference, not a mathematical
upper bound on an observable score.

New AE: mp2_r16_d2, five seeds 3456456/123/456/786/2026, matching completed
mp2_r16_d4/code_v2 except latent dimension and output paths. Two encoder message
passing rounds, 16D static reference/node, hidden96, 32 decoder tokens. Full
200 frames (0–199), not just 100: 30 Reid + 30 low-T + 60 LJ trajectories,
24,000 frame samples/epoch, validation20/source, mixed-T20 post-fit only.
Required graph-distance-two/three LJ augmentation and exact existing splits
remain unchanged. Existing MP4D/8D checkpoints are reused. AE selection remains
worst-source coordinate validation reconstruction; no response callbacks.

Propagation design: frozen MP2 2D and 4D AEs, five seeds each, shared deltaMLP
hidden64 and mean static graph context projected16, with one-step delta loss
versus eight-step autonomous latent-state supervision (horizons1–8). Both learn
from the three retained sources only, full199 available transitions. State-only
validation loss selects propagator checkpoints; explicitly disable historical
default p-ratio selection. No expert inputs, physics losses, temperature/source
metadata, or final-test use. Reference initial state is frame0; no future
observations are supplied during autonomous rollout.

Report physical-coordinate endpoint directional-side p-ratio at25/50/100/150/199,
using exactly the same physical inverse, original reference side groups, and
20 validation networks/source as the audited AE backfill. Mixed-T remains
post-fit transfer. Save per-network true/predicted values, valid/total counts,
seed means/SDs, source-wise curves, checkpoint/code/data hashes and PBS recipes.
The completed MP4D reconstruction is 0.633±0.095 at100 but0.127±0.284 at199;
late representation error and propagation error must be distinguished.

Execution artifacts: compact_lj_mp2d/ and compact_lj_response_rollout/ under
notebooks/results; runners under matching hpc/experiments subdirectories.
Integration smokes gate full submission. Shared mendels_q, place=free:shared,
no host pins; full training8CPU16GB. Submission and completion status will be
recorded separately from this prospective recipe.

### Matched MP2D training submitted — 2026-09-08

Successful integration smoke4674631 exited0 in192.56s with frozen bundle
latent/decode reload parity and peak RSS5.39GiB. Smoke success preceded first
production submission; exact timing and identical training adapter hashes are
in compact_lj_mp2d/smoke_gate.json. Preserve failed adapter smoke/code_v1,
code_v2 successful smoke, and unsubmitted code_v3 bytecode-manifest attempt.
Production immutable code_v4 reuses compact reconstruction training source
manifest3fbd7c8d6e117ce462ef290fabef3592c2b786bb45a6b8325d4fb9f353eacfb9.

Five full AE jobs: seed3456456=4674650,123=4674651,456=4674652,
786=4674653,2026=4674654. Per-seed afterok p-ratio jobs4674655–4674659;
afterany collector4674660. Full runs observed around5.1–5.3GiB,8CPU16GB
shared mendels_q. Exact recipes, hashes, dependencies and attempts:
compact_lj_mp2d/jobs.jsonl and controlled_recipe.json. Scientific MP2D results
are pending. New inline reader: diagnostics/compact_lj_response_rollout.ipynb;
current completed curves are MP4D AE reconstruction only.

### Frozen MP2D/4D propagation matrix submitted — 2026-09-08

Final frozen harness code_rollout_v4 smokes4674692(one-step) and4674693
(eight-step) completed in175.08/173.31s with800 rows each:400 reconstruction
and400 autonomous evaluations, four sources ×20 validation networks ×five
horizons. AE state and all normalizers remained exactly unchanged. Independent
D4 reconstruction parity: max true p difference9.89e-17, predicted p7.61e-7,
coordinate MSE2.55e-11. Declared tolerances1e-5 p-ratio and1e-10 MSE reflect
float32/thread roundoff; failed earlier overly strict1e-10 p check is retained.
Frozen-source hash verification ignores runtime bytecode and verifies every
manifest-listed source file. No metric or model was selected using p-ratio.

Training source manifest3fbd7c8d6e117ce462ef290fabef3592c2b786bb45a6b8325d4fb9f353eacfb9;
runner SHA256d27b8464d5f4d4a7909223fbc27104d346f922fe1bfac24cdf678c9475d7423c.
Full20 jobs4674709–4674728: D2 jobs4674709–4674718 depend afterok on their
matching AE jobs4674650–4674654; D4 jobs4674719–4674728 use completed AEs.
Each dimension has seeds3456456/123/456/786/2026, one-step thenmultistep8
perseed in the job ordering. Width64, mean reference context16, batch32,
max30epochs/patience6, lr1e-4,wd1e-5, full199 transitions, equal-source loss.
Only state validation loss selects propagator checkpoints; frame0 is the only
observed dynamic state during autonomous evaluation. Required LJ relations and
original source splits retained. Mixed-T is post-fit only; final test untouched.

Live scheduler verification: ten D4 runs R, ten D2 runs dependency-held H.
Final collector/inline-notebook refresh4674730 is dependency-held afterany all
20 propagation runs, allfive independent D2 p-ratio evaluations, and initial
AE collector4674660. Frozen collector SHA256c3f5d95e964102c5529e0d61bd5120156d426f6f86a21fcb0b215852b4894225.
Exact identities/dependencies/resources in compact_lj_response_rollout/jobs.jsonl,
collection_job.json and submission_pbs_status.json. Scientific full results are
pending. Preserve all provisional smoke outputs and failed hash/parity attempts.

The results-reader notebook executed successfully with current MP4D AE curves;
missing MP2D and autonomous curves remain explicitly pending. It displays
source-wise seed mean/SD, valid/total and finite-R² seed counts with an LJ0.4
target line. Eight notebooks/68 code cells and eight data files passed the project
checker. Collector checks passed for exact cohorts, duplicate rejection, physical
target parity, perfect-prediction R²=1 and mean-prediction R²=0.

Submission provenance qualification: the consolidated rollout intended_matrix.json
was written after qsub and explicitly records that ordering; immutable runtime
code existed before submission, and each job writes its full resolved recipe
before fitting. Final smokes observed peak5,783,460kB;16GB requests retained.

### LJ data-budget diagnosis requested — 2026-09-08

User suggested more training to improve weak noisy-LJ reconstruction. Current
shared MP4D has60 LJ training trajectories,20 validation,120 reserved; all200
frames per training trajectory are already used. No reserve migration or new
training is part of this diagnostic. First evaluate physical endpoint p-ratio
reconstruction on all60 TRAIN LJ trajectories of the five frozen MP2R16D4
checkpoints, at25/50/100/150/199, and compare against their existing20-network
validation scores. Same exact estimator/inverse/original side groups as the
validated backfill; weights and normalizers fixed. Report target variance and
p-ratio MAE as well as R², since train and validation response spreads may differ.
This distinguishes evidence for a generalization gap from difficulty fitting
the response; coordinate training curves alone cannot answer that question.
Artifacts and exact provenance: notebooks/results/compact_lj_training_gap/.

Frozen LJ training-response diagnostic jobs were submitted before interruption: seed3456456=4674805.zeus-master, seed123=4674806.zeus-master, seed456=4674807.zeus-master, seed786=4674808.zeus-master, seed2026=4674809.zeus-master.
Evaluation-only: five frozen MP4D checkpoints, no new fitting or reserve access.
Runner SHA256 6497c5a6d17e88f2ca99a1e1955959e52b3fd99f235238245d6663a9b6250394.
Collection resumed after interruption; completed metrics are pending verification.

### Completed frozen LJ training-versus-validation response audit — 2026-09-08

Allfive evaluation jobs4674805–4674809 produced successful completion markers,
300 training rows each (60 training LJ networks ×five horizons). No fitting,
checkpoint selection or reserved-data access. Training checkpoints unchanged.
Historical PBS queries were intermittently unavailable; terminal success here
is supported by saved completed.json artifacts, not a claim of verified PBS
exit codes. Exact runner, data, split IDs, checkpoint, metric-module and collector
hashes are saved in compact_lj_training_gap/{jobs_submitted.json,collection.json}.
Collector SHA2563ae10e25a535353092af97cd8c6e919219ed8ece7e9753fa2a4ec6f694894709.

Physical endpoint p-ratio R² mean ±sample SD across seeds3456456/123/456/786/2026.
Every training cell has300/300 valid predictions (60 unique networks repeated
five times); every validation cell100/100 (20 unique networks repeated). Exact
train/validation IDs are disjoint, all five frames present, duplicates rejected.

| Frame | Training R² | Validation R² | Training p MAE | Validation p MAE | Training target variance | Validation target variance |
| --- | --- | --- | --- | --- | --- | --- |
|25|0.381±0.210|0.217±0.305|0.04922|0.04701|0.006743|0.004217|
|50|0.712±0.080|0.605±0.135|0.03988|0.03497|0.009735|0.004872|
|100|0.824±0.025|0.633±0.095|0.03755|0.03604|0.013043|0.005393|
|150|0.840±0.013|0.351±0.308|0.03825|0.04713|0.014937|0.005919|
|199|0.817±0.041|0.127±0.284|0.04222|0.05825|0.017069|0.007100|

Interpretation: late response reconstruction is possible on training networks;
there is a held-out response-error gap. Do not interpret the R² difference
alone as overfitting: validation target variance is smaller (about2.4x smaller
at199), and validation MAE is actually slightly lower at25–100. At150/199,
validation MAE also increases; late generalization is therefore a real concern,
not solely an R² denominator effect. These data motivate testing additional
independent LJ trajectories, but do not prove that more data will fix the gap.
Keep the validation cohort fixed and the120 reserved LJ trajectories untouched.
No additional training was launched by this diagnostic.

Existing MP4D histories selected coordinate checkpoints at epochs8–10 and
stopped20–22 under max60/patience12. Raising max_epochs alone would not bypass
that early stop, and coordinate histories do not establish p-ratio convergence.
The response-rollout notebook now includes inline training/validation R² and
MAE curves plus target-variance and count tables.

### Temporal linearity quick check — 2026-09-08

User asked when Reid/dePablo trajectories become linear. Definition: fit each
node coordinate against saved frame index, pool temporally centered SSE/SST;
20-frame sliding windows,20 existing validation trajectories per source. No
model training, response selection, or final-test analysis. All60 trajectories
and every window finite; exact IDs/code hashes/manifest in
notebooks/results/temporal_linearity_check/recipe.json, raw fits and summaries
alongside it. These are coordinate-linearity R², not p-ratio scores.

For all20 trajectories to pass in every subsequent window: threshold0.99 is
met from window start0 for Reid and low-T; stricter0.999 is met from Reid6
and low-T2. Mixed-T never meets either criterion through the last window180–199.
Whole0–199 straight-line fit median R²: Reid0.999939,low-T0.999833,mixed-T0.766289.
Mixed-T early/late20-frame window medians remain about0.18–0.23; no clear
noise-free linear regime. Minimum-image fractional-coordinate unwrapping using
each evolving box found zero crossings in these60 trajectories and preserved
results; this does not establish absence of wrapping elsewhere in the datasets.
Saved frame index is the reported unit; physical time per frame is undocumented.
Threshold-dependent empirical characterization, not a universal onset or proof
that the smaller motion components relevant to p-ratio are easy to predict.

### Engineering objective clarified — 2026-09-08

Engineering must use gradients through the frozen ML model to edit original networks, preferably with the AE alone and with the learned propagator if needed. LAMMPS is final verification only: no proposal scoring, acceptance, stopping, restart or winner selection. Final-design hashes precede verification. Protocol: `docs/research/engineering_goal.md`; audit: `network_engineering_log.md`. Reuse the earlier ML-only `engineering_endpoint_v1` baseline (3/3 Reid and1/3 low-T improved;6/6 valid;0/6 negative;one model seed), without duplicate runs. The negative-Reid53 animation is a historical simulator-guided design and does not meet this engineering objective. No new experiment launched by this clarification.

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

### Completed matched MP2D/4D autonomous response comparison

All five new MP2D reconstruction evaluations and twenty frozen-AE propagator
runs passed collection. Physical target cohorts, frozen AE reconstruction
predictions and checkpoint hashes matched the independent reconstruction
evaluations. Source-wise R² versus step, five-seed SD and valid/total counts:
`notebooks/results/compact_lj_response_rollout/review.md`; exact rows,
recipes, hashes, failures and job identities remain alongside the review.
No response-selected checkpoints or final-test data were used.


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


### Shared MP2D response and raw-latent notebook — 2026-09-09

Created `notebooks/dynamics/04_shared_ae_response_and_latents.ipynb`: one shared reconstruction p-ratio R² plot for all four sources with five-seed mean/SD, raw z0–z1 trajectories, paths colored by physical frame response, initial latent versus final p-ratio, fixed-step latent/response correlations, strain associations and original-network descriptors. No new training or propagator results.

Raw-latent export uses predeclared seed786 of frozen `compact_lj_mp2d/mp2_r16_d2_s786_code_v4/ae.pt` (SHA25619fc84204be908dad3843ba38a1765bdecad7abf35d701aa50b3b23b0baa64f9), all200frames of20existingvalidationnetworks/source:80networks,16000/16000finite latentpairs. Mixed-T remains post-fit transfer. Physical endpoint p-ratio uses original physical frame-zero side groups, quantile.10; all400targets at25/50/100/150/199 exactlymatch independent saved evaluation. Per source3980/4000defined p-ratios:20frame-zero values remainNaN. No final-test evaluation, response-selection or new physics. Rawaxes are single-seed encoder outputs, notaligned/PCAtransformed acrossseeds.

Correlations are descriptive Pearson associations: initialz→finalphysicalp at199 uses20networks/source; framewisez→framep compares20networks at eachfixedhorizon, notpooledtimepoints. Strain heatmaps usefixedframe100; networkdescriptors useoriginalspringedges excluding LJaugmentedrelations. Undefinedconstantobservable correlations aremarked. These are not held-out predictionR², autonomouspositionpredictions or engineeringreliability evidence.

Allsevenfigures savedinline in eightexecutedcodecells, noerrors; nofigurefiles exported. ExactIDs, source/checkpoint/recipe/datahashes, code snapshot, CSVs, paritychecks and presentationhashes are in `notebooks/results/mp2_latent_analysis/`. Extractioncompletedlocally ononeCPU beforea proposedqueuehandoff; noPBSjob submitted. Plottingusescachedtables.

User requested excluding mixed-T from this notebook. Refreshed all seven inline plots and displayed tables to include only Reid, low-T dePablo and noisy LJ: 60 networks / 12,000 latent frames. The complete four-source export remains preserved; this is a presentation filter, with no new inference, fitting or evaluation. Current presentation hashes and the three-source plotting helper are saved alongside the export.

Added all-frame raw z0/z1 scatter plots against same-frame physical p-ratio and transverse strain, source-wise for Reid/low-T/LJ and colored by step. Per source: 3,980/4,000 p-ratio pairs (frame-zero undefined), 4,000/4,000 strain pairs. These are repeated trajectory observations; no pooled significance or predictive score is inferred. Nine inline figures saved; no new inference, fitting or physics.


### Shared MP2D early-step reconstruction evaluation — 2026-09-09

User requested the reconstruction p-ratio R² curve begin at step 1. Evaluate steps 1/5/10 from the same five frozen MP2D checkpoints (seeds 3456456/123/456/786/2026), with step25 as a per-network parity check against the existing physical evaluation. Preserve the exact20 validation IDs/source for Reid, low-T dePablo and noisy LJ; exclude mixed-T as requested. Use the established physical endpoint side estimator with original reference-side memberships (quantile0.10), saved normalizers and LJ graph-distance-two/three augmentation. No training, response selection, physics or final-test use. Selected-frame preprocessing avoids processing unrelated trajectories. Evaluation job4676379.zeus-master uses mendels_q, free:shared, 2CPUs/6GB. Results and provenance will be retained under `notebooks/results/mp2_latent_analysis/early_response/`; notebook04 combines these new early measurements with the existing25/50/100/150/199 curve.

Evaluation completed in job4676381.zeus-master:54s PBSwalltime,48s CPU,2452440KB measured memory (runner peakRSS2553172KB). All1200/1200 network/seed/frame pairs finite; each of60 source/seed/horizon summaries20/20valid,100/100 pooled per source/horizon. Step25 truth/prediction parity passed for all300pairs with maximum absolute difference9.8879238130678e-17. Dataset hashes match allfive trainingrecipes; exact IDs/checkpoint and recipe hashes, code snapshots and resource/job provenance retained in early_response.

New reconstruction R² mean±sampleSD acrossfive seeds at steps1/5/10: Reid−2.148572±3.648592 /0.064992±0.325833 /0.611693±0.073369; low-T dePablo−7.760463±2.936845 /0.613843±0.122322 /0.713498±0.061885; noisyLJ−11.030956±9.865822 /−3.709510±3.210145 /−1.853691±1.494054. Early negative scores are retained; no coordinate-error-only judgment or estimator change. Notebook04 now includes measured1/5/10/25/50/100/150/199 with five-seed SD. Its y-axis is linear in[−1,1], logarithmic outside, so both early negative scores and later positive response remain visible. Nine inline figures executed without errors.

Two launcher/output-directory failures preceded the collected evaluation and are retained in early_response/attempt_logs and metadata.failures:4676379 stopped at preflight before loading data;4676380 completed inference but failed at final directory creation before parity/CSV persistence.4676381 is the sole collected attempt. No model, metric, cohort or selection changes between attempts.


### Initial LJ line and network-level latent rates — 2026-09-09

User requested an explanation of the initial LJ latent line and trajectory slopes, with only supported associations shown in the notebook. Subsequent steering moves the reconstruction R² display start to step5 and separates plotting from evaluation: do not execute notebooks or inspect rendered images. Step1 evaluation artifacts remain preserved. Notebook04 now reads cached tables and contains the new compact plotting code directly; affected stale outputs were cleared. Syntax and table consistency checks passed, with no notebook execution.

Analyzed frozen representative seed786, exact20 existing validation IDs each for Reid/low-T/LJ (60 total, no mixed-T or final test). Reused all200-frame latent/physical exports; extracted original physical frame-zero geometry, spring stiffness, connectivity and orientation descriptors from the hash-matched datasets. No model inference, training, checkpoint selection or physics. A requested operational worker remained pending initialization, so root completed the extraction locally. The first extraction stopped because raw Reid lacked edge_multiplicity metadata; no rows were saved. Canonical unique-undirected edge normalization resolved it without changing physical positions. Source hashes, exact IDs, definitions, runtime/RSS and that failure are recorded under mp2_latent_analysis/structure_descriptors.

The initial LJ leading line accounts for94.3812% of its raw initial latent variance. Position along it correlates with mean initial physical y-position: Pearson r=-0.791107, Spearman=-0.625564, paired-bootstrap95% interval[-0.934178,-0.432567], leave-one-network-out range[-0.868139,-0.712960],20/20valid. This is a geometric placement association, not established mechanical response or proof of a translation artifact. A controlled intervention would be needed for a causal claim.

Trajectory rates are OLS dz/dstep with intercept over frames0–199. Against established final physical endpoint p-ratio at199: Reid dz0/dstep r=-0.969170 (bootstrap95%[-0.986493,-0.940581]); low-T dz0/dstep r=-0.993679 ([-0.997651,-0.988257]); LJ dz1/dstep r=-0.825622 ([-0.933511,-0.641386]). Each20/20valid. These descriptive correlations are not predictive R², reconstructed-position accuracy, autonomous rollout or engineering reliability. Geometric path slopes OLS z1 versus z0 correlate with finalp at about-0.307/+0.306/-0.625 respectively and do not survive the full search correction, so they are not highlighted.

Full audit contains612 source/latent/observable rows,600 evaluated and12 constant/incomplete. All four displayed findings pass a global maximum-absolute-correlation permutation correction across600 tests, using20000 independent within-source network permutations, seed20260909. Adjusted p: initialLJ0.011549; Reidrate0.000050; lowTrate0.000050; LJrate0.003200. All retain sign when any one network is removed. Bootstrap5000 paired-network resamples use the same seed; intervals are exploratory after selection, not independent confirmation. No p-ratio/strain was used to change model fitting or checkpoint selection. Full search, selected plotting rows, definitions, line directions, code/data hashes and code snapshots are under mp2_latent_analysis/correlation_search. The notebook replaces two broad scans with one four-panel view and preserves the earlier framewise/raw-latent views.

User requested local latent increments versus same-frame p-ratio. Added a cached-data-only notebook04 view of Δz/Δstep=(z_t−z_{t−1})/(t−(t−1)) against established physical p-ratio at ending frame t, steps5–199, no smoothing. Both raw latent coordinates shown for allthree retained sources in one2×3figure. Calculated1170 within-source/within-step correlations (195steps×3sources×2latents), all20/20valid network pairs. Median Pearson r for z0/z1: Reid−0.921508/−0.756935; low-T−0.977302/−0.792287; LJ−0.561741/−0.638375. Distinguish these from whole-trajectory OLS rates versus finalp; repeated frame pairs are not independent samples. Code, exact definition and hashes in mp2_latent_analysis/correlation_search/frame_rate_metadata.json and code/analyze_frame_rates.py. No new inference, fitting, physics or final-test use. Notebook syntax validated but not executed/rendered, per user instruction.


### Interior spring crossings in the Adam Reid showcase — 2026-09-09

User reported edges lying over one another inside engineered networks. Read-only audit of all10 saved original/optimized Reid design pairs for `lr0.08_b0.25_p50_mask_blocking_nodes` confirms proper interior crossings introduced by position optimization: original0/10 designs with crossings, optimized10/10. Crossing pair counts by ID:2=40,52=32,53=39,57=16,59=38,74=30,84=66,93=53,96=30,97=33. These are present in saved designs before LAMMPS; the audit excludes shared-node joints and wrapping edges, so it is independent of periodic rendering. It is conservative, omitting collinear overlaps, near contacts and periodic-edge intersections. No mixed-T or other-run validity claim follows.

The current geometry checks enforce length bounds, pairwise node separation and boundary memberships but omit spring–spring intersections. The reported physical p-ratios remain unchanged, but all10 audited optimized designs fail the newly explicit planar no-crossing requirement. Added that requirement to docs/research/engineering_goal.md and a concise failure annotation to engineering notebook01 without executing it. No optimizer implementation, frozen historical artifact, selection rule, simulation or notebook output was regenerated. A corrected constrained study must have a new frozen recipe and remain ML-only; geometric feasibility checks do not require LAMMPS.

Exact graph paths/hashes, crossing node-index pairs, counts, audit code and four passing analytic geometry checks are under notebooks/results/engineering_geometry_audit/. No images inspected or new jobs submitted.


### Planar joint-Adam rerun, prospectively declared — 2026-09-09

User authorized re-optimizing the same10 Reid and30 mixed-temperature networks with crossing prevention, followed by GIFs. Start from their original physical frame-zero networks, never the prior engineered graphs or matched low-T counterparts. Retain frozen model seed786 and historical calibrated z1 readouts; these scores are downstream response-calibrated proxies, not autonomous position predictions. Reid uses lr0.08/bound0.25/patience50; mixed-T uses arm-A lr0.02/bound0.25/patience50. Both: joint raw-gradient Adam, max1200steps, min_delta1e-5, radius4, unchanged topology/box/boundary nodes and strict lowest feasible frozen-ML score. Blocking-node masking is retained for Reid and explicitly added to the thermal arm-A hyperparameters to handle geometric obstructions. No physical-response-based stopping, editing, restarts or selection.

New PlanarConstraints checks all neighboring periodic images, proper intersections, nonincident contacts, and collinear overlaps while permitting ordinary shared-node joints. Accepted states require pair clearance min(0.05×median original spring length,0.5×original pair clearance), with a numerical tolerance floor. Analytic orientation roots detect contacts during the full linear interpolation from the previous accepted state, so an Adam move cannot jump through another spring and emerge crossing-free. Fixed periodic bond images and noncollapse are also enforced. Twelve geometry tests cover these cases, including a sampled independent orientation oracle. Full suite passed81tests and6subtests. A3-step Reid84 smoke preserved zero periodic contacts while reducing the frozen proxy0.04359483→−0.21449578; no LAMMPS was run for that smoke.

Freeze every final graph and all40 outcomes before final-only verification. Reid retains its120-increment athermal compression protocol; thermal retains the separately declared finite-T protocol,3paired Maxwell velocity seeds786/123/456 and200frames, with p-ratio from minus the transverse/axial strain-vs-frame OLS slope ratio. This is the existing declared thermal protocol, not a recovered original dataset generator. Every final physical trajectory will be audited for contacts; contact failures remain failures even if p-ratio is negative and cannot feed back into optimization. Save all40 comparison GIFs, including failures when trajectories exist, for4seconds in notebooks/engineering/Planar Adam engineering/. Display IDs are fixed before physical results: Reid93/84/96/97/52; thermal47/68/140/161/242/268. Notebook03 is a plotting/view layer over saved results; do not execute notebooks or inspect rendered images.

Exact cohorts, model migrations/tensor checks, frozen code/recipes, geometry audit, submissions, failures and results live under notebooks/results/planar_engineering/study_v1 and hpc/experiments/planar_engineering. Optimization uses shared mendels_q without host pins. Initial test import failed when MetaForge/src was missing from PYTHONPATH; adding the required auxetic dependency resolved it, and the full suite passed. No scientific recipe was selected by this environment repair.

### Dense Reid small-step study — prospectively declared, 2026-09-09

User supplied data/data_reid_with_angles and requested canonical assembly, integrity checks, AE displacement reconstruction R² by step, then100-step autonomous propagation. User capped the cohort at100networks. Planned70train/10validation/20finaltest with response-independent network-level splitseed123; preserve every available frame in the selected canonical dataset and use a contiguous0–100prefix for this study. Initial chunks contain1000frames rather than the requested/expected1500 and lackphysicaltime metadata; fullselected-cohortaudit pending, so no density-only-equivalence claim. Protocol: notebooks/results/dense_reid/protocol.md. Matched2D/4D × seeds123/456/786,Reference16MP2 AE,one-step/multistep8 deltaMLP; state-onlycheckpointselection. Postfit displacement-from-reference,consecutive-frame displacement,andprimaryp-ratioR² at every horizon1–100; validation andfinaltest keptseparate. Test only afterfitting allpredeclaredchoices; no test-driven retuning. Nojobs orresults areclaimed by this declaration.

Dense Reid preparation and launch completed. Selected100/100trajectories have1000frames each (100000/100000frames validated), not1500. Canonical data/reid_with_angles_1000_frames.pt SHA256f0ca7c612e3550fae8e52f58228d25f0bde369eb4ae04fc7cef07d7219d5dbcc; first101prefix SHA25657acf561f3e263fa4e87c52d161fbc87bd94ef7b785de0efbc7f9dc88fa7851b. Rawtensors retained,Box converted tocurrentgraph_utils class,provenance added; no inventedtime/temp. Fouredgecolumns validated as signedperiodicvector,length,stiffness; angularpotentialmetadata absent. Selected100 have0exacttopologyhashmatches to each historicalReidfile, so this is not established matched-frame-density resampling. All10000prefixtransitions change; medianabsolute coordinateincrement2.25544e-4 versusfloat32spacing2.38419e-7. OLSlinearpath residual/centeredSSEmedian1.19072e-4: earlynonlinearity exists but is small. Audit and sourcehashes: notebooks/results/dense_reid/audit/README.md anddata manifest. ConversionpeakRSS3.15GiB; standardnormalizedloader10100frames passed,peak939752KB,8.05s.

Smoke4677438.zeus-master completed bothpropagators, AEfreeze/normalizerassertions, andall101horizonmetrics on2train/2validation;60.41seconds,peak1484412KB,no finaltest. Frozen trainingharness/codehashmanifest2c126a8a25c071ca614899aa2bd435a35fbc7e9a3ee2f6de2f4cc65eab0c8f8e; preparedmanifest75b3d61adb3ef0c1f1b7b72fc583a99db23928217ba30c8ec54da834ff08feb4. Fullchains4677439/440/441:2D seeds123/456/786;4677442/443/444:4D same seeds. AllsixconfirmedR in mendels_q with8CPU16GBfree:shared. EachtrainsAE thenone-step+multistep8propagators andpostfitvalidation/testmetrics. Collector4677445 dependsafteranyallsix; exactjobs/hashes in dense_reid/jobs.jsonl,collection_job.json,launch_status.json. Notebook notebooks/dynamics/05_dense_reid_small_steps.ipynb reads saved tables,unexecuted. Userexplicitlyrequestedendingtheturnoncealltrainingisrunning; fulltrainingresults remainpending, no performanceclaim.

Planarengineeringupdate2026-09-09: userrequested dropping thelasttwo unfinishedoptimizations36/268 andproceeding. All10Reid+28thermal designsretained; cancelledcases remainexplicitin40-rowmanifest. Globalfreeze4677371completed,38finalverification/GIFjobsreleased; replacementcollector4677469queued. No physicalresponsefeedback, no result-basedcase selection. See network_engineering_log.md andstudy_v1/user_cancellation.json. Added unexecuted notebooks/engineering/03_planar_adam_engineering.ipynb forcachedresults andfixedGIFexamples. Physicalverification/GIFresults arepending.

### Dense Reid with angles: completed held-out evaluation — 2026-09-09

Terra confirmed allsixtrainingchains4677439–4677444 andcollector4677445 completedPBSexit0. All6AEs and12propagators have savedresults; nofailuretrace. Exact100networkresponse-independentcohort70train/10validation/20test; testnotusedfornormalization,fitting,checkpointselection. Each retainedframe0–100,2D/4DReference16MP2,modelseeds123/456/786,frozenAEandnormalizerassertionspassed. Bothone-step andmultistep8 trainedlatentloss; decodedphysicalmetricsarepostfit. Source=reid_dense. Data/split/codehashes andhistories remainindense_reid/; notebook05readscompletedcachedtables,notexecuted.

Atstep100 finaltest (seedmean±sampleSD; everymetric20/20networksperseed,60/60repeatednetworkevaluationsacross3seeds):

| Latent | Mode | Physical x/y displacement R² | Physical x/y increment R² | Physical endpoint p-ratio R² |
| --- | --- | --- | --- | --- |
| 2D | AE reconstruction | .918537±.000692 | .830400±.043647 | .933301±.022105 |
| 2D | Autonomous one-step | .918347±.001809 | .859778±.032175 | .821303±.040173 |
| 2D | Autonomous multistep8 | .918821±.001750 | .861021±.028288 | .816260±.045016 |
| 4D | AE reconstruction | .914588±.008256 | .828090±.026886 | .944904±.010001 |
| 4D | Autonomous one-step | .914155±.007564 | .867862±.049477 | .816709±.029053 |
| 4D | Autonomous multistep8 | .915601±.007155 | .871383±.039407 | .816356±.034519 |

Primaryresponseceilingandrolloutareseparate; no clearbenefitofmultistep8onstep100response. Earlystepsremainweak: step1meanphysicaldisplacementR²negativeforall6groups; bystep5means.613–.769. Retainfullearlycurvesandundefinedframe0scores. AE incrementsdifferenceconsecutivedecodedframes; autonomousfirstincrementstartsfromobservedphysicalframe0,sofirst-stepincrementerrorincludestheabsoluteinitialdecodingoffset. Subsequentrolloutincrementscompareconsecutivepredictions. MetricsareratioofsummedSSE/centeredcomponentSSToverpooledx/yphysicaldisplacements,noty-onlyR². Highlaterdisplacement/incrementR²doesnotaloneproveaccuraterecoveryofthesmallnonlinearresidual: dataauditlinearfitleavesmedian1.19e-4ofpositionvariance. All100framesandvalidcounts in per_seed_steps.csv/seed_summary.csv; conciseinterpretationinreview.md. No newtrainingorfinal-test-guidedretuningwasperformed.

### Shared propagator repair through100 steps — protocol,2026-09-09

User explicitly freezes the existing2D message-passing AE and prioritizes autonomous noisy-LJ p-ratio R² at100, approaching the AE reference. No AE training or dimensional sweep in this study. Existing five-seed validation at100: AE0.563±0.078, one-step rollout−1.887±0.559, multistep8−1.907±0.874; each20/20 valid perseed. Reuse exact existing training30Reid/30lowT/60LJ and20validation/source, graph-distance2/3 LJ augmentation, saved normalizers and three existing one-step initializations seeds123/456/786. Mixed-T and final test excluded.

Predeclared12-run matrix: full100-step autonomous latent-state loss versus decoded-position loss(+0.1latent), Adam lr1e-4/3e-4, three seeds,40epochs/patience8. Supervision1/2/3/5/10/25/50/75/100; evaluationevery1–100. Both select by equal-source decoded-position validation MSE, epoch0 eligible. No p-ratio/strain inputs, losses or checkpoint selection. Frozen decoder passes gradients only to propagator. Frame0 is sole observed dynamic input. Protocol and exact splits: notebooks/results/lj100_propagator/protocol.json (SHA25682cd088d7a3eef75520b9efa072d08fcfd2abc20a4905b29a4ba677d1f5a0d84).

Initial integration smokes4678412/4678413 completed, but review found source weighting, latent-stat warm-start preservation and dependency-freezing issues; those attempts are diagnostic only. Corrected immutable smoke required before production. Runner and PBS under hpc/experiments/lj100_propagator; all attempts preserved. Collector tools/analysis/collect_lj100_propagator.py retains all arms and failures, physical response R² and component-centered physical displacement R². Notebook notebooks/dynamics/06_shared_propagator_100_steps.ipynb reads cached tables; not executed. No production performance claim yet.

### Shared100-step propagator repair submitted —2026-09-09

Final immutable code_v6 smokes4678474/4678475 completed PBSexit0 in85.13/75.69runner seconds, peak5.737/5.729GiB. Each evaluates600rows (three validation networks, AE+autonomous, steps1–100),600/600finitepairs including2/3/5. Correctness comparison against18 historical rows (three sources,25/50/100,AE+rollout) measured maxtruep difference1.55523e-6 and maxpredictedp difference2.55157e-6. FrozenAE, normalizer and latent-stat digests unchanged. Puredecoded-position loss gradient topropagator sum9.685128; no latentloss included in this check. Initial smokes/code_v1–v5 remain preserved as diagnostic/failed or superseded attempts; v5 hardcoded parity field is not evidence and was replaced by actual v6 comparison.

Production12jobs4678481–4678492 all initiallyRunning, mendels_q/free:shared8CPU16GB24h, collector4678493Held afteranyall12,2CPU4GB. No AE fitting. Exact mappings and submission hashes in notebooks/results/lj100_propagator/jobs.jsonl; final smoke_gate.json records measured gate evidence. Recursive copiedLSS dependencies, runner/evaluator and protocol frozen under code_v6; manifestSHA25690b90dcfecbb817fd9ab68c0dfc3f655144c179c634c1e50b82bce05658c0432. Frozen collector and dependency ledger retained. Training uses100autonomous steps and nine supervised horizons; p-ratio evaluated only after selecting by decoded-position validationloss. Initialepoch0eligible; all four variants/three seeds retained.

Matchedthree-seed existing validationbaseline at100: noisyLJ AE0.594490±0.064363 versusone-step rollout−1.827949±0.729284; ReidAE0.956959±0.009619 versusrollout0.779318±0.038925; lowTAE0.991890±0.000178 versusrollout0.928330±0.051739. Each20/20perseed (60/60repeated,20unique/source). BaselineCSV saved without new inference. Productionresults pending; no claim of improvement from smoke. New notebook06_shared_propagator_100_steps reads futurecachedcollection; no notebook execution or figure export. User requested leaving full training oncluster after launch.

### Broader frozen-AE propagator study —2026-09-09,pre-submission protocol

User requested substantially different propagator approaches; keep frozen2DMPAE and focus100step physicalp-ratioR². Existing12 decoded/latentloss jobs4678481–4678492 remainrunning atsingleoperationalcheck, no tracederrors, collector4678493held. Do not duplicate orcancel them.

New36arms: residual-rateMLP, inferred-velocity/acceleration, GRUmemory, attentionoverlast8generatedlatents, directtimeMLP, cubiclatenttrajectory; eachmeanreferencecontext versuslearned4-queryattention, seeds123/456/786. Allmodelsfreshlyinitialized hidden64; reference tokens are16DfrozenH_ref+2referencecoordinates, nofutureobservations. Directtime/cubic are directtrajectoryprediction, reported separately fromrecursiveautonomous. Normalizedstepindex isknownclock, notobservedstrain. AE remainsunchanged. No dimensionchange inthispropagator-only study. Sameexact30Reid30lowT60LJtrain,20validation/source; nofinaltest/mixedT.

Commondecodedtarget-normalizedpositionMSE+.1normalizedlatentMSE at1/2/3/5/10/25/50/75/100,full100prediction; equal-source1/1/2minibatches, Adam3e-4wd1e-5,max60epochs/patience12, clip1. AllcheckpointselectionusespositionvalidationMSEalone,epoch0eligible,minimprove1e-5. Physicalp-ratioonlypostfit frompositions, originalsidequantile.10, every1–100, source-wise3seedmean/sampleSD andvalid/total. Reportallarms/failures; retainAEseparately.

CachefrozenAEembeddings/targettensorsonceperseed toavoid36repeatedrawdata/AEencodingpasses. Preparationvalidatescacheddecoderagainstcanonicaldecode onfirstvalnetwork/source at1/25/100 andfrozenAEhashes; no p/straincachefeatures. Code: src/lss/dynamics/trajectory_propagator.py andhpc/experiments/lj100_broad. ProtocolSHA25624284a0ab8b2dbca4f0ad6ec0e7020e853468e27679ee98b4772cc05df495dcc; exactmatrix/splits innotebooks/results/lj100_broad/protocol.json. Modeltests: all12family/context combinations preserveinitialstateexactly, nodepermutationinvariance, finite/nonzerogradients andcheckpointreloadparity (oneparameterizedunittest,0.190s); fullcachedintegration/per-familydecodergradient smoke requiredbeforeproduction. No broadperformanceclaims yet.

### Broad36-arm propagator matrix submitted —2026-09-09

Frozen code_v1 cache smoke4678635 completedexit0,77.66runnersec/86PBSsec,5.72GiB peak, cacheddecoderparity0.0. All12family/context smokes4678636–4678647 completedexit0,600rowseach,1.94–3.31runnersec,14–15PBSsec,0.70–0.97GiB peak. Root verifiedallframes1–100 andphysical pernetwork schema,AE/normalizer/latentstat invariants, exactcheckpointreload, purepositiongradientrange0.152276–0.475222; historicalAEp-ratioparityat25/50/100 maxabsolute1.99079e-6. Evidence root_smoke_review.json andsmoke_gate.json; no performanceclaimfromsmoke.

Productionaccepted: cache4678654(seed123),4678655(456),4678656(786) initiallyRunning8CPU16GB;36fits4678657–4678692 initiallyHeld afterokmatchingseedcache,4CPU4GB basedcachedsmokememory<1GiB; collector4678693Held afteranyall36,2CPU4GB. All mendels_q/free:shared, nohostpins. Fullcache retains120train/60validation, AE/data/norm provenance; previous12narrowjobsunchanged. RecursivecopiedLSS+runner/eval/prepare/collector/protocol immutablemanifestSHA2566478d2fd52eb2df5e0b6c270ab57b6e3977b894f300ea8a7a610f25b259cb3af. Exactarmmapping,dependencies,qsubcommands,submitterhash in lj100_broad/jobs.jsonl. Currentproduction submitter overrides frozenPBS8GB smoke request to4GB basedmeasurement; frozen scientificcodeunchanged.

Notebook notebooks/dynamics/07_broad_propagator_100_steps.ipynb reads cachedsource-wisemetrics aftercollection, displaysall6families withmean/attentioncontext andsourcewise100steptable. Directtime/cubic prediction remains distinguishedfromrecursiveautonomousrollout; frozen2DAEdoesnot implyGRUmemoryhas2Dstate. Notebooknotexecuted,nofigures exported. All36resultsarepending; noimprovementclaim. Endinteractivewaitingafterconfirmedsubmission aspreviouslyrequested.

### Three radical shared-dynamics hypotheses —2026-09-09,smoke submission

User explicitly requestedthree additionalradicalideas andqueueing, aimingoneLSS acrosssourceswithmixedTnevertrained. Newstudy lj100_radical keepssamefrozen2DMPAE,30Reid30lowT60LJtrain,20validation/source,three modelseeds123/456/786 andsharedlearnedgraphconditioning; reusescompleted lj100_broad featurecaches ratherthanencodingagain.

Predeclared9models: (1) graph-conditioned stable8Dliftedlineargenerator, A=.05(B−Bᵀ)−.1diag(softplus(diagB)+.001), exactmatrixexponential andlearnedlinearreadoutto2Dlatent; (2) soft4expert graph/time trajectorymixture withgraph-derivedweights,no datasetIDs; (3) conditionalflowmatching over200Dfuturelatentdisplacementpath,graph+initiallatentcondition,8fixedantitheticnoisesamples(seed91823),16Eulerflowsteps,meanofdecodedpositions forpointprediction, notbestof8. Flowmotionscale istraining-onlycomponentRMS,floor1e-3. Allinternalstate/lift/distributiondimensions areexplicit, notclaimingentiredynamicsstate2D. Allreferencecontextuses4queryattentionoverfrozen16DH_ref+2referencecoordinates.

Operator/experts train decodedpositionMSE+.1latentMSE; flow trainsdecodedpositionMSEofestimatedflowendpoint+.1flowvelocityMSE. SameSUP1/2/3/5/10/25/50/75/100, Adam3e-4wd1e-5,sourcebalanced1/1/2,max60epochs/patience12,minimprove1e-5. Selectbythree-sourcepositionvalidationMSEalone,epoch0eligible; flowusesfixed8sampledecodedmean forvalidation. p-ratio/strain/sourceID/temperature excludedfromlearnedinputs/loss/checkpointselection. Operator/expertspredictionandflowensemblemean labeledseparately.

MixedTpostfitonly: exact20existingvalidationIDs fromAErecipe mixed_evaluation; nofinaltest. Freezeallpredeclaredfitcheckpointsbeforemixedcache/evaluationchain. Reportphysicalendpointp-ratioR² andseparatelyprefix0..t negative ratiooftwoOLSstrain-vs-frame slopes,originalsidequantile.10,atall1–100; do notchoosefavorableestimator. Flowpositionensemblespreadsaved; noresponse-basedsampleselection. Cacheprovenancefrombroad preserved; newprotocolSHA256ecd0afbde12b6843e4b9d0367e3a28ad96c06b3bf74e061d22e86e56024d3ae5.

Canonicalmodels src/lss/dynamics/radical_propagator.py; harnesshpc/experiments/lj100_radical. Smalllocalmodelchecks passed3families: exactinitialstate,nodepermutationinvariance,finite/nonzerogradients,flowtrainshape/finiteobjective. Frozen code_v1 smokes:fits4678753(operator),4678754(experts),4678755(flow),mixedprep4678756afteranyall3,mixedevals4678757–4678759afterokprep. Production9fits+postfittransfer awaitintegrationreview; noresultclaimfromsmoke. Existing12+36runsleftunchanged.

### Completed48-run sharedpropagator evidence and radicalbudget revision —2026-09-09

Both lj100_propagator(12/12) andlj100_broad(36/36) collectors reportcomplete. Rootreadcachedseed_summary.csv only, no additionalinference. At100, warm-startdecodedpositionfine-tuning lr3e-4: LJ−0.329599±0.132810, Reid0.835348±0.018367,lowT0.933744±0.032438; each60/60valid across3seeds,20unique/source. MatchedoriginalLJrollout−1.827949±0.729284; improvementdoesnotmeet0.4goal. Allotherarms retainedinrespective review.md/seed_summary.csv. HighestreportedbroadLJmean ishistory_attention/mean0.014119±0.175893, withReid0.541744±0.574589 andlowT0.143345±0.236871; noall-sourceworkingmodelclaim. This is retrospectivevalidationdescription, notresponsecheckpointselection orfinal-testclaim.

Smallcachedcasecheck(seed123 only): direct_mlp/mean predictedp-ratioSD at100 is0.029206 vsGT0.075345 forLJ; Reid0.028520vs0.203294,lowT0.065369vs0.371283. history_attention/mean andgru/attention alsohavecompressedpredictedspread; checkedbestepochs58and59,trained60. This supportsa hypothesisofunderlearnednetworkvariation andpossiblebudgetlimitation, notproofthatallnetworks/modelsconvergedorarchitecturealoneisresponsible. All36freshmodels versus12warm-starts alsohaveinitialization/budgetdifferences; don'tclaimmatchedcausalarchitecturecomparison.

Radicalv1all7smokejobs4678753–4678759 exited0; source600rows/model,mixed4000/model; AE/statinvariantsandcheckpointreloadpass. Purepositiongradientoperator.00711/experts.15826/flow7.61260. Mixedprep55s/3.48GiB,transfer22–55s/~.76GiB. Beforeanyradicalproduction, increaseallthree newfamilies maxepochs240/patience30 basedabovebudgetevidence, leavingobjectiveandselectionunchanged; preservev1smokes. Newimmutablecode_v2smoke gatesproduction. Finalnewprotocolhash below; this is notmatched60epochcomparison. No mixedTresultenteredloss/modelselection orbudgetchoice.

Radical revised protocolSHA256 10365d3e13ee35f9a251674fdf73212f7ea331fe6580f4f9d8f98c7913cee884.

### Radical9-run shared-model study submitted —2026-09-09

Finalimmutablecode_v2 smokesall7passed (source600rows/model,mixed4000/model),includingpuredecodedpositiongradients,frozenAE/normalizers/stats,andexactreload. Scientificmodel/evaluatorunchangedfromv1; budgetreadfromfrozenprotocol240epochs/patience30. Fullprovenance smoke_gate.json andjobs.jsonl; code_v2manifestSHA25604007ea9a3113862b48f7ef3eb1a781f2b3089c8fe0ef5ca7a6dec6b184c1a9a.

Production9fits4678881–4678889 initiallyRunning: threefamilies×seeds123/456/786. Mixedpreparations4678890,4678894,4678898 Held afteranyALL9fits, ensuring post-fit-only mixedTaccess. Transferjobs4678891/92/93,4678895/96/97,4678899/4678900/4678901 Held afterokseedmixedcache; eachrequiresits savedcompletedmodel/hash beforeevaluating. Collector4678902 Held afteranyall9transferjobs; all22jobsaccepted, exactdependenciesverifiedagainstledger. Sharedmendels_q/free:shared, nohostpins; fit4CPU8GB,mixedcache8CPU16GB,transfereval4CPU4GB,collector2CPU4GB. No finaltestuse, no p-ratio/strainselection, no mixedTtraining. Existingbroadcache reusedwithits source/AE/datahashes. Rootdidnotwaitproductionresults; remainpending.

### Radical study interim step100 collection —2026-09-09

User requested completionstatus. Eightofnine productionfit completed artifacts present: all3graph_operator,all3soft_experts,flowseeds123/456; flow786notyetcompleted atthisread. Mixedtransfer/finalcollector notyetcollected. Rootreadonlyexistingstep100CSVcolumns,nofitting/inference. Progressfiles lj100_radical/progress_step100_per_seed.csv andprogress_step100_summary.csv explicitlyretaincompleted-seedcounts.

Graphoperator3seedmean±SD p-ratioR² at100: Reid0.853944±0.070522,lowT0.954230±0.007798,LJ−0.301094±0.147422. Softexperts: Reid0.868665±0.012460,lowT0.940654±0.008642,LJ−0.133820±0.011512. Eachsource60/60valid,20uniquenetworks/seed. PairedAEreconstructionReid0.956959±0.009619,lowT0.991890±0.000178,LJ0.594490±0.064363. Two-seedflowONLY: Reid0.118191±0.151114,lowT0.078314±0.170099,LJ−0.332200±0.062188,40/40valid/source; thirdseedpendingso provisional. Allmetricsvalidation,physicalendpointsidesquantile.10, nofinaltest. NoLJsuccessclaim; mixedTpostfitremainsunavailableatthischeck. Longerbudget/operator/experts preserveother-source responsebetter thanearlierfresh60epochmodels, butbudget/architectureconfounded; do notattributecausally.

### Completed radical LJ comparison —2026-09-09

User redirected focus exclusivelytoLJ, leavingexistingmixedjobsalone. All9radicalfitscompleted; rootcollectedsavedLJrowsat25/50/100, no newinference/fitting. Fullthree-seed100stepphysicalendpointp-ratioR²: graphoperator−0.301094±0.147422; softexperts−0.133820±0.011512; flowdecodedensemblemean−0.318065±0.050330. PairedfrozenAE0.594490±0.064363. All60/60valid perapproach/horizon (20validationnetworksperseed,20unique); nofinaltest. At50,operator−0.328515±0.219204,experts−0.374112±0.230606,flow−0.249618±0.061552,AE0.443255±0.170377. None meetsLJ0.4goal. All3seedflow replacesprevious2seedinterim, withoutdiscardinganyseed. Exactrows/summary lj100_radical/lj_completed_per_seed.csv andlj_completed_summary.csv. BroaderfreshstudybestLJ100mean0.014119±0.175893 likewisebelowtarget. Architecture/training-budget differencespreventcausalranking. Nextpriorityisdiagnosingmissingnetwork-specificresponse ratherthanclaimingAEfailure frompropagationerrors.

### Real three-frame observed-history experiment —2026-09-09

User explicitly authorizesfirst3observedframes, testingwhethermissinginitialmotion explainsLJpredictiongap. PreviousbroadGRU/historyattentionusedgeneratedhistoryonly; thisnewinputcontractallowsactualframes0/1/2, thennoobservedfuture. Update docs/research/dynamics_goal.md toseparatelypermitthisdiagnostic; do notclaimitmeetsinitial-frame-onlygoal. Originalreference, AEencoder/decoderandnormalizers stayfrozen; sourcepipeline/LJhop2/3 unchanged.

Matched12fits: history_mlp versusvelocity_residual ×observedframecounts1or3 ×seeds123/456/786. Botharchitecturesconditiononlearnedattentionreferencecontext,z0,lastobservedz,andtwoinitiallatentincrements(normalizedbytraining-onlyRMS,floor1e-5). One-framecontrolgetsonlyz0,zeroincrementfeatures; samemodelwidth/parametercount. velocity_residual addsexplicitconstantobservedvelocity (z2−z0)/2when3framesavailable,otherwisezero; learnedcorrectiononallmodels. Alsoevaluateuntrainedlatentvelocityextrapolationfromthreeframes. Prefixencodedrelativetoframe0, positions/graphonly, nop/strain features.

Useexistingbroadcached120train/60validation exactly (30Reid30lowT60LJtrain20val/source),nofinaltest/mixedT. Equal-source1/1/2batch,Adam3e-4wd1e-5,max240/patience30,minimprove1e-5,positionMSE+.1latentMSE; state-onlycheckpointselectionatforecastSUP3/5/10/25/50/75/100,epoch0eligible. Scoreonlyforecastframes3–100forbotharms,neverobserved0/1/2. Primaryabsolute100means100stepsfrom0or98afterobserved2; reportconditioninglengthandforecasthorizonexplicitly. Physicalendpointsidep-ratioR²andAEreconstruction,linearhistorybaseline,mean±SD/validtotalallretained. Hypothesisratherthanclaimofhistorysuccess.

ProtocolSHA2568eec0f69a96bb8c85bdb8ab8136fe85c9e48b5fa641159a7d6a12cf4873b3526; canonicalmodel src/lss/dynamics/observed_history_propagator.py, harness hpc/experiments/lj100_observed_history. Two smalltests/fourmodelsubcasespassed prefixpreservation,future-dataexclusion,nodepermutation,finite/nonzerogradients,observedmotionsensitivity,andanalyticlinearpathbaseline (0.046s). Smokes4679050(historyMLPh1),4679051(historyMLPh3),4679052(velocityresidualh1),4679053(velocityresidualh3),4CPU4GBsharedmendels_q. Expected588rows/h1and882/h3 for3smokevalidationnetworks×98forecastframes×2or3kinds; decodedgradient/frozen/reload/scoreboundarygate beforeproduction.

### Observed-history12-run matrix submitted —2026-09-09

All4frozen code_v1 smokes4679050–4679053passed: h1rows588,h3rows882,exactforecastframes3–100,noconditioningframescounted. Kindsh1AE/prefixprediction;h3also linearhistorybaseline. Puredecodedpositiongradienthistoryh1.256259,h3.375347;velocityh1.256259,h3 86.3798. FrozenAE/normalizers/latentstats unchanged; exactcheckpointreload. One-framehistory/velocity modelsaremathematicallyidenticalwhenobservedvelocityiszero; retainedpairedcontrolsarenotindependentarchitectureevidence.

Production12fits4679056–4679067 initiallyRunning4CPU4GB/mendels_q/free:shared; collector4679068Held afteranyall12,2CPU4GB. Exactarmmapping/resources/deps in jobs.jsonl/production_status.json under lj100_observed_history. FrozenrecursiveLSS/harnessmanifestSHA2569ecb71c7842212de6768b2fbac8dd157b926ac88a9b0703bbc79d56807a8721d; current submitterSHA2564c80ef9ffbe0bcb3fa65ebc6b65b2c2a2fa4c35487d035ec68ae85b0266a287f. Allcache/data/source/cohort hashespreserved in recipes; no AEfit/newdata/no mixedT/no finaltest. Notebook08_observed_history_100_steps.ipynb reads futurecachedcollection,notexecuted. No improvementclaim; productionpending,endinteractivewaitingafterlaunch.

### Observed-history overnight results completed —2026-09-10

Cachedcollectionconfirms12/12completed, protocolSHA2568eec0f69a96bb8c85bdb8ab8136fe85c9e48b5fa641159a7d6a12cf4873b3526. Rootreadseed_summary.csvonly,no newinference/jobs. Atabsolute100 (98predictedstepsafterobservedframe2), LJphysicalendpointp-ratioR²3seedmean±sampleSD: historyMLPoneframe−0.082002±0.104242,threeframes−0.000415±0.260152; velocityresidualthreeframes−0.204202±0.147521; untrainedthreeframelinearhistory−26.823520±24.097677; pairedfrozenAE0.594490±0.064363. Everyentry60/60valid over20uniquenetworks/3modelseeds. One-framehistory/velocityarmsareidenticalcontrols, notindependentarchitectureevidence. NoLJtargetsuccessorrobusthistorygainclaim; thisdoesnotruleoutotherobservationwindows orhistoryrepresentations.

HistoryMLPReidoneframe0.879374±0.019508→threeframes0.914041±0.012291; lowT0.942840±0.009559→0.963267±0.026731. ThreeframevelocityresidualReid0.885450±0.004009,lowT0.954053±0.022110. Validationonly,20/20/source/seed; nofinaltest/mixedT. Scoredboundary3..100 excludesobserved0..2. Fullall-armcurves/counts in lj100_observed_history/per_seed_steps.csv,seed_summary.csv,review.md; notebook08readscachedoutputs,notexecuted. No newexperimentlaunched bystatusrequest.

### Observed-velocity recurrent acceleration pilot — 2026-09-10

User requested the previously untested combination of three observed initial frames and recurrent acceleration. One seed123, shared frozen MP2D AE, existing broad cache and unchanged exact30Reid/30lowT/60LJ training plus20 validation/source; no mixed-T or final test. Only actual frames0/1/2 are supplied. Initialize z at frame2 and per-frame velocity v=(z2-z0)/2; predict a_t from reference attention64, current generated z, scaled generated velocity, z0 and known step; v_next=v+a, z_next=z+v_next (dt=1), through absolute100. Acceleration output scaled by training-only prefix increment RMS/100, zero-initialized final layer starts at constant-velocity baseline. No observed future or expert observable supervision.

Reuse observed-history runner/evaluator: decoded-position MSE +0.1 latent MSE at3/5/10/25/50/75/100; Adam3e-4, wd1e-5, clip1, max240 epochs/patience30; checkpoint equal-source position validation MSE only, epoch0 eligible. Post-fit physical endpoint side p-ratio R² for all frames3–100, original side quantile0.10 and frozen physical inversion; report AE reconstruction, generated forecast and linear-history baseline separately, source-wise valid/total. Single-seed preliminary results, no seed SD; compare matching seed123 historical results. No notebook.

Protocol SHA256 2815cc80352e3db6f6fd8a368cfc626e852782ec08780a207d748e7394b9e77d. Harness hpc/experiments/lj100_observed_acceleration; canonical model src/lss/dynamics/observed_acceleration_propagator.py. Smoke4680412.zeus-master submitted; one production fit plus collector to follow only after smoke gate. Source/data/checkpoint/cache hashes and exact cohorts inherited and recorded in recipe; frozen snapshot and PBS identities recorded in jobs.jsonl. Results pending.

Root targeted recurrence check passed: observed prefix exactly preserved; zero acceleration matches constant observed velocity; nonzero constant acceleration matches analytic semi-implicit Euler z2+k*v0+k(k+1)/2*a; node permutation invariance and finite nonzero acceleration gradients. No full notebook execution or production inference locally.

Smoke4680412 exited0:882 rows across3 smoke validation networks ×98 forecast frames ×3 kinds; pure decoded-position gradient23.72935, frozen AE/normalizers/stats identical, checkpoint reload maxabs0. Runner2.5753s, PBS11s, peak resident821884KB. Frozen code_v1 manifest SHA2568dd9059f5009a9fa4a60de0dd558c2370864f3b5c0c107bb46f657eed44d7197. Production fit4680417.zeus-master accepted Running (4CPU4GB); collector4680418.zeus-master accepted Held afterany fit (2CPU4GB). Both mendels_q/free:shared, no host pins. Production results pending; no training wait or performance claim.

### Local dynamics versus rollout drift diagnostic — 2026-09-10

User requested true-input one-step versus free-rollout tests, including smaller/larger propagators and velocity/graph-conditioning alternatives. Six one-seed123 arms: state32/state64/state128 (only current latent, time and graph); velocity64/velocity128 (also rolling three-frame velocity/history); velocity_node64 (current-state-conditioned attention directly over reference node tokens rather than fixed pooled context). Width varies only the two-hidden-layer increment MLP; standard reference context remains64D. Node-attention arm changes pooling/parameterization together, so it is a graph-conditioning alternative, not a perfectly parameter-matched causal test. Model parameter counts saved in recipes.

AE frozen, exact existing broad seed123120train/60validation cache reused;30Reid/30lowT/60LJtrain,20val/source; no mixed-T/final test. Training samples8 true consecutive prediction targets per trajectory each epoch across3..100; windows end before target. State-only arms explicitly mask history; velocity=(z_t-z_t-2)/2. Predict next latent as z_t + training-increment-RMS * MLP; final layer zero starts at persistence. Loss decoded-position MSE +0.1 latent next-state error standardized by training-only RMS increments over1..100 (equivalently teacher increment error). Shared source-balanced1/1/2; Adam3e-4wd1e-5clip1,max120patience20. Checkpoint equal-source teacher one-step decoded-position validationMSE at3/5/10/25/50/75/100,epoch0eligible,minimprovement1e-8; no observable selection.

Each frozen model gets (a) teacher_one_step from true rolling windows, (b) prefix_prediction recursively from only actual0/1/2, (c) AE reconstruction, (d) persistence_one_step copying actual previous latent, (e) velocity_one_step extrapolating actual recent-window velocity one step. These five evaluator kinds are authoritative; inherited generic baseline prose in protocol is specialized here to the rolling true-input one-step baseline, not a second long extrapolation. All positions evaluated with original physical inversion/endpoint directional sides quantile0.10 at3..100. Record p-ratio R², displacement R², valid/total and auxiliary latent-increment R² perframe and aggregated; one-step skill must exceed persistence rather than just match AE on near-identical frames. Velocity/node/width effects preliminary single-seed, no seed SD. Teacher inputs are diagnostic access to true history and are never presented as free forecasting.

Protocol SHA256 fdba39bdc2847b5e327ce16ea4383be4524b38cff0c7820c3267058c76647d62. Canonical src/lss/dynamics/local_dynamics_propagator.py; harness hpc/experiments/lj100_local_dynamics; no notebook. Smokes4680467–4680472 submitted; production waits all-six integration gates. Existing acceleration job untouched.

All six smoke jobs4680467–4680472 exited0:1470 rows each (3networks×98frames×5kinds), frozen AE/normalizer/stats invariant, exact reload0, pure position gradients0.00151662/0.00209710/0.00277609/0.00208393/0.00282843/0.00204045 in matrix order. Runner3.72–4.26s,PBS13–14s,peak RSS827460–901660KB. Root test tests/test_local_dynamics_propagator.py passed all six model subcases in0.668s, covering no future leakage, masked-history controls, permutation invariance, prefix/persistence identity and finite gradients. Frozen code_v1 manifest SHA2569626d3eab486c4d741724678b4378e993d63b60c8aea0cfac438a647be6b4d76. Production state32/64/128 jobs4680482/4680483/4680484; velocity64/128/node64 jobs4680485/4680486/4680487 all accepted Running4CPU4GB. Collector4680488 Held afterany all six,2CPU4GB. All mendels_q/free:shared,no host pins. Stop after submission; results pending, no performance claim.

### Local diagnostic completed — 2026-09-10

Status reconciliation: all six fits4680482–4680487 and collector4680488 PBS finished exit0 with completed artifacts; collection complete6/6. Root recipe check: all six trained20epochs and selected epoch0 (zero final layer = persistence); runner181.57–259.74s. Thus identical outputs across architectures reflect checkpoint selection of the untrained persistence baseline, not evidence of equivalent learned dynamics or successful one-step learning. Step100 source-wise p-ratioR² identical all six (each20/20valid,seed123): AE Reid0.9515/lowT0.9919/LJ0.5202; teacher_one_step and persistence_one_step Reid0.9514/lowT0.9917/LJ0.5185; velocity_one_step Reid0.9515/lowT0.9919/LJ0.5205; free prefix_prediction Reid−0.6718/lowT0.3978/LJ−0.6904. Values rounded4decimals here; full precision per_seed_steps.csv. No claim that learned one-step prediction works: it did not beat persistence under the declared position-validation selection. Frozen checkpoints and failed-to-improve training histories retained. Existing acceleration4680417 still Running and collector4680418 Held at this check; no new jobs or inference.

### Pure latent-increment diagnostic rerun — 2026-09-10

User requested dz loss for the recent six models. New lj100_local_dz preserves six architectures state32/state64/state128/velocity64/velocity128/velocity_node64, single seed123, exact cached splits and frozen AE/normalizers, 8 sampled true consecutive targets per trajectory/epoch, Adam3e-4wd1e-5clip1,max120patience20. Only objective and checkpoint criterion change: pure componentwise training-RMS-scaled dz MSE, validation same dz MSE at3/5/10/25/50/75/100 averaged equally over sources; epoch0 eligible, minimum improvement1e-8. Under teacher input dz error equals next-state error, so runner uses algebraically equivalent prediction-minus-target expression. No decoder in training/selection; frozen decoder only in post-fit physical evaluation. No p-ratio/strain supervision or selection.

Compare teacher one-step and free98-step rollout after actual0..2, plus frozen AE and teacher persistence/velocity baselines, all3sources20val/source, p-ratioR² valid/total and latent-increment R². No mixedT/finaltest; one seed preliminary, no seed SD. Previous study selected epoch0 all six; this rerun changes both objective and selection, so cannot isolate which caused any difference. Protocol SHA256 f5fccdd9ad13cf67b69ad967bc58e3cab188d06b2c5005156b397c5efe1dc792. Harness hpc/experiments/lj100_local_dz reuses canonical local_dynamics_propagator unchanged. Six integration smokes gate six production runs+collector; no notebook or production wait.

Small cached-history review of prior lj100_local_dynamics (no inference): equal-source val_latent mean initially2.07658 in every arm; minimum within saved20epochs at epoch20 was state32 .40563,state64 .35681,state128 .31367,velocity64 .09495,velocity128 .03642,velocity_node64 .09792. Thus latent-increment validation improved substantially while position selection retained epoch0. Histories establish local loss improvement but only selected epoch0 weights were saved, so no post-fit p-ratio/free-rollout claim can be made for those discarded trained states. New pure-dz rerun tests retained increment-selected checkpoints.

Pure-dz smoke4680538–4680543 all exited0,1470rows each,pure latent gradients9.7148/12.9502/22.6006/14.7995/31.1128/17.3819 (matrix order),frozen invariants and exactreload0. Runner3.71–5.28s,PBS13–14s,RSS746256–750352KB. code_v1 manifest SHA256440500a95981dc0b7ba602bf80f4b7e93e39c76e6ab364338c6e3542b696ce1a. Production state32/state64/state1284680548/4680549/4680550,velocity64/velocity128/velocity_node644680551/4680552/4680553 accepted Running4CPU4GB; collector4680554 Held afterany all6,2CPU4GB; shared mendels_q/free:shared. Results pending; stop after confirmed launch.

### Pure dz and observed acceleration overnight results — 2026-09-11

Completed artifact collections: lj100_local_dz 6/6 and lj100_observed_acceleration 1/1; no failed artifacts. Cached metrics only, no new inference/jobs. Single seed123, validation20/20 per source per reported row; no seed SD, mixedT or finaltest. Absolute100 free rollout has98 predicted steps after actual0..2. Both protocols/snapshots/jobs retained above.

| Study | Family | Mode | Source | Step100 p-ratio R2 | Valid/total |
| --- | --- | --- | --- | --- | --- |
| lj100_local_dz | state32 | prefix_prediction | depablo_low_temp | 0.667568 | 20/20 |
| lj100_local_dz | state32 | reconstruction | depablo_low_temp | 0.991859 | 20/20 |
| lj100_local_dz | state32 | teacher_one_step | depablo_low_temp | 0.991719 | 20/20 |
| lj100_local_dz | state32 | prefix_prediction | lj_noisy | -1.987189 | 20/20 |
| lj100_local_dz | state32 | reconstruction | lj_noisy | 0.520198 | 20/20 |
| lj100_local_dz | state32 | teacher_one_step | lj_noisy | 0.519874 | 20/20 |
| lj100_local_dz | state32 | prefix_prediction | reid | 0.213811 | 20/20 |
| lj100_local_dz | state32 | reconstruction | reid | 0.951530 | 20/20 |
| lj100_local_dz | state32 | teacher_one_step | reid | 0.951251 | 20/20 |
| lj100_local_dz | state64 | prefix_prediction | depablo_low_temp | 0.853394 | 20/20 |
| lj100_local_dz | state64 | reconstruction | depablo_low_temp | 0.991859 | 20/20 |
| lj100_local_dz | state64 | teacher_one_step | depablo_low_temp | 0.991700 | 20/20 |
| lj100_local_dz | state64 | prefix_prediction | lj_noisy | -2.778996 | 20/20 |
| lj100_local_dz | state64 | reconstruction | lj_noisy | 0.520198 | 20/20 |
| lj100_local_dz | state64 | teacher_one_step | lj_noisy | 0.519131 | 20/20 |
| lj100_local_dz | state64 | prefix_prediction | reid | 0.350394 | 20/20 |
| lj100_local_dz | state64 | reconstruction | reid | 0.951530 | 20/20 |
| lj100_local_dz | state64 | teacher_one_step | reid | 0.951810 | 20/20 |
| lj100_local_dz | state128 | prefix_prediction | depablo_low_temp | 0.838624 | 20/20 |
| lj100_local_dz | state128 | reconstruction | depablo_low_temp | 0.991859 | 20/20 |
| lj100_local_dz | state128 | teacher_one_step | depablo_low_temp | 0.991818 | 20/20 |
| lj100_local_dz | state128 | prefix_prediction | lj_noisy | -5.117549 | 20/20 |
| lj100_local_dz | state128 | reconstruction | lj_noisy | 0.520198 | 20/20 |
| lj100_local_dz | state128 | teacher_one_step | lj_noisy | 0.518847 | 20/20 |
| lj100_local_dz | state128 | prefix_prediction | reid | 0.395671 | 20/20 |
| lj100_local_dz | state128 | reconstruction | reid | 0.951530 | 20/20 |
| lj100_local_dz | state128 | teacher_one_step | reid | 0.951918 | 20/20 |
| lj100_local_dz | velocity64 | prefix_prediction | depablo_low_temp | 0.343384 | 20/20 |
| lj100_local_dz | velocity64 | reconstruction | depablo_low_temp | 0.991859 | 20/20 |
| lj100_local_dz | velocity64 | teacher_one_step | depablo_low_temp | 0.991849 | 20/20 |
| lj100_local_dz | velocity64 | prefix_prediction | lj_noisy | -5.641306 | 20/20 |
| lj100_local_dz | velocity64 | reconstruction | lj_noisy | 0.520198 | 20/20 |
| lj100_local_dz | velocity64 | teacher_one_step | lj_noisy | 0.520271 | 20/20 |
| lj100_local_dz | velocity64 | prefix_prediction | reid | -0.328182 | 20/20 |
| lj100_local_dz | velocity64 | reconstruction | reid | 0.951530 | 20/20 |
| lj100_local_dz | velocity64 | teacher_one_step | reid | 0.951880 | 20/20 |
| lj100_local_dz | velocity128 | prefix_prediction | depablo_low_temp | 0.564907 | 20/20 |
| lj100_local_dz | velocity128 | reconstruction | depablo_low_temp | 0.991859 | 20/20 |
| lj100_local_dz | velocity128 | teacher_one_step | depablo_low_temp | 0.991855 | 20/20 |
| lj100_local_dz | velocity128 | prefix_prediction | lj_noisy | -14.032257 | 20/20 |
| lj100_local_dz | velocity128 | reconstruction | lj_noisy | 0.520198 | 20/20 |
| lj100_local_dz | velocity128 | teacher_one_step | lj_noisy | 0.520354 | 20/20 |
| lj100_local_dz | velocity128 | prefix_prediction | reid | 0.236453 | 20/20 |
| lj100_local_dz | velocity128 | reconstruction | reid | 0.951530 | 20/20 |
| lj100_local_dz | velocity128 | teacher_one_step | reid | 0.951754 | 20/20 |
| lj100_local_dz | velocity_node64 | prefix_prediction | depablo_low_temp | 0.834438 | 20/20 |
| lj100_local_dz | velocity_node64 | reconstruction | depablo_low_temp | 0.991859 | 20/20 |
| lj100_local_dz | velocity_node64 | teacher_one_step | depablo_low_temp | 0.991794 | 20/20 |
| lj100_local_dz | velocity_node64 | prefix_prediction | lj_noisy | -10.577249 | 20/20 |
| lj100_local_dz | velocity_node64 | reconstruction | lj_noisy | 0.520198 | 20/20 |
| lj100_local_dz | velocity_node64 | teacher_one_step | lj_noisy | 0.520858 | 20/20 |
| lj100_local_dz | velocity_node64 | prefix_prediction | reid | -0.036492 | 20/20 |
| lj100_local_dz | velocity_node64 | reconstruction | reid | 0.951530 | 20/20 |
| lj100_local_dz | velocity_node64 | teacher_one_step | reid | 0.951770 | 20/20 |
| lj100_observed_acceleration | observed_acceleration | prefix_prediction | depablo_low_temp | 0.976239 | 20/20 |
| lj100_observed_acceleration | observed_acceleration | reconstruction | depablo_low_temp | 0.991859 | 20/20 |
| lj100_observed_acceleration | observed_acceleration | prefix_prediction | lj_noisy | -0.048044 | 20/20 |
| lj100_observed_acceleration | observed_acceleration | reconstruction | lj_noisy | 0.520198 | 20/20 |
| lj100_observed_acceleration | observed_acceleration | prefix_prediction | reid | 0.926420 | 20/20 |
| lj100_observed_acceleration | observed_acceleration | reconstruction | reid | 0.951530 | 20/20 |

Teacher increment R2 across98frames/20validation networks, by [Reid,lowT,LJ]: state32 [.8984,.8678,.8794],state64 [.9191,.9430,.8482],state128 [.9244,.9528,.8346],velocity64 [.9916,.9895,.9856],velocity128 [.9931,.9914,.9848],velocity_node64 [.9919,.9919,.9902]. These aggregated increment scores accompany sourcewise/perframe metrics; smooth-motion baselines remain critical. Step100 teacher p-ratio almost equals persistence and AE. High teacher increment accuracy together with poor free rollouts supports exposure/drift concerns, not proof of causal sufficiency or solved dynamics. Larger models and velocity improved some local metrics without improving LJ free rollout.

Local dz selected epochs state32/64/128120/120/120;velocity6449(of69),velocity12829(of49),velocity_node64113(of120). Acceleration selected237/240; LJ free step100 −.0480 versus AE .5202 (single seed); Reid .9264,lowT .9762. It improves on several local-loss free rollouts but still fails LJ0.4 target; training objectives/budgets differ, so not architecture-only attribution. No new training launched by status request.

### data_mini stiffness short-prefix study — 2026-09-12

User replaces notebook05 input with new data_mini.tar.gz and requests separate node-position/stiffness optimization datasets. Registry audit:669 entries (381node_optimized,288stiff_optimized); sampled stiffness chunk has1500frames,240nodes,689edges, x[N,2], edge_index[2,E], edge_attr[E,4], legacy network.Box. Preserve stored edge channels exactly; no invented angles/rest lengths. Converter retains first50 frames without resampling, original archive and original frame counts retained; fit-only first20 prefix prevents temporal leakage. Conversion metadata/grouping determines deterministic stiffness120-cohort,20train20val80test, no response-based filtering.

Predeclared one2Dseed123MP2/reference16AE (hidden96,32tokens),60epochs/patience12lr1e-4wd1e-5 on frames0..19 only; frozen-AE delta-MLP64/staticmean16 propagators one_step and multistep8,30epochs/patience6lr1e-4wd1e-5,19transitions pertrajectory. Match existing denseReid recipe except new source/counts/horizon and single2Dseed. All normalizers/statistics and checkpoint selection restricted to prefix20; no p-ratio/strain supervision. Both propagators are fitted and frozen before test evaluation. Post-fit validation20/test80 at0..49: physical p-ratio R² from original directional sides quantile0.10, displacement/increment pooledR², validtotal; AE observed-frame reconstruction vs free rollout from0 distinguished. Test20..49 is temporal extrapolation beyond fit prefix as well as held-out networks. No final-test feedback, no seed SD.

Notebook notebooks/dynamics/05_dense_reid_small_steps.ipynb now a compact cached reader for this study, no outputs or execution; preserves early2/3/5 markers and visibly marks training end19, no clipping negative scores. Historical denseReid result artifacts unchanged. Harness hpc/experiments/mini_stiffness; pipeline gates full training behind conversion and2trajectory smoke; no interactive production wait. Exact converter/code/data hashes,cohort IDs and PBS dependencies follow in manifests/ledger.

Conversion sample validation: legacy Box roundtrip preserves x/edge_index/all edge_attr tensors exactly; stored columns0:2 match periodic source-minus-target vectors maxabs0, column2 norm maxabs1.07e-6, column3 stiffness invariant0→1499. Retained frames0..49 all checked for finite data, fixed topology/stiffness; outcome registry remains manifest-only. Group identity sorts edgepairs; one deterministic representative per topology group ensures split separation, requiring at least120groups. Both381node and288stiffness branches retained first50; full original archive preserved.
Archive SHA256 840c8175c83474b4f7c84236a72ed58d9a5e7bfeaedc2bea788ce5bd4b329474; corrected frozen converter SHA256 1d753c1ac24acf0163df7b3bc022a675e5807935b36570cffde43e87d60bbc43; conversion job 4682272.zeus-master. Initial prefreeze4682269 failed on seek in streamed CSV (no data outputs), preserved; superseded4682270 cancelled/finished without outputs, ledger retained. Corrected CSV materialization sample test passed.
Dependent smoke→full training pipeline 4682273.zeus-master accepted afterok:4682272.zeus-master; 8CPU16GB shared mendels_q for conversion and training, no hostpins. Training code manifest SHA256 45b4d4d395351b6085836ee9e0b51ed084e93d9c06125f7cdc527cdf218db332; protocol SHA256 8726822580cb8ff16117ca6df70d9e6023b52ae8162c2b2a858e2e66f1e64064. Dataset conversion still running at submission; full cohort checks/data hashes/prepared.json precede automatic smoke; any conversion or smoke error stops production. No converted-cohort or model-performance claim yet. Notebook cells parse without execution; leave cluster pipeline running.

### Mini-data conversion completed; pipeline metadata repair — 2026-09-12

Conversion4682272 completed both branch first50 files and120 distinct-topology stiffness cohort first20/first50; prepared.json and conversion manifest present. Training4682273 failed in smoke before anyfit: KeyError label; converter emitted source labels at manifest top level instead of nested source. Root moved four fields dataset_name/source_name/label/coordinate_normalization into source, saved prepared_before_label_fix.json, and corrected live converter (frozen historical snapshot unchanged). Failed smoke retained failed_attempts/4682273/d2_s123_smoke. No tensor data changed or reconversion needed. Revised prepared SHA256 c86e1f554a5cf16f4e1a413a66658c812f1fe28c0f7c36a5b4cda098277dda7c. Retry uses same scientific frozen code and existing converted data; no production was trained by failed job.

User clarified canonical mini datasets must retain full1500frames, then capped each branch at200trajectories. Full200conversion is independent of the existing first20/50 experiment inputs. Stiffness200 selection must include existing120 distinct-topology cohort; remaining80 unused by current20train20val80test study. Both branch fullsets use deterministic response-independent selection and preserve original archive/provenance; no truncation to50in canonical files.

Retry4682274 passed smoke fits but failed post-fit reload because resolve_existing_path unnecessarily searched for deleted pyproject.toml even for existing absolute dataset paths. Narrow canonical fix resolves existing absolute paths directly and raises for missing paths; relative-path behavior unchanged. AST-isolated filesystem checks passed; no pyproject restoration. Prior smoke retained failed_attempts/4682274. New frozen code_v2 manifest SHA25605f96d00f26f1b3dcc4b95179d82893dd7423eebf35b5b6f0b29ea9a20c10b23. Pipeline4682276 smoke completed16.54s with bothpropagators/frozenAEchecks and50frameevaluation; full d2_s123 production has begun. Stop production monitoring.

Full manifest clarification: all288stiffness records have1500rawframes and288distincttopologies; all381node records have500rawframes and231distincttopologies. Earlier1500-per-branch wording extrapolated incorrectly from stiffness samples; corrected. User informed that full canonical200 selection will retain200×1500stiffness and200×500node, no padding/interpolation. Choose200 distinct topologygroups for each, with stiffness retaining prior120cohort. Original first20/50experiment unchanged.

Full canonical200 conversion4682277 submitted shared mendels_q8CPU64GB/placefree:shared,24h; conservative memory request for full graph-object retention and torchserialization (~400000frames). Frozen fullconverter includes its canonical-frame helper; exactsource/PBS/archive/prefixmanifest hashes in fullconversionledger. Tiny deterministic selection check:200node topologygroups of231;200stiffness of288, ordered first120 stiffness paths exactlymatch currentstudycohort. Outputs mini_node_optimized_200_500.pt and mini_stiff_optimized_200_1500.pt; manifest mini_data_full200.manifest.json. All actualframes preserved, nointerp/padding; per-frame schema/finite/topology/stiffness checks runoncluster. Fullconversion pending, no completionclaim; existingprefixtraining4682276 proceeds independently.

### Mini canonical conversion and stiffness study completed — 2026-09-12

Full conversion4682277 completed:200node×500frames (~1.5GB),200stiffness×1500frames (~6.9GB); exactcounts/hashes/selection in data/mini_data_full200.manifest.json. Training4682276 completed1133s,peakRSS2.05GiB. Cached final-test results only, no newinference/notebook execution. Single seed123,80/80valid all reportedentries; all fitting/selection restrictedframes0..19. Atframe19 p-ratioR²/displacementR²: AE .5773/.9338,one-step .5466/.9172,multistep8 .5583/.9320. Atframe49: AE .1987/.6733,one-step .1936/.8655,multistep8 .1050/.8527. Here new AE trainedonly20frames also loses response accuracy outsideprefix; one-step rollout almostmatches AE p-ratio at49, while higherdisplacementR² doesnotimplybetterphysicalresponse. No seedSD or final-test-basedmodelselection. Notebook05cachedtables ready foruserexecution.

### Mini stiffness early-frame diagnosis and notebook view — 2026-09-12

User requests p-ratio plot limits0..1 even though negatives hidden; notebook05 now linear0..1 p-ratio panel, physical position/displacement MSE panel=SSE/(2×totalnodes), compact table retains negative R² and validtotal. No new inference/figure export/notebook execution. Cached80test trajectories,seed123,all80/80 response pairs atframes1..5/19. AE p-ratioR² frames1..5 −2.830,−6.346,−6.274,−4.778,−3.037; one-step−2.992,−6.199,−5.761,−4.301,−2.758; multistep8−2.702,−5.223,−4.732,−3.589,−2.432. Thus failure already occurs in AE. AE frame0 residual RMS9.74e-5 versusGTframe1 displacementRMS5.52e-5. Atframe5 AE responsebias−.09060,predSD.01880 versusGTSD.04852,responseRMSE.09687. AE positionMSE frame5 5.45e-9 versusframe19 1.34e-7 while responseR² improves−3.037→.577: small coordinate error alone doesnotestablish goodresponse. Small early deformation, compressed/bias response predictions and narrower GTspread support sensitivity to reconstruction error; no claim of complete causal decomposition without boundary-strain/predicted-coordinate analysis. No new model training or test-based selection.

### Separate node-position optimization study — 2026-09-12

User requests separate node/stiffness notebooks. Preserve completed stiffness05; add05b_node_optimized_small_steps.ipynb and mini_node study. Exact recipe matched to stiffness (2DMP2AE/reference16hidden96tokens32,60epochs/patience12, frozenAEdeltaMLP64one_step/multistep8 30epochs/patience6,seed123; alllearningrates1e-4wd1e-5). Node cohort is ordered first120 of existingdeterministic200 distinctnode-topology subset; use originalfirst50cache mapping byarchivepath for cheap preparation.20train/20val/80test; frames0..19only forfit/stats/selection,0..49postfit. Fullnode200×500canonicaldatasetunchanged; noresponsefiltering, no mixedT/LJ training. Bothmodelsfrozen beforetest. Cohorts differ between node/stiffness studies, so this is not paired causal comparison.

Notebook05b mirrors p-ratio0..1 view and physicalMSE with earlyframes2/3/5 markers; tablepreservesnegatives; noexecution/figureexport. Existing stiffness-specific earlyfailure explanation notcopied to node notebook. Pipeline4682294 accepted8CPU16GBsharedmendels_q/free:shared; prepare→smoke→full. Frozenmanifest SHA25659dd09d25f2325cfc1a5c7b2781021efb70f7f1e26ffaa6f087dc6001643ee9d; protocol SHA256672f5028e5cf24e0f6bdb45d3dda1640b249e2626415d5a75c367ceef2b0d0c1. Exactpreparationpaths/hashes/selectedrecords emittedprepared.json beforefit. Productionawaitssmoke gate; nooutcomeclaim.

Node pipeline4682294 preparation verified120distinctnetworkcohort and20/20/80first20/50boundaries; prepared SHA25624ab01f1f9569f649abd0733fa8a24b0f97eaa37d35eca46b32d52ca88c501b4. Smoke completed16.047s,peakRSS1345860KB,bothfrozenAEpropagators and50framevalidationpassed. Full d2_s123 AEtrainingbegun; stopproductionmonitoring, results pending.

User clarified one notebook for both datasets:05 now has separate stiffness and node sections using shared plotting/loading functions; removed newly created05b. Training/data remain separate and unchanged; p-ratio0..1 and physicalMSE preserved. Cells syntax-checked only, no notebook execution.

### Frozen AE reference-offset diagnostic — 2026-09-12

User requests deeper early-reconstruction investigation; keep2Dlatent/frozenAE. Validation-only20networks each mini_stiffness/mini_node,seed123,frames0/1/2/3/4/5/10/19. Test original decodedpositions, reference-subtraction pred_t−pred_0+true_ref, and translation-only removal pred_t−mean(pred_0−ref) as a response-invariant control. Physical-inverse/originalsidequantile.10 unchanged. Report p-ratioR² validtotal, physicalcomponent MSE, boundary-node MSE, width/height changes/errors, alignment oforiginalframeerrorwithreferenceoffset, and dominant-axis branchswitchcounts. Established estimator uses raw width/height changes and min-magnitude reciprocal ratio, not independently normalized engineering strains; do not silently change it for this diagnostic. Exactreferencezero andtranslation-invariance checks included. No fitting, checkpointselection, finaltest or notebookexecution; cached AE/recipehashes and snapshot/PBS logged. Objective is to distinguish persistentoffset fromchangingearly errors and relativeboundary response error.

Frozen AE audit4682320 completed13s/824880KB,960rows(2sources×20val×8frames×3variants); code manifest SHA2566b4069bf9e344a8b9ada688995748ff503e4ee96f6f7002424f5969ab070a462. Original-vs-anchored pR² at1/5/19: stiffness−1.852/−4.745,−3.947/−5.370,.548/.597; node−29.359/−46.595,−22.422/−24.542,.327/.345; every20/20valid. Translationcontrolpreservedresponse, no originalbranchswitches at1/5/19. Exact parity ofneworiginalp withcachedvalidationresults (maxdifference0); physical-inversemaxabs 3.183085937052965e-07. Reference subtraction helps somepositionMSE butworsens earlyp, so notsimpleoffsetfix. Frame5meanboundaryratio(pred/true):stiffnessy.628,x1.154;nodey.487,x1.415. Underpredictedtransverseexpansion andexcesscompressionexplain lowpredictedp directly; underlyingtraining/representationcause notuniquelyestablished. Allmodelsfrozen/no newtraining/notebookoutputs;fulltables/README in mini_ae_audit.

### Frame-balanced coordinate AE fine-tuning pilot — 2026-09-12

User authorizes bestnextstep under strictnoexpertobservablesupervision/selection rule. Fourshortfits: twoexisting2D AEs(mini_stiffness,mini_node)×uniformcontinuation/balancedframes,seed123. Frozenstartingcheckpoint+normalizers; AEweights fine-tuned, architecture2DMP2/reference16 unchanged. No posthocreference subtraction (previousaudit worsenedearlyp). Training20networks×frames0..19,validation20only,no finaltest. Frameenergy is training-only per-network mean squared normalized displacement divided byfrozen targetstd; flooredat.04medianpositive-frameenergy, inverseweights normalizedmean1. Frame0 includedwithfloor. Objectiveandcheckpointselection both weighted per-graph reconstructioncoordinateMSE; uniformcontrolweight1. Adam1e-4wd1e-5clip1,30epochs/patience8,batch32,minimprove1e-8,epoch0eligible. Normalizers fixed; p-ratio/strain absentfromweights/features/loss/selection. PostfitAEpR²,physicalMSE/R²,validtotalat0..19,sourcewise single-seed. No propagatorchange/notebookexecution. ProtocolSHA256 9b10077d49906a42aadd9a5bc1e33e749222198744c714ffe27d8a65aa165078. Smokesgateproduction; scientificrunner hpc/experiments/mini_ae_frame_balance/run.py.

Frame-balance immutablecode_v1 manifest SHA256f572e56d43cf7cf313cc36838cdbff335d7e7e8c81f05ef3fe58e7bbbb82787f. Smokes4682323(stiffnessuniform),4682324(stiffnessbalanced),4682325(nodeuniform),4682326(nodebalanced) submitted shared4CPU4GB; fullfitsgated oncompletevalidationevaluation andnormalizer/originalcheckpoint invariants.

Allfour frame-balance smokes passed exit0:finitepositive20weights, energyfloorsstiffness.0351915/node.0342468, unchangednormalizers/originalcheckpoint,40pernetwork/20perstepvalidationrows. Runner1.785–2.059s,PBS10–11s,RSS1035280–1165084KB. Production4682327stiffnessuniform,4682328stiffnessbalanced,4682329nodeuniform,4682330nodebalanced acceptedRunning4CPU4GB/shared. Exactcommands/IDs/dependencyhashes in mini_ae_frame_balance/job_ledger.json. No productionwait or resultclaim.

### Frame-balance pilot completed — 2026-09-12

Allfour production4682327–4682330 completed, nofailedartifacts; everyarmselectedepoch30of30 (budgetcap,notconvergenceproof). Originalcheckpoint/normalizers unchanged. Cachedvalidation20/20validperreportedframe,seed123,no finaltest ornewinference. p-ratioR² atframes1/3/5/10/19: stiffnessoriginal[−1.852,−8.078,−3.947,.562,.548],uniform[−2.993,−1.612,.267,.945,.903],balanced[−1.974,−.254,.633,.947,.850]; nodeoriginal[−29.359,−41.803,−22.422,−1.244,.327],uniform[−23.131,−2.836,−5.305,.617,.842],balanced[−39.395,−1.139,−1.299,.652,.599]. Stiffnessframe5/19physicalMSE original4.075e-9/1.245e-7,uniform1.439e-9/3.083e-8,balanced7.768e-10/4.409e-8; nodeoriginal1.572e-8/7.418e-8,uniform2.382e-9/4.353e-8,balanced1.236e-9/6.753e-8. Extra training alone improves substantially; framebalancing improvesframe5againstuniform buttradesoffframe19anddoesnotresolveframe1/nodeearlyresponse. No blanketbestweighting/convergenceclaim. No propagatorfits/notebookchanges/newjobs fromstatusrequest.

### Expand mini investigation to100frames — 2026-09-12

User requests moreframes andcontinuedinvestigation. Extend both fitting andevaluation toexactframes0..99, maintaining original20/20/80identities and2Dlatent. Dataprep4682337 submitted8CPU64GBshared tosliceexistingfullcanonicaldatasets sequentially; no resampling, exactfirst120cohortchecks. Source100preparedmanifests retain full/prefix/codehashes.

FourAEarms2sources×uniform/balanced allstartfromsameoriginal20frameAE per source, not mode-specific30epochfine-tunes. Keeporiginaltraining-onlynormalizersfixedforcomparison;60epochs/patience12Adam1e-4wd1e-5clip1batch32. Balanceweights use100training-frameenergies withfloor .04medianenergyframes1..19, retainingprior earlyfloor; normalizeinverseweights mean1 over100frames. AEcheckpointselection matchingweightedcoordinate validationloss only. Noresponse/strainfeatures,weightingorselection. EachAE thenfrozenfor two latentdeltaMLP64/staticmean16propagators(one_step,multistep8),99transitions/source,60epochs/patience12lr1e-4wd1e-5,selectvalidationlatentloss. All8propagatorspredeclared. PerAE bothpropfitsfreeze before80testevaluation; allAEandfree-rolloutphysicalp-ratioR²/MSE/R² at0..99withvalidtotal,one seed noSD. Previouslyinspectedtestcohort is heldoutdevelopment, notfreshblindtest; no feedbackduringfitting. Budgetandlengthincrease together; historicalcomparisonnotisolatedcausalframeeffect.

ProtocolSHA256 19fc12a7a2d8a6d63d46db7bbb720e1b28db0c0a23997a8272d947f9d20b2646. Notebook05now100-framecachedreader,sameone-notebooktwo-datasetstructure; separate ordinary/balancedcolumns, pR²0..1/MSE, early2/3/5markers. Noexecution orfiguresaved; oldresultsretained. TrainingpipelinesgateAE+bothpropagatorssmoke beforefull; results pending.

100frame productionpipelines4682342(stiffnessuniform),4682343(stiffnessbalanced),4682344(nodeuniform),4682345(nodebalanced) accepted8CPU16GBsharedafterokprep4682337. Frozenmanifest SHA256433fa444d79375991148e729d12ccb487c23c024f8ff242333e96f202025a050; protocol SHA25619fc12a7a2d8a6d63d46db7bbb720e1b28db0c0a23997a8272d947f9d20b2646; job_ledger.json exactcommands/deps/hashes. Allfour automaticAE+bothpropagator smoke gates passed through99 (200perstep rowsperstrategy, AEunchangedassertion); fullproductionbegun. No failures, no productionwaiting; newmetrics pending.


### Mini100 one-step-only scope and shared plotting theme — 2026-09-12

User retired the 8-step propagators from the current study. At the operational check, jobs4682342–4682345 were already terminal F/Exit_status0 with all four one_step completion and test CSV artifacts present; no cancellation or retraining was needed. Live mini_100 propagation and smoke checks now require only one_step. Frozen code_v1, original protocol, and historical multistep8 results are preserved; exact operational changes are recorded in `notebooks/results/mini_100/operational_change_20260912_stop_multistep8.json`. Notebook05 now compares AE reconstruction with one-step autonomous rollout only, retaining both datasets and both AE weighting arms. No new metric analysis or model selection in this change. Shared `lss.plotting.apply_editorial_style(mode)` supports light/dark; active dynamics and engineering notebooks expose PLOT_THEME at the beginning. Lightweight theme rendering and code-cell syntax checks passed; no notebook execution or figure export.


### Mini shared originals and mixed-temperature transfer — 2026-09-12

User requests fresh2D MP AE+one-step propagator fits and a clean notebook with single-network demonstrations, shared source-wise responseR²/MSE, latent z0/z1 associations to p-ratio and physical x/y boundary deformation, and matched unseen-network comparison of stiffness-only versus joint-original fits. Explicit confirmation: train only originals; mixed-T excluded from normalization, fitting and selection. No expert observables in inputs/loss/selection. All200frames0..199 used without resampling. Four predeclared arms single_stiffness/single_node (train identity0 only, validation20..39), stiffness_only (20stiffness originals), joint_original (20stiffness+20node originals); validation20/source, test80/source identities40..119, unused120..199. One seed123; prior-inspected held-out development, not freshblindtest. Equal epochs/countper-source, joint has moregraphs, not a controlled total-data causal comparison.

Architecture MP2/reference16,2Dlatent,hidden96,tokens32. Fresh initialization then1ordinaryAdamW warmup epoch and60maximum frame-balancedAdam epochs/patience12,lr1e-4wd1e-5batch32clip1; source-wise train-only inverse normalized displacement energy withfloor .04medianframes1..19 and source-mean-one weights. Select mean weighted validation source coordinate MSE,min1e-8. Frozen training normalizers afterwarmup. FrozenAE propagator deltaMLP64/reference-mean16, no source/temperature input, one-step latentdelta MSE,60max/patience12lr1e-4wd1e-5,199transitions; val latentlossselection. No8-step variants. Allfits frozen before productioncollectors. Exactrecipe `hpc/experiments/mini_shared/protocol.json`.

Dataaudit4682393 succeeded: four200×200files, allfinite coordinates, paired topology equal atall200frames for200pairs/source, first120node/stiffness topologies distinctwithzerooverlap. Unmodified trainval40/test80caches, hashes and temperatureassignment/MDprotocol in `notebooks/results/mini_shared/data_manifest.json`. Mixed T={.1,1,5,10,20,30}K,counts34/34/33/33/33/33,assignmentseed904297,200MDsteps/frame,dt.01,compressionincrement2e-5,noLJ. Originalsourcechunk/ID metadata retained; mixed identities established via source_index plus topology. PeakRSS3070212KiB. Audit4682391 failed on missingmixedsource_chunk assumption beforecaches;4682392 completedaudit;4682393 finalizedcollectorcontract andcrossbranchoverlap. Failures/logs retained.

User additionally requests quick single-network transfer: eachfrozen singlemodel evaluated on matchedmixedID0 (response trace, no across-networkR²), and20unseenoriginal/mixed identities40..59 (pR²/MSEwithvalidtotal). This separates same-network temperature transfer from unseen-network generalization; no extra fitting. Postfit physical endpoint p-ratio estimator fixedframe0sidesquantile.10 preserved; physical inversion checked. Latent coordinate associations descriptive, not intervention claims; raw axes across AEs arbitrary rotation/sign/scale. New notebook `notebooks/dynamics/06_mini_shared_latent_dynamics.ipynb` reads cachedresults only, sharedlight/darktheme, pR²ylim0..1. Notebooknotexecuted; training/evalresults pending.

Mini_shared submission confirmed: fitting pipelines4682399(single_stiffness),4682400(single_node),4682401(stiffness_only),4682402(joint_original); collectors4682403–4682406 respectively, eachafterok ALLfourfitjobs. All8CPU16GBsharedmendels_q/free:shared. Frozen code_v1 manifestSHA256459cf061ce9f6ce0e3149d7c6c2a1229ddbbda91ae209bf11edbcef7e60d59bc; protocolSHA2563c2259382e905c968cd9513b60db2ecc9bf850754d44e6507cb84fed68b5e617; data_manifestSHA25622c1885f87a79260b7c7cf2a2d9040f04165dc0f08ee9d0125e6f3029dd78cae. Exactcommands/dependencies/status in job_ledger.json. Firstboundedcheck: all4fitPBSrunning, first3smokefitscomplete, jointsmokeAEcomplete/propagatorprogressing; noobservederrors. Productiongatedonsmokeevaluationcompletion. No fulltrainingwait or outcomeclaim.


### Additional all-four mini training arm — 2026-09-12

User explicitly authorizes joint_all as an additional comparison if original-only transfer fails. Original-only arms and frozen code_v1 remain unchanged. New arm includes stiffness_original,node_original,stiffness_mixed,node_mixed with20train/20validation/80test trajectories per source, identical paired-network split boundaries and seed123, frames0..199. Same2D MP AE/frame-balanced coordinate loss and frozen one-step latentdelta propagator recipe; no temperature/sourceID input or expertobservable supervision. Training-only normalizers and validation selection now include mixed sources for this arm only. Therefore joint_all mixed results are held-out network performance with mixed-T training exposure, not zero-shot temperature transfer. More source trajectories imply greater training exposure at the same epoch cap; no exposure-matched causal claim. Newcode_v2 and separatejobledger preserve originalrecipe/provenance. Notebook06 MODEL switch supports joint_original or joint_all; noexecution or resultsclaim.

Joint_all fitting4682407 accepted/running; collector4682408 heldafterok4682407.8CPU16GBsharedmendels_q/free:shared. Immutablecode_v2 manifestSHA25626a82b1596f6a6052107cb6b9d077f873e3a0eb21ad7f27f143c7ba997b01acc; protocolSHA25611d3b9c73a80166384a1a8dcb6873db074cf677432becfa21d2963795d8a2fbd; dataSHAunchanged22c1885f87a79260b7c7cf2a2d9040f04165dc0f08ee9d0125e6f3029dd78cae. Separate joint_all_job_ledger.json contains exactcommands/dependencies. Initialjoblogempty, smokeoutcome notyetknown. Existing4682399–4682402 stillrunning anduntouched. No productionwait or metricclaim.


### Mini shared completed results — 2026-09-13

Allfivearms fit_completed and completed artifacts present. ReadcachedCSVsonly; no newinference/notebookexecution. Source-wise horizons99/199, AE/rollout, validtotal andsecondarymetrics collectedin notebooks/results/mini_shared/brief_20260913.csv. Seed123single-run, noSD. Heldout80/80valid each reported main source/horizon. Joint_original at99 AE/rolloutpR² stiffnessoriginal .987896/.832477,nodeoriginal .981239/.950737,stiffnessmixed −.010705/.088865,nodemixed .085782/.108923. At199 stiffnessoriginal .971782/.833843,nodeoriginal .963663/.922629,stiffnessmixed −.086968/.057466,nodemixed .094998/.332096. Thus strong original-source AE and rollout, weak mixed transfer under frozen endpoint estimator. Stiffness-only at99 AE/rollout stiffnessoriginal .984690/.832050,nodeoriginal .731336/−4.417131; adding node training substantiallyhelpsnode rollout. Joint_all AE androlloutpR² nearzero/negative onallfour (range−.149to.006at99), so addingmixed didnotfixthisrecipe anddegradedoriginals; causeunresolved, notproofarchitectureincapacity. Single-network fits donotgeneralize to20unseen originals/mixed: all99AEandrolloutpR²negative,20/20valid. Same-network pairedtransfer isdistinct andnotassessed by thisbrief. Mixed scores here are savedphysicalendpoint fixedframe0sidequantile.10 p-ratio, not across-frame thermalregression; do not conflateestimatornoise withirreducibledynamicsfailure. No newmodelselection or traininginitiated.


### Mixed-T response corrected to trajectory linear fits — 2026-09-13

User explicitlyrequests mixed-T p-ratio from fulltrajectory linearfit toreduce thermalnoise. Postfit-only reevaluation ofexistingfivefrozen mini_shared arms; no retraining/normalizerchange/checkpointselection. New thermal_response.py matches existing thermalengineering frame_time_ols_p_ratio: fixedframe0q.10boundarygroups, physicalcoordinateinversion, width/height normalizedbyfirstfinitevalue, twoOLSstrain-vs-frame fitswithintercepts,p=−slope_y/slope_x,>=8finiteframes andabsolute fittedaxialtotalstrain>=1e-3. Undefinedprefixes retainedasNaN withvalidtotal. R²curveat t usesonlyframes0..t;199usesall200. Mixedlatent p_ratio usesfulltrajectoryfit (retainsendpointcolumn); x/ydeformation staysframewise. Original endpoint metrics reusedunchanged. These estimators have explicitlydifferent normalization/branchdefinitions; cannotattributeallscorechange solelytosmoothing.

Oldendpoint artifacts andbrief conclusions preservedashistorical. Refreshedtree notebooks/results/mini_shared/thermal_fit; recipe.json describesestimator/tests. Notebook06nowreadsthisnewtree; noexecution. Lightweighttests: exactagreementexistingthermalmetric at1/8/30/99/200frames, analyticpositive/negative response, flatcompressionundefined, changedfutureframesdonotalterearlierprefixfit. Need frozencheckpointreevaluation forpredictedwidths/heights; existing CSVshadonlyendpointp,insufficienttorecovertrajectoryfits. BulkreevaluationonsharedHPC, outputs/metrics pending.

User requested existinggraph_utils implementation. Checked installedpackage andfreshGitHubmain+remoteheads: both734c6b81b5cddc539d1fad2e465e333f45ee5a90, onlymain, endpointhelpers only. No packageupgrade needed. Removed duplicatefitmath fromnewadapter; delegate directly toexisting hpc/experiments/ml_only_engineering/thermal_metric.py::frame_time_ols_p_ratio, snapshottedverbatim/hashpinned inreevaluationcode. Adapterrepresentscachedwidth/heightasfourboundarymeans, mathematicallysufficient forsamefunction. Directscientific-environmentimport andanalytic/undefinedprefixchecks passed. No changednumericalestimatordefinition; newjobsstillpostfitonly.

Thermalresponse refreshsubmitted:4682602single_stiffness,4682603single_node,4682604stiffness_only,4682605joint_original,4682606joint_all; evaluationonly, no8-steporothertraining. Snapshot thermal_fit/code_thermal_fit_v1 manifestSHA256d6e854751490f2ee3d05bddfbf52e62ab52823cb4bc74e8faede3ebf8d9680df; existinghelperSHA256e4b2a6af2ba9927a5ff8547eee58b34457674941b1efea2dcfa714cefba910bd; exactjobs/hashes inthermal_fit/job_ledger.json. Strictcohort/endpointprediction/displacementidentitychecks appliedincludingpairedmixedID0 fromtrainvalcache. Outputs pending.

Notebook06 adds absolutePearson/Spearman heatmaps bysource atuser-chosen CORRELATION_FRAME(default99),2latentrows×3observables,shared0..1scale,finitepaircounts andundefinedconstantcells. Eachnetworkcontributesonce perframe/source; avoidsconfoundingpooledtimeprogress. Signedcoefficientsretainedinheatmap_correlations; no p-values or modelselection. Removedlargeperframecorrelationtabledisplay, retainedscatters. Syntaxcheckedonly; notebooknotexecuted.


### Thermal refresh launcher recovery and notebook paths — 2026-09-13

User reported missingthermal_fit/single_stiffness/demo/per_network.csv. Logs4682602–4682606 showargparseinvalidchoiceemptyarm: launcher passedLSS_ARM empty, allfailedbeforeinference/output. No oldresults/checkpoints modified. Recovered evaluation-onlyjobs4682612single_stiffness,4682613single_node,4682614stiffness_only,4682615joint_original,4682616joint_all bindarms explicitly. Eachcreatedrefresh_recipe.json confirmingnonemptyarm andcorrectfrozenmodelpath; fullcompletionnotyetclaimed. Failedsnapshot/attempt and recoverykeptinthermal_fit/job_ledger.json. Notebook06originaldemoreads ORIGINAL_RESULTS directly; thermalplotsseparatedintosubsequentcell withexplicitpending-evaluationnote. Existingoriginaldemofiles andallcodecellsyntaxverified; no notebookexecution/fallbacktomislabelledendpointthermalresults.


### Cached latent geometry interpretation — 2026-09-13

User requests concise paper interpretation, nojobs/notebooks. Inspected same80heldout original networks/source acrossstiffness_only andjoint_original, seed123all200frames. PertrajectoryPCA inraw2Dcoordinates: medianPC1variancefraction node .995598→.999440, stiffness .998896→.999570. PrespecifiedexampleID40 node .996096→.999460; stiffness .999742→.999712. Saved exactrows inmini_shared/latent_geometry_comparison_20260913.csv. Bothrepresentations trace predominantly1Dpaths; jointdoesnotshowincreased2Dspreadasnecessarybenefit. CoordinatePCA notinvarianttoarbitraryrescaling andnotintrinsicdimensionproof. Cachedframe99AEpR²node .731336→.981239, rollout −4.417131→.950737; stiffnessAE .984690→.987896,rollout .832050→.832477,80/80valid. Supports broader predictivecoverage inthissingle-seedcomparison; cannotisolate latentgeometryfromdecoder/staticcontext/propagator retraining or increasedtrainingexposure. No claimdisentanglement or mechanisticcausality. PrimaryliteraturecheckedKornblithetal2019 representationcomparison (PMLRv97): representationcoordinateshaveinvariances,rawaxisdifferencesnotaloneinformationgain.


### Mixed linear-fit failure diagnosis at frame100 — 2026-09-13

Verified refreshed joint_original/joint_all completed artifacts andcachedprefixfitdiagnostics; no inference. Atframe100 all80mixed trajectories eachhave101finiteframes inGTandpredfit. Thusfituses0..100, notendpoint. joint_original node_mixed AEpR².834272 butonly10/80validpairs; stiffnessmixed AE−.088317with19/80. GTvalid76/80node,71/80stiffness. MedianfittedaxialstrainGT node−.00205631/stiff−.00201891, AEpred−.000254831/−.000053806; muchweakerdecodedcompression causespredminimum1e-3axialstrain gate torejectmost. Do notinterpret highnodeAEconditionalR²asgoodfullcohortreconstruction; changingvalidsubsetcanmakecurvesirregular. Rolloutvalid76/80node,71/80stiffness,pR² .049244/−.013706. Rolloutmedianaxialslopes−2.00977e-5/−2.28129e-5 nearGT−2.05631e-5/−2.01891e-5 buttransverseslopedistributioniscompressedrelativeGT. Linearaveragingdoesnotcorrectbiasedpredicteddeformation anddoesnotguarantee eliminationofslowthermalvariation. Originalendpointchecks/refreshreceipts preserved; noadditionaltrainingfromthisquestion.


### Ground-truth mini original/mixed data notebook — 2026-09-13

User requests paired200frame ~3sGIFs andp-ratiohistograms overallnetworks. Data-onlypreview4682624 completedpilot+full~116s,shared8CPU16GBmendels_q/free:shared; prior4682623failedonGIF filename-extensionencodingbeforecompletion,preserved. No models/fitting/selection. Newnotebook07_mini_data_original_and_mixed_temperature.ipynb reads notebooks/results/mini_data_preview/{networks.csv,frame_series.csv,metadata.json}.800networkrows,200persource(node_original,node_mixed,stiffness_original,stiffness_mixed);160000framerows. Samefixedframe0q.1sides endpointandexistingthermalOLSfull/prefixestimators appliedtoALLfourphysicaldatasets, includingvalidcounts; comparabilitynotes explainrawendpointvsnormalizedstrainfitdefinitions. Metadatarecordsfullinput/helper/codehashes,widthvsboxdiagnostics,resourceusage andmixedrestlength-rebuild/zeroangleprovenancecaveat.

FourpairedGIFs preselectedfirstsourceindexatT.1and30K(categorynode/stiffness,IDs0and24each), withoutresponsefilter; savedalongside notebook in titlefolder Mini data — original and mixed temperature. Sharedphysicalscales, periodicminimum-imagesegments, noexaggeration. Rootindependentlyverifiedall4files200framesand3000ms andeachselectedsourcecurve200rows; CSVsourcecounts200each,originaltemperatureblank(actualTnotrecorded). Agentpostprocessedlabels mixed_temp→mixed andclearedmistakenpaired-temperaturemetadataonoriginalrows withoutrecomputation; preservedcorrectionrecord. Notebooksyntaxchecked, notexecuted; nofiguresexportedapartfromrequestedGIFs. Outputsreadyforuser.


### Mixed-T historical p-ratio estimator parity — 2026-09-13

User requested the same mixed-T response estimator as the earlier successful
06b transfer study. The historical0.901 original checkpoint, exact code and
30-trajectory split remain unavailable, so it cannot be exactly replayed.
The preserved five-seed2D reconstruction was independently reaggregated from
raw per-network frame100 rows: mixed-T autonomous endpointpR²
0.9041634848±0.0115603800,20/20valid per seed3456456/123/456/786/2026.
All stored primary and explicitly labelled endpoint columns agree.

Notebook06 endpoint values were independently recomputed from cached physical
fixed-frame0 q.10 side widths/heights using the historical symmetric minimum-
reciprocal displacement formula. NaN patterns agree across64,000 mixed rows;
maximum absolute disagreement at reported frames99/199 is2.074e-13 (the
all-frame maximum8.637e-7 occurs near zero deformation at very early frames
from CSV roundoff). Thus the preserved endpoint metric is numerically
equivalent for the cached positions. The full-trajectory normalized-strain OLS
metric is not equivalent and remains a separately labelled auxiliary
diagnostic.

Under the like-for-like endpoint estimator, joint_original mixed-T frame99
AE/rolloutpR² is0.085782/0.108923 for node and-0.010705/0.088865 for stiffness;
frame199 is0.094998/0.332096 and-0.086968/0.057466,respectively,all80/80valid.
Therefore estimator mismatch does not explain the failed recovery on the new
small-step data. Notebook06 now reads original endpoint caches for its primary
mixed-T plots; stale OLS outputs were cleared and code syntax checked, but the
notebook was not reexecuted. Audit script/result:
`tools/analysis/audit_mixed_pratio_estimator_parity.py` SHA256
593f5ad6780054a7130d2b5842f0b3325fd759862bb012c2c920a8e79b4391ca and
`mini_shared/mixed_pratio_estimator_parity_20260913.json` SHA256
acf575d055a0858b878fa1b5605780c126e5218bd8e14ff1ec0b729f3fef4dee.
No inference, training, checkpoint selection or final-test access.


### Uniform-frame mini shared and low-T-only extrapolation pilots — 2026-09-13

User requests evaluation at the 200th stored frame (frame199) with the
historical physical endpoint estimator, while removing the large inverse-
deformation early-frame emphasis. Two single-seed123 pilots use all frames
0..199 and exactly unit post-warmup weight for every training frame/source.
Architecture, 2D latent, normalizers, optimizer, 60epoch/patience12 budgets,
and frozen one-step delta propagator match mini_shared/joint_original. Model
selection remains uniform validation coordinate MSE and validation latent-
delta loss only; p-ratio/strain never enter training or selection. Mixed-T is
excluded from fitting, normalization and selection and is evaluated only after
the checkpoints are frozen. Primary post-fit reporting is source-wise AE and
autonomous-rollout p-ratio R2 at frame199 using physical coordinates and fixed
frame0 q.10 sides, with valid/total counts. Test80 is previously inspected
held-out development data; each one-seed result is preliminary with no SD.

Joint-original uniform retry2 trains20/validates20 for both
stiffness_original and node_original; fit/smoke job4682637 and dependent
collector4682638 are accepted (mendels_q,8CPU,16GB,placefree:shared). Frozen
code_uniform_v3 manifest SHA256
3ffdedb155ece2c339bdb7d59d0513b2693bb066ac4067c7e6c7b6102ce615ae;
protocol SHA256
42ad7396e411b73ae8e3e8f903a005bf710e342d462043da3e3ed2902a138116;
exact provenance/status in mini_shared/uniform_retry2_job_ledger.json.

Low-temperature node-only retry1 trains20/validates20 node_original networks
and evaluates exactly node_original and node_mixed test80, directly testing
dePablo/node-optimized low-T to mixed-T extrapolation without stiffness-source
training. Fit/smoke job4682639 and dependent collector4682640 are accepted with
the same resources. Frozen code_node_uniform_v2 manifest SHA256
558ab83e6ebf0e9bb169e7d939458f22200866a2b109ff93b14e45a0e2303356;
protocol SHA256
587c1443f3f3b4329b1237b6d5c16d6f5c8edbb94c607dd711f0383f7eb90e63;
exact provenance/status in mini_shared/node_uniform_retry1_job_ledger.json.

Failures are retained. Initial joint job4682630 failed in smoke because the
parity assertion compared intentional smoke propagator limits1/1 against
production60/12; collector4682631 dependency-failed. Joint retry1 job4682633
passed smoke fit/evaluation but failed before production because PBS logging
pre-created the protected result directory; collector4682634 dependency-
failed. Initial node job4682635 was terminated before completing smoke when
the same logging collision was identified; collector4682636 dependency-
failed. Corrected launchers keep logs outside result directories and preserve
strict no-overwrite creation. Both final pilots were running and collectors
held afterok at the independent status check; no production metric claim yet.

Both corrected pilots subsequently completed with all four jobs exit0.
At frame199, joint-original uniform AE/rollout endpoint p-ratio R2 was
node_original .964865/.950210, node_mixed -.026687/.387178,
stiffness_original .978978/.836946 and stiffness_mixed -.302444/.035497;
all entries80/80valid. The AE selected post-warmup epoch9 (stopped after21),
and the propagator selected epoch58 of60. Fit4682637 used3:25:40 and
2589592KB; collector4682638 used00:17:09 and2231656KB. Checkpoint SHA256:
AE54356df4072e7d8a5fa9457ef27a762f3a1e0a61afa2b934d44fc8587e1b5a3b,
propagator0880795f4157ff1efc8f70a16025afc949eb4171b125f48aca1519ff899e5f6f.

Low-T node-only frame199 AE/rollout endpoint p-ratio R2 was
node_original .970263/.961533 and node_mixed .082617/.362967, all80/80valid.
The AE selected post-warmup epoch13 (stopped after25), and the propagator
selected epoch55 of60. Fit4682639 used1:29:01 and1651224KB;
collector4682640 used00:08:02 and1522348KB. Checkpoint SHA256:
AEf6bddc23488c3518356419e4fefdb3ce8df5b2c99bf43ec29e27a0168fd47275,
propagator40541ce146e9d58ad6aa5a177589cee5fbc25a8c8ece446d74adb76a0a2647e3.
Uniform weighting therefore did not recover the historical mixed-T transfer.
Against the prior joint_original frame199 endpoint rollout, it modestly raised
node_mixed .332096→.387178 but lowered stiffness_mixed .057466→.035497;
AE response reconstruction worsened for both mixed sources. Node-only training
gave node_mixed rollout .362967, also far below the reconstructed historical
.904163 five-seed validation result. These are single-seed, previously
inspected held-out-development results, not untouched-final-test evidence.


### Matched 1,000-MD-step mini-temperature reruns — 2026-09-13

User identified four newer MetaForge datasets intended to test larger stored
deformation steps. Full audit of all160,000frames passed: four datasets each
contain200trajectoriesx200frames, times0..199000 exactly every1000MDsteps,
finite coordinates, monotone exact1.99% axial compression, and fixed topology
and edge stiffness within every trajectory. Low/mixed pairs preserve all200
source_index/source_chunk identities and use the same per-index thermal seed.
Low uses1e-7K; mixed uses0.1/1/5/10/20/30K with counts34/34/33/33/33/33.
Dataset SHA256: node_low fa9413516e252825a9e93f73f87edd1e361004807c6fe158e6b54ace1678784b,
node_mixed d4f85c76434470293c75968f7c9bd29b9ff55f76012c9fffbb73f9f9b3ee49f9,
stiffness_low 5cdb873ac50118a65294f6ca0db9e3f25a22f6f0ed30fa089951b0e521e1c1f8,
stiffness_mixed 211e9f5738b1abcaacfff4295400c5b2812983c9f299c020aca2fab0ec2f790c.
Matched mixed-vs-low endpoint p-ratio R2 across all200 is.887131node and
.712079stiffness,200/200valid each; high-temperature stochastic response is
larger, especially stiffness20/30K. Historical-source comparisons have
different horizons (nodeabout1%, stiffnessabout3%) and do not invalidate the
internally matched1.99% experiment. These simulations rebuild rest lengths
from each source first graph because the original archive lacks them; this is
a new matched physical condition, not an exact historical-trajectory replay.
The prior uniform results used old times0..39800 stride200 and therefore did
not test this hypothesis.

Two seed123 reruns use direct new files with trainIDs0..19,
validation20..39 and previously inspected heldout-development40..119. Both
use all200frames, exact unit post-warmup AE frame weights, the matched fresh2D
MP AE and frozen one-step latent-delta propagator,60epochs/patience12, and
coordinate/latent validation selection only. Mixed data is excluded from all
fitting, normalization and selection. Primary post-fit metric remains physical
fixed-frame0 q.10 endpoint p-ratio R2 at frame199, separately for AE and
autonomous rollout with valid/total. Joint low-T fit4683622 and collector
4683624(afterok) cover node+stiffness low training and allfour evaluations.
Node-only low-T fit4683623 and collector4683625(afterok) evaluate node_low and
node_mixed only. All jobs accepted on mendels_q,8CPU,16GB,placefree:shared;
fits running and collectors held at independent check. Frozen code_v1 manifest
SHA25605b6ca2efa2e12d7cd608569c4e3645b74b6cc345f35b9ae20cb1dc0bddc0bb8;
data manifest SHA256fcf9ca1a95e81aaa8a13ab098d91d611163cbdf10df74b2ac0d8ea06de4bebb2.
Frozen static AE/propagator parity assertions passed for both smoke and
production budgets before submission and were independently repeated after
submission; runtime also asserts frame time=1000xframe. Exact paths, hashes,
jobs and status are in mini_temperature1000_uniform/job_ledger.json. Results
pending; single seed means noSD and no final-test claim.

Initial fit jobs4683622/4683623 subsequently failed after successful AE and
propagator smoke fitting, during smoke endpoint collection only: direct
MetaForge graphs expose source_index but not the old-cache source_sim_id field.
Collectors4683624/4683625 terminated by afterok dependency. No production
training or test evaluation occurred. Failure logs and smoke artifacts remain;
the original ledger is marked failed. This is an evaluation identity-schema
failure, not a model or dataset result.

Schema-only retry assigns the declared smoke validation identity20 explicitly
before evaluation and requires returned trajectory_id={20}; production still
assigns and asserts exact IDs40..119. No data, model, objective, split, seed,
weighting or estimator changed. Joint retry fit4683633 and collector4683635
(afterok); node-only retry fit4683634 and collector4683636(afterok). At an
independent live PBS check both fits were stateR and both collectors stateH,
with mendels_q8CPU16GBplacefree:shared. Frozen code_v2 manifest SHA256
94cb298e078e24e3e75fbaccf848e0f39f7af10bca079f53f59a07d40e854766;
unchanged data-manifest SHA256
fcf9ca1a95e81aaa8a13ab098d91d611163cbdf10df74b2ac0d8ea06de4bebb2.
The retry submitter itself runs smoke/production configuration parity before
freezing/submission. Exact status is in
mini_temperature1000_uniform_retry1/job_ledger.json; results pending.

Corrected1,000-step reruns completed: fits4683633/4683634 and collectors
4683635/4683636 all exit0. Cached frame199 historical-endpoint p-ratio R2,
AE/rollout respectively, all80/80valid: joint node_low .952517/.958657,
node_mixed .745768/.883940, stiffness_low .927525/.835224, stiffness_mixed
.482135/.566453; node-only node_low .959749/.960070 and node_mixed
.529379/.873666. At frame99 joint node_mixed .561122/.645147 and
stiffness_mixed .254239/.421346; node-only node_mixed .403058/.612940,
all80/80valid. Thus the five-times-larger stored step/1.99% horizon materially
improves mixed-T response recovery. Joint node_mixed rollout rose from the
old-stride uniform .387178 to .883940; stiffness_mixed .035497 to .566453.
Node-only mixed rollout rose .362967 to .873666. This strongly supports the
larger-signal hypothesis for node transfer and partially for stiffness; it
does not isolate stored cadence from the simultaneously longer total strain.
The node result is close to, but not an exact comparison with, historical06b
.904163 because data generation, horizon, cohort and seed aggregation differ.

Joint AE selected post-warmup epoch6/stopped18; propagator selected20/stopped32.
Node AE selected13/stopped25; node propagator selected60/stopped60, so the last
is budget-capped rather than convergence-proven. Checkpoint SHA256 joint
AE6724f375c0f23781647631e5e9d07c3e92807e772f8a3eb89d2b626b24583040,
joint propagatorfe3785ca90b192da783eda59e94c2f8ee31f89f74785e1125c11a0e13179ea6f,
node AEf22ebf56c232e269c3466f38fa40706a045499b0601baff69476ef99413d92bd,
node propagator0547d98ceb07aec5235ea671c81358a6f9f8e4d172095a0c41062ad159b30e44.
Walltime/maxmemoryKB: joint fit02:29:32/3491624, collector00:18:54/2813884;
node fit01:38:23/2060780, collector00:09:43/1849116. All are single-seed123 on
previously inspected heldout-development IDs40..119; noSD/final-test claim.

### Mixed-T 1,000-step linear-response evaluation — 2026-09-14

User requested suppressing mixed-T thermal fluctuations with a trajectory fit.
This is post-fit evaluation only of the frozen corrected 1,000-step checkpoints;
there is no retraining, normalization change, response-based selection or new
test cohort. The historical fixed-frame0 q.10 endpoint score at frame199 remains
the primary comparable metric. The new auxiliary estimator uses the same fixed
physical frame0 side groups, normalized boundary strains, and an affine OLS fit
of epsilon_y versus epsilon_x over predeclared frames30..199 inclusive; p is
minus the slope. All170 finite pairs and nondegenerate axial strain are required.

The first smoke jobs4684994/4684995 failed safely before full evaluation because
`cached.mode` resolved the Pandas method instead of the `mode` column in the
endpoint-parity guard. The failed code_v1 jobs/artifacts remain recorded. A
schema-only code_v2 retry changed this to explicit column access without changing
the estimator, data or checkpoints. Jobs4685004 joint and4685005 node-only both
completed exit0; walltime/maxmemoryKB were00:09:10/2775128 and
00:03:41/1824288. Frozen code_v2 manifest SHA256
d4fd2275a2f99e2448867cf1e1951f8bd97a6c6e80ea326d7da83e6b6ae9d594.
Recomputed frame199 endpoint values agree with the cached evaluator to maximum
absolute error6.21e-9, confirming identical cohort/inference conventions.

Frames30..199 linear-fit p-ratio R2, AE/rollout respectively, all80/80valid:
joint node_mixed .597394/.952558, joint stiffness_mixed .181996/.634661, and
node-only node_mixed -.125954/.944068. Relative to the unchanged endpoint
rollouts .883940/.566453/.873666, trajectory fitting improves the three rollout
scores to .952558/.634661/.944068. The separately implemented all-frame two-OLS
time-slope ratio agrees closely for rollout: .950525 joint node, .642273 joint
stiffness and .945605 node-only node, all80/80valid. Thus regression materially
reduces mixed-T rollout response noise, especially for node transfer, but does
not rescue AE response: the fitted AE scores are lower than their endpoint
scores. Ground-truth median within-trajectory fit R2 is only .701590 node and
.522299 stiffness, while autonomous predicted curves are much smoother
(.997447/.993628 median for joint); report these diagnostics so smoothing is not
mistaken for faithful reproduction of thermal fluctuations. Single seed123 and
the previously inspected heldout-development IDs40..119 still preclude a seedSD
or untouched-final-test claim. Exact rows, summaries, parity receipts, job
identities and hashes are in `notebooks/results/mini_temperature1000_linear_fit/`.

### Mixed-T-only 1,000-step training pilot — 2026-09-14

User requested testing whether direct mixed-temperature fitting succeeds on the
new 1,000-MD-step data. One preliminary seed123 arm changes only the fitting
domain relative to the corrected joint low-T baseline: AE and propagator train
on `node_mixed` plus `stiffness_mixed` IDs0..19 and select on mixed IDs20..39.
It retains all200 frames, exact unit post-warmup frame weights, the same 2D MP
AE, one-step delta propagator, optimizer/early-stopping budgets, and exclusively
coordinate/latent validation selection. P-ratio and strain remain absent from
inputs, losses and selection. Held-out-development IDs40..119 are evaluated
source-wise on all four sources; primary mixed-T reporting separates AE
reconstruction from autonomous rollout at the historical frame199 endpoint and
the auxiliary normalized boundary-strain affine fit over frames30..199.

Frozen snapshot `mini_temperature1000_mixed_only/code_v2`, code-manifest SHA256
`a3a64c53127ac5b41e350f44c9b1a0edf44b6e06de6c201793478ea35a28de28`,
data-manifest SHA256
`2b33efffe3e690d9d4dacfd66c22de28b97ad4848aba9e1a05229a41d8198c51`.
Fit job4685141 is running; collector4685142 is held `afterok` and will perform
all post-fit evaluation. Both request `mendels_q`,8CPU,16GB,
`place=free:shared`; no host pin. Static recipe assertions passed before
submission. An earlier code_v1 snapshot was never submitted because sandboxed
`qsub` could not create its temporary script; it is retained in the ledger and
is not a job or result. Exact recipe, dependencies and status are in
`notebooks/results/mini_temperature1000_mixed_only/job_ledger.json`. Results are
pending; one seed means no SD or final-test claim.

Mixed-only fit4685141 completed exit0 after02:27:48 using3500196KB; collector
4685142 is still running, so auxiliary fitted results and final completion
receipt remain pending. Its completed held-out frame199 endpoint files already
give AE/rollout p-ratio R2, respectively: node_mixed .928575/.905186 and
stiffness_mixed .798073/.444567, all80/80valid. Against the matched low-T-trained
joint model (.745768/.883940 node and .482135/.566453 stiffness), direct mixed-T
fitting improves both AE reconstruction scores and slightly improves node
rollout, but reduces stiffness rollout. These are endpoint-only partial
collection results; do not substitute them for the pending frames30..199 fit.

Post-fit mixed-only prefix evaluation was requested for notebook02. It freezes
the completed seed123 `joint_mixed_only` AE/propagator and evaluates the same
heldout-development IDs40..119 for node_mixed and stiffness_mixed. At every
horizon37..199 it computes normalized boundary-strain OLS over
frames30..horizon and reports AE and autonomous p-ratio R2 with valid/total;
horizon199 must reproduce the completed linear-fit artifact and cached endpoint
values. No training, selection, or checkpoint mutation occurs. Frozen snapshot
`mini_temperature1000_mixed_only/prefix_linear_fit/code_v1`, code-manifest
SHA256 `a5f3c9de79bd1b1fc2d2058640fa71b5f2a8cb538f611797368156f46ab97d6d`;
job4687548 uses mendels_q,8CPU,16GB,placefree:shared without a host pin.
It completed exit0 after00:09:51. Horizon199 reproduced the prior linear values
to <1.2e-16 and endpoint caches to <6.3e-9; checkpoint hashes were unchanged.
Autonomous fitted p-ratio R2/MAE is .919994/.083793 node_mixed and
.460448/.142120 stiffness_mixed, both80/80 valid.

Notebook01 was subsequently narrowed to mixed-T heldout statistics at user
request. Latent-plane, selected-trajectory, response-range and initial-latent
correlation panels now show only node_mixed and stiffness_mixed; the four
training trajectories remain solely as an exposure audit. Final p-ratio is the
same normalized boundary-strain OLS over frames30..199. Heldout Pearson/
Spearman correlations are node z0 -.878/-.874, node z1 .882/.876, stiffness z0
-.764/-.767 and stiffness z1 .754/.759, all80/80. The selected raw trajectory
coordinate is z0 based on the stiffness-mixed heldout correlation, and its
initial inset is restricted to frames0..5 (MD steps0..5000). Notebook
executes17cells,4inline PNGs,0errors. Builder/notebook SHA256 are
`631a866d787cb35314a9db747ff5019757c64960c8faec892ba813db67576efa`
and `f78624c6f567916b05521d557caed89b640c8ce8df42b76eb1d67afbb5a8f631`.

Notebook02 and notebook03 were then converted to mixed-T-only paper-facing
views. Notebook02 retains the honest note that the frozen 1/20 comparison
models trained on paired all-four data, but every displayed trajectory,
correlation, richness statistic and response panel is node_mixed or
stiffness_mixed. It adds the separately trained mixed-T-only model's prefix-R2
curve and final predicted-versus-true fitted-p-ratio scatter. It executes
16cells,5inline PNGs,0errors; builder/notebook SHA256 are
`9f6d94c36921785bdf35a13831b355cc230bd12cb60984ad916d478748c8bdd6`
and `278cdc88f8dbe083c269b32e55b9e0cd1757d8355734f4dd4aad6baaa12a5879`.

Notebook03 now uses stiffness_mixed IDs40..119 and strain-OLS p-ratio for the
entire 1-versus-20 analysis. Within-trajectory and matched-network panels are
restricted to frames0..5. Low-T-only frozen-input and count-morph panels were
removed rather than relabelled. Static reference descriptors are reused only
through exact paired network IDs, while latent states and responses are mixed-T.
Feature and edge gradients were recomputed response-blind on stiffness_mixed
ID40 from the frozen one/20 encoders in
`edge_attribution_one_vs_twenty_mixed`; exporter SHA256
`9d740a1b2ecbbfc3516b1a15ab9ab1ce4cd3a091865c453041ed0d6d6bd3fad6`.
Notebook03 executes15cells,6inline PNGs,0errors; builder/notebook SHA256 are
`138a364631b99fdd6f4d440b01a5d8baedb582791abd98eb5b05daaaab745c2e`
and `92691dd2afc0b3c4fc0e1ff9af35395b967db7f36cdc8ffebddd09ddfc2ac060`.
Notebook06 now contains an executed inline two-panel endpoint-R2-versus-MD-step
comparison (solid mixed-trained, dashed low-T-trained) for AE and autonomous
rollout; no figure file was exported.

### All-four 1-versus-20 trajectory coverage study — 2026-09-14

User requested rebuilding notebooks01/02 on the four new 1,000-MD-step mini
sources, first with one training trajectory per source and then20 per source to
test whether held-out latent geometry becomes richer. Two matched seed123 arms
use `node_low`, `node_mixed`, `stiffness_low`, and `stiffness_mixed`: `all4_one_each`
trains exact ID0/source, while `all4_twenty_each` trains IDs0..19/source. Both
validate on IDs20..39/source and reserve the previously inspected development
cohort IDs40..119/source for frozen evaluation. They retain the same fresh2D MP
AE, all200 frames, exact unit post-warmup frame/source weights,60epoch/patience12
budgets and frozen one-step delta propagator used by the corrected 1,000-step
study. Coordinate MSE and latent-delta validation losses alone select
checkpoints; p-ratio/strain are post-fit only.

The comparison is not solely a trajectory-count intervention: low/mixed same-ID
records are paired versions of the same topology. The one-each arm therefore
has4 trajectories but2 unique structures; twenty-each has80 trajectories but40
unique structures, changing both structure coverage and thermal-trajectory
coverage. Exact source/ID/temperature exposure will be saved per arm. Notebook
interpretation will quantify scale/rotation-aware latent geometry, rather than
claiming richness from arbitrary raw-axis orientation alone. Frozen evaluation
will separately report AE reconstruction and autonomous rollout source-wise at
the historical frame199 endpoint, plus the auxiliary frames30..199 normalized
boundary-strain affine fit for mixed sources only.

Frozen snapshot `all4_coverage_1000/code_v2`, code-manifest SHA256
`aefc3fe6b50956f06d5e8c9759984e2818f47f224f64e16b7a701b515165cfcb`,
data-manifest SHA256
`c92162d0c2fd475e41f13f41596685274b346e7d81d23e9115aba317948c824a`.
Fit jobs4685192(one-each) and4685193(twenty-each) are running; collectors
4685194/4685195 are respectively held `afterok`. All use `mendels_q`,8CPU,16GB,
`place=free:shared`, no host pins. Static parity/configuration, auxiliary-metric,
syntax and whitespace checks passed. An initial sandboxed submission failed
before PBS accepted any job because it could not create a `/var/tmp` qsub file;
the unsubmitted code_v1 snapshot and failure are preserved. Exact dependencies,
hashes and status are in `notebooks/results/all4_coverage_1000/job_ledger.json`.
Results and notebook rewrites are pending; this is one seed and not final-test
evidence.

Initial code_v2 jobs did not yield models. One-each fit4685192 failed after its
smoke warmup and twenty-each fit4685193 was cancelled before the same inevitable
assertion; dependent collectors4685194/4685195 became terminal without running.
Cause was provenance-only: exposure export zipped a flat source-interleaved
simulation list against one source-local ID range, so its newly added coverage
assertion failed. No post-fit evaluation or production result was collected.
Code_v3 enumerates each source separately and asserts every exact
`(split,source,ID)` once; no data, architecture, objective, optimizer, split or
selection rule changed. Corrected fits4685209(one-each) and4685210(twenty-each)
are running; collectors4685211/4685212 are held afterok. Code-v3 manifest SHA256
`5ae03a4cdc5685149e907515e72db3e32468922a72e79a593389505059eca501`;
data manifest remains unchanged. Failure and recovery are preserved in the same
job ledger.

User then reduced validation to exactly30 trajectories for speed and requested
a matched restart. Code_v5 assigns node_low/node_mixed IDs20..27 (8 each) and
stiffness_low/stiffness_mixed IDs20..26 (7 each):30 trajectories representing15
paired unique structures. Held-out evaluation remains IDs40..119/source. Active
v3 one-each4685209 and v4 twenty-each4685237 plus held collectors4685211/
4685238 were cancelled and preserved; neither supplies a result. Matched code_v5
fits4685259/4685260 are running with collectors4685261/4685262 held afterok.
Code-manifest SHA256
`7555cdce89d21d542eb492f03f5be37b58941e323c6ea3093e3b7b926f99259a`;
data hash and all non-validation settings are unchanged. This is a deliberate
selection-cohort change, so code_v5 supersedes earlier attempts for the notebook
comparison.

Code_v5 fits completed exit0: one-each4685259 in01:33:42 using3437184KB and
twenty-each4685260 in04:00:38 using4154220KB. Primary collectors wrote complete
heldout endpoint/per-step/per-network/latent artifacts for all four sources and
320 trajectories per arm, then exited1 only in the auxiliary launcher because
the submitted tag already began with `_` and `linear_run.py` added a second
underscore. The empty double-underscore directories and failed collector job
identities4685261/4685262 are preserved. No primary artifact or checkpoint was
overwritten. Corrected post-fit-only jobs use the identical frozen evaluator
with tag `retry_v5_validation30`: one-each4685853 completed exit0 in00:08:04,
3223052KB; twenty-each4685855 completed exit0 as recorded below. Repair PBS SHA256
`15c1a80d866fcfb3422edf3d53e06e028867e62cc628b736b71665b4c1758cdf`.

Notebook01 is now an executed cached-results narrative for the one-each model.
User clarified its primary objective is heldout correlation of initial latent
coordinates with final p-ratio, not successful autonomous rollout. Using
source-appropriate post-fit truth (low-T physical endpoint frame199; mixed-T
normalized boundary-strain OLS frames30..199), Pearson(initial z0, final p) is
-.873 node-low, -.878 node-mixed, -.858 stiffness-low and -.764
stiffness-mixed; z1 is +.877,+.882,+.848,+.754. Spearman z0 is
-.864,-.874,-.789,-.767. Every entry is80/80valid. These are descriptive
heldout correlations from one fixed2D seed, not supervised probes or model
selection. The secondary mixed-T position-prediction R2 is low, as expected in
this extreme limit: node AE/rollout .0810/.1311 and stiffness .0118/-.0317,
all80/80valid. Do not use rollout failure to negate the strong initial-latent
ordering claim.

The new mini stiffness-optimized sources derive from
`data/mini_stiff_optimized_200_1500.pt`; they are distinct from the historical
`data/reid_200_frames.pt` collection even though Reid is also described as a
stiffness-optimized family. Notebook labels preserve `stiffness optimized` and
state this distinction explicitly. Notebook01 contains the requested coloured
heldout z0 trajectories with per-source initial zooms, source-wise initial-z
correlation panels/tables, and a secondary AE/rollout section. Current execution
has 21 cells, 6 inline PNG outputs and 0 errors; no figure files were exported.

Notebook01 now also visualizes a frozen low-T near-collision: held-out node ID47
and stiffness ID106 at frame33 (MD step33,000), under the same one-each seed123
AE/job4685259. Raw 2D latent separation is0.000173, yet raw box ΔLy is
+0.014122 versus−0.011566; both have box x-strain−0.003300 (2/2 valid).
The inline three-panel plot shows z0 crossing, raw latent paths and box ΔLy;
the exact values are printed beneath it. This is descriptive heldout-development
analysis, not a new fit or final-test result. Source paths/hashes and the
framewise box export are in
`notebooks/results/all4_coverage_1000/notebook01_crossing_pair/`.

Follow-up interpretation audit (same frozen checkpoint, no training): at frame33,
node47 has z0=1.471606+0.851036 and stiffness106 has z0=0.777404+1.545375.
Their nearly coincident codes result from different starting offsets and travel.
Native AE boundary p-ratio is−0.120635/−0.101643 versus truth
+0.336175/−0.229816 (node/stiffness, 2/2 valid). A frozen decoder probe supplying
the identical mean z=(2.32271099,−3.61238480) to each graph's reference context
still gives−0.120635/−0.101644: graph conditioning does not recover the opposite
transverse signs here. These are single-frame boundary diagnostics, not fitted
p-ratio or rollout scores. The pair's normalized displacement RMS nearly agrees
at33, but cohort analysis of3,237 cross-family z0 crossings over frames1–99
finds median relative RMS mismatch7.27%, versus5.62% for arbitrary same-frame
pairs. Thus the near-collision is not evidence of a common physical response.

Standalone visualization: `notebooks/dynamics/10_latent_crossing_and_response.ipynb`
(9 cells, 3 inline figures, 0 execution errors). Same frozen pair/recipe above;
shows raw z0/z1 timing, initial-plus-movement decomposition, raw box ΔLy, and
matched boundary-estimator truth versus AE p-ratio (frame33 valid2/2). No
training, rollout evaluation, or figure exports. Built by
`tools/analysis/build_latent_crossing_notebook.py`.

Notebook10 now includes the frozen twenty-each comparison (17 cells, 6 inline
figures, 0 errors). Seed123; fit4685260, corrected evaluator4685855; train IDs0–19
per source, held-out-development IDs40–119. The original node47/stiffness106
pair is separated at frame33 (raw distance1.365203); true/AE p-ratios are
+0.336175/+0.225485 and−0.229816/−0.109867 (2/2 valid).
Searching6,400 cross-family pairs over saved frames1–99 without response-based
selection finds node102/stiffness51 nearest at frame2 (distance0.000750).
There are2,525 strict synchronous interpolated z0 crossings; minimum remaining
z1 gap0.000072, not an exact2D collision. Selected frame2 true/AE p values:
node+0.208412/+0.071937, stiffness+0.054242/+0.146651; frame199:
node+0.141390/+0.137291, stiffness−0.352315/−0.362360 (all2/2).
Whole-cohort endpoint AE p-ratio R² at frames2/33/99/199 is
node−11.7526/.9618/.9847/.9823, stiffness−3.1681/.7153/.9738/.9430
(80/80 each; one seed, no seed SD). Early ratios have small compression
denominators; these are endpoint diagnostics, not thermal fits or rollouts.
Audit tables and input/code hashes: `notebooks/results/all4_coverage_1000/notebook10_twenty_crossings/`.
No new training, final-test use or figure exports.

### More training networks: AE curve pilot — 2026-09-23

Question: does more structure coverage improve notebook10's low-T AE response
curves? Submitted through normal Zeus from zeus-post:4698519, confirmed running
on mendels_q (8CPU/16GB, free:shared). Same frozen v5 2D AE/objective/seed123;
32/source, IDs0–19+28–39; unchanged validation node20–27/stiffness20–26 and
held-out-development40–119. Four training sources; low-T evaluation only,
frames1–199, pair curve MAE over1–99 plus cohort endpoint p-ratio R². No
propagator, notebook changes, response-based selection or final-test use.
Artifacts/recipe/hashes: `notebooks/results/all4_more_networks_pilot/` and
`hpc/experiments/all4_more_networks_pilot/`. Results pending; no improvement
claim yet. Collector mode-filter fix was applied immediately after submission;
if the running process loaded the pre-fix script, recover comparison tables
from its saved per-source outputs without repeating training.

Twenty-each corrected post-fit job4685855 completed exit0 in00:08:38 using
3418076KB. Mixed-T normalized-strain-OLS p-ratio R2 is .9380/.9585 for node
AE/rollout and .6399/.5266 for stiffness AE/rollout, all80/80valid. Low-T
frame199 endpoint R2 is .982/.970 node and .943/.630 stiffness, likewise
80/80. These secondary prediction results remain one seed.

Notebook02 has been rebuilt and executed as the matched one-versus-twenty
representation comparison:12cells,3inline PNG outputs,0errors. Response-free
initial-latent covariance effective dimension rises from1.000 in every
one-each source to1.557/1.576 node low/mixed and1.405/1.372 stiffness
low/mixed. Thus the 20-each heldout geometry is materially less line-like.
However, richer2D geometry does not mean stronger single-axis response
ordering. In the 20-each model, Pearson(initial z0,z1) is (.553,.799) node-low,
(.523,.814) node-mixed,(-.478,-.055) stiffness-low and(-.329,.026)
stiffness-mixed. An unsupervised response-label-free PC1 construction gives
absolute Pearson correlation .815/.817 node low/mixed but only .423/.281
stiffness low/mixed, versus .876/.881/.850/.757 for one-each. PC1 uses no
p-ratio to choose its direction; sign is arbitrary and reported in absolute
value. Therefore twenty-each clearly enriches dimensional occupancy and greatly
improves position-derived response reconstruction, while the exceptionally
clean initial-latent scalar ordering of notebook01 is partly lost for the
stiffness branch. Do not collapse these distinct outcomes into one notion of
"better latent space."

### Tiny edge-MLP AE pilot — 2026-09-23 (completed)

200-MD follow-up requested: separate `tiny_edge_mlp_200` study, same tiny
268-parameter AE, seeds123/456/786, low-T ID0 per family, first200frames0–199.
Validation node20–27/stiffness20–26; held-out40–119/source. Existing frozen
runner reused through an explicit data/prefix adapter; no1000-MD changes.
Train positions only, same untrained control and physical endpoint evaluation.
After completion, `tools/analysis/tiny200_static_formula.py` exports the exact
initial-edge→latent tanh formula and verifies it against all160held-out outputs;
analytic linear/quadratic Taylor approximations and fixed feature-group probes
test whether simpler stiffness/geometry interpretations are justified. Separate
p-ratio readouts fit40–79 and evaluate80–119, per family and pooled, both raw
coordinates and both jointly; expressly response-calibrated, not AE rollout.
No response-based model selection or new final-test claim. Jobs4699132/4699133/
4699134 submitted for seeds123/456/786 through normal Zeus,8CPU16GB/shared.
Frozen adapter manifest fe9bd70c4125d1ee685e40c8bfc16f0951948cd5b5874b2238bef9e73922816f.
Completed all three jobs, Exit_status0,192/192/210s, peakRSS≈4GB. Exact formula
analysis in `tiny_edge_mlp_200/static_formula_analysis/`; maximum discrepancy
against480saved initial-coordinate pairs4.9984e-6. Mean±SD |r| trained initial
z0/z1: node0.931±0.046/0.900±0.115; stiffness0.958±0.002/0.957±0.002,
80/80/source/seed. Untrained z0:node0.969±0.013,stiffness0.939±0.007.
Separately response-calibrated BOTH-coordinate readout (fit40–79/eval80–119)
R² node0.972±0.005,stiffness0.892±0.025,pooled0.603±0.228; valid40/40 per
family/seed,80/80 pooled. Untrained equivalents0.977±0.001,0.824±0.054,
0.527±0.081. Not AE/rollout performance. Actual reconstructed frame199 endpoint
p-ratio R² node-0.005±0.004,stiffness-0.043±0.029 (80/80/source/seed).
Exact map averages8tanh responses to physical edge dx,dy,length,k over both
orientations, then linearly mixes them into2coordinates. Fixed train-mean
channel probes implicate stiffness variation within stiffness networks and
geometry within node networks; nonphysical probes, not causal interventions.
Analytic quadratic Taylor approximation is good for stiffness(z0/z1 latent
R²0.952/0.964 average), poor for node; no universal low-degree polynomial claim.
All hashes, coefficients, probe values and readout metrics are in analysis artifacts.
Family simplification from actual weights (no fitted latent surrogate):
`tools/analysis/tiny200_family_formulas.py`, readable `static_formula_analysis/FAMILY_FORMULAS.md`.
Seed123 stiffness z0≈3.082418−2.556299 mean(k−0.560473)−1.771822 mean((k−0.560473)²),
latent fidelity R²0.9846 on40/40 IDs80–119; analytic Taylor coefficients,
geometry moments fixed using only input IDs40–79. Node input k*L≈1; derived
length-only8tanh expression with second-order isotropic angular correction
matches z0/z1 at0.99952/0.99987 (40/40). Across3seeds latent fidelity ranges
0.910–0.993 stiffness and0.9983–0.99996 node. These are exploratory approximations,
not exact identities or causal laws. Separate existing scalar p calibration with
simplified seed123 z0 yields p R²0.863 node/0.806 stiffness,40/40 each.

Question: does initial-z/p-ratio ordering survive a transparent tiny encoder?
Shared low-T-only AE: node/stiffness ID0, all200 frames at1,000MD cadence;
validation node20–27/stiffness20–26, development40–119/source. Seeds123/456/786.
Encoder: standardized reference edge(dx,dy,length,k) and evolving edge changes,
8→8(tanh)→2, mean over both edge orientations (90parameters). Static-node
decoder8→16(tanh)→2; full AE268parameters. No attention/message passing.
Architecture intentionally loses connectivity information in graph encoding.
Adam1e-3, wd1e-5, graph-equal standardized-displacement MSE, batch32,
max300epochs/patience30; checkpoint on validation displacement only.
Compare both initial raw coordinates before/after fitting against frame199
physical endpoint p-ratio (Pearson/Spearman, source-wise counts/seed meanSD),
and separately report position-derived AE p-ratio R² at declared horizons.
No propagator, response supervision, final-test use or notebook changes.
Model: `src/lss/dynamics/tiny_edge_ae.py`; runner/results: `tiny_edge_mlp`.
Small tensor checks passed:268parameters, edge-reversal/node-permutation
invariance and backpropagation. Initial audit below motivates the untrained
control; high correlation alone is not evidence it was learned.
Submitted through normal Zeus: seeds123/456/786 → jobs4698537/4698538/4698539;
all confirmed running in mendels_q,8CPU/16GB/free:shared. Frozen `code_v1`
manifest SHA256 `6e35f6e6390e76aa5cd7769767b0717e38ccb98434a4765dfb849ccbaa0e16d4`.
Verified all three completion artifacts and recomputed saved initial-latent
Pearson/Spearman correlations from per-network rows. Runs took151/152/155s,
58/57/58 epochs. Mean±sampleSD |Pearson r| across seeds for trained z0/z1:
node0.911±0.058/0.767±0.328; stiffness0.942±0.004/0.941±0.003.
Untrained controls: node0.966±0.014/0.949±0.063;
stiffness0.923±0.008/0.908±0.029. Each80/80 networks/source/seed valid.
Trained pooled z0/z1 correlations only0.441±0.044/0.427±0.062 (160/160).
Frame199 position-derived AE endpoint p-ratio R²: node-0.007±0.001,
stiffness-0.031±0.023,80/80/source/seed. No propagator was trained.
Conclusion: tiny static representation retains strong within-family ordering,
but much is present before learning; this is not evidence of accurate AE
mechanical reconstruction or a universal cross-family p-ratio coordinate.
Exact encoder/decoder matrices and fitted train-only normalizers were exported
with each checkpoint for an explicit static map.

### One-each initial-latent origin audit — 2026-09-14

User asks whether the strong heldout initial-z/final-p ordering is learned from
the deformation frames or inherited from static graph representation and
dataset structure. Post-fit-only audit4685877 completed exit0 in00:02:23 using
3210188KB. Same frozen one-each seed123 AE, low-T heldout-development IDs40..119,
physical endpoint frame199 truth; no checkpoint, fitting, selection or final-test
change. At frame0 the normalized displacement and evolving-edge-change inputs
are constant; network-varying encoder inputs are reference node positions,
connectivity and reference edge vector/length/stiffness.

Fifteen response-blind random initializations of the identical architecture
with the fitted input normalizers give PC1 absolute Pearson mean±SD .802±.292
node and .592±.253 stiffness; maxima .982/.899 exceed the trained .876/.850.
Thus architecture plus static dataset structure can expose the ordering without
learning, although one trained seed cannot quantify how much fitting stabilizes
it. Simple static descriptor correlations identify the branch-specific signal:
node mean/std edge length |r|=.985/.974; stiffness std/mean stiffness
|r|=.941/.915, all80/80. Response-blind PCA of all17 standardized descriptors
is not itself strongly correlated (.132 node/.384 stiffness), so the signal is
specific rather than generic maximum variance.

Trained-encoder input ablations support the same attribution. Holding static
edge geometry at its fitted mean reduces node PC1/p |r| .876→.474, while
holding stiffness at its mean retains .941. For stiffness, holding stiffness at
its mean reduces .850→.276, while holding edge geometry retains .854. Setting
all reference-edge channels to their fitted means reduces correlations to
.020/.267. Position centering has small effect; zero-position is explicitly
OOD and not causal evidence. Local normalized-input gradients and every
predeclared descriptor/ablation row are retained. Bottom line: training
compresses/organizes a strong pre-existing optimized-family signal; node
ordering primarily enters through edge geometry/length and stiffness ordering
through the stiffness distribution. Correlated optimized inputs prevent a
unique physical-causality claim. Artifacts and exact hashes:
`notebooks/results/initial_latent_origin/`; runner/PBS:
`hpc/experiments/initial_latent_origin/`.

### Nested latent-count morphology study — 2026-09-14

User requests watching the2D latent plane morph with training coverage. Frozen
matrix counts1/2/4/8/10/12/14/20 per source × seeds123/456/786; nested train
IDs0..count-1, identical code-v5 four sources/all200frames/30-trajectory
validation, ordinary warmup plus uniform coordinate-only AE fitting. No
propagator training is needed for this representation question. Existing
seed123 count1/count20 checkpoints are reused without retraining; all other
cells train fresh. Heldout low-T IDs40..119 give initial latents plus eight
response-blind fixed-ID full trajectories/source. Collector alignment is
centered Frobenius-normalized orthogonal Procrustes on identical heldout latent
coordinates without p-ratio. Effective dimension, PC1 variance and trajectory
geometry are primary; low-T endpoint p is post-fit correlation only and never
selection. Matrix has24 cells. Gate job4685881 runs the reused count1 seed123
cell before release of remaining cells. An attempted single-element PBS-array
syntax was rejected before job acceptance; no experiment resulted. Runner SHA
`f0746dc2da6e315a0dc9e99d93f9833acaf754be7e7571d39d489ce23eb332e0`,
matrix SHA`7e757a706d2efd9b474203b9a4faa252d1d977efe46a53c2a54e897f48fe30a2`,
PBS SHA`f082d230923161874fc35869abfd137d14c7f1ac8c8e3b34e15edb1b491d0650`.
Shared mendels_q8CPU16GB/placefree:shared, no host pins. Results pending.

Gate4685881 completed exit0 in00:02:17 using3201468KB and reproduced the reused
count1/seed123 checkpoint hash exactly while writing initial and fixed-ID
trajectory latents. Remaining23 cells submitted as PBS array4685887[1-23]; all
23 entered running state. The earlier rejected `-J 0-0` command remains a
submission-syntax failure only, with no accepted job. No collector is submitted
yet; aggregation and notebook morph plots wait for all declared cells and must
report failures rather than silently dropping them.

Notebook02 has been re-executed with four source-specific AE versus autonomous
rollout endpoint-p-ratio R2 curves across every stored MD horizon. Mixed-T
curves are explicitly labelled as thermally noisy frame-specific endpoint
estimates; the less-noisy final frames30..199 strain-OLS values remain in the
table. Notebook02 now has4inline PNG outputs and0errors.

Historical notebook03 was replaced at user request and executed as the exact
one-versus-twenty comparison. At the user's correction, every coordinate-level
analysis now uses the model's actual two learned variables z0 and z1, without a
PCA replacement. It reports initial z0/z1, final delta-z0/delta-z1,
full-trajectory z0/frame and z1/frame slopes, arc length, straightness,
effective dimension, pooled motion/frame correlations and all source-wise
correlations with source-appropriate final p. The effective-dimension scalar is
computed from the two-coordinate covariance but does not rotate the displayed
variables. It also embeds the completed direct-z static-input/random-encoder
attribution audit. Thirteen cells,3inline PNG outputs,0errors; no figure files.

Direct-z audit job4685893 completed exit0 in00:03:25 using3224924KB. For the
trained one-each encoder, initial z0/z1 absolute Pearson correlations with
low-T endpoint p are .873/.877 node and .858/.848 stiffness, all80/80. Across
15 response-blind random initializations of the same architecture, mean raw
z0/z1 absolute correlations are .766/.693 node and .587/.531 stiffness; maxima
are .983/.970 and .895/.897. Trained direct-coordinate ablations give node
baseline .873/.877, geometry-held-mean .473/.474, stiffness-held-mean
.940/.941 and all-reference-edges-held-mean .020/.020; stiffness gives
.858/.848, .862/.852, .267/.279 and .255/.270 respectively. This preserves the
earlier conclusion in the actual learned coordinates: node ordering primarily
enters through static edge geometry and stiffness ordering through the static
stiffness distribution. The earlier PC audit is retained as auxiliary history
but is superseded for notebook03 presentation by
`notebooks/results/initial_latent_origin_z/`. Runner SHA
`d6a331d4a6400da4608a84b8d1831da5e35812a05c7108ea49fe106eccea2e12`.

### Direct-z structure, motion and edge-attribution narrative — 2026-09-14

Notebook03 was expanded and re-executed:19cells,7inline PNG outputs,0errors.
All coordinate plots use raw learned z0/z1. For low-T heldout IDs40..119,
one-each corr(initial z0,z1) is -.9996 node and-.9994 stiffness, so squared
shared variation is.9993/.9988 and effective dimension1.000/1.000. Twenty-each
corr is+.4939/.5289, squared shared variation.2439/.2798 and effective
dimension1.557/1.405, all80/80. Thus the nominally2D one-each state is almost
one duplicated coordinate, while twenty-each represents independent initial
graph variation. This does not claim every within-network path is intrinsically
2D: at frame199 twenty-each corr(delta z0,delta z1) is.963 node and.797
stiffness. Response appears strongly in motion: twenty-each endpoint absolute
corr(delta z0/z1,final p) is.977/.982 node and.886/.978 stiffness, all80/80.
Framewise motion-response curves including frames10/50/100/199 are inline.

The encoder receives no source ID, temperature or p-ratio. Node/stiffness
families separate only through positions and compact reference/current edge
direction, length and stiffness features. Raw initial family centroid distance
divided by pooled within-family RMS is6.351 one-each and1.403 twenty-each. The
large one-each offset is therefore not a supplied label. Twenty-each static
associations suggest node z1 retains mean-edge-length ordering(r=-.795), while
stiffness z0 retains stiffness-spread ordering(r=.454) and stiffness z1 also
represents gyration radius(r=.682). These twenty-each descriptor results are
correlational; the frozen-input ablation remains completed only for one-each.

New response-blind edge audit uses fixed heldout graphID40 for node-low and
stiffness-low and passes the exact graph through frozen one-each and
twenty-each AEs. Per physical spring importance is the L2 norm across z0/z1 of
gradient-times-normalized-input, combining current/reference routes and paired
directed entries; geometry uses vector-x/vector-y/length and stiffness uses the
stored-stiffness channel. It is a local sensitivity visualization, not a causal
edge deletion. Notebook drawing now uses `graph_utils.draw_graph` with
`periodic_edges=False`; the utility removes51/439 node and61/830 stiffness
wraparound edges from the display only, while all remain in encoder attribution.
Across visible edges, one-versus-twenty importance-rank correlation is-.181 for
node geometry and+.170 for stiffness-channel influence; overlap between each
model's top10% visible edges is.077/.039. This demonstrates strong
fitted-representation reorganization on the same graph but not a unique causal
spring set. Artifacts:
`notebooks/results/edge_attribution_one_vs_twenty/`; script SHA
`97cd11c246ecc4aa1e77e3c17ed4b1b5d43087c385e21743a292e69f90ef3402`,
CSV SHA`aee26e7799047b4f69c797a83ef0db7397b380930684a74513fff0a25801777b`,
same frozen AE hashes recorded in metadata.

Notebook02 was rebuilt/re-executed:14cells,4inline PNG outputs,0errors. Its
latent-plane figures now omit noisy mixed-T paths and overlay all80 node-low and
80 stiffness-low complete200-frame trajectories on common z0/z1 axes for the
twenty-each model. Mixed-T remains in source-wise response evaluation. Every
displayed p-ratio-R2 horizon curve is clipped at zero from below with ylim
0..1.03; exact negative values remain unchanged in displayed tables and source
CSVs. Notebook02 builder SHA
`032201e421914dbec2f05adfe3cdf9352a23c7af5c593232fdfad4e71c0cd918`.

Latent-count scheduler audit corrected a misleading parent-only qstat result:
original array4685887 still had tasks present. Nine/24 cells were complete
(indices0,1,2,7,8,10,16,17,18). Fifteen incomplete cells are exactly
3-6,9,11-15,19-23. Their original partial artifacts were preserved under
`latent_count_morph/partial_4685887/`. A first rerun overlapped briefly while
PBS applied old-task cancellation gradually; all involved processes were
stopped and those outputs preserved separately under
`latent_count_morph/overlap_window_4685947_4685950/`, so none can enter the
collector. Final clean reruns began only after no relevant old/brief-rerun task
remained active: jobs4685958[3-6],4685957(index9),4685956[11-15] and
4685959[19-23], all15/15 verified running. Existing nine completed cells remain
untouched. Final collection requires completed.json status/hash/count/seed
validation and will present per-seed raw z0/z1, z0/z1 redundancy and covariance
effective dimension; no PC coordinate will replace the two learned variables.

### Early latent turn and completed count morphology — 2026-09-15

User notes endpoint directionality can hide nonlinear motion near the beginning.
Notebook03 now measures, for each heldout low-T trajectory, the angle between
z(frame)-z(0) and its own eventual z(199)-z(0), using raw z0/z1 only. All80/80
trajectories are valid at every frame. One-each is already straight at frame1:
median angle.823degrees node and1.089degrees stiffness; at frame10
.863/1.072degrees. Twenty-each has a reproducible initial turn in seed123:
frame1 median30.994degrees node and22.073degrees stiffness, frame10
11.296/9.468degrees, frame20 6.334/7.547degrees. Frame20 median perpendicular
deviation remains only.016/.022 of final displacement, so this is an early
turning transient rather than a large loop. Notebook shows median plus10–90%
bands through frame50 and centered initial paths for fixed IDs40,54,68,82,96,
110 with frame10/20 markers.

All24/24 latent-count matrix cells are now complete and passed strict
completed.json status/count/seed/runner/data-hash validation. Final clean jobs:
4685958[3-6],4685957(index9),4685956[11-15],4685959[19-23]. Collector outputs
are `notebooks/results/latent_count_morph/collected/`; collector SHA
`bfaffd69398f31bb0e138ec45a45e34aba31c03d9cae96c57f151dc59b085421`,
raw-z metrics CSV SHA
`619a319f5c0e227c956f47c9b9bdd653ea7c41a8e09f1d88a95f724bf57679e9`,
aggregate SHA
`3451f84ed5279718ac145ac2694c2f74f843db98efd78729881eb81f1d17720d`.
Each count/source has3seeds and240/240 initial heldout states; early motion uses
24/24 fixed response-blind trajectories(count/source aggregated across seeds).

The count transition is not monotonic. Seed-mean squared z0/z1 shared initial
variation for node is.954,.519,.995,.200,.196,.330,.229,.272 at counts
1,2,4,8,10,12,14,20; stiffness is.997,.492,.922,.352,.201,.075,.298,.191.
Mean effective dimension at count20 is1.536±.266 node and1.485±.170 stiffness,
versus count1 1.012±.016/1.001±.002. Count4 often collapses back to a line;
counts8–20 generally use more of the plane but retain seed variability. Hence
broader exposure makes a richer2D solution available but does not enforce a
smooth or unique coordinate decomposition. Notebook03 now contains seed123
raw-z small multiples for all eight counts, multi-seed mean/SD curves, the
early-turn analysis and the actual-graph edge maps. It executes23cells,
11inline PNG outputs,0errors; builder SHA
`adb48ec0fcdd44842f6a20e0a94b7c33f630009a761e7a3a66044cc730e30b0b`.

### Notebook03 stiffness-low focus — 2026-09-15

Notebook03 was reduced to the stiffness-optimized low-temperature source for
the one-versus-20 mechanism analysis. Mixed-temperature and node-optimized
rows are absent from its correlation dataframe, displayed tables and plots;
this is a presentation/analysis-scope change and does not retrain or select a
model. The notebook retains raw z0/z1 initial structure, frozen-input static
attribution, the complete count-morph sequence, early-turn analysis,
framewise motion/p-ratio correlations and the graph-utils stiffness-edge map,
all for stiffness-low only. It executes21cells,10inline PNG outputs,0errors;
builder SHA
`8add638355d7da510af0abae9b5a6be6a6fb010f9c774b02813681c153ce2158`.

### Notebook03 matched early trajectory — 2026-09-15

Notebook03 now ends with a response-blind matched visualization for heldout
stiffness-low networkID40. The identical physical200-frame trajectory is
passed through the frozen one-each and twenty-each encoders. Full raw z0/z1
paths, frames0–20 zooms, eventual latent direction, physical transverse-versus-
axial boundary-length change and per-frame latent/box increments are shown
together. Boundary lengths use fixed frame-0 side-node sets selected by
`graph_utils.directional_side_indices_from_box` at quantile.10:
Lx=mean(right x)-mean(left x), Ly=mean(top y)-mean(bottom y). Stored
x/y-deformation columns are cumulative delta Lx/delta Ly, not normalized
strains; p=-delta Ly/delta Lx for this cohort. The one-each
angle to its eventual latent direction is1.078,1.074,1.020degrees at frames
1,10,20; twenty-each is22.701,9.809,7.574degrees. The identical physical
p-ratios are+.159,-.035,-.061 at those frames. For network40 frames1–20,
twenty-each corr(delta z0,-delta Ly/delta Lx)=.9659 and
corr(delta z1,-delta Ly/delta Lx)=.9909, versus-.8459/.8389 one-each;
corr(delta z0,delta z1) is.9232 twenty-each versus-.9999 one-each. Mean
per-frame delta Lx is-.0016609 with SD.00000596, confirming essentially
prescribed axial increments, while delta Ly SD is.0000970 around mean
-.0001016. Thus the curve resolves the changing transverse response under
controlled axial compression; z still retains internal displacement
information because the AE reconstructs every node. Notebook
executes23cells,11inline PNG outputs,0errors; builder SHA
`ac90e03684e53e4b7fa1c869de9235d91dea4b1474fd5505a84865555db84c66`.

### Notebook03 correlation-scope separation — 2026-09-15

The former single feature/final-p heatmap conflated statistical units and was
replaced by three explicitly distinct views, stiffness-low only. Global static
correlations are computed once across80 heldout networks between initial z and
frame199 p-ratio; global motion correlations are computed across the same80
networks between endpoint delta-z/full-path slope and frame199 p-ratio.
Within-trajectory correlations are instead computed separately inside each
network over frames1–20. Their primary dynamic comparison is per-frame
delta-z=z(t)-z(t-1) against the simultaneous incremental boundary response
-delta-Ly/delta-Lx; a secondary table retains cumulative
z(t)-z(0) versus frame p-ratio and labels it separately.

All within-trajectory cells are80/80 valid. Median absolute per-frame
correlation for one-each is.786 z0/.779 z1; twenty-each is.956/.986.
Corresponding10–90% intervals are.228–.894/.243–.889 one-each and
.467–.992/.733–.998 twenty-each. Global initial-z/final-p absolute
correlations remain.858/.848 one-each versus.478/.055 twenty-each; global
endpoint delta-z/final-p is.019/.140 versus.886/.978. Notebook executes
23cells,11inline PNG outputs,0errors; builder SHA
`9c95c0b6166c063c7b0d23484aeca4375d6032d76464709a5b827af92f4ce971`.

Notebook03 presentation was subsequently stripped of narrative interpretation
at user request. Markdown now contains section headings only; plots, axis
definitions, code, exact tables and valid/total counts remain. The concluding
takeaway cell and interpretive print statements were removed. The notebook
executes22cells,11inline PNG outputs,0errors; builder SHA
`c222acfd9387f464cf8e5d84163cf23b8323522b683be040142735143d9a497b`.

Notebook03 headings and panel titles were made self-identifying without
restoring narrative prose. The correlation section now names both targets:
final p-ratio for across-network statistics and -delta-Ly/delta-Lx for
within-trajectory framewise statistics. The matched network40 figure now
enlarges frames0–20 directly in centered coordinates normalized by the
frame20 latent-displacement norm. Its one-each panel visibly follows the
frame199 ray(frame1 turn1.1degrees), while the twenty-each panel visibly
curves away from that ray(frame1 turn22.7degrees); cumulative boundary-length
change and standardized framewise response remain below. Notebook executes
22cells,11inline PNG outputs,0errors; builder SHA
`3d3c1aa0cd94b907879974a62c8d603ea8d629ac8ec7cf1f4490b306082096e0`.

Notebook03's final matched-network figure was simplified for supervisor-facing
presentation. It now shows only the raw z0-versus-z1 path over frames0–20 and,
for each frozen encoder, the frame-to-frame z0 and z1 changes beside the true
framewise p-ratio. Frame20 displacement
normalization, the frame199 direction, cumulative boundary-length change,
the colorbar and auxiliary direction/increment tables were removed. This is a
source-only presentation change: the notebook was deliberately not executed,
and its outputs were cleared pending the requested manual rerun. Builder SHA
`84eece346e65afd69b396b8888932fa9ebeba2578d03c6642053d65c335c4cf0`.

Notebook03's endpoint-motion/final-p-ratio analysis was removed because it
mixed an across-network endpoint statistic with the intended within-trajectory
motion question. The remaining correlation figure separates (1) initial z
versus final p-ratio across 80 networks from (2) latent change since frame 0
versus y-deformation within frames 1–20 and (3) latent change since frame 0
versus the same-frame p-ratio. The across-network delta-z curves, endpoint
delta-z/slope bars, all frame-199 direction diagnostics and their extra tables
were removed. The matched example likewise overlays z0/z1 change since frame 0
with the ground-truth frame p-ratio. This was a source-only edit; outputs remain
cleared for manual rerun. Builder SHA
`22450e1da3077dbc6cbad2eab5ef98d5c218eb76c7cfe4d0cd30b3e3d8c68c59`.

Notebook03 now ends with a concise supervisor-facing interpretation of the
learned mapping. It states that a complete graph frame (positions,
connectivity, edge geometry and stiffnesses) is encoded into z0/z1 without an
optimization-class or p-ratio input; one-network training can rely on broad
source identity and dominant deformation, whereas twenty-network training
must also resolve within-source structural and response variation. It also
explains the node- versus stiffness-optimized separation through their
different geometry/edge-length and stiffness-pattern inputs while warning
that latent axes have no fixed physical names. Source was rebuilt and checked
without notebook execution; outputs remain cleared. Builder SHA
`2edc16e2cb60ad7c918eecf929983ca233a7c42231fec30d8901f0af5df8dc10`.

Notebook03 stiffness-edge rendering now compares the completed mini_shared
original-only arms on the identical held-out stiffness-optimized network40 at
frame0: stiffness_only trained on20 stiffness originals(job4682401, AE SHA
78d2eb176be0dbf825a1d743db5db3efb9a00826f7ff84c384d77b4052dc858b)
versus joint_original trained on20 stiffness+20 node originals(job4682402, AE
SHA429dbcf558cfe3b39047c1cd48cb2c502c7c2ab56bbf7dd1ee5677a2433ebb1c).
No mixed-T data, source label or p-ratio enters either fit or this attribution.
For each of830 undirected model edges, the response-blind score is the L2 norm
across z0/z1 of gradient times normalized stiffness input, combining current
and reference edge routes. Panels percentile-rank scores separately; edge
width still shows physical stiffness, and periodic drawing edges are removed
through graph_utils. Rank correlation between the two complete edge score
vectors is.988552 and their top10% overlap is65/83(.7831). This is local
sensitivity, not causal deletion. Artifacts are under
notebooks/results/edge_attribution_stiffness_vs_joint; CSV SHA
509ffb7206cad050c04c81cef8980496247f8a13ba366f919930d107b223642f and
exporter SHA91e6bd743a4a0bb98d929a00dce55d40f5e2a6a3ca4b6035a642e9e99fc1fdb9.
Notebook source was rebuilt and outputs cleared without execution; builder SHA
`30d372d938537a0da93e5c6ee59e603ad24b491c69431f38578a1e7f7d0ddebe`.

Notebook03 feature attribution and full count-morph paths were extended at user
request. The earlier stiffness-vs-joint edge export incorrectly combined
compact current-edge channel3(relative stretch) with reference-edge
channel3(stiffness) under a stiffness label. It is superseded: edge colors now
use reference-stiffness only. A response-blind gradient-times-input audit on
the same heldout stiffness-original network40 ranks eight actual input
families at frames0 and20, L2 aggregated across z0/z1 and displayed as a share
of the sum of family scores. At frame0, stiffness-only influence shares are
reference node positions61.66%, stiffness26.42%, reference edge directions
8.13%, reference edge lengths3.79%; joint-original shares are84.40%,3.41%,
6.31%,5.87%, respectively. At frame20, stiffness-only is reference positions
51.25%, relative stretch13.89%, edge-length change10.49%, stiffness9.22%, node
displacement7.42%; joint-original is reference positions58.86%, node
displacement12.44%, relative stretch8.91%, edge-length change6.31%, reference
edge length5.42%, reference edge direction5.33%, stiffness2.09%. These are
single-graph local sensitivities and family sizes differ; they are not causal
deletions or population estimates. Feature CSV SHA
`1f8e0afe36002648d9ad440a56d77afa804d7fd32d7c0fe53f7039cbc1a4030e`;
exporter SHA
`42e46a1361426401db25653e9438929cf294901730bf3d3d0d3afd219a6b8b1a`.

The previous count-morph cache held only8 fixed paths/source/cell. Frozen seed
123 checkpoints were evaluated post-fit on the same20 heldout stiffness-low
IDs40..59 for all200 frames and counts1,2,4,8,10,12,14,20:32000/32000 finite
latent rows, no training, response input, selection or alignment. First PBS
attempt4687102 exited1 after count1 because intermediate ae_only bundles were
passed to the full experiment loader; no artifact was retained. Corrected
attempt4687109 used the repository ae_only loader and exited0 in15:35,
45:17CPU,3384164KiB peak memory on8CPU/16GB shared. Output SHA
`5a9789408d0d1f3bd22ddaa714c2a65336831ced4a122bb5bd99a66b38017de0`;
exporter SHA
`e3b7e928187e1248ab459e4ad5453a1478cbd628bd6d76004c5341184352135f`.
Notebook03 now plots all20 complete matched paths in every count panel and the
top-five feature-family ranking above corrected stiffness-edge maps. It was
rebuilt but not executed; outputs cleared. Builder SHA
`b0e34f32af5019f14851ae0bace8532cfc982cc9a948579c115baf45cfff1035`.

Notebook03 feature-family gradient-times-input attribution was extended from
frames0/20 to0,1,2,3,4,5,20 for the same heldout stiffness-original network40
and the same frozen stiffness_only/joint_original AEs. The bar small multiples
were replaced with one heatmap per model; cells at or above5% are annotated.
Reference positions remain the largest single family through frame5: their
shares for stiffness-only are61.66,59.94,55.01,52.12,50.60,49.91%, while
reference stiffness falls26.42,25.71,23.02,20.58,18.52,16.82%. Joint-original
reference-position shares are84.40,82.24,76.03,71.82,68.90,66.84%, with
stiffness3.41,3.30,2.96,2.72,2.55,2.43%. Summed dynamic-family shares rise
from0 at frame0 to24.22% stiffness-only and20.30% joint-original by frame5.
Same local/single-graph/non-causal and unequal-family-size qualifications
apply. Feature CSV SHA
`753f4816bf95c6622bc5ac449ab6940d75d65f99fb58189cdebf1af75913f7cc`;
exporter SHA
`bfa5abda923a74e436348d1211523163af0a14d81dcc9fedf065c490b5e5edc0`.
Notebook was rebuilt without execution and outputs cleared; builder SHA
`ae87a9f7e42443294a6bc150d083b449aa2afcfd26debc11e13061b4620cd4f1`.
### Declared 200-MD-step, 500-frame rerun — 2026-09-15

User requested repeating the notebook01-03 mini-temperature studies on the
equivalent MetaForge family stored every200MDsteps, training on exact frames
0..499. The four declared inputs are the node/stiffness x low/mixed branches of
`mini_temperature_200_1500frames`, each200 trajectories x1500 frames. The
predeclared cached prefix ends at MD step99800 and strain.00998; this is denser
but only half the physical horizon of the prior200-frame x1000-step experiment
ending at199000/strain.0199, so results will not be called horizon-matched.

The frozen reproduction scope is: all-four one and20 trajectories/source,
joint low-T, node-low-only, stiffness-low-only, joint mixed-T-only, plus the
nested counts1/2/4/8/10/12/14/20 x seeds123/456/786 AE latent-morphology
matrix. All retain the response-blind fresh2D message-passing AE, exact uniform
post-warmup frame weights, frozen one-step delta propagator, and coordinate or
latent validation selection. Train IDs are nested0..19, validation20..39
(the all-four arms retain their prior30-trajectory validation allocation), and
heldout-development IDs40..119. Low-T primary p-ratio is the physical frame499
endpoint. Mixed-T primary p-ratio is normalized boundary-strain affine OLS over
frames150..499: frame150 is MD step30000, preserving the previous fit window's
physical start. AE reconstruction and autonomous rollout are always separate,
source-wise, with valid/total counts. No response enters training or selection.
The completed cached artifacts will populate separate executed notebooks under
`notebooks/dynamics/200_md_step/`; notebooks01-03 are not overwritten. The
duplicates emphasize complete500-frame/99,800-MD-step paths and early
transients rather than merely transplanting the old plots.

Data preparation streams and verifies every selected per-trajectory SHA rather
than loading the24.1GB of monolithic files together. It checks all240,000
selected frames for finite coordinates, exact time=200xframe, fixed topology,
reference positions and stiffness; it also checks paired low/mixed identities
and no cross-family topology overlap before writing four120-trajectory caches.
`CONTRIBUTING.md` was requested by repository policy but is absent from this
checkout; AGENTS.md and the experiment index/logs were followed. Exact protocol
is `hpc/experiments/mini_temperature200_frames500/protocol.json`. Data audit and
cache job4687224 is accepted on mendels_q with2CPU,16GB and
place=free:shared. Prepare/PBS/protocol SHA256 are respectively
`d2754fec575ff534cc60dcc18f14c3a140f64f102be9fc06cb6604b663638de6`,
`38f2dd1381342c9dac1d6f29db32355326589a6b29b53ceb1387d4609b6c0b6e`,
and `cfa06218edf3683b07b454ac29365e7def7bb270025b6ce30dd328a76255bf8b`.
Training is not released until this job succeeds; no result exists yet.

Preparation job4687224 failed safely after seven seconds on the first graph,
before any cache or model fitting: the auditor incorrectly expected converted
`reference_context_positions` on raw MetaForge graphs. The raw schema has x,
edge_index and four-channel edge_attr; the standard repository loader derives
reference fields from frame0. The schema-only correction audits raw frame0 x
implicitly through finite coordinates and verifies fixed topology plus the
stored last edge-attribute stiffness channel. It does not alter any graph
tensor, split, frame, model or metric. The six fit jobs4687251..4687256 and
collectors4687257..4687262 were terminalized by the failed afterok dependency
and provide no result; they remain recorded for provenance. A corrected data
job and fresh dependent fits will be recorded below.

Corrected data retry4687263 also failed safely at the first graph after ten
seconds, before caches/fits, because PyG reports a present but None `pos`
attribute on this raw schema; coordinates are the tensor `x`. This is another
auditor-only schema error. Retry1 fits4687264..4687269, collectors4687270..
4687275, morph array4687276 and reuse jobs4687277/4687278 were terminalized by
their afterok dependencies and have no result. The next auditor requires a
tensor-valued pos and otherwise uses x[:,0:2]; a four-source 500-frame local
smoke audit precedes another submission.

Data retry2 job4687289 then completed exit0 in00:03:47 with2644884KB reported
memory (Python peak2861980KiB). Four caches contain exact IDs0..119 and frames
0..499; SHA256 node-low/node-mixed/stiffness-low/stiffness-mixed are
`7b011b3d28ad7ffa2ec5ac76f1072265ee8bd502e0aa8aec13ea05c5d6e49f14`,
`6ad055cc9a3b8ef1342d2f6da41c2eda65595d841db694c6dbb81f594ed9f815`,
`6609601352f2577b7001acae9e1a8cd1a94deb9ef61e6ac392fb3e64ca78385c`,
and `38a253595bca5163409d4375ccec2c2010c4c96e734a111981798d2d7fcf40d6`.
All240,000 frames passed the declared checks, paired low/mixed provenance
matched, and standard-loader plus compact-batch smoke produced112x2 nodes,
644 directed message entries and four reference-edge channels.

Full-matrix snapshot code_v4 was submitted only after this audit. Its six base
fits4687313..4687318 and dependent collectors4687319..4687324, morphology
array4687325 plus reuse jobs4687326/4687327, and attribution4687328 were then
cancelled or failed before usable fitting after a packaging-only root error was
found: copied evaluate.py formed `notebooks/notebooks/...` when locating the
frozen historical evaluator. Array tasks15..21 exited1 in9-12seconds; remaining
active work was cancelled rather than knowingly wasting compute. All logs and
job identities are preserved. Root discovery is corrected to locate the parent
containing both src/lss and notebooks; the scientific protocol is unchanged.

Clean packaging retry code_v5 passed static recipe parity and the frozen
evaluator root check. Six fits4687329..4687334 are running; collectors
4687335..4687340 are held afterok. Morphology array4687341 has all22 fresh
cells running; reuse cells4687342/4687343 are held on the matching one-/twenty-
source fits. Four-model attribution4687344 is held on all required fits. Every
job uses mendels_q,8CPU,16GB,placefree:shared without a host pin. Frozen code
manifest SHA256 is
`b0755d5480360df0972c6f115014b0689ddbde65fc3e9fee891c8393a4395825`;
data manifest `347c165087b2698131845318ddc37250a9f6689e5f707c2d7b34f2d8fc073f87`,
protocol `af38299d5496d8782973b3e49315f1b53f1d87727bb14abe76982680ecf471ef`,
and morph matrix
`6cada93be5c090f389efbfd6f8af0b00356e18e5f8bf922122f7cb4300291f7d`.
The morphology output saves all80 heldout initial states and full500-frame
paths for fixed IDs40..59 per low-T source/cell. Results and executed duplicate
notebooks remain pending.

Later status audit found code_v5 base jobs4687329..4687334 exited1 only after
every arm completed its AE and propagator smoke fit. The collector smoke chose
node_low alone, wrote its endpoint evaluation, then grouped an empty mixed-fit
table and raised KeyError(source). Production training never started and the
dependent collectors/attribution did not run. This is an evaluator-smoke bug,
not a model result. All six smoke checkpoints and histories are preserved. The
correction evaluates node_low plus node_mixed during smoke and constructs an
explicitly schematized mixed-fit table. Corrected smoke collectors will gate
production-only fits, avoiding duplicate smoke training.

Morphology is independent of that collector: array cells0..19 completed exit0
with receipts; cells20/21(count20 seeds456/786) remain running. Count1/count20
seed123 reuse jobs were terminalized only because their base-fit dependencies
failed and will be resubmitted after repaired production fits.

### Notebook01 focused initial-state and temperature audit — 2026-09-15

At user request, original notebook01 no longer contains the secondary AE/
autonomous-rollout section; those diagnostics remain notebook02's role. The
trajectory plot now selects the stronger raw initial coordinate using only
heldout stiffness-low correlations. It selects z0, Pearson r=-.858 versus the
slightly weaker z1, and the focused stiffness-low/mixed scatter plots show the
actual training ID0 as a star without including it in the heldout correlation.

The exact source-appropriate position-derived training responses are all
negative: node-low endpoint -.250347, node-mixed frames30..199 strain-OLS
-.258283, stiffness-low endpoint -.028005, and stiffness-mixed strain-OLS
-.027369. Thus the frozen historical model was not trained on a positive
p-ratio example. It was not replaced with a response-selected positive network,
which would violate the response-blind sample-selection rule.

For each mixed-T heldout trajectory, physical transverse fluctuation is the SD
of residual y-displacement after affine removal of its response to x-displacement
over frames30..199. Fluctuation correlates with temperature: Pearson versus
log10(T)/Spearman versus T is .700/.841 node and .754/.901 stiffness, all80/80.
The sole mixed training example is0.1K while heldout data span.1..30K. This
confirms a temperature-dependent fluctuation signal and documents evaluation
outside the training temperature, but alone is not causal proof of temperature
extrapolation because network identity also varies. Notebook executes17cells,
4inline PNGs,0errors. Exporter/builder/notebook SHA256 are
`ad610cbfeb8d6449aa552949b9e864fad4d6580230b85550b9d49cbd7d50ddce`,
`4eb33d3dbc9ea5ab90004e59529e7e5a46153929ebff4cea39c41ca7b97c836c`,
and `2fba3f8274f7241941c087fccc5c17252df5c713e3aebdd368e620b7062c5c27`.

### Notebook02 cumulative mixed-T horizon estimator — 2026-09-15

The existing mixed-T R2 horizon curves used a noisy single-frame endpoint
ratio even though the final table used the frames30..199 linear strain fit.
Post-fit job4687484 completed the same cumulative normalized boundary-strain
affine fit over frames30..horizon for every horizon37..199, separately for AE
and autonomous rollout. Frame199 reproduces the existing final-fit artifact to
<1.2e-16, and before/after checkpoint hashes are identical. No fitting,
selection, or checkpoint mutation occurred. Job used mendels_q,8CPU,16GB,
placefree:shared.

Per user clarification, autonomous rollout from the one-trajectory model is
not part of the scientific comparison and is omitted from notebook02 plots and
tables; that model is used only for latent-organization interpretation. The
position-prediction diagnostic reports only the 20-per-source model. Its mixed
node AE/rollout R2 at horizons100/150/199 is .526/.591, .883/.900, and
.938/.958. Mixed stiffness AE/rollout is .613/.407, .581/.488, and .640/.527,
all80/80. Early prefix fits remain unstable because the initial fit windows are
short: displayed values are clipped at0 while CSVs preserve negatives. Low-T
curves retain the physical endpoint estimator; mixed-T curves use cumulative
fits. Notebook02 executes14cells,4inline PNGs,0errors. Exporter/builder/notebook
SHA256 are `23356303123777c30550765a06375cf27b39d5a9fc3a0c380572433d22f1e62f`,
`62251217f093d07685d5d697b04cfb66d8024db1ecb9b96d972c25d0201bfa10`,
and `29199ece806bf4303a791b0fc20014b9cc4f739c471c73626b2bb914b8ea2730`.

### All-four AE with low-T-only propagator — 2026-09-15

User identified the missing hybrid behind the historical06b interpretation:
expose the AE to both low/mixed trajectories but prevent stochastic mixed-T
increments from supervising a deterministic propagator. Freeze the completed
all4-twenty AE seed123 (SHA256
`3662a61b533761a252cec48847b476ca05bb65c79bd77489c12da89068e520fb`),
then fit the otherwise identical deltaMLP64/reference-mean16 propagator on
node_low+stiffness_low IDs0..19 and select only by low-T latent-delta validation
loss on IDs20..39. Temperature/sourceID/p-ratio/strain remain absent. Evaluate
all four heldout-development sources IDs40..119 with the endpoint metric and
the normalized boundary-strain OLS over frames30..horizon37..199.

Low/mixed same-ID trajectories share topology, but no train/validation identity
overlaps heldout IDs40..119. The AE has mixed-T exposure; the propagator does
not. In addition to mean-response p-ratio R2, predeclared post-fit diagnostics
measure true-versus-predicted transverse residual SD, its temperature
association, and framewise residual waveform correlation. These distinguish
predicting through thermal noise from predicting its stochastic realization.

Frozen snapshot `all4_ae_low_prop_1000/code_v1`, code-manifest SHA256
`44273f41d3ec5ca9666cbae12ff330b744fd4618f0ce454ce16344920326ed9a`,
protocol SHA256
`3147e788b34b6e8f5a579aff21f8368268f5d46de506119818c4509d6f17c6ea`,
and unchanged data-manifest SHA256
`c92162d0c2fd475e41f13f41596685274b346e7d81d23e9115aba317948c824a`.
Initial sandboxed qsub failed before job creation because PBS could not write
its `/var/tmp` script; frozen files were retained. Direct retry submitted fit
4687497 and afterok collector4687510, each mendels_q,8CPU,16GB,
placefree:shared,8h, without host pins. Fit4687497 completed its one-epoch smoke
propagator but failed while exporting the smoke exposure receipt because direct
MetaForge graphs lack optional `source_sim_id`; production never started and
collector4687510 cannot run. This is an identity-schema failure, not a model
result. Code_v2 derives receipt IDs from the exact frozen split, changes no
scientific setting, and uses a distinct retry output so the failed smoke is
preserved. Retry code-manifest SHA256
`9a150377314efb46ff6f201ddfddf8af22c0173f78f7be7cd35d67a676237bae`;
fit4687511 and afterok collector4687512 submitted with the same resources.
Results pending.

### Two-frame mixed-temperature extrapolation pilot — 2026-09-15

At user request, this focused pilot observes only frame0 (reference) and frame1
(first displacement), then stochastically forecasts frames2..199. Both the 2D
MP2/reference-context16 AE and Gaussian latent propagator train only on the
mixed-T node/stiffness sources at0.1K and1K. The model receives no temperature,
source label, p-ratio, or strain. The heldout-development evaluation comprises
the remaining81 IDs per source at5/10/20/30K; IDs120..199 remain untouched
final test. Because network identity changes with temperature, the declared
claim is combined temperature-and-unseen-structure extrapolation, not isolated
temperature causality.

The primary metric is decoded-position normalized-boundary-strain p-ratio R2
from frames30..199, reported separately for AE reconstruction and the mean of
8 autonomous stochastic rollouts, source-wise and temperature-wise with
valid/total counts. Predeclared fluctuation checks are transverse affine-fit
residual SD, latent-increment jitter, temperature trend, and stochastic interval
coverage. Training has29 IDs/source (17 at0.1K,12 at1K), validation has10
(4/6), and high-T evaluation counts are25/17/19/20 at5/10/20/30K.

Frozen snapshot `mixed_temperature_extrapolation_2frame/code_v1`, code-manifest
SHA256 `b71dae11f0c3a7475e78118fcde1e31bd9be0e457f34f8a3de4521d62f980809`,
protocol SHA256
`fe5ab1f20e7f0f61c998b09fe75d8b21a70395671f8ab58e5cd861436d3a208a`,
data-manifest SHA256
`c92162d0c2fd475e41f13f41596685274b346e7d81d23e9115aba317948c824a`,
and split-audit SHA256
`04ad927a797d87b731d5b86dcea15bf22d48672b6c9817a62a215b9a3326f3a7`.
Smoke4687537 gates AE4687538 and dynamics/evaluation4687539. Jobs use
mendels_q,8CPU,16GB,placefree:shared without host pins. Results pending.

Smoke4687537 completed its AE smoke fit, then exited1 before dynamics fitting:
the generic capacity loader expected a `spec` field that the standard
`ae_only` checkpoint does not contain. This is a loader-schema failure, not a
model result; the AE smoke artifact and failed log are preserved. Code_v2 uses
the matching standard AE-cache loader and distinct retry smoke paths, with no
scientific change. Its code-manifest SHA256 is
`470a6c3e0e370917c20be81c2d7f6f941f5563df7710d859eac1f2d6ef92e872`.
Retry smoke4687543 gates AE4687544 and dynamics/evaluation4687545 with the
same resources. All three completed successfully. On high-T development IDs,
AE reconstruction/8-sample autonomous rollout fitted-p-ratio R2 is
.7993/.6325 for node_mixed and .6251/-.0043 for stiffness_mixed, all81/81
valid. Source-temperature rollout R2 for node is .6804/.6086/.5693/.6315 at
5/10/20/30K; stiffness is -.0911/.2396/-.3952/.1733 with25/17/19/20 valid.
The stochastic interval contains true p-ratio for .765 node and .691 stiffness.
However, autonomous transverse-residual SD is only .481 and .393 of truth,
and latent-increment jitter only .289 and .324 of truth. Thus the two-frame
model retains useful unseen-high-T mean-response signal for node networks but
does not establish stiffness mean-response extrapolation or correct thermal
fluctuation scaling. AE high-T values are representation tests because the AE
encodes observed high-T frames; they are not autonomous forecasts. Final IDs
120..199 remain untouched. AE/dynamics SHA256 are
`f00ffb454aaa50366c1ab871633d787d1913ea7e4568f3c45968fb7b57ed93aa`
and `53625042c65cd21a8b6cd24360b6673644bb88d1d23e039385ee916d4c83dce4`.

### Executed 200-MD-step dynamics notebooks — 2026-09-16

The completed dense-cadence study is presented separately under
`notebooks/dynamics/200_md_step/`; the original notebook01-03 files remain the
1,000-MD-step study. The dense data use frames0..499 at200MDsteps/frame and end
at99,800MDsteps, whereas the originals use frames0..199 at1,000MDsteps/frame
and end at199,000MDsteps. The new notebooks are
`01_one_trajectory_per_source.ipynb`,
`02_twenty_trajectories_and_rollout.ipynb`, and
`03_latent_morph_and_attribution.ipynb`.

For the all-four 20-per-source model, frame499 low-T endpoint p-ratio R2 is
.827602/.782599 AE/rollout for node and .389430/.317415 for stiffness, all
80/80 valid. Mixed-T frames150..499 strain-OLS p-ratio R2 is
.409609/.324559 for node and .291957/.273409 for stiffness, all80/80. The
joint-low model reaches low-T .954697/.957321 node and .935150/.801898
stiffness, while its mixed-T transfer is .188018/.612441 node and
.145180/.373889 stiffness. One-per-source is approximately zero, and the
joint-mixed-only arm does not recover useful post-fit R2 on this shortened
physical horizon. The true mixed-T trajectory-fit median R2 is only .255970
node and .195556 stiffness; predicted paths are considerably smoother. This
supports the interpretation that denser sampling does not replace sufficient
total deformation.

Notebook01 has11cells/3inline plots, notebook02 13cells/4plots, and notebook03
11cells/4plots; all code cells executed with zero errors. Notebook01 executed
locally after loopback permission was granted. Shared render job4687720 exited0
for notebooks02/03 using mendels_q,2CPU,8GB,placefree:shared. Builder SHA256 is
`c215a034fe6345c8f33656f2ba8b225d209b758a8f2a90bfaa8047048f205e1f`.
Notebook SHA256 values in order are
`8615c6041abf1339fdd19433208832187678d1bd11976c39a95ff413c776df1e`,
`d72c84243660384a2c4e1e4c4bd252ac250520153c1f052646a73dc617022e4e`,
and `32e481a5258890bb08cda46521f72d72a0e500951079d78f636436485a60e653`.

### Declared first-50-frame ablation on 200-MD-step data — 2026-09-16

At user request, this matched ablation trains only on frames0..49 (MD steps
0..9,800) of the audited 200-MD-step caches, while evaluating heldout IDs40..119
through frame499 (MD step99,800). It includes the all-four one-per-source and
20-per-source arms at seeds123/456/786. Architecture, train/validation IDs,
coordinate-only objectives, uniform frame weights, optimization budgets and
checkpoint rules remain unchanged. AE limits are50frames; propagator limits
are49 one-step transitions. p-ratio and strain remain absent from inputs,
losses and selection.

Predeclared reporting separates endpoint p-ratio at frames49 and499, AE
reconstruction from autonomous rollout, and every source with valid/total
counts. Mixed-T additionally retains the original frames150..499 normalized
boundary-strain OLS as a strict extrapolation diagnostic and records a
frames0..49 in-window fit. Full latent paths for both low- and mixed-T sources
are exported from the frozen checkpoints. Seed123 gives the direct matched
comparison to the completed 500-frame training; three first-50 seeds quantify
its stability. No final-test IDs120..199 are used.

The frozen protocol is
`hpc/experiments/mini_temperature200_train50/protocol.json`. A single smoke
fit/collection gates all six production fits; each job requests mendels_q,
8CPU,16GB and placefree:shared without host pins. Jobs and frozen hashes are
recorded under `notebooks/results/mini_temperature200_train50/job_ledger.json`.

### Mixed-T 1,000-MD-step rollout metric audit — 2026-09-16

At user request, the frozen all-four 20-per-source seed123 model was audited
without changing any notebook or checkpoint. Existing cumulative prefix
artifacts show that autonomous predicted-prefix versus final true frames30..199
p-ratio R2 is already .960 at horizon37 and .958 at199 for node mixed-T. For
stiffness mixed-T it is .595 at37 and .527 at199. In contrast, same-horizon
predicted-prefix versus noisy true-prefix R2 rises .114 to .958 node and .083
to .527 stiffness. True-prefix versus final-truth R2 itself rises from strongly
negative to1.0. All comparisons use the same80/80 heldout IDs40..119.

Post-fit job4687761 then evaluated a fixed30-frame rolling strain window for
horizons59..199. Same-horizon R2 does not improve: node is .221 at59, .020 at
100 and .223 at199; stiffness is .059, .102 and -.037, all80/80. Meanwhile
rolling predicted p-ratio versus final true p-ratio remains high and nearly
constant: node .960/.959/.952 and stiffness .586/.537/.473 at those horizons.
The true rolling-window fits are intrinsically weak (median physical fit R2 at
horizon199 .123 node and .072 stiffness), whereas predicted paths are nearly
perfectly linear. Therefore the increasing cumulative-horizon R2 is dominated
by maturation/averaging of the mixed-T truth estimator, not improvement of the
autonomous rollout later in time. The rollout has largely selected its smooth
network-specific response much earlier.

Job4687761 exited0 in00:03:50 using mendels_q,8CPU,16GB,
placefree:shared; peak memory3404724KB. Checkpoint SHA256 values were unchanged
before/after: AE
`3662a61b533761a252cec48847b476ca05bb65c79bd77489c12da89068e520fb`
and propagator
`9ab4b2c4c7e630f368fc24b3a105a751bba2e97b153b212e6229cd30133dcb47`.
Audit script SHA256 is
`74e0671fd9a0fbc6b988cc203c21a867d23ad07be163d80916c8cde432d07798`;
artifacts are under `notebooks/results/all4_coverage_1000/rollout_metric_audit`.

### Mixed-T 200-MD-step rollout metric audit and notebook update — 2026-09-16

The same post-fit decomposition was applied to the frozen all-four
20-per-source 200-MD-step model, all80/80 heldout IDs40..119. Cumulative
same-horizon rollout R2 rises from -.015/.010 at horizon157 to .325/.273 at
499 for node/stiffness mixed-T, but the true prefix versus final truth estimate
also matures from extremely unstable values to1.0. Rollout-prefix versus final
truth is already .466 node and .101 stiffness at157, becoming .325 and .273 at
499. Thus node does not genuinely improve with horizon; stiffness gains some
final-response information, but far less than the raw cumulative curve implies.

A fixed150-frame window spans29,800MDsteps, matching the physical duration of
the 30-frame window in the 1,000-MD-step audit. Same-horizon R2 at horizons299/
400/499 is .068/-.164/-.085 node and -.001/.121/.109 stiffness. Fixed-window
rollout versus final truth is .404/.295/.202 node and .179/.286/.312 stiffness.
The cumulative rise is therefore again dominated by the improving truth
estimate and growing averaging window. The physical rolling fits remain weak
at frame499: median truth fit R2 .089 node and .184 stiffness, versus essentially
1.0 for the smooth predicted paths. Checkpoints were hash-identical before and
after. Audit script SHA256 is
`2e1230df3ccd146dba180b0b2c1dec8d488e0e2b90a37768c23ff273aedc255a`;
artifacts are under
`notebooks/results/mini_temperature200_frames500/rollout_metric_audit`.

Frozen-checkpoint jobs4687754/4687755 exported complete mixed-T latent paths
for the one-/20-per-source models: two sources x80 heldout trajectories x500
frames each, with output SHA256 values
`6f4d001535c538d50c2ab2ad3c2ef25594b81bd657923b5b24a06010411fc170`
and `3e33f99a6279fc7a283fb469ced762483707d4b0c9b9f285c9d56e3476718e02`.
The 200-MD notebook01/02 latent displays now use these mixed-T paths. After the
audit, the user requested a simpler presentation: notebook02 for both 1,000-
and200-MD studies now shows endpoint p-ratio R2 against MD step with prediction
and truth evaluated at the same frame, followed by the final network-wise
scatter. The estimator-maturity/fixed-window panels were removed from the
notebooks but their frozen audit artifacts above remain preserved. Curves clip
negative R2 visually at zero while the endpoint tables retain exact values.
Both revised notebook02 files executed with every code cell complete and zero
errors. Their SHA256 values are
`2d136ae37d38e838c842fb1a2ca9f8431a755a8c8dad941f1d2d729c0a78bcac`
(1,000-MD) and
`c2a375e7c6b7f7c65c4fae189fcfd21192c8ae3ac9464315f6dd00f8a950fdad`
(200-MD). The 1,000-MD latent-path display uses a centered three-frame vector
average, keeps frames0/199 exact and shows the raw path faintly; this supersedes
the global quadratic z0/z1 display without changing any metric.

The mixed-T network-wise scatter plots in the 1,000-MD notebook now use a
shared logarithmic temperature colour scale (0.1--30K), with source/model
identity retained by subplot or marker. Temperature comes from the hashed
MetaForge manifests and remains a display-only diagnostic; it is not supplied
to either model. The revised notebook executed all8 code cells with zero errors.

The corresponding final frame-499 true-versus-predicted p-ratio scatter in the
200-MD notebook now uses the same shared logarithmic 0.1--30K temperature
colour scale. Sources remain separated by subplot; the endpoint estimator and
frozen predictions are unchanged. Temperature is joined
from `mini_temperature200_frames500/data_manifest.json` by source and trajectory
ID and is display-only. The revised notebook executed all6 code cells with zero
errors; SHA256
`3bd036a26c61c9631f224bf89f93ea5cae049d0fd726c25dd07546471611e792`.

### Mixed-T initial-latent anchor pilot -- 2026-09-16

At user request, one seed tests whether explicitly retaining frame-zero latent
identity improves the underperforming stiffness mixed-T propagator. Baseline is
the completed mixed-only seed123 model with frozen AE SHA256
`358a57bf22e5fb7548ebc5375ae54efdb2a037d8f76ceb4cf69be5e127d1f8a6`.
The intervention appends the normalized frame-zero2D latent after the unchanged
mean16 static-context projection at every delta step. Current-z input, static
context, splits,20 trajectories/source, frames0--199, one-step delta loss,
optimizer and validation latent-loss selection remain fixed. The first MLP
layer gains exactly128 parameters; local configuration, forward-shape and
parameter-difference checks passed. No p-ratio, strain, temperature or source
label enters fitting or selection.

The single predeclared anchored run uses seed123 and a smoke gate. Heldout
development IDs40--69 (30/source) are evaluated regardless of outcome with
post-fit normalized boundary-strain OLS frames30--199 as the primary p-ratio
R2 and physical frame199 endpoint R2 as secondary. PBS fit job
`4688055.zeus-master` is running; dependent collector `4688056.zeus-master` is
held afterok. Both request mendels_q,8CPU,16GB,placefree:shared without host
pins. Frozen snapshot and ledger:
`notebooks/results/mini_temperature1000_initial_anchor_pilot/`; code manifest
SHA256 `62f6643363f34c33662ddc4193f94475486bbe5e48913059651ef89be812c87f`.

### Dynamics code and notebook simplification -- 2026-09-16

No model, checkpoint, estimator, split, or result artifact changed. The active
API now exposes one recommended pair through `lss.dynamics.canonical`: the
message-passing reference16 AE (2D by default) and the one-step delta-MLP with
mean16 static context. The historical configurable implementations retain their
old `lss.dynamics.training` and `lss.dynamics.experiment` import paths through
thin compatibility modules and are isolated under `dynamics/_compat/`.
Completed direct/factorized/path/static, broad-trajectory, local-dynamics,
observed-history/acceleration and radical propagator studies moved under
`lss.past_experiments.dynamics`; their old module paths remain compatibility
imports for frozen runners. After the moves, focused compatibility coverage
passed24 tests and22 subtests, and the final full suite passed92 tests and28
subtests.

Paper-facing notebooks01--03 for both1,000- and200-MD cadence now use shorter
section and plot titles. Both notebook02 variants display autonomous rollout
only: AE reconstruction curves, scatter panels and tables were removed from the
presentation while their frozen result rows remain untouched. All six notebooks
executed with every code cell complete and zero errors. SHA256 values are
`2e862b23e19d575385533a2089c8938a337ac565383d6e077ab93582be744639`,
`cf86a0ca765ed06d388f4dfc95f8fa7b319c56fd3482c992af5a87bfff3bc255`,
`a717c5e393bb2290a4fb7e5659fdb8aa647dc5d172d7e4352686872214eb6c1e`
for the1,000-MD notebooks01--03 and
`7438858d16b1b3fdc27201dd6b7d57a95b6a40f563594ced858544601e75e51a`,
`89fd6d006de25acf18fcc4c8bbc59783911d0ece1fadf407a66440a82ffde255`,
`ca04beb809ae0247920e1b2ad2076ba849f36fc5b9578b204a923f34fcf9ec77`
for the200-MD notebooks01--03.

Notebook03's paper-facing mechanism analysis now uses only the held-out
stiffness-optimized low-T source (IDs40--119;80/80 for each frozen one- and
twenty-per-source model). Final response is the physical frame199 endpoint
p-ratio, not the mixed-T fitted estimator. Gyration radius and position
anisotropy were removed from the static-descriptor panel; all displayed
correlations are absolute. The mixed-T feature-attribution panel was also
removed, and the edge rendering now uses the frozen low-T attribution artifact.
The rebuilt notebook completed all7 code cells with zero errors.
Its initial-latent panel now overlays node- and stiffness-optimized low-T
networks on the same z0/z1 axes, with marker denoting family and colour denoting
physical frame199 p-ratio. The later mechanism correlations remain focused on
stiffness-optimized low-T trajectories.

### Raw two-frame temperature-rollout p-ratio export -- 2026-09-16

Notebook08 is being replaced with a raw physical frame-wise p-ratio analysis:
frame199 true-versus-autonomous scatter, p-ratio R2 versus frame, per-temperature
endpoint statistics, and representative true/predicted trajectories, with
temperature encoded consistently in every panel. Prediction is computed from
the mean decoded physical positions across the same eight frozen stochastic
rollouts; no trajectory line fit enters these panels. This is post-fit
evaluation of the completed seed123 AE/dynamics checkpoints, not retraining or
selection, and final IDs120--199 remain untouched. Initial job4688130 failed
before inference because it used an environment without graph_utils; its log is
preserved. Corrected job4688131 used mendels_q,8CPU,16GB,placefree:shared and
completed exit0 in00:15:06. Raw frame199 R2 is.612353 for node_mixed and
.089240 for stiffness_mixed,81/81 valid each. Node temperature-specific R2 is
.637331/.628417/.670464/.511393 at5/10/20/30K; stiffness is
-.008409/.297348/-.288063/.145136. The executed notebook completed5/5 code
cells with zero errors; SHA256 is
`8b48c0548d993f5754cd5a761c468ab76c9642b472fe0415971feab6ab20f86e`.
Export-script SHA256 is
`12382cb4c630c222ab054d974a5030a2edf5cabfef85f88143608371dc60d5e7`.

### High-temperature AE to low-temperature transfer -- 2026-09-16

This new smoke-gated three-seed experiment tests whether a2D reference-MP2 AE
trained only on noisy20K/30K node- and stiffness-optimized trajectories retains
the clean low-T response. Training uses20 IDs/source (10 per temperature),
validation uses10/source (5 per temperature), and checkpoint selection remains
coordinate reconstruction MSE only. Frozen evaluation covers the20 matched
low-T structures and9 wholly unseen low-T structures, reporting primary
post-fit p-ratio R2 over frames30--199 and secondary raw frame199 endpoint R2,
source-wise with valid/total counts. Temperature, source label, p-ratio and
strain remain absent from inputs/losses/selection; final IDs120--199 are
reserved. Smoke job4688140 gated seed123/456/786 jobs4688141--4688143.
All use mendels_q,8CPU,16GB,placefree:shared. Protocol/script
SHA256 values are
`29a348372ab66f2ce4770378505cf2a258d709789cf98818e1fa0da85dc7b9de`
and `744e9534bac3a7a5103b28eaaae40944bc053265a5fadcc8fffa8976fc6ec788`.

Smoke4688140 subsequently passed the one-epoch training and both matched/unseen
low-T evaluation paths with exit0 in00:02:47; the three production seeds were
released and are running. Notebook01's initial-latent/p-ratio diagnostic now
uses one panel per latent coordinate and overlays node/stiffness mixed-T
heldout points, source-specific trend lines, and both actual training markers.
Its displayed Pearson and Spearman correlations are absolute.
# Five-seed p-ratio estimation at 200/1000-MD cadence — 2026-09-16

User generated five matched thermal-velocity replicas for every low/mixed,
node/stiffness dataset at both 1,000-MD-step spacing (200 frames) and
200-MD-step spacing (1,500 frames). MetaForge arrays 4688160[]/4688163[] and
their validation collectors 4688161/4688164 were still running/held at
submission. A post-fit-only analysis array 4688169[] is held after both
collectors; collector 4688170 and notebook-09 finalizer 4688171 are chained
after it. All use mendels_q, place=free:shared, no host pins. Exact resources,
dependencies, code hashes and job identities are in
`notebooks/results/five_seed_pratio/job_ledger.json`.

The predeclared primary estimator does not average five noisy ratios. It fixes
q=.10 boundary-node groups from the same network's first low-T frame, computes
normalized x/y boundary strain relative to each replica's own frame 0, removes
one intercept per thermal seed, and pools a single OLS transverse-versus-axial
slope across all five replicas; p is minus that shared slope. The analysis also
retains five separate slopes with sample SD/SEM/95% t interval, the
ensemble-mean-trajectory slope, and raw ensemble endpoint p-ratio. This is
compared against recorded source response and source-rollout response with
source/temperature valid-total counts. The 1,000-MD window is frames30..199.
The 200-MD analysis reports frames150..499, a cadence-matched physical horizon
frames150..995 (30,000..199,000 MD steps), and frames150..1499. Prefix summaries
every10,000MDsteps will test whether apparent late R2 improvement is signal or
endpoint noise. No p-ratio/temperature/source label enters training or model
selection; no model is retrained, and no final-test split is used. Shared-slope
unit tests passed3/3. Results are pending.

### 200-MD stride-five propagator pilot — 2026-09-16

User requested trying a larger dynamics step after the first-50-frame dense
training failed even near its training boundary. This pilot isolates transition
signal-to-noise without retraining the representation: the completed all-four,
20-per-source 500-frame AE is frozen byte-identically, and only propagator
`frame_skip` changes from1 (200MD) to5 (1,000MD). Training/validation sources,
IDs, architecture, static context, delta loss, optimizer,60epoch/patience12
budget and validation latent-loss selection are unchanged. Each trajectory now
supplies99 transitions 0→5 through490→495. Temperature, source label, strain
and p-ratio remain absent from inputs/losses/selection.

Three seeds123/456/786 are gated by smoke4688462; production jobs4688463--
4688465 are held afterok, and collector4688466 is held after all three. All
fits/evaluations use mendels_q,8CPU,16GB,place=free:shared; collector uses
1CPU/4GB shared. Heldout-development IDs40..119/source are always evaluated.
Matched reporting uses low-T physical endpoint p-ratio R2 at common stored
frame495 and mixed-T normalized-strain OLS on common stored frames150,155,...,
495, compared with the existing stride-one checkpoint on exactly those frames.
Exact hashes, dependencies and resources are in
`notebooks/results/mini_temperature200_stride5_pilot/job_ledger.json`.
Results pending; no final-test IDs are used.

Smoke4688462 subsequently completed all four training/evaluation source paths,
kept the frozen AE hash unchanged, and exited0 after about2.5minutes. Production
seeds4688463--4688465 were released and verified running; collector4688466
remains held afterok. Smoke propagator SHA256
`d572b64dcd797c5f6f3d050af1cf97a06237ea4ea59a8ba8a91370aa87ec3982`.

Notebook02 now adds one response-blind matched low-T latent-path comparison for
10 evenly spaced heldout IDs40..119 in each node/stiffness family. Each identical physical
trajectory is encoded by the frozen one- and20-per-source models. At user
request, the final display overlays each encoder's raw z0/z1 outputs without
centering, scaling, rotation or alignment. Their independently learned absolute
offsets and orientations therefore are not physically comparable. All four
groups now share one axis: the1-per-source paths remain orange, while only the
20-per-source paths use the common frame199-p-ratio heatmap. Solid/dashed lines
denote node/stiffness optimization, and frame0/199 are filled/open.

Notebook02 now also contains a compact endpoint-movement comparison using the
same frozen seed123 models and all80/80 heldout low-T IDs40--119 per family.
Endpoint rays are centered at zero, rotated so each model/source mean direction
is horizontal, and normalized by that cohort's median displacement magnitude;
this response-blind display exposes direction spread without comparing arbitrary
raw latent axes or scales. The final presentation uses a shared equal axis scale
across the four training/source ray panels, so the near-zero transverse spread
of one-source training is not magnified; endpoint colour denotes frame199
p-ratio. Paired bar panels show initial-coordinate, movement-distance and
movement-coordinate absolute Pearson correlations. In the one-per-source model, absolute Pearson
correlation of movement distance with frame199 p-ratio is.845 node and.115
stiffness, while absolute correlations for delta-z0/delta-z1 are.848/.844 and
.019/.140. In the20-per-source model, distance correlation is.587 node and.116
stiffness, while delta-z0/delta-z1 correlations are.977/.982 and.886/.978.
Thus one-source paths are essentially a common direction with varying distance;
twenty-source paths spread in direction, and stiffness response is represented
by the two-dimensional movement components rather than total distance. This is
descriptive frozen-model analysis, not response-supervised fitting or selection.
The executed notebook has20cells,10code cells and zero errors. Updated
builder/notebook SHA256 are
superseded by the final hashes below.

Notebook02 now tests whether the frozen20-per-source encoder uses a shared
low-T response representation across node- and stiffness-optimized families.
For all heldout IDs40--119, the left panel shows raw endpoint delta-z0/delta-z1
with source encoded by marker and physical frame199 p-ratio by colour. A single
post-hoc affine p-ratio readout fitted on both families gives R2=.971 over
160/160 networks. The stricter cross-family test fits this two-coordinate
readout on one family only and applies it unchanged to the other: stiffness to
node gives R2=.942 and node to stiffness R2=.917, each80/80. The transfer
scatter reveals a modest family-dependent calibration offset, so the supported
claim is a shared latent response coordinate, not an exactly identical mapping.
This response-calibrated linear readout is diagnostic only; it did not enter AE
training, loss, checkpoint selection or autonomous position rollout. The
corresponding builder/notebook hashes are superseded below.

Notebook02 now adds a negative-response early-turn zoom for the frozen
20-per-source encoder. It preselects the six most negative frame199-p heldout
networks in each low-T family and shows each complete raw-z path beside frames
0--20 translated by its own frame-zero z only; there is no rotation or scaling.
The same figure now adds a source-wise frames1--20 overlay of the six-network
median latent turn angle relative to the eventual frame199 direction and the
actual cumulative framewise physical p(t)=-deltaLy(t)/deltaLx(t), with separate
degree and p-ratio axes and10--90% bands. This compares temporal shape without
claiming that either latent coordinate equals the physical ratio.
Across all80/80 heldout networks/source, the frame1 angle relative to each
trajectory's eventual frame199 displacement has median46.0degrees for negative
versus3.1degrees for nonnegative node networks, and34.1 versus5.3degrees for
stiffness networks. Thus the strong initial bend is specifically associated
with negative response in this frozen seed, while the endpoint delta-z remains
the separate final-response summary. This is descriptive heldout analysis, not
checkpoint selection. The executed notebook has24cells,12code cells and zero
errors. Final builder/notebook SHA256 are
`46b1668eb780b82b8e57e77f22e92f810a8ba342736b72778fdfabbbb5dea2e4`
and `227da9d2409d9e433dea471312e19d7fdf8efbd95d33fe84d90fc72a9d640452`.

At user correction, notebook02 removed the entire normalized endpoint-ray and
bar section `Movement: one versus twenty`; its results remain historical above
but are no longer presented. The negative-p early analysis also removed the
abstract turn-angle proxy. For the same six preselected most-negative heldout
networks/source, frames0--20 now show (1) delta-z1 versus delta-z0 from each
network's own frame0, (2) the measured delta-Ly versus delta-Lx physical path,
and (3) the direct cumulative latent slope delta-z1/delta-z0 against physical
p(t)=-delta-Ly/delta-Lx. Both paths share the framewise-p colour scale. Median
within-network Pearson r between these two slopes is.950 node and.990
stiffness,6/6 each. An independent all-heldout check gives median r=.974/.991
over80/80 node/stiffness trajectories across frames1--20; fixed-frame pooled
correlation across both families is.948,.977,.930 at frames1,5,20. Thus the
early latent curve is most directly described as the evolving physical
deformation ratio, while neither raw latent coordinate individually equals p.
Notebook02 executes22cells,11code cells,zero errors. Final builder/notebook
SHA256 are
`d4fad92790ecbefd1a531a0b4d7a6f8bc81355f82ee5454b9c73487d3d5422fb`
and `c0d72f8d2378a731d3eab3bcd80e1fc81424a44a077f4fa71dac786a5d518488`.

Notebook02 now replaces the weaker component overlay with the closest simple
physical matches found by a systematic scan of the frozen seed123,
20-networks-per-source low-T heldout trajectories (IDs40--119, frames1--20,
1000 MD steps/frame). Within each network, delta-z0 follows the deformation
difference delta-Ly-delta-Lx with median absolute Pearson r=.9999 for both
node and stiffness sources; delta-z1 follows the deformation sum
delta-Lx+delta-Ly with median absolute r rounding to1.0000 for both sources
(80/80 each). The ratio relation remains strong but visibly nonlinear:
median r(delta-z1/delta-z0, -delta-Ly/delta-Lx)=.9739 node and.9910
stiffness (80/80). The inline plot normalizes each displayed curve by its own
frame20 value, so it establishes near-identical temporal shape rather than
equality of units or a universal cross-network calibration. Notebook execution
completed with22cells,11code cells, zero errors and zero warnings. Final
builder/notebook SHA256 are
`a36162164a4df10a961f6623047b8fbd850d8ad912e7a595555bcbeb2176a492`
and `41897017295f098d0fb5f1953b697a1d79dc12d36e8a0fb6eb54cd60abcd631d`.

Notebook02 now exposes all six selected negative-p trajectories individually in
the early physical/latent shape comparison, using one colour per network and
solid/dashed styles for latent/physical quantities. A third column shows raw,
unscaled delta-Lx, demonstrating that it is not identical across networks. Over
all80 heldout networks/source and frames0--20, every source has80 distinct
delta-Lx curves; the maximum same-frame across-network range is.00952 for node
and.02047 for stiffness. Among the six displayed networks the corresponding
maxima are.00771 and.00824. What is nearly shared is the normalized temporal
shape, not the delta-Lx magnitude. Notebook execution remains22cells,
11code cells, zero errors and zero warnings. Final builder/notebook SHA256 are
`36ade3ac6c41f9fe9014d9b78f5009cebdc9b9c5d9410faa06bf0a17da47440f`
and `ec3bc182838e3b5b2cdb604f462732c129f8f70850c90d575ef631cf386cf00b`.

Notebook02 now distinguishes subtracting versus normalizing the initial box.
The cached x_deformation already equals Lx(t)-Lx(0) using fixed frame-zero
boundary nodes. Initial Lx nevertheless varies from9.73--13.86 for node and
9.85--19.64 for stiffness. Dividing by each network's own Lx(0) collapses the
six displayed compression curves strongly. Across all80/source over
frames0--20, the maximum same-frame raw delta-Lx range is.00952 node/.02047
stiffness, whereas the delta-Lx/Lx(0) range is.000316/.000243. The notebook
shows raw and normalized curves side by side. Widths were recovered from the
exact hash-verified source datasets with fixed quantile-.10 boundary nodes and
cached as160 unique rows in `test/initial_box_widths.csv`.

Notebook02 also adds the requested centered-change diagnostic, defining
delta-z(t)=z(t+1)-z(t-1) and applying the same centered operation to physical
deformations at frames1--19. Median within-network absolute correlations over
80/80 trajectories are .992/.935 for delta-z0 versus centered
(delta-Ly-delta-Lx), .987/.976 for delta-z1 versus centered
(delta-Lx+delta-Ly), and .963/.972 for their latent/physical ratios
(node/stiffness). Pooled across networks, the component correlations fall to
.860/.016 and.862/.372, showing network-specific component calibration; the
centered ratio is more consistent across networks within each family at
.882/.976. Thus the derivative test supports local physical tracking within
each trajectory but not a universal raw-coordinate identity, especially for
stiffness. Notebook execution has
22cells,11code cells, zero errors and zero warnings. SHA256 for the width
collector, width cache, builder and notebook are respectively
`0b709ec05b153b7de997f2217353ded804b8ad244ee21f859f6e99a0c8e99391`,
`c776272d2c35ba94caee278d8616c9c70532f00f85e9bc91488af9d2d17cb8bd`,
`04111f87835fa8c123b5f998cc3987373a0ca1b1b0cde676fb23651f271fbeb4`
and `40f6117f192b81a4bd320b68716f59bf4a3b2cc1ed3543a6376bb423c46072ef`.

Follow-up frozen-data diagnostic: OLS slope of x deformation versus frame does
not correlate with frame199 low-T p-ratio once each network's initial box width
is accounted for. Over frames0--20, Pearson r for the strain slope
(delta-Lx/Lx0)/frame is.016 node and.026 stiffness (80/80); over frames0--199
it is-.032 and-.011. The raw stiffness delta-Lx slope has r=-.266, but this
disappears after Lx0 normalization and is therefore an initial-size artifact.
In contrast, the frames0--20 transverse strain slope
(delta-Ly/Ly0)/frame correlates strongly with final p-ratio: r=.997 node and
.993 stiffness (80/80). This is consistent with x compression being imposed
while the y response carries the mechanical variation.

A stricter cross-family calibration test shows that the centered latent ratio
must not yet be called fully transferable. Fitting one affine map from
delta-z1/delta-z0 to -delta-Ly/delta-Lx on all node low-T centered samples and
applying it unchanged to stiffness gives R2=.698; fitting on stiffness and
applying to node gives R2=-.141. The asymmetry reflects the narrower stiffness
latent-ratio range (SD.360 versus1.044 for node), so the reverse direction is
an extrapolation. A pooled two-family affine calibration gives source-wise
R2=.768 node/.748 stiffness. The supported claim is a shared, strongly ordered
instantaneous-response signal with family/range-dependent calibration, not a
universal transferable equality.

At user request, notebook02 removes the deformation-sum/difference overlays and
compares both latent coordinates directly with delta-Ly. For frames1--20,
median within-network absolute correlation is .9939/.9965 for delta-z0 versus
delta-Ly and .9992/.9986 for delta-z1 versus delta-Ly (node/stiffness,80/80).
However, the frame20-normalized curves do not coincide: high correlation here
largely reflects shared monotonic progress. The centered-change diagnostic is
therefore retained as the stricter test. For delta-z(t)=z(t+1)-z(t-1), pooled
absolute correlation with centered delta-Ly is .959/.555 for z0 and.956/.903
for z1; median within-network values are.990/.940 and.988/.981. This simpler
view shows that z1 is the more consistently shared transverse-response
coordinate, while z0 calibration is family dependent. The physical-ratio panel
is retained separately. Notebook execution has22cells,11code cells, zero
errors and zero warnings. Final builder/notebook SHA256 are
`6f56fdb4c37f008d0ff5f8415093e293fa64d009f9b45feca5d9075039069a69`
and `48a05c00f1a4623007da94690e5a9c0787714271a56bdf1e99627c1dece3358d`.

Notebook02 now presents both interpretations side by side rather than choosing
one: delta-z0/delta-z1 versus delta-Ly directly, and delta-z0 versus
delta-Ly-delta-Lx / delta-z1 versus delta-Ly+delta-Lx. All four trajectory
panels divide each curve by its own frame20 value and therefore compare only
temporal shape, not magnitude or a universal calibration. The direct delta-Ly
correlations remain .9939/.9965 for z0 and.9992/.9986 for z1, whereas the
x-adjusted combinations reach .9999/.9999 and approximately1.0000/1.0000
(node/stiffness,80/80). The centered-difference scatter remains raw and
unnormalized. Notebook execution has22cells,11code cells, zero errors and zero
warnings. Final builder/notebook SHA256 are
`40f1980a4168f55650dff92a1ea4b28697d2d3310d81a2c7fca45513c98551da`
and `bf0a541a5ed07ffd9d6b944648366ad1472682027b3e7667ab00cdfac8a3bcb9`.

## Cold-rubber global-context pilot — 2026-09-17

Completed a separate small simulator study on the original serialized files in
`/rg/mendels_prj/s.sergey/graphs_cold`. The directory has2300 `.pt` trajectories;
`clean_400.json` declares1706 complete trajectories. Each file is a list of400
PyG frames with252--588 nodes, fixed topology/IDs, dynamic3D positions, five
edge channels and a centered orthorhombic box. The first three edge channels
are minimum-image source-minus-target vectors, followed by length and stiffness.
No explicit plastic-event frame or label exists, so no event target was invented.

Frozen NumPy split seed20260917 selected12train/4validation/8final-test IDs from
`clean_400`; model seeds123/456/786. Frames1and2 are observed and frames3--399
are autonomous. Inputs are reference/current positions and minimum-image velocity
normalized only from training data, atom type, and rebuilt dynamic edge features.
Targets/checkpoint selection use positions/box dynamics only; p-ratio and strain
never enter fitting or selection. Matched processors have four64D MPNN blocks;
the global arm inserts two four-head full-node attention layers between the first
and last two blocks. Full attention is appropriate for the observed maximum588
nodes. A targeted follow-up kept the global architecture and trained through
20-step autonomous windows, selecting mean validation state MSE at horizons
20/50/100. It was the only post-pilot training change.

Smoke jobs4689383/4689384 and production jobs4689386--4689391 all exited0.
Periodic-coordinate evaluation job4689596 exited0. Multistep smoke4689599 and
production jobs4689640/4689641/4689642 exited0. Two pre-submission attempts
created no PBS job: local qsub could not write `/var/tmp`, and the login-node SSH
fallback lacked a UID mapping. Production one-step peak memory was0.96GB and
walltime5:07--15:08; multistep peak memory1.22GB and walltime3:32--4:47.

The initially predeclared raw affine diagnostic was invalid when a predicted node
crossed a periodic boundary; those unaltered results remain in `aggregate.csv`.
Frozen checkpoints were re-evaluated without retraining or reselection by mapping
each predicted and true node to its nearest reference-frame periodic image before
the same independent affine fits. This is the reported physical-coordinate
estimator. At frame399, final-test mean±SD position MSE is
`.021110±.034326` local one-step, `.000597±.000410` global one-step, and
`.000208±.000004` global multistep. Thus global context and multistep training
substantially stabilize coordinates. They do not solve response prediction:
y/x p-ratio R2 is `-1.471±1.805`, `-6.300±9.352`, and `-2.241±3.215`;
z/x is `-2218.516±3736.092`, `-2.716±1.937`, and `-.868±.425`, respectively.
Every component has24/24 valid network-seed predictions. The best isolated final
multistep y/x seed is only `.030`; no reliable p-ratio claim is supported.

Results and ledgers are in `notebooks/results/graphs_cold_global/`, including
`periodic_aggregate.csv`, `multistep_aggregate.csv`, per-network/per-frame CSVs,
checkpoints, recipes and exact trajectory hashes. Executed notebook:
`notebooks/dynamics/cold_graphs/01_global_context_rollout.ipynb`. Frozen SHA256:
loader `1648ff8d...e9894`, model `7e5fd561...ed9f`, one-step runner
`fc7aaf64...5997`, multistep runner `da1c31e2...6e0`, periodic evaluator
`109b4f1a...6ca`; full hashes are in each recipe and job ledger. Notebook has
11cells/5code cells, all executed with zero errors; notebook SHA256
`ccafcc850b7a551f88157b0190444eb1ba3f64b56e8d3d5f7b64da235789f7fd`.

## Cold-rubber fractional/contact and anchored-state validation screens — 2026-09-17

Two validation-only follow-ups were completed after the global-context pilot.
Frozen NumPy split seed `20260918` contains 48 train, 12 validation and 12
untouched final-test trajectories, excludes all 24 earlier pilot trajectories,
and has manifest SHA256
`1a0e8ffb6e8a5aef9339009acca7a394cabada3c70ee5ba0e667268e0c765541`.
Only seed 123 was used for these screens; no seed-robust or final-test claim is
made. Frames 1--2 are observed and frames 3--399 are autonomous. Neither
p-ratio, strain nor event labels enter inputs, objectives or checkpoint
selection. All reported validation p-ratio entries are 12/12 valid.

The v2 screen used fractional coordinates, prescribed constant-velocity x-box
loading, learned yz-box acceleration, and 20-step autonomous fine-tuning. It
compared permanent bonds with the same model plus dynamic minimum-image
nonbonded contacts at cutoff 1.5. Smoke jobs 4690044/4690045 and production
jobs 4690046/4690047 exited 0. Production walltime/peak memory were 14:48/1.49
GB and 35:16/3.36 GB. At frame 399, bond/contact physical minimum-image
position MSE was `.0001366/.0001214`; y/x R2 was `-.155/-.319`, and z/x R2
was `-1.641/-.687`. At frame 100 the respective y/x values were `.317/.199`
and z/x `-1.318/-.989`. Thus fractional coordinates and contacts made rollout
coordinates stable, but did not recover mechanical ranking. A frozen replay
showed high teacher-forced one-step p-ratio ceilings in the preceding models
but immediate autonomous response drift. In v2 specifically, frame-399 global
box response was already inaccurate; fractional-position drift further harmed
z/x. Results and exact checkpoint/trajectory hashes are under
`notebooks/results/graphs_cold_global_v2/`, with diagnostics in its
`diagnostics/` subdirectory. Frozen protocol/runner/model SHA256 are
`e5eedda5fb8f68f25958e7259aad2a0ae6c4d07429dbccf473e7e585a91f141a`,
`efec78ad5f69688579bf81e401d866b3a9c56a3005c7027c8925af4dedd27fce`
and `6207d9204ec7de940cc4384213ed1fbf6f47be1698b0ec6ef7dac833e16172da`.

The v3 screen replaced integrated accelerations with reference-anchored total
fractional/node and yz-box displacement. It compared contact models without
and with recurrent memory. Before results, promotion required frame-399 R2 at
least .3 on each transverse axis, mean R2 at least .5, and position MSE at most
`.001`; checkpoints were still chosen only by state MSE. Smoke jobs
4690059/4690060 and production jobs 4690061/4690062 exited 0. A submit-ledger
path error occurred only after both smoke qsub calls; exact job IDs and hashes
were recovered without duplicate submission and the path was corrected.
Production walltime/peak memory were 22:30/5.80 GB and 32:30/5.42 GB. At frame
399, nonrecurrent/recurrent MSE was `.0001353/.0001401`, y/x R2
`-5.485/-8.488`, and z/x R2 `-8.829/-12.907`; neither passed promotion.

Frozen v3 replay then separated predicted box deformation from node residual
affine modes. Removing all constant/reference-affine fractional residual modes
made position p-ratio equal box-only p-ratio but did not improve it: frame-399
box y/x and z/x R2 were `-5.576/-9.982` nonrecurrent and
`-8.171/-12.528` recurrent. The position-versus-box p gaps were only
`.00345/.00341` and `.00658/.00249`. The failure is therefore the learned
global box/affine response, not recurrent memory or late node-residual leakage.
As a physical ceiling check on the same validation data, using the true box
with purely affine reference positions gives frame-399 MSE `.0001207` and
position-derived p-ratio R2 `.902/.914`; learning global box response is a
well-defined next target. V3 artifacts and diagnostic hashes are under
`notebooks/results/graphs_cold_global_v3/`. Frozen protocol/runner SHA256 are
`fcaf37abff18af39c998431e49047319541eded1ad86ce8ca1eebab22ef973b5`
and `52d0e0b37f2dedcfb82062c3131536cad6865235fa89a61f5668ebbeaa01754a`.

## Cold-rubber direct-response iterations — 2026-09-17

All iterations below retained the same disjoint48/12/12 v2 split and seed123,
used only positions, graph structure and box/loading state for fitting, and
kept the12-network final-test split unopened. P-ratio and strain were absent
from inputs, losses and checkpoint selection. Every reported validation
p-ratio component has12/12 valid networks. These are single-seed screens, not
seed-robust final-test claims.

V4 tested static reference-graph mean/token attention encoders that directly
predicted total yz-box displacement under prescribed x loading. The initial
smokes4690067/4690068 exited1 after unconstrained one-epoch predictions made a
box non-positive. Positivity-constrained smokes4690069/4690070 exposed a
one-graph normalizer problem; corrected four-graph smokes4690073/4690074 and
production4690077/4690078 exited0. Full-horizon confirmation smokes
4690080/4690081 and productions4690083/4690084 also exited0. At frame399 the
full-horizon mean/token variants had position MSE `.00012939/.00012935` and
y/x R2 `-3.546/-3.561`, z/x `-5.469/-5.403`. Training-network replay was also
poor, so the failure was optimization/representation rather than only heldout
generalization. A coordinate-only OLS loading control reached frame399 R2
`.015/-.071` with position MSE `.00012234`, establishing a stronger neutral
baseline. Frozen final V4 protocol/runner SHA256 are
`d80c8f070dc39d7e8eba649deed79c3fce1d6b5120f0d5f06a20e9d8197541c4`
and `e6ee71d753da9b4f2e34a144d8ad6b39fc933eb0644218ae9b3e5b17617db832`.

V5 added a frozen train-fit OLS response and a zero-initialized token-GNN
residual, scaled by train residual variance. Smoke4690086 and production
4690087 exited0; production used1.13GB and1:11. The selected epoch6 checkpoint
had frame399 MSE `.00012232`, yz-box MSE `.00002355`, and p-ratio R2
`.042/-.053`. Residual training MSE stayed near one, so the GNN learned little
beyond OLS. A separate fixed-alpha structure/initial-motion ridge screen also
failed, and a temporal-slope evaluation of the frozen predictions remained
negative; estimator noise did not explain the failure. Frozen V5
protocol/runner/model SHA256 are
`86167d10c9a4ae49d2ddf556fa261bdc4430a8cb0208a17c0f7922711c45265b`,
`cbff012734e76e5c5357a4826e84c3e0bfe65921ee887325b254329e6cff8c1c`
and `6337921c191756548df86a8b826b9d61082798940298851043f175d2973676db`.

V6 changed only optimization: deterministic per-epoch graph shuffling and
balanced eight-trajectory gradient accumulation. Smoke4690091 and production
4690092 exited0; an incorrect submit-ledger hash path failed only after the
smoke qsub succeeded, so its job identity/hashes were recovered without a
duplicate submission and the path was corrected. Production used1.17GB and
2:40. The selected epoch77 checkpoint improved frame399 yz-box MSE by4.8% to
`.00002242`, with position MSE `.00012224` and p-ratio R2 `.089/~.000`.
Training residual loss fell only1.3%; the predeclared response gate still
failed. Frozen V6 protocol/runner SHA256 are
`2eb22391138c13279d2661f6fa157c73927a52e625256c679d79e84119840bfd`
and `2072e10496f9ba961bc07078ad2e72b328316fb56583dc23d6991e9425157ad2`.

At user direction, V7 made frame50/100 acceptable endpoints. It conditioned a
short-horizon token GNN on the reference graph plus the observed frame0-to-1
fractional node motion and full box velocity, then directly predicted frames
3--100. Smoke4690095 and production4690096 exited0; production used1.18GB and
2:12. The selected epoch79 checkpoint substantially improved yz-box error but
failed the predeclared frame100 response gate. At frame50/100, position MSE was
`.000001621/.000006153`; y/x R2 was `-2.205/-.139` and z/x
`-1.362/-.228`. Independent strain-versus-frame fits with intercept gave R2
`-.091/-.149` through frame50 and `-.135/-.205` through frame100, so thermal
noise reduction did not rescue response ranking. In comparison, the earlier
v2 bond/contact dynamics remain the best short-horizon compromise: frame50 MSE
`.000000586/.000000556`, y/x R2 `.394/.353`, z/x `-.731/-.690`; frame100 MSE
`.000003509/.000003147`, y/x `.317/.199`, z/x `-1.318/-.989`. Thus coordinate
rollout is good by frames50--100 and one transverse direction has modest
signal, but no model predicts both p-ratio components reliably. Frozen V7
protocol/runner/model SHA256 are
`26dd4681adaead76cfaebd8d49eab249508a304dc1056c06143f67f79105826d`,
`c5885eb7bffc94cd065c3e9125f9bf59881f5b5581b630f9c8ddbfdd751451da`
and `4c073f8e9b17d0b8361691ad82871370241c4dfb922a02f8d8052a5aa9eb4f7d`.

The executed validation notebook is
`notebooks/dynamics/cold_graphs/02_short_horizon_validation.ipynb`:9 cells,
4 code cells, zero errors. It shows rollout MSE and spatial p-ratio R2 versus
horizon, frame100 scatter, and the time-fitted frame50/100 diagnostic. Notebook
SHA256 is
`fd2e2b99c9b89cc2a46e0bc7c435e9e8cc594968d584d5653bfe8fc75f522d40`.
Exact summaries, per-network/per-frame CSVs, checkpoints, recipes, scheduler
ledgers and diagnostic JSONs are under
`notebooks/results/graphs_cold_global_v4/` through
`notebooks/results/graphs_cold_global_v8/`.

V8 returned to the faithful node-only formulation requested by the user. The
3D local--global--local GNN observes frame0/reference positions and frame1
velocity, predicts only node acceleration, and has no box decoder, box target
or box loss. Zero model output is exactly constant-velocity motion. Dynamic
bond/contact edges use prescribed x and fixed reference y/z solely for
minimum-image geometry; y/x p-ratio is computed afterward from affine fits of
rolled-out node positions. The first smoke4690131 exited1 on a CLI variable
typo before loading data or training. Corrected smoke4690133 and production
4690134 exited0 without changing the scientific recipe. Production used
6.19GB and28:06. Phase1 selected epoch9 with one-step position MSE
`1.52e-9`; 20-step training selected epoch2 and stopped after epoch6. At
frames5/10/20/50/100, position MSE was respectively
`8.78e-9/4.27e-8/2.13e-7/1.65e-6/6.42e-6`, while y/x p-ratio R2 was
`-2.909/-1.535/-1.931/-1.603/-2.015` (12/12 valid each). Thus the faithful
global-context simulator rolls coordinates accurately but does not recover
network-to-network transverse response. Phase2 normalized position loss was
highly variable, so a phase1-only v9 recovery harness was prepared, but it was
deliberately not submitted when work returned to the original 200/1,000-MD
study. V8 frozen protocol/runner/model/global-context SHA256 are
`f0295c6b1d873e63174f142f9efcd774471849c5df9ac578144f5aecca9109e2`,
`fee0bc73860d40fffd263000b8cdac1c4564290cfd3f0307b3363a7dcbd8ea77`,
`1c264395a482db08a574393310536df9b88da802749bc170484fa342a29d90e1`
and `7e5fd5617530473571bbd65ed1ad9603a641cf41362c74b2df6a99dceb72ed9f`.
### Declared modest early-frame weighting on 200-MD-step dynamics — 2026-09-18

User hypothesizes that uniform per-frame coordinate MSE still lets the larger
late-deformation residuals dominate the 500-frame AE objective, weakening the
beginning of autonomous rollouts. A matched single-seed pilot changes only the
post-warmup AE frame weights for the completed `joint_low` recipe: frames0..99
receive four times the raw weight of frames100..499, then all500 weights are
normalized to mean one. The same weighted coordinate objective selects the AE
checkpoint. This deliberately avoids the historical inverse-energy schedule's
roughly100-fold early amplification. The fresh2D message-passing/reference16
AE,20node-low+20stiffness-low train IDs0..19/source, validation20..39,
seed123,500-frame horizon, optimizer/budget and frozen one-step499-transition
delta propagator are otherwise unchanged. P-ratio, strain and temperature are
absent from inputs, losses and checkpoint selection. Heldout-development
IDs40..119 are opened only after both checkpoints freeze; report AE and
autonomous rollout p-ratio R2 separately by source/horizon with valid/total.
This pilot tests the weighting hypothesis but cannot establish seed stability.
Protocol `hpc/experiments/mini_temperature200_early_weight/protocol.json` SHA256
`0c016588de11c37922c216e784292289ca79bd4353e77fb8b28c2c105dce939b`;
runner SHA256
`6ab0bc19e36cbfd0e4eb7d02ec3c4c37ba0575fdededc0a69b43899b0ef325ce`.
An end-to-end smoke gates production and frozen evaluation; exact job IDs and
the immutable code manifest will be recorded after submission.

Smoke4690288, production fit4690289 and frozen collector4690290 all completed
exit0 on `mendels_q`,8CPU,16GB,shared placement. Production used4:54:04 and
4.68GB; collection used0:51:44 and4.13GB. Code-manifest SHA256 is
`b457e8d030a01c83fd0eea149d7f93b6680f06bc03ad77c5fac1abb56afa7928`.
The weighted AE selected epoch3 and stopped after epoch15; its frozen one-step
propagator selected epoch9 and stopped after epoch21. AE and propagator SHA256
are respectively
`77dff93b61c2af8aca5fdc8b371725c98f87a8ba6bfb050476e7ecb2370bfd80`
and
`4245563df64040a5b39e67fb651b39b4ec9daee2ca8bf7b8d49c9935bd9e9d70`.

Matched uniform->early-weighted autonomous rollout p-ratio R2 for node-low at
frames25/50/100/499 is `.7362/.8585/.9492/.9573` ->
`.7336/.8637/.9238/.9500`; there is no consistent improvement. For
stiffness-low it is `.0645/.5994/.7495/.8019` ->
`.7379/.7899/.8252/.8397`, a large early and persistent improvement. All
entries are80/80 valid. At frame499 mixed-T same-frame endpoint rollout is
node `.7103`->`.7091` and stiffness `.3390`->`.3843`,80/80 each. The
predeclared frames150..499 mixed-T fit is node `.6124`->`.6214` and stiffness
`.3739`->`.3843`,80/80. AE reconstruction was also evaluated separately:
node-low frames25/50/100/499 `.6748/.8824/.9737/.9547` ->
`.7887/.9449/.9694/.9560`; stiffness-low `.2150/.8416/.9555/.9351` ->
`.7909/.9297/.9669/.9330`, all80/80. Thus modest early weighting specifically
helps the stiffness family and does not justify replacing uniform weighting
globally. This is one matched seed, not a seed-stability claim.

The executed 200-MD notebook02 now includes the baseline four-source rollout
R2-versus-horizon plot/table and a direct uniform-versus-weighted comparison;
all15cells completed with zero errors. Notebook SHA256 is
`c36698cd3727bedc39a96a67e862ec8095eb7275118908bb28a2b8b9e4c8dd5d`.

### Frozen 200-MD latent–boundary correlation analysis — 2026-09-18

The executed 200-MD notebook03 now mirrors the useful low-temperature physical
correlation analysis from the 1,000-MD study without retraining or opening a new
split. It joins the frozen heldout latent paths to the AE-reconstruction rows of
the frozen evaluator by source, trajectory ID and frame. The physical variables
are the evaluator's normalized boundary strains, epsilon_x=deltaLx/Lx(0) and
epsilon_y=deltaLy/Ly(0); p-ratio, strain and temperature remain absent from
training, loss and checkpoint selection. Both all-four seed123 encoders are
shown: one and20 training trajectories/source, heldout-development IDs40..119,
80/80 valid networks/source. Every new trajectory plot is capped at frame200.
The correlation summaries retain frames0..20,0..100 and0..200, covering
0..4,000,0..20,000 and0..40,000MDsteps respectively; frame100 matches the
physical window of frames0..20 in the1,000-MD study.

For the20/source encoder at frames0..100, median within-network absolute
Pearson correlations for node/stiffness are: delta-z0 versus epsilon-y
`.995/.995`, delta-z1 versus epsilon-y `.997/.996`, delta-z0 versus
epsilon-y-minus-epsilon-x `1.000/1.000`, delta-z1 versus
epsilon-y-plus-epsilon-x `1.000/1.000`, and the cumulative deformation-direction
ratio delta-z1/delta-z0 versus minus-epsilon-y/epsilon-x `.992/.993`. Centered
per-step changes q(t+1)-q(t-1), frames1..99, give pooled absolute correlation
`.957/.974` for delta-z1/delta-z0 versus minus-delta-epsilon-y/delta-epsilon-x;
median within-network values are `.892/.898`. Extending through frame200 gives
cumulative direction-ratio medians `.956/.937`; centered frames1..199 give
pooled `.949/.963` and within-network medians `.577/.542`. The pooled ratio
therefore remains strong while longer-window within-trajectory correlations
fall as later local fluctuations accumulate. The component-wise pooled
correlations are coordinate-dependent and weaker, so the ratio is the clearer
cross-family quantity. These are correlations with ground-truth boundary
response, not extra supervision and not rollout metrics.

Frozen input SHA256 values are one/source latent
`2320a3945780799dc60da3d402494903fedeed1cf75599e07c89a25d7dc91261`,
one/source evaluator
`b27d6c85f69a0c201a6fbfb0bf98a00174e4dba08f69441420516be5a207789d`,
20/source latent
`e8f60216fba51ef6767b7345ad5dc7f31b9f6eec8cf8006105d6b1765cf2fd55`,
and20/source evaluator
`0cc648c8a649afebbd21cb1f9d32917439a5ec2dbb74bc70bd6ff353ab7ff6b3`.
Notebook03 executed all9 code cells with zero errors; the final Markdown-only
result update gives notebook SHA256
`d6a412f049981be4e184e4e37bbc2c2faaf78837a4da2998474fe8cfc60c5df2`.

### Declared low-T-only one-network AE at 200-MD cadence — 2026-09-22

The existing one/source200-MD encoder includes node/stiffness mixed-T sources,
so it cannot isolate the paper narrative that one low-T network per family can
organize unseen low-T initial states by final response. A fresh matched
ablation trains exactly node_low ID0 and stiffness_low ID0, with no mixed-T
frames, validates on IDs20..39/source, and opens heldout-development
IDs40..119/source only after each checkpoint freezes. It uses all500 stored
frames0..499 at200MDsteps/frame, the established fresh2D
message-passing/reference-context16 AE, one warmup epoch plus at most60 uniform
all-frame epochs/patience12, and seeds123/456/786. Coordinate reconstruction
validation selects checkpoints. No propagator is trained because the question
concerns initial latent organization only. Temperature, source labels,
p-ratio and strain are absent from inputs, loss and selection.

Post-fit reporting is source-wise initial z0/z1 Pearson and Spearman
correlation with physical frame499 endpoint p-ratio, signed and absolute, with
80/80 valid/total and three-seed mean/SD. Full latent paths for IDs40..59 are
also exported for notebook01. Protocol SHA256
`3eb98128c721ce81ea49f865c1485fe6428c1bc40d0c0c4efbc61b359ed02311`;
runner/PBS SHA256
`9676e51e202b6e1c6ee8eaa460d735938bce33a66e658df85c60e5033d313a49`/
`fad31c3015d959f5b18111decd6c9397b3a43dcf81e1db31c8610994398a9555`.
The new runner imports the previously frozen200-MD code_v6 manifest SHA256
`8ac7a606bb1e88d2332ff3114fe6c0e3eb16552da51453a23d9438c1254dc718`;
unchanged data-manifest SHA256 is
`347c165087b2698131845318ddc37250a9f6689e5f707c2d7b34f2d8fc073f87`.

End-to-end smoke4696553 was submitted to `mendels_q`,8CPU,16GB,
`place=free:shared`,12h, without host pins. It gates production seeds123/456/786
jobs4696557/4696555/4696556 with identical resources. Smoke completed exit0 in
8m36s using4.0GB; checkpoint SHA256
`c8d3a45872bd05c947ddac01e0e125c634a10c15c824c1fcb2334b652d36fab1`.
All three production jobs completed exit0 on `mendels_q` with the declared
8CPU,16GB and `place=free:shared` resources. Jobs4696557/4696555/4696556
(seeds123/456/786) used respectively55m32s/41m59s/48m14s and
4,237,584/4,384,376/4,138,780KiB. Checkpoint SHA256 values are respectively
`ceab58b8f6eab5f44f39142759b1f678d6ab6f5df3a7d3465a3893ac018cf81a`,
`9798763fcc2881733a087176f46aece959db890e5ff702f17bebb5d00c6e2afd`,
and `9016893b45871b85afc15c03e459981c97a8ecf37dfbdf409d8eb625eef354b8`.

For node-low, the strongest absolute raw-coordinate Pearson correlations by
seed are `.891/.961/.165`, giving mean `.673` and sample SD `.441`; strongest
absolute Spearman values are `.884/.945/.121`, mean `.650`, SD `.459`. For
stiffness-low, Pearson values are `.860/.913/.911`, mean `.895`, SD `.030`, and
Spearman values are `.782/.824/.829`, mean `.812`, SD `.026`. Every entry is
80/80 valid. Thus the one-network initial-latent ordering is strong and stable
for stiffness-low, but not seed-stable for node-low: two seeds organize node
response strongly while seed786 does not. Because independently trained raw
latent axes may rotate, the predeclared statistic takes the stronger absolute
z0/z1 correlation within each seed; this is an association diagnostic, not
response supervision or an autonomous-rollout claim.

The strict low-T notebook01 uses seed456 for the displayed trajectories and
shows all three frozen seeds in its summary. All7 code cells executed with zero
errors before the final plot-parity rewrite below.

### 200-MD notebook02/03 plot-parity rebuild — 2026-09-22

At user request, the 200-MD notebooks now retain their cadence-specific plots
and also reproduce the corresponding plot families and ordering from the
1,000-MD notebooks using frozen200-MD artifacts. Notebook02 adds initial latent
state, three-frame-smoothed mixed-T paths, matched one-versus20 low-T paths,
shared cross-family response, early latent/physical response and normalized
shape, response-free latent dimensionality, all-four rollout/final scatter, and
joint-mixed-only rollout. Raw deltaL was not exported at200-MD cadence, so the
physical panels explicitly use the frozen normalized boundary strains
epsilon_x=deltaLx/Lx(0) and epsilon_y=deltaLy/Ly(0). The 200-MD mixed-only run
lacks the historical fitted-prefix artifact, so its panel uses the available
direct framewise physical p-ratio R2 and is labelled accordingly; no value was
invented.

Notebook03 adds the initial z0-z1 endpoint-p plane, static frame0 descriptor
heatmaps, global endpoint versus within-frames0..5 absolute correlations, the
literal two-panel low-T edge-importance comparison, and matched-ID40 early
response. Static descriptors were derived once from all120 frozen frame0
stiffness-low graphs and are thereafter required as a concrete read-only CSV;
descriptor SHA256 is
`0ce7bcec5c2b73d31f6f77cb179fec3222426ecd88fb522fd353656e2e054ce6`.
No model fitting, checkpoint selection, split, or response definition changed.
At the user's clarification, the extra 200-MD-only sections were removed: the
200-MD notebooks now follow the same section and plot sequence as notebooks
01--03 at1,000-MD cadence. Notebook01 remains the explicitly requested
low-T-only exception and retains its three-seed summary; seed456 was selected
post hoc for display because it has strong ordering in both families, while
all three seeds remain visible. A plain raw z0(frame)/z1(frame) panel for five
deterministically sampled heldout networks from each low-T family, restricted
to frames0..99, was also added to both notebook01 versions. The
seed456 training-marker collector and derived CSV SHA256 values are
`eb874de4ea415fec829124f273d60cb0d4d9e73af1d996930e37ae9d1db11166`
and `064ce29f1c718d879cb7bf31db9660bf400e3c5aabe8a8e2305b93ac3f6222fc`.

The notebook-parity rewrite script SHA256 is
`d7644a3b765395bc9d786a81bbcc9f3990071326a27c1db390469985778b9042`.
The executed 1,000-MD notebook01 and 200-MD notebooks01/02/03 have respectively
9/9/10/7 executed code cells and zero error outputs. SHA256 values are
`81c74fd0ab2322ed0be1a5de5a5bb147838f78b1efc6893fa80de639a975fb52`,
`f10ab60665c88de250974997039e7ce8ee5c569d7011de6950e1fac7d8b019c5`,
`25ae749062a37b73c640311cd6a3a2d7fd2ed60e13f1bd070e8669e0e0ceecd4`,
and `28497dafb9d9394e4587bd61e354f8b6805003d0cf22d8b90e925fd8503acc6a`.

### Declared one-step-displacement AE study at 200-MD cadence — 2026-09-22

This matched low-temperature study asks how the 2D latent representation changes
when the decoder predicts the normalized stored-frame increment
`x[t+1]-x[t]` instead of reconstructing displacement `x[t]-x[0]`. The encoder
still receives the current normalized displacement and the same graph/reference
features. It compares 1 and 20 training networks per source for node-low and
stiffness-low, with validation IDs 20..39 and heldout-development IDs 40..119.
Seeds 123/456/786 are predeclared. The architecture, optimizer, uniform
transition weighting, 60-epoch maximum, patience 12 and source-wise validation
rule are fixed. P-ratio, strain, temperature and source labels are absent from
inputs, losses and checkpoint selection.

Frozen evaluation reports one-step position-reconstruction endpoint p-ratio R2
and normalized increment MSE at target frames 1/5/20/100/499, source-wise
with valid/total. Display seed 456 additionally exports all 500 latent frames
for fixed heldout IDs 40..59. Protocol/runner/PBS SHA256 values are
`c8a340dfdc544b89100455040d66d4d55e66dfdbead63d26c8fea361e84da1d1`,
`82d938f4e671a087becca6a14082210fbcf001506b319d908e2f84be10ebcaa6`,
and `4066a9d1676db5441c04fdcafa6f77039d65f6ad9ce2712e3fe75b66eee109bd`.
The frozen base/data manifests retain SHA256
`8ac7a606bb1e88d2332ff3114fe6c0e3eb16552da51453a23d9438c1254dc718`
and `347c165087b2698131845318ddc37250a9f6689e5f707c2d7b34f2d8fc073f87`.
End-to-end smoke 4696712 completed exit 0 in 2m19s using 3,570,848 KiB;
checkpoint SHA256 is
`6eace46d5d5f82f7f066392f4869ac185c9a46e81a131e55455929905d370f6d`.
Production count 1 seeds 123/456/786 are jobs 4696722/4696721/4696720 and
count 20 seeds 123/456/786 are jobs 4696723/4696718/4696719. All use
`mendels_q`, 8 CPU, 16 GB, `place=free:shared`, no host pins, and are gated on
the successful smoke. All six completed; checkpoint SHA256 in the same order:
`ffb38037c17d49e65ad462c60b354578b4e83e26a3a1c8d9ee708fa040b67f91`,
`51044611e2910f8aaa0c57034a252679dfb96736fe6e9b11a996071909834d1e`,
`0c297f56c37ac0f576d7010dd62759f580c7650b1689a4de5734f844f1ddff08`,
`9bd8a78a401e39c57187f69ca9370a198fecb91cd185ff4af0e5637849628bc6`,
`d62bc26a730d1b046b47446e2a28908e37dcc66f1dc4de2fdda3426d2137b4ec`,
`36e42b45822e0d0e28e2e78eebb9a0b79ed0cb2430793bb83ccd41fa37ea68e7`.

Frozen heldout-development results below are mean ± SD over three seeds; each
source/seed/horizon has 80/80 valid networks (240/240 pooled). Values are
teacher-forced one-step endpoint p-ratio R2 and normalized increment MSE,
**not** post-fit p-ratio R2 or autonomous rollout R2. The true current position
is supplied at every prediction, so late-frame endpoint R2 near one must not
be interpreted as long-horizon forecasting.

| Train/source | Source | Target frame | Endpoint p-ratio R2 | Increment MSE |
|---:|---|---:|---:|---:|
| 1 | node-low | 1 | −244.307 ± 8.694 | 1.741 ± 0.068 |
| 1 | node-low | 5 | −2.869 ± 0.472 | 1.194 ± 0.049 |
| 1 | node-low | 20 | 0.993 ± 0.001 | 0.881 ± 0.017 |
| 1 | node-low | 100 | 1.000 ± 0.000 | 1.244 ± 0.027 |
| 1 | node-low | 499 | 1.000 ± 0.000 | 1.380 ± 0.026 |
| 1 | stiffness-low | 1 | −69.225 ± 8.685 | 0.836 ± 0.139 |
| 1 | stiffness-low | 5 | −0.022 ± 0.288 | 0.544 ± 0.111 |
| 1 | stiffness-low | 20 | 0.993 ± 0.002 | 0.471 ± 0.064 |
| 1 | stiffness-low | 100 | 1.000 ± 0.000 | 0.629 ± 0.050 |
| 1 | stiffness-low | 499 | 1.000 ± 0.000 | 0.892 ± 0.030 |
| 20 | node-low | 1 | −94.467 ± 36.530 | 0.408 ± 0.146 |
| 20 | node-low | 5 | 0.070 ± 0.570 | 0.191 ± 0.070 |
| 20 | node-low | 20 | 0.999 ± 0.000 | 0.174 ± 0.033 |
| 20 | node-low | 100 | 1.000 ± 0.000 | 0.217 ± 0.010 |
| 20 | node-low | 499 | 1.000 ± 0.000 | 0.276 ± 0.022 |
| 20 | stiffness-low | 1 | −12.164 ± 3.635 | 0.099 ± 0.023 |
| 20 | stiffness-low | 5 | 0.910 ± 0.019 | 0.046 ± 0.009 |
| 20 | stiffness-low | 20 | 0.999 ± 0.000 | 0.099 ± 0.011 |
| 20 | stiffness-low | 100 | 1.000 ± 0.000 | 0.152 ± 0.018 |
| 20 | stiffness-low | 499 | 1.000 ± 0.000 | 0.277 ± 0.004 |

The [one-step AE notebook](../dynamics/200_md_step/04_one_step_displacement_ae.ipynb)
uses all three seeds for initial-latent correlations and display seed 456 for
matched raw latent paths (fixed IDs 40, 42, ..., 58, including a shared-axis
one-versus-twenty view) and slope associations. Exact unrounded metrics and
valid/total counts are in each
`notebooks/results/mini_temperature200_one_step_ae/count{1,20}_seed{123,456,786}/summary.csv`;
the matching `completed.json` files hold checkpoint hashes and resource usage.
No final-test IDs were used.

### 200-MD latent interpretation — notebook 03

200-MD raw panels now add a bottom row removing the endpoint-defined component
proportional to actual box compression: r_y=ΔLy−ΔLy(20)ΔLx/ΔLx(20), with the
same detrending for z0/z1 and no amplitude rescaling. Across the same10/10 low-T
auxetic examples0–20, maximum X departure from its linear-time chord is
6.89e-13 of total compression; compression/time Y residual difference ≤4.26e-13
of Y-bend norm. Numerical-equivalent for these saved box histories, not a claim
about instantaneous MD accelerations or boundary-node fluctuations. Table saved
to narrative03_200md/box_compression_linearity.csv;1000 notebook unchanged.

200-MD display correction: actual box cumulative ΔLy(t)=Ly(t)−Ly(0) and
ΔLx(t)=Lx(t)−Lx(0) now replace relative lengths INSIDE both large raw panels.
Removed the separate absolute-Ly figure; saved physical data unchanged.1000-MD
keeps its existing relative-length panels. No normalization of cumulative lengths.

200-MD-only display follow-up: measured Ly versus frame0–20 for the same five
auxetic networks/family. Ly comes directly from original trajectory box.y2−y1
(absolute simulation length units), not normalized strain or boundary-node span.
Exporter verifies each source trajectory SHA and source_index/time;2000/2000
saved rows cover0–199,10networks. Artifacts narrative03_200md/auxetic_box_lengths*
and tools/analysis/export_auxetic_box_lengths_200md.py.1000 notebook unchanged.

Raw-signal view added identically to both notebook03s: five fixed auxetic IDs
per low-T family, frames0–20, dotted1/source versus solid20/source on raw
unrotated/unscaled latent axes. Panels: z0,z1,Δz0,Δz1,z1/z0,Δz1/Δz0,
single-step changes; adjacent physical Ly/Ly0,Lx/Lx0,saved boundary p and
epsilon_y−epsilon_x. Ratios gap near zero/sign changes; omissions tabulated.
Missing200 one-model seed456 paths for these ten IDs re-encoded with frozen
checkpoint9798763fcc2881733a087176f46aece959db890e5ff702f17bebb5d00c6e2afd;
210/210 graph-frames, frame0 agreement max7.15e-7 versus prior initial export.
No training, no substitute graphs; provenance/output hash in narrative03_200md/
one_auxetic_latents_provenance.json. Exporter tools/analysis/
export_one_auxetic_latents_200md.py; no new p-ratio performance claim.

Notebook03 cadence parity: 200-MD and1000-MD now have identical source cells
except explicit dataset configuration, backed by src/lss/dynamics/
representation_narrative.py. Both analyze LOW-T ONLY: initial scatter1/20,
matched bidirectional slope transfer1/20, five auxetic IDs/source, raw strain
shape/bend overlays and separately calibrated framewise response/bend plots.
No training; historical1000 models include mixed-T exposure (seed123 both),
200 models are low-only seed456/123; prominently distinguished. Same0–199 and
early1–20 frames are different physical-time windows across cadences.
1000 raw deformation normalized using saved initial_box_widths.csv; never
silently interpreted as strain. **Estimator correction:** saved endpoint
true_p_ratio uses graph_utils smaller-magnitude reciprocal of raw boundary
changes, not exactly -epsilon_y/epsilon_x. Previous transient-log descriptions
calling this a strain ratio were wrong; numerical results used the saved metric
and remain unchanged. Current notebooks explicitly state the historical metric.
Matched transfer1000 R² one→twenty: node→stiff−6.0359→.9546;
stiff→node−.0899→.9689,10/10 each, fitIDs40–49/test50–59.
Transient fitIDs40–79/eval80–119,40/40/source.1000 node rate-pair median
temporal/bend errors.1608/.1195 vs time-only.5617/.5114;
stiffness ratio.2074/.1830 vs time-only.5094/.4392.200 metrics reproduced.
All candidates retained (including rate-pair stiffness, bend.2704 at200 and
.1774 at1000); displayed family candidates are fixed, not cadence-test-selected.
Both cadences independently select the same five IDs under the fixed rule:
node80/97/103/111/116;stiff86/90/98/100/119. Artifacts, calibrations and input/
helper hashes: notebooks/results/narrative03_{200,1000}md/. No final-test claim.

Five-example focus: transient plots now consistently use auxetic evaluation IDs
node80/97/103/111/116 and stiffness86/90/98/100/119, evenly spaced in sorted
eligible IDs, never selected for curve agreement. Notebook lists their frame199
GT p-ratios. Calibration, aggregate metrics and transfer cohorts are unchanged.

2026-09-24 node transient follow-up and revised narrative: normal-loss reference
joint_low seed123 only, no retraining. `tools/analysis/search_200md_node_transient.py`
records eight simple readouts including time-only, with fit IDs40–79 and evaluation
IDs80–119, frames1–20, GT endpoint p; all40/40 valid. Best fit-set median bend
error candidate: p=.153836+6.242110 Δz0/t+18.245752 Δz1/t. One fixed calibrated
readout, not raw latent identity/AE prediction; t is an additional known input.
Evaluation median temporal/bend errors .1552/.3575; auxetic13/13 .1700/.3001.
Time-template .4971/.6392 (auxetic .5391/.5514); candidate wins bend on35/40.
Rotated ratio (721-angle fit-only search) improves whole temporal error to.1176
but bend remains.4442 (auxetic.5839); all candidates retained, no test selection.
Axial strain/t within-network relative variation median.00408 supports the
time-normalization interpretation, not exact equivalence. Saved models, curves,
per-network errors, angle scan, and hashes in mini_temperature200_shape_search/
node_pratio_search/. Notebook03 shows fixed auxetic IDs by ID order, both full
p curves and unrescaled bend residuals, separately for node and stiffness.
Matched cross-family slope readout section: one-network seed456 vs20 seed123,
slopes OLS over0–199, affine two-slope readout fitIDs40–49/source and evaluate
50–59/other source,10/10 each. Node→stiff R²−19.667938 vs.698742;
stiff→node−.746311 vs.932756. One-model collinearity makes readout unstable;
different seeds/counts are descriptive, not a causal or final-test comparison.

2026-09-24 framewise p transient check: frozen original joint_low reference AE,
seed123, normal loss. `tools/analysis/check_200md_pratio_transient.py` and
`mini_temperature200_shape_search/pratio_transient/` retain curves, calibration,
all candidates and input/code hashes. GT endpoint p=-epsilon_y/epsilon_x,
frames1–20 (exclude undefined frame0); IDs40–79 fit one affine readout per
family/candidate, IDs80–119 evaluate, no per-network calibration or model training.
Candidates Δz0, Δz1, Δz1/Δz0; ratio rejects sign-crossing or <1%-max denominators:
40/40 evaluation networks valid in each family. Median bend error relative to
GT bend (subtract each curve's own straight endpoint line) node1.051/2.765/1.616,
stiffness.916/1.534/.358. Median centered temporal error for ratio node.380,
stiffness.164; no exact match. Time-only fit-mean curve bend error.639/.389.
After separate endpoint shape normalization (diagnostic, not calibrated prediction),
ratio shape RMSE node.149/stiffness.034, versus time-template.030/.032.
Previously defined auxetic subset13node/6stiffness: ratio bend error5.270/.617;
time-template.551/.336. Therefore stiffness ratio is promising but not identical;
no convincing node transient p curve or uniquely encoded bend established.
No notebook changes; exploratory development cohort, not a fresh final test.

2026-09-24: notebook03 refocused on ordinary-loss reference AEs only.
Initial z0/z1 scatters compare notebook01 one-network seed456 against original
joint_low twenty-network seed123, with the same GT endpoint p at199 and80/80
heldout networks per source. Not the decorrelation pilot or its fine-tuned control.
Within-trajectory redundancy uses matched IDs40–59 over0–199 (20/source).
Different seeds/independent axes: descriptive, not a controlled count-only effect.
Physical shape plots now show both raw coordinates versus strain difference/sum
for both families, with endpoint-normalized curves and straight-line residuals;
no displayed fitted rotation. Existing auxetic cohort and full candidate scores
are retained. No model training or new checkpoint selection.

Declared decorrelation pilot: separate `mini_temperature200_decorrelation`
study, two matched reference-AE fine-tunes from frozen joint_low checkpoint
9c40cc31e08738276f82dbf58f3d9371d235dbb50b61fef8e391bf817b7aec97,
seed123. Same architecture/normalizers, node/stiffness lowT IDs0–19 train,
20–39 validation,40–119 evaluation. Frames0–199;12epochs max,patience5.
Each epoch40trajectories×8uniform sampled nonzero frames; same schedule both
arms;20fixed evenly spaced validation frames, checkpoint by position MSE only.
Control objective unchanged; decorrelated arm adds0.01×within-trajectory
Pearson(delta-z0,delta-z1)^2 plus0.01×relative variancefloor penalty.
Delta-z=z(t)−z(0), reference re-encoded with gradients; std floor0.25 of fixed
training baseline per-source/channel. No physical-observable training targets.
Check heldout correlation, variance collapse and physical-position-derived AE
p-ratio endpoint/strain-OLS R² at20/50/100/199 separately; no propagator.
Baseline heldout median |r| within first200frames:node0.963936/stiffness0.998948.
This tests reduced redundancy, not guaranteed physical disentanglement.
Initial fits4699362/4699364 failed before training: nested AE config was not
expanded (`ae_max_train_frames_per_sim` missing). Evaluations4699363/4699365
and latent-export jobs4699368/4699369 consequently failed without checkpoints.
Corrected immutable code_v2 submitted: control fit4699372→eval4699373;
decorrelated fit4699374→eval4699375. Fits failed before data loading because
failed v1 output directories already existed. Fresh-path code_v3 completed:
control4699380→eval4699381; decorrelated4699382→eval4699383. Seed123,
12 updates epochs plus epoch0; both selected epoch10 by validation position MSE.
All metrics80/80 heldout networks per family. Control→decorrelated median
within-trajectory |r(z0,z1)|: frames0–19 node.921→.785/stiffness.989→.979;
frames0–199 node.969→.966/stiffness.99847→.99824. Both channels retain
nonzero median temporal variance; no clear full-trajectory separation.
AE strain-on-strain OLS p-ratio R² (GT/pred fitted separately, frames0–h):
h20 node.391→.581/stiffness−.378→.234; h50 .557→.225/.766→.870;
h100 .777→.562/.947→.963; h199 .952→.925/.966→.957.
AE endpoint p-ratio R² h199 node.971→.968/stiffness.973→.959.
Single-seed pilot: partial early node decorrelation, not distinct physical axes;
no autonomous rollout tested. Artifacts: mini_temperature200_decorrelation/
{control_v3,decorrelated_v3}/test; hashes and exact recipes in run artifacts.
Old checkpoints/notebook03 remain unchanged.

Auxetic shape-focused revision: notebook03 now uses reference AE only and
two two-panel figures: stiffness Δz0 vsεy−εx / Δz1 vsεy+εx, then node fitted
mixture and its straight-line-subtracted bend. New helper `auxetic_shapes.py`.
Strongly auxetic means below fit-ID40–79 frame199 p25 threshold per family:
node−0.389783,stiffness−0.232987.10fit/source;13node/6stiffness evaluation IDs80–119.
Fit-only721×721 direction scan on frames0–20; normalized physical bend RMS>.02,
stable endpoint for all fit curves. Node q=0.080522Δz0+0.996753Δz1 matches
0.306530εx+0.951861εy with evaluation shape RMS0.013231, error/bend0.071807,
13/13valid. BUT fit-mean physical-time-template RMS0.008755 is better: this
supports shared transient shape, not unique network-specific decoding.
Stiffness rawz0 difference RMS0.007270/benderror0.163228;rawz1 sum0.039221/
0.926345,6/6valid. Additional network-variation-normalized objective retained
in metrics: no stronger near-identity (nodeRMS0.1681). No smoothing/timewarp;
example IDs fixed first/middle/last evaluation ID. Both axes endpoint-normalized;
plots subtract t/20 from both curves to expose curvature without extra scaling.
Artifacts `mini_temperature200_shape_search/auxetic/` include cohort, directions,
all candidates, helper hash. No AE retraining; response-based subset is an
explicit user-requested exploratory analysis, not model selection/final test.

Shape-specific follow-up (reference joint-low seed123 only):
`mini_temperature200_shape_search/`, `tools/analysis/search_200md_shapes.py`.
IDs40–79 fit/80–119 evaluation per family, windows0–5/20/199; raw Δz against
y, y−x, y+x strains, relative aspect ratio/area, then361×361 angle search
using fit-only relative-bend error and minimum physical bend RMS0.03.
Stiffness raw Δz0 vsεy−εx, separately endpoint-normalized at20, gives RMS
shape mismatch0.006401, median maximum0.007595,p90 maximum0.014446,40/40valid.
Mismatch is22.7% of the nonlinear departure from the straight endpoint line;
not exact. Whole0–199 mismatch0.097786. Aspect-ratio change nearly tied0.006454,
so interpretation is not unique. Node fit-selected rotated mixture at0–20
has0.062209 shape RMS (40/40); no near-identity across that family. Full
unsuccessful candidates retained, no model training or claimed final-test result.

Focused revision: notebook03 now shows two panels only, retaining the user's
`AE_MODE='one_step'` selection. Orthogonal rotations and shared scalar readouts
are fitted on the existing fit-network split, frames1–20; no shear/axis scaling
in the rotation. Compare accumulated x/y, difference/sum, consecutive latent
and strain changes, and raw latent versus next-frame strain increments. Display
selection uses fit-group score only; all evaluations retained in notebook variables.
Reference chooses accumulated x/y: held-out early x/y R² node0.691/0.951,
stiffness0.903/0.698 (800/800 rows/source). One-step chooses consecutive changes:
x/y R² node-0.505/0.898,stiffness-0.0001/0.751 (200/200/source). This is not
an autonomous or decoder prediction, and does not identify one-step's other
axis as x; x increments have very low variance. Least-motion response-free
rotation gives early motion/initial-spread ratios node/stiffness0.782/0.579
reference and0.210/0.076 one-step, not proof of a structural identity axis.
Early-fitted mappings also evaluated through199 (next-step target through198).
Different seeds/cohorts prevent controlled architecture ranking. Implementation
`src/lss/dynamics/latent_axes.py`; tests verify orthogonality and that evaluation
targets cannot alter rotations or displayed-hypothesis selection.

Notebook03 now has explicit `AE_MODE='reference'|'one_step'`; both paths were
executed successfully. One-step uses saved count20_seed456 latents (only IDs40–59
have paths), readout fit40–49/evaluate50–59,10/10 networks/family. Both-latent
current y-strain R² node/stiffness:0.533/0.378 early (200/200 rows),0.681/0.802
full (1990/1990). This is NOT a matched comparison with reference mode (seed123,
different IDs/counts). One-step encoder still receives x(t)-x(0); decoder target
is x(t+1)-x(t). Notebook readouts target current strain, not next-frame prediction.

Frozen `mini_temperature200_frames500/joint_low` AE, seed123, 20 low-T
trajectories/family; no retraining or new PBS job. Notebook03 now focuses on
initial state, latent change, affine y-strain readouts, early curves, step-change
errors and compression-adjusted residuals. Fit readouts on IDs40–79/family;
evaluate IDs80–119/family (previously inspected development-test data, not a
new final test). One affine readout shared across families; separate fits for
frames1–20 and1–199. Both-latent y-strain R² node/stiffness:0.949/0.712 early,
0.949/0.926 full; x-only:-0.008/-0.068 early,-0.020/0.016 full.
All40/40 networks/family,800/800 early and7960/7960 full frame rows valid.
Physical target is fixed-boundary strain ΔLy/Ly(0), not raw length. These are
post-hoc ground-truth-encoded readouts, not autonomous or AE-decoder p-ratio
scores; no seed SD. Existing checkpoints and 1000-MD notebooks unchanged.

### Declared noisy-LJ latent-influence edge pilot — 2026-09-22

Follow-up sparse-edge test (2026-09-23): keep the successful frozen seed123
AE/latent simulator, centered perturbations±0.001 and horizons5/10/20.
Rank the original top-four symmetric-union candidates by the unchanged score;
keep only ceil(10% of candidates) per graph, with canonical-pair tie breaking.
No per-node minimum, existing edges excluded. Train seed123 sparse-latent and
equal-count random GNNs with the original60/20 split/normalization/recipe;
reuse old seed123 base/dense-latent results. Post-fit strain-time-OLS p-ratio
R² at50/100 is primary; other horizons and MSE are diagnostics. Selection uses
no future response or p-ratio. This tests sparsity, not causal edge importance.
New code/artifacts: `hpc/experiments/lj_sparse_influence/` and
`notebooks/results/lj_sparse_influence/`. No notebook or old-result edits.
Frozen `code_v1` jobs: sparse-latent4698612 and random4698610, both completed
training and post-fit evaluation (completion artifacts verified). Live-path4698607 was cancelled;
first frozen attempt4698609 failed on its leftover output directory. Partial
artifacts/logs preserved under `runs/aborted_before_snapshot/`; replacement
uses the unchanged snapshot. Validation edge budget averages60.05 versus596.15.
Outcome: sparsifying to the strongest10% did not preserve the benefit. Noisy-LJ
autonomous post-fit p-ratio R² at frames50/100: sparse-latent -0.746/-2.154,
equal-count random 0.002/-1.024; frozen seed123 base 0.660/0.454 and original
dense-latent 0.700/0.521. All20/20 valid at each horizon, one seed (SD unavailable),
60 train/20 validation, no final test. Sparse-latent coordinate MSE50/100:
3.450e-5/2.407e-4; random4.020e-5/2.810e-4. This rejects this particular
global score cutoff, not sparse augmentation generally; high shared-response
scores alone do not establish critical edges.

This response-blind pilot tests whether a frozen latent simulator can discover
useful nonlocal edges for a physical-node dynamics GNN. The accepted simulator
has one global 2D latent rather than one latent per node, so the study does not
claim a literal node-latent Jacobian. Instead, it perturbs each normalized
global latent coordinate by plus/minus0.001, propagates through the frozen
history-attention/mean seed123 simulator, decodes physical-node positions at
horizons5/10/20, and joins nodes with strong common participation in those
responses. The symmetric union of each node's top-four nonphysical partners is
frozen before downstream GNN fitting.

Three seed123 arms use exactly the same normalized acceleration GNN and noisy-LJ
60-train/20-validation split: the mandatory graph-distance-two/three base graph,
that graph plus size-matched deterministic random nonedges, and that graph plus
latent-influence nonedges. Each GNN has four residual message-passing blocks,
training-only input/target scaling, and LayerNorm in both encoders and every
node/edge block. It observes frames0..3 and rolls autonomously through frame100.
Validation acceleration MSE selects checkpoints; p-ratio, strain, and response
labels do not enter training or selection. Frozen reporting is post-fit physical
endpoint p-ratio R2 at frames50/100 with valid/total, plus physical-coordinate
MSE. No final-test data are used. The frozen AE/cache and latent-propagator
SHA256 values are respectively
`756486f394798a6d51cfef3427a5a2a8845bcc9446c70f4f1c37e805af2619b9`,
`7b0becdc13fcac093034518ff74cf61168e64ff4b4dfc481b27642c528253fa9`,
and `924708b8758c22afea5de8b2124d990ca51658a7419aea52f93a3d9977da61b8`.
The normalized GNN passed three focused tests, including node-permutation
equivariance and LayerNorm coverage. A local two-validation-network end-to-end
functional check completed; its response numbers are not scientific results.
Frozen protocol/runner/PBS/GNN-source/manifest SHA256 values are
`8d122bb76949c285c1412ab192d48a2bb08a774f732e2fb51a7cf7e9205693b9`,
`4f06e069deda3e5d4f28c32544be54173940458d966beb177733652b2350bf6f`,
`f8d8adf747ee6710926060ee6c3605c197b7cc4f6e9a811cdcd874e5a2be9186`,
`a99332ca3507e4f317c4dd8abd53183c1ecfbe9b6a606845cd5ad0ab915cb492`,
and `f1bb046d3704c1519fd86a4a21fd3763485ade5396a8b00129fad02a941770bd`.
All three end-to-end smoke jobs completed exit0: base4696918,
random4696920, and latent4696921. The two-network smoke response values are
only plumbing checks. Production base/random/latent jobs are respectively
4696922/4696924/4696923 on `mendels_q`,8CPU,16GB,
`place=free:shared`, with no host pin. All three completed exit0 in
1m58s/2m46s/2m37s using2.63/3.08/3.03GB. Their checkpoint SHA256 values are
`b2d4097f464dfc3ca2504e85efe25947fb967aa8be573e3bc0e5e889ca2c3327`,
`ba29b8afaec21a237a1d04d7039ea8e9f169eb44813ed0bb759d1cea432a6e24`,
and `e4985c9856e2192f86b68c903bc95c42c7e87628bb193d65e32ed9bd2df6997d`.

For seed123, the primary post-fit p-ratio R2 at frames50/100 is
`.660/.454` for base, `.084/-.287` for size-matched random, and `.700/.521`
for latent-influence edges, with20/20 valid in every cell. Endpoint R2 gives
the same ordering: `.681/.455`, `.100/-.151`, and `.718/.530`. Coordinate MSE
at frames50/100 is base `3.4e-5/2.29e-4`, random `3.0e-5/1.99e-4`, and latent
`3.1e-5/2.10e-4`; random edges therefore have the best coordinate MSE while
the worst response R2. The latent improvement over base is promising but small,
and a paired20-network bootstrap of response squared-error improvement crosses
zero at both horizons. It is not yet a robust success claim.

The exact post-fit evaluator SHA256 is
`a05df7a7ee678a69a9ac653a76961f531a91571f8eb43ab7090402031fb8875f`.
It uses two physical-strain OLS fits with intercept over frames0..horizon and
takes `-slope_y/slope_x`; it is applied only after frozen checkpoint selection.
Validation latent edges are longer than random controls on average
(`1.344` versus `1.134` in normalized reference coordinates), and their mean
per-network Jaccard overlap is only `.034`. To test initialization robustness
without changing the seed123-discovered graph, matched downstream seeds456/786
were submitted for every arm as jobs4696939/4696941 (base),
4696938/4696936 (random), and4696937/4696940 (latent). These six jobs use the
same declared resources. All completed exit0. Their walltimes were respectively
1m44s/2m18s,3m22s/2m14s, and2m47s/2m11s, with peak memory2.39--3.11GB.
The seed456/786 checkpoint SHA256 values are base
`a45cec14cabd05d9055fcdbbc8624185a571025dc33bb61fc603a47ac253c27a`/
`c3e41debc2e039ad7e01fa50f9b7bbd3e43a3f053945fe5d6a118ba1d3dc45af`,
random
`cd9f073e4362ebf2b9dceae60a0252b1e8bc5321808f97eca5153fd273bd3592`/
`a7521883e975bff05b9a65d5a2b662482d59ff8db57169ffdb325e317bf783fd`,
and latent
`0b38196cb0471948b531bca9a5554b25f22f8b5f8d9410e6a535337c4f037c40`/
`3c94a92a29b42c5b685f35684506f04fd61757f096939fcc7d45249e0c8a9602`.

Across downstream seeds123/456/786, post-fit p-ratio R2 mean plus/minus sample
SD at frame50 is base `.652+-.053`, random `.425+-.296`, and latent
`.696+-.012`; at frame100 it is base `.397+-.196`, random `.096+-.354`, and
latent `.497+-.027`. Every cell is60/60 valid. Coordinate MSE mean at
frames50/100 is base `3.354e-5/2.270e-4`, random `3.312e-5/2.226e-4`, and
latent `3.135e-5/2.103e-4`. Thus this pilot supports the hypothesis: the
latent-influence graph improves mean response R2 by `.044` at50 and `.099`
at100 relative to the base while sharply reducing seed variability, and it
also beats size-matched random edges. This remains one fixed edge-discovery
simulator seed and one20-network validation split, not a final generalization
claim.

The exact code_v2 protocol/runner/PBS/manifest SHA256 values are
`0584800560dfe795f65569766382d82b476296479a0c9c1d6305db0ebd4988a9`,
`5d86b0319f5c46195c90b2be64ee7ad0c3a7538ba1f2be255b3af13e433a3b18`,
`221189fa6b794369d932e5c941c1540e51a22a5afcbf3ab8fc1b24b8a8ad1d2f`,
and `c39515ba13e6b090d35c759c1921b040b675b59f158314a74384978a690a18db`.
The final post-fit evaluator/seed-summary/per-network/edge-list SHA256 values are
`8fe3196e9e1c826bc5f660e0c3a164c654447fbc33910141de6d06f33566f76b`,
`05d11a2efe89ff89e293fff814bb2151d27d2b6dfb9ac65795fa137f31fc130e`,
`a73bc921d500fcacecb596302f1d239cb2646a507f7d8e59fa550e7fea20fa22`,
and `a7efc07139c3d0f265a8dd00483a355ad787b43605cfe8dd36e444492f70db1a`.

### Declared LJ-only latent-influence edge replication — 2026-09-22

At user request, this replication removes Reid/low-temperature exposure from
the edge-discovery representation. It reuses the exact existing
LJ-only seed123 4D attention-reference16 AE checkpoint rather than duplicating
its3h08m fit. That AE was trained on60 noisy-LJ trajectories x200 frames and
validated on20 noisy-LJ trajectories; it contains no Reid/de Pablo examples and
used no response supervision. Checkpoint SHA256 is
`42d36dc32c6a4bee95f242e7f13f8be6947fb1a49870d26cdf00a9417395164a`.

A fresh seed123 history-attention/mean latent propagator will fit frames0..100
of the same60 training trajectories and use decoded coordinate validation MSE
on the same20 validation identities for checkpoint selection. After freezing,
centered latent perturbations plus/minus.001 at horizons5/10/20 will select the
symmetric union of each node's top-five nonphysical partners. On heldout graphs,
edge discovery may read only the frame0 reference graph and z0; validation
future positions and p-ratio are forbidden. The mandatory graph-distance2/3 LJ
relations remain in every arm.

Downstream base/random/latent acceleration GNNs retain the prior architecture,
normalization,60-train/20-validation split, frames0..3 initialization,
frames4..100 autonomous rollout, seeds123/456/786, response-blind checkpointing,
and post-fit p-ratio R2 at50/100. A new notebook will include seed summaries,
scatter plots, and an unseen validation graph with physical and selected latent
edges visually distinguished. No final test data are used.

Frozen protocol/preparation/PBS/downstream/PBS/manifest SHA256 values are
`6fe344e99a210c816ad654c9c8499c9926610dc27a0059a3f5000f4bd1604e4c`,
`b2b0975fcbf22dba1b1794049bbc20cfa6c8dcaaaf43ada08a0b1fba38252490`,
`821cdae54ba20eb48df39cc8c73c10dd77ffcadee8e5ea31d9907d980b08b2c3`,
`b7096d6f92dbe1dd869cd4cbcd4c5a51893f176039f5814215a3301b2f1a55d7`,
`9191f94d035cc3799fbac26abfa3031f9d8c66d28fe73050a88dd45df6ed8f2f`,
and `9b69006092110bed1230518a4c8d806ef48c453c3971957e28d71b208ed0b400`.
The four-train/two-validation end-to-end latent smoke job4696979 completed
exit0 and preserved the AE hash; its response-free numerical values are plumbing
only. Full60/20 latent-cache and propagator job4696984 was submitted to
`mendels_q`,8CPU,16GB, `place=free:shared`, with no host pin. Job4696984
completed exit0: encoding plus fitting used the declared60/20 split, stopped
after15 epochs with best response-blind decoded validation MSE `.0410562`, and
preserved the frozen AE hash. Cache and latent-model SHA256 values are
`f5e1f378e5fef7478a0fdd5a6fd7f458cbc05f271a931d6880482514db87d1ec`
and `ae5f2b145d46ef1e6bf47d520fd0f2e9547fff016e793046f3bb1f23f437d904`.
The downstream latent-arm smoke job4696992 completed exit0; its two-network
response values are plumbing only. Top-five selection added an average832.5
unique undirected edges on those two smoke graphs. The physical base arm is
mathematically unchanged, so its existing seed123/456/786 frozen checkpoints
are reused rather than retrained. New top-five random jobs are
4696997/4696994/4696999 and LJ-only latent-edge jobs are
4696996/4696998/4696995 for seeds123/456/786. All use the declared shared PBS
resources and completed exit0. Across the20 unseen validation graphs, Top5
selection adds741.75 unique undirected edges/graph on average (physical plus
distance2/3 base mean1997.45). Primary post-fit p-ratio R2 mean plus/minus
sample SD at frame50 is base `.652+-.053`, random `.547+-.175`, and LJ-only
latent `.516+-.283`; at frame100 it is `.397+-.196`, `.061+-.610`, and
`.291+-.289`. Every cell is60/60 valid. Coordinate MSE at50/100 is base
`3.354e-5/2.270e-4`, random `3.428e-5/2.443e-4`, and latent
`3.273e-5/2.228e-4`. Thus this LJ-only4D-attention replication does not beat
the base response result and does not reproduce the earlier shared-MP2D latent
edge gain. Architecture, latent dimension, normalization and AE exposure differ,
so this contrast cannot establish that cross-family exposure is causal.

Post-fit evaluator SHA256 is
`5a316127fb501f0dcc365f1a440a1fc08ff909614991f88be4307c373827716e`.
Executed notebook `notebooks/dynamics/11_ljonly_latent_influence_edges.ipynb`
(SHA256 `1866748ef47d497f54ba1a08da6cd19d856b0516f95d4ea1db35ea0680d0a5cc`)
contains the three-seed response curve, frame100 scatter and an unseen graph
visualization with all selected edges plus the60 strongest highlighted. It has
three executed code cells and zero errors; no figure files were exported.

### Declared matched noisy-LJ AE-scope edge study — 2026-09-22

The prior shared-MP2D versus LJ-only-attention observation is confounded and is
not used to claim that other source families improve the noisy-LJ AE.  At the
user's request, the new `lj_matched_scope` study changes only the composition of
four training trajectories: `ljonly4` sees four noisy-LJ graphs, while
`shared4` sees one Reid, one low-T, one mixed-T and one noisy-LJ graph.  Both
use the same 2D attention AE, hidden size128,32 tokens, five edge channels,
frames0..100,12120 sampled frame rows per epoch,40-epoch/patience8 budget, and
the same20 unseen noisy-LJ validation graphs for response-blind coordinate
checkpointing.  All LJ stages retain physical plus graph-distance-two/three
relations.  Seeds123/456/786 are paired.  No p-ratio, strain, source label or
final-test result enters fitting or selection.

Code_v1 smoke jobs4697019 (`ljonly4`) and4697018 (`shared4`) exited1 in2s
before experiment import because the PBS launcher selected the repository venv,
which lacks torch; dependent4697021--4697026 did not run.  This is a launcher
failure, not a model result.  Code_v2 changes only the interpreter to the
established torch environment.  Replacement smokes are4697032/4697031 and
production jobs, held `afterok` both, are ljonly4 seeds123/456/786 =
4697035/4697034/4697037 and shared4 =4697038/4697039/4697036.  Every job uses
`mendels_q`,8CPU,16GB, `place=free:shared`, no host pin.  Frozen code is under
`notebooks/results/lj_matched_scope/code_v2`; jobs and dependencies are in
`jobs.json`.  After AE completion, each frozen AE will receive the same
response-blind latent-dynamics/Top5 influence-edge and normalized-acceleration
GNN evaluation on unseen noisy-LJ graphs.  Frozen stage-two code_v3 manifest is
`6d4824fe63b41524a1e4ab7b62977667b4b723789c35a06b53ae8d8bdbc04b36`.
Latent smokes4697045/4697046 gate paired full propagators: ljonly4
4697050/4697051/4697049 and shared4 4697048/4697052/4697053.  Downstream smokes
4697055/4697054 gate paired latent-edge GNN jobs: ljonly4
4697058/4697057/4697059 and shared4 4697056/4697061/4697060.  Dependencies and
exact mappings are in `jobs.json`. Results are pending.

The first code_v3 latent smoke4697045 failed before fitting because the inherited
propagator assumed16D reference embeddings plus2D positions, while the matched
attention AE supplies128D reference embeddings plus2D positions.  Its downstream
dependency chain4697046/4697048--4697061 produced no scientific result.  Code_v4
changes only the propagator token-width constructor to read the frozen AE output;
its manifest SHA256 is
`7d3a5f04c244983877a06b7fcdc79cb48ccda5e419862af8e2d21318e948842a`.
Replacement latent smokes are4697075/4697074; full latent jobs are ljonly4
4697082/4697076/4697079 and shared4 4697080/4697077/4697078.  Replacement GNN
smokes are4697087/4697086 and full GNN jobs are ljonly4
4697088/4697093/4697089 and shared4 4697091/4697090/4697092.  The final notebook
will live in the dedicated `notebooks/lj_matched_scope/` folder and report
post-fit p-ratio R2 every10 frames from10 through100, with three-seed SD and
valid/total counts.
### Declared matched MP2D cross-family regularization study — 2026-09-22

The user rejected the preceding four-trajectory screen as too data-poor and
requested at least20 networks/source.  New `lj_mp2_scope20` isolates source
composition at equal total trajectory/frame exposure: `ljonly60` trains on60
noisy-LJ trajectories, while `shared3x20` trains on20 Reid +20 low-temperature
de Pablo +20 noisy-LJ trajectories.  Both use the same2D
message-passing-reference16 AE, two message-passing steps, hidden96,32 latent
tokens, all200 frames,12000 frame samples/epoch,60-epoch/patience12 budget and
seeds123/456/786.  Both select checkpoints using coordinate reconstruction on
the same20 unseen noisy-LJ validation trajectories only.  Graph-distance2/3 LJ
relations and the five-channel edge schema remain consistent.  P-ratio/strain,
source labels and final-test data do not enter fitting or selection.

Smokes4697196/4697197 gate production ljonly60 jobs4697201/4697200/4697203
and shared3x20 jobs4697204/4697199/4697202.  All use `mendels_q`,8CPU,16GB,
`place=free:shared`, no host pin.  Frozen code_v1 manifest SHA256 is
`cc3e1970f2624d9c2fc71c8bf6a4f148934e5e119be6c4cf9697bbaa44cb2874`;
exact mapping is in `notebooks/results/lj_mp2_scope20/jobs.json`.  Post-fit
physical reconstruction p-ratio R2 on the common LJ validation split is the
primary comparison; downstream edge tests are gated on that result.

At 2026-09-22 19:01 IDT, all three `shared3x20` runs and `ljonly60` seed123
had completed successfully; `ljonly60` seeds456/786 remained healthy and
running.  Frozen-checkpoint reconstruction evaluation job4697375 is held
`afterok` those two jobs and will compute the predeclared physical post-fit
p-ratio R2 horizons and coordinate-MSE secondary diagnostic automatically.

All six AE jobs subsequently completed successfully: `ljonly60` seeds
123/456/786 trained for20/60/48 epochs and `shared3x20` seeds123/456/786 for
19/17/19 epochs.  Evaluation job4697375 failed before producing metrics because
the decoded graph intentionally omitted the reference-box metadata needed for
physical-coordinate inversion.  The evaluator now takes this frozen metadata
from the original reference graph; replacement job4697566 was submitted with
unchanged checkpoints, split and metric.

Replacement evaluation4697566 completed successfully in10m51s.  On the common
20-network unseen noisy-LJ validation split, three-seed AE reconstruction
post-fit p-ratio R2 (mean +/- SD; valid/total aggregated across seeds) strongly
favours `shared3x20`: at frame50,0.220+/-0.283 versus
`ljonly60` -1.379+/-1.185 (60/60 each); frame100,0.527+/-0.150 versus
-2.312+/-2.361 (60/60 each); frame199,0.252+/-0.144 versus
-3.544+/-3.148 (60/60 each).  Yet physical coordinate MSE is nearly matched:
at frame100,0.000381 shared versus0.000391 LJ-only; at frame199,0.001921 versus
0.001999.  Thus cross-family exposure improves preservation of the small
mechanical-response signal rather than merely lowering average position error.
These are frozen AE reconstructions, not autonomous latent/GNN rollouts.
Exact per-network, per-seed and aggregate tables are in
`notebooks/results/lj_mp2_scope20/evaluation/`; checkpoint hashes and the
response-blind evaluation contract are in `evaluation.json`.

The downstream latent-influence study then froze a2D history-attention
propagator with mean reference context for each of the six AEs.  Smokes
4697589 (LJ-only) and4697593 (shared) passed.  Initial shared smoke4697588
failed because Reid/de Pablo graphs lack LJ-specific `source_sim_id`; the
bookkeeping was corrected to use exact recipe split indices, without changing
data or learning.  Full latent jobs are LJ-only seeds123/456/786 =
4697600/4697597/4697598 and shared seeds123/456/786 =
4697601/4697599/4697596.  The latent objective and checkpointing remain
response-blind decoded-position/latent losses; final-test data are unused.

The matched downstream protocol uses the exact same canonical60 noisy-LJ
training and20 held-out noisy-LJ validation trajectories for every arm; it
does not incorrectly reduce the shared-AE GNN to its20 LJ AE-training graphs.
For each paired seed, canonical LJ graphs are re-encoded through the matching
frozen AE/latent model.  The physical GNN is unchanged (normalized
acceleration, hidden64, four MP blocks), and compares base, exactly
count-matched random nonedges, and top-five-per-node propagated latent
influence nonedges (epsilon0.001; horizons5/10/20), excluding the existing
physical plus distance-two/three relations.  Smokes4697608/4697607 gate18
production jobs4697610--4697627; exact mapping is in `jobs.json`.  Selection
uses one-step acceleration MSE only, while full physical paths through frame100
are saved for post-fit p-ratio R2 at10/20/30/40/50/75/100.

Operational update: all six latent models completed.  The downstream pilot
found a package import conflict and then a saved-path field error; neither
affected the learned models.  The incomplete runs were cancelled and retained
under `downstream/aborted_before_output_fix`.  Corrected18-job GNN matrix
4697663--4697680 and post-fit evaluator4697681 are running/queued; exact
scope/arm/seed mapping and failure identities are in `jobs.json`.

Final: all18 corrected GNN jobs and post-fit evaluator4697681 finished with
exit0.  On the same20 unseen LJ graphs, frame50/100 autonomous post-fit p-ratio
R2 (three-seed mean +/- SD,60/60 valid per cell) was base
0.679+/-0.037 / 0.444+/-0.083; LJ-only latent edges
0.414+/-0.289 / 0.117+/-0.312; shared-AE latent edges
0.615+/-0.145 / 0.336+/-0.282.  Count-matched random edges were
0.560+/-0.226 / 0.102+/-0.671 for LJ-only and
0.522+/-0.291 / 0.311+/-0.309 for shared.  Shared training improved its
learned-edge arm relative to LJ-only, but neither learned-edge arm beat the
physical baseline.  Mean added undirected edges/network were739.8 and740.9
for LJ-only and shared, respectively.  Full horizon/seed/per-network metrics,
coordinate MSE, valid counts, artifact hashes, and estimator are under
`notebooks/results/lj_mp2_scope20/downstream/evaluation/`.  The executed
`notebooks/lj_mp2_scope20/01_augmented_gnn_comparison.ipynb` shows the curves,
frame100 scatter and edges on held-out network15; eight cells, no errors.
The final-test split was not used.

### 200-MD early-shape and latent-residual audit — 2026-09-24

Notebook `notebooks/dynamics/200_md_step/03_latent_morph_and_attribution.ipynb`
now contains two local, frozen-model diagnostics for the ordinary-loss joint
low-temperature 2D reference AE (seed 123; no training or PBS job).  The
physical readout was fit separately by source on IDs 40--79 and frames 0--20,
then applied unchanged to five preselected auxetic evaluation networks per
source: `Delta Ly = a Delta z0 + b Delta z1 + c Delta Lx`.  The combined
candidate was selected from calibration error only.  It reproduced the early
rise-and-fall in 5/5 node and 5/5 stiffness evaluation curves and the post-peak
zero crossing in 5/5 node and 4/5 stiffness curves.  Median bend/full-curve
relative errors were 0.196/0.430 for node and 0.298/1.331 for stiffness.  This
is a post-fit response readout, not AE reconstruction or autonomous rollout.
Full candidate results and 10/10 valid per-network curves are under
`notebooks/results/narrative03_200md/box_y_readout/`; the final-test split was
not used.

The same notebook fits the requested bidirectional linear residualization on
IDs 40--59, frames 1--20, separately for source and one-/twenty-network
encoders, and applies those fixed coefficients to the same five evaluation
networks per source.  For the one-network encoder, Delta z0 and Delta z1 are
almost perfectly linearly redundant (fit R2 0.99999 in both sources), so both
unique residuals are nearly zero.  For the twenty-network encoder their shared
linear variance falls to R2 0.169 node and 0.463 stiffness, leaving substantial
coordinate-specific temporal curves.  These residuals mean only "not linearly
predicted by the other learned coordinate" and are coordinate-dependent, not
unique physical observables.  Coefficients and 20/20 calibration-network
counts are in `notebooks/results/narrative03_200md/latent_residualizers.csv`.
The physical panel also overlays the exact box quantity
`Delta log(Ly/Lx)` on `epsilon_y-epsilon_x`; the near overlap directly shows
the expected small-strain aspect-ratio identity.  The formerly unused adjacent
panel similarly overlays `Delta log(LxLy)` on `epsilon_y+epsilon_x`, showing
the corresponding small-strain area-change identity.
The deformation-shape cells now use the stored ground-truth simulation-box
`Lx,Ly` directly rather than boundary-node spans or strain conversion.  On the
five selected stiffness networks, `Delta z0` versus `Delta[Ly-Lx]` is a close
shape match (median normalized shape RMSE 0.0052; bend error 0.100, 5/5 valid),
whereas `Delta z1` versus `Delta[Ly+Lx]` is only a broad trend
(0.0398; 0.968, 5/5).  Neither raw-coordinate identity is supported for the
five node networks (z0 0.369/3.848; z1 0.0797/1.089, all 5/5 valid).
A direct no-strain/no-log check over frames 0--20 gives the same stiffness
result for `Delta z0` versus `Delta[Ly-Lx]`: median Pearson r 0.999957,
endpoint-normalized shape RMSE 0.005207 and bend-relative error 0.100402
(5/5 selected evaluation networks).
The full exact-box audit confirms this is not selection-specific: for
`Delta z0` versus `Delta log(Ly/Lx)` on all evaluation IDs 80--119, median
Pearson r is 0.999982, endpoint-normalized shape RMSE 0.003824 and bend error
0.2145 (40/40).  A single no-intercept scale fitted on IDs 40--79,
`Delta log(Ly/Lx)=0.00066879 Delta z0`, gives pooled evaluation R2 0.8623 and
median relative curve error 0.1725 (40/40).  Thus raw z0 strongly tracks the
early aspect-ratio mode but is not an exact universal-amplitude identity;
recipe and metrics are in `stiffness_aspect_audit.json`.
Notebook 03 now shows the corresponding scatter: all 40 held-out networks and
frames 0--20, coloured by frame, against the calibration-only fixed-scale
line (held-out pooled R2 0.862).  Its machine table is
`stiffness_aspect_scatter.csv` (SHA256
`7129794c5f394efd138d5111f5f04c6472b8245a1d9978e7f1cbf8b46adcae11`);
exporter SHA256 is
`73cc836b3008d7a69ca9aeed43fd230b8e2f0f0e31160dd440fc70ee83935e6a`.
Raw `Delta z1` is not a clean area coordinate: against exact box
`Delta log(LxLy)`, its median evaluation shape RMSE/bend error is
0.02196/0.7553 (40/40 IDs 80--119).  Fitting the fixed direction
`Delta z1 - 0.33850 Delta z0` on calibration IDs 40--79 and applying it
unchanged improves these to 0.00777/0.3426 (40/40), showing that area-shape
information is mixed across the two raw axes but is still not exact.  Every
curve was endpoint-normalized, so this is a shape diagnostic rather than an
amplitude readout; exact recipe is in `stiffness_area_mix_audit.json`.
Notebook execution completed with 15/15 code cells and no errors.  Base commit
was `2fbf199ea7a013b4298f81f588d99c6f7aab7540`; analysis/helper SHA256 values
are `5bed478de60510d7118340b2a2b8a2a3b38ba75e8ecafda84e654c9a8719cb83`
and `a53d11df9ee1252ee2ad0a0146f630fca088907b864ddc4de18aad383416749f`.

### 200-MD node early box-bend readout — 2026-09-27

Question: do frozen seed-123 joint-low 20-network AE latent changes linearly
read out the early nonlinear box εy bend? No training or PBS job. Exact stored
box lengths and node_low latents, frames 0–20: fit no-intercept coefficients on
IDs 40–79 after per-curve endpoint-chord subtraction; apply unchanged to
development IDs 80–119. The fixed-amplitude εy bend has held-out pooled R²
0.967844 and median per-network relative L2 error 0.142993 (40/40 valid);
the 13 auxetic networks have 0.941203 and 0.101831 (13/13). Unit-norm bend
shape errors are 0.026680 and 0.018411, respectively. Five preselected
auxetic examples (80, 97, 103, 111, 116) and the all-40 scatter are inline in
notebook 03. The separate full-curve fit gives median raw detrended-bend
error 0.235611 (40/40) and 0.264165 (13/13). Aspect and area bends are nearly
identical here because x compression is nearly linear; this readout does not
identify distinct latent physics or predict positions autonomously. Exact
coefficients, per-frame curves, source hashes, and counts are in
`notebooks/results/narrative03_200md/node_rotated_readout/`; the final-test
split was not used.

### 200-MD initial-graph two-frame bottleneck diagnostic — 2026-09-27

Question: does the original reference16 message-passing 2D encoder retain
initial-network/final-response organization when its AE sees only frames 0–1,
and how many explicitly p-ratio-supervised initial graphs make a calibrated
scalar prediction? The isolated seed456 AE used node_low ID0 and
stiffness_low ID0, training-only normalizers, coordinate loss on frames0–1,
and equal-source coordinate validation on IDs20–39. A separate same-encoder
2D bottleneck plus linear scalar head used frame0 graph inputs and physical
frame499 endpoint p-ratio labels for nested train IDs0, 0–4, or0–19 per
source; equal-source p-MSE on IDs20–39 selected its checkpoint. Both used
Adam lr1e-4/weight decay1e-5, 32-graph batches, a 1,920-step cap (the
60-epoch full-frame budget), validation every32 steps and patience12 checks.
Evaluation was source-wise IDs80–119 (40/40 each); IDs120–199 final test
remained untouched. This supervised probe is explicitly outside the
observable-blind AE and does not predict positions autonomously.

Jobs4709399/4709400/4709401/4709402 (AE2/supervised1/5/20) completed on
`mendels_q`, 8CPU/16GB, `place=free:shared`; frozen-checkpoint analysis
job4709473 and notebook job4709486 also completed. Best/total optimizer steps
were respectively 256/640, 32/416, 224/608 and1824/1920. On the matched
40/source evaluation subset, the full500-frame one-network seed456 encoder
has strongest raw-z/final-p Pearson r .961 node and .871 stiffness. The AE2
encoder has .861 and .768, while its paired random initialization already has
.892 node and .389 stiffness (all40/40). Thus two-frame AE training gives no
clear node ordering improvement over its random initialization; stiffness
ordering improves. The supervised linear-head final-p R² for counts1/5/20
is node .105/.818/.913 and stiffness .123/−.765/.722, all40/40. These are
one-seed exploratory scores; the second latent direction is not identified by
a scalar linear head. AE physical frame1 reconstruction p-ratio R² is
−.610/−.709 node/stiffness for AE2 and −233.061/−210.737 for the full500 AE,
all40/40. Frame1 true p has a narrow range and the full500 model was selected
on all500 frames, so these early-frame values do not judge its late-frame
reconstruction. No autonomous rollout was trained or evaluated.

Initial physical probes on the same40/source show node stiffness CV versus
final-p r=−.931 and stiffness mean stiffness versus final-p r=−.895; AE2 z0
versus those descriptors is −.768 and +.936, respectively. The random node
z1 already tracks stiffness CV at r=−.819. These are descriptive associations,
not identified latent mechanisms. Exact recipes, per-network predictions,
valid counts, checkpoints, random initial states, probe tables, and failures
(none) are under `notebooks/results/mini_temperature200_initial_bottleneck/`;
the executed Editorial notebook is
`notebooks/dynamics/200_md_step/05_initial_bottleneck_diagnostic.ipynb`.
Run/analysis code SHA256 are
`82cd920600b962032efb7af021bd83293d552669cbea5a91bf17dd7e75f2f3e0`/
`1a3d7d6763d99917e8f9df093ad0213645319268964c99434a133309ba500ce5`;
dataset manifest SHA256 is
`347c165087b2698131845318ddc37250a9f6689e5f707c2d7b34f2d8fc073f87`.

### 200-MD physical-strain to frozen-latent explanation — 2026-09-27

The executed [notebook 06](../dynamics/200_md_step/06_physical_to_latent.ipynb)
visualizes the completed post-fit study in
`notebooks/results/narrative03_200md/physical_to_latent/`. For the frozen
ordinary-loss joint-low 2D AE, seed123, separate no-intercept maps
`Δz = a εx + b εy` were fitted on IDs40–79 and applied unchanged to development
IDs80–119, frames0–20, for node and stiffness families. Exact physical box
strains were descriptors; no model was retrained and no final-test data were
used. Median held-out full-path/bend relative L2 errors are .126/.412 for node
and .158/.440 for stiffness (40/40 valid each). Compression-only bend error is
1.000/1.000; a calibration time-template bend gives .481/.507 (40/40 each).
The physical map captures part of the bend but is neither a latent identity nor
an autonomous position forecast. Provenance, input and script hashes, exact
coefficients, and per-network errors remain in the machine-readable artifacts.

### Matched 20-vs-40 low-T physical-to-latent paths — 2026-09-28

Frozen ordinary-loss seed123 AEs trained on 20 or 40 networks/family were
compared without retraining. For each count and source, the no-intercept
`Delta z = a epsilon_x + b epsilon_y` map was refitted on the same calibration
IDs60–79, frames1–20, then scored on development IDs80–119. Exact physical
box strains were descriptors, not model inputs or autonomous forecasts.
Median held-out full-path/bend relative L2: node 20 `.140/.478` versus 40
`.145/.347`; stiffness 20 `.160/.435` versus 40 `.238/.252`, all 40/40 valid
per source/count. Thus both bend errors improve, while stiffness full-path
error worsens. The selected five/source are reported separately (5/5 each)
and were never duplicated in fitting. PBS `4713296.zeus-master` completed
exit0 in 2:00, peak 3.81 GB, shared 8 CPU/16 GB; attempt `4713294` failed
because raw per-ID trajectories lack the post-loader `source_sim_id` field,
then the manifest-index identity check was corrected. Exact fits, source
hashes, trajectory hashes, per-network curves/errors and job logs are in
`notebooks/results/narrative03_200md/physical_to_latent_20_vs_40/`.

### Approved 100/source low-T AE scaling — submitted 2026-09-28

User approved moving prior final-test IDs120–179 into training. The new
seed123 ordinary 2D reference AE uses 100 train/source (IDs0–19,40–59,
120–179), validation20–39, independent readout calibration60–79, development
evaluation80–119, and untouched final IDs180–199. It uses the frozen 500-frame
200-MD-step recipe: one warmup epoch, then uniform-frame ordinary position loss
up to60 epochs/patience12; state reconstruction selects the checkpoint. No
response supervision or propagator. A separate 180-ID first-500-frame cache
preserves original source IDs; older cache/checkpoints are untouched.
Training PBS `4713307.zeus-master` and `afterok` post-fit evaluation
`4713308.zeus-master` were submitted on `mendels_q`, shared8CPU/16GB each;
training was running and evaluation held at submission check. Evaluation will
refit the same family-specific physical2 maps on IDs60–79, score IDs80–119
against completed 20/40 controls, and record source-wise frozen-AE p-ratio
reconstruction at declared horizons. No results yet. Frozen code/hashes,
exact split, and job ledger: `notebooks/results/mini_temperature200_bend_scaling/count100_code_v1/`
and `count100_jobs.json` beside it.

### Nested 60/80 per-source low-T AE scaling — submitted 2026-09-28

Two additional seed123 ordinary 2D AEs use the completed 180-ID count100
cache, with no data rebuild. Training sets are nested: count60 uses IDs0–19,
40–59,120–139; count80 extends through159. Both retain validation20–39,
readout calibration60–79, development evaluation80–119, and untouched final
IDs180–199. Prior reserve reassignment was user-approved on2026-09-28.
Architecture, 500-frame horizon, one warmup epoch, uniform-frame ordinary
position loss (up to60 epochs/patience12), state-based checkpoint selection,
seed and shared8CPU/16GB request match count100; no response supervision or
propagator. Count60 training/evaluation PBS `4713725`/`4713726`, count80
`4713727`/`4713728` (all `.zeus-master`); both training jobs were running,
each evaluator held with its own `afterok` dependency. Frozen snapshot and
exact job ledger: `notebooks/results/mini_temperature200_bend_scaling/count_nested_code_v1/`
and `count_nested_jobs.json` beside it. No results yet.

### Completed 60/80/100 physical-to-latent comparison — 2026-09-29

The above seed123 runs and evaluations completed (60:4713725/4713726,
80:4713727/4713728, 100:4713307/4713308). Same architecture, loss, nested
training sets, calibration60–79 and evaluation80–119; frames0–20. Best/total
uniform epochs were 2/14, 2/14, 1/13. Median full-path/bend relative L2:
node 60 `.155/.639`, 80 `.142/.535`, 100 `.151/.560`; stiffness
60 `.235/.357`, 80 `.226/.245`, 100 `.269/.393`, all40/40 per family/count.
Compared with40/source (.145/.347 node, .238/.252 stiffness), larger training
sets do not consistently improve the physical linear explanation. The80
stiffness bend improves slightly; node bend remains best at40. Single seed;
this is a post-fit explanation, not an autonomous rollout.

Frozen-AE endpoint p-ratio reconstruction R² at frames20/199/499:
node60 `.789/.983/.973`, node80 `.818/.986/.972`, node100 `.894/.988/.984`;
stiffness60 `.805/.980/.962`, stiffness80 `.857/.987/.966`, stiffness100
`.723/.987/.975`, all40/40. Estimator uses fixed initial boundary sides
(quantile.10) after physical-coordinate inversion, not the box-strain map.
No propagator was trained. Thus explanation error is not AE response failure.
Per-network curves, coefficients, hashes and reconstruction metrics remain in
`narrative03_200md/physical_to_latent_20_vs_40_vs_{60,80,100}/`.

### Frozen low-T spring-sensitivity pilot launched — 2026-09-27

PBS `4710316.zeus-master` runs the frozen seed123 `joint_low` AE and propagator
on held-out-development stiffness ID119 and node ID93, with same-family nearest
initial-latent partners from calibration IDs40–79. It ranks physical positive-
stiffness springs by local frame1/5/10/20 motion and initial between-network
directional log-stiffness derivatives, then tests symmetric ±0.05 log-stiffness
edits on the top ceil(1%) and ten equal-count random groups per direction.
No model training or simulator verification occurs. Stage1 checks frozen-latent
parity and finite differences before stage2. Exact protocol, source hashes and
job resources are in `notebooks/results/mini_temperature200_rc_edge_sensitivity/`.
Job completed exit0 in7:27, peak memory3.86GB. Stage1 passed exact frozen
frame-zero latent parity on both targets and central finite differences
(absolute discrepancy5e-6–3e-4). Stiffness ID119 has342 editable physical
springs and partner72; node ID93 has371 and partner48. Each ranks four springs
per direction; within/between top-four overlap is0/4 in both networks.
`selection.json` and `edge_gradients.csv` retain pairs, signed gradients,
local-direction cosines and valid counts.

All184 model-effect rows have valid fitted/endpoint p, and all3680 early p rows
are valid: two sources × two directions × conditional AE/autonomous rollout ×
(baseline,±target,±10 random groups). Autonomous symmetric odd effects
`(p_plus−p_minus)/2` on physical-coordinate strain-fit p over frames30–199:
node intra−.002844 versus random max absolute.002408, node inter+.004211
versus.001442; stiffness intra+.000049 versus.000083, stiffness inter+.000943
versus.000290. Conditional-AE effects differ; stiffness inter is−.000625,
opposite the autonomous sign. Early p-curve bend over frames5–20 does not show
a universal intra/between assignment. On these target IDs, baseline truth/AE/
autonomous fitted p are node−.3725/−.4378/−.4290 and stiffness−.3899/−.4202/
−.2032. The source-wide frozen frame199 endpoint R² baseline is AE .9708/.9700
and autonomous .9551/.7870 for node/stiffness,80/80 valid each. Detailed
effects and matched controls are in `model_effects.csv`, `transient_curves.csv`,
`symmetric_effects.csv` and `comparison.csv`. These are model-only interventions;
no physical trajectories were generated or causal reliability claimed.

### Frozen low-T spring interventions: physical replay — 2026-09-27

Question: do the model-selected top-four springs change the physical response
more than the ten preselected equal-count random controls? The 92 frozen
conditions above map to 90 unique LAMMPS designs (two shared baselines), each
run with the original MetaForge low-T script, network geometry, full 1,500-frame
trajectory and paired thermal seed. The saved ±0.05 log-stiffness edits, ranking
and controls were fixed before simulation. Job `4710896.zeus-master` used
`mendels_q`, 8 CPU/16 GB, `place=free:shared`; all 90/90 simulations succeeded.
The PBS post-run collector alone failed on JSON serialization and was rerun
locally without rerunning physics. Final counts are 92/92 valid conditions and
44/44 valid ± comparisons, with no physical failures. Original-baseline replay
matches box bounds exactly and positions to maximum absolute 2.39e-7 over
frames 0–199 for both sources.

Primary response is exact-box εy versus εx over frames 0–199, with p fitted
from separate frame-30–199 OLS slopes. The symmetric odd top-edit effect on
fitted p, and its absolute rank among top plus ten random groups, is node
inter +1.33e-5 (1/11), node intra −4.43e-4 (10/11), stiffness inter +9.65e-5
(7/11), and stiffness intra −1.50e-4 (7/11). Thus the frozen model ranking is
not consistently enriched in the physical response; on node inter, the model
autonomous odd effect +.00421 contrasts with physical +.0000133. These are
two-network pilot results, not a significance test. Fixed-side position-strain
fits, full response curves, frame-199 endpoints, raw ΔLy effects and shape-
residual effects are retained separately. The physical baseline fitted p is
node −.3464/stiffness −.3784 from box strains, versus −.3725/−.3899 from
fixed-side position strains; compare model p only to the latter estimator.
The complete prelaunch hashes, design-to-condition map, original-input and
binary hashes, all trajectories, per-design logs/failures, replay discrepancy,
and condition/pair results are under
`notebooks/results/mini_temperature200_rc_edge_sensitivity/physical_v2/`.

### RC intervention cached recheck — 2026-09-29

Rechecked supervisor's within-path versus between-path question without new
training or simulation, using the completed seed123 two-network pilot above.
All184 model-effect and3680 frame1–20 rows valid. For each ± edit, compare
its frame0-subtracted latent path to the original path (RMS vector distance),
and decoded epsilon_y to the original response (RMS); average the two edit
magnitudes. Targeted groups beat all10 equal-budget random groups on both
metrics for node intra/inter and stiffness inter, under conditional AE and
autonomous rollout. Stiffness intra is mixed: autonomous path ranks2/11
(largest=1), decoded epsilon_y ranks7/11. Initial offsets were removed from
the path metric; this does not establish separate physical RC coordinates.

Physical full-response recheck averages ± RMS changes in exact-box DeltaLy
over0–199. Target/median-random effect: node intra3.046/inter.354, stiffness
intra1.982/inter2.106; respectively beats9/10,2/10,8/10,8/10 controls.
The mean-stiffness additive follow-up gives stiffness intra minus/plus
.798/1.182 and inter .836/.534 (beats4/10,5/10,4/10,3/10). Thus model
sensitivity does not establish robust physical intervention enrichment.
Inputs remain frozen `mini_temperature200_rc_edge_sensitivity/` model tables,
`physical_v2/physical_curves.csv` (90/90 simulations) and
`additive_mean05/physical_effects.csv` (45/45). No new jobs or notebook edits.

### Decoder-only local latent directions — 2026-09-29

Frozen joint-low AE20 seed123, node93/partner48 and stiffness119/partner72;
no training, gradients, spring edits, propagation or LAMMPS. At frames1/5/10/20
compare normalized own previous-frame secant with direction toward partner
latent at the SAME frame. Keep own reference context fixed in both cases.
Decode z±h direction, h=.1 min(own step norm, partner distance), and h/2.
The central decoded physical-position difference/(2h) gives node response.
Between-path probing does not reconstruct the actual partner graph.

PBS4715059 float32 completed but subtraction precision changed fields by up
to37% on halving h. Preserve it in `float32_subtraction/`. PBS4715071 retained
the same float32 reference embedding and frozen weights, evaluating only the
decoder and coordinate inversion in float64. All16/16 fields finite;
maximum h-vs-h/2 relative difference4.38e-7, canonical baseline physical
position discrepancy1.85e-7. Frame5 along/between field cosine is node−.575
and stiffness+.887; top10%-node overlaps3/13 and7/12. Acrossframes1/5/10/20,
node overlaps2/13,3/13,2/13,3/13; stiffness6/12,7/12,8/12,10/12.
Thus distinct participating nodes are visible in this node example, whereas
stiffness directions generate more similar motion; two examples do not
establish universal RC separation or physical causal control.
Raw vectors, geometry, endpoint-p diagnostics, hashes and precision attempts:
`mini_temperature200_decoder_rc_probe/`; authoritative results `float64_decoder/`.

### Fast important-spring re-encode/decode test — 2026-09-29

PBS4715173 completed the model-only stiffness119/partner72 diagnostic with
frozen joint-low AE20 seed123. Reused the additive_mean05 raw-K-ranked top4
springs and10 matched random groups per within/inter objective:45 unique
designs,46 conditions,±.05 mean positive K with saved zero clipping. No new
selection, training, LAMMPS or autonomous rollout. Encode original observed
frames0–20 with edited physical reference K (tied orientations); decode with
both original fixed context and edited context. Decoder uses frozen weights
in float64 to avoid subtraction noise; physical baseline parity1.78e-7.
All92 condition/context rows finite. Actual float32 edit-L2 budget spread
within objective/polarity is below9e-8 (rounding only).

Average the ± edit magnitudes per group, then compare target to random median.
Within: initial-z shift0.81x, initial-offset-removed latent motion20.34x;
between: initial shift18.07x, motion5.91x. Fixed-context decoded position RMS
changes3.26x/22.77x random median (within/between); with edited context,
1.89x/7.28x. Both target groups exceed all10 controls for latent-motion and
decoded-position change. Absolute edited-context position effects are small,
1.50e-6/5.95e-6 physical units. These support direction-dependent frozen-model
sensitivity on one network, not real mechanical control. Original positions
remain observed inputs. Inputs/curves/paired metrics/hashes/code archive:
`mini_temperature200_rc_edge_sensitivity/fast_model_edits_additive05/`.
Local loading attempts were interrupted without result artifacts; final
compute used shared8CPU/16GB. Notebook09 visualizes edit-minus-baseline effects.

### Autonomous important-spring diagnostic — 2026-09-29

PBS4715224 completed in1:47, peak3.8GB, shared8CPU/16GB. Same frozen joint-low
AE20+delta propagator seed123, stiffness119 and45 saved additive designs /
46 conditions above. Only singleton edited frame0 enters encoding, static
context and decoder; latent_step generates frames1–199 with no observed future.
No new training, edit selection or LAMMPS. All184 condition/horizon endpoint-p
and46 fitted-p evaluations finite. Unedited fitted p30–199 is−.203179, matching
the earlier autonomous baseline (true original fitted p−.3899; different from
endpoint p). There is no new edited-trajectory accuracy claim or across-design R².

Primary decoded-motion RMS removes each decoded trajectory's initial position
before comparing edits with baseline; average ± magnitudes then divide by
random-group median. Within ranking:0.99x at20 and1.03x at199 (beats5/10 and9/10
controls, respectively; late controls tightly clustered). Between:4.73x/1.68x,
beats10/10 at both horizons. Transverse-motion strain ratios within1.19x/1.23x,
between12.24x/4.29x. Absolute targeted decoded-motion RMS at199 is8.15e-6 within
and1.34e-5 between physical units. Thus autonomous dynamics show stronger
between-path sensitivity but no meaningful within-path advantage in this one
network; conditional-AE sensitivity does not establish the autonomous effect.
PBS4715225 zero-edit audit passes exactly: full200-frame latent, physical
position and strain routes differ by0 after edited_reference([]).
Snapshots, curves, source hashes, metrics and audit are retained in
`mini_temperature200_rc_edge_sensitivity/autonomous_additive05/`.
Executed engineering notebook09 retains the earlier conditional section and
adds an explicitly autonomous comparison with verified nonempty plots.

### Count40 propagator and early engineering prerequisite — submitted 2026-09-29

User requested repeating targeted/random stiffness edits with40/source models,
first verifying rollout quality through50, then physical verification of all
variants on stiffness119 only. Count40 had an AE but no matching propagator.
Training4715252 and afterok evaluator4715253 are accepted (R/H), shared8CPU/16GB
mendels_q. Frozen AE40, seed123, canonical delta-MLP/static-context recipe,
499 transitions per500-frame trajectory; train IDs0–19,40–59 per low-T family,
validation20–39, evaluation80–119. State-space validation loss selects the
propagator; no p-ratio supervision. AE checksum and weights must remain fixed.
Evaluation reports separate AE/autonomous position-derived p-ratio R² for
everyframe1–50,40/source, fixed initial boundary sides and physical inversion;
supplemental10–50 ratio of separate strain-vs-frame OLS slopes. Stiffness119
baseline positions/response exported separately for the later intervention.
Existing AE40 reconstruction frame50 R² is node.934/stiffness.965 (40/40),
but first1–10 endpoints are poor; these are not rollout results. Prop results
pending, no LAMMPS launched before review. Scoped physical preparation keeps
original thermal conditions, freezes all rankings/designs before simulation,
and targets51 stored frames0–50. Ledger `mini_temperature200_bend_scaling/
count40_propagator_jobs.json`; snapshot manifest SHA256
`08faa5668a638a1f105bd02b49789bebf45113be74b1bd75b473fcb9084baefc`.

Count40 evaluation completed (jobs4715252/4715253), seed123, 40/40 valid
held-out networks per family. At frames20/50 autonomous endpoint p-ratio R²:
node .6115/.8877, stiffness -.3133/-.0699; AE frame50 .9341/.9649.
Separate strain-vs-frame slope-ratio fit10–50 R²: autonomous node .8366,
stiffness -.1640; AE .8516/.9011. Good reconstruction did not establish
reliable stiffness rollout. Existing AE20/prop20 on the same40 IDs gives
frame50 .8602/.4967; stiffness119 specifically predicts -.0385 versus true
-.2331 at50. No physical verification was launched under the rollout gate.

2026-09-30 user explicitly changed the question to AE-only spring importance:
retain AE40 frozen rankings/designs on stiffness119, compare all targeted and
random edits in LAMMPS, then encode the resulting physical paths. No propagator
accuracy claim or simulator-based design revision. Preserve original protocol
and add an AE-only amendment before physical execution. Preparation4715256
froze45 designs/46 conditions under `mini_temperature200_rc40_early`.
AE-only physical verification submitted as4719626, shared8CPU/16GB mendels_q.
`ae_only_amendment.json` pins original design/selection/AE hashes and declares
physical response comparisons plus re-encoding all simulated paths0–50 with
edited static context. Original protocol and designs are unchanged. The two
top-four spring sets overlap2/4; controls match actual additive edits including
zero-stiffness clipping. Results pending; this is a one-network sensitivity
pilot, not autonomous prediction or demonstrated general engineering success.

AE-only4719626 completed:45/45 simulations and geometry audits valid,
46/46 conditions; baseline max position error2.38e-7, box1.99e-13.
Targeted physical DeltaLy RMS beat1/10,0/10,6/10,0/10 matched controls
(within minus/plus, between minus/plus); fitted boundary p-change beat
1/10,0/10,3/10,0/10. Initial latent offsets beat10/10 for every arm.
Thus encoder sensitivity did not establish physical importance on this network.
Executed notebook: `notebooks/engineering/10_ae40_spring_physics.ipynb`.

### Active-spring pruning pilot — declared 2026-10-01

User approved a narrower stiffness-only physical test after inspecting the
original coefficients: all81,330 springs in120 stiffness networks have
0<kL0<1; network119 has71% above.99 and27% below.01. Previous additive
edits exceeded the observed kL0<=1 envelope in22/44 designs. This motivates
a new protocol, not a demonstrated explanation of previous failure.
Freeze same AE40/seed123 and original stiffness119, no propagator/retraining.
Only original w=kL0>=.99 springs eligible; switch four to median original
w<=.01 level, fixed geometry/restlengths. Rank within/inter sensitivity to w,
compare ten active-spring random groups per direction, match w/rest length.
Original thermal seed904417, frames0–50 at200MD, physical fitted boundary
p10–50 and full DeltaLy effect versus baseline; include all validity failures.
All designs frozen before LAMMPS, no physics-driven reselection. Adaptive
single-network diagnostic, not independent confirmation or general reliability.
Scoped artifacts: `mini_temperature200_active_pruning/`. Physical job4721839
submitted shared8CPU/16GB mendels_q via normal zeus. 243 active springs,
91 weak; fixed weak w=.001294644477. Frozen23 unique designs/24 condition
rows; design-manifest SHA256
`b1d328c51a831e1e4b18feff5ac9f67f1e2c75496a4b6d48b50c80a3c01aff57`.
Within top pairs(0,1),(4,5),(4,17),(11,23); between(4,5),(4,17),(4,115),(5,6).
Job4721839 completed:23/23 physical designs and51-frame periodic-planarity
audits valid,24/24 condition mappings,22/22 edit arms. Baseline parity max
position2.38e-7/box1.99e-13. Within top |delta fitted boundary p10–50| .023105
versus random median .020652 (beats8/10); DeltaLy RMS .00010536 versus
.000076928 (7/10). Between .023679 versus .014499 (6/10); DeltaLy RMS
.00011704 versus .00010199 (5/10). Target effects overlap random controls:
no robust mechanical-importance conclusion from this adaptive single-network
pilot. Executed notebook `notebooks/engineering/11_active_spring_pruning.ipynb`;
details and all outcomes in the scoped result artifacts.

### Along-trajectory weak-spring ranking audit — declared 2026-10-01

User requested whether weak springs are overrepresented in AE importance
across stiffness networks, along-trajectory only. No training, interventions
or LAMMPS. Frozen AE40 seed123, frames1/5/10/20/50, original unrestricted
mean absolute raw-K derivative of cumulative latent motion projected on local
unit tangent. Secondary d/dw with w=kL0 explicitly separated. Audit all40
held-out IDs80–119 structurally;20 have w<=.01 and are eligible for enrichment:
80,84,86,90,92,94,95,96,97,98,99,100,101,104,106,107,108,109,115,119.
Other20 contain no weak springs and are reported separately, not counted as
evidence against enrichment. Save full gradients and top4/1%/5%/10% weak
fractions against each graph's own weak baseline. No response-based selection.
Prior saved AE40 ID119 top4 includes2 weak versus91/342 graph baseline;
one example alone is inconclusive. Scoped output
`mini_temperature200_along_weak_audit/`; submitted as4722095, shared8CPU/16GB
mendels_q,2h cap. Network119 historical raw-K top4 parity checked first;
remaining19 eligible networks follow. Full signed per-frame derivatives,
physical coefficients/rest lengths and both rankings retained. Job4722095
completed:20/20 eligible networks, other20/40 contain no weak pool. Raw-K
median within-network weak enrichment top4/1%/5%/10% is1.140/1.434/1.243/1.144;
above own baseline in13/20,12/20,14/20,12/20 respectively. Median graph weak
fraction22.36%, median top4 weak fraction25%, top1%27.5%. d/dw top1% enrichment
1.381 (13/20), top5%1.260 (16/20). Thus modest descriptive overrepresentation,
not predominantly weak top ranks or established mechanical importance. No new
training or physical restoration tests. Full summary in cohort_summary.json.

### AE40 stiffness-network node-geometry pilot — declared 2026-10-07

User authorized x/y node sensitivity, within-trajectory and between-network,
with consistent incident lengths/stiffness and matched random edits verified
by LAMMPS. Stiffness-only IDs80/95/106/115/119, frozen joint-low AE40 seed123,
no propagator/retraining. Preserve original per-edge w=K*L0 under node movement:
new rest length from edited periodic geometry and K_new=w/L0_new. Exclude fixed
boundary nodes; topceil(1% of nodes), +/-1% mean-rest-length gradient directions,
ten degree/boundary-matched random groups with transplanted same edit vectors.
Common geometry-only shrink per network before all-cohort freeze, never
simulation-guided selection. Gradients condition on original observed motion;
they are representation sensitivities, not established physical derivatives.
Finite differences validate the coupled xy/length/K route. Original thermal
conditions, frames0–50 at200MD, signed fitted boundary p10–50 plus absolute
effect and full DeltaLy curve; all periodic-planarity and replay failures
retained. Exploratory five-network cohort, not evidence of designed p reduction.
Scoped artifacts `mini_temperature200_ae40_node_geometry/`. First accepted
ranking job4748025 (ID95),4CPU/16GB sharedmendels_q; no physical jobs yet.
Initial ID80 double-feature route failed 1e-5 zero-edit parity at later frames
(max4.70e-5); revised production-feature packing retains the same gate and
finite-difference checks. No designs accepted through a relaxed numerical gate.
Other ranking jobs/global freeze remain pending at this status update.

Completed matched v2 cohort: ranks4748089/4748091/4748093/4748096 plus local
ID80 passed unchanged parity/finite-difference gates using anchored double
geometry features. Freeze4748100 failed before designs on an overly restrictive
per-slot control-pool requirement; exact-degree matching retained with ten
distinct groups allowing repeated peers across groups. Freeze4748126 succeeded,
factor1 (no shrink),225 unique designs/230 conditions, manifest SHA256
`dbb956ead50efaf69bf2dc0bb7cfdec9bd66181e4dbc8c043faa6072ab6cc384`.
Physical jobs4748127/28/29/30/31 completed225/225 valid, all51-frame geometry
audits valid,5/5 baseline replays matched (position2.39e-7/box2.0e-13).
Collector4748133 import collision repaired;4748141 collected without rerunning
physics. Absolute fitted boundary p10–50 target effect exceeds control median
in7/10 within and6/10 between network/sign comparisons; both signs above median
only2/5 networks for either objective. Median target/control |delta p| within
9.3e-5/9.2e-5, between1.03e-4/7.6e-5; largest targeted effect4.25e-4.
Plus directions lower p in2/5 within,3/5 between; DeltaLy RMS advantage4/10
each. No reliable physical-importance or p-lowering direction established.
Details/failures preserved in scoped v2/result.md; executed engineering
notebook13_ae40_node_geometry.ipynb contains signed effects and comparisons.

### Larger gradient-weighted AE40 node edits — declared 2026-10-07

User requested more nodes and larger displacements proportional to gradient
magnitude after independent file audit verified all225 previous inputs and
retained node shifts after equilibration. Same stiffness IDs80/95/106/115/119,
frozen AE40, saved validated v2 per-node gradients, both intra/inter and signs.
Select ceil(5% of movable nodes):5/6/6/6/4 respectively; each vector is signed
gradient divided by largest selected gradient norm, times5% mean original rest
length. Preserve all original per-spring w=K L0; exact-degree/boundary-matched
random groups receive identical displacement vectors. Geometry-only common
shrink within each network applies to every condition; stop before physics if
factor<.2, rather than quietly reverting to smaller-than-prior steps. Freeze
all designs before LAMMPS. Report requested/achieved max and RMS motion, signed
and absolute physical p10–50 changes, DeltaLy curves and every failure. No
reranking/training/simulator feedback. This changes both edited-node count and
step weighting/size, so does not isolate either factor. Scoped artifacts
`mini_temperature200_ae40_node_geometry_larger/`. Accepted preparation/global
freeze4749666; afterok physical jobs IDs80/95/106/115/119 map to
4749667/4749668/4749669/4749670/4749672; afterany collector4749673.
Shared mendels_q, prep4CPU/16GB and physics8CPU/16GB. Ten unique exact-degree
random groups per objective passed structural precheck. Geometry-amplitude gate
and all-cohort design freeze must pass before physical jobs run.
Preparation4749666 failed before freezing: network95 requires common geometry
factor.125, below predeclared.2 minimum; strongest move would be.625% mean rest
length, below prior1%. Zero frozen designs and zero LAMMPS runs; dependent
physical/collector jobs terminated. Failure retained in preparation_failure.json
and result.md. No physical-response conclusion; no rule or selection relaxed.
Read-only diagnosis: ID95 within-path top positive arm alone fails at factors
1/.5/.25/.2; all44/44 arms pass at.125. Node2 enters the bottom10% quantile,
replacing node14. At.2/.25 no crossing, clearance, length, separation, winding
or box violation was found: boundary-side identity is the binding constraint.
Full220 condition/factor checks: geometry_diagnosis_95.json in the same run
directory. No constraints changed and no new physics launched.

User-approved fixed-boundary retry: scoped recipe
`hpc/experiments/mini_temperature200_ae40_node_geometry_fixed_boundary_v2/`,
outputs under the larger study's `fixed_boundary_v2/`. Original measurement
side IDs stay fixed; their nodes cannot move. Only re-quantiling rejection is
removed; finite/length/separation/planar-clearance/swept-path/winding/box checks
remain. All other selections, controls, amplitudes, shrink gate and physical
protocol unchanged; every design must freeze before LAMMPS. ID95 top intra+
at factor.2 now passes the scoped gate without moving original fixed nodes.
This changes a geometric acceptance rule, not a measured-response selection.
Submitted via normal zeus: preparation4750698; afterok physical jobs for
80/95/106/115/119 are4750699/4750700/4750701/4750702/4750703; collector4750704
afterany. First sandbox SSH attempt exited255 before any accepted job; retry
succeeded. Scoped source snapshots/hashes and job ledger saved in the new run.
Preparation4CPU/16GB, each physical job8CPU/16GB, collector4CPU/8GB; all shared
mendels_q. No physical results yet. Sol execution agent hit model capacity
after implementation/check; primary reviewed and completed submission.
Preparation succeeded:225 frozen designs/230 condition mappings, all five
networks geometry factor1.0 (full requested5% maximum mean-rest-length move).
Frozen design SHA3a5dda08506d610551f33bcc3fcc449010d7fc3d7c11bc4044e7fc27a5ab6f00.
All five physical-job logs started; outcomes pending.
Collected/reviewed 2026-10-11:225/225 unique physical designs and230/230
conditions valid,5/5 original baseline replays pass. At fixed-side fitted
p10–50, intra top edits exceed control median10/10 network/sign conditions
(94/100 individual control comparisons); inter8/10 (65/100). Median target
|delta p| / median of matched-control medians: intra.001839/.000772;
inter.000902/.000437. Full DeltaLy RMS exceeds control median10/10 intra,
5/10 inter. Positive intra direction lowers p only1/5 networks (ID119),
inter3/5; signs reverse for negative edits. All factors1; max targeted
|delta p|.002379. Stronger evidence for within-path importance, but effects
remain small and no universal p-lowering direction established. Five physical
networks, one model/thermal seed per network; sign pairs are not independent
replicates. Independent Sol CSV cross-check agrees; no new simulations.
Explicit interpretation: wins concern ABSOLUTE physical p-ratio change versus
matched random edits, not desired signed change. Between-network directions
were not selected toward higher/lower-p targets. Scoped result.md records this
magnitude-only conclusion; it is evidence on five networks, not general proof.
Executed notebook `notebooks/engineering/14_larger_node_edit_magnitude.ipynb`
shows all matched random |delta p| values, medians and targeted +/- effects,
plus all five original graphs with frozen selected nodes highlighted separately
for intra/inter. Existing graph_utils renderer hides periodic wraparound edges;
node marker sizes show relative selected gradient magnitudes, gray springs are
context only. Primary reviewed both embedded figures; notebook13 unchanged.
Post-hoc inter direction check: +away/−toward original nearest latent partner.
Using matched fixed-side OLS p10–50 on source/partner original trajectories,
4/5 pairs (8/10 arms) align with partner-relative p direction;119 opposite.
Random signs align63/100; top beats individual controls in expected signed
effect54/100. Exploratory agreement, not reliable steering; detailed gaps in
scoped result.md. No new physics or outcome-based partner selection.
Notebook14 now visualizes signed inter effects toward/away from each frozen
partner alongside all random controls, expected gap signs and source/partner
p table. Same original-side fit10–50 recomputed in notebook;8/10 sign matches,
54/100 signed-control wins,63/100 control sign matches checked. Executed and
primary-reviewed; explicitly post-hoc, nominal latent edit direction only.

### Ten additional networks: prospective between-network direction — declared 2026-10-11

User requested ten more after five-network post-hoc4/5 directional agreement.
Response-blind cohort: first ten ascending unused held-out stiffness IDs81–90;
no replacement based on p or verification. Frozen joint-low AE40seed123,
nearest initial-latent calibration neighbour among60–79; inter only. Both
toward/away signs, top5% movable nodes, max5% mean original rest-length
gradient-proportional move, ten exact-degree/boundary-margin random groups
receiving identical vectors. Original boundary IDs fixed and immobile;
conserve original per-spring K*L0; same physical geometry gates, common
per-network halving with minimum factor.2. All ten designs sets must freeze
before physics. Planned230 unique LAMMPS designs (23/network),51 savedframes
at200MD; original thermal seeds/protocol. Expected p direction from source
and partner original-boundary strain fits10–50 is recorded before verification,
not used for model inputs, ranking, partner selection or design acceptance.
Primary: per-network sign concordance and expected-signed effects against
matched controls; both signs reported but not independent replicates. Retain
all failures; no physical feedback or cohort substitution. Scoped experiment
`mini_temperature200_ae40_inter_direction10`; submission pending.
Full chain accepted: rank IDs81–90 map4778826/4778827/4778828/4778839/
4778841/4778842/4778843/4778844/4778845/4778846; global prep4778849;
physical81–90 map4778850/4778851/4778853/4778854/4778855/4778857/4778858/
4778859/4778860/4778861; collector4778863. ID83 qsub timed out but was
confirmed accepted from scheduler INDEX=83; no duplicate. All10 rank jobs
completed: maximum zero-edit parity5.72e-7, all3/3 FD checks each. Partners
81→69,82→61,83→67,84→76,85→66,86→66,87→66,88→67,89→68,90→68.
Frozen source snapshots and hashes in scoped ledger. Preparation pending at
handoff; all physical jobs afterok global freeze, no physical results yet.
Collected 2026-10-12:230/230 physical designs/conditions valid,10/10 baseline
replays pass; all geometry factors1.0. Direction agrees in BOTH signs for only
3/10 networks (84/87/90);7/20 individual arms agree (83 away also agrees).
Controls agree98/200; targets exceed individual controls in expected-signed
effect56/200. Absolute effect exceeds matched control median11/20. Thus the
prior5-network4/5 partner-direction finding does NOT replicate on the next10;
no reliable directional p steering or broad inter-importance established.
Frozen designs SHA8b5988174e2987444515753aab56928dd433d5795964caaeeec3f9daf3c46f4f.
No post-verification edits or new simulations; source-wise cohort stiffness_low,
one model seed123 and original per-network paired thermal seeds.
At user request notebook14 was replaced with an executed compact two-panel
summary: magnitude advantage original5 intra10/10/inter8/10 versus new10
inter11/20; inter both-sign direction original4/5 versus new3/10. No within
new10 results implied; old detailed notebook figures removed, raw artifacts
preserved. Counts derived from results, no statistical threshold lines.

### Within-trajectory importance on ten additional networks — declared 2026-10-12

User approved checking whether original5-network intra magnitude result
generalizes to stiffness IDs81–90, and whether edits change full transverse
response beyond overall slope. Frozen AE40seed123, same anchored conditional
geometry/K gradient; frame set1/5/10/20/50. Rank mean per-frame gradient norms
of (zt-z0) projected on frozen local trajectory tangent; edit along signed
mean gradient. Top5% movable, max5% mean rest-length, both signs,10 matched
degree/boundary-margin random groups with identical ordered displacement
vectors. Original fixed side nodes immobile; conserve each spring K*L0;
same physical geometry gates, shared per-network halving minimum.2. No p
in ranking/acceptance; all final designs frozen before LAMMPS. Original51
frames at200MD and paired thermal seeds; all failures retained, no replacing
networks. Scope `mini_temperature200_ae40_intra_motion10`.
Primary |delta fitted boundary p10–50| relative to matched controls, with
network-level paired-sign accounting. Secondary: full boundary DeltaLy versus
GT-box compression c=(Lx0-Lxt)/Lx0, each path subtracts its own frame0.
Compare edited/baseline on51-point common compression interval, no extrapolation;
verify monotonic c. Report full-curve RMS change and chord-residual RMS change
(subtract c/cmax times endpoint DeltaLy), separating shape change from linear
response change. Planned230 designs; exact original baselines may be reused
only after input/protocol/binary/seed/cadence parity, otherwise rerun unchanged.
This is a prospective magnitude/shape test, not directional p optimization.
Submitted ranks81–90:4787508/4787510/4787511/4787512/4787513/4787514/
4787515/4787516/4787517/4787518; prep4787537; physical81–90:
4787539/4787540/4787542/4787543/4787544/4787546/4787548/4787549/
4787550/4787551; collector4787552. Source snapshots/hashes in scopedledger.
Blocked before design freeze:7/10 ranks pass;82/85/87 fail unchanged frame10
FD gate (require2/3 epsilon checks within max1e-4 or5% derivative tolerance).
82/85 only largest epsilon passes;87 none. All numeric derivatives retain
analytic sign, but magnitude consistency insufficient. No gate relaxed,
no networks dropped; afterok global preparation/physics blocked. Zero new
physical results; this is a gradient-validation failure, not physical evidence
against within-trajectory importance. Original standalone230-run plan retained.
Precision diagnosis 2026-10-13: isolated feature packer changes relevant
.float() casts to .double(), preserving encoder, normalizers, old test node,
direction and tangent. Reproduces all3 original failed FD ladders; all3 become
3/3 passes at unchanged tolerance. Maximum relative errors at declared steps:
82 .00839%,85 .00531%,87 .00205%. Zero-edit latent discrepancies≤1.22e-8;
selected-node sets unchanged (5/5,12/12,12/12). Root cause supported: float32
feature subtraction/quantization despite double geometry/encoder. Production
and frozen recipes unchanged; no new physical jobs. Diagnostic source/hashes
and per-network JSON saved under scoped diagnostic_precision/. No threshold
relaxation needed; next production retry requires a separately frozen recipe.
User approved precision-only retry2026-10-13: rerank all ten IDs81–90 using
explicit float64 feature packing, unchanged AE/objective/FD tolerances/edit
budget/control scheme/geometry/physical protocol. Preserve original failed
recipes; new scoped source and output namespace. Same230-design all-cohort
freeze before LAMMPS; same magnitude/full-motion/chord-residual outcomes.
Scoped retry `mini_temperature200_ae40_intra_motion10_precisionfix`: explicit
float64 normalized_delta/compact_stored packing, no production source-rewrite.
Bounded82 validation passes3/3 original FD steps, zero-edit parity6.75e-7;
selected[15,24,29,16,26] unchanged. All ten ranks submitted81–90:
4790345/4790346/4790347/4790349/4790350/4790351/4790352/4790353/
4790354/4790355; prep4790358; physical81–90:
4790359/4790360/4790361/4790362/4790363/4790364/4790366/4790367/
4790368/4790369; collector4790370. Exact hashes and source snapshots in
new scoped ledger; old failure untouched. Physical results pending.
Provisional readout: all230 LAMMPS runs completed without run failures; final
collector4790370 still running geometry/baseline audit at status check.
Direct frozen-condition raw-result comparison: |delta p| exceeds random median
9/20 arms, both signs4/10 networks; median targeted/control-median .000254/
.000331. Full boundary DeltaLy curve change9/20; chord-removed shape change
14/20, both signs6/10;220/220 edit curves monotonic-grid evaluable. These counts
are BEFORE final geometry/baseline validity filtering, not final validated
results. Original intra10/10 p magnitude does not provisionally replicate;
shape-specific effect is suggestive only. No changes to simulations or selection.
Final collector completed:230/230 physical designs and conditions valid,
10/10 baseline replays pass,220/220 motion effects valid. Counts unchanged:
p-magnitude9/20/full-curve9/20/chord-residual14/20; paired network wins4/10,
4/10,6/10 respectively. Frozen SHA57a5beaaf1b33f9c8673537f0ecebd9b120706f92938cceb064a5f1426f36ac8.
Requested comparability audit: samecheckpoint/estimator/cadence,5% maximum
mean-rest-length moves and geometryfactor1 in both cohorts. Original5 median
nodes168 versus new10 median298; original5 all strongly nearbinary w=KL
(weak<=.01 fractions.238–.266,active>=.99 .680–.737), while7/10 new networks
have neither weak nor active edges by those cutoffs. These are descriptive
cohort differences, not a causal explanation. Control exclusion also differs:
original excluded union of intra/inter selected nodes, new only intra. Posthoc
removing48 signed random controls containing inter-selected nodes still gives
9/20 magnitude wins; not equivalent to regenerating matched controls and not
a new confirmatory metric. Precision replay original5 underway; no physics.
Original5 precision replay now complete:27/27 selected node IDs AND order
unchanged; maximum relative edit-vector difference .00713%, all-movable
gradient cosines>=.99999999833, maximum zero-edit parity9.06e-7. Scoped
audit_original5_precision/network_*.json retain hashes and comparisons.
Precision change strongly disfavored as explanation for magnitude contrast;
cohort composition and finite-sample generalization remain plausible, not
proven causal explanations. No new physical simulations performed.

### Node-optimized full importance test — declared 2026-10-13

User approved full node_low replication on response-blind IDs81–90 with same
joint-low AE40seed123, corrected float64 feature packing. Both within-path
(frames1/5/10/20/50, mean per-frame gradient norms for ranking; signed mean
for edits) and between-network (nearest initial latent among node_low60–79;
+away/−toward). Topceil5% movable, max5% mean original rest length, both signs,
ten exact-degree/near-boundary-margin random groups/objective receiving same
ordered vectors. Exclude UNION of intra/inter selected nodes from both control
pools, explicitly matching original two-objective study convention. Fixed
original side IDs, immobile original boundary nodes; preserve measured per-edge
w=K L0≈1 (verify) and set edited K=w/newL0, not independently editing K.
All physical length/separation/planarity/periodic/swept/box gates retained;
common all-condition geometry halving per network, minimum factor.2. No p
selection and no outcome-driven replacements. Rank zero-edit/FD gates unchanged.
Plan450 unique designs (one shared baseline+44edits/network),460 logical
conditions, all-cohort frozen before LAMMPS. Original node thermal seeds/scripts,
51 frames at200MD. Primary absolute fixed-side strain-fit p10–50 changes and
inter partner-relative sign agreement, expectations frozen pre-verification.
Secondary full boundary DeltaLy versus GT-box compression and chord-residual
RMS, same common-grid estimator as intra_motion10_precisionfix. All failures,
paired-sign dependence and baseline/framewise-geometry audits retained. Scope
`mini_temperature200_ae40_node_full10`. Original node inputs verified: per-edge
w ranges .9999984171–1.0000017; actual manifest thermal seeds904379–904388
match raw scripts. Ranking IDs81–90 accepted as4790995/4790996/4790997/
4790998/4791000/4791002/4791003/4791004/4791005/4791007 via normal zeus,
4CPU/16GB shared. Scoped source snapshots/hashes in job_ledger.json.
Downstream accepted: global freeze4791011 after all ten successful ranks;
physical IDs81–90:4791012/4791013/4791014/4791015/4791016/4791017/
4791019/4791020/4791021/4791022, each after successful global freeze;
collector4791023 after all physical jobs terminate. Shared resources:
freeze4CPU/16GB, physical8CPU/16GB. Compilation/PBS syntax and ID81 node
loader compatibility pass. Effects require edited and baseline geometry validity
plus baseline replay parity. No physical results yet; stop at accepted chain.
Preparation4791011 subsequently failed before freezing any designs: exact-degree
control sampler could not draw ten groups for node90/intra. All10 rankings
passed3/3 finite-difference checks per objective; max zero-edit error1.04e-6.
No LAMMPS outcomes from this recipe.

2026-10-13 user-approved uniform-control retry:
`mini_temperature200_ae40_node_full10_uniform`. Reuse the same ten frozen
rankings and all scientific/geometry/physical settings. Replace degree/margin
matching with uniform sampling without replacement within a group from all
movable nodes excluding the union of intra/inter selected nodes; ten distinct
groups/objective, RNG20261007+ID. Same selected-node count and ordered edit
vectors; no geometry-based control resampling. Preserve the failed recipe.
All450 designs to be frozen before physics,460 logical conditions. Uniform
sampler/JSON check passed10/10 networks (4–7 selected nodes,58–108 eligible);
no reranking. Old downstream jobs finished/canceled with zero CPU, no live
jobs to cancel. Retry accepted: global freeze4791255; physical IDs81–90:
4791256/4791258/4791259/4791260/4791261/4791262/4791263/4791264/
4791265/4791266 after successful freeze; collector4791267 after all physical
jobs terminate. New ledger pins reused rank hashes and new source snapshots.
Shared mendels_q resources unchanged. No physical results yet.
Uniform-control results collected2026-10-13:450/450 physical designs and
460/460 logical conditions valid;10/10 baseline replays pass;440/440 motion
effects valid; all geometry factors1. Intra |delta p| beats uniform-control
median15/20 signed arms, both signs7/10 networks (median target.001223,
median control-median.000582); inter13/20,both6/10 (.001123/.000496).
Full-curve/shape-RMS magnitude wins intra13/20,13/20; inter15/20,16/20.
Inter prospective p-direction agreement15/20 arms,both7/10 networks;
random87/200, target expected-signed effect exceeds controls137/200.
Promising node-low evidence, not universal steering; signs share networks,
one AE seed and one original thermal seed/network. Unlike earlier stiffness
tests these controls are unmatched uniform, so family contrast is confounded.
Frozen designs SHAe992c698025380233c8c9a3a992742e471da9a7eda64310abd72401ebb6e98bc.

2026-10-13 independent joint-edit study declared:
`mini_temperature200_ae40_node_joint10`, same AE40seed123,node_low81–90,
original thermal seeds and51frames, same intra/inter objectives and pfit10–50.
Differentiate node positions and physical K independently; no K=w/L chain
rule. Rerank both inputs. Topceil5% movable nodes and topceil5% physical
springs, gradient-proportional signed edits with separate unit scales:
max node move.05meanRest, max additive K change.05meanK. One symmetric
K shrink per network keeps all targeted/random edits <=.5originalK.
Compare nodes-only(Kfixed),stiffness-only(geometry/restfixed),joint; identical
component edits/control draws across arms, both signs and both objectives.
Ten uniform random groups/objective, excluding respective union of intra/inter
top nodes/edges; RNG20261007+ID. Node edits update incident rest lengths but
not stiffness; K changes only from explicit K gradient. Original topology and
boundary fixed; all geometry gates/common node factor>=.2 retained.
Freeze all1330 designs/1380 logical conditions before LAMMPS; no physical
outcomes guide edits. Independent node/K FD and export checks required for
the changed route. Joint has both component budgets, not equal-cost comparison.
Independent-gradient rank jobs accepted IDs81–90:4791402/4791403/4791404/
4791406/4791407/4791408/4791409/4791410/4791411/4791412; source snapshot
and hashes in scoped ledger. All10rankings pass120/120 FD checks, maximum
zero-edit parity1.04e-6. Bounded three-arm exporter parse-back confirms Kfixed
for nodes-only, restfixed for stiffness-only, combined changes for joint.
Syntax checks pass. Global freeze4791464 accepted after ranks; physical
IDs81–90:4791465/4791466/4791467/4791468/4791469/4791470/4791472/
4791473/4791474/4791475 after successful freeze; collector4791476 after
all physical jobs terminate.1330 design entries/1380 logical conditions;
identical graph hashes recorded as aliases, not rejected/resampled.
No physical outcomes yet; preserve all previous studies.
Provisional joint10 readout2026-10-13:1330/1330 LAMMPS runs completed with
zero run failures; collector4791476 still running final geometry/baseline audit.
Before final validity filtering, p-magnitude beats random median for intra:
nodes16/20,stiffness10/20,joint15/20 (both signs8/10,4/10,7/10 networks).
Inter magnitude13/20,11/20,13/20; inter expected direction16/20,13/20,16/20
(both signs7/10,6/10,7/10). Intra median target |delta p| .001869/.000221/
.002044, random medians .000561/.000211/.000587. All node/K factors1.
Joint increases typical effect slightly but not reliability versus nodes-only;
stiffness-only importance weak at this budget. Provisional, not final validated
engineering success; signed arms are paired within ten originals.

2026-10-13 user-approved fixed-K node expansion:
`mini_temperature200_ae40_node_fixedk40`, existing node_low IDs80–119 only;
reserved final-test IDs>=120 untouched. Reuse exact nodes-only designs,
rankings/control draws and verified physics for inspected joint10 IDs81–90;
new work only IDs80,91–119 (30 networks). Frozen AE40seed123, calibration60–79,
independent node gradients with Kfixed, rest-length updates on moved-node
incident edges; same topceil5% movable/max.05meanRest, both objectives/signs,
10 uniform controls, common geometry factor>=.2 and original thermal protocol.
Retain joint10 RNG/control draw ordering for equivalence. Primary within-path
effect |delta p| versus median random, between-network expected p direction;
same fixed-side strain-fit10–50, frames0–50/cadence200MD. No p selection.
1350 new design entries plus450 reused =1800,1840 logical conditions.
All new designs frozen before simulation, no outcome-driven changes. Require
baseline and all-frame geometry validity for new and reused cases. Report
30-network expansion separately from inspected10 and pooled40; do not call
pooled40 a fresh confirmatory cohort. New ranking accepted as ten3-ID batches
4791542–4791551:80:91:92,93:94:95,...,117:118:119; frozen joint10 rank route
reused without model changes. New scope ledger retains exact IDs/hashes.
Downstream freeze and physical submission pending.
Expansion compatibility finding before any physics: inherited node-source
|K L0−1|<=2e-6 bookkeeping rejects raw IDs91(2.000600e-6),102(2.305484e-6),
108(3.085810e-6). This independent fixed-K recipe does not impose K=1/L.
Scoped retry retains exact original coefficients and records product discrepancy
without rejecting it; retain finite/positive coefficients, manifest identity,
physical/model K parity, topology, all FD and geometry gates. No changed
gradient objective, edits or simulations. Preserve failed batches/snapshots;
rerank only missing IDs. Original joint10 sources remain unchanged.
Retry accepted4791570(91:92),4791571(102:103:104),4791572(108:109:110);
22 successful rankings reused. Failed original batches4791542/4791546/
4791548 retained, excluded from downstream success dependencies. Global
freeze4791574 accepted; ten3-ID physical batches4791575–4791583,4791585;
collector4791586 after all physical jobs and successful joint10 audit4791476.
Exact batch mapping/source snapshots in new job_ledger.json. Rank/prep4CPU16GB,
physical8CPU16GB, serial collector1CPU16GB, all shared mendels_q via zeus.
New simulation results pending; no reserved-test data used.
2026-10-13 status/readout: all1350/1350 additional LAMMPS runs finished,
zero run failures. Collector4791586 still running final geometry/baseline audit;
below are provisional raw-output counts before its validity filtering.
Additional30: intra |delta p| beats uniform-random median53/60 signed arms,
both signs25/30 networks; median target.002127 versus median control-median
.000858. Inter expected direction29/60,both13/30; random261/600.
Pooled40: intra69/80,both33/40; inter45/80,both20/40,random352/800.
Within-path magnitude replicates provisionally; inter p-direction does not
generalize from initial10. Original joint10 collector now final:1330/1330
designs,1380/1380 conditions,1320/1320 motion effects valid;10/10 baseline
replays pass, previously reported counts unchanged. Joint10 frozen hash
401b841af8025959c19fd07f294e81ca188cfb7900204ff50beec79733676993.
Scoped retry `mini_temperature200_ae40_intra_motion10_precisionfix` uses an
explicit float64 normalized-delta/compact-stored feature packer. Bounded ID82
production validation passed zero-edit parity (max6.75e-7), all3/3 original
FD steps, and reproduced diagnostic selected nodes15/24/29/16/26; validation
artifact retained separately. All ten ranks accepted as jobs
4790345/4790346/4790347/4790349/4790350/4790351/4790352/4790353/
4790354/4790355 for IDs81–90. Global freeze4790358 is held after all ten
successful ranks; physical IDs81–90 jobs4790359/4790360/4790361/4790362/
4790363/4790364/4790366/4790367/4790368/4790369 held after successful
freeze; collector4790370 held after all physical jobs. PBS verified
`mendels_q`, `place=free:shared`, 4CPU/16GB rank/freeze, 8CPU/16GB physical.
No retry cohort results collected yet; source snapshots/hashes and job IDs are
under the scoped result ledger. The failed initial submission attempt is
retained there separately, with no accepted job recorded.
All ten ranking artifacts now exist. Each passed 3/3 original frame10 FD
steps and zero-edit parity≤6.43e-7; no rank failure. Freeze and physical
outcomes were not available at this check.

### Five-network low-T node-geometry intervention — submitted 2026-09-28

Question: across five response-blind, descriptor-diverse held-out node networks
(IDs 93/107/88/115/106), do the top two frozen-AE geometry-derivative nodes
produce larger physical responses than ten degree/boundary-margin matched
two-node controls? Frozen model: joint low-T AE20, seed123. Within-network
importance averages frames1/5/10/20; between-network importance uses initial
nearest partner from calibration IDs40–79. Edits are ±1% mean original rest
length before one common geometric backtrack, with incident rest lengths and
K=1/L reset from edited initial coordinates. The planned 225 unique physical
designs map to 230 conditions. Each uses its exact original low-T 200 MD,
1,500-frame MetaForge script and thermal seed. Primary verification uses full
box ΔLy through frames0–199 and separate box p-ratio OLS slopes over30–199;
fixed-side position-strain p is a separate estimator. First200-frame periodic
physical crossings invalidate designs. No LAMMPS response enters selection.

Stage1 ID93 had passed previously. ID107's original float32 finite-difference
ladder failed 1/3 at perturbations .001/.002/.005 mean rest length, job
`4713223.zeus-master`. The frozen AE cast to float64 for the forward encoder
passed the same 2/3 within5% gate in `4713225.zeus-master`; analytic gradient
changed 0.038%, and the original float32 failure remains in its log. Adapter
attempt `4713224.zeus-master` failed before the gate on a dtype mismatch.
IDs88/115/106 stage1 are running as `4713226.zeus-master`; the freeze job
`4713227.zeus-master` depends on successful stage1 and checks all five gates,
including ID107 precision provenance, before writing any frozen designs.
Physical jobs ID93/107/88/115/106 are `4713228`–`4713232.zeus-master`,
each held after successful global freeze. Collector `4713233.zeus-master`
waits after all five physical jobs. All use `mendels_q`, `place=free:shared`,
with 4 CPU/16 GB prep and 8 CPU/16 GB physical requests. Queue/dependencies
were verified; no physical outcomes are available at this index update.
Machine-readable cohort, stage1, logs, designs, protocol, failures and final
results live under `mini_temperature200_rc_edge_sensitivity/node_geometry_diverse5_mean01/`.
Frozen code archive SHA256:
`7174c7a6b02be7f2d9c8553a9730a9f8f20b9f1b6d330beed17b6a691cd42920`.


### Signed lower-p initial-latent stiffness direction — 2026-10-02

Question: which spring changes move a non-auxetic original network toward the
lower-p direction learned from initial latents? Frozen one-network-per-family
low-T AE, seed456 (two training trajectories total, existing display seed),
stiffness81, original physical frame499 endpoint p=+.048694. PC1 direction and
OLS response calibration use IDs40–79; evaluation IDs80–119, no final-test use.
The existing physical endpoint estimator uses fixed initial sides, quantile.10,
reference-box inversion, frame499 at200MD cadence. This downstream calibrated
proxy is separate from AE training and autonomous position prediction.

PBS4724036 completed exit0,8s,4CPU/8GB shared mendels_q; peak runner RSS .751GiB.
Calibration/evaluation proxy R² .90147/.71173 (40/40 each); target proxy−.08606
already disagrees with the positive physical response. All517/517 signed
w=KL0 derivatives are negative. Four largest feasible decreases at per-edge
|Δw|<=.01 are pairs91–92,158–172,145–158,177–178: increase each w by.01 within
[0,1]. Re-encoding lowers proxy by.00046749; .05 per edge lowers it by.00237068,
with latent-direction cosine .999941. All6/6 declared budgets retained.
Canonical encoding parity is exact; saved-latent error6.94e-17, float64 shift
1.90e-7; top8-edge finite differences pass (24/24 finite, maximum relative
error7.47e-8 at epsilon1e-3). Zero-budget angle is undefined; raw roundoff value
is preserved and masked for display. No retraining, propagator or LAMMPS.
This establishes local surrogate gradients, not physical intervention success;
all-edge same-sign sensitivity also indicates a broad stiffness direction.
Recipe, hashes, snapshot, full gradients, designs and failed submission routes:
`mini_temperature200_lower_p_direction_one_network/`. Notebook:
`notebooks/engineering/12_lower_p_latent_direction.ipynb`.


### Physical test of the signed latent direction, including larger edit — 2026-10-02

Frozen seed456 one-network-per-family AE direction, original stiffness81; exact
prior four-edge Δw=.01 design, then user-requested Δw=.05 on the same edges.
The larger step was declared after preliminary small-step physical results:
adaptive development evidence, no physical-result-based design revision or
winner selection. Original low-T1e-7 protocol/seed904379,20,000-step equilibration,
500 frames0–499 at200MD cadence. Only final run length changed to99,800MD.
All network/script hashes froze before LAMMPS; no new model training or notebooks.

Raw PBS4724915 completed both physical runs, but the evaluator expected six box
bounds while the planar parser returns four. Dumps/failure records preserved;
scoring recovered without changing designs. Their small endpoint difference was
comparable to output rounding, motivating same-design17-digit output replays.
PBS4724928 ran original/.01/.05 and full500-frame geometry audits. High-precision
fixed-original-side endpoint p499: original .04867769724, .01 .04867456395
(Δ−.00000313329), .05 .04871688385 (Δ+.00003918661). All3/3 designs valid,
500/500 frames each and1500/1500 periodic crossing/overlap checks pass. One
model/thermal seed; no SD or random-control superiority claim. Primary estimator
is exact `calc_p_ratio_rollout_sides` (raw fixed-side ΔH/ΔW with smaller-magnitude
reciprocal branch), separate from normalized-strain metrics. Secondary boundary
strain-fit p30–499 increases .04606265→.04606523/.04607459; box fit also increases.
Thus the larger edit did not improve physical p, despite lower latent proxies.

Original precise replay agrees with cached physical positions within5.24e-6 and
box bounds3.31e-13; raw/precise difference is output rounding. Independent raw-dump
endpoint audit agrees with the collector within5e-14. Protocols, exact designs,
all failure/recovery records, source hashes and outcomes:
`mini_temperature200_lower_p_direction_one_network/physical_v1/`, with final
comparison in `stronger_step_v1/summary.json` and numerical checks in
`precision_replay/evaluation/`. No seed-independence or general gradient-reliability
conclusion is established by this one network and two sparse signed edit sizes.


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

### Broad latent-influence restoration completed — 2026-10-04

On16 structurally selected stiffness_low development originals, four weak springs
were restored to K=1/L0 using frozen AE20seed123/AE1seed456 initial-latent
Jacobian or finite-displacement norms;20 random four-edge controls/network.
Primary AE20 finite; training-covariance-scaled AE20 secondary. No p readout,
no simulator-guided selection; final IDs120–199 untouched. Seeds20261004+ID
(random) and904298+ID(thermal);500 frames, normalized boundary OLS30–499.
PBS4731044(8CPU/8GBshared,exit0,78:18) and4731103(4CPU/4GBshared,exit0,4:20):
397/397 unique physical runs pass geometry. Official broad302/402 and scaled
264/352 conditions valid;12/16 comparisons/arm because a fixed1e-5 baseline
replay tolerance rejects four correctly six-digit-rounded archive trajectories.
All five official advantage CIs include zero; none meets the frozen criterion.
Primary valid-only mean advantage+.004936,95%CI[-.007040,.019125],wins6/12.
Post-hoc precision-aware all16 check: primary+.004691,95%CI[-.004656,.015583],
wins8/16,positive physical changes15/16; conclusion unchanged. Independent
397-trajectory fit audit max error2.22e-16. No physical failures or reruns;
scheduler refused walltime extension, but original job finished within90min.
Budget adjustment is descriptive and mostly extrapolated for AE1. Results and
exact recipes/hashes in `mini_temperature200_weak_restoration/latent_broad_followup/`
and `latent_whitened_followup/`; full arm metrics and limitations in
`network_engineering_log.md`. Weak-spring restoration raises p frequently;
latent importance has not demonstrated reliable superiority to random selection.

### Local compression-path intervention completed — 2026-10-04

Frozen AE20seed123, original stiffness_low80, stage200→250, tangent z210−z200;
4 signed stiffness edits and20 matched random groups, two fixed amplitudes.
Same physical prefix/thermal seed904378; random seed20261084. No physics feedback.
PBS4731469(4CPU/4GBshared,exit0,8:02):85/85 conditions,42/42 pairs,21,335/21,335
geometry frames valid. All edited prefixes exactly match baseline; original
prefix position/velocity/box agreement better than5e-13. Primary small signed
ordering holds but D=.000133936 exceeds only8/20 random absolute effects;
maxrandom=.000865571,rank-tail13/21. Large amplitude same8/20; criterion fails.
Random20 latent/physical D correlations Pearson−.408/−.406,Spearman−.421/−.441
(small/large,20/20); not independent replications. Secondary paired p effect
exceeds17/20 and16/20 controls; modest signal does not validate path ranking.
Original-K geometry-only AE reconstructed local p205–250 R2−74201.96,RMSE.120328
(85/85,seed123,no seed SD); no autonomous rollout in this study. Decoded path
projection magnitude exceeds0/20 controls. Independent physical/decoded audit
passes,max primary q difference2.92e-15. Exact recipe,hashes,seeds,alloutcomes and
failures in `mini_temperature200_local_path/`; detailed report in engineeringlog.
No failures or outcome-adaptive design changes; final IDs120–199 untouched.

Requested visualization follow-up (2026-10-04), same frozen local-path results:
`mini_temperature200_local_path/visualizations/local_direction_large.png`.
Large-amplitude whole-window cosines +0.0840/−0.0913 (50/50 frames each) clarify
that correct projection signs coexist with mostly perpendicular extra motion.
No new simulations or design changes; details in the engineering log and manifest.

Early direction measurement (2026-10-04): original stiffness_low80, same frozen
AE20seed123/thermal seed904378, physical frames0→100 (MD steps0→20,000).
Cadence200 verified101/101 frames; encodings valid3/3 (0,10,100).
Unit latent displacement=(.7741144,−.6330457), cosine with0→10=.9663396.
Observed-trajectory encoding only; no intervention or new physics jobs. Exact
recipe/input/code hashes in `mini_temperature200_local_path/early_direction_0_100/`.

### Early compression-path intervention — preparation, 2026-10-04

User-requested frame0 edits with each original's frozen unit(z100−z0), evaluation
to frame100, boundary pfit80–100. Development originals stiffness_low80 and84
(84 added by structural order before new intervention results); AE20seed123.
Same four-edge signed budgets .02/.10medianK,20 matched random groups/network,
170 conditions frozen before physics. Thermal904298+ID,random20261004+ID.
New artifact root `mini_temperature200_early_path/`; historical runs unchanged.

Prepared170/170 before physics; FD16/16 pass (max relative1.13e-8). Eligible
springs299/403 on80 and607/819 on84. Forward signs all positive; fixed gradients
select four springs/original. Preparation19.24s,peak834,100KiB. Frozen designs
SHA256 a8dc696950614000623590861289bc224ffd0b700d050df36351fe33d08c007e.

Independent input audit passed170/170 designs and130 source hashes. PBS4732722
submitted through normalzeus, mendels_q4CPU/4GB,free:shared,30min cap; results pending.

Completed4732722 exit0,wall17:10,CPU50:27,peak1,067,496KB. All170/170 conditions,
84/84 pairs,17,170/17,170 physical frames valid. Direction alone:80 forwardq>0>
reverseq at both amplitudes;84 has opposite signs at both. Small p edits straddle
baseline on both networks with opposite orientations; large80 both raise p.
Both primary ranking criteria fail. AE reconstructed p80–100 R2:80−37996.10,
84−2041.52 (85/85 each,seed123,one thermal seed/original,no seedSD); no rollout.
Independent raw/OLS/path/decoded audit passes. Detailed metrics and hashes in
`mini_temperature200_early_path/summary.json` and engineering log; no failures.

### Direct-direction cohort — completed, 2026-10-04

User requested more originals, no new random controls, arrow/contraction views,
and non-auxetic originals. Reuse80/84 targets; add90/94/95/96 plus81/82 (lowest
positive archived p80–100 IDs in exposed80–119 range, +.04805/+.07560). Same
stiffness_low source/model/physical recipe;5conditions/new original=30verification
runs, both amplitudes, no outcome-based relabeling/replacement. Original-only
full-precision reference acquisition81/82 precedes gradient calculation; it supplies
observed input trajectories, not proposal scores. Selection recipe/hash in
`mini_temperature200_early_direction_cohort/cohort_selection.json`.

Original-only reference acquisition81/82 submitted PBS4732803,2CPU/4GBshared,
mendels_q15mincap. Root independently verified unchanged network hashes and
scripts differing only in17-digit dump precision and compression duration20k.
Both IDs fixed before acquisition; no candidate edits, scoring or selection.

Reference4732803 completed exit0,2/2 originals and202/202 frames valid,wall24s,
CPU23s,peak686,780KB. New direction cohort30/30 designs frozen; independent input
audit passes132source hashes,30inputs,10reused outcomes,FD48/48(max1.02e-6).
ProtocolSHA3cf22e4043a06476f5e168d61d0feec3e4d795ec55088337f1d622f1e0a477ba;
designSHAaf79990cdeccf3974a9cb5091885e38c14fe0be2cf93ed25d11f00a6a088367f.

Verification PBS4732955 accepted,4CPU/4GB,mendels_q,free:shared,30min cap.
SSH response timed out; exact scheduler/run_batch identity resolved acceptance
without retry or duplicate job. Frozen inputs unchanged; results pending.

4732955 completed exit0,wall6:30,CPU10:08,peak848,764KB. New30/30 plus reused10/10
=40/40 valid conditions,16/16 pairs; no physical failures. Small edits give
opposite p changes8/8 and opposite physical q signs8/8; large p7/8 (80bothup),
q8/8. Both nonauxetic originals81/82 lower p forward and raise p reverse at both
amplitudes. Intended q orientation5/8; reversed81/82/84, both amplitudes.
Post-hoc full extra-field F/R cosines small[-.999993,-.993395],large[-.999846,-.944619].
AE geometry-only p80–100 R2=.896183/RMSE.037944 across40/40, all within-network
five-condition R2 negative; one AE seed/one thermal seed per original, no seedSD
or autonomous rollout. Independent raw/OLS/q/decoded audit passes. Direction
report and all8 arrow/contraction maps saved under the study root. Frozen p-label
wording clarified in `direction_report.json`; raw completed results preserved.

2026-10-04 requested figure revision: all8 and ID81 arrow comparisons now
include original/edited p and signed delta p; spring-length panels removed.
Both reviewed; updated provenance in visualizations/manifest.json and engineering
log. Physical results unchanged.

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

User-requested sibling project `../high-t-opt`, run `runs/pilot_v1`.
Reuses completed mixed-only seed123 2D AE/deltaMLP; no duplicate training.
Metadata-only development cohort per source: IDs40/42/48/41/44/53 at
0.1/1/5/10/20/30K; final120–199 untouched. ML-only100-step Adam K edits,
lr.02, mean-zero logK bounded±.25; autonomous time-fit p objective frames30–199,
axial feasibility .5–1.5 original predicted slope. Unchanged/permuted-edit controls;
all36 designs freeze before108 final thermal checks (three paired seeds).
AE/rollout pR² evaluated separately h99/199 on12 originals. One model seed,
no held-out-final reliability claim. Model4791688 running; verification array
4791689[] depends afterok; collector4791693 afterany. Shared mendels_q,
model8CPU16GB, physics1CPU2GB peroriginal, no host pins. Six compatibility tests
passed. PBS array accepted but old helper rejected its ID; confirmed by qstat,
ledger recovered without duplicate submission; shared parser fixed (10 tests pass).
Source/model/input hashes, exact recipes, preparation failure and job ledger live
in the sibling run. Final physics/results pending; collector updates this index.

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

### Separate static-graph MCMC pruning pilot — 2026-10-14

User-requested sibling `../mcmc-opt`; explicitly supervised static graph→p
regression, separate from observable-blind dynamics training. Raw initial
positions/box and physical spring vectors/K/L0, two message blocks width32,
mean node/edge pooling, seeds123/456/786; train IDs0–59, validation60–79,
exposed evaluation80–119 of stiffness_low, final120–199 untouched. Adam1e-3,
weight decay1e-4, batch8, max500epochs/patience50, validation-MSE checkpoint.
Labels fixed-side physical strain fits80–100;120/120 valid,21/21 fit frames.
Recomputed raw-coordinate labels differ from archived normalized/inverted
labels by at most2.89e-5 across80 overlap originals; exact audit saved.
Notebook loads frozen ensemble only; predeclared val/development R²>=.7 gate
before any pruning. MCMC ID116,200 uniform remove/restore proposals,T.02,
seed20261014,max12 removals,connected/min-degree2; best accepted score,
original+best hash-frozen before final-only thermal LAMMPS. No physical outcome yet.
Training4793926 failed before Python (compute-node `/usr/bin/time` absent);
unchanged training retry4793928 running,shared mendels_q/free:shared,2CPU4GB
from <.9GiB measured compatibility footprint.10 tests pass. Frozen source,
recipes, failures, job ledger and eventual metrics: sibling `training/`.

MCMC sibling pilot collected: training4793928 completed;17,025 parameters/model.
Static-p prediction ensemble validationR².967317/RMSE.045242(20/20),
developmentR².932897/RMSE.051306(40/40); three-seed developmentR²
.931975±.003340,40/40 each. Mean-p baselineR²−.000259; prior AE-fullOLS
.395842 (different fit IDs, descriptive). Independent checkpoint/label/metric
audit passes; no autonomous-position or AE-reconstruction claim.
Notebook4793934 finished200 MH proposals:18 accepted,182 deletion-budget
self-loops; selected11 deletions atstep11, proxy.357093817→.357053453.
All designs frozen before physics. Original LAMMPS completed, collector then
failed on unrelated `auxetic` package import. Recovery4793946 loads the two
pure helpers directly, reuses original simulation/audit, and runs only missing
frozen best design; no search or design change. Both actual bond inventories
match masks,101/101 finite frames and planar geometry each,21/21 fit frames.
Measured original/best p=.358163127/.357060713 (raw delta−.001102414),
but BOTH fail frozen cached-frame0 tolerance:5.0215e−5>1e−5; strict validity0/2.
No verified engineering success claimed or threshold relaxed. All outcomes,
failed notebook/source snapshots, recovery sources, original trajectories,
hashes and executed notebook remain in `../mcmc-opt/`; final120–199 untouched.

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

### Static-graph MCMC swap revision — declared 2026-10-14

Separate sibling `../mcmc-opt/runs/swap_v2`, unchanged frozen supervised GNN
ensemble123/456/786 and original stiffness_low ID116; final120–199 untouched.
Fix proposal waste with fixed80% uniform retained/removed swap +20% uniform
all-edge toggle; unavailable/infeasible moves self-loop, symmetric MH kernel.
Three chains20261014/15/16,2000proposals each,T1e-4,max12deletions,connected,
minimumdegree2. Freeze each chain's earliest best accepted ML score plus
original together; verify all4, no physics feedback or physical winner selection.
Oldpilot remains invalid under its original1e-5 cached-frame0 criterion.
Root cause: source dump default six-significant-digit position/velocity output,
newreplay17digits. Read-only audit: quantized oldreplay/source frame0 matches
exactly2280/2280 3Dposition/velocity values perdesign; boxes exact; archived
XY→float32 equals cachedgraph760/760. New criterion freezes this exact
recorded-precision check plus exact paired fullprecision initialstates; unchanged
thermal physics/seed904414,T1e-7,20000MDcompression,101frames,fit80–100.
No new physical outcomes yet. Exact source/recipe/design/checkpoint hashes and
all proposal traces will be preserved in the sibling run. Shared2CPU4GB.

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
Swap revision submitted as4793986.zeus-master after18 targeted tests passed;
pre-submission system-Python import failure occurred before qsub (no job),
unchanged helper retried with projectvenv. Exact failure/job ledger in
`../mcmc-opt/.runtime/swap_v2/`; results pending.

Swap revision4793986 completed exit0 (wall5:27,cput5:56),4/4 physical designs
valid. Seeds20261014/15/16 scored1630/1598/1615 of2000proposals and accepted
1402/1348/1377; each selected12deletions atsteps1360/807/431. Predicted p:
original.357093817; finals.356695673/.356665901/.356742304. Independent audit
replayed all6000decisions, checked every state/constraint and earliest-best rule,
verified frozen hashes; finalmodel rescores agree within1.7e-8.
Physical p original.358163127; finals.361894234/.353451233/.348732378;
paired deltas+.003731107/−.004711895/−.009430750, mean−.003470513±.006668162
(sampleSD across3MCMCseeds, one original and one thermal seed). Two of3 lower,
one higher despite allthree predicted lower: intervention reliability unresolved.
All4 have101/101 finite planar frames,21/21 fitframes, exact bond masks,
2280/2280 archived-precision initialstate matches, and exact fullprecision
paired initialstates. Independent rawdump/NPZ/p/hash audit passes; originalp
matches prior replay exactly. No physical outcome used for selection/revision.
Executed notebook, all final outcomes, precision-root-cause audit, source and
job records preserved under sibling `runs/swap_v2` and `.runtime/swap_v2`;
manifestSHA c2fe4fce5cdab72b4abe2d1a342b781d8214097b21e7dfc2aedbebf70cb1fd61.
Oldpilot invalid status unchanged; no held-out engineering claim.
User requested no saved notebook outputs: all9 completed cell outputs cleared
from editable notebook after review; results/source/audits remain in run artifacts.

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

### Historical AE high-T positive-network transfer — launched 2026-10-15

User-authorized `../high-t-opt/runs/historical_ae_high_t_v1`: original frozen2D seed786 Reid/low-T AE + unchanged low-T affine z1 readout; no new fit/propagator. Node_mixed development selection fixed before screening: top2validpositive originalp per5/10/20/30K amongIDs40–119, all80screenedvalid; selected96/65,85/115,107/71,53/94. This is response-screeneddevelopment, notfinal-test reliability.
Positions-only/joint logK±.25 (mean-zero),1200normalizedgradient updates maximum, strictMLdescent/backtracking, radius1 shortestincidentbond, current sweptperiodicplanarity. One jointpermutationcontrol peroriginal(seed123+ID); earliestlowestfeasibleMLscore. Eightoriginals+24edited/controlfinals globallyhashed before96pairedthermalconditions. Archivedtemp/integrator/cadence, rebuiltgeometricrestlengths/new equilibration; addxu/yu observationonly; physicaltimefit30–199 fixedoriginalq.1groups, all200framecontactaudit. Reportallfailures; noLAMMPSfeedback.
FrozenAE reconstructionphysicalp R²−124.635668,MAE.385198,8/8valid; noautonomousmetric. ExactoldAEweights verified; noresponsebasedmodelselection. Compatibility8/8zeroparity,16/16gradientblocks(maxrelative.00643), oneprojectedupdateperarm andcontrol passed, peak741MiB; twoverifier/failureaccountingtests passed.
Submitted sharedmendels_q jobs: optimize4797406[] (4CPU4GB),freeze4797407(2CPU4GB),verify4797408[](1CPU2GB),collect4797411(1CPU2GB),placefree:shared. Freezeafteranyoptimization retainsfailedarms; physicsafterokglobalfreeze; collectorafteranyphysics. ProtocolSHA845ae8724ab81701832e93d39bdae62c3d100866d4070b9851132603441715ac; source_manifestSHAe5cb463f81ec97aeea5ebbb7e39e4d436a7ce6e69eacd2868c0fe494f795d283. Exactcode/source/split/seed/job hashes inrun; tests in siblingtests anddiagnostics. Finalresults pending; no notebooks.

### Historical AE high-T positive-network transfer — completed 2026-10-15

`../high-t-opt/runs/historical_ae_high_t_v1`: all16ML optimizations and8permutedcontrols frozen; all96thermal conditions collected, no missing/solver/optimizer failures. Original24/24 andcontrol24/24 geometricallyvalid; position-only0/24 andjoint0/24 valid (all48MLtrajectories have spring contacts/crossings). Thus0/8valid engineerednetworks perMLarm and no valid negativeconversion; meanphysicalMLΔp undefined underdeclaredgeometrycriterion. Contacts appear in14–178 savedframes forpositions,22–174 forjoint;11/24eacharm alreadycontacting at firstpostequilibration frame. Threejoint thermalrealizations have rawnegativep, allinvalidgeometry and notsuccesses.
Control meanpairedΔp−.02850355 (24/24validpairs,7/8networkmeanslower,22/24seedpairslower), no negativeconversion. Controls geometryshrunk to.5 for7/8 and.25 for1/8, so notmatchededitmagnitude. HistoricalAEproxy improvement didnotestablish physicallyvalid high-Tengineering. Source-manifest131/131hashes and allfinalsummaryartifacthashesverified. Samejobs4797406[]/4797407/4797408[]/4797411; oneAEseed786, pairedthermaloffsets0/1e6/2e6, nofuturephysicsfeedback/modelrevision. FrozenreconstructionpR²−124.635668,8/8valid remainsseparate; noautonomousmodel.

Contact audit: all32/32 frozen original/edited/control graphs contact-free under frozenplanaritychecker; contacts emerge duringphysicalreplay. PerMLarm11/24alreadycontactatfirstpostequilibrationframe and13/24developcontactlater (firstframes0–102position,0–101joint). RepresentativeID96seed904394 independentlyrecomputedfromNPZ: bothMLarms firstcontactframe7, original/controlnevercontact. This locates onsetbutdoesnotidentifyauniquephysicalmechanism.

### Stiffness-only and ten-times-smaller joint edits — launched 2026-10-15

`../high-t-opt/runs/historical_ae_small_edits_v2`, user-authorizedfollowup. Same8originalnode_mixedIDs96/65at5K,85/115at10K,107/71at20K,53/94at30K andfrozen2Dseed786AE/unchangedlowTz1readout. Norescreening/newfit/propagator. Stiffness-onlyq=0 versusjointqradius.4 (10%shortestincidentbond, userrevisionfrominitial5%proposal), bothzero-meanlogK±.25; same1200normalizedgradientML-onlyupdatesmaximumandstrictdescentbacktracking. Original+twoMLarms+jointpermutationcontrol×3pairedthermaloffsets =96declaredphysicalconditions. Allfinaldesignshashedbeforearchivedthermalverification; xu/yuOLS30–199, all200savedframecontacts; everyfailure retained.
Eightoriginalzeroparity/16FDblocks passed(maxrelative.00643),16boundedone-stepupdatesaccepted, stiffness-onlygeometrybitexactandqmax0, jointcapchecked; fivefocusedcontract/verificationtestspassed. PeakcompatibilityRSS746MiB. Originalv1hashesunchanged; code/runtime/model/evaluationreusedfromfrozenparent. AEreconstructionpR²−124.635668(valid8/8), noautonomousmetric; no reevaluation/retrainingneeded.
Jobsoptimize4797587[](4CPU4GB),freeze4797588(2CPU4GB),verify4797590[](1CPU2GB),collect4797591(1CPU2GB),sharedmendels_q/free:shared. ProtocolSHA805730158c463f8120586018f89f590781df2ce473d4727227beb9f745dfa34a; source_manifestSHA926cecee676fe3c430c6636649a6ef5c8e2ae3d5808665c253b2197b6e1de3e7. Newrecipeinformedbypriorverification, butnosimulatorfeedbackwithinoptimization andnofinaltestaccess. Results pending. Reproducibletestsandreceiptsunder siblingtests/diagnostics; no notebooks.

### Stiffness-only and ten-times-smaller joint edits — completed 2026-10-15

`../high-t-opt/runs/historical_ae_small_edits_v2`: all16ML+8control designs frozen and96/96thermalconditions valid; no crossings in200savedframes each, no response/solver/optimizer failures or missingconditions. Stiffness-only meanpairedΔp−.000268997,6/8networkmeanslower and13/24seedpairslower (24/24validpairs). Joint10%cap meanΔp−.018125233,7/8networkmeanslower and20/24seedpairslower(24/24valid). Permutedjointcontrol meanΔp−.004259197,7/8networkmeanslower,17/24seedpairslower(24/24valid). Nonegativeconversioninanyarm. Jointoutperformscontrolmeanin7/8networks, descriptiveonly; oneAEseed786/threepairedthermalseedspernetwork, reusedpositive-response-selecteddevelopmentcohort.
The smallereditrecipe avoidsallgeometryfailuresseeninpriorlarge-editstudy, but doesnotestablishgeneralreliability. Stiffness-onlyeffectnegligibleonaverage; jointimprovementmodest. No newmodel/retraining, samehistoricalresponse-calibratedproxy; frozenAEreconstructionpR²−124.635668(8/8valid), noautonomousmetric. All133sourcehashes andfinalsummaryartifacthashesverified; originalthermalmeansexactlymatchpriorrun. Jobs4797587[]/4797588/4797590[]/4797591 completewithallplannedoutcomes; resultsreportedwithoutphysicalwinnerselection.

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


### Stiffness-low matched joint10 editing — pre-physics freeze 2026-10-21

Question: transfer the frozen AE40seed123 observed-path node/K/joint intra/inter gradient sweep from node_low to stiffness_low on the same metadata-fixed IDs81–90. Exact historical 5%-node/5%-edge, .05meanRest/.05meanK, ten uniform controls, same-source calibration60–79, original physical K/rest and symmetric Knew≥.5K rule; no p/strain selection or new model training. Ranking jobs4811718–4811727 completed; immutable-snapshot freeze job4811736 completed. All1330/1330 designs and1380/1380 logical conditions frozen; geometry factors all1. Stiffness common factors by ID81..90: .379100/.628404/.390567/.024894/1/.035380/1/.999677/.222983/.025033. IDs84/86/90 fall below predeclared informative .2 review gate because near-zero original K shrinks all K edits for that network; node edits are unaffected. No LAMMPS job has been submitted pending root review; this is not a physical-response result. Frozen-design SHA256 `7b03efe8bd149bc9f8f43fb813422a634ffdc63e9aee5393141d6c8630cd8904`; protocol and exact factor/amplitude receipts are in `notebooks/results/mini_temperature200_ae40_stiffness_joint10/`

### Max-2K observed-history ablation — submitted 2026-10-26

Question: with the same frozen AE2D60 and static reference-node attention, how do fresh state-delta (one observed frame), phase-acceleration (two), and rolling-history-delta (three) propagators compare on autonomous physical p-ratio? All three use seeds 123/456, train IDs0–59/source at 0.01–2 K and 500 frames, all feasible H16 windows, and latent-state MSE only. Response-informed checkpoint selection uses equal-source validation h200 three-realization strain-curve-mean p-ratio R², requiring 40/40 valid networks and 120/120 finite paths per source. Validation IDs60–99/source and thermal bases904297/104729/224737; final IDs100–199 untouched. AE reconstruction ceiling remains separate. Full recipe: `notebooks/results/mixed200_max2k_history_ablation_v1/retry_v2/code_v2/protocol.json`, SHA256 `21f81b987cdaa71e5a2bed2abb68662cdeff88e8a8229bfec2f963c0964fe453`; manifest SHA256 `ebe6cefec151e7038759245bb7155fe04426544d678a037d1e52e1ac62c0a1e3`.

Initial preparation 4824864 exited1 before cache creation because its local history-model module shadowed a frozen helper; array 4824865[] did not train, and collector 4824868 retained the failure. Immutable V1 artifacts remain. V2 renamed the private model snapshot, passed the actual frozen-import and train-cache check, and submitted preparation 4824876, six-fit array 4824879[0–5], and after-any collector 4824880. At verification, preparation was running, all six fits queued behind successful preparation, and collector held (`mendels_q`, `free:shared`; prep 6CPU/8GB/2h, fit 6CPU/16GB/96h each, collector 2CPU/4GB/1h). Physical rollout results pending. Exact IDs, dependencies, resources, hashes and failure evidence are in the V1 and V2 job ledgers and logs.

Interim seed123 validation snapshot (not selected final checkpoints): at h200, state-delta epoch12 node/stiffness R² `.866538/.485332`, phase-acceleration epoch16 `.897171/.757368`, and history3-delta epoch6 `.900997/−.556721`. Each has 40/40 valid networks and 120/120 finite 201-frame prediction paths per source; saved CSV hashes and independently recomputed R²/counts agree. Preparation 4824876 subsequently finished Exit0; a primary scheduler snapshot showed five fit elements running, sixth queued, collector held. These unequal epochs and single seed do not establish a final arm ranking; seed456 and selected terminal results are pending. Exact audited checks and hashes: `notebooks/results/mixed200_max2k_history_ablation_v1/retry_v2/interim_seed123_audit_20261026.json`.

### Matched-compression between-network node direction — completed 2026-10-27

Physical results: 230/230 designs valid (10 baselines, 20 guided edits, 200 random controls), 10/10 baseline replays passed; all 220 signed edits passed 51-frame geometry checks. Guided physical p changed in the intended direction in 17/20 edits: higher 8/10, lower 9/10; both signs correct and paired p+>p- on 8/10 networks. Random sign agreement was 101/200. Guided expected-signed change beat the matched-polarity random median in 15/20 arms; absolute-change magnitude beat it in 13/20. Median |Δp| was .001173 guided versus .000433 random: promising but small steering, not creation of negative-p designs. Physical estimator is the declared boundary strain-time OLS10–50, not final-frame p. Single AE/thermal seed, explored development cohort; not independent 20-network evidence or an isolated compression-matching ablation. Frozen recipe/splits/seeds/jobs below unchanged. Independently audited all 244 snapshot entries, 230 frozen exports and scripts, geometry/curve counts and freeze linkage; zero mismatches. Results: `notebooks/results/ae40_matched_inter_direction_v1/{physical_completion.json,network_effects.csv,signed_control_comparison.csv,audit_20261027.json}`. Completion SHA256 `d910242e1780e1ae393a13ed4e0f4a1f6cd802be346dce0f37d6b1bd6f62f627`. Submission/declaration history follows.

Submission: calibration4826553 started; ranking batches4826555/4826556, global design freeze4826557, ten final-physics jobs4826558–4826566 and4826568, collector4826569 accepted on declared after-any dependencies with successful-parent artifact guards. All15 exact IDs/resources/dependencies verified at acceptance; normal zeus, mendels_q/free:shared, no prior/OOD jobs changed. Snapshot244 source entries independently verified, manifest SHA256 `93a1a21d959550a5e9278ac1510b6e6702e5fda22aa12ec0fe73f4f8e45c76ff`; protocol SHA256 `3a6cae699d510377833006c5e954ad855367d83e109796e0883fe1118c430d4d`. Exact attempts/IDs/receipt states: `notebooks/results/ae40_matched_inter_direction_v1/job_ledger.json`; primary scientific review: `primary_review.json`. No physical outcomes yet. This changes calibration direction and the control exclusion pool relative to historical nearest-neighbour engineering, not an isolated progress-matching ablation. Pre-submission declaration follows.

`ae40_matched_inter_direction_v1`: frozen ordinary-loss 2D AE40/source seed123 (SHA e0275e1dbc8fd7695a003c92765dcee36d18d14ee0d22ae09e66ae1c9460f6c0), node_low only. Fixed pristine development IDs80–89; calibration60–79, no reserved IDs>=120. At frames1/5/10/20/50, match original simulation-box compression and use unit(highest5 minus lowest5 calibration mean latent), with groups defined by physical boundary strain-time OLS10–50. Response-calibrated objective; no AE training or propagator. Rank reference-position gradients while conditioning on the original observed motion. Both signed top5%-movable-node edits, max.05 mean original rest length, fixed K/update incident rest lengths; ten equal-vector-budget uniform non-top controls per sign and one fresh baseline/network. All230 designs/scripts freeze globally before LAMMPS, same original thermal seeds, 51 frames at200MD. Predeclared physical sign accuracy/20 arms, paired p+>p-/10 networks, both-correct/10 and expected-signed change against controls; all failures retained, no simulator feedback. One-model/one-thermal-seed development pilot, not autonomous or final-test reliability. Full recipe: `hpc/experiments/ae40_matched_inter_direction_v1/protocol.json`; artifacts under the same study name in notebooks/results. Isolated node80 check: max zero-edit parity8.69e-7, three exact-Q finite differences passed; later hash-only metadata gates do not change its mathematics. Original within-path69/80 magnitude and37/40 paired direction contrasts are retrospective context, not selection criteria for this pilot. Production submission pending final source/guard review.

Calibration-ordering diagnostic, reviewed2026-10-28: across all20 node_low calibration originals60–79 (20/20 finite) in frozen `calibration_paths.npz`, raw frame5 z0 versus physical OLS10–50 p has |Pearson r|=.8648 and |Spearman rho|=.9218; frame0 |r|=.8783. At frame20 z0's |r| falls to.0507 while z1's is.8578; at frame50 z1's is.9772. Supports pre-existing response ordering in the frozen representation, not a demonstrated unsupervised two-cluster partition. P labels identify/orient group means; they do not alter AE coordinates. Descriptive calibration association only, not independent validation or new training/physics.

### AE40 early aspect/area interpretation — checked 2026-10-28

Question: does the AE used for successful node edits retain raw Δz0/aspect and
Δz1/area meanings? Frozen ordinary-loss 2D reference AE, 40 networks/family,
seed123, checkpoint SHA e0275e1dbc8fd7695a003c92765dcee36d18d14ee0d22ae09e66ae1c9460f6c0.
Reused verified cached latents and exact-box strains from post-fit job4713296;
local analysis only, no training, new inference, PBS job, physics or notebook edit.
Frames0–20 at200MD; calibration60–79 and development evaluation80–119/source.
Targets are exact Δlog(Ly/Lx) and Δlog(LxLy), with strain difference/sum also
retained. All raw comparisons valid40/40 per source. Endpoint-normalized median
shape RMSE / relative discrepancy of the chord-removed bend: node Δz0/aspect
.058016/1.43010 and Δz1/area .278064/4.25073; stiffness .007315/.36545 and
.171968/5.74147. Stiffness z0 beats the calibration mean-time shape template
(.016876/.54518), but does not exactly reproduce the early bend; raw z1 is not
a clean area coordinate in either family. Node raw z0 does not beat its time
template (.038353/.49133). Calibration-only two-axis physical readouts have
held-out pooled R² aspect/area .90955/.93416 node and .76675/.86428 stiffness;
fixed-amplitude median bend errors remain .70233/.48175 and .51617/.29467,
all40/40. These are post-fit observable readouts, not AE reconstruction or
autonomous position/p-ratio predictions; no final-test or universal-axis claim.
Root independently recomputed primary errors/readouts, verified checkpoint,
recipe and upstream input hashes, and inspected the fixed five auxetic-example
overlays and bend plots. Exact coefficients, every pairing/control, validity
thresholds and provenance: `notebooks/results/narrative03_200md/ae40_box_modes/`.
Script `tools/analysis/check_ae40_box_modes.py` SHA
65aa2dc28037999ceb2737c84bf8fef621680f0a65315cc9db38442c1abfa521;
summary SHA b90f9ed1da959e3906f38b1b7c23258912136fc411002fc5b79137d44cb78f6d.

### AE40 fixed early strain mixtures — checked 2026-10-28

Same frozen seed123 AE40/source, calibration60–79 and development80–119,
frames0–20; no retraining, inference, PBS jobs, physics or notebook changes.
Question: are the raw axes other fixed mixtures of x-compression and y-response?
For each family/axis, scan721 fixed physical directions on calibration only,
maximize stable endpoint-normalization count then minimize shape MSE; no
held-out coefficient fitting or display-example selection. In normalized shape,
node Δz0 matches εy−.4400εx and Δz1 εy+.1629εx; stiffness Δz0 matches
εy−1.4550εx and Δz1 εy+.1539εx. Median held-out shape RMSE / normalized
latent-bend discrepancy: node .01036/.12124 and .05302/.19996; stiffness
.00409/.26460 and .02165/.15327, all40/40. Stiffness Δz1 has one unstable
calibration endpoint (ID60,19/20); the others use20/20, with every invalid row
retained. Calibration-only mean normalized latent-time templates have shape
RMSE .10245/.11182 node and .01418/.11614 stiffness, worse on all four axes.
Separate fixed-amplitude B(Δzi)=c B(εy) calibration fits give median held-out
bend relative L2 .13512/.10823 node and .36165/.18104 stiffness (40/40 each),
versus compression-scaled mean latent-time bends .42576/.43351 and
.70673/.45432. Here B subtracts the endpoint chord. Supports approximate
compression/transverse-response mixtures, not pure aspect/area axes, exact
amplitude identities, autonomous prediction or unique microscopic physics.
Root independently checked the angle-search trend and inspected all five fixed
auxetic examples/source; a matched-flexibility, per-evaluation-path time fit
can also resemble the bend, so curvature alone is not a unique identification.
All coefficients, candidate/invalid rows, input/checkpoint hashes and temporary
QA plot paths: `notebooks/results/narrative03_200md/ae40_strain_shapes/`.
Script `tools/analysis/fit_ae40_strain_shapes.py` SHA
66e3f73a0b077705ce14369b36642c3dca3862c0ead9dcf7f20cf94bd025845d;
summary SHA f574c8844bcc7e3a47cd166a1ea59926a045c0ef9b879ea181ff34f9b7f15905.

Additional fixed descriptor check: same AE/splits/frames, all120 original
trajectory hashes and both physical 500-frame cache hashes verified. Box-only
raw-vector full/bend median relative L2 .145/.347 node and .238/.252 stiffness
(40/40 each). Adding affine-box-subtracted nonaffine RMS x/y motion changes
these to .147/.260 node but worsens bend p90 .581→1.255; stiffness .255/1.698.
Signed physical edge-stretch summaries or COM translations do not consistently
improve the fixed-map transfer. No spring-energy feature was used because
rest-length semantics were unverified. Per-evaluation-trajectory descriptive
box fits give median bend errors .0453 node/.0485 stiffness, but equal-flexibility
fits using calibration-mean temporal curvature give .0493/.0677 (40/40 each):
these in-sample fits cannot prove a uniquely network-specific physical encoding.
Removed the algebraically redundant mean stretch=x-projected+y-projected column
from edge fitting; predictions unchanged ~1e-14. Root reviewed the periodic
fractional unwrapping/affine subtraction and independently reproduced box and
nonaffine map errors and output hashes. Tables, exact definitions, fits and
provenance: `notebooks/results/narrative03_200md/ae40_motion_descriptors/`;
script SHA940d25d63306b62a9c094d2a786fed35c46e88eea3159bacbaf67304f0abfecb,
summary SHAc10e4d7230f6ef0922c806066ab8e564c8d8dc5bfb8e3e77beab2666496fd6dd.

### Matched-compression direction: remaining thirty node networks — completed 2026-10-27

Physical extension results (node_low IDs90–119): 690/690 designs valid, 30/30 baseline replays valid, all660 signed edits geometry-valid through51/51 frames and physical fits valid41/41 frames; no freeze failures, all geometry factors1. Guided direction correct56/60: higher28/30, lower28/30; both signs and paired p+>p- correct28/30. IDs98/115 reverse both signs. Random sign agreement260/600; guided expected-signed change exceeds the same-polarity random median54/60, while absolute-change magnitude exceeds the random median44/60. Median |Δp| .001413759 guided versus .000573879 random; maximum guided |Δp| .004522492. Effects remain small, with no newly negative-p original among nine positive baselines (21 originals already negative). Conditional AE ΔQ has intended sign60/60; physical p does not on four arms. Unchanged frozen recipe/source/calibration below; no feedback-based edits. Descriptive pooling with original10: direction73/80, both-correct36/40, random361/800, signed-control median wins69/80; all920/920 designs valid. The new30 are separate replication evidence on previously explored development networks; one AE/thermal seed, paired signs, response-calibrated and observed-motion-conditioned—not autonomous or pristine final-test evidence. Primary independently recomputed CSV counts, validity and freeze linkage. Results: `notebooks/results/ae40_matched_inter_direction_expand30_v1/{physical_completion.json,physical_effects.csv,network_effects.csv,signed_control_comparison.csv}`; completion SHA256 `e4cb6bf32a09cd7b4b6b66558c74da0730aadef671d000996b9071cc61caebc0`. Submission and pre-launch history follow.

Visualization reviewed 2026-10-27: executed `notebooks/engineering/15_matched_latent_direction.ipynb` (4 code cells, 3 inline figures, no errors), shared plotting helper `src/lss/engineering/matched_direction_plotting.py`. Shows all30 physical effects and controls, calibration direction rotation, and illustrative originals90/94/98 (negative/positive/reversed response); no new training or physics. Network diagrams use graph_utils, exact original LMP node coordinates, labeled20× movement arrows and actual1× local geometry; K remains fixed. IMPORTANT qualification: conditional mean ΔQ has the intended sign60/60, but per-frame signed projections agree only56/60,55/60,56/60,21/60,22/60 at frames1/5/10/20/50. The method optimizes the five-frame mean, not a universal framewise high-p arrow. Frame5 latent shifts hold observed motion fixed; they are not encoded edited-LAMMPS trajectories or autonomous predictions. Numeric checks/three user-requested chat previews: `notebooks/results/ae40_matched_inter_direction_expand30_v1/visualizations/`; independent artifact audit: `audit_20261027.json`.

Visualization clarification: the mechanism panel now explicitly shows the five individual low-p and five high-p calibration networks at ID90's frame5 compression (.01%), spokes to their arithmetic means, and a direct low-mean→high-mean arrow. Raw means are (-.70847271,-2.23023806) and (-1.71952064,-2.07941062); their normalized difference reproduces the frozen direction (-.98905511,.14754656). Notebook15 updated, with standalone chat preview `visualizations/04_five_network_centres.png`; no changed calibration, engineering rule or physical results.

All38 jobs accepted and exact resources/dependencies verified: six ranking batches4828809–4828814 (five ascending IDs/batch), global freeze4828815, final-physics IDs90–100 map4828816–4828826 and IDs101–119 map4828828–4828846, collector4828847. Shared mendels_q/free:shared; rank4CPU8GB, freeze4CPU16GB, physics6CPU8GB, collector2CPU8GB; normal Zeus submission, no prior jobs changed. Two pre-acceptance SSH transport failures and their snapshots retained; job absence checked before retry, no duplicate acceptance. Exact frozen calibration reused with node80 direction parity difference0 at all five frames; actual runtime imports passed. Streaming the freeze export bounds memory without changing design mathematics. Protocol SHA256 `01eca37bd08b035753890695a805b3f0c18031f11c9609b8d715182e012cfc31`; source manifest SHA256 `3830e87a6c981f4ab8e416bfc49d42ac6da4bd3fa273a35b4e3c7bafbd283e60`. Exact acceptance receipts, failures and source snapshots: `notebooks/results/ae40_matched_inter_direction_expand30_v1/job_ledger.json`; scientific scope: `primary_review.json`. Outcomes pending; frozen pre-launch declaration follows.

`ae40_matched_inter_direction_expand30_v1`: user-approved expansion to fixed node_low development IDs90–119, no screening/replacement and no reserved IDs>=120. Keep the completed ten-network recipe unchanged: frozen AE40/source seed123, same calibration60–79 and lowest/highest-five groups, compression-matched directions at frames1/5/10/20/50, observed-motion-conditioned reference-position gradients, topceil5% movable nodes/max.05 mean original rest length, fixed K/update incident rest lengths, both signs, ten equal-vector-budget uniform non-top controls per sign (RNG20261026+ID), shared geometry-only factor>=.2 and original paired thermal seeds/protocol. No new training or propagator. Freeze all690 designs globally before LAMMPS; original baselines and all51-frame geometry checks required. Score the same physical boundary strain-time OLS10–50: sign agreement/60 guided arms, plus/minus separately/30, paired ordering and both-correct/30 networks, signed-control median wins/60; report magnitude secondarily, all validity/failure denominators. New30 are the primary extension; old10 and pooled40 reported separately, not a fresh final-test cohort or independent60-network evidence. No amplitude/objective tuning from verification. Implementation/source review and submission pending; old frozen artifacts remain unchanged.

### Matched-compression lower-p dose response — completed; reviewed 2026-10-28

Results: all3560 planned conditions accounted:40 reused baselines,440 reused1× edits,2449/2449 new feasible physical verifications valid,631 frozen geometry-infeasible (384 planarity/path,247 length). No feasible simulation or full-trajectory geometry failures; valid outcomes have51/51 frames and41/41 fit frames. Guided results below use the same40 original networks, with invalid requested doses retained in the planned denominator. Medians are over each dose's valid subset, not a common cohort.

| Movement multiplier | Guided valid / planned | p reduced / valid | Median physical Δp |
| --- | --- | --- | --- |
| .5× | 40/40 | 36/40 | −.000617 |
| 1× | 40/40 | 37/40 | −.001280 |
| 2× | 38/40 | 34/38 | −.002540 |
| 3× | 36/40 | 33/36 | −.003420 |
| 4× | 32/40 | 29/32 | −.003475 |
| 6× | 23/40 | 22/23 | −.004843 |
| 8× | 16/40 | 15/16 | −.006722 |
| 10× | 10/40 | 9/10 | −.005761 |

Paired further p reduction versus1× at2/3/4/6/8/10×:34/38,33/36,29/32,20/23,15/16,9/10 valid pairs; paired median additional Δp respectively−.001222,−.002126,−.002385,−.003772,−.005720,−.005611. Adjacent-dose reductions:36/40,34/38,33/36,26/32,19/23,15/16,9/10 valid pairs. Complete equal-dose random-control median wins for .5/1/2/3/4/6/8/10×:34/40,34/40,32/36,25/29,18/22,13/15,7/9,6/7 valid comparisons (40 planned at every dose). No new negative-p result among13 originally positive networks at any dose; high-dose eligibility shrinks. Descriptive posthoc:8/10 networks valid at all eight doses decrease p strictly at every successive dose; common1→2→3× cohort33/36 monotone. Thus larger moves usually strengthen the effect on paired feasible networks, but safety eligibility—not just response saturation—limits larger doses; no universal dose or winner selected.

Primary independently recomputed metrics; separate audit found zero discrepancies across all8 summaries,320 control comparisons,280 adjacent-dose rows,2449 new network/script exports,480 parent conditions,256 source snapshot entries and40 job/freeze receipts. One frozen model/thermal seed, explored node_low development cohort, response-calibrated and observed-motion-conditioned; not autonomous edited dynamics or final-test reliability. Artifacts: `notebooks/results/ae40_matched_inter_dose_v1/{physical_completion.json,dose_summary.csv,dose_effects.csv,equal_dose_control_comparison.csv,adjacent_dose_monotonicity.csv,audit_20261028.json}`. Completion SHA256 `d01d49db35009458dbfd88d4a1638c1f04aa94de1520c085c854dba9b68a011e`; frozen designs `f49f7ef9a3cf9535f078c8c85f232598d8154dbc3cc12690ce9ebfcc9b17c8f8`. Launch/declaration history follows.

Paper update reviewed 2026-10-28: `notebooks/latent_space/paper/04_within_trajectory_edits.ipynb` now titled “Latent-guided physical edits”; README updated, filename preserved. Keeps historical within-motion magnitude/posthoc direction separate from response-calibrated between-network direction. Adds explicit five-low/five-high matched calibration means/arrow, physical original10/extension30/descriptive40 table, and all40 dose paths with unconnected valid-subset medians, valid/40 curve and eight-dose paired table. Six code cells executed without errors, five inline figures; primary reviewed all new plots and numerical tables. Geometry exclusions, reused baseline/1× evidence, estimator, conditional-model and development-cohort limits remain explicit. No new training/simulation or frozen artifact changes; no persistent figure exports.

Launch: all50/50 jobs accepted with exact resource/dependency verification, no failed or ambiguous attempts. Eight stage batches4829956–4829963 (ascending five-network batches80–119), global merge/freezer4829964, physics IDs80–119 mapped consecutively4829965–4830004, collector4830005. Shared mendels_q/free:shared; stage4CPU16GB, merge2CPU8GB, physics6CPU8GB, collector2CPU8GB, normal Zeus submission through the shared helper. One acceptance-time scheduler snapshot:2 staging jobs running,6 queued,42 downstream held; no physical outcomes yet. Actual-runtime import checks and bounded ID80 1× export hash parity passed; parent artifact/audit/replay, AE recipe and simulator identity pinned. Primary reviewed scaling, rounded export geometry, global-freeze authorization, denominator/control rules, and paired median response versus1×. Protocol SHA256 `a6466acf3870f20714e6862dbb819d3d3601c4a0f93b2d69aedf09de7ff06407`; source snapshot256 entries, hashes-manifest SHA256 `a1d06942c3ca0add4015759acc556e735ec3f90e4af8a41659ad3f0e51426e1b`. Exact receipts/frozen scope: `notebooks/results/ae40_matched_inter_dose_v1/{job_ledger.json,primary_review.json}`; recipe/code: `hpc/experiments/ae40_matched_inter_dose_v1/`. Frozen pre-launch declaration follows.

`ae40_matched_inter_dose_v1`: user requests larger moves along the established lower-p direction. Fixed node_low development IDs80–119 (all40, including prior failures), frozen AE40/source seed123 and exact original/expand30 calibration, node rankings, selected nodes and ten uniform control groups. From pristine originals, multiply the existing lower-p requested node vectors by .5/1/2/3/4/6/8/10, giving maximum node moves2.5/5/10/15/20/30/40/50% mean original rest length. Same fixed K, updated incident rest lengths and fixed-boundary/swept-planarity/length/separation gates. No reranking, resampling, halving, physical-feedback selection or reserved IDs>=120. Plan3520 signed edit conditions plus40 baselines; pin/reuse all440 prior1× edit outcomes and40 baselines, maximum3080 new LAMMPS verifications. Freeze the full requested matrix and geometry-infeasibility reasons before any physics; run only feasible conditions, retain all failures/denominators. This explicitly changes the prior all-required-designs-block policy to per-condition geometry eligibility, not altered safety thresholds. Same original thermal seeds/protocol,51 frames at200MD and fixed-side strain-time OLS10–50. Primary per dose: p reduction/40, valid/total and median Δp, additional reduction versus1× on paired-valid networks; adjacent-dose monotonicity and new-negative counts among originally positive networks. Signed equal-dose control-median comparisons require10/10 valid controls (otherwise report comparison invalid/40); magnitude secondary. Conditional AE mean ΔQ recorded only for feasible guided edits as a diagnostic, not autonomous edited dynamics. Previously explored one-model/thermal-seed development evidence; no post-verification winner or dose selection. Implementation/protocol review and submission pending; exact hashes/job IDs to follow.

### Matched static versus motion exposure — declared 2026-10-28

`one_traj_motion_origin_200_v1`: user requests the direct control for initial
latent response ordering. Nine fresh fits: frame0-only, frames0–1, or all500
frames × seeds123/456/786, jointly training node_low ID0 and stiffness_low ID0
at200MD cadence. Same 2D reference16/hidden96/tokens32/two-MP architecture,
exact seed-matched initial state and common preprocessing. Reference-edge
statistics use only the two training frame0 graphs; dynamic means are zero,
node/target scale is fixed .01 normalized coordinate units and dynamic-edge
scale1. No deformation-derived normalizer statistics reach static controls.
Frame0 displacement targets are zero: this arm and the untrained encoder are
descriptive controls, not a universal test of all static autoencoders.

Each update samples32 graphs equally by source from its allowed frames.
Adam1e-4/wd1e-5/clip1; validation IDs20–39/source use only that arm's observed
frame range, equal-source coordinate MSE every32 updates, patience20 checks,
strict improvement>1e-10/earliest ties/step0 eligible and6400-update ceiling.
No response/temperature/strain inputs, loss or checkpoint selection. Once all
nine checkpoints freeze, initial-z associations use IDs40–119/source (80),
and a separately labeled two-axis response readout calibrates on40–59 and
evaluates unchanged on80–119 (40). Primary association contrasts are paired
seed readout-R² changes full−static, with full−short and short−static retained;
raw-axis correlations are secondary and rotation-dependent. Separately report
physical-position AE endpoint p-ratio R²/MAE at20/50/199/499, fixed initial
q=.1 side groups and historical smaller-magnitude reciprocal estimator, with
all source/seed validity counts and mean/SD. Future-frame reconstruction is
outside the short/static training exposure, not autonomous rollout. Reserved
IDs>=120 stay out. Recipe/source: `hpc/experiments/one_traj_motion_origin_200_v1/`;
artifacts: `notebooks/results/one_traj_motion_origin_200_v1/`. Submission and
exact frozen hashes pending focused real-graph compatibility/initialization
checks; no new scientific result yet.

Submission update 2026-10-28: focused real-graph forward/gradient, seed-matched
initialization, frozen-evaluator imports and physical-coordinate inversion checks
passed. All12 jobs accepted through normal zeus: prepare4831643; frame0-only
seeds123/456/786 =4831644/4831645/4831646; frames0–1 =4831647/4831648/4831649;
full500 =4831650/4831651/4831653; evaluator4831654; collector4831655
(all `.zeus-master`). Preparation→nine fits→evaluation→collection uses afterany
dependencies with successful-parent artifact/hash guards. Fits request8CPU16GB,
preparation4CPU8GB, evaluation8CPU16GB, collection2CPU4GB, all
`mendels_q`/`free:shared`. Frozen209-file manifest SHA256
`9cee301c406097c7844734db8118dd28e45d60b9673a1ba2153ce94c9d64bb79`;
runner SHA256 `01a9f0eb97c93f98d0cc50a0005a4becf46645d3e2f7fedc04febde4eee23f6a`;
protocol SHA256 `154b0171dbeaa8f58131e3a18d30e42f2c60b37e4ef7b21d7da125709c1d98e8`.
Exact frozen dependencies, submission attempts and scheduler receipts are in
`job_ledger.json` and `pbs_acceptance_receipt.json` under the artifact directory.
Acceptance audit verified12/12 jobs; preparation was queued and descendants
held on dependencies. Receipt SHA256
`330aa6484d1b98cb68b2e0a077231f9f28702cb55c15627b4167165917c52456`.
A display-only TypeError occurred after the validated receipt was saved;
submissions and receipt data were unaffected; no resubmission or snapshot edit.
Training/evaluation pending; no scientific result yet.

Recovery status 2026-10-28: all9 training fits completed and checkpoint hashes
verified by collector4831655. Evaluator4831654 failed before writing any
initial-latent or physical-response results: its helper defaulted to stored
13-column edge features instead of the declared compact4 features. The same
mode must be explicit for encoding and decoding. Training/checkpoints are
unaffected. Evaluation-only recovery is being prepared against the unchanged
frozen runner, protocol, checkpoints and data; no retraining or scientific
recipe change. Original failed log and incomplete collection are preserved.

Evaluation-only recovery4832549 accepted (8CPU16GB6h, same shared queue).
The wrapper imports the original hash-pinned runner and sets each model's
declared `edge_mode='compact_stored'`; all original scoring/checkpoint guards
remain. Focused train-ID0 checks at frames0/1 matched direct-model encoding and
decoded positions exactly (maximum absolute differences0), with finite physical
inversion. The job checks, evaluates all9 frozen checkpoints, then collects;
it archives the old empty evaluation directory/incomplete collection without
editing the original snapshot. Recovery wrapper SHA256
`954a7cb2346e87cc28e1a05edae7026dee06244e5d631b5463c9f1af292702d9`;
three-file recovery snapshot manifest SHA256
`665f4ce2bc96a21226a46312c0e0ea238c9d6ef726299b535edbc098150c8149`.
Exact provenance/attempt: `recovery_v1/job_ledger.json`; no response results yet.

Completed: recovery4832549 evaluated all9 unchanged checkpoints (1,920 initial
rows/7,680 reconstruction rows), and collection verifies9/9 fits. Post-fit
two-axis response-readout R², mean±sampleSD over3 seeds, 40/40 evaluation
networks per source/seed/arm:

| Training exposure | Node | Stiffness |
| --- | --- | --- |
| Frame0 only | −.1505±.0000 | −.0330±.0000 |
| Frames0–1 | .2147±.6325 | .2247±.4465 |
| Full500 | .6760±.4365 | .6964±.0115 |
| Untrained paired initialization | .8558±.0715 | .0981±.7569 |

Paired full−static R² = .8265±.4365 node/.7295±.0115 stiffness; full−short
= .4613±1.0684/.4717±.4503 (3/3 paired seeds, 40/40 each side). Static
initial coordinates are constant in3/3 seeds; short collapses in2/3, so raw
correlations are undefined there, not zero. Full raw max-|Pearson| means
.3913±.2502 node/.1679±.0542 stiffness (80/80 per seed); untrained means
.9304±.0344/.5711±.3156. Thus full exposure improves the zero-target control,
but dynamics is not established as necessary for initial ordering; the node
random encoder already supports stronger average held-out readout. These are
response-calibrated associations, not reconstructed or autonomous p predictions.

Separately, full500 AE physical endpoint p-ratio R² (3-seed mean±sampleSD,
80/80 per source/seed):

| Frame | Node | Stiffness |
| --- | --- | --- |
| 20 | −.7898±.4398 | −1.3465±1.0197 |
| 50 | −.0686±.0272 | −.3308±.3377 |
| 199 | −.0267±.0451 | −.0753±.1180 |
| 499 | −.0129±.0066 | −.0229±.0520 |

This matched preprocessing recipe does not give good held-out reconstructed
response; it is distinct from the historical one-trajectory recipe and from
broader-trained models. No propagator was trained. All arm/seed/horizon scores,
validity counts, fitted readouts and rank diagnostics: `evaluation/summary.json`
(SHA256 `20a15617072eecc21cca1d858ca2fe63e16db320972c954d168256d1464d9278`).
Failure/recovery history and original source/checkpoint artifacts are retained.

### Low-T response-range OOD — submitted 2026-10-26

Interim 2026-10-27: seed123 AE4826417, propagator4826421 and scorer4826422 completed. At h200 on p<.1 development OOD, node AE/rollout physical p-ratio R² = −3.025206/−5.159827 (78/78 each); stiffness = −2.808503/−9.321322 (83/83 each). Thus this completed seed does not extrapolate the response range; valid physical denominators do not explain the failure. Seed456 AE4826420 completed, propagator4826423 running, scorer4826424 and collector4826426 held at audit; no two-seed mean/SD yet. No recipe/checkpoint rule changes or early seed456 OOD evaluation. Exact scores: `notebooks/results/lowt200_response_ood_v1/s123/score/ood/{ae,rollout}_source_horizon.csv`; checked scheduler/provenance and scores in `notebooks/results/ae40_matched_inter_direction_v1/audit_20261027.json`. Original frozen declaration and submission history follow.

Submission update: focused AE/phase gradient check and independent frozen-runtime physical-scorer parity passed; sample p differences2.33e-7/5.67e-8, no OOD model evaluation. Two AE jobs4826417/4826420 queued; matched propagators4826421/4826423, scoring4826422/4826424, and collector4826426 held on declared after-any dependencies with successful-parent receipt guards. All shared mendels_q/free:shared: AE8CPU16GB, propagator/scoring6CPU16GB, collector2CPU4GB. Collector submission was accepted once; a verifier misread PBS's expanded multi-parent dependency, and exact-ID JSON reconciliation confirmed the same4826426 without duplicate submission. Frozen code SHA256 `b48c805ad5b2379f2e4d00595a16eed05e5ef7940910f93814cd8a14b74e0a3f`, protocol SHA256 `84c18f0be7cb6d197815f4e950a90c77eada98dd5bb5bf299c158f034aa60981`. Exact scheduler receipts/resources, attempts and dependencies: `notebooks/results/lowt200_response_ood_v1/job_ledger.json`; primary review: `primary_review.json`. AE/rollout results pending. Pre-submission declaration follows.

User requests both AE and propagator trained only on p>0.1, evaluated on p<0.1. `lowt200_response_ood_v1`: fresh canonical 2D reference16 AE plus two-observed-frame phase-acceleration propagator, seeds123/456, 20 training and 10 positive validation networks per low-T family (T=1e-7 K), all500 frames at200MD cadence. Split seed20261026 uses explored IDs0–119 only; node has42/120 positive and78/120 OOD, stiffness37/120 positive and83/120 OOD, all240 valid, no threshold ties. Remaining positive IID cohorts are12 node/7 stiffness. Split and primary score use the same physical fixed-q.1 frame0-side strain-time OLS0–200 (separate intercepts, p=-slopeY/slopeX, >=8 finite frames, |fitted axial span|>=.001). Report AE reconstruction and autonomous rollout separately at50/100/150/200, source-wise R²/MAE/sign counts and valid/total, with model-seed mean/SD. AE selects positive-validation coordinate MSE; H16 full-BPTT propagator selects equal-source positive-validation h200 physical p-ratio R² every2epochs, full10/10 valid and finite paths/source, >1e-4 improvement/earliest ties/patience20. No response inputs/losses; response-informed cohort construction and propagator selection are explicit. Model evaluation of IID/OOD waits until both own-seed checkpoints freeze. IDs>=120 untouched; development OOD, not pristine final-test evidence. Split SHA256 `4202c88f128f10aa9dd25de96190138dfac9378061a0ffa67b2c32307f95c37e`; exact IDs, raw hashes and estimator audit: `notebooks/results/lowt200_response_ood_v1/split_manifest.json` and `cohort_inventory.csv`. Initial endpoint-only precision guard was overly strict; raw-versus-normalized endpoint drift max2.41e-5 is recorded, with no changed h200 cohort assignment. Training submission pending focused import/inversion/gradient check and frozen-source review.


### Autonomous versus observed-motion editing — declared 2026-11-04

`ae40_highp_autonomous_vs_observed_v1`: user requests replacing observed-motion editing with differentiable autonomous rollout. Small node_low development pilot, pristine IDs85/107/115, frozen matching AE40/source seed123 and count40 delta-MLP64 propagator (historical validation latent-loss selection retained). Compare frame0-only rollout with observed frames1/5/10/20/50 under identical ten-update budgets; calibrated high-minus-low directions from existing IDs60–79, same prescribed compression schedule in both arms. Minimize mean latent projection; full gradients through edited encoder/static context and all50 propagator steps, no decoded/re-encoded surrogate or target future information in autonomous arm. Rerank top5% movable nodes each update; max .01 original mean rest length/update, eight halvings, fixed boundaries/stiffnesses, updated rest lengths, geometry constraints and ML-only acceptance. Freeze all six final designs before paired-original-seed LAMMPS; physical boundary strain-time OLS10–50, full51-frame geometry validity, report all designs/failures and source valid/total. No random-superiority or final-test claim, one model/thermal seed. Compatibility/parity and full-rollout gradient checks precede submission; no new model training or notebook. Exact checkpoint/config hashes and job receipts will be stored in the study artifacts.

Launched2026-11-04: optimization85 rollout/observed4866146/4866148,1074866149/4866150,1154866151/4866152; globalfreeze4866153, physical4866154–4866156, collector4866157 (zeus-master). Six optimization jobs confirmed running; downstream held on dependencies. Frozen protocolSHA0e2a0b1987d9632ba4a4e5c5c624a5ce64b6cc9283ade36ecebbf84090da0104,297-file snapshotSHA43a251e83561dd37420e340a2aeac5cbce6c8d6dac9d45841ca5c3d923f2ee87. Frame0-only gradient probe passed: canonical50-step precision error1.45e−6, analytic derivative−.05378425556 versus numerical−.05378425606 at smallest step. Original unedited physical-p predictions reused from exact frozen historical evaluator, no score gate. First SSH transport failure reconciled against current/history PBS with no job before single retry; no duplicate acceptance. All original/edited9 designs planned; final physical results pending. Receipts and detailed provenance in study job_ledger.json/primary_review.json/probe_85_rollout.json.

Completed2026-11-04: autonomous-versus-observed pilot all9/9 physical designs valid, all51frames geometry checked. After10updates, node85 p .350969 to .348595 rollout versus .349853 observed;107 .373107 to .370344 versus .372566;115 .365050 to .361662 versus .364985. Both arms lowerp3/3; rollout gives larger decrease3/3, medianDeltaP -.002763 versus -.000541. Small effects, three development networks/one thermal seed, no random controls or broad reliability claim. Primary verified completion/CSV/freeze hashes and validity; effectsSHA707dc31e7a7f47bbaf04f3ce65e0940f3aec50f8706e6dbdd48b9a13f014d53b. Matched ten-update budgets differ from earlier long optimization; no claim of recovering its larger reductions.

### Autonomous node-edit budget extension — declared 2026-11-04

`ae40_highp_autonomous_budget_v1`: user requests more predicted-motion editing budget. Same frozen AE40/source seed123 and matching delta-MLP64; node_low development IDs85/107/115, original frame0 only and full differentiable50-step rollout with edited static context, existing response-calibrated direction at prescribed frames1/5/10/20/50. Fresh pristine starts, unchanged top5% rerank-per-update/.01meanrest/eight-halving/ML-decrease geometry rules and fixedK; increase ten to200 updates. Freeze all predeclared50/100/200-update endpoints (9designs); if deterministic step blocks, retain stopped design at later endpoints and flag stopping. No simulator decisions. First10 updates checked against prior frozen trace; no new training or compatibility smoke required. LAMMPS only after all designs freeze, paired original thermal seeds, boundary-strain OLS10–50 and full51-frame geometry validity. Verify or exactly reuse original baseline artifacts; report everyendpoint/failure, no physical winner selection. Three-network one-seed development dose study, no random-superiority claim. Submission pending.

Launched2026-11-04: stages ID85/107/115 jobs4866249/4866250/4866251 confirmed running; globalfreeze4866252, physical4866253–4866255, collector4866256 held on dependencies, all zeus-master/shared mendels_q. Primary verified302 source snapshots; protocolSHA6af762c97b2633dc9c43b21a37c456d660ebe3d6b7551cfb42d8ce3b81fc99d3; snapshotSHA d4336549730cb1cdfc785ede56d2b7b02217324d92683e4f8bbc206d7f5a3cc7. Nine edited endpoints plus three fresh originals planned; physical results pending. Exact resources/provenance in study protocol.json/job_ledger.json.

Completed budget extension: all12/12 physical conditions valid with51/51 geometry frames; first10 update/Q parity exactly0 for3/3. Node85 originalp .350969,50updates .341382,terminal .339624 (79accepted; step80 blocked);107 .373107→.357827→.354369 (60accepted;61blocked);115 .365050→.349607→.347904 (64accepted;65blocked). All three stopped because model_length rejected every proposed groupstep at all9 scales, not objective plateau; nominal100/200 endpoints are identical carried terminal designs, not independent improvements. Terminal p decreases3/3, meanDeltaP−.015743/median−.017146; no negative designs. All endpoint outcomes retained. Primary verified CSV/design/freeze hashes and final rejection traces. Completion effectsSHA a1fe2dc45c11c1c48218dcfa291eb8210e6ab7b6c2b78a796f882c81aa5efa21. One seed/three development networks; no claim beyond pilot.

### Autonomous exhaustive-group editing — declared 2026-11-04

`ae40_highp_autonomous_exhaust_v1`: user explicitly requests the earlier GT exhausted-group optimizer with predicted motion. Same node_low IDs85/107/115, fresh original frame0 only; frozen AE40/source seed123 and matching deltaMLP64, calibrated low-p objective through autonomous50-step trajectory/live edited reference context. Match `ae40_matched_inter_exhaust_v1` optimizer: initial topceil5% by autonomous mean-frame gradient norms; hold group while recomputing gradients, retire on blocked geometry/ML, zero gradient, or five consecutive small accepted gains using original threshold; rerank remaining movable nodes excluding retired nodes and preserve accumulated edits. Same .01meanrest increment/eight halvings/Qnonincrease tolerance/geometry/fixedK,1000attemptcap; freeze step40 andterminal for all3 before physics. Six guided designs plus3originals, paired original seeds,51-frame geometry audit and physicalOLS10–50; compare existing GT top endpoints on sameIDs descriptively. No random superiority claim; no target future frames in proposed optimizer, no new training/notebook. Submission pending.

Launched2026-11-04: node85/107/115 stages4866332/4866333/4866334 confirmed running; freeze4866336, physics4866337–4866339, collector4866340 (zeus-master). Same4CPU16GBshared stages,24h; all6endpoint+3original designs frozen before physics. Primary reviewed algorithm against GT exhaustion and verified302snapshotfiles; protocolSHAe4944ab43c419d7882dd32d3bf848bbbe0e46c28ac344bfe6391718a61c8cd08; sourceSHA1b44fa8f6e7184afa90378ebf703aebcba2d9cc65db429ae30dfaacfc7d5f0e5. Initial SSH transport error reconciled before retry, ledger retains attempts. Existing gradient/parity checks reused; physical results pending.

Completed autonomous exhaustion: 9/9 physical designs valid, all51frames geometry checked. Terminal node85 original .350969 to .224714 (GT-guided .262033);107 .373107 to .243973 (GT .320572);115 .365050 to .243377 (GT .291733). Mean physical reduction .125687 vs .071596 GT on same3 originals. All3 lowerp and outperform descriptiveGT terminal; none negative. All groups exhausted at696/909/908 attempts, moving85/117/73 distinctnodes. Frame0-only audit verified3/3; primary checked completion/CSV/design/freeze hashes and retirement traces. EffectsSHA dc05fda660e554e070f64e8606cf9f0d4522ac1fae636180f45e4cc01c5d2dc7. Three development networks, one model/thermal seed; no broad reliability or random-superiority claim.

### Autonomous single-node continuation — declared 2026-11-04

`ae40_highp_autonomous_coordinate_v1`: user asks to push further; all edits remain between-trajectory low-p direction, not within-trajectory. Continue all three predeclared autonomous-exhaustion terminal ML iterates, IDs85/107/115, without choosing starts using physics. Same frozen frame0-only AE40+propagator objective/directions/constraints/fixedK. Change optimizer to existing coordinate-continuation rule: rank all movable nodes each sweep by autonomous per-frame gradient norms; recompute full gradient per node, try individual negative-gradient .01meanrest step/eight halvings; on full-direction failure try x-only/y-only partial gradients and choose lower-Q feasible candidate (x tie). No permanently retired nodes. Max20sweeps/3000nodeattempts; stop no accepted full sweep or two gains <=max(1e-10,1e-6*abs(startQ)); endpoints sweep5/terminal. Frozen six designs verified in LAMMPS only after selection; paired original thermal seeds/51frames/physicalOLS10–50/full geometry checks, compare every endpoint against parentterminal andoriginal. This is an optimizer change, not a budget-only comparison; three development networks/one seed/no random superiority claim. Submission pending.

Launched2026-11-04: stages85/107/1154866470/4866471/4866472 running; freeze4866473, physical4866474–4866476, collector4866477 held on dependencies (zeus-master). Three predeclared parentterminal rawMLstarts; modelQ parity checked in production. Primary reviewed302sourcefiles, protocolSHA6510c093f998577cbac16f1dad1937e6748c7a1c39ce87990662f0ee4c844466, snapshotSHAf063c85c37a1f2a7e70f7a5df4bdffcada8835dbf8db3ddf7c83b38d52210b54. Stage4CPU16GB48hshared; six continuations plus3originals allfrozenbeforephysics. No newtraining/no targetfutureobservations; results pending.

### Autonomous within-ranking and joint-edit comparison — declared 2026-11-04

`ae40_autonomous_within_joint_v1`: user authorizes three arms on pristine node_low IDs85/107/115: between node selection/movement; within-path node importance with between-objective movement; between-objective joint positions/stiffness. Same frozen AE40 seed123/propagator, frame0 only, autonomous50steps, frozen calibration IDs60–79 low-p direction at1/5/10/20/50. Within importance uses gradients of (z_t−z0) projected onto frozen untouched autonomous local tangents normalize(z_t−z_t−1), averaged per-frame gradient norms; tangent signs never define the optimization target. All arms use previous group-exhaustion node optimizer1000attemptcap/.01meanrest/eight halvings/originalgeometry; baseline between checked against completedexhaust trajectory. Joint adds one independent unique-physical-spring gradient step after each node attempt, max .001meanK perstep/eight halvings/strict Q improvement; bounds max(.5K0,K0−.2meanK) to K0+.2meanK, independent of length. Node retirement follows node proposal, unaffected by K-only acceptance; ranking afterward uses edited K. All groups retired or1000attempts terminate; fixed boundary nodes, rest lengths updated. Equal node budgets; joint has additional stiffness degrees/budget and is not total-budget-matched. Freeze all9terminaldesigns+3originals before paired-seedLAMMPS51frames/OLS10–50/fulltrajectorygeometry. Reporteveryarm/failure, no physics feedback, no random superiority/general reliability claim. New stiffness route needs zeroK parity/directed-edge mapping and node/K finite-difference check; no newtraining/notebook. Submission pending.

Launched2026-11-04: stagejobs IDs85/107/1154866621/4866622/4866623 running; freeze4866624, physical4866625–4866627, collector4866629 held on dependencies (zeus-master). Three arms/network,9edited+3original finalphysics. Primary reviewed303sourcefiles; protocolSHA49b6f5537c6e378fbd6ead8860946e8330f9923315b327c8305fc2eb14db896e; snapshotSHA1e0caf15b251aef072966661e727c38bb73af565f2d7f29e08955ce297570403. NewKroute ID85 probe: zeroK rollout parity0; node derivative−.039004693728 vs numerical−.039004694501, springK−.016729412592 vs−.016729412585,399physicalsprings/frame0only. Productionbetweenarm checks exactparentexhaust vector/Q/attempt parity. Results pending; nodebudgetmatchedjointadditionalKbudgetexplicit.

Completed three-arm comparison: all12/12 physical conditions valid/all51geometryframes. Terminal p node85 between .224714,within-rank .221558,joint .226877;107 .243973/.278606/.218109;115 .243377/.221070/.202038. Mean reductions vsoriginal: between .125687,within-rank .122631,joint .147367. Within-ranking helps2/3 but slightly worse mean; joint helps2/3 and larger mean reduction, with extra stiffness budget (max .2meanK reached eachnetwork). None negative; no statistical/general-reliability claim from3developmentnetworks/one seed. EffectsSHA1b356f2b3c8d7b3b1ca0aa45b02edffa099b4062ef0b09ecb49912e4f5c09c4e; primary verifiedCSV/freeze/design hashes andvalidity.

Completed autonomous coordinate continuation: all9/9 physical conditions valid/all51geometryframes; all3 reach20sweepcap (not plateau). Original/parentterminal/newterminal p:85 .350969/.224714/.129534;107 .373107/.243973/.131936;115 .365050/.243377/.165718. Mean totalreduction .220646, additional .094959 beyondparent; all3lower none negative. Sweeps5 physicalp .201679/.218402/.228982. Larger cumulativebudget and differentoptimizer; not budgetmatchedthree-armcomparison. EffectsSHAd12fef0f2359ea4c5b5a5552d191067bdecb153b2e025c87ebdc297a5b7a7fa3; primary verifiedCSV/freeze/designhashes andvalidity.

### Further autonomous coordinate passes — declared 2026-11-04

`ae40_highp_autonomous_coordinate_more_v1`: user requests further continuation and original/final visuals. Continue all three predeclared terminal20-sweep ML iterates from coordinate_v1 (node85/107/115), no physical winner/start selection. Same frozen AE40+prop/frame0-only between-direction objective, model/geometry/Kfixed rules, single-node/axis-fallback optimizer. Additional40sweeps/max6000nodeattempts, endpoints additional20/40 (total40/60 coordinate passes); same noaccepted-sweep/twosmallgain-sweeps stop with later endpoints carried ifneeded. Pin parentrawdelta/stage/design/freeze and validate initial modelQ. All6newendpoints+3originals frozen before paired-seedLAMMPS51frames/OLS10–50/fullgeometryaudit. Reportall versusparent/original, no simulatorfeedback, no newtraining/notebook. Figures of originals and completed20-pass terminaldesigns are requested separately, showing reference configurations and unamplified node movements. Submission pending.

Launched furthercoordinate passes2026-11-04: IDs85/107/115 jobs4866890/4866891/4866892 running; freeze4866893, physical4866894–4866896, collector4866897 helddependencies. ProtocolSHAaa8b2788a8a96b35045b0968ef0dd57f9a375deadde600b4c1b098739c0139f3; snapshotSHA0588769cab337ed9701a21eba9230b27566a4050690a18a6b7c2b6a7d4a8b77f,307files verified; unrelated activeplothelper excluded. Requested original/reference-terminal/overlay figure saved and visuallyreviewed at ae40_highp_autonomous_coordinate_v1/visualizations/original_vs_terminal.png; sourcesCSV pins all6networkhashes, pairedtopology, physicalvalidp labels. Futurephysical results pending.

Interim furthercoordinate continuation: all3optimizations finished40additional sweeps atcap (nodeattempts3600/4960/2920); all9LAMMPS runs returned valid measurement results. Original/total40/total60 p:85 .350969/.080778/.060067;107 .373107/.060751/.042585;115 .365050/.093758/.058098. Primary verified globalfreeze andall9 inputnetwork/script hashes. Collector full-trajectory geometry verification not yet completed; these are preliminary physical scores, not final audited validity.

Furthercoordinate collection completed: all9/9 physical AND geometry valid,51/51frames each. Finaltotal60 p85 .060067,107 .042585,115 .058098; allpositive. Priorinterim validity nowconfirmed. Primary verifiedcompletion/CSV/freeze hashes; effectsSHAe7f746471762e617d5b00f4c82d858965ec960af4d2fe3f7e7a5dbf5b67b4574.

### Autonomous continuation toward negative response — declared2026-11-04

`ae40_highp_autonomous_coordinate_120_v1`: userrequests furthercontinuation to test negativep. Same3IDs85/107/115, all predeterminedrawMLsweep60 iterates from coordinate_more_v1; no physics-based startselection. SamefrozenAE40+propagator/betweenQ/frame0only/independentnode-axisfallback/geometry/Kfixed. Additional60sweeps/max9000nodeattempts, predeclaredadditional20/60endpoints(total80/120), same noacceptedfullsweep or twosmallgain stopping; carryendpoint ifearlystop. Pin parentartifacts and validateinitialQ. Freezeall6newdesigns+3originals before LAMMPS, samepairedseed/51frames/OLS10–50/fullgeometryaudit, reportallnegativeconversions andfailures. No training/notebook/physicsfeedback. Submissionpending.

Launched 2026-11-04: coordinate_120_v1 optimization jobs 4868048/4868049/4868050 (IDs 85/107/115) running; freeze 4868052, physical 4868053–4868055, collector 4868056 held on dependencies, all verified in mendels_q. Primary reviewed 312 snapshot files and unchanged helper/constraints. Protocol SHA ddf2992a987a65551b65753e51ec91147f8d8fc9a008c7486f79544dceb8bb5a; snapshot SHA 82dcd6624c0ccb9919cf8d97e867a5a461ad5ad78ed1b67e71fbb598c0822baf. Results pending.

Completed 2026-11-05: ae40_highp_autonomous_coordinate_120_v1, all 9/9 physical and geometry conditions valid (51/51 frames each). IDs85/107/115 at80 passes p=.047703/.033498/.039573; at120 p=.041939/.030731/.026917. All three reached120-pass cap; none negative. Further reduction with diminishing improvement, not evidence of guaranteed negative conversion. Primary verified completion/CSV/design/freeze hashes; effects SHA0985d39738fe4f3745ac131aa7bdfa22f274b0eee895f4ced130c0b9a26c9109.

### Autonomous objective and coordinated-node comparison — declared 2026-11-05

`ae40_autonomous_improvements_v1`: four arms on pristine node_low IDs85/107/115: fixed between-direction single-node baseline; decoded autonomous boundary p OLS10–50 single-node; fixed direction with coordinated rank groups of five; local calibration direction single-node. Same frozen AE40/propagator/frame0-only, fixed K/rest-length updates and geometry. Up to20 sweeps/3000 attempted node slots each; group attempts cost group size, report compute separately. Local direction refreshed only between sweeps from nearest5 in each median-split calibration half (IDs60–79), frozen within acceptance comparisons. Direct p uses canonical decoder inversion, physical side strain slopes and invalid-axial rejection. Freeze all12 terminal designs+3originals before paired LAMMPS51frames/full geometry, no simulator feedback. New decoded gradient and canonical inversion checks required before launch. Implementation pending; no new training or notebook.

Launched 2026-11-05: all12 optimization stages scheduler-confirmed running: ID85 baseline/direct/group/local4870134–4870137; ID1074870138/4870139/4870141/4870142; ID1154870143–4870146. Global freeze4870147, physics4870148–4870150, collector4870151 dependency-held. Four CPUs/16GB per optimization. Focused audit4870118 passed after4870113 failed only in graph-deepcopy audit harness: decoder normalized error2.96e-8, direct gradient relative FD error1.67e-7, local score parity0, valid original predictions3/3. Primary verified315sourcefiles. Protocol SHA85a84de7923374ebedd790a3b79af72096a4738afc3a23de3daa92781b484a79; snapshot SHAb909b021b3f983dce02f021232c56bebda7b799ff2e8c0a875ded0e3068b5ad7. Physical results pending.

Completed ae40_autonomous_improvements_v1: all15/15 conditions valid,51/51 geometry frames each. LAMMPS p IDs85/107/115: baseline .273424/.324809/.320972; direct_p .272692/.318933/.325019; group5 .273370/.324892/.321033; local_direction .273837/.319256/.316460. Original .350969/.373107/.365050. No negatives; modest differences, direct p improves2/3 but predictions substantially underestimate physical p. Pristine20-pass comparison, not continuation of120-pass designs. Primary verified completion/CSV/design/freeze hashes; effects SHA3d35418683880581384e5a62b7b7c0e15bb7c642d4d8eba0eaebaa10d3889caf.

### Individual-node then stiffness updates — declared 2026-11-05

`ae40_coordinate_joint_v1`: user asks alternating individual-node and independent spring-stiffness gradients. Same pristine node_low85/107/115, frozenAE40+prop frame0betweenQ,20sweeps/3000nodeattempt cap; compare completed matched nodes-only baseline from improvements_v1 (pin exact artifacts) to new node_then_K. Reuse audited uniquephysicalK mapping/route from autonomous_within_joint_v1; after each node attempt recompute K gradient, additive max .001meanK,8halvings, original K bounds max(.5K0,K0-.2meanK)..K0+.2meanK. Position/rest lengths update together; K independent, no1/length tie. Joint has additional K update budget. Preserve geometry, globalfreeze6designs+3originals before final paired51frame LAMMPS OLS10–50/allframegeometry. No training/notebook; implementation pending.

Launched coordinate_joint_v1: stage jobs4870584/4870585/4870586 for85/107/115 scheduler-confirmed running; globalfreeze4870587, physical4870588–4870590, collector4870591 dependencyheld. Primary verified319snapshotfiles, compile/import checks passed; reused pinned prior node/K FD audit and embedded zeroK/original/finalbaselineQ parity. Protocol SHA3719b058b4ad91321c14e9d6a2210695f2e0f04f397336453f67e6760629bfb7; snapshot SHAee271501a2b01be1c0e405f9a58a789ca6a7f8f4390a5dd076fa33957644e959. Results pending.

Completed coordinate_joint_v1: all9/9 physical+geometry valid,51/51frames. Nodes-only versus node_then_K LAMMPS p IDs85 .273424→.271102,107 .324809→.319729,115 .320972→.320923. Improvements .002322/.005080/.000049; none negative, joint extra K budget yields only small gains. All20sweeps completed. Joint predicted p not evaluated (blank fields, not model failure). Primary verified CSV/design/freeze hashes; effects SHA16bc0a119714f007bcd21e317887c974fb3ec12706e52da7d6f96befc807725f.

### Long matched node/stiffness continuation — declared 2026-11-05

`ae40_coordinate_joint_long_v1`: user corrects short-budget experiment. Continue ALL3 predetermined rawMLsweep120 terminal states of coordinate_120_v1 (IDs85/107/115), two new arms nodes_only/node_then_K, identical frozen model/Q and original-relative geometry. No simulator-selected winner; exploratory continuation after prior verification.120 additional sweeps/max18000nodeattempts perarm, endpoints additional60/120(total180/240); carryearlystop. Same coordinatejoint updates and independent boundedK; Kextra budget explicit. Pin rawparentdelta/Q and artifacts. Freezeall12editedendpoints+3pristinecontrols before paired51frameLAMMPS OLS10–50/fullgeometry, reportevery outcome. No20pass restart, no training/notebook. Implementation pending.

Launched long joint continuation: six stages4871141–4871146 scheduler-confirmed running (85nodes/joint,107nodes/joint,115nodes/joint). Freeze4871147, physics4871148–4871150, collector4871151 dependencyheld. Compile/import passed; reused checked coordinate/K helper, runtime parentQ/zeroK parity guards. Protocol SHAfae3e6aac16ec4615de8240cc4f51258b29083abdb452b74fe9e47105f89c41b; snapshot SHAa2e21437309e3abe0bcf46ec5cb07a12d20e347a6709ac2d460b32f3b3bd1137. Sol implementation hit modelcapacity; primary completed reviewed launch files. Results pending.

Completed 2026-11-06 coordinate_joint_long_v1: all15/15 physical+geometry valid,51/51frames. Final nodes_only/node_then_K p IDs85 .036153/.031103,107 .031937/.034615,115 .027588/.018663. At180 passes .039439/.032846,.030778/.033573,.026653/.018001 respectively. Joint improves2/3 overmatchednodes-only, none negative, response no longer monotonically improves with furtherpasses. Node107nodes-only stopped234passes (carried final240endpoint); otherfinals240. Primary verified completion/CSV/design/freeze hashes; effects SHA2c628ba393555991e2eea07a5f02c10d610ddb5d61a6f2661ab824d6acefa1fe.

Stall audit: stall_diagnosis.json records last20 sweeps first-failure counts/Q/bound saturation pinned to stageSHA. Almost all nodeproposals blocked entirely by geometry; model_length gate enforces25–175%original edge length and runs before planarity. Joint K atbounds364/399,530/556,304/336. Both geometry-limited search and imperfect objective-response alignment: joint107 Q−.934940→−.938794 while physicalp .033573→.034615 (180→240); joint115 Q−.948226→−.952537 whilep .018001→.018663. No claim that relaxing bounds guarantees negativep; no experiment/constraint changed.

### Zero-stiffness long continuation — declared 2026-11-06

`ae40_coordinate_joint_zero_v1`: user requests exactzeroK allowed, same3 predetermined raw120pass ML starts85/107/115 from coordinate_120_v1. Jointonly120additional sweeps/18000nodeattempts endpoints180/240; lowerK=0, upperK0+.2meanK unchanged; all original geometry checks incl zeroKedges retained. Same additive .001meanK step and frozen model/Q. Reuse completed long_v1 nodes-only/boundedK as pinned comparisons, no duplicateoptimization. Scoped exporter needed because historical exporter rejects below.5K0; test exactzero parseback and graphcopy representation. Freeze6edited+3originals before paired51frameLAMMPS OLS10–50/fullgeometry, all outcomes. Implementationpending.

Launched zero-floor study: stages85/107/1154874588/4874589/4874590 schedulerconfirmedrunning; freeze4874591, physics4874592–4874594, collector4874595 dependencyheld. Primary verified327sourcefiles; protocol SHA1e790d3b7cd2099d725b43699d3e47f2b00a6ce6862a6fb9a9d1b192f5aea29c; snapshot SHAe98bef5f8a1becea79f58588be28f5851b1e7b8a5290b5e3a773daac7336c870. Exactzero exportaudit passed, topology/rest unchanged; oldadditive graphK residual3.8275e-7 corrected with scoped absolutephysicalK assignment, oldparentQparity plusnewroute drift<=1e-5 checked at runtime. Priorhistoricalfiles unchanged. Newendpoints pending.

### Geometry-check speed audit — 2026-11-06

User requests cheaper repeatedgeometry without relaxing checks. New isolated fast_geometry module; no edits to running frozen dependencies. Benchmark IDs85/107/115 realistic early/mid/late recorded proposals (160 each) plus targeted invalid and threshold cases; exact bool+reason parity vs existing feasible, five warmed timing repetitions. Cache original scales/pairs/lengths and avoidunused graphclones; retain originaldtype/checkorder/periodiccontinuouspath constraints. No modeltraining/LAMMPS or currentjobrestart. Implementationpending.

Geometry speed audit complete: cache-only v1 job4874639 matched516/516 decisions/reasons, median32.53→29.05s (1.120x). Booleanplanarity earlyexit v2 job4874660 matched516/516 plus2 endpoint-valid sweptcrossingcontrols; fivewarm480-proposal replay median52.94→42.62s (1.242x,19.5%less geometrytime). Per-ID speedups~1.20x/1.25x/1.24x. Absolute timings acrossjobs reflect sharedload; rely pairedwithinjobratios. New src/lss/engineering/fast_geometry.py caches reference scales/pairs/lengths, avoidsgraphclones, shortcircuits alreadyfailedplanarity; checks/order/dtype preserved. Primary verified204v2 sourcehashes; resultSHA6f65b9b5106b55241d8c5cdb050ce961ab3d6ba90518fd43f6c6d4a3ce72efeb. Reusable checker ready for nextstudy, currentzeroKjobs andfrozenhistoricaldependencies untouched. No wholeoptimizer speedup claimed.

### Incremental geometry audit — declared 2026-11-06

User authorizes affected-spring optimization. New isolated incremental_geometry.py: certify previousgeometry once, exact copiedstatecache (no implicitcommit), recheck changedmodel/physicalnodes and affectededges againstallotheredges/periodicimages for bothoriginalpath andincrementalpath, reuse certified unchangedpairs. Unknowninvalidprevious usesfullchecker forparity. Preservegateorder/rounding. Comparefull/v2/incremental on recordedcases/adversarial rollback/periodic/swept crossings; time sequentialtracewindows including backtracking, initializationseparate. No activezeroKjob changes. Implementationpending.

Incremental checker implemented; focused checks passed (12 recorded ID85 proposals and 6 cache/rollback/periodic cases, plus synthetic swept crossings). Full parity and sequential timing audit running as job 4874719, mendels_q, 4 CPU/8 GB shared. Protocol SHA 1d395fbc85b0f749c48ba18c02ef0c3612935f3cd0ea082e2e13ba79f17b564d; source snapshot SHA 5e33e9d8caea375642e206cd96962aed3ca8ddac6c23f37ab55460de6156df4d. Speedup pending; current optimization jobs unchanged.

Incremental geometry audit completed: first job 4874719 failed before timings on an omitted axis-trial key; preserved failure. Replay-only retry 4874725 passed 6,823/6,823 exact decisions and first reasons plus three swept/path adversaries, with exact trace replay. Five paired sequential passes: median baseline 182.53 s, fast-v2 81.31 s, incremental 12.43 s (14.69x original; 6.54x v2). Initialization separately 0.32–1.06 s per network; two full previous-state certifications per network. Primary verified frozen retry snapshot hashes. Result SHA bc39916de148c6cfe09ec0ffc1906251b6876330379db2c8b9715f0e6ad7a7a1. These are geometry-only timings on recorded near-limit optimization traces, not whole-optimizer speedups. Running optimization dependencies unchanged.

### Fast zero-stiffness continuation — declared 2026-11-06

User authorizes optimization with validated affected-spring checks. Planned ae40_coordinate_joint_zero_fast_v1: continue ALL predeclared IDs85/107/115 from zero-floor ML terminal240 states (raw node AND stiffness edits), another120 sweeps/max18000 node attempts, endpoints300/360. Same frozen AE/propagator, response-calibrated between-path Q, frame0-only input, original-relative geometry, zero K floor and K0+.2meanK ceiling. Incremental checker only changes feasibility evaluation cost; final/export geometry checked in full. Wait for pending parent107 stage, never use parent physical scores to select starts. Freeze all six endpoints before final LAMMPS; preserve originals and all outcomes. Implementation pending.

Fast zero-floor continuation submitted: parent-input freeze4874962 waits for parent107 stage4874589; optimization85/107/115 jobs4874963/4874964/4874965 dependency-held, then final freeze4874966, physics4874967–4874969, collector4874970. All mendels_q shared; stage4CPU16GB. Primary verified336 source files; protocol SHA0525f1d17567fda7d176b7db97f7749ab487b7692a0e4b643c44c08887724289, snapshot SHAbddb39f2735ed2b443fde7a44ae0df73a8fd9576d30d7ced9d314adebdb06700. Raw parent position and stiffness edits retained; all3 starts fixed before physical results. Outcomes pending.

### Direct-GNN tuning — declared 2026-11-06

User requests due diligence before latent-versus-GNN claim. Planned paper_gnn_tuning_v1: same120 training networks (IDs0–59/family),500frames,old0.01–6Kdata; validation40/source IDs60–99, three observed frames, h200 physical boundary strain-time OLS exactly baseline. No max2K/test response selection. Seed123 screen: H8 acceleration64x4 at LR1e-4/3e-4/3e-5, H8 acceleration128x4/64x8/32x2 at1e-4, H1 acceleration128x4 at1e-4, H8 velocity64x4 at1e-4; reuse frozen H1acc64x4 baseline. H8 fully autonomous differentiable position errors, equal graph/horizon weights, train-only target-component scales; H1 preserves old acceleration loss. Same LayerNorm/input normalization and original physical edges/box convention. Effectivebatch64, microbatch2 forH8; Adam/wd1e-5/clip1/max200epochs, no matched-update cap; response validation every2epochs, strictmean-sourceR² improvement1e-4,patience20,earliesttie,all40/source valid required. Top2 configurations including baseline by seed123 validation repeated456/786, final configuration by three-seed validationmean; ties fewerparameters then frozenconfigorder. Freeze selection before max2K three-thermal-run evaluation; previously viewed test is reused comparative evidence, not pristine confirmation. Output target velocity versus acceleration is explicit ablation. Baseline audit: local loss improves while rollout unstable; no new normalizationbug identified, fixedbox remains declared approximation. Implementation/resource check pending; no notebook/manuscript changes.

GNN tuning screening submitted: bounded H8 gradient/resource check4875584 running; eight seed123 fits4875585–4875592 dependency-held afterok, in frozenconfigorder. All8CPU16GB sharedmendels_q; fits72h with optimizer/RNG/cursor resume. Primary reviewed13newfrozenfiles plus pinned historical code/cache manifest: protocol SHA969ab32c10a2d859d05d75cc41de317b3f8ec48a3e254d6e3127720b7d18f150; snapshot SHA45fdccb4a462219b9f1f22a31885529b1ff9f5bfa78d7cbe8c6f6a05c8ca9ef8. No final/transfer selection; top2 repeat phase awaits completed validation screen. Baseline786repeat supported; missing repeats block finalranking. Training/results pending.

GNN preflight4875584 passed: exactH1 loss, no futuretruth in autonomous inputs, late-to-first gradient nonzero; H8 micro2 width128d4/depth64d8 peak1.151/1.203GB,0.407/0.344s. All8 screening jobs4875585–4875592 scheduler-confirmed running. No performance outcomes yet.

GNN tuning progress: H1acc128d4 seed123 job4875591 completed at epoch52, selectedepoch32; old0.01–6K h200 validation R² node .490308/stiffness .109269,40/40 each, mean .299789. Seven H8 runs4875585–4875590/4875592 still running, epochs6–27; best interim H8velocity64d4 node .256987/stiffness .087306,40/40 each at epoch10. No max2K transfer evaluated, no finalist selection until complete screen. These are single-seed response-selected validation scores.

### GNN tuning: consolidated interim results and paper decision

Validation snapshot: `notebooks/results/paper_gnn_tuning_v1/progress/20261107T063826Z/validation_summary.csv` (input/output hashes in adjacent receipt). Seed123, h200 on old0.01–6K validation IDs60–99/source; 40/40 valid per listed source. Completed runs and interim checkpoints distinguished.

| Configuration | Complete | Selected epoch so far | Node R² | Stiffness R² |
| --- | --- | --- | --- | --- |
| h1_acc_w128_d4_lr1e4 | Yes | 32 | 0.490 | 0.109 |
| h8_acc_w128_d4_lr1e4 | No | 6 | 0.217 | -0.234 |
| h8_acc_w32_d2_lr1e4 | No | 12 | 0.216 | -0.097 |
| h8_acc_w64_d4_lr1e4 | No | 12 | -0.121 | 0.098 |
| h8_acc_w64_d4_lr3e4 | No | 8 | 0.285 | -0.381 |
| h8_acc_w64_d4_lr3e5 | No | 4 | 0.096 | -1.468 |
| h8_acc_w64_d8_lr1e4 | No | 6 | 0.401 | -0.428 |
| h8_vel_w64_d4_lr1e4 | No | 10 | 0.257 | 0.087 |

User confirms: replace original GNN in the main paper comparison with the best tuned configuration, selected by the frozen validation/seed-repeat protocol, after matched max2K thermal3 evaluation. Keep original evidence, do not substitute interim validation scores for test results. Manuscript numbers remain unchanged until that evaluation is complete.

GNN tuning progress: two completed (H1acc128d4 epoch52; H8acc32d2 epoch32), six still running. New leading seed123 validation checkpoint H8acc64d4 LR3e-4 epoch16: node R² .478424, stiffness .333480, mean .405952 (40/40 each). H8velocity epoch16: .402806/.250461, mean .326634. This surpasses completed H1wide mean .299789 on the same old0.01–6K h200 validation; no max2K/test result or finalist selection yet.

### GNN rollout stability follow-up — declared

User asks to review and iterate. Existing screen still runs (two completed,sixactive); no test results used. LeadingH8acc64d4 LR3e-4 epoch16 validates .478424node/.333480stiffness,40/40 each. Median predicted/true fitted axialspan1.442/1.395; transverse-span R² .600/.356. Latercheckpoint response deteriorates despite falling trainingloss; this supports stability tests rather than declaring capacity insufficient.

Planned paper_gnn_stability_v1: three freshseed123 variants at width64/depth4/LR3e-4: H16 clean; H8 historynoise0.1; H8 historynoise0.3. Train-only velocitycomponentSD sets Gaussianincrement amplitudes; initialthreehistory offsets[0,eta1,eta1+eta2], independent nodes/axes, unchangedreference and cleanfuturepositiontargets; no teacherforcing afterprefix. Sameaccelerationmodel, graph/horizon-average positionloss/accstd, oldtrain0–59/source500frames andval60–99/source, response-informed h200selection every2epochs/patience20/max200, no updatecap. Microbatch8/effective64 after actualH16memory/gradientcheck. Preserve original8runningconfigs. Amend validation-only screening to union of original8,new3,and reusedbaseline before top2 repeats456/786 and finalthree-seed selection. Max2K evaluation only afterselection; retain reused-test disclosure. Implementation pending.

Stability follow-up submitted: preflight4877906 running; H16clean4877907,H8noise0.1 4877908,H8noise0.3 4877909 heldafterok;8CPU16GBsharedmendels_q,72hfits. Primary verified14frozenfiles; protocol SHA201a8b927d8e3a69549deb406e7529a7f71319d2b9a66dad7ad1b6bb631a2031,snapshot SHA732c2389de7af60db14f6246d973a8fa3c1de8765a48d8906ec308cdc2b2a35a. Corrected diagnostic.json SHA3aaa2487efc64d7aedabe9bffd99cb9d630032d9e7b601e2d3f4ad8b2d1abac1: replacing predicted transverse span with GT recovers pR² .855/.909 versus .550/.351 replacing axial only; transverse error is larger in this diagnostic, despite axialdrift. Diagnostic substitutions are not predictions or model scores. Oldrunsunchanged; new3+old8+baseline union uses validationonly top2 then3seedselection before any transfer.

Stability preflight4877906 passed, H16micro8 backward1.625s/1.96GiBpeak, finite nonzeroH16/noisyH8 gradients and unchanged cleanposition tensors. Jobs4877907–4877909 scheduler-confirmed running. No accuracy results yet.

GNN review snapshot `notebooks/results/paper_gnn_stability_v1/progress/20261108T044732Z/summary.csv`:2/11 complete,9running,no detected failures. Leading H8acc64d4 LR3e-4 improves at epoch28 to node .5427/stiffness .3178,mean .430256,40/40 each. New H16clean epoch4 .3874/.1980; H8noise.1 selectedepoch6 .3403/.2973; H8noise.3 epoch6 .3877/.2061. Interimold0.01–6Kvalidation only,seed123. Decision: no more variants justified yet; finish declared early stopping, then uniontop2 repeats before frozen max2K comparison.

GNN review2026-11-10:7/11 fits completed byearlystopping. H16 clean stillrunning4877907,lastval34,best18 node .6021/stiff .3108(mean .456448); completedH8noise.1 best26 .5672/.3353(mean .451216); completedH8noise.3 best20 .4749/.3414; all40/40source,seed123,old0.01–6Kvalidation h200. OriginalH8lr3e-5/width128/depth8 jobs4875587/4875588/4875589 ended exit−29 at72h, not selectionfailures; resumable states retained,lastval46/26/30. Resume samefrozenrecipe authorized, separateledger preserves originalreceipt hashes. No finalists/testselection yet.

Walltime continuations submitted from verified unfinished optimizer/RNG/cursor checkpoints: LR3e-5 4897672 (epoch48/cursor8640), width128 4897673 (epoch28/cursor22720), depth8 4897674 (epoch31/cursor33664). Same frozen scripts/configs; original jobs F/−29/no live duplicate; original jobledger unchanged. Separate paper_gnn_tuning_v1/resume_ledger.json pins checkpoint and source hashes.

### Interim tuned-GNN transfer — requested 2026-11-12

User requests evaluating completed models without waiting for two remaining screening fits. Evaluate frozen seed123 H16clean64d4LR3e-4 (selected epoch18) and H8historynoise0.1 (epoch26), both selected on old0.01–6K validation only. Reuse max2K thermal3 original IDs60–99/source (40 development-transfer identities) and archive IDs200–229/source (30 previously evaluated held-out structures), reported separately. Three observed frames, autonomous h100/150/200; average three GT/pred physical strain curves before unchanged boundary strain-time OLS. No retraining or use of these scores for screen/finalist/checkpoint selection. This is an interim single-seed comparison, not the final three-seed paper replacement. Freeze checkpoint/input/code hashes before evaluation. Implementation and submission in progress; manuscript unchanged.

Interim transfer launched: H16clean4902574 and H8noise.1 4902575,8CPU16GBsharedmendels_q. Both logs confirm inference and archived-GT parity through node IDs60–61,3/3 replicas each. Prior launches4902569/4902570 failed before inference on active/frozen lss import collision; preserved code_v1 and failure logs. Retry code_v2 isolates GNN helpers after frozen dependency verification; compatibility check passed, no model/recipe changes. Freeze receipt SHA572a9d4ad2e12faafb376248e00f5384c9a141088a5a7a2eda5e5283860484d9; job_ledger_v2.json records jobs. Evaluation includes original40 and reused held-out30 per family separately,temperature retained, reserved IDs100–199 untouched. Results pending; no notebook/manuscript changes.

Completed 2026-11-12 interim tuned-GNN transfer: jobs4902574/4902575 finished in536/637s. Frozen seed123 h200 max2K thermal3 R², node/stiffness: H16clean existing40 .731299/.816712 (40/40 each), archive30 .767784/.712895 (30/30 each); H8noise.1 existing40 .739826/.536273, archive30 .882087/.450445 (all valid likewise). All three replicas complete for every network; archived GT parity max9.98e-17. Primary verified output hashes. These single-seed results substantially improve the prior direct-GNN comparison; no blanket stiffness superiority claim for latent model justified from old baseline. Existing40 is development transfer, archive30 previously inspected held-out structures; no transfer-based selection, seed-repeat validation protocol unchanged. Results in paper_gnn_interim_transfer_v1/<config>/source_horizon_summary.csv; manuscript awaiting final selection and repeats.

### Extra GNN seeds and inference timing — requested 2026-11-12

User requests fair training-seed comparison and full inference timing, then authorizes V100 use to accelerate repeats. Prepare H16clean and H8noise.1 seeds456/786 with unchanged training/validation/selection recipe; seed123 exists. These are leading validation configurations so far, not transfer-selected winners. GPU port must preserve float32 losses/effectivebatch and record hardware/numerical differences, with bounded CPU/GPU loss/gradient/rollout and timing audit before training. Original CPU jobs untouched. Shared gpu_v100_q has no group ACL; current venv torch2.8.0+cu128 needs on-node compatibility verification. No H100 queue found. Separate same-host inference benchmark planned: tuned GNNs versus H8latent, three observed frames to200, all future positions decoded; total includes encoding/static context/propagation/decoding, disk/model loading excluded and reported separately, warmups/repeats and matchedthreads. No claim of measured speedup yet. Implementations pending.

CPU inference benchmark submitted4903114 and confirmed running: same shared8CPU host,20 predeclared archive networks (IDs200–209/source),thermalbase904297,5 repeats/method with alternating order,ID210/source warmup. TunedH16/H8noise.1 seed123 versus H8latent123; three observedframes, full201physical positions, encode/staticcontext/propagate/allfuturedecode included. Common record preparation measured separately and included in total; model-only total excludes it. Disk/model load excluded. Warmup latent parity passed and timed loop progressing. Receipt SHA372061d578a1d151c275354ac94798264b115494958e10a64f38300ea7d460f6. GPU repeats will use separate bounded V100 correctness/speed audit before fits; no GPU speedup measured yet.

V100 audit4903135 and afterok-dependent repeats submitted: H16 seeds456/786 jobs4903136/4903137; H8noise.1 seeds456/7864903138/4903139. OneGPU8CPU16GBshared gpu_v100_q each. Protocol SHA8b5892f780610770b40f31565545fd675b6d39011341353ad3aeded0ead63ffb; snapshot SHAcb6678265b4d8940b35800d474106474722f7ee60f8d1d655b087e4849ff94e2. Local cache verification120train80val passed. Prior queued IDs4903127–4903131 cancelled before execution to correct stale protocol-key lookup, originalsnapshot/ledger retained. Audit checks CPU/GPU clean/noisy loss/grad/position parity, physical inversion, memory and measured microbatch speedup; dependent training blocked unless auditpasses. GPU training float32/noAMP/noTF32, native CUDAnoiseRNG, same effectivebatch64/micro8; hardware numerical variation disclosed. No transfer-driven selection. Results pending.

CPU inference timing completed4903114: 20 archive networks ×5 repeats/method, same8CPU host, full201 physical positions from observed3frames. Median total latency H16GNN1.34084s, H8noiseGNN1.33831s, H8latent0.48079s (~2.79x/~2.78x faster by median ratio). Total100-eval times142.805/143.155/54.348s; latent breakdown encoding1.840s,propagation10.069s,decode42.152s,graphprep.204s,inversion.083s. Includes all198future decodes; no disk/model loading. Results paper_inference_speed_v1/cpu_shared8_v1; warmup parity passed. CPU-only measurements, not GPU speed claim.

CPU server migration: alexz@132.68.141.139, project /home/alexz/latent-space-simulators; current≤2K rawdata /home/alexz/lss-data/mini_temperature_200_1500frames_max2K/mixed. Narrow copies completed exit0 (~16GBproject,34GBraw); supplemental125MiB frozen dependencies copied. Historical copied datasets removed only after checksum verification against preserved Zeus originals; final3.3MB partial matched sourceprefix and removed. Existing MetaForge unchanged. User requests extraGNNseeds here; portableCPU setup pending, GPUaudit4903135Q/fits4903136–39H remain unstarted at check.

User identifies RTX5090 on new server and requests GPU execution. Confirmed device NVIDIA GeForceRTX5090,32607MiB,driver570.195.03,torch2.8.0+cu128 sm120 kernel executes. Cancelled unstartedV100audit4903135 and repeats4903136–39 (allF,0CPUtime), no duplicatefits. Portable5090runner under paper_gnn_5090_repeats_v1 uses exactpinned120/80cache, old0.01–6K recipe, same effective64 and validationselection; localpath/cache loader replaces originalrawdata verification without changing frozen artifacts. Audit passed cleanH8/H16/noisyH8 lossrelative<=7.2e-8,positionabs0,gradientrelative<=2.0e-7,physicalinversion; micro8 GPUH8 .034s vsCPU .137s,H16 .069s vsCPU .277s,peak1.10GB. Hardware/source/environment receipts pendingfinalfreeze; microbatch runtime selection and repeatslaunch inprogress.

RTX5090 four-seed worker launched on alexz server,workerPID456097,firstH16s456 trainingPID456112. Order H16s456,H8noise.1s456,H16s786,H8noise.1s786. Confirmed epoch0 validation and firstoptimizerupdate artifacts, GPU67% at spotcheck. Frozen GTscorer parity240values max1.11e-16. Warmup+3repeat timing selected micro64 forboth,effective64unchanged; micro8/chosen64 gradientrelative<1e-7,peakreserved10.3GiB. H16 batchmedian .545→.345s,H8 .270→.165s. FirstactualH16optimizerbatch .459s,peakreserved10.50GB,RSS1.92GB. NoAMP/noTF32,CPUthreads6. RemotePython3.10.19 torch2.8cu128 PyG2.7; packagevariation recorded in launch receipt, pureTorch model/scorer parity checked; not bitwiseCPU-seedreplicates. Allnewtraining artifacts under remote notebooks/results/paper_gnn_5090_repeats_v1,launch/audit receipts mirroredlocally. No validation/testperformance conclusions yet; response selection and estimator unchanged.


RTX5090 H16 clean seed456 completed48epochs; validation-selected epoch28 frozen before transfer (checkpoint SHA f5170777f72db7ae1b27fb06a17d7971ad2066b8a4fb0d2d439e23e5c17778f8). Completed max2K thermal3 evaluation in154s: h200 node/stiffness R² existing40 .807874/.816981 (40/40 each), reused held-out archive30 .876474/.796873 (30/30 each). Same bases904297/104729/224737, observed3frames, average strain curves before p-fit; all420 replicas complete, archivedGT parity max1.40e-14. Held-out30 h100 .873418/.454694, h150 .894055/.666446, all30/30; existing40 stiffness h100 valid39/40 due GT validity. Primary verified metric artifact hashes in paper_gnn_5090_repeats_v1/transfer_h16_clean_s456/completed.json. No transfer-based selection; reserved IDs100–199 untouched. Additional fits remain pending; no manuscript change.

Two-seed model comparison (123/456), max2K thermal3 reused archive30 IDs200–229/source: H16 GNN h100/150/200 mean R² node .788202/.812136/.822129, stiffness .524812/.668939/.754884; H8 latent node .845009/.901265/.923857, stiffness .514993/.663590/.743878. All30/30 per source/horizon/seed. Plot mean±sampleSD, three measured horizons only, saved comparison_two_seeds under paper_gnn_5090_repeats_v1. Same ground-truth parity max1.28e-14. Node mean favors latent; stiffness means similar; no final configuration selection inferred from transfer.

### Five-seed comparison extension — requested 2026-11-12

User requests at least five seeds per model. Predeclare seeds123/456/786/1024/2048 for existing H16clean GNN, H8noise0.1 GNN, and H8 latent propagator. Reuse completed/running seeds; add GNN1024/2048 per configuration and latent786/1024/2048. Preserve old0.01–6K training/validation splits, frozen response-informed selection, then evaluate <=2K thermal3 existing40 and reused held-out30 separately with same estimator. Latent repetitions condition on the same frozen AE; GNN recipes differ in both horizon and historynoise, so not a pure horizon ablation. No reserved-test IDs100–199 or transfer-score selection. Extensions prepared separately from running snapshots; launch receipts pending.

Five-seed extension launched: latent H8 extra786/1024/2048 PBS4903856/4903857/4903858 confirmedrunning, mendels_q shared6CPU8GB, same frozenAE. Code manifest a0f1b799823894b627f8a77e5dd66da8ae60c51e5703a0a07ac435fe11309d19; protocol9901764133462bc348ceb4cd66a689311de160b05f5fd99ed372515a3cd6fb10. Resource override6CPU8GB recorded separately from immutable protocol original8CPU16GB. GNN extra1024/2048 perH16clean/H8noise queued by RTX5090 waiterPID463670; waits original456/786 fits and speedbenchmark rtx5090_v2 completion then GPUidle, polls300s. Calls verifiedparentfit unchanged, evaluates new frozen checkpoints on max2Kthermal3 afterward. queue_receipt.json under paper_five_seed_extension/gnn pins extensionfiles. Priorwaiter463460 stoppedbeforetraining to correct speedcompletionpath; preservedsupersededreceipt. Latent post-fit thermal3 evaluation notyet submitted. No new scores yet.

### Matched training-horizon sweep — declared 2026-11-12

User requests H1/H4/H8/H16 for latent and direct GNN, five seeds123/456/786/1024/2048 each. Forty model/seed cells; reuse exact H8latent and cleanH16GNN cells, schedule30missing fits. Within each model hold architecture, LR, normalization, cleanhistory, loss type and validationselection fixed; only unrollhorizon and validwindow count vary. GNN64x4 LR3e-4 accelerationoutput, autonomous positionloss/accstd includingH1; latent fixed2DAE60 with H8recipe history-attention propagator LR1e-4 futurelatentstate loss/dzstd. FullBPTT allvalid500framewindows, no matched-update budget. Old0.01–6KtrainIDs0–59/source, validation60–99/source; observed3, h200responsevalidation every2epochs, all40valid/source, equal-sourceR² mean, strict1e-4/earliesttie/patience20/max200. Max2Kthermal3 evaluation fixed after selection on reusedexisting40 and held-out30; no reservedIDs100–199 or transferselection. HistoricalH1/H16 reused only if exactrecipe matches; noisyH8GNN stays supplementary. Five latent seeds condition on sameAE. No promise of latent superiority. Launches pending.

Matched horizon sweep submitted: all15latentH1/H4/H16 fits accepted, exactjobs in paper_latent_horizon_sweep_v1/job_ledger.json (4903868–4903884 with gaps),6CPU8GBsharedmendels_q. Primary verifiedfrozenfilehashes; boundedH1/H4/H16 lastwindow target499 and finitebackwardpassed. H8fivecells reused. GNN15cleanH1/H4/H8 fits queued onRTX5090 waiterPID464012; waits priorfive-seedextensionevaluationcompletion andGPUidle,300spoll. CleanH16fivecellsreused; H1loss is autonomouspositionloss, nothistoricalaccelerationtrainingloss. NewGNNprotocolSHA336e011e0eacd6a96c0fc903915237db02cd97f95c0975ee7733095f450f5636. Preserve CPU123/GPUrepeat hardware disclosure. No new accuracyresults or superiorityconclusion.

2026-11-13 collection: all20latentH1/H4/H8/H16 five-seed fits completed. Old0.01–6K validationh200 equal-source mean±sampleSD H1 .2338±.0594,H4 .4473±.0602,H8 .4764±.1196,H16 .4328±.1282; notmax2K scores. All4originalGPUrepeatfits completed. RTX5090speedwaiter timedout, blockingextension; restartedbenchmark failedlatentarchivedstrainparity (.001872 vs1e-5). No timingclaim; failurepreserved and removedbenchmarkdependency from versionedtrainingworker. ExtensionH16s1024 nowrunning worker485567/fit485588; no modelrecipechange. GNNH16s786 max2Kthermal3 completed, h200node/stiff held-out30 .924782/.794926(30/30each),existing40 .804502/.795067(40/40each); primaryverifiedoutputhashes. Latestpartialplot H8latentn2 vsH16GNNn3 at paper_horizon_comparison_progress_v1/heldout_horizon_comparison.png; h200means node .923857/.856346,stiff .743878/.768231. Seedcountsmixedexplicitly, notfive-seedcomparison. Latenttransfer first4jobs4905422–25 failedbeforemetrics at500frameassertion;v2jobs4905427–30 failedmissingh0tokens, both preserved; correctedboundedcheck/retry pending.

Latent max2Ktransfer v3 accepted H8/H1/H4/H16 jobs4905439/4905440/4905441/4905442 afterbounded3-replica/five-model201framecheck. FirstarchivedH8s123 h100predp drift1.95e-8 acceptedwithin1e-6 CPUfloat32predictionparity,GTdrift6.1e-17 (GTtolerance1e-10 unchanged); original1e-10predthreshold failurepreserved. Pendingcompletevalidationofallhorizonsandresults, no newtransferclaims.

2026-11-13 follow-up: corrected GNNhorizon waiter v2PID485801 ignoresdesktopGPUprocesses while stillblockingoncomputePython; extensionH16s1024 activelytraining. H8noise0.1 seeds456/786 transfercomplete mirroredreceiptsverified: held-out30 h200node/stiff .793907/.203093 and .831199/.756185 (30/30each),existing40 .610539/.211320 and .720208/.777428 (40/40each). Benchmarkstrainparityfailure remainsreported, noGPUtimingclaim.

Userrequests earlierrollouthorizons: rescoring savedthermal3 curves for matched123/456 H8latent andcleanH16GNN onexactheld-out30/source at10/20/30/50/75/100/150/200. SameOLS/min8finite/absaxialspan>=.001, meanreplicasbeforefit. Newanalysis-onlyhorizons, nocheckpointselection/retraining; originalfrozenestimatorfilespreserved. Verify existing100/150/200scoreparity, reportvalidityandrawnegativeR².

Correction: user meant smaller TRAINING horizons, not earlier rolloutframes. Early-horizon plot work cancelled before output. Requestedplot uses trainingH1/H4/H8/H16 at fixedrollout200 on max2Kheld-out30/source, five matchedlatentseeds. FullGNNhorizon/seedcomparison awaits queuedfits; no mismatchedseedcounts in thisplot.

2026-11-13 all20latent checkpoints max2Kthermal3 held-out30 evaluation completed, all30/30 per source/seed/horizon. Fixedrollout200 five-seed mean±sampleSD node H1 .612904±.185629,H4 .860196±.064908,H8 .899857±.052976,H16 .880913±.031833; stiffness H1 −.462362±.596085,H4 .148831±.433790,H8 .288084±.677202,H16 .132342±.642065. H8seed2048 stiffness−.878291; fullseedresults retained, no seedselection. ArchivedH8s123/456 full180rows each GTexact, predmaxdrift1.60e-8/6.71e-8 within1e-6. Requestedplot heldout_training_horizon200.png in paper_horizon_comparison_progress_v1 reviewed; varyingtrainingH, fixedrollout200, no GNNcurvependingmatchedsweep. Usernowrequests allfuturecomputeonPC; AGENTSupdated, no newPBS, completedlatentartifacts syncing.

PC default execution — 2026-11-13: Userrequests allprojectcomputeon alexz@132.68.141.139, includingCPUjobs. UpdatedAGENTS/projectstructure; no newPBSjobs, allalreadyrunninglatenttransfersfinished. Currentlatent3studies code/results synced explicitly:1915items52.7MB,47.5MBtransferred, post-syncchecksumdryrunzerodifferences, no rawdataduplication/deletes. RemoteAE/cache/physics present. Added tools/remote.py +remote_pc.json and docs/remote_pc.md: automaticZeushop, status/exec/submit/logs/push/pull; CPUdefault6threadsCUDAhidden,duplicatejobnamesrefused,GPUbusycheck,nonoverwritingincrementalsync. Endtoendstatus/import,detachedCPUreceipt/log/exit,roundtriptransfer/conflictchecks passed. Primary ./tools/remote.py status verifiedcurrentH16s1024GPUfit andhorizonwaiter. /usr/bin/lmp -help passed (4Feb2025), notphysicalsimulationparity. Historicalfrozenlatentloaders stillreferenceZeusrawpaths; newportablewrappersneededbeforetheir reuse, frozenartifactsunchanged.


### Low-temperature spatial JEPA for Figures 1 and 2 · 2026-11-27

Does the forecasting encoder architecture recover initial endpoint-response ordering and early deformation shapes under the original low-temperature protocols? Both fits start from the corresponding low-temperature graph AE and use the same-frame connected-region JEPA objective on the original training IDs only. Validation uses hidden-position error on IDs 20–39 per family. Each fit records the selected epoch and whether its encoder changed from initialization. Warm checkpoint and data identities are in the [study protocol](../../hpc/experiments/paper_jepa_lowt_v1/protocol.json).

- Figure 1 trains on ID 0 per family at seeds 123, 456 and 786. Score both raw frame-0 coordinates against the folded frame-499 endpoint p-ratio on IDs 40–119 per family. Report reconstruction p-ratio R² separately.
- Figure 2 trains on IDs 0–19 and 40–59 per family at seed 123. Fit the two strain-mixture directions per family on IDs 60–79 and score frames 0–20 on IDs 80–119 against the mean normalized latent-time curve.

Submitted on the user-authorized Zeus PBS exception on 2026-11-27. Serial V100 fits for Figure 1 seeds 123, 456 and 786 have job IDs 4959906, 4959907 and 4959908. Figure 2 seed 123 has job ID 4959909. Dependent Figure 1 and 2 evaluations have IDs 4959910 and 4959911, with the Figure 2 plot job 4959912. At launch the first fit recorded compute host `n301`, Tesla V100-SXM2-32GB and the shared DL-course Python environment. All fits use the frozen protocol SHA-256 `7e7a0eb7390323f807ed6d0b0d60a8b79440d5eb10927b4fafc6accb1fa9fff3`. The [PBS submission receipt](../results/paper_jepa_lowt_v1/pbs_submission.json) records exact dependencies, resources and code identity.

All four Zeus fits completed. Figure 1 seeds 123, 456 and 786 selected epoch 0 with unchanged encoders. Figure 2 seed 123 selected epoch 2 with changed parameters. Both evaluation jobs stopped in the shared unmasked encoder helper on an undefined set_device call before producing scores. Corrected the live helper for the PC evaluation. Further runs use the RTX 5090 PC per user instruction. PC authentication pending.

PC resume audit 2026-11-28: imported experiment code and tracked evaluator dependencies from Git commit `36be10331c56f2b7bcf441b0042dfeea547f801c`, preserving local changes. Fixed PC MetaForge path ambiguity without changing the pinned helper hash. Imports and frozen data-manifest hash passed in modular-network-simulator. Evaluations remain unstarted: four selected runs, four historical warm checkpoints, two low-T caches, AE40 recipe and physical shape curves are absent locally and not included in Git. Exact inputs/hashes and transfer paths: `paper_jepa_lowt_v1/pc_input_audit.json` and `pc_required_transfer_paths.txt`. No retraining or new scores.

<!-- paper_jepa_lowt_v1_collected_results begin -->
Completed low-temperature spatial JEPA result: [source-wise Figure 1/2 metrics](../results/paper_jepa_lowt_v1/collection.md) (SHA-256 `866f2a61ba72c679549ca9348aeb8f9105f2bc7eec8d0dc7cddd3ee27f4a3864`). Warm controls, selected epochs and all valid/total counts are retained in that result block and its frozen receipts.
<!-- paper_jepa_lowt_v1_collected_results end -->

### Unified spatial JEPA representation tests · 2026-11-28

User requests one AE architecture across all paper claims and authorizes new local implementation rather than waiting for archived low-T artifacts. `paper_jepa_unified_v1` uses local mixed0.01–2K trajectories, 500frames/200MD. Main representation tests reuse all five exact forecasting JEPA encoders; fit strain mixtures/time templates on IDs60–79, freeze before evaluation IDs100–199/source, frames0–20. Initial raw-coordinate associations use physicalOLS0–200 and separately historicalfolded endpoint499. New sparse instances seeds123/456/786 train only ID0/source (0.01K), with train-only normalization and no outside pretraining; reconstruction initialization then same spatialJEPA, response-blind validation60–99. These change data/exposure relative to historical lowT and are not its replication. Detailed recipe and limits in hpc/experiments/paper_jepa_unified_v1/protocol.json. Main GPU job paper_jepa_unified_v1_main_retry1 PID625720 running; first attempt stopped on frozen-package import collision before evaluation, preserved. Sparse training pending; no scores claimed.

Unified main-model evaluation completed on PC: exact five forecastingJEPA checkpoints, IDs100–199/source. Initial physicalOLS0–200 |r| mean±SD rawz0/z1: node .439±.230/.698±.095, stiffness .267±.044/.159±.026; all100/100 perseed/coordinate. Calibration-only strain mixtures improve mean paired median normalized-bend error versus time-only template in allfour source/coordinate combinations, but stiffnessz0 only3/5 seedmedians improve and absolute discrepancies remain substantial. Pair-valid95–99/97–98 nodez0/z1 and97–100/91–99 stiffnessz0/z1 of100 perseed. Main results in paper_jepa_unified_v1/main_evaluation; notebook21 executed with2 inlinefigures and0errors, visuallyreviewed. P200 estimator parity checked onnode100 against frozenforecasting scorer, difference0. Sparse3seed GPUworker PID626159 running; no sparse scores yet.


Paper-scope correction 2026-11-28: user requires the original four experiments with spatial JEPA substituted. Notebook02 is lowT20-per-family autonomous delta-MLP rollout from frame0 through499; AE40 strain-shape analysis is separate. Unified mixed0.01–2K representation tests are supplementary, not matched replacements. Existing thermal JEPA directional engineering does not reproduce original lowT within/between objectives and controls. Exact chapter identities, source notebook hashes, missing evidence and recipe/version differences are recorded in `paper_jepa_unified_v1/paper_alignment_audit.json`. Preserve frozen/running artifacts; no new experiment launched by this audit.

PC lowT evaluation resumed 2026-11-28: synced inputs now present; historical cache, warm checkpoint, recipe and physical-curve hashes match. Launched frozen initial-response evaluation `paper_jepa_lowt_v1_one` PID638186 and AE40 strain-shape evaluation `paper_jepa_lowt_v1_two` PID638189, six CPU threads each in modular-network-simulator. Code/host/job receipts: `paper_jepa_lowt_v1/pc_evaluation_launch.json`; transferred-input audit: `pc_input_audit_after_sync.json`. No retraining; these jobs do not include the separate AE20 autonomous rollout. Results pending.

PC lowT collection completed 2026-11-28: both local evaluations exited0; plots rendered and initial-ordering/shape panels visually reviewed. AE1 all three selectedepoch0 unchanged; rawz0 |r| node .672±.440, stiffness .893±.029 (80/80 per source/seed). Physical endpoint reconstructionR² .060±.022/.056±.027 (80/80 each), separate from association. AE40 selectedepoch2 changed: fixed-mixture median bend discrepancies nodez0/z1 .157/.056 vs time-template .513/.295; stiffness .270/.059 vs .449/.304. Paired wins38/40,34/40,32/40,38/40 respectively; all40/40 valid, seed123 only. Collection and source-wise metrics: `paper_jepa_lowt_v1/collection.md`; PC receipts/review supersede failed historical PBS evaluation identities. Separate20-trajectory rollout and original engineering remain outside these evaluations.


### Matched low-temperature JEPA rollout and original engineering · 2026-11-28

User authorizes remaining matched paper experiments. `paper_jepa_lowt_rollout_v1`: seed123, trainIDs0–19/source, validation20–39, heldout40–119, T=1e-7K,500frames/200MD. Recreate absent AE20 warm initialization on exact training cohort with original1+60uniform position-only recipe, then existing spatialJEPA objective/selection. Original deltaMLP64/staticmean16 predicts from frame0 through499. Required new-fit selection differs from historical val-delta loss: equal-source validation physical folded endpointR²h499 every2epochs,20/20valid/source and all500positionsfinite, strict1e-4/earliestties/patience20/max200. Heldout remains closed until AE/prop frozen; reconstruction and rollout scored separately. GPU float32/noTF32 versus historicalCPU is recorded. Protocol: `hpc/experiments/paper_jepa_lowt_rollout_v1/protocol.json`; source freeze and launch pending. Engineering implementation is scoped to original NODE_LOW AE40 within-motion and calibrated between-motion edits, not the different thermal engineering study; input/physics audit in progress.

Scope clarification: existing spatialJEPA directional engineering already supports paper point4 (33/36complete edits of40planned moved network-mean response in intended direction; no positive-to-negative mean conversion). Additional historical within/between-gradient replication paused before any job/designfreeze/physics. Prepared code is unvalidated and its raw input audit found mixedT scripts, not exactlowT replay. Continue matchedAE20 rollout; do not describe engineering as lackingJEPA evidence.

AE20 matched rollout chain launched on PC: `paper_jepa_lowt_rollout_v1` PID645649, GPUserialized,sixCPUthreads, modular-network-simulator. Frozen138sourcefiles in source_snapshot/manifest.json. Exactold AE20 warm/proprecipes recovered fromGit; compatibility ontrainingIDs0/1 withtest-onlyAE40 passed batcheddecoder7.45e-9,physicalmetric0,staticdecoderfutureguard0 andfuturelatentpoison guard. Chain recreateswarmAE20, fitsJEPA, trainsvalidation-selecteddeltaMLP, then evaluatesfrozenheldout. Additionaloriginalwithin/betweenJEPAengineering reauthorized byuser afterclarifyingcompletedthermalengineeringisdistinct; its source/input audit continues, no physicslaunched.

Engineering scope confirmed: retain completed thermal JEPA directional evidence and reproduce notebook04 within-path magnitude, calibrated between-path direction, original controls, and lower-p dose panel with frozen spatial JEPA. Exact lowT raw simulator inputs for node IDs80–119 are absent; recovery audit and80-file transfer list saved in paper_jepa_lowt_engineering_input_recovery. User requested to sync into raw_low; mixedT scripts rejected. Preparation continues; no engineering designs frozen or physics launched. AE20 rollout chain remains running; warm initialization completed and uniform AE training started.

Engineering input sync completed: all80 original files for nodeIDs80–119 present in raw_low. input_receipt.json authenticates hashes and40/40 temperature/seed/cadence/timestep/equilibration/production script checks against manifest. Raw originals preserved; verification scripts will derive only the declared299800→10000 production truncation. Gradient/topology/control checks and source review remain before designfreeze; no engineering physics yet.

Matched JEPA engineering launched on PC: paper_jepa_lowt_engineering_v1_main PID656833, modular-network-simulator,4 preparation threads then6 single-thread LAMMPS workers. All40 raw/cache checks and representative six finite-difference checks passed;1233 sourcefiles frozen. NODE_LOW IDs80–119,AE40seed123,1800 planned within/between conditions with original distinct control rules; all designs freeze before physics. Explicit failure-handling departure retains planned geometry failures instead of global abort. Main receipt: paper_jepa_lowt_engineering_v1/launch_review.json. Separate nominal5%-based dose sweep still being finalized; no engineering results claimed. AE20 warm stage completed; spatialJEPA now training.

Dose sweep queued on PC as dependent job paper_jepa_lowt_engineering_dose_v1 PID659373:3560 planned conditions,40 node networks,doses0.5/1/2/3/4/6/8/10 at nominal5% mean-rest scaling. Frozen rankings, original controls, requested+rounded geometry gates,Kfixed; baseline and exactnominal1x reused. New exportcheck guided/randomID80 passed withzero Kchanges. Runner freezes doses after parentglobalfreeze, then waits authenticated parentphysicalcompletion before verification. Code/protocol pinned in dose_launch_snapshot; review in dose_launch_review.json. User explicitly requests leaving alljobsrunning and willasklaterforresults; no completedengineering orheldoutrollout scores claimed.

Collected PC matched JEPA results · 2026-11-29: all three jobs exited0; result hashes verified. LowT AE20/JEPA seed123 selected AEepoch4 and propagatorepoch4; train0–19,val20–39,heldout40–119/source. Physical folded endpoint499 R²: reconstruction node .936310/stiffness .951147; autonomous rollout .913315/.801427,80/80 valid each,all500positionsfinite. Propagator selection used validation physicalresponse (explicit historical-selection departure); no seedSD. Main engineering NODE_LOW80–119,AE40seed123:1800/1800 valid; within |Δp| exceeds median of10controls in68/80 arms and bothsigns33/40networks; calibratedbetween intendeddirection78/80arms,both39/40;1600/1600randomcontrolsvalid. Dose:2832/3560valid including480reused;2352/2352newphysicsvalid,728requestedgeometryfailures. Guided lower-p success/valid by dose .5/1/2/3/4/6/8/10:39/40,39/40,38/40,32/34,28/29,15/15,13/13,9/9; planned40at everydose. No positive-to-negative conversions (13originalpositive networks;eligibilityvaries). Frozen scores and receipts remain in each study; collected_review_20261129.json records reviewed summaries. These observed-path gradient tests are not autonomous frame-zero design; between is downstream response-calibrated.

Four-story AE/JEPA comparison figures · 2026-11-29: requested inline one-to-one comparison assembled from frozen results on PC in modular-network-simulator; no training or physics rerun. Executed notebooks `notebooks/dynamics/paper_jepa/{01_single_trajectory_comparison,02_low_temperature_comparison,03_mixed_temperature}.ipynb` and `notebooks/engineering/paper_jepa/04_engineering_comparison.ipynb`; PNG/PDF and hashed source provenance in adjacent `figures/`. Story1 uses original illustrative seed456, unchanged selected epoch0, |r| .961/.913,80/80 per source. Story2 original/JEPA autonomous endpoint499 R² node .957/.913, stiffness .802/.801,80/80 each; historical source CSV recovered from commit36be103; selection and warm-training differences explicitly retained. Story3 matched warm-AE control versus JEPA uses five seeds, mixed0.01–2K,100/100 per source/seed at200; this is not a claim of identical historical thermal training. Story4 original/JEPA within-control wins69/80 versus68/80; calibrated between both-direction success36/40 versus39/40; dose validity shown against40 planned. Historical engineering aggregates come from executed original-notebook cells because original pointwise artifacts are unavailable; no invented pointwise pairing. Larger-dose medians condition on different valid subsets; neither method converted positive means to negative. Figures retain separate reconstruction/autonomous tasks and frozen evaluation boundaries.

Engineering validity clarification · 2026-11-29: user defines this story's success as movement in the intended direction; crossing p=0 is not required. Frozen lower-p dose-grid audit: maximum edited-node displacement equals5%×dose of mean original spring rest length. Guided valid/planned and lower-p/valid at2.5/5/10/15/20/30/40/50%:40/40,39/40;40/40,39/40;40/40,38/40;34/40,32/34;29/40,28/29;15/40,15/15;13/40,13/13;9/40,9/9. All100 rejected guided conditions failed requested initial geometry (89 model-planarity/path,11 model-length); all220 feasible guided conditions passed physical verification. All40 networks valid through tested10%; first rejection appears at15%. Per-network last-valid/first-invalid grid brackets saved in dose study `guided_validity_brackets.csv`, source hash/environment in `guided_validity_audit.json`. These are sampled bounds, not continuous feasibility thresholds or simulation-selected final designs. No new simulation or optimization.

Spatial JEPA manuscript revision · 2026-11-29: revised paper repository main.tex/figures/PDF from basea4411add to commit4c71ba757d134a084aebc0043618b16b605be8ca, draftPR https://github.com/alex-zhilkin/latent-space-simulators-paper/pull/1. Allfourstories use spatialJEPA architecture with distincttrainedweights; originalAE controls explicit. Main engineering10%max-node-displacement lower-p only:38/40success,40/40valid,medianΔp−.00370796;395/400controlsvalid,34/35complete-controlmedianwins. Corrected notebook03 stale manual reconstruction summary to all-five-selected-encoder ledger values:node .918406±.011628,stiffness .777475±.069282,100/100/source/seed includingepoch0seed456; rollout valuesunchanged. Epoch0association,6Kwarmexposure,propvalidationresponse selection,calibratedobserved-pathengineering,andpostinspection10%reportingchoice disclosed. OriginalAE-only exposure/gradient-mechanism claimsremoved. No newtraining/physics. Executednotebooks andpaperfigures reviewed;16pagePDFcompiled,7figure/35sourcehashes verified,no unresolvedrefs/citations/overfullboxes. Localpapercheckout:paper_spatial_jepa_revision; validation.json andsource_manifest.json retain review/provenance.

Fresh manuscript review · 2026-11-29: independent methods and presentation audits against Nature Communications scope; no new training or simulation. Paper commit07d6904 adds completed matched masked-reconstruction control: h200 node masked/JEPA R² .857±.028/.860±.021, stiffness .064±.393/.455±.029,100/100 per source/arm/seed, five paired seeds; JEPA wins3/5 node and5/5 stiffness. Discloses all three initial-ordering seeds, paired thermal differences, pipeline-level attribution, and post-inspection10% choice in abstract; narrows engineering reliability claim. Rebuilt16pagePDF,7figure/35source hashes verified. Submission gaps remain: upstream cohort ancestry, physical-advance framing/main figures, independent engineering replication and public archive/author metadata. DraftPR1 updated.

Physical-story manuscript figures · 2026-11-29: paper commitde85648 promotes JEPA40 strain-path interpretation into mainFig2 with exact cached ID80 frame0/20 geometry, predeclared curve examples node80/stiffness86, and all160 paired comparisons (wins38/40,34/40,32/40,38/40; all40/40valid per source/coordinate). Main thermalFig4 now shows existing measured-versus-autonomous response scatter; all-five-seed ablation retained. EngineeringFig5 adds saved ID80 original geometry and exact frozen10% displacement vectors (true scale plus labelled×8 common-origin panel), preserving38/40direction,40/40valid,395/400controls,34/35complete-setwins. User-defined success is single-step direction; multistep target-reaching explicitlyfuturework. No furtherseed/ancestrywork ortraining/simulation. New physical notebook05 and revised engineering04 executed onPC in modular-network-simulator,0errors; plottedgeometry/curves/metrics exportedwithhashes. Revised20pagePDF reviewed,9figure/44sourcehashes verified; draftPR1 updated.

Concise manuscript presentation fixes · 2026-11-29: paper commit ea6f37c adds the spatial-JEPA workflow schematic, corrects folded endpoint-response labels, shows positive lowT forecasting scores in the main text with all negative scores retained in Supplementary Fig.S3, distinguishes architecture-level findings from fitted weights, and places physical interpretation before forecasting/thermal results. No metrics, training or simulations changed. Notebooks00/01/02 executed locally in modular-network-simulator with zero errors; schematic rerun required local Jupyter socket access after an initial sandbox block. Revised20pagePDF visually reviewed;11figure/46source hashes verified, no unresolved references/citations or overfull boxes. DraftPR1 updated.


Original paper layouts restored with JEPA · 2026-11-29: paper commit77fa1fc restores initial-ordering, strain-mixture, reconstruction/rollout and within/between engineering layouts; removes added physical-network panels and moves AE comparisons to supplement. Original architecture drawing restored; JEPA omitted from abstract. Frozen recipes/splits/seeds unchanged. Original5% engineering:160/160 guided and1800/1800 total valid; decomposition from120 hash-verified saved trajectories reproduces Δp within2e-11, transverse term larger77/80. Separate10% headline remains38/40lower-p,40/40valid,medianΔp−.00370796;395/400controlsvalid,34/35complete-setwins. Thermal horizon frame100 reconstruction validity96–100node/97–100stiffness now explicit; later horizons and allrollouts100/100. Plot notebooks01–05 executed onPC danm-ub2-X870-GAMING-WIFI6 in modular-network-simulator,0errors; no training/physics. Approved reruns resolved Jupyter socket and missing TeX font sandbox restrictions. Reviewed19pagePDF;12figure/47source hashes verified, no reference/citation/box errors. Detailed recipes/provenance in paper source_manifest.json and validation.json.

2026-12-07 — Mixed-temperature latent trajectories. Restored the original validation examples (node 62 at 0.1 K and stiffness 77 at 0.5 K) using frozen spatial JEPA seed 123 and its selected epoch-22 propagator. Both 201-frame paths are finite, with frames 0–2 observed and 3–200 autonomous. Both rollouts follow the broad drift with smaller frame-to-frame fluctuations. No training or simulation. Paper commit f6c8e6a; local source and hashes in notebooks/latent_space/paper/figures/jepa_thermal_latents/.

### Paired spatial JEPA width expansion · 2026-12-12

Does adding two coordinates improve thermal stiffness rollout at frame 200?
[Protocol](../../hpc/experiments/jepa_width_v1/protocol.json) reuses five frozen
2D spatial fits (123, 456, 786, 1024, 2048). Add two trainable coordinates with
zero decoder columns to the common warm state. Same 0.01–2 K train 0–59,
validation 60–99 and previously examined development 100–199 per source.
Freeze all fits before development. Select the H8 propagator on equal-source
validation autonomous physical OLS p-ratio R² at 200 every two epochs, all
40/40 per source, strict gain >0.0001, earliest ties, patience 20. Report
reconstruction and rollout separately. No fresh final-test claim.

PC launch `jepa_width_v1` (wrapper 1037522) stopped before training on a
relative module filename during code inventory. Preserved failed source and
receipt. Retry `jepa_width_v1_r1` (wrapper 1037603, worker 1037604) started
on danm-ub2-X870-GAMING-WIFI6, modular-network-simulator, RTX 5090, six CPU
threads. Protocol SHA-256 `9b839f34e07b793e0b42fb8054ca559d75d1ae6750f93428d4da2913861b04ff`.
Source hashes, environment and inputs are in the run's recipe.json and
inputs.json. Warm parity passed on two training examples. Results pending.

### Frozen JEPA audits · 2026-12-12

[Analysis and scope](../../docs/research/jepa_review.md). Thermal evaluation
PID 547168, five seeds as above, physical OLS frame 200, 100/100 per seed,
family and mode. Spatial AE node/stiffness R² 0.918±0.012 / 0.777±0.069,
rollout 0.860±0.021 / 0.455±0.029. Stiffness rollout beats masked AE in
5/5 pairs. The error decomposition shows reduced rollout discrepancy and
partial error cancellation. [Seed results](../../docs/research/jepa_thermal_audit.json).

Engineering `paper_jepa_lowt_engineering_v1_main` PID 656833, seed 123,
node_low 80–119, 5%, OLS 10–50. All 1800/1800 conditions valid. Calibrated
between-network gradient sign correct 78/80 guided and 512/800 controls.
Median per-network rank correlation 0.591, controls only 0.456.
[Gradient results](../../docs/research/jepa_gradient_audit.json). Corrected
the seven lower-p arrows for ID 90 using frozen negative-polarity vectors.
No physical outcomes changed. Independent replication blocked on fresh
inputs and archive authentication. No reserved final-test data opened.
