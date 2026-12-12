# Paper narrative

[LaTeX manuscript](manuscript.tex) is the editable paper draft. Its five main
figures cover initial ordering, deformation shapes, fresh thermal response,
within-versus-between edit construction, and physical response direction. The main thermal
figure now uses the predeclared H8 predictor on 30 previously unused networks
per source at 0.01–2 K; H1/H8/H16 latent predictors share one frozen AE,
while a separate H1 direct GNN supplies the control. Each uses model seeds
123/456. Three thermal strain curves are averaged
before physical frame-0–200 OLS p-ratio estimation. All fresh frame-200 scores
are valid, 30/30 per source and seed. The completed existing 40-network transfer
comparison is separate validation evidence. See the [evidence map](evidence_manifest.json)
and the completed receipts in `notebooks/results/paper_fresh_structure30_v1/evaluation/`
and `notebooks/results/paper_matched_gnn60_v1/transfer_comparison_v1/`.

Figure 4 shows the actual within-path and calibrated between-path directions
above their prescribed node edits on the same original network. The earlier
magnitude-versus-random comparison is supplementary; Figure 5 is unchanged.

The within-versus-between Results section now separates the response-blind
within-motion objective from the calibrated high/low-p direction. The new
figure shows signed physical effects and the transverse/axial decomposition;
within directionality is explicitly post-hoc. The frozen-model gradient
alignment is assessed separately from LAMMPS response changes.

The historical H16 thermal-response figures and single-realization latent paths
remain supplementary validation illustrations on IDs 60–99/source. The paths
are not trajectories from the fresh H8 final test. The earlier old-temperature,
single-realization H1 GNN / H1, H8, H16 comparison is also supplementary and
uses a different evaluation ensemble. The four paper notebooks below retain
their historical cached-result scope; they were not updated for the fresh test.

The fresh structures were selected without response access, frozen before
physics, and exclude current-200 topology groups. Unknown upstream archive
optimization ancestry prevents a claim of independent parent lineages. The
direct GNN comparison reflects its specific architecture, loss, and geometry
convention; H1 GNN versus H1 latent is training-horizon matched, while H8 versus
GNN is not an isolated bottleneck test. The engineering figure addresses
relative within-motion node importance against uniform controls, not verified
auxetic optimization.

Remaining submission work: source-archive lineage and optimization provenance;
public data/code archives, authorship and publication declarations; stronger
structural and degree-aware node-importance controls if that claim is expanded.
Learning-origin controls using Figure 1's exact recipe are needed only for a
claim that dynamics creates the initial ordering. The [prose draft](manuscript.md)
is historical; compile the manuscript with `figures/` alongside the source.
The current draft is not submission-ready.

[Paper skeleton and five-figure plan](manuscript_outline.md): journal target,
central claim, results structure, current evidence, and completion criteria.

Four compact, cached-results notebooks. The original study notebooks and frozen
experiments remain unchanged. Run from this repository with its scientific
Python environment; no notebook launches training or simulation.

1. [One trajectory per family](01_single_trajectory.ipynb): low-T initial latent
   coordinates versus final p-ratio, with the seed dependence visible.
2. [Latent dynamics](02_latent_dynamics.ipynb): low-T one-versus-twenty
   representations and autonomous rollout from the twenty-per-family model.
3. [Mixed temperature](03_mixed_temperature.ipynb): frozen 2D AE and two
   history-attention propagators from the earlier 0.01–6 K, 200-MD study
   transferred to new 0.01–2 K trajectories on validation IDs 60–99/source.
   Physical response is shown at frames 100/150/200; frame-200 parity and
   manifest-selected raw latent traces use display seed 123. This is frozen
   validation transfer, not new-data training or a final test.
4. [Latent-guided physical edits](04_within_trajectory_edits.ipynb): separate
   within-trajectory magnitude, response-calibrated direction, and lower-p dose
   studies. Frozen node edits are checked physically after selection. Larger
   doses strengthen many paired reductions but lose geometry eligibility. No
   verified edit made p negative among 13 originally positive development networks.

All four chapters now use 200-MD data, but their recipes and cohorts differ.
Cadence, model exposure, evaluated frames,
response estimator, splits and valid/total counts are stated in each notebook.
These are distinct experiments, not a single matched training-count sweep.
Initial-latent association, reconstructed response, autonomous prediction and
physical intervention are separate claims. Existing held-out development
cohorts are not newly opened final-test sets.

Provenance: [experiment index](../experiment_results_index.md),
[engineering log](../network_engineering_log.md), and the concrete run artifacts
loaded in each notebook. Notebook 01's display seed was selected previously;
the other seeds are retained in its summary. The pooled within-motion and
calibrated-direction cohorts each include ten previously inspected networks and
a thirty-network expansion. They are separate experiments on explored
development IDs, not held-out engineering reliability.
