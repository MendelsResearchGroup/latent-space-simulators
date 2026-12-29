# Propagator normalization

**Keep normalization during training.** Removing only the scaling of the predicted increment reduced validation R² by 0.061 on low-temperature stiffness networks. Removing all scaling reduced it by 0.937. Both losses exceeded the prespecified margin of 0.01. The Methods section now presents the additive update directly. Computational Details explains scaling in words.

We kept every autoencoder fixed. Each propagator predicts a change in two evolving coordinates from their current values and one fixed 16-component vector per network. That vector is the average of the initial node representations. The original method standardizes the two coordinates, the fixed vector and the predicted change using training-set moments. The resulting predicted change is converted back to its original scale before addition. This scaling lets the loss weight the two components by the sizes of their typical changes.

## Validation decision

The [locked plan](attempt_02/plan.json) compared the eight original propagators with 16 new fits, one at a time on the PC GPU. We used three seeds at low temperature (123, 456, 1024) and five at mixed temperatures (the same three plus 786 and 2048). We used 500 training frames per network. Low-temperature training used 10 networks per family, IDs 0–9. Validation used 20–39 and evaluation 40–119. Mixed-temperature training used 60 per family, IDs 0–59. Validation used 60–99 and evaluation 100–199. No original trajectory, graph, checkpoint or split was replaced.

- **Standardized** uses the released study's input and target scaling with mean squared error on standardized increments.
- **Raw changes** keeps the input scaling and learns increments in the original latent units.
- **Unscaled** also removes input scaling. In both alternatives the loss is mean squared error on raw changes.

We used the same two hidden layers of 64 units, initialization, optimizer, batches and clipping. Physical p from validation rollouts determined the checkpoint every two epochs, including epoch zero. The score averaged the family R² values, with all networks required. We kept the earliest score unless it improved by more than 0.0001, with patience 20 and cap 200. At initialization all ten mixed-temperature candidates had at least one invalid response. Every fit later selected an eligible checkpoint. We froze that checkpoint before evaluation.

We chose the simplest version losing at most 0.01 in mean validation rollout R² in every family and temperature regime. Both alternatives failed. Validation used the original bounded low-temperature measure and the original single thermal trajectory at mixed temperatures. All reported R² values are means ± sample SD. Each count applies separately to each method.

| Regime and family | Valid / total | Standardized | Raw changes | Unscaled |
|---|---:|---:|---:|---:|
| Low, node positions | 60/60 | 0.9815 ± 0.0033 | 0.9547 ± 0.0151 | 0.7238 ± 0.0718 |
| Low, stiffnesses | 60/60 | 0.7988 ± 0.0142 | 0.7379 ± 0.0114 | −0.1378 ± 0.1969 |
| Mixed, node positions | 200/200 | 0.8901 ± 0.0076 | 0.8935 ± 0.0056 | 0.7641 ± 0.0575 |
| Mixed, stiffnesses | 200/200 | 0.6453 ± 0.0159 | 0.6293 ± 0.0045 | 0.3572 ± 0.2159 |

See the [decision and original-estimator scores](attempt_02/summary/summary.json), [per-fit scores](attempt_02/summary/per_fit.csv) and [hashes](attempt_02/summary/provenance.json).

## Evaluation from the initial configuration

All methods use the same frozen autoencoders and evaluation networks. The table gives physical p R² through frame 199. Low temperature uses the ordinary strain ratio reported in the revised paper. At mixed temperatures each reference uses the mean strains of three independent simulations. These evaluation results were calculated separately from the validation decision.

| Regime and family | Valid / total | AE reconstruction | Standard rollout | Raw changes | Unscaled |
|---|---:|---:|---:|---:|---:|
| Low, node positions | 240/240 | 0.947 ± 0.013 | 0.963 ± 0.004 | 0.944 ± 0.012 | 0.756 ± 0.065 |
| Low, stiffnesses | 240/240 | 0.846 ± 0.017 | 0.809 ± 0.011 | 0.758 ± 0.015 | −0.160 ± 0.208 |
| Mixed, node positions | 500/500 | 0.873 ± 0.027 | 0.933 ± 0.010 | 0.923 ± 0.009 | 0.824 ± 0.030 |
| Mixed, stiffnesses | 500/500 | 0.751 ± 0.038 | 0.671 ± 0.035 | 0.646 ± 0.020 | 0.323 ± 0.219 |

The [ordinary-scale evaluation](attempt_02/strain/aggregate.json) reproduced all 960/960 low-temperature candidate rollouts with no changes in sign or reciprocal branch. The [original low-temperature fits](../lens_strain_ratio_v1/verified/estimates.csv) use the same strain definition. A different learning rate or optimizer could affect this comparison. The result applies to the matched recipe tested here.

## Execution

The first job, `lens_raw_step_gpu_v1` (PID 2257084), stopped before fitting because GPU re-encoding differed from saved coordinates by more than 0.000001. The retry used the established cache check with absolute tolerance 0.00002 and relative tolerance 0.00001. The measured maximum absolute difference across the eight re-encoded models was 0.00000191. The data, models, queue, selection rule and acceptance margin stayed the same. The original and retry plans and source snapshots remain in the research archive.

The serial GPU job `lens_raw_step_gpu_retry_v1` (PID 2259384) completed all 16 of 16 fits. The CPU jobs `lens_raw_step_collect_v1` (PID 2265307) and `lens_raw_step_strain_v1` (PID 2265431) checked the histories and rescored the low-temperature candidates respectively.
