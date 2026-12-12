# Mechanical prediction and control from learned collective coordinates

Working draft for Nature Communications

## Abstract

We learn two-dimensional dynamics from spring-network trajectories, conditioned on the reference graph. Latent paths approximately follow mixtures of compression and transverse deformation. Latent propagation predicts mean mechanical response under thermal noise. Separately, frozen-model gradients guide physically verified node edits. Mechanical-response labels enter calibration and validation selection, not the autoencoder training loss.

## Results

### Initial response ordering requires controls

With one training trajectory per family, initial-latent ordering depends on the family and seed. Matched controls gave these response-calibrated linear-readout R² values: three-seed mean ± sample SD, fitted on 20 calibration networks and evaluated on 40/40 other networks per family and seed.

| Encoder | Node optimized | Stiffness optimized |
| --- | --- | --- |
| Static frame only | −0.150 ± 0.000 | −0.033 ± 0.000 |
| Two frames | 0.215 ± 0.633 | 0.225 ± 0.446 |
| Full trajectory | 0.676 ± 0.437 | 0.696 ± 0.011 |
| Untrained | 0.856 ± 0.072 | 0.098 ± 0.757 |

Static zero-displacement training collapses the initial coordinates. The untrained node encoder already supports strong response ordering, so dynamics is not established as necessary. These readouts are not physical predictions: the matched full-trajectory models had reconstruction R² near zero at frame 499.

### Latent motion mixes compression and transverse deformation

A separate low-temperature model trained on 40 networks per family gives these calibration-fitted, endpoint-normalized shapes over frames 0–20:

| Family | Shape of Δz0 | Shape of Δz1 |
| --- | --- | --- |
| Node optimized | εy − 0.440 εx | εy + 0.163 εx |
| Stiffness optimized | εy − 1.455 εx | εy + 0.154 εx |

Median relative bend discrepancies on 40/40 evaluation networks were 0.121/0.200 for node and 0.265/0.153 for stiffness coordinates. These are approximate shapes, not exact aspect-ratio or area coordinates.

### Latent propagation predicts mean thermal response

A mixed-temperature model trained on 60 networks per family was evaluated at 0.01–2 K. At frame 200, averaging three GT and predicted strain curves gave AE reconstruction p-ratio R² of 0.967 node/0.909 stiffness. Autonomous rollout from three observed frames gave 0.837 ± 0.021/0.728 ± 0.101 (mean ± sample SD across two propagator seeds), with 40/40 valid networks each. This is response-selected validation evidence for mean response, not temperature extrapolation or recovery of thermal fluctuations.

### Frozen model gradients guide physical edits

For node-optimized networks, within-trajectory sensitivities beat the random-control median absolute p-ratio change in 53/60 signed comparisons. A separate high-/low-p calibrated direction gave the intended sign in 56/60 edits; both signs were correct in 28/30 networks. A frozen low-temperature AE trained on 40 networks per family guided position edits, updating rest lengths but keeping stiffness fixed. Designs froze before LAMMPS verification; gradients used original observed motion, not autonomous edited trajectories.

### Larger edits trade response change for geometric feasibility

Along the lower-p direction, p decreased in 37/40 networks. Doubling the edit lowered p in 34/38 valid designs out of 40 planned, and lowered it further in 34/38 paired comparisons. At tenfold size, only 10/40 designs remained geometrically eligible. No positive-to-negative conversion occurred among 13 positive originals. Engineering used explored development networks and one model and thermal seed.

## Measurement and scope

Frames are separated by 200 MD steps. Strains εx and εy are fractional GT box-length changes; prediction scores use decoded positions. Thermal p-ratio uses strain-time fits, whereas initial-ordering controls use an endpoint estimator. Static graph context bypasses the bottleneck. Studies use distinct checkpoints and cohorts. A matched direct-GNN advantage and fresh final-test engineering reliability remain unestablished.

## Evidence

- Initial ordering: [matched controls](../../results/one_traj_motion_origin_200_v1/evaluation/summary.json).
- Deformation shapes: [physical mixtures](../../results/narrative03_200md/ae40_strain_shapes/summary.json).
- Thermal response: [AE and rollout scores](../../results/mixed200_max2k_thermal3_v1/analysis/source_horizon_summary.csv), [propagator seed summary](../../results/mixed200_max2k_thermal3_v1/analysis/attention_seed_summary.csv).
- Physical edits: [magnitude](../../results/mini_temperature200_ae40_node_fixedk40/physical_completion.json), [direction](../../results/ae40_matched_inter_direction_expand30_v1/physical_completion.json).
- Edit size: [dose results](../../results/ae40_matched_inter_dose_v1/dose_summary.csv).
