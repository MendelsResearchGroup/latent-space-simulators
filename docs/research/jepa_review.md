# Spatial JEPA review · 12 December 2026

## Does reconstruction explain the stiffness gain?

At 0.01–2 K, the five paired fits used seeds 123, 456, 786, 1024 and 2048.
The thermal arms share a warm autoencoder previously exposed to temperatures
up to 6 K. Validation rollout response selected the propagators. The table
uses the previously analyzed development IDs 100–199 per family, fixed
frame-zero sides and physical OLS through frame 200. Each cell has 100/100
valid networks per seed. Values are means and sample SD. The warm encoder
has one shared reconstruction score.

| Training | Node reconstruction R² | Node rollout R² | Stiffness reconstruction R² | Stiffness rollout R² |
| --- | ---: | ---: | ---: | ---: |
| Warm AE | 0.939 | 0.841 ± 0.016 | 0.654 | 0.326 ± 0.255 |
| Masked AE | 0.926 ± 0.001 | 0.857 ± 0.028 | 0.797 ± 0.007 | 0.064 ± 0.393 |
| Spatial JEPA | 0.918 ± 0.012 | 0.860 ± 0.021 | 0.777 ± 0.069 | 0.455 ± 0.029 |

On stiffness networks the spatial arm improves rollout over masked
reconstruction in all five pairs. Writing the response error as
`(reconstruction − truth) + (rollout − reconstruction)`, the corresponding
mean squared terms change from 0.01543 to 0.01694 and 0.04996 to 0.03540.
The cross term changes from +0.00584 to −0.01082. Smaller rollout discrepancy
and partial error cancellation both contribute. The experiment compares
complete prediction pipelines. The causal role of the encoder alone remains
open, especially since seed 456 retained its warm encoder.

[Per-seed audit and provenance](jepa_thermal_audit.json) ·
[Calculation](../../tools/analysis/jepa_thermal_audit.py)

## How well do gradient rankings predict interventions?

For the 5% low-temperature node study, we compared the dot product of
each original-network gradient and the realized displacement with the
physical change in p. We used seed 123, IDs 80–119 and fixed-side OLS on
frames 10–50. All 1,800 planned conditions passed, including 40 baselines.
The calibrated between-network gradient gave the correct sign for 78/80
guided edits and 512/800 matched random controls. The median within-network
Spearman correlation was 0.591 over 22 edits per network (IQR 0.380–0.678)
and 0.456 over 20 controls alone (IQR 0.252–0.571). Network is the unit of
replication. The gradient conditions on observed original motion and uses
response calibration on IDs 60–79. This tests directional guidance. A
target response and transfer to new networks remain unverified.

[Per-network audit and provenance](jepa_gradient_audit.json) ·
[Calculation](../../tools/analysis/jepa_gradient_audit.py)

## What the width comparison can establish

[The five-seed protocol](../../hpc/experiments/jepa_width_v1/protocol.json)
asks whether *expanding* a trained two-coordinate encoder helps. Two new
latent outputs initially have zero decoder weights. The 4D objective uses
latent scales estimated on the current training networks. The historical
2D baseline uses its original frozen training statistics. Both use the
same downstream selection rules. These initialization and scaling choices
limit conclusions about dimension alone. Report selected epochs and the
contribution of the added coordinates, especially if epoch zero wins.
No 4D result is included in the table or manuscript.

## Independent engineering replication

The local low-temperature raw inputs cover only IDs 80–119. IDs 120–179
had prior training exposure elsewhere in the project. Preserve the reserved
final-test boundary. A replication needs new, independently generated or
archived originals with verified topology and trajectory provenance.
The current PC could not authenticate to the archive on 12 December.

Before viewing new outcomes, lock a cohort of 40 fresh node networks and
three independently pretrained AE40 encoders (123, 456, 786). Retain the
[original protocol](../../hpc/experiments/paper_jepa_lowt_engineering_v1/protocol.json)
for training and calibration. Use the calibrated between-network rule,
both polarities, a fixed 5% maximum node displacement, ten matched controls
per polarity, unchanged stiffness and no dose selection. Record infeasible
edits as failures. Freeze and hash every proposal before LAMMPS. Report
lower-p successes per 40 planned networks per seed, higher-p successes,
both-sign successes, paired control medians, failures and sign conversions.
Use the same 51-frame geometry audit and physical OLS on frames 10–50.
The three fits on each network are repeated measures.
