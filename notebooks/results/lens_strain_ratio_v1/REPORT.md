# Measuring the low-temperature response

**Decision.** Use the ordinary ratio of transverse to axial strain for the low-temperature predictions in Figures 2, 3 and S1 and Table S1. The signs of all measured and predicted responses were unchanged. The largest change in a three-seed mean R² in the original figures was 0.000773.

For each network we fixed the nearest 10% of nodes to each side at frame zero, including ties. We converted the saved latent endpoints back to physical positions using the frozen decoder. With initial spans w₀ and b₀ between opposing group means, the new estimate is **p = −(Δb/b₀)/(Δw/w₀)** over frames 0–199. Axial shortening was nonzero in every case. The old rule took the reciprocal when the transverse change exceeded the axial change in magnitude. This never occurred, so the only numerical change to the formula was the factor w₀/b₀.

We preserved the original response-informed validation selections. The archived propagators were selected using the bounded endpoint statistic. The averaging of strains across thermal replicas and the box-strain slopes used for design verification are unchanged.

| Frozen models | Fits | Valid comparisons | Sign changes | Smallest axial compression | Largest change in three-seed mean R² |
|---|---:|---:|---:|---:|---:|
| Original training-size study | 33 | 8,160/8,160 | 0 | 0.0531% | 0.000773 |
| Repeats with other training networks | 24 | 7,680/7,680 | 0 | 0.0685% | 0.005356 |

Each comparison is one network in one fit for one task. The 80 evaluation networks per family (IDs 40–119) recur in each fit. The original 51 sets of predictions cover reconstruction and rollout at six training sizes and rollout with a fixed autoencoder at five smaller sizes, each with seeds 123, 456 and 1024. The fixed model shares the 20-trajectory endpoint with the paired model. Repeats cover 48 sets of predictions. See the [full original scores](historical/per_fit.csv), [repeat scores](new/audit/per_fit.csv), [audit](verified/checks.json), [repeated-fit estimates](verified/estimates.csv) and [provenance](verified/provenance.json).

## Reproducibility

We compared each CPU decode using the old formula with the stored GPU prediction. Two of the 15,840 differences were greater than the prespecified absolute tolerance of 0.000002. Both came from the additional training pairs. We retained all rows.

| Fit | Task | Family and network ID | Absolute difference |
|---|---|---|---:|
| p1, seed 123 | Reconstruction | Node positions 74 | 0.0000021342 |
| p2, seed 1024 | Rollout | Spring stiffnesses 71 | 0.0000020644 |

The original cohort completed in `lens_strain_ratio_hist_v1`. For the additional cohort, `lens_strain_ratio_new_v1` stopped at the first discrepancy. The audit in `lens_strain_ratio_new_audit_v1` recorded every discrepancy at the same threshold and wrote every network and fit. Its final aggregation expected three seeds per arm but pooled multiple training draws. The [independent collector](../../../hpc/experiments/lens_strain_ratio_v1/collect.py) in `lens_strain_ratio_verify_v1` separated draws by fit ID and verified the saved rows, signs, aspect-ratio correction, MAE, R², source hashes and seed coverage. The runner now groups by draw. Both original source versions and the audit source are preserved in the job archives. The [exporter](../../../hpc/experiments/lens_strain_ratio_v1/export.py) retains the selected epochs and links every paper series to its source.
