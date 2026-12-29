# LENS manuscript revision and reproducibility report

29 December 2026 · Manuscript baseline [1c31246](https://github.com/alex-zhilkin/latent-space-simulators-paper/commit/1c312467e3e315df5a75525dd65ac6a2c83b7685) · [Revised PDF at 28e9719](https://github.com/alex-zhilkin/latent-space-simulators-paper/blob/28e97190514b33a385cf04133ce6394f01387e6f/paper.pdf) · [LENS code at 73aa177](https://github.com/MendelsResearchGroup/LENS/tree/73aa177ee0a15e85daee4dad21cdb33acd865e43)

## Main findings

- **The original design result holds for its training pair.** Independent linear elasticity confirmed negative final Poisson ratios in all 71 networks. With five different pairs, 74 of 75 initially positive node-position cases became auxetic. For stiffness networks three pairs converted all 26 cases each and two converted none. The repeated observations refer to the same 15 and 26 initially positive networks.
- **Training did not consistently increase the conversion rate.** Across the five additional pairs the matched initializations converted 75/75 node-position and 79/130 spring-stiffness cases. Trained ensembles converted 74/75 and 78/130. Training generally increased gradient agreement, but these conversions alone do not establish that training was necessary.
- **The initial coordinate is informative even when the rollout is poor.** One direction explains over 99.99% of the variation along the design paths. At ten training trajectories per family, held-out rollout R² averaged 0.933 and 0.781 across the additional training sets. The stiffness score depends on the training set.
- **Simplify the description and the reported strain ratio.** The [propagator comparison](../lens_raw_step_v1/REPORT.md) supports retaining standardization. The [estimator check](../lens_strain_ratio_v1/REPORT.md) supports reporting ordinary fractional strains without changing the original checkpoint choices.

## Request by request

| Request | What changed or was checked |
|---|---|
| Check the effect of training-set choice | Fitted 24 low-temperature models. Five new pairs and three new sets of ten trajectories per family each used three initializations. Kept the original validation, evaluation and design networks. Reported the original sets separately. |
| Separate network uncertainty from fit variation | Resampled whole networks with 10,000 paired bootstrap samples. Reported variation between training sets and between initializations within a set separately. Audited 711 graph records and checked all 71 original designs with linear elasticity. |
| Make Fig. 3 about simulations from the initial structure | Fig. 3 now compares reconstruction and autoregressive rollout on the same networks and fit, trained on ten trajectories per family. Removed the strain-fitting detour from Results. |
| Simplify the supplement and the comparison at higher temperature | Removed the sentence about the boundary and 500-frame checks from Results. Kept those checks in Tables S4 and S5. Reduced the supplement from eight figures and eleven tables to three figures and eight tables. Removed the separate strain fits, nonlinear residual curves, associated error table and two equations. |
| Keep the distinction between motion along and between trajectories | Retained it in Results as the motivation for moving structures in latent space. The single-displacement comparison remains in Figs. S2 and S3. |
| Use ensemble collective variables consistently | The paper defines these as coordinates learned across both families. Each fit has one encoder and one propagator. Design combines gradients from three independently initialized encoders trained on the same pair of trajectories. |
| Show all networks moving in Fig. 5a and color by response | Included all 71 starting points and 9,610 accepted moves in the first encoder’s coordinates. Color shows the original measured Poisson ratio. Shapes identify the families. Crosses mark endpoints. Offset arrows show the direction of the mean path from the positive group in each family. Fig. 5b shows measured endpoints. No intermediate Poisson ratios were inferred. |
| Check whether those coordinates are effectively one-dimensional | Measured the leading principal component in each fit on the designs and encoded evaluation trajectories. Kept both evolving coordinates. |
| Connect optimization to angles | Results now follows node motion at every accepted step, then explains the angle highlighted before and after modification in Fig. 6. The supplement gives the family means at step ten and at the endpoint. |
| Shorten the mechanism discussion | Moved the local-relaxation comparison out of Results. The supplemental calculation tests how motion at nodes with wide gaps contributes to the response. The claim concerns the origin of the design rule in the learned gradients. The study does not claim priority for optimizing geometry. |
| Emphasize the range of structures | Abstract, Methods and Results describe variation in size, connectivity and stiffness. Fig. 7 labels the two training examples. Checked the number of nodes in every design. |
| Clarify static features and simplify the propagator | Methods now gives the additive update. Each step advances two variables and takes one fixed 16-component vector per network, obtained by averaging the initial node features. Removed the repeated rescaling and loss equations. |
| Test removing normalization | Compared raw increments and fully unscaled inputs and outputs with the original propagator. Both alternatives failed the locked validation criterion. Retained training normalization and its short description in Computational Details. |
| Use the ordinary Poisson ratio if justified | Recalculated all 15,840 low-temperature comparisons. The fractional strain ratio now supplies Figs. 2, 3 and S1 and Table S1. Neither checkpoint selection nor the thermal and design estimators changed. |
| Keep the initialization comparison out of the supplement | Removed the comparison text and rows. The results and the matched ensemble controls are retained in this research report and the underlying data. |
| Keep the paper’s scientific argument | Left the Introduction untouched. Retained the progression from structural differences to prediction, the distinction between motion along a trajectory and differences across trajectories, and the use of those differences for design. Qualified the outcome for the original pair in light of the repeats. |
| Organize a clean LENS repository and notebook | Separated the current model, training, engineering, measurement and plotting code from the historical development tree. Prepared 640 simulation inputs, the three original design encoders, 71 untouched networks and both box records for each network. Tested regeneration from archived tables independently of fresh fits. |

## Prediction

The [locked protocol](protocol.json) used split seed 20261229. One-trajectory training pairs, listed as node-position ID and stiffness ID, were (0, 0) in the original study and (8, 19), (12, 4), (6, 1), (16, 16) and (4, 3) in order for p1–p5. The three additional ten-trajectory sets were sampled independently from IDs 0–19 and overlap. The evaluation cohort is unchanged. This tests sensitivity to training choices on the existing networks.

Each fit shared a 2D autoencoder and propagator across both families, used 500 frames per training trajectory and initialized with seed 123, 456 or 1024. The autoencoder was selected by validation displacement error. For the propagator we used response-informed selection on validation IDs 20–39 every two epochs, including epoch zero. We required every validation response in both families to be valid, kept the earliest mean rollout R² unless it improved by more than 0.0001 and used patience 20 with a 200-epoch cap. No Poisson ratio or strain entered the inputs or losses. Checkpoints were frozen before evaluation on IDs 40–119.

### Physical response through frame 199

Scores use ordinary fractional strains from positions. Each cell gives mean R² ± sample SD across fits. Counts are valid predictions per task and family, with 80 evaluation networks repeated across fits.

| Training trajectories per family | Training sets | Fits | Valid / total | Node AE | Node rollout | Stiffness AE | Stiffness rollout |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Original | 3 | 240/240 | 0.064 ± 0.016 | 0.119 ± 0.046 | −0.129 ± 0.056 | −0.015 ± 0.042 |
| 1 | Five additional | 15 | 1,200/1,200 | −0.328 ± 0.524 | −0.318 ± 0.568 | −0.517 ± 0.561 | −0.528 ± 0.543 |
| 10 | Original | 3 | 240/240 | 0.947 ± 0.013 | 0.963 ± 0.004 | 0.846 ± 0.017 | 0.809 ± 0.011 |
| 10 | Three additional | 9 | 720/720 | 0.931 ± 0.035 | 0.933 ± 0.048 | 0.806 ± 0.101 | 0.781 ± 0.045 |

With one training trajectory per family the mean absolute correlation of the initial first coordinate with measured p was 0.932 and 0.933 in the additional fits, despite poor reconstruction and rollout. With ten, stiffness rollout R² averaged 0.788, 0.812 and 0.744 across seeds in the three new training sets. Accuracy above 0.8 depends on the training set.

| Ten-trajectory repeats | Mean rollout R² | 95% interval over evaluation networks | SD of three training-set means | Pooled SD across seeds within a set |
|---|---:|---:|---:|---:|
| Node positions | 0.933 | 0.921–0.942 | 0.043 | 0.035 |
| Spring stiffnesses | 0.781 | 0.711–0.828 | 0.035 | 0.038 |

Bootstrap intervals use the same sampled networks across all fits, conditional on those fits. The SDs measure variability over different choices in training. See [individual fits](../lens_strain_ratio_v1/verified/fits.csv), [all estimates and intervals](../lens_strain_ratio_v1/verified/estimates.csv), the [original response audit](prediction_summary/summary.json) and the [change of estimator](../lens_strain_ratio_v1/REPORT.md).

### What the two coordinates represent

Each original fit maps a configuration to two numbers. Centering both coordinates without rescaling, the leading principal component explains 99.9976–99.9999% of the variation across 9,681 design states. In the encoder shown in Fig. 5 it explains more than 99.99% of variation in the starting structures even within each family.

On the 160 evaluation networks over 200 observed frames, a single axis explains 99.989–99.997% for the one-trajectory encoders and 70.1–73.9% with ten training trajectories per family. We measured this separately for each fit. This is evidence for a nearly linear representation on the sampled structures. It cannot establish that a one-coordinate autoencoder would preserve the gradients or the response to design. See [all three fits and the within-network check](latent_rank/per_fit.csv).

### Thermal comparison

The [matched archive](retained/summary.json) covers 100 networks per family and five fits, with seeds 123, 456, 1024, 786 and 2048. The thermal reference uses the mean strains of three simulations. LENS starts at frame 0 and the released acceleration GNN observes frames 0–3. Both are scored through frame 199. The temperature range is 0.01–2 K. These are mixed-temperature scores.

| Family | Valid / total per model | AE R² | LENS rollout R² | GNN rollout R² | LENS minus GNN MAE, 95% interval over networks |
|---|---:|---:|---:|---:|---:|
| Node positions | 500/500 | 0.873 ± 0.027 | 0.933 ± 0.010 | 0.764 ± 0.080 | −0.051 [−0.070, −0.033] |
| Spring stiffnesses | 500/500 | 0.751 ± 0.038 | 0.671 ± 0.035 | 0.334 ± 0.083 | −0.049 [−0.070, −0.029] |

The [graph comparison](lineage/summary.json) found 240 expected shared graphs across temperature regimes, the first 120 per family, and no exact graph match across different splits within a regime or against the design set. Identical connectivity can be checked from these files. Independence of the parent disk packings cannot be inferred from connectivity alone.

## Design and physical verification

The design set contains 31 node-position networks (IDs 200–230) and 40 spring-stiffness networks (200–239). They span 100–400 nodes, with 41 larger than either of the 112- and 160-node training structures used for Fig. 5. The labels describe how the original networks were generated. In the ensemble experiment we moved nodes in both families, keeping connectivity and spring stiffnesses fixed.

We selected the reference by its measured low response among 20 node-position calibration networks and reused ID 70 for every pair. Each frozen encoder represented the reference in its own coordinates. We minimized the mean of the three squared distances divided by their respective original squared distances. The comparison used the same objective and the three initial weight sets before training, with input scaling from the corresponding training set. Each arm had one start, the same geometry constraints, a 150-iteration limit, a step of at most 0.035 times the initial mean spring length and a displacement cap of 0.70 times that length.

We sealed the last accepted structure before compression. LAMMPS supplied no scores or feedback for optimization. The one prespecified verification used the original simulation seed, 51 recorded frames at 10⁻⁷ K and the negative ratio of box strain slopes over frames 10–50. We also evaluated strains from boundary nodes. A conversion means that p started positive and ended negative.

### Original training pair shown in Fig. 5

All 71 trained designs came from the sealed study. We verified an additional 71 designs using the corresponding untrained ensemble. The [paired records](historical_summary/network_results.csv) and [summary](historical_summary/summary.json) retain every response.

| Family | Ensemble | Valid | Lower p | Positive to negative | Mean drop in p | Mean accepted steps | RMS move | Gradient cosine | Top 10% overlap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Node positions | Trained | 31/31 | 30 | 15/15 | 0.252 | 123.0 | 0.188 | 0.990 | 85.2% |
| Node positions | Initialization | 31/31 | 30 | 15/15 | 0.260 | 141.6 | 0.273 | 0.427 | 34.5% |
| Spring stiffnesses | Trained | 40/40 | 40 | 26/26 | 0.315 | 144.9 | 0.452 | 0.986 | 89.0% |
| Spring stiffnesses | Initialization | 40/40 | 36 | 11/26 | 0.108 | 141.8 | 0.450 | −0.184 | 38.1% |

The RMS move is in units of the initial mean spring length. Cosine and overlap measure agreement among the three encoders at the starting structure. Training increased agreement in both families. In the node-position family both ensembles produced the same number of conversions, with a smaller mean displacement after training. The mean difference in final p, initialization minus trained, was −0.008 [−0.028, 0.011] for node positions and 0.207 [0.181, 0.234] for stiffnesses. Positive differences favor training. These intervals resample original networks conditional on this pair.

The earlier check on five high-p networks per family optimized each fit separately for at most 40 iterations. The trained fits converted 13/15 node-position and 14/15 stiffness cases. Their initial weights converted 15/15 and 0/15. The angular constraint alone allowed 14/15 and 12/15 conversions. All 90 trials were valid. This smaller study uses a different budget and individual encoders. It is separate from the matched ensemble study above.

### Five additional training pairs

The five additional pairs all use the same reference, constraints, initialization seeds and 71 originals. Each entry compares the trained ensemble with its own initialization on exactly the same starting networks. The original pair stays separate. A negative mean drop indicates that p increased.

| Pair | Family | Valid in each arm | Lower p trained / initial | Conversions trained | Conversions initial | Mean drop trained | Mean drop initial | Mean gradient cosine trained / initial |
|---|---|---|---|---:|---:|---:|---:|---|
| p1 | Node positions | 31/31 | 29 / 30 | 15/15 | 15/15 | 0.322 | 0.292 | 0.745 / 0.426 |
| p2 | Node positions | 31/31 | 26 / 29 | 14/15 | 15/15 | 0.188 | 0.281 | 0.824 / 0.313 |
| p3 | Node positions | 31/31 | 30 / 30 | 15/15 | 15/15 | 0.258 | 0.267 | 0.974 / 0.403 |
| p4 | Node positions | 31/31 | 29 / 30 | 15/15 | 15/15 | 0.222 | 0.273 | 0.794 / 0.340 |
| p5 | Node positions | 31/31 | 30 / 29 | 15/15 | 15/15 | 0.292 | 0.263 | 0.993 / 0.434 |
| p1 | Spring stiffnesses | 40/40 | 0 / 40 | 0/26 | 26/26 | −0.097 | 0.226 | 0.472 / 0.431 |
| p2 | Spring stiffnesses | 40/40 | 2 / 36 | 0/26 | 15/26 | −0.084 | 0.152 | −0.214 / −0.036 |
| p3 | Spring stiffnesses | 40/40 | 40 / 35 | 26/26 | 14/26 | 0.313 | 0.109 | 0.734 / −0.275 |
| p4 | Spring stiffnesses | 40/40 | 40 / 35 | 26/26 | 15/26 | 0.320 | 0.122 | 0.707 / −0.204 |
| p5 | Spring stiffnesses | 40/40 | 40 / 34 | 26/26 | 9/26 | 0.319 | 0.072 | 0.988 / −0.291 |

The prespecified comparison averages the difference in final p, initialization minus trained, over paired training draws within each original network, then over original networks within each family. Intervals come from 10,000 paired bootstrap samples of whole networks. The SD of pair means describes dependence on the choice of training data. A positive difference favors training.

| Family | Paired draws | Mean difference in p [95% interval] | SD of pair means | Difference by boundary strains [95% interval] |
|---|---:|---:|---:|---:|
| Node positions | 155/155 | −0.019 [−0.030, −0.007] | 0.053 | −0.018 [−0.031, −0.005] |
| Spring stiffnesses | 200/200 | 0.018 [0.007, 0.030] | 0.274 | 0.019 [0.007, 0.031] |

| Family | Ensemble | Valid | Lower p | Positive to negative | Converted on all five draws | Negative to nonnegative | Mean steps | RMS move | Mean cosine | Mean top 10% overlap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Node positions | Trained | 155/155 | 144/155 | 74/75 | 14/15 | 0/80 | 133.4 | 0.235 | 0.866 | 70.6% |
| Node positions | Initialization | 155/155 | 148/155 | 75/75 | 15/15 | 0/80 | 141.6 | 0.262 | 0.383 | 31.6% |
| Spring stiffnesses | Trained | 200/200 | 122/200 | 78/130 | 0/26 | 14/70 | 145.8 | 0.422 | 0.538 | 57.4% |
| Spring stiffnesses | Initialization | 200/200 | 180/200 | 79/130 | 9/26 | 0/70 | 146.8 | 0.451 | −0.075 | 31.5% |

See the [draw summaries](design_summary/draws.csv), [network-level results](design_summary/network_results.csv), [paired intervals and agreement measures](design_summary/summary.json) and [checksums](design_summary/provenance.json).

**Interpretation.** In the node-position family the trained encoders achieved nearly the same conversion count with smaller average moves. In the stiffness family, the first two training pairs raised p on average, and each caused seven initially auxetic networks to lose that response. The last three pairs lowered p in every stiffness network. Their gradients were more closely aligned, but the five pairs do not establish a threshold for deciding which gradients to trust.

The small average stiffness advantage in final p (+0.018 for the trained design using the sign convention above) masks large variation across training pairs (SD 0.274). The intervals resample the networks conditional on these five pairs. They do not quantify uncertainty over new training pairs. Both arms used the same reference, graph structure, data-dependent input scaling and geometric constraints. This comparison tests the effect of fitting the encoder weights under those conditions.

### Independent sign and geometry checks

The [linear calculation](linear/summary.json) was valid for all 142 original and modified structures. All 71 final responses were negative by linear elasticity and compression. The least negative measured final value was −0.00990. For the starting structures the two signs agreed in 70/71 cases. Stiffness ID 229 gave 0.01857 in compression and −0.00113 in linear elasticity, yielding 41 and 40 initially positive structures by the two methods. Conversion counts use the prespecified compression measurement throughout.

The 9,610 accepted moves in the original ensemble widened the mean largest angular gap in 70/71 networks. Mean increases after ten steps were 23° and 40°, reaching 26° and 60° in the final designs. We retained the last state for earlier stops. These changes motivated the direct test on 20 new disk packings. Each packing was evaluated under both stiffness laws, with one directed design and three randomized designs per law.

| Stiffness | Original mean p | Directed mean p | Randomized mean p | Directed conversions | Randomized conversions |
|---|---:|---:|---:|---:|---:|
| Uniform | 0.352 | −0.178 | 0.073 | 20/20 | 1/60 |
| Inverse length | 0.356 | −0.186 | 0.061 | 20/20 | 1/60 |

All 200 calculations were valid including the originals. Across laws the paired mean advantage of directed edits was 0.249 [0.229, 0.267] in p. The [retained analysis](retained/summary.json) resamples the 20 packings, keeping both stiffness assignments and all three randomizations together. This establishes the effect of the specified gap-widening rule under these constraints. Many designs also became auxetic with angles constrained below 180° before compression.

## Execution and checks

The 23-page manuscript compiled with Tectonic and BibTeX without unresolved references, missing glyphs or box warnings. All seven main figures and three supplementary figures rendered from the exported paper inputs alone. The reference renders matched the paper at 800 pixels. Ten research-code checks and 17 tests in a clean checkout of the LENS code passed. The Introduction is unchanged from the manuscript baseline.

The [job inventory](jobs.json) records the PC host, environment, launcher PIDs, arguments, start and end times, exit codes and hashes for this revision. The [frozen source inventory](frozen_code/sources.json) records both versions of the repeat runner. During the first fit, a change on disk added the fit name to a completion receipt. The process continued to use the original code for all 24 fits. The saved launch code matches the running bytecode. The change affected no training, scoring or checkpoint selection.

The first retained-data calculation stopped because an input used the label `gap` for the directed edit. After correcting the lookup, the collector checked both stiffness laws and all physical rows. The [normalization report](../lens_raw_step_v1/REPORT.md) records the initial cache check and the retry. The [strain report](../lens_strain_ratio_v1/REPORT.md) records the two numerical differences above the original tolerance and the correction to grouping by training draw. No case was omitted or reselected.

### Independent LENS repository

The private [LENS repository](https://github.com/MendelsResearchGroup/LENS) contains one [notebook](https://github.com/MendelsResearchGroup/LENS/blob/main/notebooks/LENS.ipynb) in paper order. Reference mode rebuilds the seven main figures and three supplementary figures. Training mode fits the two-dimensional autoencoder and propagator from simulation data. The main profile supplies new prediction data for Figs. 2–4. The full profile also supports the training-size experiment in Fig. S1. The earlier 40-trajectory controls and separate physical studies retain their archived measurements. The [private data release](https://github.com/MendelsResearchGroup/LENS/releases/tag/data-v1) keeps the training inputs outside Git.

| Independent check | Result |
|---|---|
| Repackage the data | All 640/640 records in the private archive matched the input inventory. Removed PC-specific trajectory paths from the release manifest. |
| Execute both notebook modes | Each showed all ten plots. The ten reference images matched the manuscript at 800 pixels with Matplotlib 3.10.7. Version 3.10.8 changed font placement and page dimensions slightly. |
| Refit the three illustrated models | Identical selected epochs for both components. All 1,040/1,040 physical measurements were valid. The maximum absolute R² change was 0.00000229. The full profile of 38 fits was not rerun in the new repository. |
| Check the design measurements and inputs | Both box-length records for all 71 designs reproduced the reported p. For every design the serialized network and compression script matched the archived hashes. |
| Reoptimize network 200 from each family | Both accepted all 150 steps. The maximum difference in final node displacement was below 3 × 10⁻¹⁴. The two fresh LAMMPS compressions passed every geometry check. Final p agreed within 6 × 10⁻¹⁴. |

The [reproduction record](https://github.com/MendelsResearchGroup/LENS/blob/main/REPRODUCTION.md) gives the source-wise R² values and the [machine-readable results](https://github.com/MendelsResearchGroup/LENS/blob/main/provenance/reproduction.json) include the five release job receipts, scores, checkpoint hashes and paired physical measurements.
