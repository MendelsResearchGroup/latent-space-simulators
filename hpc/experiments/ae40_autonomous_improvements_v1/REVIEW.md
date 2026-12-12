# Engineering improvement matrix — launch review

Development node-low IDs 85, 107, 115; all four arms begin at each pristine original frame-zero graph. The AE40 seed-123 checkpoint, matching count-40 delta propagator, calibration IDs 60–79, and original topology and spring stiffness are fixed. Only edited frame zero and edited static reference context enter the 50-step autonomous rollout.

| Arm | Objective | Proposal unit |
| --- | --- | --- |
| `baseline` | Mean fixed calibrated high-minus-low latent projection at frames 1, 5, 10, 20, 50 | One movable node |
| `direct_p` | Physical decoded boundary-strain OLS p over frames 10–50 | One movable node |
| `group5` | Baseline objective | Consecutive groups of five from each full ranked list; last may be shorter |
| `local_direction` | Same latent projection with calibration direction frozen for one full sweep | One movable node |

The direct objective uses `p=-b_y/b_x`, where each slope is the intercept-bearing OLS slope against frame index 10–50. It uses the original quantile-0.1 side IDs and edited frame-zero boundary spans. The decoder target is denormalized by the frozen target mean/std; normalized delta is multiplied by the **live edited normalized reference span**, added to the edited normalized reference position, then inverted with the frozen physical reference half extent and center. Reject any proposal with nonfinite slopes or `b_x >= -1e-8` per frame. The fitted slopes and p are recorded for original and frozen final designs in every arm.

The local arm splits calibration IDs 60–79 at their calibration-only physical-p median into ten lower and ten higher. At each sweep start, it selects the nearest five in each half by mean squared latent distance across the five prescribed frames after standardizing by calibration-path SD (over all 20 IDs and five frames, separately per latent coordinate); ID breaks ties. It forms a unit high-minus-low direction at each frame and freezes those five directions through ranking, proposal, and acceptance. Each reset's objective jump is recorded. A jump never triggers stopping.

Each arm has at most 3,000 attempted movable-node slots and 20 full movable-node passes. A five-node group costs five slots and may move each node by at most 0.01 original mean rest length in the full-gradient proposal. A blocked full proposal tries x-only and y-only partial gradients, each with eight halvings; zero-gradient group members remain stationary. Every accepted proposal passes original-to-current and incremental strict geometry, including periodic spring crossings, and improves the current frozen scalar objective by more than `1e-12`. Stopping is only the slot/pass cap or a complete pass without acceptance. The results record attempted slots, group attempts, accepted edits, objective calls made in update/acceptance, runtime, and failures. Group steps can have larger combined displacement than a single-node step despite equal attempted slots.

Exactly 12 arm designs and three pristine originals are predeclared. The global merge hashes every exported network and script before the physics jobs. Final LAMMPS runs use each original's paired thermal seed, 51 frames at 200-MD cadence, all-frame geometry audit, and the same physical boundary-strain OLS10–50. The collector retains all 15 outcomes, including infeasibility and physical failures. No physical result informs an edit, restart, stop, or selection.
