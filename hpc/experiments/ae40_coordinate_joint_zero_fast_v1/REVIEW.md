# ae40_coordinate_joint_zero_fast_v1 primary review

Question: Can the validated incremental geometry checker speed a further, identical ML-only zero-K joint continuation from every predetermined zero_v1 terminal?

Starts: raw `sweep240` position deltas and physical-spring delta-K vectors for node_low 85, 107, 115, copied with stage/receipt hashes after parent stage 107 succeeds. The parent job ledger and completed 85/115 stage hashes are pinned in `protocol.json`; parent 107's completed stage hash is recorded in the immutable runtime input snapshot. A carried early terminal remains in the cohort if feasible, with actual completed sweeps recorded. No LAMMPS outcome is read to select starts.

Frozen objective: same AE40 seed123/count40, same propagator, calibrated high-minus-low latent projection at autonomous frames 1/5/10/20/50, same absolute physical-K route. Each new stage checks parent raw Q parity at 1e-10 before search. No model training or architecture change.

Updates: 120 additional full sweeps and at most 18,000 additional node attempts per ID; one independent K attempt after each node attempt. Node step max 0.01 original mean rest, eight halvings, full/x/y fallback. K step max 0.001 original mean K, eight halvings, bounds `[0,K0+0.2 mean K0]`, no removed edges. Both node and K accept only Q decrease >1e-12. Stop at full sweep without node or K acceptance. The incremental checker is used inside node-trial calls in each isolated stage process; unknown previous states are fully certified and invalid previous states fall back to the full checker. Final raw and exported geometry is checked by the historical full gate. No existing running source is modified.

Predeclared outputs: nominal additional 60/120 endpoints `sweep300`/`sweep360` (actual totals reported for carried parent/early stop), all six edited designs plus three pristine originals globally frozen before paired 51-frame final-only LAMMPS. Original fixed boundary sides, OLS frames 10–50 p ratio and all-frame geometry audit stay unchanged. Original physical runs are retained in this independent nine-condition receipt; parent physical results never choose or revise a design.

Resources: parent-freeze 1 CPU/8 GB/1 h, three stage jobs 4 CPU/16 GB/72 h, merge and physical/collector 4 CPU/8 GB, `mendels_q`, `free:shared`, normal Zeus submission. The frozen source snapshot, primary review receipt, accepted scheduler IDs, parent input snapshot, stage receipts, global design freeze, and all final outcomes are preserved.
