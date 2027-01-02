---
status: active
date: 2027-01-01
phase: 2
owner: jorge
---

# Status

Current state of the UQ + active-learning project. Update this file when a
decision is taken or a gate changes; leave history to the ADRs and run folders.

## Settled

| Topic | Decision | Record |
|---|---|---|
| Study design | Train on bulk LiF; calibrate and test on independent bulk replicas; evaluate along a graded shift (variable-cell bulk → F-doped Li, Li metal → LiF/Li film); LLPR and NLL shallow-ensemble baselines | [ADR-0007](decisions/ADR-0007-bulk-trained-shift-ladder.md) |
| DFT settings and MD protocol | 40/320 Ry labels only; new MD with `nraise = 100`, thermostat chosen by a pilot, ideal-lattice starts; repository pseudopotentials pinned by checksum and verified by a preflight that must reproduce the old 40 Ry data | [ADR-0008](decisions/ADR-0008-40ry-labels-and-md-protocol.md) (rev. 2026-11-21) |
| Multi-head architecture | Four randomly initialised heads, frozen MACE-OMAT body, disjoint bulk LiF data (250 frames per head at 1,000 labels), force-only loss | [ADR-0001](decisions/ADR-0001-four-head-disjoint.md) (rev. 2026-11-21) |
| Role of MHC | Fixed-budget arm; not an acquisition model inside the AL loop | [ADR-0002](decisions/ADR-0002-mhc-outside-al-loop.md) |
| Active learning | Not in paper 1; deferred to a follow-up paper with new DFT labels and shifted-environment replicas. Paper 1 keeps shift-detection AUROC and risk–coverage | [ADR-0010](decisions/ADR-0010-active-learning-deferred.md) (2026-12-05) |
| Frame spacing | Fixed stride of 10 steps for training; calibration and test from independent replicas; τ reported, never used to pick the stride | [ADR-0003](decisions/ADR-0003-qe-decorrelation-stride.md) (rev. 2026-11-21) |
| Validation split | No validation-based model selection; a small unreported monitor slice only | [ADR-0004](decisions/ADR-0004-monitor-not-validation.md) |
| New data | 6 bulk LiF replicas at 142 K (stage 5) for calibration and test, split by replica; the 6 SVR runs at 300 K (stages 1 and 3) as a thermal shift; 2 optional F-doped replicas; no interface DFT | [ADR-0005](decisions/ADR-0005-replicas-over-long-runs.md) (rev. 2026-11-21), [ADR-0008](decisions/ADR-0008-40ry-labels-and-md-protocol.md) (note 2026-12-17) |
| Interface | Evaluation-only structure-shift stress test | [ADR-0006](decisions/ADR-0006-interface-in-scope.md) (rev. 2026-11-21) |
| Decision rules | Fixed before any result: primary family, verdict rules, seed-pooled two-way intervals, convergence check, secondary metrics (energies, risk–coverage, leakage trend) | [ADR-0009](decisions/ADR-0009-design-c-decision-rules.md) (accepted 2026-12-02) |
| Training plan | 5-member committee, compared at 4 members; 4 snapshots after one burn-in cycle; 4 heads in MHC and shallow-NLL; fixed optimiser steps per rung for every arm; seed sets 123–127, 223–227, 323–327; settings of all 12 nodes | [ADR-0007](decisions/ADR-0007-bulk-trained-shift-ladder.md) (rev. 2026-12-02), [experiments/PLAN.md](experiments/PLAN.md) |

## Measured so far

- **The frozen-body arms are not converged (2026-12-31, run `3a2d546c`):** four
  last layers solved to convergence on the probe's body reach 1.32 meV/Å on the
  time block at 1,000 labels, against 6.64 for the probe and 4.66 for
  `shallow-nll`. They are redone with a solved last layer (ADR-0009, amendment
  of 2026-12-31).
- **Solved readouts at 1,000 labels, seed set 1 (2026-12-31, run `03fc4871`):**
  time-block force RMSE 1.04 meV/Å for `probe-solved`, 1.10 for
  `shallow-solved`, 1.21 for `mhc-solved`, against 1.92 for four committee
  members. The checks of the amendment pass.
- **Solved readouts at every label count and seed set (2026-12-31, run
  `51efc483`):** the error is the same at 250, 500, 1,000 and 1,536 labels
  (probe 1.04 meV/Å on the time block), so it is set by the frozen body and not
  by the labels. These arms need no cluster job. The committee and the snapshots
  at the other label counts and seed sets still wait for the cluster.
- **Committee with solved last layers (2027-01-01, run `f5e1e080`, 1,000 labels,
  seed set 1):** 1.16 meV/Å on the time block instead of 1.92, still above the
  probe's 1.04, and worse than before on the four other sets (F-doped Li 123
  instead of 28). The committee keeps its original last layers. The
  next entry tests a fine-tune that starts from the solved probe.
- **One member fine-tuned from the solved probe (2027-01-01, run `6bf27e2b`,
  1,000 labels):** 1.025 meV/Å on the time block against 1.038 at its start: no
  gain by the reading fixed in advance. The two-epoch trial chose the smallest
  learning rate (4·10⁻⁶) and the body's weights moved by only 0.3 %, so larger
  rates are still untested. The committee's rate (5·10⁻⁴) ruins the good start
  within two epochs.
- **Weight penalty too strong in every full fine-tune (2027-01-01, run
  `b34f6d86`):** larger rates from the solved probe do not help (1.041 at
  2·10⁻⁵, 1.313 at 10⁻⁴, from 1.038), because the default weight decay
  (5·10⁻⁷) is about 14,000 times the force loss with our force weight of 1. The
  trainer shrinks the weights instead of fitting the forces. The committee and
  snapshots of `a1184679` and of the 11 cluster nodes have the same setting. The
  ranking of frozen body against full fine-tuning is on hold until a repeat
  without the penalty.
- **Committee recipe without the penalty (2027-01-01, run `61915c8d`, one
  member, 1,000 labels):** 0.99 meV/Å on the time block instead of 1.97, and
  lower on all four other sets. The committee and snapshots of `a1184679` and
  the 11 cluster nodes need the corrected recipe (`--weight-decay 0`). A frozen
  body no longer ranks above full fine-tuning.
- **Fine-tuning from the solved probe without the penalty (2027-01-01, run
  `ba36af4b`, one member, 1,000 labels):** 0.990 meV/Å at 2·10⁻⁵ and 0.958 at
  10⁻⁴ on the time block, from 1.038: inside the 10 % margin, but lower on every
  set at 10⁻⁴. The penalty is confirmed as the cause of the rising error. Every
  training of a full model before 2027-01-01 has the flaw (committees,
  snapshots, both random-head variants, training from random weights).
- **Correlation review (2026-11-21):** the estimator is correct, but none of
  the old source runs meets its assumptions.
  - Bulk at 30 Ry is a barely damped cell oscillation that starts at
    −406 kbar.
  - F-doped Li and the interface drift under Andersen collisions at every step
    (QE's default `nraise = 1`).
  - Document: [`methods/autocorrelation.md`](methods/autocorrelation.md).
- **Basis-set stress:** the same bulk LiF cell is at −406 kbar at 30 Ry and
  −35 kbar at 40 Ry. All 20–30 Ry runs are therefore excluded
  ([ADR-0008](decisions/ADR-0008-40ry-labels-and-md-protocol.md)).
- **Stages 1 and 2 (2026-12-04):** SVR chosen for the new runs. 40 Ry accepted:
  the force RMSE against 80 Ry is 2.2–4.4 meV/Å in the four environments (limit
  10), and a 4×4×4 grid changes forces by at most 3.6 meV/Å.
- **Training configurations (2026-12-16):** the old Andersen runs sample half
  their set temperature; the training pool averages 142 K
  ([ADR-0008](decisions/ADR-0008-40ry-labels-and-md-protocol.md)).
- **MHC-4D at 1,000 labels** (retired interim dataset, 30 Ry labels; fails its
  own H3 calibration rule):
  - 33.25 meV/Å test force RMSE;
  - within-group Spearman 0.589 (bulk) / 0.106 (F-doped).

  Not comparable with the new design. Run:
  [`exp-03-mhc/runs/2026-11-06-mhc4d`](experiments/exp-03-mhc/runs/2026-11-06-mhc4d/README.md).

## Open

| Question | Why it is open | Next action |
|---|---|---|
| Do the 142 K replicas sample the training pool's configurations? | Stage 5 was sent to the cluster on 2026-12-17; no output by 2026-12-30 | When it arrives, apply the match rule of [ADR-0008](decisions/ADR-0008-40ry-labels-and-md-protocol.md) (note 2026-12-17) |
| Is the frozen body or the head split the bottleneck? | Only the 1,000-label pipeline check exists (seed set 1) | Train the other nodes; compare probe, MHC and committee on the test replicas |
| Does uncertainty improve acquisition? | Deferred to a follow-up paper ([ADR-0010](decisions/ADR-0010-active-learning-deferred.md)) | None for paper 1 |

## Next

Updated 2026-12-30. The baseline trains on data that already exists (the
40 Ry training pool and the shift sets); only calibration and the
in-distribution test wait for the replicas.

1. `L1000-s1` ran on a rented A40 on 2026-12-18 (run `a1184679`, outputs in
   `cluster_outputs/runpod-gpu/`). Its committee of five stands; its snapshot
   run failed rule 2 as first written by 0.4 points, and its repeat with a
   second burn-in cycle (run `ea7fedf3`, 2026-12-19) by 0.2 points. Same-epoch
   members of the two runs differ by up to 5.6 %, so rule 2 was amended on
   2026-12-19 to a fitted trend over the four members (ADR-0009 amendment of
   that date). Both runs pass it; the node keeps `a1184679`. The cluster's 11
   GPU nodes are submitted together from the tag `cluster-run-5` (2026-12-20;
   waves merged 2026-12-19). It trains exactly as `cluster-run-3`; `-4` added
   the amended rule 2, the σ floor and the QE stage 6 defect jobs, and `-5`
   adds `scripts/cluster_run.sh`, one command that stages, runs the smoke check,
   submits the 11 nodes after it, uploads finished nodes and resubmits stopped
   ones. The tag was moved on 2026-12-30 (before: 1f4270a) to a script that
   stops when staging fails, can restart after a failed smoke check and lets
   each job try to upload its own results; the training code is the same. No cluster GPU result had
   arrived by 2026-12-30.
2. Baseline (1,000 labels, seed set 1): done 2026-12-03 and used as the
   pipeline check of ADR-0009 rule 10. Its committee and snapshot run are
   retrained at the new sizes in node `L1000-s1`.
3. Stage 3 (5 bulk replicas) received 2026-12-15. Mean temperature passes the
   ADR-0008 safeguard and the trend check fails; the replicas are kept with
   that caveat (ADR-0008 note 2026-12-15). They are a thermal shift, not
   in-distribution data: the training run samples 142 K (note 2026-12-16).
4. Stage 5: 6 bulk replicas at 142 K for calibration and test, sent to the
   cluster on 2026-12-17 ([`run_qe_stage5.md`](../runs/run_qe_stage5.md)); no
   output by 2026-12-30. When they arrive: `cluster_inventory.py ingest`, then `replica_match_check.py`, then
   the dataset build with the thermal shift set.
5. Evaluation-only rerun of the baseline once the stage 5 replicas arrive:
   calibration, the in-distribution test and the leakage comparison.
6. The other 11 nodes (rungs and seed sets; table in
   [experiments/PLAN.md](experiments/PLAN.md)), plus any convergence control
   that ADR-0009 rule 1 calls for.
