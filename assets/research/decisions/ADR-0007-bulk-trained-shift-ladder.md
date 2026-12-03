---
status: accepted
date: 2026-11-21
revised: 2026-12-02
phase: 2
owner: jorge
supersedes: —
superseded_by: —
---

> **Revised 2026-12-03 (frozen-body budgets corrected).** Item 3 of the
> 2026-12-02 note was wrong. MACE trains every MHC head on every batch, so an
> MHC head gets about 3,750 optimiser updates, four times the probe's and the
> shallow ensemble's 940. From 2026-12-03 the probe and the shallow ensemble
> run the MHC's epochs at every rung: 240, 120, 60 and 39 at 250, 500, 1,000
> and 1,536 labels. The shallow ensemble's first half is its MSE warm-up. The
> committee with re-initialised readouts runs once, at 1,000 labels, because
> the baseline committee collapsed. Reasons and the decision:
> [ADR-0009](ADR-0009-design-c-decision-rules.md), 2026-12-03 note.
>
> Also decided by the owner on 2026-12-03: the boron systems are not
> retrained (no boron in the training element table). Trained arms skip the
> boron sets, and only the zero-shot model is evaluated on them, at no extra
> cost. The remaining 11 rung and seed-set nodes run on the owner's cluster.

> **Revised 2026-12-02 (seed sets and the other rungs).** Recorded before any
> design-C result:
>
> 1. The three seed sets are 123/124/125, 223/224/225 and 323/324/325. No seed
>    is shared between sets, so no committee member, bootstrap draw or head
>    initialisation repeats across replicates. The values are otherwise
>    arbitrary: numpy and torch hash the seed, so nearby seeds give unrelated
>    streams.
> 2. Each seed set also redraws the MHC head split and the LLPR
>    training-frame subset: `uq_compare --split-seed` now defaults to the first
>    seed of the set instead of a fixed 20251027.
> 3. The frozen-body arms keep their ≈ 940 optimiser steps per head at every
>    rung: MHC 240, 120 and 39 epochs at 250, 500 and 1,536 labels; the
>    shallow ensemble and the probe 60, 30 and 10.
> 4. The MHC split stays disjoint at every rung, so the arm is the same along
>    the label curve. At 250 labels each head has about 62 frames, and the
>    runner's warning that an overlapping split suits that size is expected.
>
> The settings of all 12 nodes are tabulated in
> [experiments/PLAN.md](../experiments/PLAN.md).

> **Revised 2026-11-29 (committee decisions).** The owner decided the three
> items left open on 2026-11-27 (reasons in methods/ensemble-diversity.md §5):
>
> 1. The committee has three members, as the run settings already have. This
>    matches the three snapshot members; the MHC and the shallow ensemble keep
>    four heads, and the paper reports that mismatch.
> 2. The baseline has no committee with re-initialised readouts. One runs, at
>    1,000 labels, only if the baseline committee collapses on the
>    in-distribution test set: member error correlation ≥ 0.95 or ensemble
>    RMSE ≥ 0.99 × best member RMSE (`uq_metrics.ensemble_diversity`).
> 3. Every rung keeps the optimiser steps of the 1,000-label node: full
>    fine-tunes run `--epochs` 204, 102 and 33 at 250, 500 and 1,536 labels, so
>    the snapshot cycles are 68, 34 and 11 epochs, each with one burn-in cycle.

> **Revised 2026-11-27 (ensemble diversity).** The arms are unchanged. After
> exp-02's snapshots matched its committee, the reasons were reviewed in
> literature/REVIEW.md §14 and the arms' diversity in
> methods/ensemble-diversity.md. Three requirements are added:
>
> 1. Snapshot members come from converged cycles. One burn-in cycle is trained
>    and discarded (`--snapshot-burn-in-cycles 1`), and each label rung keeps
>    the optimiser steps per cycle of the 1,000-label node
>    (`--snapshot-cycle-epochs`).
> 2. Every ensemble arm saves each member's force errors and reports the
>    diversity diagnostics of methods/ensemble-diversity.md §4 on every set and
>    rung (`uq_metrics.ensemble_diversity`, `uq_metrics.shift_growth`). They are
>    reported and discussed, not used as gates.
> 3. The committee keeps its block bootstrap. Its lack of diversity from
>    initialisation is reported as a property of fine-tuning from one
>    checkpoint, not corrected.
>
> Left open on 2026-11-27 and decided on 2026-11-29 (above): the committee
> size and a committee variant with each member's readout re-initialised.
> Earlier versions are in git history.

> **Revised 2026-11-23:** the first shift was described as "bulk LiF at
> ≈ 162 K". Its frames have larger forces than the 300 K run, so it is now
> described as a variable-cell, unthermostatted state shift. Nothing else
> changed.

# ADR-0007: Train on bulk LiF and evaluate along a graded shift

## Context

The correlation review
([methods/autocorrelation.md](../methods/autocorrelation.md)) showed that none
of the existing trajectories supports decorrelated calibration and test splits:
- bulk is a coherent cell oscillation at 30 Ry;
- F-doped Li and the interface drift, under overdamped Andersen dynamics.

Making F-doped Li and the interface in-distribution environments would need
about 110 node-days of new DFT, about 90 of them for the interface alone.

Recent work on uncertainty for foundation MLIPs identifies out-of-distribution
behaviour as the open question. It also uses cheap last-layer methods (LLPR,
shallow ensembles) as standard comparisons. Four designs were weighed:
- A: bulk only;
- B: bulk-trained plus a shift ladder from existing data;
- C: B plus targeted DFT;
- D: the original three-environment plan.

The project owner chose C on 2026-11-21.

## Decision

- **Training:** bulk LiF only, from `LIF64_KJPAW_FINAL` (40 Ry, NVT 300 K).
- **Calibration and test in distribution:** six new, independent bulk LiF
  replicas at 300 K (three each), split by replica
  ([ADR-0005](ADR-0005-replicas-over-long-runs.md)).
- **Evaluation-only shift ladder.** No training or calibration on these sets:
  1. thermodynamic state: bulk LiF from a variable-cell run without a
     thermostat (`LIF64_KJPAW_NPT_FINAL`; kinetic ≈ 160 K, 2 % denser, yet
     larger forces than the 300 K run);
  2. chemistry: F-doped Li (`LIWITHF_KJPAW_FINAL`, plus 2 optional replicas)
     and Li metal (`BCC_54_KJPAW_FINAL`);
  3. structure: the LiF/Li film (`LIFINTERFACE_KJPAW_V2`), as a stress test;
  4. appendix only: the boron systems.
- **Arms:**
  - independent fine-tuning committee;
  - snapshot ensemble;
  - frozen-body multi-head committee;
  - frozen probe;
  - two baselines: LLPR and a shallow ensemble trained with a Gaussian NLL
    loss.
- **Not included:**
  - training on F-doped Li or the interface;
  - new interface DFT;
  - any transport, SEI or physical-interface claim.

Data roles, stages and costs:
[`datasets/shift-ladder-40ry/PLAN.md`](../datasets/shift-ladder-40ry/PLAN.md).

## Evidence

- Correlation and drift checks of every candidate run:
  [methods/autocorrelation.md](../methods/autocorrelation.md) and the run
  survey in the plan.
- Shallow ensembles share the backbone and train only the last layer,
  jointly, with an NLL loss
  ([How to Train a Shallow Ensemble](https://www.alphaxiv.org/abs/2602.15747)).
  That is structurally close to the frozen-body multi-head arm.
- LLPR-driven active learning for foundation fine-tuning
  ([Full-data accuracy with fewer labels](https://www.alphaxiv.org/abs/2607.14486)).
- Most post-hoc uncertainty methods for MLIPs are evaluated in domain
  ([Towards OOD UQ via pre-training](https://www.alphaxiv.org/abs/2610.41801)).

## Consequences

- Cross-environment calibration is measured as degradation under shift, not
  as in-distribution calibration in each environment. The charter's questions
  are reworded accordingly.
- Every model result so far must be rerun. This costs GPU time, not DFT.
  (Corrected 2026-11-27: only MHC-4D used 30 Ry labels. exp-01, exp-02 and
  the pilot used 40 Ry labels, but trained on F-doped and interface frames and
  split single trajectories in time.)
- [ADR-0001](ADR-0001-four-head-disjoint.md) changes: the heads train on bulk
  only.
- [ADR-0006](ADR-0006-interface-in-scope.md) changes: the interface becomes a
  stress test.
- If the bulk replicas still decorrelate slowly, the in-distribution intervals
  stay wide. The shift results are less sensitive to this, because they
  compare sets rather than estimate coverage.
