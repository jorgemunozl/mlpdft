---
status: active
date: 2026-11-23
phase: 2
owner: jorge
supersedes: ../archive/2026-11-21-experiments-plan-interim.md
superseded_by: —
---

# UQ experiments on the 40 Ry shift-ladder dataset

**Design:** [ADR-0007](../decisions/ADR-0007-bulk-trained-shift-ladder.md)
(train on bulk LiF, evaluate along a graded shift) and
[ADR-0008](../decisions/ADR-0008-40ry-labels-and-md-protocol.md) (40 Ry labels).
**Data:** [`datasets/shift-ladder-40ry/CURATION.md`](../datasets/shift-ladder-40ry/CURATION.md).
**Code:**
- training: `src/mlpdft/uq_compare.py`;
- evaluation: `src/mlpdft/uq_evaluate.py`;
- metrics: `src/mlpdft/uq_metrics.py`.

## Arms

All arms start from MACE-OMAT-medium.

| Arm | Training | Uncertainty |
|---|---|---|
| `committee` | 5 independent full fine-tunes (different seeds; 3 before 2026-12-11, ADR-0009) | spread of members |
| `committee-reinit` | the committee with each member's readout drawn from its seed; once, at 1,000 labels, because the baseline committee collapsed (ADR-0009, 2026-12-03) | spread of members |
| `snapshots` | one full fine-tune with warm restarts, 4 snapshots (3 before 2026-12-11) | spread of snapshots |
| `mhc` | frozen body, 4 random heads on disjoint quarters of the pool ([ADR-0001](../decisions/ADR-0001-four-head-disjoint.md)) | spread of heads |
| `shallow-nll` | frozen body, 4 heads on all frames, trained jointly with a Gaussian NLL | spread of heads |
| `lastlayer-frozen`, `lastlayer-finetuned` | 4 last-layer weight vectors on a fixed model (the probe; committee member 123), trained jointly with the loss of `shallow-nll`; exploratory, once, at 1,000 labels (ADR-0009, 2026-12-31) | spread of members |
| `frozen-probe` | frozen body, 1 head on all frames | none; accuracy control |
| `llpr` | last-layer prediction rigidity on the probe | analytic σ |
| `probe-solved`, `llpr-solved`, `mhc-solved`, `shallow-solved` | the four frozen-body arms with the last layer solved instead of trained by Adam; they replace `frozen-probe`, `llpr`, `mhc` and `shallow-nll` in the comparisons if they pass the checks of the amendment (ADR-0009, 2026-12-31) | as the original arm |
| `zero-shot` | none | accuracy reference |

`shallow-nll` and `llpr` are the baselines reviewers expect (method note:
`methods/baselines.md`, written with the implementation).

## Training

- **Pool:** `train_pool`, 1,536 frames.
- **Label rungs:** 250, 500, 1,000 and 1,536 frames, evenly spaced through
  the pool.
- **Recipes** (revised 2026-11-24 for cost; `configs/shift_ladder/node.env`):
  - float32 for every arm;
  - fixed budgets and the last epoch is the model, with no per-epoch
    validation (ADR-0004, revised 2026-11-24);
  - full fine-tunes: 51 epochs, lr 5e-4. These are the committee members and
    the snapshot run. The snapshot run is 5 cycles of 17 epochs; the first is
    a discarded burn-in, and the members come from epochs 33, 50, 67 and 84
    (ADR-0007, revised 2026-11-27; a fourth kept cycle of the same length
    added 2026-12-11, ADR-0009);
  - frozen-body arms: force-only, lr 1e-3, batch 16, 60 epochs at 1,000
    labels. MACE trains every MHC head on every batch, so each MHC head gets
    about 3,750 optimiser updates, and so do the probe and each shallow head
    at the same epochs (ADR-0009, 2026-12-03; the 15 epochs used before gave
    them a quarter of that). The shallow ensemble first trains its heads for
    60 epochs with MACE's own trainer (the MHC recipe, every head on every
    frame), then for 30 epochs on the Gaussian NLL from lr 5e-4
    (`--shallow-epochs 90 --shallow-warmup-fraction 0.6667
    --shallow-warmup-trainer mace --shallow-nll-lr 5e-4`, ADR-0009,
    2026-12-04);
  - other rungs keep the number of optimizer steps, not the number of epochs,
    so small rungs are not under-trained. Full fine-tunes run `--epochs` 204,
    102 and 33 at 250, 500 and 1,536 labels, so the snapshot cycles are 68, 34
    and 11 epochs, each with one burn-in cycle (ADR-0007, revised
    2026-11-29). MHC and probe run 240, 120 and 39 epochs (ADR-0007, revised
    2026-12-03); shallow-nll runs 360, 180 and 59, two thirds of them warm-up;
  - every model passes the convergence check of ADR-0009 rule 1, which the
    runner applies after each arm group (`convergence.json`). An arm that
    fails its screen gets one control run with twice the epochs.
- **Seeds:** three seed sets, 123-127, 223-227 and 323-327 (three seeds each
  before 2026-12-11; the first three keep their bootstrap draws). The
  committee uses all five seeds of its set; every other arm uses the first.
  The MHC head split and the LLPR frame subset follow the first seed, so each
  set redraws them (ADR-0007, revised 2026-12-02).

### Settings of the 12 nodes

**Since 2027-01-01 the nodes train only the committee and the snapshots, without
the weight penalty** (`--weight-decay 0`; [ADR-0009](../decisions/ADR-0009-design-c-decision-rules.md),
amendment of that date). Each arm of a node comes from:

| Arm | Source | State |
|---|---|---|
| zero-shot | `baseline-1000-s1` (the same model for every node) | done |
| probe, LLPR, MHC and shallow ensemble, with solved last layers | `03fc4871` (1,000 labels, seed set 1), `51efc483` (the 11 other nodes) | done |
| committee (5 members), snapshots (4) | the cluster, run ids `L<labels>-s<set>-wd0`, all 12 nodes | waits for the corrected version |

The version to send is the tag `cluster-run-7`, set once the owner approves it
([runbook](../../runs/run_shift_ladder_slurm.md)). Its script cancels the jobs of
`cluster-run-5`, whose trainings have the flaw. One node takes about 5.2 h on an
A40 (snapshots 1.3 h, committee 3.9 h). Before it is sent, the pilot of the
ADR-0009 amendment may still change the force and energy weights or the learning
rate.

The rest of this section describes the nodes as planned in December. The epochs of
the committee and the snapshots and the seed sets still hold; the columns for MHC,
probe and shallow-nll, the source table and the tag are history.

Each node changes only `LABELS`, `SEEDS` and the epoch options of
`EXTRA_ARGS` in `configs/shift_ladder/node.env`; everything else is as in the
baseline.

| Rung (`LABELS`) | `--epochs` (snapshot cycle) | `--mhc-epochs`, `--probe-epochs` | `--shallow-epochs` (warm-up + NLL) |
|---:|---:|---:|---:|
| 250 | 204 (68) | 240 | 360 (240 + 120) |
| 500 | 102 (34) | 120 | 180 (120 + 60) |
| 1,000 (baseline) | 51 (17) | 60 | 90 (60 + 30) |
| 1,536 | 33 (11) | 39 | 59 (39 + 20) |

Each rung runs once per seed set: `SEEDS=123,124,125,126,127`,
`223,...,227` and `323,...,327`, with `--snapshot-count 4` and
`--snapshot-cycle-epochs` set to the cycle in the table. The 11 nodes after the baseline have their settings in
`configs/shift_ladder/nodes/L<labels>-s<set>.env` and run on the owner's
cluster (ADR-0007, 2026-12-03). At batch 16, with MACE dropping the last partial batch, every
budget gives 3,060–3,170 optimiser steps per full fine-tune (no replay data),
and 3,600–3,740 for every frozen-body head: each MHC head is updated on
every batch, and the probe and the shallow heads see every batch. The
1,000-label node with seed set 1 is the baseline. It ran on 2026-12-03 with
the probe and the shallow ensemble at 15 epochs; its follow-up node reruns
them at 60 and runs `committee-reinit` (ADR-0009, 2026-12-03).

That node therefore comes from three runs in the results repository. Each arm
is taken from the run below and never from another, because
`baseline-1000-s1/metrics_all.json` still holds the superseded probe, LLPR and
shallow-nll results (pre-flight audit, 2026-12-10):

| Arm | Folder in the results repository | Code |
|---|---|---|
| zero-shot, mhc | `baseline-1000-s1` | d4cad27 |
| frozen-probe, llpr | `followup-1000-s1` | 14085fa |
| shallow-nll | `shallow-mace-1000-s1` | 84d7ed9 |
| committee (5 members), snapshots (4) | `a1184679-522d-4dd4-9164-e549b30254b2` (RunPod A40, node `L1000-s1`) | 1c69b28 (main 6b32c28 with the node's settings) |

The 3-member committee and 3-snapshot run in `baseline-1000-s1` are
superseded by node `L1000-s1` (ADR-0009, 2026-12-11). The repeat of its
snapshot run with two burn-in cycles, `ea7fedf3-2581-4eec-b860-40334c6f1834`
(code d45be1f), is a reported repeat only: under rule 2 as amended on
2026-12-19 the one-cycle run passes and stays the node's snapshot run.

The cluster runs the tagged commit `cluster-run-5` (2026-12-20, moved 2026-12-30 for script fixes only; it trains
exactly as `cluster-run-3`, which added the corrected reference energies of
ADR-0008, result note 2026-12-17; `-4` added the scoring of 2026-12-19 and
`-5` the single command `scripts/cluster_run.sh`): the 11 nodes are submitted together (2026-12-19; until then
wave 1 was the three new rungs of seed set 1 and wave 2 waited for their
convergence screens). A seed-set-1 control that fails ADR-0009 rule 3 then
repeats only that arm group in seed sets 2 and 3 at that rung
(`assets/runs/run_shift_ladder_slurm.md`). `L1000-s1` ran on a rented A40
on 2026-12-18 (code `cluster-run-3`); the amended rule 2 was applied to its
outputs with the current `mlpdft.convergence_check`.

## Evaluation

`uq_evaluate.py` evaluates every arm on every set:
- in distribution: calibration and test replicas, once they exist;
- `test_timeblock`;
- the four shift sets;
- ~~the two boron sets, for the appendix~~: dropped 2026-12-05; the fine-tuned
  models carry only Li and F, and `uq_evaluate.py` skips the sets.

| Question (charter) | Measure |
|---|---|
| Ranking within each set | Spearman of error vs σ, per frame and per atom |
| Calibration in distribution and under shift | NLL, miscalibration area, 1σ/2σ coverage, raw and after α fitted on the calibration replicas; split-conformal 90 % coverage |
| Does σ flag the shift? | AUROC of per-frame σ, in-distribution test vs each shift set |
| Leakage from single-trajectory splits | the same metrics on `test_timeblock` vs the test replicas; force RMSE per time block of each single-trajectory set (secondary) |
| Secondary (ADR-0009 rule 12) | energy bias, raw and centred energy RMSE, energy ranking; risk–coverage of force RMSE |
| Cost | GPU-hours per arm, rung and seed set |

Every ensemble enters the primary comparisons with 4 members: snapshots,
MHC and shallow-nll as trained, the committee as `committee@k4`, the mean
over its five 4-of-5 subsets (ADR-0009, 2026-12-11). The full 5-member
committee and the 3- and 2-member curves of every ensemble are reported
beside them.

Intervals come from a block bootstrap:
- in distribution: replicas are the blocks;
- single trajectories: blocks of 1,000 SCF steps.

Arms are compared pairwise on the same frames.

## Order of runs

1. **Baseline:** all arms at 1,000 labels, seed set 1. This checks the whole
   pipeline on the GPU. Until the replicas exist, the evaluation is raw (no
   α), with `test_timeblock` as the in-distribution reference.
2. **Rungs** 250, 500 and 1,536 as siblings of the baseline, seed set 1.
3. **Seed sets 2 and 3** for every rung.
4. **Evaluation-only rerun** when the replicas arrive: calibration, the
   in-distribution test set, and the leakage comparison.
5. **Retrospective active learning** (charter Q3): *deferred to a follow-up
   paper, not part of paper 1 ([ADR-0010](../decisions/ADR-0010-active-learning-deferred.md), 2026-12-05).*
   The earlier plan, kept for reference:
   - Start from 100 bulk frames.
   - The pool holds the rest of `train_pool` plus half of each shift set; the
     other halves are kept for testing.
   - Compare committee- and snapshot-driven acquisition against random
     ([ADR-0002](../decisions/ADR-0002-mhc-outside-al-loop.md)).
   - The protocol will be revised in `exp-04-active-learning/`.

## Compute

- One A40-class GPU per run.
- **Baseline:** on a rented A40 within 12 h. A 30-minute smoke run
  (`configs/shift_ladder/smoke.env`) checks every arm and projects the
  baseline time from measured timings. The baseline itself takes about 8 h and
  stops at a 10.5 h deadline. Each arm group is uploaded as soon as it
  finishes. Runbook: `assets/runs/run_shift_ladder_runpod.md`.
- **The other 11 runs** (rungs and seed sets) are scheduled from the
  baseline's measured cost, on the cluster or later rentals.
- Nothing heavy runs on the local machine.
- The GitHub repository is public, so the datasets are not committed. They
  reach the GPU through the transport chosen with the backend.
