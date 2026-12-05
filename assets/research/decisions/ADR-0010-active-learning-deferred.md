---
status: accepted
date: 2026-12-05
phase: 4
owner: jorge
supersedes: —
superseded_by: —
---

# ADR-0010: Defer active learning to a follow-up paper

The owner delegated this decision on 2026-12-05. The analysis is the memo
`decisions/al-scope-memo.md` in the project's artifacts folder.

## Context

Charter question 3 asks whether uncertainty-driven acquisition beats random
acquisition at equal label budget. The paper draft puts active learning (AL)
in its title. Design C changed what an AL study can show:

- **No design-C protocol exists.** The only AL protocol
  (`experiments/exp-04-active-learning/PROTOCOL.md`, v3) predates design C. It
  assumes a pool spread over bulk LiF, F-doped Li and the interface, with
  batches stratified by environment. Design C trains on bulk LiF only
  ([ADR-0007](ADR-0007-bulk-trained-shift-ladder.md)), and
  [ADR-0009](ADR-0009-design-c-decision-rules.md) leaves AL out until it has
  its own pre-registration.
- **The bulk pool is one correlated trajectory.** It holds 1,536 frames with a
  force correlation time of about 720 steps
  (`datasets/shift-ladder-40ry/PLAN.md`), so at most a few dozen independent
  stretches. On a pool that redundant, uncertainty-driven picks have little room
  to beat evenly spaced random picks. The planned remedy, adding half of each
  shift set to the pool (`experiments/PLAN.md`, step 5), breaks the bulk-only
  premise. It would also test on the time-adjacent half of the same
  trajectories, which is the leakage design C measures.
- **The acquisition arm is not settled.** The baseline committee collapsed
  (member error correlation 0.994). The re-init committee and the shallow
  ensemble failed their convergence screens. The repair checks of 2026-12-05
  are still running.
- **Cost.** By the memo's estimate, a retrospective loop meeting design C's
  standard (3 seed sets, a matched random control per arm) needs about
  300 A40-hours, 2.5 times the roughly 120 A40-hours of core work left. One
  seed set (about 100 A40-hours) would be exploratory under ADR-0009. Online AL
  with new labels needs new DFT and held-out replicas for every shifted
  environment, and [ADR-0005](ADR-0005-replicas-over-long-runs.md) rules out
  new interface DFT.

## Decision

Paper 1 has no AL study, retrospective or online. Charter question 3 moves to
a follow-up paper with its own design: new DFT labels and independent replicas
for the shifted environments, and an acquisition arm chosen from paper 1's
verdicts.

Paper 1 keeps the measures already in design C that bear on acquisition: the
shift-detection AUROC of σ (ADR-0009 rule 5) and the risk–coverage of
force error (rule 12). They are reported as properties of σ, not as an AL result.
Question 4 reports cost per retrain and per pool inference, not per
acquisition cycle.

**Not changed:** the arms, the rungs and seed sets, the 11 remaining nodes, QE
stage 3, and the repair checks of 2026-12-05.

## Evidence

- `experiments/exp-04-active-learning/PROTOCOL.md` (v3, pre-design-C pool).
- ADR-0009, section "Not included".
- `datasets/shift-ladder-40ry/PLAN.md` (training pool and its correlation).
- The baseline and follow-up runs at 1,000 labels (pipeline check; used here only
  to show that the acquisition arm is not settled, not as results).

## Consequences

- The core study needs no extra compute, and the paper's claims match what
  design C can test.
- The title, abstract, research questions and AL sections of the draft change
  at the planned design-C rewrite, after results. Until then the draft is out
  of date on this point.
- Cost of being wrong: a reviewer may ask for an AL result. The answer is the
  shift-detection and risk–coverage results, plus published AL work for
  fine-tuned foundation models. If the arms separate clearly, the follow-up
  paper starts from the best arm.
- `exp-04-active-learning/PROTOCOL.md` is superseded for paper 1, and ADR-0002's
  loop rules apply only to the follow-up.
