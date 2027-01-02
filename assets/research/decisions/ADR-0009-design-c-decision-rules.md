---
status: accepted
date: 2026-11-27
phase: 2
owner: jorge
supersedes: —
superseded_by: —
---

# ADR-0009: Fix the decision rules of design C before any result

> **Amendment 2027-01-01 (corrected cluster nodes, training check).** Written
> after the two results below and before any node trains with the corrected
> recipe. No replica result has been seen.
> - **What is trained again.** The committee and the snapshots of all 12 nodes,
>   with `--weight-decay 0` as the only change to their recipe: same learning
>   rate (5·10⁻⁴), batch size, epochs, seeds, bootstrap draws and evaluation.
>   `L1000-s1` joins them because `a1184679` has the flaw. The arms on the frozen
>   body are not trained there; they come from `03fc4871` and `51efc483`. Run ids
>   end in `-wd0`, so no folder of the earlier version can be taken for a result
>   of this one. `scripts/cluster_run.sh` cancels the earlier version's jobs.
> - **Training check, new part of rule 1.** The convergence check passed every
>   flawed training: it asks whether a loss still falls and compares a run with a
>   longer one of itself, never with what the model should reach. Every full
>   fine-tune must now end with (a) a training loss at most 10 % above that of
>   its lowest epoch and (b) a training force RMSE of at most 1.02 meV/Å. The
>   limit is 5 % above the frozen body with a solved last layer, which has 0.970
>   to 0.971 at all four label counts. Applied to the saved runs, the check fails
>   every committee, snapshot, random-head and from-scratch training with the
>   penalty (1.78 meV/Å and more) and the penalised fine-tune at 10⁻⁴ (1.23). It
>   passes the three trainings without the penalty (0.89 to 0.91).
> - **Stop on the penalty.** `uq_compare` stops when the weight penalty exceeds
>   1 % of the training loss, at the first step or in any later epoch. This also
>   catches the two penalised runs at small learning rates, which pass the
>   training check. Its default weight decay is now 0.
> - **After a failure.** If the committee's first member fails the check, the
>   other four are not trained and the node stops there. Snapshots that fail it
>   are still evaluated and uploaded. Either way the node reports `failed`, and
>   the recipe is examined before its results are used.
> - **Audit of every other training setting.** No second error of this size.
>   Settings kept, with their limits:
>   - *Adam's constant (10⁻⁸)* is a hidden scale of the loss, like the weight
>     decay. At the end of `61915c8d`, 88 % of the gradient's components are
>     smaller than it (two frames), so late progress is slowed. See the pilot.
>   - *The learning rate* was chosen with the penalty on. See the pilot.
>   - *Bootstrap blocks of 5 frames* span 308, 154, 77 and 50 MD steps at 250,
>     500, 1,000 and 1,536 labels. The committee's spread therefore changes with
>     the label count and with the block's length in time. ADR-0007 fixed the
>     blocks before any result, so they stay, and the paper has to state this
>     limit.
>   - *Single precision* rounds total energies in steps of 0.03 meV/atom. Energy
>     errors below that are not interpreted. Forces are not affected.
>   - *The snapshots' lowest learning rate* in each cycle differs with the label
>     count (1.3·10⁻⁶ to 1.1·10⁻⁵).
> - **Pilot before the nodes, reading fixed now; it needs the owner's approval
>   of rented GPUs.** Three trainings at 1,000 labels, seed set 1:
>   - member 123 with force and energy weights of 100 instead of 1, which equals
>     an Adam constant of 10⁻¹⁰ (100 is MACE's default force weight);
>   - member 123 at a learning rate of 10⁻⁴;
>   - the snapshot run of node `L1000-s1` as it stands, which no run has tested.
>
>   The two variants are compared with `61915c8d` on the 385 frames of the rung
>   that member 123's bootstrap leaves out. The monitor frames may not choose a
>   setting (ADR-0004), and the test sets do not either. A variant replaces the
>   recipe of all 12 nodes only if its force RMSE there is at least 10 % lower,
>   the lower one if both are; repeats of one recipe have differed by up to
>   5.6 %. The snapshot run has to pass the training check. Without the pilot,
>   or with a smaller gain, the recipe above stands.
> - **Expectation, stated in advance.** The committee's spread near bulk LiF will
>   probably stay well below its error. The members of `61915c8d` and `ba36af4b`
>   (10⁻⁴), trained from different starts at different rates, share most of their
>   error on the time block: correlation 0.91, and the mean of the two models has
>   0.95 meV/Å against 0.99 and 0.96.
> - **What the common error is not.** It is not noise from the SCF cycle (its
>   autocorrelation between frames 10 MD steps apart is 0.93). A periodic
>   function of each atom's position within the DFT grid explains at most 0.5 %
>   of its variance. On the five frames of the bulk cutoff test the models are
>   within 0.87 to 0.95 meV/Å of the 40 Ry forces, which themselves differ by
>   2.2 meV/Å from the 80 Ry ones.

> **Result 2027-01-01 (fine-tuning from the solved probe without the weight
> penalty): the penalty explains the rising error, and a good start gives small
> gains on every set.** Run `ba36af4b`, 1,000 labels, member 123 of seed set 1,
> `--weight-decay 0` as the only change against run `b34f6d86`. The readings are
> those of the note below.
> - **Force RMSE, meV/Å,** one model per column, all on the same frames:
>
>   | Set | `probe-start` | 2·10⁻⁵ | 10⁻⁴ | Committee's recipe (`61915c8d`) |
>   |---|---|---|---|---|
>   | Time block | 1.038 | 0.990 (−5 %) | 0.958 (−8 %) | 0.986 (−5 %) |
>   | Variable-cell bulk | 1.537 | 1.487 (−3 %) | 1.380 (−10 %) | 1.539 (0 %) |
>   | F-doped Li | 27.3 | 27.0 (−1 %) | 25.1 (−8 %) | 13.5 (−50 %) |
>   | Li metal | 16.2 | 15.8 (−2 %) | 14.3 (−12 %) | 8.2 (−49 %) |
>   | Interface | 66.7 | 66.7 (0 %) | 65.1 (−2 %) | 82.2 (+23 %) |
>
> - **Reading of the cause:** at 10⁻⁴ the error on the training frames ends at
>   0.886 meV/Å, below its start (0.967) and far below the value with the penalty
>   (1.224). The penalty explains the rising error. The penalised weights keep
>   their norm, and move by 0.2 to 1.9 % of it in the three runs without the
>   penalty, against 72 % in the committee's member with it.
> - **Reading of fine-tuning from the solved probe:** both rates fall between
>   0.94 and 1.15 on the time block: no gain beyond the 10 % margin, for about six
>   times the cost. At 10⁻⁴ the error is lower on all five sets and in every
>   block, by 2 to 12 %, and beyond the margin on the variable-cell bulk and Li
>   metal. No set gets worse, so there is no trade-off.
> - **Side by side.** On the time block the frozen body and the three full
>   fine-tunes lie between 0.96 and 1.04 meV/Å. Away from bulk LiF the recipe
>   matters more: the committee's recipe has half the error on F-doped Li and Li
>   metal and 23 % more on the interface. With one seed, recipe and chance are
>   not separated.
> - **Scope of the flaw.** A force weight of 1 with a decay of 5·10⁻⁷ was used in
>   every training of a full model: the committees (`baseline-1000-s1`,
>   `e860bd4b`, `a1184679`), the snapshots (`baseline-1000-s1`, `a1184679`,
>   `ea7fedf3`), both variants with random heads (`followup-1000-s1`,
>   `forcefirst-1000-s1`) and the training from random weights (`cb0b600c`,
>   `1948e906`, `0613739a`), whose failed convergence control may be a
>   consequence. Everything computed from them is open again, including the
>   300 K evaluation `063fa306` and the solved committee `f5e1e080`. Heads on the
>   frozen body are not affected: MACE applies no decay to the readouts.
> - **Left over.** The loss still jumps on the first optimiser steps at every
>   rate (2,400-fold at 10⁻⁴), and again near step 425 at 10⁻⁴ with and without
>   the penalty. It recovers each time.

> **Result 2027-01-01 (the committee's recipe without the weight penalty): the
> penalty doubled the committee's error.** Run `61915c8d`, 1,000 labels, member
> 123 of seed set 1, `--weight-decay 0` as the only change. The readings are
> those of the note below; its two runs from the solved probe are reported
> separately.
> - **Force RMSE, meV/Å.** One model per column. `probe-start` is the frozen
>   body with its last layer solved on the same frames.
>
>   | Set | With the penalty | Without | Change | `probe-start` | Without, against it |
>   |---|---|---|---|---|---|
>   | Time block | 1.97 | 0.99 | −50 % | 1.04 | −5 % |
>   | Variable-cell bulk | 2.50 | 1.54 | −39 % | 1.54 | 0 % |
>   | F-doped Li | 27.0 | 13.5 | −50 % | 27.3 | −50 % |
>   | Li metal | 14.2 | 8.2 | −42 % | 16.2 | −49 % |
>   | Interface | 90.2 | 82.2 | −9 % | 66.7 | +23 % |
>
>   The member without the penalty is better than the one with it in all four
>   blocks of every set. The 95 % block-bootstrap interval of the time-block
>   change is −52 to −48 %.
> - **Reading fixed in advance:** 0.99 is below 1.77, so the penalty harmed the
>   committee. The committee and snapshots of `a1184679`, and the cluster nodes
>   of `cluster-run-5`, need the corrected recipe.
> - **Consequence.** The ranking of a frozen body above full fine-tuning does
>   not hold: with this one member the two are close on bulk LiF, fine-tuning
>   has half the error on F-doped Li and Li metal, and the frozen body is better
>   on the interface. Uncertainty results of the committee and the snapshots
>   are open again as well.
> - **Checks.** The member's frames are byte for byte those of `a1184679`, and
>   the first validation error repeats (7.17 meV/Å). The penalised weights keep
>   their norm within 0.5 % (they lost 73 % before), and the training loss now
>   falls until the last epoch (4.0·10⁻⁷, 1.7·10⁻⁶ before).
> - **Limit.** One member, one seed, one label count. The loss still jumps in the
>   first four epochs at this learning rate.

> **Note 2027-01-01 (full fine-tuning without the weight penalty), approved by
> the owner.** Written before its runs. Exploratory: no rule, threshold or arm of
> the primary family changes, and no replica result has been seen.
> - **Why.** The result below finds that the default weight decay (5·10⁻⁷)
>   outweighs the force loss in every full fine-tune of this study. Whether that
>   is why the fine-tuned models are worse than the frozen body is an inference
>   until the same training is repeated without it.
> - **Recipe.** Member 123 of run `a1184679` on its own frames, 51 epochs, with
>   `--weight-decay 0` as the only change, three times:
>   - `committee`, one member: the committee's own recipe, from the foundation
>     model at 5·10⁻⁴ (reference-energy shift −3.08096);
>   - `probe-finetuned-2e-5` and `probe-finetuned-1e-4`: the recipe of run
>     `b34f6d86`, from the solved probe.
> - **Checks.** The member's frames are those of `a1184679`, and the first
>   validation errors repeat the earlier runs (7.17 and 0.96 meV/Å).
> - **Reading of the cause, fixed now.** The penalty explains the rising error
>   if the 10⁻⁴ run ends with a training force RMSE below its start (0.967
>   meV/Å; 1.224 with the penalty). If it still ends above, the explanation is
>   wrong or incomplete.
> - **Reading of the committee's recipe, fixed now,** from the time-block force
>   RMSE of the member (1.97 meV/Å with the penalty):
>   - at most 1.77 (10 % better): the penalty harmed the committee. The cluster
>     nodes and the committee and snapshots of `a1184679` need the corrected
>     recipe;
>   - above 1.77: the penalty is not the main reason for the committee's error.
>     The learning rate and AMSGrad are examined before any node is trained.
> - **Reading of fine-tuning from the solved probe, fixed now,** from the
>   time-block force RMSE of each rate (1.038 meV/Å at the start): below 0.94 at
>   either rate, a full fine-tune beats the frozen body and the paper cannot rank
>   the frozen body above it; 0.94 to 1.15 at both, no gain for about six times
>   the cost; above 1.15 at a rate, that rate makes the good start worse. The
>   other four sets are read against `probe-start`, within 10 % counting as
>   equal, and a gain on the time block with a loss above 10 % elsewhere is a
>   trade-off.
> - **Limits, stated in advance.** One member, one seed, one label count; a gain
>   needs a second seed. The learning rate of the committee's recipe was chosen
>   with the penalty on and is not tuned again here.

> **Result 2027-01-01 (two larger learning rates from the solved probe): no
> gain, and the reason is a flaw in the training set-up: the weight penalty
> outweighs the force loss.** Run `b34f6d86`, 1,000 labels, member 123 of seed
> set 1. The recipe and the readings are those of the note below.
> - **Force RMSE, meV/Å** (change against `probe-start`):
>
>   | Set | `probe-start` | 2·10⁻⁵ | 10⁻⁴ |
>   |---|---|---|---|
>   | Time block | 1.038 | 1.041 (+0.3 %) | 1.313 (+27 %) |
>   | Variable-cell bulk | 1.537 | 1.446 (−5.9 %) | 1.641 (+6.8 %) |
>   | F-doped Li | 27.3 | 24.4 (−10.6 %) | 27.7 (+1.3 %) |
>   | Li metal | 16.2 | 16.8 (+3.6 %) | 19.9 (+23 %) |
>   | Interface | 66.7 | 77.1 (+16 %) | 94.6 (+42 %) |
>
> - **Readings fixed in advance:** no gain on the time block at 2·10⁻⁵, with a
>   loss above 10 % on the interface and a gain of 10.6 % on F-doped Li; 10⁻⁴
>   makes the good start worse. `probe-start` repeats run `6bf27e2b` within
>   2·10⁻⁵ eV/Å.
> - **Why this is not evidence about full fine-tuning.** At 10⁻⁴ the error on
>   the training frames themselves rises, from 0.967 to 1.224 meV/Å, and the
>   training loss climbs steadily from epoch 2 (4.9·10⁻⁷) to epoch 50
>   (7.5·10⁻⁷) while the learning rate falls. The trainer minimises the force
>   and energy loss plus ½·5·10⁻⁷·|w|² over the interaction and product weights.
>   At the start that penalty is 6.8·10⁻³, about 14,000 times the loss of
>   4.7·10⁻⁷. These weights lose 3, 11 and 39 % of their squared norm at 4·10⁻⁶,
>   2·10⁻⁵ and 10⁻⁴, and 73 % in the committee's member 123. On three training
>   frames near the start, the penalty's gradient exceeds the force loss's on
>   96 % of them (2.8 times in norm).
> - **Where it comes from.** 5·10⁻⁷ is MACE's default, but its default force
>   weight is 100 and ours is 1, and a foundation model starts at an error of a
>   few meV/Å, so the loss is tiny.
> - **Reach.** Every arm trained in full by `mlpdft.uq_compare` has this
>   setting: the committee and the snapshots of run `a1184679`, and the
>   committee and snapshots of the 11 cluster nodes (`cluster-run-5`). The arms
>   with a solved last layer do not use this trainer. The statement that a
>   frozen body beats full fine-tuning, and the reading of run `f5e1e080` that
>   fine-tuning makes worse features, are on hold until the same training is
>   repeated without the penalty. That the penalty is the whole cause is an
>   inference until then; AMSGrad's memory of the first large steps may also
>   slow the training.

> **Note 2027-01-01 (two larger learning rates from the solved probe), approved
> by the owner.** Written before its run. Exploratory: no rule, threshold or arm
> of the primary family changes, and no replica result has been seen.
> - **Why.** The result below found no gain, but with a learning rate (4·10⁻⁶)
>   that moved the body's weights by only 0.3 %. Whether a full fine-tune can
>   beat the frozen body needs rates that move the model.
> - **Recipe.** The same member, frames, start, trainer, loss, batch size and 51
>   epochs as run `6bf27e2b`, once at 2·10⁻⁵ and once at 10⁻⁴. No trial selects
>   between them and both are reported: `probe-finetuned-2e-5` and
>   `probe-finetuned-1e-4`, next to `probe-start`. The last layer is not solved
>   again, because that changed nothing in `6bf27e2b`.
> - **Check.** `probe-start` repeats the scores of run `6bf27e2b`.
> - **Reading, fixed now,** from the time-block force RMSE of each rate (the
>   start has 1.038 meV/Å):
>   - below 0.94 at either rate: a full fine-tune beats the frozen body once it
>     starts well, so the committee's recipe was poor and the paper cannot rank
>     a frozen body above full fine-tuning;
>   - 0.94 to 1.15 at both: no gain at any of the three rates tried over the 51
>     epochs, for about six times the cost;
>   - above 1.15 at a rate: that rate makes the good start worse.
>   The other four sets are read set by set against `probe-start`, which saw the
>   same frames; within 10 % counts as equal. A gain on the time block with a
>   loss of more than 10 % on another set is a trade-off and is reported as one.
> - **Limits, stated in advance.** One member, one seed, one label count. Taking
>   the better of two rates on the test set favours fine-tuning, so "no gain" is
>   the safer of the two conclusions, and a gain would need a second seed.

> **Result 2027-01-01 (fine-tuning from the solved probe): no gain, but the
> rule chose a learning rate so small that the model barely moved.** Run
> `6bf27e2b`, 1,000 labels, member 123 of seed set 1. The recipe and the
> readings are those of the note below.
> - **Force RMSE, meV/Å:**
>
>   | Set | Member as trained | `probe-start` | `probe-finetuned` | Change | `probe-solved` |
>   |---|---|---|---|---|---|
>   | Time block | 1.97 | 1.038 | 1.025 | −1.2 % | 1.041 |
>   | Variable-cell bulk | 2.50 | 1.537 | 1.499 | −2.5 % | 1.57 |
>   | F-doped Li | 27.0 | 27.3 | 25.9 | −5.1 % | 23.3 |
>   | Li metal | 14.2 | 16.2 | 16.1 | −0.9 % | 13.5 |
>   | Interface | 90.2 | 66.7 | 69.1 | +3.7 % | 64.1 |
>
>   The change is against `probe-start`, which saw the same 615 distinct frames.
>   `probe-solved` saw all 1,000. The sign of each change is the same in all
>   four blocks of its set.
> - **Reading fixed in advance:** 1.025 falls between 0.94 and 1.15: no gain on
>   the training state for about six times the cost. Against its own start the
>   fine-tune is within 10 % on the other four sets as well. Against
>   `probe-solved` it is 11 % worse on F-doped Li and 19 % worse on Li metal,
>   but the start already was (17 % and 20 %), so this comes from the fewer
>   frames and not from the fine-tuning.
> - **Why this does not close the question.** The two-epoch trial gave 1.678,
>   0.996, 0.9666 and 0.9664 meV/Å on the training frames for 5·10⁻⁴, 10⁻⁴,
>   2·10⁻⁵ and 4·10⁻⁶, from 0.967 at the start. The smallest rate won by 0.0001
>   meV/Å, at the edge of the grid. With it the body's weights changed by 0.3 %
>   (12 % for the member as trained) and the training error fell only to 0.955.
>   The run shows that a gentle fine-tune does no harm. It does not show that a
>   larger rate, such as 2·10⁻⁵ or 10⁻⁴ over the 51 epochs, cannot help.
> - **The committee's rate undoes the good start.** At 5·10⁻⁴ two epochs take
>   the training error from 0.97 to 1.68 meV/Å, most of the way to the 1.78 to
>   1.90 of the members as trained. This points to the rate, rather than the
>   starting model, as what sets the committee's error.
> - **Solving the last layer again changes nothing** (1.026 on the time block):
>   the largest penalty of the grid wins, so the fitted weights stay those of
>   the fine-tune.
> - **Limit.** The trainer sums the reference energies in single precision, so
>   the start has an energy error of 0.32 meV/atom (0.02 in double precision).
>   In the trial it was gone after two epochs.

> **Note 2027-01-01 (fine-tuning from the solved probe), approved by the
> owner.** Written before its run. Exploratory: no rule, threshold or arm of the
> primary family changes, and no replica result has been seen.
> - **Why.** The result below leaves one objection open: the committee was
>   trained badly. Its training loss jumps about 40-fold in the first step and
>   barely moves between the third and the last of its 51 epochs, and it ends
>   above the frozen probe's training error. Probing first and fine-tuning
>   afterwards is the published remedy
>   (https://www.alphaxiv.org/abs/2202.10054).
> - **Recipe** (`src/mlpdft/probe_finetune.py`). Member 123 of run `a1184679`
>   again, on its own block bootstrap, with the committee's trainer, loss,
>   batch size and 51 epochs. Two things differ. (1) It starts from the
>   foundation model with its last layer solved on the member's own frames (the
>   rule of `probe-solved`); the reference energies take out that model's mean
>   energy error on those frames (−3.4547 instead of −3.0810 eV/atom). (2) The
>   learning rate: 5·10⁻⁴ (the committee's), 10⁻⁴, 2·10⁻⁵ and 4·10⁻⁶ are each
>   tried for two epochs, and the one with the lowest force error on the
>   member's training frames is used for the 51.
> - **Arms,** one model each: `probe-start`, `probe-finetuned`, and
>   `probe-finetuned-solved` (its last layer solved again, descriptive).
> - **Check.** MACE's own first evaluation shows a force error near the probe's
>   and an energy error near zero: the training starts from the given model.
> - **Reading, fixed now,** from the time-block force RMSE of `probe-finetuned`
>   against the solved probe (1.04 meV/Å; the member as trained has 1.97):
>   - below 0.94: a full fine-tune beats the frozen body once it starts well,
>     so the committee's recipe was poor and the paper cannot rank a frozen body
>     above full fine-tuning;
>   - 0.94 to 1.15: no gain on the training state for about six times the cost;
>   - above 1.15: fine-tuning makes a good start worse.
>   The other four sets are read the same way, set by set, within 10 % of the
>   probe's error counting as equal. A gain on the time block with a loss on
>   them is a trade-off and is reported as one.
> - **Limits, stated in advance.** One member, one seed, one label count, four
>   learning rates, and a two-epoch trial favours small rates. A good result
>   says the recipe can be better, not what a committee of such models gives.

> **Result 2027-01-01 (committee with solved last layers): the last layer
> explains most of the gap on the time block, not all of it, and solving it
> ruins the committee away from the training state.** Run `f5e1e080`, 1,000
> labels, seed set 1. The recipe and the readings are those of the note below.
> - **Force RMSE, meV/Å:**
>
>   | Set | `committee@k4` | `committee-solved@k4` | `probe-solved` |
>   |---|---|---|---|
>   | Time block | 1.92 | 1.16 | 1.04 |
>   | Variable-cell bulk | 2.46 | 3.29 | 1.57 |
>   | F-doped Li | 27.6 | 123.3 | 23.3 |
>   | Li metal | 14.5 | 66.1 | 13.5 |
>   | Interface | 92.6 | 143.2 | 64.1 |
>
> - **Reading fixed in advance:** 1.158 falls between 1.15 and 1.73, close to
>   the lower limit: the last layer explains part of the gap (87 % of it).
>   The rest is small but steady: all five members together minus the probe is
>   0.12 meV/Å, 95 % block-bootstrap interval 0.10 to 0.13 over only four time
>   blocks, and the probe is lower in all four. On every other set the probe is
>   lower in every block.
> - **The fine-tuned bodies are the worse features here.** With its last layer
>   solved each body still fits its own training frames less well than the
>   foundation model's body (1.12 to 1.14 against 0.97 meV/Å). One member with a
>   solved last layer has 1.15 to 1.18 on the time block.
> - **No penalty saves it.** Along the penalty path (eight values, one per two
>   decades, mean of five members) the smallest error on each set is 1.13 / 2.19
>   / 26.6 / 13.6 / 69.5, never below the probe's. The penalties that are best
>   on the other four sets give 1.43 to 1.90 on the time block. Cross-validation on frames
>   the body was trained on chose a penalty too small for the other sets, as the
>   note below expected.
> - **Uncertainty.** The raw spread of the solved committee still covers 7 % of
>   the time-block errors at 1σ (6 % as trained, 69 % for `llpr-solved`). On the
>   variable-cell bulk the per-frame ρ is 0.96 (0.63 as trained), beside errors
>   that are a third larger.
> - **Checks.** All pass: saved models within 0.04 meV/Å (RMS) of the linear
>   predictions, `committee` equal to run `a1184679` on every set, no penalty at
>   the edge of its grid.
> - **What it does not show.** That a frozen body beats full fine-tuning in
>   general. It shows it for this recipe, which starts from the foundation
>   model's last layer and trains body and last layer together for 51 epochs.
>   Its training error (1.78 to 1.90) is above the probe's, so the recipe stops
>   short of what the model can fit. Starting the fine-tune from the solved
>   probe is the known remedy for fine-tuning that distorts pretrained features
>   (https://www.alphaxiv.org/abs/2202.10054) and was not tried.
> - **Use.** `committee` stays the reference arm with its original last layers:
>   solving them makes it worse on four of five sets.
> - **Cost.** 5 A40 minutes per member for derivatives and fit.

> **Note 2027-01-01 (committee with solved last layers), approved by the owner.**
> Written before its run. No rule, threshold or arm of the primary family
> changes, and no replica result has been seen.
> - **Why.** The solved frozen-body arms are more accurate than `committee@k4`
>   (time block 1.04 against 1.92 meV/Å), but the committee's own last layers
>   still come from Adam. The comparison therefore mixes two things: a frozen
>   against a fine-tuned body, and a solved against an unsolved last layer.
> - **Recipe** (`src/mlpdft/solved_committee.py`). Each of the five members of
>   run `a1184679` (1,000 labels, seed set 1) keeps its own body and hidden
>   readout layer. Its last layer (144 weights) is solved as in `probe-solved`:
>   penalised least squares on the forces of the member's own training frames
>   (its block bootstrap; a frame drawn twice counts twice), the penalty pulling
>   towards the member's own trained last layer, chosen by five-fold
>   cross-validation over contiguous blocks with the one-standard-error rule.
>   Nothing else is trained and no other set is used.
> - **Arms.** `committee-solved`, and `committee` scored again by the same run.
> - **Checks.** (a) The saved models reproduce the linear predictions within
>   0.1 meV/Å (RMS); (b) `committee` has the force errors of run `a1184679`; (c)
>   no penalty at the edge of its grid.
> - **Reading, fixed now,** from the time-block force RMSE of
>   `committee-solved@k4`, the mean over the four-member subsets, against
>   `probe-solved` (1.04 meV/Å):
>   - above 1.73 (less than 10 % below 1.92): the last layer does not explain
>     the gap, and fine-tuning the body costs accuracy on this data;
>   - within 10 % of 1.04 (0.94 to 1.15): equally accurate, and the cheap
>     methods win on cost only;
>   - below 0.94: full fine-tuning is the more accurate, and the earlier order
>     came from unsolved last layers;
>   - between 1.15 and 1.73: the last layer explains part of the gap.
>   The other four sets are reported beside it, and so is one member against the
>   probe, because a mean of four models is more accurate than one.
> - **Expectation.** About 1.1 on the time block and worse than the committee
>   far from bulk LiF. This comes from a result already seen: four last layers on
>   member 123, trained by likelihood without a penalty in run `3a2d546c`, gave
>   1.13 on the time block, 2.85 on variable-cell bulk, 114 on F-doped Li, 46 on
>   Li metal and 126 on the interface.
> - **Seen while testing the code,** after the recipe and the readings were
>   committed (5bdf501) and with nothing changed since: member 123 on the
>   derivatives saved by `3a2d546c` goes from 1.97 to 1.18 meV/Å on the time
>   block (training 1.12, cross-validated 1.15).
> - **Known limit.** The body of each member was trained on the same frames that
>   choose the penalty, so the cross-validated error is too optimistic and the
>   penalty may come out too small for other states of matter. The error of every
>   set along the penalty path is reported as a description.
> - One label count and one seed set; whether `committee-solved` takes the place
>   of `committee` anywhere is the owner's decision after the result.

> **Result 2026-12-31 (solved readouts, all label counts and seed sets): the
> error does not depend on the number of labels from 250 to 1,536.** Run
> `51efc483`, 11 combinations; the recipe is the one of the amendment below.
> Seed set 1 at 1,000 labels is run `03fc4871`. No replica result has been seen.
> - **Force RMSE, meV/Å,** at 250 / 500 / 1,000 / 1,536 labels, mean of three
>   seed sets (the probe is the same in every seed set):
>
>   | Set | `probe-solved`, `llpr-solved` | `shallow-solved` | `mhc-solved` | `committee@k4`, 1,000 labels, one seed set |
>   |---|---|---|---|---|
>   | Time block | 1.04 / 1.04 / 1.04 / 1.04 | 1.09 / 1.10 / 1.10 / 1.10 | 1.24 / 1.24 / 1.24 / 1.24 | 1.92 |
>   | Variable-cell bulk | 1.57 / 1.56 / 1.57 / 1.57 | 1.68 / 1.70 / 1.69 / 1.69 | 2.05 / 2.04 / 2.06 / 2.07 | 2.46 |
>   | F-doped Li | 23.3 / 23.8 / 23.3 / 23.1 | 29.7 / 29.3 / 29.0 / 29.7 | 56.9 / 54.9 / 54.8 / 54.5 | 27.6 |
>   | Li metal | 13.7 / 13.8 / 13.5 / 13.6 | 17.1 / 17.1 / 15.2 / 17.1 | 25.2 / 25.2 / 25.0 / 25.7 | 14.5 |
>   | Interface | 64.6 / 64.5 / 64.2 / 64.0 | 62.0 / 65.6 / 63.5 / 63.1 | 241.1 / 242.0 / 241.9 / 242.9 | 92.6 |
>
> - **Reading.** The probe has the same training and cross-validated error at
>   every label count (0.97 and 0.99 meV/Å). 250 frames give 48,000 force
>   components for 144 weights, so what is left is what a fixed body cannot
>   express, not a lack of labels. This holds for frames of one trajectory; the
>   smallest number that suffices was not measured.
> - **Against the committee at 1,000 labels.** `probe-solved` with 250 labels is
>   already lower on all five sets. `shallow-solved` is lower on the two bulk sets
>   and the interface in all 12 combinations, and higher on F-doped Li and Li
>   metal in 11 of 12. `mhc-solved` is lower on the two bulk sets in all 12 and
>   higher on the other three in all 12.
> - **Uncertainty.** Raw 1σ coverage on the time block stays at 0.69
>   (`llpr-solved`), 0.73 to 0.75 (`shallow-solved`) and 0.27 to 0.29
>   (`mhc-solved`) at every label count. On F-doped Li the per-frame ρ of
>   `shallow-solved` runs from −0.78 to 0.72 between seed sets, so its ranking
>   there means nothing.
> - **Checks.** All 11 fits converged with no penalty at the edge of its grid,
>   and all evaluations finished. The probe at 1,000 labels, computed again on
>   another machine, has the same error as in `03fc4871` (1.0405 on the time
>   block, at most 0.09 apart elsewhere).
> - **Cost.** Training takes 2 to 14 A40 minutes per arm and grows with the
>   labels (probe 1.9 at 250, 11.4 at 1,536). A committee member takes the same
>   number of steps at every label count.
> - **Limits.** The committee exists at one label count and one seed set, and its
>   last layers are not at their optimum either.

> **Result 2026-12-31 (solved readouts at 1,000 labels, seed set 1): the four
> checks pass, so the other 11 combinations run.** Run `03fc4871`. The recipe
> below was not changed after it.
> - **Checks.** (a) The saved models miss the linear predictions by at most
>   0.02 meV/Å (RMS). (b) `probe-solved` has time-block force RMSE 1.04 meV/Å
>   (limit 6.64). (c) The shallow fit converged in 550 iterations. (d) Any two
>   members differ on the time block by at least 0.56 meV/Å (MHC) and 1.74
>   (shallow).
> - **Force RMSE, meV/Å** (time block / variable-cell bulk / F-doped Li /
>   Li metal / interface):
>   - `probe-solved`, `llpr-solved`: 1.04 / 1.57 / 23.3 / 13.5 / 64.1
>   - `shallow-solved`: 1.10 / 1.68 / 28.1 / 14.8 / 64.8
>   - `mhc-solved`: 1.21 / 2.07 / 51.7 / 28.9 / 211.9
>   - `committee@k4`: 1.92 / 2.46 / 27.6 / 14.5 / 92.6
> - **Against the committee.** `probe-solved` is lower on all five sets, and in
>   every time block of the two bulk sets and the interface (7 of 9 for F-doped
>   Li, 9 of 10 for Li metal). `mhc-solved` is worse on the three sets with other
>   compositions, probably because its random hidden layers replace the
>   foundation model's.
> - **No near copies.** The closest training frame of a time-block frame is
>   0.044 Å away or more (RMS displacement per atom; median 0.115), against
>   0.013 between neighbours of the pool.
> - **Uncertainty.** Raw 1σ coverage on the time block: 0.69 `llpr-solved`, 0.74
>   `shallow-solved`, 0.27 `mhc-solved`, 0.06 `committee@k4`. Per-frame ρ 0.54
>   [0.17, 0.81], 0.63 [0.27, 0.74], 0.52 [0.34, 0.60] and 0.65 [0.37, 0.81]:
>   no method ranks better on this set.
> - **Penalty.** On both bulk sets the chosen penalty is within 1 % of the
>   smallest error along the path. Far from bulk LiF a stronger one would do
>   better (F-doped Li 10.3 instead of 23.3, next to 10.2 for the untrained
>   model); the training frames cannot show that.
> - **Cost, training and evaluation, A40 minutes:** `probe-solved` 8,
>   `mhc-solved` 9, `shallow-solved` 9, `llpr-solved` 20, against 185 for four
>   committee members.
> - **Limits.** One label count and one seed set. Only forces are fitted, so the
>   energies keep a constant offset per composition. The committee's last layers
>   are not at their optimum either (`lastlayer-finetuned` below), so this does
>   not show that a frozen body beats a fully fine-tuned one.

> **Amendment 2026-12-31 (solved readouts for the frozen-body arms), approved
> by the owner.** Written before its run. It was prompted by a result seen: run
> `3a2d546c` on the time-block set at 1,000 labels, seed set 1. No replica
> result (calibration or ID test) and no other rung or seed set has been seen,
> and the 11 cluster nodes run unchanged.
> - **Why.** Rule 1 repairs and reruns an arm that was not trained to
>   convergence and never reports it as evidence about a method. Its loss
>   screen passed `frozen-probe`, but a solved last layer on the same body has a
>   training error more than five times lower. `llpr`, `mhc` and `shallow-nll`
>   train readouts on that body in the same way.
> - **New arms** (`src/mlpdft/solved_readouts.py`): `probe-solved`,
>   `llpr-solved`, `mhc-solved`, `shallow-solved`. The body and the hidden layer
>   of the readouts are fixed; only the last layer (144 weights) is trained,
>   so the fit is linear in the weights and has no epochs.
>   - Probe: penalised least squares on the forces of all training frames,
>     with the foundation model's hidden layer; the penalty pulls towards the
>     foundation model's own last layer.
>   - LLPR: on that probe, covariance from all training frames, its two
>     constants from the 103 monitor frames as before.
>   - MHC: four heads on the disjoint quarters of `mhc`, each with its own
>     random hidden layer and its own random last layer as the point the
>     penalty pulls towards. Heads that shared one hidden layer would be almost
>     identical (spread 0.2 meV/Å for an error of 1.3 on the derivatives of
>     `3a2d546c`).
>   - Shallow ensemble: four last layers on the foundation model's hidden
>     layer, started from the last-layer posterior around the probe, trained
>     jointly on the Gaussian likelihood with the probe's penalty. The variance
>     floor is 10⁻⁸ eV²/Å² (0.1 meV/Å) instead of 10⁻⁶: at 1 meV/Å the floor was
>     as large as the error and the raw spread too narrow.
> - **Penalty.** Chosen per fit by five-fold cross-validation over contiguous
>   blocks of its own training frames, one-standard-error rule (the largest
>   penalty within one standard error of the smallest mean squared error). No
>   other set is used. The error of every set along the penalty path is
>   reported as a description, because `3a2d546c` was worse than the committee
>   away from bulk LiF.
> - **Checks before the other rungs and seed sets run.** (a) The saved models
>   reproduce the linear predictions; (b) `probe-solved` has a lower time-block
>   force RMSE than `frozen-probe` (6.64 meV/Å); (c) the shallow fit converges
>   (loss change below 10⁻⁶ nats per component in 50 iterations); (d) no two
>   members predict identical forces. Which method ranks or covers errors
>   better is not a check.
> - **Use.** If the checks pass, the solved arms take the places of `mhc`,
>   `llpr`, `shallow-nll` and `frozen-probe` in the primary family and in rule
>   2, at every rung and seed set. The original arms are reported beside them
>   in the supplement, with this note. The committee and the snapshots are
>   unchanged. Rule 1's loss screen does not apply to a solved fit.
> - **Cost** counts, per arm, the derivatives it needs, its fit and its
>   evaluation. Derivatives shared between arms are charged to each of them.

> **Result 2026-12-31 (last-layer shallow ensemble): the frozen-body arms were
> not converged.** Run `3a2d546c`, experiment node "Last-layer shallow ensemble".
> No rule, threshold or primary comparison is changed by this entry; what to do
> about the arms is still to be decided by the owner.
> - **The expectation in the note below was wrong.** `lastlayer-frozen` has
>   force RMSE 1.32 meV/Å on the time block, not one near the probe's 6.64
>   (`shallow-nll` 4.66, `committee@k4` 1.92). Its body is the probe's.
> - **Check.** Plain least squares on the saved derivatives, written apart from
>   the training code, gives 1.29 with 1,000 training frames and 1.34 with 10.
>   Every time-block frame is later in the trajectory than every training frame.
> - **Reading.** On the training frames the best last layer on the probe's
>   features has force RMSE 1.18 meV/Å and the probe 6.54. The second-moment
>   matrix of the force features has an eigenvalue ratio of about 2·10¹¹, and
>   the solution lies about 120 times the norm of the probe's weights away, so
>   3,720 Adam steps stop far from it. Rule 1 passed the probe (4.8 % loss fall
>   over the last quarter) because it sees slow progress, not distance from the
>   optimum. `llpr` uses the probe; `mhc` and `shallow-nll` train readouts on
>   the same frozen body with similar optimiser settings, so they are probably
>   affected too (not measured).
> - **Full fine-tunes.** `lastlayer-finetuned` reaches 1.13 meV/Å from member
>   123's 1.97, so a fine-tuned last layer is not at its optimum either.
> - **Away from bulk LiF both are worse than the committee** (force RMSE,
>   `lastlayer-frozen` / `lastlayer-finetuned` / `committee@k4`): F-doped Li
>   67.6 / 114.2 / 27.6, Li metal 48.1 / 46.3 / 14.5, interface 162.9 / 126.4 /
>   92.6. Variable-cell bulk: 2.03 / 2.85 / 2.46.
> - **Uncertainty.** Per-frame ρ on the time block 0.56 [0.37, 0.90] and 0.62
>   [0.31, 0.74]. The raw spread covers 38 % and 36 % of the errors at 1σ: the
>   variance floor of the loss (1 meV/Å) is as large as the error, and the
>   evaluator scores the spread without it. With the floor included the
>   coverage is 66 % and 94 % (1σ, 2σ). A refit on 250 frames with a floor of
>   0.1 meV/Å gives a raw coverage of 73 % and 93 %.
> - **Cost** (training of the starting model, derivatives, fit, evaluation):
>   1.40 and 1.28 GPU-hours against 3.09 for `committee@k4`, below the 50 % of
>   rule 6. Almost all of the added cost is the derivatives of 1,000 frames
>   (0.44 h), and far fewer frames give the same force error.
> - One seed, one rung, time-block set only.

> **Note 2026-12-31 (last-layer shallow ensemble, exploratory).** Made before
> its run. No rule, metric, threshold or primary comparison changes; the two
> arms below enter no verdict and `shallow-nll` stays the shallow-ensemble arm.
> - **Why.** `shallow-nll` took 5.1 GPU-hours to train at 1,000 labels (3.4 of
>   warm-up, 1.7 of likelihood training), more than four committee members
>   (about 3.0). The published shallow ensemble shares everything but
>   the last linear layer. This run asks what that cheaper form costs and
>   gives here.
> - **Recipe** (`src/mlpdft/last_layer_ensemble.py`). The starting model is
>   fixed except for the last linear map of each readout (144 weights), so the
>   forces are linear in the trained weights. Their derivatives are computed
>   once for the 1,000 training frames. Four weight vectors are drawn (seed
>   123) from the last-layer posterior of the starting model, whose two
>   constants are fitted to its force errors on the same training frames, and
>   shifted to have the starting model as their mean. They then minimise jointly
>   the loss of `shallow-nll` (Gaussian likelihood of the forces, variance floor
>   10⁻⁶ eV²/Å²) by full-batch L-BFGS until it falls by less than 10⁻⁶ nats per
>   component in 50 iterations. The last iterate is the model; no validation
>   data are used.
> - **Arms.** `lastlayer-frozen` starts from the frozen-body probe of
>   `followup-1000-s1`, `lastlayer-finetuned` from committee member 123 of
>   `L1000-s1` (run `a1184679`).
> - **What is compared**, on every set and with the evaluator unchanged: force
>   RMSE, per-frame and per-atom Spearman ρ, raw likelihood and coverage,
>   against `shallow-nll`, the probe with LLPR and `committee@k4`. **Cost** is
>   the training of the starting model plus derivatives, fit and evaluation;
>   the derivatives of the time-block set, saved for later analysis, are timed
>   apart and not counted. Rule 6 gives the scale: half of the cost of
>   `committee@k4`.
> - **Known limits, stated in advance.** The mean of the members is itself one
>   last layer on the starting model, so its training error cannot fall below
>   the least-squares last layer (recorded): `lastlayer-frozen` is expected near
>   the probe (6.64 meV/Å on the time block) and not near `shallow-nll` (4.66).
>   `lastlayer-finetuned` fits its spread to the errors of a model trained on
>   the same frames, which may be smaller than its errors on new ones. One seed
>   and one rung.

> **Note 2026-12-20 (DFT value of the bound Schottky pair).** Made before any
> design-C model has computed a defect energy. The defect energy still gets no
> verdict.
> - The owner approved our own DFT value (2026-12-20), so the escalation "a
>   miss above 0.2 eV calls for a DFT calculation" is replaced by an
>   unconditional one: stage 6 of the QE campaign
>   (`assets/quantum_expresso/campaign-2026-11/stage6_schottky_64`, written by
>   `scripts/make_qe_stage6_schottky.py`). The perfect 2x2x2 cell (64 atoms,
>   a = 4.08 Å, the training cell) and the same cell without the Li nearest its
>   centre and that Li's nearest F (62 atoms), with the settings of the labels
>   (QE 7.4, PBE, PSlibrary PAW, 40/320 Ry, 3x3x3 k-points, no symmetry); the
>   defective cell relaxed with BFGS at fixed cell to 0.01 eV/Å per force
>   component. E_S = E[62] - (31/32) E[64].
> - Every model computes the same two cells from the same starting geometry
>   (`defect_check.py --repeat 2 --a 4.08`), in addition to the 216-atom cell
>   at its own lattice constant, which stays the comparison with Yildirim et
>   al. (2015, about 1.23 eV). The DFT value is the reference for the 64-atom
>   values; the difference between each model and DFT is reported beside the
>   spread of each ensemble, with no threshold.

> **Note 2026-12-19 (`committee-scratch` stopped).** No rule, metric or
> primary comparison changes; the arm was exploratory and entered no verdict.
> - The 600-epoch control (run `cb0b600c`, note of 2026-12-11) still failed
>   rule 1: its loss fell 28.8 % over the last quarter. The epochs needed for
>   convergence are unknown, and 600 epochs cost about 6.5 h per member on one
>   GPU.
> - Members that are still learning may disagree more than converged ones
>   (inference, not measured), so a diversity comparison with unconverged
>   members would favour random initialization: the question the arm was
>   added to answer.
> - Decision: seeds 124 and 125 at 600 epochs are not trained, and no
>   retrain with the corrected reference energies is made. The paper reports
>   only the convergence control (SI table `tab:scratch`), discloses the stop
>   in Table S6 with the results already seen (three members at 300 epochs,
>   first member at 600), and adds the limitation that agreement owed to the
>   shared checkpoint cannot be separated from agreement owed to the shared
>   data (mlpdft-paper af7a8c2).

> **Note 2026-12-19 (σ floor and exploratory baselines).** Made before any
> replica result exists. No rule, metric, threshold or primary comparison
> changes; the baselines below are descriptive, labelled exploratory and used
> in no verdict.
> - **σ floor.** Every metric that divides by σ (Gaussian NLL, the α fit, the
>   miscalibration area, the conformal score) or compares an error with a
>   multiple of σ (coverage) uses max(σ, 10⁻⁹ eV/Å)
>   (`uq_metrics.SIGMA_FLOOR`). In run `a1184679` the 2-member subsets have a
>   few force components where both members predict the same float32 number,
>   so σ = 0 and `nll_raw` was NaN for `committee@k2` and `snapshots@k2` on
>   the time-block, bulk NPT and Li-metal sets. Two float32 numbers that differ
>   are at least one spacing apart (2⁻²⁸ eV/Å = 3.7·10⁻⁹ for a component of
>   0.031 eV/Å or more), and k ≤ 5 members of which one is a spacing away have
>   σ = spacing/√k ≥ 1.7·10⁻⁹ eV/Å, so below 10⁻⁹ eV/Å a spread is zero to
>   float32 resolution. The smallest non-zero σ in `a1184679` is
>   1.3·10⁻⁹ eV/Å (two members one spacing apart on a 0.016–0.031 eV/Å
>   component), so the floor raises only the σ that were exactly 0: 13, 25
>   and 2 components of `committee@k2` (time block, bulk NPT, Li metal; over
>   its 10 pairs), 3 and 4 of `snapshots@k2` (time block, bulk NPT), none
>   elsewhere. Recomputed from the saved arrays (35 arm and set rows: point
>   metrics, interval bounds, α, conformal q, AUROC), 918 of the 924 values
>   that were finite are unchanged bit for bit; the other 6 are interval
>   bounds of an `nll_raw` whose point value was NaN, taken before only from
>   the bootstrap draws that missed the zero-σ frames. The NLL-fitted α of a 2-member subset stays
>   dominated by its near-zero spreads, floor or not (most lie above float32
>   resolution: hundreds of components per set have σ < 10⁻⁶ eV/Å).
> - **Rule 1 stays visible.** NaN and inf pass through the floor. Each row of
>   `metrics.json` reports `sigma_floor` (`n_floored`, `n_zero`,
>   `n_nonfinite`; for subsets summed over them, with `n_floored_subsets`), and
>   each ensemble row `member_check` (member pairs identical on every
>   component). Non-finite σ and identical members are printed as warnings.
> - **Exploratory baselines** (a referee's request): (a) σ = c·|F_pred| per
>   atom from the committee's mean force, c fitted by NLL on the calibration
>   set, scored with the evaluator's ranking, calibration and AUROC metrics;
>   (b) the per-frame SOAP distance to the training pool (settings of
>   mlpdft-paper `figs/fig_distance.py`) as a shift detector, its AUROC
>   computed as for σ (`src/mlpdft/exploratory_baselines.py`); (c) LLPR fitted
>   on the committee's first member, a full fine-tune, with the recipe of the
>   `llpr` arm (`uq_evaluate --llpr-full-finetune`, variant `llpr-full` of the
>   committee, not pooled by `uq_inference`), for the evaluation-only rerun of
>   every node. The dry runs of (a) and (b) on `a1184679` fit c on the
>   time-block set because no calibration replica exists; they are pipeline
>   checks under rule 10.

> **Amendment 2026-12-19 (rule 2, after two failures in `L1000-s1`).** Unlike
> the notes below, this change was made after seeing results: the snapshot run
> of node `L1000-s1` failed rule 2 twice. It was made before any other node or
> any replica result exists, so the other 11 nodes are judged by a rule fixed
> in advance, and the paper's record of changes reports it.
> - **What failed.** Run `a1184679` (one burn-in cycle): the last member was
>   5.4 % better than the previous one on `test_timeblock`. Its repeat with two
>   burn-in cycles, run `ea7fedf3`: 5.2 %. The limit was 5 %.
> - **Why the old test cannot work.** Training on the GPU is not
>   bit-reproducible: the two runs share seed, frames and schedule, yet differ
>   from epoch 0. Members at the same epoch differ between them by −5.6, −3.4
>   and +4.7 % (epochs 50, 67, 84), so one member's RMSE carries about 3.3 %
>   of noise and the difference of two members about 4.7 %, the size of the
>   limit. The members go up and down rather than falling: 2.166, 2.397,
>   2.257, 2.141 and 2.263, 2.180, 2.241, 2.129 meV/Å.
> - **New rule 2.** Fit a least-squares line to the kept members' force RMSE
>   on the in-distribution reference set against their cycle index. The run
>   fails if the line falls by more than 3 % per cycle of the members' mean
>   RMSE, about twice the slope's standard error under that noise
>   (3.3 %/√5 ≈ 1.5 %). The consequence of a failure is unchanged, and the
>   fall between the last two members is still reported
>   (`src/mlpdft/convergence_check.py`).
> - **Verdict.** Both runs pass, at 1.0 and 1.5 % per cycle. The node keeps the
>   recipe of every other node, one burn-in cycle, so its snapshot run is
>   `a1184679`; `ea7fedf3` is reported as a repeat in the supplement.
> - **Descriptive, used in no verdict.** On the far sets every cycle makes the
>   members worse: Li metal 13.1 → 27.0 meV/Å from epoch 33 to 101, F-doped Li
>   24.3 → 35.2. Same-epoch members of the two runs agree there within 4.1 %,
>   so this trend is reproducible, unlike the in-distribution differences.
>   The ensemble with two burn-in cycles has force RMSE 2.19, 2.77, 30.06,
>   19.79 and 97.20 meV/Å (time block, bulk NPT, F-doped Li, Li metal,
>   interface) against 2.21, 2.73, 27.61, 15.72 and 94.01 with one. Extra
>   burn-in would therefore penalise snapshots on the far sets, and part of the
>   snapshot spread there comes from this training trend.

> **Note 2026-12-19 (reference set of rules 2 and 3, from the second manuscript
> review).** Rules 2 (snapshot members) and 3 (convergence control) decide
> training budgets, yet their "in-distribution reference set" was the replica
> test set once it exists, which would let test frames shape the models and
> contradicts rule 1 (no test or shift frame is used to fit anything). They now
> read the calibration replicas; the time-block set still stands in until the
> replicas exist, so every verdict made so far is unchanged. Made before any
> replica exists. The calibration replicas already fit the rescaling, so no new
> set is spent. `uq_evaluate` writes the calibration set as `id_reference_set`.

> **Revised 2026-12-17 (implementation choices and descriptive additions from
> the manuscript review).** Made before any number on a replica exists. No rule, metric, threshold
> or primary comparison changes.
> - **Reference.** `committee@k4` is the reference of every comparison, also
>   in accuracy and cost, not only in the primary family. Its force RMSE is the
>   mean over the five 4-of-5 subsets. Its cost is the GPU-hours of four of the
>   five members.
> - **Ranking diagnostics**, reported beside every ρ and used in no verdict:
>   the coefficient of variation of the per-frame force RMSE (`err_cv`) and the
>   effective number of frames N/(2τ) (`n_eff`). A low ρ on a set whose error
>   hardly varies is reported as uninformative. In the pipeline check most sets
>   hold 4 to 16 effective frames, and the committee's error on the film varies
>   by 0.5 %.
> - **Order of the shift sets.** "Larger shift" means a larger measured
>   distance to the training pool in SOAP space (mlpdft-paper
>   `figs/fig_distance.py`), not the order of ADR-0007. Median per frame:
>   pool 0.0055, time block 0.0056, thermal 0.010, state 0.013, film 0.52,
>   F-doped Li 0.98, Li metal 0.99. So there are two near sets and three far ones, and the
>   film is nearer than both Li sets. The order is the same for two other
>   descriptor settings and for the whole pool.
> - **Time blocks** start at the first frame of a set and none is shorter than
>   the block length; the rest of the run joins the last one. They used to be
>   cut at multiples of the block length, which left short blocks at both ends.
> - **Film.** Its energy falls during the whole run, so time blocks are not
>   repeated samples. It gets the interval over seed sets only.
> - **AUROC on the thermal set** keeps the cells of rule 5 (3 test replicas ×
>   3 seed sets). A version with one cell per thermal replica (6 × 3) is
>   reported without a verdict.
> - **Calibration** gets no verdict on a shift set, as rule 4 says; the code
>   now enforces it.
> - **Resolution of the design.** With 3 × 3 cells the interval excludes zero
>   in 80 % of the draws only for a true difference of 2.0 to 3.0 standard
>   deviations of one cell (4.5 to 8.1 at the first Holm step). Table:
>   [`interval-coverage`](../experiments/interval-coverage/README.md).
> - **Schottky pair energy** moves from the supplement to the main text. It
>   stays secondary and gets no verdict.

> **Revised 2026-12-17 (the data behind the ID test, and a thermal shift).**
> The training run samples configurations at 142 K, not 300 K
> ([ADR-0008](ADR-0008-40ry-labels-and-md-protocol.md), notes 2026-12-16 and
> 2026-12-17). Made before any number on a replica exists; no rule, metric or
> threshold below changes.
> - **Calibration set:** s108, s109, s110. **ID test:** s111, s112, s113.
>   Both are new SVR replicas at 142 K.
> - **New shift set, thermal:** the six 300 K SVR runs (s101, s103–s107), 1,200
>   frames. It is the only shift set made of independent trajectories, so its
>   data unit is the replica (6 × 3 cells). α and the conformal multiplier
>   come from the calibration set unchanged. Like every shift set it is
>   exploratory. The Andersen pilot s102 is not used.
> - **`test_timeblock`** keeps its role in rule 10. It also controls for the
>   change of thermostat, because it comes from the training run itself: it
>   shares the pool's thermostat but not its independence, and the replicas
>   the reverse. It is still never reported as ID performance.
> - The result of the match check fixed in ADR-0008 is reported with the
>   first ID number, whatever it is.

> **Recorded 2026-12-11 (rule-3 control of `committee-scratch`: failed).**
> The owner asked for the control (2026-12-11), as the 2026-12-07 note
> requires.
> - Run `cb0b600c` (HF `li-f-uq-shift-ladder-runs/cb0b600c-…`, revision
>   ebae80a): seed 123 only (`--first-member-only`), 600 epochs, lr 0.01,
>   the same initial weights as the original member (fingerprint
>   77a774084aca), the same lockfile and dataset revision 0372b78854.
> - Verdict on the ID reference (`test_timeblock`, as the replicas are not
>   labelled yet): force RMSE 3.770 against 4.867 meV/Å, -22.5 % (limit
>   -5 %). The control fails: 600 epochs replace 300 for `committee-scratch`
>   at 1,000 labels, seed set 1, so all three members are trained for 600.
>   The 300-epoch committee (run `1948e906`) is superseded and is not
>   reported as the reference's result.
> - The longer budget also lowers the error on every shift set: -11.7 %
>   (state), -14.6 % (F-doped Li), -37.5 % (Li metal), -42.0 % (film).
> - The control fails rule 1 too: its loss falls 28.8 % from the third to the
>   last quarter (24.0 % at 300 epochs). Rule 3 allows one control per rung,
>   so the budget stays at 600 and the screen failure is reported.
> - The paper reports the control (mlpdft-paper e685fe2: Methods, results
>   section on rungs and diversity, SI table `tab:scratch-control`).

> **Revised 2026-12-11 (four members in every ensemble of the primary
> family).** The owner judged three members too few (2026-12-11). This
> replaces the 3-head choice of the 2026-12-10 note below, before any primary
> result, for the same reason as then (the ID test replicas are not in the
> dataset yet).
> - Training: the committee has 5 members, one per seed (seed sets
>   123-127, 223-227, 323-327; the first three members keep their seeds and
>   bootstrap draws). The snapshot run keeps 4 snapshots: 5 cycles of the
>   same length as before (68, 34, 17 and 11 epochs at 250, 500, 1,000 and
>   1,536 labels), the first discarded. The MHC and shallow-NLL keep their
>   4 heads. Nothing else in any recipe changes.
> - Primary family: still the 8 comparisons, now at 4 members. Snapshots
>   (4), MHC (4 heads) and shallow-NLL (4 heads) enter as trained; the
>   reference for them and for LLPR is `committee@k4`, the mean over the five
>   4-of-5 member subsets, each with its own α and conformal q. Matching at
>   4, the size the MHC and shallow ensemble were trained at, removes the
>   caveat of the note below (a 3-head subset of a jointly trained ensemble).
> - Exploratory, never verdicts: the full 5-member committee, the size
>   curves `<arm>@k3` and `<arm>@k2` of every ensemble, and `shallow-warmup`.
>   The fifth member shows whether the committee still gains from size at 4.
> - Why the size curve matters: in NequIP ensembles of liquid silicon the
>   ensemble spread kept rising up to about 30 members, the 4-member value
>   within a factor 2-2.5 of the plateau (Lu et al., arXiv:2309.00195). The
>   fitted α absorbs a constant factor, not the noise in the ranking.
> - Expectation written before any 5-member number exists: at the 1,000-label
>   pipeline check the fine-tuned members' force errors correlate at
>   0.99-1.00, so `committee@k4` and the full committee should differ from the
>   3-member committee mainly in the size of σ (absorbed by α), with ρ and the
>   miscalibration area after α moving little.
> - Cost: two members and one snapshot cycle per node, about 2 h on an A40
>   (about 13.5 h per node, inside the 24 h job), plus the 1,000-label seed-set-1
>   node's committee and snapshot run retrained at the new size (node
>   `L1000-s1`, about 5.5 h; they replace those in `baseline-1000-s1`). About
>   155 A40-hours in all instead of 127.
> - Implementation: `uq_compare` takes up to 8 seeds, `uq_evaluate` scores
>   subsets of 2, 3 and 4, the node files carry the new seeds and snapshot
>   count; the cluster runs the tag `cluster-run-2`, which replaces
>   `cluster-run-1` (replaced on 2026-12-18 by `cluster-run-3`, which adds the
>   corrected reference energies of ADR-0008; `L1000-s1` moved to a rented A40). Before the primary analysis, `uq_inference` must accept
>   the `@k4` variants.

> **Revised 2026-12-10 (matched ensemble size in the primary family; its
> 3-head choice is replaced by the 2026-12-11 note above).** The
> primary family keeps its 8 comparisons (snapshots, MHC, shallow-NLL and
> LLPR against the committee, on ρ and the miscalibration area after α).
> What changes is the size of two of the ensembles: the MHC and shallow-NLL
> enter with 3 heads instead of 4, as `mhc@k3` and `shallow-nll@k3`.
> - Each of the four 3-of-4 head subsets is predicted (mean), given an
>   uncertainty (sample standard deviation), calibrated (its own α) and
>   scored exactly like a full arm. The metric is the mean over the four
>   subsets, so every ensemble in the family has 3 members, like the
>   committee and the snapshots. Ensemble size was a confound a reviewer
>   would name.
> - The owner approved the proposal on 2026-12-10. This comes before any
>   primary result: the ID test replicas are not in the dataset yet, and the
>   1,000-label numbers on `test_timeblock` are a pipeline check (rule 10).
> - Reported as exploratory, never as verdicts:
>   - the full 4-head arms;
>   - a 2-member size curve (`<arm>@k2`) for every ensemble;
>   - `shallow-warmup`, the shallow ensemble's warm-up model (4 heads on
>     every frame, force loss, MACE's trainer). It splits the MHC to
>     shallow-NLL difference into its two parts: the data each head sees
>     (MHC against warm-up) and the loss (warm-up against shallow-NLL).
> - Caveat: the shallow heads were trained jointly as four, so a 3-head
>   subset is not exactly what the NLL fitted. Its own α corrects the scale,
>   and the 4-head result is reported beside it.
> - Implementation: `uq_evaluate` (main 9b98e96; no model is rerun, the
>   subsets reuse the saved per-head predictions). Before the primary
>   analysis, `uq_inference` (the pooled interval over replicas and seed
>   sets) must also accept the `@k3` variants. It needs no GPU, because
>   `member_err` is saved for every ensemble. The 11 cluster nodes
>   (`cluster-run-1`) are unaffected; the replica re-evaluation applies this.

> **Revised 2026-12-07 (exploratory reference: a committee trained from
> scratch).** No rule changes; the primary family stays the 8 comparisons
> above. The owner asked on 2026-12-07 for a committee trained without the
> foundation model, as a baseline. Arm `committee-scratch`, experiment node
> "Committee from scratch (exploratory reference)": three MACE models with
> the foundation checkpoint's architecture and random initial weights, each on
> the `committee` member's block bootstrap with the same seed, the same loss,
> reference energies, precision, batch size and optimizer, but a learning rate
> of 0.01 (MACE's from-scratch default) and a budget of 300 epochs, because a
> model without a prior cannot converge in the fine-tune's 51. 1,000 labels,
> seed set 1 only.
>
> - It is reported as an exploratory reference, like the zero-shot model,
>   never in the Holm family and never as a verdict.
> - Rule 1 (convergence screen) applies as to any full training. A member that
>   fails is reported as failed; the 2× control runs only if the owner asks.
> - Expectations written before any of its numbers exist: (a) its force RMSE
>   on the in-distribution reference is above the committee's; (b) on the Li
>   metal and F-doped Li sets, which no Li--F-only training set covers, its
>   force RMSE is several times the committee's; (c) its members' error
>   correlation is below the committee's. What is open is whether its larger
>   spread tracks its larger errors under shift.
> - Until the stage-3 replicas are in the dataset, its in-distribution numbers
>   are on `test_timeblock` (a time split of the training trajectory); it is
>   re-evaluated on the replicas with the other arms, without retraining.

> **Revised 2026-12-05 (outcome of the repair checks, 1,000 labels, seed set
> 1).** No rule changes. Both runs ran on rented A40s; results are in the
> results repository (`shallow-mace-1000-s1`, `forcefirst-1000-s1`).
>
> 1. **Shallow ensemble, MACE's trainer for the warm-up** (commit 84d7ed9):
>    both screens pass. The warm-up's training loss fell 7.6 % over its last
>    quarter (limit 10 %), and the NLL fell 0.008 nats per force component
>    (limit 0.05). The recipe of the 2026-12-04 note stands, and the 11 node
>    files already carry it. The arm group took 310 min on the A40.
> 2. **`committee-forcefirst`** (commit 8216047, which copies the Agnesi
>    distance transform from phase 1): all six models pass the screen
>    (falls of 4.4–6.5 %). It is reported once, as the labelled ablation
>    planned on 2026-12-03. The `committee` arm of the 11 nodes is unchanged.
> 3. Both runs' `test_timeblock` numbers were seen (rule 10: pipeline check;
>    they set nothing): force-first members' mean force RMSE 2.76 meV/Å,
>    error correlation between members 0.89; shallow ensemble 4.7 meV/Å,
>    raw 1σ coverage 0.76.

> **Revised 2026-12-04 (follow-up node, 1,000 labels, seed set 1).** No rule
> changes; the owner delegated these choices on 2026-12-04.
>
> 1. **The force-first trigger fired.** `committee-reinit` members averaged
>    5.28 meV/Å on `test_timeblock` (limit 2.48), and all three failed the
>    rule-1 screen: their training loss fell about 20-fold within two epochs
>    around epochs 32–35, then stayed flat. The ablation `committee-forcefirst`
>    therefore runs once, labelled, on its own node
>    (`configs/shift_ladder/forcefirst.env`). Each member trains in two phases:
>    - Phase 1: the member's random readout trains on the frozen body with
>      forces only, on its own bootstrap. This is the probe recipe (freeze 6,
>      forces weight 100, energy weight 0, lr 1e-3, the probe's epochs).
>    - Phase 2: the full fine-tune exactly as `committee-reinit`, starting from
>      the phase-1 model. The runner copies the phase-1 readout and scale/shift
>      and refuses any other difference.
>
>    The energy reference is left as phase 1 leaves it (about 5.6 eV/atom
>    off). The foundation-readout committee also starts about 3.1 eV/atom off
>    (baseline log), and its forces are not disturbed.
>    *Corrected 2026-12-17: not disturbed on the time block only. On the shifted
>    sets the offset raises the force RMSE by up to 3.2 times (ADR-0008, result
>    note 2026-12-17).*
> 2. **Shallow ensemble: MACE's trainer runs the warm-up.** Two runs with this
>    repository's own loop failed the warm-up screen:
>    - the follow-up, with 30 warm-up epochs of 60: fall 45.9 %;
>    - `shallow-restart-1000-s1`, a 60-epoch full-cosine warm-up and 30 NLL
>      epochs from a fresh Adam: fall 16.7 %.
>
>    On the validation frames, their ensemble means reached 14.5 and
>    13.6 meV/Å. MACE's trainer fits the MHC's identical four-head readout
>    (same body, learning rate, batch and cosine) to 7.4–8.1 meV/Å per head,
>    with a quarter of the frames per head. What remains different is the
>    training loop: per-head MSE under AMSGrad here, MACE's force loss and
>    trainer there.
>
>    Repair under rule 1 (`--shallow-warmup-trainer mace`): MACE's trainer runs
>    the warm-up, the MHC recipe with every head on every frame, for the MHC's
>    epochs. The NLL phase then starts from that model in this repository's
>    loop, with a fresh Adam and a cosine from lr 5e-4, for half the warm-up's
>    epochs: 120, 60, 30 and 20 at the four rungs.
>    - Each head sees every frame as often as the probe, in batches holding
>      about 4 of its frames, so it gets about 4 times the probe's optimiser
>      updates at the compute of the own loop.
>    - The warm-up is screened as a MACE run (10 %) and the NLL phase as before
>      (0.05 nats). The 2× control of rule 3 applies if either fails.
>    - The recipe is checked first at this node
>      (`configs/shift_ladder/shallow_mace.env`), and the 11 remaining node
>      files already carry it.
> 3. **Stacking the heads in one pass gives no speed-up on an A40.** Four
>    stacked heads ran out of memory, and two per pass took 200 s per epoch,
>    the same as one per pass. Time estimates stay per head.
> 4. These are repairs, set by the training-loss screens and the validation
>    errors. The shallow runs' `test_timeblock` errors (14.9 and 14.0 meV/Å)
>    were seen, but they set nothing. Neither shallow run is evidence about
>    the method (rule 1); both stay archived in the results repository.

> **Revised 2026-12-03 (repairs after the pipeline check).** No rule changes.
> The baseline node (1,000 labels, seed set 1) is the pipeline check of rule
> 10, and no replica number exists yet. The owner decided the repairs on
> 2026-12-03:
>
> 1. **Frozen probe and shallow ensemble: repaired budget.** Both failed the
>    rule-1 screen (+11.8 % and +0.156 nats). Their training-set force errors
>    were 3 to 30 times the MHC heads' (MACE's tables: probe 21.6 meV/Å, MHC
>    head 0 7.6 meV/Å; shallow heads 82–235 meV/Å). The cause is an accounting
>    error in ADR-0007's frozen-body budgets: MACE trains every MHC head on
>    every batch, so in 60 epochs each head gets about 3,750 optimiser updates,
>    not 940, while the probe and the shallow ensemble got about 940. Under
>    rule 1 ("a run that fails is repaired and rerun") both now train the MHC's
>    epochs at every rung (240, 120, 60 and 39), which gives every frozen-body
>    head the same number of updates. The probe and the shallow heads then see
>    each frame four times as often as an MHC head; rule 1 asks for converged
>    models, and rule 6 measures the cost. If a repaired run fails the screen,
>    the 2× control applies as written.
> 2. **Shallow ensemble: MSE warm-up of half its epochs**
>    (`--shallow-warmup-fraction 0.5`, was 0.2), so the NLL starts from heads
>    near the MSE optimum. Basis, from training losses only: the MHC readouts
>    (same body and learning rate) are within 15 % of their final training loss
>    by mid-budget; the baseline's shallow heads entered the NLL at about
>    200 meV/Å, and the NLL widened their spread instead of fitting them, the
>    known failure of the Gaussian NLL when the mean is poor (Seitzer et al.,
>    ICLR 2022); and the method's authors start the NLL from models near the
>    MSE optimum ([Schäfer et al.](https://www.alphaxiv.org/abs/2602.15747),
>    §IV).
> 3. **Committee with re-initialised readouts.** The baseline committee
>    collapsed on `test_timeblock` (error correlation 0.994; ensemble RMSE
>    1.004 times the best member's), so the variant of the 2026-11-29 note to
>    ADR-0007 runs once, at 1,000 labels, in seed set 1 (`--arms
>    committee-reinit`). It is the committee with one change: each member's
>    readout is drawn from its own seed instead of copied from the foundation.
>    The body and scale/shift are the foundation's, and the seeds, bootstrap
>    draws, 1:1 energy-force loss, learning rate and 51 epochs are the
>    committee's. The runner checks the body against the foundation, refuses a
>    copied readout and refuses two members with the same initial readout.
>    With random readouts the first epochs start about 7 eV/atom off and
>    disturb the body (smoke run, 2026-12-03); the variant still runs as
>    specified. Trigger fixed by the owner on 2026-12-03, before any result
>    of this arm: a second variant whose readouts first train with forces
>    only runs once, as a labelled ablation on its own node, only if a
>    `committee-reinit` member fails the rule-1 screen or the members' mean
>    force RMSE on `test_timeblock` exceeds 1.25 times the baseline
>    committee's (2.48 meV/Å; 1.25 is rule 2's accuracy margin).
> 4. The baseline's probe, LLPR and shallow-ensemble runs are not reported as
>    evidence about those methods (rule 1). They stay archived with the rest
>    of the baseline (results repository, `baseline-1000-s1`), and the
>    supplement reports their failed screen and the corrected budget. The
>    follow-up node reruns them with the LLPR refitted on the new probe.
> 5. These repairs leave the rules confirmatory. The budgets come from the
>    update accounting, the rule-1 screen and training-set errors. The
>    baseline's `test_timeblock` errors (probe 22.9, shallow ensemble
>    132.6 meV/Å) were seen at the rule-10 pipeline check, but they set no
>    budget or setting.

> **Accepted 2026-12-02**, before any design-C number exists. The acceptance
> fills in the two parts that were pending: the convergence check of rule 1
> (checklist item 5) and the secondary metrics of rule 12 (checklist item 8:
> energies, risk-coverage and the leakage trend).

## Context

Every earlier experiment stated its conclusions after seeing its numbers. The
2026-11-25 review found that this is where they went wrong:

- exp-02 called snapshots the "best calibrator" from a rank correlation, with
  no calibration metric computed;
- exp-02's p = 0.002 held only for one choice of bootstrap block length;
- exp-01 and exp-02 read inversions on tail blocks of training trajectories as
  out-of-distribution (OOD) behaviour;
- exp-03 MHC-4D had pre-registered gates, but its write-up and ADR-0001 used
  the run as evidence although it failed its own calibration gate (H3).

Design C ([ADR-0007](ADR-0007-bulk-trained-shift-ladder.md)) produces many
numbers: 7 arms, 4 label rungs, 3 seed sets, 1 in-distribution test set and 4
shift sets, each with accuracy, ranking, calibration and shift-detection
metrics. Without rules fixed in advance, some comparison will look significant
by chance. No design-C result exists yet: the baseline run has not started and
the bulk replicas are still being computed.

## Decision

The rules below are fixed before any design-C number is seen. Changing one
after a result is seen requires a new revision of this record, and the result
it touches is then labelled exploratory.

### Terms

- **Arms with an uncertainty:** committee (the reference), snapshots,
  frozen-body multi-head committee (MHC), shallow ensemble trained with a
  Gaussian negative log-likelihood (shallow-NLL), and last-layer prediction
  rigidity (LLPR). The frozen probe and the zero-shot model are accuracy
  controls only.
- **ID test:** the three bulk LiF test replicas. **Calibration set:** the three
  calibration replicas. **Shift sets:** state, chemistry (F-doped Li, Li
  metal) and structure (LiF/Li film). `test_timeblock` and the monitor slice
  are never reported as in-distribution performance.
- **Interval:** the interval defined in the Inference section. A comparison
  between two arms uses the paired version, on the same frames.
- **Primary family:** the 8 comparisons of the 4 uncertainty arms against the
  committee, on the 2 primary metrics, on the ID test, at 1,000 labels.
  Everything else is secondary.

### Rules

1. **Run validity.** A run enters any comparison only if:
   - the restored model is the last epoch of its fixed budget, checked in the
     log;
   - it passes the convergence check (`src/mlpdft/convergence_check.py`,
     run on the pod after each arm group):
     - *screen*: with E epochs and q = ⌊E/4⌋ (at least 1), the mean
       training loss of the third quarter may exceed that of the last
       quarter by at most 10 % (for the shallow ensemble, its NLL may fall by
       at most 0.05 nats per force component); the snapshot run is screened
       on its last cycle;
     - *snapshot members* (amended 2026-12-19, see the note at the top): on
       the in-distribution reference set, a least-squares line through the
       kept members' force RMSE may fall by at most 3 % per cycle of their
       mean; otherwise the run is repeated with one more burn-in cycle;
     - *control*: an arm that fails the screen is retrained once per rung, in
       seed set 1, with twice the epochs (for the committee, its first
       member only). It fails only if the control's force RMSE on the
       in-distribution reference set is more than 5 % lower; the doubled
       budget then replaces the original for that arm and rung in every seed
       set, and the paper reports it. A training loss can fall because the
       model memorises its frames, so the screen alone never fails a run.
       exp-02's committee members fell 11–44 % over their last quarter, so
       the committee is expected to need the control;
     - *training check* (added 2027-01-01, see the note at the top): a full
       fine-tune ends with a training loss at most 10 % above that of its
       lowest epoch and a training force RMSE of at most 1.02 meV/Å;
   - no member, head or σ is non-finite, and no two members predict identical
     forces;
   - calibration constants come only from the calibration set, and no test or
     shift frame is used to fit anything;
   - every arm is evaluated on identical frames.

   A run that fails is repaired and rerun. It is never reported as evidence
   about a method.
2. **Accuracy.** Metric: force root-mean-square error (RMSE) on the ID test,
   as the ratio of an arm to the committee. Three verdicts:
   - comparable: the whole interval of the ratio is at or below 1.25;
   - worse: the whole interval is above 1.25;
   - inconclusive: otherwise.

   The same rule reports zero-shot against committee (value of fine-tuning),
   probe against committee (cost of freezing) and MHC against probe (cost of
   splitting the labels).
3. **Ranking.** Primary metric: per-frame Spearman ρ between the frame's RMS σ
   and its force RMSE, on the ID test. Per-atom ρ is secondary. An arm ranks
   errors if the lower bound of its ρ interval is above 0. Against the
   committee, on the paired difference Δρ: better if the lower bound is above
   0, worse if the upper bound is below 0, not separated otherwise. The same
   rule is reported on each shift set.
4. **Calibration.** α is fitted by Gaussian NLL on the calibration set and
   applied unchanged to every other set. Primary metric: miscalibration area on
   the ID test after α. Secondary: NLL, 1σ and 2σ coverage, and the
   split-conformal 90 % coverage.
   - Usable as an error bar only if the calibrated NLL is lower than the NLL of
     a constant σ equal to the calibration-set force RMSE (the upper bound of
     the interval of the difference is below 0), and the point estimate of the
     conformal 90 % coverage on the ID test lies between 0.85 and 0.95. An arm that
     fails may still rank errors; it is then reported as not calibrated.
   - Against the committee: the paired difference in miscalibration area, with
     the verdicts of rule 3.
   - Under shift: the change in miscalibration area and the conformal coverage
     on each shift set, reported with intervals and no verdict.
5. **Shift detection.** Area under the receiver operating characteristic curve
   (AUROC) of per-frame σ, ID test against each shift set. An arm detects a
   shift if the lower bound of its AUROC interval is above 0.5.
6. **Cost.** GPU-hours for training and evaluation per arm, rung and seed set,
   measured. An arm is called cheaper only if it uses at most 50 % of the
   committee's GPU-hours and is neither worse in accuracy (rule 2) nor worse in
   ranking (rule 3).
7. **Seeds.** Every verdict uses the estimate pooled over the 3 seed sets. A
   verdict other than "inconclusive" or "not separated" also requires the
   point estimate to have the same sign, or for rule 2 the same side of 1.25,
   in all 3 seed sets. Otherwise it is reported as inconsistent across seeds.
8. **Label rungs.** Metrics against labels (250, 500, 1,000 and 1,536) are
   reported for every arm. A trend is stated only if it has the same direction
   in all 3 seed sets.
9. **Multiplicity.** The primary family is corrected with the Holm method at a
   family-wise level of 0.05. Secondary results are reported with unadjusted
   95 % intervals and labelled exploratory.
10. **Leakage and the interim baseline.** Before the replicas exist, the
    baseline run is a pipeline check, and its numbers are not interpreted.
    `test_timeblock` is used only for the leakage comparison: the same metrics
    on `test_timeblock` and on the ID test.
11. **Negative results.** If no arm separates from the committee in the
    primary family, the paper reports that. No new sweep, recipe change or
    tuning on the test or shift sets follows from it.
12. **Secondary metrics.** Reported for every arm and set with unadjusted
    intervals, labelled exploratory, and never given a verdict:
    - *energies*, per atom: the bias (mean error), the raw RMSE and the
      RMSE after removing the set's mean error, plus, for arms with an
      energy uncertainty (ensembles and LLPR), the Spearman ρ between the
      frame's |centred error| and its σ. The bias carries the difference of
      energy references (the zero-shot model's isolated-atom energies are not
      those of the QE pseudopotentials, and LiF-only training cannot separate
      the Li and F references), so it is not compared between sets. The
      centred RMSE fits one constant per set for every arm alike, so it does
      not favour the zero-shot model (2026-11-25 review, finding 14);
    - *risk-coverage*: the force RMSE of the 50, 80, 90 and 100 % of frames
      with the lowest σ, as the root of the atom-weighted mean square
      (finding 13), with the oracle that keeps the lowest-error frames;
    - *leakage trend*: on single-trajectory sets, the force RMSE of each time
      block and the ratio of the last block to the first, for every arm
      including zero-shot (finding 3: fine-tuned error rising while
      zero-shot stays flat signals leakage from the training trajectory).

### Inference

The interval treats two sources of variation as random: the data (which
trajectory) and the training (which seed set).

1. **Cells.** Each metric is computed per cell: one data unit for one seed
   set. On the ID test a data unit is a test replica, so there are 3 × 3 = 9
   cells. A paired comparison uses the per-cell difference between two arms on
   the same frames. Ratios, such as the accuracy ratio of rule 2, are taken on
   the log scale and transformed back.
2. **Point estimate.** The mean over cells. A metric such as ρ is therefore the
   mean of within-replica values, not the value on the pooled frames, so
   differences between replicas cannot create a correlation.
3. **Interval.** A two-way decomposition of the cell values into data units
   (a = 3) and seed sets (b = 3), without replication. With mean squares MS_D
   for data units and MS_S for seed sets, the variance of the mean is
   estimated as (MS_D + MS_S) / (a b). The interval is a t interval with
   Satterthwaite degrees of freedom
   (MS_D + MS_S)² / (MS_D² / (a − 1) + MS_S² / (b − 1)). The p-value for the
   Holm correction comes from the same t statistic.
4. **Shift sets.** A shift set is one trajectory. Its data units are
   non-overlapping time blocks at least as long as that set's force-envelope
   lag, measured with `estimate_qe_correlation.py --forces`. With at least 3
   such blocks the same two-way interval applies (blocks × seed sets). With
   fewer, the interval uses the 3 seed sets only (a t interval, 2 degrees of
   freedom) and is reported as conditional on that trajectory.
5. **AUROC.** A cell is one test replica against the whole shift set, for one
   seed set. The interval is therefore conditional on the shift trajectory.
6. **Calibration constants.** α and the conformal multiplier are fitted per
   seed set on the 3 calibration replicas pooled, then applied to every cell
   of that seed set. Their own sampling error is not propagated.
7. **Not used for verdicts:** the percentile block bootstrap over replicas
   that `uq_metrics.summarize` reports. In the simulation below it covers the
   true value in 26–72 % of cases. It stays in the outputs as a descriptive
   spread.

Coverage of a nominal 95 % interval on a simulated 3 × 3 grid of cell values
(5,000 draws per row; `src/mlpdft/utils/simulate_interval_coverage.py`). Each
row sets the standard deviation of the replica, seed and cell effects:

| Scenario (replica, seed, cell) | Two-way, (MS_D + MS_S) | t over 9 cells | t over replica means | Bootstrap over 3 replicas |
|---|---:|---:|---:|---:|
| Replica-dominated (1, 0.2, 0.3) | 0.948 | 0.684 | 0.949 | 0.663 |
| Seed-dominated (0.2, 1, 0.3) | 0.947 | 0.683 | 0.620 | 0.261 |
| Both (1, 1, 0.3) | 0.969 | 0.706 | 0.910 | 0.641 |
| Cell noise (0.3, 0.3, 1) | 0.988 | 0.920 | 0.942 | 0.723 |
| Both, heavy tails (Student t, 3 degrees of freedom) | 0.976 | 0.726 | 0.901 | 0.560 |

The chosen interval is the only one near nominal in every row. The simulation
works on cell values, so frame-level effects within a cell are folded into the
cell term.

### Not included

- The retrospective active-learning loop (charter question 3). It gets its own
  pre-registration in `experiments/exp-04-active-learning/` before it runs.
  *Note 2026-12-05:* deferred to a follow-up paper
  ([ADR-0010](ADR-0010-active-learning-deferred.md)).
- Ensemble-diversity diagnostics. They are reported and discussed, not used as
  gates (ADR-0007, revision of 2026-11-27, on the design-C branch).

## Evidence

- Review of exp-01 to exp-03 (2026-11-25), project artifacts
  `reviews/past-experiments-review.md`, findings 4–7 and 9.
- [`exp-03-mhc/DESIGN.md`](../experiments/exp-03-mhc/DESIGN.md) §6, the gates
  this record generalises (the 1.25 accuracy margin and the 50 % cost bar come
  from there).
- The coverage simulation above.

## Consequences

- With three replicas and three seed sets the intervals are wide (about 2
  standard deviations of the cell effects either side), so many verdicts will
  be "inconclusive" or "not separated". That is the honest result of this
  design, and the paper says so.
- The paper's claims are limited to the primary family and the rules above;
  any other pattern is exploratory.
- The verdicts need a post-processing step across the seed-set runs, since
  each run holds one seed set: `src/mlpdft/uq_inference.py`, on the design-C
  run branch since 2026-12-02. It covers
  rules 2–5, 7, 9 and 10; cost (rule 6) and label-rung trends (rule 8) are
  computed separately.
- The cost of being wrong in the other direction is small: a rule that turns
  out too strict only costs a weaker claim, never a false one.
