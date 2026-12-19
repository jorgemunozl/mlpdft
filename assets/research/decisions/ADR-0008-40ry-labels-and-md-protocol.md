---
status: accepted
date: 2026-11-21
revised: 2026-12-17
phase: 2
owner: jorge
supersedes: —
superseded_by: —
---

> **Note 2026-12-17 (result): the wrong reference energies damaged the forces
> under shift.** The test proposed in the next note ran on an A40 (run
> `e860bd4b`, commit ccc817f): committee member 123 retrained with one change,
> both references lower by 3.08096 eV/atom, so that the foundation model starts
> 0.10 meV/atom off instead of 3,081. The bootstrap file and the evaluation
> frames are identical to those of `baseline-1000-s1`, and of MACE's logged
> training options only the reference energies differ.
>
> | Set | Force RMSE, old references (meV/Å) | Corrected | Change | Limit | Verdict | Untuned model |
> |---|---|---|---|---|---|---|
> | `test_timeblock` | 1.985 | 1.973 | −0.012 | 0.026 | holds | 7.0 |
> | `shift_bulk_npt` | 3.590 | 2.490 | −1.100 | 0.218 | fails | 7.0 |
> | `shift_li_metal` | 25.87 | 14.19 | −11.69 | 0.84 | fails | 8.7 |
> | `shift_fdoped` | 84.62 | 27.24 | −57.38 | 2.56 | fails | 10.2 |
> | `shift_interface` | 290.7 | 91.2 | −199.5 | 10.1 | fails | 33.0 |
>
> - **Rule, fixed before the run:** every change at most the range of the three
>   baseline members. Four of five sets fail, by 5 to 22 times the limit. One
>   member, one seed set.
> - **The in-distribution set did not show it.** On the time block the two
>   models agree; only the shifted sets reveal the damage.
> - **Part of the loss under shift remains:** the corrected member is still 1.6
>   to 2.8 times worse than the untuned model on the three far sets.
> - **The corrected values are physically sensible.** The mean label of the
>   training bootstrap then lies 8.79 eV per LiF below the references, close to
>   the atomization energy of LiF from measured formation enthalpies (about
>   8.9 eV); the old ones gave 14.95 eV.
> - **What is affected:** every arm trained on energies used the old values:
>   committee, snapshots, and the exploratory `committee-reinit`,
>   `committee-forcefirst` and `committee-scratch`. The size of the effect is
>   measured for the committee member only. The MHC, the probe, LLPR and the shallow ensemble keep
>   the body frozen and train on forces only, so they are not.
> - **Single-atom DFT is not needed for the training.** Every training frame is
>   Li32F32, so only the sum of the two references enters the loss, and the shift
>   fixes that sum. Two atoms at 40/320 Ry would fix how it divides between Li
>   and F, which changes no force and no centred energy, and can be applied
>   after training. MACE 0.3.15 offers the same procedure for fine-tuning
>   (`E0s: estimated`, a least-squares fit of the foundation model's error on
>   the training data).
> - **Decided by the owner, 2026-12-17:** all 12 node files and the smoke check
>   carry `--reference-energy-shift -3.08096`, one value for every label count,
>   seed and arm. `L1000-s1` runs first, on a rented A40; its member 123 repeats
>   this test.
> - **Repeat held, 2026-12-18** (run `a1184679`): member 123 of `L1000-s1` gave
>   1.974, 2.504, 14.22, 27.02 and 90.18 meV/Å on the time block, state, Li
>   metal, F-doped and film sets, within 0.001 to 1.07 meV/Å of the test run and
>   inside every limit fixed before the run.

> **Note 2026-12-17: the isolated-atom reference energies do not belong to the
> 40 Ry labels.** Settled by the result note above.
> - Every training run uses `ENERGY_OFFSET` (`src/mlpdft/constants.py`): Li
>   −15.11995216 Ry, F −58.46236447 Ry. Their input files,
>   `assets/quantum_expresso/in/Li_isolated.in` and `F_isolated.in`, ask for a
>   20 Ry cutoff. The outputs are not in the repository.
> - Check against the labels: Li metal lies 1.07 eV/atom *above* this isolated
>   Li atom, which is impossible for a bound metal (its cohesive energy is
>   about 1.6 eV/atom). The foundation model starts 3.08 eV/atom off on
>   bulk LiF (log of `baseline-1000-s1`).
> - Forces do not depend on the references. But a full fine-tune has to absorb
>   the offset before it can fit the energy, through weights that the forces
>   share. In the pipeline check every fine-tuned model has a larger force RMSE
>   than the untuned one on F-doped Li, Li metal and the film. Whether the
>   offset causes part of that is not tested.
> - Proposed test: retrain one committee member (seed 123, 1,000 labels, 51
>   epochs) with both references shifted by the constant that removes the
>   initial offset on the training pool, and compare its forces on every set.
>   Final values need two single-atom calculations at 40/320 Ry.
> - Until this is settled, the GPU nodes should not start: if the references
>   change, every full fine-tune is repeated. The DFT jobs are not affected.

> **Revised 2026-11-21**, the same day and before any job ran. At the owner's
> request, new jobs use the repository's pseudopotential files rather than
> the cluster copies. A preflight reproduction check replaces the earlier
> requirement that checksums match the old runs.

> **Note 2026-12-04: stage 1 outcome, and a deviation.** Neither pilot passes
> the stage 1 rule in the plan as written (2,000 steps analysed after a
> 1,000-step burn-in):
> - **Andersen** fails on temperature (mean 319.4 K) and raises the drift
>   warning.
> - **SVR** (stochastic velocity rescaling) meets the temperature rule
>   (297.5 K) and the inertial-motion rule (MSD exponent 1.99). Its energy
>   decorrelates about 5× faster (τ 16–19 against 80–159 steps). It raises the
>   drift warning: its temperature rose about 36 K over the run, 2.3–3.0
>   block-bootstrap standard errors. The warning fires for any trend above half
>   the energy's standard deviation, a low bar on a 1 ps run.
>
> The rule's fallback, an Andersen `nraise = 50` pilot, would cost another day
> plus the queue, and stronger collisions make the motion less inertial. The
> owner delegated the choice; SVR is used for stage 3 (5 replicas, seeds
> 103–107, `nraise = 100`, inputs otherwise identical to the SVR pilot). This
> is a deviation from the pre-registered rule.
>
> Safeguard, fixed before any replica runs. Pooled over the 6 SVR runs (pilot
> and 5 replicas, 12,000 analysed steps), the mean temperature must lie within
> 300 ± 10 K, and the temperature trend must stay below 2 block-bootstrap
> standard errors. If either fails, the replicas are reported with that caveat,
> and their use is revisited before any calibration or test result is read.
>
> Split, fixed now. Calibration uses s101 (the SVR pilot, the only replica
> already inspected), s103 and s104; test uses s105, s106 and s107. The
> Andersen pilot (s102) stays a spare in-distribution set. Analysis:
> artifacts folder `qe-campaign-2026-11-stages0-2/`.

> **Note 2026-12-15: stage 3 safeguard outcome.** All 5 replicas ran 3,000
> steps without SCF failures (received 2026-12-15). The safeguard, computed by
> `src/mlpdft/utils/qe_temperature_safeguard.py` (output in the artifacts
> folder `qe-campaign-2026-11-stage3/`), pooled over the 6 SVR runs and
> 12,000 analysed steps:
> - **Mean temperature 298.8 K:** passes (300 ± 10 K).
> - **Trend:** +12.8 K per 1,000 steps (mean of the 6 run slopes), 4.2–6.4
>   block-bootstrap standard errors for blocks of 25–200 steps. Fails as
>   written.
>
> The runs do not drift one way. s105 cools by 19 K per 1,000 steps; the other
> five warm by 16–23 K. Treating the 6 runs as independent, the slope spread
> gives a standard error of 6.5 K per 1,000 steps, so the trend is 1.97 of
> them. The within-run bootstrap errors are 2–3 times smaller because the
> temperature fluctuates more slowly than its 200-step blocks: τ is 17–90
> steps, and some runs keep an autocorrelation of 0.1–0.3 at a 400-step lag.
> The cluster operator flagged the last-1,000-step means (s103 317 K, s104
> 319 K, s107 317 K, s105 284 K). They lie 16–19 K from 300 K, about 1.7–2.0
> standard errors at the runs' mean τ of 46 steps for a 64-atom cell.
>
> Decision, delegated by the owner and taken before any calibration or test
> result was read: keep the replicas and the fixed split. The failed trend
> check is reported as a caveat with these numbers. The calibration runs
> (s101, s103, s104) average 303.9 K over the analysed steps and the test runs
> (s105–s107) 293.6 K. Every in-distribution calibration result reports that
> 10 K gap next to the calibration-to-test ratio of the DFT force RMS.

> **Note 2026-12-16: the Andersen runs sample a 150 K configuration
> ensemble.** Building the replica sets showed that their DFT forces are
> larger than the training run's: force RMS 0.345 eV/Å (calibration 0.347,
> test 0.343) against 0.236 eV/Å on `test_timeblock`, and energy 19 meV/atom
> higher. The training pool is flat over time (0.223–0.241 eV/Å per
> 3,000-step block), so the run is not still relaxing. The Andersen pilot
> with `nraise = 100` (s102) gives 0.355 eV/Å, like the SVR runs.
>
> Cause, from QE 7.4 `PW/src/dynamics_module.f90`. After the first step each
> `verlet` call restarts from the `md` file (`vel_defined = .FALSE.`). The
> thermostat then sets `tau_old = tau - vel*dt` from the redrawn velocities,
> and the step is `tau_new = 2*tau - tau_old + acc*dt**2`, that is
> x' = x + v dt + a dt². When every atom is redrawn at every step
> (`nraise = 1`), this is an overdamped Langevin step whose force term is
> twice the one that matches the velocity noise. Its stationary distribution
> is canonical at T/2 = 150 K, while the printed (kinetic) temperature stays
> at 300 K (training run: 300.9 ± 30.7 K). The harmonic estimate agrees: a
> 150 K drop predicts 19.4 meV/atom of potential energy and a force ratio of
> 0.71; measured 19 meV/atom and 0.68. SVR rescales the existing velocity,
> so it samples 300 K.
>
> Every older run in the dataset uses Andersen with `nraise = 1`: the training
> run `LIF64_KJPAW_FINAL`, F-doped Li, Li metal, the interface, LiBF4 and
> BLi3. The NPH run has no thermostat and a kinetic temperature near 160 K.
> The training pool and every shift set therefore share a configuration
> temperature near 150 K. The 300 K replicas are a thermal shift from it, not
> in-distribution data. Nothing has been calibrated or tested on them. The
> choice of in-distribution data is open and goes to the owner.

> **Note 2026-12-17: stage 5, six SVR replicas at 142 K are the
> in-distribution data.** The owner chose this path on 2026-12-17. Nothing
> has been calibrated or tested on any replica yet.
>
> - **Runs:** 6 bulk LiF replicas, seeds 108–113, SVR with `nraise = 100`,
>   3,000 steps each, inputs otherwise identical to stage 3
>   (`stage5_replicas_bulk_LiF_142K`). The starting displacements scale with
>   √T: σ = 0.041 Å.
> - **Why 142 K and not 150 K.** The bug gives half of `tempw` only once a
>   run has settled, and this one warms slowly: steps 500–2,000 average
>   127 K. The 1,536 pool frames average 142 K by two estimates: 141.7 K from
>   the potential energy above the ideal lattice, and 141.9 K from the
>   forces, which needs no reference energy.
> - **Why SVR and not the old thermostat.** The old settings cannot give
>   independent replicas: their dynamics are a random walk with a force
>   correlation time of about 720 steps. In theory both thermostats sample a
>   canonical ensemble of configurations, so at equal temperature the two
>   sets should match. The rule below tests that.
> - **Split, fixed now:** calibration s108, s109, s110; test s111, s112, s113.
> - **The 300 K replicas** (s101, s103–s107) become a thermal shift set
>   (ADR-0009 note 2026-12-17). Their calibration/test split is void.
> - **Upstream:** the bug is reported as
>   [QEF/q-e issue 925](https://gitlab.com/QEF/q-e/-/work_items/925), with a
>   fix in merge request 3082. New jobs use SVR, which is not affected.
>
> **Match rule, fixed before any stage 5 job runs**
> (`src/mlpdft/utils/replica_match_check.py`). The 1,200 replica frames
> pooled are compared with the 1,536 pool frames:
>
> | Quantity | Training pool | Limit | `test_timeblock` (same run) | 300 K replicas |
> |---|---|---|---|---|
> | Energy above the ideal lattice (meV/atom) | 18.02 | ±10 % | 18.11, passes | 36.87, fails |
> | Force RMS, all components (eV/Å) | 0.233 | ±5 % | 0.236, passes | 0.345, fails |
> | Force RMS, Li | 0.211 | ±10 % | 0.222, passes | 0.312, fails |
> | Force RMS, F | 0.253 | ±10 % | 0.249, passes | 0.375, fails |
> | Li–F distance, mean (Å) | 2.044 | ±0.01 | 2.044, passes | 2.047, passes |
> | Li–F distance, standard deviation (Å) | 0.089 | ±10 % | 0.087, passes | 0.125, fails |
>
> The limits were set on 2026-12-17 from the two control columns. A first
> draft had ±5 % for the single species and the distance width; the training
> run's own time block missed it for Li (5.3 %), so those two are ±10 %.
> Expected values at 142 K, scaling the 300 K replicas harmonically:
> 17.5 meV/atom, 0.238 eV/Å and 0.086 Å, all inside the limits.
>
> **Temperature check,** replacing the stage 3 safeguard for these runs: the
> pooled printed temperature within 142 ± 5 K, and zero inside the 95 % t
> interval of the mean of the 6 run slopes. The stage 3 rule judged the trend
> by a within-run bootstrap, whose error was 2–3 times too small (note
> 2026-12-15).
>
> **If a check fails,** the replicas and the split stay, `tempw` is not
> retuned, and the mismatch is reported next to every in-distribution result.

# ADR-0008: 40 Ry labels only, and an MD protocol that decorrelates

## Context

- **The provisional build mixed cutoffs:** bulk and F-doped at
  `ecutwfc = 30 Ry`, the interface at 40 Ry. The charter states 40/320 Ry.
- **30 Ry is not converged for stress.** The identical bulk LiF starting cell
  is at −406 kbar at 30 Ry and −35 kbar at 40 Ry (`LIF64_KJPAW_V2` and
  `_NPT_V3` against `LIF64_KJPAW_FINAL` and `_NPT_FINAL`).
- **The MD inputs set `ion_temperature = 'andersen'` without `nraise`.** QE's
  default `nraise = 1` re-thermalises every atom at every step, which makes the
  dynamics overdamped.
- **The repository's pseudopotential files are not byte-identical to the
  files the runs read.** QE printed MD5 sums Li `d2f1e9ef…` and F `48ea186a…`
  for the runs; the repository files are Li `4191b14a…` and F `f73bf51f…`.
  They are differently formatted copies of the same PSLibrary 1.0.0 files, for
  example in how quotes are escaped.
- **Both files suggest more than 40 Ry:** 50 Ry for Li and 49 Ry for F.

## Decision

- **Labels:** use only runs at `ecutwfc = 40`, `ecutrho = 320`. All 30 Ry and
  20 Ry runs are excluded from training and evaluation.
- **New calculations** copy the existing 40 Ry settings exactly:
  - PBE, PSLibrary 1.0.0 PAW;
  - 3×3×3 k-points, `nosym`, `conv_thr = 1e-8`;
  - the per-environment `mixing_beta`;
  - Methfessel–Paxton smearing 0.02 Ry for metals;
  - `dt = 10` a.u.;
  - QE 7.4.
- **Pseudopotentials:** new jobs use the repository files
  (`assets/quantum_expresso/pseudo`), and a checksum guard stops any job that
  reads other files.
- **Preflight before any MD:** a single point must reproduce the existing
  40 Ry bulk data at the same configuration: force RMSE ≤ 1 meV/Å, largest
  deviation ≤ 3 meV/Å, |ΔE| ≤ 1e-4 Ry. The stage 2 analysis repeats the check
  in every environment.
- **New MD:** `nraise = 100`. Run one SVR pilot and one Andersen pilot, and
  keep the thermostat that decorrelates forces faster. Every run starts from
  the ideal lattice with independent Gaussian displacements (σ = 0.06 Å).
- **Cutoff and k-point check:** single points at 30/40/60/80 Ry and 4×4×4.
  40 Ry is accepted if the force RMSE against 80 Ry is ≤ 10 meV/Å.

Job folders are generated by `src/mlpdft/utils/make_qe_campaign.py` into
`assets/quantum_expresso/campaign-2026-11/`.

## Evidence

[methods/autocorrelation.md](../methods/autocorrelation.md) §4, and the plan's
settings section
([datasets/shift-ladder-40ry/PLAN.md](../datasets/shift-ladder-40ry/PLAN.md)).

## Consequences

- **Builds retired:** the provisional three-environment build and the interim
  builds, which used bulk and F-doped labels at 20–30 Ry.
- **Interface:** its data were already at 40 Ry, so only its role changes.
- **If the cutoff check fails** in some environment, the gap is reported as a
  label-noise floor. Recomputing the data is out of budget.
