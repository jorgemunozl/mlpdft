---
status: accepted
date: 2026-11-21
revised: 2026-12-15
phase: 2
owner: jorge
supersedes: —
superseded_by: —
---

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
