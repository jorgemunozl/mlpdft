---
status: active
date: 2026-11-21
owner: jorge
---

# Uncertainty Quantification and Active Learning for Fine-Tuned MACE on a Li–F Testbed

## One-sentence description

We compare three ensemble-based uncertainty-quantification strategies for a
fine-tuned MACE foundation potential — an independent fine-tuning committee,
warm-restart snapshots, and a shared-body multi-head committee trained with the
foundation body frozen — against two cheap last-layer baselines (LLPR and an
NLL-trained shallow ensemble), on whether they rank held-out DFT error and
stay calibrated as the data move away from the bulk LiF training
distribution. Active-learning acquisition is deferred to a follow-up paper
([ADR-0010](decisions/ADR-0010-active-learning-deferred.md), 2026-12-05).

## Why this system

Foundation MLIPs are fine-tuned on small DFT datasets, and users must choose an
uncertainty estimate at a fixed compute budget. The model is fine-tuned on bulk
LiF only. It is then evaluated along a graded shift
([ADR-0007](decisions/ADR-0007-bulk-trained-shift-ladder.md)):
1. independent bulk LiF replicas at 300 K (in distribution);
2. bulk LiF from a variable-cell run without a thermostat (a shift in density
   and thermal state);
3. F-doped Li metal and pure Li metal;
4. a thin LiF/Li film.

All labels use 40/320 Ry
([ADR-0008](decisions/ADR-0008-40ry-labels-and-md-protocol.md)). The dataset
is small and fully labeled, which makes it a controlled testbed for comparing
UQ methods rather than a production benchmark.

The physics is deliberately secondary: the paper's claim is about uncertainty
quality and label efficiency, not about a battery property.

## Question

1. Which arm ranks held-out force and energy error best **within** each
   evaluation set (the in-distribution bulk replicas and each shifted
   environment), not only when the sets are pooled?
2. Which arm is best calibrated in distribution, and how does its calibration
   degrade along the shift?
3. *Deferred to a follow-up paper ([ADR-0010](decisions/ADR-0010-active-learning-deferred.md)):* does
   uncertainty-driven acquisition beat random acquisition at equal label
   budget on held-out DFT error?
4. What is the cost–accuracy tradeoff, in GPU-hours per retrain and per
   pool inference?

## Scope

In scope:

- `LIF64`: stoichiometric bulk LiF. It is the training environment. Its
  calibration and test sets are new independent replicas at 300 K. A
  variable-cell run without a thermostat (kinetic ≈ 160 K, 2 % denser) is the
  first shift.
- `LIWITHF`: 53 Li + 1 F, F-doped Li metal. Chemistry shift, evaluation only.
- `BCC54`: pure Li metal. Chemistry shift, evaluation only.
- `LIFINTERFACE`: 86 Li + 36 F, a thin two-layer LiF film on Li metal.
  Structure-shift stress test, evaluation only.
- `LIWITHBF`, `LIBF4`, `BLI3`: B/salt chemistry. *Dropped 2026-12-05 (owner):*
  the fine-tuned models carry only Li and F, so no arm can evaluate boron.

Out of scope:

- Li diffusivity, activation energy, and any transport observable;
- rebuilding the Li|LiF interface or generating new diffusion cells;
- SEI formation, electrochemical potential, charge transfer, and voltage;
- carbonate, oxide, hydroxide, and organic interphase chemistry;
- a DFT defect campaign beyond the tier-0 sanity check below.

The interface cell is a thin-film model, not a buried interface. Its geometry is
described as measured, and it is used as a distribution shift, not as a physical
interface claim.

## Tier-0 physical anchor

One static check, no new DFT by default (revised 2026-12-05; scope memo
`decisions/tier0-defect-check-scope.md` in the artifacts folder). Evaluate the
fine-tuned MACE potentials on the neutral bound Schottky pair in bulk LiF
(a Li vacancy and its nearest-neighbour F vacancy, 3×3×3 cell, cross-checked
at 2×2×2, positions relaxed at fixed cell). Compare its formation energy with
≈1.23 eV, half the lower Schottky bound of 2.46 eV for the neutral pair
V_LiF× in Yildirim et al., ACS Appl. Mater. Interfaces 7, 18985 (2015),
p. 15 of the accepted manuscript (VASP, PBE, 216-atom cells). The energy is
neutral and stoichiometric, so it needs no Li chemical potential and no
Fermi-level term. Accept agreement within ~0.2 eV. If the disagreement exceeds
that, escalate to a small matched-settings DFT check (2×2×2, our QE settings)
before making any physical claim. Isolated and bound Frenkel pairs are
reported as model-only numbers with committee spread.

The earlier comparison with ≈0.76 eV (vacancy) and ≈1.73 eV (interstitial)
is dropped: those are charged-defect energies (V_Li′, Li_i•) from the same
paper, with Makov–Payne corrections and a Li-metal chemical potential, which a
charge-free model trained on bulk LiF cannot reproduce. They were quoted by
the npj Comput. Mater. 2026 paper, not computed at its 110/440 Ry settings.
Script: `src/mlpdft/utils/defect_check.py`.

## Claims

We will claim:

- a measured ranking of the arms on within-environment error
  discrimination, calibration, and risk–coverage;
- a measured cost–accuracy tradeoff that includes the zero-fine-tune
  (frozen-body) operating point;
- a negative result, stated as such, if the arms do not separate.

We will not claim:

- that any arm is universally better across chemistries;
- that the interface cell is a physical buried Li|LiF interface;
- that these results transfer to transport, SEI formation, or other chemistry;
- that ensemble agreement alone establishes physical accuracy.
