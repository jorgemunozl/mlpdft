#!/usr/bin/env python3
"""Coverage and resolution of candidate 95 % intervals (ADR-0009, Inference) on an a x b grid of cells.

A paired difference on a data units (replicas) and b = 3 seed sets is drawn as
d = delta + R_r + S_s + E_rs. Coverage and half-width use delta = 0. The
resolution of the chosen interval ("2-way conservative") is the true mean
difference delta that it excludes zero for in 80 % of the draws. Half-widths in
the report and resolutions are in units of the standard deviation of one cell,
sqrt(sR^2 + sS^2 + sE^2). Vectorised over simulations.

Usage
-----
    python3 src/mlpdft/utils/simulate_interval_coverage.py                # the table of ADR-0009 (3 x 3)
    python3 src/mlpdft/utils/simulate_interval_coverage.py --units 6
    python3 src/mlpdft/utils/simulate_interval_coverage.py --units 3 6 \\
        --out-dir assets/research/experiments/interval-coverage
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

SEED_SETS, DRAWS, RNG_SEED = 3, 5000, 1
CHOSEN = "2-way conservative"
POWER = 0.8
FAMILY = 8  # comparisons of the primary family: Holm's first step tests at 0.05 / 8
# scenario: standard deviations of the replica, seed and cell effects; Student t (3 df) tails
SCENARIOS = {"replica-dominated": (1, .2, .3, False), "seed-dominated": (.2, 1, .3, False),
             "both": (1, 1, .3, False), "cell noise": (.3, .3, 1, False), "both, t3 tails": (1, 1, .5, True)}


def draw(rng, scale, shape, heavy):
    return (rng.standard_t(3, shape) / np.sqrt(3) if heavy else rng.standard_normal(shape)) * scale


def two_way(d, conservative, level=0.95):
    """Centre and half-width of the two-way interval; ``conservative`` is that of ``uq_inference``."""
    _, a, b = d.shape
    m = d.mean((1, 2)); rm = d.mean(2); cm = d.mean(1)
    msr = b * rm.var(1, ddof=1); mss = a * cm.var(1, ddof=1)
    if conservative:
        comb = msr + mss; df = comb ** 2 / (msr ** 2 / (a - 1) + mss ** 2 / (b - 1))
    else:
        resid = d - rm[:, :, None] - cm[:, None, :] + m[:, None, None]
        mse = (resid ** 2).sum((1, 2)) / ((a - 1) * (b - 1))
        comb = np.maximum(msr + mss - mse, mse)
        df = np.maximum(comb ** 2 / (msr ** 2 / (a - 1) + mss ** 2 / (b - 1) + mse ** 2 / ((a - 1) * (b - 1))), 1.0)
    return m, stats.t.ppf(0.5 + level / 2, df) * np.sqrt(comb / (a * b))


def t_of(x):  # x: (draws, k)
    k = x.shape[1]
    return x.mean(1), stats.t.ppf(0.975, k - 1) * x.std(1, ddof=1) / np.sqrt(k)


def boot_rep(d, rng, nb=200):
    a = d.shape[1]
    r = d.mean(2); idx = rng.integers(0, a, (nb, a)); vals = r[:, idx].mean(2)  # (draws, nb)
    lo, hi = np.percentile(vals, [2.5, 97.5], axis=1)
    return (lo + hi) / 2, (hi - lo) / 2


def detectable(centre, half, power=POWER):
    """Smallest true mean difference whose interval excludes zero in ``power`` of the draws.

    A true difference shifts the centre and leaves the width, so the interval
    excludes zero when ``|centre + delta| > half``. Both sides count, as the
    interval is two-sided. The rate rises with delta, which bisection uses.
    """
    low, high = 0.0, float(np.max(half + np.abs(centre)))
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (low, mid) if np.mean(np.abs(centre + mid) > half) >= power else (mid, high)
    return high


def simulate(units, seeds=SEED_SETS, draws=DRAWS, rng_seed=RNG_SEED):
    """Coverage and median half-width of every method, and the resolution of the chosen one, per scenario."""
    rng = np.random.default_rng(rng_seed)
    methods = {"2-way Satterthwaite": lambda d: two_way(d, False), CHOSEN: lambda d: two_way(d, True),
               f"t, {units * seeds} cells": lambda d: t_of(d.reshape(draws, -1)),
               "t, replica means": lambda d: t_of(d.mean(2)), "t, seed means": lambda d: t_of(d.mean(1)),
               f"boot, {units} replicas": lambda d: boot_rep(d, rng)}
    out = {}
    for name, (sr, ss, se, heavy) in SCENARIOS.items():
        d = (draw(rng, sr, (draws, units, 1), heavy) + draw(rng, ss, (draws, 1, seeds), heavy)
             + draw(rng, se, (draws, units, seeds), heavy))
        cell_sd = float(np.sqrt(sr ** 2 + ss ** 2 + se ** 2))
        table = {}
        for key, f in methods.items():
            c, h = f(d)
            table[key] = {"coverage": float(np.mean(np.abs(c) <= h)), "median_half_width": float(np.median(h))}
        c, h = two_way(d, True)
        out[name] = {"sd_replica": sr, "sd_seed": ss, "sd_cell": se, "student_t3": heavy, "cell_sd": cell_sd,
                     "methods": table,
                     "chosen_half_width_in_cell_sd": table[CHOSEN]["median_half_width"] / cell_sd,
                     "detectable_80_in_cell_sd": detectable(c, h) / cell_sd,
                     "detectable_80_holm_first_in_cell_sd":
                         detectable(*two_way(d, True, 1 - 0.05 / FAMILY)) / cell_sd}
    return out


def print_table(result):
    methods = list(next(iter(result.values()))["methods"])
    print("coverage of a nominal 95% interval (median half-width)")
    print(f"{'scenario':18s}" + "".join(f"{k:>21s}" for k in methods))
    for name, row in result.items():
        print(f"{name:18s}" + "".join(f"{m['coverage']:>13.3f} ({m['median_half_width']:4.2f})"
                                      for m in row["methods"].values()))


def markdown(report):
    lines = ["# Coverage and resolution of the ADR-0009 interval", "",
             "Written by `src/mlpdft/utils/simulate_interval_coverage.py`"
             f" (`--units {' '.join(str(d['units']) for d in report['designs'].values())} --out-dir <this folder>`);"
             " the same numbers, and the other candidate intervals, are in `interval-coverage.json`.", "",
             f"{report['draws']:,} draws per row of a paired difference on a grid of data units (replicas) × "
             "seed sets: true mean + replica effect + seed effect + cell effect, with the standard deviations "
             "in the first column. Lengths are in units of the standard deviation of one cell, "
             "√(s_replica² + s_seed² + s_cell²). The Monte Carlo standard error of a coverage near 0.95 is "
             "0.003.", "",
             "- **Coverage, chosen:** the two-way t interval with variance (MS_D + MS_S)/(a b) and Satterthwaite "
             "degrees of freedom, nominal 95 %.",
             "- **Coverage, bootstrap:** the percentile bootstrap over replicas (200 resamples), not used for "
             "verdicts.",
             "- **Half-width:** the median over the draws, chosen interval.",
             "- **Detectable at 80 %:** the true mean difference for which the chosen two-sided 95 % interval "
             "excludes zero in 80 % of the draws.",
             f"- **Same, Holm:** the same at level 0.05/{FAMILY}, the first Holm step of the primary family: what "
             "the smallest of its p-values must pass. Rule 7 (same sign in every seed set) is not included."]
    for d in report["designs"].values():
        lines += ["", f"## {d['units']} data units × {d['seed_sets']} seed sets", "",
                  "| Scenario (replica, seed, cell) | Coverage, chosen | Coverage, bootstrap | Half-width | "
                  "Detectable at 80 % | Same, Holm |", "|---|---:|---:|---:|---:|---:|"]
        for name, r in d["scenarios"].items():
            boot = r["methods"][f"boot, {d['units']} replicas"]["coverage"]
            lines.append(f"| {name[0].upper() + name[1:]} ({r['sd_replica']}, {r['sd_seed']}, {r['sd_cell']}) | "
                         f"{r['methods'][CHOSEN]['coverage']:.3f} | {boot:.3f} | "
                         f"{r['chosen_half_width_in_cell_sd']:.2f} | {r['detectable_80_in_cell_sd']:.2f} | "
                         f"{r['detectable_80_holm_first_in_cell_sd']:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--units", type=int, nargs="+", default=[3], help="data units of each design to simulate")
    ap.add_argument("--out-dir", type=Path, help="write interval-coverage.json and README.md here")
    args = ap.parse_args()
    if min(args.units) < 2:
        ap.error("the two-way interval needs at least 2 data units")
    report = {"script": "src/mlpdft/utils/simulate_interval_coverage.py", "draws": DRAWS, "rng_seed": RNG_SEED,
              "nominal": 0.95, "power": POWER, "chosen": CHOSEN, "designs": {}}
    for units in args.units:
        result = simulate(units)
        if len(args.units) > 1:
            print(f"{units} data units x {SEED_SETS} seed sets")
        print_table(result)
        report["designs"][f"{units}x{SEED_SETS}"] = {"units": units, "seed_sets": SEED_SETS, "scenarios": result}
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "interval-coverage.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.out_dir / "README.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
