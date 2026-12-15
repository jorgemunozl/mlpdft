#!/usr/bin/env python3
"""ADR-0008 stage 3 safeguard: pooled temperature of the SVR runs.

Rule (ADR-0008 note 2026-12-04, fixed before the replicas ran): pooled over
the 6 SVR runs (pilot s101 and replicas s103-s107, 2,000 analysed steps each
after a 1,000-step burn-in), the mean temperature must lie within 300 +- 10 K
and the temperature trend must stay below 2 block-bootstrap standard errors.

The pooled trend is the mean of the per-run least-squares slopes. Its standard
error comes from a moving-block bootstrap of each run's residuals about its
line, for several block lengths. Two context numbers are added: the standard
error from the spread of the 6 independent run slopes, and each run's
temperature integrated autocorrelation time.

Usage
-----
    python3 src/mlpdft/utils/qe_temperature_safeguard.py --json out.json \
        QE/stage1_pilot/bulk_svr_s101/pw.out QE/stage3_replicas_bulk_LiF/*/pw.out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from diagnose_qe_drift import parse
from estimate_qe_correlation import autocorrelation, integrated_tau

TARGET_K, TOLERANCE_K, Z_LIMIT = 300.0, 10.0, 2.0


def slope_per_1000(y: np.ndarray) -> float:
    return float(np.polyfit(np.arange(len(y)), y, 1)[0] * 1000)


def bootstrap_mean_slope(fits, resids, block, n_boot, rng) -> np.ndarray:
    """Mean over runs of the slope refitted to line + block-resampled residuals."""
    out = np.empty(n_boot)
    for b in range(n_boot):
        slopes = []
        for fit, res in zip(fits, resids):
            n = len(res)
            starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
            sample = np.concatenate([res[i:i + block] for i in starts])[:n]
            slopes.append(slope_per_1000(fit + sample))
        out[b] = np.mean(slopes)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", nargs="+", type=Path, help="pw.out of each SVR run")
    ap.add_argument("--burn-in", type=int, default=1000)
    ap.add_argument("--blocks", type=int, nargs="+", default=[25, 50, 100, 200])
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    per_run, fits, resids, slopes = {}, [], [], []
    for path in args.outputs:
        temp = np.asarray(parse(path)["temp"], float)
        a = temp[args.burn_in:]
        t = np.arange(len(a))
        fit = np.polyval(np.polyfit(t, a, 1), t)
        fits.append(fit)
        resids.append(a - fit)
        slopes.append(slope_per_1000(a))
        tau = integrated_tau(autocorrelation(a - a.mean()))
        per_run[path.parent.name] = {
            "steps": int(len(temp)),
            "T_mean_analysed_K": float(a.mean()),
            "T_mean_last1000_K": float(temp[-1000:].mean()),
            "T_std_analysed_K": float(a.std()),
            "slope_K_per_1000_steps": slopes[-1],
            "tau_T_steps": float(tau["tau"]),
        }

    pooled = np.concatenate([f + r for f, r in zip(fits, resids)])  # the analysed steps
    mean_slope = float(np.mean(slopes))
    z_block = {
        str(b): mean_slope / float(bootstrap_mean_slope(fits, resids, b, args.n_boot, rng).std())
        for b in args.blocks
    }
    se_between = float(np.std(slopes, ddof=1) / np.sqrt(len(slopes)))
    result = {
        "rule": "pooled mean within 300 +- 10 K; |trend| < 2 block-bootstrap SE",
        "burn_in": args.burn_in,
        "per_run": per_run,
        "pooled_steps": int(len(pooled)),
        "pooled_T_mean_K": float(pooled.mean()),
        "mean_rule_pass": bool(abs(pooled.mean() - TARGET_K) <= TOLERANCE_K),
        "pooled_slope_K_per_1000_steps": mean_slope,
        "trend_z_by_block": z_block,
        "trend_rule_pass": bool(all(abs(z) < Z_LIMIT for z in z_block.values())),
        "context_between_run_slope_se": se_between,
        "context_between_run_z": mean_slope / se_between,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")


if __name__ == "__main__":
    main()
