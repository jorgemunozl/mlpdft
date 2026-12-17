#!/usr/bin/env python3
"""Do the stage 5 replicas sample the same configurations as the training pool?

Rule (ADR-0008 note 2026-12-17, fixed before the replicas ran). The training
run's thermostat bug makes its frames a ~142 K ensemble, so the calibration and
test replicas run with stochastic velocity rescaling at tempw = 142 K. Pooled
over the 6 replicas (200 frames each: steps 1,000-2,990, stride 10) and
compared with the 1,536 frames of the training pool:

  energy    mean potential energy above the ideal lattice within 10 %;
  force     RMS of the force components: all atoms within 5 %, Li and F alone
            within 10 %;
  distance  Li-F first-shell distances (6 per atom): mean within 0.01 A and
            standard deviation within 10 %.

For a harmonic crystal 10 % in energy or 5 % in the force RMS is 10 % in
temperature (14 K). The species forces and the width of the distances get twice
that, because the training run itself varies by that much: its own later time
block is 5.3 % off the pool in the Li force. The pool is a fixed set of frames,
so it carries no sampling error; the replicas' standard error, from the spread
of the 6 runs, is printed next to every difference.

A failure does not remove a replica and does not change tempw: the mismatch is
reported next to every in-distribution result. The thermostat's own check
(``temperature`` below) is the printed temperature: pooled mean within
142 +- 5 K, and zero inside the 95 % t interval of the mean of the run slopes.

Usage
-----
    python3 src/mlpdft/utils/replica_match_check.py --json out.json \
        --pool-run dataset/LIF64_KJPAW_FINAL/LIF64_KJPAW_FINAL.out \
        dataset/LIF64_KJPAW_REP142_S*/LIF64_KJPAW_REP142_S*.out
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from extract_qe_trajectory import iter_blocks

TEMPW_K = 142.0
POOL = (500, 15_860, 10)  # first SCF block, end (excluded), stride: the 1,536-frame training pool
BURN_IN, STRIDE, FRAMES = 1000, 10, 200
TOL_ENERGY, TOL_FORCE, TOL_SPECIES, TOL_WIDTH = 0.10, 0.05, 0.10, 0.10
TOL_DISTANCE_A = 0.01
TOL_TEMPERATURE_K = 5.0
T_95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}  # two-sided t quantile by number of runs
PRINTED_T = re.compile(r"^\s+temperature\s+=\s+(\d+\.\d+)\s+K", re.M)


def first_shell(symbols: list[str], positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """The 6 shortest Li-F distances of every Li atom (minimum image, orthogonal or not)."""
    kinds = np.asarray(symbols)
    delta = positions[kinds == "F"][None, :, :] - positions[kinds == "Li"][:, None, :]
    frac = delta @ np.linalg.inv(cell)
    dist = np.linalg.norm((frac - np.rint(frac)) @ cell, axis=-1)
    return np.sort(dist, axis=1)[:, :6].ravel()


def read_frames(path: Path, first: int, stop: int | None, stride: int) -> dict:
    """Energies (meV/atom), force components (eV/A) by species and Li-F distances of the sampled frames."""
    energy, force, shell, start_energy = [], {"Li": [], "F": []}, [], None
    for blk in iter_blocks(path):
        k, n = blk["block"], len(blk["forces"])
        if k == 0:
            start_energy = blk["energy"] / n * 1000
        if stop is not None and k >= stop:
            break
        if k < first or (k - first) % stride:
            continue
        kinds = np.asarray(blk["symbols"])
        energy.append(blk["energy"] / n * 1000)
        for sp in force:
            force[sp].append(blk["forces"][kinds == sp])
        shell.append(first_shell(blk["symbols"], blk["positions"], blk["cell"]))
    return {"start_energy": start_energy, "energy": np.asarray(energy),
            "force": {sp: np.asarray(f) for sp, f in force.items()}, "shell": np.asarray(shell)}


def summarise(data: dict, e0: float) -> dict[str, float]:
    both = np.concatenate([data["force"]["Li"].ravel(), data["force"]["F"].ravel()])
    return {
        "energy_meV_per_atom": float(data["energy"].mean() - e0),
        "force_rms_all": float(np.sqrt(np.mean(both**2))),
        "force_rms_Li": float(np.sqrt(np.mean(data["force"]["Li"] ** 2))),
        "force_rms_F": float(np.sqrt(np.mean(data["force"]["F"] ** 2))),
        "LiF_distance_mean_A": float(data["shell"].mean()),
        "LiF_distance_std_A": float(data["shell"].std()),
    }


def merge(parts: list[dict]) -> dict:
    return {"energy": np.concatenate([p["energy"] for p in parts]),
            "force": {sp: np.concatenate([p["force"][sp] for p in parts]) for sp in ("Li", "F")},
            "shell": np.concatenate([p["shell"] for p in parts])}


def compare(pool: dict[str, float], pooled: dict[str, float], runs: list[dict[str, float]]) -> dict:
    """Difference, tolerance, standard error from the run spread and verdict for every quantity."""
    tolerance = {
        "energy_meV_per_atom": TOL_ENERGY * pool["energy_meV_per_atom"],
        "force_rms_all": TOL_FORCE * pool["force_rms_all"],
        "force_rms_Li": TOL_SPECIES * pool["force_rms_Li"],
        "force_rms_F": TOL_SPECIES * pool["force_rms_F"],
        "LiF_distance_mean_A": TOL_DISTANCE_A,
        "LiF_distance_std_A": TOL_WIDTH * pool["LiF_distance_std_A"],
    }
    rows = {}
    for key, tol in tolerance.items():
        diff = pooled[key] - pool[key]
        se = float(np.std([r[key] for r in runs], ddof=1) / np.sqrt(len(runs))) if len(runs) > 1 else None
        rows[key] = {"pool": pool[key], "replicas": pooled[key], "difference": diff,
                     "ratio": pooled[key] / pool[key], "tolerance": tol, "se_between_runs": se,
                     "pass": bool(abs(diff) <= tol)}
    return rows


def temperature_check(traces: list[np.ndarray], target: float, tolerance: float) -> dict:
    slopes = [float(np.polyfit(np.arange(len(t)), t, 1)[0] * 1000) for t in traces]
    mean = float(np.concatenate(traces).mean())
    n = len(slopes)
    out = {"target_K": target, "mean_K": mean, "mean_by_run_K": [float(t.mean()) for t in traces],
           "mean_pass": bool(abs(mean - target) <= tolerance),
           "slopes_K_per_1000_steps": slopes, "mean_slope": float(np.mean(slopes))}
    if n > 1:
        se = float(np.std(slopes, ddof=1) / np.sqrt(n))
        out |= {"slope_se_between_runs": se,
                "trend_pass": bool(abs(np.mean(slopes)) <= T_95.get(n, 1.96) * se)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("replicas", nargs="+", type=Path, help="pw.x log of each replica")
    ap.add_argument("--pool-run", required=True, type=Path, help="log of the training run")
    ap.add_argument("--target", type=float, default=TEMPW_K, help="tempw of the replicas (K)")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    pool_data = read_frames(args.pool_run, *POOL)
    e0 = pool_data["start_energy"]  # the training run starts from the ideal lattice
    pool = summarise(pool_data, e0)
    data = [read_frames(p, BURN_IN, BURN_IN + FRAMES * STRIDE, STRIDE) for p in args.replicas]
    runs = [summarise(d, e0) for d in data]
    traces = [np.asarray([float(v) for v in PRINTED_T.findall(p.read_text(errors="ignore"))])[BURN_IN:]
              for p in args.replicas]
    match = compare(pool, summarise(merge(data), e0), runs)
    result = {
        "pool_frames": len(pool_data["energy"]),
        "replica_frames": {p.stem: len(d["energy"]) for p, d in zip(args.replicas, data)},
        "match": match,
        "match_pass": all(row["pass"] for row in match.values()),
        "by_run": {p.stem: r for p, r in zip(args.replicas, runs)},
        "temperature": temperature_check(traces, args.target, TOL_TEMPERATURE_K),
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")


if __name__ == "__main__":
    main()
