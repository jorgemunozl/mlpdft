import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase")
# src/mlpdft/utils.py shadows the utils/ script folder, so import the scripts by path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mlpdft" / "utils"))
import replica_match_check as rmc  # noqa: E402


def rock_salt(a: float = 4.0, n: int = 2):
    base = [("Li", (0, 0, 0)), ("Li", (0, .5, .5)), ("Li", (.5, 0, .5)), ("Li", (.5, .5, 0)),
            ("F", (.5, .5, .5)), ("F", (.5, 0, 0)), ("F", (0, .5, 0)), ("F", (0, 0, .5))]
    symbols, positions = [], []
    for i in np.ndindex(n, n, n):
        for s, x in base:
            symbols.append(s)
            positions.append((np.asarray(i) + x) * a)
    return symbols, np.asarray(positions, float), np.eye(3) * a * n


def data(scale: float, seed: int, frames: int = 400):
    """Harmonic frames: energy scales as T, forces and displacements as sqrt(T)."""
    rng = np.random.default_rng(seed)
    root = np.sqrt(scale)
    return {"energy": -1000 + rng.normal(18 * scale, 0.5, frames),
            "force": {s: rng.normal(0, f * root, (frames, 32, 3)) for s, f in (("Li", .21), ("F", .25))},
            "shell": rng.normal(2.04, 0.089 * root, (frames, 192))}


def verdicts(scale: float) -> dict[str, bool]:
    pool = rmc.summarise(data(1.0, 0), -1000)
    parts = [data(scale, s) for s in range(1, 7)]
    rows = rmc.compare(pool, rmc.summarise(rmc.merge(parts), -1000), [rmc.summarise(p, -1000) for p in parts])
    return {k: v["pass"] for k, v in rows.items()}


def test_first_shell_finds_six_neighbours_across_the_boundary():
    symbols, positions, cell = rock_salt()
    d = rmc.first_shell(symbols, positions + 0.3, cell)
    assert d.shape == (32 * 6,)
    assert np.allclose(d, 2.0)


def test_same_ensemble_passes_and_twice_the_temperature_fails():
    assert all(verdicts(1.0).values())
    hot = verdicts(300 / 142)
    assert hot["LiF_distance_mean_A"]  # the mean distance alone would miss it
    assert not any(v for k, v in hot.items() if k != "LiF_distance_mean_A")


def test_a_12_percent_hotter_ensemble_fails_the_energy_and_force_limits():
    v = verdicts(1.12)
    assert not v["energy_meV_per_atom"] and not v["force_rms_all"]


def test_temperature_check():
    rng = np.random.default_rng(0)
    t = np.arange(2000)
    flat = [142 + rng.normal(0, 15, 2000) for _ in range(6)]
    assert rmc.temperature_check(flat, 142, 5)["mean_pass"]
    assert rmc.temperature_check(flat, 142, 5)["trend_pass"]
    warming = [x + 0.01 * t for x in flat]
    out = rmc.temperature_check(warming, 142, 5)
    assert not out["mean_pass"] and not out["trend_pass"]
