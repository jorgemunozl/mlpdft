"""A small deterministic dataset, arms manifest and mock predictor for ``uq_evaluate`` tests.

The predictor is a pure function of the arm and the frames, so two evaluations
of the same fixture give identical arrays; ``tests/data/full_arm_metrics_601255e.json``
holds what the evaluator at commit 601255e (before matched subsets) wrote for it.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

GOLDEN = Path(__file__).parent / "data" / "full_arm_metrics_601255e.json"

# arm -> (members, shared error scale, own error scale)
ARMS = {"committee": (3, 0.15, 0.08), "mhc": (4, 0.15, 0.03), "single": (1, 0.1, 0.0)}


def _frames(n: int, runs: list[str], rng, scale: float = 1.0) -> list:
    out = []
    for i in range(n):
        a = Atoms("LiF" * 2, positions=rng.normal(size=(4, 3)), cell=[5, 5, 5], pbc=True)
        a.arrays["REF_forces"] = rng.normal(size=(4, 3))
        a.info.update({"run": runs[i % len(runs)], "scf_step": 10 * i, "shift_scale": scale,
                       "REF_energy": float(rng.normal(-100.0, 1.0))})
        out.append(a)
    return out


def build(root: Path, arms: dict | None = None) -> tuple[Path, Path]:
    """Write the dataset and arms manifest under ``root``; return (run dir, dataset dir)."""
    rng = np.random.default_rng(7)
    data, run = root / "data", root / "run"
    data.mkdir(parents=True)
    run.mkdir(parents=True)
    sets = {"cal_replicas": ("calibration", _frames(36, ["r1", "r2", "r3"], rng)),
            "test_replicas": ("test", _frames(36, ["r4", "r5", "r6"], rng)),
            "test_timeblock": ("test_timeblock", _frames(30, ["t"], rng)),
            "shift_far": ("shift_far", _frames(30, ["s"], rng, scale=3.0))}
    manifest = {"sets": {}}
    for name, (role, fr) in sets.items():
        write(data / f"{name}.extxyz", fr, format="extxyz")
        manifest["sets"][name] = {"role": role}
    (data / "manifest.json").write_text(json.dumps(manifest))
    arms = arms or {name: {"kind": "ensemble", "members": [
        {"name": f"{name}_{i}", "model_path": "x", "head": None} for i in range(n)]}
        for name, (n, _, _) in ARMS.items()}
    (run / "arms_manifest.json").write_text(json.dumps({"format_version": 1, "arms": arms}))
    return run, data


def predictor(arm, run_dir, fr, device, dtype):
    """Members = reference + an error shared by every member + each member's own error."""
    names = [m["name"] for m in arm["members"]]
    family = names[0].rsplit("_", 1)[0]
    n, shared_scale, own_scale = ARMS.get(family, (len(names), 0.15, 0.05))
    key = "|".join(names) + "|" + fr[0].info["run"] + f"|{len(fr)}"
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    ref = np.concatenate([a.arrays["REF_forces"] for a in fr])
    scale = np.concatenate([np.full((len(a), 3), a.info["shift_scale"]) for a in fr])
    shared = rng.normal(0.0, shared_scale * scale)
    members = np.stack([ref + shared + rng.normal(0.0, own_scale * (1 + j) * scale)
                        for j in range(len(names))])
    ref_e = np.array([a.info["REF_energy"] for a in fr])
    energies = np.stack([ref_e + 4 * (0.3 + 0.02 * rng.normal(size=len(fr))) for _ in names])
    if len(names) == 1:
        return members[0], None, None, {"energy": energies[0], "sigma": None, "members": None}
    energy = {"energy": energies.mean(axis=0), "sigma": energies.std(axis=0, ddof=1), "members": energies}
    return members.mean(axis=0), members.std(axis=0, ddof=1), members, energy
