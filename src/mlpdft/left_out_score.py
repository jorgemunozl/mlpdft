"""Score one committee member on the frames its bootstrap left out (pilot rule, ADR-0009, 2027-01-01).

A member trains on a block bootstrap of the label rung, so part of the rung is
never seen by it. Those frames may choose a training setting; the monitor
frames and the test sets may not (ADR-0004). The member and a reference member
trained on the same bootstrap are scored on the same left-out frames. The
member's recipe replaces the reference's only if its force RMSE there is at
least ``GAIN_MIN`` lower.

    python -m mlpdft.left_out_score --run-dir train/committee --rung data/train_rung.extxyz \
        --reference <file in --repo>=<sha256> --repo <results repository> --revision <commit> \
        --expect 385 --json train/committee/left_out.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mlpdft.constants import ENERGY_KEY, FORCE_KEY

GAIN_MIN = 0.10  # smallest relative fall of the force RMSE that changes the recipe


def frame_key(atoms) -> tuple[str, int]:
    return str(atoms.info["run"]), int(atoms.info["scf_step"])


def left_out(rung: list, drawn: list) -> list:
    """Frames of ``rung`` that do not occur in ``drawn``, in the rung's order."""
    keys = [frame_key(a) for a in rung]
    if len(set(keys)) != len(keys):
        raise ValueError("the rung holds two frames with the same run and SCF step")
    seen = {frame_key(a) for a in drawn}
    if not seen <= set(keys):
        raise ValueError("the bootstrap holds frames that are not in the rung")
    return [a for a, key in zip(rung, keys) if key not in seen]


def errors(forces: np.ndarray, energies: np.ndarray, frames: list) -> dict:
    """Per-frame mean squared force error, (eV/A)^2, and energy error, eV/atom."""
    sizes = np.array([len(a) for a in frames])
    reference = np.concatenate([a.arrays[FORCE_KEY] for a in frames])
    squared = ((forces - reference) ** 2).mean(axis=1)
    per_frame = np.array([part.mean() for part in np.split(squared, np.cumsum(sizes)[:-1])])
    energy = (energies - np.array([float(a.info[ENERGY_KEY]) for a in frames])) / sizes
    return {"force_mse": per_frame, "energy": energy, "atoms": sizes}


def rmse(e: dict, index=slice(None)) -> float:
    """Force RMSE in meV/A over every component of the frames in ``index``."""
    return 1000 * float(np.sqrt(np.average(e["force_mse"][index], weights=e["atoms"][index])))


def compare(member: dict, reference: dict, blocks: int = 10) -> dict:
    """The pilot rule, with the ratio in consecutive blocks of the left-out frames as its spread."""
    a, b = rmse(member), rmse(reference)
    parts = [part for part in np.array_split(np.arange(len(member["force_mse"])), blocks) if len(part)]
    ratios = [rmse(member, part) / rmse(reference, part) for part in parts]
    return {"frames": len(member["force_mse"]), "force_rmse_mev": a, "reference_force_rmse_mev": b,
            "change": a / b - 1, "change_limit": -GAIN_MIN, "replaces_recipe": bool(a <= (1 - GAIN_MIN) * b),
            "block_change": [r - 1 for r in ratios],
            "energy_rmse_mev_per_atom": 1000 * float(np.sqrt(np.mean(member["energy"] ** 2))),
            "reference_energy_rmse_mev_per_atom": 1000 * float(np.sqrt(np.mean(reference["energy"] ** 2)))}


def member_files(run_dir: Path) -> tuple[Path, Path]:
    """The model of the run's only committee member and the frames it was trained on."""
    members = json.loads((run_dir / "arms_manifest.json").read_text())["arms"]["committee"]["members"]
    if len(members) != 1:
        raise ValueError(f"{run_dir} holds {len(members)} members; the pilot rule compares one")
    seed = members[0]["name"].rsplit("_", 1)[-1]
    return (run_dir / members[0]["model_path"],
            run_dir / "committee_bootstrap_data" / f"committee_seed_{seed}_bootstrap.extxyz")


def main() -> None:
    from ase.io import read

    from mlpdft.last_layer_ensemble import fetch_base, sha256
    from mlpdft.uq_evaluate import ensemble_predictions, orx_report

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="committee folder of a --first-member-only run")
    ap.add_argument("--rung", type=Path, required=True, help="the label rung the bootstrap was drawn from")
    ap.add_argument("--reference", required=True, help="<file in --repo>=<sha256> of the reference member")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--expect", type=int, help="number of left-out frames the rule was written for")
    ap.add_argument("--limit", type=int, help="score only this many frames (rehearsal)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()

    model, drawn = member_files(args.run_dir)
    frames = left_out(read(args.rung, index=":"), read(drawn, index=":"))
    if args.expect is not None and len(frames) != args.expect:
        raise SystemExit(f"{len(frames)} left-out frames, expected {args.expect}")
    frames = frames[:args.limit]
    file, digest = args.reference.rsplit("=", 1)
    reference = fetch_base({"file": file, "sha256": digest}, args.repo, args.revision)
    forces, energies = ensemble_predictions(
        [{"model_path": str(path.resolve()), "head": None} for path in (model, Path(reference))],
        Path("/"), frames, args.device, args.dtype)
    result = {**compare(errors(forces[0], energies[0], frames), errors(forces[1], energies[1], frames)),
              "model_sha256": sha256(model), "reference": file, "reference_sha256": digest, "dtype": args.dtype}
    args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"left-out frames ({result['frames']}): force RMSE {result['force_rmse_mev']:.3f} meV/A, reference "
          f"{result['reference_force_rmse_mev']:.3f}, change {100 * result['change']:+.1f} % "
          f"(a new recipe needs {100 * result['change_limit']:.0f} %): "
          f"{'replaces the recipe' if result['replaces_recipe'] else 'the recipe stands'}")
    orx_report({"row": "left_out", "m": {key: round(result[key], 4) for key in
                                         ("force_rmse_mev", "reference_force_rmse_mev", "change")}})


if __name__ == "__main__":
    main()
