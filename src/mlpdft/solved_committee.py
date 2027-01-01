"""The fully fine-tuned committee with its last layers solved (note of 2027-01-01 in ADR-0009).

The frozen-body arms of ``mlpdft.solved_readouts`` were compared with a
committee whose last layers still come from Adam. Here every trained member
keeps its own body and its own hidden readout layer, and its last layer is
solved with the rule of ``probe-solved``: penalised least squares on the forces
of the member's own training frames, the penalty pulling towards the member's
own trained last layer and chosen by five-fold cross-validation over contiguous
blocks (one-standard-error rule).

A member was trained on a block bootstrap of the label set. A frame drawn twice
counts twice in the fit, as it did in training, and its derivatives are computed
once. The frames are put in trajectory order, so that the folds are contiguous.

Steps: ``train`` fetches the trained members, solves them and writes the arms
``committee`` (as trained, a check of the evaluation) and ``committee-solved``;
``mlpdft.uq_evaluate`` scores both; ``path`` then gives the force error of every
set along the penalty path, as a description.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from ase import Atoms

from mlpdft import timing
from mlpdft.last_layer_ensemble import fetch_base
from mlpdft.llpr import LastLayer, _rows, last_layer
from mlpdft.mace_batches import collate, frames_to_data, load_model, reference_forces, with_head
from mlpdft.solved_readouts import _rms, _save_model, fingerprint, fit_ridge, set_features, take_frames

TRAINED, SOLVED = "committee", "committee-solved"
MODEL_TOLERANCE = 1e-4  # eV/A, RMS: rounding of a saved model; 2.5e-5 for member 123 on a CPU
PATH_STEP = 8  # the descriptive path takes every 8th penalty of the grid: one per two decades


def frozen(path: Path, device: str, dtype: str):
    # Loaded on the CPU first: a model read straight onto a GPU is saved in a form that needs one.
    model = load_model(path, "cpu", dtype).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def distinct(frames: Sequence[Atoms]) -> tuple[list[Atoms], np.ndarray]:
    """The distinct frames in trajectory order, and how often each one occurs."""
    if len({a.info.get("run", "") for a in frames}) > 1:
        raise ValueError("trajectory order needs frames of one run")
    first: dict[str, Atoms] = {}
    counts: dict[str, int] = {}
    for atoms in frames:
        key = fingerprint([atoms])
        first.setdefault(key, atoms)
        counts[key] = counts.get(key, 0) + 1
    order = sorted(first, key=lambda key: int(first[key].info["scf_step"]))
    return [first[key] for key in order], np.array([counts[key] for key in order])


def solve(model, frames: Sequence[Atoms], device: str = "cpu", batch_size: int = 16, label: str = "",
          log=print) -> tuple[dict[str, Any], dict[str, np.ndarray], list[Atoms]]:
    """The fit of one member on its own training frames, with the features of the distinct ones."""
    unique, counts = distinct(frames)
    spec = last_layer(model)
    with timing.timed({"kind": "solved_features", "set": label, "frames": len(unique),
                       "atoms": int(sum(len(a) for a in unique))}):
        data = set_features(model, spec, unique, device, batch_size, label=label, log=log)
    ends = np.cumsum(data["size"])
    columns = [np.arange(e - s, e) for e, s in zip(ends, data["size"])]
    repeated = [columns[i] for i in np.repeat(np.arange(len(unique)), counts)]
    start = time.perf_counter()
    fit = fit_ridge(data["J"], data["reference"] - data["F_rest"], repeated, spec.weights)
    fit["trained"] = spec.weights
    every = np.concatenate(repeated)
    fit["record"].update(distinct_frames=len(unique), fit_seconds=time.perf_counter() - start,
                         trained_rmse=_rms((data["forces"] - data["reference"])[every]))
    return fit, {**data, "counts": counts}, unique


def train(models: dict[str, Path], frames: dict[str, Sequence[Atoms]], out_dir: Path, device: str = "cpu",
          dtype: str = "float32", batch_size: int = 16, provenance: dict | None = None, log=print) -> dict[str, Any]:
    """Solve every member of ``models`` on ``frames[name]`` and write both arms."""
    from mlpdft.uq_evaluate import ensemble_forces

    (out_dir / "trained").mkdir(parents=True, exist_ok=True)
    (out_dir / "features").mkdir(exist_ok=True)
    members: dict[str, list[dict]] = {TRAINED: [], SOLVED: []}
    records, weights = {}, {}
    for name, path in models.items():
        model = frozen(path, device, dtype)
        start = time.perf_counter()
        fit, data, unique = solve(model, frames[name], device, batch_size, name, log)
        seconds = time.perf_counter() - start
        shutil.copy(path, out_dir / "trained" / f"{name}.model")
        solved = f"models/{name}_solved.model"
        _save_model(model, fit["weights"], out_dir / solved)
        # The saved model must agree with the linear prediction.
        few = take_frames(data, [0, len(unique) // 2, len(unique) - 1])
        direct = ensemble_forces([{"model_path": solved, "head": None}], out_dir,
                                 [unique[0], unique[len(unique) // 2], unique[-1]], device, dtype).ravel()
        difference = _rms(direct - (fit["weights"] @ few["J"] + few["F_rest"]))
        if difference > MODEL_TOLERANCE:
            raise RuntimeError(f"{name}: the saved model differs from the linear prediction by {difference:.2e} eV/A (RMS)")
        np.savez(out_dir / "features" / f"{name}.npz", **data)
        members[TRAINED].append({"name": name, "model_path": f"trained/{name}.model", "head": None})
        members[SOLVED].append({"name": f"{name}_solved", "model_path": solved, "head": None})
        records[name] = {**fit["record"], "seconds": seconds, "model_minus_linear_rms": difference,
                         "derivative_seconds": json.loads(str(data["seconds"]))}
        weights.update({f"{name}/{key}": fit[key] for key in ("trained", "weights", "path", "penalties")})
        record = fit["record"]
        log(f"[solved] {name}: {len(unique)} distinct of {record['frames']} frames, training force RMSE "
            f"{1e3 * record['trained_rmse']:.3f} -> {1e3 * record['train_rmse']:.3f} meV/A, cross-validated "
            f"{1e3 * record['cv_rmse']:.3f}, penalty {record['penalty']:.2e} (grid {record['penalty_index']})")
        log(f"[solved] solved members: {len(records)}/{len(models)}")
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    np.savez(out_dir / "weights.npz", **weights)
    result = {"members": records, "provenance": provenance or {}}
    (out_dir / "solved_record.json").write_text(json.dumps(result, indent=2))
    # Written last: its presence marks the arms as trained.
    (out_dir / "arms_manifest.json").write_text(json.dumps({
        "format_version": 1, "paths_relative_to": "run directory (this file's folder)",
        "arms": {TRAINED: {"kind": "ensemble", "method": "independent_committee", "members": members[TRAINED]},
                 SOLVED: {"kind": "ensemble", "method": "independent_committee_solved_last_layer",
                          "members": members[SOLVED]}}}, indent=2))
    return result


def forces_of(model, spec: LastLayer, vectors: np.ndarray, frames: Sequence[Atoms], device: str = "cpu",
              batch_size: int = 16) -> np.ndarray:
    """Forces (len(vectors), 3N) of ``model`` with each of the last layers ``vectors``: one backward pass each."""
    data = frames_to_data(model, frames, spec.head)
    blocks = {b["kind"]: b for b in spec.blocks}
    linear, hidden = (model.readouts[blocks[k]["readout"]] for k in ("linear_scalars", "nonlinear_hidden"))
    parts = []
    for start in range(0, len(data), batch_size):
        batch = with_head(collate(data[start:start + batch_size], device), spec.head_index)
        positions = batch["positions"].requires_grad_(True)
        captured: dict[str, torch.Tensor] = {}
        keep = lambda name: (lambda _module, args: captured.__setitem__(name, args[0]))
        hooks = [linear.register_forward_pre_hook(keep("linear_scalars")),
                 hidden.linear_2.register_forward_pre_hook(keep("nonlinear_hidden"))]
        try:
            energy = model(batch, training=True, compute_force=False)["energy"].sum()
        finally:
            for hook in hooks:
                hook.remove()
        phi = torch.cat([captured[b["kind"]][:, b["indices"]] for b in spec.blocks], dim=1).sum(dim=0)
        # Relative to the model's own last layer, whose energy holds everything no weight touches.
        change = torch.as_tensor(vectors - spec.weights, dtype=phi.dtype, device=phi.device)
        parts.append(_rows(change @ phi + energy, positions, 1).detach().cpu().numpy().astype(float))
    return np.concatenate(parts, axis=1)


def penalty_path(run_dir: Path, dataset_dir: Path, device: str = "cpu", dtype: str = "float32", batch_size: int = 16,
                 max_frames: int | None = None, log=print) -> dict:
    """Force error of every set along the penalty path, per member and for the mean of all members."""
    from ase.io import read

    from mlpdft.uq_evaluate import UnsupportedElements, check_elements

    members = json.loads((run_dir / "arms_manifest.json").read_text())["arms"][TRAINED]["members"]
    weights = np.load(run_dir / "weights.npz")
    sets = json.loads((dataset_dir / "manifest.json").read_text())["sets"]
    chosen = np.arange(0, len(weights[f"{members[0]['name']}/penalties"]), PATH_STEP)
    labels = ["trained", "solved", *(f"grid {i}" for i in chosen)]
    report: dict[str, Any] = {
        "last_layers": labels, "sets": {},
        "note": "descriptive: the penalty was chosen on the training frames alone; grid i is a fixed ratio to the "
                "largest eigenvalue of the member's own second-moment matrix"}
    for name, meta in sets.items():
        if meta["role"] in ("train", "monitor"):
            continue
        frames = read(dataset_dir / f"{name}.extxyz", index=":")[:max_frames]
        reference = np.concatenate([f.ravel() for f in reference_forces(frames)])
        total, errors = 0.0, {}
        try:
            for member in members:
                key = member["name"]
                model = frozen(run_dir / member["model_path"], device, dtype)
                check_elements(model, frames)
                vectors = np.concatenate([weights[f"{key}/trained"][None], weights[f"{key}/weights"][None],
                                          weights[f"{key}/path"][chosen]])
                error = forces_of(model, last_layer(model), vectors, frames, device, batch_size) - reference
                errors[key] = np.sqrt(np.mean(error ** 2, axis=1)).tolist()
                total = total + error / len(members)
        except UnsupportedElements:
            continue
        report["sets"][name] = {"members": errors, "mean_of_members": np.sqrt(np.mean(total ** 2, axis=1)).tolist()}
        log(f"[solved] path {name}: " + ", ".join(
            f"{label} {1e3 * value:.2f}" for label, value in zip(labels, report["sets"][name]["mean_of_members"])))
    (run_dir / "penalty_path.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("train", "path"))
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--repo")
    ap.add_argument("--revision")
    ap.add_argument("--source", help="train: folder of the committee in --repo")
    ap.add_argument("--members", nargs="+", default=(), help="train: <seed>=<sha256 of the model>=<sha256 of its frames> ...")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)
    if args.step == "path":
        penalty_path(args.run_dir, args.dataset_dir, args.device, args.dtype, args.batch_size)
        return
    from ase.io import read

    models, frames, files = {}, {}, {}
    for item in args.members:
        seed, model_sha, frames_sha = item.split("=")
        name = f"independent_seed_{seed}"
        files[name] = {
            "model": {"file": f"{args.source}/{name}/models/{name}.model", "sha256": model_sha},
            "frames": {"file": f"{args.source}/committee_bootstrap_data/committee_seed_{seed}_bootstrap.extxyz",
                       "sha256": frames_sha}}
        models[name] = fetch_base(files[name]["model"], args.repo, args.revision)
        frames[name] = read(fetch_base(files[name]["frames"], args.repo, args.revision), index=":")
    print(f"[solved] {len(models)} trained members and their frames fetched, checksums ok", flush=True)
    train(models, frames, args.run_dir, args.device, args.dtype, args.batch_size,
          {"repo": args.repo, "revision": args.revision, "files": files})


if __name__ == "__main__":
    main()
