"""A full fine-tune that starts from the solved probe (note of 2027-01-01 in ADR-0009).

"Linear probing then full fine-tuning" (Kumar et al.,
https://www.alphaxiv.org/abs/2202.10054): the last layer is brought to its
optimum on the frozen foundation body first, then every weight is trained.

One committee member is trained, on its own block bootstrap and with the
committee's trainer, loss and number of steps (``mlpdft.uq_compare``). Only two
things differ from the committee:

* the starting model is the foundation model with its last layer solved on the
  member's own training frames (the rule of ``probe-solved``), and the atomic
  reference energies take out that model's mean energy error on those frames;
* the learning rate. The committee's rate multiplies the training loss by about
  40 in the first step, which would throw the solved start away. Each of
  ``rates`` is tried for ``SCREEN_EPOCHS`` epochs under its own cosine schedule
  (the full rate, then half of it), and the one with the lowest force error on the member's training
  frames is used. No other data select anything.

Arms, each a single model: ``probe-start`` (the starting model),
``probe-finetuned``, and ``probe-finetuned-solved``, the fine-tuned body with
its last layer solved again (``mlpdft.solved_committee``).

With ``--every-rate`` there is no trial: each of ``rates`` is used for the full
number of epochs and gives an arm of its own, ``probe-finetuned-<rate>``, next
to ``probe-start``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from ase import Atoms

from mlpdft.last_layer_ensemble import fetch_base, set_last_layer
from mlpdft.llpr import last_layer
from mlpdft.mace_batches import reference_energies, reference_forces
from mlpdft.solved_committee import MODEL_TOLERANCE, distinct, solve
from mlpdft.solved_readouts import _rms, _save_model, fingerprint, fit_ridge, foundation_path

START, FINETUNED, RESOLVED = "probe-start", "probe-finetuned", "probe-finetuned-solved"
SCREEN_EPOCHS = 2


def load(path: Path):
    model = torch.load(str(path), map_location="cpu", weights_only=False)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def same_frames(left: Sequence[Atoms], right: Sequence[Atoms]) -> bool:
    """The same frames of one run in the same order (text files round the positions)."""
    return len(left) == len(right) and all(
        a.info["scf_step"] == b.info["scf_step"] and np.array_equal(a.numbers, b.numbers)
        and np.allclose(a.positions, b.positions, rtol=0, atol=1e-6) for a, b in zip(left, right))


def solved_start(foundation, features: dict[str, np.ndarray], pool: Sequence[Atoms], frames: Sequence[Atoms]
                 ) -> tuple[Any, dict[str, Any]]:
    """The foundation model with its last layer solved on ``frames``, all of them in ``pool``.

    ``features`` are the derivatives of the pool on the foundation body. The
    record holds the mean energy error per atom, to be taken out of the atomic
    reference energies.
    """
    if str(features["fingerprint"]) != fingerprint(pool):
        raise RuntimeError("the features belong to another set of frames")
    place = {a.info["scf_step"]: i for i, a in enumerate(pool)}
    unique, counts = distinct(frames)
    places = [place[a.info["scf_step"]] for a in unique]
    if len(place) != len(pool) or not same_frames(unique, [pool[i] for i in places]):
        raise RuntimeError("the training frames are not frames of the pool")
    drawn = np.repeat(places, counts)
    ends, size = np.cumsum(features["size"]), features["size"]
    columns = [np.arange(ends[i] - size[i], ends[i]) for i in drawn]
    spec = last_layer(foundation)
    fit = fit_ridge(features["J"], features["reference"] - features["F_rest"], columns, spec.weights)
    model = deepcopy(foundation)
    set_last_layer(model, last_layer(model), fit["weights"])
    error = (reference_energies(pool) - features["f"] @ fit["weights"] - features["E_rest"]) / (size / 3)
    return model, {**fit["record"], "weights": fit["weights"].tolist(), "distinct_frames": len(unique),
                   "energy_shift_eV_per_atom": float(error[drawn].mean()),
                   "energy_spread_eV_per_atom": float(error[drawn].std())}


def training_error(model_path: Path, frames: Sequence[Atoms], device: str, dtype: str) -> float:
    """Force RMSE of a model on its own training frames; a frame drawn twice counts twice."""
    from mlpdft.uq_evaluate import ensemble_forces

    unique, counts = distinct(frames)
    forces = ensemble_forces([{"model_path": str(model_path), "head": None}], Path("/"), unique, device, dtype)[0]
    squares = np.square(forces - np.concatenate(reference_forces(unique))).mean(axis=1)
    return float(np.sqrt(np.average(squares, weights=np.repeat(counts, [len(a) for a in unique]))))


def choose(errors: dict[float, float]) -> float:
    """The rate with the lowest training error; a run that diverged never wins."""
    finite = {rate: error for rate, error in errors.items() if np.isfinite(error)}
    if not finite:
        raise RuntimeError("every learning rate diverged")
    return min(finite, key=finite.get)


def rate_label(rate: float) -> str:
    """2e-05 -> "2e-5": the rate in the name of its arm."""
    digits, exponent = f"{rate:.6e}".split("e")
    return f"{float(digits):g}e{int(exponent)}"


def write_manifest(out_dir: Path, arms: Sequence[tuple[str, str, Path]]) -> None:
    """Single-model arms (name, method, model file). Written last: its presence marks them as trained."""
    (out_dir / "arms_manifest.json").write_text(json.dumps({
        "format_version": 1, "paths_relative_to": "run directory (this file's folder)",
        "arms": {arm: {"kind": "ensemble", "method": method, "members": [
            {"name": path.stem, "model_path": str(path.relative_to(out_dir)), "head": None}]}
            for arm, method, path in arms}}, indent=2))


def run_member(start: Path, shift: float, rate: float, epochs: int, out_dir: Path, seed: int, data: Path,
               extra: Sequence[str] = ()) -> tuple[Path, Path]:
    """Train the member with the committee's trainer; its model file and its bootstrap file."""
    command = [sys.executable, "-m", "mlpdft.uq_compare", "--train-file", str(data / "train_rung.extxyz"),
               "--valid-file", str(data / "uqc_valid.extxyz"), "--calibration-file", str(data / "uqc_calibration.extxyz"),
               "--test-file", str(data / "uqc_test.extxyz"), "--arms", "committee", "--first-member-only",
               "--seeds", str(seed), "--output-dir", str(out_dir.parent), "--run-id", out_dir.name, "--device", "cuda",
               "--foundation-file", str(start), f"--reference-energy-shift={shift!r}", "--learning-rate", repr(rate),
               "--epochs", str(epochs), "--skip-evaluation", *extra]
    subprocess.run(command, check=True)
    name = f"independent_seed_{seed}"
    return out_dir / name / "models" / f"{name}.model", \
        out_dir / "committee_bootstrap_data" / f"committee_seed_{seed}_bootstrap.extxyz"


def run(foundation, features: dict[str, np.ndarray], pool: Sequence[Atoms], frames: Sequence[Atoms], out_dir: Path,
        rates: Sequence[float], epochs: int, trainer: Callable, device: str = "cuda", dtype: str = "float32",
        batch_size: int = 16, provenance: dict | None = None, every_rate: bool = False, log=print) -> dict[str, Any]:
    """Solved start, learning-rate screen, full fine-tune, solved last layer; writes the three arms.

    With ``every_rate`` each rate gets the full fine-tune and an arm instead of a screen.

    ``trainer(start, shift, rate, epochs, folder)`` returns the trained model and
    the frames it was trained on, which must be ``frames``.
    """
    from ase.io import read

    from mlpdft.uq_evaluate import ensemble_forces

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)
    model, start = solved_start(foundation, features, pool, frames)
    start_path = out_dir / "models" / "probe_start.model"
    torch.save(model, start_path)
    member = lambda path: {"name": path.stem, "model_path": str(path.relative_to(out_dir)), "head": None}
    # The saved start must give the forces of the linear prediction.
    some = [0, len(pool) // 2]
    ends, size = np.cumsum(features["size"]), features["size"]
    at = np.concatenate([np.arange(ends[i] - size[i], ends[i]) for i in some])
    direct = ensemble_forces([member(start_path)], out_dir, [pool[i] for i in some], device, dtype).ravel()
    difference = _rms(direct - (np.array(start["weights"]) @ features["J"][:, at] + features["F_rest"][at]))
    if difference > MODEL_TOLERANCE:
        raise RuntimeError(f"the starting model misses its linear prediction by {difference:.2e} eV/A (RMS)")
    shift = start["energy_shift_eV_per_atom"]
    start.update(model_minus_linear_rms=difference, training_rmse=training_error(start_path, frames, device, dtype))
    log(f"[probe-ft] start: training force RMSE {1e3 * start['training_rmse']:.3f} meV/A, energy offset {shift:.6f} "
        f"eV/atom with spread {1e3 * start['energy_spread_eV_per_atom']:.4f} meV/atom")

    def fine_tune(rate: float, n_epochs: int, folder: Path) -> tuple[Path, float, float]:
        begun = time.perf_counter()
        path, used = trainer(start_path, shift, rate, n_epochs, folder)
        seconds = time.perf_counter() - begun
        if not same_frames(read(used, index=":"), frames):
            raise RuntimeError("the trainer drew other frames than the committee's member")
        return path, training_error(path, frames, device, dtype), seconds

    if every_rate:
        arms, runs = [(START, "ridge_last_layer", start_path)], {}
        for k, rate in enumerate(rates):
            try:
                path, error, seconds = fine_tune(rate, epochs, out_dir / "finetune" / f"rate_{k}")
            except subprocess.CalledProcessError as failure:
                log(f"[probe-ft] rate {rate:g}: the trainer failed ({failure.returncode}), no arm")
                runs[repr(rate)] = {"training_rmse": None, "seconds": None}
                continue
            tuned_path = out_dir / "models" / f"probe_finetuned_{rate_label(rate)}.model"
            shutil.copy(path, tuned_path)
            arms.append((f"{FINETUNED}-{rate_label(rate)}", "fine_tune_from_solved_probe", tuned_path))
            runs[repr(rate)] = {"training_rmse": error, "seconds": seconds}
            log(f"[probe-ft] full runs: {k + 1}/{len(rates)}; rate {rate:g}, {epochs} epochs in {seconds:.0f} s: "
                f"training force RMSE {1e3 * error:.3f} meV/A")
        if len(arms) == 1:
            raise RuntimeError("the trainer failed at every learning rate")
        record = {"start": start, "epochs": epochs, "full_runs": runs, "provenance": provenance or {}}
        (out_dir / "probe_finetune_record.json").write_text(json.dumps(record, indent=2))
        write_manifest(out_dir, arms)
        return record

    screen = {}
    for k, rate in enumerate(rates):
        try:
            path, error, seconds = fine_tune(rate, SCREEN_EPOCHS, out_dir / "screen" / f"rate_{k}")
        except subprocess.CalledProcessError as failure:
            log(f"[probe-ft] rate {rate:g}: the trainer failed ({failure.returncode}), counted as diverged")
            error, seconds = float("inf"), float("nan")
        screen[rate] = {"training_rmse": error, "seconds": seconds}
        log(f"[probe-ft] screened rates: {k + 1}/{len(rates)}; rate {rate:g} training force RMSE {1e3 * error:.3f} meV/A "
            f"after {SCREEN_EPOCHS} epochs")
    rate = choose({r: entry["training_rmse"] for r, entry in screen.items()})
    log(f"[probe-ft] chosen learning rate {rate:g}")
    path, error, seconds = fine_tune(rate, epochs, out_dir / "finetune")
    tuned_path = out_dir / "models" / "probe_finetuned.model"
    shutil.copy(path, tuned_path)
    log(f"[probe-ft] fine-tuned for {epochs} epochs in {seconds:.0f} s: training force RMSE {1e3 * error:.3f} meV/A")
    tuned = load(tuned_path).to(getattr(torch, dtype)).to(device)
    fit, data, _ = solve(tuned, frames, device, batch_size, "fine-tuned body", log)
    solved_path = out_dir / "models" / "probe_finetuned_solved.model"
    _save_model(tuned, fit["weights"], solved_path)
    log(f"[probe-ft] last layer solved again: training force RMSE {1e3 * fit['record']['train_rmse']:.3f} meV/A, "
        f"cross-validated {1e3 * fit['record']['cv_rmse']:.3f}")
    np.savez(out_dir / "weights.npz", start=start.pop("weights"), finetuned=fit["trained"], solved=fit["weights"],
             path=fit["path"], penalties=fit["penalties"])
    record = {"start": start, "screen_epochs": SCREEN_EPOCHS, "screen": {repr(r): v for r, v in screen.items()},
              "learning_rate": rate, "epochs": epochs, "finetuned_training_rmse": error, "finetune_seconds": seconds,
              "solved": fit["record"], "provenance": provenance or {}}
    (out_dir / "probe_finetune_record.json").write_text(json.dumps(record, indent=2))
    write_manifest(out_dir, [
        (START, "ridge_last_layer", start_path), (FINETUNED, "fine_tune_from_solved_probe", tuned_path),
        (RESOLVED, "fine_tune_from_solved_probe_solved_last_layer", solved_path)])
    return record


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--frames", required=True, help="<file in --repo>=<sha256>: the member's training frames")
    ap.add_argument("--frames-revision", required=True)
    ap.add_argument("--features", required=True, help="<file in --repo>=<sha256>: derivatives of the training pool")
    ap.add_argument("--features-revision", required=True)
    ap.add_argument("--foundation-sha256", required=True)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--rates", type=float, nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=51)
    ap.add_argument("--every-rate", action="store_true", help="the full fine-tune at each rate instead of a trial")
    ap.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    args, extra = ap.parse_known_args(argv)  # the rest are options of mlpdft.uq_compare
    from ase.io import read

    args.run_dir, args.dataset_dir = args.run_dir.resolve(), args.dataset_dir.resolve()
    extra += ["--dtype", args.dtype]
    fetch = lambda text, revision: fetch_base(dict(zip(("file", "sha256"), text.split("="))), args.repo, revision)
    frames = read(fetch(args.frames, args.frames_revision), index=":")
    features = dict(np.load(fetch(args.features, args.features_revision)))
    pool = read(args.dataset_dir / "train_pool.extxyz", index=":")
    foundation = load(foundation_path(args.foundation_sha256))
    trainer = lambda start, shift, rate, epochs, folder: run_member(
        start, shift, rate, epochs, folder, args.seed, args.dataset_dir, extra)
    provenance = {k: str(getattr(args, k)) for k in ("repo", "frames", "frames_revision", "features", "features_revision",
                                                     "foundation_sha256", "seed")}
    run(foundation, features, pool, frames, args.run_dir, args.rates, args.epochs, trainer, dtype=args.dtype,
        provenance=provenance, every_rate=args.every_rate, log=lambda text: print(text, flush=True))


if __name__ == "__main__":
    main()
