"""The frozen-body arms with a solved last layer: probe, LLPR, multi-head committee, shallow ensemble.

Trained with Adam, the readouts of these arms stopped far from their optimum
(ADR-0009, result of 2026-12-31). Here the body and the hidden layer of the
readouts are fixed, so the forces are linear in the remaining weights,
``F = w^T J + F_rest`` (``mlpdft.llpr``), and training is linear algebra on the
derivatives ``J`` of the training frames:

* ``probe-solved``: one weight vector, the foundation model's hidden layer,
  ``argmin |w^T J - (F_ref - F_rest)|^2 + lambda |w - a|^2`` with ``a`` the
  foundation model's own weights;
* ``llpr-solved``: last-layer prediction rigidity on that probe, its two
  constants fitted on the monitor frames as in the ``llpr`` arm, the covariance
  from every training frame;
* ``mhc-solved``: four heads, each with its own random hidden layer and its own
  random ``a``, each solved on its own quarter of the frames (the split of the
  ``mhc`` arm);
* ``shallow-solved``: four weight vectors on the foundation model's hidden
  layer, started from the last-layer posterior around the probe and trained
  jointly on the Gaussian likelihood of the forces with the same penalty
  (``mlpdft.last_layer_ensemble.fit_members``), variance floor
  ``VARIANCE_FLOOR``.

``lambda`` is chosen by five-fold cross-validation over contiguous blocks of
the arm's own training frames, by the one-standard-error rule: the largest
penalty whose mean squared force error is within one standard error of the
smallest. No other data select anything.

The derivatives of the evaluation sets are computed once and shared by the
arms that use the foundation model's hidden layer; the saved MACE models of
every arm are checked against the linear predictions.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from ase import Atoms

from mlpdft import timing
from mlpdft.last_layer_ensemble import fetch_base, fit_members, set_last_layer, sha256
from mlpdft.llpr import LLPR_FORMAT_VERSION, Eigen, LastLayer, _rows, fit_calibration, last_layer
from mlpdft.mace_batches import collate, frames_to_data, load_model, reference_forces, with_head

PROBE, LLPR, MHC, SHALLOW = "probe-solved", "llpr-solved", "mhc-solved", "shallow-solved"
HEADS = 4
MEMBERS = 4
FOLDS = 5
VARIANCE_FLOOR = 1e-8  # eV^2/A^2: 0.1 meV/A, a tenth of the force error of a solved last layer
MAX_ITERATIONS = 20000
PENALTY_GRID = np.logspace(-14, 0, 57)  # times the largest eigenvalue of sum J J^T
MODEL_TOLERANCE = 5e-5  # eV/A, RMS difference allowed between a saved model and the linear prediction
FOUNDATION_KEY = "mace_omat_medium"


# --------------------------------------------------------------------------
# Sharing one GPU
# --------------------------------------------------------------------------


def release_memory() -> None:
    """Give PyTorch's unused GPU memory back, for the other processes on the same GPU."""
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


@contextmanager
def gpu_turn(lock: Path | None):
    """Hold ``lock`` while predicting, so that evaluations on one GPU take turns; None: no other process."""
    if lock is None:
        yield
        return
    with open(lock, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            release_memory()
            fcntl.flock(handle, fcntl.LOCK_UN)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


def base_model(small_path: Path, foundation_path: Path, dtype: str = "float32"):
    """The foundation model restricted to the elements of ``small_path``.

    ``small_path`` is a frozen-body model of an earlier arm: the foundation body
    with only Li and F. Its readouts are replaced by the foundation model's.
    """
    model, foundation = load_model(small_path, "cpu", dtype), load_model(foundation_path, "cpu", dtype)
    source = dict(foundation.named_parameters())
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.startswith("readouts"):
                if source[name].shape != parameter.shape:
                    raise ValueError(f"{name}: {tuple(parameter.shape)} here, {tuple(source[name].shape)} in the foundation")
                parameter.copy_(source[name])
    for m in (model, foundation):
        for parameter in m.parameters():
            parameter.requires_grad_(False)
    return model, foundation


def check_base(model, foundation, frames: Sequence[Atoms], device: str) -> float:
    """Largest force difference between the restricted model and the foundation model itself."""
    forces = []
    for m in (model.to(device), foundation.to(device)):
        batch = collate(frames_to_data(m, frames), device)
        forces.append(m(batch, training=False, compute_force=True)["forces"].detach().cpu().numpy())
    worst = float(np.max(np.abs(forces[0] - forces[1])))
    if worst > 1e-4:
        raise RuntimeError(f"the starting model misses the foundation model's forces by {worst:.2e} eV/A")
    return worst


def random_head(model, seed: int, head: int):
    """Copy of a single-head ``model`` with every readout weight drawn from N(0, 1), MACE's initialisation."""
    out = deepcopy(model)
    generator = torch.Generator().manual_seed(1000 * seed + head)
    with torch.no_grad():
        for name, parameter in out.named_parameters():
            if name.startswith("readouts"):
                parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=torch.float64).to(parameter))
    return out


def split_heads(n_frames: int, n_heads: int, seed: int) -> list[np.ndarray]:
    """Disjoint head quarters, the split of the ``mhc`` arm for frames of one configuration type."""
    order = np.random.default_rng(seed).permutation(n_frames)
    return [np.sort(order[k::n_heads]) for k in range(n_heads)]


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------


def fingerprint(frames: Sequence[Atoms]) -> str:
    digest = hashlib.sha256()
    for atoms in frames:
        digest.update(np.asarray(atoms.numbers, dtype=np.int64).tobytes())
        digest.update(np.asarray(atoms.positions, dtype=np.float64).tobytes())
        digest.update(np.asarray(atoms.cell.array, dtype=np.float64).tobytes())
    return digest.hexdigest()


def batch_features(model, spec: LastLayer, data: list, device: str, head=None,
                   seconds: dict[str, float] | None = None, own: bool = True) -> dict[str, np.ndarray]:
    """Features and derivatives of a batch of frames.

    ``J`` (d, 3N) and ``f`` (frames, d) belong to ``model``'s own hidden layer.
    With ``head``, a model that differs from ``model`` only in its readouts,
    ``J_head`` and ``f_head`` are the rows of that head's hidden layer; without
    ``own`` nothing else is computed.
    ``F_rest``, ``E_rest``: the part of the forces and energies that no
    last-layer weight touches.
    """
    clock = {} if seconds is None else seconds

    def lap(name: str, start: float) -> float:
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        now = time.perf_counter()
        clock[name] = clock.get(name, 0.0) + now - start
        return now

    begun = time.perf_counter()
    batch = with_head(collate(data, device), spec.head_index)
    positions = batch["positions"].requires_grad_(True)
    captured: dict[str, torch.Tensor] = {}
    hooks, blocks = [], {b["kind"]: b for b in spec.blocks}
    linear, hidden = (model.readouts[blocks[k]["readout"]] for k in ("linear_scalars", "nonlinear_hidden"))
    keep = lambda name: (lambda _module, args: captured.__setitem__(name, args[0]))
    hooks.append(linear.register_forward_pre_hook(keep("scalars")))
    hooks.append(hidden.register_forward_pre_hook(keep("last")))
    hooks.append(hidden.linear_2.register_forward_pre_hook(keep("hidden")))
    if hasattr(model, "pair_repulsion_fn"):
        hooks.append(model.pair_repulsion_fn.register_forward_hook(
            lambda _module, _args, out: captured.__setitem__("pair", out)))
    try:
        out = model(batch, training=True, compute_force=False)
    finally:
        for hook in hooks:
            hook.remove()
    groups = {"scalar_rows": captured["scalars"][:, blocks["linear_scalars"]["indices"]],
              "hidden_rows": captured["hidden"][:, blocks["nonlinear_hidden"]["indices"]]} if own else {}
    if head is not None:
        readout = head.readouts[blocks["nonlinear_hidden"]["readout"]]
        groups["head_rows"] = readout.non_linearity(readout.linear_1(captured["last"]))
    n_frames = len(data)
    per_frame = lambda phi: torch.zeros(n_frames, phi.shape[1], dtype=phi.dtype, device=phi.device).index_add_(
        0, batch["batch"], phi.detach()).cpu().numpy().astype(float)
    if own:
        (grad_e,) = torch.autograd.grad(out["energy"].sum(), positions, retain_graph=True)
        forces = -grad_e.detach().cpu().numpy().astype(float).ravel()
        rest = np.zeros_like(forces)
    if own and "pair" in captured:
        (grad_pair,) = torch.autograd.grad(captured["pair"].sum(), positions, retain_graph=True)
        rest = -spec.scale * grad_pair.detach().cpu().numpy().astype(float).ravel()
    now = lap("forward", begun)
    rows, sums = {}, {}
    for name, phi in groups.items():
        rows[name] = _rows(phi.sum(dim=0), positions, 1).detach().cpu().numpy().astype(np.float32 if phi.dtype == torch.float32 else float)
        sums[name] = per_frame(phi)
        now = lap(name, now)
    result = {}
    if own:
        result = {"J": np.concatenate([rows["scalar_rows"], rows["hidden_rows"]]),
                  "f": np.concatenate([sums["scalar_rows"], sums["hidden_rows"]], axis=1),
                  "forces": forces, "F_rest": rest}
        result["E_rest"] = out["energy"].detach().cpu().numpy().astype(float).ravel() - result["f"] @ spec.weights
    if head is not None:
        result["J_head"], result["f_head"] = rows["head_rows"], sums["head_rows"]
    return result


def set_features(model, spec: LastLayer, frames: Sequence[Atoms], device: str, batch_size: int = 16,
                 heads: Sequence | None = None, quarters: Sequence[np.ndarray] | None = None,
                 label: str = "", log=print, own: bool = True) -> dict[str, np.ndarray]:
    """Features of a set, columns in frame order; ``quarters[k]`` are the frames of ``heads[k]``.

    Without ``own`` only the rows of the random heads are computed.
    """
    data = frames_to_data(model, frames, spec.head)
    size = np.array([3 * len(a) for a in frames])
    ends = np.cumsum(size)
    out: dict[str, np.ndarray] = {}
    groups = [(None, np.arange(len(frames)))] if heads is None else list(zip(heads, quarters))
    if sorted(np.concatenate([g for _, g in groups])) != list(range(len(frames))):
        raise ValueError("the head quarters must hold every frame once")
    seconds: dict[str, float] = {}
    done, reported, begun = 0, time.perf_counter(), time.perf_counter()
    for head, members in groups:
        start = 0
        while start < len(members):
            chosen = members[start:start + batch_size]
            try:
                part = batch_features(model, spec, [data[i] for i in chosen], device, head, seconds, own)
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                torch.cuda.empty_cache()
                log(f"[solved] CUDA out of memory: {batch_size} frames per batch from now on")
                continue
            columns = np.concatenate([np.arange(ends[i] - size[i], ends[i]) for i in chosen])
            for key, value in part.items():
                per_frame = key in ("f", "f_head", "E_rest")
                if key not in out:
                    shape = (len(frames), *value.shape[1:]) if per_frame else (*value.shape[:-1], int(ends[-1]))
                    out[key] = np.zeros(shape, dtype=value.dtype)
                if per_frame:
                    out[key][chosen] = value
                else:
                    out[key][..., columns] = value
            start += len(chosen)
            done += len(chosen)
            if time.perf_counter() - reported > 60 or done == len(frames):
                reported = time.perf_counter()
                log(f"[solved] {label}: derivatives of {done}/{len(frames)} frames, {reported - begun:.0f} s")
    if not own:
        return {**out, "seconds": np.array(json.dumps(seconds))}
    worst = float(np.max(np.abs(spec.weights @ out["J"] + out["F_rest"] - out["forces"])))
    if worst > 1e-3:
        raise RuntimeError(f"w^T J + F_rest misses the model's forces by {worst:.2e} eV/A")
    out.update(reference=np.concatenate([f.ravel() for f in reference_forces(frames)]), size=size,
               seconds=np.array(json.dumps(seconds)), fingerprint=np.array(fingerprint(frames)),
               max_abs_reconstruction_error=np.array(worst))
    return out


def take_frames(features: dict[str, np.ndarray], chosen: Sequence[int]) -> dict[str, np.ndarray]:
    """The features of some frames of a set, with their share of the computing time."""
    size, chosen = features["size"], np.asarray(chosen)
    ends = np.cumsum(size)
    columns = np.concatenate([np.arange(ends[i] - size[i], ends[i]) for i in chosen])
    share = float(size[chosen].sum() / size.sum())
    out = {key: features[key][..., columns] for key in ("J", "forces", "F_rest", "reference")}
    out.update({key: features[key][chosen] for key in ("f", "E_rest", "size")})
    out["max_abs_reconstruction_error"] = features["max_abs_reconstruction_error"]
    out["seconds"] = np.array(json.dumps({k: share * v for k, v in json.loads(str(features["seconds"])).items()}))
    return out


class FeatureStore:
    """Features of whole sets on disk, found by the content of the set and computed when missing."""

    def __init__(self, folder: Path, model, device: str, batch_size: int = 16, log=print):
        self.folder, self.model, self.device, self.batch_size, self.log = folder, model, device, batch_size, log
        self.spec = last_layer(model)
        self._last: tuple[str, dict] | None = None  # the arms read the sets in turn
        folder.mkdir(parents=True, exist_ok=True)

    def get(self, frames: Sequence[Atoms], label: str, **heads) -> dict[str, np.ndarray]:
        key = fingerprint(frames)
        if self._last and self._last[0] == key:
            return self._last[1]
        path = self.folder / f"{key[:16]}.npz"
        if path.is_file():
            features = dict(np.load(path))
            if str(features["fingerprint"]) != key:
                raise RuntimeError(f"{path}: features of another set")
        else:
            with timing.timed({"kind": "solved_features", "set": label, "frames": len(frames),
                               "atoms": int(sum(len(a) for a in frames))}):
                features = set_features(self.model, self.spec, frames, self.device, self.batch_size,
                                        label=label, log=self.log, **heads)
            partial = path.with_suffix(".partial.npz")
            np.savez(partial, label=np.array(label), **features)
            partial.rename(path)
        self._last = (key, features)
        return features


# --------------------------------------------------------------------------
# Penalised least squares
# --------------------------------------------------------------------------


def ridge(cov: np.ndarray, cross: np.ndarray, anchor: np.ndarray, penalties: np.ndarray) -> np.ndarray:
    """``argmin |w J - t|^2 + p |w - anchor|^2`` for every penalty p; ``cov = J J^T``, ``cross = J t``."""
    eigen = Eigen.of(cov)
    residual = eigen.vectors.T @ (cross - cov @ anchor)
    return anchor + (residual / (eigen.values + np.asarray(penalties)[:, None])) @ eigen.vectors.T


def fit_ridge(jac: np.ndarray, target: np.ndarray, columns: Sequence[np.ndarray], anchor: np.ndarray,
              folds: int = FOLDS, grid: np.ndarray = PENALTY_GRID) -> dict[str, Any]:
    """Penalty by the one-standard-error rule over contiguous frame blocks, then the fit on every frame.

    ``columns[i]`` are the columns of frame ``i``, in trajectory order.
    """
    folds = min(folds, len(columns))
    blocks = [np.concatenate([columns[i] for i in part]) for part in np.array_split(np.arange(len(columns)), folds)]
    covs, crosses, squares = [], [], []
    for block in blocks:
        j, t = jac[:, block].astype(float), target[block].astype(float)
        covs.append(j @ j.T)
        crosses.append(j @ t)
        squares.append(float(t @ t))
    cov, cross = sum(covs), sum(crosses)
    penalties = float(np.linalg.eigvalsh(cov)[-1]) * np.asarray(grid)
    errors = np.empty((folds, len(penalties)))
    for k, block in enumerate(blocks):
        weights = ridge(cov - covs[k], cross - crosses[k], anchor, penalties)
        errors[k] = (np.einsum("pi,ij,pj->p", weights, covs[k], weights) - 2 * weights @ crosses[k] + squares[k]) / len(block)
    mean, standard_error = errors.mean(axis=0), errors.std(axis=0, ddof=1) / math.sqrt(folds)
    best = int(np.argmin(mean))
    chosen = int(np.max(np.flatnonzero(mean <= mean[best] + standard_error[best])))
    path = ridge(cov, cross, anchor, penalties)
    weights = path[chosen]
    mse = (weights @ cov @ weights - 2 * weights @ cross + sum(squares)) / sum(len(b) for b in blocks)
    return {"weights": weights, "path": path, "penalties": penalties, "cov": cov, "train_mse": float(mse),
            "record": {"frames": len(columns), "folds": folds, "penalty": float(penalties[chosen]),
                       "penalty_index": chosen, "penalty_smallest_error": float(penalties[best]),
                       "penalty_at_grid_edge": chosen in (0, len(penalties) - 1),
                       "cv_rmse": float(np.sqrt(mean[chosen])), "cv_rmse_smallest": float(np.sqrt(mean[best])),
                       "train_rmse": float(np.sqrt(mse)), "weight_change": float(np.linalg.norm(weights - anchor)),
                       "cv_rmse_path": np.sqrt(mean).tolist()}}


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def _save_model(model, weights: np.ndarray, path: Path) -> None:
    out = deepcopy(model).to("cpu")
    set_last_layer(out, last_layer(out), weights)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def train(model, train_frames: Sequence[Atoms], monitor_frames: Sequence[Atoms], out_dir: Path, seed: int = 123,
          device: str = "cpu", dtype: str = "float32", batch_size: int = 16, max_iterations: int = MAX_ITERATIONS,
          provenance: dict | None = None, log=print, store: "FeatureStore | None" = None,
          own_features: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """Train the four arms; ``model`` is the single-head model of ``base_model``.

    ``store`` and ``own_features`` (the training frames' features, without the
    rows of the random heads) let the nodes of a ladder share derivatives.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    store = store or FeatureStore(out_dir / "features", model.to(device), device, batch_size, log)
    spec = store.spec
    heads = [random_head(model, seed, k).to(device) for k in range(HEADS)]
    quarters = split_heads(len(train_frames), HEADS, seed)
    if own_features is None:
        data = store.get(train_frames, "training frames", heads=heads, quarters=quarters)
    else:
        rows = set_features(model, spec, train_frames, device, batch_size, heads, quarters, "random heads", log, own=False)
        data = {**own_features, **rows, "seconds": np.array(json.dumps(
            {**json.loads(str(own_features["seconds"])),
             **{k: v for k, v in json.loads(str(rows["seconds"])).items() if k == "head_rows"}}))}
        release_memory()
    ends = np.cumsum(data["size"])
    columns = [np.arange(e - s, e) for e, s in zip(ends, data["size"])]
    target = data["reference"] - data["F_rest"]
    seconds: dict[str, float] = {}

    def clocked(name: str, call):
        start = time.perf_counter()
        value = call()
        seconds[name] = time.perf_counter() - start
        return value

    probe = clocked(PROBE, lambda: fit_ridge(data["J"], target, columns, spec.weights))
    log(f"[solved] {PROBE}: training force RMSE {1e3 * probe['record']['train_rmse']:.3f} meV/A, cross-validated "
        f"{1e3 * probe['record']['cv_rmse']:.3f} (smallest {1e3 * probe['record']['cv_rmse_smallest']:.3f}), "
        f"penalty {probe['record']['penalty']:.2e}, untrained {1e3 * _rms(data['forces'] - data['reference']):.3f}")

    def solve_heads() -> list[dict]:
        fits = []
        for k, (head, members) in enumerate(zip(heads, quarters)):
            rows = np.concatenate([data["J"][:-data["J_head"].shape[0]], data["J_head"]])
            fits.append(fit_ridge(rows, target, [columns[i] for i in members], last_layer(head).weights))
            record = fits[-1]["record"]
            log(f"[solved] {MHC} head {k}: {len(members)} frames, training force RMSE {1e3 * record['train_rmse']:.3f} "
                f"meV/A, cross-validated {1e3 * record['cv_rmse']:.3f}, penalty {record['penalty']:.2e}")
        return fits

    mhc = clocked(MHC, solve_heads)

    def solve_shallow() -> dict:
        penalty, w0, jac = probe["record"]["penalty"], probe["weights"], data["J"].astype(float)
        eigen = Eigen.of(probe["cov"])
        error = w0 @ jac - target
        alpha2 = float(np.mean(error ** 2 / np.maximum(eigen.quad(jac, penalty), 1e-300)))
        prior = {"varsigma2": penalty, "alpha2": alpha2, "at_grid_edge": False,
                 "whiten": eigen.vectors * np.sqrt(alpha2 / (eigen.values + penalty))}
        # With one shared constant variance the objective is the probe's, so the penalty has the same weight.
        return fit_members(jac, target, w0, MEMBERS, seed, eps=VARIANCE_FLOOR, device=device, prior=prior,
                           anchor=spec.weights, penalty=penalty / (2 * probe["train_mse"]),
                           max_iterations=max_iterations, log=log)

    shallow = clocked(SHALLOW, solve_shallow)
    monitor = store.get(monitor_frames, "monitor frames")

    def solve_llpr() -> dict:
        eigen = Eigen.of(probe["cov"])
        error = probe["weights"] @ monitor["J"] + monitor["F_rest"] - monitor["reference"]
        fit = fit_calibration(eigen, [monitor["J"].astype(float)], [error])
        np.savez_compressed(out_dir / "llpr_covariance.npz", format_version=LLPR_FORMAT_VERSION, covariance=probe["cov"],
                            eigenvalues=eigen.values, eigenvectors=eigen.vectors, weights=probe["weights"],
                            varsigma2=fit["varsigma2"], alpha2=fit["alpha2"])
        return {k: fit[k] for k in ("varsigma2", "alpha2", "nll", "at_grid_edge")}

    rigidity = clocked(LLPR, solve_llpr)
    log(f"[solved] {LLPR}: varsigma^2 {rigidity['varsigma2']:.2e}, alpha^2 {rigidity['alpha2']:.2e}, "
        f"monitor NLL {rigidity['nll']:.3f}")

    weights = {PROBE: probe["weights"][None], MHC: np.stack([m["weights"] for m in mhc]), SHALLOW: shallow["weights"]}
    np.savez(out_dir / "weights.npz", foundation=spec.weights, probe_path=probe["path"],
             probe_penalties=probe["penalties"], **{k.replace("-", "_"): v for k, v in weights.items()})
    members: dict[str, list[dict]] = {}
    for arm, vectors in weights.items():
        members[arm] = []
        for k, vector in enumerate(vectors):
            name = f"{arm.replace('-', '_')}_{k}"
            _save_model(heads[k] if arm == MHC else model, vector, out_dir / "models" / f"{name}.model")
            members[arm].append({"name": name, "model_path": f"models/{name}.model", "head": None})
    from mlpdft.uq_evaluate import ensemble_forces

    differences = []
    for k, chosen in enumerate(quarters):  # the evaluator checks the other arms on a whole set
        some = chosen[:2]
        cols = np.concatenate([columns[i] for i in some])
        rows = np.concatenate([data["J"][:-data["J_head"].shape[0], cols], data["J_head"][:, cols]])
        direct = ensemble_forces([members[MHC][k]], out_dir, [train_frames[i] for i in some], device, dtype).ravel()
        differences.append(_rms(direct - (mhc[k]["weights"] @ rows + data["F_rest"][cols])))
    if max(differences) > MODEL_TOLERANCE:
        raise RuntimeError(f"{MHC}: saved heads differ from the linear predictions by {max(differences):.2e} eV/A (RMS)")
    ensemble = lambda arm, method: {"kind": "ensemble", "method": method, "members": members[arm]}
    record = {
        "seed": seed, "train_frames": len(train_frames), "monitor_frames": len(monitor_frames),
        "provenance": provenance or {}, "variance_floor": VARIANCE_FLOOR,
        "untrained_rmse_on_training_frames": _rms(data["forces"] - data["reference"]),
        PROBE: probe["record"], MHC: [m["record"] for m in mhc], SHALLOW: shallow["record"], LLPR: rigidity,
        "quarters": [q.tolist() for q in quarters], "fit_seconds": seconds,
        "derivative_seconds": {"training": json.loads(str(data["seconds"])), "monitor": json.loads(str(monitor["seconds"]))},
        "max_abs_reconstruction_error": float(data["max_abs_reconstruction_error"]),
        "mhc_model_minus_linear_rms": differences,
    }
    (out_dir / "solved_record.json").write_text(json.dumps(record, indent=2))
    # Written last: its presence marks the arms as trained.
    (out_dir / "arms_manifest.json").write_text(json.dumps({
        "format_version": 1, "paths_relative_to": "run directory (this file's folder)",
        "arms": {PROBE: {**ensemble(PROBE, "ridge_last_layer"), "linear": True},
                 LLPR: {"kind": "llpr", "method": "llpr", "model_path": members[PROBE][0]["model_path"], "head": None,
                        "covariance": "llpr_covariance.npz", "linear": True},
                 MHC: ensemble(MHC, "ridge_last_layer_disjoint_heads"),
                 SHALLOW: {**ensemble(SHALLOW, "last_layer_shallow_ensemble"), "linear": True}}}, indent=2))
    return record


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


class Predictor:
    """``uq_evaluate.predict`` with one pass of derivatives per set for the arms that share a hidden layer."""

    def __init__(self, run_dir: Path, store: FeatureStore, check: set[str], lock: Path | None = None):
        self.run_dir, self.store, self.check, self.lock = run_dir, store, check, lock
        self.weights = np.load(run_dir / "weights.npz")
        self.differences: dict[str, float] = {}

    def __call__(self, arm: dict, base: Path, frames: list, device: str, dtype: str) -> tuple:
        with gpu_turn(self.lock):
            return self.predict(arm, base, frames, device, dtype)

    def predict(self, arm: dict, base: Path, frames: list, device: str, dtype: str) -> tuple:
        from mlpdft import uq_evaluate

        if not arm.get("linear"):
            return uq_evaluate.predict(arm, base, frames, device, dtype)
        path = arm.get("model_path") or arm["members"][0]["model_path"]
        uq_evaluate.check_elements(uq_evaluate._model(base / path, device, dtype), frames)
        key = fingerprint(frames)
        data = self.store.get(frames, f"{len(frames)} evaluation frames")
        forces = lambda w: (w @ data["J"] + data["F_rest"]).reshape(-1, 3)
        energies = lambda w: data["f"] @ w + data["E_rest"]
        if arm["kind"] == "llpr":
            stored = np.load(base / arm["covariance"])
            eigen, w = Eigen(stored["eigenvalues"], stored["eigenvectors"]), stored["weights"]
            sigma = lambda x: np.sqrt(float(stored["alpha2"]) * eigen.quad(x.astype(float), float(stored["varsigma2"])))
            return forces(w), sigma(data["J"]).reshape(-1, 3), None, {
                "energy": energies(w), "sigma": sigma(data["f"].T), "members": None}
        name = arm["members"][0]["name"].rsplit("_", 1)[0]
        members = np.stack([forces(w) for w in self.weights[name]])
        energy = np.stack([energies(w) for w in self.weights[name]])
        if key in self.check:  # the saved MACE models must agree with the linear predictions
            direct = uq_evaluate.ensemble_forces(arm["members"], base, frames, device, dtype)
            self.differences[name] = _rms(direct - members)
            if self.differences[name] > MODEL_TOLERANCE:
                raise RuntimeError(f"{name}: saved models differ from the linear predictions by "
                                   f"{self.differences[name]:.2e} eV/A (RMS)")
        if len(members) == 1:
            return members[0], None, None, {"energy": energy[0], "sigma": None, "members": None}
        return members.mean(axis=0), members.std(axis=0, ddof=1), members, {
            "energy": energy.mean(axis=0), "sigma": energy.std(axis=0, ddof=1), "members": energy}


def evaluate(run_dir: Path, dataset_dir: Path, model, device: str, dtype: str = "float32", batch_size: int = 16,
             n_boot: int = 1000, max_frames: int | None = None, workers: int = 8, report_orx: bool = False,
             log=print, features: Path | None = None) -> dict:
    """The evaluator on every set, then the probe's force error along the penalty path (descriptive)."""
    from ase.io import read

    from mlpdft import uq_evaluate

    store = FeatureStore(features or run_dir / "features", model.to(device), device, batch_size, log)
    sets = json.loads((dataset_dir / "manifest.json").read_text())["sets"]
    names = [n for n, s in sets.items() if s["role"] not in ("train", "monitor")]
    frames = {n: read(dataset_dir / f"{n}.extxyz", index=":") for n in names}
    if max_frames:
        frames = {n: [fr[i] for i in np.unique(np.linspace(0, len(fr) - 1, max_frames).round().astype(int))]
                  if len(fr) > max_frames else fr for n, fr in frames.items()}
    checked = "test_timeblock" if "test_timeblock" in frames else names[0]
    # A shared folder of features means other evaluations beside this one: take turns on the GPU.
    predictor = Predictor(run_dir, store, {fingerprint(frames[checked])}, features / "gpu.lock" if features else None)
    report = uq_evaluate.evaluate(run_dir, dataset_dir, device=device, dtype=dtype, block_steps=1000, n_boot=n_boot,
                                  target=0.9, predictor=predictor, report_orx=report_orx, orx_rows_only=True,
                                  max_frames=max_frames, zero_shot=False, workers=workers)
    path = {"penalties": predictor.weights["probe_penalties"].tolist(), "force_rmse": {}, "foundation": {},
            "model_minus_linear_rms": predictor.differences,
            "note": "descriptive: the penalty was chosen on the training frames alone"}
    for name, fr in frames.items():
        if not (store.folder / f"{fingerprint(fr)[:16]}.npz").is_file():
            continue  # elements the arms do not know
        data = store.get(fr, name)
        error = lambda w: _rms(w @ data["J"] + data["F_rest"] - data["reference"])
        path["force_rmse"][name] = [error(w) for w in predictor.weights["probe_path"]]
        path["foundation"][name] = error(predictor.weights["foundation"])
    (run_dir / "penalty_path.json").write_text(json.dumps(path, indent=2))
    uq_evaluate.print_summary(report)
    return report


# --------------------------------------------------------------------------
# Every label count and seed set in one run
# --------------------------------------------------------------------------


def rung(pool_size: int, labels: int) -> np.ndarray:
    """Pool frames of a label count, evenly spaced (the rule of ``scripts/run_shift_ladder.sh``)."""
    if labels > pool_size:
        raise ValueError(f"{labels} labels exceed the pool of {pool_size} frames")
    return np.unique(np.linspace(0, pool_size - 1, labels).round().astype(int))


def ladder(model, nodes: Sequence[str], dataset_dir: Path, run_dir: Path, evaluate_command: Sequence[str],
           parallel: int = 3, device: str = "cuda", dtype: str = "float32", batch_size: int = 16,
           max_iterations: int = MAX_ITERATIONS, provenance: dict | None = None, log=print) -> list[dict]:
    """Train every ``<name>:<labels>:<seed>`` on shared derivatives.

    A trained node is evaluated in its own process, at most ``parallel`` at a
    time, while the next nodes train. ``evaluate_command`` starts this module's evaluation; ``--run-dir`` and
    ``--features`` are added to it. Its output goes to the node's ``evaluate.log``.
    """
    from ase.io import read

    parsed = [(name, int(labels), int(seed)) for name, labels, seed in (n.split(":") for n in nodes)]
    store = FeatureStore(run_dir / "features", model.to(device), device, batch_size, log)
    sets = json.loads((dataset_dir / "manifest.json").read_text())["sets"]
    known = set(int(z) for z in model.atomic_numbers)
    for name, meta in sets.items():  # before the evaluations, which share them
        if meta["role"] not in ("train", "monitor"):
            frames = read(dataset_dir / f"{name}.extxyz", index=":")
            if set(int(z) for a in frames for z in a.numbers) <= known:
                store.get(frames, f"{len(frames)} evaluation frames")
    pool = read(dataset_dir / "train_pool.extxyz", index=":")
    monitor = read(dataset_dir / "uqc_calibration.extxyz", index=":")
    is_trained = lambda name: (run_dir / name / "arms_manifest.json").is_file()
    is_evaluated = lambda name: (run_dir / name / "evaluation" / "metrics.json").is_file()
    to_train = [n for n in parsed if not is_trained(n[0])]
    waiting = [n[0] for n in parsed if is_trained(n[0]) and not is_evaluated(n[0])]
    running: dict[str, tuple] = {}
    failed: list[str] = []
    retried: set[str] = set()

    def advance() -> None:
        """Collect the evaluations that ended and start waiting ones."""
        for name, (process, out) in list(running.items()):
            if process.poll() is None:
                continue
            out.close()
            del running[name]
            if process.returncode:
                failed.append(name)
                log(f"[solved] node {name}: evaluation failed\n" + (run_dir / name / "evaluate.log").read_text()[-3000:])
            else:
                log(f"[solved] evaluated nodes: {sum(is_evaluated(n[0]) for n in parsed)}/{len(parsed)} ({name})")
        while waiting and len(running) < parallel:
            name = waiting.pop(0)
            out = open(run_dir / name / "evaluate.log", "w")
            running[name] = (subprocess.Popen([*evaluate_command, "--run-dir", str(run_dir / name),
                                               "--features", str(store.folder)], stdout=out, stderr=subprocess.STDOUT), out)

    try:
        if to_train:
            shared = store.get(pool, "training pool")
            release_memory()
        for name, labels, seed in to_train:
            log(f"[solved] node {name}: {labels} labels, seed {seed}")
            chosen = rung(len(pool), labels)
            train(model, [pool[i] for i in chosen], monitor, run_dir / name, seed, device, dtype, batch_size,
                  max_iterations, provenance, log, store, take_frames(shared, chosen))
            release_memory()
            log(f"[solved] trained nodes: {sum(is_trained(n[0]) for n in parsed)}/{len(parsed)}")
            waiting.append(name)
            advance()
        while True:
            while waiting or running:
                advance()
                time.sleep(0.2)
            again = [name for name in failed if name not in retried]
            if not again:
                break
            log(f"[solved] evaluating again, once: {', '.join(again)}")  # the training no longer uses the GPU
            retried.update(again)
            waiting.extend(again)
            failed[:] = [name for name in failed if name not in again]
    finally:
        for process, _ in running.values():
            process.terminate()
    table = ladder_table(run_dir, parsed)
    (run_dir / "ladder.json").write_text(json.dumps(table, indent=2))
    if failed:
        raise SystemExit(f"evaluation failed: {', '.join(failed)}")
    return table


def ladder_table(run_dir: Path, nodes: Sequence[tuple[str, int, int]]) -> list[dict]:
    """One row per node, arm and set, from the nodes' ``metrics.json``."""
    rows = []
    for name, labels, seed in nodes:
        path = run_dir / name / "evaluation" / "metrics.json"
        if not path.is_file():
            continue
        for arm, entry in json.loads(path.read_text())["arms"].items():
            for set_name, result in entry["sets"].items():
                point = result.get("point", result)
                if "force_rmse" in point:
                    rows.append({"node": name, "labels": labels, "seed": seed, "arm": arm, "set": set_name, **{
                        k: v for k, v in point.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}})
    return rows


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def foundation_path(expected: str | None = None) -> Path:
    from mlpdft.constants import MODEL_REGISTRY

    entry = MODEL_REGISTRY[FOUNDATION_KEY]
    if not entry.path.is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=entry.hf_id, repo_type="model", local_dir=str(entry.path.parent))
    if expected and sha256(entry.path) != expected:
        raise SystemExit(f"foundation model {entry.path}: SHA-256 differs from the node settings")
    return entry.path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("train", "evaluate", "ladder"))
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--body", required=True, help="<file in --repo>=<sha256> of a frozen-body Li/F model")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--foundation-sha256", default=None)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--rehearse", type=int, default=0,
                    help="first run both steps on this many training frames in a scratch folder")
    ap.add_argument("--workers", type=int, default=8, help="processes of the bootstrap")
    ap.add_argument("--features", type=Path, default=None, help="folder of features shared with other runs")
    ap.add_argument("--nodes", nargs="+", default=(), help="ladder: <name>:<labels>:<seed> ...")
    ap.add_argument("--feature-files", nargs="+", default=(),
                    help="ladder: <file in --repo>=<sha256> ..., features an earlier run computed for the same sets")
    ap.add_argument("--features-revision", default=None, help="ladder: revision of --feature-files")
    ap.add_argument("--parallel", type=int, default=3, help="ladder: nodes evaluated at the same time")
    args = ap.parse_args(argv)
    from ase.io import read

    file, digest = args.body.split("=")
    small = fetch_base({"file": file, "sha256": digest}, args.repo, args.revision)
    model, foundation = base_model(small, foundation_path(args.foundation_sha256), args.dtype)
    provenance = {"repo": args.repo, "revision": args.revision, "body": file, "body_sha256": digest,
                  "foundation_sha256": args.foundation_sha256}
    if args.step == "evaluate":
        evaluate(args.run_dir, args.dataset_dir, model, args.device, args.dtype, args.batch_size, args.n_boot,
                 workers=args.workers, report_orx=args.features is None, features=args.features)
        return
    frames = read(args.dataset_dir / "train_rung.extxyz", index=":")
    monitor = read(args.dataset_dir / "uqc_calibration.extxyz", index=":")
    worst = check_base(model, foundation, frames[:2], args.device)
    print(f"[solved] the starting model is the foundation model on Li and F (max force difference {worst:.1e} eV/A)")
    del foundation
    if args.rehearse:
        scratch = args.run_dir.parent / f".rehearsal-{args.run_dir.name}"
        shutil.rmtree(scratch, ignore_errors=True)
        few = [frames[i] for i in np.linspace(0, len(frames) - 1, args.rehearse).round().astype(int)]
        quiet = lambda *_: None
        train(model, few, monitor[:2], scratch, args.seed, args.device, args.dtype, args.batch_size, 50, log=quiet)
        evaluate(scratch, args.dataset_dir, model, args.device, args.dtype, args.batch_size, 10, max_frames=2, log=quiet)
        shutil.rmtree(scratch)
        print("[solved] rehearsal on a few frames passed; its numbers mean nothing", flush=True)
    if args.step == "ladder":
        command = [sys.executable, "-m", "mlpdft.solved_readouts", "evaluate", "--dataset-dir", str(args.dataset_dir),
                   "--body", args.body, "--repo", args.repo, "--revision", args.revision, "--device", args.device,
                   "--dtype", args.dtype, "--n-boot", str(args.n_boot), "--workers", str(args.workers),
                   *(["--foundation-sha256", args.foundation_sha256] if args.foundation_sha256 else [])]
        (args.run_dir / "features").mkdir(parents=True, exist_ok=True)
        for item in args.feature_files:
            name, checksum = item.split("=")
            shutil.copy(fetch_base({"file": name, "sha256": checksum}, args.repo, args.features_revision),
                        args.run_dir / "features" / Path(name).name)
        table = ladder(model, args.nodes, args.dataset_dir, args.run_dir, command, args.parallel, args.device, args.dtype,
                       args.batch_size, provenance=provenance)
        for row in table:
            if "@" not in row["arm"]:
                print("::orx:: " + json.dumps({"row": "results", "m": {
                    "arm": f"{row['node']} {row['arm']}", "set": row["set"],
                    "force_rmse_meV": round(1e3 * row["force_rmse"], 3),
                    **{k: round(row[v], 4) for k, v in (("rho_frame", "spearman_frame"), ("miscal", "miscal_area_raw"))
                       if v in row}}}), flush=True)
        return
    train(model, frames, monitor, args.run_dir, args.seed, args.device, args.dtype, args.batch_size, provenance=provenance)


if __name__ == "__main__":
    main()
