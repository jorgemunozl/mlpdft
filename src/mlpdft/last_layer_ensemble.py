"""Shallow ensemble of last-layer weights on one trained MACE model.

The members share every parameter except the last linear map of each readout,
as in the published shallow ensembles (Kellner & Ceriotti,
https://www.alphaxiv.org/abs/2402.16621; Schaefer et al., "How to Train a
Shallow Ensemble", https://www.alphaxiv.org/abs/2602.15747). The arm
``shallow-nll`` (``mlpdft.shallow_ensemble``) differs: each of its members is a
complete readout head, and each training step runs the model for every head.

With the rest of the model fixed, the forces are linear in the last-layer
weights ``w`` (``mlpdft.llpr``)::

    F = w^T J + F_rest ,    J = -d f / d R   (d x 3N per frame)

so ``J`` is computed once per training frame (one backward pass per feature)
and the ensemble is trained by linear algebra, without the model:

1. ``C = sum J J^T`` over the training frames. The posterior of the last-layer
   weights is ``N(w0, alpha^2 (C + varsigma^2 I)^-1)`` (last-layer prediction
   rigidity), with ``varsigma^2`` and ``alpha^2`` fitted to the starting model's
   force errors on the same training frames. No other labels are used.
2. ``K`` weight vectors are drawn from it (seeded), shifted so that their mean
   is the starting model's ``w0``.
3. They minimise jointly the Gaussian negative log-likelihood of the training
   forces, the loss of ``shallow-nll`` (``ensemble_nll``, the same variance
   floor), with full-batch L-BFGS in the coordinates that whiten the posterior,
   until the loss falls by less than ``TOLERANCE`` nats in ``CHUNK`` iterations.
   The last iterate is the model; no validation data select anything.

Each member is saved as an ordinary single-head MACE model, so the evaluator
treats the arm like any ensemble. ``features_*.npz`` keeps ``J`` for later
analysis (other sizes and seeds) without a GPU; the time of the analysis set is
recorded apart from the training time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from ase import Atoms

from mlpdft import timing
from mlpdft.llpr import Eigen, LastLayer, _linear_matrix, fit_calibration, frame_features, last_layer
from mlpdft.mace_batches import frames_to_data, load_model, reference_forces
from mlpdft.shallow_ensemble import NLL_VARIANCE_EPS, ensemble_nll

MEMBERS = 4
FEATURE_BATCH = 16
CHUNK = 50  # L-BFGS iterations between two convergence checks
TOLERANCE = 1e-6  # nats per force component
MAX_ITERATIONS = 5000


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _seconds_since(start: float, device: str) -> float:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter() - start


# --------------------------------------------------------------------------
# Features of a set of frames
# --------------------------------------------------------------------------


def force_features(model, spec: LastLayer, frames: Sequence[Atoms], device: str = "cpu",
                   batch_size: int = FEATURE_BATCH, log=print) -> dict[str, np.ndarray]:
    """``J`` (d, n) and the forces of all ``frames``, n = 3 x atoms, frames in order.

    The first two frames are also computed one at a time; a batch that does not
    reproduce them stops the run before the long part.
    """
    data = frames_to_data(model, frames, spec.head)
    dtype = np.float32 if next(model.parameters()).dtype == torch.float32 else np.float64
    pair = frame_features(model, spec, data[:2], device)
    single = [frame_features(model, spec, item, device) for item in data[:2]]
    separate = np.concatenate([item["J"] for item in single], axis=1)
    tolerance = 1e-4 if dtype is np.float32 else 1e-9
    mismatch = float(np.max(np.abs(pair["J"] - separate)) / np.max(np.abs(separate)))
    if mismatch > tolerance:
        raise RuntimeError(f"batched features differ from one frame at a time (max rel. {mismatch:.2e})")
    parts: dict[str, list[np.ndarray]] = {"J": [], "forces": [], "F_rest": []}
    worst, start, begun = 0.0, 0, time.perf_counter()
    while start < len(data):
        try:
            feats = frame_features(model, spec, data[start:start + batch_size], device)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
            log(f"[last-layer] CUDA out of memory: {batch_size} frames per batch from now on")
            continue
        rebuilt = (spec.weights @ feats["J"]).reshape(-1, 3) + feats["F_rest"]
        worst = max(worst, float(np.max(np.abs(rebuilt - feats["forces"]))))
        parts["J"].append(feats["J"].astype(dtype))
        for key in ("forces", "F_rest"):
            parts[key].append(feats[key].ravel())
        start += batch_size
        if start // batch_size in (1, 4) or start // batch_size % 16 == 0:
            log(f"[last-layer] features of {min(start, len(data))}/{len(data)} frames, "
                f"{time.perf_counter() - begun:.0f} s")
    if worst > 1e-3:
        raise RuntimeError(f"w^T J + F_rest misses the model's forces by {worst:.2e} eV/A")
    return {
        "J": np.concatenate(parts["J"], axis=1),
        "forces": np.concatenate(parts["forces"]),
        "F_rest": np.concatenate(parts["F_rest"]),
        "reference": np.concatenate([f.ravel() for f in reference_forces(frames)]),
        "atoms_per_frame": np.array([len(a) for a in frames]),
        "scf_step": np.array([int(a.info.get("scf_step", -1)) for a in frames]),
        "max_abs_reconstruction_error": np.array(worst),
        "max_rel_batch_mismatch": np.array(mismatch),
    }


# --------------------------------------------------------------------------
# Training on cached features
# --------------------------------------------------------------------------


def posterior(jac: np.ndarray, errors: np.ndarray) -> dict[str, Any]:
    """Last-layer posterior from training features and the starting model's training errors.

    ``whiten`` (d, d) maps standard normal coordinates to weight changes:
    ``whiten @ whiten.T = alpha^2 (C + varsigma^2 I)^-1``.
    """
    jac = np.asarray(jac, dtype=float)
    eigen = Eigen.of(jac @ jac.T)
    fit = fit_calibration(eigen, [jac], [errors])
    whiten = eigen.vectors * np.sqrt(fit["alpha2"] / (eigen.values + fit["varsigma2"]))
    return {"eigen": eigen, "varsigma2": fit["varsigma2"], "alpha2": fit["alpha2"],
            "at_grid_edge": bool(fit["at_grid_edge"]), "whiten": whiten}


def draw_members(n_members: int, dim: int, seed: int) -> np.ndarray:
    """Whitened starting coordinates (K, d): mean zero, expected biased variance one."""
    z = np.random.default_rng(seed).standard_normal((n_members, dim))
    z -= z.mean(axis=0)
    return z * math.sqrt(n_members / (n_members - 1))


def summary(predictions: torch.Tensor, target: torch.Tensor, eps: float) -> dict[str, Any]:
    error = predictions.mean(0) - target
    return {
        "nll": float(ensemble_nll(predictions, target, eps)),
        "rmse_mean_force": float(torch.sqrt(torch.mean(error ** 2))),
        "rms_sigma": float(torch.sqrt(torch.mean(predictions.var(dim=0, unbiased=False)))),
        "rmse_per_member": torch.sqrt(torch.mean((predictions - target) ** 2, dim=1)).tolist(),
    }


def fit_members(jac: np.ndarray, target: np.ndarray, w0: np.ndarray, n_members: int = MEMBERS,
                seed: int = 123, eps: float = NLL_VARIANCE_EPS, device: str = "cpu",
                max_iterations: int = MAX_ITERATIONS, tolerance: float = TOLERANCE,
                prior: dict[str, Any] | None = None, anchor: np.ndarray | None = None,
                penalty: float = 0.0, log=print) -> dict[str, Any]:
    """Weights (K, d) that minimise the ensemble likelihood of ``target`` = reference - F_rest.

    The members start around ``w0``. ``penalty`` adds ``penalty * mean_k
    |w_k - anchor|^2`` to the likelihood loss summed over components.
    """
    if n_members < 2:
        raise ValueError("A shallow ensemble needs at least two members")
    jac = np.asarray(jac, dtype=float)
    prior = prior or posterior(jac, w0 @ jac - target)
    whiten = prior["whiten"]
    as_tensor = lambda x: torch.as_tensor(np.asarray(x, dtype=float), dtype=torch.float64, device=device)
    features, y, base = as_tensor(whiten.T @ jac), as_tensor(target), as_tensor(w0 @ jac)
    z = as_tensor(draw_members(n_members, len(w0), seed)).requires_grad_(True)
    predict = lambda: base + z @ features
    offset, to_weights = as_tensor(w0 if anchor is None else w0 - anchor), as_tensor(whiten.T)

    def objective():  # per force component
        loss = ensemble_nll(predict(), y, eps)
        if penalty:
            loss = loss + penalty / y.numel() * torch.mean(torch.sum((offset + z @ to_weights) ** 2, dim=1))
        return loss
    with torch.no_grad():
        first = summary(predict(), y, eps)
    optimizer = torch.optim.LBFGS([z], lr=1.0, max_iter=CHUNK, max_eval=4 * CHUNK, history_size=50,
                                  tolerance_grad=1e-12, tolerance_change=0.0, line_search_fn="strong_wolfe")

    def closure():
        # The sum over components, not the mean: L-BFGS in torch skips curvature
        # updates below an absolute threshold.
        optimizer.zero_grad(set_to_none=True)
        loss = objective() * y.numel()
        loss.backward()
        return loss

    with torch.no_grad():
        history = [float(objective())]
    converged, begun = False, time.perf_counter()
    while not converged and (len(history) - 1) * CHUNK < max_iterations:
        optimizer.step(closure)
        with torch.no_grad():
            history.append(float(objective()))
        if not math.isfinite(history[-1]):
            raise RuntimeError("the likelihood is not finite")
        converged = history[-2] - history[-1] < tolerance
    closure()
    # The best any single last layer can do on these frames: a bound for the ensemble mean.
    normal = features @ features.T
    ridge = 1e-12 * torch.trace(normal) * torch.eye(len(w0), dtype=torch.float64, device=device)
    best = torch.linalg.solve(normal + ridge, features @ (y - base))
    with torch.no_grad():
        last = summary(predict(), y, eps)
        least_squares = float(torch.sqrt(torch.mean((base + best @ features - y) ** 2)))
    log(f"[last-layer] {n_members} members, seed {seed}: likelihood loss {first['nll']:.4f} -> {last['nll']:.4f} "
        f"in {(len(history) - 1) * CHUNK} iterations (converged: {converged}); training force RMSE "
        f"{1e3 * last['rmse_mean_force']:.3f} meV/A (least squares {1e3 * least_squares:.3f}), "
        f"rms sigma {1e3 * last['rms_sigma']:.3f} meV/A")
    return {
        "weights": w0 + z.detach().cpu().numpy() @ whiten.T,
        "history": history,
        "record": {"members": n_members, "seed": seed, "eps": eps, "iterations": (len(history) - 1) * CHUNK,
                   "converged": converged, "penalty": penalty, "max_abs_gradient": float(z.grad.abs().max()) / y.numel(),
                   "varsigma2": prior["varsigma2"], "alpha2": prior["alpha2"],
                   "varsigma2_at_grid_edge": prior["at_grid_edge"], "start": first, "end": last,
                   "rmse_least_squares_last_layer": least_squares,
                   "seconds": time.perf_counter() - begun},
    }


# --------------------------------------------------------------------------
# Members as MACE models
# --------------------------------------------------------------------------


def set_last_layer(model, spec: LastLayer, weights: np.ndarray) -> None:
    """Write effective last-layer ``weights`` (head scale included) into a single-head model."""
    if spec.n_heads != 1:
        raise ValueError("Only single-head models are supported")
    offset = 0
    for block in spec.blocks:
        readout = model.readouts[block["readout"]]
        linear = readout.linear_2 if block["kind"] == "nonlinear_hidden" else readout.linear
        width = len(block["indices"])
        parameter = linear.weight
        if parameter.numel() != width:
            raise RuntimeError(f"readout {block['readout']}: {parameter.numel()} weights for {width} features")
        with torch.no_grad():
            # e3nn normalises its weights; one per feature, so a unit weight gives the factor.
            parameter.fill_(1.0)
            factor = _linear_matrix(linear, block["dim_in"], parameter)[block["indices"], 0]
            values = torch.as_tensor(weights[offset:offset + width] / spec.scale, dtype=torch.float64,
                                     device=parameter.device)
            parameter.copy_((values / factor.double()).to(parameter.dtype).reshape(parameter.shape))
        offset += width
    written = last_layer(model, spec.head).weights
    limit = 1e-5 if next(model.parameters()).dtype == torch.float32 else 1e-12
    if np.max(np.abs(written - weights)) > limit * np.max(np.abs(weights)):
        raise RuntimeError("the written last layer does not match the trained weights")


def save_members(base_path: Path, weights: np.ndarray, out_dir: Path, name: str, frames: Sequence[Atoms],
                 expected: np.ndarray, device: str, dtype: str) -> list[dict]:
    """One model file per weight vector; each saved model must give the ``expected`` forces (K, n)."""
    from mlpdft.uq_evaluate import ensemble_forces

    folder = out_dir / "models"
    folder.mkdir(parents=True, exist_ok=True)
    members = []
    for index, vector in enumerate(weights):
        model = load_model(base_path, "cpu", dtype)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        set_last_layer(model, last_layer(model), vector)
        path = folder / f"{name}_{index}.model"
        torch.save(model, path)
        members.append({"name": f"{name}_{index}", "model_path": str(path.relative_to(out_dir)), "head": None})
    forces = ensemble_forces(members, out_dir, list(frames), device, dtype).reshape(len(weights), -1)
    worst = float(np.max(np.abs(forces - expected)))
    if worst > 1e-3:
        raise RuntimeError(f"saved members miss the forces of the linear model by {worst:.2e} eV/A")
    return members


# --------------------------------------------------------------------------
# One arm
# --------------------------------------------------------------------------


def parse_bases(text: str) -> dict[str, dict[str, str]]:
    """``"<arm>=<file in the results repository>=<sha256> ..."``."""
    bases = {}
    for item in text.split():
        arm, file, digest = item.split("=")
        bases[arm] = {"file": file, "sha256": digest}
    return bases


def fetch_base(base: dict[str, str], repo: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo, base["file"], repo_type="model", revision=revision))
    if sha256(path) != base["sha256"]:
        raise SystemExit(f"{base['file']}: SHA-256 differs from the node settings")
    return path


def train_arm(arm: str, base_path: Path, train_frames: Sequence[Atoms], out_dir: Path,
              analysis_frames: Sequence[Atoms] = (), n_members: int = MEMBERS, seed: int = 123,
              device: str = "cpu", dtype: str = "float32", batch_size: int = FEATURE_BATCH,
              max_iterations: int = MAX_ITERATIONS, base_record: dict | None = None, log=print) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model = load_model(base_path, device, dtype)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    spec = last_layer(model)
    log(f"[last-layer] {arm}: {spec.dim} last-layer weights, {len(train_frames)} training frames, "
        f"{n_members} members, seed {seed}")
    with timing.timed({"kind": "last_layer_features", "arm": arm, "frames": len(train_frames)}):
        train = force_features(model, spec, train_frames, device, batch_size, log)
    feature_seconds = _seconds_since(started, device)
    target = train["reference"] - train["F_rest"]
    with timing.timed({"kind": "last_layer_fit", "arm": arm, "members": n_members}):
        fit = fit_members(train["J"], target, spec.weights, n_members, seed, device=device,
                          max_iterations=max_iterations, log=log)
    checked = min(2, len(train_frames))
    n = 3 * int(train["atoms_per_frame"][:checked].sum())
    expected = fit["weights"] @ train["J"][:, :n].astype(float) + train["F_rest"][:n]
    members = save_members(base_path, fit["weights"], out_dir, arm.replace("-", "_"), train_frames[:checked],
                           expected, device, dtype)
    train_seconds = _seconds_since(started, device)
    np.savez(out_dir / "last_layer_weights.npz", weights=fit["weights"], start_weights=spec.weights,
             nll_history=np.array(fit["history"]))
    np.savez(out_dir / "features_train.npz", **train)
    analysis = None
    if len(analysis_frames):  # not part of the method: kept for later analysis, timed apart
        begun = time.perf_counter()
        held_out = force_features(model, spec, analysis_frames, device, batch_size, log)
        np.savez(out_dir / "features_analysis.npz", **held_out)
        analysis = {"frames": len(analysis_frames), "seconds": _seconds_since(begun, device)}
    record = {
        "arm": arm, "base": {**(base_record or {}), "sha256": sha256(base_path)},
        "feature_dim": spec.dim, "trained_parameters": int(fit["weights"].size),
        "train_frames": len(train_frames), "dtype": dtype, "feature_batch": batch_size,
        "feature_seconds": feature_seconds, "fit": fit["record"], "train_seconds": train_seconds,
        "max_abs_reconstruction_error": float(train["max_abs_reconstruction_error"]),
        "max_rel_batch_mismatch": float(train["max_rel_batch_mismatch"]),
        "rmse_start_model": float(np.sqrt(np.mean((train["forces"] - train["reference"]) ** 2))),
        "analysis_features": analysis,
    }
    (out_dir / "last_layer_record.json").write_text(json.dumps(record, indent=2))
    # Written last: its presence marks the arm as trained.
    (out_dir / "arms_manifest.json").write_text(json.dumps({
        "format_version": 1, "paths_relative_to": "run directory (this file's folder)",
        "arms": {arm: {"kind": "ensemble", "method": "last_layer_shallow_ensemble",
                       "base": record["base"], "members": members}},
    }, indent=2))
    log(f"[last-layer] {arm}: trained in {train_seconds:.0f} s (features {feature_seconds:.0f} s, "
        f"fit {fit['record']['seconds']:.1f} s)")
    return record


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--bases", required=True, help="<arm>=<file in --repo>=<sha256>, space separated")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--train-file", required=True, type=Path)
    ap.add_argument("--analysis-file", type=Path, help="save this set's features too (not used in training)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--members", type=int, default=MEMBERS)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--feature-batch", type=int, default=FEATURE_BATCH)
    ap.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    args = ap.parse_args(argv)
    from ase.io import read

    bases = parse_bases(args.bases)
    if args.arm not in bases:
        raise SystemExit(f"no starting model for arm {args.arm} (have {', '.join(bases)})")
    base = bases[args.arm]
    path = fetch_base(base, args.repo, args.revision)
    train_arm(args.arm, path, read(args.train_file, index=":"), args.out_dir,
              read(args.analysis_file, index=":") if args.analysis_file else (), args.members, args.seed,
              args.device, args.dtype, args.feature_batch, args.max_iterations,
              {"repo": args.repo, "revision": args.revision, "file": base["file"]})


if __name__ == "__main__":
    main()
