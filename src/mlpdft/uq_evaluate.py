"""Evaluate trained UQ arms on every set of a dataset and compute the metrics.

Reads ``arms_manifest.json`` from a ``uq_compare`` run directory:

    {"<arm>": {"kind": "ensemble", "members": [{"name", "model_path", "head"}, ...]},
     "llpr":  {"kind": "llpr", "model_path", "head", "covariance"}}

(paths relative to the run directory) and the dataset ``manifest.json`` written
by ``build_shift_ladder_dataset.py`` (set name -> role and file). For each arm
and set it saves per-atom errors and uncertainties, then computes
``uq_metrics.summarize``:

* calibration (``alpha`` by NLL, split-conformal ``q``) is fitted on the set
  whose role is ``calibration`` and applied unchanged to every other set;
* shift-detection AUROC is computed against the in-distribution test set
  (role ``test``; until the replicas exist, ``test_timeblock`` is used and the
  output says so);
* for every ensemble, each member's force errors are saved (``member_err``) and
  ``uq_metrics.ensemble_diversity`` is reported per set; for every arm with an
  uncertainty, ``uq_metrics.shift_growth`` compares each set with the
  in-distribution test set (``assets/research/methods/ensemble-diversity.md``);
* every set also gets a risk-coverage summary (force RMSE after rejecting the
  most uncertain frames), and single-trajectory sets the force RMSE of each
  time block (the leakage trend of the 2026-11-25 review);
* energies come from the same forward pass: each frame's per-atom energy error
  (and, for ensembles and LLPR, its uncertainty) is saved and summarised by
  ``uq_metrics.energy_summary``; these are secondary metrics (ADR-0009);
* a set holding an element a model was not trained on (fine-tuned models keep
  only the training pool's Li and F, so the boron sets) is skipped for that
  arm and recorded as such; the zero-shot model covers every element;
* bootstrap blocks are replicas (``run``) when a set has several runs,
  otherwise time blocks of ``--block-steps`` SCF steps;
* sigma floor (ADR-0009 note 2026-12-19): every metric that divides by sigma
  uses ``max(sigma, uq_metrics.SIGMA_FLOOR)``; each row's ``sigma_floor``
  records how many components the floor raised (``n_floored``; for subsets,
  summed over them, with ``n_floored_subsets``) and how many are non-finite
  (``n_nonfinite``, never hidden). For every ensemble, each row's
  ``member_check`` lists member pairs identical on every component (rule 1);
  either finding is also printed as a warning;
* matched-size variants (off with ``--no-subsets``): an ensemble of M members
  is also scored on every k-member subset for each k in ``SUBSET_SIZES``
  (2, 3, 4) below M, reusing the members' predictions (no model is run again):
  a five-member committee gives ``@k4``, ``@k3`` and ``@k2``, a four-member
  ensemble ``@k3`` and ``@k2``. Each
  subset predicts with the mean and the sample spread (ddof = 1) of its k
  members, fits its own alpha and conformal q on the calibration set, and is
  scored like the full arm; metrics are averaged over the C(M, k) subsets, and
  their intervals are percentiles of that average over the shared bootstrap
  draws (``uq_metrics.summarize_subsets``). They are reported as
  ``<arm>@k<k>`` with ``variant_of`` the arm, and write no ``.npz``;
* the shallow ensemble's MACE warm-up model (four heads on every frame, force
  loss), when its run record names one that exists, is evaluated as the extra
  ensemble ``shallow-warmup`` (``variant_of`` ``shallow-nll``), with its own
  subsets; otherwise it is skipped with the reason printed and recorded under
  ``variants_skipped`` (off with ``--no-shallow-warmup``);
* LLPR on a full fine-tune (``--llpr-full-finetune``; exploratory, used in no
  verdict, ADR-0009 note 2026-12-19): the committee's first member gets an
  LLPR covariance with the recipe of the ``llpr`` arm, which fits it on the
  frozen probe (``uq_compare``: up to ``--llpr-max-train-frames`` random
  frames of the training rung with the run's split seed, the energy weight,
  varsigma^2 and alpha^2 by NLL on the runner's calibration file). Frames come
  from ``train_rung.extxyz`` and ``uqc_calibration.extxyz`` in the dataset
  folder (where ``scripts/run_shift_ladder.sh`` writes them) unless given.
  The covariance is saved under ``llpr_full/`` of the committee's run and
  reused when it matches. The arm is evaluated as ``llpr-full`` with
  ``variant_of`` ``committee``, so ``uq_inference`` does not pool it; a run
  without a committee skips it with the reason recorded. It needs the GPU on
  real sets (one Jacobian per frame);
* a committee arm trained with ``uq_compare --first-member-only`` (the rule-3
  control of ``mlpdft.convergence_check``; its manifest entry has
  ``first_member_only``) holds one member. It is scored as any single model,
  accuracy only (``alpha``, ``conformal_q`` null, no uncertainty metrics), and
  its member's force RMSE is reported where a committee's are,
  ``diversity.member_rmse``, with ``member_err`` saved; the arm's ``control``
  record is copied into its report.

Models are evaluated in batches of frames on the GPU; the bootstrap of the
different sets runs in parallel CPU processes.

Usage
-----
    python -m mlpdft.uq_evaluate --run-dir <run> --dataset-dir <dataset> --device cuda
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ase.io import read

from mlpdft import timing, uq_metrics

FORCES_KEY = "REF_forces"
ENERGY_KEY = "REF_energy"
BATCH_SIZE = 16  # frames per forward pass when evaluating a model
# Matched-size variants: every k-member subset, for each k below the arm's size.
# A 5-member committee is scored at k = 4, 3, 2; the 4-member ensembles (MHC,
# shallow-nll, the snapshot run) at k = 3, 2; so every ensemble meets the
# others at 4, 3 and 2 members.
SUBSET_SIZES = (2, 3, 4)
SHALLOW_ARM = "shallow-nll"
WARMUP_VARIANT = "shallow-warmup"
COMMITTEE_ARM = "committee"
LLPR_FULL_VARIANT = "llpr-full"
LLPR_FULL_DIR = "llpr_full"
LLPR_DEFAULTS = {"max_train_frames": 300, "energy_weight": 0.0}  # uq_compare's --llpr-* defaults
DEFAULT_SPLIT_SEED = 123  # uq_compare's --split-seed default


class UnsupportedElements(ValueError):
    """A set holds elements that a model has no embedding for."""

    def __init__(self, missing):
        self.missing = sorted(int(z) for z in missing)
        super().__init__(f"elements {self.missing} are not in the model")


def check_elements(model, frames: list) -> None:
    known = {int(z) for z in model.atomic_numbers}
    present = {int(z) for atoms in frames for z in atoms.numbers}
    if present - known:
        raise UnsupportedElements(present - known)


_MODELS: dict[tuple, object] = {}  # a few loaded models, reused across the sets of an arm
_MAX_MODELS = 4


def _model(path: Path, device: str, dtype: str):
    from mlpdft.mace_batches import load_model

    key = (str(path), device, dtype)
    if key not in _MODELS:
        if len(_MODELS) >= _MAX_MODELS:
            _MODELS.pop(next(iter(_MODELS)))
        model = load_model(path, device, dtype)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        _MODELS[key] = model
    return _MODELS[key]


def _forces_and_energies(model, data: list, head_index: int, device: str,
                         batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    from mlpdft.mace_batches import collate, with_head

    forces, energies = [], []
    with timing.timed({"kind": "eval_member", "frames": len(data),
                       "atoms": int(sum(int(d.num_nodes) for d in data))}):
        for start in range(0, len(data), batch_size):
            batch = with_head(collate(data[start:start + batch_size], device), head_index)
            prediction = model(batch, training=False, compute_force=True)
            forces.append(prediction["forces"].detach().cpu().numpy())
            energies.append(prediction["energy"].detach().cpu().numpy().reshape(-1))
    return np.concatenate(forces).astype(float), np.concatenate(energies).astype(float)


def ensemble_forces(members: list[dict], run_dir: Path, frames: list, device: str, dtype: str,
                    batch_size: int | None = None) -> np.ndarray:
    """Forces of every member on every frame, shape (members, atoms, 3)."""
    return ensemble_predictions(members, run_dir, frames, device, dtype, batch_size)[0]


def ensemble_predictions(members: list[dict], run_dir: Path, frames: list, device: str, dtype: str,
                         batch_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Forces, shape (members, atoms, 3), and total energies, shape (members, frames), of every member.

    Builds the same graphs as ``MACECalculator`` (``mlpdft.mace_batches``),
    once per model architecture rather than once per member, evaluates
    ``batch_size`` frames per pass (default ``BATCH_SIZE``), and resolves each
    head explicitly instead of falling back silently to another one.
    """
    from mlpdft.mace_batches import frames_to_data, model_heads, resolve_head

    batch_size = batch_size or BATCH_SIZE
    graphs: dict[tuple, list] = {}
    forces, energies = [], []
    for member in members:
        model = _model(run_dir / member["model_path"], device, dtype)
        check_elements(model, frames)
        name, index = resolve_head(model, member.get("head"))
        key = (tuple(int(z) for z in model.atomic_numbers), float(model.r_max), tuple(model_heads(model)))
        if key not in graphs:  # the head index is set per batch, so heads share graphs
            with timing.timed({"kind": "eval_graphs", "frames": len(frames),
                               "atoms": int(sum(len(a) for a in frames))}):
                graphs[key] = frames_to_data(model, frames, name)
        f, e = _forces_and_energies(model, graphs[key], index, device, batch_size)
        forces.append(f)
        energies.append(e)
    return np.stack(forces), np.stack(energies)


def member_forces(model_path: Path, head: str | None, frames: list, device: str, dtype: str,
                  batch_size: int | None = None) -> np.ndarray:
    """Forces of one model (one head) on every frame, concatenated over atoms."""
    member = {"model_path": str(Path(model_path).resolve()), "head": head}
    return ensemble_forces([member], Path("/"), frames, device, dtype, batch_size)[0]


def llpr_forces_and_sigma(spec: dict, run_dir: Path, frames: list, device: str,
                          dtype: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Model forces, LLPR force sigmas, and frame energies with their LLPR sigma, from one pass."""
    from mlpdft.llpr import predict as llpr_predict

    check_elements(_model(run_dir / spec["model_path"], device, dtype), frames)
    results = llpr_predict(run_dir / spec["model_path"], spec.get("head"),
                           run_dir / spec["covariance"], frames, device=device, dtype=dtype)
    energy = {"energy": np.array([float(r["energy"]) for r in results]),
              "sigma": np.array([float(r["energy_sigma"]) for r in results]), "members": None}
    return (np.concatenate([r["forces"] for r in results]),
            np.concatenate([r["force_sigma"] for r in results]), energy)


def predict(arm: dict, run_dir: Path, frames: list, device: str, dtype: str) -> tuple:
    """Mean forces and their uncertainty (None for a single model without UQ).

    Returns ``(mean, sigma, members, energy)``. ``members`` holds every
    member's forces, shape (members, atoms, 3), for an ensemble and is None
    otherwise. ``energy`` holds the per-frame total energy (``energy``, eV), its
    uncertainty (``sigma``, None without UQ) and each member's energies
    (``members``, shape (members, frames), ensembles only). A custom
    ``predictor`` may return only the first two or three elements.
    """
    if arm["kind"] == "llpr":
        forces, sigma, energy = llpr_forces_and_sigma(arm, run_dir, frames, device, dtype)
        return forces, sigma, None, energy
    members, energies = ensemble_predictions(arm["members"], run_dir, frames, device, dtype)
    if len(members) == 1:
        return members[0], None, None, {"energy": energies[0], "sigma": None, "members": None}
    energy = {"energy": energies.mean(axis=0), "sigma": energies.std(axis=0, ddof=1), "members": energies}
    return members.mean(axis=0), members.std(axis=0, ddof=1), members, energy


def blocks_for(frames: list, block_steps: int) -> tuple[np.ndarray, str]:
    runs = [a.info.get("run", "") for a in frames]
    if len(set(runs)) > 1:
        labels = {r: i for i, r in enumerate(sorted(set(runs)))}
        return np.array([labels[r] for r in runs]), "replica"
    steps = np.array([int(a.info.get("scf_step", i)) for i, a in enumerate(frames)])
    return steps // block_steps, f"time blocks of {block_steps} steps"


def load_arms(run_dir: Path, zero_shot: bool = True) -> dict:
    """Arms of one run directory, or of every sub-run below it that has a manifest.

    ``zero_shot`` adds the foundation model as an accuracy reference when no
    run trained it; pass False when evaluating one arm group of a larger run.
    """
    manifests = [run_dir / "arms_manifest.json"] if (run_dir / "arms_manifest.json").exists() \
        else sorted(run_dir.glob("*/arms_manifest.json"))
    if not manifests:
        raise SystemExit(f"no arms_manifest.json under {run_dir}")
    arms = {}
    foundation = None
    for manifest in manifests:
        content = json.loads(manifest.read_text())
        # uq_compare writes {"format_version", "foundation_model", "arms": {...}}
        foundation = foundation or content.get("foundation_model")
        for name, arm in content.get("arms", content).items():
            if not isinstance(arm, dict) or "kind" not in arm:
                continue
            if name in arms:
                raise SystemExit(f"arm {name} appears in two runs under {run_dir}")
            arms[name] = {**arm, "_base": str(manifest.parent)}
    if zero_shot and foundation and "zero-shot" not in arms:  # accuracy reference on every set
        arms["zero-shot"] = {"kind": "ensemble", "_base": str(run_dir),
                             "members": [{"name": "foundation", "model_path": foundation, "head": None}]}
    return arms


def subset_sizes(n_members: int) -> list[int]:
    """Subset sizes scored for an ensemble of ``n_members``: each k of ``SUBSET_SIZES`` below it, largest first."""
    return sorted((k for k in SUBSET_SIZES if k < n_members), reverse=True)


def variant_name(arm: str, k: int) -> str:
    return f"{arm}@k{k}"


def member_subsets(n_members: int, k: int) -> list[tuple[int, ...]]:
    """Every k-member subset, in the order of the reports' ``subsets`` and ``alpha_subsets``."""
    return list(itertools.combinations(range(n_members), k))


def subset_prediction(members: np.ndarray, combo: tuple[int, ...],
                      ref: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Error of the mean of the chosen members, and their sample standard deviation (ddof = 1).

    ``members`` holds forces (M, atoms, 3) with ``ref`` the reference forces, or
    the saved ``member_err`` (forces minus reference, float32) with no ``ref``.
    """
    chosen = members[list(combo)].astype(float)
    return chosen.mean(axis=0) - ref, chosen.std(axis=0, ddof=1)


def is_first_member_control(arm: dict) -> bool:
    """A committee arm trained with ``--first-member-only``: one member, scored for accuracy."""
    return bool(arm.get("first_member_only")) and len(arm.get("members", [])) == 1


def single_member_diversity(member_err: np.ndarray) -> dict:
    """The part of ``uq_metrics.ensemble_diversity`` one member has: its force RMSE."""
    e = np.asarray(member_err, dtype=float).reshape(len(member_err), -1)
    if e.shape[0] != 1:
        raise ValueError("single_member_diversity takes exactly one member")
    return {"members": 1, "member_rmse": [float(np.sqrt(np.mean(e ** 2)))]}


def _shallow_record(base: Path) -> dict | None:
    """The shallow-nll run record: its own file, else its entry in ``experiment_manifest.json``."""
    own = base / "shallow_nll" / "shallow_nll_record.json"
    try:
        if own.is_file():
            return json.loads(own.read_text())
        manifest = base / "experiment_manifest.json"
        if manifest.is_file():
            runs = json.loads(manifest.read_text()).get("runs", [])
            return next((r for r in runs if isinstance(r, dict) and r.get("arm") == SHALLOW_ARM), None)
    except (OSError, ValueError):
        return None
    return None


def shallow_warmup_arm(arm: dict) -> tuple[dict | None, str]:
    """The shallow ensemble's warm-up model as an ensemble of its heads, or (None, why not).

    ``uq_compare`` records the warm-up under ``warmup`` in the arm's run
    record (``model``: the path on the training machine, ``run``: its run
    directory below the run root). The copy under this run directory is
    preferred, so a run moved off the cluster still finds it; the recorded path
    is the fallback. The heads are those of the shallow-nll arm.
    """
    base = Path(arm.get("_base", "."))
    record = _shallow_record(base)
    if record is None:
        return None, f"no shallow-nll run record under {base}"
    warmup = record.get("warmup") or {}
    if not warmup.get("model"):
        trainer = warmup.get("trainer", "unknown")
        return None, f"the shallow-nll recipe saved no warm-up model (warm-up trainer: {trainer})"
    candidates = []
    if warmup.get("run"):
        candidates.append(base / warmup["run"] / "models" / f"{warmup['run']}.model")
    recorded = Path(warmup["model"])
    candidates.append(recorded if recorded.is_absolute() else base / recorded)
    found = next((c for c in candidates if c.is_file()), None)
    if found is None:
        return None, "warm-up model file not found (looked at " + ", ".join(str(c) for c in candidates) + ")"
    heads = [m.get("head") for m in arm["members"]]
    return {"kind": "ensemble", "method": "shallow_nll_warmup", "_base": str(base),
            "variant_of": arm.get("_name", SHALLOW_ARM),
            "variant": {"kind": "warmup", "model": str(found), "epochs": warmup.get("epochs"),
                        "trainer": warmup.get("trainer"),
                        "uncertainty": "sample std (ddof=1) of the heads, as mhc"},
            "members": [{"name": f"warmup_{h}", "model_path": str(found.resolve()), "head": h} for h in heads]}, ""


def add_shallow_warmup(arms: dict) -> tuple[dict, dict]:
    """Insert ``shallow-warmup`` after the shallow-nll arm when its model exists; never fails."""
    out, skipped = {}, {}
    for name, arm in arms.items():
        out[name] = arm
        if name != SHALLOW_ARM:
            continue
        try:
            warmup, reason = shallow_warmup_arm({**arm, "_name": name})
        except Exception as exc:  # a malformed record must not stop the evaluation
            warmup, reason = None, f"could not read the warm-up record: {exc!r}"
        if warmup is None:
            print(f"[uq_evaluate] skipping variant {WARMUP_VARIANT}: {reason}", flush=True)
            skipped[WARMUP_VARIANT] = reason
        elif WARMUP_VARIANT in arms:
            skipped[WARMUP_VARIANT] = f"an arm is already named {WARMUP_VARIANT}"
            print(f"[uq_evaluate] skipping variant {WARMUP_VARIANT}: {skipped[WARMUP_VARIANT]}", flush=True)
        else:
            out[WARMUP_VARIANT] = warmup
    return out, skipped


def _split_seed(base: Path) -> int:
    """The split seed the run was trained with (``experiment_manifest.json``), else uq_compare's default."""
    try:
        return int(json.loads((base / "experiment_manifest.json").read_text())["split_seed"])
    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT_SPLIT_SEED


def llpr_full_arm(arm: dict, dataset_dir: Path, *, device: str, dtype: str, train_file: Path | None = None,
                  calibration_file: Path | None = None, max_train_frames: int | None = None,
                  energy_weight: float | None = None, seed: int | None = None, fit=None) -> dict:
    """LLPR on the committee's first member, as an ``llpr`` arm (``variant_of`` the committee).

    Fits the covariance with ``mlpdft.llpr.fit_llpr`` (``fit``, for tests),
    the recipe of the ``llpr`` arm, unless ``llpr_full/llpr_covariance.npz``
    under the committee's run already holds one for this model and these
    settings. Raises ``FileNotFoundError`` when a frame file is missing.
    """
    from mlpdft import llpr as llpr_lib

    fit = fit or llpr_lib.fit_llpr
    base = Path(arm.get("_base", "."))
    member = arm["members"][0]
    model = (base / member["model_path"]).resolve()
    train_file = Path(train_file or dataset_dir / "train_rung.extxyz")
    calibration_file = Path(calibration_file or dataset_dir / "uqc_calibration.extxyz")
    for path in (model, train_file, calibration_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    settings = {"model": str(model), "head": member.get("head"),
                "train_file": str(train_file.resolve()), "calibration_file": str(calibration_file.resolve()),
                "max_train_frames": LLPR_DEFAULTS["max_train_frames"] if max_train_frames is None
                else int(max_train_frames),
                "energy_weight": LLPR_DEFAULTS["energy_weight"] if energy_weight is None else float(energy_weight),
                "seed": _split_seed(base) if seed is None else int(seed), "dtype": dtype}
    out = base / LLPR_FULL_DIR
    cov, record_file = out / "llpr_covariance.npz", out / "llpr_record.json"
    record = None
    if cov.is_file() and record_file.is_file():
        try:
            saved = json.loads(record_file.read_text())
        except ValueError:
            saved = {}
        if saved.get("settings") == settings:
            record = saved
            print(f"[uq_evaluate] {LLPR_FULL_VARIANT}: reusing {cov}", flush=True)
    if record is None:
        with timing.timed({"kind": "llpr_full_fit", "model": member.get("name")}):
            fitted = fit(model, member.get("head"), read(train_file, index=":"), read(calibration_file, index=":"),
                         cov, device=device, dtype=dtype, energy_weight=settings["energy_weight"],
                         max_train_frames=settings["max_train_frames"], seed=settings["seed"])
        record = {**fitted, "settings": settings}
        out.mkdir(parents=True, exist_ok=True)
        record_file.write_text(json.dumps(record, indent=2))
    return {"kind": "llpr", "method": "llpr_full_finetune", "_base": str(base),
            "variant_of": arm.get("_name", COMMITTEE_ARM),
            "variant": {"kind": "llpr_full_finetune", "member": member.get("name"), "exploratory": True,
                        "note": "LLPR on the committee's first member (full fine-tune), recipe of the llpr "
                                "arm; descriptive, used in no verdict (ADR-0009 note 2026-12-19)",
                        "fit": {k: record.get(k) for k in ("n_train_frames", "n_train_frames_total", "feature_dim",
                                                           "varsigma2", "alpha2", "calibration_nll",
                                                           "varsigma2_at_grid_edge")},
                        "settings": settings},
            "model_path": member["model_path"], "head": member.get("head"),
            "covariance": f"{LLPR_FULL_DIR}/llpr_covariance.npz"}


def add_llpr_full(arms: dict, dataset_dir: Path, *, device: str, dtype: str, **options) -> tuple[dict, dict]:
    """Insert ``llpr-full`` after the committee arm; a missing committee or frame file skips it, recorded."""
    committee = arms.get(COMMITTEE_ARM)
    if committee is None or committee.get("kind") != "ensemble" or is_first_member_control(committee):
        reason = "no committee arm in this run"
    elif LLPR_FULL_VARIANT in arms:
        reason = f"an arm is already named {LLPR_FULL_VARIANT}"
    else:
        try:
            variant = llpr_full_arm({**committee, "_name": COMMITTEE_ARM}, dataset_dir, device=device,
                                    dtype=dtype, **options)
        except FileNotFoundError as exc:
            variant, reason = None, f"file not found: {exc}"
        if variant is not None:
            out = {}
            for name, arm in arms.items():
                out[name] = arm
                if name == COMMITTEE_ARM:
                    out[LLPR_FULL_VARIANT] = variant
            return out, {}
    print(f"[uq_evaluate] skipping variant {LLPR_FULL_VARIANT}: {reason}", flush=True)
    return arms, {LLPR_FULL_VARIANT: reason}


def _mean_tree(values: list):
    """Element-wise mean of equally shaped dicts / lists of numbers; equal entries are kept as they are."""
    first = values[0]
    if isinstance(first, dict):
        return {k: _mean_tree([v[k] for v in values]) for k in first}
    if isinstance(first, (list, tuple)):
        return [_mean_tree(list(column)) for column in zip(*values)]
    if all(v == first for v in values) or isinstance(first, (str, bool)) or first is None:
        return first
    return float(np.mean(values))


def orx_report(payload: dict) -> None:
    print("::orx:: " + json.dumps(payload), flush=True)


def _summarize_task(args: tuple) -> dict:
    err, sigma, frame, block, alpha, q, target, n_boot = args
    return uq_metrics.summarize(err, sigma, frame, block, alpha=alpha, conformal_q=q,
                                target=target, n_boot=n_boot)


def _summarize_subsets_task(args: tuple) -> dict:
    errs, sigmas, frame, block, alphas, qs, target, n_boot = args
    return uq_metrics.summarize_subsets(errs, sigmas, frame, block, alphas=alphas, conformal_qs=qs,
                                        target=target, n_boot=n_boot)


def _summaries(tasks: dict, workers: int, task=_summarize_task) -> dict:
    """``task`` (default ``uq_metrics.summarize``) for every set, in parallel processes when ``workers`` > 1."""
    if workers <= 1 or len(tasks) <= 1:
        return {name: task(args) for name, args in tasks.items()}
    context = multiprocessing.get_context("spawn")  # never fork a process holding a CUDA context
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=context) as pool:
        futures = {name: pool.submit(task, args) for name, args in tasks.items()}
        return {name: future.result() for name, future in futures.items()}


def _orx_rows(arm_name: str, name: str, row: dict, id_test: str | None) -> None:
    p = row.get("point", row)
    m = {"arm": arm_name, "set": name, "force_rmse_meV": round(1000 * p["force_rmse"], 3)}
    if "spearman_frame" in p:
        m.update({"rho_frame": round(p["spearman_frame"], 4), "rho_atom": round(p["spearman_atom"], 4),
                  "miscal": round(p.get("miscal_area_cal", p["miscal_area_raw"]), 4)})
    if "shift_auroc_vs_id" in row:
        m["auroc"] = round(row["shift_auroc_vs_id"], 4)
    orx_report({"row": "results", "m": m})
    if name == id_test:
        key = re.sub(r"[^0-9A-Za-z_]", "_", arm_name)  # committee-scratch -> committee_scratch, mhc@k3 -> mhc_k3
        signals = {f"force_rmse_{key}": m["force_rmse_meV"]}
        if "rho_frame" in m:
            signals[f"rho_frame_{key}"] = m["rho_frame"]
        orx_report({"m": signals})


def subset_variants(arm_name: str, arm: dict, member_data: dict, *, calibration: str | None,
                    id_test: str | None, blocks: dict, roles: dict, skipped: dict, target: float,
                    n_boot: int, workers: int = 1) -> dict[str, dict]:
    """Reports of ``<arm>@k<k>`` for every k of ``subset_sizes``, from the members' saved predictions.

    ``member_data[set]`` holds ``members`` (M, atoms, 3), ``ref`` (atoms, 3),
    ``frame`` and, when energies are scored, ``energy_members`` (M, frames),
    ``ref_energy`` and ``n_atoms``. A k-subset is scored as the full arm is: the
    mean of its members predicts, their sample standard deviation (ddof = 1)
    is the uncertainty, alpha (NLL) and the conformal q are fitted on the
    calibration set for that subset. Every metric is averaged over the C(M, k)
    subsets; bootstrap intervals come from ``uq_metrics.summarize_subsets``.
    """
    if not member_data:
        return {}
    n_members = next(iter(member_data.values()))["members"].shape[0]
    names = [m.get("name", str(i)) for i, m in enumerate(arm.get("members", []))]
    if len(names) != n_members:
        names = [str(i) for i in range(n_members)]
    plans = {variant_name(arm_name, k): member_subsets(n_members, k) for k in subset_sizes(n_members)}
    if not plans:
        return {}

    reports, tasks, preds = {}, {}, {}
    for variant, combos in plans.items():
        preds[variant] = {name: [subset_prediction(d["members"], c, d["ref"]) for c in combos]
                          for name, d in member_data.items()}
        alphas = qs = [None] * len(combos)
        if calibration in member_data:
            alphas = [uq_metrics.nll_scale(e, s) for e, s in preds[variant][calibration]]
            qs = [uq_metrics.conformal_multiplier(e, s, target) for e, s in preds[variant][calibration]]
        for name, pairs in preds[variant].items():
            tasks[(variant, name)] = ([e for e, _ in pairs], [s for _, s in pairs], member_data[name]["frame"],
                                      blocks[name][0], alphas, qs, target, n_boot)
        reports[variant] = {
            "variant_of": arm_name,
            "variant": {"kind": "member_subsets", "k": len(combos[0]), "of_members": n_members,
                        "n_subsets": len(combos), "subsets": [[names[i] for i in c] for c in combos],
                        "prediction": "mean of the k members",
                        "uncertainty": "sample std (ddof=1) of the k members",
                        "calibration": "alpha and conformal q fitted per subset on the calibration set",
                        "aggregation": "metrics averaged over the subsets; ci95 = percentiles of the "
                                       "subset average over shared bootstrap draws"},
            "alpha": None if alphas[0] is None else float(np.mean(alphas)),
            "conformal_q": None if qs[0] is None else float(np.mean(qs)),
            "alpha_subsets": alphas, "conformal_q_subsets": qs, "sets": {}}
    with timing.timed({"kind": "bootstrap_subsets", "arm": arm_name, "variants": len(plans),
                       "tasks": len(tasks), "n_boot": n_boot, "workers": workers}):
        summaries = _summaries(tasks, workers, task=_summarize_subsets_task)
    for variant, combos in plans.items():
        for name, d in member_data.items():
            pairs = preds[variant][name]
            row = summaries[(variant, name)]
            row["risk_coverage"] = _mean_tree([uq_metrics.risk_coverage(e, s, d["frame"]) for e, s in pairs])
            if id_test in member_data and name != id_test:
                f_id = member_data[id_test]["frame"]
                id_pairs = preds[variant][id_test]
                row["shift_auroc_vs_id"] = float(np.mean([
                    uq_metrics.shift_auroc(s_id, f_id, s, d["frame"]) for (_, s_id), (_, s) in zip(id_pairs, pairs)]))
                row["shift_growth"] = _mean_tree([uq_metrics.shift_growth(e, s, e_id, s_id)
                                                  for (e_id, s_id), (e, s) in zip(id_pairs, pairs)])
            member_err = d["members"] - d["ref"][None]
            diversity = _mean_tree([uq_metrics.ensemble_diversity(member_err[list(c)]) for c in combos])
            diversity.pop("member_rmse", None)  # per-member lists differ between subsets
            row["diversity"] = diversity
            if blocks[name][1].startswith("time blocks"):
                row["block_rmse"] = _mean_tree([uq_metrics.block_rmse(e, d["frame"], blocks[name][0])
                                                for e, _ in pairs])
            if d.get("energy_members") is not None:
                e_members = np.asarray(d["energy_members"])
                row["energy"] = _mean_tree([uq_metrics.energy_summary(
                    (e_members[list(c)].mean(axis=0) - d["ref_energy"]) / d["n_atoms"],
                    e_members[list(c)].std(axis=0, ddof=1) / d["n_atoms"]) for c in combos])
            row["sigma_floor"] = _subset_floor([s for _, s in pairs])
            row.update({"role": roles[name], "blocks": blocks[name][1]})
            reports[variant]["sets"][name] = row
        for name, missing in skipped.items():
            reports[variant]["sets"][name] = {"skipped": f"elements {missing} are not in the model",
                                              "role": roles[name]}
    return reports


def _subset_floor(sigmas: list[np.ndarray]) -> dict:
    """``uq_metrics.sigma_check`` of every subset's sigma: counts summed, with the per-subset floored counts."""
    checks = [uq_metrics.sigma_check(s) for s in sigmas]
    out = {k: (checks[0][k] if k == "floor" else int(sum(c[k] for c in checks))) for k in checks[0]}
    out["n_floored_subsets"] = [c["n_floored"] for c in checks]
    return out


def _warn_rule1(arm_name: str, name: str, row: dict) -> None:
    """Print what rule 1 of ADR-0009 forbids: non-finite sigma, members identical everywhere."""
    floor = row.get("sigma_floor", {})
    if floor.get("n_nonfinite"):
        print(f"[uq_evaluate] WARNING {arm_name} {name}: {floor['n_nonfinite']} non-finite sigma "
              "components (ADR-0009 rule 1)", flush=True)
    pairs = row.get("member_check", {}).get("identical_pairs")
    if pairs:
        print(f"[uq_evaluate] WARNING {arm_name} {name}: members {pairs} predict identical forces "
              "everywhere (ADR-0009 rule 1)", flush=True)


def evaluate(run_dir: Path, dataset_dir: Path, *, device: str, dtype: str, block_steps: int,
             n_boot: int, target: float, predictor=predict, report_orx: bool = False,
             max_frames: int | None = None, zero_shot: bool = True, workers: int = 1,
             orx_rows_only: bool = False, subsets: bool = True, shallow_warmup: bool = True,
             llpr_full: dict | None = None) -> dict:
    """Evaluate every arm (and, unless switched off, its matched-size variants) on every set.

    ``llpr_full`` (options of ``llpr_full_arm``, ``{}`` for the defaults) adds
    the exploratory ``llpr-full`` variant; None leaves it out.
    """
    arms = load_arms(run_dir, zero_shot=zero_shot)
    variants_skipped: dict = {}
    if shallow_warmup:
        arms, variants_skipped = add_shallow_warmup(arms)
    if llpr_full is not None:
        arms, skipped_llpr = add_llpr_full(arms, dataset_dir, device=device, dtype=dtype, **llpr_full)
        variants_skipped.update(skipped_llpr)
    sets = json.loads((dataset_dir / "manifest.json").read_text())["sets"]
    eval_sets = {name: s for name, s in sets.items() if s["role"] not in ("train", "monitor")}
    calibration = next((n for n, s in eval_sets.items() if s["role"] == "calibration"), None)
    id_test = next((n for n, s in eval_sets.items() if s["role"] == "test"), None)
    if id_test is None and "test_timeblock" in eval_sets:
        id_test = "test_timeblock"
    # Rules 2 and 3 of ADR-0009 decide training budgets, so they read the calibration
    # replicas and never the test replicas; the time-block set stands in until the
    # replicas exist (ADR-0009 note 2026-12-19).
    id_reference, id_note = calibration, "calibration replicas"
    if id_reference is None and "test_timeblock" in eval_sets:
        id_reference, id_note = "test_timeblock", "time-block holdout (replicas not yet available)"

    frames = {name: read(dataset_dir / f"{name}.extxyz", index=":") for name in eval_sets}
    if max_frames:  # evenly spaced subset per set (cheap smoke runs)
        frames = {name: [fr[i] for i in np.unique(np.linspace(0, len(fr) - 1, max_frames).round().astype(int))]
                  if len(fr) > max_frames else fr for name, fr in frames.items()}
    out_dir = run_dir / "evaluation"
    report: dict = {"calibration_set": calibration, "id_reference_set": id_reference, "id_reference_note": id_note,
                    "conformal_target": target, "dtype": dtype, "sigma_floor": uq_metrics.SIGMA_FLOOR, "arms": {}}
    if subsets:
        report["subset_sizes"] = list(SUBSET_SIZES)
    if variants_skipped:
        report["variants_skipped"] = variants_skipped
    total, done = len(arms) * len(frames), 0
    progress = report_orx and not orx_rows_only  # the run script reports its own progress
    if progress:
        orx_report({"phase": "evaluate", "step": 0, "of": total, "unit": "arm x set"})
    for arm_name, arm in arms.items():
        control = is_first_member_control(arm)
        preds = {}
        diversity = {}
        energies = {}
        skipped = {}
        member_data = {}  # per set, what the k-member subsets are scored from
        member_checks = {}  # per set, member pairs identical everywhere (rule 1)
        for name, fr in frames.items():
            ref = np.concatenate([a.arrays[FORCES_KEY] for a in fr])
            try:
                out = predictor(arm, Path(arm.get("_base", run_dir)), fr, device, dtype)
            except UnsupportedElements as exc:
                skipped[name] = exc.missing
                done += 1
                if progress:
                    orx_report({"step": done})
                continue
            mean, sigma = out[0], out[1]
            members = out[2] if len(out) > 2 else None
            energy = out[3] if len(out) > 3 else None
            done += 1
            if progress:
                orx_report({"step": done})
            frame = np.repeat(np.arange(len(fr)), [len(a) for a in fr])
            preds[name] = (mean - ref, sigma, frame)
            arrays = {"err": mean - ref, "frame": frame,
                      "sigma": np.full_like(mean, np.nan) if sigma is None else sigma,
                      "scf_step": np.array([a.info.get("scf_step", -1) for a in fr]),
                      "run": np.array([a.info.get("run", "") for a in fr])}
            if members is not None and len(members) > 1:
                member_err = members - ref[None]
                arrays["member_err"] = member_err.astype(np.float32)
                diversity[name] = uq_metrics.ensemble_diversity(member_err)
                member_checks[name] = uq_metrics.identical_members(members)
            elif control:  # the rule-3 control: the committee's first member alone
                member_err = (mean - ref)[None] if members is None else members - ref[None]
                arrays["member_err"] = member_err.astype(np.float32)
                diversity[name] = single_member_diversity(member_err)
            ref_energy = np.array([float(a.info.get(ENERGY_KEY, np.nan)) for a in fr])
            n_atoms = np.array([len(a) for a in fr], dtype=float)
            if subsets and members is not None and subset_sizes(len(members)):
                member_data[name] = {"members": members, "ref": ref, "frame": frame}
                if (energy is not None and energy.get("members") is not None
                        and np.all(np.isfinite(ref_energy))):
                    member_data[name].update({"energy_members": np.asarray(energy["members"]),
                                              "ref_energy": ref_energy, "n_atoms": n_atoms})
            if energy is not None and np.all(np.isfinite(ref_energy)):
                e_err = (np.asarray(energy["energy"]) - ref_energy) / n_atoms
                e_sigma = None if energy.get("sigma") is None else np.asarray(energy["sigma"]) / n_atoms
                arrays["energy_err"] = e_err
                if e_sigma is not None:
                    arrays["energy_sigma"] = e_sigma
                if energy.get("members") is not None:
                    arrays["member_energy_err"] = (np.asarray(energy["members"]) - ref_energy[None]) / n_atoms[None]
                energies[name] = uq_metrics.energy_summary(e_err, e_sigma)
            (out_dir / arm_name).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / arm_name / f"{name}.npz", **arrays)
        alpha = q = None
        if calibration in preds and preds[calibration][1] is not None:
            e_cal, s_cal, _ = preds[calibration]
            alpha = uq_metrics.nll_scale(e_cal, s_cal)
            q = uq_metrics.conformal_multiplier(e_cal, s_cal, target)
        blocks = {name: blocks_for(frames[name], block_steps) for name in preds}
        tasks = {name: (err, sigma, frame, blocks[name][0], alpha, q, target, n_boot)
                 for name, (err, sigma, frame) in preds.items() if sigma is not None}
        with timing.timed({"kind": "bootstrap", "arm": arm_name, "sets": len(tasks), "n_boot": n_boot,
                           "workers": workers}):
            summaries = _summaries(tasks, workers)
        arm_report = {"alpha": alpha, "conformal_q": q, "sets": {}}
        if "variant_of" in arm:  # the shallow warm-up, llpr-full; full arms get no new keys
            arm_report = {"variant_of": arm["variant_of"], "variant": arm.get("variant", {}), **arm_report}
        if control:
            arm_report = {"first_member_only": True, "control": arm.get("control"), **arm_report}
        for name, (err, sigma, frame) in preds.items():
            if sigma is None:
                row = {"force_rmse": float(np.sqrt(np.mean(err ** 2))), "force_mae": float(np.mean(np.abs(err))),
                       "note": "single model: accuracy only"}
                if name in diversity:  # the rule-3 control's member, where a committee's members are
                    row["note"] = "first committee member only (rule-3 control): accuracy only"
                    row["diversity"] = diversity[name]
            else:
                row = summaries[name]
                row["risk_coverage"] = uq_metrics.risk_coverage(err, sigma, frame)
                if id_test in preds and name != id_test:
                    e_id, s_id, f_id = preds[id_test]
                    row["shift_auroc_vs_id"] = uq_metrics.shift_auroc(s_id, f_id, sigma, frame)
                    row["shift_growth"] = uq_metrics.shift_growth(err, sigma, e_id, s_id)
                if name in diversity:
                    row["diversity"] = diversity[name]
                row["sigma_floor"] = uq_metrics.sigma_check(sigma)
            if name in member_checks:
                row["member_check"] = member_checks[name]
            _warn_rule1(arm_name, name, row)
            if blocks[name][1].startswith("time blocks"):  # one trajectory: the leakage trend
                row["block_rmse"] = uq_metrics.block_rmse(err, frame, blocks[name][0])
            if name in energies:
                row["energy"] = energies[name]
            row.update({"role": eval_sets[name]["role"], "blocks": blocks[name][1]})
            arm_report["sets"][name] = row
            if report_orx:
                _orx_rows(arm_name, name, row, id_test)
        for name, missing in skipped.items():
            arm_report["sets"][name] = {"skipped": f"elements {missing} are not in the model",
                                        "role": eval_sets[name]["role"]}
        report["arms"][arm_name] = arm_report
        if member_data:
            variants = subset_variants(arm_name, arm, member_data, calibration=calibration, id_test=id_test,
                                       blocks=blocks, roles={n: s["role"] for n, s in eval_sets.items()},
                                       skipped=skipped, target=target, n_boot=n_boot, workers=workers)
            for variant, variant_report in variants.items():
                if variant in report["arms"] or variant in arms:
                    raise SystemExit(f"variant {variant} clashes with an arm of the same name")
                report["arms"][variant] = variant_report
                for name, row in variant_report["sets"].items():
                    _warn_rule1(variant, name, row)
                if report_orx:
                    for name, row in variant_report["sets"].items():
                        if "skipped" not in row:
                            _orx_rows(variant, name, row, id_test)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


def print_summary(report: dict) -> None:
    print(f"calibration set: {report['calibration_set']}; in-distribution reference: "
          f"{report['id_reference_set']} ({report['id_reference_note']})")
    for variant, reason in report.get("variants_skipped", {}).items():
        print(f"{variant:20s} skipped: {reason}")
    for arm, ar in report["arms"].items():
        for name, row in ar["sets"].items():
            if "skipped" in row:
                print(f"{arm:20s} {name:16s} skipped: {row['skipped']}")
                continue
            p = row.get("point", row)
            line = f"{arm:20s} {name:16s} force RMSE {1000 * p['force_rmse']:6.1f} meV/A"
            if "spearman_frame" in p:
                line += f"  rho_frame {p['spearman_frame']:.2f}  miscal {p.get('miscal_area_cal', p['miscal_area_raw']):.3f}"
            if "shift_auroc_vs_id" in row:
                line += f"  AUROC {row['shift_auroc_vs_id']:.2f}"
            if "diversity" in row and "error_correlation" in row["diversity"]:
                d = row["diversity"]
                line += f"  err-corr {d['error_correlation']:.2f}  mean/best {d['mean_gain']:.2f}"
            elif "diversity" in row:
                line += "  [first member only: rule-3 control]"
            if "n_subsets" in row:
                line += f"  [mean of {row['n_subsets']} subsets of {ar['variant_of']}]"
            if row.get("sigma_floor", {}).get("n_floored"):
                line += f"  [sigma floored on {row['sigma_floor']['n_floored']} components]"
            if "energy" in row:
                line += f"  E RMSE (centred) {1000 * row['energy']['energy_rmse_centred']:.2f} meV/atom"
            print(line)


def main() -> None:
    global BATCH_SIZE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--dtype", default="float64", choices=("float32", "float64"))
    ap.add_argument("--block-steps", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--conformal-target", type=float, default=0.9)
    ap.add_argument("--report-orx", action="store_true", help="print ::orx:: progress and result rows")
    ap.add_argument("--orx-rows-only", action="store_true",
                    help="with --report-orx: result rows only, no phase or step progress")
    ap.add_argument("--max-frames-per-set", type=int, default=None,
                    help="evaluate an evenly spaced subset of each set (smoke runs)")
    ap.add_argument("--no-zero-shot", action="store_true",
                    help="do not add the foundation model (evaluating one arm group of a larger run)")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="frames per forward pass")
    ap.add_argument("--llpr-jacobian-chunk", type=int, default=1,
                    help="feature rows per LLPR backward pass (see mlpdft.llpr)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                    help="CPU processes for the bootstrap (1 = in process)")
    ap.add_argument("--no-subsets", action="store_true",
                    help="do not score the k-member subsets of each ensemble (<arm>@k<k> variants)")
    ap.add_argument("--no-shallow-warmup", action="store_true",
                    help="do not evaluate the shallow ensemble's warm-up model (shallow-warmup variant)")
    ap.add_argument("--llpr-full-finetune", action="store_true",
                    help="also fit LLPR on the committee's first member and evaluate it as llpr-full "
                         "(exploratory; needs the GPU on real sets)")
    ap.add_argument("--llpr-train-file", type=Path, default=None,
                    help="training frames of the LLPR covariance (default <dataset-dir>/train_rung.extxyz)")
    ap.add_argument("--llpr-calibration-file", type=Path, default=None,
                    help="frames that fit varsigma^2 and alpha^2 (default <dataset-dir>/uqc_calibration.extxyz)")
    ap.add_argument("--llpr-max-train-frames", type=int, default=LLPR_DEFAULTS["max_train_frames"])
    ap.add_argument("--llpr-energy-weight", type=float, default=LLPR_DEFAULTS["energy_weight"])
    ap.add_argument("--llpr-seed", type=int, default=None,
                    help="seed of the training-frame subset (default: the run's split seed)")
    args = ap.parse_args()
    if args.device == "cuda":
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    BATCH_SIZE = max(1, args.batch_size)
    from mlpdft import llpr

    llpr.JACOBIAN_CHUNK = max(1, args.llpr_jacobian_chunk)
    report = evaluate(args.run_dir, args.dataset_dir, device=args.device, dtype=args.dtype,
                      block_steps=args.block_steps, n_boot=args.n_boot, target=args.conformal_target,
                      report_orx=args.report_orx, max_frames=args.max_frames_per_set,
                      zero_shot=not args.no_zero_shot, workers=args.workers,
                      orx_rows_only=args.orx_rows_only, subsets=not args.no_subsets,
                      shallow_warmup=not args.no_shallow_warmup,
                      llpr_full=None if not args.llpr_full_finetune else {
                          "train_file": args.llpr_train_file, "calibration_file": args.llpr_calibration_file,
                          "max_train_frames": args.llpr_max_train_frames,
                          "energy_weight": args.llpr_energy_weight, "seed": args.llpr_seed})
    print_summary(report)


if __name__ == "__main__":
    main()
